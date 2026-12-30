# SPDX-License-Identifier: Apache-2.0
"""formhp-v100-room-1106 (CPU, mocks): the prefill room's lend victims go to free V100 places before the CPU tier; a V100 refuses what it
cannot take (NACK) instead of dying.

* NACK, peer: a LAND without a free local slot (at the boundary and on the swap thread), a COMMIT without a LAND and without a slot -> the
  ack carries NACK_FP + (layer, expert, capacity, held), the map is unchanged, the peer serves on; a LAND of a copy already held is reused;
  copies of an older job without COMMIT are released at the next cascade record (never at a KV-elastic record, job 0).
* NACK, host: ``HostControl.verify`` notes a refused LAND / PREPARE (no divergence), a refused COMMIT stays a named divergence; the cascade
  drops the job (``_nack_drop``: nothing edited, the experts stay), holds the (layer, tier) -- its experts pinned for the plan.
* (i) reserve: ``reserve_plan`` (peak of the lends, x16 first, VRAM, 128 per layer, ring minimum), ``per_layer_spares``, the driver's
  free homes (``add_spare_slots``), the handshake's ``spare_per_layer`` per seat.
* (ii) / (iii): ``room_moves`` / ``return_moves``, the driver's room job (ring-form FLIP job, cells, lent bookkeeping, back after the hold);
  one tier per expert after every step (no lasting double).
* ladder: ``ladder_pairs(peer_tiers=...)`` -- the default is the v2 pair byte for byte; with a V100 tier a colder V100 expert is paired.
* §3b: the ON line and the FEATURE-EFFECT line (mutant "line missing": the hand-back without the line fails here).
"""
from __future__ import annotations

import contextlib
import importlib.util
import logging
import os
import struct
import threading
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.srt import formhp_kv_elastic as KE
from flliper.srt import formhp_v100_room as vr
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
from flliper.srt.layers.moe import formhp_control as fctl
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.srt.layers.moe import formhp_v100_host as vh

T4, T5 = 4, 5
SEATS4 = {TIER_PEER1: 0, TIER_PEER2: 1, T4: 2, T5: 3}
MOE = os.path.dirname(os.path.abspath(sc.__file__))


def _peer_mod():
    spec = importlib.util.spec_from_file_location("formhp_v100_peer_room", os.path.join(MOE, "formhp_v100_peer.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


P = _peer_mod()


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    vr.reset_for_tests()
    monkeypatch.setattr(torch.cuda, "stream", lambda s=None: contextlib.nullcontext())
    monkeypatch.setenv("FLLIPER_FORMHP_ACKFP_NOSYNC", "0")
    yield


def test_nack_bytes_are_the_same_on_both_sides():
    assert P.NACK_FP is fctl.NACK_FP and len(P.NACK_FP) == 8   # einecode S2: imported, one definition


# ============================================================================================================ peer side (fakes)
class IngErr(RuntimeError):
    pass


class FakeIngest:
    """local slots per layer: ``cap``; ``loc[(L, e)] = slot``."""
    dev = torch.device("cpu")

    def __init__(self, cap, loc, fail_after=None):
        self.cap, self.loc, self.ingested, self.released = dict(cap), dict(loc), [], []
        self.fail_after = fail_after  # raise on the n-th ingest (a precision check, say)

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
        return torch.zeros(4, dtype=torch.uint8)

    def ingest_marlin_payload(self, L, e, buf, stream=None, slot=None):
        if self.fail_after is not None and len(self.ingested) >= self.fail_after:
            raise IngErr(f"layer {L} expert {e}: scale check failed -- not landed")
        fr = self.free_slots(L)
        if not fr:
            raise IngErr(f"layer {L}: no free local slot on cpu (capacity {self.cap[L]}, all held)")
        row = fr[0] if slot is None else slot
        assert row in fr, f"the arena hook named row {row}, free rows are {fr}"
        self.loc[(L, e)] = row
        self.ingested.append((L, e))
        return row

    def release(self, L, e, stream=None):
        self.loc.pop((L, e))
        self.released.append((L, e))

    def export_marlin(self, L, e):
        if (L, e) not in self.loc:
            raise IngErr(f"layer {L} expert {e}: not held")
        return {}, None


def FakeMailbox():
    """formhp-einecode-s5a-1110: the REAL shared mailbox (formhp_swap_cascade.SwapMailbox) over a small CPU tensor -- the V100 peer holds that class now, not a
    private copy of its layout. Seat 2 of 3, 8 slots, 64-byte placeholder codec (the payload bytes are not what these tests are about)."""
    codec = sc.MarlinPayloadCodec({"payload": ((64 - sc._HDR_BYTES + 64,), torch.uint8)})
    return sc.SwapMailbox(torch.zeros(sc.SwapMailbox.bytes_needed(codec, 8, 3), dtype=torch.uint8), codec, 8, n_seats=3)


class Win:
    def __init__(self, n=1 << 16):
        self.b = bytearray(n)

    def read_u32(self, off):
        return struct.unpack_from("<I", self.b, off)[0]

    def read(self, off, n):
        return bytes(self.b[off:off + n])


CTL = {"inbox_flag": 0, "inbox_header": 64, "inbox_cells": 96, "max_cells": 64, "ack_flag": 4096, "ack_fp": 8192}
L_, E_ = 2, 512


def _peer(cap=3, loc=None, fail_after=None, tier=T4):
    p = P.V100Peer.__new__(P.V100Peer)
    p.tier, p.rank, p.pf_tiers, p.cb, p.n_applied = tier, 3, (), 0, 0
    p.ctl = CTL
    p.g = types.SimpleNamespace(layers_per_round=L_)
    p.v = {"swap": {"spare_per_layer": 1}}
    p.win = Win()
    p.host = types.SimpleNamespace(t=torch.zeros(1 << 14, dtype=torch.uint8))
    p.dev = torch.device("cpu")
    p.stream = p.swap_stream = types.SimpleNamespace(synchronize=lambda: None)
    p.ing = FakeIngest({0: cap, 1: cap}, loc if loc is not None else {(0, 10): 0, (0, 11): 1}, fail_after)
    p.mb, p.mb_seat = FakeMailbox(), 2
    p.G = types.SimpleNamespace(V100IngestError=IngErr, marlin_to_payload=lambda f, x, out=None: torch.zeros(4, dtype=torch.uint8))
    p.swap_buf = p.swap_buf_up = torch.zeros(4, dtype=torch.uint8)
    p.lib = types.SimpleNamespace(experts={0: [10, 11], 1: []})
    p.tier_of = np.zeros((L_, E_), np.uint8)
    p.slot_of = np.full((L_, E_), -1, np.int16)
    p.cpu_row = np.full((L_, E_), -1, np.int32)
    for (l, e), s in p.ing.loc.items():
        p.tier_of[l, e], p.slot_of[l, e] = tier, s
    p.stats = {"records": 0, "swap": {"landed": 0, "prepared": 0, "released": 0, "committed_in": 0, "land_ms": 0.0, "prepare_ms": 0.0,
                                      "nacks": 0, "reused": 0, "orphans": 0}}
    p._inflight = None
    p._landed_by = {}
    p._settle_lk = threading.Lock()
    p.vis = None
    p.lane = p.lane_up = None
    p.raw_fmt = p.mb_ckpt = False
    p.sel = types.SimpleNamespace(format="nvfp4")
    p.synced = []
    p._sync_g2l = lambda layers: p.synced.append(list(layers))
    # formhp-einecode-s5a-1110: the data plane exactly as V100Peer.__init__ builds it (PeerSwapData over the arena hook)
    import flliper.srt.layers.moe.formhp_arena_1cat as AR

    p.tier_map = types.SimpleNamespace(tier_of=torch.from_numpy(p.tier_of), slot_of=torch.from_numpy(p.slot_of))
    p.arena_io = AR.OneCatArenaIO(p.ing, mb_mode="payload", fmt="nvfp4", buf_down=p.swap_buf, buf_up=p.swap_buf_up, errors=(IngErr,))
    p.data = P.PeerSwapData(p.mb, types.SimpleNamespace(blocks={}), p.tier, p.mb_seat, p.tier_map, arena_io=p.arena_io, on_done=p._ack_at_completion)
    return p


def _apply(p):
    """One record: the boundary applies it (the job goes to the swap thread), the job finishes, the next boundary closes it (the ack). -> the handle or None."""
    p._apply_control()
    inf = p._inflight
    if inf is not None:
        assert inf[2].done.wait(30)
    p._apply_control()
    return inf[2] if inf is not None else None


def _post(p, kind, job, cells, fp=None):
    seq = (p.cb + p.n_applied + 1) % P.SEQ_MODULUS
    if fp is None:  # the host announces the map AFTER the record (a LAND / PREPARE changes nothing)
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
    word = bytes(p.host.t[CTL["ack_fp"]:CTL["ack_fp"] + 16].numpy())
    return flag, word


def test_a_land_without_a_free_slot_is_refused_at_the_boundary_and_the_peer_serves_on():
    p = _peer(cap=2)  # layer 0 full: 2 of 2 held
    fp0 = P.tier_map_digest_np(p.tier_of, p.slot_of, p.cpu_row)
    seq = _post(p, P.KIND_LAND, 7, [(0, 20, T4, 2, 0)])
    p.mb.put_header(p.mb_seat, P.MB_DOWN, 0, 7, 0, 20)
    _apply(p)   # no exception: the swap thread refuses, the peer serves on
    flag, word = _ack(p)
    assert flag == seq and word[:8] == P.NACK_FP
    assert struct.unpack("<4H", word[8:16]) == (0, 20, 2, 2)  # layer, expert, capacity, held
    assert P.tier_map_digest_np(p.tier_of, p.slot_of, p.cpu_row) == fp0 and p.ing.ingested == []
    assert p.stats["swap"]["nacks"] == 1 and p.n_applied == 1
    # the next record is taken normally (the peer is alive and in sequence)
    seq2 = _post(p, P.KIND_COMMIT, 0, [(1, 30, TIER_HOST, 0, -1)])
    p._apply_control()
    assert _ack(p)[0] == seq2 and _ack(p)[1][:8] == P.tier_map_digest_np(p.tier_of, p.slot_of, p.cpu_row)


def test_a_land_refused_on_the_swap_thread_releases_what_this_job_landed():
    p = _peer(cap=4, fail_after=1)  # the first ingest passes, the second raises (a precision refusal)
    fp0 = P.tier_map_digest_np(p.tier_of, p.slot_of, p.cpu_row)
    _post(p, P.KIND_LAND, 8, [(0, 20, T4, 2, 0), (0, 21, T4, 3, 1)])
    p.mb.put_header(p.mb_seat, P.MB_DOWN, 0, 8, 0, 20)
    p.mb.put_header(p.mb_seat, P.MB_DOWN, 1, 8, 0, 21)
    _apply(p)
    assert p._inflight is None  # the swap thread finished, the boundary acked it
    flag, word = _ack(p)
    assert word[:8] == P.NACK_FP and struct.unpack("<4H", word[8:16])[:2] == (0, 21)
    assert p.ing.released == [(0, 20)] and p.ing.local_of(0, 20) is None  # all or nothing
    assert P.tier_map_digest_np(p.tier_of, p.slot_of, p.cpu_row) == fp0 and not p._landed_by


def test_a_commit_without_land_and_without_slot_is_refused_whole():
    p = _peer(cap=2)
    fp0 = P.tier_map_digest_np(p.tier_of, p.slot_of, p.cpu_row)
    p.mb.put_header(p.mb_seat, P.MB_DOWN, 0, 9, 0, 20)
    _post(p, P.KIND_COMMIT, 9, [(0, 20, T4, 2, -1), (0, 10, TIER_HOST, 5, -1)], fp=b"\x01" * 8)
    p._apply_control()
    flag, word = _ack(p)
    assert word[:8] == P.NACK_FP
    assert P.tier_map_digest_np(p.tier_of, p.slot_of, p.cpu_row) == fp0  # no cell applied (expert 10 not released either)
    assert p.ing.local_of(0, 10) == 0 and p.ing.released == []


def test_landed_copies_of_a_dropped_job_are_released_at_the_next_cascade_record_not_at_a_kv_record():
    p = _peer(cap=4)
    _post(p, P.KIND_LAND, 5, [(0, 20, T4, 2, 0)])
    p.mb.put_header(p.mb_seat, P.MB_DOWN, 0, 5, 0, 20)
    _apply(p)
    assert _ack(p)[1][:8] != P.NACK_FP and p._landed_by == {(0, 20): 5}
    _post(p, P.KIND_COMMIT, 0, [(1, 31, TIER_HOST, 1, -1)])  # a KV-elastic record between LAND and COMMIT: nothing released
    p._apply_control()
    assert p.ing.local_of(0, 20) is not None
    _post(p, P.KIND_LAND, 6, [(1, 40, T4, 0, 1)])  # the host dropped job 5; job 6 arrives -> its copy is an orphan
    p.mb.put_header(p.mb_seat, P.MB_DOWN, 1, 6, 1, 40)
    _apply(p)
    assert p.ing.local_of(0, 20) is None and p.stats["swap"]["orphans"] == 1
    assert p._landed_by == {(1, 40): 6}
    # its COMMIT makes the copy this tier's: no orphan any more
    _post(p, P.KIND_COMMIT, 6, [(1, 40, T4, 0, -1)])
    p._apply_control()
    assert int(p.tier_of[1, 40]) == T4 and not p._landed_by and p.synced[-1] == [1]


def test_a_kv_record_naming_an_open_jobs_landed_copy_keeps_it_and_the_commit_does_not_reingest():
    """formhp-collectstall-1108 (230v7p: KV grow record "95 out of tier 4" between LAND 146 and COMMIT 146, the COMMIT then
    re-ingested ~96 experts on the serve thread, the prefill pass waited 3140 ms for seat2): a job-0 record that moves the victim of a kept
    room 'out' job host -> CPU must not release the copy that job already landed here."""
    p = _peer(cap=4)
    _post(p, P.KIND_LAND, 5, [(0, 20, T4, 2, 0)])
    p.mb.put_header(p.mb_seat, P.MB_DOWN, 0, 5, 0, 20)
    _apply(p)
    assert p._landed_by == {(0, 20): 5} and p.ing.ingested == [(0, 20)]
    _post(p, P.KIND_COMMIT, 0, [(0, 20, TIER_CPU, -1, 7)])  # the grow takes its host slot: host -> CPU row 7
    p._apply_control()
    assert p.ing.local_of(0, 20) is not None and p.ing.released == [] and p._landed_by == {(0, 20): 5}
    assert int(p.tier_of[0, 20]) == TIER_CPU and int(p.cpu_row[0, 20]) == 7   # the map itself follows the record
    _post(p, P.KIND_COMMIT, 5, [(0, 20, T4, 2, -1)])  # the job's COMMIT re-reads the home: the copy is there, nothing ingested again
    p._apply_control()
    assert _ack(p)[1][:8] != P.NACK_FP and p.ing.ingested == [(0, 20)] and int(p.tier_of[0, 20]) == T4 and not p._landed_by


def test_a_kv_record_still_releases_this_tiers_own_expert():
    """formhp-collectstall-1108: the job-0 exception is only for an open job's landed copy -- an expert this tier OWNS that a KV record moves
    away is released as before."""
    p = _peer(cap=4)
    assert int(p.tier_of[0, 10]) == T4
    _post(p, P.KIND_COMMIT, 0, [(0, 10, TIER_CPU, -1, 3)])
    p._apply_control()
    assert p.ing.local_of(0, 10) is None and p.ing.released == [(0, 10)]


def test_a_land_of_a_copy_held_already_is_reused():
    p = _peer(cap=4, loc={(0, 10): 0, (0, 11): 1, (0, 20): 2})
    p.tier_of[0, 20], p.slot_of[0, 20] = TIER_HOST, 7  # an orphan copy: the map has it on the host
    _post(p, P.KIND_LAND, 12, [(0, 20, T4, 3, 0)])
    p.mb.put_header(p.mb_seat, P.MB_DOWN, 0, 12, 0, 20)     # the host writes the DOWN row whether or not a copy is held here
    _apply(p)
    assert _ack(p)[1][:8] != P.NACK_FP and p.ing.ingested == [] and p.stats["swap"]["reused"] == 1


def test_one_tier_per_expert_after_a_refusal_the_sum_stays_correct():
    """After the NACK every expert is computed exactly once: the host map is unchanged and the V100 computes only what its map gives it."""
    p = _peer(cap=2)
    host_tier = p.tier_of.copy()
    host_tier[0, 20] = TIER_HOST
    p.tier_of[0, 20] = TIER_HOST
    _post(p, P.KIND_LAND, 13, [(0, 20, T4, 2, 0)])
    p.mb.put_header(p.mb_seat, P.MB_DOWN, 0, 13, 0, 20)
    _apply(p)
    assert _ack(p)[1][:8] == P.NACK_FP
    computed_here = {(l, e) for (l, e) in p.ing.loc if int(p.tier_of[l, e]) == p.tier}
    assert computed_here == {(0, 10), (0, 11)}
    assert int(host_tier[0, 20]) == TIER_HOST and (0, 20) not in computed_here  # the host keeps computing it, once


# ============================================================================================================ host control
class _Ex:
    def __init__(self, peers=(1, 2, 3, 4)):
        self.window = torch.zeros(1 << 14, dtype=torch.uint8)
        self.geometry = types.SimpleNamespace(peers=tuple(peers))

    def _read_u32(self, off):
        return int(np.frombuffer(self.window[off:off + 4].numpy().tobytes(), "<u4")[0])

    def _spin(self, fn, **kw):
        assert fn()


def _ctl(kind, fp_by_seat, job=4):
    c = fctl.HostControl.__new__(fctl.HostControl)
    c.ex = _Ex()
    c.layout = types.SimpleNamespace(n_peers=4, ack_flag=lambda s: 64 * s, ack_fp=lambda s: 1024 + 16 * s)
    c.counter_base, c.n_sent, c.last_kind, c.last_job = 0, 3, kind, job
    c.expected_fp = b"\xab" * 8
    c.lazy_seats, c._late, c.shadow, c.t_sent = frozenset(), {}, None, 0.0
    for s in range(4):
        c.ex.window[64 * s:64 * s + 4] = torch.frombuffer(bytearray(struct.pack("<I", 3)), dtype=torch.uint8)
        w = fp_by_seat.get(s, c.expected_fp)
        c.ex.window[1024 + 16 * s:1024 + 16 * s + len(w)] = torch.frombuffer(bytearray(w), dtype=torch.uint8)
    return c


def test_host_verify_notes_a_refused_land_and_the_cascade_takes_it():
    c = _ctl(fctl.KIND_LAND, {2: fctl.NACK_FP + struct.pack("<4H", 37, 99, 92, 92)})
    assert c.verify(block=False) is True and c.expected_fp is None
    got = c.take_nacks(4)
    assert got == [{"seq": 3, "job": 4, "kind": fctl.KIND_LAND, "seat": 2, "peer": 3, "layer": 37, "expert": 99, "capacity": 92, "held": 92}]
    assert c.take_nacks(4) == []


def test_host_verify_a_refused_commit_and_a_real_mismatch_stay_divergences():
    c = _ctl(fctl.KIND_COMMIT, {3: fctl.NACK_FP + b"\0" * 8})
    with pytest.raises(fctl.FormhpTierMapDivergence, match="REFUSED a COMMIT"):
        c.verify(block=False)
    c = _ctl(fctl.KIND_LAND, {1: b"\x01" * 8})  # not the NACK word: as before
    with pytest.raises(fctl.FormhpTierMapDivergence):
        c.verify(block=False)


def test_host_verify_unchanged_without_a_nack():
    c = _ctl(fctl.KIND_LAND, {})
    assert c.verify(block=False) is True and c.take_nacks() == []


# ============================================================================================================ cascade
def _tables(L=2, E=16):
    tier = np.full((L, E), TIER_CPU, np.uint8)
    slot = np.full((L, E), -1, np.int16)
    row = np.full((L, E), -1, np.int32)
    lay = [(TIER_HOST, range(0, 4)), (TIER_PEER1, range(4, 6)), (TIER_PEER2, range(6, 8)), (T4, range(8, 10)), (T5, range(10, 12))]
    for l in range(L):
        for t, es in lay:
            for i, e in enumerate(es):
                tier[l, e], slot[l, e] = t, i
        for i, e in enumerate(range(12, E)):
            row[l, e] = i
    from flliper.srt.layers.moe.formhp_swaps import TierTables

    return TierTables(tier, slot, row)


class _Blk:
    def __init__(self, n):
        self.w13 = torch.zeros(n, 1)


def _driver(nacks=None, mail_only=(2, 3), host_rows=6):
    d = sc.CascadeSwapDriver.__new__(sc.CascadeSwapDriver)
    d.seat_of_tier = dict(SEATS4)
    d.external_seats = frozenset(mail_only)
    tabs = _tables()
    d.executor = types.SimpleNamespace(tables=tabs, heat=np.arange(32, dtype=np.float64).reshape(2, 16), _pinned=lambda l: None)
    d.store = types.SimpleNamespace(host=types.SimpleNamespace(blocks={l: _Blk(host_rows) for l in range(2)}), cpu={})
    d.slot_bound = None
    d._slotq = {}
    d._caps = {}
    for t in SEATS4:
        for l in range(2):
            sl = np.asarray(tabs.slot_of[l])[np.asarray(tabs.tier_of[l]) == t]
            d._caps[(l, t)] = int(sl.max()) + 1
    d.skips = {}
    d.settings = types.SimpleNamespace(flip=True, idle_push=False)
    d.mailbox = types.SimpleNamespace(slots=8)
    d.next_job, d.ticks = 50, 0
    d.state, d.job = d.STAGING_UP, None
    calls = {"verify": 0}

    class _C:
        def verify(self, block=True):
            calls["verify"] += 1
            return True

        def take_nacks(self, job=None):
            return list(nacks or [])

    d.control = _C()
    d._calls = calls
    return d


def test_nack_drop_drops_the_job_holds_the_layer_and_pins_its_v100_experts():
    d = _driver(nacks=[{"seq": 3, "job": 7, "kind": 2, "seat": 2, "peer": 3, "layer": 1, "expert": 3, "capacity": 2, "held": 2}])
    job = sc._Job(id=7, programs=[], planned={}, link=0, deferred=0)
    d.job = job
    tier0 = np.asarray(d.executor.tables.tier_of).copy()
    assert sc.CascadeSwapDriver._nack_drop(d, job, "LAND") is True
    assert d.job is None and d.state == d.IDLE and d.skips["v100_nack"] == 1 and vr.STATS["nacks"] == 1
    assert (1, T4) in d.executor.v100_hold
    assert np.array_equal(np.asarray(d.executor.tables.tier_of), tier0)  # nothing edited
    assert sc._v100_hold_pins(d.executor, 1) == frozenset({8, 9}) and sc._v100_hold_pins(d.executor, 0) == frozenset()
    d.executor.v100_hold[(1, T4)] = 0.0  # expired -> released
    assert sc._v100_hold_pins(d.executor, 1) == frozenset() and not d.executor.v100_hold


def test_nack_drop_on_the_v2_rig_asks_for_a_refused_scale_and_drops_nothing():
    """Since formhp-landgate-1111 a 3080 may refuse a LAND too (a zero scale word): the record is verified once, the external seats' refusals are not looked for."""
    d = _driver(nacks=[{"job": 7, "seat": 0, "layer": 0}], mail_only=())
    job = sc._Job(id=7, programs=[], planned={}, link=0, deferred=0)
    d.job = job
    assert sc.CascadeSwapDriver._nack_drop(d, job, "LAND") is False and d._calls["verify"] == 1 and d.job is job and vr.STATS["nacks"] == 0
    assert sc._v100_hold_pins(types.SimpleNamespace(), 0) == frozenset()


# ------------------------------------------------------------------------------------------------------------ (i) reserve
def test_reserve_plan_peak_x16_first_vram_and_128():
    counts = {2: [90, 95], 3: [26, 30]}
    fits = {2: (lambda r: r <= 12), 3: (lambda r: r <= 100)}  # x16 VRAM holds 12 more per layer, x4 100
    sp, note = vr.reserve_plan(counts, fits, lend_rows=2 * 40, L=2, order=[2, 3])  # peak = 40 per layer
    assert sp == {2: 12, 3: 28} and "target 40/layer" in note
    sp, _ = vr.reserve_plan(counts, fits, lend_rows=0, L=2, order=[2, 3])
    assert sp == {2: 2, 3: 2}  # no lend history: the ring minimum
    sp, note = vr.reserve_plan({2: [127, 1]}, {2: (lambda r: True)}, lend_rows=200, L=2, order=[2])
    assert sp == {2: 1} and "find no V100 place" in note  # 128 minus the fullest layer
    assert vr.per_layer_spares([90, 120, 128], 12) == [12, 8, 0]


def test_add_spare_slots_are_free_homes_of_the_tier():
    d = _driver()
    assert d._spares(0, T4) == []
    d.add_spare_slots(T4, [3, 1])
    assert d._spares(0, T4) == [2, 3, 4] and d._spares(1, T4) == [2] and d._spares(0, T5) == []
    d.room_tiers = (T4, T5)
    assert d.room_spares_left() == 4


def test_handshake_spare_per_seat():
    class _MB:
        path, n_seats, slots, stride = "/x", 4, 8, 4096
        tensor = torch.zeros(16, dtype=torch.uint8)
        codec = types.SimpleNamespace(nbytes=64)

    assert vh.swap_section(_MB(), 2, spare_per_layer=12)["spare_per_layer"] == 12
    assert vh.swap_section(_MB(), 3, spare_per_layer=None)["spare_per_layer"] == vh.V100_SPARE_SLOTS_DEFAULT


# ------------------------------------------------------------------------------------------------------------ (ii) / (iii)
def test_room_moves_hottest_victim_to_the_fast_link_rest_to_x4_held_layers_none():
    t = _tables()
    heat = np.zeros((2, 16))
    heat[0, [0, 1, 2]] = [5.0, 9.0, 1.0]
    spares = {(0, T4): [2], (0, T5): [2, 3], (1, T4): [2], (1, T5): []}
    caps = {T4: 8, T5: 8}
    mv = vr.room_moves(t.tier_of, t.slot_of, {0: [2, 0, 1], 1: [3]}, heat, (T4, T5), lambda l, tt: list(spares[(l, tt)]), caps,
                       held=lambda l, tt: l == 1)
    assert mv == [(0, 1, TIER_HOST, 1, T4, 2), (0, 0, TIER_HOST, 0, T5, 2), (0, 2, TIER_HOST, 2, T5, 3)]
    assert caps == {T4: 7, T5: 6}
    cells = vr.cells_of(mv)
    assert cells.tolist()[0] == [0, 1, T4, 2, -1]


def test_return_moves_bring_back_only_what_is_still_out():
    t = _tables()
    t.tier_of[0, 1], t.slot_of[0, 1] = T4, 2  # lent out by a room job
    t.tier_of[0, 0], t.slot_of[0, 0] = T5, 2  # lent out, then the cascade moved it on to a 3080
    mv = vr.return_moves(t.tier_of, t.slot_of, {(0, 1): T4, (0, 0): T4}, None, lambda l: [1, 0], {T4: 4})
    assert mv == [(0, 1, T4, 2, TIER_HOST, 1)]


def test_the_driver_room_job_out_then_back_one_tier_per_expert(monkeypatch):
    d = _driver(host_rows=4)
    d.seat_of_tier = {t: s for t, s in d.seat_of_tier.items() if t >= 4}   # formhp-opferkette-1110: no live 3080 stage here -- the lend chain starts at the x16 (this test pins the V100 job mechanics)
    d.add_spare_slots(T4, [2, 2])
    d.room_tiers, d.v100_room = (T4, T5), True
    d.room_held = lambda: room[0]
    room = [False]
    victims = {0: [0, 1]}
    d.room_victims = lambda: victims
    launched = []
    d._launch = lambda job: launched.append(job)
    caps = {"down": 8, "up": 8, "bdown": 0, "bup": 0}
    assert sc.CascadeSwapDriver._room_due(d) is True
    assert sc.CascadeSwapDriver._plan_room_v100(d, caps) is True
    job = launched[-1]
    assert job.room == "out" and job.ring and job.flip and sorted(m[1] for m in job.moves) == [0, 1]
    assert {(m[4], m[5]) for m in job.moves} == {(T4, 2), (T4, 3)}
    # the commit: tier flip by the ring cells (as _flip_local_and_send does), then the bookkeeping of _commit_flip_after
    tt = d.executor.tables
    for l, e, tier, slot, row in job.ring_cells.tolist():
        tt.tier_of[l][e], tt.slot_of[l][e], tt.cpu_row[l][e] = tier, slot, row
    d.holder, d.flip_totals, d._flush = None, {"jobs": 0, "ring_jobs": 0, "moves": 0, "zero_copy": 0, "flip_ms_max": 0.0}, False
    d._commit_finish = lambda job: None
    sc.CascadeSwapDriver._commit_flip_after(d, job, 0.0, 0.0)
    assert d.room_lent == {(0, 0): T4, (0, 1): T4} and vr.STATS["out_moves"] == 2 and vr.STATS["hold_v100"] == 2
    for e in (0, 1):  # exactly one tier, one home: no CPU row, the V100 slot
        assert int(tt.tier_of[0][e]) == T4 and int(tt.cpu_row[0][e]) == -1
    assert d._spares(0, TIER_HOST) == [0, 1] and d._spares(0, T4) == []
    # while a room is pending or held: nothing comes back
    room[0] = True
    victims = {}
    d.room_victims = lambda: victims
    assert sc.CascadeSwapDriver._plan_room_v100(d, caps) is False
    room[0] = False  # the hold is over: back into the free host slots
    # formhp-backheat-1110 L1a: the way back is by HEAT -- both victims are the hottest experts of the layer here (the arange table's CPU experts 14, 15 would win
    # the two rows otherwise, and expert 0 has no heat and would stay parked on its V100; test_formhp_backheat_1110.py pins both)
    d.executor.heat[0, 0] = d.executor.heat[0, 1] = 100.0
    assert sc.CascadeSwapDriver._plan_room_v100(d, caps) is True
    back = launched[-1]
    assert back.room == "back" and sorted((m[1], m[2], m[4]) for m in back.moves) == [(0, T4, TIER_HOST), (1, T4, TIER_HOST)]
    for l, e, tier, slot, row in back.ring_cells.tolist():
        tt.tier_of[l][e], tt.slot_of[l][e], tt.cpu_row[l][e] = tier, slot, row
    sc.CascadeSwapDriver._commit_flip_after(d, back, 0.0, 0.0)
    assert d.room_lent == {} and vr.STATS["back_moves"] == 2 and sorted(d._spares(0, T4)) == [2, 3]


def test_the_plan_takes_the_room_job_first_and_not_without_v100(monkeypatch):
    d = _driver()
    d.seat_of_tier = {t: s for t, s in d.seat_of_tier.items() if t >= 4}   # formhp-opferkette-1110: no live 3080 stage -- the chain starts at the x16
    d.add_spare_slots(T4, [2, 2])
    d.room_tiers, d.v100_room = (T4, T5), True
    d.room_held = lambda: False
    d.room_victims = lambda: {0: [0]}
    d._idle = False
    d.urgent_now = lambda: False
    launched = []
    d._launch = lambda job: launched.append(job)
    d._flip_ready = lambda: (_ for _ in ()).throw(AssertionError("the pair plan ran before the room job"))
    sc.CascadeSwapDriver._plan(d)
    assert launched and launched[0].room == "out" and launched[0].moves[0][:2] == (0, 0)
    d2 = _driver()  # the v2 rig: no v100_room attribute -> the plan goes straight on to flip / ring / pairs
    hit = []
    d2._idle, d2.urgent_now = False, (lambda: False)
    d2._flip_ready = lambda: hit.append(1) or (_ for _ in ()).throw(RuntimeError("stop"))
    with pytest.raises(RuntimeError, match="stop"):
        sc.CascadeSwapDriver._plan(d2)
    assert hit == [1] and not sc.CascadeSwapDriver._room_due(d2)


def test_a_room_job_is_never_kept_through_a_kv_change():
    d = _driver()
    job = sc._Job(id=9, programs=[], planned={}, link=0, deferred=0)
    job.moves, job.room = [(0, 0, TIER_HOST, 0, T4, 2)], "out"
    d.job, d.state = job, d.STAGING_DOWN
    d._done = types.SimpleNamespace(is_set=lambda: True, wait=lambda s: True)
    d._up_idle = lambda: True
    d._bg_error = d._up_error = None
    d._tick_ev = types.SimpleNamespace(set=lambda: None)
    d.disabled = None
    d._commit_fence = lambda: None
    d.note_kv_grow = lambda why="": None
    assert d.yield_to_kv() is None and d.job is None and d.skips["kv_cancel"] == 1


# ------------------------------------------------------------------------------------------------------------ ladder
def test_ladder_default_is_the_v2_pair_and_v100_tiers_join_when_named():
    rng = np.random.default_rng(1106)
    row = np.asarray([TIER_HOST] * 6 + [TIER_PEER1] * 3 + [TIER_PEER2] * 3 + [T4] * 3 + [TIER_CPU] * 3)
    for _ in range(50):
        heat = rng.gamma(0.7, 6.0, row.size)
        vic = [int(e) for e in rng.choice(6, 3, replace=False)]
        a = KE.ladder_pairs(heat, row, vic)
        assert a == KE.ladder_pairs(heat, row, vic, peer_tiers=(TIER_PEER1, TIER_PEER2))
        assert a == KE._ladder_pairs_list(heat, row, vic)
        assert all(t in (TIER_PEER1, TIER_PEER2) for _v, _w, t in a)
    heat = np.asarray([9.0, 1, 1, 1, 1, 1] + [8.0] * 6 + [0.1, 7, 7] + [0.0] * 3)
    assert KE.ladder_pairs(heat, row, [0]) == []  # every 3080 expert hotter than the victim
    assert KE.ladder_pairs(heat, row, [0], peer_tiers=(TIER_PEER1, TIER_PEER2, T4)) == [(0, 12, T4)]
    assert KE._ladder_pairs_list(heat, row, [0], peer_tiers=(TIER_PEER1, TIER_PEER2, T4)) == [(0, 12, T4)]


def test_ahead_room_victims_only_for_a_room_target():
    ex = KE.HostKvElastic.__new__(KE.HostKvElastic)
    ex._ahead = None
    assert ex.ahead_room_victims() == {}
    ex._ahead = {"why": "stage 131072", "victims": {0: [1, 2]}, "standing": False}
    assert ex.ahead_room_victims() == {}
    ex._ahead["room_pending"] = True
    assert ex.ahead_room_victims() == {0: [1, 2]}
    ex._ahead = {"why": "room 4096 MiB", "victims": {0: [3]}, "standing": False}
    assert ex.ahead_room_victims() == {0: [3]}
    ex._ahead["standing"] = True
    assert ex.ahead_room_victims() == {}


# ------------------------------------------------------------------------------------------------------------ §3b lines
def _hb_stub(drv):
    s = types.SimpleNamespace()
    s._handback = {"t_end": 1.0, "t0": 0.5, "bytes": 1 << 20, "fill_ms": 1.0, "rows": 1, "lent_rows": 1, "lent_back": 1, "lent_mib": 1.0,
                   "arena_mib": 1.0, "shrink_ms": 1.0, "fills": 1, "fill_waits": 0, "why": "test"}
    s.transient, s.lent, s._lent_protected = 0, {}, 0
    s._hb_wait_end = lambda hb: None
    s._handback_log_body = lambda t, **kw: KE.HostKvElastic._handback_log_body(s, t, **kw)   # the close as it was (surplus3 split it from the wrapper)
    s.surplus_notify = lambda *_a, **_k: None
    if drv is not None:
        s.v100_room = drv
    return s


def test_the_feature_effect_line_is_written_at_every_hold_end(caplog):
    """Mutant "line missing": the hand-back of a V100 boot without the FEATURE-EFFECT line fails here."""
    drv = types.SimpleNamespace(_room_lent_pruned=lambda: {(0, 1): T4}, room_spares_left=lambda: 5)
    vr.note_out(3)
    vr.note_cpu_victims(1)
    with caplog.at_level(logging.INFO, logger=KE.logger.name):
        KE.HostKvElastic._handback_log(_hb_stub(drv), 2.0)
    lines = [r.getMessage() for r in caplog.records if "FEATURE-EFFECT name=v100-room" in r.getMessage()]
    assert len(lines) == 1, [r.getMessage() for r in caplog.records]
    ln = lines[0]
    for want in ("metric=lend_victims_on_v100_share", "value=0.750", "v100=3", "cpu=1", "still_out=1", "free_v100_places=5",
                 "cold_per_round_lent=", "door_ms_lent=", "verdict=IMPL_GAP"):
        assert want in ln, (want, ln)
    assert vr.STATS["hold_v100"] == 0 and vr.STATS["hold_cpu"] == 0  # per hold


def test_no_effect_line_without_v100(caplog):
    with caplog.at_level(logging.INFO, logger=KE.logger.name):
        KE.HostKvElastic._handback_log(_hb_stub(None), 2.0)
    assert not [r for r in caplog.records if "v100-room" in r.getMessage()]


def test_verdicts():
    assert "verdict=NO_DATA" in vr.hold_end_line(0, 3)
    vr.note_out(2)
    assert "verdict=OK" in vr.hold_end_line(0, 0)
    vr.note_cpu_victims(2)
    assert "verdict=AT_PHYSICS" in vr.hold_end_line(0, 0)


def test_the_on_line_is_written_by_the_construction(monkeypatch, caplog):
    """Mutant "line missing": the V100 boot's wiring without its ON line fails here."""
    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_plan
    from flliper.srt import formhp_tier_cost as tc
    from flliper.srt import formhp_topology as topo

    monkeypatch.setenv("FLLIPER_FORMHP_EXTERNAL_PEERS", "2")
    monkeypatch.delenv("FLLIPER_FORMHP_V100_SPARE_SLOTS", raising=False)
    monkeypatch.setattr(tc, "plan_lend_peak_mib", lambda m, c, e=None: (64.0, 3, "peak 64 MiB of n=3 (test)"))
    monkeypatch.setattr(formhp_plan, "expert_layer_bytes", lambda *a, **k: 1 << 20)
    monkeypatch.setattr(vr, "vram_fit", lambda asg, mib: (lambda r: r <= 10))
    cards = (topo.PeerCard(name="3080a", link_gbs=20.0), topo.PeerCard(name="3080b", link_gbs=20.0),
             topo.PeerCard(name="v100a", kernel=topo.KERNEL_SM70_NVFP4_FP16, act_dtype="fp16", link_gbs=11.1, vram_mib=16160),
             topo.PeerCard(name="v100b", kernel=topo.KERNEL_SM70_NVFP4_FP16, act_dtype="fp16", link_gbs=3.3, vram_mib=16160,
                           prefill=True, prefill_rows="compact"))
    d = _driver()
    ex = types.SimpleNamespace(tables=d.executor.tables, cfg=types.SimpleNamespace(tier_class=(0, 1, 1, 2, 1, 1)))
    rt = types.SimpleNamespace()
    boot = types.SimpleNamespace(inputs=types.SimpleNamespace(model_dir="/m", budgets_mib=(32000, 20000, 20000, 16160, 16160)),
                                 prefill_mirror_experts={})
    with caplog.at_level(logging.INFO, logger=fc.logger.name):
        fc._wire_v100_room(d, ex, rt, boot, cards, fc.external_swap_seats(cards))
    on = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-V100-ROOM ON")]
    assert len(on) == 1, [r.getMessage() for r in caplog.records]
    # 64 MiB / 1 MiB = 64 expert-layers over 2 layers = 32 per layer: x16 (faster link) takes 10 (VRAM), x4 the other 22 -> capped 10
    assert rt.v100_spare_by_seat == {2: 10, 3: 10} and d.room_tiers == (T4, T5) and d.v100_room is True
    assert d._spares(0, T4) == list(range(2, 12)) and "peak 64 MiB" in on[0]
    assert tuple(ex.ladder_tiers) == (TIER_PEER1, TIER_PEER2, T4, T5)
