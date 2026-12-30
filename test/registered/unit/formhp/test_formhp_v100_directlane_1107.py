# SPDX-License-Identifier: Apache-2.0
"""formhp-v100-directlane-1107 (F10), host side: the V100 seats get the lanes the 3080 seats have -- CPU only, plain pytest.

Pinned here:
  * the lane's WRITE PATH (``ring_lane`` ``put_runs`` (the ring / zone lane profile)): rows in the peer's layout (header int32 (job, layer, expert, valid) at +0, checksum words
    + flag at +16 / +32, the Marlin payload at +64), the per-CHUNK order payload -> fence -> every valid -> fence (``PeerBar1Mapping.put_batch``, the PF1 ring calls),
    the end-to-end checksum, no read of the peer's window by the host (``_get`` is None, ``_land_read`` is refused);
  * the UP landing from the zone the V100 pushed into (``land_runs``): copy intact (checksum), a corrupted row refused by name and the lane switched off;
  * the cascade's build and admission: an external seat WITH a lane takes bdown / bup like a 3080, bounded by ITS lane's slots; WITHOUT one (off /
    fell back) the mailbox; the pair-form spare rule of an external tier; the pair LAND cells (BAR_K0 + k); LAND before the COMMIT in the pair form;
  * the removed special paths: ``mail_only_seats``, ``job.bar_on = False`` for the room jobs, the V100-NOFLIP block, the flip-partial rescue;
  * the join: ``swap_section(lane=...)`` is what the V100 peer's ``validate_swap`` accepts, ``ExternalJoin._attach_lane`` registers the lane
    where the cascade asks (``mailbox.vlanes``), the lane's ON line and FEATURE-EFFECT v100-lane.
"""
from __future__ import annotations

import ast
import importlib.util
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.srt.layers.moe import formhp_v100_host as vh
from flliper.srt.layers.moe import formhp_swap_lane_profile as vl
from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

T4, T5 = 4, 5
SEATS4 = {TIER_PEER1: 0, TIER_PEER2: 1, T4: 2, T5: 3}
MOE = os.path.dirname(os.path.abspath(sc.__file__))


def _peer_mod():
    spec = importlib.util.spec_from_file_location("formhp_v100_peer_dl", os.path.join(MOE, "formhp_v100_peer.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


def _block(n: int = 4, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randint(0, 256, s, dtype=torch.uint8, generator=g)  # noqa: E731
    return nl.MarlinExpertBlock(r(n, 160, 2560 * 4).view(torch.int32).reshape(n, 160, 2560), r(n, 40, 5120 * 4).view(torch.int32).reshape(n, 40, 5120),
                                r(n, 160, 1280).view(torch.float8_e4m3fn), r(n, 40, 2560).view(torch.float8_e4m3fn),
                                torch.randn(n, 1, generator=g).to(torch.bfloat16), torch.randn(n, 1, generator=g).to(torch.bfloat16))


def _lane(tmp_path, slots=4, seat=2, blk=None):
    blk = blk if blk is not None else _block()
    codec = sc.MarlinPayloadCodec.from_block(blk)
    stride = vl.lane_stride(codec.nbytes)
    win = vh.ShmWindow.create(str(tmp_path / "stg.win"), slots * stride)
    zone = torch.zeros(slots * stride, dtype=torch.uint8)
    lane = vl.ring_lane(codec, slots, seat=seat, tier=T4, bdf="0000:14:00.0", mapping=vl.ShmLaneMapping(win), up_zone=zone)
    vl.ShmLaneMapping.log.clear()
    return lane, blk, codec, win, zone


def _rows(win, stride, k0, n):
    return torch.frombuffer(win.mm, dtype=torch.uint8)[k0 * stride:(k0 + n) * stride].view(n, stride)


# ---------------------------------------------------------------------------------------------------------------- the write path
def test_put_runs_writes_rows_in_the_peers_layout_payload_fence_valid(tmp_path):
    lane, blk, codec, win, _z = _lane(tmp_path)
    n = lane.put_runs(2, 9, [(0, 0, 10, 3), (1, 0, 11, 0), (2, 0, 12, 2)], {0: blk})
    assert n == 3 * lane.stride
    rows = _rows(win, lane.stride, 0, 3)
    hdr = rows[:, :16].contiguous().view(torch.int32).reshape(3, 4).tolist()
    assert hdr == [[9, 0, 10, 1], [9, 0, 11, 1], [9, 0, 12, 1]]
    # per chunk: ONE payload, the read-back fence, every row's valid LAST, a closing fence (formhp-v100-lanebw-1107; was payload/fence/flag per row)
    assert vl.ShmLaneMapping.log == ["payload", "fence", "flag", "flag", "flag", "fence"]
    # the checksum words and flag are those of payload_checksum_row; the payload is the expert the host packed
    for j in range(3):
        words = rows[j, 16:32].contiguous().view(torch.int64).tolist()
        assert words == sc.payload_checksum_row(rows[j], codec.nbytes).tolist() and int(rows[j, 32]) == 1
    z = _block(4, seed=99)
    w = _block(4, seed=99)
    sc.scatter_rows_to_block(codec, z, [1, 0, 3], rows)
    for a_src, a_dst in zip([3, 0, 2], [1, 0, 3]):
        sc.block_write(w, a_dst, sc.block_read(blk, a_src), sc.block_exact(blk, a_src))
    for f in sc.MARLIN_FIELDS:
        assert torch.equal(getattr(z, f).reshape(-1).view(torch.uint8), getattr(w, f).reshape(-1).view(torch.uint8)), f
    assert lane.xfer["down"] == 3 and lane.fx["down_halves"] == 3 and lane.fx["down_bytes"] == 3 * lane.stride


def test_the_host_never_reads_the_peers_window(tmp_path):
    lane, blk, _c, win, _z = _lane(tmp_path)
    assert lane._get is None and lane.selftest([2], "cpu") == ""
    assert not lane._ck_take()  # the 3080's sampled read-back check is not taken
    lane.put_runs(2, 1, [(0, 0, 5, 1)], {0: blk})
    assert not hasattr(lane.mapping, "read") and not hasattr(lane.mapping, "get")
    with pytest.raises(sc.FormhpControlError, match="never reads"):
        lane._land_read(2, 1, [(7, 0, 5, blk, 0)])
    with pytest.raises(sc.FormhpControlError, match="no UP slots"):
        lane.offset(sc.UP, 0)


def test_put_runs_refuses_nonconsecutive_slots_and_a_switched_off_lane(tmp_path):
    lane, blk, _c, _w, _z = _lane(tmp_path)
    with pytest.raises(sc.FormhpControlError, match="not consecutive"):
        lane.put_runs(2, 1, [(0, 0, 5, 1), (2, 0, 6, 2)], {0: blk})
    lane._fall_back("test")
    with pytest.raises(sc.LaneRefusedError, match="lane is off"):
        lane.put_runs(2, 1, [(0, 0, 5, 1)], {0: blk})
    assert lane.fx["refused_disabled"] == 1


def test_a_row_the_ring_does_not_take_is_never_marked_valid_and_the_job_is_refused(tmp_path):
    """review A6: there is NO second path that sets ``valid`` (the old put + set_flag fallback set it without the fence while the ring was not ready)."""
    lane, blk, _c, win, _z = _lane(tmp_path)

    class _M(vl.ShmLaneMapping):
        def put_batch(self, *a, **k):
            return False

    lane.mapping = _M(win)
    with pytest.raises(sc.LaneRefusedError, match="did not take the chunk"):
        lane.put_runs(2, 7, [(0, 0, 21, 2)], {0: blk})
    assert int(_rows(win, lane.stride, 0, 1)[0, 12:16].contiguous().view(torch.int32)[0]) == 0  # valid stays 0


def test_a_lane_whose_ring_is_not_ready_is_not_planned_and_refuses_a_planned_job(tmp_path):
    lane, blk, _c, win, _z = _lane(tmp_path)
    lane.mapping._ring_ready = lambda: False
    mb = types.SimpleNamespace(vlanes={2: lane})
    assert sc._vlane(mb, 2) is None and sc._vlane_any(mb, 2) is lane
    with pytest.raises(sc.LaneRefusedError, match="not ready"):
        lane.put_runs(2, 7, [(0, 0, 21, 2)], {0: blk})
    lane.mapping._ring_ready = lambda: True
    assert sc._vlane(mb, 2) is lane


# ---------------------------------------------------------------------------------------------------------------- the UP landing
def _push(lane, blk, job, items):
    """What the V100 peer does at PREPARE: payload, checksum words + flag, header LAST, into the host-owned zone (items = (slot j, layer, expert, addr))."""
    zone = lane.up_zone
    for j, layer, expert, addr in items:
        row = zone[j * lane.stride:(j + 1) * lane.stride]
        row[:64].zero_()
        sc.pack_block_rows(lane.codec, blk, [addr], row.view(1, lane.stride))
        row[16:32].copy_(sc.payload_checksum_row(row, lane.codec.nbytes).view(torch.uint8))
        row[32] = 1
        row[:16].copy_(torch.tensor([job, layer, expert, 1], dtype=torch.int32).view(torch.uint8))


def test_land_runs_from_the_zone_copies_unharmed(tmp_path):
    lane, blk, codec, _w, _z = _lane(tmp_path)
    _push(lane, blk, 5, [(0, 0, 7, 1), (1, 0, 8, 3)])
    dst, ref = _block(4, seed=7), _block(4, seed=7)
    nbytes = lane.land_runs(2, 5, [([0, 1], 0, [7, 8], dst, [0, 2])])
    assert nbytes == 2 * lane.stride and lane.fx["up_halves"] == 2
    for a_src, a_dst in zip([1, 3], [0, 2]):
        sc.block_write(ref, a_dst, sc.block_read(blk, a_src), sc.block_exact(blk, a_src))
    for f in sc.MARLIN_FIELDS:
        assert torch.equal(getattr(dst, f).reshape(-1).view(torch.uint8), getattr(ref, f).reshape(-1).view(torch.uint8)), f
    with pytest.raises(sc.FormhpControlError, match="did not land"):
        lane.land_runs(2, 6, [([0], 0, [7], dst, [0])])  # another job's header


def test_a_corrupted_row_is_refused_by_name_and_the_lane_goes_to_the_mailbox(tmp_path):
    lane, blk, _c, _w, zone = _lane(tmp_path)
    _push(lane, blk, 5, [(0, 0, 7, 1)])
    zone[200] ^= 0x5A  # a byte of the payload that did not land as written
    mb = types.SimpleNamespace(vlanes={2: lane})
    assert sc._vlane(mb, 2) is lane
    with pytest.raises(sc.LaneRefusedError, match="CHECKSUM MISMATCH"):
        lane.land_runs(2, 5, [([0], 0, [7], _block(4, seed=3), [0])])
    assert lane.disabled and sc._vlane(mb, 2) is None and sc._vlane_any(mb, 2) is lane
    assert lane.fx["refused_checksum"] == 1


def test_an_up_slot_beyond_the_zone_is_never_read_over_bar1(tmp_path):
    lane, blk, _c, _w, _z = _lane(tmp_path, slots=2)
    with pytest.raises(sc.FormhpControlError, match="(beyond the zone|outside)"):
        lane.land_runs(2, 5, [([2], 0, [7], blk, [0])])


# ---------------------------------------------------------------------------------------------------------------- cascade: build + admission
class _Lane:
    def __init__(self, slots, disabled=""):
        self.slots, self.disabled = slots, disabled
        self.fx = {"jobs": 0}


class _Bar:
    slots = 8
    direct = False


def _build(external, lanes=None, job_vseats=None):
    d = sc.CascadeSwapDriver.__new__(sc.CascadeSwapDriver)
    d.seat_of_tier = dict(SEATS4)
    d.mailbox = types.SimpleNamespace(slots=8, bar=_Bar(), vlanes=dict(lanes or {}))
    d.holder = None
    d.executor = types.SimpleNamespace(tables=None)
    d.external_seats = frozenset(external)
    job = sc._Job(id=1, programs=[], planned={}, link=0, deferred=0)
    job.ring = True
    job.vseats = job_vseats
    # five host <-> T5 (seat 3) pairs and one host <-> 3080 pair in layer 0
    mv = []
    for i in range(5):
        mv += [(0, 10 + i, TIER_HOST, i, T5, i), (0, 30 + i, T5, i, TIER_HOST, i)]
    mv += [(0, 20, TIER_HOST, 7, TIER_PEER1, 0), (0, 21, TIER_PEER1, 0, TIER_HOST, 7)]
    job.moves = mv
    d._build_items(job)
    return job


def test_an_external_seat_is_bounded_by_its_own_lane_and_spills_to_the_mailbox():
    job = _build({3}, lanes={3: _Lane(3)})
    assert sorted(it[3] for it in job.bdown if it[0] == 3) == [10, 11, 12]  # the lane's 3 slots
    assert sorted(it[3] for it in job.down if it[0] == 3) == [13, 14]  # lane full -> the mailbox (FLLIPER_FORMHP_SWAP_MAIL_OVERFLOW)
    assert sorted(it[3] for it in job.bup if it[0] == 3) == [30, 31, 32] and sorted(it[3] for it in job.up if it[0] == 3) == [33, 34]
    assert {it[3] for it in job.bdown if it[0] == 0} == {20}  # the 3080 keeps its lane


def test_a_lane_that_fell_back_or_is_not_in_the_plans_decision_leaves_its_halves_to_the_mailbox():
    job = _build({3}, lanes={3: _Lane(3, disabled="checksum")})
    assert not [it for it in job.bdown if it[0] == 3] and len([it for it in job.down if it[0] == 3]) == 5
    job2 = _build({3}, lanes={3: _Lane(8)}, job_vseats=frozenset())  # planned without it
    assert not [it for it in job2.bdown if it[0] == 3]
    job3 = _build({3}, lanes={3: _Lane(8)}, job_vseats=frozenset({3}))
    assert len([it for it in job3.bdown if it[0] == 3]) == 5 and not [it for it in job3.down if it[0] == 3]


def test_the_removed_special_paths_are_gone_from_the_source():
    src = open(sc.__file__).read()
    for gone in ("mail_only_seats", "V100-NOFLIP", "_flip_partial", "_noflip_"):
        assert gone not in src, gone
    # basis-13: ``job.bar_on = False`` is gone from the ROOM jobs. Two jobs set it, and both open at the commit entry because every byte lies in its destination row already: the shadow FLIP
    # (formhp-tausch T1.4) and the SWITCH of the buffer swap (formhp-buffer-swap-1119)
    setters = {
        fn.name
        for fn in ast.walk(ast.parse(src))
        if isinstance(fn, ast.FunctionDef)
        and any(isinstance(n, ast.Assign) and ast.unparse(n) == "job.bar_on = False" for n in ast.walk(fn))
    }
    assert setters == {"shadow_flip", "bufswap_flip"}, setters
    gone_mod = "formhp_v100_" + "lane"   # the removed lane module (spelled in parts: git grep of its name stays 0)
    import re

    assert not re.search(rf"\b{gone_mod}\b(?!_)", src)  # the cascade asks mailbox.vlanes; that module is gone (the _effect module keeps its own name)
    cons = open(os.path.join(os.path.dirname(MOE), "..", "formhp_construct.py")).read()
    assert "mail_only_seats" not in cons and "driver.external_seats = _ext" in cons


# ---------------------------------------------------------------------------------------------------------------- cascade: admission (the pair form)
def _plan_world(vlanes, caps_spare):
    import test_formhp_v100_bpfix_1106 as bp

    name = "full_v100_hot"
    ex = bp._world(name)
    d = bp._driver(name, ex)
    d.mailbox.vlanes = dict(vlanes)
    L, cap = bp.SCENARIOS[name][0], bp.SCENARIOS[name][2]
    d._caps = {(l, t): int(cap[t]) + int(caps_spare) for l in range(L) for t in (T4, T5)}
    return d, sc.CascadeSwapDriver._plan_compute(d, False)


def test_pair_admission_of_an_external_tier_needs_a_free_home_and_takes_its_lane():
    d0, res0 = _plan_world({}, 0)  # no free home on the V100 tiers: no V100 pair is admitted (the V100 converts into a FREE local slot)
    assert not [p for p in res0[0] if T4 in (int(p.swap.promote_from), int(p.swap.demote_from)) or T5 in (int(p.swap.promote_from), int(p.swap.demote_from))]
    lanes = {2: _Lane(5), 3: _Lane(5)}
    d1, res1 = _plan_world(lanes, 40)
    chosen = res1[0]
    v100 = [p for p in chosen if {int(p.swap.promote_from), int(p.swap.demote_from)} & {T4, T5}]
    assert v100, "with free homes the hot V100 experts swap"
    assert getattr(chosen, "vseats", None) == frozenset({2, 3})
    job = sc._Job(id=1, programs=list(chosen), planned=res1[1], link=res1[2], deferred=res1[3])
    job.vseats = chosen.vseats
    job.bar_on = bool(getattr(chosen, "bar_on", True))
    d1.holder = None
    d1._build_items(job)
    for seat in (2, 3):
        assert sum(1 for it in job.bdown if it[0] == seat) <= 5 and sum(1 for it in job.bup if it[0] == seat) <= 5


def test_without_a_lane_the_external_seat_is_bounded_by_the_mailbox_lanes_only():
    d, res = _plan_world({}, 40)
    assert getattr(res[0], "vseats", None) == frozenset()


# ---------------------------------------------------------------------------------------------------------------- cascade: the pair LAND
def _pair_driver(lanes):
    d = sc.CascadeSwapDriver.__new__(sc.CascadeSwapDriver)
    d.external_seats = frozenset({3})
    d.mailbox = types.SimpleNamespace(slots=8, vlanes=lanes, bar=None, codec=None)
    d.skips = {"publish_busy": 0}
    sent = []
    d.control = types.SimpleNamespace(acked=lambda: True, send=lambda cells, dg, kind=None, job=None: sent.append((cells.tolist(), kind, job)))
    d.live_map = None
    d.job = None
    return d, sent


def test_pair_land_cells_name_the_lane_slot_and_the_destination_home(monkeypatch):
    d, sent = _pair_driver({3: _Lane(8)})
    job = sc._Job(id=4, programs=[], planned={}, link=0, deferred=0)
    job.moves = [(0, 10, TIER_HOST, 2, T5, 6), (0, 11, T5, 6, TIER_HOST, 2), (0, 12, TIER_HOST, 3, TIER_PEER1, 1), (0, 13, TIER_PEER1, 1, TIER_HOST, 3)]
    job.bdown = [(3, 0, 0, 10, TIER_HOST, 2), (0, 0, 0, 12, TIER_HOST, 3)]  # (seat, k, layer, expert, src tier, src addr)
    job.down = [(3, 5, 0, 99, TIER_CPU, 4)]
    job.moves.append((0, 99, TIER_CPU, 4, T5, 7))
    cells = sc.CascadeSwapDriver._pair_land_cells(d, job)
    assert sorted(cells) == [(0, 10, T5, 6, sc.BAR_K0 + 0), (0, 99, T5, 7, 5)]  # only the external seat; BAR_K0 + k for the lane, k for the mailbox
    d.job = job
    monkeypatch.setattr(sc, "tier_map_digest", lambda m: b"\0" * 8)
    assert sc.CascadeSwapDriver._send_land(d) is True and job.land_sent
    (rec,) = sent
    assert rec[1] == sc.KIND_LAND and rec[2] == 4 and sorted(map(tuple, rec[0])) == sorted(cells)
    assert sc.CascadeSwapDriver._send_land(d) is True and len(sent) == 1  # once


def test_a_pair_job_without_external_halves_sends_no_land():
    d, sent = _pair_driver({3: _Lane(8)})
    job = sc._Job(id=4, programs=[], planned={}, link=0, deferred=0)
    job.moves = [(0, 12, TIER_HOST, 3, TIER_PEER1, 1), (0, 13, TIER_PEER1, 1, TIER_HOST, 3)]
    job.bdown = [(0, 0, 0, 12, TIER_HOST, 3)]
    d.job = job
    assert sc.CascadeSwapDriver._pair_land_cells(d, job) == [] and sc.CascadeSwapDriver._send_land(d) is True and not sent


# ---------------------------------------------------------------------------------------------------------------- the join
class _Mailbox:
    def __init__(self, codec):
        self.codec = codec
        self.path = "/dev/shm/x"
        self.n_seats = 4
        self.slots = 8
        self.stride = sc._align(sc._HDR_BYTES + codec.nbytes, sc._SLOT_ALIGN)
        self.tensor = torch.zeros(self.n_seats * 2 * self.slots * self.stride, dtype=torch.uint8)


def test_the_handshake_lane_section_is_what_the_peer_validates(tmp_path):
    codec = sc.MarlinPayloadCodec.from_block(_block())
    mb = _Mailbox(codec)
    desc = vl.lane_descriptor(codec, 4, {"kind": "shm", "path": "up.win", "size": 4 * vl.lane_stride(codec.nbytes)},
                              {"kind": "shm", "path": "stg.win"})
    sw = vh.swap_section(mb, 2, spare_per_layer=0, lane=desc)
    assert sw["lane"]["slots"] == 4 and sw["lane"]["stride"] == mb.stride and sw["kind"] == "shm"
    pm = _peer_mod()
    out = pm.validate_swap(sw)
    assert out["lane"]["slots"] == 4
    no_mailbox = {k: sw[k] for k in ("seat", "payload_bytes", "spare_per_layer", "lane")}
    no_mailbox["kind"] = "lane"
    assert pm.validate_swap(no_mailbox)["kind"] == "lane"  # the old forced swap.kind == 'shm' is gone
    bad = dict(sw, lane=dict(desc, stride=desc["stride"] + 4096))
    with pytest.raises(pm.V100PeerError, match="stride"):
        pm.validate_swap(bad)
    assert "lane" not in vh.swap_section(mb, 2, spare_per_layer=0)  # the v2 handshake byte for byte


def test_attach_lane_registers_the_lane_where_the_cascade_asks(tmp_path, caplog):
    import logging

    blk = _block()
    codec = sc.MarlinPayloadCodec.from_block(blk)
    stride = vl.lane_stride(codec.nbytes)
    mb = _Mailbox(codec)
    stg = vh.ShmWindow.create(str(tmp_path / "stg.win"), 4 * stride)
    j = vh.ExternalJoin.__new__(vh.ExternalJoin)
    j.swap_mailbox, j.shm_dir, j.lanes = mb, str(tmp_path), {}
    j.up_zones = {4: torch.zeros(4 * stride, dtype=torch.uint8)}
    hs = {"seat": 2, "tier": T4, "swap": {"lane": {"slots": 4, "stride": stride}}}
    card = types.SimpleNamespace(bdf="0000:14:00.0", link_gbs=11.1)
    rep = {"swap_lane": {"kind": "shm", "path": "stg.win", "size": 4 * stride, "slots": 4, "stride": stride}}
    with caplog.at_level(logging.INFO):
        j._attach_lane(4, card, hs, rep)
    ln = mb.vlanes[2]
    assert ln is j.lanes[4] and ln.slots == 4 and ln.link_class == "x16" and ln.seat == 2 and sc._vlane(mb, 2) is ln
    on = [r.getMessage() for r in caplog.records if "FORMHP-V100-LANE ON" in r.getMessage()]
    assert len(on) == 1 and "DOWN host -> V100" in on[0] and "UP V100 -> host" in on[0] and "fence" in on[0] and "GB/s" in on[0]
    ln.put_runs(2, 3, [(0, 0, 4, 1)], {0: blk})
    assert _rows(stg, stride, 0, 1)[0, 12:16].contiguous().view(torch.int32).tolist() == [1]
    # the peer pinned no lane / another geometry: a named fallback to the mailbox / a join error
    mb.vlanes.clear()
    j._attach_lane(4, card, hs, {})
    assert not mb.vlanes
    # review A2: another geometry / a mapping that throws is NAMED and the seat keeps the mailbox -- the join (and the boot) goes on
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        j._attach_lane(4, card, hs, {"swap_lane": {"kind": "shm", "path": "stg.win", "size": 1, "slots": 2, "stride": stride}})
        j._attach_lane(4, card, hs, {"swap_lane": {"kind": "shm", "path": "does-not-exist.win", "size": 1, "slots": 4, "stride": stride}})
    assert not mb.vlanes and len([r for r in caplog.records if "lane NOT attached" in r.getMessage()]) == 2
    hs_off = {"seat": 2, "tier": T4, "swap": {}}
    j._attach_lane(4, card, hs_off, rep)  # no lane in the handshake (FLLIPER_FORMHP_V100_LANE=0): nothing registered
    assert not mb.vlanes


def test_the_lane_descriptor_has_no_on_off_switch_and_follows_the_slots(monkeypatch, tmp_path):
    """review A8: FLLIPER_FORMHP_V100_LANE (a switch for the removed mailbox-only seat) is gone -- only the size is a variable."""
    from flliper.srt import environ as ev

    assert not hasattr(ev.envs, "FLLIPER_FORMHP_V100_LANE") and not hasattr(ev.envs, "FLLIPER_FORMHP_V100_LANE_EFFECT")
    assert "lane_on" not in open(vl.__file__).read().split("def lane_slots")[0]
    j = vh.ExternalJoin.__new__(vh.ExternalJoin)
    j.swap_mailbox, j.shm_dir, j.peer_window_kind, j.up_wins, j.up_zones = _Mailbox(sc.MarlinPayloadCodec.from_block(_block())), str(tmp_path), "shm", {}, {}
    monkeypatch.setenv("FLLIPER_FORMHP_V100_LANE_SLOTS", "3")
    d = j._lane_descriptor(4, types.SimpleNamespace(bdf="x"))
    assert d["slots"] == 3 and d["staging"] == {"kind": "shm", "path": "formhp-v100-lane-stg-r4.win"} and d["up"]["kind"] == "shm"
    assert d["up"]["size"] >= 3 * d["stride"] and d["check"] is True and j.up_zones[4].numel() >= 3 * d["stride"]


def test_the_up_zone_is_booked_in_the_vram_ledger(monkeypatch, tmp_path):
    """review A7: the zone's bytes are VRAM of the 5090 -- booked, named."""
    from flliper.srt import formhp_vram_ledger as led

    booked = []
    monkeypatch.setattr(led, "current", lambda: types.SimpleNamespace(book=lambda name, mib, phase="serve", source="": booked.append((name, round(mib, 1), source))))
    j = vh.ExternalJoin.__new__(vh.ExternalJoin)
    codec = sc.MarlinPayloadCodec.from_block(_block())
    j.swap_mailbox, j.shm_dir, j.peer_window_kind, j.up_wins, j.up_zones = _Mailbox(codec), str(tmp_path), "shm", {}, {}
    monkeypatch.setenv("FLLIPER_FORMHP_V100_LANE_SLOTS", "4")
    j._lane_descriptor(4, types.SimpleNamespace(bdf="x"))
    assert booked and booked[0][0].startswith("v100 lane UP zone rank 4") and booked[0][1] == round(4 * vl.lane_stride(codec.nbytes) / 2**20, 1)


# ---------------------------------------------------------------------------------------------------------------- instruments
def test_effect_counts_halves_rates_commits_and_names_refusals(monkeypatch, tmp_path):
    from flliper.srt import feature_effect as fe
    from flliper.srt import formhp_v100_lane_effect as fx

    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT", "1")
    t = {"now": 1000.0}
    monkeypatch.setattr(fe, "_clock", lambda: t["now"])
    fe.reset_for_tests()
    fe.tick()
    try:
        fx.note_down(2, "x16", 16, 16 * 2_700_000, 0.0033)  # 13.1 GB/s: at the x16 link (Soll 12)
        fx.note_up(2, "x16", 16, 16 * 2_700_000, 0.0)  # review A9: halves / bytes only
        fx.note_up_wire(2, "x16", 16, 16 * 2_700_000, 0.0033)  # the rate comes from the V100 link (PREPARE -> ack)
        fx.note_commit(2, 32)
        t["now"] += fe.window_s() + 1.0
        (ln,) = [x for x in fe.tick() if f"name={fx.NAME} " in x]
        assert "seat2[down=16h/" in ln and "up=16h/" in ln and "commits=1" in ln and "refusals=0" in ln and "OK" in ln.upper()
        fx.note_down(3, "x4", 4, 4 * 2_700_000, 0.05)  # 0.2 GB/s: under the x4 Soll (3.7)
        fx.refused("lane_full", 3)
        t["now"] += fe.window_s() + 1.0
        (ln,) = [x for x in fe.tick() if f"name={fx.NAME} " in x]
        assert "lane_full:3" in ln and "HARM" in ln.upper() and "x4" in ln
        fx.refused("checksum")
        t["now"] += fe.window_s() + 1.0
        (ln,) = [x for x in fe.tick() if f"name={fx.NAME} " in x]
        assert "checksum" in ln and "HARM" in ln.upper()
    finally:
        fe.reset_for_tests()


def test_the_on_line_names_lane_direction_and_rate(tmp_path):
    lane, *_ = _lane(tmp_path)
    s = lane.on_line()
    assert s.startswith("FORMHP-V100-LANE ON seat 2 tier 4") and "FEATURE-EFFECT v100-lane" in s
    assert "x16" in s and "Soll >= 12.0 GB/s" in s


# ---------------------------------------------------------------------------------------------------------------- review 1107 Auflagen
def test_a3_the_pushed_rows_are_checked_at_the_staging_before_any_commit_part(tmp_path):
    """review A3: a torn / foreign row dropped the process at the pair COMMIT's in-place landing (COMMIT-TORN). check_zone runs in the STAGING."""
    lane, blk, _c, _w, zone = _lane(tmp_path)
    _push(lane, blk, 5, [(0, 0, 7, 1), (1, 0, 8, 3)])
    lane.check_zone(2, 5, [0, 1], 0, [7, 8])  # sound rows: nothing happens
    zone[lane.stride + 300] ^= 0x33  # row 1 torn
    with pytest.raises(sc.LaneRefusedError, match="CHECKSUM MISMATCH"):
        lane.check_zone(2, 5, [0, 1], 0, [7, 8])
    assert lane.disabled
    lane2, blk2, _c2, _w2, _z2 = _lane(tmp_path)
    _push(lane2, blk2, 5, [(0, 0, 7, 1)])
    with pytest.raises(sc.LaneRefusedError, match="did not land"):
        lane2.check_zone(2, 6, [0], 0, [7])  # another job's header: a refusal, not a FormhpControlError that disables the cascade
    import inspect

    src = inspect.getsource(sc.CascadeSwapDriver._stage_up)
    assert src.index("check_zone") < src.index("job.dev_land.append((run[0][2]")  # before anything is queued for the commit


def test_a5_a_lane_refusal_drops_the_job_and_never_disables_the_cascade():
    d = sc.CascadeSwapDriver.__new__(sc.CascadeSwapDriver)
    d.job = sc._Job(id=3, programs=[], planned={}, link=0, deferred=0)
    d.state, d._in_commit, d.skips, d._cancel = d.STAGING_UP, False, {}, True
    assert sc.CascadeSwapDriver._lane_drop(d, sc.LaneRefusedError("seat 2 lane is off")) is True
    assert d.job is None and d.state == d.IDLE and d.skips["lane_drop"] == 1 and not d._cancel
    d.job = sc._Job(id=4, programs=[], planned={}, link=0, deferred=0)
    d.state = d.COMMITTING  # a COMMIT part is out: no clean way back -> the caller disables, by name
    assert sc.CascadeSwapDriver._lane_drop(d, sc.LaneRefusedError("x")) is False and d.job is not None
    import inspect

    assert "except LaneRefusedError as exc" in inspect.getsource(sc.CascadeSwapDriver.tick)
    assert issubclass(sc.LaneRefusedError, sc.FormhpControlError)


def test_a4_the_pair_land_gate_never_runs_inside_a_running_commit(monkeypatch):
    d = sc.CascadeSwapDriver.__new__(sc.CascadeSwapDriver)
    job = sc._Job(id=5, programs=[], planned={}, link=0, deferred=0)
    job.moves = [(0, 10, TIER_HOST, 2, T5, 6)]
    job.bdown = [(3, 0, 0, 10, TIER_HOST, 2)]
    d.job, d.external_seats, d.state, d.skips = job, frozenset({3}), d.COMMITTING, {"publish_busy": 0}
    job.commit_parts = [([0], [])]  # parts exist: the commit is running
    boom = lambda *a, **k: (_ for _ in ()).throw(AssertionError("gate ran inside a commit"))  # noqa: E731
    monkeypatch.setattr(sc.CascadeSwapDriver, "_send_land", boom)
    monkeypatch.setattr(sc.CascadeSwapDriver, "_nack_drop", boom)
    parts = []
    monkeypatch.setattr(sc.CascadeSwapDriver, "_commit_part", lambda self: parts.append(1))
    monkeypatch.setattr(sc.CascadeSwapDriver, "_run_held", staticmethod(lambda self: False))
    sc.CascadeSwapDriver._commit(d)
    assert parts == [1]


def test_a9_the_lane_rings_are_counted_apart_from_the_request_route(monkeypatch):
    """review A9: the lane's ring calls / fences must not feed FEATURE-EFFECT pf1-v100-flag (PF1_STATS)."""
    import ctypes

    import test_formhp_pf1_v100flag_1107 as pf1t

    cu, m = pf1t._MockCuda(), pf1t._Mapped(1 << 16)
    rw = {"kind": "bar1", "bdf": "0000:14:00.0", "bar1_offset": 0, "size": 1 << 16, "runs": 1}
    for k in vh.PF1_STATS:
        vh.PF1_STATS[k] = 0
        vh.LANE_PF_STATS[k] = 0
    r = vh.PeerBar1Mapping.map(rw, cuda=cu, mapper=lambda path, length, offset: m, stream=None, pf_sim=True, quiet=True)
    r.set_flag(0, 8, 7)
    assert vh.PF1_STATS["routes"] == 0 and vh.PF1_STATS["ring_flags"] == 0 and vh.LANE_PF_STATS["ring_flags"] == 1


def test_a9_the_up_rate_is_the_wire_rate_and_the_local_scatter_books_no_rate(tmp_path, monkeypatch):
    from flliper.srt import feature_effect as fe
    from flliper.srt import formhp_v100_lane_effect as fx

    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT", "1")
    t = {"now": 1000.0}
    monkeypatch.setattr(fe, "_clock", lambda: t["now"])
    fe.reset_for_tests()
    fe.tick()
    try:
        lane, blk, _c, _w, _z = _lane(tmp_path)
        _push(lane, blk, 5, [(0, 0, 7, 1)])
        lane.land_runs(2, 5, [([0], 0, [7], _block(4, seed=3), [0])])
        assert "up_gbps:x16" not in fe._FEATURES[fx.NAME].samples  # the local scatter booked halves / bytes, no GB/s
        lane.note_up_wire(1, 0.002)
        assert fe._FEATURES[fx.NAME].samples["up_gbps:x16"][0] == pytest.approx(lane.stride / 0.002 / 1e9)
    finally:
        fe.reset_for_tests()


def test_r3_a_real_ring_refusal_switches_the_lane_off_but_a_library_still_building_does_not(tmp_path):
    lane, blk, _c, win, _z = _lane(tmp_path)

    class _M(vl.ShmLaneMapping):
        def put_batch(self, *a, **k):
            return False

    lane.mapping = _M(win)
    with pytest.raises(sc.LaneRefusedError):
        lane.put_runs(2, 7, [(0, 0, 21, 2)], {0: blk})
    assert lane.disabled and sc._vlane(types.SimpleNamespace(vlanes={2: lane}), 2) is None  # no drop chain: the next plan takes the mailbox
    lane2, blk2, _c2, win2, _z2 = _lane(tmp_path)

    class _M2(_M):
        def _refusal_cause(self, kind):
            return "the cuda build of libformhp_pf is not loaded: it builds in the background"

    lane2.mapping = _M2(win2)
    with pytest.raises(sc.LaneRefusedError):
        lane2.put_runs(2, 7, [(0, 0, 21, 2)], {0: blk2})
    assert not lane2.disabled


def test_r1_the_idle_tick_and_every_disable_caller_drop_a_lane_refusal_not_the_cascade():
    import inspect

    src = inspect.getsource(sc.CascadeSwapDriver.scheduler_idle_tick) if hasattr(sc.CascadeSwapDriver, "scheduler_idle_tick") else inspect.getsource(sc)
    idle = inspect.getsource(sc.CascadeSwapDriver.idle_tick) if hasattr(sc.CascadeSwapDriver, "idle_tick") else src
    assert "except LaneRefusedError as exc:  # formhp-v100-directlane-1107 (re-review R1)" in open(sc.__file__).read()
    d = sc.CascadeSwapDriver.__new__(sc.CascadeSwapDriver)
    d.job = sc._Job(id=9, programs=[], planned={}, link=0, deferred=0)
    d.state, d._in_commit, d.skips, d._cancel, d.disabled = d.STAGING_UP, False, {}, False, None
    d._oom_recover = lambda exc: False
    sc.CascadeSwapDriver._disable(d, sc.LaneRefusedError("seat 2 lane is off"))
    assert d.disabled is None and d.job is None and d.skips["lane_drop"] == 1  # _disable itself drops a lane refusal
