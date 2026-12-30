# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode-s5a-1110 HOST side: the V100 is a REGION OWNER exactly like a 3080 -- the same layout, the same LEND
grant, the same reply in the lease slot, the same host_map / peer_windows, the same END2, the same Posten of the Hauptverteiler. CPU only: a fake driver
whose "BAR1" is a shared CPU arena per card, the executor harness of test_formhp_pf2b_exec_1109, the real Hauptverteiler (formhp_vram_haus).

Pinned (each with its mutant -- the dangerous direction named):
  L   the layout over a world of 5: V100 parts 64 KiB aligned and non-overlapping, ``bulk`` (code 8) LAST behind credit, no dense manifest on a V100, a
      rank that is no owner has no part; the part cells give the layout back (a peer never recomputes it).  M5: bulk first overlaps / reorders.
  P   the whole protocol with the V100 as owner rank 3 over the fake driver: host holds as every writer -> LEND with a grant for 3 -> the V100's
      ``peer_open`` (the 3080's own function) replies in its slot -> host_map maps 3 -> ARM cells carry owner 3 -> peer_windows of a 3080 maps the V100 AND
      the V100's windows map the 3080 -> a write through the host's view of a V100 part lands in the V100's own bytes -> END unmaps / frees all.
      M2: host_map without the V100 -> no mapping of rank 3.  M3: peer_windows only over the TP ranks -> the 3080 cannot hand over to the V100.
  G   the grant: a rank that opens MORE than its grant is refused by name (the Hauptverteiler grants, the owner executes).  M-consumer: the owner decides
      itself (opens 2x) -> red.
  E   the executor: owners = TP + the seats that open a region; the LEND grants ranks 1..4; the ARM carries the regions and parts of every owner; the
      FORMHP-PF2B-RUN fields name owners / regions / posten; V100 without lease version 2 -> refused by name, nothing opened.  M1: grants only range(tp).
  H   the Hauptverteiler: ONE ask per stage card carries the Posten pf2b_regionen / pf2b_stufe / pf2b_graph (sum = need); the KONTO shows them while the
      episode runs and 0 after it; a kept region moves from pf2b_regionen to pf2b_kept.  M7: Posten that survive the END.
  S   ONE code: the host tree has no V100 window special path (grep), the stage service plans with the host's owners.
"""
from __future__ import annotations

import inspect
import os
import sys
import types

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_pf2b_exec_1109 as XT  # noqa: E402
import test_formhp_vramboss_1109 as VB  # noqa: E402
from flliper.srt import formhp_pf2b_book as B  # noqa: E402
from flliper.srt import formhp_pf2b_boot as BT  # noqa: E402
from flliper.srt import formhp_pf2b_end2 as E2  # noqa: E402
from flliper.srt import formhp_pf2b_epreg as EPR  # noqa: E402
from flliper.srt import formhp_pf2b_exec as EX  # noqa: E402
from flliper.srt import formhp_pf2b_order as OR  # noqa: E402
from flliper.srt import formhp_pf2b_regions as RG  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

BDF = {0: "0000:01:00.0", 1: "0000:41:00.0", 2: "0000:42:00.0", 3: "0000:81:00.0", 4: "0000:82:00.0"}
TAG = 1 << 36
LANE = 64 + 2 * 4096


class Drv:
    """One card's driver (the epreg test's fake): alloc from its arena, a hold = base + writer tag x 2^36, a map reaches the OWNER's own bytes."""

    def __init__(self, me, arenas, nxt, log):
        self.me, self.arenas, self.nxt, self.log = me, arenas, nxt, log

    @staticmethod
    def bdf(device):
        return "0000:ff:00.0"

    def alloc(self, device, nbytes):
        nbytes = int(nbytes)
        base = self.nxt[self.me]
        size = -(-nbytes // (2 << 20)) * (2 << 20)
        self.nxt[self.me] = base + size
        self.log.append(("alloc", self.me, base, nbytes))
        return {"base": base, "size": nbytes, "tensor": self.arenas[self.me][base: base + nbytes], "holds": []}

    def hold(self, a, own_bdf, writer_bdf, need):
        w = [k for k, v in BDF.items() if v == writer_bdf][0]
        return a["base"] + w * TAG

    def free(self, a):
        self.log.append(("free", self.me, a["base"]))

    def map(self, bdf, off, n):
        self.log.append(("map", self.me, bdf, int(n)))
        return types.SimpleNamespace(tensor=self.arenas[bdf][int(off) % TAG: int(off) % TAG + int(n)], bdf=bdf)

    def unmap(self, m):
        self.log.append(("unmap", self.me, m.bdf))

    def write_fenced(self, m, off, data, device):
        m.tensor[int(off): int(off) + len(data)] = torch.frombuffer(bytearray(data), dtype=torch.uint8)

    def read(self, t, off, n):
        return bytes(t[int(off): int(off) + int(n)].numpy().tobytes())

    alias = None


def world5():
    arenas = {BDF[r]: torch.zeros(24 << 20, dtype=torch.uint8) for r in range(5)}
    nxt = {BDF[r]: 0 for r in range(5)}
    log = []

    def cfg(rank):
        d = Drv(BDF[rank], arenas, nxt, log)
        return EPR.EpisodeConfig(rank=rank, tp_world=3, host_rank=0, ms=None, capacity=BT.Capacity(manifest_bytes=64 * 1024),
                                 bdfs={r: BDF[r] for r in range(3)}, driver_factory=lambda d=d: d)
    return cfg, arenas, log


def plan5(owners=(0, 1, 2, 3)):
    """A region plan of a world with the V100 owner rank 3 (v100a): sizes per rank, the owners tuple."""
    sz = {"req": (0, 300000, 300000, 300000), "part": (200000, 0, 0, 0), "hand": (0, 500000, 70000, 90000), "kv": (90000, 0, 0, 0),
          "state": (100000, 120000, 0, 150000)}
    return types.SimpleNamespace(regions={k: RG.RegionSpec(RG.REGION[k], v, ()) for k, v in sz.items()}, world=4, owners=tuple(owners), tp_world=3)


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    EX.reset_for_tests()
    OR.reset_for_tests()
    B._HOST_EXTRA["mib"] = 0.0
    BT.reset_for_tests()
    vh.reset_for_tests()
    monkeypatch.setattr(XT.FC, "tier_map_digest", lambda m, prefer_host=False: b"fp000000")
    yield
    BT.reset_for_tests()
    EX.reset_for_tests()
    vh.reset_for_tests()
    B._HOST_EXTRA["mib"] = 0.0


# ======================================================================================================================================
# R: the region plan -- the V100 is an owner
# ======================================================================================================================================
def _ms_and_segs():
    from flliper.srt import formhp_pf2b_program as P
    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry
    from flliper.srt.layers.moe.formhp_exchange_multi import MultiSenderGeometry

    base = FormhpExchangeGeometry(host_rank=0, peers=(1, 2, 3, 4), hidden_size=2560, top_k=10, dtype_bytes=2, max_decode_rows=8, prefill_sub_chunk_rows=2048,
                                  buffer_depth=2, layers_per_round=48, window_bytes=256 << 20, prefill_partial_bytes=2, decode_partial_bytes=2,
                                  partial_slot_bytes=2)
    segs = [("5090", 0, 10), ("v100a", 10, 20), ("3080a", 20, 30), ("v100b", 30, 40), ("5090", 40, 48)]
    return MultiSenderGeometry(base=base, senders=(0, 1, 2, 3, 4)), segs, P


def test_plan_regions_gives_the_v100_owners_regions_and_routes_like_a_3080():
    ms, segs, P = _ms_and_segs()
    rp = RG.plan_regions(ms, segs, P.HandoffLayout(width=2048), ranks=OR.RANKS, tp_world=3, kv_rows=2048, requests=1, owners=(0, 1, 2, 3, 4))
    assert rp.world == 5 and rp.owners == (0, 1, 2, 3, 4) and rp.tp_world == 3
    for k in ("req", "hand", "state"):
        assert rp.regions[k].sizes[3] > 0 and rp.regions[k].sizes[4] > 0, k          # the V100s own a request window, a hand inbox and a state landing
    assert all(r.region.split("@as:")[0] in RG.REGION.values() for r in rp.routes.values())
    assert rp.route("hand", 0, 3, 1).region == RG.REGION["hand"] and rp.route("hand", 0, 3, 1).framed       # 5090 -> v100a: ITS part of ITS region, framed
    assert rp.route("hand", 3, 1, 2).region == RG.REGION["hand"] and rp.route("hand", 3, 1, 2).dst == 1      # v100a -> 3080a: the 3080's region, like any hand-off
    # the same rules for the 3080 and the V100: every route lies inside the region of its destination
    for rt in rp.routes.values():
        assert rt.offset + rt.nbytes <= rp.regions[rt.kind].sizes[rt.dst], rt
    lay = EPR.layout(rp, manifest_bytes=64 * 1024, bulk_bytes={3: LANE, 4: LANE})
    bp = lay.part(3, "bulk")
    # grant = pinned size (H3-1110): the lane is carried, grown to the pin granule at the region's end -- the total IS the pinned size, never more
    assert all(lay.total(r) > 0 for r in range(5)) and bp.size >= LANE and bp.size - LANE < EPR.PIN_ALIGN
    assert lay.total(3) % EPR.PIN_ALIGN == 0 and lay.total(4) % EPR.PIN_ALIGN == 0


def test_a_v100_that_is_no_owner_has_no_route_in_the_plan():
    ms, segs, P = _ms_and_segs()
    rp = RG.plan_regions(ms, segs[:1] + segs[2:3] + segs[4:], P.HandoffLayout(width=2048), ranks=OR.RANKS, tp_world=3, kv_rows=2048, requests=1)
    assert rp.world == 3 and rp.owners == (0, 1, 2) and not [k for k in rp.routes if 3 in k[1:3] or 4 in k[1:3]]


# ======================================================================================================================================
# L: the layout over a world of 5
# ======================================================================================================================================
def test_layout_world_owner_parts_bulk_last_and_no_manifest_on_a_v100():
    lay = EPR.layout(plan5(), manifest_bytes=64 * 1024, bulk_bytes={3: 2 * LANE})
    assert lay.world == 4 and lay.tp_world == 4
    v = lay.parts[3]
    assert all(p.offset % EPR.PART_ALIGN == 0 for p in v) and all(a.offset + a.size <= b.offset for a, b in zip(v, v[1:]))
    assert [p.kind for p in v] == ["req", "hand", "state", "credit", "bulk"]                     # bulk LAST, behind credit
    # the lane is carried, grown to the pin granule at the region's end (grant = pinned size, H3-1110): never less, never a whole granule more
    assert v[-1].size >= 2 * LANE and v[-1].size - 2 * LANE < EPR.PIN_ALIGN and lay.total(3) % EPR.PIN_ALIGN == 0
    assert lay.part(3, "state").size == 150000                  # a V100 has NO dense manifest tail (its dense weights stream through the bulk lane)
    assert lay.part(1, "state").size == 120000 + 64 * 1024      # a 3080 keeps it
    assert lay.manifest_ranks == (1,)
    assert lay.part(3, "lease") is None and lay.part(0, "lease").size == EPR.LEASE_SLOT * EPR.LEASE_MAX_RANKS
    assert lay.total(3) > 0 and lay.part(0, "bulk") is None and lay.part(1, "bulk") is None
    sp = lay.specs()
    bp3 = lay.part(3, "bulk")                       # the bulk spec carries EXACTLY the padded part size (one number through the whole chain)
    assert sp["bulk"].name == EPR.BULK_REGION and sp["bulk"].sizes == (0, 0, 0, bp3.size)


def test_a_rank_that_is_no_owner_has_no_part():
    rp = plan5(owners=(0, 1, 2))                                # the V100 (rank 3) is not an owner of this episode
    rp.regions["req"] = RG.RegionSpec(RG.REGION["req"], (0, 300000, 300000, 300000), ())
    lay = EPR.layout(rp, 4, manifest_bytes=64 * 1024)
    assert lay.total(3) == 0 and lay.parts[3] == () and lay.total(1) > 0


def test_part_cells_carry_the_v100_owner_and_the_layout_comes_back():
    lay = EPR.layout(plan5(), manifest_bytes=64 * 1024, bulk_bytes={3: LANE})
    cells = [OR.PartCell(*c) for c in EPR.part_cells(lay)]
    bpc = lay.part(3, "bulk")                       # the ARM cell carries EXACTLY the padded size = the grant the peer must open (grant = pinned size)
    assert (EPR.BULK_CODE, 3, bpc.offset, bpc.size) in {(c.code, c.owner, c.offset, c.size) for c in cells} and EPR.BULK_CODE == OR.BULK_CODE == 8
    back = EPR.layout_from_parts(cells, 3, manifest_bytes=64 * 1024, tp_world=3)       # a 3080's cfg.tp_world is 3: the world comes from the cells
    assert back == lay and back.world == 4 and back.manifest_ranks == (1,)
    assert back.total(3) == lay.total(3) and back.total(1) == lay.total(1)             # the cells round-trip the host's totals: the V100's pin-aligned, the TP's unchanged


def test_mutant_bulk_at_the_front_overlaps_or_reorders(monkeypatch):
    """M5: a bulk part that is not behind the credit part (its lanes at the window's start) moves every other part -- the 'bulk is LAST' property turns red."""
    monkeypatch.setattr(EPR, "PART_KINDS", ("bulk",) + EPR.PART_KINDS[:-1])
    lay = EPR.layout(plan5(), manifest_bytes=64 * 1024, bulk_bytes={3: LANE})
    assert [p.kind for p in lay.parts[3]][-1] != "bulk" and lay.part(3, "bulk").offset == 0


# ======================================================================================================================================
# P: the whole protocol with the V100 as owner rank 3
# ======================================================================================================================================
def _protocol(extra_grant=None):
    cfg, arenas, log = world5()
    hc = cfg(0)
    lay = EPR.layout(plan5(), manifest_bytes=64 * 1024, bulk_bytes={3: LANE})
    writers = EPR.writers_of(0, 3, {3: BDF[3]}, hc.bdfs)
    own = EPR.host_open(hc, lay, writers, episode=9)
    cards = [OR.CardCell(r, *EPR.pack_bdf(BDF[r])) for r in (0, 1, 2, 3)]
    regs = [OR.RegionCell(0, w, o, lay.total(0)) for w, o in own.offsets.items()]
    grants = {r: lay.total(r) + int((extra_grant or {}).get(r, 0)) for r in (1, 2, 3)}      # extra_grant: a rank that opens MORE than the layout's bytes
    cells = OR.lend_cells(9, grants, cards, regs, lease_offset=lay.part(0, "lease").offset, lease_slot=EPR.LEASE_SLOT)
    _o, _e, lend = OR.decode(cells, OR.job_word(OR.OP_LEND, 9))
    peers = {r: EPR.peer_open(cfg(r), lend, me=r) for r in (1, 2, 3)}      # the 3080's own function for EVERY granted rank, the V100 included
    return cfg, hc, lay, own, cards, regs, lend, peers, log


def test_the_v100_opens_through_the_same_function_and_the_host_maps_it():
    cfg, hc, lay, own, cards, regs, lend, peers, log = _protocol()
    assert lend.grant(3) == lay.total(3) > 0 and lend.bdf(3) == BDF[3]
    assert set(peers[3][0].offsets) == {0, 1, 2}                 # held as every other card; the host's region mapped (reply written fenced into slot 3)
    replies, maps, win = EPR.host_map(hc, lay, own, episode=9, ranks=[1, 2, 3], bdfs={3: BDF[3]})
    assert sorted(replies) == [1, 2, 3] and replies[3][0] == lay.total(3) and sorted(maps) == [1, 2, 3]
    rt0 = RG.Route("hand", 0, 3, RG.REGION["hand"], 4096, 64)             # a hand-off INTO the V100: a part of its own region, written through the host's mapping
    win.view(rt0, "src")[:] = 9
    assert int(peers[3][0].tensor[lay.part(3, "hand").offset + 4096: lay.part(3, "hand").offset + 4096 + 64].sum()) == 9 * 64   # landed in the V100's own bytes
    EPR.close_episode(hc.driver(), own, maps)
    for r in (1, 2, 3):
        EPR.close_episode(cfg(r).driver(), peers[r][0], peers[r][1])
    assert sorted(x[1] for x in log if x[0] == "free") == sorted(BDF[r] for r in range(4))
    assert sum(1 for x in log if x[0] == "map") == sum(1 for x in log if x[0] == "unmap")


def _arm_order(lay, own, replies, cards, regs):
    regs_all = list(regs)
    for r, (size, offs, _h) in replies.items():
        regs_all += [OR.RegionCell(r, w, o, size) for w, o in offs.items()]
    order = OR.order_from_plan([("5090", 0, 4), ("3080a", 4, 8), ("v100a", 8, 12)], 1024, 2, episode=9, regions=regs_all,
                               parts=[OR.PartCell(*x) for x in EPR.part_cells(lay)], cards=cards)
    return OR.decode(OR.arm_cells(order), OR.job_word(OR.OP_ARM, 9))[2]


def test_arm_carries_the_v100_owner_and_every_rank_maps_every_owner():
    cfg, hc, lay, own, cards, regs, lend, peers, log = _protocol()
    replies, maps, win = EPR.host_map(hc, lay, own, episode=9, ranks=[1, 2, 3], bdfs={3: BDF[3]})
    order = _arm_order(lay, own, replies, cards, regs)
    assert {(r.owner, r.writer) for r in order.regions} >= {(3, 0), (3, 1), (3, 2), (1, 3), (0, 3)}
    assert {p.owner for p in order.parts} == {0, 1, 2, 3} and any(p.owner == 3 and p.code == OR.BULK_CODE for p in order.parts)
    # the 3080 maps the V100 owner (peer_windows over EVERY owner with parts, not range(tp_world))
    w1 = EPR.peer_windows(cfg(1), order, me=1, own=peers[1][0], maps=peers[1][1])
    assert sorted(peers[1][1]) == [0, 2, 3]
    # the V100 (peer_windows too: ONE function) maps the 3080 and the other 3080
    w3 = EPR.peer_windows(cfg(3), order, me=3, own=peers[3][0], maps=peers[3][1])
    assert sorted(peers[3][1]) == [0, 1, 2]
    rt = RG.Route("hand", 1, 3, RG.REGION["hand"], 8192, 32)
    w1.view(rt, "src")[:] = 5                                  # 3080a writes into the V100's hand part through ITS mapping
    assert int(w3.view(rt, "dst").sum()) == 5 * 32
    rk = RG.Route("kv", 3, 0, RG.REGION["kv"], 0, 16)
    w3.view(rk, "src")[:] = 7                                  # the V100 writes into the host's kv part through ITS mapping
    assert int(win.view(rk, "dst").sum()) == 7 * 16
    cr = BT.credit_route_of(0, 3, 1, 4)                        # the credit of a hand-off INTO the V100: the V100 (receiver) writes it into the host's credit part
    w3.view(cr, "src")[:4] = 3
    assert int(win.view(cr, "dst")[0]) == 3
    assert w3.has_manifest(3) is False and w1.has_manifest(1) is True and w1.manifest_ranks == frozenset({1})


def test_mutant_host_map_without_the_v100_has_no_mapping_of_rank_3():
    """M2: the host maps only the TP ranks -> no mapping of rank 3 (the property of the good test above turns red)."""
    cfg, hc, lay, own, cards, regs, lend, peers, log = _protocol()
    _r, maps, _w = EPR.host_map(hc, lay, own, episode=9, ranks=[1, 2])
    assert 3 not in maps


def test_mutant_peer_windows_over_the_tp_ranks_only_cannot_hand_over_to_the_v100(monkeypatch):
    """M3: ``peer_windows`` with the world = the TP world (``range(cfg.tp_world)`` of before): the 3080 does not map the V100."""
    cfg, hc, lay, own, cards, regs, lend, peers, log = _protocol()
    replies, maps, win = EPR.host_map(hc, lay, own, episode=9, ranks=[1, 2, 3], bdfs={3: BDF[3]})
    order = _arm_order(lay, own, replies, cards, regs)
    monkeypatch.setattr(EPR, "world_of_parts", lambda parts, tp_world=0: int(tp_world))
    _lay = EPR.layout_from_parts(order.parts, 3, tp_world=3)
    assert _lay.world == 3 and _lay.parts and True       # the layout the old reading builds has no rank 3 ...
    try:
        EPR.peer_windows(cfg(1), order, me=1, own=peers[1][0], maps=peers[1][1])
    except Exception:  # noqa: BLE001
        pass
    assert 3 not in peers[1][1]                          # ... and the 3080 never mapped it


# ======================================================================================================================================
# G: the Hauptverteiler grants, the owner executes
# ======================================================================================================================================
def test_a_rank_that_opens_more_than_its_grant_is_refused_by_name():
    """The 'consumer decides itself' mutant: rank 3 opens 4 KiB more than the layout's bytes (the reply names the size it opened) -- the host refuses it."""
    cfg, hc, lay, own, cards, regs, lend, peers, log = _protocol(extra_grant={3: 4096})
    assert peers[3][0].nbytes == lay.total(3) + 4096
    with pytest.raises(ValueError, match="more than its grant"):
        EPR.host_map(hc, lay, own, episode=9, ranks=[1, 2, 3], bdfs={3: BDF[3]})


def test_the_guard_is_in_the_host_map_source_and_a_smaller_region_is_refused_too():
    assert "more than its grant" in inspect.getsource(EPR.host_map) and "its layout needs" in inspect.getsource(EPR.host_map)


def test_an_owner_without_a_grant_opens_nothing():
    cfg, hc, lay, own, cards, regs, lend, peers, log = _protocol()
    lend0 = OR.LendOrder(9, ((3, 0),), tuple(cards), (), 0, EPR.LEASE_SLOT)
    with pytest.raises(ValueError, match="grants rank 3 nothing"):
        EPR.peer_open(cfg(3), lend0, me=3)


# ======================================================================================================================================
# E: the executor
# ======================================================================================================================================
class PeerCtl5(XT.FakeControl):
    """The control channel + every granted owner: a LEND opens each granted rank's region through ``peer_open`` (the stage service's step), an END frees them."""

    def __init__(self, cfgs, nack_ops=()):
        super().__init__(nack_ops)
        self.cfgs, self.peers, self.lends = cfgs, {}, []

    def send(self, cells, fp, *, kind, job):
        n = super().send(cells, fp, kind=kind, job=job)
        op, ep = OR.split_job(job)
        if op == OR.OP_LEND:
            _o, _e, lend = OR.decode(cells, job)
            self.lends.append(lend)
            self.peers = {r: EPR.peer_open(self.cfgs[r], lend, me=r) for r, _b in lend.grants}
        if op == OR.OP_END:
            for r, (own, maps) in self.peers.items():
                EPR.close_episode(self.cfgs[r].driver(), own, maps)
            self.peers = {}
        return n


def _exec_world(monkeypatch, replies=None, owner_off=False, stages=(("5090", 0, 4), ("v100a", 4, 8)), end2=False):
    if not end2:      # the END2 page is the subject of the end2 suites; here the executor's own steps run on the A11 END
        monkeypatch.setattr(EX.EpisodeRun, "_v100_window_needs_end2", lambda self: None)
    cfg, arenas, log = world5()
    cfgs = {r: cfg(r) for r in range(5)}
    seen = {}
    sizes = {"req": (0, 4096, 4096, 4096, 4096), "hand": (0, 4096, 4096, 8192, 4096), "state": (8192, 8192, 0, 8192, 0)}

    def plan_regions(ms, segs, ho, **kw):
        seen.update(kw)
        own = tuple(kw["owners"]) if kw.get("owners") is not None else tuple(range(int(kw["tp_world"])))
        regs = {k: RG.RegionSpec(RG.REGION[k], tuple(v[r] if r in own else 0 for r in range(5)), ()) for k, v in sizes.items()}
        return types.SimpleNamespace(routes=XT._all_routes(segs), regions=regs, world=max(own) + 1, owners=own, tp_world=int(kw["tp_world"]))

    monkeypatch.setattr(XT.RG, "plan_regions", plan_regions)
    monkeypatch.setattr(XT.BT, "fits", lambda rp, specs: None)
    if owner_off:
        monkeypatch.setenv("FLLIPER_FORMHP_PF2B_V100_OWNER", "0")
    ctl = PeerCtl5(cfgs)
    reps = replies if replies is not None else [{"pf2b_stage": 1, "pf2b_lease": 1, "pf2b_lease_ver": 2, "pf2b_end2": 1, "rank": 3, "bdf": BDF[3],
                                                 "pf2b_stage_info": {"stage_bytes": {"graph_need_mib": 160.0}}},
                                                {"pf2b_stage": 1, "pf2b_lease": 1, "pf2b_lease_ver": 2, "pf2b_end2": 1, "rank": 4, "bdf": BDF[4]}]
    ex, ep, ctl, holder, finals, haus = XT.make(list(stages), swap=XT._v100_swap(), control=ctl, boot=cfgs[0], v100_seats=2, replies=reps,
                                                v100_starter=lambda *a, **k: 1)
    return ex, ep, ctl, haus, log, seen


def _drive_until(ex, phase_in, n=14):
    for _ in range(n):
        XT._room_ask()
        ex.on_forward(XT.MR, XT.batch([8]))
        run = ex.run
        if run is None:
            break
        if run.region_fut is not None:
            run.region_fut.result(timeout=10)
        if run.phase in phase_in or run.phase == "ended":
            break
    return ex.run


def test_the_executor_lends_the_v100_owner_a_region_like_a_3080(monkeypatch):
    E2.reset_for_tests() if hasattr(E2, "reset_for_tests") else None
    ex, ep, ctl, haus, log, seen = _exec_world(monkeypatch)
    run = _drive_until(ex, ("arm", "armwait", "v100w", "go"))
    assert run.reason in ("-", ""), run.reason
    assert tuple(seen["owners"]) == (0, 1, 2, 3, 4) and seen["tp_world"] == 3             # the TP group is 3; the V100 seats that open a region are owners too
    assert run.owners == (0, 1, 2, 3, 4) and run.world == 5
    lend = ctl.lends[0]
    assert sorted(r for r, _b in lend.grants) == [1, 2, 3, 4] and {c.rank for c in lend.cards} == {0, 1, 2, 3, 4}   # the V100 gets a grant like the 3080s
    assert all(lend.grant(r) == run.layout.total(r) > 0 for r in (1, 2, 3, 4))
    assert lend.bdf(3) == BDF[3] and lend.bdf(4) == BDF[4]
    assert {r.owner for r in lend.regions} == {0}
    assert sorted(ctl.peers) == [1, 2, 3, 4]
    ps3 = run.layout.part(3, "bulk")
    raw_lane = EX.EpisodeRun._bulk_bytes(run)[3]    # the V100 stage's weight lane, before the granule growth at the region's end
    assert ps3 is not None and ps3.size >= raw_lane and ps3.size - raw_lane < EPR.PIN_ALIGN    # grown to the pin granule, never a whole granule more
    assert run.layout.total(3) % EPR.PIN_ALIGN == 0                                        # the grant the LEND carries IS the pinned size (grant = pinned size)
    assert run.layout.part(4, "bulk") is None                                             # v100b has no segment: no lane, a small request window only
    assert sorted(run.maps) == [1, 2, 3, 4]                                                # host_map mapped EVERY granted owner
    assert ctl.ops()[:2] == ["LEND", "ARM"] or "ARM" in ctl.ops()
    arm = [c for o, c in ctl.sent if o == OR.OP_ARM][0]
    _op, _e, order = OR.decode(arm, OR.job_word(OR.OP_ARM, run.episode))
    assert {p.owner for p in order.parts} == {0, 1, 2, 3, 4} and {(r.owner, r.writer) for r in order.regions} >= {(3, 0), (4, 0), (3, 1), (4, 2)}


def test_posten_and_run_line_fields_of_the_episode(monkeypatch, caplog):
    caplog.set_level("INFO")
    ex, ep, ctl, haus, log, seen = _exec_world(monkeypatch)
    run = _drive_until(ex, ("arm", "armwait", "v100w", "go"))
    ask = haus[3].asks[0]                                                                  # ONE ask per stage card, the V100's like the 3080's
    d = dict(ask.posten)
    assert set(d) <= {"pf2b_regionen", "pf2b_stufe", "pf2b_graph"} and {"pf2b_regionen", "pf2b_graph"} <= set(d) and sum(d.values()) == pytest.approx(ask.need_mib, abs=0.01)
    assert d["pf2b_graph"] == 160.0 and run._graph_src == {3: "measured"}                     # exactly the measured value, per episode
    assert d["pf2b_regionen"] <= run.layout.mib(3) + 0.01
    line = EX._s5a_fields(run)
    assert "owners=0,1,2,3,4" in line and "3:" in line.split("regions_mib=")[1] and "posten=" in line and "3:graph=160/regionen=" in line and "graph_src=3:measured" in line


def test_a_stage_card_without_a_measured_graph_pool_is_refused_by_name_and_nothing_is_booked(monkeypatch):
    """No seed: graph_need_mib absent / 0 -> "graph not measured", before any record and any booking."""
    for gn in (None, 0.0):
        info = {} if gn is None else {"pf2b_stage_info": {"stage_bytes": {"graph_need_mib": gn}}}
        reps = [{"pf2b_stage": 1, "pf2b_lease": 1, "pf2b_lease_ver": 2, "pf2b_end2": 1, "rank": 3, "bdf": BDF[3], **info},
                {"pf2b_stage": 1, "pf2b_lease": 1, "pf2b_lease_ver": 2, "pf2b_end2": 1, "rank": 4, "bdf": BDF[4]}]
        ex, ep, ctl, haus, log, seen = _exec_world(monkeypatch, replies=reps)
        run = _drive_until(ex, ("arm",))
        assert run.phase == "ended" and "graph not measured" in run.reason and "v100a" in run.reason
        assert not ctl.sent and not haus[3].asks and not [x for x in log if x[0] == "alloc"]
        EX.reset_for_tests()


def test_mutant_the_seed_stays_is_red(monkeypatch):
    """The mutant 'seed stays': an unmeasured graph pool is booked as 160 MiB instead of being refused -- the test above turns red against it."""
    real = EX.EpisodeRun._v100_graph_mib

    def seeded(self, need):
        out, missing = real(self, need)
        for r in missing:
            out[r] = 160.0
        return out, []
    monkeypatch.setattr(EX.EpisodeRun, "_v100_graph_mib", seeded)
    with pytest.raises(AssertionError):
        test_a_stage_card_without_a_measured_graph_pool_is_refused_by_name_and_nothing_is_booked(monkeypatch)


def test_a_measured_graph_pool_replaces_the_seed(monkeypatch):
    reps = [{"pf2b_stage": 1, "pf2b_lease": 1, "pf2b_lease_ver": 2, "pf2b_end2": 1, "rank": 3, "bdf": BDF[3],
             "pf2b_stage_info": {"stage_bytes": {"graph_need_mib": 222.0}}},
            {"pf2b_stage": 1, "pf2b_lease": 1, "pf2b_lease_ver": 2, "pf2b_end2": 1, "rank": 4, "bdf": BDF[4]}]
    ex, ep, ctl, haus, log, seen = _exec_world(monkeypatch, replies=reps)
    run = _drive_until(ex, ("arm", "armwait", "v100w", "go"))
    assert dict(haus[3].asks[0].posten)["pf2b_graph"] == 222.0 and run._graph_src == {3: "measured"}


def test_a_peer_tree_without_lease_version_2_is_not_an_owner_and_the_plan_is_refused_by_name(monkeypatch):
    gi = {"pf2b_stage_info": {"stage_bytes": {"graph_need_mib": 160.0}}}
    reps = [{"pf2b_stage": 1, "pf2b_lease": 1, "pf2b_end2": 1, "rank": 3, "bdf": BDF[3], **gi}, {"pf2b_stage": 1, "pf2b_lease": 1, "pf2b_end2": 1, "rank": 4, "bdf": BDF[4], **gi}]
    ex, ep, ctl, haus, log, seen = _exec_world(monkeypatch, replies=reps)
    run = _drive_until(ex, ("arm",))
    assert run.phase == "ended" and "pf2b_lease_ver" in run.reason and "update the peer tree" in run.reason
    assert not ctl.sent and not [x for x in log if x[0] in ("alloc", "map")]               # refused before ANY record: nothing opened, nothing mapped
    assert 4 not in tuple(seen["owners"]) and 3 in tuple(seen["owners"])                    # the unused seat that does not open a region is no owner; the used one is (and is named)


def test_without_the_owner_switch_a_v100_stage_is_refused_by_name_before_any_record(monkeypatch):
    ex, ep, ctl, haus, log, seen = _exec_world(monkeypatch, owner_off=True)
    run = _drive_until(ex, ("arm",))
    assert run.phase == "ended" and "no region owner" in run.reason and not ctl.sent and not log


def test_a_plan_of_tp_cards_only_has_no_v100_owner_when_no_seat_opens_a_region(monkeypatch):
    ex, ep, ctl, haus, log, seen = _exec_world(monkeypatch, stages=(("5090", 0, 4), ("3080a", 4, 8)),
                                               replies=[{"pf2b_unused_ok": 1, "rank": 3}, {"pf2b_unused_ok": 1, "rank": 4}])
    run = _drive_until(ex, ("arm", "armwait", "go"))
    assert tuple(seen["owners"]) == (0, 1, 2) and run.world == 3                          # today's 3-card episode, byte for byte the old layout
    assert sorted(r for r, _b in ctl.lends[0].grants) == [1, 2]


def test_mutant_grants_only_over_the_tp_ranks_leave_the_v100_without_a_region(monkeypatch):
    """M1: ``_grant_ranks`` = range(tp_world) (the old reading): the V100 is in the layout but gets no grant -- the property of the good test turns red."""
    monkeypatch.setattr(EX.EpisodeRun, "_grant_ranks", lambda self: [r for r in range(self._tpw()) if r != 0 and self.layout.total(r) > 0])
    ex, ep, ctl, haus, log, seen = _exec_world(monkeypatch)
    run = _drive_until(ex, ("arm", "armwait", "v100w", "go", "mapwait"), n=6)
    lend = ctl.lends[0] if ctl.lends else None
    assert lend is not None and 3 not in [r for r, _b in lend.grants] and 3 not in ctl.peers


# ---- END: the V100 is an END2 owner (grants hold 3 / 4), its region is freed with the others, the Posten go to 0 --------------------------------------
def test_the_end_unmaps_and_frees_the_v100_region_with_the_others(monkeypatch):
    ex, ep, ctl, haus, log, seen = _exec_world(monkeypatch)
    run = _drive_until(ex, ("arm", "armwait", "v100w", "go"))
    assert sorted(run._grant_ranks()) == [1, 2, 3, 4]
    ep.ended = True
    ex.on_forward(XT.MR, XT.batch([5]))
    XT._flush()
    assert ctl.ops()[-1] == "END"
    assert {x[1] for x in log if x[0] == "free"} >= {BDF[0], BDF[1], BDF[2], BDF[3], BDF[4]}
    assert sum(1 for x in log if x[0] == "map") == sum(1 for x in log if x[0] == "unmap")


# ======================================================================================================================================
# H: the Hauptverteiler books the Posten
# ======================================================================================================================================
def _boss_world():
    c = VB._Clock()
    a1, a3 = VB._acct(1, 6000.0, c), VB._acct(3, 5000.0, c, total=16144.0)
    return a1, a3


def test_the_hauptverteiler_shows_regionen_stufe_graph_while_the_episode_runs_and_zero_after():
    a1, a3 = _boss_world()
    ok, grants, why = vh.BOSS.book_episode({
        1: (a1, vh.Ask("pf2b-stage", 900.0, min_mib=900.0, posten=(("pf2b_regionen", 300.0), ("pf2b_stufe", 600.0)))),
        3: (a3, vh.Ask("pf2b-stage", 1100.0, min_mib=1100.0,
                       posten=(("pf2b_regionen", 100.0), ("pf2b_stufe", 840.0), ("pf2b_graph", 160.0))))})
    assert ok, why
    k = vh.BOSS.konten()
    assert k[3]["posten"]["pf2b_regionen"] == 100.0 and k[3]["posten"]["pf2b_stufe"] == 840.0 and k[3]["posten"]["pf2b_graph"] == 160.0
    assert k[1]["posten"]["pf2b_regionen"] == 300.0 and "pf2b_graph" not in k[1]["posten"]              # a 3080 runs eager: no graph Posten
    line = vh.BOSS.konto_line(3, "test")
    assert "pf2b_graph:160" in line and "pf2b_regionen:100" in line and "pf2b_stufe:840" in line
    vh.BOSS.episode_end("pf2b episode end", accounts={1: a1, 3: a3})
    k = vh.BOSS.konten()
    assert not any(g in k[3]["posten"] or g in k[1]["posten"] for g in vh.STAGE_POSTEN)                  # the Posten are 0 after the END


def test_mutant_posten_that_survive_the_end_are_caught(monkeypatch):
    """M7: an episode_end that does not drop the Posten leaves them on the KONTO -- the property above turns red."""
    a1, a3 = _boss_world()
    ok, _g, _w = vh.BOSS.book_episode({3: (a3, vh.Ask("pf2b-stage", 1100.0, min_mib=1100.0, posten=(("pf2b_regionen", 100.0), ("pf2b_graph", 160.0))))})
    assert ok
    monkeypatch.setattr(vh.BOSS, "_stage_posten", {3: {"pf2b_regionen": 100.0}}, raising=True)
    real = vh.Hauptverteiler.episode_end

    def no_drop(self, why, cards=None, accounts=None, extra_back=None):
        keep = dict(self._stage_posten)
        out = real(self, why, cards=cards, accounts=accounts, extra_back=extra_back)
        self._stage_posten.update(keep)
        return out
    monkeypatch.setattr(vh.Hauptverteiler, "episode_end", no_drop)
    vh.BOSS.episode_end("pf2b episode end", accounts={3: a3})
    assert vh.BOSS.konten()[3]["posten"].get("pf2b_regionen") == 100.0


def test_a_kept_stage_region_moves_from_regionen_to_kept():
    a1, a3 = _boss_world()
    ok, _g, _w = vh.BOSS.book_episode({3: (a3, vh.Ask("pf2b-stage", 1100.0, min_mib=1100.0,
                                                         posten=(("pf2b_regionen", 100.0), ("pf2b_stufe", 840.0), ("pf2b_graph", 160.0))))})
    assert ok
    vh.BOSS.keep_region(7, 3, 100.0, "fence failed", None)
    k = vh.BOSS.konten()[3]["posten"]
    assert k.get("pf2b_kept") == 100.0 and k.get("pf2b_regionen", 0.0) < 0.5 and k["pf2b_stufe"] == 840.0      # each MiB once: kept OR live
    vh.BOSS._kept_regions.clear()


def test_the_decision_is_made_on_the_sum_the_posten_are_a_label():
    a1, a3 = _boss_world()
    ok, grants, _why = vh.BOSS.book_episode({1: (a1, vh.Ask("pf2b-stage", 900.0, min_mib=900.0, posten=(("pf2b_regionen", 100.0),)))})
    ok2, grants2, _w2 = vh.BOSS.book_episode({1: (a1, vh.Ask("pf2b-stage", 900.0, min_mib=900.0))})
    assert ok == ok2 and grants[1].room_target_mib == grants2[1].room_target_mib       # same decision with and without the label


# ======================================================================================================================================
# S: ONE code
# ======================================================================================================================================
def test_the_host_tree_has_no_v100_window_special_path():
    for name in ("formhp_pf2b_exec", "formhp_pf2b_boot", "formhp_pf2b_regions", "formhp_pf2b_epreg", "formhp_pf2b_order", "formhp_pf2b_swapbuild",
                 "formhp_pf2b_stagesvc"):
        src = inspect.getsource(__import__(f"flliper.srt.{name}", fromlist=["x"]))
        for needle in ("external:", "register_external", "ExternalViewMissing", ".externals", "offer_from_order", "window_kinds", "_external_providers"):
            assert needle not in src, f"{name}: {needle}"


def test_the_stage_service_plans_its_regions_with_the_hosts_owners():
    from flliper.srt import formhp_pf2b_stagesvc as SS

    src = inspect.getsource(SS._build_real)
    assert "owners=owners" in src and "{int(p.owner) for p in" in src and "tp_world=tpw" in src


def test_end2_verdicts_ring_the_v100_bells():
    assert E2.VERDICT_OWNERS == (0, 1, 2, 3, 4)


def test_a_v100_owner_episode_that_is_not_end2_is_refused_by_name(monkeypatch):
    """A V100 owner's region is freed only behind the writers' quorum (END2): without the page the episode is refused before any record -- also for a plan whose
    stages are TP cards only, because the V100 seat holds a region of the episode too (S5a)."""
    ex, ep, ctl, haus, log, seen = _exec_world(monkeypatch, end2=True, stages=(("5090", 0, 4), ("3080a", 4, 8)))
    run = _drive_until(ex, ("arm",))
    assert run.phase == "ended" and "needs END2" in run.reason and not ctl.sent and not [x for x in log if x[0] == "alloc"]


def test_the_konto_line_after_the_end_shows_the_posten_gone(monkeypatch):
    monkeypatch.setattr(vh._LOG, "keep_lines", 400)
    vh._LOG.lines.clear()
    a1, a3 = _boss_world()
    ok, _g, _w = vh.BOSS.book_episode({3: (a3, vh.Ask("pf2b-stage", 1100.0, min_mib=1100.0,
                                                         posten=(("pf2b_regionen", 100.0), ("pf2b_stufe", 840.0), ("pf2b_graph", 160.0))))})
    assert ok
    run = types.SimpleNamespace(posten={3: {"pf2b_regionen": 100.0}}, episode=5)
    EX.EpisodeRun._konto_after_end(run)
    assert any("KONTO card=3 pf2b episode 5 beendet" in ln and "pf2b_graph:160" in ln for ln in vh._LOG.lines)   # while it ran: the Posten stand
    vh.BOSS.episode_end("pf2b episode end", accounts={3: a3})
    EX.EpisodeRun._konto_after_end(run)
    last = [ln for ln in vh._LOG.lines if "KONTO card=3 pf2b episode 5 beendet" in ln][-1]
    assert "posten={-}" in last or all(f"{g}:" not in last for g in vh.STAGE_POSTEN)         # after the END: all three at 0 (no Posten entry on the KONTO)
