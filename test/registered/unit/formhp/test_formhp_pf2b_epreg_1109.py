# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-runner-1108 PF2b REGIONS PER EPISODE (formhp_pf2b_epreg, formhp_pf2b_lease, the LEND record of formhp_pf2b_order), CPU with
a fake driver whose "BAR1" is a shared CPU arena per card (a mapping at an owner's bar1 offset reaches the owner's own bytes).

Pinned:
  * the layout: the plan's parts side by side, 64 KiB aligned, the manifest tail on a non-host state part, credit on every TP rank, the lease
    slots on the host; the part cells give the same layout back (a peer never recomputes it);
  * the reply (crc, episode, torn) and the BDF words;
  * LEND / ARM region cells round-trip; the V100's offer (R3-2) = owner region as held for THAT V100 + part offset; v100_lease_capable;
  * the whole protocol over the fake driver: host opens + holds as every writer -> LEND -> each 3080 opens, maps the host, replies -> the host
    reads the replies, maps the 3080s, writes the dense manifest into a 3080's state tail -> ARM -> a 3080 maps the other 3080 from the ARM
    cells -> a write through the host's view of a 3080 part lands in that 3080's own part -> END: every mapping undone, every region freed;
  * the lease: a stage card's region rides INSIDE its booking (checked, never a second ask), the other cards in ONE Hauptverteiler decision
    (regions_lend / regions_return), the host as an extra of the running episode; refusals are named and nothing stays booked;
  * the 3080 stage service: LEND = a deferred answer (own thread), END frees the lent region (off the round thread), an ARM without a lent
    region is refused by name; boot_open in the default mode allocates nothing and the plan books nothing at boot.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import types

import pytest
import torch

from flliper.srt import formhp_pf2b_boot as BT
from flliper.srt import formhp_pf2b_book as B
from flliper.srt import formhp_pf2b_epreg as EPR
from flliper.srt import formhp_pf2b_lease as LS
from flliper.srt import formhp_pf2b_order as OR
from flliper.srt import formhp_pf2b_regions as RG

BDF = {0: "0000:01:00.0", 1: "0000:41:00.0", 2: "0000:42:00.0", 3: "0000:81:00.0", 4: "0000:82:00.0"}
TAG = 1 << 36


class FakeDriver:
    """One card's driver: alloc from its arena; a hold answers base + writer tag x 2^36 (distinct per writer, same memory); a map takes the
    offset modulo 2^36 into the OWNER's arena."""

    def __init__(self, me, arenas, nxt, log):
        self.me, self.arenas, self.nxt, self.log = me, arenas, nxt, log

    @staticmethod
    def bdf(device):
        return "0000:ff:00.0"

    def alloc(self, device, nbytes):
        base = self.nxt[self.me]
        size = -(-int(nbytes) // (2 << 20)) * (2 << 20)
        self.nxt[self.me] = base + size
        self.log.append(("alloc", self.me, base, size))
        return {"base": base, "size": size, "tensor": self.arenas[self.me][base: base + int(nbytes)], "holds": []}

    def hold(self, a, own_bdf, writer_bdf, need):
        a["holds"].append(writer_bdf)
        w = [k for k, v in BDF.items() if v == writer_bdf][0]
        return a["base"] + w * TAG

    def free(self, a):
        self.log.append(("free", self.me, a["base"]))
        a["tensor"] = None

    def map(self, bdf, off, n):
        base = int(off) % TAG
        self.log.append(("map", self.me, bdf, base, int(n)))
        return types.SimpleNamespace(tensor=self.arenas[bdf][base: base + int(n)], bdf=bdf)

    def unmap(self, m):
        self.log.append(("unmap", self.me, m.bdf))

    def write_fenced(self, m, off, data, device):
        m.tensor[int(off): int(off) + len(data)] = torch.frombuffer(bytearray(data), dtype=torch.uint8)

    def read(self, t, off, n):
        return bytes(t[int(off): int(off) + int(n)].numpy().tobytes())

    alias = None


def world(n_mib=64):
    arenas = {BDF[r]: torch.zeros(n_mib << 20, dtype=torch.uint8) for r in range(3)}
    nxt = {BDF[r]: 0 for r in range(3)}
    log = []

    def cfg(rank):
        drv = FakeDriver(BDF[rank], arenas, nxt, log)
        return EPR.EpisodeConfig(rank=rank, tp_world=3, host_rank=0, ms=None, capacity=BT.Capacity(manifest_bytes=64 * 1024),
                                 bdfs={r: BDF[r] for r in range(3)}, driver_factory=lambda d=drv: d)
    return cfg, arenas, log


def plan(sizes=None):
    sz = sizes or {"req": (0, 300000, 300000), "part": (200000, 0, 0), "hand": (0, 500000, 70000), "kv": (90000, 0, 0),
                   "state": (100000, 120000, 0)}
    return types.SimpleNamespace(regions={k: RG.RegionSpec(RG.REGION[k], v, ()) for k, v in sz.items()})


@pytest.fixture(autouse=True)
def _reset():
    LS.reset_for_tests()
    OR.reset_for_tests()
    B._HOST_EXTRA["mib"] = 0.0
    BT.reset_for_tests()
    yield
    BT.reset_for_tests()
    B._HOST_EXTRA["mib"] = 0.0


def test_layout_parts_manifest_credit_lease_and_cells_round_trip():
    lay = EPR.layout(plan(), 3, manifest_bytes=64 * 1024)
    for r in range(3):
        ps = lay.parts[r]
        assert all(p.offset % EPR.PART_ALIGN == 0 for p in ps)
        assert all(a.offset + a.size <= b.offset for a, b in zip(ps, ps[1:]))
        assert lay.part(r, "credit").size == BT.CREDIT_BLOCKS * BT.CREDIT_STRIDE
    assert lay.part(1, "state").size == 120000 + 64 * 1024            # the dense manifest tail of a non-host card
    assert lay.part(0, "state").size == 100000                        # the host: no manifest
    assert lay.part(0, "lease").size == EPR.LEASE_SLOT * EPR.LEASE_MAX_RANKS and lay.part(1, "lease") is None
    assert lay.part(2, "state") is None and lay.part(2, "hand").size == 70000
    sp = lay.specs()
    assert sp["credit"].name == BT.CREDIT_REGION and sp["lease"].name == EPR.LEASE_REGION and sp["state"].sizes == (100000, 120000 + 65536, 0)
    back = EPR.layout_from_parts([OR.PartCell(*c) for c in EPR.part_cells(lay)], 3, manifest_bytes=64 * 1024)
    assert back == lay


def test_reply_and_bdf_words():
    raw = EPR.pack_reply(7, 5 << 20, {0: 123 * 4096, 3: (1 << 34) + 4096}, hold_us=4200)
    assert len(raw) == EPR.LEASE_SLOT
    assert EPR.unpack_reply(raw, 7) == (5 << 20, {0: 123 * 4096, 3: (1 << 34) + 4096}, 4200)
    with pytest.raises(ValueError, match="episode 7, expected 8"):
        EPR.unpack_reply(raw, 8)
    torn = bytearray(raw)
    torn[40] ^= 0xFF
    with pytest.raises(ValueError, match="crc"):
        EPR.unpack_reply(bytes(torn), 7)
    with pytest.raises(ValueError, match="empty"):
        EPR.unpack_reply(bytes(EPR.LEASE_SLOT), 7)
    for b in BDF.values():
        assert EPR.unpack_bdf(*EPR.pack_bdf(b)) == b
    assert OR.CardCell(1, *EPR.pack_bdf("0001:a3:1f.7")).bdf == "0001:a3:1f.7"


def test_lend_and_arm_cells_round_trip_and_the_v100_offer():
    cards = [OR.CardCell(r, *EPR.pack_bdf(BDF[r])) for r in (0, 1, 2, 3)]
    regs = [OR.RegionCell(0, 1, (1 << 33) + 8192, 9 << 20), OR.RegionCell(0, 3, 4096, 9 << 20)]
    c = OR.lend_cells(5, {1: 7 << 20, 2: (3 << 30) + 5}, cards, regs, lease_offset=65536 * 9, lease_slot=EPR.LEASE_SLOT)
    op, ep, lend = OR.decode(c, OR.job_word(OR.OP_LEND, 5))
    assert op == OR.OP_LEND and ep == 5 and lend.grant(2) == (3 << 30) + 5 and lend.grant(1) == 7 << 20 and lend.grant(0) == 0
    assert lend.bdf(3) == BDF[3] and lend.region(0, 1).bar1_offset == (1 << 33) + 8192 and lend.lease_offset == 65536 * 9
    lay = EPR.layout(plan(), 3, manifest_bytes=64 * 1024)
    parts = [OR.PartCell(*x) for x in EPR.part_cells(lay)]
    regs2 = regs + [OR.RegionCell(1, 3, (5 << 30) + 4096, lay.total(1)), OR.RegionCell(1, 0, 8192, lay.total(1))]
    o = OR.order_from_plan([("5090", 0, 4), ("v100a", 4, 8), ("3080a", 8, 12)], 1024, 2, episode=5, regions=regs2, parts=parts, cards=cards)
    _op, _ep, back = OR.decode(OR.arm_cells(o), OR.job_word(OR.OP_ARM, 5))
    assert back == o
    # S5a (Ein Code): there is no separate V100 offer any more (offer_from_order is gone) -- a V100 owner maps the other owners' regions from the
    # SAME cells a 3080 does (peer_windows); here: the ARM's cells carry every region spec of every owner and the parts of the plan
    assert not hasattr(OR, "offer_from_order")
    assert back.region(1, 3).bar1_offset == (5 << 30) + 4096 and back.region(1, 0).bar1_offset == 8192
    assert {(p.code, p.owner) for p in back.parts} >= {(2, 1), (6, 1), (6, 0)}
    assert OR.v100_lease_capable([{"pf2b_lease": 1, "pf2b_lease_ver": 2, "rank": 3}])[0]
    ok, why = OR.v100_lease_capable([{"pf2b_lease": 1, "pf2b_lease_ver": 2}, {"rank": 4}])
    assert not ok and "on 4" in why and "update the peer tree" in why
    ok, why = OR.v100_lease_capable([{"pf2b_lease": 1, "rank": 3}])      # version 1 acked the record and opened nothing: not an owner
    assert not ok and "pf2b_lease_ver" in why and not OR.opens_region({"pf2b_lease": 1, "rank": 3})
    assert OR.peer_apply(c, OR.job_word(OR.OP_LEND, 5)) == "no stage service in this process"


def test_the_whole_protocol_over_the_fake_driver():
    cfg, arenas, log = world()
    hc = cfg(0)
    lay = EPR.layout(plan(), 3, manifest_bytes=64 * 1024)
    writers = EPR.writers_of(0, 3, {3: BDF[3]}, hc.bdfs)
    assert writers == {1: BDF[1], 2: BDF[2], 3: BDF[3]}
    own = EPR.host_open(hc, lay, writers, episode=9)
    assert set(own.offsets) == {1, 2, 3} and own.offsets[3] % TAG == own.offsets[1] % TAG
    cards = [OR.CardCell(r, *EPR.pack_bdf(BDF[r])) for r in (0, 1, 2, 3)]
    regs = [OR.RegionCell(0, w, o, lay.total(0)) for w, o in own.offsets.items()]
    cells = OR.lend_cells(9, {r: lay.total(r) for r in (1, 2)}, cards, regs, lease_offset=lay.part(0, "lease").offset, lease_slot=EPR.LEASE_SLOT)
    _o, _e, lend = OR.decode(cells, OR.job_word(OR.OP_LEND, 9))
    peers = {r: EPR.peer_open(cfg(r), lend, me=r) for r in (1, 2)}
    assert set(peers[1][0].offsets) == {0, 2, 3}
    replies, maps, win = EPR.host_map(hc, lay, own, episode=9, ranks=[1, 2])
    assert sorted(replies) == [1, 2] and replies[1][0] == lay.total(1)
    # the dense manifest through the host's view lands in 3080a's state tail; the 3080 reads it from its own windows below
    win.write_manifest(1, b"dense-manifest-of-episode-9")
    regs_all = list(regs)
    for r, (size, offs, _h) in replies.items():
        regs_all += [OR.RegionCell(r, w, o, size) for w, o in offs.items()]
    order = OR.order_from_plan([("5090", 0, 4), ("3080a", 4, 8), ("3080b", 8, 12)], 1024, 2, episode=9, regions=regs_all,
                               parts=[OR.PartCell(*x) for x in EPR.part_cells(lay)], cards=cards)
    _o, _e, order = OR.decode(OR.arm_cells(order), OR.job_word(OR.OP_ARM, 9))
    w1 = EPR.peer_windows(cfg(1), order, me=1, own=peers[1][0], maps=peers[1][1])
    assert sorted(peers[1][1]) == [0, 2]                    # the host from LEND, 3080b from the ARM cells
    assert w1.manifest(1) == b"dense-manifest-of-episode-9"
    # a write through the host's view of 3080a's hand part lands in 3080a's own hand part (and 3080b's view of the host's kv in the host's)
    rt = RG.Route("hand", 0, 1, RG.REGION["hand"], 4096, 64)
    win.view(rt, "src")[:] = 7
    assert int(w1.view(rt, "dst").sum()) == 7 * 64
    w2 = EPR.peer_windows(cfg(2), order, me=2, own=peers[2][0], maps=peers[2][1])
    rk = RG.Route("kv", 2, 0, RG.REGION["kv"], 0, 32)
    w2.view(rk, "src")[:] = 5
    assert int(win.view(rk, "dst").sum()) == 5 * 32
    # credits: the receiver writes into the sender's credit block
    cr = BT.credit_route_of(0, 1, 1, 3)
    w1.view(cr, "src")[:4] = 3
    assert int(win.view(cr, "dst")[0]) == 3
    # END: every mapping undone, every region freed
    for r in (1, 2):
        EPR.close_episode(cfg(r).driver(), peers[r][0], peers[r][1])
    ms, errs = EPR.close_episode(hc.driver(), own, maps)
    assert not errs and ms >= 0.0
    frees = sorted(x[1] for x in log if x[0] == "free")
    assert frees == sorted(BDF[r] for r in range(3))
    assert sum(1 for x in log if x[0] == "map") == sum(1 for x in log if x[0] == "unmap")


def test_peer_refuses_without_grant_and_host_names_a_torn_reply():
    cfg, _a, log = world()
    lend = OR.LendOrder(3, ((1, 0),), (), (), 0, EPR.LEASE_SLOT)
    with pytest.raises(ValueError, match="grants rank 1 nothing"):
        EPR.peer_open(cfg(1), lend, me=1)
    hc = cfg(0)
    lay = EPR.layout(plan(), 3, manifest_bytes=64 * 1024)
    own = EPR.host_open(hc, lay, {1: BDF[1]}, episode=3)
    with pytest.raises(ValueError, match="reply slot empty"):
        EPR.host_map(hc, lay, own, episode=3, ranks=[1])
    # a peer region without the host among its writers is named; no mapping stays
    raw = EPR.pack_reply(3, lay.total(1), {2: 4096})
    own.tensor[lay.part(0, "lease").offset + EPR.LEASE_SLOT: lay.part(0, "lease").offset + 2 * EPR.LEASE_SLOT] = torch.frombuffer(
        bytearray(raw), dtype=torch.uint8)
    with pytest.raises(ValueError, match="did not hold its region for the host"):
        EPR.host_map(hc, lay, own, episode=3, ranks=[1])
    assert not [x for x in log if x[0] == "map"]


# ---- the lease ------------------------------------------------------------------------------------------------------------------------------


class FakeBoss:
    def __init__(self, ok=True):
        self.ok, self.lent, self.back = ok, [], []

    def regions_lend(self, episode, asks, rows=0):
        self.lent.append((episode, {c: m for c, (_a, m) in asks.items()}, rows))
        return self.ok, {c: types.SimpleNamespace(ok=self.ok, reason="fits") for c in asks}, "" if self.ok else "card 2 short"

    def regions_return(self, episode, why=""):
        self.back.append(episode)
        return {}


def test_lease_booking_boss_and_host_extra():
    bk = types.SimpleNamespace(grants={1: types.SimpleNamespace(ok=True)}, region_mib={1: 30.0})
    boss = FakeBoss()
    ld = LS.RegionLender(bk, episode=4, haus_get=lambda c: object(), boss=boss)
    res = ld.lend({0: 12.0, 1: 28.0, 2: 9.0}, rows=2048, why="t")
    assert res.ok and {c: l.via for c, l in res.leases.items()} == {0: "host-extra", 1: "booking", 2: "boss"}
    assert boss.lent == [(4, {2: 9.0}, 2048)]               # ONE decision for the cards outside the booking, never the stage card again
    assert B._HOST_EXTRA["mib"] == 12.0
    back = ld.give_back("end")
    assert sorted(back) == [0, 1, 2] and boss.back == [4] and B._HOST_EXTRA["mib"] == 0.0
    assert ld.give_back("again") == {}                       # nothing twice


def test_lease_refusals_book_nothing():
    bk = types.SimpleNamespace(grants={1: types.SimpleNamespace(ok=True)}, region_mib={1: 10.0})
    ld = LS.RegionLender(bk, episode=1, haus_get=lambda c: object(), boss=FakeBoss())
    r = ld.lend({1: 28.0}, why="t")
    assert not r.ok and "carries 10.0 MiB of the region's 28.0" in r.reason and not ld.leases
    boss = FakeBoss(ok=False)
    ld2 = LS.RegionLender(None, episode=2, haus_get=lambda c: object(), boss=boss)
    r2 = ld2.lend({0: 5.0, 2: 9.0})
    assert not r2.ok and "Hauptverteiler refused" in r2.reason and B._HOST_EXTRA["mib"] == 0.0
    ld3 = LS.RegionLender(None, episode=3, haus_get=lambda c: None, boss=FakeBoss())
    r3 = ld3.lend({2: 9.0})
    assert not r3.ok and "no VRAM household" in r3.reason


def test_lease_per_card_fallback_all_or_nothing(monkeypatch):
    from flliper.srt import formhp_vram_haus as VH

    class H:
        def __init__(self, ok):
            self.ok, self.asks, self.ends = ok, [], []

        def pass_start(self, ask):
            self.asks.append(ask)
            return types.SimpleNamespace(ok=self.ok, reason="fits" if self.ok else "min does not fit")

        def pass_end(self, nxt, why=""):
            self.ends.append(why)

    hs = {1: H(True), 2: H(False)}
    monkeypatch.setattr(VH, "boss_on", lambda: False)
    ld = LS.RegionLender(None, episode=6, haus_get=lambda c: hs[c])
    r = ld.lend({1: 4.0, 2: 5.0})
    assert not r.ok and "card 2: household refused" in r.reason
    assert hs[1].asks[0].consumer == LS.CONSUMER and hs[1].ends and hs[2].ends     # the granted card went back: all or nothing


def test_lease_line_and_effect():
    log = LS.LeaseLog(3)
    log.note(0, "lend", 0.2, 12.5)
    log.note(0, "hold", 4.0)
    log.note(1, "lend", 0.2, 30.0)
    log.note(1, "ack", 1.5)
    log.note(0, "give_back", 0.1)
    line = log.line("done")
    assert line.startswith("FORMHP-PF2B-LEASE episode=3 mib_total=42.5") and "0:lend=12.5MiB@0.2ms,hold=4.0ms,ack=-,release=-,give_back=0.1ms" in line
    assert "1:lend=30.0MiB@0.2ms,hold=-,ack=1.5ms" in line and line.endswith("why=done")
    LS.effect(log)


def test_priced_region_share_of_the_planner():
    from flliper.srt import formhp_pf2b_stages as S

    st = [S.Stage("5090", 0, 4, 1), S.Stage("3080a", 4, 8, 1), S.Stage("5090", 8, 12, 1)]
    pr = S.priced_region_mib(st, 2048)
    assert pr["3080a"] == pytest.approx(S.inbox_mib(2048) + S.exchange_area_mib(2048, 2))
    assert pr["5090"] == pytest.approx(S.inbox_mib(2048))   # the host's second segment's inbox; its first (the input) has none


# ---- the 3080 service and the boot ------------------------------------------------------------------------------------------------------------


def test_stage_service_lend_end_and_arm_without_lend():
    from flliper.srt import formhp_pf2b_stagesvc as SV

    cfg, _a, log = world()
    hc = cfg(0)
    BT.install(cfg(1))
    lay = EPR.layout(plan(), 3, manifest_bytes=64 * 1024)
    own = EPR.host_open(hc, lay, {1: BDF[1], 2: BDF[2]}, episode=11)
    cards = [OR.CardCell(r, *EPR.pack_bdf(BDF[r])) for r in (0, 1, 2)]
    regs = [OR.RegionCell(0, w, o, lay.total(0)) for w, o in own.offsets.items()]
    cells = OR.lend_cells(11, {1: lay.total(1), 2: lay.total(2)}, cards, regs, lease_offset=lay.part(0, "lease").offset,
                          lease_slot=EPR.LEASE_SLOT)
    rt = types.SimpleNamespace(exchange=types.SimpleNamespace(rank=1, geometry=types.SimpleNamespace(host_rank=0)))
    svc = SV.WorkerStageService(rt, rank=1)
    OR.register_peer_handler(svc.handler)
    h = OR.peer_apply(cells, OR.job_word(OR.OP_LEND, 11))
    assert hasattr(h, "done") and h.done.wait(10) and h.nack_reason is None
    assert svc.lent and svc.lent["episode"] == 11
    size, offs, _hu = EPR.unpack_reply(hc.driver().read(own.tensor, lay.part(0, "lease").offset + EPR.LEASE_SLOT, EPR.LEASE_SLOT), 11)
    assert size == lay.total(1) and set(offs) == {0, 2}
    # an ARM of ANOTHER episode finds no lent region: refused by name
    with pytest.raises(RuntimeError, match="no region lent for episode 12"):
        svc._episode_windows(types.SimpleNamespace(episode=12), None, None, 1)
    assert OR.peer_apply(OR.end_cells(OR.END_CANCEL), OR.job_word(OR.OP_END, 11)) is None
    assert svc.lent is None and svc.close_fut is not None
    svc.close_fut.result(timeout=10)
    assert ("free", BDF[1], 0) in [x[:3] for x in log if x[0] == "free"] and svc.lease_lines and "why=cancel" in svc.lease_lines[-1]
    EPR.close_episode(hc.driver(), own, {})


def test_boot_open_default_allocates_nothing_and_the_plan_books_nothing(monkeypatch):
    from flliper.srt import formhp_plan as FP

    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_EPISODE_REGIONS", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_REGIONS", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_REGIONS_BOOK", raising=False)
    monkeypatch.setattr(BT, "all_owner_geometry", lambda g: types.SimpleNamespace(owners=(0, 1, 2, 3, 4)))
    monkeypatch.setattr(BT, "open_regions", lambda *a, **k: pytest.fail("nothing is opened at boot"))
    rebooked = []
    monkeypatch.setattr(BT, "rebook_ledger", lambda rank, n, why, ledger=None: rebooked.append((rank, n)))
    cfg = BT.boot_open(types.SimpleNamespace(cpu_group=None), None, types.SimpleNamespace(), rank=1, tp_world=3,
                       gather=lambda own: [BDF[0], BDF[1], BDF[2]])
    assert cfg is BT.get() and cfg.per_episode and cfg.bdfs == {0: BDF[0], 1: BDF[1], 2: BDF[2]} and rebooked == [(1, 0)]
    assert FP.pf2b_regions_mib(True) == 0 and FP.pf2b_regions_mib(False) == 0


def test_v100_static_offer(monkeypatch):
    from flliper.srt.layers.moe import formhp_v100_host as VHOST

    ms = types.SimpleNamespace(owners=(0, 1, 2, 3, 4), required_owner_window_bytes=lambda o: 1000 * 4096)
    monkeypatch.setattr(BT, "all_owner_geometry", lambda g: ms)
    monkeypatch.setitem(BT._HOST, "aux_ids", [1, 22, 46])
    monkeypatch.setitem(BT._HOST, "rope_theta", 1e7)
    off = VHOST._pf2b_offer(types.SimpleNamespace(), 3)
    assert off["regions_per_episode"] == 1 and off["dflash_layers"] == [1, 22, 46] and off["rope_theta"] == 1e7
    # S5a (H4, VRAM fein nach Bedarf): no window is sized at the join -- the regions are sized per episode from the layout
    assert "window_bytes" not in off and "window_kinds" not in off and not hasattr(BT, "v100_window_kinds")
    import inspect

    assert "pf2b_offer=_pf2b_offer(g, int(r))" in inspect.getsource(VHOST.ExternalJoin.write_handshakes)
    assert "pf2b_offer" in inspect.signature(VHOST.build_handshake).parameters


def test_256_the_lent_line_names_where_the_lend_s_time_goes():
    """Z1D49 (ba4ea04dd3) episode 3: "LEASE card=3080a ... held_s=24.09" against "card=v100a ... held_s=23.25" (hold_ms 11.7 / 2.0), "lendwait 868"; the
    V100's ARM "boot windows 674" against the 3080a's 20 -- the map of a foreign BAR1 slice by the pin driver is the suspect; the line could not say."""
    import inspect

    from flliper.srt import formhp_pf2b_epreg as EPR
    from flliper.srt import formhp_pf2b_stagesvc as SV

    src = inspect.getsource(EPR.peer_open)
    assert src.index("_t_map = time.perf_counter()") < src.index("maps[host] = drv.map(") < src.index("own.map_ms, own.map_mib =") < src.index("drv.write_fenced(")
    assert "own.reply_ms = (time.perf_counter() - _t_rep) * 1e3" in src
    line = inspect.getsource(SV.WorkerStageService._lend)
    assert "host_mapped=1 open_ms=%.1f (own region %.1f | host map %.1f for %.1f MiB | \"" in line and 'float(getattr(own, "map_ms", 0.0))' in line


# ---------------------------------------------------------------------------------------------------------------------------------------------
# formhp-pf2b-v100mapkeep-1126 (261): a V100's mapping of another card's BAR1 slice stays between episodes
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _keep_world(monkeypatch):
    from flliper.srt import formhp_pf2b_epreg as EPR

    monkeypatch.delenv(EPR.V100_MAP_KEEP_ENV, raising=False)
    EPR._KEPT_MAPS.clear()
    EPR._KEPT_MOVES.clear()
    for k in EPR.KEPT_STATS:
        EPR.KEPT_STATS[k] = 0

    class _Pin(EPR.PinDriver):
        def __init__(self):
            self.mapped, self.unmapped = [], []

        def map(self, bdf, bar1_offset, nbytes):
            self.mapped.append((bdf, int(bar1_offset), int(nbytes)))
            return EPR._PinMapping(bdf, bar1_offset, nbytes, object(), 1, 4096 + int(bar1_offset), 0)

        def unmap(self, m):
            self.unmapped.append((m.bdf, int(m.bar1_offset), int(m.length)))
            m.mm = None

    return EPR, _Pin()


def test_261_a_v100_keeps_its_mapping_and_takes_it_again_for_the_same_slice(monkeypatch):
    """Z1D56 (d6247c60cd): "card=v100a episode=12 LENT ... open_ms=714.9 (own region 1.3 | host map 712.6 for 245.7 MiB | reply 0.9)" every episode, a 3080
    "host map 3.5"; the host's "lendwait 716"."""
    EPR, drv = _keep_world(monkeypatch)
    host, a = "0000:07:00.0", "0000:08:00.0"
    m_h, m_a = drv.map(host, 0x1000000, 245 << 20), drv.map(a, 0x2000000, 101 << 20)
    assert EPR.unmap_all(drv, {0: m_h, 1: m_a}) == [] and drv.unmapped == [], "the END unmaps nothing of a pin driver: both stay for the next episode"
    assert EPR.take_kept(drv, host, 0x1000000, 245 << 20) is m_h and EPR.take_kept(drv, a, 0x2000000, 101 << 20) is m_a      # the same slice: no map, no wait
    assert EPR.KEPT_STATS["kept"] == 2 and EPR.KEPT_STATS["moved"] == 0 and len(drv.mapped) == 2 and drv.unmapped == []
    assert EPR.take_kept(drv, host, 0x1000000, 245 << 20) is None, "taken once: the episode holds it now"
    # the switch off: the END unmaps as before, and a mapping kept earlier goes at the next take
    assert EPR.unmap_all(drv, {0: m_h}) == [] and drv.unmapped == []
    monkeypatch.setenv(EPR.V100_MAP_KEEP_ENV, "0")
    assert EPR.take_kept(drv, host, 0x1000000, 245 << 20) is None and drv.unmapped == [(host, 0x1000000, 245 << 20)]
    assert EPR.unmap_all(drv, {1: m_a}) == [] and drv.unmapped[-1] == (a, 0x2000000, 101 << 20)


def test_261_a_slice_that_moved_is_unmapped_before_the_new_map_and_a_card_that_keeps_moving_is_not_kept(monkeypatch, caplog):
    import logging

    EPR, drv = _keep_world(monkeypatch)
    host = "0000:07:00.0"
    caplog.set_level(logging.INFO, logger=EPR.logger.name)
    m1 = drv.map(host, 0x1000000, 245 << 20)
    EPR.unmap_all(drv, {0: m1})
    assert EPR.take_kept(drv, host, 0x1400000, 245 << 20) is None, "another offset: never the old pointer"
    assert drv.unmapped == [(host, 0x1000000, 245 << 20)] and m1.mm is None and EPR.KEPT_STATS["moved"] == 1
    m2 = drv.map(host, 0x1400000, 245 << 20)
    EPR.unmap_all(drv, {0: m2})
    assert EPR.take_kept(drv, host, 0x1400000, 300 << 20) is None and drv.unmapped[-1] == (host, 0x1400000, 245 << 20), "another size is another slice too"
    assert any("is no longer kept" in r.getMessage() for r in caplog.records)
    m3 = drv.map(host, 0x1400000, 300 << 20)
    assert EPR.keep_mapping(drv, m3) is False, "moved twice in a row: this card's unmap is back at the END"
    assert EPR.unmap_all(drv, {0: m3}) == [] and drv.unmapped[-1] == (host, 0x1400000, 300 << 20) and not EPR._KEPT_MAPS


def test_261_the_dma_buf_driver_s_mappings_are_unmapped_as_before_and_the_seams_take_the_kept_one_first(monkeypatch):
    import inspect

    EPR, _drv = _keep_world(monkeypatch)

    class _Cuda:                                           # a 3080's driver: not a PinDriver
        def __init__(self):
            self.unmapped = []

        def unmap(self, m):
            self.unmapped.append(m)

    c = _Cuda()
    m = EPR._PinMapping("0000:07:00.0", 0, 4096, object(), 1, 1, 0)
    assert EPR.unmap_all(c, {0: m, 1: "x"}) == [] and c.unmapped == [m, "x"] and not EPR._KEPT_MAPS
    src = inspect.getsource(EPR.peer_open)
    assert src.index("take_kept(drv, hb,") < src.index("maps[host] = drv.map(") < src.index("own.map_kept = _kept is not None")
    src = inspect.getsource(EPR.peer_windows)
    assert src.index("take_kept(drv, bdf,") < src.index("maps[o] = drv.map(bdf, int(rc.bar1_offset), int(rc.size))\n        _n_w.append(o)")
    assert "if keep_mapping(driver, m):" in inspect.getsource(EPR.unmap_all)
    assert EPR.drop_kept(c) == 0


def test_294_a_card_whose_slice_stands_still_again_is_kept_again(monkeypatch, caplog):
    """Z1D73 (84c3746501): the host's region 245.7 MiB (planned for one request) / 294.6 MiB (a second request standing) -- "moved 1 time(s) in
    a row", twice, and the V100's mapping of the 5090 was never kept again in that boot: "open_ms=825.4 (... host map 822.8 for 245.7 MiB
    ...)" in every later episode (1-6 ms where it is kept), "lendwait 764-827", "armwait 312-496", 125k 28.6 s instead of 26.4-27.5 s."""
    import logging

    EPR, drv = _keep_world(monkeypatch)
    EPR._UNKEPT_LAST.clear()
    host = "0000:15:00.0"
    caplog.set_level(logging.INFO, logger=EPR.logger.name)
    small, big = 257624064, 308938752
    m1 = drv.map(host, 0x600000, small)
    EPR.unmap_all(drv, {0: m1})                                        # episode 1: kept
    assert EPR.take_kept(drv, host, 0x600000, big) is None             # episode 2: a second request stands -> the bigger region (moved once)
    m2 = drv.map(host, 0x600000, big)
    EPR.unmap_all(drv, {0: m2})
    assert EPR.take_kept(drv, host, 0x600000, small) is None           # episode 3: one request again (moved twice in a row)
    m3 = drv.map(host, 0x600000, small)
    assert EPR.unmap_all(drv, {0: m3}) == [] and drv.unmapped[-1] == (host, 0x600000, small) and not EPR._KEPT_MAPS, "not kept at this END"
    assert EPR.keep_mapping(drv, m3) is False, "the same mapping asked again is still that one END"
    assert EPR.take_kept(drv, host, 0x600000, small) is None           # episode 4: the same slice as episode 3 -- nothing kept to take ...
    m4 = drv.map(host, 0x600000, small)
    n_unmapped = len(drv.unmapped)
    assert EPR.unmap_all(drv, {0: m4}) == [] and len(drv.unmapped) == n_unmapped, "... but its END sees the slice stood still: kept again"
    assert EPR._KEPT_MOVES[host] == 0 and EPR.KEPT_STATS["rearmed"] == 1
    assert any("the slice stood still for an episode" in r.getMessage() for r in caplog.records)
    assert EPR.take_kept(drv, host, 0x600000, small) is m4             # episode 5: taken again, no map
    # a card that goes on moving is not kept: every END sees another slice
    EPR._KEPT_MOVES[host] = EPR.V100_MAP_KEEP_MOVES_MAX
    EPR._UNKEPT_LAST.clear()
    for nb in (big, small, big):
        m = drv.map(host, 0x600000, nb)
        assert EPR.keep_mapping(drv, m) is False
    assert EPR.drop_kept(drv) == 0 and not EPR._UNKEPT_LAST
