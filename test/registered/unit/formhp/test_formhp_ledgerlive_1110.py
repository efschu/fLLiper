# SPDX-License-Identifier: Apache-2.0
"""formhp-ledgerlive-1110 (V159): the host ledger books the seat-scaled posts (the K/V ring + the GDN hot-zone ids of the seat pairs)
by the seat pairs that HOLD PAGES, not by the configured seat cap.

Evidence: 7xc3c (6507664c31) booked kv_ring n_q_max 64 = 8 seats x 8 rows and GDN ids 1..9 at ARM; <= 7 requests were ever live (mean 2.8, mode 3); the zones are born
unmapped and the ring arenas with the floor seats' chunks only, so the SELFTEST read ``serve booked=32747 used=30350 delta=-2397 DEVIATION over-booked`` and the planning
(experts, prefill room: ``lendable_mib`` / ``hard_room_mib`` read the entries) lacked bytes that were physically free.

What the tests pin (CPU only, plain pytest, never -n):
  * the pair price is the PLAN's price of the same posts (never above it), only for the pairs the boot really leaves virtual;
  * ARM books the floor seats only; 3 live of 8 configured seats book 3 (pair granularity: 4 seats mapped);
  * every map path books BEFORE the pages exist (the submit), a failed map / a refused ask gives it back / books nothing, an unmap gives it back, a stranded or partial
    unmap keeps it; the ledger itself refuses nothing (a booking over the card is named OVERBOOKED, the refusal stays the Hauptverteiler's ``seat_book``);
  * the boot's graph capture maps the pairs for its warm-ups under a scope; no zone born / no ring arenas -> no credit; the fallback maps everything -> no credit;
  * the interplay with sitze16 (up to 16 seats: twice the credit) and seathold (a warm-hold job maps every pair at the engage: booked ahead, given back by the release);
  * mutants: 'books the configured cap' / 'no booking ahead of the pages' / 'unmap does not give back' are red.
"""

from __future__ import annotations

import dataclasses
import logging
import types

import pytest

from flliper.srt import feature_effect as fe
from flliper.srt import formhp_construct as fc
from flliper.srt import formhp_gdn_state as G
from flliper.srt import formhp_seats as FS
from flliper.srt import formhp_statecache as S
from flliper.srt import formhp_vram_haus as H
from flliper.srt import formhp_vram_ledger as vl
from test_formhp_gdn_state_1026 import QWEN38_FLASH_NEXT, _sa
from test_formhp_seats_dyn_1109 import FakeBoss, FakeOps, Fence, SyncExecutor, _alloc, _zp
from test_formhp_vramledger_1029 import FakeMem

MIB = 1 << 20
RIG = (32607, 20480, 20480)
RING_8SEATS = 1670676480            # 7xc3c: FORMHP-PLAN post kv_ring_bytes (n_q_max 64 = 8 seats x 8 draft rows)


@pytest.fixture(autouse=True)
def _clean(tmp_path, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_FILE", str(tmp_path / "ledger.json"))
    for k in ("FLLIPER_FORMHP_VRAMLEDGER", "FLLIPER_FORMHP_VRAMLEDGER_ARM", "FLLIPER_FORMHP_VRAMLEDGER_SEAT_LIVE", "FLLIPER_FORMHP_KV_STREAM_SLOTS",
              "FLLIPER_FORMHP_KV_STREAM", FS.ENV, FS.ENV_BASE, S.ENV, S.ENV_SPARE):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "D")
    monkeypatch.setenv("FLLIPER_MAMBA_SSM_DTYPE", "float32")
    monkeypatch.setenv("FLLIPER_FORMHP_ONE_PIECE", "0")          # the pool of this file lies layer by layer, two seats a pair; one seat at a time: test_qwen_slots_in_one_piece_1228
    vl.set_plan(None)
    vl._CARD["ledger"] = None
    S._STATE.clear()
    S._DETACHED.clear()
    S._DECLARED.clear()
    FS._RING.update(streams=[], arenas=[])
    FS.reset_for_tests()
    FS._ENGAGE.update(tried=False, why="")
    H.reset_for_tests()
    fe.reset_for_tests()
    # formhp-verein-1111: the seat capture runs through the distributor's decision (free + cache - hard line from the card's own device); these tests are about the ledger's
    # booking, not about a full card -- the Mapper's free reading is mocked generously (the refusal itself is pinned by test_formhp_scopefree_1111 / seats_capturescope_1111)
    from flliper.srt import formhp_chunk_fit as _cf
    from flliper.srt import formhp_vram_mapper as _vm

    monkeypatch.setattr(_vm, "frei", lambda card=0, why="": 20000.0)
    monkeypatch.setattr(_cf, "user_reserve_bytes", lambda: 0)
    monkeypatch.setattr(_cf, "lend_keep_oom_step_mib", lambda: 0)
    monkeypatch.setattr(_cf, "general_cache_bytes", lambda torch, device=None: 0)
    monkeypatch.setattr(_cf, "pool_book_bytes", lambda torch, general=None, device=None: 0)
    yield
    vl.set_plan(None)
    vl._CARD["ledger"] = None
    S._STATE.clear()
    S._DETACHED.clear()
    FS.reset_for_tests()
    H.reset_for_tests()
    fe.reset_for_tests()


# ------------------------------------------------------------------------------------------------------------------ the plan
def _post(seats=8):
    sa = _sa(max_running_requests=seats, cuda_graph_bs_decode=list(range(1, seats + 1)))
    post = G.post_from_server_args(sa, "", 524288, QWEN38_FLASH_NEXT, statecache=True)
    assert getattr(post.statecache, "zone_floor", 0) > 0, "the test plan must have growth zones"
    return post


def _plan(seats=8, ring=RING_8SEATS):
    """A solved boot plan for ``seats`` seats with the GDN post that has growth zones; the plan's ring post replaced by the 7xc3c figure (the test geometry prices none)."""
    post = _post(seats)
    bp = fc.solve_boot_plan(fc.BootInputs(budgets_mib=RIG, user_reserve_mib=(0, 0, 0), gdn=post, ring_seats=(seats, 8), vram_ledger=True))
    assert bp.gdn_post is not None and bp.gdn_post.statecache.zone_floor > 0
    plan = dataclasses.replace(bp.plan, posts=dataclasses.replace(bp.plan.posts, kv_ring_bytes=int(ring)))
    return dataclasses.replace(bp, plan=plan)


def _arm(bp, role="host", rank=0):
    mem = FakeMem(total_mib=32607 if role == "host" else 20480, free_mib=3000)
    return vl.arm(bp, role, rank=rank, boot="t1", mem=mem, observer=False)


def _cfg_live(led):
    cfg, live, credit = led.seat_live_numbers()
    return cfg, live, credit


# ------------------------------------------------------------------------------------------------------------------ the price
def test_the_pair_price_is_the_plans_price_of_the_same_posts_7xc3c_shape():
    bp = _plan(8)
    z = vl.seat_zones_spec(bp, 0)
    assert z is not None and (z.pairs, z.step, z.cap_seats, z.floor_seats) == (3, 2, 8, 2)
    ssm_id = 36 * 48 * 128 * 128 * 4                       # one hot id, all GDN layers, fp32
    assert z.gdn_pair_mib == pytest.approx(2 * ssm_id / MIB)
    assert z.ring_pair_mib == pytest.approx(RING_8SEATS * 2 / 8 / MIB)
    # never above what the plan booked for the cap: the seat-scaled posts it offsets are in the 'kv' (ring) and 'gdn+spec' terms of the host card
    terms = bp.plan.card_terms[0]
    assert z.gdn_pair_mib * z.pairs <= terms["gdn+spec"] * 1024.0
    assert z.ring_pair_mib * z.pairs <= RING_8SEATS / MIB * (z.cap_seats - z.floor_seats) / z.cap_seats + 1e-6
    # only the host card, never a peer
    assert vl.seat_zones_spec(bp, 1) is None and vl.seat_zones_spec(bp, 2) is None


def test_no_credit_without_a_growth_zone_or_with_the_switch_off(monkeypatch):
    bp = _plan(8)
    # the plan whose ladder the engage would refuse has no zone (the pool is born whole): booked at the cap as before
    whole = dataclasses.replace(bp, gdn_post=dataclasses.replace(bp.gdn_post, statecache=dataclasses.replace(bp.gdn_post.statecache, zone_floor=0)))
    assert vl.seat_zones_spec(whole, 0) is None
    no_gdn = dataclasses.replace(bp, gdn_post=None)
    assert vl.seat_zones_spec(no_gdn, 0) is None
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_SEAT_LIVE", "0")
    assert vl.seat_zones_spec(bp, 0) is None
    led = _arm(bp)
    assert led.seat_zones is None and vl.SEAT_ZONE_NAME not in led.entries
    monkeypatch.delenv("FLLIPER_FORMHP_VRAMLEDGER_SEAT_LIVE")
    monkeypatch.setenv(FS.ENV, "0")                          # the seats not dynamic: nothing is born unmapped
    assert vl.seat_zones_spec(bp, 0) is None


def test_a_fixed_ring_or_no_ring_credits_the_gdn_zone_only(monkeypatch):
    bp = _plan(8)
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM_SLOTS", "4096")      # the ring size is fixed: it does not follow the seats
    z = vl.seat_zones_spec(bp, 0)
    assert z is not None and z.ring_pair_mib == 0.0 and z.gdn_pair_mib > 0
    monkeypatch.delenv("FLLIPER_FORMHP_KV_STREAM_SLOTS")
    z2 = vl.seat_zones_spec(_plan(8, ring=0), 0)
    assert z2.ring_pair_mib == 0.0


# ------------------------------------------------------------------------------------------------------------------ arm
def test_arm_books_the_floor_seats_only_and_names_configured_against_live(caplog):
    bp = _plan(8)
    host_entries = vl.entries_for_card(bp, 0)
    configured = sum(e.mib for e in host_entries)
    with caplog.at_level(logging.INFO, logger="flliper.srt.formhp_vram_ledger"):
        led = _arm(bp)
    z = led.seat_zones
    assert z is not None and z.unmapped() == 3 and z.seats_mapped() == 2
    cfg, live, credit = _cfg_live(led)
    assert credit == pytest.approx(3 * z.pair_mib()) and credit > 0
    assert cfg == pytest.approx(configured) and live == pytest.approx(configured - credit)
    assert led.booked_mib("serve") == pytest.approx(configured - credit)
    ent = led.entries[vl.SEAT_ZONE_NAME]
    assert ent.mib == pytest.approx(-credit) and ent.phase == "pools"
    assert led.booked_mib("load-draft") == pytest.approx(sum(e.mib for e in host_entries if e.phase in ("init", "load", "load-draft")))   # the credit is a 'pools' item
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "SEAT-LIVE rank=0 card=0 ev=arm" in text and "pairs_mapped=0/3 seats_mapped=2 of cap 8" in text
    assert f"booked_live={live:.0f} booked_configured={cfg:.0f} credit={credit:.0f}" in text
    # the Hauptverteiler's account files the credit under the posts it offsets
    assert H.post_kind(vl.SEAT_ZONE_NAME) == "kv"
    # the lenders read the entries: the room is bigger by exactly the credit
    assert led.lendable_mib() == pytest.approx(max(0.0, 32607 - led.floor_mib() - (configured - credit)))


def test_a_peer_card_books_as_before():
    bp = _plan(8)
    led = _arm(bp, "peer1", rank=1)
    assert led.seat_zones is None and vl.SEAT_ZONE_NAME not in led.entries
    assert led.booked_mib("serve") == pytest.approx(sum(e.mib for e in vl.entries_for_card(bp, 1)))


# ------------------------------------------------------------------------------------------------------------------ the seat runtime
class LedgerOps(FakeOps):
    """FakeOps that reads the ledger at the moment the pages are made / released (the map thread's view)."""

    def __init__(self, log, led):
        super().__init__(log)
        self.led = led
        self.at_map = []
        self.at_unmap = []

    def map_pair(self, p):
        self.at_map.append((p, self.led.seat_live_numbers()[1], self.led.seat_zones.unmapped()))
        return super().map_pair(p)

    def unmap_pair(self, p):
        self.at_unmap.append((p, self.led.seat_live_numbers()[1], self.led.seat_zones.unmapped()))
        return super().unmap_pair(p)


def _world(boss=None, hold=False, cap=8, born_mapped=False):
    """The host as the boot leaves it: a ledger armed from a real plan (zones born unmapped), the seat runtime on the same pairs, 0 pairs mapped (``build_host``'s m0).
    ``born_mapped``: an older world whose cap is whole (the runtime reads 3 pairs at the engage)."""
    bp = _plan(cap)
    led = _arm(bp)
    led.test_configured = sum(e.mib for e in vl.entries_for_card(bp, 0))     # the plan's booking for the configured cap, independent of the credit
    zp = _zp(cap=cap)
    assert (zp.pairs, zp.step) == (led.seat_zones.pairs, led.seat_zones.step)
    log = []
    a = _alloc(size=40, hot=zp.a_cap)
    ex = SyncExecutor()
    ex.hold = hold
    ops = LedgerOps(log, led)
    ops.alloc, ops.zp = a, zp
    mapper = FS.SeatMapper(ops, lambda: ex, notify=lambda k: log.append(("wake", k)))
    boss = FakeBoss() if boss is None else boss
    rt = FS.SeatRuntime(zp, a, mapper, per_pair_mib={0: 704.0}, boss=boss, fence=lambda: Fence(log))
    if not born_mapped:
        rt.mapped_pairs = rt._cap_pairs = 0
    FS.install(rt)
    rt.engage(0)
    rt.tick(0)
    rt.tick(0)
    return rt, led, ops, boss, ex, log


def test_engage_syncs_the_ledger_to_the_physical_state_and_caps_the_pair_by_the_runtime():
    rt, led, ops, boss, ex, log = _world()
    z = led.seat_zones
    assert z.mapped == set() and z.unmapped() == 3 and z.phys_pair_mib == 704.0
    assert z.pair_mib() == pytest.approx(z.gdn_pair_mib + z.ring_pair_mib)     # the plan's pair price is below the runtime's 704: the plan's price stands
    # a runtime that holds LESS per pair than the plan priced: the credit per pair is the runtime's, never more
    led.seat_zones_physical(300.0, "test")
    assert z.pair_mib() == 300.0 and z.credit_mib() == 900.0


def test_engage_on_a_world_born_mapped_reads_every_pair_and_the_release_gives_the_booking_back():
    rt, led, ops, boss, ex, log = _world(born_mapped=True)                    # the cap whole at the engage, the engage's unmap releases it (as the boot's capture state did)
    assert rt.mapped_pairs == 0 and led.seat_zones.mapped == set() and led.seat_live_numbers()[2] > 0
    assert [u for _p, _l, u in ops.at_unmap] == [0, 0, 0], "at the unmap the ledger still counted all 3 pairs (the booking is read at the unmap's end)"


def test_boot_with_3_live_of_8_configured_seats_books_3_not_8():
    rt, led, ops, boss, ex, log = _world()
    cfg0, live0, credit0 = _cfg_live(led)
    assert rt.want(3) == 2 and rt.inflight is not None                  # 3 seats are wanted: 3 > the 2 floor seats -> one pair, booked, mapped on the map thread
    rt.tick(3)
    assert rt.granted == 4 and rt.mapped_pairs == 1
    cfg, live, credit = _cfg_live(led)
    z = led.seat_zones
    assert z.seats_mapped() == 4 and z.mapped == {0} and z.unmapped() == 2          # pair granularity: 3 live seats -> 4 mapped seats (a pair carries 2)
    sur = z.book_pair_mib() - z.plan_pair_mib()                       # A2: the mapped pair is booked at the runtime's measured 704, not the plan's 614
    assert z.book_pair_mib() == 704.0 and sur == pytest.approx(704.0 - z.plan_pair_mib())
    assert cfg == pytest.approx(cfg0) and live == pytest.approx(cfg0 - 2 * z.pair_mib() + sur) and credit == pytest.approx(2 * z.pair_mib())
    assert live < cfg and live > live0                                # more than the floor boot, far less than the configured 8
    # the seats the plan configured but nobody runs stay out of the book: 4 mapped of 8, the 2 unmapped pairs credited, the mapped one at its measured price
    assert (cfg - live) == pytest.approx(2 * z.pair_mib() - sur)
    # the pair is also what the Hauptverteiler booked for the seats (same event, same pair MiB)
    assert boss.asks[-1].mib == {0: 704.0}


def test_a_map_is_booked_before_the_pages_exist_and_a_failed_map_gives_it_back():
    rt, led, ops, boss, ex, log = _world()
    _c, live_before, _cr = _cfg_live(led)
    rt.want(3)
    rt.tick(3)
    p, live_at_map, unmapped_at_map = ops.at_map[-1]
    assert p == 0 and unmapped_at_map == 2 and live_at_map == pytest.approx(live_before + led.seat_zones.book_pair_mib())    # booked at the SUBMIT, the pages come after
    # a second pair whose map raises: booked ahead, returned at the failure
    rt2, led2, ops2, boss2, ex2, log2 = _world()
    _c, live0, _cr = _cfg_live(led2)
    rt2.mapper.ops = types.SimpleNamespace(map_pair=lambda p: (_ for _ in ()).throw(RuntimeError("cuMemCreate OOM")), apply_posts=lambda s: 0)
    rt2.want(3)
    rt2.tick(0)
    assert rt2.granted == 2 and rt2.stats["map_failed"] == 1
    assert _cfg_live(led2)[1] == pytest.approx(live0) and led2.seat_zones.mapped == set()


def test_a_refused_ask_books_nothing_and_the_ledger_refuses_nothing_itself(caplog):
    boss = FakeBoss(ok=False)
    rt, led, ops, _b, ex, log = _world(boss=boss)
    live0 = _cfg_live(led)[1]
    assert rt.want(3) == 2 and rt.inflight is None and rt.stats["waits"] == 1
    assert _cfg_live(led)[1] == pytest.approx(live0) and led.seat_zones.mapped == set()      # the Hauptverteiler's refusal is named in its own line; nothing was booked
    # the ledger never refuses: a booking that goes over the card is NAMED (OVERBOOKED), the map goes on
    led.nvml_total_mib = int(live0) + 100                                  # a card that cannot hold one more pair
    boss.ok = True
    rt.note_request_end()                                                  # an event: the refused ask is asked again
    with caplog.at_level(logging.WARNING, logger="flliper.srt.formhp_vram_ledger"):
        assert rt.want(3) == 2 and rt.inflight is not None
        rt.tick(3)
    assert rt.granted == 4
    assert any("OVERBOOKED card=0" in r.getMessage() and vl.SEAT_ZONE_NAME in r.getMessage() for r in caplog.records)


def test_an_unmap_gives_the_booking_back_a_stranded_one_keeps_it():
    rt, led, ops, boss, ex, log = _world()
    for n in (3, 5):
        rt.want(n)
        rt.tick(n)
    assert rt.granted == 6 and led.seat_zones.mapped == {0, 1}
    live_full = _cfg_live(led)[1]
    pair = led.seat_zones.book_pair_mib()
    # the requests end: shrink to 2 seats' worth -- the end fence, the unmap on the map thread, the ledger read at the unmap's end
    rt.note_request_end()
    rt.tick(1)                                                               # the shrink: pends the ids, posts the unmap job
    assert led.seat_zones.mapped == {0, 1}                                  # nothing given back before the pages are gone
    rt.tick(1)                                                               # the mailbox: the unmap's end
    assert rt.granted == 2 and rt.mapped_pairs == 0
    assert led.seat_zones.mapped == set() and _cfg_live(led)[1] == pytest.approx(live_full - 2 * pair)
    # the pages were gone when the ledger gave the booking back (the unmap ran first, the booking is read at its end)
    assert [u for _p, _l, u in ops.at_unmap] == [1, 1], "the ledger still counted both pairs while the pages went (the booking is read at the unmap's end)"
    # a stranded pair: nothing unmapped, the ledger keeps the booking
    rt.want(3)
    rt.tick(3)
    live_one = _cfg_live(led)[1]
    rt.mapper.ops.in_use = lambda pairs, snap=None: True
    rt.note_request_end()
    rt.tick(1)
    rt.tick(1)
    assert rt.stats["stranded"] >= 1 and led.seat_zones.mapped == {0} and _cfg_live(led)[1] == pytest.approx(live_one)


def test_a_partial_unmap_keeps_its_pairs_booked_pages_may_remain():
    rt, led, ops, boss, ex, log = _world()
    rt.want(3)
    rt.tick(3)
    live_one = _cfg_live(led)[1]
    orig = ops.unmap_pair

    def failing(p):
        orig(p)
        raise RuntimeError("cuMemUnmap failed after the first range")

    ops.unmap_pair = failing
    rt.note_request_end()
    rt.tick(1)
    rt.tick(1)
    assert led.seat_zones.mapped == {0} and _cfg_live(led)[1] == pytest.approx(live_one)      # started, failed: the pair stays booked (the safe direction)


def test_seathold_a_warm_hold_job_maps_every_pair_at_the_engage_booked_ahead_given_back_by_the_release():
    """seathold (desk/formhp-seathold-1110 @cafa9f301, not in this base): the engage's warm hold maps the pairs up to the cap with ONE ``Job('map', ..., cause='warm-hold')``
    through ``mapper.submit`` and shrinks them with the ordinary unmap at the first foreign rid. Both go through the two hooks (submit / ``_unmap_done``), so the hold is
    booked before its pages exist and given back as they go -- nothing in the hold code has to call the ledger."""
    rt, led, ops, boss, ex, log = _world()
    cfg, live0, _cr = _cfg_live(led)
    job = FS.Job("map", [0, 1, 2], rt.zp.seats_for_pairs(3), cause="warm-hold")
    rt.inflight = job
    rt.mapper.submit(job)
    assert [m[2] for m in ops.at_map] == [0, 0, 0]                          # booked ahead: every pair already counted when the first page was made
    rt.tick(0)
    assert rt.granted == 8 and led.seat_zones.unmapped() == 0
    z = led.seat_zones
    assert z.credit_mib() == 0.0                                            # all 8 seats mapped: no credit; the booking is the plan's + the measured surcharge of the 3 pairs
    assert _cfg_live(led)[1] == pytest.approx(cfg + 3 * (z.book_pair_mib() - z.plan_pair_mib()))
    rt.note_request_end()                                                   # the hold ends -> the per-request shrink
    rt.tick(1)
    rt.tick(1)
    assert rt.granted == 2 and led.seat_zones.unmapped() == 3 and _cfg_live(led)[1] == pytest.approx(live0)
    # a hold whose map fails is returned whole
    rt3, led3, ops3, *_ = _world()
    rt3.mapper.ops = types.SimpleNamespace(map_pair=lambda p: (_ for _ in ()).throw(RuntimeError("cuMemCreate OOM")), apply_posts=lambda s: 0)
    job3 = FS.Job("map", [0, 1, 2], 8, cause="warm-hold")
    rt3.inflight = job3
    rt3.mapper.submit(job3)
    rt3.tick(0)
    assert led3.seat_zones.mapped == set() and led3.seat_zones.unmapped() == 3


def test_sitze16_the_credit_grows_with_the_configured_cap():
    z8 = vl.seat_zones_spec(_plan(8), 0)
    z16 = vl.seat_zones_spec(_plan(16, ring=2 * RING_8SEATS), 0)
    assert z16 is not None and z16.cap_seats == 16 and z16.pairs == 7 and z16.step == 2
    c8, c16 = z8.pairs * z8.pair_mib(), z16.pairs * z16.pair_mib()
    assert c16 > 2 * c8 * 0.95                                              # the cap-booking over-booked twice as much at 16 seats; the credit follows
    # the V100 cap (rows 64 -> 8 seats) lowers the seats the runtime may grant, never the pairs the ledger counts: a pair is booked only when it is mapped
    led = _arm(_plan(16, ring=2 * RING_8SEATS))
    assert led.seat_zones.seats_mapped() == 2 and led.seat_zones.unmapped() == 7


# ------------------------------------------------------------------------------------------------------------------ the boot's own physical events
def test_the_capture_window_books_the_pairs_it_maps_under_a_scope_and_drops_it(monkeypatch):
    from test_formhp_seats_dyn_1109 import _born_zoned

    drv, _t = _born_zoned(mapped=False)                                      # hot 7 / floor 3 / 2 pairs
    z = vl.SeatZones(pairs=2, step=2, cap_seats=6, floor_seats=2, gdn_pair_mib=216.0, ring_pair_mib=0.0)
    led = _bare_ledger(z)
    seen = {}
    with FS.capture_window(driver=drv, zero=lambda p, n: None):
        seen["scope"] = dict(led.scopes)
        seen["booked"] = led.booked_mib("serve")
    assert seen["scope"] == {vl.SEAT_CAPTURE_SCOPE: pytest.approx(2 * 216.0)}
    assert seen["booked"] == pytest.approx(led.booked_mib("serve", with_scopes=False) + 432.0)
    assert led.scopes == {} and z.unmapped() == 2                            # released; the credit stands


def test_no_zone_born_or_no_ring_arenas_no_credit_for_what_is_not_virtual(caplog):
    bp = _plan(8)
    led = _arm(bp)
    credit0 = led.seat_live_numbers()[2]
    vl.seat_zones_verify(True, True, "all fine")
    assert led.seat_live_numbers()[2] == pytest.approx(credit0)
    vl.seat_zones_verify(True, False, "ring arenas are plain tensors")      # the ring is whole: its part of the credit goes
    z = led.seat_zones
    assert z.ring_pair_mib == 0.0 and led.seat_live_numbers()[2] == pytest.approx(3 * z.gdn_pair_mib)
    vl.seat_zones_verify(False, False, "no zone born: the GDN pool is whole")
    assert led.seat_zones.unmapped() == 0 and vl.SEAT_ZONE_NAME not in led.entries and led.seat_live_numbers()[2] == 0.0
    cfg, live, credit = led.seat_live_numbers()
    assert cfg == pytest.approx(live)


def _bare_ledger(z):
    booking = vl.CardBooking(card=0, role="host", total_mib=32607, user_reserve_mib=0, oom_step_mib=0, oom_note="", remainder_mib=0, remainder_note="", side_mib={})
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=booking, mem=FakeMem(), path=None, async_io=False)
    led.seat_zones_arm(z, "test")
    vl._CARD["ledger"] = led
    return led


def test_the_fallback_that_maps_every_pair_books_the_old_cap(monkeypatch):
    from test_formhp_seats_review_1109 import _engaged_world

    drv, a, sched = _engaged_world(monkeypatch, [1, 2, 3, 4])               # a ladder the engage refuses -> the old all-mapped state
    z = vl.SeatZones(pairs=2, step=2, cap_seats=6, floor_seats=2, gdn_pair_mib=216.0, ring_pair_mib=0.0)
    led = _bare_ledger(z)
    assert z.unmapped() == 2 and vl.SEAT_ZONE_NAME in led.entries
    rt = FS.try_engage(sched, driver=drv, executor=lambda: SyncExecutor(), tms=None, zero=lambda p, n: None, fence=lambda: None)
    assert rt is None
    assert z.unmapped() == 0 and vl.SEAT_ZONE_NAME not in led.entries       # every pair mapped again: the booking is the cap, as before


# ------------------------------------------------------------------------------------------------------------------ the effect line
def test_feature_effect_ledger_live_names_configured_against_live_mib(caplog):
    rt, led, ops, boss, ex, log = _world()
    rt.want(3)
    rt.tick(3)
    f = fe._FEATURES[vl.SEAT_FE]
    assert f.hyp.metric == "credit_mib" and not f.hyp.lower_is_better
    cfg, live, credit = _cfg_live(led)
    assert f.samples["booked_configured_mib"][-1] == pytest.approx(cfg) and f.samples["booked_live_mib"][-1] == pytest.approx(live)
    assert f.samples["metric"][-1] == pytest.approx(credit) and f.samples["pairs_mapped"][-1] == 1 and f.samples["card"][-1] == 0
    ev = fe.evaluate(f, 60.0)
    assert ev["verdict"] == "OK" and "booked_configured_mib=" in ev["extra"] and "booked_live_mib=" in ev["extra"] and "card=0" in ev["extra"]


# ------------------------------------------------------------------------------------------------------------------ review 1110 (review, GELB): A1 A2 A3 A4 A6
def test_t1_the_chunk_fit_ceiling_already_holds_the_pair_when_the_map_is_in_work():
    """The consumer, not only the entry: ``hard_room_mib`` (CHUNK-FIT's ceiling) after ``want()`` and before ``drain()`` -- the map is in work, the pages come."""
    rt, led, ops, boss, ex, log = _world(hold=True)
    ex.release()
    rt.tick(0)
    room0 = led.hard_room_mib("test hold")
    assert rt.want(3) == 2 and rt.inflight is not None and not ops.at_map            # the map thread has not run
    room1 = led.hard_room_mib("test hold")
    assert room0 - room1 == pytest.approx(led.seat_zones.book_pair_mib())            # the ceiling fell by the pair at its measured price before the first page
    ex.release()
    rt.tick(3)
    assert led.hard_room_mib("test hold") == pytest.approx(room1)


def test_t2_the_credit_is_never_above_the_runtime_and_each_mapped_pair_costs_the_measured_price():
    rt, led, ops, boss, ex, log = _world()
    z = led.seat_zones
    assert z.phys_pair_mib == 704.0 and z.pair_mib() <= z.phys_pair_mib and z.book_pair_mib() >= z.plan_pair_mib()
    booked = []
    for n in (1, 3, 5, 7):
        rt.want(n)
        rt.tick(n)
        booked.append(_cfg_live(led)[1])
    assert z.n_mapped() == 3
    # every mapped pair is booked at the runtime's measured 704 (not the plan's 614): booked(k) - booked(0) == k x 704 for the seat share
    base = booked[0]
    assert [round(b - base, 3) for b in booked] == [0.0, 704.0, 1408.0, 2112.0]
    # a runtime that holds LESS than the plan priced: the credit per pair is the runtime's (min), the booking per pair the plan's (max)
    led.seat_zones_physical(300.0, "test")
    assert z.pair_mib() == 300.0 and z.credit_mib() <= 300.0 * z.pairs and z.book_pair_mib() == z.plan_pair_mib() and z.surcharge_mib() == 0.0
    # the floor seats' ring: mapped from the boot, priced by the plan below the measured 240 MiB a seat -> the gap is booked
    led.seat_zones_physical(704.0, "test", ring_seat_mib=240.0)
    plan_ring_seat = z.ring_pair_mib / z.step
    assert z.surcharge_mib() == pytest.approx(z.n_mapped() * (704.0 - z.plan_pair_mib()) + z.floor_seats * (240.0 - plan_ring_seat))


def test_t2_mutant_without_the_min_is_red(monkeypatch):
    def invariant():
        rt, led, ops, boss, ex, log = _world()
        led.seat_zones_physical(300.0, "test")
        assert led.seat_zones.pair_mib() <= 300.0, "a pair is credited for bytes the runtime does not free"

    invariant()
    monkeypatch.setattr(vl.SeatZones, "pair_mib", lambda self: self.plan_pair_mib())          # the mutant: the credit at the plan's price whatever the runtime holds
    with pytest.raises(AssertionError, match="credited for bytes"):
        invariant()


def test_t3_a_grow_that_would_leave_less_than_the_hard_floor_free_waits_for_an_event_and_never_submits():
    """A1: the seat path looks at the card at the planning event -- the Bestandsschutz (n <= 6) maps nothing without it."""
    rt, led, ops, boss, ex, log = _world()
    floor = rt._phys_floor_mib()
    assert floor >= 1040.0                                                   # the ledger's floor (user reserve 0 + near-OOM 400 + the host's OOM step 640) beats the Hauptverteiler's 400
    free = [floor + 704.0 + 100.0]
    rt.driver_free = lambda: free[0]
    assert rt.want(3) == 2 and rt.inflight is not None                      # free - 704 = floor + 100 >= floor: the first seat above the floor fits
    rt.tick(3)
    free[0] = floor + 100.0                                                  # its pages are there now: the driver's free is what is left
    asks, rets = len(boss.asks), len(boss.returns)
    assert rt.want(5) == 4 and rt.inflight is None and len(ops.at_map) == 1  # floor + 100 - 704 < floor: no submit, nothing booked for the pair
    # formhp-sitze2-1111 A2: the Verteiler is asked FIRST now (before any room is made), so his book runs even when the room afterwards cannot come; when it cannot, the SAME
    # booking goes back with the SAME MiB (seat_return). Old expectation: len(boss.asks) == asks (he was not asked at all below the line). waits/phys_waits, no submit, no
    # mapping and the event-only repeat stay EXACTLY as before -- only the ask/return pair around the wait is new.
    assert rt.stats["waits"] == 1 and rt.stats["phys_waits"] == 1 and len(boss.asks) == asks + 1 and len(boss.returns) == rets + 1, \
        "the Hauptverteiler is asked first; the booking for the map that cannot fit goes back"
    assert boss.returns[-1][2] == boss.asks[-1].mib, "the return undoes exactly this ask's MiB in his seat account"
    assert led.seat_zones.mapped == {0}
    for _ in range(20):                                                      # asked again only after an EVENT, never a clock
        assert rt.want(5) == 4
    assert rt.stats["phys_waits"] == 1
    free[0] = floor + 2000.0                                                 # bytes came back (an event: a seat returned / redistributed)
    rt.event("redistribute")
    assert rt.want(5) == 4 and rt.inflight is not None
    rt.tick(5)
    assert rt.granted == 6 and led.seat_zones.mapped == {0, 1}


def test_t3_mutant_no_physical_check_is_red(monkeypatch):
    monkeypatch.setattr(FS.SeatRuntime, "_phys_fits", lambda self, need: (True, "mutant"))
    rt, led, ops, boss, ex, log = _world()
    rt.driver_free = lambda: 100.0
    rt.want(3)
    with pytest.raises(AssertionError, match="no submit"):
        assert rt.inflight is None, "no submit below the hard floor"


def test_t3_an_unreadable_free_is_not_a_stall_and_a_floor_of_the_ledger_counts():
    rt, led, ops, boss, ex, log = _world()
    assert rt._phys_free_mib() is None                                      # no CUDA in the test: unreadable -> the check passes (named at debug), the seat path stays alive
    assert rt._phys_fits(704.0)[0] and rt._phys_fits(0.0)[0]
    floor = rt._phys_floor_mib()
    assert floor >= 400.0
    rt.driver_free = lambda: floor + 704.0 + 100.0
    assert rt._phys_fits(704.0)[0] and not rt._phys_fits(805.0)[0]


def test_t4_a_failed_map_over_a_partly_mapped_pair_keeps_it_booked_in_the_ledger_and_the_hauptverteiler():
    from test_formhp_seats_dyn_1109 import _born_zoned

    _born_zoned(mapped=False)                                               # hot 7 / floor 3 / 2 pairs, the zones born unmapped
    z = vl.SeatZones(pairs=2, step=2, cap_seats=6, floor_seats=2, gdn_pair_mib=216.0, ring_pair_mib=0.0)
    led = _bare_ledger(z)
    zp = _zp(cap=6)
    a = _alloc(size=40, hot=zp.a_cap)
    ex = SyncExecutor()
    ops = types.SimpleNamespace(map_pair=lambda p: (_ for _ in ()).throw(RuntimeError("cuMemCreate OOM")), apply_posts=lambda s: 0)
    mapper = FS.SeatMapper(ops, lambda: ex)
    boss = FakeBoss()
    rt = FS.SeatRuntime(zp, a, mapper, per_pair_mib={0: 220.0}, boss=boss, fence=lambda: Fence([]))
    rt.mapped_pairs = rt._cap_pairs = 0
    FS.install(rt)
    rt.engaged = True
    S.zone_state()["zones"]["hot"]["part"] = {0: [True, False, False, False]}      # pair 0: a failed unmap left ranges mapped (zone_map would map only the missing ones)
    rt.want(3)
    rt.tick(0)
    assert rt.stats["map_failed"] == 1 and rt.granted == 2
    assert z.mapped == {0}, "the partly mapped pair still holds pages: it stays booked"
    assert boss.returns[-1][2] == {0: 0.0}, "the Hauptverteiler books it too: nothing is returned for the partly mapped pair"
    # a pair with NO pages is given back (the plain failure of before)
    S.zone_state()["zones"]["hot"]["part"] = {}
    z.mapped = set()
    rt.stats["map_failed"] = 0
    rt._blocked_n = 0
    rt._event_since_block = True
    rt.want(3)
    rt.tick(0)
    assert z.mapped == set() and boss.returns[-1][2] == {0: 220.0}


def test_t5_a_watch_sample_inside_the_capture_window_does_not_teach_the_remainder_the_capture_scope():
    z = vl.SeatZones(pairs=2, step=2, cap_seats=6, floor_seats=2, gdn_pair_mib=216.0, ring_pair_mib=0.0)

    def learned_inside_the_window():
        led = _bare_ledger(z)
        led.seat_capture_open(2)
        got = []
        led._learn = lambda phase, v, now=None: got.append(float(v))
        led.serve_t0 = 1.0
        used = led.booked_mib("serve", with_scopes=False) + 2 * 216.0          # the real card holds the entries AND the pairs the capture mapped
        s = vl.Sample(5.0, int((32607 - used) * MIB), 32607 * MIB, 0, 0, 0)
        led._evaluate("serve", s, 5.0)
        return got

    got = learned_inside_the_window()
    assert got and abs(got[-1]) < 1.0, f"the capture scope was learned as a deviation: {got}"


def test_t5_mutant_the_scope_left_out_of_the_learning_basis_is_red(monkeypatch):
    monkeypatch.setattr(vl.CardLedger, "_learn_booked", lambda self: self.booked_mib("serve", with_scopes=False))
    with pytest.raises(AssertionError, match="learned as a deviation"):
        test_t5_a_watch_sample_inside_the_capture_window_does_not_teach_the_remainder_the_capture_scope()


def test_a6_the_boot_record_names_the_basis_it_learned_on():
    rt, led, ops, boss, ex, log = _world()
    rec = led.boot_record()
    assert rec["seat_live"] is True and rec["seat_net_mib"] == pytest.approx(led.seat_zones.net_mib(), abs=0.1)
    peer = _arm(_plan(8), "peer1", rank=1)
    assert peer.boot_record()["seat_live"] is False and peer.boot_record()["seat_net_mib"] == 0.0


# ------------------------------------------------------------------------------------------------------------------ mutants
_orig_ledger_seat = FS._ledger_seat
_orig_submit = FS.SeatMapper.submit
_orig_map_done = FS.SeatRuntime._map_done


def _scenario():
    """The 7xc3c shape: armed, engaged, 3 live seats. -> (the plan's configured booking, what the ledger books at serve, ops, led)."""
    rt, led, ops, boss, ex, log = _world()
    rt.want(3)
    rt.tick(3)
    return led.test_configured, led.booked_mib("serve", with_scopes=False), ops, led


def _assert_books_live(configured, booked, ops, led):
    assert booked < configured - 1000.0, "the book holds the configured seats"
    assert ops.at_map and ops.at_map[-1][2] == led.seat_zones.unmapped(), "the pair was not booked before its pages were made"


def test_the_scenario_books_live_and_ahead():
    cfg, booked, ops, led = _scenario()
    _assert_books_live(cfg, booked, ops, led)
    z = led.seat_zones
    assert booked == pytest.approx(cfg - 2 * z.pair_mib() + (z.book_pair_mib() - z.plan_pair_mib()))   # 3 live seats = 1 pair mapped: 4 of 8 seats booked, the other 4 seats' price not


def test_mutant_books_the_configured_cap_is_red(monkeypatch):
    monkeypatch.setattr(vl.CardLedger, "_seat_apply", lambda self, ev, why="", pairs=(): None)      # the 7xc3c ledger: the plan's posts at the configured cap, no credit entry
    with pytest.raises(AssertionError, match="holds the configured seats"):
        _assert_books_live(*_scenario())


def test_mutant_no_booking_ahead_of_the_pages_is_red(monkeypatch):
    def late_submit(self, job):    # the booking at the map's END (as the unmap's), not at the submit
        exe = self.executor()
        exe.submit(self._run, job)

    def late_done(self, job, defer_ring=False):
        out = _orig_map_done(self, job, defer_ring)
        _orig_ledger_seat("map", job.pairs, "late")
        return out

    monkeypatch.setattr(FS.SeatMapper, "submit", late_submit)
    monkeypatch.setattr(FS.SeatRuntime, "_map_done", late_done)
    with pytest.raises(AssertionError, match="not booked before its pages were made"):
        _assert_books_live(*_scenario())


def test_mutant_unmap_does_not_give_back_is_red(monkeypatch):
    monkeypatch.setattr(FS, "_ledger_seat", lambda ev, pairs=(), why="", pair_mib=None, ring_seat_mib=None: None if ev == "unmap" else _orig_ledger_seat(ev, pairs, why, pair_mib, ring_seat_mib))
    rt, led, ops, boss, ex, log = _world()
    rt.want(3)
    rt.tick(3)
    live_one = _cfg_live(led)[1]
    rt.note_request_end()
    rt.tick(1)
    rt.tick(1)
    assert rt.granted == 2
    with pytest.raises(AssertionError, match="still booked"):
        assert _cfg_live(led)[1] < live_one - 1.0, "the unmapped pair is still booked"
