# SPDX-License-Identifier: Apache-2.0
"""formhp-v100lend-host-1110: the HOST side of the V100 lending (-§5.7, nachtrag 10.11.; goal: PF2b prefill over ALL FIVE cards).

  T1  CARD <-> TIER (N9): a V100 is card 3 = tier 4 (card + 1). ``tier = int(card)`` in the room's start / return / its ledger calls made card 3 the CPU tier. One function
      (``_tier_of_card``), used everywhere; the start / return / tell / ack paths run end to end on a V100 card.
  T2  the YIELD: what a tail gives back is whole granules inside it (``yield_bytes``), parse / registry of the join's geometry, the tail plan priced by yield
      (few big tails, not many small ones: a tail shorter than a granule yields 0).
  T3  ``peer_room_boss_info``: the V100 tiers are rows (ceiling = the yield above max(pinned, ring seed), lend_ok only with a registered geometry that matches the tier map),
      ``tail_free_fn``.
  T4  the household: ``_v100_refresh`` sets lend_ok / ceiling / the price of a place; free_effective = NVML - (room - stage) (the room is IN the driver's free); a standing room is
      not added to the decision's base again (``room_in_nvml``).
  T5  ``book_episode``: ONE place account (no victim home counted twice, the lenders' own free tail homes leave), the bound of every lender BEFORE the victim jobs, the release
      rooms started in the same event (all or nothing), ``episode_end`` sends them back, the 5090's ticks never do.
  T7  the V100's per-episode window: descriptor from the host's lease slot -> map -> providers -> dropped at the END (the NACK classes / NACK_VRAM are pf2bfix2-1110's);
      the ARM waits for the room's ``lent``; the planner's ceiling.

CPU only (fakes over the real planning / booking functions). One file, plain pytest, never -n."""
from __future__ import annotations

import os
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_vramboss_s4d_1109 as S4  # noqa: E402
from flliper.srt import formhp_peer_rows as pr  # noqa: E402
from flliper.srt import formhp_pf2b_epreg as epreg  # noqa: E402
from flliper.srt import formhp_peer_vramask as nv2  # noqa: E402
from flliper.srt import formhp_peer_release as rel  # noqa: E402
from flliper.srt import formhp_v100_room as vr  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

T4, T5 = S4.T4, S4.T5
MIB = 1 << 20
BDF = {3: "0000:41:00.0", 4: "0000:42:00.0"}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    for k in ("FLLIPER_FORMHP_PEER_RELAY", "FLLIPER_FORMHP_VRAMBOSS_PEER_BACK", "FLLIPER_FORMHP_VRAMHAUS_V100"):
        monkeypatch.delenv(k, raising=False)

    def wipe():
        vh.reset_for_tests()
        vh._LOG.keep_lines = 400
        vh._LOG.lines.clear()
        pr.reset_for_tests()
        vr.reset_for_tests()
        rel.reset_for_tests()
        nv2.reset_for_tests()
        sc._AUX_TL.snap = None
    wipe()
    yield
    wipe()


@pytest.fixture
def ctl(monkeypatch):
    from flliper.srt.layers.moe import formhp_control as fc

    monkeypatch.setattr(fc, "tier_map_digest", lambda m, prefer_host=False: 0)
    return S4._fake_control()


def geo_dict(cap=4, layers=2, per_sub=262144, granule=MIB, nsh=4):
    """The join's ``vram.geometry`` (contract §5.1) of a toy V100: ONE VMM field, every layer's block starts on the granule: one expert = nsh x per_sub bytes."""
    off, lay = 0, []
    for l in range(layers):
        lay.append([l, off, cap])
        off += cap * nsh
    return {"v": 2, "backend": "release", "why": "registered", "granule": granule, "chunk": granule, "nsh": nsh,
            "fields": {"w13": {"per_sub": per_sub, "vmm": 1}, "g13": {"per_sub": 8, "vmm": 0}}, "layers": lay, "expert_bytes": nsh * (per_sub + 8)}


BIG = 262144 * 128          # one expert = 128 MiB: a layer's 4 slots give 512 MiB, both layers 1024 MiB


def world(per_sub=262144):
    """The s4d world (2 layers, tier 4 / 5 = V100 a / b with 4 homes per layer, 2 used) with the join's geometry of BOTH V100 registered."""
    d = S4._world()
    d.executor._pinned = lambda l: ()
    for card in (3, 4):
        ok, why = rel.register(card, geo_dict(per_sub=per_sub))
        assert ok, why
    return d


def attach(d, ctl):
    S4._attach(d, ctl)
    pr.register_host_driver(d)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# T1  card <-> tier
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_t1_the_one_mapping_is_the_exact_inverse_and_agrees_with_the_other_two():
    from flliper.srt.layers.moe.formhp_peer_cold import tier_of_card

    for card in (0, 1, 2, 3, 4):
        t = sc._tier_of_card(card)
        assert sc._card_of_tier(t) == card == vh.card_of_tier(t) and t == tier_of_card(card), card
    assert sc._tier_of_card(3) == 4 and sc._tier_of_card(4) == 5            # v100a / v100b
    assert sc._tier_of_card(1) == 1 and sc._tier_of_card(2) == 2            # the 3080s: card == tier
    assert sc._tier_of_card(3) != 3                                          # tier 3 is the CPU


def test_t1_a_room_on_card_3_is_keyed_by_tier_4_start_and_return(ctl, monkeypatch):
    monkeypatch.setenv(sc.PEER_ROOM_EMPTY_NOW_ENV, "0")                     # the plan thread's way, as a tail WITH experts goes: a room that is still on its way out
    d = world()
    attach(d, ctl)
    assert d._peer_room_start(3, {}, 3.0) is None, "card 3 as tier 3 = the CPU: 'kein tauschender Peer'"
    info = d.peer_room_info()
    assert set(info) == {T4} and info[T4]["state"] == "want-out"            # the room lives under the TIER
    assert d._peer_room_start(3, {}, 3.0).startswith("auf Karte 3 läuft schon")
    # the episode ends before the room landed: the executor (called with the CARD) aborts the room of TIER 4 and lifts its bound
    assert d._peer_room_exec_return(3, "episode ended") is True
    assert d.peer_room_info() == {} and not d.__dict__.get("_peer_bound")
    # 3080: card == tier
    assert d._peer_room_start(1, {}, 3.0) is None and set(d.peer_room_info()) == {1}


def test_t1_an_empty_tail_on_card_3_is_lent_at_its_request_under_tier_4(ctl):
    """formhp-peerroom-empty-1126 (238): a tail that holds no expert (this world's: two homes of four in use) needs no job, its LEND goes out with the request -- to TIER 4, and a room whose LEND is on the
    wire is not aborted: it comes back behind the card's answer."""
    d = world()
    attach(d, ctl)
    assert d._peer_room_start(3, {}, 3.0) is None
    assert {t: e["state"] for t, e in d.peer_room_info().items()} == {T4: "lend-sent"}
    cells, _kind, job = ctl.sent[-1]
    assert (cells[:, 2] == T4).all() and (job & 3) == pr.OP_LEND_ROOM
    assert d._peer_room_start(3, {}, 3.0).startswith("auf Karte 3 läuft schon")


def test_t1_the_ledger_is_told_the_card_not_the_tier(monkeypatch):
    d = world()
    seen = []
    monkeypatch.setattr(vh.BOSS, "peer_room_landed", lambda card, ok, why="": seen.append(("landed", card)))
    monkeypatch.setattr(vh.BOSS, "note_ack_ms", lambda card, kind, ms: seen.append(("ack", card)))
    sc.CascadeSwapDriver._peer_room_tell(d, "peer_room_landed", T4, True, "x")
    sc.CascadeSwapDriver._peer_room_tell(d, "note_ack_ms", T5, "lend", 3.0)
    sc.CascadeSwapDriver._peer_room_tell(d, "peer_room_landed", 1, True, "x")
    assert seen == [("landed", 3), ("ack", 4), ("landed", 1)]


@pytest.mark.parametrize("way", ["with the request", "by the plan thread"])
def test_t1_the_whole_v100_room_runs_through_lend_ack_return(ctl, monkeypatch, way):
    monkeypatch.setenv(sc.PEER_ROOM_EMPTY_NOW_ENV, "1" if way == "with the request" else "0")
    d = world()
    attach(d, ctl)
    assert vh.BOSS.peer_room_lend(3, {}, 3.0, "test") is True               # starter -> tier 4, the book entry under CARD 3
    seq = d.peer_room_info()[T4]["seq"]
    assert 3 in vh.BOSS._peer_room and T4 not in vh.BOSS._peer_room
    # an empty tail (free homes): the LEND goes out at once, with the request or with the plan thread's empty plan, and once only
    assert d._launch_peer_moves([], f"peer-out:{T4}:{seq}") is (way == "by the plan thread")
    assert d.peer_room_info()[T4]["state"] == "lend-sent" and sum((j & 3) == pr.OP_LEND_ROOM for _c, _k, j in ctl.sent) == 1
    cells, kind, job = ctl.sent[-1]
    assert (cells[:, 2] == T4).all() and (job & 3) == pr.OP_LEND_ROOM
    d._peer_room_poll()                                                      # the ack is read at the next plan boundary
    assert d.peer_room_info()[T4]["state"] == "lent" and vh.BOSS._peer_room[3]["state"] == "lent"   # RED when the tell carried the tier: the book keeps 'out'
    assert vh.BOSS.peer_room_return(3, "PF2b episode end") > 0.0            # card 3 -> tier 4 -> want-return
    assert d.peer_room_info()[T4]["state"] == "want-return"
    d._peer_room_poll()
    cells, _k, job = ctl.sent[-1]
    assert (cells[:, 2] == T4).all() and (job & 3) == pr.OP_RETURN


# ---------------------------------------------------------------------------------------------------------------------------------------------
# T2  the yield, the geometry, the tail plan
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_t2_yield_is_whole_granules_inside_the_tail():
    f = (("w13", 100),)                                    # nsh 1, granule 1000, a layer of 25 slots at off 0: block [0, 2500)
    y = lambda t: rel.yield_bytes(1000, 1, f, 0, 25, t)    # noqa: E731
    assert [y(t) for t in (0, 1, 5, 8, 14)] == [0, 0, 0, 0, 0]       # a tail shorter than a granule (and one that does not cover a whole one) gives NOTHING back
    assert y(15) == 1000 and y(20) == 1000 and y(25) == 2000         # [1000, 2500): the granule [1000, 2000) is whole; [2000, 3000) is not
    assert y(99) == y(25) and y(-3) == 0                              # clamped to the layer
    assert rel.yield_bytes(1000, 1, f, 7, 25, 25) == 2000             # a layer that starts 700 B into the field: [700, 3200) holds the whole granules [1000, 3000) -> 2000
    two = (("w13", 100), ("w2", 50))
    assert rel.yield_bytes(1000, 1, two, 0, 25, 25) == 2000 + 1000   # w2: [0, 1250) -> one granule; summed over the fields
    assert rel.yield_bytes(1000, 4, f, 0, 25, 4) == 1000             # nsh 4: 4 slots = [8400, 10000): the granule [9000, 10000) is whole
    assert rel.yield_bytes(1000, 4, f, 0, 25, 10) == 4000            # [6000, 10000)


def test_t2_parse_and_registry():
    g, why = rel.parse_geometry(geo_dict())
    assert g is not None and why == "" and g.fields == (("w13", 262144),) and g.cap_of(1) == 4 and g.layer(0) == (0, 4) and g.layer(9) is None
    assert g.expert_bytes == 4 * (262144 + 8)                         # NSH x the sum over ALL fields: this card's place price
    for bad, frag in ((None, "no vram.geometry"), ({**geo_dict(), "why": "no-vmm"}, "reports no geometry"), ({**geo_dict(), "backend": "pool"}, "not 'release'"),
                      ({**geo_dict(), "v": 1}, "version"), ({k: v for k, v in geo_dict().items() if k != "layers"}, "malformed"),
                      ({**geo_dict(), "layers": []}, "empty")):
        gg, why = rel.parse_geometry(bad)
        assert gg is None and frag in why, (frag, why)
    assert rel.register(3, None)[0] is False and not rel.ready(3) and "no vram.geometry" in rel.why_not(3)
    assert rel.register(3, geo_dict())[0] is True and rel.ready(3)
    rel.mark_bad(3, "cap mismatch")
    assert not rel.ready(3) and rel.why_not(3) == "cap mismatch"


def _tail_world(costs, L=4, cap=8):
    tier_of = np.full((L, cap), 9, np.uint8)
    slot_of = np.full((L, cap), -1, np.int16)
    for l in range(L):
        tier_of[l, :] = 7
        slot_of[l, :] = np.arange(cap)
    heat = np.tile(np.asarray(costs, np.float64), (L, 1))
    return tier_of, slot_of, heat


def test_t2_the_yield_plan_takes_few_big_tails_not_many_small_ones():
    SB = 1 << 20
    costs = [5, 5, 5, 5, 5, 5, 5, 1]                      # per slot: the TOP slot (7) of every layer is the cheapest, the rest 5
    tier_of, slot_of, heat = _tail_world(costs)
    yf = lambda l, n: (n // 4) * 4 * SB                   # noqa: E731  a granule = 4 slots: a tail < 4 slots gives back nothing
    old = vr.peer_tail_plan(tier_of, slot_of, heat, 7, [8] * 4, SB, 4 * SB, 0)
    assert len(old[0]) == 4 and all(k == 7 for k in old[0].values())   # slot by slot: one cheap slot in EVERY layer = 4 slots that give back NOTHING
    kept, h, moves = vr.peer_tail_plan(tier_of, slot_of, heat, 7, [8] * 4, SB, 4 * SB, 0, yield_fn=yf)
    assert len(kept) == 1 and list(kept.values()) == [4]                # one layer, four slots: the yield reaches the need
    assert sum(yf(l, 8 - k) for l, k in kept.items()) >= 4 * SB and moves == 4 and h == pytest.approx(16.0)
    # the first extension of a layer is the SMALLEST tail with yield > 0 (no minimum range)
    kept2, _h, _m = vr.peer_tail_plan(tier_of, slot_of, heat, 7, [8] * 4, SB, 1, 0, yield_fn=yf)
    assert list(kept2.values()) == [4]
    # impossible: more than the arena gives -> nothing; pinned experts in the top slots exclude the layer
    assert vr.peer_tail_plan(tier_of, slot_of, heat, 7, [8] * 4, SB, 33 * SB, 0, yield_fn=yf) == ({}, float("inf"), 0)
    pin = lambda l: {7} if l < 3 else ()                   # noqa: E731  (expert id == slot id here)
    k3, _h, _m = vr.peer_tail_plan(tier_of, slot_of, heat, 7, [8] * 4, SB, 4 * SB, 0, pin, yield_fn=yf)
    assert list(k3) == [3]


# ---------------------------------------------------------------------------------------------------------------------------------------------
# T3  peer_room_boss_info
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_t3_the_v100_rows_ceiling_is_the_yield_and_lend_ok_needs_the_geometry(ctl):
    d = world()
    attach(d, ctl)
    info = pr.peer_room_info()
    assert set(info) == {1, 2, 3, 4}
    r3 = info[3]
    assert r3["backend"] == "release" and r3["lend_ok"] is True and r3["geometry"] is True and r3["tier"] == T4
    assert r3["ceiling_mib"] == pytest.approx(8.0)                      # 2 layers x a 4-slot tail x 1 MiB (one expert = 1 MiB of the VMM field)
    assert info[1]["backend"] == "pool"
    d.executor._pinned = lambda l: frozenset({8})                       # an expert of tier 4 pinned in both layers (id 8 = slot 0): the tail above it is 3 slots
    d._spare_gen = getattr(d, "_spare_gen", 0) + 1                      # (the mirror's cache is per placement generation: a changed pin set is a new one)
    assert pr.peer_room_info()[3]["ceiling_mib"] == pytest.approx(6.0)
    d.executor._pinned = lambda l: ()
    d._spare_gen += 1
    # the free homes INSIDE a planned tail leave with it: a 3 MiB tail takes 3 free slots (2 free homes per layer), nobody has to move
    assert pr.peer_room_info()[3]["tail_free_fn"](3.0) == 3
    # the tier map disagrees with the peer's cap -> no-geometry for the boot, named, the card lends nothing
    d._caps[(0, T4)] = 5
    d._spare_gen += 1
    r3 = pr.peer_room_info()[3]
    assert r3["lend_ok"] is False and r3["ceiling_mib"] == 0.0 and "layer 0" in rel.why_not(3) and not rel.ready(3)
    # a card without any geometry: a row, but nothing to lend
    assert pr.peer_room_info()[4]["lend_ok"] is True
    rel.reset_for_tests()
    r4 = pr.peer_room_info()[4]
    assert r4["lend_ok"] is False and r4["ceiling_mib"] == 0.0 and r4["geometry"] is False and "geometry" in r4["why_no_geometry"]
    assert d._peer_slot_bytes(T4) == d._peer_slot_bytes()                # no geometry: the 3080's price as before


def test_t3_the_place_price_of_a_v100_is_its_own():
    d = world()
    assert d._peer_slot_bytes(T4) == 4 * (262144 + 8)                   # expert_bytes of the join
    assert d._peer_slot_bytes(1) == d._peer_slot_bytes()                # a 3080: expert_layer_bytes as before


# ---------------------------------------------------------------------------------------------------------------------------------------------
# T4  the household
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _word(free, swap=0, stage=0, seq=1):
    return (vh.V100_VRAM_TAG << 56) | ((seq & 0xFF) << 48) | ((stage & 0xFFFF) << 32) | ((swap & 0xFFFF) << 16) | (free & 0xFFFF)


class _Src:
    def __init__(self, free=1047, stage=0):
        self.free, self.stage = free, stage
        import time

        self.t = time

    def __call__(self):
        return _word(self.free, 0, self.stage), self.t.monotonic_ns()


def reg(card, src, nvml_free=None, stage=None):
    vh.register_v100(card, src, total_mib=16384.0, label=f"seat {card}", plan_mib=11000.0, bdf=BDF[card])
    if nvml_free is not None:
        def client(bdfs):
            nv2._TL.last_reply = {"t_ns": 1, "stage_mib": stage, "age_ms": 0.1} if stage is not None else None
            return {b: (float(nvml_free[b]), 16384.0) for b in bdfs}
        nv2.set_client(client)


def test_t4_the_household_lends_with_a_geometry_and_prices_a_place_by_its_card(ctl):
    d = world(BIG)
    attach(d, ctl)
    s3 = _Src(1047)
    reg(3, s3)
    h = vh.get(3)
    assert h is not None and h.snapshot.room_in_nvml is True and h.snapshot.lend_ok is True       # RED when armed with lend_ok=False (the V100 never lent)
    vh.mark_planning_event()                                                                        # the scheduler thread's planning event: the ceiling is set here
    h = vh.get(3)
    assert h.snapshot.room_ceiling_mib == pytest.approx(1024.0)                                     # 2 layers x 4 slots x 128 MiB
    assert h.snapshot.slot_mib == pytest.approx(128.0, rel=1e-3) and h.snapshot.move_mib == h.snapshot.slot_mib
    assert vh.v100_lend_ceiling(3) == pytest.approx(1024.0)
    rel.reset_for_tests()                                                                            # no geometry: lend_ok False, the planner's ceiling 0
    vh.get(3)
    assert vh.get(3).snapshot.lend_ok is False and vh.v100_lend_ceiling(3) == 0.0


def test_t4_free_effective_is_nvml_minus_the_rooms_unused_part(ctl):
    d = world(BIG)
    attach(d, ctl)
    reg(3, _Src(1047, stage=0), nvml_free={BDF[3]: 2000.0}, stage=150)
    h = vh.get(3)
    with h._lock:
        h._publish(owners={**dict(h.snapshot.owners), vh.ROOM: 400.0})       # a room of 400 MiB stands (its tail is released: it is IN the 2000)
    assert vh.v100_event_ask()[3].free == pytest.approx(2000.0 - (400.0 - 150.0))   # the planning event's ask: the stage took 150 of the room, 250 unused must not count as free a second time
    assert vh.get(3).snapshot.free_mib == pytest.approx(1750.0)
    # the booking after that event lends MORE room: the reading is a snapshot of the event, so is the room it was corrected by -- the later booking does not move it (no double count)
    with h._lock:
        h._publish(owners={**dict(h.snapshot.owners), vh.ROOM: 1024.0})
    assert vh.get(3).snapshot.free_mib == pytest.approx(1750.0)                # RED when the correction used the CURRENT room: 2000 - 1024 = 976, the booked room taken off a second time
    reg(3, _Src(1047, stage=0), nvml_free={BDF[3]: 2000.0}, stage=1100)         # the next event (room 1024 standing): the stage filled MORE than the room (its own free too): nothing unused
    assert vh.v100_event_ask()[3].free == pytest.approx(2000.0)
    assert vh.get(3).snapshot.free_mib == pytest.approx(2000.0)


def test_t4_a_standing_room_is_not_added_to_the_base_again(ctl):
    d = world(BIG)
    attach(d, ctl)
    reg(3, _Src(1047))
    vh.get(3)
    vh.mark_planning_event()
    h = vh.get(3)
    h.measure(room_ceiling_mib=10000.0)                       # (the ceiling would cap the second arithmetic below: lift it for this arithmetic test)
    ask = vh.Ask("pf2b", 1000.0, min_mib=1000.0, need_src="priced", rows=0, may_lend=True)
    g1 = vh.BOSS.pass_start(h, ask, dry=True)
    assert g1.ok and g1.room_target_mib == pytest.approx(1024.0, rel=1e-3) and g1.room_delta_mib == pytest.approx(1024.0, rel=1e-3)
    with h._lock:
        h._publish(owners={**dict(h.snapshot.owners), vh.ROOM: 1024.0})
    # free_effective is the free BEFORE the room (the room's unused part is taken off): the same ask must find its room already there, not ask for 1024 + 977 more
    g2 = vh.BOSS.pass_start(h, ask, dry=True)
    assert g2.ok and abs(g2.room_delta_mib) < 1.0 and g2.room_target_mib == pytest.approx(1024.0, rel=1e-3)
    # a 3080-like account (room NOT in free) keeps the old arithmetic: the standing room is part of the base
    with h._lock:
        h._publish(room_in_nvml=False)
    g3 = vh.BOSS.pass_start(h, ask, dry=True)
    assert g3.room_delta_mib > 100.0                                          # room + lack again: the standing room counted twice (the 3080 arithmetic)


def test_t4_the_refusal_names_the_missing_geometry_not_the_3080s_text(ctl):
    d = world(BIG)
    attach(d, ctl)
    reg(3, _Src(1047))
    vh.get(3)
    vh.mark_planning_event()
    rel.reset_for_tests()                                                     # the join carried no geometry
    h = vh.get(3)
    g = vh.BOSS.pass_start(h, vh.Ask("pf2b", 1000.0, min_mib=1000.0, need_src="priced", rows=0, may_lend=True), dry=True)
    assert not g.ok and "V100 3 leiht nicht: keine nutzbare Geometrie" in g.reason and "FLLIPER_FORMHP_PEER_ROWS=0" not in g.reason
    rel.register(3, geo_dict(per_sub=BIG))
    pr.HOST_NOT_LENDABLE[3] = "ROWS LEND job 1 refused by the peer: NO_GEOMETRY"
    h = vh.get(3)
    g = vh.BOSS.pass_start(h, vh.Ask("pf2b", 1000.0, min_mib=1000.0, need_src="priced", rows=0, may_lend=True), dry=True)
    assert not g.ok and "gesperrt für diesen Boot" in g.reason


# ---------------------------------------------------------------------------------------------------------------------------------------------
# T5  book_episode: ONE place account, bounds before the jobs, the rooms start in the same event
# ---------------------------------------------------------------------------------------------------------------------------------------------
def both(ctl, free=1047):
    d = world(BIG)
    attach(d, ctl)
    reg(3, _Src(free))
    reg(4, _Src(free))
    vh.get(3)
    vh.get(4)
    vh.mark_planning_event()
    return d, vh.get(3), vh.get(4)


def asks_of(h3, h4, need=1000.0):
    return {3: (h3, vh.Ask("pf2b", need, min_mib=need, need_src="priced", rows=0, may_lend=True)),
            4: (h4, vh.Ask("pf2b", need, min_mib=need, need_src="priced", rows=0, may_lend=True))}


def test_t5_the_place_account_counts_each_victim_home_once(ctl):
    d, h3, h4 = both(ctl)
    ok, grants, why = vh.BOSS.book_episode(asks_of(h3, h4))
    assert ok, why
    g3, g4 = grants[3], grants[4]
    assert g3.room_delta_mib == pytest.approx(1024.0) and g3.lend_slots == 8
    # each card lends its WHOLE tail (kept 0): its own 4 free homes leave with it, and the other card's 4 free homes leave too -- NO home is left for a victim: all to the CPU.
    # RED when the account does not take the tails' free homes off (each card would see the other's 4 free homes and book 4 victims to them: the same homes booked twice)
    assert (g3.to_partner, g3.to_cpu) == (0, 4) and (g4.to_partner, g4.to_cpu) == (0, 4), (g3, g4)
    assert dict(g3.to_partner_by_card) == {} and dict(g4.to_partner_by_card) == {}
    assert any("ev=book_episode" in x and "opfer=" in x for x in vh._LOG.lines)


def test_t5_one_lender_gives_its_victims_to_the_free_homes_of_the_other(ctl):
    d, h3, h4 = both(ctl)
    ok, grants, why = vh.BOSS.book_episode({3: asks_of(h3, h4)[3]})
    assert ok, why
    g3 = grants[3]
    assert g3.lend_slots == 8 and (g3.to_partner, g3.to_cpu) == (4, 0) and dict(g3.to_partner_by_card) == {4: 4}   # 8 slots - 4 free in its tail = 4 victims -> card 4's 4 free homes


def test_t5_the_bound_of_every_lender_is_up_before_any_victim_job_and_the_rooms_start(ctl):
    d, h3, h4 = both(ctl)
    ok, grants, why = vh.BOSS.book_episode(asks_of(h3, h4))
    assert ok, why
    # the rooms started in the SAME event: the book entries under the CARDS, the cascade's under the TIERS, the want-out state: the jobs come at the plan thread's next step
    assert set(vh.BOSS._peer_room) == {3, 4} and set(d.peer_room_info()) == {T4, T5}
    assert all(e["state"] == "want-out" for e in d.peer_room_info().values())
    # RED when the bound is set only at the job launch: nothing is placed into the tails from this event on (kept = 0 rows in both layers), the victims of the other room find no home there
    assert d._peer_bound == {(0, T4): 0, (1, T4): 0, (0, T5): 0, (1, T5): 0}
    assert int(np.asarray(d._spare_counts(T4)).sum()) == 0 and int(np.asarray(d._spare_counts(T5)).sum()) == 0


def test_t5_a_room_that_cannot_start_refuses_the_whole_episode_and_gives_the_accounts_back(ctl, monkeypatch):
    d, h3, h4 = both(ctl)
    real = d._peer_room_start
    vh.BOSS.peer_room_starter = lambda card, kept, mib: None if card == 3 else "Schwanz unmöglich (test)"
    ok, grants, why = vh.BOSS.book_episode(asks_of(h3, h4))
    assert not ok and "could not start" in why and "card 4" in why
    assert h3.snapshot.room_mib() == 0.0 and h4.snapshot.room_mib() == 0.0, "no room of a failed decision stands"
    assert 4 not in vh.BOSS._peer_room
    vh.BOSS.peer_room_starter = real


def test_t5_episode_end_sends_the_release_rooms_back_and_the_5090_ticks_do_not(ctl):
    d, h3, h4 = both(ctl)
    ok, _g, why = vh.BOSS.book_episode(asks_of(h3, h4))
    assert ok, why
    vh.BOSS.peer_rooms_idle(False)
    assert set(vh.BOSS._peer_room) == {3, 4}                                  # the 5090's own tick never returns a V100's room (it ends with the PF2b episode)
    # the PF2b episode ends: the accounts return AND the rooms go back (not lent yet -> aborted: bound lifted, nothing lent)
    vh.BOSS.episode_end("pf2b episode end", accounts={3: h3, 4: h4})
    assert vh.BOSS._peer_room == {} and d.peer_room_info() == {} and not d._peer_bound
    assert h3.snapshot.room_mib() == 0.0


def test_t5_peer_room_landed_does_not_send_a_v100_room_back_when_the_5090_has_no_episode_open(ctl):
    d, h3, h4 = both(ctl)
    ok, _g, why = vh.BOSS.book_episode({3: asks_of(h3, h4)[3]})
    assert ok, why
    vh.BOSS._ep_open = False
    vh.BOSS.peer_room_landed(3, True, "ack")
    assert vh.BOSS._peer_room[3]["state"] == "lent"                  # RED without the guard: P2a returned it at once (a 5090 episode that never existed)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# T7  S5b: the V100 region is an owner region (no window path); NACK_VRAM; the ARM waits for the room
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_t7_nack_vram_is_an_episode_without_the_v100_not_a_card_error():
    from flliper.srt import formhp_pf2b_exec as EX

    nk = [{"job": 9, "peer": 3, "layer": 1, "expert": 0x564D, "capacity": 700, "held": 450}]
    txt = EX.EpisodeRun._vram_nack_text(nk)
    assert txt and "need 700 MiB" in txt and "free 450 MiB" in txt and "without that card's stage" in txt
    assert EX.EpisodeRun._vram_nack_text([{"expert": 0x5153}]) is None and EX.EpisodeRun._vram_nack_text([]) is None

    run = EX.EpisodeRun.__new__(EX.EpisodeRun)
    run.episode = 3
    counted = []
    import flliper.srt.formhp_pf2b_exec as exm

    orig = exm.note_error
    exm.note_error = lambda *a, **k: counted.append(a) or 1
    try:
        run._arm_card_errors(nk)
        assert counted == []                                                     # RED when a VRAM refusal counts: the third one would take the V100 out of PF2b
        run._arm_card_errors([{"job": 9, "peer": 3, "layer": 0, "expert": 0, "capacity": 0, "held": 0}])
        assert len(counted) == 1                                                  # a poisoned context still counts
    finally:
        exm.note_error = orig


def _run_with(grants, stages, rooms):
    from flliper.srt import formhp_pf2b_exec as EX

    for c in (3, 4):                                  # the V100 households exist (register_v100): their bookings start rooms
        vh._V100.setdefault(c, {"read": None, "total": 16384.0, "label": "", "plan": 0.0, "bdf": "", "graph": 0.0, "work": 0.0})

    run = EX.EpisodeRun.__new__(EX.EpisodeRun)
    run.episode = 5
    run.booking = types.SimpleNamespace(grants=grants)
    run.plan = types.SimpleNamespace(stages=stages)
    vh.BOSS._peer_room.clear()
    vh.BOSS._peer_room.update(rooms)
    run.refused = []
    run.refuse = lambda why, **_kw: run.refused.append(why)    # (the refusal names the cards the episode goes on without: ``degrade=``)
    return run


def test_t7_the_arm_waits_for_the_room_to_land():
    st = [types.SimpleNamespace(card="v100a", layers=12), types.SimpleNamespace(card="3080a", layers=12)]
    g = {3: types.SimpleNamespace(room_target_mib=1024.0), 1: types.SimpleNamespace(room_target_mib=0.0)}
    assert _run_with(g, st, {3: {"state": "out"}})._v100_rooms_ready() is False               # the victims are moving: the ARM waits (an event, no clock)
    assert _run_with(g, st, {3: {"state": "lend-sent"}})._v100_rooms_ready() is False
    assert _run_with(g, st, {3: {"state": "lent"}})._v100_rooms_ready() is True               # RED when the ARM goes out before ``lent``: the V100 pins its window from bytes not freed yet
    r = _run_with(g, st, {})
    assert r._v100_rooms_ready() is None and r.refused and "gone before it landed" in r.refused[0]   # the room failed / the LEND was refused: the episode runs without it
    g0 = {3: types.SimpleNamespace(room_target_mib=0.0)}
    assert _run_with(g0, st, {})._v100_rooms_ready() is True                                   # this card's ask needed no lent room
    run = _run_with(g, st, {})
    vh._V100.clear()
    assert run._v100_rooms_ready() is True and not run.refused                                 # no V100 household (a double / the switch off): this booking started no room, nothing to wait for
    assert _run_with({}, st, {})._v100_rooms_ready() is True


def test_t7_the_place_swap_is_not_built_before_the_v100_rooms_landed():
    # a built PlaceSwap owns the channel for the whole episode (the cascade then plans / polls nothing): the V100 room's victim job and LEND ack must come BEFORE it -- else the
    # ARM waits for the room and the room for the episode's end
    st = [types.SimpleNamespace(card="v100a", layers=12), types.SimpleNamespace(card="3080a", layers=12)]
    g = {3: types.SimpleNamespace(room_target_mib=1024.0)}
    built = []
    run = _run_with(g, st, {3: {"state": "out"}})
    run.swap, run.layout = None, None
    run.env = types.SimpleNamespace(swap_builder=lambda *a: built.append(a) or None)
    run.phase = "swap"
    assert run._swap(object()) is False and built == []                      # RED without the gate: the swap is built at once
    vh.BOSS._peer_room[3]["state"] = "lent"
    assert run._swap(object()) is True and len(built) == 1 and run.phase == "arm"


def test_t7_the_planner_may_plan_a_v100_stage_beyond_its_free_by_its_ceiling(ctl):
    """7xc5c merge: the planner reads the household's OFFER (formhp_pf2b_book.offers); the V100's lend yield (room_ceiling_mib) is in the offer's ceiling exactly once."""
    from flliper.srt import formhp_pf2b_book as BK

    d = world(BIG)
    attach(d, ctl)
    reg(3, _Src(1047))
    vh.get(3)
    vh.mark_planning_event()
    vh.get(3)
    off = BK.offers()
    assert off["v100a"].ceiling_mib == pytest.approx(vh.v100_lend_ceiling(3)) == pytest.approx(1024.0)      # once: the household's ceiling, nothing added on top
    assert off["v100a"].swap_mib == pytest.approx(1024.0) and off["v100a"].lend_ok
    rel.reset_for_tests()
    vh.get(3)
    off = BK.offers()
    assert "v100a" not in off or off["v100a"].swap_mib == 0.0                                               # no geometry: no lend path, the V100 plans from its free only


def test_t7_the_planner_limit_of_a_v100_adds_its_lend_ceiling_and_nothing_else(monkeypatch):
    """The limit = the offer's free + the offer's swap ceiling, ONCE (the S5b add-on ``_lend_ceiling`` is gone: it would count the same yield twice)."""
    from flliper.srt import formhp_pf2b_stages as ST

    assert not hasattr(ST, "_lend_ceiling")
    rs = dict(ST.SEED)
    fam = ST.families()
    stages = [ST.Stage("5090", 0, 36, 9), ST.Stage("v100a", 36, 48, 3)]
    args = (stages, 4096, 8192, 1, fam, rs, 2)

    def run(ceiling):
        ST._CTX.offers = {"v100a": ST.Offer("v100a", 30.0, ceiling, True, True, "household")}
        try:
            n, lim, _sw, _ok = ST.vram(*args, episode_tokens=4096)
            b = ST.weight_budget(rs, 4096, 8192, 1, 5, None, episode_tokens=4096)[0]
        finally:
            ST._CTX.offers = None
        return n, lim, b
    n0, lim0, b0 = run(0.0)
    n1, lim1, b1 = run(700.0)
    assert lim1["v100a"] - lim0["v100a"] == pytest.approx(700.0)             # once (not 1400): RED if the ceiling is added a second time
    assert lim1["5090"] == lim0["5090"] and n1["v100a"] == n0["v100a"]       # the ceiling moves the V100's LIMIT only; its own need stays
    # (447) what a V100 lends stays on it for the episode (its residents yield in place, formhp-pf2b-v100yield-1126): the 5090 takes nothing of it. What a 3080 gives away it does take: ITS need rises
    assert n1["5090"] == n0["5090"] and ST.host_takes_swap("3080a") and not ST.host_takes_swap("v100a")
    stages[1] = ST.Stage("3080a", 36, 48, 3)
    need = {}
    for free in (30000.0, 30.0):                                             # all of the stage's need free, and next to nothing of it
        ST._CTX.offers = {"3080a": ST.Offer("3080a", free, 9000.0, True, True, "household")}
        try:
            need[free] = ST.vram(*args, episode_tokens=4096)[0]
        finally:
            ST._CTX.offers = None
    assert need[30.0]["5090"] - need[30000.0]["5090"] == pytest.approx(need[30.0]["3080a"] - 30.0, abs=1.0), "the 5090 takes the experts a 3080 gives away, all of them and once"


# ---------------------------------------------------------------------------------------------------------------------------------------------
# T8  S5b (H9): the planner prices a stage card's activations from the numbers it REPORTS; the lend ceiling is the household's, for every releasing card
# ---------------------------------------------------------------------------------------------------------------------------------------------
TABLE = {"acts_row": {"common": 100_000, "gdn": 300_000, "qsa": 500_000, "moe": 50_000}, "meta_req": 2 << 20, "headroom_fixed": 64 << 20, "graph_need_mib": 222.0}


def _plan_args():
    from flliper.srt import formhp_pf2b_stages as ST

    return ST, (dict(ST.SEED), ST.families())


def test_t8_the_reported_table_replaces_the_seed_transient_of_that_card_only():
    ST, (rs, fam) = _plan_args()
    stages = [ST.Stage("5090", 0, 36, 9), ST.Stage("v100a", 36, 48, 3), ST.Stage("3080a", 48, 48, 0)]
    ST.set_reported_stage_bytes({})
    n0, _l, _s, _ok = ST.vram(stages, 4096, 8192, 2, fam, rs, 2, episode_tokens=4096)
    ST.set_reported_stage_bytes({"v100a": TABLE})
    try:
        n1, _l, _s, _ok = ST.vram(stages, 4096, 8192, 2, fam, rs, 2, episode_tokens=4096)
    finally:
        ST.set_reported_stage_bytes({})
    kinds = [fam[l] for l in range(36, 48)]
    row = 100_000 + (500_000 if any(kinds) else 300_000 if not all(kinds) else 0) + 50_000
    if any(kinds) and not all(kinds):
        row = 100_000 + max(300_000, 500_000) + 50_000
    want = (row * 4096 + (2 << 20) * 2 + (64 << 20)) / float(1 << 20) - ST.TRANSIENT_MIB_PER_ROW * 4096
    assert n1["v100a"] - n0["v100a"] == pytest.approx(want)               # RED when the planner keeps pricing the seed row (0.25 MiB per row)
    assert n1["5090"] == n0["5090"]                                        # another card's price does not move


def test_t8_a_malformed_report_keeps_the_seed_and_the_set_is_replaced_whole():
    ST, _ = _plan_args()
    ST.set_reported_stage_bytes({"v100a": TABLE, "v100b": {"acts_row": {"common": -1}}, "3080a": "junk"})
    assert set(ST.reported_stage_bytes()) == {"v100a"}
    ST.set_reported_stage_bytes({})
    assert ST.reported_stage_bytes() == {}


def test_t8_the_replies_feed_the_planner_through_the_capability_refresh(monkeypatch):
    from flliper.srt import formhp_pf2b_qsa as Q

    ST, _ = _plan_args()
    seen = []
    monkeypatch.setattr(ST, "set_reported_stage_bytes", lambda m: seen.append(dict(m)))
    Q.refresh_capability([{"rank": 3, "pf2b_stage": 1, "pf2b_stage_info": {"qsa": 1, "stage_bytes": TABLE}}, {"rank": 4, "pf2b_stage": 1}])
    assert seen and seen[-1] == {"v100a": TABLE}


def test_t8_the_lend_ceiling_comes_from_the_offer_for_every_card_and_not_by_a_generation_test(monkeypatch):
    import inspect

    ST, (rs, fam) = _plan_args()
    src = inspect.getsource(ST.vram) + inspect.getsource(ST.weight_budget)
    assert "_offer_for(c, r)" in src and "_lend_ceiling" not in src and "_v100" + "_lend(" not in src
    assert not hasattr(ST, "_v100" + "_lend") and not hasattr(ST, "_lend_ceiling")
