# SPDX-License-Identifier: Apache-2.0
"""formhp-vramledger-1029 FORMHP-VRAMLEDGER: one exact VRAM booking per card instead of the 1-GB corridor.

Evidence (boot 190b, 4cf36229e, boot_weg2_dkrnfnvfp4bbar1sw310291147_4cf36229e4_1029_114814.D.log): host decode p5 free 963 MiB
against a planned 1666 (747 MiB named now = KV-AHEAD pool 355 + swap staging room 256 + sampling verify 136, none a plan post);
peer1 FORMHP-PEER-VRAM min free 37 MiB against a planned 1024; peer2 401 against 1282 (boot 190: OOM in FORMHP-DETACH PEER).
After peeroom (formb192, 46616eeab): host p5 1239-1309 vs 1664 planned; both peers min 510 free (254 of it the cold ring's lend).
CPU only, one file, plain pytest, never -n.
"""

from __future__ import annotations

import logging
import math
import os
import threading

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

@pytest.fixture(autouse=True)
def _legacy_lowering_on(monkeypatch):
    """LA12B5i4: the automatic lowering is OFF by default; these tests pin the LEGACY rule, so they switch it on explicitly."""
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_LOWER", "1")


from flliper.srt import formhp_vram_ledger as vl  # noqa: E402

MIB = 1 << 20
RIG = (32607, 20480, 20480)
#: a boot that may lower something: served >= STEP_DOWN_SERVE_S, of it >= STEP_DOWN_BUSY_S under load (review Q1 SOLL 1)
LOADED = {"serve_s": 900.0, "busy_s": 600.0}


@pytest.fixture(autouse=True)
def _store(tmp_path, monkeypatch):
    p = str(tmp_path / "ledger.json")
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_FILE", p)
    monkeypatch.delenv("FLLIPER_FORMHP_VRAMLEDGER", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_VRAMLEDGER_ARM", raising=False)
    vl.set_plan(None)
    vl._CARD["ledger"] = None
    yield p
    vl.set_plan(None)
    vl._CARD["ledger"] = None


@pytest.fixture
def roomy_card(monkeypatch):
    """formhp-verein-1111 (Auflage 3): a PLAIN scope / hold now runs through the Hauptverteiler's decision (free + cache - hard
    line, read from the card's OWN device by the Mapper). These tests are about the ledger's booking, not about a full card: the
    Mapper's free reading is mocked generously (20 GiB free, no cache, reserve 0 / step 0). The refusal itself is NOT weakened --
    test_formhp_scopefree_1111 pins it."""
    from flliper.srt import formhp_chunk_fit as cf
    from flliper.srt import formhp_vram_mapper as vm

    monkeypatch.setattr(vm, "frei", lambda card=0, why="": 20000.0)
    monkeypatch.setattr(cf, "user_reserve_bytes", lambda: 0)
    monkeypatch.setattr(cf, "lend_keep_oom_step_mib", lambda: 0)
    monkeypatch.setattr(cf, "general_cache_bytes", lambda torch, device=None: 0)
    monkeypatch.setattr(cf, "pool_book_bytes", lambda torch, general=None, device=None: 0)


class FakeMem:
    """free/total and allocator stats in MiB, settable."""

    LAST = None      # what conftest's ``card_free`` reads

    def __init__(self, total_mib=32111, free_mib=1000, alloc_mib=100, reserved_mib=200):
        FakeMem.LAST = self
        self.total, self.free, self.alloc, self.reserved, self.peak = total_mib, free_mib, alloc_mib, reserved_mib, reserved_mib

    def free_total(self):
        return int(self.free * MIB), int(self.total * MIB)

    def stats(self):
        return int(self.alloc * MIB), int(self.reserved * MIB), int(self.peak * MIB)


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _booking(card=0, role="host", total=32607, reserve=640, step=0, rem=64, side=None):
    return vl.CardBooking(card=card, role=role, total_mib=total, user_reserve_mib=reserve, oom_step_mib=step, oom_note="",
                          remainder_mib=rem, remainder_note="", side_mib=dict(side or {}))


# --- the floor ------------------------------------------------------------------------------------------------------------
def test_floor_is_reserve_plus_near_oom_plus_step():
    # review Q1 MUSS 4: additive -- a process that takes the reserve (its purpose) still leaves near-OOM 400 free
    assert _booking(reserve=640).floor_mib == 640 + 400
    assert _booking(reserve=0).floor_mib == vl.NEAR_OOM_MIB
    assert _booking(reserve=256, step=256).floor_mib == 256 + 400 + 256
    assert _booking(reserve=640).budget_mib == 32607 - 1040
    for r in (0, 256, 640, 4000):
        # the reserve taken by another process: near-OOM still free at the planned peak
        assert _booking(reserve=r).floor_mib - r >= vl.NEAR_OOM_MIB


def test_runtime_line_holds_transient_side_items_not_the_held_pool():
    b = _booking(rem=64, side={"swap staging room": 256, "sampling verify": 136, "kv-ahead pool": 355})
    assert b.runtime_line_mib() == 1040 + 64 + 256 + 136  # the AHEAD pool is in the use once it exists
    assert b.runtime_line_mib(1044) == 1040 + 64 + 256 + 136 + 1044  # + the peak posts free between peaks (MUSS 1)
    assert b.pool_holdback_mib() == 256 + 136 + 355 + 64 + 400
    peer = _booking(card=1, role="peer", total=20480, reserve=0, rem=1088)
    assert peer.runtime_line_mib() == 400 + 1088
    assert peer.pool_holdback_mib() == 1088 + 400
    neg = _booking(rem=-200)
    assert neg.runtime_line_mib() == 1040  # an over-booking gives slots back, never a line below the floor


# --- the store: remainder learning + OOM step ------------------------------------------------------------------------------
def test_remainder_seed_only_on_the_190b_card_set():
    r, why = vl.remainder_for_plan({}, "peer", 1, RIG)
    assert r == 320 and "formb192" in why
    assert vl.remainder_for_plan({}, "host", 0, RIG)[0] == 0
    assert vl.remainder_for_plan({}, "peer", 2, RIG)[0] == 320
    assert vl.remainder_for_plan({}, "peer", 1, (24576, 16384, 16384))[0] == 0


def test_remainder_raises_at_once_lowers_stepwise_and_skips_oom_boots():
    ent = {"boots": [{"boot": "a", "worst": {"decode": 300.0, "prefill": 900.0}, "booked_remainder_mib": 64}]}
    # host learns decode/capture/serve, not the chunk fit's prefill
    r, _ = vl.remainder_for_plan(ent, "host", 0, RIG)
    assert r == vl.ceil_step(64 + 300) == 384
    # a peer has no chunk room: its prefill counts
    assert vl.remainder_for_plan(ent, "peer", 1, RIG)[0] == vl.ceil_step(64 + 900)
    # over-booked by 400: lowered by at most LEARN_DOWN_MIB per boot -- and only after a loaded boot (SOLL 1)
    ent = {"boots": [{"boot": "b", "worst": {"decode": -400.0}, "booked_remainder_mib": 1088, **LOADED}]}
    r, why = vl.remainder_for_plan(ent, "peer", 1, RIG)
    assert r == 1088 - vl.LEARN_DOWN_MIB and "stepwise" in why
    ent = {"boots": [{"boot": "b", "worst": {"decode": -400.0}, "booked_remainder_mib": 1088, "serve_s": 30.0}]}
    r, why = vl.remainder_for_plan(ent, "peer", 1, RIG)
    assert r == 1088 and "kept" in why
    # an OOM boot is skipped (it raised the OOM step); the boot before counts
    ent = {"boots": [{"boot": "c", "worst": {"decode": 100.0}, "booked_remainder_mib": 0},
                     {"boot": "d", "worst": {"decode": 5000.0}, "booked_remainder_mib": 0, "oom": True}]}
    assert vl.remainder_for_plan(ent, "host", 0, RIG)[0] == 128
    # never below LEARN_FLOOR_MIB
    ent = {"boots": [{"boot": "e", "worst": {"decode": -5000.0}, "booked_remainder_mib": vl.LEARN_FLOOR_MIB, **LOADED}]}
    assert vl.remainder_for_plan(ent, "host", 0, RIG)[0] == vl.LEARN_FLOOR_MIB
    # the running boot's own record is never its plan input
    ent = {"boots": [{"boot": "self", "worst": {"decode": 999.0}, "booked_remainder_mib": 0}]}
    assert vl.remainder_for_plan(ent, "peer", 2, RIG, boot="self")[0] == 320  # the seed


def test_oom_step_lowered_only_after_a_clean_boot_that_left_it_unused(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_STEP_DOWN_EVIDENCE", "0")   # pins the one-boot rule (formhp-oomstep-1112: the default is the evidence rule, test_formhp_oomstep_1112)
    assert vl.oom_step_for_plan({}) == (0, "no OOM step")
    ent = {"oom_step_mib": 256}
    assert vl.oom_step_for_plan(ent)[0] == 256  # no boot since it was set
    clean = {"boot": "x", "oom": False, "serve_s": 900.0, "busy_s": 300.0, "min_margin_mib": 300.0}
    assert vl.oom_step_for_plan({"oom_step_mib": 256, "boots": [clean]})[0] == 256 - vl.STEP_DOWN_MIB
    used = dict(clean, min_margin_mib=40.0)  # the free dipped into the step: it was needed
    assert vl.oom_step_for_plan({"oom_step_mib": 256, "boots": [used]})[0] == 256
    short = dict(clean, serve_s=60.0)
    assert vl.oom_step_for_plan({"oom_step_mib": 256, "boots": [short]})[0] == 256
    crashed = dict(clean, oom=True)
    assert vl.oom_step_for_plan({"oom_step_mib": 256, "boots": [crashed]})[0] == 256
    idle = dict(clean, busy_s=20.0)  # served 900 s, but almost without load: one step needs one boot UNDER LOAD
    assert vl.oom_step_for_plan({"oom_step_mib": 256, "boots": [idle]})[0] == 256


# --- the card ledger: self-test, watch, scopes, OOM --------------------------------------------------------------------------
def _ledger(mem, booking=None, nvml=32607, key="k", path=None, clock=None):
    led = vl.CardLedger(card=(booking or _booking()).card, role=(booking or _booking()).role, rank=0, nvml_total_mib=nvml,
                        booking=booking or _booking(), key=key, boot="t1", mem=mem, clock=clock or Clock(), path=path)
    led.book("weights", 20000, "load")
    led.book("kv", 3000, "pools")
    led.book("cache", 1000, "serve")
    return led


def test_selftest_compares_only_the_entries_real_by_that_phase(caplog):
    mem = FakeMem(total_mib=32111)
    led = _ledger(mem)
    # after load: NVML used = 32607 - free; 20000 booked
    mem.free = 32607 - 20000 - 30
    line = led.selftest("load")
    assert "phase=load booked=20000" in line and "-> ok" in line
    mem.free = 32607 - 23000 - 500  # pools built, 500 MiB nobody booked
    line = led.selftest("pools")
    assert "DEVIATION unbooked" in line and "delta=+500" in line and "booked at this phase: kv 3000" in line
    assert "since load:" in line and "driver-reserved 496" in line
    mem.free = 32607 - 23000 + 300
    assert "DEVIATION over-booked" in led.selftest("pools")
    with pytest.raises(ValueError):
        led.book("x", 1, "nonsense")


def test_watch_names_unbooked_peaks_and_counts_open_scopes(_store, monkeypatch, roomy_card):
    # formhp-paketr-1103: the peak-aware UNBOOKED reading alone -- the fake's 100 MiB cache would be booked as the measured cache rest
    # (test_formhp_paketr_1103) and take 100 MiB off this delta
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_CACHE_REST", "0")
    mem, clk = FakeMem(total_mib=32111), Clock()
    # the 8607 MiB the three entries leave free are the floor here (no BRACH in this test)
    led = _ledger(mem, booking=_booking(reserve=32607 - 24000), clock=clk, path=_store)
    booked = 24000
    mem.free = 32607 - booked  # exactly booked
    assert led.watch("decode") is None or "SELFTEST" not in (led.watch("decode", force=True) or "")
    assert not any("UNBOOKED" in ln for ln in led.lines)
    # a transient of 300 MiB came and went between two samples: only the allocator's peak saw it
    clk.t += 1.0
    mem.peak = mem.reserved + 300
    line = led.watch("decode")
    assert line is not None and "UNBOOKED" in line and "delta=+300" in line and "phase=decode" in line
    # the same 300 MiB booked BEFORE as a scope: no line
    clk.t += 1.0
    led.worst.clear(); led._said.clear()
    with led.scope("prefill sub-chunk", 300):
        mem.peak += 1  # moved again
        assert led.watch("decode") is None
        assert "prefill sub-chunk" in led._scopes_txt()
    assert "prefill sub-chunk" not in led._scopes_txt()
    # throttled
    assert led.watch("decode") is None


def test_watch_near_oom_line_and_margin(_store):
    mem, clk = FakeMem(total_mib=32111), Clock()
    led = _ledger(mem, clock=clk, path=_store)
    mem.free = 350
    led.watch("decode", force=True)
    assert any("NEAR-OOM" in ln and "350 MiB < 400" in ln for ln in led.lines)
    assert led.min_margin_mib == pytest.approx(350 - 640 - 400)


def test_oom_observer_raises_only_this_card_step(_store):
    mem = FakeMem(total_mib=20055)
    peer = _booking(card=2, role="peer", total=20480, reserve=256, rem=1024)
    led = _ledger(mem, booking=peer, nvml=20480, path=_store)
    line = led.on_oom(2, 100 * MIB, 19000 * MIB, 93 * MIB)
    assert "OOM rank=0 card=2" in line and "tried 100 MiB with 93 MiB free" in line and "0 -> 128 MiB" in line
    ent = vl.card_entry("k", 2, _store)
    assert ent["oom_step_mib"] == 128 and ent["events"][-1]["kind"] == "up"
    assert vl.card_entry("k", 0, _store) == {}  # the other cards keep theirs
    big = led.on_oom(2, 900 * MIB, 0, 10 * MIB)
    assert "named only" in big and vl.card_entry("k", 2, _store)["oom_step_mib"] == 128  # one step per boot (MUSS 3)
    rec = vl.card_entry("k", 2, _store)["boots"][-1]
    assert rec["oom"] is True and rec["boot"] == "t1" and led.ooms == 2  # the second OOM wrote nothing
    # a fresh boot: one step is at most 256
    # (formhp-oomreset-1109 H1: the fresh boot books the stored 128 -- the raise starts from the step the boot ran with)
    peer2 = _booking(card=2, role="peer", total=20480, reserve=256, rem=1024, step=128)
    led2 = vl.CardLedger(card=2, role="peer", rank=2, nvml_total_mib=20480, booking=peer2, key="k", boot="t2", mem=mem,
                         clock=Clock(), path=_store)
    assert "128 -> 384 MiB" in led2.on_oom(2, 900 * MIB, 0, 10 * MIB)


def test_first_serve_records_the_lowered_step(_store):
    vl.update_card("k", 0, lambda e: e.update(oom_step_mib=256), _store)
    mem, clk = FakeMem(total_mib=32111, free_mib=5000), Clock()
    led = _ledger(mem, booking=_booking(step=128), clock=clk, path=_store)
    led.watch("decode", force=True)
    led.flush()  # the store write runs on the background thread (MUSS 5)
    ent = vl.card_entry("k", 0, _store)
    assert ent["oom_step_mib"] == 128 and ent["events"][-1]["kind"] == "down"
    assert any("OOM-RESERVE card=0 lowered -> 128" in ln for ln in led.lines)
    assert any("SELFTEST" in ln and "phase=serve" in ln for ln in led.lines)
    led.finish()
    assert vl.card_entry("k", 0, _store)["boots"][-1]["booked_remainder_mib"] == 64


def test_recorded_boot_feeds_the_next_plan(_store):
    mem, clk = FakeMem(total_mib=20055), Clock()
    peer = _booking(card=1, role="peer", total=20480, reserve=0, rem=1088)
    led = _ledger(mem, booking=peer, nvml=20480, clock=clk, path=_store)
    mem.free = 20480 - 24000 + 0  # not physical, only arithmetic: exactly booked -> delta 0
    led.watch("serve", force=True)
    led.finish()
    pl = vl.plan_ledger(key="k", totals_mib=RIG, user_reserve_mib=(640, 0, 0), roles=("host", "peer", "peer"),
                        path=_store, boot="t2")
    assert pl.card(1).remainder_mib == 1088  # delta 0 over the booked 1088: kept
    assert pl.card(0).remainder_mib == 0 and pl.card(2).remainder_mib == 320  # seeds (nothing recorded)
    assert pl.card(0).side_mib["kv-ahead pool"] == vl.SEED_AHEAD_POOL_MIB


# --- the plan --------------------------------------------------------------------------------------------------------------
def _solve(reserve=(0, 0, 0), **kw):
    """The boot as the launcher runs it after review Q1 MUSS 4: FORMB_D_RESERVE = the user's reserve (0,0,0), the OOM steps
    640/0/256 in the store (seeded from the protocol)."""
    from flliper.srt import formhp_construct as fc

    return fc.solve_boot_plan(fc.BootInputs(budgets_mib=RIG, user_reserve_mib=tuple(reserve), **kw))


def test_plan_books_named_items_and_no_corridor():
    old = _solve(reserve=(640, 0, 256), vram_ledger=False)  # the line before the ledger: the OOM steps carried as "reserve"
    new = _solve(vram_ledger=True)
    assert old.vram_ledger is None and old.plan.card_terms[0]["corridor"] == pytest.approx(1.0)
    t0, t1 = new.plan.card_terms[0], new.plan.card_terms[1]
    assert t0["corridor"] == 0.0 and t1["corridor"] == 0.0
    for k in ("swap staging room", "sampling verify", "kv-ahead pool", "ledger remainder"):
        assert k in t0
    assert "ledger remainder" in t1 and "kv-ahead pool" not in t1
    # every card: budget = total - floor, fixed = the sum of its terms, slots = floor(left / slot)
    for i, c in enumerate(new.vram_ledger.cards):
        assert new.plan.cards[i].budget_mib == RIG[i] - c.floor_mib
        assert new.plan.fixed_gib[i] == pytest.approx(sum(new.plan.card_terms[i].values()))
    # floors: user reserve 0 + near-OOM 400 + the protocol's OOM steps 640/0/256 (MUSS 4)
    assert [c.floor_mib for c in new.vram_ledger.cards] == [1040, 400, 656]
    assert [c.oom_step_mib for c in new.vram_ledger.cards] == [640, 0, 256]
    # host: 1664 kept before (640 + 1024) against 1040 + 747 named + 0 measured now (near-OOM additive: a little fewer
    # slots); the peers: 1024 / 1280 kept before against 400 + 320 / 656 + 320 -> more slots
    assert new.plan.slots[1] > old.plan.slots[1] and new.plan.slots[2] > old.plan.slots[2]
    assert any("PLAN card=0" in n and "corridor=0" in n for n in new.notes)
    assert any("slots" in n and "PLAN card=1" in n for n in new.notes)
    assert vl.plan() is new.vram_ledger


def test_notaus_env_gives_the_old_plan(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER", "0")
    a = _solve()
    monkeypatch.delenv("FLLIPER_FORMHP_VRAMLEDGER")
    b = _solve(vram_ledger=False)
    assert a.vram_ledger is None and a.plan.slots == b.plan.slots and a.plan.fixed_gib == b.plan.fixed_gib
    assert vl.plan() is None


def test_entries_cover_the_plan_and_arm_wires_the_hooks(monkeypatch, roomy_card):
    bp = _solve(vram_ledger=True)
    p = bp.plan
    for card in range(3):
        ents = vl.entries_for_card(bp, card)
        fixed = sum(e.mib for e in ents if e.name != "experts")
        assert fixed == pytest.approx(p.fixed_gib[card] * 1024.0, abs=0.5)
        ex = [e for e in ents if e.name == "experts"][0]
        assert ex.mib == pytest.approx(p.expert_layers[card] * p.geometry.expert_layer_bytes / MIB)
        assert all(e.phase in vl.PHASES for e in ents)
    host = {e.name: e for e in vl.entries_for_card(bp, 0)}
    assert host["kv"].phase == "pools" and host["ledger remainder"].phase == "serve"
    assert host["drafter[dflash2] weights"].phase == "load-draft"
    assert any(n.startswith("runtime: unnamed lump") for n in host)
    mem = FakeMem(total_mib=20055, free_mib=3000)
    led = vl.arm(bp, "peer2", rank=2, boot="t1", mem=mem, observer=False)
    assert led is vl.current() and led.card == 2 and led.role == "peer"
    assert any("ARMED rank=2 card=2" in ln for ln in led.lines)
    assert "phase=load-draft" in vl.census_phase("pp0tp2-draft", "after load")
    assert "phase=pools" in vl.census_phase("pp0tp2", "after pools")
    assert vl.census_phase("pp0tp2", "somewhere") is None
    pk = led.line_peak_posts_mib()
    assert pk > 0  # the peer's prefill sub-chunk transient, held in the line (MUSS 1)
    assert vl.runtime_line_mib(1104) == led.runtime_line_mib() == 400 + 256 + 320 + int(math.ceil(pk))
    ent = vl.card_entry(bp.vram_ledger.key, 2)
    assert ent["oom_step_mib"] == 256 and [e["kind"] for e in ent["events"]].count("seed") >= 2  # the protocol, seeded
    with vl.scope("peer detach", 100):
        assert led.scopes == {"peer detach": 100.0}
    assert led.scopes == {}


def test_runtime_consumers_take_the_ledger_line(monkeypatch):
    from flliper.srt import formhp_card_lend as CL
    from flliper.srt import formhp_chunk_fit as CF

    lender = CL.AvailLender(lambda: 3000 * MIB)
    assert lender.plan_line_mib == CL.PLAN_LINE_MIB  # no ledger: the old line
    assert lender.lend(5000) == 3000 - CL.PLAN_LINE_MIB
    assert CF.lend_keep_oom_step_mib() == CF.LEND_KEEP_OOM_STEP_MIB
    bp = _solve(vram_ledger=True)
    led = vl.arm(bp, "peer1", rank=1, mem=FakeMem(total_mib=20055), observer=False)
    lender = CL.AvailLender(lambda: 3000 * MIB)
    line = led.runtime_line_mib()
    assert lender.plan_line_mib == line == 400 + 320 + int(math.ceil(led.line_peak_posts_mib()))
    cap = int(led.lendable_mib())  # the plan filled the card: less than one more expert slot (one expert a layer) is left to lend (MUSS 1)
    assert 0 <= cap < bp.plan.geometry.slot_gib * 1024
    got = lender.lend(5000)
    assert got == min(3000 - line, cap)
    lender.lend(5000)
    assert lender.lent_mib == got  # nothing more: entries + lends <= total - floor
    if got:
        assert led.scopes["lender above the runtime line (peer cold ring)"] == got
        assert "lender above the runtime line (peer cold ring)" in led.opportunistic
    lender.give_back()
    assert "lender above the runtime line (peer cold ring)" not in led.scopes
    assert CL.AvailLender(lambda: 0, plan_line_mib=77).plan_line_mib == 77  # an explicit line stays
    from flliper.srt.managers import corridor_guard as cg

    fl = cg.corridor_floor_for_current_device()
    assert fl.source == cg.FLOOR_SOURCE_VRAMLEDGER and fl.mib == led.runtime_line_mib()
    vl._CARD["ledger"] = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607,
                                       booking=_booking(step=256), mem=FakeMem())
    assert CF.lend_keep_oom_step_mib() == max(CF.LEND_KEEP_OOM_STEP_MIB, 256)


def test_observer_and_hooks_never_raise_without_cuda(caplog):
    caplog.set_level(logging.DEBUG)
    assert vl.phase("load") is None and vl.watch("decode") is None  # nothing armed
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=_booking())  # real torch reader
    assert led.selftest("load") is None  # no CUDA device: skipped, never raised
    assert led.watch("decode", force=True) is None


def test_lent_holds_name_free_vram_and_add_no_use(_store, roomy_card):
    mem, clk = FakeMem(total_mib=32111), Clock()
    led = _ledger(mem, clock=clk, path=_store)
    led.book("experts", 32607 - 24000 - 640, "load")  # the entries fill the card up to 640 (floor 1040: 400 of it unbooked)
    vl._CARD["ledger"] = led
    # the room unmapped 2000 MiB of expert rows and the pass uses them: the card holds exactly its entries
    # formhp-pfpartial-1031 LENT COVER: the room is held as its own scope (formhp_chunk_fit._ledger_room does so whenever rows
    # are lent); a lent use counts as covered only up to it
    mem.free = 640
    vl.hold("chunk room lent (held)", 2000, lent=True)
    vl.hold("prefill chunk (FORMHP-CHUNK-FIT need)", 2000, lent=True)
    led.watch("prefill", force=True)
    assert not any("UNBOOKED" in ln for ln in led.lines)
    # the pass took 500 MiB beyond what was lent: named
    clk.t += 1.0
    mem.free -= 500
    led.watch("prefill", force=True)
    assert any("UNBOOKED" in ln and "phase=prefill" in ln and "delta=+500" in ln for ln in led.lines)
    # a decode drops the chunk hold; the room keeps 3000 MiB lent between chunks: free VRAM, named, not brach
    clk.t += 1.0
    mem.free = 640 + 3000  # entries in use less the 3000 MiB rows the room still holds unmapped
    vl.hold("chunk room lent (held)", 3000, lent=True)
    led.watch("decode", force=True)
    assert "prefill chunk (FORMHP-CHUNK-FIT need)" not in led.scopes
    assert not any("BRACH" in ln for ln in led.lines)  # 3000 free + ... all explained by floor + peak posts + lent room
    # the room gives back but the refill lags: 2500 MiB free nobody holds
    clk.t += 40.0
    vl.hold("chunk room lent (held)", 0)
    led.watch("decode", force=True)
    br = [ln for ln in led.lines if "BRACH" in ln]
    assert br and "UNEXPLAINED" in br[-1] and led.boot_record()["brach_max_mib"] > 1000
    vl.hold("x", 5)
    vl.hold("x", 0)
    assert "x" not in led.scopes


def test_empty_boot_tags_still_learn_from_the_previous_boot(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_STEP_DOWN_EVIDENCE", "0")   # pins the one-boot stepwise rule (formhp-oomstep-1112: the default is the evidence rule)
    ent = {"boots": [{"boot": "", "worst": {"decode": 200.0}, "booked_remainder_mib": 0}]}
    assert vl.remainder_for_plan(ent, "host", 0, RIG, boot="")[0] == 256
    assert vl.oom_step_for_plan({"oom_step_mib": 128, "boots": [{"boot": "", "serve_s": 700.0, "busy_s": 200.0,
                                                                  "min_margin_mib": 500.0}]}, boot="")[0] == 0


def test_selftest_reads_nvml_when_the_reader_has_it():
    class NvMem(FakeMem):
        def nvml(self):
            return {"used_mib": 20100.0, "total_mib": 32607.0, "proc_mib": 19500.0, "others_mib": 100.0}

    led = _ledger(NvMem(total_mib=32111, free_mib=32607 - 20000))
    line = led.selftest("load")
    assert "nvml_used=20100 (cuda-derived 20000)" in line and "other_processes=100" in line
    assert "delta=+100" in line and "DEVIATION unbooked" in line


def test_opportunistic_lend_is_booked_but_never_learned(_store):
    mem, clk = FakeMem(total_mib=20055), Clock()
    peer = _booking(card=1, role="peer", total=20480, reserve=0, rem=320)
    led = _ledger(mem, booking=peer, nvml=20480, clock=clk, path=_store)
    led.book("ledger remainder", 320, "serve")
    led.book("experts", 20480 - 24000 - 720, "load")  # the entries fill the card up to the floor 400
    mem.free = 400 + 320 - 254 - 100  # the ring lent 254 above the line, a transient took 100 of the remainder's 320
    led.hold("lender above the runtime line (peer cold ring)", 254, opportunistic=True)
    led.watch("serve", force=True)
    assert not any("UNBOOKED" in ln for ln in led.lines)
    # learned: 100 used of the 320 booked = -220 (the plan lowers it stepwise); the 254 lend is not in it
    assert led.worst["serve"] == pytest.approx(-220.0)
    # a short boot keeps it (SOLL 1); a loaded one lowers it stepwise
    assert vl.remainder_for_plan({"boots": [led.boot_record()]}, "peer", 1, RIG)[0] == 320
    assert vl.remainder_for_plan({"boots": [dict(led.boot_record(), **LOADED)]}, "peer", 1, RIG)[0] == 320 - vl.LEARN_DOWN_MIB


# --- review Q1 -----------------------------------------
class PeerCard:
    """A peer card in the formb192 picture: every entry in use except the PEAK posts, which sit in the allocator cache (or
    driver-free) between peaks; the lender reads free + cache (``formhp_peer_cold._avail_bytes``)."""

    def __init__(self, led, lent=0.0):
        self.led, self.lent = led, lent

    def avail_mib(self, at_peak=False):
        ent = sum(e.mib for e in self.led.entries.values())
        idle = 0.0 if at_peak else sum(e.mib for e in self.led.entries.values() if e.name in vl.CardLedger._PEAK_POSTS)
        return self.led.nvml_total_mib - (ent - idle) - self.lent


def test_m1_peer_lend_never_takes_the_booked_peak_formb192():
    """MUSS 1: formb192 -- the ring lent above the line while the peer's booked prefill transient sat in the allocator cache;
    at the next peak ~126 MiB were free (< near-OOM). With the ledger the free MiB at the peak never fall below the floor."""
    from flliper.srt import formhp_card_lend as CL

    bp = _solve(vram_ledger=True)
    for role in ("peer1", "peer2"):
        led = vl.arm(bp, role, rank=1 if role == "peer1" else 2, mem=FakeMem(total_mib=20055), observer=False)
        card = PeerCard(led)
        lender = CL.AvailLender(lambda: int(card.avail_mib() * MIB))
        # at lend time the booked transient + the unused remainder look free (cache / driver-free): not lendable
        assert card.avail_mib() >= led.floor_mib() + led.line_peak_posts_mib()
        got = 0
        for _ in range(3):  # three prefill rounds asking for the full ring
            got += lender.lend(254)
            card.lent = lender.lent_mib
        free_at_peak = card.avail_mib(at_peak=True)
        assert free_at_peak >= led.floor_mib() >= vl.NEAR_OOM_MIB, (role, got, free_at_peak)
        assert sum(e.mib for e in led.entries.values()) + lender.lent_mib <= led.nvml_total_mib - led.floor_mib() + 1e-6
        lender.give_back()


def test_m1_host_line_holds_the_decode_allocator_cache():
    """MUSS 1 (host): the decode allocator cache the hand-back empties is in the runtime line -> the corridor floor the
    staging room and the landing read."""
    from flliper.srt.managers import corridor_guard as cg

    bp = _solve(vram_ledger=True)
    led = vl.arm(bp, "host", rank=0, mem=FakeMem(), observer=False)
    cache = led.entries["allocator cache"].mib
    assert cache > 500 and led.line_peak_posts_mib() == pytest.approx(cache)
    b = led.booking
    assert led.runtime_line_mib() == b.runtime_line_mib() + int(math.ceil(cache))
    assert cg.corridor_floor_for_current_device().mib == led.runtime_line_mib()


def _ratchet_boots(n, store, start_rem=None, loaded=True, capture_over=100.0, serve_use=200.0, totals=RIG):
    """Identical physics every boot (the reviewer's /tmp/q1vl/ratchet.py): a peer card, weights 18000 at load, a serve post
    100; the capture phase uses ``capture_over`` above its own entries, the serve peak ``serve_use`` beyond the posts."""
    hist = []
    for boot in range(n):
        ent = vl.card_entry("k", 1, store)
        rem, why = vl.remainder_for_plan(ent, "peer", 1, totals, boot=f"b{boot}")
        if start_rem is not None and boot == 0:
            rem = start_rem
        b = vl.CardBooking(card=1, role="peer", total_mib=20480, user_reserve_mib=0, oom_step_mib=0, oom_note="",
                           remainder_mib=rem, remainder_note=why)
        clk = Clock()
        m = FakeMem(total_mib=20055, free_mib=20480 - 18000 - capture_over, alloc_mib=0, reserved_mib=0)
        led = vl.CardLedger(card=1, role="peer", rank=1, nvml_total_mib=20480, booking=b, key="k", boot=f"b{boot}", mem=m,
                            clock=clk, path=store)
        led.book("weights+experts", 18000, "load")
        led.book("serve post", 100, "serve")
        led.book("ledger remainder", rem, "serve")
        led.selftest("capture")
        m.free = 20480 - 18100 - serve_use
        for _ in range(4 if not loaded else 2400):  # 0.25 s apart: 600 s of load when loaded
            led.watch("serve", force=True)
            clk.t += 0.25
        if loaded:
            clk.t += vl.STEP_DOWN_SERVE_S
            led.watch("serve", force=True)
        led.finish()
        hist.append(rem)
    return hist


def test_m2_remainder_does_not_ratchet_at_identical_physics(_store):
    """MUSS 2: the capture deviation is learned against the same basis as the watch. 9993d6df9 at identical physics:
    320 -> 448 -> 576 -> 704 -> 832 -> 960 (/tmp/q1vl/ratchet.py)."""
    hist = _ratchet_boots(6, _store, loaded=False)
    assert hist == [320] * 6, hist  # seed 320 >= the 200 MiB the serve peak uses: kept (no loaded boot to lower it)


def test_m2_remainder_converges_and_stays_with_load(tmp_path):
    hist = _ratchet_boots(7, str(tmp_path / "s.json"), loaded=True)
    assert max(hist) == 320 and hist[-5:] == [vl.ceil_step(200)] * 5, hist  # 320 -> 256, then constant
    up = _ratchet_boots(6, str(tmp_path / "u.json"), loaded=True, totals=(24576, 16384, 16384))  # no seed: from 0
    assert up[0] == 0 and up[1:] == [vl.ceil_step(200)] * 5, up


def test_m3_at_most_one_oom_step_per_card_and_boot(_store):
    """MUSS 3 (/tmp/q1vl/multioom.py: three OOMs in one boot -> step 384, floor 784): one step per boot."""
    mem = FakeMem(total_mib=20055)
    b = vl.CardBooking(card=2, role="peer", total_mib=20480, user_reserve_mib=0, oom_step_mib=0, oom_note="",
                       remainder_mib=320, remainder_note="")
    led = vl.CardLedger(card=2, role="peer", rank=2, nvml_total_mib=20480, booking=b, key="k", boot="b1", mem=mem,
                        clock=Clock(), path=_store)
    for need in (30, 100, 18):
        led.on_oom(2, need * MIB, 0, 17 * MIB)
    assert vl.card_entry("k", 2, _store)["oom_step_mib"] == 128
    ups = [e for e in vl.card_entry("k", 2, _store)["events"] if e["kind"] == "up"]
    assert len(ups) == 1
    # the next plan: floor 0 + 400 + 128 (not 784)
    pl = vl.plan_ledger(key="k", totals_mib=(24576, 20480, 20480), user_reserve_mib=(0, 0, 0),
                        roles=("host", "peer", "peer"), path=_store)
    assert pl.cards[2].floor_mib == 400 + 128


def test_m3_caught_oom_gives_its_step_back_after_the_grace(_store):
    mem, clk = FakeMem(total_mib=20055), Clock()
    b = vl.CardBooking(card=2, role="peer", total_mib=20480, user_reserve_mib=0, oom_step_mib=0, oom_note="",
                       remainder_mib=320, remainder_note="")
    led = vl.CardLedger(card=2, role="peer", rank=2, nvml_total_mib=20480, booking=b, key="k", boot="b1", mem=mem,
                        clock=clk, path=_store)
    vl._CARD["ledger"] = led
    led.on_oom(2, 30 * MIB, 0, 17 * MIB)
    assert "OOM-CAUGHT" in (vl.oom_caught("PEERCOLD fallback", RuntimeError("CUDA out of memory. Tried ...")) or "")
    assert vl.oom_caught("not an OOM", ValueError("x")) is None
    assert vl.card_entry("k", 2, _store)["oom_step_mib"] == 128  # written at once: a boot that dies keeps it
    clk.t += 10.0
    led._maybe_record(clk.t, final=True)
    assert vl.card_entry("k", 2, _store)["oom_step_mib"] == 128  # still inside the grace
    clk.t += vl.OOM_CAUGHT_GRACE_S
    led._maybe_record(clk.t, final=True)
    ent = vl.card_entry("k", 2, _store)
    assert ent["oom_step_mib"] == 0 and ent["events"][-1]["kind"] == "caught"
    rec = ent["boots"][-1]
    assert rec["oom"] is False and rec["oom_caught"] == 1  # this boot's measurement counts again for the remainder
    # an uncaught OOM later in the same boot raises again (net: one step)
    led.on_oom(2, 30 * MIB, 0, 17 * MIB)
    assert vl.card_entry("k", 2, _store)["oom_step_mib"] == 128


def test_m4_protocol_seed_and_store_override(_store):
    pl = vl.plan_ledger(key="k", totals_mib=RIG, user_reserve_mib=(0, 0, 0), roles=("host", "peer", "peer"), path=_store)
    assert [c.oom_step_mib for c in pl.cards] == [640, 0, 256]
    assert [c.floor_mib for c in pl.cards] == [1040, 400, 656]
    assert "protocol" in pl.cards[0].oom_note
    # a user reserve of 2048 on the 5090 (a game): floor 2048 + 400 + 640, near-OOM stays free while the game holds 2048
    pl2 = vl.plan_ledger(key="k", totals_mib=RIG, user_reserve_mib=(2048, 0, 0), roles=("host", "peer", "peer"),
                         path=_store)
    assert pl2.cards[0].floor_mib == 2048 + 400 + 640
    # the seed is written into the store with the whole protocol of the card, once
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=pl.cards[0], key="k", boot="b1",
                        mem=FakeMem(), path=_store, totals_mib=RIG)
    assert "seeded 640" in led.seed_store()
    ent = vl.card_entry("k", 0, _store)
    seeds = [e for e in ent["events"] if e["kind"] == "seed"]
    assert ent["oom_step_mib"] == 640 and len(seeds) == sum(1 for r in vl.SEED_OOM_PROTOCOL if r[1] == 0)
    assert led.seed_store() is None  # never twice
    # a store value wins over the seed (a raised / lowered step is the newer truth); other card sets get no seed
    vl.update_card("k", 2, lambda e: e.update(oom_step_mib=384), _store)
    assert vl.plan_ledger(key="k", totals_mib=RIG, user_reserve_mib=(0, 0, 0), roles=("host", "peer", "peer"),
                          path=_store).cards[2].oom_step_mib == 384
    assert vl.oom_step_for_plan({}, card=0, totals_mib=(24576, 16384, 16384))[0] == 0
    # every card of the protocol is covered and ends at its seed value
    for c, (mib, _why) in vl.SEED_OOM_STEP_MIB.items():
        rows = [r for r in vl.SEED_OOM_PROTOCOL if r[1] == c]
        assert rows and any(r[3] == mib for r in rows)


def test_m5_store_writes_never_on_the_calling_thread(_store, monkeypatch):
    """MUSS 5: the record (every 30 s), the lowered step and the evaluation run on the background thread."""
    seen = []
    real = vl.update_card

    def spy(*a, **kw):
        seen.append(threading.current_thread().name)
        return real(*a, **kw)

    monkeypatch.setattr(vl, "update_card", spy)
    vl.update_card("k", 0, lambda e: e.update(oom_step_mib=256), _store)
    seen.clear()
    mem, clk = FakeMem(total_mib=32111, free_mib=5000), Clock()
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=_booking(step=128), key="k", boot="b",
                        mem=mem, clock=clk, path=_store, async_io=True, async_eval=True)
    led.book("weights", 20000, "load")
    for _ in range(5):
        assert led.watch("decode", force=True) is None  # the forward path gets nothing back to format
        led.flush()
        clk.t += 31.0
    assert seen and all(n.startswith("formhp-vramledger") for n in seen), seen
    assert any("SELFTEST" in ln and "phase=serve" in ln for ln in led.lines)
    assert vl.card_entry("k", 0, _store)["boots"][-1]["boot"] == "b"


def test_soll1_lowering_takes_the_max_of_the_last_clean_boots():
    rare = {"boot": "a", "worst": {"decode": 300.0}, "booked_remainder_mib": 256, **LOADED}  # a rare peak: target 576
    calm = {"boot": "b", "worst": {"decode": -200.0}, "booked_remainder_mib": 576, **LOADED}
    calm2 = dict(calm, boot="c")
    r, why = vl.remainder_for_plan({"boots": [rare, calm, calm2]}, "host", 0, RIG)
    assert r == 576 and "max target" in why  # not 448: the peak two boots ago still stands
    old = [dict(calm, boot=f"o{i}") for i in range(3)]
    # aged out -- formhp-ledgerdrop-1101: three loaded clean boots all below their booking go STRAIGHT to their highest target
    # (ceil_step(576 - 200) = 384), not one LEARN_DOWN_MIB per boot
    r, why = vl.remainder_for_plan({"boots": [rare] + old}, "host", 0, RIG)
    assert r == vl.ceil_step(576 - 200) == 384 and "straight" in why
    # one of the three not loaded: stepwise as before
    old2 = old[:2] + [dict(calm, boot="o2", serve_s=30.0)]
    assert vl.remainder_for_plan({"boots": [rare] + old2}, "host", 0, RIG)[0] == 576


def test_ledgerdrop_1101_one_peak_does_not_cost_five_boots():
    # 01.11. NVFP4 host: +1195 capture -> 960; then 960/-887, 960/-877 (832 booked next), 832/-725 -- the target 128
    peak = {"boot": "p", "worst": {"capture": 1195.0}, "booked_remainder_mib": -256, **LOADED}
    b1 = {"boot": "d", "worst": {"capture": -887.0}, "booked_remainder_mib": 960, **LOADED}
    b2 = {"boot": "e", "worst": {"capture": -877.0}, "booked_remainder_mib": 960, **LOADED}
    b3 = {"boot": "g", "worst": {"capture": -725.0}, "booked_remainder_mib": 832, **LOADED}
    r, why = vl.remainder_for_plan({"boots": [peak, b1, b2, b3]}, "host", 0, RIG)
    assert r == vl.ceil_step(960 - 877) == 128 and "straight" in why
    # with only two calm boots after the peak the peak still stands in the window: stepwise, never below it
    r2, _ = vl.remainder_for_plan({"boots": [peak, b1, b2]}, "host", 0, RIG)
    assert r2 == 960


def test_soll2_other_processes_are_not_learned(_store):
    class NvMem(FakeMem):
        others = 1500.0

        def nvml(self):
            return {"used_mib": 0.0, "total_mib": 20480.0, "proc_mib": 1.0, "others_mib": self.others}

    mem, clk = NvMem(total_mib=20055), Clock()
    peer = _booking(card=1, role="peer", total=20480, reserve=1500, rem=0)  # another program: 1500 MiB reserve
    led = vl.CardLedger(card=1, role="peer", rank=1, nvml_total_mib=20480, booking=peer, key="k", boot="b", mem=mem,
                        clock=clk, path=_store)
    led.book("experts", 17000, "load")
    mem.free = 20480 - 17000 - 1500  # the game holds its reserve
    led._refresh_others(clk.t)
    led.watch("serve", force=True)
    assert led.worst["serve"] == pytest.approx(0.0)  # the game's 1500 MiB are not the remainder
    assert led.min_margin_mib == pytest.approx(1980 + 1500 - 1900)  # free 1980 + the game's 1500 - base floor 1900
    clk.t += vl.OTHERS_FRESH_S + 1  # stale and above the tolerance: the learning pauses
    led.worst.clear()
    led.watch("serve", force=True)
    assert "serve" not in led.worst and led.learn_paused >= 1
    assert led.boot_record()["others_max_mib"] == 1500


def test_soll3_store_origin_aging_and_arm(_store, monkeypatch, tmp_path):
    monkeypatch.setattr(vl.tempfile, "gettempdir", lambda: str(tmp_path / "tmpdir"))
    monkeypatch.delenv("FLLIPER_FORMHP_VRAMLEDGER_FILE")
    monkeypatch.delenv("FLLIPER_PDFLIP_EVIDENCE_DIR", raising=False)
    assert vl.store_path_info()[1] == "tempdir-FALLBACK"
    monkeypatch.setenv("FLLIPER_PDFLIP_EVIDENCE_DIR", str(tmp_path))
    assert vl.store_path_info() == (str(tmp_path / "formhp-vram-ledger.json"), "FLLIPER_PDFLIP_EVIDENCE_DIR")
    monkeypatch.delenv("FLLIPER_PDFLIP_EVIDENCE_DIR")
    bp = _solve(vram_ledger=True)
    led = vl.arm(bp, "peer1", rank=1, mem=FakeMem(total_mib=20055), observer=False)
    assert any("STORE-VOLATILE" in ln for ln in led.lines)
    armed = [ln for ln in led.lines if " ARMED " in ln][0]
    assert "tempdir-FALLBACK" in armed and "plan_hash=" in armed and "arm=-" in armed
    # aging: a key nobody wrote for > 14 days leaves on the next write
    p = str(tmp_path / "age.json")
    vl.update_card("old", 0, lambda e: e.update(x=1), p)
    data = vl.load_store(p)
    data["old"]["t"] = 1.0
    vl._save_store(data, p)
    vl.update_card("new", 0, lambda e: e.update(x=1), p)
    assert set(vl.load_store(p)) == {"new"}
    # arm: the remainder learns from the boots of its own arm only
    ent = {"boots": [{"boot": "a", "worst": {"decode": 900.0}, "booked_remainder_mib": 0, "arm": "X=0"}]}
    assert vl.remainder_for_plan(ent, "host", 0, RIG, arm="")[0] == 0  # the line's arm: the seed
    assert vl.remainder_for_plan(ent, "host", 0, RIG, arm="X=0")[0] == vl.ceil_step(900)
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_ARM", "X=0")
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_REV", "abc123")
    rec = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=_booking(), mem=FakeMem()).boot_record()
    assert rec["arm"] == "X=0" and rec["rev"] == "abc123"


def test_soll6_brach_is_info(_store, monkeypatch):
    got = []
    monkeypatch.setattr(vl.logger, "log", lambda level, msg, *a, **kw: got.append((level, msg)))
    mem, clk = FakeMem(total_mib=32111), Clock()
    led = _ledger(mem, clock=clk, path=_store)
    mem.free = 5000
    led.watch("decode", force=True)
    rec = [lv for lv, m in got if "BRACH" in m]
    assert rec and all(lv == logging.INFO for lv in rec)


def test_m5_inline_evaluation_still_writes_the_store_off_thread(_store, monkeypatch):
    """MUSS 5 with the evaluation inline (async_eval off): the 30-s record still goes to the background thread."""
    seen = []
    real = vl.update_card

    def spy(*a, **kw):
        seen.append(threading.current_thread().name)
        return real(*a, **kw)

    monkeypatch.setattr(vl, "update_card", spy)
    clk = Clock()
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=_booking(), key="k", boot="b",
                        mem=FakeMem(total_mib=32111, free_mib=5000), clock=clk, path=_store, async_io=True,
                        async_eval=False)
    led.book("weights", 20000, "load")
    for _ in range(3):
        led.watch("decode", force=True)
        clk.t += 31.0
    led.flush()
    assert seen and all(n.startswith("formhp-vramledger") for n in seen), seen


def test_an_arm_item_at_its_code_default_is_the_line_not_a_new_arm(monkeypatch):
    """formb230p: the launcher put ``FLLIPER_FORMHP_HC_SYNC=0`` (the code default since 230o) into the arm tag -> a new arm -> no clean
    boot of it -> the formb192 SEED (peers 832 / 1024 -> 320, host 1344 -> 0) instead of the learned remainder; 2 more expert slots per peer layer
    took the freed 512 MiB and peer1 sat at free 391 < 400 MiB (68 NEAR-OOM lines). The A/B arm is a REAL difference only."""
    assert vl.norm_arm("FLLIPER_FORMHP_HC_SYNC=0") == ""
    assert vl.norm_arm("CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1;FLLIPER_FORMHP_HC_SYNC=0") == "CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1"
    assert vl.norm_arm("FLLIPER_FORMHP_HC_SYNC=1") == "FLLIPER_FORMHP_HC_SYNC=1"                # a real difference stays
    assert vl.norm_arm("FLLIPER_FORMHP_HC_SYNC=maybe") == "FLLIPER_FORMHP_HC_SYNC=maybe"        # unparsable: stays
    assert vl.norm_arm("X=0") == "X=0" and vl.norm_arm("SOME_FLAG") == "SOME_FLAG" and vl.norm_arm("") == ""
    assert vl.norm_arm("B=1;FLLIPER_FORMHP_HC_SYNC=0;A=2") == "B=1;A=2"                          # order kept
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_ARM", "CUDA_X=1;FLLIPER_FORMHP_HC_SYNC=0")
    assert vl.arm_tag() == "CUDA_X=1"
    # the plan: a learned remainder of the line's arm serves the boot that spells the default switch out
    line = "CUDA_X=1"
    ent = {"boots": [{"boot": "n", "worst": {"serve": 780.0}, "booked_remainder_mib": 768, "arm": line}]}
    got, why = vl.remainder_for_plan(ent, "peer", 1, RIG)                                       # arm from the env (normalised)
    assert got == vl.remainder_for_plan(ent, "peer", 1, RIG, arm=line)[0] and got > 320 and "measured boot n" in why and "seed" not in why, (got, why)
    got2, why2 = vl.remainder_for_plan(ent, "peer", 1, RIG, arm="CUDA_X=1;FLLIPER_FORMHP_HC_SYNC=0")
    assert got2 == got
    # records written under the redundant spelling count for the line
    ent2 = {"boots": [{"boot": "m", "worst": {"serve": 900.0}, "booked_remainder_mib": 0, "arm": "CUDA_X=1;FLLIPER_FORMHP_HC_SYNC=0"}]}
    assert vl.remainder_for_plan(ent2, "peer", 1, RIG, arm=line)[0] == vl.ceil_step(900)
    # the seed is still what a boot with NO record at all gets (a real new arm)
    assert vl.remainder_for_plan({"boots": []}, "peer", 1, RIG, arm="CUDA_X=1;FLLIPER_FORMHP_HC_SYNC=1")[0] == 320


def test_arm_norm_notaus_and_the_fallback_note_names_the_arms_that_hold_boots(monkeypatch):
    """formhp-ledgerarm-1101 Notaus + the boot 230p diagnosis: a seed fallback must NAME why (other arms hold the boots),
    and NORM=0 restores the old spelling-sensitive comparison."""
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_ARM_NORM", "0")
    assert vl.norm_arm("CUDA_X=1;FLLIPER_FORMHP_HC_SYNC=0") == "CUDA_X=1;FLLIPER_FORMHP_HC_SYNC=0"
    ent = {"boots": [{"boot": "n", "worst": {"serve": 780.0}, "booked_remainder_mib": 768, "arm": "CUDA_X=1"}]}
    got, why = vl.remainder_for_plan(ent, "peer", 1, RIG, arm="CUDA_X=1;FLLIPER_FORMHP_HC_SYNC=0")
    assert got == 320 and "hold clean boots: CUDA_X=1]" in why, (got, why)   # old spelling-sensitive miss -> seed, named
    monkeypatch.delenv("FLLIPER_FORMHP_VRAMLEDGER_ARM_NORM")
    assert vl.norm_arm("CUDA_X=1;FLLIPER_FORMHP_HC_SYNC=0") == "CUDA_X=1"     # default ON again
    # a real arm miss on the new path still names the arm whose boots go unused
    got, why = vl.remainder_for_plan(ent, "peer", 1, RIG, arm="OTHER")
    assert got == 320 and "OTHER" not in why.split("hold clean boots")[1] and "CUDA_X=1" in why, why
    # boots that exist but carry no measurement are not an arm hold
    got, why = vl.remainder_for_plan({"boots": [{"boot": "q", "arm": "CUDA_X=1"}]}, "peer", 1, RIG, arm="OTHER")
    assert got == 320 and "hold clean boots" not in why, why


# --- (396) the lent room's rows that are still mapped (alias-held) ----------------------------------------------------------------------
def test_396_alias_held_rows_beyond_the_lent_uses_are_on_the_card_and_counted_in_the_diagnosis(_store, monkeypatch, roomy_card):
    """Device Z1E29 30.11. (a window closed inside a PF2b episode): "UNBOOKED ... used=30320 (peak-aware) booked=22236
    delta=+8085 ... open scopes={chunk room lent (held) 11520, image part 384, kept pass pool (FORMHP-PFPOOL) 1742, prefill chunk
    (FORMHP-CHUNK-FIT need) 764}" while "ROOM-ALIAS lend held_mib=7378.0": 7378 of the 11520 lent MiB were still mapped. booked_mib takes the
    whole room off the entries; the held cells beyond the lent uses are on the card and in no booking."""
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_CACHE_REST", "0")
    mem, clk = FakeMem(total_mib=32111), Clock()
    led = _ledger(mem, booking=_booking(reserve=32607 - 24000), clock=clk, path=_store)
    held = [7378.0]
    led.alias_held_fn = lambda: held[0]
    assert led.alias_idle_mib() == 0.0, "no room lent: nothing of a room can be held"
    led.hold("chunk room lent (held)", 11520, lent=True)
    led.hold("kept pass pool (FORMHP-PFPOOL)", 1742, lent=True)
    led.hold("prefill chunk (FORMHP-CHUNK-FIT need)", 764, lent=True)
    assert led.booked_mib("serve") == 24000 - 11520 + 1742 + 764, "the decisions' sum is untouched"
    assert led.alias_idle_mib() == 7378 - (1742 + 764)
    held[0] = 20000.0
    assert led.alias_idle_mib() == 11520 - (1742 + 764), "never more than the lent room"
    held[0] = 2000.0
    assert led.alias_idle_mib() == 0.0, "the lent uses live in the held cells first"
    held[0] = 7378.0
    # the card as it really stood: the entries less the room, plus EVERYTHING that is held (the uses live inside it)
    used = 24000 - 11520 + 7378
    mem.free = 32607 - used
    line = led.watch("prefill", force=True)
    assert not any("UNBOOKED" in ln for ln in led.lines), led.lines
    # ... and without the reading the same card is "unbooked" by the idle cells (the line)
    clk.t += 60.0
    led._said.clear()
    led.alias_held_fn = lambda: 0.0
    line = led.watch("prefill", force=True)
    assert any("UNBOOKED" in ln and "delta=+4872" in ln for ln in led.lines), led.lines
    # a peer card has no alias; a reader that raises is no error
    led.role = "peer"
    led.alias_held_fn = lambda: 7378.0
    assert led.alias_held_mib() == 0.0
    led.role = "host"
    led.alias_held_fn = lambda: (_ for _ in ()).throw(RuntimeError("no arena"))
    assert led.alias_held_mib() == 0.0 and led.alias_idle_mib() == 0.0


def test_396_a_closed_window_carries_the_alias_held_figure_of_its_moment(_store, monkeypatch, roomy_card):
    """The alias gave the cells to the driver right AFTER the window closed (Z1E29: close, "ROOM-ALIAS release ... 5082 MiB go" /
    "2178 MiB go"): the watch that evaluates the carry must count what was held THEN, and say so."""
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_CACHE_REST", "0")
    mem, clk = FakeMem(total_mib=32111), Clock()
    led = _ledger(mem, booking=_booking(reserve=32607 - 24000), clock=clk, path=_store)
    held = [7378.0]
    led.alias_held_fn = lambda: held[0]
    led.hold("chunk room lent (held)", 11520, lent=True)
    led.hold("kept pass pool (FORMHP-PFPOOL)", 2506, lent=True)
    mem.free = 32607 - (24000 - 11520 + 7378)
    led.close_window("dense weights leave (episode 1)")
    assert led._carry is not None and led._carry[5] == 7378.0
    # after the close: the alias lets go, the card is emptier, the watch reads the carry (the worse of the two)
    held[0] = 118.0
    mem.free += 7260
    clk.t += 1.0
    led.watch("prefill", force=True)
    assert not any("UNBOOKED" in ln for ln in led.lines), led.lines
    # the same close with nothing held would have been the +4872 line, named with the carry's scopes
    led._said.clear()
    held[0] = 0.0
    mem.free = 32607 - (24000 - 11520 + 7378)
    led.close_window("dense weights leave (episode 2)")
    mem.free += 7260
    clk.t += 60.0
    led.watch("prefill", force=True)
    assert any("UNBOOKED" in ln and "delta=+4872" in ln and "as booked when the window closed" in ln for ln in led.lines), led.lines

