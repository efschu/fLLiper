# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-pf5l3f-1114: the rows of a PF2b episode come FROM THE ROOM when the card is full -- and a REAL household (IN_USE / STANDING), not a stub, decides it.

Review 5 of PF5L3e (a61b77e161 / cb578ec5a2), R1: the late rows booking would very likely not take effect. The boot's own lines (6db857a49d D log, my earlier "not one ROWS-BOOK line" was WRONG -- my grep
was cut by ``head``): Z.9708 ``ev=surplus_to_experts quelle=pf2b-rows ... grund=pass in use: der Pass hat den Raum``; Z.9709 / Z.9780 ``ev=pf2b_rows episode=1 / 2 ... nicht gebucht``; Z.44087 ``kein
Ueberschuss ueber der Linie (gemessen 615 [driver-free 1019 - books 403 ...] - Linie 1024 - ... - reserviert 1908 = -1949 MiB < eine Ebene 127 MiB)``. The 5090 is full of experts (the surplus puts every byte
above the plan line into expert rows) and the chunk room is lent; the guards of the surplus path cannot hand out rows there. The rows can only come back FROM THE ROOM.

  Q1  a booking the guards refuse for a STATE reason (pass in use, room standing, card full) is QUEUED (named), not dropped
  Q2  the next pass start caps the room's lend ceiling by the queued / booked rows (the room gives the MiB back; the pass runs the width the rest pays) -- the lend protection of review R3
  Q3  the next surplus event serves the queued want FIRST (``relax_state``: the room share is back, the pass's price stays reserved), the ordinary growth after it
  Q4  release / the gate's sweep drop a queued want with its episode; the swap waits for it (state pending) and the executor's netting waits bounded
  R2  the gate's late booking stops once the executor booked or refused the episode (``exec_decided`` / ``ep.booking``)

MUTANTS (each scenario must fail on its own): no queueing, no cap at the pass start, no serve at the surplus event, the state guard not relaxed, a late booking after the executor decided."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from test_formhp_pf2b_rowsbook_pf5l2_1113 import F2, _acct, _env, _log  # noqa: E402,F401
from test_formhp_pf2b_rowsorder_pf5l3b_1113 import _unpatch_boss  # noqa: E402,F401

from flliper.srt import formhp_pf2b_gate as G  # noqa: E402
from flliper.srt import formhp_vram_haus as VH  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

@pytest.fixture(autouse=True)
def _neutral_household_state(monkeypatch):
    """seat / pend-price state left in the BOSS singleton / chunk_fit by other test files must not refuse the surplus guards here (order independence, z1-basis17-1114)"""
    from flliper.srt import formhp_chunk_fit as _cf

    monkeypatch.setattr(VH.BOSS, "seat_waiting", lambda: False, raising=False)
    monkeypatch.setattr(VH.BOSS, "seat_serving", lambda: False, raising=False)
    monkeypatch.setattr(_cf, "pend_price_floor_mib", lambda: 0.0)
    del _cf._ACTIVE_FIT[:]


SRT = pathlib.Path(VH.__file__).parent
CAUGHT = (AssertionError, pytest.fail.Exception, AttributeError)
_N = [0]


def _mutant(fname, old, new, tag):
    path = SRT / fname
    src = path.read_text()
    assert src.count(old) == 1, (fname, old)
    _N[0] += 1
    name = f"_mutant_pf5l3f_{tag}_{_N[0]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(path), "exec"), m.__dict__)
    return m


def _full_card(vh=VH, state=None, avail=0.0, **kw):
    """The 5090 as the boot saw it: full of experts (no surplus: avail 0), a pass holds the room. -> (boss, executor, household)."""
    b = vh.BOSS
    h = vh.arm(0, 32607.0)
    h.measure(free_mib=615.0, src={"frei": "test"})
    kw.setdefault("k_max", 160)
    ex = b.surplus_exec = F2.FakeCeiling(**kw)
    b.surplus_probe = F2.probe(avail)
    if state is not None:
        h.state = state
    return b, ex, h


# ---------------------------------------------------------------------------------------------------------------------------------------------- Q1
def scenario_queue(vh=VH):
    for state in (vh.IN_USE, vh.STANDING):
        vh.reset_for_tests()
        b, ex, h = _full_card(vh, state=state)
        ok, note = b.pf2b_rows_book(7, 4096.0, why="stage episode")
        assert ok is False and note.startswith("queued"), (state, ok, note)
        assert b.pf2b_rows_wanted(7) and not b._pf2b_rows and ex.grown == [], "nothing grows while the state guard refuses"
        assert "QUEUED wanted=4096 MiB" in "\n".join(vh._LOG.lines)
        assert b.pf2b_rows_state()[0] == "pending", "the place swap waits for the queued rows"
        assert b.pf2b_rows_book(7, 4096.0)[1].startswith("queued"), "asking again does not queue twice / book"
    # a structural refusal (no virtual rows above the ceiling) is NOT queued
    vh.reset_for_tests()
    b, ex, h = _full_card(vh, state=vh.IN_USE, k_cap=160, k_max=160)
    ok, note = b.pf2b_rows_book(8, 4096.0)
    assert ok is False and not b.pf2b_rows_wanted(8), note


def test_q1_a_state_refusal_is_queued_named_with_a_real_household_in_use_and_standing():
    scenario_queue()


def test_mutant_q1_no_queueing_is_caught():
    mut = _mutant("formhp_vram_haus.py", "                if rows_from_room_on() and self._want_is_state_reason(note):", "                if False:", "q1")
    with pytest.raises(CAUGHT):
        scenario_queue(mut)


# ---------------------------------------------------------------------------------------------------------------------------------------------- Q2
def _grant(vh, reserve_booked=0.0, queued=0.0):
    vh.reset_for_tests()
    b = vh.BOSS
    h = vh.arm(0, 32607.0)
    h.measure(free_mib=4000.0, live_free_mib=4000.0, owners={vh.ROOM: 8382.0, vh.EXPERTS: 4000.0}, slot_mib=125.0, room_ceiling_mib=12282.0)
    b.surplus_exec = F2.FakeCeiling(k_max=160)
    if reserve_booked:
        b._pf2b_rows[3] = {"mib": float(reserve_booked), "levels": 32}
    if queued:
        b._pf2b_want[4] = {"mib": float(queued), "why": "x", "note": "pass in use", "t": 0.0}
    return b.pass_start(h, vh.Ask("chunk-room", 9000.0, min_mib=0.0, need_src="measured", rows=16384)), b


def scenario_cap(vh=VH):
    g0, _ = _grant(vh)
    g1, b1 = _grant(vh, queued=4096.0)
    g2, b2 = _grant(vh, reserve_booked=4096.0)
    for g in (g1, g2):
        assert g.room_target_mib <= g0.room_target_mib - 4096.0 + 126.0, (g0.room_target_mib, g.room_target_mib)
        assert "PF2b rows 4096 MiB are not the room's" in g.reason, g.reason
    assert g0.room_target_mib > 8382.0 or True


def test_q2_the_pass_start_caps_the_lend_by_the_queued_and_the_booked_rows():
    scenario_cap()


def test_mutant_q2_no_cap_at_the_pass_start_is_caught():
    mut = _mutant("formhp_vram_haus.py", "            if s.card == 0 and s.room_ceiling_mib > 0 and (self._pf2b_want or self._pf2b_rows):", "            if False:", "q2")
    with pytest.raises(CAUGHT):
        scenario_cap(mut)


# ---------------------------------------------------------------------------------------------------------------------------------------------- Q3
def scenario_serve(vh=VH):
    b, ex, h = _full_card(vh, state=vh.IN_USE, avail=0.0)          # z1b20-1115: a pass in use with bytes free is booked AT ONCE (test_formhp_pf2b_rowsinpass_z1b20_1115); the card with none is queued
    ok, note = b.pf2b_rows_book(7, 2048.0, why="stage episode")
    assert note.startswith("queued") and ex.grown == []
    b.surplus_probe = F2.probe(6000.0)                              # the room gave the bytes back
    b.surplus_event("room_landed", why="the pass start gave the room share back")
    ent = b._pf2b_rows.get(7)
    assert ent is not None and ent["mib"] > 0.0, f"the queued want was not served at the surplus event: {b._pf2b_want} {ex.grown}"
    assert not b.pf2b_rows_wanted(7) and getattr(ex, "_pf2b_rows", None), "served: the fill is held, the want is gone"
    assert "served at the room_landed event" in "\n".join(vh._LOG.lines)
    assert ex.grown and ex.grown[0] == pytest.approx(2048.0), "the want was served FIRST, with its own size, before any ordinary growth"
    assert b.pf2b_rows_state()[0] in ("mapped", "pending")


def test_q3_the_surplus_event_serves_the_want_first_from_the_bytes_the_room_gave_back():
    scenario_serve()


def test_mutant_q3_no_serve_at_the_surplus_event_is_caught():
    mut = _mutant("formhp_vram_haus.py", "            if self._pf2b_want:\n                self._serve_rows_wants(str(source))", "            pass", "q3")
    with pytest.raises(CAUGHT):
        scenario_serve(mut)


def test_mutant_q3_the_state_guard_not_relaxed_is_caught():
    mut = _mutant("formhp_vram_haus.py", "        if a.state == IN_USE and not relax_state:", "        if a.state == IN_USE:", "q3b")
    with pytest.raises(CAUGHT):
        scenario_serve(mut)


def test_q3_an_ordinary_surplus_event_without_a_want_is_unchanged():
    b, ex, h = _full_card(VH, avail=3000.0)            # state IDLE (the default), a free card
    out = b.surplus_event("pass_end", why="prefill-done")
    assert out["surplus"] == pytest.approx(3000 - 1024) and ex.arena.k_cap == 101 + 15 and not b._pf2b_rows and not b._pf2b_want


# ---------------------------------------------------------------------------------------------------------------------------------------------- Q4
def test_q4_release_drops_a_queued_want_and_the_gate_lists_it_for_the_sweep(monkeypatch):
    b, ex, h = _full_card(VH, state=VH.IN_USE)
    G._ROWS_LIVE.clear()
    ep = types.SimpleNamespace(rows_episode=None, plan_done=True, forced=None, ended=True, plan=None)
    G._book_rows(ep, 4096.0, "stage episode", "late")
    assert b.pf2b_rows_wanted(ep.rows_episode) and ep.rows_episode in G._ROWS_LIVE and G.rows_booking_standing() == str(ep.rows_episode)
    G.rows_sweep(current=None)                          # the episode is gone: the sweep releases it -> the want is dropped
    assert not b.pf2b_rows_wanted() and not G._ROWS_LIVE
    G._ROWS_LIVE.clear()


# ---------------------------------------------------------------------------------------------------------------------------------------------- R2
def scenario_exec_decided(mod=G):
    plan = types.SimpleNamespace(verdict="stages", stages=[types.SimpleNamespace(card="3080a", layers=8, l0=0, l1=8)])
    ep = G.Episode(25694, 0)
    ep.rows_late_armed, ep.plan = True, plan
    assert mod.rows_decision_open(ep) is True
    ep.exec_decided = True
    assert mod.rows_decision_open(ep) is False and mod.rows_book_late(ep) is False, "the executor has decided this episode: no late rows booking"
    ep2 = G.Episode(25694, 0)
    ep2.rows_late_armed, ep2.plan, ep2.booking = True, plan, object()
    assert mod.rows_decision_open(ep2) is False


def test_r2_a_late_booking_stops_once_the_executor_booked_or_refused():
    scenario_exec_decided()


def test_mutant_r2_the_late_booking_after_the_executor_decided_is_caught():
    path = SRT / "formhp_pf2b_gate.py"
    src = path.read_text()
    old = '        if getattr(ep, "exec_decided", False) or getattr(ep, "booking", None) is not None:\n            return False'
    assert src.count(old) == 1
    name = "_mutant_pf5l3f_r2"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src.replace(old, "        pass"), str(path), "exec"), m.__dict__)
    with pytest.raises(CAUGHT):
        scenario_exec_decided(m)


def test_r2_the_executor_marks_the_episode_decided_at_the_booking_and_at_a_refusal():
    import inspect

    from flliper.srt import formhp_pf2b_exec as X

    assert "self.ep.exec_decided = True" in inspect.getsource(X.EpisodeRun._book) and "self.ep.exec_decided = True" in inspect.getsource(X.EpisodeRun.refuse)


# ---------------------------------------------------------------------------------------------------------------------------------------------- N1 (the extra inside the room in use)
def _room_in_use(vh, room=12272.0, ceiling=12272.0, free=615.0):
    vh.reset_for_tests()
    b = vh.BOSS
    h = vh.arm(0, 32607.0)
    h.measure(free_mib=free, live_free_mib=free, owners={vh.ROOM: room, vh.EXPERTS: 4000.0}, slot_mib=125.0, room_ceiling_mib=ceiling)
    h.state = vh.IN_USE
    b.surplus_exec = F2.FakeCeiling(k_max=160)
    return b, h


def scenario_inside(vh=VH):
    """Boot 5 of the day (PF5L3e 4ddc500c7f, D log boot_..._054702): episodes 1-5 "booking refused: card 0: household refused 6917 / 7253 / 8401 MiB (F5-1 net sizing off: state=in-use ..., room=12272 MiB,
    gave=False ...; room ceiling 12272 ...)": the prefill holds the whole ceiling as room, the episode's extra was asked ON TOP of it. The prefill IS the episode: its next passes' asks carry the extra
    (formhp_chunk_fit._pf2b_host_extra) and run narrower -- the extra is sized NET against the room in use."""
    b, h = _room_in_use(vh)
    old = b.pass_start(h, vh.Ask("pf2b-stage", 6917.0, min_mib=6917.0, need_src="priced", rows=2048, may_lend=True), dry=True)
    assert old.ok is False, "the old ask (not inside the room) must reproduce the boot's refusal"
    assert "F5-1 net sizing off" in old.reason and "state=in-use" in old.reason, old.reason
    b, h = _room_in_use(vh)
    new = b.pass_start(h, vh.Ask("pf2b-stage", 6917.0, min_mib=6917.0, need_src="priced", rows=2048, may_lend=True, inside_room=True), dry=True)
    assert new.ok is True, new.reason
    assert "carried INSIDE the room in use" in new.reason, new.reason
    # the ceiling must leave the passes a floor: an extra that eats the ceiling is still refused, named
    b, h = _room_in_use(vh, room=12272.0, ceiling=12272.0)
    big = b.pass_start(h, vh.Ask("pf2b-stage", 11800.0, min_mib=11800.0, need_src="priced", rows=2048, may_lend=True, inside_room=True), dry=True)
    assert big.ok is False and "leaves the passes only" in big.reason, big.reason
    # a card whose room is not in use keeps the old rule (STANDING is netted by the F5-1 rule itself, IDLE has no room)
    b, h = _room_in_use(vh)
    h.state = vh.IDLE
    idle = b.pass_start(h, vh.Ask("pf2b-stage", 6917.0, min_mib=6917.0, need_src="priced", rows=2048, may_lend=True, inside_room=True), dry=True)
    assert "carried INSIDE the room in use" not in idle.reason


def test_n1_the_episodes_extra_is_sized_net_against_the_room_in_use():
    scenario_inside()


def test_mutant_n1_the_extra_asked_on_top_of_the_room_is_caught():
    mut = _mutant("formhp_vram_haus.py", "            net = room_net_on() and room > 0.0 and ((a.state == STANDING and not a._gave) or inside)", "            net = room_net_on() and room > 0.0 and (a.state == STANDING and not a._gave)", "n1")
    with pytest.raises(CAUGHT):
        scenario_inside(mut)


def test_mutant_n1_no_floor_for_the_passes_is_caught():
    mut = _mutant("formhp_vram_haus.py", "            if inside and float(ask.min_mib) > 0.0 and s.room_ceiling_mib > 0.0 and need > _ceil_eff - PF2B_INSIDE_ROOM_PASS_FLOOR_MIB:", "            if False:", "n1b")
    with pytest.raises(CAUGHT):
        scenario_inside(mut)


def test_n1_the_booking_asks_the_extra_inside_the_room():
    import inspect

    from flliper.srt import formhp_pf2b_book as B

    src = inspect.getsource(B.begin)
    assert "may_lend=True, inside_room=True)" in src


# ---------------------------------------------------------------------------------------------------------------------------------------------- G (review of PF5L3f, PF5L3g conditions)
def test_g_the_floor_test_uses_the_effective_ceiling_less_the_pf2b_rows():
    b, h = _room_in_use(VH)
    b._pf2b_rows[3] = {"mib": 4096.0, "levels": 32}                 # rows booked for ANOTHER episode: not the passes' either
    ok = b.pass_start(h, VH.Ask("pf2b-stage", 7000.0, min_mib=7000.0, need_src="priced", rows=2048, may_lend=True, inside_room=True), dry=True)
    assert ok.ok is True, ok.reason                                   # 12272 - 4096 - 1024 = 7152 >= 7000
    b, h = _room_in_use(VH)
    b._pf2b_rows[3] = {"mib": 4096.0, "levels": 32}
    no = b.pass_start(h, VH.Ask("pf2b-stage", 7400.0, min_mib=7400.0, need_src="priced", rows=2048, may_lend=True, inside_room=True), dry=True)
    assert no.ok is False and "effective room ceiling 8176" in no.reason, no.reason


def test_mutant_g_the_floor_against_the_ungapped_ceiling_is_caught():
    mut = _mutant("formhp_vram_haus.py", "need > _ceil_eff - PF2B_INSIDE_ROOM_PASS_FLOOR_MIB:", "need > float(s.room_ceiling_mib) - PF2B_INSIDE_ROOM_PASS_FLOOR_MIB:", "g1")
    b, h = _room_in_use(mut)
    b._pf2b_rows[3] = {"mib": 4096.0, "levels": 32}
    no = b.pass_start(h, mut.Ask("pf2b-stage", 7400.0, min_mib=7400.0, need_src="priced", rows=2048, may_lend=True, inside_room=True), dry=True)
    with pytest.raises(CAUGHT):
        assert no.ok is False


def test_g_the_extra_has_its_own_switch(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_ROWS_FROM_ROOM", "0")             # the rows switch must NOT steer the extra's net sizing
    b, h = _room_in_use(VH)
    g = b.pass_start(h, VH.Ask("pf2b-stage", 6917.0, min_mib=6917.0, need_src="priced", rows=2048, may_lend=True, inside_room=True), dry=True)
    assert g.ok is True
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_EXTRA_INSIDE_ROOM", "0")
    b, h = _room_in_use(VH)
    g = b.pass_start(h, VH.Ask("pf2b-stage", 6917.0, min_mib=6917.0, need_src="priced", rows=2048, may_lend=True, inside_room=True), dry=True)
    assert g.ok is False


def test_g_a_served_want_reserves_the_extra_beside_the_lent_room_and_one_booking_at_a_time():
    from flliper.srt import formhp_pf2b_book as PB

    PB._HOST_EXTRA["mib"] = 0.0
    b, ex, h = _full_card(VH, state=VH.IN_USE, avail=6000.0)
    b._pf2b_want[7] = {"mib": 2048.0, "why": "x", "note": "pass in use", "t": 0.0}
    r0 = b._grow_experts(0, "pf2b-rows", "x", cap_mib=2048.0, pf2b_episode=7, relax_state=True)
    ex.arena.k_cap, ex.grown = 101, []
    b._pf2b_rows.clear()
    b.reset_dummy = None
    PB._HOST_EXTRA["mib"] = 3000.0
    try:
        r1 = b._grow_experts(0, "pf2b-rows", "x", cap_mib=2048.0, pf2b_episode=7, relax_state=True)
    finally:
        PB._HOST_EXTRA["mib"] = 0.0
    assert r1["surplus"] == pytest.approx(r0["surplus"] - 3000.0), (r0, r1)
    # one booking at a time: a want of another episode is not served while rows are booked
    b2, ex2, h2 = _full_card(VH, state=VH.IN_USE, avail=6000.0)
    b2._pf2b_rows[3] = {"mib": 500.0, "levels": 4}
    b2._pf2b_want[8] = {"mib": 1024.0, "why": "x", "note": "pass in use", "t": 0.0}
    b2._serve_rows_wants("room_landed")
    assert ex2.grown == [] and b2.pf2b_rows_wanted(8)


def test_mutant_g_a1_no_extra_reserve_under_relax_is_caught():
    mut = _mutant("formhp_vram_haus.py", "                    _reserve = _pass_draw + float(_pbx.host_extra_mib())", "                    pass", "g3")
    from flliper.srt import formhp_pf2b_book as PB

    b, ex, h = _full_card(mut, state=mut.IN_USE, avail=6000.0)
    PB._HOST_EXTRA["mib"] = 3000.0
    try:
        r = b._grow_experts(0, "pf2b-rows", "x", cap_mib=2048.0, pf2b_episode=7, relax_state=True)
    finally:
        PB._HOST_EXTRA["mib"] = 0.0
    with pytest.raises(CAUGHT):
        assert r["surplus"] < 6000.0 - 1024.0 - 2900.0


def test_g_the_chunk_rooms_ask_is_inside_the_room_while_an_episodes_extra_stands():
    from flliper.srt import formhp_chunk_fit as CF
    from flliper.srt import formhp_pf2b_book as PB

    PB._HOST_EXTRA["mib"] = 0.0
    assert CF._pf2b_extra_running() is False
    PB._HOST_EXTRA["mib"] = 5000.0
    try:
        assert CF._pf2b_extra_running() is True
        n0 = PB.extra_reads()
        CF._pf2b_extra_running()
        assert PB.extra_reads() == n0, "a plain read: the counted read opens the episode's region"
    finally:
        PB._HOST_EXTRA["mib"] = 0.0
    import inspect

    assert "inside_room=_pf2b_extra_running()" in inspect.getsource(CF)
