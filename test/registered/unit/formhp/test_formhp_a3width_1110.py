# SPDX-License-Identifier: Apache-2.0
"""formhp-a3width-1110 (CPU only): the SOFT plan line at the pass start -- a pass whose width already fits the card above the HARD floor books no lend for the MiB the plan line lacks.

Befund (A3 boot 154037, log line 30927): ``pass_start need=505 rows=64 ... frei=765 -> grant room 0->1516`` at EVERY 64-row pass. The 1024 MiB plan line counted as a shortage
(lack = 505 - (765 - 1024) = 764 MiB -> two whole slots), ``ChunkFit.room()`` came back at ``rows_fit >= target`` without a grow ("fits as it is"), so the grant stayed paper but
still started victim-move jobs (64/min). The plan line is SOFT at runtime, hard is the floor (near-OOM 400) only. The line's own numbers sit on the border --
765 - 400 = 365 MiB is LESS than the pass's 505 MiB, so that pass does not fit above the hard floor and keeps its lend; the soft rule fires where the card really carries the
pass above the floor (the tests below name both figures).
"""
from __future__ import annotations

import inspect
import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_peer_vram as pv  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.srt.layers.moe import formhp_peer_cold as PC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

SLOT = 758.0            # the arena slot of the A3 boot (the log's grant 0 -> 1516 = two whole slots)
CEILING = 11980.0
EXPERTS = 11882.0


@pytest.fixture(autouse=True)
def _clean():
    vh.reset_for_tests()
    yield
    vh.reset_for_tests()


def _acct(free: float, live: float) -> vh.Haushalt:
    """The 5090's account: plan line 1024 (soft), hard floor 400 (near-OOM), nothing lent yet."""
    vh.reset_for_tests()
    a = vh.arm(0, 32607, plan_line_mib=1024.0, hard_floor_mib=400.0)
    a.measure(free_mib=free, live_free_mib=live, owners={vh.ROOM: 0.0, vh.EXPERTS: EXPERTS, vh.POOL: 0.0},
              slot_mib=SLOT, room_ceiling_mib=CEILING, partner_free_places=2000)
    return a


def _ask(need: float, fits: bool) -> vh.Ask:
    return vh.Ask("chunk-room", need, rows=64, fits_as_is=fits)


def test_a_pass_that_fits_above_the_hard_floor_books_no_lend_for_the_soft_plan_line():
    a = _acct(1200.0, 1400.0)                       # free 1200 - floor 400 = 800 MiB of hard room carries the pass's 505 MiB
    g = a.pass_start(_ask(505.0, True))
    assert g.room_delta_mib == 0 and g.lend_slots == 0 and g.to_partner == 0 and g.to_cpu == 0
    assert "plan line is soft" in g.reason and "no lend for the 329 MiB the plan line lacks" in g.reason
    assert a.counters["soft_plan_line"] == 1 and a.counters.get("f5_lent_n", 0) == 0


def test_without_the_fits_as_is_flag_the_old_lend_stands():
    """MUTANT against the rule above: the same layout without the consumer's ``fits_as_is`` keeps the plan line's shortage -- one whole slot."""
    a = _acct(1200.0, 1400.0)
    g = a.pass_start(_ask(505.0, False))
    assert g.lend_slots >= 1 and g.room_delta_mib == pytest.approx(SLOT)
    assert a.counters.get("soft_plan_line", 0) == 0


def test_the_befund_s_own_numbers_stay_on_the_border_and_keep_their_lend():
    """The A3 line itself (need 505, frei 765, floor 400): 765 - 400 = 365 MiB is BELOW the pass, so this pass does not fit above the hard floor -- the soft rule names nothing.
    Step ii A: the BOOKING of two whole slots stands exactly as the Befund logged it; only the victim plan goes paper (fits_as_is)."""
    a = _acct(765.0, 900.0)
    g = a.pass_start(_ask(505.0, True))
    assert g.room_delta_mib == pytest.approx(2 * SLOT)                       # the booking the Befund shows: two whole slots from the rounded plan-line lack
    assert g.lend_slots == 0 and g.to_partner == 0 and g.to_cpu == 0         # step ii A: booked only -- no victims planned while room() does not grow
    assert g.wait == vh.WAIT_NONE and g.max_wait_ms == 0
    assert a.counters.get("soft_plan_line", 0) == 0
    assert a.counters.get("paper_grant", 0) == 1


def test_a_pass_that_does_not_fit_the_avail_keeps_its_lend():
    """Step ii A: "keeps its lend" means the BOOKING -- the fits_as_is grant still zeros the victim fields."""
    a = _acct(765.0, 900.0)                         # need 800 over a free of 765: nothing soft here
    g = a.pass_start(_ask(800.0, True))
    assert g.room_delta_mib == pytest.approx(2 * SLOT)                       # ceil((800 - (765 - 1024)) / 758) = two slots booked
    assert g.lend_slots == 0 and g.to_partner == 0


def test_the_live_driver_free_caps_the_room_the_soft_rule_declines_to_lend():
    a = _acct(1200.0, 500.0)                        # the driver has only 500 free: 500 - 400 = 100 MiB < the pass's 505 -> the booking stays
    g = a.pass_start(_ask(505.0, True))
    assert g.room_delta_mib == pytest.approx(SLOT) and g.lend_slots == 0     # the capped booking stands, the victims are paper
    assert "live driver-free" in g.reason


def test_fifty_passes_of_the_same_width_book_nothing_on_the_household_level():
    """64 jobs/min with a paper grant: on the household's level the same 50 pass starts now book 0 slots and name no victim place."""
    a = _acct(1200.0, 1400.0)
    a._last_to_partner = 0
    assert sum(a.pass_start(_ask(505.0, True)).lend_slots for _ in range(50)) == 0
    assert int(a._last_to_partner) == 0 and a.counters["soft_plan_line"] == 50


def test_the_chunk_fit_ask_names_the_width_that_fits_as_it_is():
    src_room = inspect.getsource(cf.ChunkFit.room)
    assert "rows_fit=int(rows_fit)" in src_room                                   # the lending branch hands the width it measured to the ask
    assert "fits_as_is" in inspect.getsource(cf.ChunkFit._haus_ask)


def test_a3_numbers_book_the_grant_but_plan_no_victims():
    """Step ii A with the Befund's own figures (need 505, rows 64, frei 765, Treiber-frei 721): the grant stays a BOOKING (room grows over the soft plan
    line) but plans NO victims -- the width fits as it is, ChunkFit.room() never grows, so no victim-move job ever has a reason to run."""
    a = _acct(765.0, 721.0)
    g = a.pass_start(_ask(505.0, True))
    assert g.room_delta_mib > 0 and g.room_target_mib > 0                         # the booking stands exactly as today
    assert g.lend_slots == 0 and g.to_partner == 0 and g.to_cpu == 0              # the victim fields are paper
    assert g.wait == vh.WAIT_NONE                                                 # WAIT_NONE == "" -> the log line shows warte=-
    assert g.max_wait_ms == 0
    assert "booked only" in g.reason
    assert a._last_to_partner == 0                                                # a never-landing booking starts no wait-time estimate ...
    assert a._grant_t is None                                                     # ... and no room_granted span
    assert a._last_target == g.room_target_mib                                    # the booking itself is kept as today
    assert a.counters["paper_grant"] == 1


def test_mutant_without_the_fits_flag_the_old_victim_plan_stands():
    """MUTANT against the rule above: the SAME layout with fits_as_is False keeps the whole victim plan and the grant span."""
    a = _acct(765.0, 721.0)
    g = a.pass_start(_ask(505.0, False))
    assert g.lend_slots >= 1 and g.to_partner >= 1
    assert g.wait == vh.WAIT_VICTIMS and g.max_wait_ms >= 0
    assert a._grant_t is not None
    assert a.counters.get("paper_grant", 0) == 0


def test_a_consumer_that_really_grows_still_plans_victims():
    """fits_as_is False = rows above the width that fits as it is: room() really grows -- one slot more than the mutant's need, and every slot gets a
    measured partner place (partner_free_places 2000), so the victim plan (partner places, no CPU spill) is kept."""
    a = _acct(765.0, 721.0)
    g = a.pass_start(_ask(2000.0, False))
    assert g.lend_slots >= 2 and g.to_partner >= 2 and g.to_cpu == 0
    assert a._last_to_partner >= 2 and a._grant_t is not None
    assert a.counters.get("paper_grant", 0) == 0


# --- ii-B: KV-AHEAD's room prediction takes the width the peers last carried (formhp-a3width-1110 ii-B) -------------------------------


def _sched_stand(peer_cap_last):
    """A sched stand-in: a chunked request with 136000 uncached rest rows (the A3 boot's queue), the peer-cap pair on its fit."""
    fit = SimpleNamespace(cap=16384, page=64, _avail=2048 << 20, _peer_cap_last=peer_cap_last)
    cr = SimpleNamespace(origin_input_ids=[0] * 136000, prefix_indices=[])
    return SimpleNamespace(_formhp_chunk_fit=fit, chunked_req=cr, waiting_queue=())


def _capture_room_for_rows(monkeypatch):
    seen = []

    def fake(fit, ex, rows):
        seen.append(int(rows))
        return 0

    monkeypatch.setattr(ke, "_room_for_rows", fake)
    return seen


def test_predict_room_sizes_on_the_peer_carried_width(monkeypatch):
    """ii-B with the Befund's figures: peers carried 64 of 14848 rows -> the prediction prices 64 rows, not the whole rest; and _room_for_rows
    gives 0 below ROOM_MIN_ROWS (1024), so no room is predicted and no victims are moved ahead."""
    seen = _capture_room_for_rows(monkeypatch)
    assert ke.predict_room(_sched_stand((14848, 64)), None) == (0, False)
    assert seen == [64]


def test_predict_room_without_a_peer_cap_record_keeps_the_full_rest(monkeypatch):
    """Counter-check: no _peer_cap_last (switch off / no decision yet) -> the old prediction over the whole rest."""
    seen = _capture_room_for_rows(monkeypatch)
    assert ke.predict_room(_sched_stand(None), None) == (0, False)
    assert seen == [136000]


def test_predict_room_with_an_uncut_peer_cap_keeps_the_full_rest(monkeypatch):
    """No cut at the last pass (got == rows): the width the peers carried IS the whole requested width -- the prediction stays on rem."""
    seen = _capture_room_for_rows(monkeypatch)
    assert ke.predict_room(_sched_stand((14848, 14848)), None) == (0, False)
    assert seen == [136000]


def test_peer_cap_records_the_width_the_peers_carried():
    src = inspect.getsource(cf.ChunkFit._peer_cap)
    assert "_peer_cap_last = (int(rows), int(got))" in src                       # the pair is remembered beside cap_rows, O(1), no extra board read


# --- (b): the peer's plan line is SOFT at run time (FLLIPER_FORMHP_PEER_SOFT_PLAN, default ON) ---------------------------------------------


@pytest.fixture
def peer_board(monkeypatch):
    import types

    from flliper.srt import feature_effect as fe

    fe.reset_for_tests()
    pv.detach_peer()
    pv.detach_host()
    pv.MEM["cuda"] = None
    monkeypatch.setattr(pv, "model_price", lambda: (0.0, 0.0))
    b = types.SimpleNamespace(stats=np.zeros((3, PC.N_ST), dtype=np.float64))
    pv.attach_host(b)
    yield b
    pv.detach_host()


def _peer(b, card, free, ret=0.0, a=0.0, bb=0.0391):
    b.stats[card, PC.ST_PV_FREE], b.stats[card, PC.ST_PV_RET] = free, ret
    b.stats[card, PC.ST_PV_A], b.stats[card, PC.ST_PV_B], b.stats[card, PC.ST_PV_ROUNDS] = a, bb, 12
    b.stats[card, PC.ST_PV_AMAX] = a
    b.stats[card, PC.ST_PV_LASTMIN] = free


def test_a3_peer2_with_a_hair_over_the_plan_line_carries_the_whole_width_on_the_hard_line(peer_board):
    """A3 boot 154037: 'peer2 binds 64 rows (free 1005 + trimmable 23 - plan line = 4 MiB; measured price 0 + 0.0391 MiB/row)' for a 1.5 M-token prefill. The 4 MiB over the
    plan line gave 102 rows -> one page, while the hard line (400) carries 16000 rows: the plan line is a plan target, soft at run time."""
    _peer(peer_board, 1, 2200.0)
    _peer(peer_board, 2, 1005.0, ret=23.0)
    rows, note, binding = pv.cap_rows(14848, 64, plan_mib=1024, hard_mib=400)
    assert (rows, binding) == (14848, None) and note == ""
    w = pv.widths(14848, 64, plan_mib=1024, hard_mib=400)
    assert w[2]["w"] >= 14848 and w[2]["hard"] == 1.0 and w[2]["plan"] == 400.0      # the line that served is the hard line: peer rooms are priced against it
    assert w[1]["hard"] == 0.0 and w[1]["plan"] == 1024.0
    # Review the board's free / trimmable MiB stay in every width record (a trailing comment had swallowed both keys)
    assert (w[2]["free"], w[2]["ret"]) == (1005.0, 23.0) and w[1]["free"] == 2200.0


def test_the_hard_line_still_cuts_where_it_cannot_carry_the_width(peer_board):
    _peer(peer_board, 2, 450.0)                                                      # 50 MiB over the hard line: (50 - 0) / 0.0391 = 1278 -> 1216 rows
    rows, note, binding = pv.cap_rows(14848, 64, plan_mib=1024, hard_mib=400)
    assert (rows, binding) == (1216, "peer2")
    assert "HARD line" in note                                                       # the plan line gives < 1 page here: the old named fallback (not the new soft branch)


def test_the_plan_line_still_serves_where_it_carries_the_whole_width(peer_board):
    _peer(peer_board, 2, 3000.0)
    w = pv.widths(14848, 64, plan_mib=1024, hard_mib=400)
    assert w[2]["w"] >= 14848 and w[2]["hard"] == 0.0 and w[2]["plan"] == 1024.0


def test_mutant_the_switch_off_keeps_the_plan_first_cliff(peer_board, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_SOFT_PLAN", "0")
    _peer(peer_board, 2, 1005.0, ret=23.0)
    rows, note, binding = pv.cap_rows(14848, 64, plan_mib=1024, hard_mib=400)
    assert (rows, binding) == (64, "peer2") and "plan line = 4 MiB" in note              # the A3 line, bit for bit


# --- (b-1) / (b-2): the S4a width verdict never binds the host to a peer that is merely cold-priced or busy -----------------------------------


def _boss_cold():
    """The host account of a COLD start: no pass measured, no destination priced (a fresh boot, the A3 line 'Pass-Gerade ungemessen')."""
    vh.reset_for_tests()
    return vh.arm(0, 32607, plan_line_mib=1024.0, hard_floor_mib=656.0, clock=lambda: 0.0)


def _a3_peer2():
    # peer2 of the A3 boot: 1028 MiB have, plan line 1024, price 0 + 0.0391 MiB/row, row term to the knee 2048 -> every width above 64 lacks a few MiB on the plan line
    return {"w": 64.0, "a": 0.0, "b": 0.0391, "stage": 0.0, "knee": 2048.0, "have": 1028.0, "plan": 1024.0}


def _a3_rooms(**kw):
    info = {"lend_ok": True, "ceiling_mib": 4000.0, "targets": [(3, 500), (-1, 1 << 30)], "move_mib": 24.0}
    info.update(kw)
    return {2: info}


def test_a3_cold_start_with_14_waiting_gets_a_wide_width_not_64():
    """A3 boot 154037: 'rest=14848 target=14848 host_fit=64 peer_fit={1:14848,2:64} ... breite 64 ... Peer-Raum nicht bewertet: Pass-Gerade ungemessen'. Cold: the host
    width is the widest the geometry carries (the order of 7xc4d: thousands of rows), the peer room is planned, the verdict says cold."""
    _boss_cold()
    pw = vh.BOSS.plan_width(14848, 1538163, 64, 64, {1: dict(_a3_peer2(), w=14848.0), 2: _a3_peer2()}, rooms=_a3_rooms(), host_targets=[(3, 500), (-1, 1 << 30)])
    assert pw.w >= 4000 and pw.binding == 2 and 2 in pw.room_mib
    assert "Kaltstart" in pw.why and "ungemessen" in pw.why


def test_a3_cold_start_with_a_busy_peer_is_not_bound_to_it():
    """The lines: 'w=128: Peer 2 nicht leihbar; w=256: ...' -- the peer-room request in flight (busy) made every candidate fail and the width stayed 64."""
    _boss_cold()
    pw = vh.BOSS.plan_width(14848, 1538163, 64, 64, {1: dict(_a3_peer2(), w=14848.0), 2: _a3_peer2()}, rooms=_a3_rooms(lend_ok=False, lend_why="busy"))
    assert pw.w >= 4000 and "beschäftigt" in pw.why


def test_a_refused_or_switched_off_peer_stays_a_real_limit():
    for why in ("refused", "off", ""):
        _boss_cold()
        pw = vh.BOSS.plan_width(14848, 1538163, 64, 64, {1: dict(_a3_peer2(), w=14848.0), 2: _a3_peer2()}, rooms=_a3_rooms(lend_ok=False, lend_why=why))
        assert pw.w == 64 and not pw.room_mib and "nicht leihbar" in pw.why, (why, pw.why)


def test_a_ceiling_the_peer_room_cannot_carry_stays_a_real_limit_also_cold():
    _boss_cold()
    pw = vh.BOSS.plan_width(14848, 1538163, 64, 64, {1: dict(_a3_peer2(), w=14848.0), 2: _a3_peer2()}, rooms=_a3_rooms(ceiling_mib=1.0))
    assert pw.w <= 128 and "leihbar" in pw.why


def test_the_cascade_names_why_a_card_is_not_lendable():
    src = inspect.getsource(__import__("flliper.srt.layers.moe.formhp_swap_cascade", fromlist=["x"]).CascadeSwapDriver.peer_room_boss_info)
    assert '"lend_why": lend_why' in src and '"busy"' in src and '"refused"' in src
