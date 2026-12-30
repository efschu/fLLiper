# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-z1b24-1115: the room does not grow over the rows an episode has BOOKED.

Boot Z1B23 (b1724c07ec, D log boot_..._b1724c07ec_1116_015722.D.log): Z.37686 ``ROWS-BOOK episode=1 rows_mib=1402 levels=11`` (``k_cap=164->175``, Z.37680), Z.37681 ``KVELASTIC shrink slots_per_layer=80->91 arena_mib=+1402
map-up=map-thread(committed at the next round boundary)``; in the SAME second ``pass_start consumer=chunk-room need=6780 ... room 8402->11096 (+2694) ... PF2b rows 1402 MiB are not the room's: lend ceiling 12498 -> 11096``
and ``KVELASTIC grow slots_per_layer=90->69 demoted=517 arena_mib=-2598``. The mapped rows are the LEADING rows of every layer: lowering the ladder's level k to 69 unmaps the booked top rows first. The swap build that followed:
``ROWS-GEOMETRY occupied_by_experts=16/35/57 mapped_level_k=17/36/58`` (one free row per layer), ``HOSTROWS mapped: 20 kept, 9904 UNMAPPED (lent to the chunk room)``, ``mapped_free_rows=0 ... need_rows>=792`` ->
``XferRefused: the swap's rows were not booked ... 792 mapped 5090 rows are needed, 0 stand``. Episode 2: booked 646 MiB / 5 levels, needed 942, 0 stood.
The cap of PF5L3f moved a NUMBER (the lend ceiling 12498 - 1402), the booked rows stayed unprotected. ``_give_ceiling`` (a pass / a seat does not take booked rows back) and the swap hold (pf5l3j2: the room does not grow
while a swap holds rows) already keep rows; the booked-but-not-yet-built stretch had no such rule.

  K1  rows booked (``_pf2b_rows``): a pass start whose lend would GROW the room keeps the room (8402 stays 8402, named); a pass start that shrinks the room is unchanged
  K2  without a booking the same ask grows the room as before (8402 -> 11096)
  K3  the switch FLLIPER_FORMHP_PF2B_ROWS_KEEP_ROOM=0 = the boot's grant
  K4  the swap build's state line carries the booked levels / MiB and k_cap beside the counted mapped rows

MUTANTS (each must fail on its own): the rule removed, the rule applied without a booking."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from test_formhp_pf2b_rowsbook_pf5l2_1113 import F2  # noqa: E402,F401
from test_formhp_pf2b_rowsorder_pf5l3b_1113 import _unpatch_boss  # noqa: E402,F401

from flliper.srt import formhp_pf2b_swapbuild as SB  # noqa: E402
from flliper.srt import formhp_vram_haus as VH  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

SRT = pathlib.Path(VH.__file__).parent
CAUGHT = (AssertionError, pytest.fail.Exception, AttributeError)
_N = [0]


def _mutant(old, new, tag):
    path = SRT / "formhp_vram_haus.py"
    src = path.read_text()
    assert src.count(old) == 1, old
    _N[0] += 1
    name = f"_mutant_z1b24_{tag}_{_N[0]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(path), "exec"), m.__dict__)
    return m


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    from flliper.srt import formhp_chunk_fit as _cf

    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_ROWS_KEEP_ROOM", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_ROWS_FROM_ROOM", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_SURPLUS_EXPERTS", raising=False)
    monkeypatch.setattr(VH.BOSS, "seat_waiting", lambda: False, raising=False)     # seat / pend-price state of other test files must not refuse the surplus guards (order independence)
    monkeypatch.setattr(VH.BOSS, "seat_serving", lambda: False, raising=False)
    monkeypatch.setattr(_cf, "pend_price_floor_mib", lambda: 0.0)
    del _cf._ACTIVE_FIT[:]
    VH.reset_for_tests()
    yield
    VH.reset_for_tests()


def _boot(vh=VH, booked=True):
    """the card at Z.37799: room 8402 MiB, lend ceiling 12498, experts 7618, ask need 6780 (rows 12608); ROWS-BOOK 1402 MiB / 11 levels standing"""
    vh.reset_for_tests()
    b = vh.BOSS
    h = vh.arm(0, 32607.0)
    h.measure(free_mib=4581.0, live_free_mib=3481.0, plan_line_mib=1024.0, hard_floor_mib=400.0, pool_free_mib=0.0, slot_mib=762.0 / 6, room_ceiling_mib=12498.0,
              owners={vh.ROOM: 8402.0, vh.EXPERTS: 7618.0, vh.PASS: 3914.0}, src={"frei": "test"})
    h.state = vh.IN_USE
    if booked:
        b._pf2b_rows[1] = {"mib": 1402.0, "levels": 11}
    return b, h


def scenario_keep(vh=VH):
    b, h = _boot(vh, booked=True)
    g = b.pass_start(h, vh.Ask("chunk-room", 6780.0, min_mib=0.0, need_src="measured", rows=12608), dry=True)
    assert g.room_target_mib == pytest.approx(8402.0) and g.room_delta_mib == pytest.approx(0.0), (g.room_target_mib, g.room_delta_mib, g.reason)
    assert "are booked for an episode's place swap: the room stays 8402 MiB" in g.reason, g.reason
    return g


def test_k1_booked_rows_keep_the_room_where_it_is():
    scenario_keep()


def test_mutant_k1_without_the_rule_the_boots_lend_returns():
    mut = _mutant("            if s.card == 0 and self._pf2b_rows and rows_keep_room_on() and target > room and self.pf2b_rows_pending_mib() <= 0.0:", "            if False:", "k1")
    with pytest.raises(CAUGHT):
        scenario_keep(mut)


def test_k1_a_pass_start_that_shrinks_the_room_is_unchanged():
    b, h = _boot(VH, booked=True)
    g = b.pass_start(h, VH.Ask("chunk-room", 1000.0, min_mib=0.0, need_src="measured", rows=2048), dry=True)
    assert g.room_target_mib <= 8402.0 and "the room stays" not in g.reason, (g.room_target_mib, g.reason)


def test_k2_without_a_booking_the_same_ask_grows_the_room():
    b, h = _boot(VH, booked=False)
    g = b.pass_start(h, VH.Ask("chunk-room", 6780.0, min_mib=0.0, need_src="measured", rows=12608), dry=True)
    assert g.room_target_mib > 8402.0 and "booked for an episode" not in g.reason, (g.room_target_mib, g.reason)


def test_mutant_k2_the_rule_without_a_booking_is_caught():
    mut = _mutant("            if s.card == 0 and self._pf2b_rows and rows_keep_room_on() and target > room and self.pf2b_rows_pending_mib() <= 0.0:", "            if s.card == 0 and rows_keep_room_on() and target > room and self.pf2b_rows_pending_mib() <= 0.0:", "k2")
    b, h = _boot(mut, booked=False)
    g = b.pass_start(h, mut.Ask("chunk-room", 6780.0, min_mib=0.0, need_src="measured", rows=12608), dry=True)
    with pytest.raises(CAUGHT):
        assert g.room_target_mib > 8402.0


def test_k3_the_switch_off_is_the_boots_grant(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_ROWS_KEEP_ROOM", "0")
    b, h = _boot(VH, booked=True)
    g = b.pass_start(h, VH.Ask("chunk-room", 6780.0, min_mib=0.0, need_src="measured", rows=12608), dry=True)
    assert g.room_target_mib > 8402.0, g.reason


def test_k4_the_state_line_names_booked_levels_and_k_cap_beside_the_mapped_rows():
    b, h = _boot(VH, booked=True)
    b.surplus_exec = F2.FakeCeiling(k_cap=175, k_max=200)
    line = SB.rows_state_line({0: [], 1: []}, 9924, 792, int(2.64 * (1 << 20)), h)
    assert "booked=ep1:1402MiB/11lv k_cap=175" in line and "mapped_free_rows=0" in line and "need_rows>=792" in line, line


def test_k5_a_map_up_still_in_flight_is_the_pf5l2_b2_branch_the_room_may_grow():
    b, h = _boot(VH, booked=True)
    b.surplus_exec = F2.FakeCeiling(busy="map-up in flight")
    g = b.pass_start(h, VH.Ask("chunk-room", 6780.0, min_mib=0.0, need_src="measured", rows=12608), dry=True)
    assert g.room_target_mib > 8402.0 and "the room stays" not in g.reason, (g.room_target_mib, g.reason)


# ---------------------------------------------------------------------------------------------------------------------------------------------- z1b26 (B): a busy map-up / a held alias queues the want
BOOT_NOTES = ("ElasticRefused: ElasticRefused: FORMHP-KVELASTIC: the map-up to 65 rows was refused (alias busy: live pool blocks still sit on the held cells): the rows stay owed, the next ask is priced",
              "ElasticRefused: FORMHP-KVELASTIC: a map-up to 80 rows runs on the map thread (committed at the next round boundary)")


def scenario_busy_queues(vh=VH, note=BOOT_NOTES[0]):
    """Boot Z1B25 Z.46676 / 47067 / 51852 / 54629: ``ROWS-BOOK late episode=N NOT booked by the household: the ceiling raise refused: ElasticRefused ...`` -> ``booked=none`` -> the swap build counted 0 rows -> XferRefused"""
    vh.reset_for_tests()
    b = vh.BOSS
    h = vh.arm(0, 32607.0)
    h.measure(free_mib=3000.0, live_free_mib=3000.0, plan_line_mib=1024.0, hard_floor_mib=400.0, slot_mib=125.0, room_ceiling_mib=12498.0, owners={vh.ROOM: 0.0, vh.EXPERTS: 9000.0})
    b.surplus_exec = F2.FakeCeiling(k_max=160, refuse=note)
    b.surplus_probe = lambda: {"avail_mib": 7000.0, "line_mib": 400.0, "reserve_mib": 0.0, "prefill_waits": False, "note": "test"}
    ok, why = b.pf2b_rows_book(4, 4096.0, why="stage episode (plan stages)")
    assert ok is False and why.startswith("queued") and b.pf2b_rows_wanted(4), (ok, why)
    return b


def test_z1b26_a_busy_map_up_or_a_held_alias_queues_the_want_instead_of_dropping_it():
    for note in BOOT_NOTES:
        scenario_busy_queues(note=note)


def test_z1b26_the_queued_want_is_served_when_the_map_up_is_free():
    b = scenario_busy_queues()
    b.surplus_exec = F2.FakeCeiling(k_max=160)                      # the map-up ended
    st, _ = b.pf2b_rows_serve_now(4, "pf2b-swap")
    assert st in ("mapped", "pending") and b._pf2b_rows.get(4) and not b.pf2b_rows_wanted(4)


def test_z1b26_a_structural_ceiling_refusal_is_still_not_queued():
    VH.reset_for_tests()
    b = VH.BOSS
    h = VH.arm(0, 32607.0)
    h.measure(free_mib=3000.0, live_free_mib=3000.0, plan_line_mib=1024.0, hard_floor_mib=400.0, slot_mib=125.0, room_ceiling_mib=12498.0, owners={VH.ROOM: 0.0, VH.EXPERTS: 9000.0})
    b.surplus_exec = F2.FakeCeiling(k_max=160, refuse="no virtual rows left above the ceiling")
    b.surplus_probe = lambda: {"avail_mib": 7000.0, "line_mib": 400.0, "reserve_mib": 0.0, "prefill_waits": False, "note": "test"}
    ok, why = b.pf2b_rows_book(5, 4096.0)
    assert ok is False and not b.pf2b_rows_wanted(5), why


def test_mutant_z1b26_without_the_busy_rule_the_booking_is_dropped():
    mut = _mutant('        if n.startswith("the ceiling raise refused: ElasticRefused") and ("alias busy" in n or "map-up" in n or "rows stay owed" in n):', "        if False:", "z1b26")
    with pytest.raises(CAUGHT):
        scenario_busy_queues(mut)
