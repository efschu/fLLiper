# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-z1b20-1115: the PF2b rows of an episode whose PASS holds the room are booked in that decision -- not queued, not dropped.

Boot Z1B19 (e9790ac4a1, D log boot_..._e9790ac4a1_1115_214634.D.log): "FORMHP-PF2B-ROWS-BOOK card=0 episode=1 QUEUED wanted=4096 MiB: pass in use: der Pass hat den Raum" (Z.18141), then at the swap build
"NOT served ... gemessen 7721 [driver-free 8061 - books 340 ...] - Linie 1024 - reserviert 10640 = -3319 MiB < eine Ebene 127 MiB" (Z.18257 / 18333), then "queued want dropped (gate episode end)" (Z.18399) and
"episode ended in phase book: the booked rows are not mapped yet ... passes=0" (Z.18400). A refusal of the Hauptverteiler is a BOOKING error -- the need is booked, shortage = streaming.

Two defects, both booking errors of the household:
  W1  the episode IS the pass that holds the room, yet the state guard of the surplus path ("pass in use") refused its rows -- they were queued for an event the episode does not wait for
  W2  the relaxed growth reserved the lent room's whole PHYSICAL size (``transient`` 10640 MiB, kept by the deadband after the pass start had booked the room down to 6840) although the decided pass draws
      from the driver only its price MINUS the kept pool's credit (5142 - 2736 = 2406 MiB; KVELASTIC's own line "pending pass needs 2406 MiB"): the room bytes above that were counted as the pass's twice

  B1  the boot's numbers: a pass in use (PASS 5143, pool 2736, room 6840 booked / 10640 lent, driver-free 7721) books the 4096 MiB at once -- rows_mib / levels, no QUEUED, no want
  B2  the pass keeps its draw (price net of the pool) and the episode its extra: with no pool the same card books less, with a running extra less again -- never into the pass's bytes
  B3  a STANDING room is booked at once as well; an IDLE card keeps the unrelaxed guards (the lent room's size reserved) -- nothing else moves
  B4  a card that really has no bytes (below one level above the pass's draw) is still the named state refusal (queued) -- shortage is named, never an OOM; a partial size books the levels that fit (streaming covers the rest)
  B5  FLLIPER_FORMHP_PF2B_ROWS_IN_PASS=0 = PF5L3f/m4 exactly (queued, the reserve of pf5l3g): the boot's refusal is reproduced

MUTANTS (each scenario must fail on its own): the state guard not relaxed at the booking, the reserve counting the lent room (transient) again, the pool not netted, the extra not reserved."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from test_formhp_pf2b_rowsbook_pf5l2_1113 import F2, _log  # noqa: E402,F401
from test_formhp_pf2b_rowsorder_pf5l3b_1113 import _unpatch_boss  # noqa: E402,F401

from flliper.srt import formhp_pf2b_book as PB  # noqa: E402
from flliper.srt import formhp_vram_haus as VH  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

MIB = 1 << 20
SRT = pathlib.Path(VH.__file__).parent
CAUGHT = (AssertionError, pytest.fail.Exception, AttributeError)
_N = [0]


@pytest.fixture(autouse=True)
def _neutral_household_state(monkeypatch):
    from flliper.srt import formhp_chunk_fit as _cf

    monkeypatch.setattr(VH.BOSS, "seat_waiting", lambda: False, raising=False)
    monkeypatch.setattr(VH.BOSS, "seat_serving", lambda: False, raising=False)
    monkeypatch.setattr(_cf, "pend_price_floor_mib", lambda: 0.0)
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_ROWS_IN_PASS", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_ROWS_FROM_ROOM", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_REFILL_HARD_LINE", raising=False)
    del _cf._ACTIVE_FIT[:]
    PB._HOST_EXTRA["mib"] = 0.0
    yield
    PB._HOST_EXTRA["mib"] = 0.0
    VH.reset_for_tests()
    VH.BOSS.surplus_probe = None


def _mutant(fname, old, new, tag):
    path = SRT / fname
    src = path.read_text()
    assert src.count(old) == 1, (fname, old)
    _N[0] += 1
    name = f"_mutant_z1b20_{tag}_{_N[0]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(path), "exec"), m.__dict__)
    return m


def _boot_card(vh=VH, state=None, avail=7721.0, pool=2736.0, passmib=5143.0, room=6840.0, lent=10640.0):
    """The 5090 as boot Z1B19 saw it at the swap build (Z.18257): a pass in use (PASS 5143, the kept pool 2736), the room BOOKED at 6840 but 10640 MiB still lent physically (``transient``, deadband), the
    driver-free less the books 7721, the hard line 400. -> (boss, executor, household)."""
    vh.reset_for_tests()
    vh._LOG.keep_lines = 300
    vh._LOG.lines.clear()
    b = vh.BOSS
    h = vh.arm(0, 32607.0)
    h.measure(free_mib=615.0, live_free_mib=8061.0, plan_line_mib=1024.0, hard_floor_mib=400.0, pool_free_mib=pool, slot_mib=125.0, room_ceiling_mib=12415.0,
              owners={vh.ROOM: room, vh.PASS: passmib, vh.EXPERTS: 8436.0}, src={"frei": "test"})
    ex = b.surplus_exec = F2.FakeCeiling(k_max=160, transient=int(lent * MIB))
    b.surplus_probe = lambda: {"avail_mib": float(avail), "line_mib": 400.0, "reserve_mib": 0.0, "prefill_waits": False, "note": "test"}
    h.state = vh.IN_USE if state is None else state
    return b, ex, h


# ---------------------------------------------------------------------------------------------------------------------------------------------- B1
def scenario_booked_in_the_pass(vh=VH):
    b, ex, h = _boot_card(vh)
    ok, note = b.pf2b_rows_book(1, 4096.0, why="forced PF2b episode")
    text = "\n".join(vh._LOG.lines)
    assert ok is True, (note, text)
    assert "QUEUED" not in text and not b.pf2b_rows_wanted(1) and not b._pf2b_want, text
    ent = b._pf2b_rows.get(1)
    assert ent is not None and ent["mib"] > 3800.0 and ent["levels"] >= 30, ent                       # 32 levels x 126.6 MiB = 4051 MiB of the 4096 asked
    assert "FORMHP-PF2B-ROWS-BOOK card=0 episode=1 rows_mib=" in text and "levels=" in text, text
    assert ex.grown == [pytest.approx(4096.0)] and getattr(ex, "_pf2b_rows", None), ex.grown
    assert b.pf2b_rows_state()[0] in ("mapped", "pending")


def test_b1_a_pass_in_use_books_the_rows_in_the_same_decision_with_the_boots_numbers():
    scenario_booked_in_the_pass()


def test_mutant_b1_the_state_guard_not_relaxed_at_the_booking_is_caught():
    mut = _mutant("formhp_vram_haus.py", "            _relax = a.state in (IN_USE, STANDING) and rows_in_pass_on()", "            _relax = False", "b1a")
    with pytest.raises(CAUGHT):
        scenario_booked_in_the_pass(mut)


def test_mutant_b1_the_lent_rooms_physical_size_reserved_again_is_caught():
    mut = _mutant("formhp_vram_haus.py", "                    _reserve = _pass_draw + float(_pbx.host_extra_mib())", "                    _reserve = max(_reserve, _pass_draw) + float(_pbx.host_extra_mib())", "b1b")
    with pytest.raises(CAUGHT):
        scenario_booked_in_the_pass(mut)


def test_b1_the_serve_at_the_swap_build_pays_from_the_same_reserve():
    """the queued want of the boot (a card that could not pay at the begin) is served at the swap build by the SAME relaxed reserve once the bytes are there (Z.18257 refused it for the lent room's size)"""
    b, ex, h = _boot_card(VH, avail=1500.0)
    ok, note = b.pf2b_rows_book(1, 4096.0)
    assert ok is False and note.startswith("queued") and b.pf2b_rows_wanted(1), note
    b.surplus_probe = lambda: {"avail_mib": 7721.0, "line_mib": 400.0, "reserve_mib": 0.0, "prefill_waits": False, "note": "test"}
    st, _ = b.pf2b_rows_serve_now(1, "pf2b-swap")
    assert st in ("mapped", "pending") and b._pf2b_rows.get(1) and not b.pf2b_rows_wanted(1), (st, b._pf2b_want)
    assert "NOT served" not in "\n".join(VH._LOG.lines)


# ---------------------------------------------------------------------------------------------------------------------------------------------- B2
def test_b2_the_pass_keeps_its_draw_net_of_the_pool_and_the_episode_its_extra():
    got = {}
    for tag, kw, extra in (("pool", {}, 0.0), ("nopool", {"pool": 0.0}, 0.0), ("extra", {}, 3000.0)):
        PB._HOST_EXTRA["mib"] = extra
        b, ex, h = _boot_card(VH, **kw)
        ok, note = b.pf2b_rows_book(1, 8192.0)
        got[tag] = b._pf2b_rows[1]["mib"] if ok else 0.0
        PB._HOST_EXTRA["mib"] = 0.0
    # room_left of the fake ceiling is 59 levels = 7469 MiB; the surplus is arm_floor 7321 - margin 64 - reserve
    assert got["pool"] == pytest.approx(7269.0 - 2407.0, abs=127.0) or got["pool"] >= 4600.0, got
    assert got["nopool"] < got["pool"] - 2000.0, got                  # without the pool's credit the pass draws its whole price: 2736 MiB fewer rows
    assert got["extra"] < got["pool"] - 2500.0, got                   # a running episode's extra of 3000 MiB is not the rows'


def test_mutant_b2_the_pool_not_netted_is_caught():
    mut = _mutant("formhp_vram_haus.py", "max(_pend_mib, float(s0.owners.get(PASS, 0.0) or 0.0)) - _pool_mib)", "max(_pend_mib, float(s0.owners.get(PASS, 0.0) or 0.0)) - 0.0)", "b2a")
    b, ex, h = _boot_card(mut)
    ok, note = b.pf2b_rows_book(1, 8192.0)
    b0, ex0, h0 = _boot_card(VH)
    ok0, _n0 = b0.pf2b_rows_book(1, 8192.0)
    with pytest.raises(CAUGHT):
        assert b._pf2b_rows[1]["mib"] == b0._pf2b_rows[1]["mib"], "the netted pool pays more rows than the gross draw"


def test_mutant_b2_the_pass_share_not_reserved_is_caught():
    mut = _mutant("formhp_vram_haus.py", "max(_pend_mib, float(s0.owners.get(PASS, 0.0) or 0.0)) - _pool_mib)", "max(_pend_mib, 0.0) - _pool_mib)", "b2b")
    b, ex, h = _boot_card(mut, pool=0.0)
    b.pf2b_rows_book(1, 8192.0)
    b0, ex0, h0 = _boot_card(VH, pool=0.0)
    b0.pf2b_rows_book(1, 8192.0)
    with pytest.raises(CAUGHT):
        assert b._pf2b_rows[1]["mib"] == b0._pf2b_rows[1]["mib"], "the pass's price is spoken for: rows may not take it"


def test_mutant_b2_the_extra_not_reserved_is_caught():
    mut = _mutant("formhp_vram_haus.py", "                    _reserve = _pass_draw + float(_pbx.host_extra_mib())", "                    _reserve = _pass_draw", "b2c")
    PB._HOST_EXTRA["mib"] = 3000.0
    b, ex, h = _boot_card(mut)
    b.pf2b_rows_book(1, 8192.0)
    b0, ex0, h0 = _boot_card(VH)
    b0.pf2b_rows_book(1, 8192.0)
    with pytest.raises(CAUGHT):
        assert b._pf2b_rows[1]["mib"] == b0._pf2b_rows[1]["mib"], "the running episode's extra is spoken for"


# ---------------------------------------------------------------------------------------------------------------------------------------------- B3
def test_b3_a_standing_room_books_at_once_and_an_idle_card_keeps_the_unrelaxed_guards():
    b, ex, h = _boot_card(VH, state=VH.STANDING)
    ok, note = b.pf2b_rows_book(2, 4096.0)
    assert ok is True and b._pf2b_rows[2]["mib"] > 3800.0 and not b._pf2b_want, (ok, note)
    # IDLE: no pass, no standing room -> the ordinary surplus guards; the lent room (transient 10640) is reserved as always: nothing grows, the state reason is queued
    b, ex, h = _boot_card(VH, state=VH.IDLE)
    ok, note = b.pf2b_rows_book(3, 4096.0)
    assert ok is False and note.startswith("queued") and ex.grown == [], (ok, note)


# ---------------------------------------------------------------------------------------------------------------------------------------------- B4
def test_b4_a_partial_size_books_the_levels_that_fit_and_no_bytes_is_the_named_queue():
    # reserve = PASS 5143 - pool 2736 = 2407; arm_floor = avail - 400; margin 64 -> avail 3000: 2536 - 2407 = 129 MiB = one level
    b, ex, h = _boot_card(VH, avail=3000.0)
    ok, note = b.pf2b_rows_book(4, 4096.0)
    assert ok is True and b._pf2b_rows[4]["levels"] == 1, (ok, note, b._pf2b_rows)
    # avail 2500: 93 MiB < one level -> no bytes: the named state refusal, queued (the room gives back at the next pass start), nothing grown, never an OOM
    b, ex, h = _boot_card(VH, avail=2500.0)
    ok, note = b.pf2b_rows_book(5, 4096.0)
    assert ok is False and note.startswith("queued (kein") and ex.grown == [], (ok, note)


# ---------------------------------------------------------------------------------------------------------------------------------------------- B5
def test_b5_the_switch_off_is_pf5l3f_the_boots_refusal_reproduced(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_ROWS_IN_PASS", "0")
    b, ex, h = _boot_card(VH)
    ok, note = b.pf2b_rows_book(1, 4096.0)
    assert ok is False and note.startswith("queued (pass in use"), note
    assert "QUEUED wanted=4096 MiB: pass in use" in "\n".join(VH._LOG.lines)
    b.surplus_probe = lambda: {"avail_mib": 7721.0, "line_mib": 400.0, "reserve_mib": 0.0, "prefill_waits": False, "note": "test"}
    b.pf2b_rows_serve_now(1, "pf2b-swap")
    assert not b._pf2b_rows and "reserviert 10640" in "\n".join(VH._LOG.lines), "the boot's reserve of the lent room (Z.18257)"
