# SPDX-License-Identifier: Apache-2.0
"""formhp-qmvram-refill-1111 (CPU only): after a prefill pass the room goes back WHOLE and, at the return's COMPLETION, the freed
bytes are refilled with expert places up to the NVML free minus the hard line (nothing held, the next pass re-lends).

Review BLOCK on da4c738bab fixed here: the lift hangs on STATE, not the event name. The NVML free still contains the lent room
(transient, torch has not allocated it) and the decided pass's price (_pend); the refill reserves max(_pend_price_floor, transient)
and never grows into either (the OOM race). The refill fires at room_landed / handback-closed (return complete, transient==0), NOT
at pass_end before the return. The retry is size-only ("under one level" is empty; a busy/ack refusal stops at once). The
place-granular grow_ceiling counterpart is formhp_kv_elastic.py (KV-Stufen, desk/formhp-kvstage-lean-1111); a place-granular fake
stands in for it here (level_mib == one place).
"""
from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as CF  # noqa: E402
from flliper.srt import formhp_vram_haus as VH  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20
PLACE = 24.0          # one expert place (slot), MiB == the place-granular grow_ceiling's level


class FakePlaceCeiling:
    """The KV elastic's ceiling interface, PLACE-granular (the KV-Stufen counterpart): grow_ceiling fills floor(mib/place) whole
    places. ``refuse_first`` rejects the first N calls with ``refuse_note`` (to prove the size-only retry)."""

    def __init__(self, transient=0, k_cap=100, k_max=300, busy=None, kv_top_unmapped_mib=0.0, refuse_first=0,
                 refuse_note="ElasticRefused: the map-up crosses the floor line"):
        self.arena = types.SimpleNamespace(k_cap=k_cap, k_max=k_max, slots_boot=k_cap)
        self.transient = transient
        self._busy, self._held, self._refuse_first, self._refuse_note = busy, kv_top_unmapped_mib, refuse_first, refuse_note
        self.grown = []

    def ceiling_room_mib(self):
        return (self.arena.k_max - self.arena.k_cap) * PLACE

    def level_mib(self):
        return PLACE

    def mapup_busy(self):
        return self._busy

    def kv_top_unmapped_bytes(self):
        return int(self._held * MIB)

    def grow_ceiling(self, mib):
        self.grown.append(float(mib))
        if self._refuse_first > 0:
            self._refuse_first -= 1
            return 0.0, self._refuse_note
        n = min(int(mib // PLACE), self.arena.k_max - self.arena.k_cap)
        if n <= 0:
            return 0.0, "under one place"
        self.arena.k_cap += n
        return n * PLACE, f"ceiling +{n} places"

    def shrink_ceiling(self, mib):
        n = min(int(-(-mib // PLACE)), self.arena.k_cap - self.arena.slots_boot)
        self.arena.k_cap -= n
        return n * PLACE, f"ceiling -{n} places"


def probe(avail, waits=False):
    return lambda: {"avail_mib": float(avail), "line_mib": 0.0, "reserve_mib": 0.0, "prefill_waits": bool(waits), "note": "test"}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SURPLUS_EXPERTS", raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_REFILL_HARD_LINE", "0")   # formhp-hotfix-1111: these pins keep the old two-arm rule; the hard line has its own tests below
    VH.reset_for_tests()
    VH.BOSS.surplus_probe = None
    VH.BOSS.surplus_exec = None
    del CF._ACTIVE_FIT[:]
    yield
    del CF._ACTIVE_FIT[:]
    VH.reset_for_tests()


def _acct(free=3000.0, room=0.0, state=None):
    h = VH.arm(0, 32607.0, plan_line_mib=0.0, hard_floor_mib=400.0)   # plan line clamps to the 400 floor: surplus == avail - 400
    h.measure(free_mib=free, owners={VH.ROOM: room, VH.EXPERTS: 8000.0}, src={"frei": "test"})
    if state is not None:
        h.state = state
    return h


def test_refill_fires_at_return_completion_not_before():
    """pass_end decides the return (room IDLE) but the room is still lent (transient>0): NO refill yet. At room_landed
    (return complete, transient==0) the places refill -- even with a waiting prefill (re-lending is fine)."""
    h = _acct(room=1000.0, state=VH.IN_USE)
    ex = FakePlaceCeiling(transient=500 * MIB)            # the give-back has not landed
    VH.BOSS.surplus_exec = ex
    VH.BOSS.surplus_probe = probe(avail=2000.0, waits=True)
    r = VH.BOSS.pass_end(h, False, event=1, why="decode")
    assert not r.stand and h.state == VH.IDLE             # the room is back, nothing held
    assert not ex.grown                                   # ... but no refill before the return landed
    ex.transient = 0                                      # the return completes
    h.room_landed(0.0)                                    # -> surplus_event("room_landed")
    assert ex.grown and sum(ex.grown) > 0.0               # the freed bytes became expert places
    assert VH.BOSS._surplus["grown_mib"] > 0.0


def test_the_refill_fills_need_minus_one_place_not_zero(monkeypatch):
    """Pflichttest (review B1): frei = Bedarf - 1 Platz -> die Befüllung nimmt Bedarf-1 Plätze, NICHT 0 (das alte
    Alles-oder-nichts 'unter einer Ebene'). Platz-granular (level == ein Platz); die Async-Marge ist hier 0, damit der
    gemessene Platz voll zählt (die Marge prüft ein eigener Test)."""
    import flliper.srt.formhp_kv_elastic as ke
    monkeypatch.setattr(ke, "MAPUP_PARTIAL_MARGIN_MIB", 0)
    h = _acct()
    ex = FakePlaceCeiling()
    VH.BOSS.surplus_exec = ex
    VH.BOSS.surplus_probe = probe(avail=400.0 + 4 * PLACE)   # 96 MiB over the line = 4 places (Bedarf 5, frei 4)
    out = VH.BOSS.surplus_event("room_landed")
    assert out is not None and out["grown"] == pytest.approx(4 * PLACE)   # 4 places, NOT 0
    assert ex.arena.k_cap == 100 + 4


def test_b1_the_async_margin_is_taken_on_the_first_attempt(monkeypatch):
    """B1: die 64-MiB-Async-Marge (MAPUP_PARTIAL_MARGIN_MIB) wird schon beim ersten Versuch abgezogen (der Map-Thread
    prüft die harte Linie erst später async)."""
    import flliper.srt.formhp_kv_elastic as ke
    monkeypatch.setattr(ke, "MAPUP_PARTIAL_MARGIN_MIB", 64)
    h = _acct()
    ex = FakePlaceCeiling()
    VH.BOSS.surplus_exec = ex
    # formhp-verein-1111 (review point 5): the margin belongs to the FLOOR arm only. The floor arm binds here (1000 free, floor line 840 -> 160 over it); the plan arm
    # (1000 - 400 = 600) is far above. 160 - 64 margin = 96 = 4 places, with the REAL margin 64.
    VH.BOSS.surplus_probe = lambda: {"avail_mib": 1000.0, "line_mib": 840.0, "reserve_mib": 0.0, "prefill_waits": False, "note": "test"}
    out = VH.BOSS.surplus_event("room_landed")
    assert out is not None and out["grown"] == pytest.approx(4 * PLACE)
    # the plan arm binds (avail 400+64+96 over the 400 plan line, no floor line): NO margin is taken from it -> 160 MiB = 6 places + 16
    ex2 = FakePlaceCeiling()
    VH.BOSS.surplus_exec = ex2
    VH.BOSS.surplus_probe = probe(avail=400.0 + 64.0 + 4 * PLACE)
    out2 = VH.BOSS.surplus_event("room_landed")
    assert out2 is not None and out2["grown"] == pytest.approx(6 * PLACE)


def test_b1_a_refused_mapup_sets_surplus_due_for_the_kv_tick():
    """B1 (Live-Beleg int11b: 12 Ablehnungen/60 s, 0 Wachstum): eine abgelehnte Decken-Map-up setzt _surplus_due, damit
    der KV-Tick per NVML neu misst und mit der gemessenen Größe neu versucht -- nie still aufgeben."""
    h = _acct()
    ex = FakePlaceCeiling(refuse_first=99, refuse_note="ElasticRefused: the map-up crosses the floor line")
    VH.BOSS.surplus_exec = ex
    VH.BOSS.surplus_probe = probe(avail=400.0 + 8 * PLACE)
    out = VH.BOSS.surplus_event("room_landed")
    assert out is not None and out["grown"] == 0.0
    assert getattr(ex, "_surplus_due", None) is not None     # re-trigger armed for the KV tick


def test_b1_a_transient_state_refusal_retriggers_at_its_end():
    """B1: 'Raum verliehen/stehend' / 'pass in use' / 'Sitz-Warter' sind vorübergehende Zustände -- die Ablehnung setzt
    _surplus_due, damit die Befüllung beim Ende des Zustands per Ereignis neu anläuft (statt still aufzugeben)."""
    h = _acct(room=1000.0, state=VH.STANDING)
    ex = FakePlaceCeiling()
    VH.BOSS.surplus_exec = ex
    VH.BOSS.surplus_probe = probe(avail=400.0 + 8 * PLACE)
    out = VH.BOSS.surplus_event("room_landed")
    assert out is not None and out["grown"] == 0.0           # standing refuses now ...
    assert getattr(ex, "_surplus_due", None) is not None     # ... but arms the re-trigger at the state's end


def test_a_decided_pass_at_pass_end_grows_nothing_into_its_price():
    """Condition 1: a decided-not-yet-run pass (_pend price 500 MiB) at pass_end -- the refill reserves the price and
    grows only the excess beyond it, never into the price (the OOM race of da4c738bab)."""
    class _FakeFit:
        def _pend_price_floor(self):
            return int(500 * MIB)
    CF._ACTIVE_FIT.append(_FakeFit())
    h = _acct()
    ex = FakePlaceCeiling()
    VH.BOSS.surplus_exec = ex
    VH.BOSS.surplus_probe = probe(avail=400.0 + 1000.0)      # 1000 MiB over the line, 500 reserved for the pass
    out = VH.BOSS.surplus_event("pass_end")
    assert out is not None and out["surplus"] == pytest.approx(500.0)   # 1000 - max(pend 500, transient 0)
    assert out["grown"] <= 500.0 + 1e-6                       # nothing grew into the decided pass's price
    assert ex.arena.k_cap <= 100 + int(500 // PLACE)


def test_the_lent_room_is_reserved_not_grown_into():
    """transient>0 (room still lent, torch has not allocated it): the refill reserves the room bytes; with the free == the
    room nothing grows (the return needs those bytes)."""
    h = _acct()
    ex = FakePlaceCeiling(transient=1600 * MIB)             # the room owns the whole free over the line
    VH.BOSS.surplus_exec = ex
    VH.BOSS.surplus_probe = probe(avail=400.0 + 1600.0)      # 1600 over the line, all lent as room
    out = VH.BOSS.surplus_event("room_landed")
    assert out is not None and out["grown"] == 0.0 and not ex.grown


def test_one_retry_layer_the_caller_does_not_halve():
    """formhp-verein-1111 (re-review): ONE retry layer -- the partial/size retry lives in grow_ceiling (KV-Stufen
    84f7c46679), not in the caller. The caller makes a SINGLE grow_ceiling call; a refusal stops there (no caller halving,
    no 2 s ahead_stop per caller try). The old _size_refusal loop was dead code and is removed."""
    h = _acct()
    ex = FakePlaceCeiling(refuse_first=99, refuse_note="ElasticRefused: the map-up crosses the floor line")
    VH.BOSS.surplus_exec = ex
    VH.BOSS.surplus_probe = probe(avail=400.0 + 8 * PLACE)
    out = VH.BOSS.surplus_event("room_landed")
    assert out is not None and out["grown"] == 0.0 and len(ex.grown) == 1   # one call, no caller retry


def test_a_running_mapup_pending_uses_a0_not_ceiling_from():
    """formhp-verein-1111 (review A + A', lendmapup-1108): the pending term is mapped(k_to) - a0 (a0 = mapped(self.k) at
    submission), NOT mapped(ceiling_from). ceiling_from is the OLD CEILING; k < k_cap (seat_hold/GDN/KV above peak) means
    held levels between k and ceiling_from would be missed. Case: 6 held levels (k=1000, ceiling_from=1200), a 9-level
    map-up to 1500 -> pending must be 500 (1500-1000), not 300 (1500-1200). A return map-up (no ceiling_from) also takes
    driver-free and is covered by a0."""
    from flliper.srt import formhp_chunk_fit as cf
    import sys as _sys
    assert cf.ceiling_mapup_pending_bytes() == 0                  # no executor -> 0
    fake_ke = types.ModuleType("flliper.srt.formhp_kv_elastic")
    arena = types.SimpleNamespace(mapped=lambda k: int(k) * MIB)  # 1 MiB per row
    # a0 = mapped(k=1000) = 1000 MiB; ceiling_from = 1200 (old cap, 200 MiB of held levels above k)
    ex = types.SimpleNamespace(_mapup={"k_to": 1500, "a0": 1000 * MIB, "ceiling_from": 1200}, arena=arena)
    fake_ke.installed = lambda: ex
    old = _sys.modules.get("flliper.srt.formhp_kv_elastic")
    _sys.modules["flliper.srt.formhp_kv_elastic"] = fake_ke
    try:
        assert cf.ceiling_mapup_pending_bytes() == 500 * MIB      # A': mapped(1500)-a0(1000)=500, NOT 300
        assert cf.ceiling_mapup_pending_bytes() > arena.mapped(1500) - arena.mapped(1200)   # the held levels are counted
        ex._mapup = {"k_to": 1500, "a0": 1000 * MIB}              # a RETURN map-up (no ceiling_from): still takes free
        assert cf.ceiling_mapup_pending_bytes() == 500 * MIB
        ex._mapup = None                                          # no map-up running
        assert cf.ceiling_mapup_pending_bytes() == 0
    finally:
        if old is not None:
            _sys.modules["flliper.srt.formhp_kv_elastic"] = old
        else:
            del _sys.modules["flliper.srt.formhp_kv_elastic"]


def test_both_books_sites_subtract_the_pending_mapup():
    """Source pin (review A'): decide AND measure_event_avail subtract ceiling_mapup_pending_bytes() from avail (one rule,
    both readers), so neither reads the driver free too high while a map-up runs."""
    import inspect
    from flliper.srt import formhp_chunk_fit as cf
    for fn in (cf.ChunkFit.decide, cf.measure_event_avail):       # both books sites: read before the card (pd-v100 1223), taken off with the books
        src = inspect.getsource(fn)
        assert src.count("coming = ceiling_mapup_pending_bytes() + seat_map_pending_bytes()") == 1 and " + coming" in src
    assert "int(mu[\"a0\"])" in inspect.getsource(cf.ceiling_mapup_pending_bytes)   # a0, not ceiling_from


def test_under_one_place_is_empty_no_retry():
    h = _acct()
    ex = FakePlaceCeiling()
    VH.BOSS.surplus_exec = ex
    VH.BOSS.surplus_probe = probe(avail=400.0 + 0.5 * PLACE)   # under one place over the line
    out = VH.BOSS.surplus_event("room_landed")
    assert out is not None and out["grown"] == 0.0 and not ex.grown   # empty, grow_ceiling never asked


def test_no_surplus_no_growth():
    h = _acct()
    ex = FakePlaceCeiling()
    VH.BOSS.surplus_exec = ex
    VH.BOSS.surplus_probe = probe(avail=400.0)               # nothing over the line
    out = VH.BOSS.surplus_event("room_landed")
    assert out is not None and out["grown"] == 0.0 and not ex.grown


def _hard_line_world(monkeypatch, on):
    """formhp-hotfix-1111: the hf3 case -- driver-free 1207, books 403 -> avail 803, plan line 1024, hard floor 400 (near-OOM, no reserve)."""
    monkeypatch.setenv("FLLIPER_FORMHP_REFILL_HARD_LINE", "1" if on else "0")
    import flliper.srt.formhp_kv_elastic as ke
    monkeypatch.setattr(ke, "MAPUP_PARTIAL_MARGIN_MIB", 0)
    h = VH.arm(0, 32607.0, plan_line_mib=1024.0, hard_floor_mib=400.0)
    h.measure(free_mib=3000.0, owners={VH.ROOM: 0.0, VH.EXPERTS: 8000.0}, src={"frei": "test"})
    ex = FakePlaceCeiling()
    VH.BOSS.surplus_exec = ex
    VH.BOSS.surplus_probe = lambda: {"avail_mib": 803.0, "line_mib": 400.0, "reserve_mib": 0.0, "prefill_waits": False, "note": "hf3"}
    return ex


def test_hard_line_refill_grows_above_the_hard_floor_not_the_plan_line(monkeypatch):
    """The 1-GB plan line is no runtime gate. 803 MiB measured, floor 400 -> 403 MiB above the hard line, less the 64 MiB async map margin (the fake's module has no MAPUP_PARTIAL_MARGIN_MIB, default 64) = 339 -> 14 places grow."""
    ex = _hard_line_world(monkeypatch, on=True)
    out = VH.BOSS.surplus_event("room_landed")
    assert out is not None and out.get("grown", 0.0) == pytest.approx(14 * PLACE)
    assert ex.arena.k_cap == 100 + 14


def test_hard_line_switch_off_keeps_the_old_plan_line_refusal(monkeypatch):
    """Switch off (bisect only): the plan arm 803 - 1024 < 0 refuses as before -- proves the hard-line test above tests the switch."""
    ex = _hard_line_world(monkeypatch, on=False)
    out = VH.BOSS.surplus_event("room_landed")
    assert not ex.grown or (out or {}).get("grown", 0.0) == 0.0
