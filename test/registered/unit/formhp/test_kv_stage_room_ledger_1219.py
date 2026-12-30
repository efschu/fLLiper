# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1219 (k17): the room a K/V stage grow books WITH its stage is in the books the moment it lands.

``formhp_kv_elastic.stage_takes_pending_room`` (formhp-ackroom-1028) lets a stage grow take the pending chunk's room in the same change.
The grow unmapped the room's rows, but neither the VRAM ledger nor the household was told (every other change of the chunk room goes
through ``formhp_chunk_fit._ledger_room``): the ledger's ceiling showed the chunk no free VRAM and the household put the whole need on
top of the room. Device 20.12.2026: "stage grow books the pending chunk room too: 0 -> 1749 MiB" ... "ledger-ceiling avail
3168 -> 1026 MiB (physical room 2 MiB ...)" ... "grant room 1749->4840 (+3090) ... F5-1 net sizing off: state=idle, room=1749 MiB".

Pinned (CPU only, plain pytest, never -n):
  * a stage grow that lands with a room tells the ledger exactly that room, once, after the grow;
  * a grow whose room nobody pays (the stage-alone fallback) restores the room and books nothing;
  * no room pending -> nothing is told;
  * the ledger side: the lent room hold takes the room's rows off the booked sum, MiB for MiB (the ceiling's free part contains them);
  * a failing instrument never breaks the grow;
  * (nemochonk-1225) beside a hand-back that is still open the room is the coming pass's own: only what stood before the grow is owed to the experts.
    Device 24.12.2026: "stage grow books the pending chunk room too: 0 -> 4116 MiB", then "measured free = min(now 5996, window 5996) - owed
    return 4116" and 1 536 rows for a prompt that ran 15 872 a pass from the next one on, behind a room given back and borrowed again.
"""

from __future__ import annotations

import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_kvfloor_1101 as kfl  # noqa: E402 -- the fake card + the stage machine's world
from test_formhp_vramledger_1029 import FakeMem, _booking, _store  # noqa: E402,F401 -- with the fixture (_store autouse)
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="stage-a-test-cpu")

MIB = 1 << 20


@pytest.fixture(autouse=True)
def _clean():
    yield
    ke.set_boot_tokens(None)
    ke.install(None)


def _told(monkeypatch):
    told = []
    monkeypatch.setattr(cf, "_ledger_room", lambda held: told.append(int(held)))
    return told


def test_a_stage_grow_that_lands_with_a_room_tells_the_ledger_that_room(monkeypatch, caplog):
    # fake card (test_formhp_kvfloor_1101): stage 7000 needs 600 B (3 slots), freed(k) = (6-k)*200 -- a 300 B room on top needs 900 <= freed(1) = 1000
    w, caps = kfl._room_world(monkeypatch, room_bytes=300)
    told = _told(monkeypatch)
    s = kfl._s(running=[kfl._r("a1", 1500, out=10), kfl._r("a2", 1500, base=10**6, out=10)])
    ke.scheduler_tick(s)
    assert w.ex.tokens == 4000 and told == []                         # the first stage: no room pending, nothing told
    s.waiting_queue = [kfl._r("q0", 2500, base=5 * 10**6)]
    with caplog.at_level("INFO", logger=ke.logger.name):
        ke.scheduler_tick(s)
    assert w.ex.tokens == 7000 and int(w.ex.transient) == 300         # the stage AND the room landed in one change
    assert told == [300]                                              # ... and the books know the room, once
    assert w.ex.counters["stage_room_booked"] == 1
    assert "stage grow's room 0 MiB (was 0) is booked as the chunk room's lent rows" in caplog.text


def test_a_room_nobody_pays_is_restored_and_not_booked(monkeypatch):
    w, caps = kfl._room_world(monkeypatch, room_bytes=500)            # 600 + 500 > freed(1): the stage alone (formhp-stagefallback-1101)
    told = _told(monkeypatch)
    s = kfl._s(running=[kfl._r("a1", 1500, out=10), kfl._r("a2", 1500, base=10**6, out=10)])
    ke.scheduler_tick(s)
    s.waiting_queue = [kfl._r("q0", 2500, base=5 * 10**6)]
    ke.scheduler_tick(s)
    assert w.ex.tokens == 7000 and int(w.ex.transient) == 0
    assert told == [] and "stage_room_booked" not in w.ex.counters


def test_the_helper_books_only_a_room_that_grew():
    seen = []
    ex = types.SimpleNamespace(transient=1749 * MIB, counters={})
    real = cf._ledger_room
    cf._ledger_room = lambda held: seen.append(int(held))
    try:
        assert ke.stage_room_to_ledger(ex, None) is False             # no room was pending at this grow
        assert ke.stage_room_to_ledger(ex, 1749 * MIB) is False       # the room stands as it was
        assert ke.stage_room_to_ledger(ex, 2000 * MIB) is False       # never a smaller room through this door
        assert seen == []
        assert ke.stage_room_to_ledger(ex, 0) is True                 # 0 -> 1749 MiB: the device's case
        assert seen == [1749 * MIB] and ex.counters == {"stage_room_booked": 1}
    finally:
        cf._ledger_room = real


def test_a_failing_instrument_never_breaks_the_grow(monkeypatch, caplog):
    def boom(held):
        raise RuntimeError("no ledger on this process")

    monkeypatch.setattr(cf, "_ledger_room", boom)
    ex = types.SimpleNamespace(transient=300 * MIB, counters={})
    with caplog.at_level("WARNING", logger=ke.logger.name):
        assert ke.stage_room_to_ledger(ex, 0) is False
    assert "could not be told to the ledger (RuntimeError: no ledger on this process)" in caplog.text
    assert ex.counters == {}


def test_the_lent_room_hold_takes_the_rows_off_the_booked_sum():
    """The ledger's side of the device's numbers: experts booked whole, the room's rows unmapped -- the lent hold "chunk room lent (held)"
    is what takes them off (booked = entries + unlent + uses - room), so the ceiling's free part contains the room."""
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=_booking(), key="k", boot="k17", mem=FakeMem(total_mib=32111))
    led.book("experts", 13059, "load")
    led.book("dense", 6461, "load")
    before = led.booked_mib()
    led.hold(vl.ROOM_SCOPE_PREFIX + " (held)", 1749, lent=True)       # what formhp_chunk_fit._ledger_room books
    assert led.booked_mib() == pytest.approx(before - 1749)
    led.hold(vl.ROOM_SCOPE_PREFIX + " (held)", 0, lent=True)          # the room went home
    assert led.booked_mib() == pytest.approx(before)


@pytest.mark.parametrize("before", [0, 700])
def test_the_room_taken_with_the_stage_is_not_owed_to_an_open_hand_back(monkeypatch, before):
    told = _told(monkeypatch)
    ex = types.SimpleNamespace(transient=4116 * MIB, counters={}, return_open=lambda: True, arena=types.SimpleNamespace(alias_held_bytes=lambda: 0))
    monkeypatch.setattr(ke, "installed", lambda: ex)
    assert cf._return_owed_bytes() == 4116 * MIB                      # a lent room on its way home, as before
    assert ke.stage_room_to_ledger(ex, before * MIB) is True and told == [4116 * MIB]
    assert cf._return_owed_bytes() == before * MIB                    # what stood before the grow is still owed, the pass's own room is not
    ex.transient = 3000 * MIB                                         # the return moved: the mark says nothing any more
    assert cf._return_owed_bytes() == 3000 * MIB
    ex.return_open = lambda: False
    assert cf._return_owed_bytes() == 0


def test_the_pass_behind_such_a_grow_is_as_wide_as_the_card_allows(monkeypatch):
    """The same card and book twice, a hand-back open: the grow's room told and marked, against the grow of before."""
    import test_formhp_ceiling_measured_1112 as cm

    def rows(tell):
        cm._overbooked_ledger(31480)
        cm._card(monkeypatch, 5996, 1903)
        ex = types.SimpleNamespace(transient=4116 * MIB, counters={}, return_open=lambda: True, arena=types.SimpleNamespace(alias_held_bytes=lambda: 0))
        monkeypatch.setitem(sys.modules, "flliper.srt.formhp_kv_elastic", types.SimpleNamespace(installed=lambda: ex))
        if tell:
            assert ke.stage_room_to_ledger(ex, 0) is True
        f = cf.ChunkFit(16384, 64)
        f.sample, f.cap = (1088, int(0.3 * 1088) * MIB), 16384
        cf._CEIL_FREE_HIST.clear()
        return f.decide(1, first_rem=159968)

    narrow, wide = rows(False), rows(True)
    assert narrow < 6000 < wide, (narrow, wide)
