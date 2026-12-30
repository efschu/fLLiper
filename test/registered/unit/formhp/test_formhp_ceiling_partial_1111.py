# SPDX-License-Identifier: Apache-2.0
"""formhp-ceiling-partial-1111 (review of the ceiling path in
mapup_finish): a ceiling map-up refused by the driver-room floor on the map thread is NOT all-or-nothing -- it maps as many whole places as fit
above the SAME line the map thread judges (NVML free - hard line - margin), the ceiling stays at that level, the rest is named and follows at the
next surplus event. The room path had _refused_mapup_partial; the ceiling path rolled everything back. CPU only.

Pinned: free = need - 1 place maps need - 1 places (the ceiling stays at the partial level, no phantom room owed); a refusal that fits nothing
rolls the ceiling back whole; a failed check is no floor verdict (rolls back whole). Mutant: no partial (all-or-nothing) rolls back whole although
places fit.
"""

from __future__ import annotations

import concurrent.futures
import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt.pdflip import d_seat_vram as V  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20


def _scene(free_mib, line_mib=400):
    """The kv-elastic world with a linear arena (100 MiB per level) and a spans stand-in reporting driver-free / the line."""
    import test_formhp_kv_elastic_1026 as kt

    w = kt._world()
    ex = w.ex
    ex.k = 2
    ex.arena.slots_boot = 2                          # the ceiling's clamp floor (set_k_cap clamps to [slots_boot, k_max])
    ex.arena.k_max = 12
    ex.arena.k_cap = 2
    st = {"free": free_mib}
    ex.arena.mapped = lambda k: int(k) * 100 * MIB
    ex.arena.spans = types.SimpleNamespace(_driver_free=lambda: st["free"] * MIB, _room_line_bytes=lambda: (line_mib * MIB, line_mib, 0.0),
                                           _release_kept_pass_pool=lambda grow: 0, room_check_failed=0)
    return ex, st


def _ceiling_refused(ex, k_to, ceiling_from=2, raised_cap=None):
    ex.arena.k_cap = k_to if raised_cap is None else raised_cap   # cap_angehoben: the ceiling grow_ceiling raised (>= k_to)
    ch = ke.Change("shrink", ex.tokens, ex.tokens, ex.k, ex.k)
    ch.arena_mib = float((k_to - ex.k) * 100)
    fut = concurrent.futures.Future()
    fut.set_result((V.ROOM_REFUSED_RC, 1.0, 1.0))
    ex._mapup = {"k_to": k_to, "tokens_to": ex.tokens, "fut": fut, "t_submit": 0.0, "ch": ch, "a0": ex.arena.mapped(ex.k), "pipe": None,
                 "ceiling_from": ceiling_from}
    calls = []

    def _resubmit(tokens_to, k_to_, ch_, t0, a0, sp, st_):
        calls.append(int(k_to_))
        # the real _shrink_mapup_async creates a FRESH _mapup without ceiling_from (Fehler B: the fix must put it back)
        ex._mapup = {"k_to": int(k_to_), "tokens_to": tokens_to, "fut": concurrent.futures.Future(), "t_submit": 0.0, "ch": ch_,
                     "a0": a0, "pipe": None}
        return ch_

    ex._shrink_mapup_async = _resubmit
    return calls


def test_free_of_need_minus_one_place_maps_need_minus_one_places(caplog):
    ex, _st = _scene(free_mib=700)                     # 700 - line 400 - margin 64 = 236 MiB: 2 places (200) fit, the 3rd (300) does not
    calls = _ceiling_refused(ex, k_to=5)               # need 3 places above k=2 (levels 3, 4, 5)
    ke.MAPUP_STATS["ceiling_partial"] = 0
    t0 = ex.transient
    with caplog.at_level(logging.WARNING):
        assert ex.mapup_finish() is None
    assert calls == [4]                                # need 3, free pays 2 -> partial to k=4 (need - 1 places)
    assert ex.arena.k_cap == 4                         # the ceiling STAYS at the partial level, not rolled back to 2
    assert ex.transient == t0 and not ex.room_owed     # no phantom room owed for the ceiling's own expansion
    assert ke.MAPUP_STATS["ceiling_partial"] == 1
    assert any("PARTIAL to 4 rows" in r.getMessage() and "ceiling stays at 4" in r.getMessage() for r in caplog.records)


def test_a_ceiling_refusal_that_fits_nothing_rolls_back_whole():
    ex, _st = _scene(free_mib=450)                     # 450 - 400 - 64 < 0: nothing fits
    calls = _ceiling_refused(ex, k_to=5)
    assert ex.mapup_finish() is None
    assert calls == [] and ex.arena.k_cap == 2         # rolled back whole (no partial fits)
    assert ex.surplus["refused_on_map"] == 1


def test_a_failed_check_is_no_floor_verdict_and_rolls_back_whole():
    ex, _st = _scene(free_mib=5000)
    ex.arena.spans.room_check_failed = 1               # the check could not run: not a floor verdict
    calls = _ceiling_refused(ex, k_to=5)
    assert ex.mapup_finish() is None
    assert calls == [] and ex.arena.k_cap == 2


def test_mutant_ceiling_all_or_nothing_rolls_back_whole(monkeypatch):
    """Mutant: no partial (the old all-or-nothing) -- the ceiling rolls back whole although 2 places fit (the pin above goes red)."""
    ex, _st = _scene(free_mib=700)
    monkeypatch.setattr(ex, "_refused_mapup_partial", lambda m: None, raising=False)
    calls = _ceiling_refused(ex, k_to=5)
    assert ex.mapup_finish() is None
    assert calls == [] and ex.arena.k_cap == 2         # the forbidden state: 0 mapped although 2 places fit


def test_m2_partial_ceiling_never_falls_below_old_cap(monkeypatch):
    # M2 (re-review): new_cap = old_cap + (_pk - k), NOT set_k_cap(_pk). With old_cap=6 and a partial to _pk=4 (k=2),
    # the ceiling must stay >= old_cap (8), not fall to the level value 4 (which would demote experts below the booked ceiling).
    ex, _st = _scene(free_mib=700)
    ex.tokens = 196608                                 # a grown KV stage: kv_slots > 0
    calls = _ceiling_refused(ex, k_to=8, ceiling_from=6, raised_cap=8)   # old_cap=6, target 8, free pays _pk=4
    assert ex.mapup_finish() is None
    assert calls == [4]
    assert ex.arena.k_cap == 8                         # old_cap 6 + (_pk 4 - k 2) = 8
    assert ex.arena.k_cap >= 6                         # never below old_cap (the bug set_k_cap(_pk)=4 demoted experts)
    assert ex.transient == 0 and not ex.room_owed


def test_m3_second_refusal_of_the_partial_books_no_phantom_room(monkeypatch):
    # M3 (re-review): the re-submitted partial map-up keeps ceiling_from; a SECOND refusal rolls the ceiling back (ceiling
    # path), it does NOT run into the give-back path and book a phantom transient with room_owed (which locks the surplus forever).
    ex, st = _scene(free_mib=700)
    ex.tokens = 196608                                 # kv_slots > 0
    calls = _ceiling_refused(ex, k_to=5, ceiling_from=2)
    assert ex.mapup_finish() is None                   # first refusal: partial to 4, re-submits the map-up
    assert calls == [4]
    assert ex._mapup is not None and ex._mapup.get("ceiling_from") == 2   # M3: the ceiling mark survives the re-submission
    st["free"] = 450                                   # now nothing fits (450 - 400 - 64 < 0)
    ex._mapup["fut"].set_result((V.ROOM_REFUSED_RC, 1.0, 1.0))
    t0 = ex.transient
    assert ex.mapup_finish() is None                   # second refusal: ceiling path (ceiling_from present), fits nothing -> roll back
    assert ex.transient == t0 and not ex.room_owed     # NO phantom room (the bug booked transient > 0, room_owed True)
    assert ex.arena.k_cap == 2                         # rolled back to ceiling_from


def test_n1_the_ceiling_rises_only_by_the_places_above_the_stage_need():
    # N1 (review): k=2, but the stage needs level 4 even under the OLD ceiling (k_need_from=4): the rows 3..4 are the plain give-back's. A partial to
    # _pk=6 raised the ceiling for 2 places (5, 6) only: new_cap = 6 + max(0, 6 - max(2, 4)) = 8, not 6 + (6 - 2) = 10 (above the raise asked for)
    ex, _st = _scene(free_mib=900)
    ex.tokens = 196608
    calls = _ceiling_refused(ex, k_to=8, ceiling_from=6, raised_cap=10)
    ex._mapup["k_need_from"] = 4
    assert ex.mapup_finish() is None
    assert calls == [6]
    assert ex.arena.k_cap == 8                          # not 10
    assert ex._mapup is not None


def test_n1_without_the_mark_the_partial_counts_from_k_as_before():
    ex, _st = _scene(free_mib=700)
    ex.tokens = 196608
    calls = _ceiling_refused(ex, k_to=8, ceiling_from=6, raised_cap=8)   # no k_need_from in the dict (older submissions)
    assert ex.mapup_finish() is None
    assert calls == [4] and ex.arena.k_cap == 8         # 6 + (4 - 2), unchanged (the M2 pin)


def test_n1_the_mark_survives_the_resubmission():
    ex, _st = _scene(free_mib=900)
    ex.tokens = 196608
    _ceiling_refused(ex, k_to=8, ceiling_from=6, raised_cap=10)
    ex._mapup["k_need_from"] = 4
    assert ex.mapup_finish() is None
    assert ex._mapup.get("k_need_from") == 4 and ex._mapup.get("ceiling_from") == 6


def test_n1_grow_ceiling_records_the_level_the_stage_needs_under_the_old_ceiling(monkeypatch):
    # a k_for that DEPENDS on the ceiling: the stage needs min(cap, 5) levels. Under the old cap 3 it needs 3, under the raised cap 6 it needs 5.
    ex, _st = _scene(free_mib=5000)
    ex.k = 2
    ex.arena.k_cap = 3
    ex.arena.level_bytes = lambda: 100 * MIB
    ex.arena.set_k_cap = lambda c: setattr(ex.arena, "k_cap", int(c))
    monkeypatch.setattr(ex, "k_for", lambda tokens, gdn=None: min(int(ex.arena.k_cap), 5))
    seen = {}

    def _shrink(tokens):
        seen["mu"] = ex._mapup = {"k_to": 5, "tokens_to": tokens, "fut": None, "t_submit": 0.0, "ch": None, "a0": 0, "pipe": None}

    monkeypatch.setattr(ex, "shrink", _shrink)
    grown, _note = ex.grow_ceiling(300.0)               # three places: cap 3 -> 6
    assert seen["mu"].get("ceiling_from") == 3
    assert seen["mu"].get("k_need_from") == 3           # under the OLD cap the stage needs level 3 (> k=2)
