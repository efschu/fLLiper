# SPDX-License-Identifier: Apache-2.0
"""formhp-handback-1110 (CPU only): a map-up that does not fit whole at the hard line is never refused whole.

Befund (A3' 7xc5g boot 182146): 'CHUNK-ROOM give 3058 (was 11086) ... partial: card free 8251 MiB pays 8028 of 11086' -> the 7980 MiB map-up was refused by the
driver-room floor on the map thread ('fill stopped by a a refused map-up: 0 of 3104 expert(s) issued'), the WHOLE arena_mib went back into the held room (3058 + 7980 = 11038
'chunk room lent (held)'), lent_back 53 of 4085, the decode ran on 10 slots while the card had 7 GB free. The refusal itself was not in the log (one DRVROOM line per boot).
Pinned: the retry maps as many rows as fit above the SAME line the map thread judges (+ a margin), the rest stays owed (transient), the kept pass pool is dropped first, a partial that
fits nothing leaves the rows owed whole (as before), every refusal at least 2 s after the last is named.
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


def _scene(free_mib, line_mib=400, pool_mib=0):
    """The kv-elastic world with a linear arena (100 MiB per level) and a spans stand-in that reports driver-free / the line and drops a 'kept pool' of ``pool_mib`` on request."""
    import test_formhp_kv_elastic_1026 as kt

    w = kt._world()
    ex = w.ex
    ex.k = 2
    st = {"free": free_mib, "released": [], "pool": pool_mib}
    ex.arena.mapped = lambda k: int(k) * 100 * MIB

    def release(grow):
        st["released"].append(int(grow) >> 20)
        st["free"] += st["pool"]
        st["pool"] = 0
        return 0

    ex.arena.spans = types.SimpleNamespace(_driver_free=lambda: st["free"] * MIB, _room_line_bytes=lambda: (line_mib * MIB, line_mib, 0.0), _release_kept_pass_pool=release,
                                           room_check_failed=0)
    return ex, st


def _refused(ex, k_to=12, planned_mib=1000.0):
    ch = ke.Change("shrink", ex.tokens, ex.tokens, ex.k, ex.k)
    ch.arena_mib = planned_mib
    fut = concurrent.futures.Future()
    fut.set_result((V.ROOM_REFUSED_RC, 1.0, 1.0))
    ex._mapup = {"k_to": k_to, "tokens_to": ex.tokens, "fut": fut, "t_submit": 0.0, "ch": ch, "a0": ex.arena.mapped(ex.k), "pipe": None}
    calls = []
    ex._shrink_mapup_async = lambda tokens_to, k_to_, ch_, t0, a0, sp, st: calls.append((int(k_to_), int(a0))) or ch_
    return calls


def test_a_refused_map_up_is_retried_as_far_as_the_line_allows_and_the_rest_stays_owed(caplog):
    ex, _st = _scene(free_mib=700)                      # 700 free - line 400 - margin 64 = 236 MiB: levels 3 and 4 (100 MiB each) fit, 5 does not
    calls = _refused(ex)
    t0 = ex.transient
    ke.MAPUP_STATS["partial"] = 0
    with caplog.at_level(logging.WARNING):
        assert ex.mapup_finish() is None
    assert calls == [(4, 200 * MIB)]                    # the widest level inside the allowed bytes
    assert ex.transient == t0 + 800 * MIB and ex.room_owed is True      # 1000 planned - 200 mapped = 800 MiB stay owed (NOT the whole 1000)
    assert ke.MAPUP_STATS["partial"] == 1
    assert any("PARTIAL map-up to 4 rows" in r.getMessage() and "800 MiB stay owed" in r.getMessage() for r in caplog.records)
    assert not any(r.levelno >= logging.ERROR for r in caplog.records)


def test_the_kept_pass_pool_is_dropped_before_the_partial_is_sized():
    ex, st = _scene(free_mib=450, pool_mib=4000)        # 450 - 400 - 64 < 0: nothing fits until the pool's 4000 MiB come back
    calls = _refused(ex)
    assert ex.mapup_finish() is None
    assert st["released"] == [1000] and st["free"] == 4450
    assert calls == [(11, 200 * MIB)]                   # all but the last level fit now (4450 - 464 = 3986 MiB); the rest stays owed


def test_a_partial_that_fits_nothing_leaves_the_rows_owed_whole_as_before():
    ex, _st = _scene(free_mib=450)                      # 450 - 400 - 64 < 0, no pool
    calls = _refused(ex)
    t0 = ex.transient
    assert ex.mapup_finish() is None
    assert calls == [] and ex.transient == t0 + 1000 * MIB and ex.room_owed is True


def test_a_one_level_map_up_has_no_partial():
    ex, _st = _scene(free_mib=5000)
    calls = _refused(ex, k_to=3, planned_mib=100.0)
    t0 = ex.transient
    assert ex.mapup_finish() is None
    assert calls == [] and ex.transient == t0 + 100 * MIB


def test_a_failed_check_is_no_floor_verdict_and_stays_owed_whole():
    ex, _st = _scene(free_mib=5000)
    ex.arena.spans.room_check_failed = 1                # the check could not run: not a floor verdict (capgate-1110)
    calls = _refused(ex)
    t0 = ex.transient
    assert ex.mapup_finish() is None
    assert calls == [] and ex.transient == t0 + 1000 * MIB


def test_every_refusal_two_seconds_after_the_last_line_is_named(monkeypatch, caplog):
    sp = types.SimpleNamespace(room_refusals=0)
    now = {"t": 100.0}
    monkeypatch.setattr(V.time, "monotonic", lambda: now["t"])
    with caplog.at_level(logging.WARNING):
        for dt in (0.0, 0.5, 2.5, 0.1):
            now["t"] += dt
            V.TmsSpans._refuse_note(sp, "a 7980 MiB mapping beside 8251 MiB driver-free would leave 271 MiB")
    said = [r for r in caplog.records if "FORMHP-DRVROOM REFUSED" in r.getMessage()]
    assert len(said) == 2                               # n=1, then the one 3.0 s later (n=3); the 0.5 s and 0.1 s ones are quiet
    assert "(refusals=3)" in said[1].getMessage()


def test_a_follow_up_give_back_after_a_partial_commit_maps_the_next_levels_and_books_only_its_own_rest(caplog):
    """Review (minor): the partial commit and the NEXT give-back. After the first partial (k 2 -> 4) the card has more free; the follow-up give-back (k 4 -> 12, 800 MiB planned)
    is refused whole again and retried partially from the NEW k: levels 5..9 fit (500 MiB), 300 MiB stay owed -- only this event's rest is booked, nothing of the first partial twice."""
    ex, st = _scene(free_mib=700)
    calls = _refused(ex)
    assert ex.mapup_finish() is None and calls == [(4, 200 * MIB)]                    # first partial, as above
    ex.k = 4                                                                          # its commit
    st["free"] = 1000                                                                 # the card has more now
    calls2 = _refused(ex, k_to=12, planned_mib=800.0)
    t0 = ex.transient
    with caplog.at_level(logging.WARNING):
        assert ex.mapup_finish() is None
    assert calls2 == [(9, 400 * MIB)]                                                 # 1000 - 400 line - 64 margin = 536 MiB: levels 5..9 (100 MiB each) fit
    assert ex.transient == t0 + 300 * MIB and ex.room_owed is True
    assert any("PARTIAL map-up to 9 rows" in r.getMessage() and "300 MiB stay owed" in r.getMessage() for r in caplog.records)


def test_the_partial_reports_exact_mib_not_a_floor_shift():
    ex, st = _scene(free_mib=700)
    ex.arena.mapped = lambda k: int(k) * 100 * MIB + (512 * 1024 if int(k) > 2 else 0)   # half a MiB of granule on top of the linear cost
    part = ex._refused_mapup_partial({"k_to": 12})
    assert part is not None and isinstance(part[3], float) and part[3] % 1.0 == 0.5


# ---------------------------------------------------------------------------------------------------------------------------------------------
# formhp-mapup-treppe-1120 (P2B90: one hand-back's map-up walked 86 -> 85 -> ... -> 78 rows in eight refused tries, the piped fill stopped
# eight times; 391 partial map-ups for 65 hand-backs in five minutes)
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _mid_way(ex, *, rest_mib, free_mib, done=64, calls=192, batch_mib=1000, age_s=0.0, line_mib=400):
    import time as _t

    ex.arena.spans._last_refusal = {"grow": rest_mib * MIB, "free": free_mib * MIB, "line": line_mib * MIB, "t": _t.monotonic() - age_s,
                                    "done": done, "calls": calls, "batch_grow": batch_mib * MIB}


def test_a_map_up_refused_mid_way_is_retried_at_the_level_its_own_shortfall_allows(caplog):
    ex, _st = _scene(free_mib=4000)                     # after the roll-back the card reads 4000 free: by that reading every level but the last fits (11)
    _mid_way(ex, rest_mib=666, free_mib=700)            # but the map thread found, 64 of 192 calls in: 666 MiB still to come beside 700 free = 366 MiB short
    calls = _refused(ex)
    t0 = ex.transient
    with caplog.at_level(logging.WARNING):
        assert ex.mapup_finish() is None
    assert calls == [(7, 200 * MIB)]                    # 1000 - 366 short - 64 margin = 570 MiB: level 7 (500 MiB), ONE sized try -- not 11, 10, 9, 8, 7
    assert ex.transient == t0 + 500 * MIB               # 1000 planned - 500 mapped stay owed
    assert ex.counters.get("mapup_partial_sized") == 1
    assert any("PARTIAL map-up to 7 rows" in r.getMessage() and "366 MiB short" in r.getMessage() and "call 64/192" in r.getMessage() for r in caplog.records)


def test_a_refusal_of_another_mapping_or_an_old_one_does_not_size_the_partial():
    ex, _st = _scene(free_mib=4000)
    _mid_way(ex, rest_mib=666, free_mib=700, batch_mib=37)      # a seat post's refusal, not this map-up's 1000 MiB
    calls = _refused(ex)
    assert ex.mapup_finish() is None and calls == [(11, 200 * MIB)]
    ex2, _st2 = _scene(free_mib=4000)
    _mid_way(ex2, rest_mib=666, free_mib=700, age_s=60.0)       # this map-up's size, but a minute old
    calls2 = _refused(ex2)
    assert ex2.mapup_finish() is None and calls2 == [(11, 200 * MIB)]
    assert not ex2.counters.get("mapup_partial_sized")


def test_a_refusal_at_the_door_is_named_and_sized_by_the_free_bytes_as_before(caplog):
    ex, st = _scene(free_mib=450, pool_mib=4000)        # the door refusal of the kept pass pool case
    _mid_way(ex, rest_mib=1000, free_mib=450, done=0)
    calls = _refused(ex)
    with caplog.at_level(logging.WARNING):
        assert ex.mapup_finish() is None
    assert calls == [(11, 200 * MIB)] and st["free"] == 4450
    assert any("refused at the door" in r.getMessage() for r in caplog.records)
    assert not ex.counters.get("mapup_partial_sized")


def test_the_shortfall_sizing_has_a_switch(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_MAPUP_SHORTFALL", "0")
    ex, _st = _scene(free_mib=4000)
    _mid_way(ex, rest_mib=666, free_mib=700)
    calls = _refused(ex)
    assert ex.mapup_finish() is None and calls == [(11, 200 * MIB)]     # one row lower per try, as before


def test_a_shortfall_larger_than_the_map_up_leaves_the_rows_owed_whole():
    ex, _st = _scene(free_mib=4000)
    _mid_way(ex, rest_mib=990, free_mib=400)            # 990 short of a 1000 MiB map-up: nothing above the current level fits
    calls = _refused(ex)
    t0 = ex.transient
    assert ex.mapup_finish() is None
    assert calls == [] and ex.transient == t0 + 1000 * MIB


def test_the_batch_tags_its_refusal_with_its_place_and_size():
    st = {"free": 2000 * MIB}
    sp = types.SimpleNamespace(_room_line_bytes=lambda: (400 * MIB, 400, 0.0), _ensure_room=lambda g: st["free"])
    sp._room_verdict = lambda g, f=None: V.TmsSpans._room_verdict(sp, g, f)
    b = V._RoomBatch(sp, 1000 * MIB, 32)
    with b:
        assert b.refused is None and not hasattr(sp, "_last_refusal")      # 2000 - 1000 >= 400: the door is passed
        st["free"] = 700 * MIB                                              # ... and the card has less than the batch counted on
        for _ in range(16):
            b.before_call()
    assert b.refused and "500 MiB mapping beside 700 MiB" in b.refused
    lr = sp._last_refusal
    assert (lr["grow"], lr["free"], lr["line"], lr["done"], lr["calls"], lr["batch_grow"]) == (500 * MIB, 700 * MIB, 400 * MIB, 16, 32, 1000 * MIB)
    sp2 = types.SimpleNamespace(_room_line_bytes=lambda: (400 * MIB, 400, 0.0), _ensure_room=lambda g: 1200 * MIB)
    sp2._room_verdict = lambda g, f=None: V.TmsSpans._room_verdict(sp2, g, f)
    with V._RoomBatch(sp2, 1000 * MIB, 32) as b2:
        assert b2.refused and sp2._last_refusal["done"] == 0               # refused at the door: nothing was mapped


def test_the_kept_pass_pool_is_dropped_before_the_map_up_is_handed_to_the_map_thread(monkeypatch):
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    monkeypatch.setattr(ke, "_mapup_executor", lambda: pool)
    ex, st = _scene(free_mib=450, pool_mib=4000)
    ex.arena.rows_on = ex.k
    seen = {}

    def apply_plans(k):
        seen["free_at_map"] = st["free"]
        return 0

    ex.arena.apply_plans = apply_plans
    ch = ke.Change("shrink", ex.tokens, ex.tokens, ex.k, ex.k)
    import time as _t

    ex._shrink_mapup_async(ex.tokens, 12, ch, _t.perf_counter(), ex.arena.mapped(ex.k), {}, _t.perf_counter())
    ex._mapup["fut"].result(timeout=5)
    assert st["released"] == [1000] and seen["free_at_map"] == 4450      # the map thread starts with the pool's bytes at the driver
    monkeypatch.setenv("FLLIPER_FORMHP_MAPUP_PRERELEASE", "0")
    ex2, st2 = _scene(free_mib=450, pool_mib=4000)
    ex2.arena.rows_on = ex2.k
    ex2.arena.apply_plans = lambda k: 0
    ex2._shrink_mapup_async(ex2.tokens, 12, ke.Change("shrink", ex2.tokens, ex2.tokens, ex2.k, ex2.k), _t.perf_counter(), ex2.arena.mapped(ex2.k), {}, _t.perf_counter())
    ex2._mapup["fut"].result(timeout=5)
    assert st2["released"] == []
    pool.shutdown(wait=True)


def test_the_re_check_judges_the_bytes_really_still_to_come_not_an_even_share(monkeypatch):
    """Step 16 (P2B91: 92 map-ups refused mid-way with ~100 MiB "short" although they fit): a map-up whose first calls carry most of its bytes."""
    st = {"free": 1500 * MIB, "mapped": {}}
    grows = [56 * MIB] * 16 + [6 * MIB] * 16 + [8 * MIB]            # 32 calls + one: 896 MiB in the first half, 1000 MiB in all

    def info(ptr):
        return types.SimpleNamespace(mapped=st["mapped"].get(ptr, 0))

    def mk(exact):
        monkeypatch.setenv("FLLIPER_FORMHP_MAPUP_EXACT_REST", "1" if exact else "0")
        st["free"], st["mapped"] = 1500 * MIB, {}
        sp = types.SimpleNamespace(_room_line_bytes=lambda: (400 * MIB, 400, 0.0), _ensure_room=lambda g: st["free"], info=info)
        sp._room_verdict = lambda g, f=None: V.TmsSpans._room_verdict(sp, g, f)
        return sp, V._RoomBatch(sp, 1000 * MIB, 33)

    def run(b):
        with b:
            assert b.refused is None                                 # the door: 1500 - 1000 >= 400
            for i, g in enumerate(grows):
                b.before_call(i, [(0, g)])
                if b.refused:
                    return i
                st["mapped"][i] = g                                  # the call maps its bytes: the driver's free bytes fall by exactly them
                st["free"] -= g
        return None

    sp, b = mk(exact=False)
    assert run(b) == 15                                              # the even share: 16 of 33 calls "done" -> 515 MiB still to come beside 660 free: refused,
    assert sp._last_refusal["done"] == 16 and sp._last_refusal["grow"] == 1000 * MIB * 17 // 33      # ... although only 160 MiB really are
    sp, b = mk(exact=True)
    assert run(b) is None and b.exact and b.mapped == 1000 * MIB     # the exact rest: 160 MiB beside 660 free -- the map-up goes through
    assert not hasattr(sp, "_last_refusal")
    st2 = {"n": 0}
    sp, b = mk(exact=True)
    sp._ensure_room = lambda g: st["free"] - (300 * MIB if b.done >= 16 else 0)      # a REAL consumer took 300 MiB meanwhile: still refused, by its true numbers
    assert run(b) == 15 and sp._last_refusal["grow"] == 1000 * MIB - 15 * 56 * MIB and sp._last_refusal["done"] == 16
    assert st2 == {"n": 0}


def test_a_batch_without_the_alloc_info_keeps_the_even_share():
    sp = types.SimpleNamespace(_room_line_bytes=lambda: (400 * MIB, 400, 0.0), _ensure_room=lambda g: 2000 * MIB)
    sp._room_verdict = lambda g, f=None: V.TmsSpans._room_verdict(sp, g, f)
    b = V._RoomBatch(sp, 1000 * MIB, 32)
    assert b.exact is False                                          # a spans stand-in without ``info``
    sp2 = types.SimpleNamespace(_room_line_bytes=lambda: (400 * MIB, 400, 0.0), _ensure_room=lambda g: 2000 * MIB, info=lambda ptr: None)
    sp2._room_verdict = lambda g, f=None: V.TmsSpans._room_verdict(sp2, g, f)
    b2 = V._RoomBatch(sp2, 1000 * MIB, 32)
    assert b2.exact is True
    b2.before_call(7, [(0, MIB)])
    assert b2.exact is False and b2.mapped == 0                      # an unreadable allocation: the estimate from here on
