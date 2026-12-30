# SPDX-License-Identifier: Apache-2.0
"""formhp-alias-busy-1112 (CPU only): a give-back that finds a live pool block on the returning cells no longer fails WHOLE and waits for an unrelated decision.

Boot hf7e (cf7dfaa70c): 33 of 90 returns met ``alias busy: live pool blocks`` (30 of them ended with lent_back=0, p50 14 s); hf7d2: 110 of 206 (p50 4.0 s against 1.2 s).
Cause: the C allocator placed every pool block by FIRST FIT FROM THE BOTTOM of the held ranges, and a give-back hands back the LOW rows of every range first -- a live block always
stood exactly in the cells the return wanted, and ``alias.remove`` is all or nothing. Three parts, pinned here:

  F1  the alias instance places TOP-DOWN (``fhpr_set_topdown``: the highest range that holds the block, the top end of its gap); the peer instance of the same source keeps
      the old rule; free_usable follows the same grid; many alloc / free cycles lose no usable size;
  F2  a refusal by live blocks maps back the part whose cells are free (``ArenaRows.alias_free_level`` -- a census, no cut -- and ``HostKvElastic.shrink``'s partial give-back);
  F3  a pool-side event (``note_event``) wakes a give-back that stands on the alias (listener -> ``alias_event`` -> safe point -> ``handback_serve`` asks again), no timer.

MUTANTS (the sources, the same checks turn red): first fit from the bottom again, lowest range first, no census (nothing free), the wake without a waiting give-back, the serve
ignoring the wake."""
from __future__ import annotations

import ctypes
import os
import random
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import pytest  # noqa: E402

import flliper.srt as pkg  # noqa: E402
import test_formhp_roomalias_arena_1111 as AR  # noqa: E402
import test_formhp_roomalias_cycle_1111 as CY  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_peer_rows as pr  # noqa: E402
from flliper.srt import formhp_room_alias as ra  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="stage-a-test-cpu")

MIB = 1 << 20
RB = CY.RB
ROWS = CY.ROWS
world = CY.world        # the real alias singleton over a ctypes buffer + an ArenaRows of two 6-MiB allocations (fixture reused as is)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for e in ("FLLIPER_FORMHP_ROOM_ALIAS_TOPDOWN", "FLLIPER_FORMHP_ALIAS_PARTIAL", "FLLIPER_FORMHP_ALIAS_WAKE"):
        monkeypatch.delenv(e, raising=False)
    yield
    ke.install(None)
    ra.reset_for_tests()
    try:   # the hand-back worlds of formhp_handbacktick leave the PREFILL CHAIN open in chunk_fit's process state -- the cascade tests that follow read it (back job held): closed here
        from flliper.srt import formhp_chunk_fit as _cf

        _cf._CHAIN.update(open=False, t0=None, r0=None)
    except Exception:  # noqa: BLE001
        pass


def _buf(nbytes):
    b = ctypes.create_string_buffer(nbytes)
    base = ctypes.cast(b, ctypes.c_void_p).value
    return b, (base + 511) & ~511


def _alias(tmp_path, src=None, monkeypatch=None):
    if src is not None:
        monkeypatch.setattr(ra, "ALLOC_SRC", src)
    path, how = ra.build_allocator(str(tmp_path))
    assert path is not None, how
    return ra.RoomAlias(path)


# ------------------------------------------------------------------------------------------------------------------------------------------- F1: the allocator
def test_the_alias_places_top_down_by_relative_height_over_all_ranges(tmp_path):
    buf, a0 = _buf(24 * MIB)
    a = _alias(tmp_path)
    assert a.topdown() is True
    assert a.set_ranges([(a0, 4 * MIB), (a0 + 8 * MIB, 4 * MIB)]) == 0
    p1 = a.lib.fhpr_malloc(1 * MIB, 0, None)
    assert p1 == a0 + 8 * MIB + 3 * MIB                          # both tops are equally high: the higher address, at the TOP end of its range
    p2 = a.lib.fhpr_malloc(2 * MIB, 0, None)
    assert p2 == a0 + 2 * MIB                                    # the first range's top (2/4 of its length) is higher than the second's next free spot (1/4): it spreads, it does not fill one range down
    p3 = a.lib.fhpr_malloc(2 * MIB, 0, None)
    assert p3 == a0 + 8 * MIB + 1 * MIB                          # the first range holds a block at its top half; the next spot of the second range is the highest left
    a.lib.fhpr_free(p1, 1 * MIB, 0, None)
    assert a.lib.fhpr_malloc(1 * MIB, 0, None) == p1             # the freed top slot is the highest spot again: reused first
    assert buf


def test_the_old_rule_stays_for_every_other_instance_and_with_the_switch_off(tmp_path, monkeypatch):
    buf, a0 = _buf(12 * MIB)
    a = _alias(tmp_path)
    a.lib.fhpr_set_topdown(0)                                    # what an instance that never called the seam (the peer rows') runs
    assert a.topdown() is False
    assert a.set_ranges([(a0, 8 * MIB)]) == 0
    assert a.lib.fhpr_malloc(1 * MIB, 0, None) == a0 and a.lib.fhpr_malloc(2 * MIB, 0, None) == a0 + 1 * MIB    # first fit from the bottom, unchanged
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_ALIAS_TOPDOWN", "0")
    b = _alias(tmp_path / "off")
    assert b.topdown() is False                                  # the bisect switch
    assert buf


def test_a_partial_give_back_passes_the_census_with_a_block_at_the_top_and_not_with_first_fit(tmp_path):
    buf, a0 = _buf(16 * MIB)
    for top, expect in ((True, 0), (False, 16)):
        a = _alias(tmp_path / str(top))
        a.lib.fhpr_set_topdown(1 if top else 0)
        assert a.set_ranges([(a0, 6 * MIB)]) == 0
        p = a.lib.fhpr_malloc(2 * MIB, 0, None)
        assert a.remove([(a0, 2 * MIB)]) == expect               # the LOW 2 MiB come back first: free with the block at the top, EBUSY with first fit
        a.lib.fhpr_free(p, 2 * MIB, 0, None)
    assert buf


def test_free_usable_follows_the_same_grid_and_many_cycles_lose_no_usable_size(tmp_path):
    buf, a0 = _buf(40 * MIB)
    rng = random.Random(1112)
    ranges = [(a0, 7 * MIB + 100), (a0 + 9 * MIB, 5 * MIB), (a0 + 16 * MIB, 11 * MIB + 7)]    # unaligned range ends on purpose
    fails = {}
    for top in (True, False):
        a = _alias(tmp_path / ("t" if top else "b"))
        a.lib.fhpr_set_topdown(1 if top else 0)
        assert a.set_ranges(ranges) == 0
        live = []
        nfail = 0
        rng2 = random.Random(1112)
        for step in range(600):
            if live and (rng2.random() < 0.45 or len(live) > 14):
                p, n = live.pop(rng2.randrange(len(live)))
                a.lib.fhpr_free(p, n, 0, None)
            else:
                n = rng2.choice([256 * 1024, 700 * 1024, 1 * MIB, 2 * MIB, 3 * MIB])
                p = a.lib.fhpr_malloc(n, 0, None)
                if p in (None, 0):
                    nfail += 1
                else:
                    live.append((p, n))
            assert a.live_bytes() == sum(n for _p, n in live)
            assert a.usable_bytes(1) <= a.free_bytes()               # the usable gaps never exceed the free bytes
        fails[top] = nfail
        for p, n in live:
            a.lib.fhpr_free(p, n, 0, None)
        assert a.live_blocks() == 0
        assert a.total_bytes() - a.usable_bytes(1) <= 3 * 512                                            # all freed: every range is whole again (the grid's rounding only)
    assert fails[True] <= fails[False] + 3                           # top-down never fragments materially worse than first fit on the same sequence
    assert buf


# ------------------------------------------------------------------------------------------------------------- F2: the census and the partial level (real C alias)
def test_alias_free_level_names_the_part_that_can_go_back_now(world):
    a, arena = world.alias, world.arena
    arena.alias_budget = 6 * MIB
    assert arena.set_rows(3) == 0
    p = a.lib.fhpr_malloc(1 * MIB, 0, None)
    assert p == world.bases[1] + 5 * RB                          # top-down: the TOP row (row 5) of the highest allocation
    assert arena.alias_quiesce(ROWS) == ke.ROOM_REFUSED_RC       # the whole return is busy ...
    assert arena.alias_return_blocked() is True
    assert arena.alias_free_level(ROWS) == 5                     # ... but rows 3 and 4 can go back NOW (the census, no cut)
    assert a.total_bytes() == 6 * MIB and arena.alias_held_bytes() == 6 * MIB   # a census changes nothing
    arena._alias_busy_epoch = None
    assert arena.alias_quiesce(5) == 0                           # the partial level quiets through
    assert arena.set_rows(5) == 0
    assert arena.alias_held_bytes() == 2 * MIB and a.live_blocks() == 1
    assert arena.alias_free_level(ROWS) == 5                     # still blocked at the top row, the rest stays owed


def test_a_live_pool_larger_than_one_range_still_leaves_the_low_rows_free(world):
    """Review A2: 4 MiB of live pool over two 3-MiB held ranges (more than one range holds): the blocks spread over the TOPS of both ranges, rows 3 stay free, level 4 can go back."""
    a, arena = world.alias, world.arena
    arena.alias_budget = 6 * MIB
    assert arena.set_rows(3) == 0
    ps = [a.lib.fhpr_malloc(1 * MIB, 0, None) for _ in range(4)]
    assert all(p not in (None, 0) for p in ps) and a.live_bytes() == 4 * MIB
    assert arena.alias_quiesce(ROWS) == ke.ROOM_REFUSED_RC       # the whole return is busy
    assert arena.alias_free_level(ROWS) == 4                     # the low row (row 3) of BOTH allocations is free: it goes back now


def test_with_first_fit_the_same_block_blocks_every_level(world):
    a, arena = world.alias, world.arena
    a.lib.fhpr_set_topdown(0)
    arena.alias_budget = 6 * MIB
    assert arena.set_rows(3) == 0
    p = a.lib.fhpr_malloc(1 * MIB, 0, None)
    assert p == world.bases[0] + 3 * RB                          # first fit: the LOW row -- the first one a return wants
    assert arena.alias_free_level(ROWS) == 3                     # nothing can go back


# ------------------------------------------------------------------------------------------------------ F2: HostKvElastic.shrink gives the free part back
_AR_ALIAS_MOD = AR._alias_mod


def _alias_mod_live(busy=False, on=True):
    """AR's fake alias module + a live-block census: remove / live_in look at holder['live'] ((ptr, n) pairs)."""
    mod, holder = _AR_ALIAS_MOD(busy=busy, on=on)
    holder["live"] = []

    def hit(rs):
        return sum(1 for b, n in rs for lb, ln in holder["live"] if lb < b + n and b < lb + ln)

    alias = mod.get()
    alias.live_in = lambda rs: hit([(int(b), int(n)) for b, n in rs])
    orig_remove = alias.remove

    def remove(rs):
        if hit([(int(b), int(n)) for b, n in rs]):
            holder["order"].append("remove")
            return ke.EBUSY
        return orig_remove(rs)

    alias.remove = remove
    return mod, holder


def _shrink_world(monkeypatch, live_row=None, async_ok=False):
    monkeypatch.setattr(AR, "_alias_mod", _alias_mod_live)
    arena, saver, holder, st = AR._mk(monkeypatch)
    arena.rows_on = 3
    arena._alias_hold = {AR.BASE: ((300, 400), (400, 500), (500, 600))}
    if live_row is not None:
        holder["live"] = [(AR.BASE + live_row * AR.RB, AR.RB)]
    seen = []

    class Stop(Exception):
        pass

    def boom(k):
        seen.append(int(k))
        raise Stop()

    arena.set_rows = boom
    ns = types.SimpleNamespace(
        arena=arena, k=3, kv=None, gdn=None, tokens=1000, boot_tokens=1000, transient=0, counters={}, store=None, mapup_busy=lambda: None,
        ahead_stop=lambda why: "", k_for=lambda toks, gt=None: AR.ROWS, _fill_settle=lambda *_a, **_k: None, _shrink_unmaps=lambda *_a: False,
        sync=lambda: None, _mapup_async_ok=lambda: bool(async_ok))
    if async_ok:
        ns._shrink_mapup_async = lambda toks, kk, *a: seen.append(int(kk)) or "async-submitted"   # the map-up goes to the map thread: the give-back SUCCEEDED (nothing is rolled back)
    return ns, arena, holder, seen, Stop


def _run_shrink(ns, Stop):
    try:
        ke.HostKvElastic.shrink(ns, 1000)
    except Stop:
        return "mapped"
    except ke.ElasticRefused as exc:
        return "refused: " + str(exc)[:60]
    return "returned"


def test_shrink_gives_back_the_free_part_when_a_live_block_stands_at_the_top(monkeypatch):
    ns, arena, holder, seen, Stop = _shrink_world(monkeypatch, live_row=5)      # a live block on row 5 (the top held row)
    assert _run_shrink(ns, Stop) == "mapped"
    assert seen == [5]                                                          # the map-up goes to level 5, not 6: the rows below the block go back
    assert holder["removed"] == [[(AR.BASE + 300, 200)]]                        # level 5's returning cells (rows 3 and 4) went through remove (the abort re-registers them after the stop)
    st = arena.alias_stats
    assert st["busy"] == 1 and st["partial"] == 1 and st["partial_rows"] == 2 and st["owed_rows"] == 1
    assert ns.transient == AR.RB and ns.room_owed is False       # this harness stops the map-up ("fails"): the booking is rolled back below (the caller restores transient)


def test_the_rest_of_a_successful_partial_give_back_is_booked_owed_and_keeps_waiting(monkeypatch):
    """Review A1: the rest is booked as OWED like mapup_finish books a refused map-up -- transient up by the bytes of row 5, room_owed set, the alias keeps waiting (latch + wait flag)."""
    ns, arena, holder, seen, Stop = _shrink_world(monkeypatch, live_row=5, async_ok=True)
    ns.room_owed = False
    assert _run_shrink(ns, Stop) == "returned" and seen == [5]
    assert ns.transient == AR.RB and ns.room_owed is True
    assert arena._alias_wait is True and arena.alias_return_blocked() is True


def test_the_rest_of_a_partial_give_back_comes_back_at_the_next_event(monkeypatch):
    """Review A1: after the partial the owed rest waits on the alias; the pool-side event wakes it (listener -> alias_event -> safe point) and, the block gone, the whole rest quiets through."""
    ns, arena, holder, seen, Stop = _shrink_world(monkeypatch, live_row=5, async_ok=True)
    assert _run_shrink(ns, Stop) == "returned" and seen == [5]
    ex = _Ex(waiting=arena._alias_wait)                          # what the executor sees: a give-back stands on the alias
    ex.alias_event("pass-end quiet")
    assert ex._alias_wake is True and ex.asks == ["alias event: pass-end quiet"]
    holder["live"] = []                                          # the pool block left row 5
    holder["epoch"] += 1                                         # the pool-side event moved the epoch
    assert arena.alias_return_blocked() is False
    arena.rows_on = 5
    assert arena.alias_quiesce(ROWS) == 0 and arena._alias_wait is False     # the rest (row 5) goes back through the quiesce; nothing waits any more


def test_a_quiesce_with_nothing_held_resets_the_wait(monkeypatch):
    arena, saver, holder, st = AR._mk(monkeypatch)
    arena._alias_wait = True
    assert arena.alias_held_bytes() == 0 and arena.alias_quiesce(ROWS) == 0
    assert arena._alias_wait is False                            # Review A5


def test_the_alias_wake_pause_is_counted_in_the_nopause_fallbacks_and_the_return_line():
    from flliper.srt import formhp_handback_nopause as nb

    ex = types.SimpleNamespace(_alias_wake=True, __dict__={"_alias_wake": True}, _handback={"np_pauses": 0})
    ex.__dict__["_handback"] = ex._handback
    assert nb.pause_reason(ex, types.SimpleNamespace(post=object())) == "alias wake"
    nb.note_pause(ex, "alias wake")                              # the pause that serves a wake: counted per reason on the open return (the line's pause_why=) and as a fallback
    assert ex._handback["np_pause_why"] == {"alias wake": 1} and ex._handback["np_pauses"] == 1
    assert "alias wake" in nb._fb_str() or "alias wake" in str(getattr(nb, "FALLBACKS", ""))


def test_shrink_still_refuses_whole_when_nothing_is_free_and_remembers_it_for_the_epoch(monkeypatch):
    ns, arena, holder, seen, Stop = _shrink_world(monkeypatch, live_row=3)      # a block on the LOW row: nothing can go back
    assert _run_shrink(ns, Stop).startswith("refused: ") and seen == []
    assert arena.alias_stats["partial"] == 0
    ep = int(sys.modules["flliper.srt.formhp_room_alias"].epoch())
    assert arena.__dict__.get("_alias_partial_none_epoch") == ep                # no second census inside this epoch
    n_calls = len(holder["order"])
    assert _run_shrink(ns, Stop).startswith("refused: ") and len(holder["order"]) == n_calls


def test_the_partial_switch_and_a_stage_shrink_keep_the_whole_refusal(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ALIAS_PARTIAL", "0")
    ns, arena, holder, seen, Stop = _shrink_world(monkeypatch, live_row=5)
    assert _run_shrink(ns, Stop).startswith("refused: ") and seen == []
    monkeypatch.delenv("FLLIPER_FORMHP_ALIAS_PARTIAL")
    ns2, arena2, holder2, seen2, Stop2 = _shrink_world(monkeypatch, live_row=5)
    ns2.tokens = 2000                                                           # a KV STAGE shrink (tokens change): the rows rule of the stage stays
    assert _run_shrink(ns2, Stop2).startswith("refused: ") and seen2 == []


# --------------------------------------------------------------------------------------------------------------------- F3: the pool-side event wakes the give-back
class _Ex:
    alias_event = ke.HostKvElastic.alias_event

    def __init__(self, waiting=True):
        self.arena = types.SimpleNamespace(_alias_wait=waiting, alias_stats={"wakes": 0})
        self.asks = []
        self._alias_wake = False

    def request_safe_point(self, why):
        self.asks.append(why)


def test_a_pool_side_event_wakes_a_waiting_give_back_through_the_safe_point():
    ex = _Ex(waiting=True)
    ke.install(ex)                                               # install registers the one listener with the alias module
    ra.note_event("fence-quiet")
    assert ex._alias_wake is True and ex.asks == ["alias event: fence-quiet"] and ex.arena.alias_stats["wakes"] == 1
    idle = _Ex(waiting=False)
    ke.install(idle)
    ra.note_event("stage-buffers-freed")
    assert idle._alias_wake is False and idle.asks == []         # no give-back waits: no wake, no safe point


def test_the_wake_switch_off_and_a_raising_listener_never_break_the_pool_side(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ALIAS_WAKE", "0")
    ex = _Ex(waiting=True)
    ke.install(ex)
    ra.note_event("x")
    assert ex.asks == [] and ex._alias_wake is False
    ra.add_listener(lambda why: (_ for _ in ()).throw(RuntimeError("boom")))
    e0 = ra.epoch()
    ra.note_event("y")                                           # a raising listener: the epoch still moved, nothing raised
    assert ra.epoch() == e0 + 1


def test_the_serve_asks_the_give_back_again_at_the_wake_and_the_readiness_sees_it():
    import test_formhp_handbacktick_1030 as HT

    w, _g, _i = HT._open_handback()
    ex = w.ex
    HT._join(w)
    ex._fill_job["sp_tried"] = True                              # the fill's land is not the ready step here: only the wake can be
    ex.arena._alias_wait = True
    ex._alias_wake = False
    assert ex.safe_point_ready() is False
    ex._alias_wake = True
    assert ex.safe_point_ready() is True                         # the wake alone is a ready step
    calls = []
    did = ex.handback_serve(room_step=lambda: calls.append(1))
    assert calls == [1] and did is not None and "alias-wake" in did
    assert ex._alias_wake is False                               # served once
    calls.clear()
    ex.handback_serve(room_step=lambda: calls.append(1))
    assert calls == []                                           # no wake, no extra ask


def test_the_nopause_route_names_the_wake_as_a_pause_reason():
    from flliper.srt import formhp_handback_nopause as nb

    src = open(nb.__file__).read()
    assert 'if ex.__dict__.get("_alias_wake") and getattr(ex, "serve_open", lambda: True)():' in src and 'return "alias wake"' in src


# -------------------------------------------------------------------------------------------------------------------------------------------------- the counters
def test_the_handback_line_carries_alias_busy_partial_and_wakes(caplog):
    import logging

    import test_formhp_handbacktick_1030 as HT

    w, _g, _i = HT._open_handback()
    HT._join(w)
    st = w.ex.arena.alias_stats = {"busy": 5, "partial": 2, "partial_rows": 7, "owed_rows": 3, "wakes": 4}
    w.ex._handback["alias0"] = {"busy": 2, "partial": 1, "partial_rows": 3, "owed_rows": 1, "wakes": 1}
    with caplog.at_level(logging.INFO, logger=ke.logger.name):
        assert HT.hooks.handback_pre_run(HT._sched(), HT._batch("EXTEND")) == "landed"
    line = HT._hb_lines(caplog)[-1]
    assert " alias_busy=3 alias_partial=1 alias_partial_rows=4 alias_owed_rows=2 alias_wakes=3" in line, line
    assert st


# ------------------------------------------------------------------------------------------------------------------------------------------------------ mutants
_KE_SRC = os.path.join(os.path.dirname(ke.__file__), "formhp_kv_elastic.py")


def _ke_mutant(old, new, name):
    s = open(_KE_SRC).read()
    assert s.count(old) >= 1, f"the mutant's anchor is gone: {old[:70]!r}"
    m = types.ModuleType("flliper.srt._mut_" + name)
    m.__dict__["__file__"] = _KE_SRC
    m.__package__ = "flliper.srt"
    sys.modules[m.__name__] = m
    exec(compile(s.replace(old, new, 1), f"<{name}>", "exec"), m.__dict__)  # noqa: S102 -- a mutant of OUR OWN module source, in a test
    return m


def _check_alias_c(tmp_path, monkeypatch, src=None):
    buf, a0 = _buf(24 * MIB)
    a = _alias(tmp_path, src, monkeypatch)
    assert a.set_ranges([(a0, 4 * MIB), (a0 + 8 * MIB, 4 * MIB)]) == 0
    p1 = a.lib.fhpr_malloc(1 * MIB, 0, None)
    assert p1 == a0 + 8 * MIB + 3 * MIB, "the block is not at the top end of the highest range"
    for _ in range(4):                                           # 5 MiB live in all: MORE than one 4-MiB range holds
        assert a.lib.fhpr_malloc(1 * MIB, 0, None) not in (None, 0)
    assert a.live_bytes() == 5 * MIB
    assert a.remove([(a0, 1 * MIB), (a0 + 8 * MIB, 1 * MIB)]) == 0, "a partial give-back of the low row of EVERY range meets a block"
    assert buf


def test_the_c_checks_hold_on_the_real_source(tmp_path, monkeypatch):
    _check_alias_c(tmp_path, monkeypatch)


def test_mutant_first_fit_from_the_bottom_again_is_red(tmp_path, monkeypatch):
    src = pr.ALLOC_SRC.replace("  if (topdown) return tail_alloc_top(n);\n", "")
    assert src != pr.ALLOC_SRC
    with pytest.raises(AssertionError):
        _check_alias_c(tmp_path / "m1", monkeypatch, src)


def test_mutant_the_highest_range_is_filled_to_the_bottom_first_is_red(tmp_path, monkeypatch):
    src = pr.ALLOC_SRC.replace("      better = a > b || (a == b && rg[r].b > best_b);\n", "      better = rg[r].b > best_b;\n")
    assert src != pr.ALLOC_SRC
    with pytest.raises(AssertionError):
        _check_alias_c(tmp_path / "m2", monkeypatch, src)


def _check_free_level(world):
    a, arena = world.alias, world.arena
    arena.alias_budget = 6 * MIB
    assert arena.set_rows(3) == 0
    a.lib.fhpr_malloc(1 * MIB, 0, None)
    assert arena.alias_free_level(ROWS) == 5


def test_mutant_no_census_nothing_is_free_is_red(world):
    m = _ke_mutant("        lo, hi = int(self.rows_on), int(k)\n        if hi <= lo or self.alias_held_bytes() <= 0:", "        lo, hi = int(self.rows_on), int(k)\n        if True:", "m_nocensus")
    world.arena.alias_free_level = types.MethodType(m.ArenaRows.alias_free_level, world.arena)
    with pytest.raises(AssertionError):
        _check_free_level(world)


def test_the_census_check_holds_on_the_real_method(world):
    _check_free_level(world)


def test_mutant_the_wake_without_a_waiting_give_back_is_red():
    m = _ke_mutant('if not alias_wake_on() or ar is None or not getattr(ar, "_alias_wait", False):', "if not alias_wake_on() or ar is None:", "m_wake")
    ex = _Ex(waiting=False)
    ex.alias_event = types.MethodType(m.HostKvElastic.alias_event, ex)
    ex.alias_event("pass-end")
    assert ex.asks != []                                         # the mutant wakes a give-back that does not wait: the real one does not (pinned above)
    real = _Ex(waiting=False)
    real.alias_event("pass-end")
    assert real.asks == []


def test_mutant_the_serve_ignores_the_wake_is_red():
    import test_formhp_handbacktick_1030 as HT

    m = _ke_mutant('        elif self.__dict__.get("_alias_wake") and room_step is not None:', "        elif False:", "m_serve")
    w, _g, _i = HT._open_handback()
    HT._join(w)
    ex = w.ex
    ex._alias_wake = True
    calls = []
    m.HostKvElastic._handback_serve_body(ex, room_step=lambda: calls.append(1))
    assert calls == []                                           # the mutant never asks again; the real serve does (pinned above)


def test_a_pfpool_release_already_reaches_the_listeners_through_the_stage_buffer_event():
    """Review A4: ``formhp_pfpool.release`` calls ``_release_stage_buffers`` first, whose end is ``note_event("stage-buffers-freed")`` -- so a waiting give-back IS woken at every kept-pool release
    (before the empty_cache that returns the segments: the wake finds the alias busy once more and latches again; the empty's own result is served through the side result of the safe point)."""
    from flliper.srt import formhp_pfpool as pp

    ex = _Ex(waiting=True)
    ke.install(ex)
    pp._release_stage_buffers("the lend is over (the room's give-back)", keep_credited=True)
    assert ex._alias_wake is True and ex.asks and ex.asks[-1].endswith("stage-buffers-freed")


# ------------------------------------------------------------------------------------------------------------- review 2 (hf7d5): the remaining conditions
def _real_ex():
    import test_formhp_kv_elastic_1026 as base

    return base._world().ex


def test_an_owed_rest_on_the_alias_is_served_although_no_record_is_open():
    """Review A medium: the record closed with an open rest (transient > 0, nothing lent to track): the wake must still reach the serve."""
    ex = _real_ex()
    assert ex.return_open() is False and ex.alias_rest_open() is False and ex.serve_open() is False
    ex.arena._alias_wait = True
    ex.transient = 500 * MIB
    assert ex.return_open() is False and ex.alias_rest_open() is True and ex.serve_open() is True
    assert ex.safe_point_ready() is False                       # nothing woke it yet
    ex.alias_event("pass-end quiet")
    assert ex._alias_wake is True and ex.safe_point_ready() is True
    assert ex.__dict__.get("_sp_wanted") == "alias event: pass-end quiet"     # request_safe_point took it although no record is open
    ex.transient = 0                                            # the rest is repaid: nothing waits, nothing to serve
    assert ex.alias_rest_open() is False


def test_the_wake_off_switch_opens_no_serve(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ALIAS_WAKE", "0")
    ex = _real_ex()
    ex.arena._alias_wait = True
    ex.transient = 500 * MIB
    assert ex.alias_rest_open() is False and ex.serve_open() is False


def test_a_stale_wake_with_nothing_open_forces_no_pause():
    from flliper.srt import formhp_handback_nopause as nb

    ex = types.SimpleNamespace(serve_open=lambda: False, _alias_wake=True)
    assert nb.pause_reason(ex, types.SimpleNamespace(post=object())) != "alias wake"
    ex2 = types.SimpleNamespace(serve_open=lambda: True, _alias_wake=True)
    assert nb.pause_reason(ex2, types.SimpleNamespace(post=object())) == "alias wake"


def test_the_hooks_serve_also_runs_for_an_owed_rest():
    from flliper.srt import formhp_scheduler_hooks as hk

    src = open(hk.__file__).read()
    assert 'if not getattr(ex, "serve_open", ex.return_open)() and ex.__dict__.get("_mapup") is None' in src


def test_frees_returned_by_an_empty_cache_reach_the_listeners_once(world):
    """Review A4: fhpr_free moves the C counter but calls no listener -- ``note_frees_moved`` (asked where the side empty_cache's result is served) turns a moved counter into ONE event."""
    a = world.alias
    ex = _Ex(waiting=True)
    ke.install(ex)
    arena = world.arena
    arena.alias_budget = 6 * MIB
    assert arena.set_rows(3) == 0
    ra._FREES_SEEN["n"] = int(a.frees())
    p = a.lib.fhpr_malloc(1 * MIB, 0, None)
    assert ra.note_frees_moved("empty_cache result") is False        # no block returned yet
    a.lib.fhpr_free(p, 1 * MIB, 0, None)                             # what empty_cache does to a segment
    assert ra.note_frees_moved("empty_cache result") is True
    assert ex.asks and ex.asks[-1] == "alias event: empty_cache result"
    assert ra.note_frees_moved("empty_cache result") is False        # once: the counter has not moved since


def test_the_serve_of_a_side_result_tells_the_listeners_about_returned_segments():
    import inspect

    src = inspect.getsource(ke.HostKvElastic._handback_serve_body)
    assert '_ra_frees_event("empty_cache result")' in src and src.index('_ra_frees_event("empty_cache result")') < src.index("room_step()\n            did.append")


def test_the_outside_cut_booking_ends_at_the_start_of_the_return_and_when_the_grow_fails():
    """Review B (hold corpse): released at the START of a give-back (set_transient shrinking the room) -- the async map-up and the owed-repay path run no sync shrink -- and when the grow fails."""
    import inspect

    st = inspect.getsource(ke.HostKvElastic.set_transient)
    assert "if nbytes < old:" in st and "_alias_outside_book(0.0)" in st and st.index("if nbytes < old:") < st.index("k_same = self.k_for")
    gr = inspect.getsource(ke.HostKvElastic._grow)
    assert "except BaseException:\n            _alias_outside_book(0.0)" in gr


def test_a_room_returning_through_set_transient_drops_the_booking(monkeypatch):
    ex = _real_ex()
    seen = []
    monkeypatch.setattr(ke, "_alias_outside_book", lambda mib: seen.append(float(mib)))
    ex.transient = 3000 * MIB
    try:
        ex.set_transient(1000 * MIB)                              # the room shrinks: a return starts (it may refuse, the booking is dropped first)
    except ke.ElasticRefused:
        pass
    assert seen and seen[0] == 0.0


def test_a_failed_partial_give_back_restores_the_owed_flag_and_the_alias_wait(monkeypatch):
    ns, arena, holder, seen, Stop = _shrink_world(monkeypatch, live_row=5)
    ns.room_owed = False
    arena._alias_wait = False
    assert _run_shrink(ns, Stop) == "mapped" and seen == [5]       # the map-up of the part "fails" (the stop): everything the partial booked goes back
    assert ns.room_owed is False                                    # (the caller restores ``transient``)
    assert arena._alias_wait is True                                # the whole ask was busy: it waits for its event, as before the partial
    assert arena.__dict__.get("_alias_busy_epoch") is not None      # the latch of the whole ask stands


def test_mutant_the_owed_rest_is_not_a_serve_is_red():
    m = _ke_mutant("    return bool(ex.return_open()) or _alias_rest_open(ex)", "    return bool(ex.return_open())", "m_serve_open")
    ex = _real_ex()
    ex.arena._alias_wait = True
    ex.transient = 500 * MIB
    assert m._serve_open(ex) is False                               # the mutant loses the wake of an owed rest; the real one serves it (pinned above)
    assert ke._serve_open(ex) is True


def test_mutant_the_booking_survives_the_return_start_is_red():
    m = _ke_mutant("        if nbytes < old:\n            _alias_outside_book(0.0)", "        if False:\n            _alias_outside_book(0.0)", "m_hold_corpse")
    import inspect  # noqa: F401

    ex = _real_ex()
    seen = []
    m._alias_outside_book = lambda mib: seen.append(float(mib))
    ex.transient = 3000 * MIB
    try:
        m.HostKvElastic.set_transient(ex, 1000 * MIB)
    except ke.ElasticRefused:
        pass
    assert not seen                                                 # the mutant leaves the hold booked through the whole return; the real set_transient drops it first


def test_mutant_the_frees_event_never_fires_is_red(world):
    src = open(ra.__file__).read()
    assert "if n != int(_FREES_SEEN[\"n\"]):" in src
    s2 = src.replace("if n != int(_FREES_SEEN[\"n\"]):", "if False:")
    m = types.ModuleType("flliper.srt._mut_ra")
    m.__package__ = "flliper.srt"
    m.__dict__["__file__"] = ra.__file__
    sys.modules[m.__name__] = m
    exec(compile(s2, "<m_frees>", "exec"), m.__dict__)  # noqa: S102 -- a mutant of OUR OWN module source, in a test
    m._SINGLETON["obj"] = world.alias
    p = world.alias.lib.fhpr_malloc(1 * MIB, 0, None)
    world.alias.lib.fhpr_free(p, 1 * MIB, 0, None)
    assert m.note_frees_moved("x") is False                         # the mutant hears nothing; the real function returns True here (pinned above)
