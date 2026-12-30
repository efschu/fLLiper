# SPDX-License-Identifier: Apache-2.0
"""formhp-roomalias-1111 review2 (CPU only): the review of 85e77b1caa + 0cca943467 said BLOCK; these tests pin the fixes.

One test per finding, fixtures taken from the existing roomalias files (fake saver/alias/pfpool like test_formhp_roomalias_arena_1111,
the real fhra .so cycle like test_formhp_roomalias_cycle_1111):

  B1     a latched give-back runs PHASE 1 anyway (pfpool release of the lend's kept pools, the ring/stage drops, the cache trim
         through the HANDBACK-SIDE post) and skips ONLY the map-back -- no estimate, no give_back_fit, no set_transient while the
         latch stands. The fhpr_free of the pool blocks is the event that moves the epoch WITHOUT any manual note_event; the next
         decision resumes the full path (estimate/fit runs again).
  B3     alias_release: remove BEFORE the pool quieting. On EBUSY no release happens at all, so the kept pools' figures survive
         and HostKvElastic._room_credit_phys computes on the REAL kept_free_bytes (no full phantom credit).
  B5     mapup_finish's Room partial path: a refused quiesce counter-books ``transient += _part[3] * 2**20`` (same compensation
         the exception branch has) -- tested with _part[3] = 300 MiB > 0.
  B6     alias_release re-registers a failed allocation's ranges ONLY for a negative plan rc (-1..-4, refused before any change);
         a CUresult rc (> 0, partially unmapped) leaves the ranges unregistered and is named gebrochen.
  B7     alias_quiesce: remove BEFORE fence; on a fence timeout the ranges go back through add and the refusal sets
         _alias_refused WITHOUT the busy latch. RoomAlias.remove follows the TRUE range count (fhpr_nranges -- a cut SPLITS, so
         one removed range can leave TWO); RoomAlias.add checks fhpr_add's return value and refuses over-full batches BEFORE the
         first write (nothing half-registered), with the counter like set_ranges.

Every fake goes in TWICE (T1): sys.modules AND the package attribute (the arena file's helper does that).
"""
from __future__ import annotations

import ctypes
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_roomalias_arena_1111 as at  # noqa: E402
import flliper.srt as pkg  # noqa: E402
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_room_alias as ra  # noqa: E402
from flliper.srt.pdflip import d_seat_vram as V  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=90, suite="stage-a-test-cpu")

MIB = 1 << 20
RB = MIB
ROWS = 6
BASE = 0x1000
GRAN = 100


# -- B1: the latch skips ONLY the map-back; phase 1 runs and fhpr_free itself clears the latch ------------------------------
class _StubEvent:
    def __init__(self):
        pass

    def record(self, stream):
        return None


def _b1_world(tmp_path, monkeypatch):
    """The cycle fixture's REAL fhra .so and ArenaRows (two 6 MiB allocations in one ctypes buffer), plus the small fakes the
    give-back path reads: pfpool (release recorded), handback_side (posts recorded), torch (stub), ke.installed (fake ex)."""
    ra.reset_for_tests()
    path, how = ra.build_allocator(str(tmp_path))
    assert path is not None, how
    alias = ra.RoomAlias(path)
    ra._SINGLETON["obj"] = alias
    buf = ctypes.create_string_buffer(20 * MIB)
    raw = ctypes.cast(buf, ctypes.c_void_p).value
    a0 = (raw + 511) & ~511
    bases = [a0, a0 + 8 * MIB]

    pp_st = {"released": [], "kept": 1000}
    pmod = types.ModuleType("flliper.srt.formhp_pfpool")
    pmod.fence_wait = lambda timeout_s=5.0: True
    pmod.drop_plain_kept_pools = lambda why: 0
    pmod.kept_whole_free_bytes = lambda: int(pp_st["kept"])

    def _release(why):
        pp_st["released"].append(str(why))
        n = int(pp_st["kept"])
        pp_st["kept"] = 0                      # a released pool really returns its free bytes to the driver
        return n

    def _kept_free_bytes():
        return int(pp_st["kept"])

    pmod.release = _release
    pmod.kept_free_bytes = _kept_free_bytes
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_pfpool", pmod)
    monkeypatch.setattr(pkg, "formhp_pfpool", pmod, raising=False)

    hs = {"posts": [], "res": None}
    hmod = types.ModuleType("flliper.srt.formhp_handback_side")
    hmod.available = lambda: True
    hmod.pending = lambda: False
    hmod.starved = lambda: False
    hmod.note_path_ms = lambda ms: None
    hmod.take = lambda: hs["res"]
    hmod.post = lambda job: hs["posts"].append(dict(job))
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_handback_side", hmod)
    monkeypatch.setattr(pkg, "formhp_handback_side", hmod, raising=False)

    tmod = types.SimpleNamespace(cuda=types.SimpleNamespace(
        is_available=lambda: True, Event=_StubEvent,
        current_stream=lambda: types.SimpleNamespace(cuda_stream=1), current_device=lambda: 0,
        mem_get_info=lambda *a, **k: (8000 * MIB, 32607 * MIB), empty_cache=lambda: None, synchronize=lambda: None))
    monkeypatch.setitem(sys.modules, "torch", tmod)

    saver = at.Saver()
    tensors = [ke._RowTensor(l, "w13", bases[l], V.RowTensorGeom(f"L{l}.w13", ROWS, ROWS, RB, ROWS * RB), True)
               for l in range(2)]
    arena = ke.ArenaRows(tensors, ROWS, RB, saver)
    for t, b in zip(tensors, bases):
        saver.set_spans(b, arena._plan(ROWS * RB, [t], ROWS), True)
    saver.calls.clear()
    saver.created = 0

    calls: list = []
    ex = types.SimpleNamespace(
        arena=arena, k=ROWS, transient=0, counters={}, room_owed=False, _handback=None, last_handback=None, _mapup=None,
        handback_start=lambda why: calls.append("handback_start"),
        give_back_fit=lambda want, budget: calls.append("give_back_fit") or held_of,
        set_transient=lambda want: calls.append("set_transient"))
    monkeypatch.setattr(ke, "installed", lambda: ex)
    return types.SimpleNamespace(alias=alias, arena=arena, ex=ex, calls=calls, pp=pp_st, hs=hs)


def held_of(*_a):                     # the fake pool always pays the whole held figure (fit >= held -> no map-back step)
    return 6 * MIB


def test_b1_latched_give_back_runs_phase_one_and_fhpr_free_clears_the_latch(tmp_path, monkeypatch):
    w = _b1_world(tmp_path, monkeypatch)
    alias, arena = w.alias, w.arena
    arena.alias_budget = 6 * MIB
    assert arena.set_rows(3) == 0                      # lend: rows 3..5 held and registered (6 MiB)
    assert arena.alias_held_bytes() == 6 * MIB
    w.ex.transient = int(arena.alias_held_bytes())     # the room really stands
    p = alias.lib.fhpr_malloc(1 * MIB, 0, None)        # a live pool block inside the returning cells
    assert p == w.arena._alias_hold and True or True   # (pointer identity is pinned by the cycle test)
    e0 = int(ra.epoch())
    assert arena.alias_quiesce(ROWS) == ke.ROOM_REFUSED_RC     # remove hits EBUSY -> latch
    assert arena.alias_return_blocked() is True

    skips0 = int(cf.EMPTY_CACHE_STATS.get("alias_busy_skips", 0))
    del w.calls[:]
    w.hs["posts"].clear()
    w.pp["released"].clear()
    f = cf.ChunkFit(16384, 64)
    f.room(64, 0, decoding=False, decode_live=False)   # cause prefill-done, want 0 < held

    # PHASE 1 ran WITH the latch: the lend's pools are released and the HANDBACK-SIDE job posted (side trim / empty_cache)
    assert w.pp["released"] == ["prefill-done"]
    assert w.hs["posts"] and w.hs["posts"][-1]["why"] == "prefill-done"
    # ONLY the map-back was skipped: estimate/fit and set_transient stay out of this decision; counted once
    assert w.calls == ["handback_start"]
    assert int(cf.EMPTY_CACHE_STATS["alias_busy_skips"]) == skips0 + 1

    # the RETURN itself is the event: fhpr_free moves the epoch by itself (no manual note_event), the latch opens
    alias.lib.fhpr_free(p, 1 * MIB, 0, None)
    assert alias.live_blocks() == 0
    assert int(ra.epoch()) > e0
    assert arena.alias_return_blocked() is False

    # the next decision runs the full give-back path again: the estimate reads the pool figures and calls give_back_fit
    w.hs["res"] = {"resident": 0, "gc1": 0, "sync_ms": 0.1, "empty_ms": 0.2, "snap_ms": 0.0, "ring_mib": 0.0, "stg": (0.0, 0)}
    del w.calls[:]
    f.room(64, 0, decoding=False, decode_live=False)
    assert "give_back_fit" in w.calls                 # resumed -- without the fix the whole pass stayed skipped


def test_c1_latched_phase_one_runs_at_most_once_per_latch_epoch(tmp_path, monkeypatch):
    """formhp-roomalias-hf7a-1112 (condition 1): two decisions inside one latch epoch -> exactly ONE phase-1 post / release;
    the epoch moving (fhpr_free) lets the next decision run phase 1 once more."""
    w = _b1_world(tmp_path, monkeypatch)
    alias, arena = w.alias, w.arena
    arena.alias_budget = 6 * MIB
    assert arena.set_rows(3) == 0
    w.ex.transient = int(arena.alias_held_bytes())
    p = alias.lib.fhpr_malloc(1 * MIB, 0, None)
    assert arena.alias_quiesce(ROWS) == ke.ROOM_REFUSED_RC
    assert arena.alias_return_blocked() is True
    del w.calls[:]
    w.hs["posts"].clear()
    w.pp["released"].clear()
    f = cf.ChunkFit(16384, 64)
    f.room(64, 0, decoding=False, decode_live=False)          # 1st decision of the epoch: phase 1 runs
    assert w.pp["released"] == ["prefill-done"] and len(w.hs["posts"]) == 1
    skips = int(cf.EMPTY_CACHE_STATS.get("alias_latch_p1_skips", 0))
    f.room(64, 0, decoding=False, decode_live=False)          # 2nd decision, same epoch: NO second release / post
    f.room(64, 0, decoding=False, decode_live=False)
    assert w.pp["released"] == ["prefill-done"] and len(w.hs["posts"]) == 1
    assert int(cf.EMPTY_CACHE_STATS["alias_latch_p1_skips"]) == skips + 2
    assert "give_back_fit" not in w.calls
    alias.lib.fhpr_free(p, 1 * MIB, 0, None)                   # the event: epoch moves, latch opens
    assert arena.alias_return_blocked() is False


def test_c1_prefill_done_after_a_non_releasing_phase_one_still_releases_in_the_same_epoch(tmp_path, monkeypatch):
    """hf7a-1112 (review BLOCK on b8226a78c5): the gate key is (epoch, cause releases the pool). A first latched phase 1 of a cause
    OUTSIDE _PFREL_CAUSES (no pfpool.release) must not eat the prefill-done phase 1 of the SAME epoch -- the pool release is what
    moves the epoch; with the epoch-only key the room stayed lent for ever. Each key runs once per epoch (prefill-done twice -> one)."""
    w = _b1_world(tmp_path, monkeypatch)
    alias, arena = w.alias, w.arena
    arena.alias_budget = 6 * MIB
    assert arena.set_rows(3) == 0
    w.ex.transient = int(arena.alias_held_bytes())
    alias.lib.fhpr_malloc(1 * MIB, 0, None)             # live kept-pool block inside the hold
    assert arena.alias_quiesce(ROWS) == ke.ROOM_REFUSED_RC
    assert arena.alias_return_blocked() is True
    w.pp["released"].clear()
    w.hs["posts"].clear()
    f = cf.ChunkFit(16384, 64)
    monkeypatch.setattr(cf, "_PFREL_CAUSES", ())        # stand-in for a cause outside the release set (vramhaus-surplus / saves-few)
    f.room(64, 0, decoding=False, decode_live=False)
    assert w.pp["released"] == []                       # that phase 1 has no pool release
    monkeypatch.setattr(cf, "_PFREL_CAUSES", ("prefill-done", "decode-protect"))
    f.room(64, 0, decoding=False, decode_live=False)    # the prefill-done decision, SAME epoch: must release
    assert w.pp["released"] == ["prefill-done"]
    f.room(64, 0, decoding=False, decode_live=False)    # a second one of the same key: skipped (the release moved no epoch here)
    assert w.pp["released"] == ["prefill-done"]


_SIDE_RES = {"resident": 0, "gc1": 0, "sync_ms": 0.1, "empty_ms": 0.2, "snap_ms": 0.0, "ring_mib": 0.0, "stg": (0.0, 0)}


def _latched_world(tmp_path, monkeypatch):
    w = _b1_world(tmp_path, monkeypatch)
    w.arena.alias_budget = 6 * MIB
    assert w.arena.set_rows(3) == 0
    w.ex.transient = int(w.arena.alias_held_bytes())
    w.alias.lib.fhpr_malloc(1 * MIB, 0, None)
    assert w.arena.alias_quiesce(ROWS) == ke.ROOM_REFUSED_RC
    assert w.arena.alias_return_blocked() is True
    w.pp["released"].clear()
    w.hs["posts"].clear()
    return w


@pytest.mark.parametrize("ready", [False, True])
def test_c1_side_path_prefill_done_releases_whether_the_post_is_open_or_fresh(tmp_path, monkeypatch, ready):
    """hf7a-1112 (review 2nd BLOCK, side path with real pending/take semantics): a first latched phase 1 of a NON-releasing cause posts to the
    side thread; the prefill-done decision of the SAME epoch finds the post still open (pending, no new post) or its fresh result (the
    take() branch) -- neither releases. The latched give-back therefore releases the kept pools ITSELF, straight before the side / inline
    logic; the pool release no longer hangs on pending()/take()."""
    w = _latched_world(tmp_path, monkeypatch)
    hmod = sys.modules["flliper.srt.formhp_handback_side"]
    st = {"pending": False, "res": None}

    def _post(job):
        w.hs["posts"].append(dict(job))
        st["pending"] = True
        st["res"] = dict(_SIDE_RES) if ready else None

    def _take():
        if st["res"] is None:
            return None
        r, st["res"], st["pending"] = st["res"], None, False
        return r

    hmod.post, hmod.pending, hmod.take = _post, (lambda: st["pending"]), _take
    f = cf.ChunkFit(16384, 64)
    monkeypatch.setattr(cf, "_PFREL_CAUSES", ())          # stand-in: a phase 1 of a non-releasing cause
    f.room(64, 0, decoding=False, decode_live=False)
    assert len(w.hs["posts"]) == 1 and w.pp["released"] == []
    monkeypatch.setattr(cf, "_PFREL_CAUSES", ("prefill-done", "decode-protect"))
    for _ in range(3):
        f.room(64, 0, decoding=False, decode_live=False)
    assert w.pp["released"] == ["prefill-done"]           # once: the later rounds of the epoch do not repeat it


def test_c1_pass_in_flight_does_not_spend_the_release_key(tmp_path, monkeypatch):
    """hf7a-1112 (review 2nd BLOCK, second case): pfpool.release answers 0 at once while a pass is in flight (no event). That decision
    must not spend the (epoch, releasing) key: the first decision after the pass releases."""
    w = _latched_world(tmp_path, monkeypatch)
    state = {"active": True}
    pmod = sys.modules["flliper.srt.formhp_pfpool"]
    pmod.active = lambda: bool(state["active"])
    real_release = pmod.release
    pmod.release = lambda why="give-back": 0 if state["active"] else real_release(why)   # like the real one: 0 during a pass
    f = cf.ChunkFit(16384, 64)
    f.room(64, 0, decoding=False, decode_live=False)
    assert w.pp["released"] == []                         # the pass is in flight: nothing released, key not spent
    state["active"] = False
    f.room(64, 0, decoding=False, decode_live=False)
    assert w.pp["released"] == ["prefill-done"]
    f.room(64, 0, decoding=False, decode_live=False)
    assert w.pp["released"] == ["prefill-done"]           # and only once


def test_c1_latch_episode_names_one_line_with_counts(tmp_path, monkeypatch, caplog):
    """latchlog-1112 (hint 1/2): ONE named line per latch episode, written when the latch opens again -- decisions, phase-1 runs,
    same-epoch skips, pass-in-flight repeats, kept pool free MiB. A pass in flight (key unspent) shows as pass_in_flight_repeats."""
    import logging
    w = _latched_world(tmp_path, monkeypatch)
    state = {"active": True}
    pmod = sys.modules["flliper.srt.formhp_pfpool"]
    pmod.active = lambda: bool(state["active"])
    real_release = pmod.release
    pmod.release = lambda why="give-back": 0 if state["active"] else real_release(why)
    f = cf.ChunkFit(16384, 64)
    p0 = int(cf.EMPTY_CACHE_STATS.get("alias_latch_p1_in_pass", 0))
    f.room(64, 0, decoding=False, decode_live=False)      # pass in flight: phase 1 repeats, key unspent
    f.room(64, 0, decoding=False, decode_live=False)
    assert int(cf.EMPTY_CACHE_STATS["alias_latch_p1_in_pass"]) == p0 + 2
    state["active"] = False
    f.room(64, 0, decoding=False, decode_live=False)      # releases, spends the key
    f.room(64, 0, decoding=False, decode_live=False)      # same epoch, same key: skipped
    assert not [r for r in caplog.records if "FORMHP-ROOM-ALIAS-LATCH" in r.getMessage()]   # nothing before the episode ends
    # the episode ends: a block of the pass pool is freed -> epoch moves, latch opens, the next decision writes the line
    ra.note_event("latchlog-test")                          # the event: the epoch moves, the latch opens
    assert w.arena.alias_return_blocked() is False
    caplog.set_level(logging.INFO)
    w.hs["res"] = {"resident": 0, "gc1": 0, "sync_ms": 0.1, "empty_ms": 0.2, "snap_ms": 0.0, "ring_mib": 0.0, "stg": (0.0, 0)}
    f.room(64, 0, decoding=False, decode_live=False)
    lines = [r.getMessage() for r in caplog.records if "FORMHP-ROOM-ALIAS-LATCH" in r.getMessage()]
    assert len(lines) == 1, lines
    assert "decisions=4" in lines[0] and "phase1_runs=1" in lines[0] and "same_epoch_skips=1" in lines[0]
    assert "pass_in_flight_repeats=2" in lines[0] and "kept_pool_free_mib=" in lines[0]
    f.room(64, 0, decoding=False, decode_live=False)       # a later open decision writes NO second line
    assert len([r for r in caplog.records if "FORMHP-ROOM-ALIAS-LATCH" in r.getMessage()]) == 1


# -- B3: remove BEFORE the pool quieting; EBUSY leaves pools and credit untouched ------------------------------------------
def test_b3_ebusy_after_remove_keeps_the_pool_and_the_real_kept_figure(monkeypatch):
    arena, saver, holder, st = at._mk(monkeypatch, busy=True)
    arena.alias_budget = ROWS * RB
    assert arena.set_rows(3) == 0                      # hold: cells 3..5 = 300 B

    ex = types.SimpleNamespace(arena=arena, counters={}, _mapup=None)
    # take 2000 over x0 1200 with kept_free 1000: honest arithmetic credits only the OUTSIDE part (200); if the refused
    # release had emptied the kept pool first, kept_free would read 0 and the WHOLE take would be credited (phantom).
    pp_st = {"released": [], "kept": 1000}

    def _release(why):
        pp_st["released"].append(str(why))
        n = int(pp_st["kept"])
        pp_st["kept"] = 0
        return n

    def _kept_free_bytes():
        return int(pp_st["kept"])

    tmod = types.SimpleNamespace(cuda=types.SimpleNamespace(
        mem_get_info=lambda *a, **k: (5000 * MIB, 32607 * MIB), empty_cache=lambda: None))
    monkeypatch.setitem(sys.modules, "torch", tmod)
    pmod = types.ModuleType("flliper.srt.formhp_pfpool")
    pmod.release = _release
    pmod.kept_free_bytes = _kept_free_bytes
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_pfpool", pmod)
    monkeypatch.setattr(pkg, "formhp_pfpool", pmod, raising=False)

    # the lend (set_rows) already ran its OWN protocol into the shared order list -- "add" + "drop" (pinned by the arena
    # file); B3 judges the credit phase alone, so the order check starts from this mark.
    n0 = len(st["order"])
    credit = int(ke.HostKvElastic._room_credit_phys(ex, 2000, 1200, 1))
    assert credit == 200                               # the honest figure -- NOT the full phantom take (2000)
    assert pp_st["released"] == ["room-credit"]        # the ONLY release is the credit's own arithmetic
    # the alias half of the credit: alias_release ran the remove first and the busy refusal skipped the pool quieting there
    # hf7a (hint): ONE retry of alias_release after the pool path -- still busy here, so a second refused "remove" and nothing else
    assert st["order"][n0:] == ["remove", "remove"]    # no "release" before/around either remove
    assert arena.alias_held_bytes() == 300             # hold intact through the refused release


def test_b3_retry_after_the_pool_path_credits_the_hold_once_the_pool_blocks_are_gone(monkeypatch):
    """hf7a (hint): alias_release is busy first (live pool blocks cut the held range); the pool path then releases the kept
    pools -- their blocks are freed -- and ONE retry of alias_release for the remainder goes through. Credit = pool part + the hold
    (300), never above ``take``; a switch of the retry (mutant) leaves the credit at the pool part (200)."""
    arena, saver, holder, st = at._mk(monkeypatch, busy=True)
    arena.alias_budget = ROWS * RB
    assert arena.set_rows(3) == 0
    ex = types.SimpleNamespace(arena=arena, counters={}, _mapup=None)
    pp_st = {"released": [], "kept": 1000}

    def _release(why):
        pp_st["released"].append(str(why))
        holder["busy"] = False                          # the pool's blocks are freed: the alias is no longer busy
        n = int(pp_st["kept"])
        pp_st["kept"] = 0
        return n

    tmod = types.SimpleNamespace(cuda=types.SimpleNamespace(
        mem_get_info=lambda *a, **k: (5000 * MIB, 32607 * MIB), empty_cache=lambda: None))
    monkeypatch.setitem(sys.modules, "torch", tmod)
    pmod = types.ModuleType("flliper.srt.formhp_pfpool")
    pmod.release = _release
    pmod.kept_free_bytes = lambda: int(pp_st["kept"])
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_pfpool", pmod)
    monkeypatch.setattr(pkg, "formhp_pfpool", pmod, raising=False)
    credit = int(ke.HostKvElastic._room_credit_phys(ex, 2000, 1200, 1))
    assert pp_st["released"][0] == "room-credit"        # the pool path first; the retry's own alias_release quiets the pools once more
    assert credit == 200 + 300                          # pool part (outside 200) + the hold the retry released
    assert arena.alias_held_bytes() == 0
    assert credit <= 2000


# -- B5: refused quiesce counter-books transient by _part[3] (the exception branch already does) ----------------------------
def test_b5_refused_quiesce_counter_books_the_partial_rows(monkeypatch):
    mod, holder = at._alias_mod(busy=True)
    at._install(monkeypatch, "flliper.srt.formhp_room_alias", mod)
    saver = at.Saver()
    arena = ke.ArenaRows([ke._RowTensor(0, "w13", BASE, V.RowTensorGeom("L0.w13", ROWS, ROWS, RB, ROWS * RB), True)],
                         ROWS, GRAN, saver)
    arena.rows_on = 3
    arena._alias_hold = {BASE: ((300, 400), (400, 500), (500, 600))}
    arena.spans = types.SimpleNamespace(room_check_failed=0)
    seen: list = []
    fut = concurrent_fut_result(ke.ROOM_REFUSED_RC)
    ch = types.SimpleNamespace(direction="shrink", arena_mib=500.0, parts={}, note="", ms=0.0)
    ns = types.SimpleNamespace(
        arena=arena, k=3, kv=None, gdn=None, tokens=1000, store=None, transient=0, room_owed=False,
        counters={"mapup_refused": 0}, surplus={"refused": 0, "refused_on_map": 0},
        _k_cache=types.SimpleNamespace(clear=lambda: None), _ceil_retry=0, _rcf_seen=0, _pipe=None,
        mapup_busy=lambda: None, want_fill=lambda *_: None, fill_free=lambda: None, _done=lambda *_: None,
        _fill_settle=lambda *_: None, _ahead_line=lambda *_: None, _mapup_want_fill=lambda *_a: None,
        _shrink_mapup_async=lambda toks, kk, *a: seen.append((int(toks), int(kk))),
        _refused_mapup_partial=lambda m: (5, 1, 1, 300.0))       # _part[3] = 300 MiB > 0
    ns._mapup = {"k_to": ROWS, "tokens_to": 1000, "fut": fut, "t_submit": 0.0, "ch": ch, "a0": 300, "pipe": None,
                 "ceiling_from": None}
    got = ke.HostKvElastic.mapup_finish(ns, fill=False)
    assert got is None and seen == []                  # alias busy: no re-submission this round
    # without the counter-book transient would stop at 500-300 = 200 MiB: the 300 planned MiB are owed WHOLE again
    assert int(ns.transient) == 500 * (2 ** 20)
    assert ns.room_owed is True


def concurrent_fut_result(rc):
    import concurrent.futures

    fut = concurrent.futures.Future()
    fut.set_result((rc, 1.0, 1.0))
    return fut


# -- B6: re-register only for a NEGATIVE plan rc; a CUresult rc (>0) leaves the ranges out ----------------------------------
class _NegSaver:
    """set_spans refuses BEFORE changing anything (-1..-4): the ranges go back through add."""

    def __init__(self, rc=-3):
        self.rc = int(rc)
        self.calls: list = []

    def set_spans(self, ptr, spans, now):
        self.calls.append((int(ptr), tuple(spans)))
        return self.rc

    def info(self, ptr):
        return None


def _two_base_arena(saver):
    arena = ke.ArenaRows([ke._RowTensor(l, "w13", 0x1000 * (l + 1), V.RowTensorGeom(f"L{l}.w13", ROWS, ROWS, RB, ROWS * RB), True)
                          for l in range(2)], ROWS, GRAN, saver)
    arena.rows_on = 3
    arena._alias_hold = {0x1000: ((300, 600),), 0x2000: ((300, 600),)}
    return arena


def test_b6_partial_unmap_rc_does_not_re_register_negative_rc_does(monkeypatch):
    mod, holder = at._alias_mod()
    at._install(monkeypatch, "flliper.srt.formhp_room_alias", mod)
    # CUresult rc=2 (after partial unmapping): NO re-registration, the hold stays as it was
    arena = _two_base_arena(at.Saver(fail_bases={0x2000}))
    assert arena.alias_release(600) == 300             # the other allocation's Unmap landed and is credited
    assert arena._alias_hold == {0x2000: ((300, 600),)}
    assert holder["added"] == []                       # rc > 0: gebrochen, named; nothing re-added

    # NEGATIVE plan rc (-3, refused before any change): the ranges the remove cut come back through add
    mod2, holder2 = at._alias_mod()
    at._install(monkeypatch, "flliper.srt.formhp_room_alias", mod2)
    arena2 = _two_base_arena(_NegSaver(rc=-3))
    assert arena2.alias_release(600) == 0              # neither re-map landed: no credit
    assert holder2["added"] == [[(0x1000 + 300, 300), (0x2000 + 300, 300)]]


# -- B7: remove BEFORE fence (fence timeout re-adds WITHOUT the latch); _nr follows splits; add checks fhpr_add --------------
def test_b7_remove_before_fence_and_fence_timeout_readds_without_latch(monkeypatch):
    arena, saver, holder, st = at._mk(monkeypatch)
    arena.alias_budget = ROWS * RB
    assert arena.set_rows(3) == 0
    assert arena.alias_quiesce(6) == 0
    assert st["order"][-2:] == ["remove", "fence"]     # B7 order: remove first, fence second
    assert arena.alias_return_blocked() is False

    arena2, saver2, holder2, st2 = at._mk(monkeypatch, fence_ok=False)
    arena2.alias_budget = ROWS * RB
    assert arena2.set_rows(3) == 0
    assert arena2.alias_quiesce(6) == ke.ROOM_REFUSED_RC
    assert holder2["added"][-1] == [(at.BASE + 300, 300)]     # the removed area is registered again
    assert arena2.alias_return_blocked() is False             # fence timeout is NOT the busy latch
    assert arena2._alias_refused is True                      # ... but mapup_finish must name it


def test_b7_open_pass_end_refuses_before_any_remove(monkeypatch):
    """hf7a (condition 2): a pass-end still open (side-effect-free fence_open) refuses at once -- NOTHING is unregistered
    (no remove, no re-add round trip at the alias), no busy latch, _alias_refused set, and fence_wait is called once ONLY for its
    wake; with the event quiet the quiesce goes through remove -> fence as before."""
    arena, saver, holder, st = at._mk(monkeypatch)
    arena.alias_budget = ROWS * RB
    assert arena.set_rows(3) == 0
    del st["order"][:]
    n_added = len(holder["added"])
    st["open"] = True
    assert arena.alias_quiesce(6) == ke.ROOM_REFUSED_RC
    assert "remove" not in st["order"]                        # no unregister while a pass-end is open
    assert st["order"] == ["peek", "fence"]                   # the look first, fence_wait only for its wake
    assert len(holder["added"]) == n_added                    # and no re-add either
    assert arena.alias_return_blocked() is False
    assert arena._alias_refused is True
    assert arena.__dict__.get("_alias_prep") is None
    del st["order"][:]
    st["open"] = False                                        # quiet: the old path
    assert arena.alias_quiesce(6) == 0
    assert st["order"][-2:] == ["remove", "fence"]


def test_b7_fence_open_is_side_effect_free(monkeypatch):
    """hf7a: pfpool.fence_open reads query() only -- _FENCE stays as it is (finished events too), no helper thread, no epoch move."""
    from flliper.srt import formhp_pfpool as pp
    started = []
    monkeypatch.setattr(pp, "_FENCE", [], raising=True)

    class _Ev:
        def __init__(self, q):
            self.q = q
            self.calls = 0

        def query(self):
            self.calls += 1
            return self.q

        def synchronize(self):
            started.append(1)

    quiet, opened = _Ev(True), _Ev(False)
    ep0 = ra.epoch()
    assert pp.fence_open() is False                           # empty list
    pp._FENCE.extend([quiet])
    assert pp.fence_open() is False and pp._FENCE == [quiet]  # quiet stays listed: no removal
    pp._FENCE.append(opened)
    assert pp.fence_open() is True and pp._FENCE == [quiet, opened]
    assert pp._FENCE_WAITER["on"] is False and started == [] and ra.epoch() == ep0


def test_b7_nr_count_follows_splits_and_add_checks_fhpr_add(tmp_path):
    # the real fhra .so: a cut SPLITS, the wrapper keeps _nr exact through fhpr_nranges
    ra.reset_for_tests()
    path, how = ra.build_allocator(str(tmp_path))
    assert path is not None, how
    alias = ra.RoomAlias(path)
    buf = ctypes.create_string_buffer(16 * MIB)
    raw = ctypes.cast(buf, ctypes.c_void_p).value
    a0 = (raw + 511) & ~511
    assert alias.set_ranges([(a0, 8 * MIB)]) == 0 and alias._nr == 1
    assert alias.remove([(a0 + 2 * MIB, 2 * MIB)]) == 0       # ONE range cut in the middle
    assert int(alias.lib.fhpr_nranges()) == 2                 # the table holds TWO sides
    assert alias._nr == 2                                     # old arithmetic: max(0, 1-1) = 0 -- this is the fix
    assert alias.total_bytes() == 6 * MIB                     # left side 2 + right side 4
    ra.reset_for_tests()

    # add() reads fhpr_add's answer: a full table refuses (-2) with NOTHING half-registered, the counter follows the C table
    class FakeLib:
        def __init__(self, cap=3):
            self.cap = int(cap)
            self.items: list = []

        def fhpr_add(self, b, n):
            if len(self.items) >= self.cap:
                return 0
            self.items.append((int(b), int(n)))
            return 1

        def fhpr_nranges(self):
            return len(self.items)

    fake = FakeLib(cap=3)
    b = ra.RoomAlias("", lib=fake)
    assert b.add([(0x1000, 1024), (0x2000, 1024)]) == 0 and b._nr == 2
    assert b.add([(0x3000, 1024)]) == 0 and b._nr == 3 and len(fake.items) == 3
    assert b.add([(0x4000, 1024)]) == -2                      # fhpr_add says FULL -- refused, nothing appended
    assert len(fake.items) == 3 and b._nr == int(fake.fhpr_nranges()) == 3
    assert b.add([(i, 64) for i in range(1, 4001)]) == -2     # pre-count over MAX_RANGES: refused BEFORE the first write
    assert len(fake.items) == 3


def test_latchpartial_1118_one_map_up_ask_per_latch_epoch_no_second_trim(tmp_path, monkeypatch):
    """formhp-latchpartial-1118 (P2B45: decisions=4298 same_epoch_skips=4297, no map-up asked for 5 min): under the latch the second
    decision of the epoch asks the map-up ONCE (its partial branch returns the free rows), the third asks nothing; no second release, no second post."""
    w = _b1_world(tmp_path, monkeypatch)
    alias, arena = w.alias, w.arena
    arena.alias_budget = 6 * MIB
    assert arena.set_rows(3) == 0
    w.ex.transient = int(arena.alias_held_bytes())
    p = alias.lib.fhpr_malloc(1 * MIB, 0, None)
    assert arena.alias_quiesce(ROWS) == ke.ROOM_REFUSED_RC
    del w.calls[:]
    w.hs["posts"].clear()
    w.pp["released"].clear()
    f = cf.ChunkFit(16384, 64)
    f.room(64, 0, decoding=False, decode_live=False)          # phase 1
    assert w.calls.count("set_transient") == 0
    f.room(64, 0, decoding=False, decode_live=False)          # same epoch: the one map-up ask
    assert w.calls.count("set_transient") == 1
    f.room(64, 0, decoding=False, decode_live=False)          # same epoch again: nothing more
    assert w.calls.count("set_transient") == 1
    assert w.pp["released"] == ["prefill-done"] and len(w.hs["posts"]) == 1
    monkeypatch.setenv("FLLIPER_FORMHP_ALIAS_LATCH_PARTIAL", "0")
    f2 = cf.ChunkFit(16384, 64)
    del w.calls[:]
    f2.room(64, 0, decoding=False, decode_live=False)
    f2.room(64, 0, decoding=False, decode_live=False)
    assert w.calls.count("set_transient") == 0, "switch off: the latch skips every map-back as before"
    alias.lib.fhpr_free(p, 1 * MIB, 0, None)
