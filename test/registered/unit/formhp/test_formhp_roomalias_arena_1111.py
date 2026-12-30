# SPDX-License-Identifier: Apache-2.0
"""formhp-roomalias-1111 (CPU only): the room alias keeps the cells the PASS POOL allocates into mapped OVER the plan.

The pattern is the peer rows module's ("Reihen bleiben gemappt, Pool allokiert hinein", formhp_peer_rows 4dd0faa973) moved to the
HostKvElastic arena: a lend that takes arena rows away keeps the bytes the pass pool needs as a HOLD, and the hold is ADDED to
the saver's plan (plan UNION hold, tms set_spans(now=1) keeps an extent that lies wholly inside the new plan -- no C++ patch).
A give-back fences the pass streams (pfpool.fence_wait), UNREGISTERS the returning ranges with the alias' ``remove`` (additive,
EBUSY only when a live block cuts one of them), refuses while a live block stands (epoch latch -- no re-census per decision,
the retry hangs on the pool side's ``note_event``), and never runs its set_spans beside a map-up in flight. Pinned here with
fake spans and fake alias / pfpool modules, no CUDA:

  (a) alias off = today's plans byte-for-byte (set_spans sees EXACTTLY _plan(...));
  (b) lend with alias_budget: held ranges join every plan, a saver that unmaps what leaves the plan keeps the held cells
      (0 Creates), Alias.add gets exactly the held ranges (absolute), drop_plain_kept_pools runs after the registration (P3);
      the hold never exceeds the budget (+/- 1 granule);
  (c) give-back: remove BEFORE fence (B7 order, review 1112), the returning pieces go through alias.remove, Plan(k_hoch) covers the held
      cells -- NO fresh cell (handle identity), the hold ends empty; alias_return_blocked() clears on success;
  (d) coherence pin: without alias_quiesce a map-up whose hold changes refuses with ROOM_REFUSED_RC and NO set_spans call;
      PARTIAL returns (half a held range back in the plan) are named piecewise; a busy alias latches the epoch: the second
      quiesce refuses at once WITHOUT any allocator call, note_event opens it again (B5);
  (e) alias_abort puts the ranges of a failed map-up back;
  (f) alias_release fences, removes the released ranges and frees per Unmap (whole ranges, highest address first);
  (g) HostKvElastic._room_credit_phys counts released hold bytes as credit at once -- and skips the release beside a map-up
      in flight (B1);
  (h) HostKvElastic._grow sets alias_budget only for a why that starts with "room", never for "stage"/"seat-hold", and zeroes
      it after the set_rows call;
  (i) switch off = every path behaves as today;
  (j) give_back_fit: rows the hold already covers return even at budget <= 0 (no return pile-up), the rest of the way back
      pays from the budget, and the hold sits in the memo key (a changed hold never reads a stale refusal);
  (k) B7: the partial re-submission quiets for ITS size (mapup_finish -> alias_quiesce before the retry) and
      _refused_mapup_partial counts the returning hold bytes as free; A1: alias_release credits only the allocations whose
      set_spans returned 0; A2: an exception between the prepared quiesce and the apply drops the preparation.

Every fake goes in TWICE (T1): sys.modules AND the package attribute -- ``from flliper.srt import formhp_room_alias`` in a
combined run otherwise picks the real module.
"""
from __future__ import annotations

import concurrent.futures
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import pytest  # noqa: E402

import flliper.srt as pkg  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt.pdflip import d_seat_vram as V  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="stage-a-test-cpu")

RB = 100          # bytes per row
ROWS = 6          # boot rows = rows_max
BASE = 0x1000     # the one saver allocation
GRAN = 100        # one row per granule: the lattice cells are (0,100)..(500,600)


# -- the fakes (no CUDA): a saver like tms set_spans(now=1), an alias and a pfpool ------------------------------------------
class Saver:
    """tms_csrc core.cpp set_spans(now=1): an OLD extent that lies WHOLLY inside one range of the new plan keeps its handle
    (no Unmap, no Create); everything else is unmapped and the uncovered parts of the plan are mapped fresh."""

    def __init__(self, fail_after=None, fail_bases=()):
        self.calls = []            # (ptr, spans) per set_spans
        self.cells = {}            # ptr -> {(lo, hi): handle_id}
        self.created = 0
        self.fail_after = fail_after
        self.fail_bases = set(int(b) for b in fail_bases)

    def set_spans(self, ptr, spans, now):
        ptr = int(ptr)
        rs = [(int(a), int(b)) for a, b in spans]
        self.calls.append((ptr, tuple(rs)))
        if self.fail_bases and ptr in self.fail_bases:
            return 2
        if self.fail_after is not None and len(self.calls) > self.fail_after:
            return 2
        old = dict(self.cells.get(ptr, {}))
        keep = {e: h for e, h in old.items() if any(a <= e[0] and e[1] <= b for a, b in rs)}
        new = dict(keep)
        cov = sorted(keep)
        for a, b in rs:  # cover the new range with kept extents; every gap is one Create
            cur = a
            for lo, hi in [e for e in cov if e[1] > a and e[0] < b]:
                if lo > cur:
                    self.created += 1
                    new[(cur, lo)] = self.created
                cur = max(cur, hi)
                if cur >= b:
                    break
            if cur < b:
                self.created += 1
                new[(cur, b)] = self.created
        self.cells[ptr] = new
        return 0

    def info(self, ptr):
        return None


def _alias_mod(busy=False, on=True):
    """Stand-in for flliper.srt.formhp_room_alias: enabled/get/epoch/note_event; RoomAlias.add/remove/set_ranges -- every call
    lands in holder["order"] so the tests can pin the ORDER (fence before remove)."""
    holder = {"order": [], "added": [], "removed": [], "ranges": None, "busy": bool(busy), "epoch": 0, "on": bool(on),
              "maxreq": 0}

    class Alias:
        def maxreq_bytes(self):  # A6: the largest SINGLE request the alias saw -- the floor for held ranges
            return int(holder["maxreq"])

        def set_ranges(self, ranges):
            holder["order"].append("set_ranges")
            if holder["busy"]:
                return ke.EBUSY
            holder["ranges"] = [tuple(r) for r in ranges]
            return 0

        def add(self, ranges):
            holder["order"].append("add")
            holder["added"].append([tuple(r) for r in ranges])
            return 0

        def remove(self, ranges):
            holder["order"].append("remove")
            if holder["busy"]:
                return ke.EBUSY  # a live block cuts one of the returning ranges -- nothing removed
            holder["removed"].append([tuple(r) for r in ranges])
            return 0

    alias = Alias()
    mod = types.ModuleType("flliper.srt.formhp_room_alias")
    mod.enabled = lambda: bool(holder["on"])
    mod.get = lambda create=True: alias
    mod.epoch = lambda: int(holder["epoch"])
    mod.note_event = lambda why="": holder.__setitem__("epoch", int(holder["epoch"]) + 1)
    return mod, holder


def _pfpool_mod(fence_ok=True):
    """Stand-in for flliper.srt.formhp_pfpool: fence_wait / release / drop_plain_kept_pools / kept_free_bytes, order-recorded."""
    st = {"order": [], "fence_ok": bool(fence_ok), "drops": [], "open": False}

    def fence_open():  # hf7a (condition 2): the side-effect-free look -- recorded in the protocol only as "peek"
        st["order"].append("peek")
        return bool(st["open"])

    def fence_wait(timeout_s=5.0):
        st["order"].append("fence")
        return st["fence_ok"]

    def release(why):
        st["order"].append("release")
        return 0

    def drop_plain_kept_pools(why):
        st["order"].append("drop")
        st["drops"].append(str(why))
        return 0

    def kept_free_bytes():
        return 0

    mod = types.ModuleType("flliper.srt.formhp_pfpool")
    mod.fence_wait = fence_wait
    mod.fence_open = fence_open
    mod.release = release
    mod.drop_plain_kept_pools = drop_plain_kept_pools
    mod.kept_free_bytes = kept_free_bytes
    return mod, st


def _install(monkeypatch, name, mod):
    """T1: a fake module goes into sys.modules AND onto the package -- setattr alone would lose to a stale sys.modules entry,
    setitem alone would lose when the package attribute already holds the real module."""
    monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(pkg, name.rsplit(".", 1)[-1], mod, raising=False)


def _mk(monkeypatch, *, busy=False, on=True, fail_after=None, fail_bases=(), fence_ok=True, pools=True):
    """ArenaRows of one allocation of 6 rows (cells (0,100)..(500,600)), booted whole; the alias module installed per test."""
    mod, holder = _alias_mod(busy=busy, on=on)
    _install(monkeypatch, "flliper.srt.formhp_room_alias", mod)
    st = None
    if pools:
        pmod, st = _pfpool_mod(fence_ok=fence_ok)
        st["order"] = holder["order"]  # one shared protocol: fence/remove/drop land in ONE list, order-comparable
        _install(monkeypatch, "flliper.srt.formhp_pfpool", pmod)
    saver = Saver(fail_after=fail_after, fail_bases=fail_bases)
    arena = ke.ArenaRows([ke._RowTensor(0, "w13", BASE, V.RowTensorGeom("L0.w13", ROWS, ROWS, RB, ROWS * RB), True)],
                         ROWS, GRAN, saver)
    # the boot mapping: rows_on as one saver call (relattice does this in the real world)
    base_ms = arena._allocs[0][2]
    saver.set_spans(BASE, arena._plan(arena._allocs[0][1], base_ms, ROWS), True)
    saver.calls.clear()
    saver.created = 0
    return arena, saver, holder, st


# -- (a) alias off: exactly today's plans ------------------------------------------------------------------------------
def test_alias_off_set_spans_sees_exactly_the_plain_plans(monkeypatch):
    arena, saver, holder, _st = _mk(monkeypatch, on=False)
    assert arena.set_rows(3) == 0
    plan3 = arena._plan(ROWS * RB, arena._allocs[0][2], 3)
    assert saver.calls == [(BASE, plan3)]                     # identical tuples, no UNION
    assert holder["order"] == []                              # the alias was never touched
    assert arena.alias_held_bytes() == 0


# -- (b) lend with a budget: plan UNION hold, budget-bounded, registered once ----------------------------------------------
def test_lend_holds_the_pool_cells_and_registers_the_exact_added_ranges(monkeypatch):
    arena, saver, holder, st = _mk(monkeypatch)
    arena.alias_budget = 250                                  # the room the pass pool needs (less than the gone bytes)
    assert arena.set_rows(3) == 0
    # plan(3) = cells (0,100),(100,200),(200,300); the hold joins as ONE fused area (the last one cut to whole granules)
    assert saver.calls == [(BASE, ((0, 100), (100, 200), (200, 300), (300, 500)))]
    # held cells the old plan already mapped keep their handles: the saver created nothing, cells below 500 all survive
    assert saver.created == 0
    assert sorted(saver.cells[BASE]) == [(0, 100), (100, 200), (200, 300), (300, 400), (400, 500)]
    # Alias.add gets exactly the held area, absolute
    assert holder["added"] == [[(BASE + 300, 200)]]
    # P3: after the registration the plain kept pools that only held the OLD shape go
    assert st["drops"] == ["alias-lend"]
    # budget bound: never more held bytes than alias_budget, and within one granule below it
    held = arena.alias_held_bytes()
    assert held <= 250 and held + GRAN > 250
    assert arena._alias_hold == {BASE: ((300, 500),)}         # ONE contiguous held area, not per-cell fragments


# -- A6: a gone area below the alias' largest single request is NOT held --------------------------------------------------
def test_lend_skips_gone_areas_below_the_alias_floor(monkeypatch):
    mod, holder = _alias_mod()
    _install(monkeypatch, "flliper.srt.formhp_room_alias", mod)
    holder["maxreq"] = 500                                    # the largest SINGLE request the alias ever saw
    saver = Saver()
    arena = ke.ArenaRows([ke._RowTensor(0, "w13", 0x1000, V.RowTensorGeom("L0.w13", ROWS, ROWS, RB, ROWS * RB), True),
                          ke._RowTensor(1, "w13", 0x2000, V.RowTensorGeom("L1.w13", ROWS, ROWS, 400, ROWS * 400), True)],
                         ROWS, GRAN, saver)
    arena.alias_budget = 6000
    assert arena.set_rows(3) == 0
    # layer 0's gone area is 300 B (< the floor): it goes per Unmap like today; layer 1's 1200 B >= floor stays held
    assert arena._alias_hold == {0x2000: ((1200, 2400),)}
    assert holder["added"] == [[(0x2000 + 1200, 1200)]]
    plans = dict(saver.calls)
    assert plans[0x1000] == arena._plan(ROWS * RB, arena._allocs[0][2], 3)     # small area: plain level plan, no UNION
    assert plans[0x2000][-1] == (1200, 2400)                                  # held area rides along, fused


# -- (c) give-back: fence BEFORE remove, the covering plan makes NO fresh cell; the hold empties -----------------------------
def test_give_back_after_quiesce_reuses_every_handle_and_empties_the_hold(monkeypatch):
    arena, saver, holder, st = _mk(monkeypatch)
    arena.alias_budget = ROWS * RB                            # generous: the whole gone tail stays held
    assert arena.set_rows(3) == 0
    assert arena.alias_held_bytes() == 300 and saver.created == 0
    before = dict(saver.cells[BASE])
    assert arena.alias_quiesce(6) == 0                        # scheduler-thread step before the map-up
    assert st["order"][-2:] == ["remove", "fence"]            # B7 (review 1112): remove first, fence second -- a pass starting between them lands in the returning cells, not past the census
    assert holder["removed"] == [[(BASE + 300, 300)]]         # one contiguous returning area (not per-cell fragments)
    assert arena.alias_return_blocked() is False
    assert arena.set_rows(6) == 0
    # Plan(6) covers every held cell: every extent keeps its handle -- the saver made no fresh cell at all
    assert saver.created == 0 and sorted(saver.cells[BASE]) == sorted(before)
    for ext, hid in before.items():
        assert saver.cells[BASE][ext] == hid                  # handle identity for every kept cell
    assert holder["added"][-1] == [(BASE + 300, 300)]         # the lend's area, untouched by the give-back
    assert arena.alias_held_bytes() == 0 and arena._alias_hold == {}


# -- (d) coherence pin + PARTIAL return + epoch latch (B5) ---------------------------------------------------------------
def test_partial_return_refuses_without_quiesce_and_names_pieces(monkeypatch):
    arena, saver, holder, st = _mk(monkeypatch)
    arena.alias_budget = ROWS * RB
    assert arena.set_rows(3) == 0                             # hold: the fused area ((300,600))
    n_before = len(saver.calls)
    # level 4's plan covers part of the held area again: a hold change -- refuse WITHOUT quiesce
    assert arena.apply_plans(4) == ke.ROOM_REFUSED_RC
    assert len(saver.calls) == n_before                       # NO set_spans happened
    assert arena._alias_refused is True
    # with quiesce: the rest ((400,600)) stays held, the returning piece leaves through remove -- contiguous pieces
    assert arena.alias_quiesce(4) == 0
    assert holder["removed"] == [[(BASE + 300, 100)]]         # Plan(4) ends at 400: the piece (300,400) comes back
    assert arena._alias_refused is False
    assert arena.set_rows(4) == 0
    assert saver.calls[-1] == (BASE, ((0, 100), (100, 200), (200, 300), (300, 400), (400, 600)))
    assert arena._alias_hold == {BASE: ((400, 600),)}         # one contiguous rest stays held
    assert arena.alias_held_bytes() == 200


def test_busy_alias_latches_the_epoch_and_refuses_without_rechecking(monkeypatch):
    arena, saver, holder, st = _mk(monkeypatch, busy=True)
    arena.alias_budget = ROWS * RB
    holder["busy"] = True
    assert arena.set_rows(3) == 0                             # the lend's add still works while busy (add never blocks)
    assert arena.alias_quiesce(6) == ke.ROOM_REFUSED_RC       # EBUSY from remove
    assert arena.alias_return_blocked() is True
    n_order = len(st["order"])                     # shared protocol list
    # the second ask: SAME epoch -> refused AT ONCE, without one more allocator / pool call (no per-decision re-census)
    assert arena.alias_quiesce(6) == ke.ROOM_REFUSED_RC
    assert len(st["order"]) == n_order
    assert arena.alias_held_bytes() == 300                    # nothing half-changed while busy
    holder["busy"] = False                                    # the pool side's event: a block left the held cells
    pkg_name = sys.modules["flliper.srt.formhp_room_alias"]
    pkg_name.note_event("holder frei")
    assert arena.alias_return_blocked() is False              # epoch moved: the next try goes through
    assert arena.alias_quiesce(6) == 0
    assert holder["removed"] == [[(BASE + 300, 300)]]         # the fused returning area, one piece


# -- (e) alias_abort puts the returned ranges back ---------------------------------------------------------------------
def test_alias_abort_re_registers_after_a_failed_map_up(monkeypatch):
    arena, saver, holder, st = _mk(monkeypatch, fail_after=1)  # the lend's call passes, the map-up's first call fails
    arena.alias_budget = ROWS * RB
    assert arena.set_rows(3) == 0
    arena.alias_budget = 7                                    # a stale budget must not survive the abort
    assert arena.alias_quiesce(6) == 0
    assert arena.set_rows(6) != 0
    assert holder["added"][-1] == [(BASE + 300, 300)]         # the dropped area registered again (one contiguous piece)
    assert arena.alias_held_bytes() == 300                    # the OLD hold is back
    assert arena._alias_hold == {BASE: ((300, 600),)}
    assert arena._alias_prep is None and arena.alias_budget == 0


# -- (f) alias_release fences, removes, and frees whole held ranges (highest address first) -------------------------------
def test_alias_release_unmaps_and_unregisters_the_released_cells(monkeypatch):
    arena, saver, holder, st = _mk(monkeypatch)
    arena.alias_budget = ROWS * RB
    assert arena.set_rows(3) == 0
    n_before = len(saver.calls)
    assert arena.alias_release(300) == 300
    assert holder["removed"][-1] == [(BASE + 300, 300)]       # the whole held area, from the back
    assert arena.alias_held_bytes() == 0
    # the touched allocation goes back to the plain level plan -- the held cells are gone per Unmap
    assert saver.calls[-1] == (BASE, arena._plan(ROWS * RB, arena._allocs[0][2], 3))
    assert len(saver.calls) == n_before + 1


def test_alias_release_credits_only_the_allocations_whose_remap_landed(monkeypatch):
    # two allocations (B7/A1 fixture): the saver of base 0x2000 refuses the re-map (rc=2)
    mod, holder = _alias_mod()
    _install(monkeypatch, "flliper.srt.formhp_room_alias", mod)
    saver = Saver(fail_bases={0x2000})
    arena = ke.ArenaRows([ke._RowTensor(l, "w13", 0x1000 * (l + 1), V.RowTensorGeom(f"L{l}.w13", ROWS, ROWS, RB, ROWS * RB), True)
                          for l in range(2)], ROWS, GRAN, saver)
    arena.rows_on = 3
    arena._alias_hold = {0x1000: ((300, 600),), 0x2000: ((300, 600),)}
    assert arena.alias_release(600) == 300                    # only the allocation whose set_spans returned 0 is credited
    assert arena._alias_hold == {0x2000: ((300, 600),)}       # the refused one keeps its hold
    # B6 (review 1112): rc=2 is a CUresult -- it arrives AFTER partial unmapping, so the ranges are NOT re-registered
    # (a re-add would hand out blocks in unmapped VA); only a NEGATIVE plan rc re-registers. Named gebrochen, hold stands.
    assert holder["added"] == []


# -- (g) the room credit counts released hold bytes -- and waits out a map-up (B1) ---------------------------------------
def test_room_credit_counts_released_hold_bytes(monkeypatch):
    arena, saver, holder, st = _mk(monkeypatch)
    arena.alias_budget = ROWS * RB
    assert arena.set_rows(3) == 0                             # hold = cells 3..5 = 300 bytes
    ex = types.SimpleNamespace(arena=arena, counters={}, mapup_busy=lambda: None, _mapup=None)
    # take 350: 300 held bytes release RIGHT AWAY (real driver room); the rest 50 runs through the pool arithmetic as today
    credit = int(ke.HostKvElastic._room_credit_phys(ex, 350, 4096, 1))
    assert arena.alias_held_bytes() == 0
    assert credit >= 300                                      # the held bytes are credit at once
    monkeypatch.setattr(ke, "roomalias_on", lambda: False)    # alias off: exactly today's arithmetic on the WHOLE take
    arena._alias_hold = {BASE: ((300, 600),)}
    credit_off = int(ke.HostKvElastic._room_credit_phys(ex, 350, 4096, 1))
    assert credit_off >= 50                                   # only the pool arithmetic for the whole take


def test_room_credit_skips_the_release_beside_a_map_up(monkeypatch):
    arena, saver, holder, st = _mk(monkeypatch)
    arena.alias_budget = ROWS * RB
    assert arena.set_rows(3) == 0
    n_calls = len(saver.calls)
    ex = types.SimpleNamespace(arena=arena, counters={}, _mapup="runs on the map thread")   # A7: the credit reads _mapup directly
    # B1: the credit runs BEFORE _grow's mapup_busy check -- with a map-up in flight the hold must NOT touch the saver
    credit = int(ke.HostKvElastic._room_credit_phys(ex, 350, 4096, 1))
    assert len(saver.calls) == n_calls                        # no alias_release set_spans beside the map thread
    assert holder["removed"] == [] and arena.alias_held_bytes() == 300   # hold and registration unchanged
    assert credit >= 0                                        # only the pool arithmetic of the whole take decided


# -- (h) _grow: alias_budget only for a "room" why, set before set_rows, zero after ---------------------------------------
def _ex_world():
    """The fake-card world of test_formhp_kv_elastic_1026 (the same loader the unmapfix / handback tests use)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "roomalias_helpers_1111", os.path.join(os.path.dirname(__file__), "test_formhp_kv_elastic_1026.py"))
    h = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(h)
    return h


def test_grow_sets_alias_budget_only_for_room_and_clears_it(monkeypatch):
    mod, holder = _alias_mod()
    _install(monkeypatch, "flliper.srt.formhp_room_alias", mod)
    w = _ex_world()._world()
    seen = []
    orig = w.ex.arena.set_rows

    def spy(k):
        seen.append(int(w.ex.arena.alias_budget))
        return orig(k)

    monkeypatch.setattr(w.ex.arena, "set_rows", spy)
    # why="stage": no room need -> no hold budget, today's plans
    w.ex.grow(7000)
    assert seen and seen[-1] == 0 and w.ex.arena.alias_budget == 0
    # why="room" with an open transient: budget = transient - held, and ZERO after the call (also on errors)
    w2 = _ex_world()._world()
    seen2 = []
    orig2 = w2.ex.arena.set_rows

    def spy2(k):
        seen2.append((int(w2.ex.arena.alias_budget), int(w2.ex.arena.alias_held_bytes())))
        return orig2(k)

    w2.ex.arena.set_rows = spy2
    w2.ex.transient = 600
    w2.ex.grow(w2.ex.tokens, why="room")                      # the stage stands; only the room is paid (as set_seat_hold grows)
    assert seen2 and seen2[-1][0] == 600                      # transient minus nothing held yet
    assert w2.ex.arena.alias_budget == 0                      # zeroed after set_rows
    assert w2.ex.arena.alias_held_bytes() == 600              # both layers' gone bytes were held
    assert holder["added"][-1] == [(0x1000 + 300, 300), (0x2000 + 300, 300)]    # one fused area per allocation


def test_seat_hold_grow_never_sets_the_budget(monkeypatch):
    mod, holder = _alias_mod()
    _install(monkeypatch, "flliper.srt.formhp_room_alias", mod)
    w = _ex_world()._world()
    seen = []
    orig = w.ex.arena.set_rows

    def spy(k):
        seen.append(int(w.ex.arena.alias_budget))
        return orig(k)

    monkeypatch.setattr(w.ex.arena, "set_rows", spy)
    w.ex.transient = 600
    w.ex.grow(w.ex.tokens, why="seat-hold")                   # the stage stands; the hold pays like a room lend
    assert seen and seen[-1] == 0 and w.ex.arena.alias_budget == 0   # a seat-hold why never sets the budget
    assert w.ex.arena.alias_held_bytes() == 0


# -- give_back_fit (formhp-roomalias-1111 C): held rows return for free even at budget <= 0 ------------------------------
def test_give_back_fit_returns_held_rows_at_zero_budget(monkeypatch):
    mod, holder = _alias_mod()
    _install(monkeypatch, "flliper.srt.formhp_room_alias", mod)
    w = _ex_world()._world()
    w.ex.set_transient(600)                                   # lend 600: rows 6 -> 3, the pass-pool hold keeps rows 3..5 (600 B)
    assert w.ex.k == 3 and w.ex.arena.alias_held_bytes() == 600
    # budget 0 WITHOUT the alias would stop at held; with the hold every returning row is already mapped -> all of it fits
    assert w.ex.give_back_fit(0, 0) == 0                      # the full give-back, not ``held`` -- no return pile-up
    # more rows than held: only the held part is free -- the rest of the way back needs budget (budget 0 stops at the hold's end)
    arena = w.ex.arena
    arena._alias_hold = {0x1000: ((300, 400), (400, 500)), 0x2000: ((300, 400), (400, 500))}   # held 400 B
    assert arena.alias_held_bytes() == 400
    assert w.ex.give_back_fit(0, 0) == 200                    # rows up to level 5 come back for free; the last row costs 200 B
    # memo: a changed hold gives a NEW answer with the same inputs (the hold sits in the memo key -- no stale hit)
    arena._alias_hold = {0x1000: ((300, 400), (400, 500), (500, 600)), 0x2000: ((300, 400), (400, 500), (500, 600))}
    assert w.ex.give_back_fit(0, 0) == 0                      # not the stale 200 from the smaller hold


def test_give_back_fit_without_alias_holds_at_zero_budget(monkeypatch):
    mod, holder = _alias_mod(on=False)
    _install(monkeypatch, "flliper.srt.formhp_room_alias", mod)
    w = _ex_world()._world()
    w.ex.set_transient(600)                                   # the old lend path: rows 6 -> 3, nothing held
    assert w.ex.arena.alias_held_bytes() == 0
    assert w.ex.give_back_fit(0, 0) == 600                    # today's answer unchanged: budget <= 0 -> held
    assert w.ex.__dict__.get("_gbf_memo") is not None         # and the refusal memo as before


# -- B7(2): the partial map-up sizes itself with the returning hold bytes counted as free --------------------------------
def _gbf_ns(arena, k):
    return types.SimpleNamespace(arena=arena, k=k)


def test_refused_mapup_partial_counts_returning_hold_bytes_as_free(monkeypatch):
    arena, saver, holder, st = _mk(monkeypatch)
    arena.rows_on = 3                                         # the lent level, held cells 3..5
    arena._alias_hold = {BASE: ((300, 400), (400, 500), (500, 600))}
    MIB = 1 << 20
    line = MIB                                                # the judgeable floor; allowed = exactly 100 B above it
    free = line + int(ke.MAPUP_PARTIAL_MARGIN_MIB) * MIB + 100
    spans = types.SimpleNamespace(_driver_free=lambda: int(free), _room_line_bytes=lambda: (int(line),),
                                  _release_kept_pass_pool=lambda need: 0, room_check_failed=0)
    arena.spans = spans
    ns = _gbf_ns(arena, 3)
    m = {"k_to": ROWS, "ceiling_from": None}
    part = ke.HostKvElastic._refused_mapup_partial(ns, m)
    assert part is not None and part[0] == 5                  # level 5 costs NOTHING beyond the returning hold bytes
    monkeypatch.setattr(ke, "roomalias_on", lambda: False)
    part_off = ke.HostKvElastic._refused_mapup_partial(ns, m)
    assert part_off is not None and part_off[0] == 4          # today: only the row that fits the bare budget pays back


def test_partial_resubmission_quiets_for_its_own_size(monkeypatch):
    arena, saver, holder, st = _mk(monkeypatch)
    arena.rows_on = 3
    arena._alias_hold = {BASE: ((300, 400), (400, 500), (500, 600))}
    seen = []
    fut = concurrent.futures.Future()
    fut.set_result((ke.ROOM_REFUSED_RC, 1.0, 1.0))
    ch = types.SimpleNamespace(direction="shrink", arena_mib=0.0, parts={}, note="", ms=0.0)
    ns = types.SimpleNamespace(
        arena=arena, k=3, kv=None, gdn=None, tokens=1000, store=None, transient=0, room_owed=False,
        counters={"mapup_refused": 0}, surplus={"refused": 0, "refused_on_map": 0},
        _k_cache=types.SimpleNamespace(clear=lambda: None), _ceil_retry=0, _rcf_seen=0, _pipe=None,
        mapup_busy=lambda: None, want_fill=lambda *_: None, fill_free=lambda: None, _done=lambda *_: None,
        _fill_settle=lambda *_: None, _ahead_line=lambda *_: None, _mapup_want_fill=lambda *_a: None,
        _shrink_mapup_async=lambda toks, kk, *a: seen.append((int(toks), int(kk))),
        _refused_mapup_partial=lambda m: (5, 1, 1, 0.0))
    ns._mapup = {"k_to": ROWS, "tokens_to": 1000, "fut": fut, "t_submit": 0.0, "ch": ch, "a0": 300, "pipe": None,
                 "ceiling_from": None}
    got = ke.HostKvElastic.mapup_finish(ns, fill=False)
    assert got is None and seen == [(1000, 5)]                # the retry went out for the PARTIAL level
    assert arena._alias_prep is not None and int(arena._alias_prep[0]) == 5   # ... and it QUIETED for that level first
    assert holder["removed"] == [[(BASE + 300, 200)]]                         # level 5's plan covers the area (300,500) again


# -- A2: an exception between the prepared quiesce and the apply drops the preparation -----------------------------------
def test_shrink_exception_after_quiesce_drops_the_preparation(monkeypatch):
    arena, saver, holder, st = _mk(monkeypatch)
    arena.rows_on = 3
    arena._alias_hold = {BASE: ((300, 400), (400, 500), (500, 600))}

    def boom(k):
        raise RuntimeError("the map thread died")

    arena.set_rows = boom
    ns = types.SimpleNamespace(
        arena=arena, k=3, kv=None, gdn=None, tokens=1000, boot_tokens=1000, transient=0, counters={},
        store=None, mapup_busy=lambda: None, ahead_stop=lambda why: "", k_for=lambda toks, gt=None: ROWS,
        _fill_settle=lambda *_a, **_k: None, _shrink_unmaps=lambda *_a: False, sync=lambda: None,
        _mapup_async_ok=lambda: False)
    with pytest.raises(RuntimeError, match="the map thread died"):
        ke.HostKvElastic.shrink(ns, 1000)
    assert arena._alias_prep is None                          # the stale preparation is gone
    assert arena.alias_held_bytes() == 300                    # the OLD hold stands again
    assert holder["added"][-1] == [(BASE + 300, 300)]   # re-registered as one contiguous area


# -- formhp-aliaslevel-1117: the hold covers the LOWEST lent levels of ALL allocations (a give-back returns them without driver room) ----
def _two(monkeypatch):
    mod, holder = _alias_mod()
    _install(monkeypatch, "flliper.srt.formhp_room_alias", mod)
    saver = Saver()
    arena = ke.ArenaRows([ke._RowTensor(0, "w13", 0x1000, V.RowTensorGeom("L0.w13", ROWS, ROWS, RB, ROWS * RB), True),
                          ke._RowTensor(1, "w13", 0x2000, V.RowTensorGeom("L1.w13", ROWS, ROWS, RB, ROWS * RB), True)],
                         ROWS, GRAN, saver)
    return arena, holder


def test_hold_by_level_takes_the_lowest_levels_of_every_allocation(monkeypatch):
    arena, holder = _two(monkeypatch)
    arena.alias_budget = 400                                  # half of the 800 gone bytes (rows 2..5 of two layers)
    assert arena.set_rows(2) == 0
    assert arena._alias_hold == {0x1000: ((200, 400),), 0x2000: ((200, 400),)}   # levels 3 and 4 of BOTH layers
    assert sorted(holder["added"][0]) == [(0x1000 + 200, 200), (0x2000 + 200, 200)]
    assert ke.ALIAS_LEVEL["levels"] >= 2


def test_hold_by_level_switch_off_is_the_allocation_order(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ALIAS_HOLD_BY_LEVEL", "0")
    arena, holder = _two(monkeypatch)
    arena.alias_budget = 400
    assert arena.set_rows(2) == 0
    assert arena._alias_hold == {0x1000: ((200, 600),)}                     # the whole gone area of the first allocation only


def test_hold_by_level_returns_the_held_levels_at_no_cost(monkeypatch):
    arena, holder = _two(monkeypatch)
    arena.alias_budget = 400
    arena.set_rows(2)
    # the plan of level 4 lies wholly in the old plan + hold: returning to level 4 costs no driver byte
    back = arena.alias_returning_bytes(4)
    need = sum(int(hi) - int(lo) for b, size, ms in arena._allocs for lo, hi in ke._ra_minus(arena._plan(size, ms, 4), arena._plan(size, ms, 2)))
    assert back == need == 400


def test_177d_alias_release_skip_busy_keeps_only_the_ranges_a_live_block_cuts(monkeypatch):
    """Z1C83 (38afad278f) boot 041502: "alias: registered 5926 MiB, live 18-54 MiB in 1 block(s)" and "alias busy: live pool blocks --
    alias_release keeps the hold" for all 5926 MiB at every stage build. With ``skip_busy`` the range the live block cuts stays held, the
    others go; without it the call is the one of before."""
    mod, holder = _alias_mod()
    live = {}
    type(mod.get()).live_in = lambda self, ranges: sum(int(live.get(int(b), 0)) for b, _n in ranges)
    _install(monkeypatch, "flliper.srt.formhp_room_alias", mod)
    saver = Saver()
    arena = ke.ArenaRows([ke._RowTensor(l, "w13", 0x1000 * (l + 1), V.RowTensorGeom(f"L{l}.w13", ROWS, ROWS, RB, ROWS * RB), True)
                          for l in range(2)], ROWS, GRAN, saver)
    arena.rows_on = 3
    arena._alias_hold = {0x1000: ((300, 600),), 0x2000: ((300, 600),)}
    live[0x2000 + 300] = 1                                    # one live block in the second allocation's held range
    assert arena.alias_release(600, skip_busy=True) == 300
    assert holder["removed"][-1] == [(0x1000 + 300, 300)], "only the free range is cut out of the alias"
    assert arena._alias_hold == {0x2000: ((300, 600),)} and arena.alias_held_bytes() == 300
    assert [c[0] for c in saver.calls] == [0x1000], "the allocation whose range is busy is not touched"
    n_rm = holder["order"].count("remove")
    assert arena.alias_release(300, skip_busy=True) == 0      # everything left is busy: no remove, no re-map
    assert holder["order"].count("remove") == n_rm and arena._alias_hold == {0x2000: ((300, 600),)}
    live[0x2000 + 300] = -1                                   # an unreadable census is a busy one
    assert arena.alias_release(300, skip_busy=True) == 0
    live.clear()
    assert arena.alias_release(300, skip_busy=True) == 300 and arena.alias_held_bytes() == 0
    # without the flag: the call of before (the census is not asked)
    arena._alias_hold = {0x1000: ((300, 600),)}
    live[0x1000 + 300] = 1
    assert arena.alias_release(300) == 300


def test_185_a_refused_give_back_releases_what_no_live_block_cuts(monkeypatch):
    """Z1C83: one live block of 54 MiB kept a hold of 5926 MiB, the room came back on paper only, the next request
    stood 300 s in ADMISSION-WEDGE. A give-back refused for a live block gives the ranges NO block cuts to the driver at once; the cut
    range stays held and the give-back asks again at the event, as before. A hold that is busy all over is left alone."""
    mod, holder = _alias_mod()
    live = {}
    cls = type(mod.get())
    cls.live_in = lambda self, ranges: sum(int(live.get(int(b), 0)) for b, _n in ranges)

    def remove(self, ranges):
        holder["order"].append("remove")
        if any(int(live.get(int(b), 0)) for b, _n in ranges):
            return ke.EBUSY
        holder["removed"].append([tuple(r) for r in ranges])
        return 0

    cls.remove = remove
    _install(monkeypatch, "flliper.srt.formhp_room_alias", mod)
    monkeypatch.setattr(ke, "ALIAS_BUSY_RELEASE_MIN", 200)
    monkeypatch.delenv("FLLIPER_FORMHP_ALIAS_BUSY_RELEASE", raising=False)

    def world():
        saver = Saver()
        arena = ke.ArenaRows([ke._RowTensor(l, "w13", 0x1000 * (l + 1), V.RowTensorGeom(f"L{l}.w13", ROWS, ROWS, RB, ROWS * RB), True)
                              for l in range(2)], ROWS, GRAN, saver)
        arena.rows_on = 3
        arena._alias_hold = {0x1000: ((300, 600),), 0x2000: ((300, 600),)}
        return arena, saver

    arena, saver = world()
    live[0x2000 + 300] = 1                                    # ONE live block, in the second allocation's range
    assert arena.alias_quiesce(ROWS) == ke.ROOM_REFUSED_RC    # the give-back itself is refused, as before ...
    assert arena._alias_hold == {0x2000: ((300, 600),)}       # ... but the range no block cuts went to the driver
    assert holder["removed"][-1] == [(0x1000 + 300, 300)] and [c[0] for c in saver.calls] == [0x1000]
    assert arena.alias_return_blocked(), "the cut range waits for the pool's event, as before"
    # busy all over: nothing is released (the event comes)
    arena, saver = world()
    live[0x1000 + 300] = 1
    assert arena.alias_quiesce(ROWS) == ke.ROOM_REFUSED_RC and arena.alias_held_bytes() == 600 and not saver.calls
    # too little outside the cut ranges: left alone
    live.pop(0x1000 + 300)
    monkeypatch.setattr(ke, "ALIAS_BUSY_RELEASE_MIN", 400)
    arena, saver = world()
    assert arena.alias_quiesce(ROWS) == ke.ROOM_REFUSED_RC and arena.alias_held_bytes() == 600 and not saver.calls
    # the switch off: the whole hold waits
    monkeypatch.setattr(ke, "ALIAS_BUSY_RELEASE_MIN", 200)
    monkeypatch.setenv("FLLIPER_FORMHP_ALIAS_BUSY_RELEASE", "0")
    arena, saver = world()
    assert arena.alias_quiesce(ROWS) == ke.ROOM_REFUSED_RC and arena.alias_held_bytes() == 600 and not saver.calls
