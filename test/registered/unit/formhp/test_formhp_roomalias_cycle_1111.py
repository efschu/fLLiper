# SPDX-License-Identifier: Apache-2.0
"""formhp-roomalias-1111 (CPU only): the full lend -> hold -> give-back cycle over the REAL fhra .so allocator.

This file complements test_formhp_roomalias_arena_1111.py (fake alias, plan arithmetic): here the alias is the REAL module and the
C first-fit allocator is the built ``fhra_<hash>.so`` (same build path as test_formhp_roomalias_alloc_1111.py, own cache dir per
test). The fake VA is a big ctypes buffer and the arena's allocation bases are addresses INSIDE it, so every registered range and
every block pointer is a real pointer. Pinned over one walk:
  (1) lend: alias_budget -> set_rows(k_lend) holds the gone cells; alias.total_bytes() == held bytes;
  (2) the pass pool allocates TWO blocks into the held cells (first fit inside the registered ranges) and writes its patterns;
  (3) a live block in a RETURNING cell -> alias_quiesce(k_voll) == ROOM_REFUSED_RC; hold, registration and epoch latch unchanged
      (alias_return_blocked() True, the second ask refuses without touching the allocator);
  (4) fhpr_free ALONE is the event: every returned block bumps fhpr_frees, epoch() rises by itself -> latch opens, quiesce
      passes -- no manual note_event needed on this path;
  (5) set_rows(k_voll): NO fresh cell in the saver (handle identity), hold empty, alias.total_bytes() == 0;
  (6) fill: patterns written into the returned rows read back, and no allocator block lies in them (fhpr_live_in == 0);
  (7) partial return: a LIVE block in a NON-returning cell does NOT block the return of the other cells (remove is piecewise).
The pfpool side stays a small fake (fence_wait True / release / drop_plain_kept_pools); the alias module is the real one.
"""
from __future__ import annotations

import ctypes
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import pytest  # noqa: E402

import flliper.srt as pkg  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_room_alias as ra  # noqa: E402
from flliper.srt.pdflip import d_seat_vram as V  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="stage-a-test-cpu")

MIB = 1 << 20


@pytest.fixture(autouse=True)
def _first_fit(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_ALIAS_TOPDOWN", "0")   # formhp-alias-busy-1112: this file pins the FIRST-FIT-from-the-bottom placement (the bisect form); the top-down default is in test_formhp_alias_busy_1112
RB = MIB          # bytes per row -- everything on the C side's 512 grid stays exact
ROWS = 6


class Saver:
    """tms set_spans(now=1): extents wholly inside the new plan keep their handle; gaps map fresh (created counted)."""

    def __init__(self):
        self.calls = []
        self.cells = {}
        self.created = 0

    def set_spans(self, ptr, spans, now):
        ptr = int(ptr)
        rs = [(int(a), int(b)) for a, b in spans]
        self.calls.append((ptr, tuple(rs)))
        old = dict(self.cells.get(ptr, {}))
        keep = {e: h for e, h in old.items() if any(a <= e[0] and e[1] <= b for a, b in rs)}
        new = dict(keep)
        cov = sorted(keep)
        for a, b in rs:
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


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Real alias singleton over a ctypes buffer + an ArenaRows of two 6 MiB allocations inside it."""
    ra.reset_for_tests()
    path, how = ra.build_allocator(str(tmp_path))
    assert path is not None, how
    alias = ra.RoomAlias(path)
    ra._SINGLETON["obj"] = alias                      # the process singleton the arena's _ra_handle() reads
    buf = ctypes.create_string_buffer(20 * MIB)
    raw = ctypes.cast(buf, ctypes.c_void_p).value
    a0 = (raw + 511) & ~511                           # the C grid: every range start aligned to 512
    bases = [a0, a0 + 8 * MIB]
    # the pfpool side as a small fake (the module's release/fence/drop are all the arena calls)
    pmod = types.ModuleType("flliper.srt.formhp_pfpool")
    pmod.fence_wait = lambda timeout_s=5.0: True
    pmod.release = lambda why: 0
    pmod.drop_plain_kept_pools = lambda why: 0
    pmod.kept_free_bytes = lambda: 0
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_pfpool", pmod)
    monkeypatch.setattr(pkg, "formhp_pfpool", pmod, raising=False)
    saver = Saver()
    tensors = [ke._RowTensor(l, "w13", bases[l], V.RowTensorGeom(f"L{l}.w13", ROWS, ROWS, RB, ROWS * RB), True)
               for l in range(2)]
    arena = ke.ArenaRows(tensors, ROWS, RB, saver)
    for t, b in zip(tensors, bases):                  # the boot mapping at rows_on
        saver.set_spans(b, arena._plan(ROWS * RB, [t], ROWS), True)
    saver.calls.clear()
    saver.created = 0
    yield types.SimpleNamespace(buf=buf, raw=raw, a0=a0, bases=bases, arena=arena, saver=saver, alias=alias)
    ra.reset_for_tests()


def _held_area(w):
    """The held cells: rows 3..5 of every allocation (absolute)."""
    return [(b + 3 * RB, 3 * RB) for b in w.bases]


def test_full_cycle_lend_alloc_busy_latch_give_back_and_fill(world):
    a, arena = world.alias, world.arena
    # (1) lend: the pass pool's room stays mapped over the plan
    arena.alias_budget = 6 * MIB                       # both allocations' gone bytes (3 MiB each)
    assert arena.set_rows(3) == 0                      # rows 6 -> 3
    assert arena.alias_held_bytes() == 6 * MIB         # held: rows 3..5 of BOTH allocations
    assert a.total_bytes() == 6 * MIB                  # the registration follows the hold one-for-one
    assert arena._alias_hold == {world.bases[0]: ((3 * RB, 6 * RB),), world.bases[1]: ((3 * RB, 6 * RB),)}
    # (2) the pass pool allocates INTO the held cells: two blocks, patterns written
    p1 = a.lib.fhpr_malloc(1 * MIB, 0, None)
    p2 = a.lib.fhpr_malloc(2 * MIB, 0, None)
    assert p1 == world.bases[0] + 3 * RB and p2 == world.bases[0] + 4 * RB   # first fit packs the registered ranges
    assert a.live_blocks() == 2 and a.live_bytes() == 3 * MIB
    ctypes.memset(ctypes.c_void_p(p1), 0x5A, 1 * MIB)
    ctypes.memset(ctypes.c_void_p(p2), 0xA5, 2 * MIB)
    # read back through the ABSOLUTE pointers (the buffer slice would start at the unaligned raw base)
    assert ctypes.string_at(p1, 3) == b"\x5a\x5a\x5a"
    assert ctypes.string_at(p2, 3) == b"\xa5\xa5\xa5"
    # (3) a live block stands in a RETURNING cell -> the give-back quiets into EBUSY: refuse, change NOTHING
    assert arena.alias_quiesce(ROWS) == ke.ROOM_REFUSED_RC
    assert arena.alias_return_blocked() is True
    n_calls = len(world.saver.calls)
    assert arena.alias_quiesce(ROWS) == ke.ROOM_REFUSED_RC          # same epoch: refused at once
    assert len(world.saver.calls) == n_calls                        # no allocator work behind the latch
    assert arena.alias_held_bytes() == 6 * MIB and a.total_bytes() == 6 * MIB and a.live_blocks() == 2
    # (4) the pool side frees its blocks -> the RETURN itself is the event (fhpr_frees moves epoch by itself): the latch
    # opens WITHOUT any manual note_event call, the quiesce goes through
    e0 = int(ra.epoch())
    a.lib.fhpr_free(p2, 2 * MIB, 0, None)
    a.lib.fhpr_free(p1, 1 * MIB, 0, None)
    assert a.live_blocks() == 0
    assert int(ra.epoch()) > e0                                   # the two returned blocks moved the epoch by themselves
    assert arena.alias_return_blocked() is False
    assert arena.alias_quiesce(ROWS) == 0
    # (5) set_rows(6): Plan(6) covers every held cell -- no fresh cell, handles identical, hold and registration empty
    before = dict(world.saver.cells[world.bases[0]])
    assert arena.set_rows(ROWS) == 0
    assert world.saver.created == 0                                   # handle identity for every kept cell
    assert dict(world.saver.cells[world.bases[0]]) == before
    assert arena.alias_held_bytes() == 0 and arena._alias_hold == {}
    assert a.total_bytes() == 0
    # (6) fill: experts written into the RETURNED rows read back, and no allocator block lies in them
    for b in world.bases:
        ctypes.memset(ctypes.c_void_p(b + 4 * RB), 0x33, RB)
        got = ctypes.string_at(b + 4 * RB, 4)
        assert got == b"\x33\x33\x33\x33"
    for b in world.bases:
        assert int(a.lib.fhpr_live_in(b + 3 * RB, 3 * RB)) == 0       # the returned rows are plain arena again


def test_partial_return_not_blocked_by_block_in_a_staying_cell(world):
    a, arena = world.alias, world.arena
    arena.alias_budget = 6 * MIB
    assert arena.set_rows(3) == 0
    # blocks on rows 3 and 4; row 3's is freed again -- at level 4 ONLY row 3 returns, row 4 keeps its live block
    pa = a.lib.fhpr_malloc(1 * MIB, 0, None)
    pb = a.lib.fhpr_malloc(1 * MIB, 0, None)
    assert pa == world.bases[0] + 3 * RB and pb == world.bases[0] + 4 * RB     # first fit packs row by row
    a.lib.fhpr_free(pa, 1 * MIB, 0, None)
    assert a.live_blocks() == 1
    assert arena.alias_quiesce(4) == 0                                 # A7/B5: piecewise -- the staying cell's block does not block
    assert arena.alias_return_blocked() is False
    # the REGISTRATION follows the remove at once (piecewise); the hold dict is adopted by the commit inside set_rows
    assert a.total_bytes() == 4 * MIB                                  # registration: only the returning cells left the alias
    assert arena.alias_held_bytes() == 6 * MIB                         # until the commit the OLD hold stands (prep carries the rest)
    assert arena.set_rows(4) == 0
    assert arena.alias_held_bytes() == 4 * MIB                         # rows 4..5 stay held (2 cells x 2 allocations)
    assert arena._alias_hold == {world.bases[0]: ((4 * RB, 6 * RB),), world.bases[1]: ((4 * RB, 6 * RB),)}
    assert int(a.lib.fhpr_live_in(world.bases[0] + 4 * RB, 2 * RB)) == 1   # the staying cell still carries its block
    a.lib.fhpr_free(pb, 1 * MIB, 0, None)
