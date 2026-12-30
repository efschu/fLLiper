# SPDX-License-Identifier: Apache-2.0
"""formhp-lendrows-1102: a layer whose host experts find no CPU row must not stop the whole chunk-room stage (230ak: the lend stood at
11200 MiB, 270 asks refused "layer 0: 2 host expert(s) found no CPU row (standby or free) or no hole below 3", the chunk ran 2816 rows at 1050-1130 tok/s
with no decode running). The layer KEEPS its hosts (floor), the level is re-derived, the other layers pay one level deeper; the refusal names the layer's
row state; FEATURE-EFFECT chunk-room reports lent / asked / refused / idle width. CPU only, the kv-elastic test world."""

from __future__ import annotations

import inspect
import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import test_formhp_kv_elastic_1026 as kt  # noqa: E402
from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402

H, C = kt.H, kt.C


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    # formhp-verein-1111: the CPU tier now GROWS reserve rows before the floor is used (FLLIPER_FORMHP_KV_CPU_ROWS_GROW, default ON); this file pins the FLOOR path that remains
    # when the rows cannot grow, so it runs with the growth off (the growth is pinned by test_formhp_cpurows_grow_1111.py)
    monkeypatch.setenv("FLLIPER_FORMHP_KV_CPU_ROWS_GROW", "0")
    fe.reset_for_tests()
    yield
    fe.reset_for_tests()


def short_world():
    """Two layers, 6 host experts each (slots 0..5), 9 CPU rows each (3 CPU experts + 6 standby copies). Layer 0 lost its standby copies and all but
    one free row: its three victims at the 3-slot level find ONE row (2 short); the arena's byte arithmetic honours the layers' floors (``freed``)."""
    w = kt._world()
    w.ex.holder[0] = {}                                  # layer 0: no standby copy (experts the cascade brought up)
    w.store.cpu[0] = w.store.cpu[0][:4]                  # rows 0..2 hold the CPU experts 9..11, row 3 is the only free one
    rb = 100
    ar = w.ex.arena
    ar.freed = lambda k: sum((6 - ar.rows_of(l, k)) * rb for l in range(w.L))
    w.arena = ar
    return w


def settle(w, k):
    """What the real grow/shrink does before ``arena.set_rows(k)`` takes rows away (``HostKvElastic._grow``: ``apply_cells`` + sync, then the unmap): every host
    expert of the mirror that would sit at or above its layer's row bound ``rows_of(l, k)`` (the PENDING floors count there, as in the arena) leaves for the CPU
    tier, onto the standby row the test world holds for it, in the device map and the mirror alike. The UNMAP-GUARD stays installed in every test of this
    file: a bare ``set_rows`` on hosts that still sit above the bound is refused (``test_the_unmap_guard_stays_live_...``), exactly the danger it exists for."""
    ar, cells = w.ex.arena, []
    for l in range(w.L):
        bound = int(ar.rows_of(l, k))
        for e in np.nonzero((w.mirror.tier_of[l] == H) & (w.mirror.slot_of[l] >= bound))[0].tolist():
            cells.append((l, int(e), C, -1, 3 + int(e)))
    if cells:
        w.ex._apply_cells(np.asarray(cells, np.int32).reshape(-1, 5))
        w.ex.sync()
    return len(cells)


# ---------------------------------------------------------------------------------------------------------------- the plan names its state
def test_the_plan_names_the_layers_row_state():
    tier, slot, row, _ = kt._layer()
    p = ke.plan_layer_shrink(tier, slot, row, np.zeros(12), 3, {}, n_rows=4, max_convert=1 << 30)
    assert len(p.demote) == 1 and p.diag["drop"] - len(p.demote) == 2 and p.diag == {"host": 6, "drop": 3, "k": 3, "standby": 0, "free": 1, "rows": 4, "ref": 3, "prot": 0, "budget": 1 << 30, "unacc": 0}
    txt = ke._row_diag(p.diag)
    assert "free CPU rows 1 of 4 rows" in txt and "asked to drop 3 to 3" in txt
    assert "unaccounted rows 0 (0: structural CPU-row capacity, the floor is legitimate)" in txt


def test_unaccounted_rows_name_a_leak_the_floor_would_hide():
    """Review 78 (4): row 4 is held by a host expert's holder entry WITHOUT bytes (an open write window / an unfilled row): no CPU expert references it, it is
    not free, it is no usable standby, no swap job holds it -- rows 5 of 5, 4 accounted, 1 unaccounted."""
    tier, slot, row, _ = kt._layer()
    p = ke.plan_layer_shrink(tier, slot, row, np.zeros(12), 3, {4: 0}, n_rows=5, max_convert=1 << 30, has_bytes=lambda r: int(r) != 4)
    assert p.diag["rows"] == 5 and p.diag["unacc"] == 1, p.diag
    assert "unaccounted rows 1 (> 0: a LEAK of CPU rows -- the floor hides it)" in ke._row_diag(p.diag)


# ---------------------------------------------------------------------------------------------------------------- the floor
def test_arena_floor_holds_the_rows_and_the_bytes_follow():
    w = kt._world()
    ar = w.ex.arena
    assert [ar.rows_of(0, k) for k in (6, 4, 2)] == [6, 4, 2]
    ar.set_floor(0, 5)
    assert [ar.rows_of(0, k) for k in (6, 4, 2)] == [6, 5, 5] and ar.rows_of(1, 2) == 2 and ar.floors() == {0: 5}
    ar.set_floor(0, 3)                                   # a floor only rises within one change
    assert ar.floor_of(0) == 5
    ar.set_pending_floors({})
    assert ar.rows_of(0, 2) == 2 and ar.floors() == {}


def test_a_short_layer_keeps_its_hosts_and_the_stage_still_lands_one_level_deeper():
    """RED before: ElasticRefused "layer 0: 2 host expert(s) found no CPU row" and nothing landed. Now: layer 0 keeps 5 rows (it demotes the 1 it can),
    the byte difference is paid by layer 1 one level deeper (k 3 -> 1: 600 B = 100 + 500)."""
    w = short_world()
    ch = w.ex.grow(7000)
    assert (ch.k_from, ch.k_to) == (6, 1), (ch.k_from, ch.k_to)
    assert w.ex.arena.floors() == {0: 5} and w.ex.arena.floors_applied() == {0: 5} and w.ex.arena.rows_of(0, 1) == 5 and w.ex.arena.rows_of(1, 1) == 1
    assert w.ex.counters.get("layer_floor") == 1 and not w.ex.counters.get("lend_rows_short")
    tiers0 = w.live.tier_of[0].numpy()
    tiers1 = w.live.tier_of[1].numpy()
    assert int((tiers0 == H).sum()) == 5 and int((tiers1 == H).sum()) == 1                      # the floored layer kept 5 hosts, layer 1 gave 5 away
    kt._host_bytes_match(w)                                                                      # every expert's bytes are where its tier says


def test_without_the_floor_the_stage_is_refused_and_the_refusal_names_the_layer_state(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_LAYER_FLOOR", "0")
    w = short_world()
    with pytest.raises(ke.ElasticRefused) as ei:
        w.ex.grow(7000)
    msg = str(ei.value)
    assert "layer 0: 2 host expert(s) found no CPU row" in msg and "layer state host 6, asked to drop 3 to 3" in msg and "free CPU rows 1 of 4 rows" in msg
    assert w.ex.counters.get("lend_rows_short") == 1 and w.ex.arena.floors() == {}


def test_a_refused_grow_keeps_no_floor_it_set(monkeypatch):
    w = short_world()
    w.ex.max_cells = 1                                   # the plan passes (with the floor), the control record is too small: refused after the floor was set
    with pytest.raises(ke.ElasticRefused, match="exceed one control record"):
        w.ex.grow(7000)
    assert w.ex.arena.floors() == {} and w.ex.arena.floors_applied() == {} and w.ex.k == 6   # the level arithmetic is the one it was before


def test_every_layer_short_the_floor_cannot_pay_the_stage_and_is_refused_as_unpayable():
    """Both layers short: the floors keep the layers' hosts, the arena has nothing left to free at that need -> the named unpayable refusal, floors rolled back."""
    w = short_world()
    w.ex.holder[1] = {}
    w.store.cpu[1] = w.store.cpu[1][:4]
    with pytest.raises((ke.ElasticUnpayable, ke.ElasticRefused)) as ei:
        w.ex.grow(7000)
    assert "found no CPU row" in str(ei.value) and w.ex.arena.floors() == {}


# ---------------------------------------------------------------------------------------------------------------- review 78: mapping and arithmetic never diverge
class FailingSpans(kt.FakeSpans):
    """``set_spans`` fails (rc 5) on its ``fail_on``-th call (1-based); the rest succeed."""

    def __init__(self, fail_on=0):
        super().__init__()
        self.fail_on = fail_on

    def set_spans(self, ptr, spans, now):
        n = len(self.calls) + 1
        self.calls.append((int(ptr), tuple(spans)))
        return 5 if n == self.fail_on else 0


def test_pending_floors_do_not_touch_the_arithmetic_of_the_rows_mapped_now_and_become_applied_only_in_set_rows():
    w = kt._world()
    ar = w.ex.arena
    settle(w, 3)                                                         # the grow moves the hosts of the tail away before the unmap
    assert ar.set_rows(3) == 0 and ar.rows_on == 3
    ar.set_floor(0, 5)                                                 # pending: the pages did not move
    assert ar.rows_of(0, 3) == 3 and ar.mapped(3) == ar.mapped(3) and ar.floors_applied() == {} and ar.floors() == {0: 5}
    assert ar.rows_of(0, 2) == 5 and ar.rows_of(1, 2) == 2             # any other level maps with the pending floors
    settle(w, 2)
    assert ar.set_rows(2) == 0 and ar.floors_applied() == {0: 5} and ar.rows_of(0, 2) == 5      # now the pages are floored: applied, with rows_on


def test_a_set_rows_that_fails_rolls_back_to_the_rows_mapped_before_not_to_the_new_floor():
    """(b) RED with one floor dict: the rollback planned ``rows_on`` with the NEW floor (layer 0 back to 5 rows although it was mapped at 3)."""
    w = kt._world()
    ar = w.ex.arena
    ar.spans = FailingSpans(fail_on=0)
    settle(w, 3)
    assert ar.set_rows(3) == 0
    first = {base: spans for base, spans in ar.spans.calls}                  # the mapping at level 3, per allocation
    ar.set_floor(0, 5)
    ar.spans.calls.clear()
    ar.spans.fail_on = 2                                                      # layer 1's allocation fails after layer 0's was re-mapped
    settle(w, 2)                                                              # the hosts left before the unmap, as in the real path; the MAP then fails
    assert ar.set_rows(2) == 5
    base0 = sorted(first)[0]
    rolled = [spans for base, spans in ar.spans.calls if base == base0][-1]  # the roll-back of layer 0's allocation
    assert rolled == first[base0], "the roll-back mapped layer 0 at the pending floor instead of the rows it had"
    assert ar.rows_on == 3 and ar.floors_applied() == {}                      # nothing applied: the pages are where they were
    ar.drop_pending_floors()
    assert ar.floors() == {}


def test_back_at_the_boot_rows_both_floors_clear_in_set_rows_whoever_maps_them():
    """Covers give_back_fit and the hand-back: they map through ``set_rows`` and never cleared the floors themselves."""
    w = kt._world()
    ar = w.ex.arena
    ar.set_floor(0, 5)
    settle(w, 2)
    assert ar.set_rows(2) == 0 and ar.floors_applied() == {0: 5} and ar.floors() == {0: 5}
    assert ar.set_rows(4) == 0 and ar.floors_applied() == {0: 5}                 # a partial give-back keeps them (the host is still there)
    assert ar.set_rows(ar.slots_boot) == 0 and ar.floors_applied() == {} and ar.floors() == {} and ar.rows_of(0, 2) == 2


def test_the_room_repaid_whole_lets_go_of_the_floors_atomically_with_the_shrinks_set_rows(monkeypatch):
    monkeypatch.setattr(ke, "room_hold_s", lambda: 0.0)                # the ROOM HOLD (a give-back waits ROOM_HOLD_S after the lend) is not under test: the repay mechanics are
    w = short_world()
    w.ex.set_transient(600)                                             # the lend: layer 0 short -> floor, layer 1 one level deeper
    assert w.ex.arena.floors_applied() == {0: 5} and w.ex.k < 3
    w.ex.set_transient(0)                                                # repaid whole: the shrink maps the boot rows
    assert w.ex.arena.floors() == {} and w.ex.arena.floors_applied() == {} and w.ex.arena.rows_on == w.ex.arena.slots_boot == w.ex.k


def test_a_floor_is_kept_for_a_layer_whose_live_hosts_still_exceed_the_rows_of_the_level_the_repay_maps():
    """Never unmap a row that holds a live host: at the repay the floor becomes exactly the host count where it still exceeds the level's rows."""
    w = short_world()
    w.ex.tokens, w.ex.k = 6000, 3                                       # a KV stage that maps 3 rows per layer (6000 tokens at 1 B / 10 = 500 B... level 3)
    w.ex.arena.set_floor(0, 5)
    hosts = int((w.mirror.tier_of[0] == H).sum())
    assert hosts == 6
    left = w.ex._floors_after_repay()
    assert left == {0: hosts}, left                                    # 6 live hosts exceed the 3 rows of the level: the floor stays at the host count
    w.mirror.tier_of[0][[0, 1, 2]] = C                                  # three of them left for the CPU tier: 3 hosts fit the level's 3 rows
    assert w.ex._floors_after_repay() == {}


def test_a_failed_shrink_at_the_repay_keeps_the_floors_it_had(monkeypatch):
    monkeypatch.setattr(ke, "room_hold_s", lambda: 0.0)                # the ROOM HOLD (a give-back waits ROOM_HOLD_S after the lend) is not under test: the repay mechanics are
    w = short_world()
    w.ex.set_transient(600)
    applied = w.ex.arena.floors_applied()
    w.ex.arena.spans = FailingSpans(fail_on=1)
    with pytest.raises(Exception) as ei:
        w.ex.set_transient(0)
    assert "stabilization window" not in str(ei.value), "the hold refused the repay, the failing shrink never ran"
    assert w.ex.arena.floors_applied() == applied == w.ex.arena.floors()     # the pending floors were dropped back to the applied ones


# ---------------------------------------------------------------------------------------------------------------- FEATURE-EFFECT chunk-room
def _line():
    now = time.monotonic()
    fe._STATE["t0"] = now
    return [ln for ln in fe.tick(now + 61) if " name=chunk-room " in ln]


def _kv(line):
    return dict(t.partition("=")[::2] for t in line.split()[1:])


def test_effect_ok_when_the_asks_are_paid_and_names_the_idle_width():
    import flliper.srt.feature_effect_lines as fel

    for rows in (2816, 4096):
        fel.chunk_room(660, 660, False, rows, False)
    fel.chunk_room(500, 300, False, 3000, True)                          # a decode runs: its width is not an idle width; a partial lend
    kv = _kv(_line()[0])
    assert kv["metric"] == "room_lent_over_asked" and kv["asks"] == "3" and kv["partial"] == "1" and kv["refused_no_cpu_row"] == "0"
    assert kv["rows_idle_n"] == "2" and kv["asked_mib"] == "1820" and kv["lent_mib"] == "1620"
    assert kv["verdict"] in ("OK", "AT_PHYSICS")


def test_effect_impl_gap_when_asks_are_refused_for_want_of_cpu_rows():
    import flliper.srt.feature_effect_lines as fel

    for _ in range(3):
        fel.chunk_room(660, 0, True, 2816, False)                        # 230ak: refused, the width stays 2816 with no decode
    kv = _kv(_line()[0])
    assert kv["verdict"] == "IMPL_GAP" and kv["refused_no_cpu_row"] == "3" and kv["rows_idle_p50"] == "2816" and float(kv["lent_mib"]) == 0.0


def test_chunk_fit_reports_each_changed_ask_to_the_effect_line():
    src = inspect.getsource(cf.ChunkFit.room)
    assert "asked0 = int(want)" in src and "_fel.chunk_room(" in src and src.index("asked0 = int(want)") < src.index("_fel.chunk_room(")


def test_a_conversion_budget_shortfall_keeps_the_prestage_path_the_floor_is_for_missing_rows(monkeypatch):
    """The host converters' per-change budget (16) is no row shortage: victims without a copy find FREE rows there, the old path prestages and retries
    (test_repro_formb51). Free rows 6 > budget 2: the floor does not take over."""
    w = kt._world()
    for l in range(w.L):
        w.ex.holder[l].clear()
    w.ex.max_convert = 2
    with pytest.raises(ke.ElasticRefused, match="prestaged"):
        w.ex.grow(7000)
    assert w.ex.arena.floors() == {} and not w.ex.counters.get("layer_floor")


def test_set_rows_at_the_level_already_mapped_promotes_no_pending_floor_review_78b():
    """78b MUST: ``set_rows(k)`` with ``k == rows_on`` and pending != applied. ``rows_of`` reads the applied floors there, so nothing is planned / fenced for the
    pending ones -- promoting them without a page moving would (lower pending) leave pages mapped the arithmetic no longer counts and (higher pending) route
    readers at slots without pages. The pending floors wait for the next REAL level change."""
    w = kt._world()
    ar = w.ex.arena
    settle(w, 3)
    assert ar.set_rows(3) == 0
    mapped_before = ar.mapped(3)
    ar.set_floor(0, 5)                                                  # a HIGHER pending floor at the level mapped now
    assert ar.set_rows(3) == 0
    assert ar.floors_applied() == {} and ar.floors() == {0: 5} and ar.rows_of(0, 3) == 3 and ar.mapped(3) == mapped_before
    assert ar.rows_of(0, 2) == 5                                       # ... and still the pending one at the next level
    settle(w, 2)
    assert ar.set_rows(2) == 0 and ar.floors_applied() == {0: 5}      # the real change promotes it, with the pages
    ar.set_pending_floors({})                                          # a LOWER pending floor (the repay) at the level mapped now
    mapped_floored = ar.mapped(2)
    assert ar.set_rows(2) == 0
    assert ar.floors_applied() == {0: 5} and ar.rows_of(0, 2) == 5 and ar.mapped(2) == mapped_floored   # the pages stay mapped AND counted
    assert ar.set_rows(4) == 0 and ar.floors_applied() == {} and ar.rows_of(0, 4) == 4                 # the next real change lets go, with its fence
    ar.spans.calls.clear()
    ar.set_floor(0, 5)
    assert ar.set_rows(4) == 0                                         # same level again: it plans exactly the mapped rows (no page change)
    base0 = sorted({b for b, _ in ar.spans.calls})[0]
    assert [sp for b, sp in ar.spans.calls if b == base0] == [ar._plan(ar._allocs[0][1], ar._allocs[0][2], 4)]


def test_the_room_repaid_at_the_same_level_keeps_the_applied_floors_until_a_real_change():
    w = short_world()
    w.ex.set_transient(600)
    assert w.ex.arena.floors_applied() == {0: 5}
    k_now = w.ex.arena.rows_on
    w.ex.arena.set_pending_floors({})                                   # what the repay sets before a shrink that lands on the SAME level
    assert w.ex.arena.set_rows(k_now) == 0
    assert w.ex.arena.floors_applied() == {0: 5} and w.ex.arena.rows_of(0, k_now) == 5


# ---------------------------------------------------------------------------------------------------------------- the UNMAP-GUARD stays live
def _guarded(w):
    """The guard of the test world, wrapped so a test sees every unmap it fenced."""
    ar = w.ex.arena
    assert ar.pre_unmap is not None and ke._unmap_guard_on(), "the host installs the UNMAP-GUARD on its arena"
    orig, seen = ar.pre_unmap, []

    def spy(k):
        seen.append(int(k))
        return orig(k)

    ar.pre_unmap = spy
    return seen


def test_the_unmap_guard_stays_live_in_this_file_a_bare_set_rows_over_live_hosts_is_refused():
    """Why the arena-level tests call ``settle`` first: the world holds six hosts per layer at slots 0..5, so a bare ``set_rows(3)`` would unmap rows that
    hold live hosts -- the very case the guard refuses (the real grow demotes / moves them before the unmap)."""
    w = kt._world()
    seen = _guarded(w)
    with pytest.raises(RuntimeError, match="UNMAP-GUARD refuses"):
        w.ex.arena.set_rows(3)
    assert seen == [3] and w.ex.arena.rows_on == w.ex.arena.slots_boot       # the pages stay
    settle(w, 3)                                                              # the real path's order: hosts first, then the unmap
    assert w.ex.arena.set_rows(3) == 0 and seen == [3, 3]


def test_the_floor_path_passes_the_unmap_guard_grow_and_repay_with_the_guard_installed():
    """The floor must never let the guard fire: layer 0 keeps hosts at slots 0..4 (floor 5, bound 5) and the grow demotes / moves the rest before the unmap;
    the repay's shrink maps the boot rows (nothing taken away), and a repay to a level below the hosts keeps the floor instead of unmapping live hosts."""
    w = short_world()
    seen = _guarded(w)
    ch = w.ex.grow(7000)
    assert w.ex.arena.floors_applied() == {0: 5} and w.ex.counters.get("layer_floor") and seen, "the floor stage unmapped under the guard"
    for l in range(w.L):
        assert not ((w.mirror.tier_of[l] == H) & (w.mirror.slot_of[l] >= w.ex.arena.rows_of(l, w.ex.arena.rows_on))).any()
    n = len(seen)
    w.ex.shrink(1000)                                                 # the KV goes back to the boot tokens: the boot rows are mapped, floors let go
    assert len(seen) >= n and w.ex.arena.floors() == w.ex.arena.floors_applied() == {} and w.ex.arena.rows_on == w.ex.arena.slots_boot


def test_the_lend_and_repay_of_the_chunk_room_pass_the_unmap_guard(monkeypatch):
    monkeypatch.setattr(ke, "room_hold_s", lambda: 0.0)                # the ROOM HOLD (a give-back waits ROOM_HOLD_S after the lend) is not under test: the repay mechanics are
    w = short_world()
    seen = _guarded(w)
    w.ex.set_transient(600)                                             # the chunk-room lend: layer 0 floored, layer 1 one level deeper
    assert w.ex.arena.floors_applied() == {0: 5} and seen
    w.ex.set_transient(0)                                                # repaid whole: the boot rows are mapped, the guard fenced every unmap that took rows
    assert w.ex.arena.floors() == {} and w.ex.arena.rows_on == w.ex.arena.slots_boot
