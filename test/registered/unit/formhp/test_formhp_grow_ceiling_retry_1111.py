# SPDX-License-Identifier: Apache-2.0
"""formhp-grow-ceiling-retry-1111 (standing): grow_ceiling fills as many whole places as fit the passed size (the NVML free
value minus the hard line) -- not all-or-nothing. A shrink that cannot pay n places retries at once with n-1 (down to 1); never a silent 0
while a smaller count would fit. CPU only.

Pinned: free = need - 1 place gives need - 1 places (the fuller raise refuses, the retry pays); a shrink that always refuses still rolls
back to a named 0 (the existing surplus pin); the retry is named in the note. Mutant: the old all-or-nothing returns 0 -> the pin is red.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_gcr_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SE = _sibling("test_formhp_surplus_experts_1109")
BOOT = SE.BOOT


def _shrink_refuses_above(ex, cap_limit):
    """The real shrink, but the map-up refuses with the SIZE-dependent driver-room floor (ROOM_REFUSED_RC) when the ceiling raise
    reaches cap_limit (free VRAM pays fewer places) -- the refusal the retry may answer with fewer places."""
    real = ex.shrink

    def shrink(tokens):
        if int(ex.arena.k_cap) >= cap_limit:
            raise ke.ElasticRefused(f"{ke.MARK}: the map-up to {int(ex.arena.k_cap)} rows was refused by the driver-room floor "
                                    "(it would cross the near-OOM line beside the open prefill need)")
        return real(tokens)

    ex.shrink = shrink


def test_m1_grown_kv_stage_does_not_stop_the_ceiling_growth(monkeypatch):
    # M1 (re-review): B2 dropped -- with a grown KV stage k < k_cap, the old (mapped(k_cap)-mapped(k)) subtraction took the
    # normally-held levels and stopped all growth at 13 stages. Now n is NOT reduced by the KV stage's places: the full ask grows.
    w = SE._world()
    ex = w.ex
    ex.hold = lambda on: None
    ex.arena.slots_boot = 2
    ex.arena.k_max = 12
    ex.arena.k_cap = 8                                   # the ceiling stands above the mapped level (headroom)
    ex.arena.mapped = lambda k: int(k) * 100 * (1 << 20)
    ex.k = 4                                             # the KV stage demoted experts: k < k_cap, kv_slots > 0
    monkeypatch.setattr(ex, "k_for", lambda *a, **k: 5)
    seen = []

    def shrink(tokens):
        seen.append(int(ex.arena.k_cap))
        ex.k = 5

    ex.shrink = shrink
    got, note = ex.grow_ceiling(4 * ex.level_mib())      # ask 4 places
    # n = min(4, k_max-k_cap=4) = 4, no B2 subtraction. The old B2 subtracted (k_cap-k)=4 -> 0 ("under one level", no growth).
    assert ex.arena.k_cap == 12, note                    # 8 + 4: the growth is NOT stopped by the KV stage's places
    assert got > 0 and seen == [12]


def test_free_of_need_minus_one_place_gives_need_minus_one_places():
    w = SE._world()                                          # va=3: k_max = BOOT+3
    ex = w.ex
    ex.hold = lambda on: None
    _shrink_refuses_above(ex, BOOT + 3)                      # the full 3-place raise cannot pay; 2 fit
    got, note = ex.grow_ceiling(3 * ex.level_mib())          # need 3 places, free pays 2
    assert ex.arena.k_cap == BOOT + 2 and ex.k == BOOT + 2, note   # need - 1 = 2 places filled
    assert got > 0 and "retried 3->2" in note
    assert ex.surplus["grows"] == 2 and ex.surplus["refused"] == 0


def test_retry_walks_down_to_the_first_count_that_pays():
    w = SE._world()
    ex = w.ex
    ex.hold = lambda on: None
    _shrink_refuses_above(ex, BOOT + 2)                      # only 1 place fits
    got, note = ex.grow_ceiling(3 * ex.level_mib())
    assert ex.arena.k_cap == BOOT + 1 and ex.k == BOOT + 1, note
    assert got > 0 and "retried 3->1" in note and ex.surplus["grows"] == 1


def test_every_count_refused_rolls_back_to_a_named_zero():
    w = SE._world()
    ex = w.ex
    ex.hold = lambda on: None
    ex.shrink = lambda tokens: (_ for _ in ()).throw(ke.ElasticRefused("the swap cascade is staging_down"))
    got, note = ex.grow_ceiling(2 * ex.level_mib())
    assert got == 0.0 and "staging_down" in note
    assert ex.arena.k_cap == BOOT and ex.surplus["refused"] == 1   # rolled back, counted once, named (not silent)


def test_mutant_all_or_nothing_returns_zero():
    """Mutant: the old single-shot raise -- the full count refuses, no retry, 0 (the pin above goes red on this state)."""
    w = SE._world()
    ex = w.ex
    ex.hold = lambda on: None
    _shrink_refuses_above(ex, BOOT + 3)
    a = ex.arena
    lv = int(a.level_bytes())
    old_cap = int(a.k_cap)
    n = min(int(3 * ex.level_mib() * 2**20 // lv), int(a.k_max) - old_cap)   # the full 3
    a.set_k_cap(old_cap + n)
    ex._k_cache.clear()
    try:
        ex.shrink(ex.tokens)
        filled = n
    except ke.ElasticRefused:
        a.set_k_cap(old_cap)                               # the old all-or-nothing rollback
        filled = 0
    assert filled == 0 and a.k_cap == BOOT                 # the forbidden state: 0 although 2 places would fit


# ------------------------------------------------------------------------------------------------------------------------------ B1 (review)
def test_b1_ahead_stop_refusal_leaves_at_once_one_shrink():
    """B1: ahead_stop's KV-AHEAD refusal is size-independent (it waits AHEAD_JOIN_S before refusing) -- exactly ONE shrink, no
    n x 2 s retry that would stall the scheduler and kill the peers."""
    w = SE._world()
    ex = w.ex
    ex.hold = lambda on: None
    calls = []

    def shrink(tokens):
        calls.append(tokens)
        raise ke.ElasticRefused(ke.AHEAD_REFUSAL + " the copy-down is stopping (2 s join)")

    ex.shrink = shrink
    got, note = ex.grow_ceiling(3 * ex.level_mib())
    assert got == 0.0 and len(calls) == 1, (got, calls)    # exactly one shrink, not 3
    assert "KV-AHEAD" in note and ex.arena.k_cap == BOOT and ex.surplus["refused"] == 1


def test_b1_mapup_busy_refusal_leaves_at_once_one_shrink():
    w = SE._world()
    ex = w.ex
    ex.hold = lambda on: None
    calls = []

    def shrink(tokens):
        calls.append(tokens)
        raise ke.ElasticRefused(f"{ke.MARK}: a map-up to 9 rows runs on the map thread (committed at the next round boundary)")

    ex.shrink = shrink
    got, note = ex.grow_ceiling(3 * ex.level_mib())
    assert got == 0.0 and len(calls) == 1, (got, calls)
    assert ex.arena.k_cap == BOOT and ex.surplus["refused"] == 1


def test_b1_no_row_above_level_leaves_at_once_one_shrink():
    w = SE._world()
    ex = w.ex
    ex.hold = lambda on: None
    calls = []
    real_k_for = ex.k_for
    ex.k_for = lambda *a, **k: int(ex.k)                  # k_to <= k: the raise puts no row above the level
    real_shrink = ex.shrink

    def shrink(tokens):
        calls.append(tokens)
        return real_shrink(tokens)

    ex.shrink = shrink
    got, note = ex.grow_ceiling(3 * ex.level_mib())
    assert got == 0.0 and len(calls) == 0                 # refused before shrink (k_to <= k), no retry
    assert "puts no row above level" in note and ex.arena.k_cap == BOOT
