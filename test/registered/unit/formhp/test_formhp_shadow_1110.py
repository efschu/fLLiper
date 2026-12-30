# SPDX-License-Identifier: Apache-2.0
"""formhp-shadow-1110 (swap T1, 2.6 / 5): the shadow table and the pending book of the expert swap --
``formhp_shadow``: ShadowBook (shadows per (layer, tier) as home -> ShadowEntry, raw/ready, one expert one home, trim keeps the k youngest, lookup finds
ready shadows only), PendingBook (prebooked (layer, expert, dst_tier) pairs with first/last time and repeats, pending_max bound with pending_dropped,
drain_new hands out the new pairs once each oldest first), coldest_of (the k coldest of one usage row among candidates, ties by expert id) and the three
switches FLLIPER_FORMHP_SHADOW / _K / _PENDING_MAX. CPU only.

Pinned: add/mark_ready/lookup (raw -> None, ready -> home); one expert one home per (layer, tier) with the replacement handing the old home back;
drop/drop_expert; trim(k) keeps the k youngest per (layer, tier), ready before raw on equal t, returns the oldest first; is_shadow_home answers for raw too;
stats totals and per-tier counts; coldest_of against hand computation (order, ties by id, k above the candidate count, empty candidates); PendingBook first
booking True / repeat False with n and last_t, expire on last_t, the pending_max bound dropping the oldest (smallest first_t) with pending_dropped counting
it, drain_new exactly-once in booking order, discard leaving the queue; the switches with monkeypatch ("0" out, "3" -> 3, junk -> default, 0 -> min 1).
"""

from __future__ import annotations

import os
import time

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np

from flliper.srt.layers.moe import formhp_shadow as sh


# -------------------------------------------------------------------------------------------------------- ShadowBook
def test_add_is_raw_and_lookup_only_finds_ready():
    b = sh.ShadowBook()
    assert b.add(0, 1, 5, 7) is None                                   # a new binding hands no old home back
    assert b.lookup(0, 1, 7) is None                                   # a RAW shadow does not count for a flip
    assert b.is_shadow_home(0, 1, 5) is True                           # raw still occupies its home
    assert b.mark_ready(0, 1, 5) is True
    assert b.lookup(0, 1, 7) == 5                                      # ready -> the home
    assert b.mark_ready(0, 1, 9) is False                              # an empty home cannot be marked
    assert b.lookup(0, 2, 7) is None and b.is_shadow_home(0, 2, 5) is False   # another tier of the same layer stays untouched


def test_one_expert_holds_one_home_per_layer_and_tier_and_the_replacement_returns_the_old_home():
    b = sh.ShadowBook()
    b.add(2, 1, 3, 11, now=1.0)
    assert b.add(2, 1, 4, 11, now=2.0) == 3                            # second home for the same expert: the first is replaced, its home handed back
    assert b.homes_of(2, 1) == {4: 11}
    assert b.add(2, 2, 8, 11, now=3.0) is None                         # per (layer, tier): the tier-2 shadow of the same expert stands beside it
    assert b.homes_of(2, 2) == {8: 11} and b.homes_of(2, 1) == {4: 11}
    assert b.add(2, 1, 4, 12, now=4.0) is None                         # a home holds one expert: the new entry replaces the old one on it
    assert b.homes_of(2, 1) == {4: 12}


def test_drop_frees_one_home_and_drop_expert_frees_it_in_every_tier():
    b = sh.ShadowBook()
    b.add(1, 1, 0, 4, now=1.0)
    b.add(1, 1, 1, 5, now=2.0)
    b.add(1, 2, 2, 4, now=3.0)
    assert b.drop(1, 1, 1) == 5                                        # the dropped home answers with its expert
    assert b.drop(1, 1, 1) is None                                     # an empty home drops to None
    assert b.drop_expert(1, 4) == 2                                    # expert 4 sat in tier 1 AND tier 2 of layer 1
    assert b.count() == 0 and b.homes_of(1, 1) == {} and b.homes_of(1, 2) == {}
    assert b.drop_expert(1, 4) == 0


def test_trim_keeps_the_k_youngest_per_layer_and_tier_and_returns_the_oldest_first():
    b = sh.ShadowBook()
    for home, expert, t in ((0, 20, 1.0), (1, 21, 2.0), (2, 22, 3.0), (3, 23, 4.0)):
        b.add(0, 1, home, expert, now=t)                               # layer 0 tier 1: four shadows, t 1..4
    b.add(0, 2, 0, 24, now=1.0)                                        # the other books stay below k
    b.add(0, 2, 1, 25, now=2.0)
    b.add(1, 1, 0, 26, now=1.0)
    b.add(1, 1, 1, 27, now=2.0)
    gone = b.trim(2)
    assert gone == [(0, 1, 0), (0, 1, 1)]                              # only the over-full book loses: its two oldest, oldest first
    assert b.homes_of(0, 1) == {2: 22, 3: 23}
    assert b.homes_of(0, 2) == {0: 24, 1: 25} and b.homes_of(1, 1) == {0: 26, 1: 27}
    assert b.count() == 6 and b.count(layer=0) == 4 and b.count(tier=1) == 4 and b.count(layer=0, tier=2) == 2


def test_trim_breaks_equal_times_with_ready_before_raw():
    b = sh.ShadowBook()
    b.add(0, 1, 0, 10, now=5.0)                                        # raw at t 5
    b.add(0, 1, 1, 11, now=5.0)
    assert b.mark_ready(0, 1, 1)                                       # ready at the SAME t 5
    assert b.trim(1) == [(0, 1, 0)]                                    # the last keep slot goes to the ready one, the raw one falls out
    assert b.is_shadow_home(0, 1, 1) is True and b.is_shadow_home(0, 1, 0) is False


def test_stats_counts_total_ready_raw_and_per_tier():
    b = sh.ShadowBook()
    b.add(0, 1, 0, 1, now=1.0)
    b.add(0, 1, 1, 2, now=2.0)
    assert b.mark_ready(0, 1, 1)                                       # expert 2 in tier 1: ready
    b.add(0, 2, 0, 1, now=3.0)                                         # expert 1 again, in tier 2 (its own book): raw
    assert b.stats() == {"total": 3, "ready": 1, "raw": 2, "per_tier": {1: 2, 2: 1}}
    assert b.drop_expert(0, 1) == 2                                    # both homes of expert 1 (tier 1 and tier 2)
    assert b.stats() == {"total": 1, "ready": 1, "raw": 0, "per_tier": {1: 1}}


# -------------------------------------------------------------------------------------------------------- coldest_of
USAGE = np.array([9, 5, 4, 5, 2, 1, 3], dtype=np.float64)              # ids 0..6 -> usage 9 / 5 / 4 / 5 / 2 / 1 / 3


def test_coldest_of_is_hand_computed_with_ties_by_expert_id():
    assert sh.coldest_of(USAGE, range(7), 3) == [5, 4, 6]              # usage ascending: 1 < 2 < 3
    assert sh.coldest_of(USAGE, range(7), 5) == [5, 4, 6, 2, 1]        # then usage 4, then the tie usage 5: ids ascending (1 before 3)
    assert sh.coldest_of(USAGE, [3, 1], 2) == [1, 3]                   # the tie survives an unordered candidate list
    assert sh.coldest_of(USAGE, [6, 4], 9) == [4, 6]                   # fewer candidates than k: ALL of them, usage order kept (2 < 3)
    assert sh.coldest_of(USAGE, [], 3) == []                           # no candidates -> no cold experts


# -------------------------------------------------------------------------------------------------------- PendingBook
def test_first_booking_is_new_and_a_repeat_only_ages_the_pair():
    p = sh.PendingBook()
    assert p.add(3, 7, 1, now=100.0) is True
    assert p.add(3, 7, 1, now=140.0) is False                          # repeat: no second entry, no second queue slot
    ent = p.entries[(3, 7, 1)]
    assert (ent.first_t, ent.last_t, ent.n) == (100.0, 140.0, 2)
    assert p.contains(3, 7, 1) is True and p.contains(3, 8, 1) is False
    assert (p.new_total, p.repeat_total, p.dropped) == (1, 1, 0)
    assert len(p) == p.distinct() == 1
    assert p.drain_new(10) == [(3, 7, 1)] and p.drain_new(10) == []    # every pair comes exactly once per booking window


def test_expire_drops_pairs_whose_last_sighting_is_too_old():
    p = sh.PendingBook()
    p.add(1, 1, 1, now=10.0)
    p.add(2, 2, 2, now=50.0)
    assert p.expire(30.0, now=60.0) == 1                               # cutoff 30: the pair last seen at 10 falls out
    assert p.distinct() == 1 and p.contains(2, 2, 2) is True
    assert p.drain_new(10) == [(2, 2, 2)]                              # the expired pair is gone from the queue as well


def test_the_bound_drops_the_oldest_first_booking_and_counts_it(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW_PENDING_MAX", "2")
    p = sh.PendingBook()
    assert p.add(1, 1, 1, now=1.0) is True
    assert p.add(2, 2, 2, now=2.0) is True
    assert p.add(3, 3, 3, now=3.0) is True                             # full at 2: the smallest first_t (the (1,1,1) pair) falls out
    assert p.distinct() == 2 and p.pending_dropped == p.dropped == 1
    assert p.contains(1, 1, 1) is False and p.contains(3, 3, 3) is True
    assert p.new_total == 3
    assert p.drain_new(10) == [(2, 2, 2), (3, 3, 3)]                   # oldest first, the dropped one not in the window anymore


def test_discard_takes_the_pair_out_of_book_and_queue():
    p = sh.PendingBook()
    p.add(4, 5, 2, now=1.0)
    assert p.discard(4, 5, 2) is True
    assert p.discard(4, 5, 2) is False
    assert p.contains(4, 5, 2) is False
    assert p.drain_new(10) == []                                       # the discarded pair left the queue with its entry


# -------------------------------------------------------------------------------------------------------- the switches
def test_the_shadow_switch_is_on_by_default():
    assert sh.enabled() is True


def test_the_shadow_switch_off_words_and_on_words(monkeypatch):
    for off in ("0", "false", "off", "no"):
        monkeypatch.setenv("FLLIPER_FORMHP_SHADOW", off)
        assert sh.enabled() is False
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW", "1")
    assert sh.enabled() is True


def test_shadow_k_and_pending_max_read_the_env_with_defaults_and_a_floor(monkeypatch):
    assert sh.shadow_k() == 8 and sh.pending_max() == 4096             # unset: the defaults
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW_K", "3")
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW_PENDING_MAX", "5")
    assert sh.shadow_k() == 3 and sh.pending_max() == 5
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW_K", "Unsinn")
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW_PENDING_MAX", "Unsinn")
    assert sh.shadow_k() == 8 and sh.pending_max() == 4096             # junk: the defaults again
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW_K", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW_PENDING_MAX", "-4")
    assert sh.shadow_k() == 1 and sh.pending_max() == 1                # min 1 on both


# ------------------------------------------------------------------------------------- Auflage 11.11.: O(1) eviction, lazy queue, reader-safe reads
def test_readers_never_create_a_tier_key():
    b = sh.ShadowBook()
    assert b.lookup(3, 1, 7) is None                                   # unknown (layer, tier): answer without creating the key
    assert b.homes_of(3, 1) == {}
    assert b.is_shadow_home(3, 1, 7) is False
    assert b.count(layer=3) == 0 and b.stats()["total"] == 0
    assert len(b.tiers) == 0                                           # the scheduler-thread reads left no empty bucket behind


def test_drain_new_matches_generations_so_a_rebooked_pair_comes_once():
    p = sh.PendingBook()
    assert p.add(1, 2, 3, now=1.0) is True                             # generation 1
    assert p.discard(1, 2, 3) is True
    assert p.add(1, 2, 3, now=2.0) is True                             # rebooked: SAME key, NEW generation
    assert p.drain_new(10) == [(1, 2, 3)]                              # once: the dead tuple of gen 1 is skipped, gen 2's comes
    assert p.drain_new(10) == []


def test_the_lazy_queue_stays_bounded_and_drains_only_the_live_pairs(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW_PENDING_MAX", "10")
    p = sh.PendingBook()
    for i in range(50):
        assert p.add(i, i, i % 3, now=float(i)) is True
    assert len(p) == 10 and p.dropped == 40
    assert len(p.queue) <= 4 * sh.pending_max() + 1                    # the queue was compacted, it never grew with every booking
    assert p.drain_new(100) == [(i, i, i % 3) for i in range(40, 50)]  # exactly the live pairs, oldest first
    assert len(p.queue) == 0


def test_expiring_4096_stale_pairs_runs_within_its_budget(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW_PENDING_MAX", "4096")
    p = sh.PendingBook()
    for i in range(4096):
        assert p.add(i, i + 1, 1, now=float(i)) is True
    t0 = time.perf_counter()
    gone = p.expire(100.0, now=20000.0)                                # every last_t is far below the cutoff: all fall out
    dt = time.perf_counter() - t0
    assert gone == 4096 and len(p) == 0
    assert dt < 0.05                                                   # one pass over the entries, no per-key queue surgery


def test_ten_thousand_bookings_at_full_capacity_run_within_their_budget(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW_PENDING_MAX", "4096")
    p = sh.PendingBook()
    t0 = time.perf_counter()
    for i in range(10000):
        assert p.add(i, i, i % 3, now=float(i)) is True
    dt = time.perf_counter() - t0
    assert len(p) == 4096 and p.new_total == 10000 and p.dropped == 10000 - 4096
    assert dt < 0.10                                                   # oldest-out is O(1): next(iter(entries))


def test_the_plan_cost_shape_is_pinned_in_the_source():
    with open(sh.__file__, encoding="utf-8") as fh:
        src = fh.read()
    assert "next(iter(" in src                                         # oldest-out without a scan
    assert ".remove(" not in src                                       # the lazy queue: no per-key deque surgery on drop/expire/discard
