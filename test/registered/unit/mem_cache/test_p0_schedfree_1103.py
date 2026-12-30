"""P0-SCHEDFREE (03.11.): the scheduler thread is free of the futile publish loop. F1, F2 (port of SWEEPCENSUS-1023,
tested by test_sweep_room_census_1023.py), F-R12.

THE MEASUREMENT (boot A, D TP0). After the 815k conversation ended the KV arena was full of L2 pages
WITHOUT an L3 copy; KV-DOWN handed the running agent's chain (128 un-backed nodes) to ``publish_unbacked_sweep`` once a
second. ``claim_would_refuse`` counted every unreferenced COMPLETE page as room (``_evict_for_claim`` frees only copied
ones since S109d), answered "no refuse", so SWEEP-FULL-ARENA / MEMO-LITE never engaged: 128 real claims, all refused, and
refused_by=arena_claim:128,parent_unbacked:6529 per sweep, each refusal a ``record_state`` walk to the root for a Form A
host-shadow ledger the detached Form B solo host never drains (7.4 M entries). 830-970 ms per sweep, once a second.

DANGER DIRECTION (data loss / cache corruption): none of the three fixes takes a page off the device or out of L2 --
they change only WHETHER a copy is attempted (claim_would_refuse), how often a refusal is noted, and whether a shadow
event is written for a reader that does not exist. Tests: (1) the room the question counts is exactly what a claim can
free (F1), (2) a room that appears inside the sweep is used again (generation), (3) separate tops get separate claims,
(4) a Form A group's R12 end state is the old one, (5) the solo host writes no ledger and a group keeps writing it.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

#: keep the scheduler forms of l3_secured (no instant write-behind seam from conftest): F1 reads the real census
L3_ASYNC_REAL = True

import os
import re
import shutil
import time
import types
import unittest
from unittest import mock

import numpy as np
import pytest
import torch

from flliper.srt import formhp_detach, rank_role
from flliper.srt.environ import envs
from flliper.srt.mem_cache import form_a_host_shadow as r12
from flliper.srt.mem_cache import l3_secured as l3s
from flliper.srt.mem_cache import unified_radix_cache as urc
from flliper.srt.mem_cache.pool_host import arena_pool
from flliper.srt.mem_cache.pool_host.arena_pool import ArenaMHAHostPool
from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from flliper.test.test_utils import CustomTestCase

from test_sweep_room_census_1023 import CHAIN_LEN, _chain_tree, _heads_tree, _Pool, _sweep  # noqa: E402

LIVE_CHAIN = 128   # boot A: the running agent's chain, 1084..1127 and up, depth to 56k tokens


# --------------------------------------------------------------------------- F1: the real C arena
def _stem(i):
    return "k%058x_%d" % (i * 7919, i)


def _real_arena(tmp_path, n, secured=(), referenced=(), sb=256, name="a"):
    """A real C arena of ``n`` COMPLETE slots (a FULL arena: no free slot). ``secured`` slots have their L3 copy (the
    write-behind's record AND the #1459 index); ``referenced`` slots hold a reader reference."""
    from flliper.srt.mem_cache import hicache_storage as hs
    from flliper.srt.mem_cache.storage.file.hicache_arena import ShmArena
    from flliper.srt.mem_cache.storage.file.l3_index import L3Index

    a = ShmArena(str(tmp_path / f"arena-{name}.bin"), sb, n)
    stems = [_stem(i) for i in range(n)]
    for i in range(0, n, 1024):
        part = stems[i:i + 1024]
        got = a.claim_slots(part, [sb] * len(part))
        a.complete_slots([g[0] for g in got], [g[2] for g in got], [(0, sb)])
    sl, gens, _klo, _khi = a.complete_census()
    assert len(sl) == n
    sec = np.asarray(sorted(secured), dtype=np.int64)
    if sec.shape[0]:
        l3s.publish(a, sec, np.asarray(a.slot_gens_np(sec)))
    idx = L3Index(str(tmp_path / f"l3idx-{name}.bin"), cap=1 << 16)
    idx.add([a.slot_stem(int(s)) for s in sec])
    be = types.SimpleNamespace(_l3idx=idx, _get_suffixed_key=lambda h: "absent-" + h)
    be.l3_listed = types.MethodType(hs.HiCacheFile.l3_listed, be)
    be.l3_listed_ptrs = types.MethodType(hs.HiCacheFile.l3_listed_ptrs, be)
    if referenced:
        a.ref_slots([int(s) for s in referenced], 1)
    return a, be


class _NoKeep:
    """An empty hand-off / park keep list."""

    keys = np.zeros(0, dtype=np.uint64)

    def __len__(self):
        return 0


def _pool(arena, be):
    p = ArenaMHAHostPool.__new__(ArenaMHAHostPool)
    p.arena, p._backend, p._pdflip_reaps_orphan_claims = arena, be, True
    return p


@pytest.fixture(autouse=True)
def _quiet(monkeypatch):
    queued = []
    monkeypatch.setattr(l3s, "request", lambda arena, slots: queued.append(np.asarray(slots).copy()) or len(slots))
    return queued


@pytest.fixture(autouse=True)
def _fe_clean():
    """The feature-effect window clock (``_STATE["t0"]``) and the registered features must not leak into other modules of the same
    pytest run (a sweep's ``fe.observe`` starts the window at the real clock; other tests patch the clock)."""
    from flliper.srt import feature_effect as fe
    from flliper.srt import formhp_p0_schedfree as p0

    fe.reset_for_tests()
    p0._SAID.clear()
    yield
    fe.reset_for_tests()
    p0._SAID.clear()


needs_gcc = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc (arena.c)")


@needs_gcc
class TestF1RoomIsWhatTheClaimCanFree(unittest.TestCase):
    @pytest.fixture(autouse=True)
    def _inject(self, tmp_path, _quiet):
        self.tmp_path, self._quiet = tmp_path, _quiet

    def test_full_arena_of_uncopied_pages_is_refused_and_the_old_form_over_estimates(self):
        """THE LIVE STATE: the arena full of unreferenced pages without an L3 copy. Before F1 the room question said
        'room' (64 unreferenced COMPLETE) and the claim was made and refused; with F1 it is refused by the question."""
        a, be = _real_arena(self.tmp_path, 64)
        pool = _pool(a, be)
        with envs.FLLIPER_PDFLIP_ROOM_SECURED_ONLY.override(False):
            self.assertFalse(pool.claim_would_refuse(["x"]), "the defect: every unreferenced COMPLETE page counted")
        self.assertFalse(bool(self._quiet))
        self.assertTrue(pool.claim_would_refuse(["x"]))
        self.assertTrue(self._quiet and set(np.concatenate(self._quiet).tolist()) == set(range(64)),
                        "the uncopied pages are queued for the write-behind, as the claim's census queues them")

    def test_copied_unreferenced_pages_are_room(self):
        a, be = _real_arena(self.tmp_path, 64, secured=range(64))
        pool = _pool(a, be)
        self.assertFalse(pool.claim_would_refuse(["x"]))
        self.assertFalse(pool.claim_would_refuse(["x%d" % i for i in range(64)]), "64 absent pages, 64 free-able")
        self.assertTrue(pool.claim_would_refuse(["x%d" % i for i in range(65)]))

    def test_the_room_is_exactly_unreferenced_and_copied(self):
        """40 copied pages, 8 of them referenced, 24 uncopied of which 6 referenced: the claim's clock can free
        (copied AND unreferenced) = 32 pages. absent 32 -> room; absent 33 -> refused. An uncopied page that is also
        referenced must not be taken off twice (that would under-estimate the room: a delay, never a loss)."""
        secured = set(range(40))
        referenced = set(range(8)) | set(range(40, 46))
        a, be = _real_arena(self.tmp_path, 64, secured=secured, referenced=referenced)
        pool = _pool(a, be)
        room = len(secured - referenced)
        self.assertEqual(room, 32)
        self.assertFalse(pool.claim_would_refuse(["x%d" % i for i in range(room)]))
        self.assertTrue(pool.claim_would_refuse(["x%d" % i for i in range(room + 1)]))

    def test_the_answer_matches_the_real_clock_of_the_claim(self):
        """claim_would_refuse right/wrong against the REAL claim room: ``_evict_for_claim`` (all stages) frees
        exactly min(need, free-able) slots of the same arena; the question answers 'refused' iff it frees fewer than the
        pages ask for. Random states, both directions of every boundary."""
        rng = np.random.default_rng(1103)
        for trial in range(6):
            n = 48
            secured = set(rng.choice(n, size=int(rng.integers(0, n)), replace=False).tolist())
            referenced = set(rng.choice(n, size=int(rng.integers(0, 20)), replace=False).tolist())
            a, be = _real_arena(self.tmp_path, n, secured=secured, referenced=referenced, name=f"t{trial}")
            pool = _pool(a, be)
            freeable = len(secured - referenced)
            for need in sorted({max(1, freeable - 1), max(1, freeable), freeable + 1}):
                refused = pool.claim_would_refuse(["x%d" % i for i in range(need)])
                self.assertEqual(refused, need > freeable, (trial, need, freeable))
            # the real clock on a fresh copy of the same state frees exactly the free-able pages
            a2, be2 = _real_arena(self.tmp_path, n, secured=secured, referenced=referenced, name=f"c{trial}")
            pool2 = _pool(a2, be2)
            with mock.patch("flliper.srt.pdflip.handoff_pending.keep_for", return_value=_NoKeep()):
                freed = pool2._evict_for_claim(a2, n, stage_max=1)
            self.assertEqual(int(freed), freeable, f"trial {trial}: the clock's room is the question's room")

    def test_an_unreadable_census_keeps_the_old_over_estimate(self):
        """No census / no per-slot references: fail open (the claim decides), never an invented refusal."""
        arena = types.SimpleNamespace(
            slots=64, find_states=lambda stems: [0] * len(stems), stats=lambda: {"slots": 64, "complete": 64, "claimed": 0},
            ref_census=lambda: (0, 0, 64), reap_partial=lambda age: [])
        pool = ArenaMHAHostPool.__new__(ArenaMHAHostPool)
        pool.arena, pool._backend, pool._pdflip_reaps_orphan_claims = arena, types.SimpleNamespace(
            _get_suffixed_key=lambda h: "s-" + h), True
        self.assertFalse(pool.claim_would_refuse(["x"]), "no census readable: the old room (64), the claim decides")

    def test_free_slots_need_no_census(self):
        a, be = _real_arena(self.tmp_path, 8)
        a.free_slots([0, 1], reason="test")
        self.assertFalse(_pool(a, be).claim_would_refuse(["x0", "x1"]), "two free slots: not refused for room")


@needs_gcc
def test_f1_cost_characterisation(tmp_path):
    """Characterisation of the scheduler-thread cost of the F1 census (real C arena, one ``claim_would_refuse`` that reaches it):
    microseconds per question at the live arena sizes, with the old room (ref_census only) for comparison."""
    out = []
    for n in (6500, 65536):
        for label, secured in (("uncopied", ()), ("copied", range(n))):
            a, be = _real_arena(tmp_path, n, secured=secured, name=f"b{n}{label}")
            pool = _pool(a, be)
            best = {}
            for sw in (False, True):
                b = 1e9
                with envs.FLLIPER_PDFLIP_ROOM_SECURED_ONLY.override(sw):
                    for _ in range(5):
                        t = time.perf_counter()
                        pool.claim_would_refuse(["x"])
                        b = min(b, time.perf_counter() - t)
                best[sw] = b * 1e6
            out.append("slots=%d %s old_room=%.0f us f1_room=%.0f us" % (n, label, best[False], best[True]))
    print("\nP0 F1-COST", " | ".join(out))
    assert best[True] < 1e6, "one F1 question on a 65536-slot arena stays below a second"


# --------------------------------------------------------------------------- the live case through the sweep
class _LiveArena:
    """The KV arena of boot A as the room question and the claim see it: FULL of unreferenced COMPLETE pages,
    ``secured`` of them with an L3 copy. The claim frees only copied pages (S109d). The census reads are counted."""

    def __init__(self, slots, secured=0, referenced=0):
        self.slots, self.secured, self.referenced = slots, secured, referenced
        self.census_reads = 0
        self.complete = slots   # a full arena: nothing free
        self._publish()

    def _publish(self):
        """The write-behind's shared record: the first ``secured`` slots (generation 1) have their L3 copy."""
        sec = (np.full(self.slots, -1, dtype=np.int64), np.zeros(self.slots, dtype=np.uint64))
        sec[0][:self.secured] = 1
        self._l3sec_pub = sec

    def find_states(self, stems):
        return [0 for _ in stems]

    def stats(self):
        return {"slots": self.slots, "complete": self.complete, "claimed": 0}

    def ref_census(self):
        self.census_reads += 1
        return (self.referenced, self.referenced, self.complete)

    def reap_partial(self, age):
        return []

    def complete_census(self):
        n = self.complete
        # the first ``secured`` slots are the copied ones: the record (``arrays``) names them
        return (np.arange(n, dtype=np.int64), np.ones(n, dtype=np.int64), np.arange(n, dtype=np.uint64),
                np.zeros(n, dtype=np.uint64))

    def slot_refs_np(self):
        r = np.zeros(self.slots, dtype=np.int64)
        r[:self.referenced] = 1
        return r

    def room(self):
        """What a claim can free: unreferenced AND copied -- ``secured`` copied pages, none of them referenced."""
        return self.secured

    def take(self, n):
        self.secured -= n    # the claim freed ``n`` copied pages and claimed them
        self.complete -= 0   # (freed then re-claimed: the arena stays full)
        self._publish()


class _LivePool(_Pool):
    """The sweep's direct pool: real ``claim_would_refuse`` (F1) over the live arena, claims counted."""

    def __init__(self, arena):
        super().__init__(arena)
        self._real._backend = types.SimpleNamespace(_get_suffixed_key=lambda h: "s-" + h)

    def alloc_write(self, hashes):
        self.claims.append(hashes[0])
        if len(hashes) > self.arena.room():
            return None
        self.arena.take(len(hashes))
        rows = torch.arange(self._next, self._next + len(hashes), dtype=torch.int64)
        self._next += len(hashes)
        return rows


class _Counting:
    """Counts every ``_1421_refused`` (the sweep's refusal notes) by reason, and every R12 ``record_state``."""

    def __init__(self):
        self.refused = {}
        self.record_state = 0

    def install(self, stack):
        real = UnifiedRadixCache._1421_refused
        me = self

        def counted(tree, why, node):
            k = str(why).split(":", 1)[0]
            me.refused[k] = me.refused.get(k, 0) + 1
            return real(tree, why, node)

        stack.enter_context(mock.patch.object(UnifiedRadixCache, "_1421_refused", counted))
        real_rs = r12.record_state

        def counted_rs(tree, node, why=""):
            me.record_state += 1
            return real_rs(tree, node, why)

        stack.enter_context(mock.patch.object(r12, "record_state", counted_rs))


import contextlib  # noqa: E402


@contextlib.contextmanager
def _form_a_host(detached):
    """Form A role plan installed (role 'host', TP0) -- the solo host keeps it after the detach; ``detached`` = the
    host is the detached Form B solo host (a world of one)."""
    prev = (rank_role._INSTALLED_PLAN, rank_role._INSTALLED_RANK, formhp_detach._HOST_DETACHED)
    rank_role.set_form_a_role_plan(rank_role.RankRolePlan(("host", "worker", "worker")), 0)
    formhp_detach._HOST_DETACHED = bool(detached)
    r12._reset_state_for_tests()
    try:
        with envs.FLLIPER_PDFLIP_ENABLE_FORM_A_HOST_SHADOW.override(True):
            yield
    finally:
        rank_role._INSTALLED_PLAN, rank_role._INSTALLED_RANK = prev[0], prev[1]
        formhp_detach._HOST_DETACHED = prev[2]
        r12._reset_state_for_tests()


def _run_sweep(n_nodes, *, detached, secured_only, memo=True, solo_gate=True, arena=None):
    """One publish sweep over a chain of ``n_nodes`` un-backed nodes at the live arena; returns the measurements."""
    arena = arena or _LiveArena(slots=6500)
    pool = _LivePool(arena)
    cache, chain = _chain_tree(n_nodes)
    cnt = _Counting()
    with contextlib.ExitStack() as st, _form_a_host(detached):
        st.enter_context(envs.FLLIPER_PDFLIP_ROOM_SECURED_ONLY.override(secured_only))
        st.enter_context(envs.FLLIPER_PDFLIP_R12_SOLO_NO_LEDGER.override(solo_gate))
        if not memo:
            st.enter_context(mock.patch.object(urc, "_sweep_room_memo", lambda: None))
        cnt.install(st)
        t0 = time.perf_counter()
        stats = _sweep(cache, pool, chain)
        wall = (time.perf_counter() - t0) * 1e3
        ledger = list(r12._S.ledger)
        absent = set(r12._S.absent)
        solo = r12.solo_stats()
    return dict(stats=stats, claims=len(pool.claims), refused=dict(cnt.refused), record_state=cnt.record_state,
                ledger=ledger, absent=absent, wall_ms=wall, arena=arena, solo=solo, chain=chain)


def _events(r):
    """The distinct ledger events of a run, content-keyed (the page hash names the node id of THAT tree: the depth is the key)."""
    return {(e[0], e[2], e[3], e[4], e[5]) for e in r["ledger"]}


def _seq(r):
    return [(e[0], e[2], e[3], e[4], e[5]) for e in r["ledger"]]


class TestLiveCaseAFullArenaOfUncopiedPages(CustomTestCase):
    def test_the_live_sweep_one_claim_not_one_per_node(self):
        """Boot A: FULL arena, pages without an L3 copy, a chain of 128 un-backed nodes. Before: 128 claims and
        ~8128 parent_unbacked notes (the recursion); after F1 + F2: one claim for the top, the room question for the
        rest; every node still counted refused, nothing issued."""
        old = _run_sweep(LIVE_CHAIN, detached=False, secured_only=False, memo=False, solo_gate=False)
        new = _run_sweep(LIVE_CHAIN, detached=False, secured_only=True)
        print("\nP0 LIVE-SWEEP chain=%d old: claims=%d refused_by=%s wall=%.1f ms | new(group): claims=%d refused_by=%s "
              "wall=%.1f ms census=%d" % (LIVE_CHAIN, old["claims"], old["refused"], old["wall_ms"], new["claims"],
                                          new["refused"], new["wall_ms"], new["arena"].census_reads))
        self.assertEqual(old["claims"], LIVE_CHAIN, "the defect: a claim per node")
        self.assertGreaterEqual(old["refused"].get("parent_unbacked", 0), LIVE_CHAIN * (LIVE_CHAIN - 1) // 2)
        self.assertLessEqual(new["claims"], 1, "<= 1 claim per top")
        for r in (old, new):
            self.assertEqual((r["stats"]["unbacked"], r["stats"]["issued"], r["stats"]["refused"]),
                             (LIVE_CHAIN, 0, LIVE_CHAIN), "the same nodes counted and refused")
        self.assertEqual(new["stats"]["arena_full_skipped"], LIVE_CHAIN - 1)
        self.assertLessEqual(new["arena"].census_reads, 1, "one header census per sweep")
        # the live host: the detached Form B solo host (role() still "host"): F1 + F2 + F-R12
        solo = _run_sweep(LIVE_CHAIN, detached=True, secured_only=True)
        print("\nP0 LIVE-SWEEP solo host: claims=%d refused_by=%s ledger=%d wall=%.1f ms (old %.1f ms)"
              % (solo["claims"], solo["refused"], len(solo["ledger"]), solo["wall_ms"], old["wall_ms"]))
        self.assertLessEqual(solo["claims"], 1)
        self.assertEqual(len(solo["ledger"]), 0)
        self.assertLess(solo["wall_ms"] * 5, old["wall_ms"], "the solo host's sweep: milliseconds, not the old walk")

    def test_without_f1_the_refused_claim_is_still_remembered(self):
        """B1 as a backstop: even with the old room rule (F1 off) the first claim's refusal is remembered for its chain -- one claim
        per top, not one per node (the review's over-estimate case). F1 is what makes the SECOND sweep skip the claim altogether
        (MEMO-LITE asks the question, the old rule answers "room": test_the_room_line_counts_a_wrong_room_answer)."""
        r = _run_sweep(LIVE_CHAIN, detached=False, secured_only=False)
        self.assertEqual(r["claims"], 1)

    def test_a_room_that_appears_in_the_sweep_is_used(self):
        """Room (generation): heads A (big, refused), B, C, with room for B only AFTER a spill inside the sweep is
        covered by test_sweep_room_census_1023; here the arena's copied pages make room for exactly the chain's
        FIRST node: the top is claimed and backed, the nodes below are then asked again (the generation moved) and
        backed too while the room lasts -- never refused by a stale answer."""
        arena = _LiveArena(slots=6500, secured=10)
        r = _run_sweep(30, detached=False, secured_only=True, arena=arena)
        self.assertEqual(r["stats"]["issued"], 10, "10 copied pages = room for 10 one-page nodes: all 10 backed")
        self.assertEqual(r["stats"]["refused"], 20)
        self.assertEqual(r["stats"]["unbacked"], 30)

    def test_separate_tops_are_treated_separately(self):
        """Two independent heads (two tops) at a full arena: each gets its own claim / its own question; a refused
        top answers only for ITS chain."""
        arena = _LiveArena(slots=6500)
        pool = _LivePool(arena)
        cache, (a, b, c) = _heads_tree([24, 24, 24])
        with contextlib.ExitStack() as st, _form_a_host(False):
            st.enter_context(envs.FLLIPER_PDFLIP_ROOM_SECURED_ONLY.override(True))
            stats = _sweep(cache, pool, [a, b, c])
        self.assertEqual(len(pool.claims), 1, "the first top's claim arms the skip, the others are asked, not claimed")
        self.assertEqual(stats["arena_full_skipped"], 2)
        self.assertEqual(stats["refused"], 3)
        self.assertGreaterEqual(stats["room_censuses"], 1)

    def test_a_refused_top_answers_only_for_its_chain(self):
        """Heads big (64 pages, refused by its claim), A and B (16 pages each); the arena can free 32 copied pages.
        The big head's refusal arms the skip but answers for ITS chain only: A and B are asked by their own size and
        claimed (room 32 -> 16 -> 0). A refusal keyed on 'a refusal happened in this sweep' would lose both."""
        arena = _LiveArena(slots=6500, secured=32)
        pool = _LivePool(arena)
        cache, (big, a, b) = _heads_tree([64, 16, 16])
        with contextlib.ExitStack() as st, _form_a_host(False):
            st.enter_context(envs.FLLIPER_PDFLIP_ROOM_SECURED_ONLY.override(True))
            stats = _sweep(cache, pool, [big, a, b])
        self.assertEqual(pool.claims, [big.hash_value[0], a.hash_value[0], b.hash_value[0]])
        self.assertEqual((stats["issued"], stats["refused"]), (2, 1))

    def test_a_group_ends_with_the_old_r12_state(self):
        """Form A GROUP (not detached): the ledger's distinct events and the shadow's ``absent`` set after the new
        sweep are the old sweep's -- every node of the chain, same state flags; the claims are gone, the notes stay. (Danger direction: a node the shadow never hears of.)"""
        old = _run_sweep(LIVE_CHAIN, detached=False, secured_only=False, memo=False, solo_gate=False)
        new = _run_sweep(LIVE_CHAIN, detached=False, secured_only=True)
        self.assertTrue(_events(new) == _events(old), "the same distinct (kind, depth, exists, kv, anchor) events")
        self.assertTrue({k[1] for k in new["absent"]} == {k[1] for k in old["absent"]})
        self.assertEqual(len(_events(new)), LIVE_CHAIN, "every node of the chain is noted")
        self.assertLessEqual(len(new["ledger"]), len(old["ledger"]), "a group writes what it wrote (F-R12 spares the solo host only)")

    def test_a_group_is_unchanged_by_the_solo_gate(self):
        """The gate acts on the detached solo host ONLY: a Form A group writes the same ledger with the switch on and off."""
        on = _run_sweep(LIVE_CHAIN, detached=False, secured_only=True, solo_gate=True)
        off = _run_sweep(LIVE_CHAIN, detached=False, secured_only=True, solo_gate=False)
        self.assertTrue(_seq(on) == _seq(off), "same events in the same order")
        self.assertEqual(on["refused"], off["refused"])
        self.assertTrue(on["ledger"])
        self.assertEqual(on["solo"]["skipped_state"] + on["solo"]["skipped_push"], 0)

    def test_the_solo_host_writes_no_shadow(self):
        """Detached Form B solo host (role() still 'host'): no ledger event, no ``absent`` entry, no ``record_state``
        walk -- and one refusal note per node instead of one per recursion level."""
        gated = _run_sweep(LIVE_CHAIN, detached=True, secured_only=True, solo_gate=True)
        ungated = _run_sweep(LIVE_CHAIN, detached=True, secured_only=True, solo_gate=False)
        self.assertEqual(gated["ledger"], [])
        self.assertEqual(gated["absent"], set())
        self.assertGreater(len(ungated["ledger"]), 0, "without the gate the host writes events nobody reads")
        # one note per node (the top by its claim, the nodes below by their own skip)
        self.assertLessEqual(sum(gated["refused"].values()), LIVE_CHAIN + 2)
        self.assertLess(sum(gated["refused"].values()), sum(ungated["refused"].values()))
        self.assertEqual((gated["stats"]["unbacked"], gated["stats"]["issued"], gated["stats"]["refused"]),
                         (LIVE_CHAIN, 0, LIVE_CHAIN))
        self.assertGreaterEqual(gated["solo"]["skipped_state"], LIVE_CHAIN - 1)
        print("\nP0 SOLO-GATE chain=%d ungated: notes=%s ledger=%d wall=%.1f ms | gated: notes=%s ledger=%d wall=%.1f ms"
              % (LIVE_CHAIN, ungated["refused"], len(ungated["ledger"]), ungated["wall_ms"], gated["refused"],
                 len(gated["ledger"]), gated["wall_ms"]))


class TestLiveLines(CustomTestCase):
    """The ON / BLOCKED lines carry their inputs; FEATURE-EFFECT lines exist for the three functions."""

    def _fe_lines(self):
        import re

        from flliper.srt import feature_effect as fe

        fe._STATE["t0"] = fe._clock() - 1e6   # the window is due
        return {re.search(r"name=(\S+)", x).group(1): x for x in fe.tick() if "name=p0-" in x}

    def setUp(self):
        from flliper.srt import feature_effect as fe
        from flliper.srt import formhp_p0_schedfree as p0

        fe.reset_for_tests()
        p0._SAID.clear()
        self.addCleanup(fe.reset_for_tests)   # the window clock and the registered features must not leak into other modules
        self.addCleanup(p0._SAID.clear)

    def _two_sweeps(self, detached, secured_only):
        """The second sweep is the live one: MEMO-LITE remembers the first sweep's refusal and asks the room question first."""
        arena = _LiveArena(slots=6500)
        pool = _LivePool(arena)
        cache, chain = _chain_tree(LIVE_CHAIN)
        with contextlib.ExitStack() as st, _form_a_host(detached):
            st.enter_context(envs.FLLIPER_PDFLIP_ROOM_SECURED_ONLY.override(secured_only))
            _sweep(cache, pool, chain)
            _sweep(cache, pool, chain)
            return pool

    def test_on_lines_with_inputs_and_the_feature_effect_lines_on_the_solo_host(self):
        with self.assertLogs(level="INFO") as cap:
            self._two_sweeps(True, True)
            lines = self._fe_lines()
        text = "\n".join(cap.output)
        for _l in cap.output:
            if "P0-SCHEDFREE" in _l:
                print("LIVE-LINE", _l.split(":", 2)[-1][:520])
        for _k, _l in lines.items():
            print("LIVE-LINE", _l[:520])
        self.assertIn("P0-SCHEDFREE ON fn=F1 claim_would_refuse", text)
        self.assertIn("uncopied_unreferenced=6500", text)
        self.assertIn("answer=refuse", text)
        self.assertIn("P0-SCHEDFREE ON fn=F2 publish_unbacked_sweep", text)
        self.assertIn("room_memo_hits=", text)
        self.assertIn("P0-SCHEDFREE ON fn=F-R12", text)
        self.assertIn("detached=1", text)
        self.assertEqual(set(lines), {"p0-room", "p0-sweep", "p0-r12"})
        self.assertRegex(lines["p0-sweep"], r"attempts=\d+ ")
        self.assertIn("verdict=", lines["p0-sweep"])
        self.assertIn("skipped_state=", lines["p0-r12"])

    def test_blocked_lines_name_their_reason(self):
        with self.assertLogs(level="INFO") as cap:
            self._two_sweeps(False, False)
        text = "\n".join(cap.output)
        self.assertIn("P0-SCHEDFREE BLOCKED fn=F-R12 reason=not_detached", text)
        self.assertIn("P0-SCHEDFREE BLOCKED fn=F1 claim_would_refuse reason=switch_off", text)

    def test_the_room_line_counts_a_wrong_room_answer(self):
        """With the old rule (switch off) the second sweep's room question says 'room' and the claim is refused: a wrong answer, the
        boot A defect measured; with F1 the same sweeps have none and answer 'refuse' (q_true)."""
        from flliper.srt import feature_effect as fe
        from flliper.srt import formhp_p0_schedfree as p0

        self._two_sweeps(False, False)
        old = self._fe_lines()["p0-room"]
        fe.reset_for_tests()
        p0._SAID.clear()
        self._two_sweeps(False, True)
        new = self._fe_lines()["p0-room"]
        o = dict(re.findall(r"(\w+)=(\S+)", old))
        n = dict(re.findall(r"(\w+)=(\S+)", new))
        self.assertGreaterEqual(int(o["q_false_refused"]), 1)
        self.assertEqual(int(n.get("q_false_refused", 0)), 0)
        self.assertGreaterEqual(int(n["q_true"]), LIVE_CHAIN - 1)


# --------------------------------------------------------------------------- F-R12 on the module itself
class TestR12SoloGate(CustomTestCase):
    def _node(self):
        cache, chain = _chain_tree(4)
        return cache, chain[-1]

    def test_record_state_group_appends_one_event_and_the_solo_host_none(self):
        cache, node = self._node()
        with _form_a_host(False):
            r12.record_state(cache, node, why="parent_unbacked")
            self.assertEqual(len(r12._S.ledger), 1)
            self.assertEqual(len(r12._S.absent), 1)
        with _form_a_host(True):
            with mock.patch.object(r12, "node_key", side_effect=AssertionError("walked to the root")):
                r12.record_state(cache, node, why="parent_unbacked")
            self.assertEqual(r12._S.ledger, [])
            self.assertEqual(r12._S.absent, set())
            self.assertEqual(r12.solo_stats()["skipped_state"], 1)

    def test_every_ledger_writer_is_gated_on_the_solo_host(self):
        cache, node = self._node()
        with _form_a_host(True):
            r12._push((r12.L3, "h", 1, 1, 1, 0))
            self.assertEqual(r12._S.ledger, [])
            self.assertEqual(r12.solo_stats()["skipped_push"], 1)
        with _form_a_host(False):
            r12._push((r12.L3, "h", 1, 1, 1, 0))
            self.assertEqual(len(r12._S.ledger), 1)

    def test_the_ledger_is_bounded_when_the_gate_is_off_on_the_solo_host(self):
        with _form_a_host(True), envs.FLLIPER_PDFLIP_R12_SOLO_NO_LEDGER.override(False):
            r12._SOLO["gate"] = None
            n = r12.LEDGER_UNCONSUMED_MAX * 3
            for i in range(n):
                r12._push((r12.STATE, "h", i, 1, 0, 0))
            self.assertLessEqual(len(r12._S.ledger), r12.LEDGER_UNCONSUMED_MAX)
            self.assertGreaterEqual(r12.solo_stats()["dropped_cap"], 1)
            self.assertEqual(r12._S.ledger[-1][2], n - 1, "the newest events are kept")

    def test_a_group_ledger_is_never_cut(self):
        with _form_a_host(False):
            n = r12.LEDGER_UNCONSUMED_MAX + 100
            for i in range(n):
                r12._push((r12.STATE, "h", i, 1, 0, 0))
            self.assertEqual(len(r12._S.ledger), n, "rank agreement: a Form A group drains, never drops")

    def test_role_is_read_from_the_environment_once_on_the_solo_host(self):
        """role()/shadow_active() cached per plan on the detached host: no ``os.environ`` read per refusal;
        everywhere else every call reads it (as before)."""
        field = envs.FLLIPER_PDFLIP_ENABLE_FORM_A_HOST_SHADOW
        reads = []
        real_get = type(field).get

        def counting_get(self):
            if self is field:
                reads.append(1)
            return real_get(self)

        with mock.patch.object(type(field), "get", counting_get):
            with _form_a_host(True):
                reads.clear()
                for _ in range(200):
                    self.assertEqual(r12.role(), "host")
                self.assertLessEqual(len(reads), 1)
            with _form_a_host(False):
                reads.clear()
                for _ in range(20):
                    self.assertEqual(r12.role(), "host")
                self.assertEqual(len(reads), 20)

    def test_the_cache_follows_the_plan(self):
        with _form_a_host(True):
            self.assertEqual(r12.role(), "host")
            rank_role.set_form_a_role_plan(None, 0)
            self.assertIsNone(r12.role(), "no plan: no role, whatever was cached")
            rank_role.set_form_a_role_plan(rank_role.RankRolePlan(("host", "worker", "worker")), 1)
            self.assertEqual(r12.role(), "worker")


# --------------------------------------------------------------------------- review fixes (paket0-review-1103.md): B1/T1, T2, B2, B3, B4, B5, B6, B7
class TestReviewFixes(CustomTestCase):
    def _refusing_pool(self, arena):
        pool = _LivePool(arena)
        pool.alloc_write = lambda hashes: (pool.claims.append(hashes[0]), None)[1]   # the claim refuses whatever the census says
        return pool

    def test_t1_b1_a_claim_the_census_did_not_expect_to_refuse_is_one_claim_per_top(self):
        """THE OVER-ESTIMATE (keep list / fill protection / pins / S109-A3): the census says room for 10 pages, the claim refuses anyway.
        Review: 30 claims and 29-30 F1 censuses per sweep, 0 memo hits. Now: the refused claim marks its top, the chain answers from
        the memo: 1 claim, no census, every node counted refused."""
        arena = _LiveArena(slots=6500, secured=10)
        pool = self._refusing_pool(arena)
        cache, chain = _chain_tree(30)
        with contextlib.ExitStack() as st, _form_a_host(True):
            st.enter_context(envs.FLLIPER_PDFLIP_ROOM_SECURED_ONLY.override(True))
            stats = _sweep(cache, pool, chain)
        self.assertEqual(len(pool.claims), 1, "one claim for the top")
        self.assertEqual(stats.get("room_censuses", 0), 0, "no F1 census per node")
        self.assertGreaterEqual(stats.get("room_memo_hits", 0), 28)
        self.assertEqual((stats["unbacked"], stats["issued"], stats["refused"]), (30, 0, 30))

    def test_t1_b1_the_note_is_void_after_a_room_change(self):
        """The refusal belongs to its room generation: a spill that frees room after the refused claim makes the next node ask again."""
        arena = _LiveArena(slots=6500, secured=10)
        pool = self._refusing_pool(arena)
        cache, chain = _chain_tree(6)
        spills = []

        def spill(self_, p, n, claimer=None):
            spills.append(claimer.id)
            return 5 if len(spills) == 1 else 0   # the first room question's spill frees room

        with contextlib.ExitStack() as st, _form_a_host(True):
            st.enter_context(envs.FLLIPER_PDFLIP_ROOM_SECURED_ONLY.override(True))
            _sweep(cache, pool, chain, spill=spill)
        self.assertGreaterEqual(len(pool.claims), 2, "after the spill released room the top was claimed again, not answered from a stale memo")

    def test_t2_liveness_over_sweeps_full_then_copied(self):
        """Nothing stays un-backed while the write-behind copies: a full arena of uncopied pages = no claims after the first sweep;
        10 pages copied -> the claims set in and back 10 nodes; 25 more -> the chain is backed."""
        arena = _LiveArena(slots=6500, secured=0)
        pool = _LivePool(arena)
        cache, chain = _chain_tree(30)
        out = []
        with contextlib.ExitStack() as st, _form_a_host(True):
            st.enter_context(envs.FLLIPER_PDFLIP_ROOM_SECURED_ONLY.override(True))
            st.enter_context(envs.FLLIPER_PDFLIP_R12_SOLO_NO_LEDGER.override(True))
            for i in range(3):
                c0 = len(pool.claims)
                s_ = _sweep(cache, pool, chain)
                out.append((len(pool.claims) - c0, s_["issued"], s_["refused"]))
            arena.secured = 10
            arena._publish()
            c0 = len(pool.claims)
            s_ = _sweep(cache, pool, chain)
            out.append((len(pool.claims) - c0, s_["issued"], s_["refused"]))
            arena.secured += 25
            arena._publish()
            c0 = len(pool.claims)
            s_ = _sweep(cache, pool, chain)
            out.append((len(pool.claims) - c0, s_["issued"], s_["refused"]))
        self.assertEqual(out[0][1:], (0, 30))
        self.assertEqual(out[1][0], 0)
        self.assertEqual(out[2][0], 0)
        self.assertEqual(out[3][1], 10, "10 copied pages: 10 nodes backed")
        self.assertEqual(out[4][1:], (20, 0), "the rest of the chain is backed once room exists")

    def test_b2_the_audit_claim_checks_a_refuse_and_a_wrong_one_is_harm(self):
        """A 'refuse' answer that the audit claim refutes (the claim SUCCEEDS) is counted and the line says HARM."""
        from flliper.srt import feature_effect as fe
        from flliper.srt import formhp_p0_schedfree as p0

        fe.reset_for_tests()
        self.addCleanup(fe.reset_for_tests)
        arena = _LiveArena(slots=6500, secured=6500)   # plenty of copied pages: every claim succeeds
        pool = _LivePool(arena)
        pool.claim_would_refuse = lambda hashes, room_cache=None: True   # the WRONG answer
        cache, chain = _chain_tree(6)
        cache.__dict__["_pdflip_refused_memo_d"] = {n.id: True for n in chain}   # MEMO-LITE asks the room question before the first claim
        with contextlib.ExitStack() as st, _form_a_host(True), mock.patch.object(p0, "AUDIT_EVERY", 1):
            _sweep(cache, pool, chain)
            fe._STATE["t0"] = fe._clock() - 1e6
            line = [x for x in fe.tick() if "name=p0-room" in x][0]
        self.assertEqual(len(pool.claims), 1, "only the audited node was claimed, the rest was answered by the (wrong) question")
        self.assertIn("refuse_wrong=1", line)
        self.assertIn("verdict=HARM", line)

    def test_b2_a_right_refuse_stays_ok_and_is_audited(self):
        from flliper.srt import feature_effect as fe
        from flliper.srt import formhp_p0_schedfree as p0

        fe.reset_for_tests()
        self.addCleanup(fe.reset_for_tests)
        arena = _LiveArena(slots=6500, secured=0)
        pool = _LivePool(arena)
        cache, chain = _chain_tree(8)
        with contextlib.ExitStack() as st, _form_a_host(True), mock.patch.object(p0, "AUDIT_EVERY", 1):
            st.enter_context(envs.FLLIPER_PDFLIP_ROOM_SECURED_ONLY.override(True))
            _sweep(cache, pool, chain)
            _sweep(cache, pool, chain)   # the 2nd sweep: MEMO-LITE asks first, the audit claim refuses
            fe._STATE["t0"] = fe._clock() - 1e6
            line = [x for x in fe.tick() if "name=p0-room" in x][0]
        self.assertIn("refuse_wrong=0", line)
        self.assertIn("verdict=OK", line)
        self.assertRegex(line, r"refuse_audit=[1-9]")

    def test_b3_record_transit_on_the_solo_host_releases_at_once(self):
        cache, chain = _chain_tree(3)
        with _form_a_host(True):
            self.assertFalse(r12.record_transit(cache, chain[-1]), "no broadcast to defer to: the caller releases the transit rows")
            self.assertEqual(r12._S.ledger, [])
            self.assertEqual(r12.solo_stats()["transit_kept"], 1)
            self.assertFalse(r12.await_complete(cache, chain[-1], fallback_transit=True), "the pre-cut decision at once")
            self.assertEqual(len(r12._S.rebind_wait), 0, "the rebind wait list takes nothing the solo host never retries")
        with _form_a_host(False):
            self.assertTrue(r12.record_transit(cache, chain[-1]), "a Form A group defers to its broadcast as before")
            self.assertEqual(len(r12._S.ledger), 1)
            self.assertTrue(r12.await_complete(cache, chain[-1], fallback_transit=True))

    def test_b4_the_sweep_line_measures_futile_sweeps_and_names_the_wall_share(self):
        from flliper.srt import feature_effect as fe
        from flliper.srt import formhp_p0_schedfree as p0

        fe.reset_for_tests()
        self.addCleanup(fe.reset_for_tests)
        p0.sweep_end(None, {"unbacked": 10, "issued": 10, "sweep_ms": 60.0}, 10, False)   # a healthy turn end with real claims
        p0.sweep_end(None, {"unbacked": 10, "issued": 0, "sweep_ms": 4.0, "arena_full_skipped": 9}, 1, False)   # a futile sweep
        fe._STATE["t0"] = fe._clock() - 1e6
        line = [x for x in fe.tick() if "name=p0-sweep" in x][0]
        f = dict(re.findall(r"(\w+)=(\S+)", line))
        self.assertEqual(f["futile"], "1")
        self.assertEqual(f["p90"], "4.00", "the healthy 60 ms sweep is not the metric")
        self.assertEqual(f["sweep_ms_sum"], "64")
        self.assertIn("wall_share=", line)

    def test_b5_the_corrected_room_is_cached_whatever_the_old_rule_said(self):
        import tempfile
        from pathlib import Path

        if shutil.which("gcc") is None:
            self.skipTest("needs gcc")
        a, be = _real_arena(Path(tempfile.mkdtemp()), 64, secured=range(8))
        pool = _pool(a, be)
        cache = {"gen": 0, "room": None, "room_gen": -1}
        self.assertTrue(pool.claim_would_refuse(["x%d" % i for i in range(100)], room_cache=cache))   # more than the old room (64)
        self.assertEqual(cache["room"], 8, "F1 corrected the cached room")
        self.assertTrue(pool.claim_would_refuse(["y%d" % i for i in range(20)], room_cache=cache),
                        "a smaller top of the same generation is not given the over-estimate")

    def test_b6_the_on_line_names_the_real_role(self):
        from flliper.srt import feature_effect as fe
        from flliper.srt import formhp_p0_schedfree as p0

        fe.reset_for_tests()
        self.addCleanup(fe.reset_for_tests)
        p0._SAID.clear()
        self.addCleanup(p0._SAID.clear)
        with self.assertLogs(level="INFO") as cap:
            with _form_a_host(True):
                r12.solo_no_ledger()
        self.assertIn("P0-SCHEDFREE ON fn=F-R12", "\n".join(cap.output))
        self.assertIn("role=host", "\n".join(cap.output))
        p0._SAID.clear()
        with self.assertLogs(level="INFO") as cap:
            prev = (rank_role._INSTALLED_PLAN, rank_role._INSTALLED_RANK, formhp_detach._HOST_DETACHED)
            formhp_detach._HOST_DETACHED = True
            rank_role.set_form_a_role_plan(None, 0)
            r12._reset_state_for_tests()
            try:
                r12.solo_no_ledger()
            finally:
                rank_role._INSTALLED_PLAN, rank_role._INSTALLED_RANK, formhp_detach._HOST_DETACHED = prev
                r12._reset_state_for_tests()
        text = "\n".join(cap.output)
        self.assertIn("BLOCKED fn=F-R12 reason=no_shadow_role", text)
        self.assertNotIn("ON fn=F-R12", text)

    def test_b7_a_silent_false_is_named(self):
        from flliper.srt import formhp_p0_schedfree as p0

        p0._SAID.clear()
        self.addCleanup(p0._SAID.clear)
        arena = _LiveArena(slots=64)
        pool = _LivePool(arena)
        cache, chain = _chain_tree(3)
        with self.assertLogs(level="INFO") as cap:
            with mock.patch.object(UnifiedRadixCache, "_pdflip_direct_pool", lambda self: None):
                self.assertFalse(cache._pdflip_full_arena_refuses(chain[-1]))
            pool._real.arena = None
            self.assertFalse(pool._real.claim_would_refuse(["x"]))
        text = "\n".join(cap.output)
        self.assertIn("BLOCKED fn=F1 claim_would_refuse reason=no_pool", text)
        self.assertIn("BLOCKED fn=F1 claim_would_refuse reason=no_arena", text)


if __name__ == "__main__":
    unittest.main()
