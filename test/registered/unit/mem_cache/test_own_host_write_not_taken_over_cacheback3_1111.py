"""formhp-cacheback3-1111: a claim THIS process holds with the role host-write is its own pending write -- the three L3-fill takeovers leave it alone.

hf6o (boot ..._7d55d023c6_1111_231445.D.log): ``L3-FILL SELF-JOIN own=808 taken=808`` (holders ``pid1086/host-write``, pid1086 = the host itself), ``STALE-CLAIM-REAP
reaped=553`` (age 1468 ms), then 14x ``CHAINMISS ORPHAN-UNPROVEN`` (orphaned_pages 61/64/44/...): the copier's ack of those writes came back 3..6 (``ARENA-COMPLETE LOST
stale_reaped=64``, ``A2 LOST-ROWS``) and, where the fill's fresh slot was not COMPLETE yet, the nodes' rows were ORPHANED -- the root of the CHAINMISS marks that cut
whole 107k-token chains (rid c37805a4, 109 184 tokens, MATCH-CUT node=369). Real ShmArena, the real takeover functions; a foreign writer (another pid, or an own claim past
the hold) is taken as before (test_pdflip_h54_park_join_1015)."""
from __future__ import annotations

import os
import time

import pytest

from flliper.srt.environ import envs
from flliper.srt.mem_cache import hicache_storage as hs
from flliper.srt.mem_cache.storage.file import hicache_arena as ha
from flliper.srt.mem_cache.storage.file.hicache_arena import ShmArena

TOTAL = 4096


@pytest.fixture
def arena(tmp_path):
    a = ShmArena(str(tmp_path / "kv.bin"), TOTAL, 32)
    yield a
    a.close()


class _Pool:
    """The part of an ArenaMHAHostPool the takeover asks about: the arena and the writes in flight (``_pending``, popped by the ack / a failure / a release)."""

    def __init__(self, arena):
        from flliper.srt.mem_cache.pool_host import arena_pool as ap

        self.arena, self._pending, self._pending_mask = arena, {}, None
        ap._OWN_PENDING_POOLS.add(self)


@pytest.fixture
def pool(arena):
    return _Pool(arena)


def _own_host_write(arena, stems, pool=None):
    """Claims with the host-write role by THIS pid; ``pool`` (if given) holds them in flight, as the pool does between the claim and the ack."""
    got = arena.claim_slots(list(stems), [TOTAL] * len(stems), role=ha.ROLE_HOST_WRITE)
    rows = [(i, s, g) for i, (s, st, g) in enumerate(got) if st == 0]
    if pool is not None:
        for _i, s, g in rows:
            pool._pending[s] = (g, True)
    return rows


def test_self_join_leaves_an_own_pending_host_write_alone(arena, pool):
    """RED before: SELF-JOIN took every claim of its own pid (the host's own pending write-through) -- the ack was refused."""
    rows = _own_host_write(arena, ["a0", "a1"], pool)
    fresh, rest = hs._take_over_self_joins(arena, ["a0", "a1"], rows, TOTAL)
    assert fresh == [] and rest == rows
    # the writer's ack still completes its claim for everyone
    assert arena.complete_slots([s for _, s, _ in rows], [g for _, _, g in rows], [(0, TOTAL)]) == [1, 1]


def test_self_join_still_takes_an_own_l3fill_claim(arena):
    """The case SELF-JOIN exists for (an own fill nobody completes) is untouched."""
    got = arena.claim_slots(["f0"], [TOTAL], role=ha.ROLE_L3FILL)
    rows = [(0, got[0][0], got[0][2])]
    fresh, rest = hs._take_over_self_joins(arena, ["f0"], rows, TOTAL)
    assert len(fresh) == 1


def test_stale_reap_and_host_write_takeover_leave_an_own_pending_host_write_alone(arena, pool, monkeypatch):
    rows = _own_host_write(arena, ["b0", "b1"], pool)
    time.sleep(0.05)
    with envs.FLLIPER_PDFLIP_L3FILL_STALE_CLAIM_S.override(0.001):
        assert hs._reap_stale_live_joins(arena, ["b0", "b1"], rows, TOTAL) == []
    assert hs._take_over_host_write_joins(arena, ["b0", "b1"], rows, TOTAL, [None, None], []) == []
    assert [int(x[1]) for x in arena.find_slots(["b0", "b1"])] == [1, 1], "both claims stay CLAIMED, keyed, with their writer"
    assert arena.complete_slots([s for _, s, _ in rows], [g for _, _, g in rows], [(0, TOTAL)]) == [1, 1]


def test_the_ack_or_a_failure_ends_the_protection_by_event_not_by_clock(arena, pool):
    """The claim stays protected exactly while the pool has the write in flight; when a failure / release pops it (no ack will ever come) the very next takeover
    takes it -- no waiting for an age."""
    rows = _own_host_write(arena, ["c0"], pool)
    assert hs._own_live_host_writes(arena, rows) == {rows[0][1]}
    pool._pending.pop(rows[0][1])                                  # the write failed / was released: nothing waits for the claim any more
    assert hs._own_live_host_writes(arena, rows) == set()
    out = [None]
    got = hs._take_over_host_write_joins(arena, ["c0"], rows, TOTAL, out, [])
    assert len(got) == 1, "taken as before, immediately"


def test_an_own_host_write_no_pool_has_in_flight_is_a_lost_writer_and_taken(arena):
    rows = _own_host_write(arena, ["c1"])                          # claimed, but no pool of this process holds it in flight
    fresh, _rest = hs._take_over_self_joins(arena, ["c1"], rows, TOTAL)
    assert len(fresh) == 1


def test_no_clock_a_pending_entry_stays_protected_however_old(arena, pool):
    """No age limit (review of P, A1): the entry stands until the pop -- a copier backlog of any length never hands the claim to a takeover."""
    rows = _own_host_write(arena, ["c2"], pool)
    time.sleep(0.05)
    with envs.FLLIPER_PDFLIP_L3FILL_STALE_CLAIM_S.override(0.001):
        assert hs._own_live_host_writes(arena, rows) == {rows[0][1]}
        assert hs._reap_stale_live_joins(arena, ["c2"], rows, TOTAL) == []


def test_the_switch_off_is_the_old_takeover(arena, pool):
    rows = _own_host_write(arena, ["d0"], pool)
    with envs.FLLIPER_PDFLIP_L3FILL_OWN_HOST_WRITE.override(False):
        fresh, _rest = hs._take_over_self_joins(arena, ["d0"], rows, TOTAL)
    assert len(fresh) == 1


def test_a_host_write_of_another_pid_is_not_protected(arena, pool, monkeypatch):
    rows = _own_host_write(arena, ["e0"], pool)
    real = arena.claim_info
    monkeypatch.setattr(arena, "claim_info", lambda slots: [(s, g, a, pid + 1, r, o, st) for s, g, a, pid, r, o, st in real(slots)])
    assert hs._own_live_host_writes(arena, rows) == set(), "a foreign writer: H54 may take it"


def test_mutant_protecting_every_role_would_keep_an_own_l3fill_claim_from_the_self_join(arena, monkeypatch):
    """MUTANT: if the helper protected any role, SELF-JOIN could no longer take an own fill claim (the l3fill test above goes red)."""
    got = arena.claim_slots(["m0"], [TOTAL], role=ha.ROLE_L3FILL)
    rows = [(0, got[0][0], got[0][2])]
    monkeypatch.setattr(hs, "_own_live_host_writes", lambda a, r: {int(s) for _, s, _ in r})
    fresh, _rest = hs._take_over_self_joins(arena, ["m0"], rows, TOTAL)
    assert fresh == []


def test_a4_the_stale_reap_keeps_one_verdict_per_input_row(arena, pool):
    """A4 (review of P): after the own-write skip the verdict list still has one entry per input row (own_pending for the skipped), so JOIN-HELD keeps
    its verdicts (it prints them only when len(verdicts) == len(joined))."""
    own = _own_host_write(arena, ["v0"], pool)
    got = arena.claim_slots(["v1"], [TOTAL], role=ha.ROLE_L3FILL)
    other = [(1, got[0][0], got[0][2])]
    rows = [own[0], other[0]]
    time.sleep(0.05)
    verdicts: list = []
    with envs.FLLIPER_PDFLIP_L3FILL_STALE_CLAIM_S.override(0.001):
        hs._reap_stale_live_joins(arena, ["v0", "v1"], rows, TOTAL, verdicts=verdicts)
    assert len(verdicts) == len(rows), verdicts
    assert verdicts[0] == hs._VERDICT_OWN_PENDING and verdicts[1] != hs._VERDICT_OWN_PENDING, verdicts
    verdicts2: list = []
    with envs.FLLIPER_PDFLIP_L3FILL_STALE_CLAIM_S.override(0.001):
        hs._reap_stale_live_joins(arena, ["v0"], [own[0]], TOTAL, verdicts=verdicts2)
    assert verdicts2 == [hs._VERDICT_OWN_PENDING]
    assert "own_pending:1" in hs._join_held_text(arena, [own[0]], verdicts2)
