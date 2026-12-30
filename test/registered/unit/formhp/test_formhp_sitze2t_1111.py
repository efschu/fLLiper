# SPDX-License-Identifier: Apache-2.0
"""formhp-sitze2-1111 row-guard (boots with Xid 13: the warm verify faulted on two mapped seats, pairs_mapped 0/7, HOLD refused -- the OLD guard only
counted the batch against ``granted`` and never looked at WHERE the rows and the state ids sit). The guard now checks every request of the forward batch:
its row against ``posts.mapped_rows`` (rows ``0..mapped_rows-1`` have pages -- and after a FAILED map job the OLD ``mapped_rows`` is the standing bound,
``SeatPosts.apply`` raises at a mid post and only writes the new value at its end), and its state ids against the mapped zone pairs -- through the HOST
mirror of the allocator (the zone limits + the lowest-first draw, allocator/mamba.py), never by reading the CUDA tensors ``mamba_pool_idx`` /
``mamba_ping_pong_track_buffer`` (schedule_batch.py: shape (1)/(2) tensors -- a read is a sync). Violations name up to 8 lines and raise
``SeatRowOverrun``; the block of ``SEAT-POSTS``/``SEAT-ZONES`` lines is said once at the engage and again whenever mapped_rows or the mapped pairs move."""

from __future__ import annotations

import logging
import types

import pytest

from flliper.srt import formhp_seats as FS
from flliper.srt import formhp_statecache as S
from flliper.srt import formhp_vram_haus as H
from test_formhp_sitze2a_1111 import FreeCard, RoomBoss, RoomEx, _world  # noqa: F401  (the pattern's world: arena, card, boss)
from test_formhp_seats_dyn_1109 import FakeBoss, FakeOps, Fence, SyncExecutor, _alloc, _zp  # noqa: F401


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in (FS.ENV, FS.ENV_BASE, S.ENV, S.ENV_SPARE):
        monkeypatch.delenv(k, raising=False)
    S._STATE.clear()
    S._DETACHED.clear()
    S._DECLARED.clear()
    FS._RING.update(streams=[], arenas=[])
    FS.reset_for_tests()
    FS._ENGAGE.update(tried=False, why="")
    H.reset_for_tests()
    yield
    S._STATE.clear()
    S._DETACHED.clear()
    FS.reset_for_tests()
    H.reset_for_tests()


class Posts:
    """The span-mapped posts in miniature: ``mapped_rows`` and the ``posts`` list the SEAT-POSTS line reads."""

    def __init__(self, mapped_rows):
        self.mapped_rows = mapped_rows
        self.posts = [{"name": "req_to_token", "ptr": 0x1000, "kind": "rows", "rows": 32, "mapped": 96}]


class FailingPosts(Posts):
    """formhp-sitze2-1111 row-guard live (MAP FAILED pairs=[1]: tms_set_spans of req_to_token for 6 seats failed rc=-12): ``apply`` sets the
    posts' spans ONE BY ONE and raises at the first rc != 0 -- the earlier post has its wider rows already, ``mapped_rows`` only rises at the END."""

    def __init__(self, mapped_rows=5):
        super().__init__(mapped_rows)
        self.posts = [{"name": "spec_ring", "ptr": 0x1000, "kind": "slots", "rows": 32, "mapped": 96},
                      {"name": "req_to_token", "ptr": 0x2000, "kind": "rows", "rows": 32, "mapped": 48}]

    def apply(self, seats):
        for i, p in enumerate(self.posts):
            if i == 1:
                raise RuntimeError("tms_set_spans of req_to_token for 6 seats failed (rc=-12)")   # this post's spans were NOT set
            p["mapped"] = 4 * (int(seats) + 1)          # THIS post's spans are set (the first one keeps them after the raise)
        self.mapped_rows = int(seats) + 1               # only at the end -- a failed apply leaves the OLD bound standing
        return 0


class NoRead:
    """A CUDA tensor in miniature (``mamba_pool_idx`` shape (1)): every way of putting its number on the host asserts -- the guard must reach the state
    id through the HOST mirror only and never resolve this object."""

    def __int__(self):
        raise AssertionError("the guard resolved a state tensor through int() -- that is a device sync")

    def item(self):
        raise AssertionError("the guard resolved a state tensor through item() -- that is a device sync")

    def tolist(self):
        raise AssertionError("the guard resolved a state tensor through tolist() -- that is a device sync")

    def __index__(self):
        raise AssertionError("the guard resolved a state tensor through __index__ -- that is a device sync")

    def __getitem__(self, i):
        raise AssertionError("the guard resolved a state tensor through __getitem__ -- that is a device sync")


def _req(rid, row, state=None):
    return types.SimpleNamespace(rid=rid, req_pool_idx=row, mamba_pool_idx=state)


def _align(rt):
    """Mirror the mapped area onto the allocator the way ``_map_done`` does (host ints, no device): the test world then starts from a consistent book."""
    zp = rt.zp
    m = max(int(rt.mapped_pairs), int(rt._cap_pairs))
    rt.alloc.set_zone_limit(zp.hot_for_pairs(m), zp.a_cap, "hot")
    if zp.track_ids:
        rt.alloc.set_zone_limit(zp.a_cap + m * zp.step * zp.track_per_seat, zp.a_cap + zp.track_ids, "track")


def _guard_lines(caplog):
    return [r.getMessage() for r in caplog.records if "SEAT-ROW-GUARD" in r.getMessage()]


def _zone_lines(caplog):
    return [r.getMessage() for r in caplog.records if "SEAT-ZONES" in r.getMessage()]


# ------------------------------------------------------------------------------------------------------------------------------------------
# (a) a row above the mapped posts -> the named line and the raise
# ------------------------------------------------------------------------------------------------------------------------------------------
def test_a_a_row_above_the_mapped_posts_names_the_request_and_raises(monkeypatch, caplog):
    rt, card, log, boss = _world(3000.0, monkeypatch=monkeypatch)              # pairs0 = 1 pair mapped
    rt.mapper.ops.posts = Posts(5)
    _align(rt)
    batch = types.SimpleNamespace(reqs=[_req("rA", 7)])                        # row 7, the posts carry rows 0..4
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        with pytest.raises(FS.SeatRowOverrun, match="row above the mapped posts"):
            FS.guard(None, batch)
    lines = _guard_lines(caplog)
    assert len(lines) == 1 and "SEAT-ROW-GUARD rid=rA row=7 mapped_rows=5" in lines[0] and "pairs_mapped=1/" in lines[0]
    assert issubclass(FS.SeatRowOverrun, FS.SeatOverrun), "the old catches keep catching the row-guard raise"


# ------------------------------------------------------------------------------------------------------------------------------------------
# (b) every row inside the mapped area -> no raise, no line
# ------------------------------------------------------------------------------------------------------------------------------------------
def test_b_rows_inside_the_mapped_area_run_silently(monkeypatch, caplog):
    rt, card, log, boss = _world(3000.0, monkeypatch=monkeypatch)
    rt.mapper.ops.posts = Posts(5)
    _align(rt)
    batch = types.SimpleNamespace(reqs=[_req("r0", 0), _req("r1", 1), _req("r4", 4)])   # row mapped_rows-1 = 4 still fits
    FS.guard(None, batch)                                                       # outside the caplog window: the engage/guard block is already out
    assert FS.guard(None, batch) is None
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        FS.guard(None, batch)
    assert _guard_lines(caplog) == []


# ------------------------------------------------------------------------------------------------------------------------------------------
# (c) mapped_rows None (everything mapped: no posts / never trimmed) -> no check, no raise
# ------------------------------------------------------------------------------------------------------------------------------------------
def test_c_mapped_rows_none_checks_nothing(monkeypatch):
    rt, card, log, boss = _world(3000.0, monkeypatch=monkeypatch)
    rt.mapper.ops.posts = Posts(None)                                           # the posts were never trimmed: every row has pages
    _align(rt)
    assert FS.guard(None, types.SimpleNamespace(reqs=[_req("rA", 30)])) is None
    rt.mapper.ops.posts = None                                                  # no posts object at all: the same
    assert FS.guard(None, types.SimpleNamespace(reqs=[_req("rB", 30)])) is None


# ------------------------------------------------------------------------------------------------------------------------------------------
# (d) the state ids: the host int of the request against the mapped pairs; the allocator's limit as the host-wide mirror
# ------------------------------------------------------------------------------------------------------------------------------------------
def test_d_a_state_id_in_an_unmapped_hot_pair_raises_and_a_mapped_one_passes(monkeypatch, caplog):
    rt, card, log, boss = _world(3000.0, monkeypatch=monkeypatch)
    rt.mapper.ops.posts = Posts(5)
    _align(rt)
    zp = rt.zp
    last_mapped = zp.hot_for_pairs(rt.mapped_pairs)                             # the last hot id of the mapped pairs
    assert FS.guard(None, types.SimpleNamespace(reqs=[_req("rOk", 1, last_mapped)])) is None
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        with pytest.raises(FS.SeatRowOverrun, match="state id in an unmapped zone pair"):
            FS.guard(None, types.SimpleNamespace(reqs=[_req("rBad", 1, last_mapped + 1)]))   # the FIRST id of the next pair: no pages behind it
    assert any("SEAT-ROW-GUARD rid=rBad" in m and f"state_id={last_mapped + 1}" in m for m in _guard_lines(caplog))


def test_d_the_allocator_mirror_itself_catches_a_limit_above_the_mapped_pairs(monkeypatch, caplog):
    rt, card, log, boss = _world(3000.0, monkeypatch=monkeypatch)
    rt.mapper.ops.posts = Posts(5)
    _align(rt)
    rt.alloc.set_zone_limit(rt.zp.hot_for_pairs(2), rt.zp.a_cap, "hot")          # the allocator would hand out ids above the ONE mapped pair
    batch = types.SimpleNamespace(reqs=[_req("rM", 1, NoRead())])
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        with pytest.raises(FS.SeatRowOverrun, match="state id in an unmapped zone pair"):
            FS.guard(None, batch)
    assert any("SEAT-ROW-GUARD rid=rM row=1 mapped_rows=5 state_id=-" in m for m in _guard_lines(caplog))


def test_d_without_any_host_mirror_the_hint_is_said_once(monkeypatch, caplog):
    # a runtime the guard can still read (zone geometry, mapped pairs) whose allocator names NO host mirror at all
    rt = types.SimpleNamespace(zp=FS.ZonePlan(8, 1, 2, 3, 9, 4), mapper=types.SimpleNamespace(ops=None), alloc=types.SimpleNamespace(),
                               granted=4, mapped_pairs=1, _cap_pairs=1, engaged=True)
    FS.install(rt)
    batch = types.SimpleNamespace(reqs=[_req("rI", 1, NoRead())])
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        FS.guard(None, batch)
        FS.guard(None, batch)                                                    # the second call must not repeat the hint
    hints = [m for m in _guard_lines(caplog) if "state ids not checked: no host mirror" in m]
    assert len(hints) == 1, hints


# ------------------------------------------------------------------------------------------------------------------------------------------
# (e) SEAT-POSTS / SEAT-ZONES: once at the engage, again ONLY when mapped_rows / the mapped pairs move
# ------------------------------------------------------------------------------------------------------------------------------------------
def test_e_the_posts_and_zones_block_is_said_once_and_again_on_a_change(monkeypatch, caplog):
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        rt, card, log, boss = _world(3000.0, monkeypatch=monkeypatch)            # the engage ran inside the window: its block is said there
        assert len(_zone_lines(caplog)) >= 1 and "pairs_mapped=" in _zone_lines(caplog)[-1]
        n0 = len(_zone_lines(caplog))
        rt.mapper.ops.posts = Posts(5)                                           # mapped_rows moves: none -> 5
        FS.guard(None, types.SimpleNamespace(reqs=[_req("rE", 1)]))
        posts_lines = [r.getMessage() for r in caplog.records if "SEAT-POSTS" in r.getMessage()]
        assert len(posts_lines) == len(_zone_lines(caplog)) - n0 == 1, "one block for the change of mapped_rows"
        assert posts_lines[-1].startswith("FORMHP-SEATS SEAT-POSTS name=req_to_token ptr=0x1000 kind=rows rows=32 mapped_rows=5 mapped_bytes=96")
        FS.guard(None, types.SimpleNamespace(reqs=[_req("rE", 1)]))              # nothing moved: silence
        assert len(_zone_lines(caplog)) == n0 + 1
        rt.mapped_pairs = rt._cap_pairs = 2                                      # a map job finished: one pair more
        FS.guard(None, types.SimpleNamespace(reqs=[_req("rE", 1)]))
        assert len(_zone_lines(caplog)) == n0 + 2 and "pairs_mapped=2/" in _zone_lines(caplog)[-1]
        FS.guard(None, types.SimpleNamespace(reqs=[_req("rE", 1)]))              # once per JOB, not once per round
        assert len(_zone_lines(caplog)) == n0 + 2


# ------------------------------------------------------------------------------------------------------------------------------------------
# (f) the old count check stands unchanged: bs above granted -> SeatOverrun BEFORE any row work
# ------------------------------------------------------------------------------------------------------------------------------------------
def test_f_the_bs_above_granted_check_stays_first_and_unchanged(monkeypatch, caplog):
    rt, card, log, boss = _world(3000.0, monkeypatch=monkeypatch)                # granted 4 seats
    assert rt.granted == 4
    assert FS.guard(None, types.SimpleNamespace(reqs=list(range(4)))) is None    # the plain-int requests of the old suites: rows not carried -> skipped
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        with pytest.raises(FS.SeatOverrun, match="with 4 seats granted") as exc:       # bs 5 > granted 4: the OLD line, the OLD class (the message IS the line)
            FS.guard(None, types.SimpleNamespace(reqs=list(range(5))))
    assert "of 3 zone pairs mapped" in str(exc.value)                             # the old wording, byte for byte
    assert not any("SEAT-ROW-GUARD" in r.getMessage() for r in caplog.records), "the count check fires before the row-guard work"


# ------------------------------------------------------------------------------------------------------------------------------------------
# (g) no GPU sync: the guard reads host facts only and never resolves the state tensors
# ------------------------------------------------------------------------------------------------------------------------------------------
def test_g_the_guard_never_resolves_the_state_tensors(monkeypatch, caplog):
    rt, card, log, boss = _world(3000.0, monkeypatch=monkeypatch)
    rt.mapper.ops.posts = Posts(5)
    _align(rt)
    hot = NoRead()
    batch = types.SimpleNamespace(reqs=[types.SimpleNamespace(rid="rG", req_pool_idx=2, mamba_pool_idx=hot, mamba_ping_pong_track_buffer=NoRead())])
    with caplog.at_level(logging.INFO, logger=FS.logger.name):                   # any method the guard called on the tensors would raise here
        assert FS.guard(None, batch) is None
    assert _guard_lines(caplog) == [], "an aligned mirror names nothing"


# ------------------------------------------------------------------------------------------------------------------------------------------
# (h) live: the map job FAILED mid ``apply`` -- the guard checks against the OLD mapped_rows that stands
# ------------------------------------------------------------------------------------------------------------------------------------------
def test_h_after_a_failed_map_the_guard_checks_against_the_old_mapped_rows(monkeypatch, caplog):
    rt, card, log, boss = _world(3000.0, monkeypatch=monkeypatch)
    posts = FailingPosts(5)
    rt.mapper.ops.posts = posts
    _align(rt)
    with pytest.raises(RuntimeError, match="rc=-12"):                            # the MAP FAILED line's cause: apply died at the SECOND post
        posts.apply(6)
    assert posts.mapped_rows == 5, "apply sets mapped_rows only at its end -- the failed job leaves the old bound"
    assert posts.posts[0]["mapped"] == 28 and posts.posts[1]["mapped"] == 48      # the first post kept its wider spans, the second kept its old ones
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        assert FS.guard(None, types.SimpleNamespace(reqs=[_req("rH", 4)])) is None   # row 4 < the old bound: still on pages
        with pytest.raises(FS.SeatRowOverrun, match="row above the mapped posts"):   # row 5 >= the old bound the failed job left
            FS.guard(None, types.SimpleNamespace(reqs=[_req("rH2", 5)]))
    assert any("SEAT-ROW-GUARD rid=rH2 row=5 mapped_rows=5" in m for m in _guard_lines(caplog))


# ------------------------------------------------------------------------------------------------------------------------------------------
# (i) formhp-sitze2-1111 row-guard lifecycle: the guard over the REAL seat lifecycle -- the world of test_formhp_sitze2a_1111 (arena, card, boss), the real
# MambaSlotAllocator, rt.want / rt.tick / rt.drain, the SyncExecutor as the map thread. NO hand-set limits: the posts object follows the jobs the way
# SeatPosts does. Every point of the seat's life -- after the engage, after the grown pair set, with a map job in flight, mid-shrink and after the shrink
# read, after a STRANDED shrink and after the re-grow -- runs with requests on the GRANTED seats only (rows below posts.mapped_rows, host state ids inside
# the mapped pairs). The guard must stay silent at EVERY point: a false alarm would cut a live request out of the forward batch mid-operation.
# ------------------------------------------------------------------------------------------------------------------------------------------
class LifecyclePosts:
    """formhp-sitze2-1111 row-guard lifecycle: the span-mapped posts the jobs drive. ``apply`` runs at EVERY job end (``FakeOps.apply_posts`` delegates to
    it) and carries the formula of ``SeatPosts.apply`` / ``SeatPosts._keep``: rows ``0..seats`` stay mapped, ``mapped_rows = seats + 1`` -- set only at the
    END of ``apply``. The test pins the formula against ``SeatPosts._keep`` wherever a job end is read."""

    def __init__(self, mapped_rows):
        self.mapped_rows = int(mapped_rows)
        self.posts = [{"name": "req_to_token", "ptr": 0x2000, "kind": "rows", "rows": 12, "mapped": 2 * int(mapped_rows)},
                      {"name": "spec_ring", "ptr": 0x1000, "kind": "slots", "rows": 8, "mapped": int(mapped_rows)}]

    def apply(self, seats):
        keep = int(seats) + 1                       # SeatPosts._keep(seats): rows 0..seats, row 0 is the padding row
        for p in self.posts:
            p["mapped"] = keep * p["rows"]          # the post's mapped bytes follow the kept rows
        self.mapped_rows = keep                     # SeatPosts.apply writes it only at the end of apply
        return 0


def test_i_the_row_guard_stays_silent_across_the_whole_real_seat_lifecycle(monkeypatch, caplog):
    rt, card, log, boss = _world(3000.0, monkeypatch=monkeypatch)              # cap 8 seats, the engage left ONE pair mapped -> 4 seats granted
    zp = rt.zp
    assert rt.granted == zp.seats_for_pairs(1) == 4 and rt.mapped_pairs == rt._cap_pairs == 1

    posts = LifecyclePosts(FS.SeatPosts._keep(rt.granted))                     # the boot's posts carry rows 0..granted -- the formula of SeatPosts._keep
    ops = rt.mapper.ops
    ops.posts = posts
    ops.apply_posts = lambda seats: posts.apply(seats)                         # FakeOps.apply_posts -> posts.apply: every job end re-bounds mapped_rows
    _align(rt)                                                                 # the allocator's host mirror onto the mapped pairs (what _map_done does for real later on)
    ex = SyncExecutor()
    rt.mapper._executor = lambda: ex                                           # a hold-able map thread: an unfinished job stays visible on rt.inflight

    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        # -- (1) after the engage: two seats' requests, rows 1..2 inside rows 0..4, the hot ids of the ONE mapped pair ------------------------------
        two = types.SimpleNamespace(reqs=[_req("s1", 1, zp.hot_pair_ids(0)[0]), _req("s2", 2, zp.hot_pair_ids(0)[1])])
        assert FS.guard(None, two) is None
        assert _guard_lines(caplog) == []

        # -- (3) a MAP job in flight: the executor does not run it; the requests sit on the already-granted seats -----------------------------------
        ex.hold = True
        assert rt.want(9) == 4 and rt.inflight is not None and rt.map_pending()
        assert FS.guard(None, two) is None                                     # rows <= the OLD granted, ids <= hot_for_pairs(max(mapped, cap)) -- silent
        assert _guard_lines(caplog) == []

        # -- (2) the job's end: every pair mapped, rows up to the granted eight, ids up to hot_for_pairs(3) ----------------------------------------
        ex.release()                                                           # the job ran on the map thread: apply_posts(8) -> mapped_rows = SeatPosts._keep(8)
        assert posts.mapped_rows == FS.SeatPosts._keep(zp.seats_for_pairs(zp.pairs)) == zp.seats_for_pairs(zp.pairs) + 1 == 9
        rt.tick(2)                                                             # reads the mailbox (drain inside): the admission cap opens with the map
        assert rt.granted == zp.seats_for_pairs(zp.pairs) == 8 and rt.mapped_pairs == rt._cap_pairs == zp.pairs and rt.inflight is None
        wide = types.SimpleNamespace(reqs=[_req(f"w{i}", i, i) for i in range(1, 9)])          # rows and ids 1..8: inside the mapped rows and pairs
        assert FS.guard(None, wide) is None
        assert _guard_lines(caplog) == []

        # -- (4) the shrink at the request end, mid-JOB: cap_pairs already at the target, mapped_pairs still the standing bound ----------------------
        rt.note_request_end()
        ex.hold = True
        rt.tick(2)                                                             # live 2 needs 0 pairs: the instruction shrinks, the UNMAP job is posted (held)
        assert rt.inflight is not None and rt.inflight.kind == "unmap" and rt._cap_pairs == 0 and rt.mapped_pairs == zp.pairs
        assert rt.granted == zp.seats_for_pairs(0) == 2
        assert FS.guard(None, two) is None                                     # ids 4,5 sit on pairs the RUNNING job is about to unmap -- the pages still
        assert _guard_lines(caplog) == []                                      # stand (max(mapped_pairs, cap_pairs) = 3 -> hot ids up to 9 are on pages)
        ex.release()
        rt.tick(2)                                                             # reads the UNMAP: committed, the cap pairs are the mapped pairs again
        assert rt.granted == 2 and rt.mapped_pairs == rt._cap_pairs == 0
        assert posts.mapped_rows == FS.SeatPosts._keep(zp.seats_for_pairs(0)) == zp.seats_for_pairs(0) + 1 == 3
        small = types.SimpleNamespace(reqs=[_req("s1", 1, int(rt.alloc.alloc_hot(1))), _req("s2", 2, int(rt.alloc.alloc_hot(1)))])
        for r in small.reqs:                                                   # the REAL lowest-first draw stays inside the mapped hot range
            assert int(r.mamba_pool_idx) <= zp.hot_for_pairs(0) == zp.a_floor
        assert FS.guard(None, small) is None
        assert _guard_lines(caplog) == []

        # -- grow back, then a STRANDED shrink: a request holds a ROW above the new seat count; the pair stays mapped, its row is < mapped_rows -----
        ex.hold = True
        assert rt.want(5) == 2                                                 # 5 seats -> pairs_for(5) = 2 pairs
        assert rt.inflight is not None and list(rt.inflight.pairs) == [0, 1]
        ex.release()
        rt.tick(4)
        assert rt.granted == zp.seats_for_pairs(2) == 6 and rt.mapped_pairs == rt._cap_pairs == 2
        assert posts.mapped_rows == zp.seats_for_pairs(2) + 1 == 7
        # four live requests: rows 1, 2, 3 and 5; rows 5 is above the shrink's new seat count (seats_for_pairs(1) = 4) and held -> STRANDED
        four = types.SimpleNamespace(reqs=[_req("t1", 1, zp.hot_pair_ids(0)[0]), _req("t2", 2, zp.hot_pair_ids(0)[1]),
                                           _req("t3", 3, zp.hot_pair_ids(1)[0]), _req("t5", 5, zp.hot_pair_ids(1)[1])])
        assert FS.guard(None, four) is None
        assert _guard_lines(caplog) == []
        rt.req_pool = types.SimpleNamespace(free_slots=[0, 1, 2, 3, 4], _alloc_size=6)          # row 5 is NOT free: a live request holds it
        rt.note_request_end()
        rt.tick(4)                                                             # live 4 fits 4 seats -> the row check refuses the shrink: STRANDED
        assert rt.stats["stranded"] == 1 and rt.mapped_pairs == rt._cap_pairs == 2 and rt.granted == 6
        assert posts.mapped_rows == 7, "the stranded shrink never ran its posts: the bound of the standing pairs stays"
        assert FS.guard(None, four) is None                                    # the held row 5 < mapped_rows 7 and its id 7 <= hot_for_pairs(2): silent
        assert _guard_lines(caplog) == []

        # -- (6) after the re-grow: the third pair joins, rows up to 8, ids up to hot_for_pairs(3) = 9 ------------------------------------------------
        ex.hold = True
        assert rt.want(9) == 6
        assert rt.inflight is not None and list(rt.inflight.pairs) == [2]
        ex.release()
        rt.tick(4)
        assert rt.granted == zp.seats_for_pairs(zp.pairs) == 8 and rt.mapped_pairs == rt._cap_pairs == zp.pairs
        assert posts.mapped_rows == FS.SeatPosts._keep(zp.seats_for_pairs(zp.pairs)) == zp.seats_for_pairs(zp.pairs) + 1 == 9
        eight = types.SimpleNamespace(reqs=[_req(f"e{i}", i, min(i, zp.hot_for_pairs(zp.pairs))) for i in range(1, 9)])
        assert FS.guard(None, eight) is None
        assert _guard_lines(caplog) == []
    assert not any("SEAT-ROW-GUARD" in r.getMessage() for r in caplog.records)   # the WHOLE lifecycle says no guard line at all


# ------------------------------------------------------------------------------------------------------------------------------------------
# (j) the negative on the same lifecycle: with the pair set GROWN (point (2) of test_i), a request whose row IS posts.mapped_rows -- the first row WITHOUT
# pages behind it -- raises SeatRowOverrun naming that request; the row just below (== granted, mapped_rows - 1) still runs silently.
# ------------------------------------------------------------------------------------------------------------------------------------------
def test_j_at_the_grown_state_a_row_on_mapped_rows_itself_raises(monkeypatch, caplog):
    rt, card, log, boss = _world(3000.0, monkeypatch=monkeypatch)              # the same world: the grow of point (2) runs the same way
    zp = rt.zp
    posts = LifecyclePosts(FS.SeatPosts._keep(rt.granted))
    ops = rt.mapper.ops
    ops.posts = posts
    ops.apply_posts = lambda seats: posts.apply(seats)
    _align(rt)
    rt.want(9)                                                                 # the growing card fits: the map job runs through the SyncExecutor at once
    rt.tick(2)
    assert rt.granted == zp.seats_for_pairs(zp.pairs) == 8 and posts.mapped_rows == zp.seats_for_pairs(zp.pairs) + 1 == 9
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        ok = types.SimpleNamespace(reqs=[_req("w8", zp.seats_for_pairs(zp.pairs), zp.hot_for_pairs(zp.pairs))])   # row 8 = mapped_rows - 1: the LAST mapped row
        assert FS.guard(None, ok) is None                                      # granted 8 seats, ids <= hot_for_pairs(3) = 9
        assert _guard_lines(caplog) == []
        with pytest.raises(FS.SeatRowOverrun, match="row above the mapped posts"):                                    # row 9 == mapped_rows: no pages behind it
            FS.guard(None, types.SimpleNamespace(reqs=[_req("over", posts.mapped_rows, zp.hot_pair_ids(zp.pairs - 1)[1])]))
    assert any("SEAT-ROW-GUARD rid=over row=9 mapped_rows=9" in m for m in _guard_lines(caplog))                     # the named line carries the first violation
