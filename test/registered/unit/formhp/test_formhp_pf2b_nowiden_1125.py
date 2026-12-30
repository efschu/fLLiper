# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-nowiden-1125 (232) / formhp-pf2b-ringmore-1125 (232b).

Z1D34 (632dbde29e): "CHUNK-ROOM host expert slots give 10752 MiB (was 6912) for a 16384-row chunk (fits 10624, remaining 116611);
pre-room fit, the room widens the pass -> ok" in a READY layer-bound episode -- 1456 experts moved for a width no stage pass runs, 446 of the
5090's own left AFTER the ring's take-over and came from the file at every piece ("the file reader 9776 (9 %)").

(232)  the room that stands is not grown in a READY episode while the block's measured need fits the card as it stands.
(232b) before every stage pass the ring's take-over is repeated for what left the card since the READY."""

import inspect
import threading
import types

import numpy as np
import pytest

from flliper.srt import formhp_chunk_fit as CF
from flliper.srt import formhp_pf2b_epbuf as EB
from flliper.srt import formhp_pf2b_exec as EX
from flliper.srt import formhp_pf2b_hostroom as HR

MIB = 1 << 20


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    HR.reset_for_tests()
    HR.NO_WIDEN_STATS.update(stayed=0, grew=0, unknown=0)
    CF._PF2B_STAYS_SAID["key"] = None
    monkeypatch.delenv(HR.NO_WIDEN_ENV, raising=False)
    monkeypatch.delenv(EX.RING_MORE_ENV, raising=False)
    yield
    HR.reset_for_tests()


def _episode_11(outside=382):
    """The measure of Z1D34's episode 11: "measured=5272 MiB at <= 16384 rows (pool 4890 [fresh pool 4890, allocated peak 3262 x 1.34] +
    outside 382; 1925 block(s))", READY, width 2048."""
    HR._LIVE.update(episode=11, width=2048, calls=8)
    HR._M.update(rows=16384, pool=4890 * MIB, alloc=3262 * MIB, outside=int(outside) * MIB, blocks=1925)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (232) / (232c) the arithmetic
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_232_no_ready_episode_is_decided_as_before():
    assert HR.block_fits(1 << 40, 0) is None
    assert HR.block_room(6858 * MIB, 1 << 40, 0, 762 * MIB) is None


def test_232c_the_need_is_the_pool_the_block_cut_plus_its_outside():
    _episode_11()
    # Z1D38 episode 9: "driver-free 5771 + kept pass pool 1728 - floor 400 MiB"
    fits, need = HR.block_fits((5771 + 1728) * MIB, 400 * MIB)
    assert fits is True
    assert need == (4890 + 382) * MIB          # the "measured=" figure -- not the allocated peak alone (3262 + 382: (232)'s, 17 MiB at the peak)


def test_232c_a_block_that_does_not_fit_grows_the_room_by_its_lack_in_whole_slots():
    _episode_11(outside=444)                   # Z1D38 episode 5 (125k): "measured=5334 MiB ... (pool 4890 ... + outside 444"
    free, floor, slot = (3255 + 1868) * MIB, 400 * MIB, 762 * MIB
    fits, need = HR.block_fits(free, floor)
    assert fits is False and need == 5334 * MIB
    room, need2 = HR.block_room(6858 * MIB, free, floor, slot)
    assert need2 == need
    assert room == (6858 + 762) * MIB          # the lack 5334 + 400 - 5123 = 611 MiB = ONE slot -- the ask wished 10668
    assert HR.block_room(6858 * MIB, free, floor, 0)[0] == (6858 + 611) * MIB
    assert HR.block_room(6858 * MIB, (5771 + 1728) * MIB, floor, slot)[0] == 6858 * MIB      # a block that fits: the room that stands


def test_232_before_the_boot_s_first_block_the_seed_counts(monkeypatch):
    monkeypatch.setenv(HR.MEASURE_SEED_ENV, "1")
    HR._LIVE.update(episode=1, width=2048, calls=8)
    fits, need = HR.block_fits(8000 * MIB, 400 * MIB)
    assert fits is True
    assert need == int(HR.MEASURE_SEED[1]) + int(HR.MEASURE_SEED[2])
    monkeypatch.setenv(HR.MEASURE_SEED_ENV, "0")
    assert HR.block_fits(8000 * MIB, 400 * MIB) is None        # nothing measured, no seed: decided as before


def test_232_switch_off(monkeypatch):
    _episode_11()
    monkeypatch.setenv(HR.NO_WIDEN_ENV, "0")
    assert HR.block_fits(1 << 40, 0) is None


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (232) / (232c) the room's decision
# ---------------------------------------------------------------------------------------------------------------------------------------------
class _Haus:
    def __init__(self, live, floor=400.0):
        self.snapshot = types.SimpleNamespace(live_free_mib=live, hard_floor_mib=floor)


def _kept(monkeypatch, mib):
    from flliper.srt import formhp_pfpool as PP

    monkeypatch.setattr(PP, "kept_bytes", lambda: int(mib) * MIB)


def test_232_the_room_stays_in_a_ready_episode_whose_block_fits(monkeypatch, caplog):
    _episode_11()
    _kept(monkeypatch, 1728)
    with caplog.at_level("INFO"):
        assert CF._pf2b_room_stays(_Haus(5771.0), 6858 * MIB, 10668 * MIB, 86) is True
        assert CF._pf2b_room_target(_Haus(5771.0), 6858 * MIB, 10668 * MIB, 86, 762 * MIB) == 6858 * MIB
    said = [r.getMessage() for r in caplog.records if "host expert slots stay at 6858 MiB in the READY PF2b episode 11" in r.getMessage()]
    assert len(said) == 1                      # named once an episode, counted every time
    assert "the ask wished 10668 MiB" in said[0] and "slots/layer=86" in said[0] and "measured need 5272 MiB" in said[0]
    assert HR.NO_WIDEN_STATS["stayed"] == 2 and HR.NO_WIDEN_STATS["grew"] == 0


def test_232c_the_room_grows_by_the_lack_not_to_the_wished_width(monkeypatch, caplog):
    _episode_11(outside=444)
    _kept(monkeypatch, 1868)
    with caplog.at_level("INFO"):
        got = CF._pf2b_room_target(_Haus(3255.0), 6858 * MIB, 10668 * MIB, 87, 762 * MIB)
    assert got == (6858 + 762) * MIB
    assert CF._pf2b_room_stays(_Haus(3255.0), 6858 * MIB, 10668 * MIB, 87) is False
    msg = [r.getMessage() for r in caplog.records if "does NOT fit the card as it stands" in r.getMessage()]
    assert len(msg) == 1 and "6858 -> 7620 MiB" in msg[0] and "the ask wished 10668 MiB" in msg[0]
    assert HR.NO_WIDEN_STATS["grew"] >= 1 and HR.NO_WIDEN_STATS["stayed"] == 0
    assert CF._pf2b_room_target(_Haus(3255.0), 6858 * MIB, 7000 * MIB, 87, 762 * MIB) == 7000 * MIB      # never above the ask


def test_232_unknown_free_bytes_and_no_episode_change_nothing(monkeypatch):
    _kept(monkeypatch, 1788)
    assert CF._pf2b_room_target(_Haus(3287.0), 6912 * MIB, 10752 * MIB) is None         # no READY episode: today's prefill
    assert CF._pf2b_room_stays(_Haus(3287.0), 6912 * MIB, 10752 * MIB) is False
    assert HR.NO_WIDEN_STATS == {"stayed": 0, "grew": 0, "unknown": 0}
    _episode_11()
    assert CF._pf2b_room_target(_Haus(None), 6912 * MIB, 10752 * MIB) is None
    assert CF._pf2b_room_target(_Haus(-1.0), 6912 * MIB, 10752 * MIB) is None
    assert HR.NO_WIDEN_STATS["unknown"] == 2


def test_232_room_asks_it_in_front_of_the_deadband_and_never_for_a_lend_from_nothing():
    src = inspect.getsource(CF.ChunkFit.room)
    i = src.index("_pf2b_room_target(_hh, int(held), int(want), int(ex.k), _slot_b)")
    j = src.index("formhp-kvdb-1026 DEADBAND")
    assert i < j
    k = src.rindex("if want > held and int(held) > 0 and _hh is not None and haus_keep_bytes is None:", 0, i)
    assert 0 < i - k < 900
    assert "if want > held and not _pf2b_lack:" in src[i:j]            # a physical lack is no deadband case: it grows


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (232b) the ring's take-over again
# ---------------------------------------------------------------------------------------------------------------------------------------------
class _Ring:
    """FormStore's keep / prefetch as the episode uses them: a kept key is never evicted by a prefetch."""

    def __init__(self, slots, lru=(), keep=()):
        self.lock, self.n_slots = threading.Lock(), int(slots)
        self.lru = {k: i for i, k in enumerate(lru)}
        self.keep = frozenset(keep)
        self.inflight, self.evicted, self.read = {}, [], []

    def has(self, l, e):
        return True

    def set_keep(self, keys):
        self.keep = frozenset((int(a), int(b)) for a, b in keys)

    def prefetch(self, keys, limit=None):
        n = 0
        for k in keys:
            if k in self.lru:
                continue
            if len(self.lru) >= self.n_slots:
                victim = next((x for x in self.lru if x not in self.keep), None)
                if victim is None:
                    break
                del self.lru[victim]
                self.evicted.append(victim)
            self.lru[k] = len(self.lru) + len(self.evicted)
            self.read.append(k)
            n += 1
        return n


def _table():
    """2 layers of the 5090 (0, 1) x 6 experts: tier 0 = the 5090, 9 = the CPU tier, 1 = a stage card."""
    return np.array([[0, 0, 0, 9, 9, 1],
                     [0, 0, 9, 9, 1, 1]], dtype=np.int64)


def test_232b_nothing_left_the_card_nothing_changes():
    T = _table()
    ring = _Ring(16)
    keys, _dropped = EB.ring_take_over(ring, T, [0, 1], [0])
    keep0, read0 = ring.keep, list(ring.read)
    assert EB.ring_take_more(ring, T, [0, 1], [0]) == []
    assert ring.keep == keep0 and ring.read == read0


def test_232b_an_expert_that_left_the_card_since_the_ready_is_read_in_and_kept():
    T = _table()
    ring = _Ring(16)
    keys, _dropped = EB.ring_take_over(ring, T, [0, 1], [0])
    assert (0, 1) not in ring.lru
    T[0, 1] = 9                                # a room that grew: the 5090's expert (layer 0, expert 1) went to the CPU tier
    T[1, 0] = 9
    more = EB.ring_take_more(ring, T, [0, 1], [0])
    assert sorted(more) == [(0, 1), (1, 0)]
    assert (0, 1) in ring.lru and (1, 0) in ring.lru
    assert {(0, 1), (1, 0)} <= ring.keep and frozenset(keys) <= ring.keep        # the READY's keys stay kept
    assert EB.MORE_LAST["started"] == 2 and EB.MORE_LAST["left"] == 0
    assert EB.ring_take_more(ring, T, [0, 1], [0]) == []                         # idempotent


def test_232b_a_record_that_lies_in_the_ring_unkept_joins_the_keep_without_a_read():
    T = _table()
    ring = _Ring(16, lru=[(0, 1)])
    EB.ring_take_over(ring, T, [0, 1], [0])
    n0 = len(ring.read)
    T[0, 1] = 9
    assert EB.ring_take_more(ring, T, [0, 1], [0]) == [(0, 1)]
    assert len(ring.read) == n0 and (0, 1) in ring.keep
    assert EB.MORE_LAST["present"] == 1 and EB.MORE_LAST["started"] == 0


def test_232b_a_full_ring_of_kept_records_leaves_the_rest_to_the_file_reader_named():
    T = _table()
    ring = _Ring(7)                            # the READY's 7 candidates fill it
    keys, _ = EB.ring_take_over(ring, T, [0, 1], [0])
    assert len(keys) == 7
    T[0, 1] = 9
    assert EB.ring_take_more(ring, T, [0, 1], [0]) == []
    assert EB.MORE_LAST["left"] == 1 and (0, 1) not in ring.lru
    assert ring.evicted == []                  # never a kept slot


class _LiveMap:
    def __init__(self, T):
        self.T = T

    def host_tables(self):
        return (self.T,)


def _run(ring, keys):
    run = types.SimpleNamespace(episode=7, clock={}, plan=types.SimpleNamespace(stages=()))
    run._lb_ring_args = (ring, [0, 1], ())
    run._lb_ring_keep = frozenset(keys)
    return run


def test_232b_the_executor_repeats_the_take_over_before_a_stage_pass(monkeypatch, caplog):
    from flliper.srt import formhp_pf2b_swapbuild as SB
    from flliper.srt.formhp_placement import TIER_HOST

    T = _table()
    T[T == 0] = int(TIER_HOST)
    ring = _Ring(16)
    monkeypatch.setattr(EX, "_ring_all_on", lambda: True)
    monkeypatch.setitem(SB._ING, "live_map", _LiveMap(T))
    keys, _ = EB.ring_take_over(ring, T, [0, 1], [int(TIER_HOST)])
    run = _run(ring, keys)
    assert EX._lb_ring_more(run) == 0          # nothing left the card
    T[0, 1] = 9
    with caplog.at_level("INFO"):
        assert EX._lb_ring_more(run) == 1
    assert (0, 1) in run._lb_ring_keep and frozenset(keys) <= run._lb_ring_keep   # leaves the keep at the episode's end with the READY's
    assert run.clock["ring_more"] == 1
    assert any("shared form ring taken over AGAIN before a stage pass: 1 record(s)" in r.getMessage() for r in caplog.records)


def test_232b_no_take_over_at_the_ready_no_second_one_and_the_switch(monkeypatch):
    run = types.SimpleNamespace(episode=7, clock={}, plan=None, _lb_ring_args=None, _lb_ring_keep=None)
    assert EX._lb_ring_more(run) == 0
    ring = _Ring(16)
    run = _run(ring, [])
    monkeypatch.setenv(EX.RING_MORE_ENV, "0")
    assert EX._lb_ring_more(run) == 0 and ring.read == []


def test_232b_the_stage_pass_calls_it_where_the_pass_starts():
    src = inspect.getsource(EX)
    i = src.index("_room_keep_note(False)             # (219) a stage pass starts")
    j = src.index("_lb_ring_more(run)", i)
    assert 0 < j - i < 200


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (330) the room is sized at the card's PLAN line
# ---------------------------------------------------------------------------------------------------------------------------------------------
class _HausPlan:
    def __init__(self, live, plan=1024.0, floor=400.0):
        self.snapshot = types.SimpleNamespace(live_free_mib=live, hard_floor_mib=floor, plan_line_mib=plan)


def _episode_6_of_z1d90():
    """Z1D90, chain g25w: "measured=5080 MiB at <= 16384 rows (pool 4890 [...] + outside 190; 1200 block(s))", READY, width 2048."""
    HR._LIVE.update(episode=6, width=2048, calls=8)
    HR._M.update(rows=16384, pool=4890 * MIB, alloc=3262 * MIB, outside=190 * MIB, blocks=1200)


def test_330_a_block_that_fits_only_down_to_the_hard_line_grows_the_room_by_a_slot(monkeypatch, caplog):
    """Z1D90: "host expert slots stay at 6912 MiB in the READY PF2b episode 6 ... the block's measured need 5080 MiB fits
    driver-free 5553 + kept pass pool 0 - floor 400 MiB", then "NEAR-OOM ... CUDA free at the peak 47 MiB < 400 (hard line)"."""
    _episode_6_of_z1d90()
    _kept(monkeypatch, 0)
    monkeypatch.delenv(CF.PF2B_ROOM_PLAN_LINE_ENV, raising=False)
    with caplog.at_level("INFO"):
        got = CF._pf2b_room_target(_HausPlan(5553.0), 6912 * MIB, 9216 * MIB, 80, 768 * MIB)
    assert got == (6912 + 768) * MIB                                  # the lack to the plan line: 5080 + 1024 - 5553 = 551 MiB = one slot level
    msg = [r.getMessage() for r in caplog.records if "does NOT fit the card as it stands" in r.getMessage()]
    assert len(msg) == 1 and "driver-free 5553 + kept pass pool 0 - plan line 1024 MiB" in msg[0] and "6912 -> 7680 MiB" in msg[0]
    assert CF._pf2b_room_stays(_HausPlan(5553.0), 6912 * MIB, 9216 * MIB, 80) is False
    # the switch off: the hard line decides, as (232) did -- the room stays
    monkeypatch.setenv(CF.PF2B_ROOM_PLAN_LINE_ENV, "0")
    CF._PF2B_STAYS_SAID["key"] = None
    assert CF._pf2b_room_target(_HausPlan(5553.0), 6912 * MIB, 9216 * MIB, 80, 768 * MIB) == 6912 * MIB


def test_330_above_the_plan_line_the_room_stays_and_the_line_is_named(monkeypatch, caplog):
    _episode_6_of_z1d90()
    _kept(monkeypatch, 0)
    monkeypatch.delenv(CF.PF2B_ROOM_PLAN_LINE_ENV, raising=False)
    with caplog.at_level("INFO"):
        assert CF._pf2b_room_target(_HausPlan(6200.0), 6912 * MIB, 9216 * MIB, 80, 768 * MIB) == 6912 * MIB      # 6200 - 1024 = 5176 >= 5080
    said = [r.getMessage() for r in caplog.records if "host expert slots stay at 6912 MiB" in r.getMessage()]
    assert len(said) == 1 and "fits driver-free 6200 + kept pass pool 0 - plan line 1024 MiB" in said[0]
    # never above the ask's wish, as before
    CF._PF2B_STAYS_SAID["key"] = None
    assert CF._pf2b_room_target(_HausPlan(3000.0), 6912 * MIB, 7000 * MIB, 80, 768 * MIB) == 7000 * MIB


def test_330_the_line_is_the_households_and_never_below_the_hard_line(monkeypatch):
    monkeypatch.delenv(CF.PF2B_ROOM_PLAN_LINE_ENV, raising=False)
    assert CF.pf2b_room_plan_line_on() is True                            # a new feature: default on
    line = CF._pf2b_room_line
    assert line(types.SimpleNamespace(hard_floor_mib=400.0, plan_line_mib=1024.0)) == (1024 * MIB, "plan line")
    assert line(types.SimpleNamespace(hard_floor_mib=912.0, plan_line_mib=1024.0)) == (1024 * MIB, "plan line")     # the OOM step raised the hard line
    assert line(types.SimpleNamespace(hard_floor_mib=1200.0, plan_line_mib=1024.0)) == (1200 * MIB, "floor")        # never below the hard line
    assert line(types.SimpleNamespace(hard_floor_mib=400.0)) == (400 * MIB, "floor")                                # a snapshot without one: (232)
    assert line(types.SimpleNamespace(hard_floor_mib=400.0, plan_line_mib="?")) == (400 * MIB, "floor")
    monkeypatch.setenv(CF.PF2B_ROOM_PLAN_LINE_ENV, "0")
    assert line(types.SimpleNamespace(hard_floor_mib=400.0, plan_line_mib=1024.0)) == (400 * MIB, "floor")
