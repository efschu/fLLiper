# SPDX-License-Identifier: Apache-2.0
"""formhp-nocpu-1108 (CPU, mocks) -- the room 'out' job is no longer dropped by the KV grow it serves.

Boot 230v7m (c44d2fa27): 9 of 47 room 'out' jobs were "dropped in staging_up for a FORMHP-KVELASTIC grow" -- their 856 victims' bytes were already in the
mailbox / the V100 lane, among them the largest jobs (192 / 167 / 164 / 117) -- and the grow released every one of them to the CPU tier while 2000+ V100
places were free. FORMHP-LEND-VICTIMS named "mailbox cap: 96 moves per job" for 49769 CPU victims although those grows' room jobs had moved 505 in all.

* a staged room 'out' job (STAGING_UP) with more victims than one mailbox share (192 = 2 tiers x 96) is KEPT through the grow, protects no home, its
  sources are re-read at the commit entry (the CPU standby rows the grow released them to) -> all 192 land on the V100, 0 stay on the CPU;
  mutant "drop back" (the old drop) -> 192 on the CPU: red;
* no free partner place -> no room job, the victims go to the CPU as before (kind physics, cpu_because=no_free_place, counter unchanged);
* a kept job that no longer fits (an expert left the host side, a destination held) is dropped by name at the commit entry -- never a partial COMMIT;
* the switch off / a job still staging its DOWN half: dropped as before (out_dropped counted);
* FORMHP-LEND-VICTIMS: cpu_because / partner_first / released / copied / cpu_victims_with_free_partner, the cap only when a job carried a tier's share.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

import os
os.environ.setdefault("FLLIPER_FORMHP_FILL_V100_BUFFER_ROWS", "0")  # formhp-fillbuf-1117: these worlds test the fill, not the V100 buffer row (test_formhp_formfill_1117)
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_v100_room_1106 as TR  # noqa: E402  (its autouse fixture is not imported: ours below)
from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_kv_elastic as KE  # noqa: E402
from flliper.srt import formhp_lend_victims as lv  # noqa: E402
from flliper.srt import formhp_v100_room as vr  # noqa: E402
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402

T4, T5 = TR.T4, TR.T5
SW = "FLLIPER_FORMHP_ROOM_KEEP_THROUGH_GROW"
N_HOST, E = 200, 512
MB = 96  # the boot's mailbox share per seat and direction (230v7m: slots_per_peer=96, plan ledger mailbox_gib=2, seats=4)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    vr.reset_for_tests()
    lv.reset_for_tests()
    fe.reset_for_tests()
    fe._FEATURES.pop(lv.FE_NAME, None)
    monkeypatch.delenv(SW, raising=False)
    monkeypatch.delenv(lv.ENV, raising=False)
    yield
    lv.reset_for_tests()
    fe.reset_for_tests()
    fe._FEATURES.pop(lv.FE_NAME, None)


def _tables():
    """One layer: 200 host experts (slots 0..199), 10 on each V100 tier (slots 0..9), the rest on CPU rows."""
    from flliper.srt.layers.moe.formhp_swaps import TierTables

    tier = np.full((1, E), TIER_CPU, np.uint8)
    slot = np.full((1, E), -1, np.int16)
    row = np.full((1, E), -1, np.int32)
    for e in range(N_HOST):
        tier[0, e], slot[0, e] = TIER_HOST, e
    for i, e in enumerate(range(N_HOST, N_HOST + 10)):
        tier[0, e], slot[0, e] = T4, i
    for i, e in enumerate(range(N_HOST + 10, N_HOST + 20)):
        tier[0, e], slot[0, e] = T5, i
    for i, e in enumerate(range(N_HOST + 20, E)):
        row[0, e] = i
    return TierTables(tier, slot, row)


def _driver(spares=120):
    d = sc.CascadeSwapDriver.__new__(sc.CascadeSwapDriver)
    d.seat_of_tier = dict(TR.SEATS4)
    d.external_seats = frozenset((2, 3))
    tabs = _tables()
    d.executor = types.SimpleNamespace(tables=tabs, heat=np.arange(E, dtype=np.float64).reshape(1, E), _pinned=lambda l: None)
    d.store = types.SimpleNamespace(host=types.SimpleNamespace(blocks={0: TR._Blk(N_HOST)}), cpu={})
    d.slot_bound = None
    d._slotq = {}
    d._caps = {(0, TIER_HOST): N_HOST, (0, TIER_PEER1): 0, (0, TR.TIER_PEER2): 0, (0, T4): 10, (0, T5): 10}
    d.skips = {}
    d.settings = types.SimpleNamespace(flip=True, idle_push=False)
    d.mailbox = types.SimpleNamespace(slots=MB)
    d.next_job, d.ticks = 50, 0
    d.state, d.job = d.IDLE, None
    if spares:
        d.add_spare_slots(T4, [spares])
        d.add_spare_slots(T5, [spares])
    d.room_tiers, d.v100_room = (T4, T5), True
    d.room_held = lambda: True
    d._done = types.SimpleNamespace(is_set=lambda: True, wait=lambda s: True)
    d._up_idle = lambda: True
    d._bg_error = d._up_error = None
    d._tick_ev = types.SimpleNamespace(set=lambda: None)
    d.disabled = None
    d._commit_fence = lambda: None
    d.note_kv_grow = lambda why="": None
    return d


def _launch_room_job(d, victims):
    d.room_victims = lambda: {0: list(victims)}
    launched = []
    d._launch = lambda job: launched.append(job)
    assert sc.CascadeSwapDriver._plan_room_v100(d, {"down": MB, "up": MB, "bdown": 0, "bup": 0}) is True
    job = launched[-1]
    d.job, d.state = job, d.STAGING_UP  # the DOWN half staged, the LAND out (``_start_stage_up``)
    return job


def _grow_releases(d, experts, moved=None):
    """What a FORMHP-KVELASTIC room grow does to the victims: each released to its CPU standby row (tier CPU, a row), one moved to another
    host slot (``moved`` = (expert, slot)); the 5090 slots are the room's now."""
    tt = d.executor.tables
    for i, e in enumerate(experts):
        tt.tier_of[0][e], tt.slot_of[0][e], tt.cpu_row[0][e] = TIER_CPU, -1, 400 + i
    if moved is not None:
        e, s = moved
        tt.tier_of[0][e], tt.slot_of[0][e], tt.cpu_row[0][e] = TIER_HOST, s, -1


def _commit(d, job):
    """The commit: ``_commit_body``'s entry (remap, map bound) up to the flip, then the table flip by the ring cells (as ``_flip_local_and_send``)
    and the bookkeeping of ``_commit_flip_after``."""
    d._map_bound_drop = lambda job: False
    d._send_land = lambda: True
    flips = []
    d._commit_flip = lambda: flips.append(d.job)
    sc.CascadeSwapDriver._commit_body(d)
    if not flips:
        return False
    tt = d.executor.tables
    assert sc.stale_moves(tt, job.moves, flip=True, lent=d._lent_tier_code()) == []  # what _commit_flip's STALE-COMMIT checks first
    for l, e, tier, slot, row in job.ring_cells.tolist():
        tt.tier_of[l][e], tt.slot_of[l][e], tt.cpu_row[l][e] = tier, slot, row
    d.holder, d.flip_totals, d._flush = None, {"jobs": 0, "ring_jobs": 0, "moves": 0, "zero_copy": 0, "flip_ms_max": 0.0}, False
    d._commit_finish = lambda job: None
    sc.CascadeSwapDriver._commit_flip_after(d, job, 0.0, 0.0)
    return True


def _where(d, experts):
    tt = d.executor.tables
    tiers = [int(tt.tier_of[0][e]) for e in experts]
    return sum(t in (T4, T5) for t in tiers), sum(t == TIER_CPU for t in tiers)


def _scenario(d):
    """formhp-opferkette-1110: one job takes ONE tier's mailbox share (the chain: the x16 first; a capped tier is never skipped -- the next job continues). 96 victims = the share (230v7m job 44 had 192), one room job, a KV grow while it is staged -> (on V100, on CPU)."""
    victims = list(range(N_HOST - MB, N_HOST))
    job = _launch_room_job(d, victims)
    assert len(job.moves) == MB and {int(m[4]) for m in job.moves} == {T4}
    assert d.yield_to_kv() is None                     # the grow is never refused for it (the prefill never waits)
    if d.job is job:
        assert d.kv_protect() == {}                    # the grow takes the victims' host slots
    _grow_releases(d, victims, moved=(victims[0], 199 - MB))
    if d.job is job:
        assert _commit(d, job)
    return _where(d, victims)


# ------------------------------------------------------------------------------------------------------------- the fix
def test_more_victims_than_one_mailbox_share_all_land_on_the_v100_none_on_the_cpu():
    d = _driver()
    on_v100, on_cpu = _scenario(d)
    assert (on_v100, on_cpu) == (MB, 0)
    assert vr.STATS["out_kept"] == 1 and vr.STATS["out_dropped"] == 0 and vr.STATS["out_moves"] == MB
    assert vr.STATS["out_capped"] == 1                 # it carried both tiers' whole share: the one case the line may name the cap
    assert d.skips["room_kept"] == 1 and d.skips["room_remapped"] == MB and "kv_cancel" not in d.skips
    assert len(d.room_lent) == MB                  # they come back after the hold (return_moves) like every room victim


def test_mutant_drop_back_is_red(monkeypatch):
    """Mutant 'the old drop' (a staged room job is dropped by the grow): the scenario's assertion fails."""
    monkeypatch.setattr(sc.CascadeSwapDriver, "_room_out_keepable", lambda self: False)
    d = _driver()
    on_v100, on_cpu = _scenario(d)
    with pytest.raises(AssertionError):
        assert (on_v100, on_cpu) == (MB, 0)
    # the old way: every victim stays where the grow put it -- 191 released to the CPU, one moved inside the 5090, none on the V100
    assert (on_v100, on_cpu) == (0, MB - 1) and d.skips["kv_cancel"] == 1 and vr.STATS["out_dropped"] == 1


def test_mutant_no_remap_is_red(monkeypatch):
    """Mutant 'kept but not re-read' (the commit uses the planned host sources): STALE-COMMIT would drop it -- the commit entry must re-read."""
    monkeypatch.setattr(sc.CascadeSwapDriver, "_room_remap", lambda self, job: True)
    d = _driver()
    with pytest.raises(AssertionError):
        _scenario(d)


def test_the_switch_off_and_a_job_still_staging_down_drop_as_before(monkeypatch):
    monkeypatch.setenv(SW, "0")
    d = _driver()
    assert _scenario(d) == (0, MB - 1) and d.skips["kv_cancel"] == 1 and vr.STATS["out_dropped"] == 1
    monkeypatch.delenv(SW)
    vr.reset_for_tests()
    d = _driver()
    job = _launch_room_job(d, range(150, 160))
    d.state = d.STAGING_DOWN                            # the card's slots are still being read: dropped (unchanged)
    assert d.yield_to_kv() is None and d.job is None and vr.STATS["out_dropped"] == 1 and job.room == "out"
    vr.reset_for_tests()
    d = _driver()
    _launch_room_job(d, range(150, 160))
    d._done = types.SimpleNamespace(is_set=lambda: False, wait=lambda s: True)   # the staging thread not done: not keepable
    assert not sc.CascadeSwapDriver._room_out_keepable(d)


def test_without_free_partner_places_the_victims_go_to_the_cpu_as_before(caplog):
    d = _driver(spares=0)
    d.room_victims = lambda: {0: list(range(100, 200))}
    launched = []
    d._launch = lambda job: launched.append(job)
    assert not sc.CascadeSwapDriver._room_due(d)
    assert sc.CascadeSwapDriver._plan_room_v100(d, {"down": MB, "up": MB}) is False and not launched
    lv.set_topology((T4, T5), (T4, T5), room=True)
    line = lv.note_grow(100, "room 4096 MiB", standby=100, places_left=0, out_moves=0)
    assert "cpu=100" in line and "kind=physics" in line and "cpu_because=no_free_place" in line
    assert "cpu_victims_with_free_partner=0" in line and lv.STATS["cpu_free_partner"] == 0


def test_a_kept_job_that_no_longer_fits_is_dropped_by_name_never_a_partial_commit():
    d = _driver()
    victims = list(range(N_HOST - 20, N_HOST))
    job = _launch_room_job(d, victims)
    assert d.yield_to_kv() is None and job.kept_through_grow
    _grow_releases(d, victims)
    tt = d.executor.tables
    tt.tier_of[0][victims[3]], tt.slot_of[0][victims[3]], tt.cpu_row[0][victims[3]] = TIER_PEER1, 0, -1   # left the host side meanwhile
    assert _commit(d, job) is False and d.job is None and d.state == d.IDLE
    assert d.skips["room_kept_dropped"] == 1 and vr.STATS["out_dropped"] == 1
    # a destination held by another expert
    vr.reset_for_tests()
    d = _driver()
    job = _launch_room_job(d, victims)
    assert d.yield_to_kv() is None
    _grow_releases(d, victims)
    l, e, _st, _sa, dt, da = job.moves[0]
    other = N_HOST + 30
    tt = d.executor.tables
    tt.tier_of[0][other], tt.slot_of[0][other], tt.cpu_row[0][other] = dt, da, -1
    assert _commit(d, job) is False and d.skips["room_kept_dropped"] == 1


def test_room_remap_moves_is_pure_and_reads_the_host_side_only():
    tt = _tables()
    moves = [(0, 5, TIER_HOST, 5, T4, 12), (0, 6, TIER_HOST, 6, T4, 13), (0, 7, TIER_HOST, 7, T5, 12)]
    tt.tier_of[0][5], tt.slot_of[0][5], tt.cpu_row[0][5] = TIER_CPU, -1, 77      # released to its standby row
    tt.slot_of[0][6] = 150                                                         # moved inside the 5090
    out, bad = sc.room_remap_moves(tt, moves)
    assert bad == [] and out == [(0, 5, TIER_CPU, 77, T4, 12), (0, 6, TIER_HOST, 150, T4, 13), (0, 7, TIER_HOST, 7, T5, 12)]
    assert int(tt.tier_of[0][5]) == TIER_CPU and int(tt.cpu_row[0][5]) == 77     # read only
    tt.tier_of[0][7] = T5                                                          # already elsewhere
    assert sc.room_remap_moves(tt, moves)[1] and "not on the host side" in sc.room_remap_moves(tt, moves)[1][0]


# ------------------------------------------------------------------------------------------------------------- the instrument
def test_lend_victims_line_names_the_real_cause_and_counts_cpu_with_free_partner():
    lv.set_topology((T4, T5), (T4, T5), room=True)
    det = {"mailbox_slots": MB, "places_min_layer": 40}
    l1 = lv.note_grow(393, "room 4096 MiB", standby=393, converted=0, places_left=2076, out_moves=0, detail=det)
    assert "mailbox cap" not in l1 and "cpu_because=room_job_late" in l1                   # 230v7m: no job carried 96 -- not the cap
    assert "partner_first=0 released=393 copied=0 cpu_victims_with_free_partner=393" in l1
    vr.STATS["out_capped"] += 1                                                             # a job since then carried a tier's share
    l2 = lv.note_grow(137, "room 4096 MiB", standby=100, converted=37, places_left=2076, out_moves=39, detail=det)
    assert "cpu_because=room_job_capped" in l2 and "mailbox cap: 1 room job(s)" in l2 and "partner_first=39" in l2 and "copied=37" in l2
    l3 = lv.note_grow(10, "room 4096 MiB", standby=10, places_left=2000, out_moves=39, detail=det)
    assert "cpu_because=room_job_late" in l3                                                # the delta, not the boot total
    vr.STATS["out_dropped"] += 1
    l4 = lv.note_grow(10, "room 4096 MiB", standby=10, places_left=2000, out_moves=39, detail=det)
    assert "cpu_because=room_job_dropped" in l4
    l5 = lv.note_grow(10, "room 4096 MiB", standby=10, places_left=2000, out_moves=39, detail={**det, "room_inflight": 1})
    assert "cpu_because=room_job_in_flight" in l5
    assert lv.STATS["cpu_free_partner"] == 393 + 137 + 10 + 10 + 10 and "cpu_victims_with_free_partner=560" in l5
    l6 = lv.note_grow(0, "room 4096 MiB", places_left=2000, out_moves=60, detail=det)
    assert "cpu_because=-" in l6 and lv.STATS["cpu_free_partner"] == 560
    with fe._LOCK:
        fe._merge_locked()
    v, _why, extra = lv._verdict(fe._FEATURES[lv.FE_NAME], 60.0)
    assert v == "IMPL_GAP" and "cpu_victims_with_free_partner=560 (target 0)" in extra
    assert "room_job_capped:137" in extra and "room_job_late:403" in extra and "room_job_dropped:10" in extra


def test_because_key_maps_the_reason_heads():
    t = {"external": (4,), "lane": (4,), "static": (), "room": True, "off": ""}
    assert lv.because_key(*lv.reason(5, t, why="stage 9")) == "design"
    assert lv.because_key(*lv.reason(0, t, why="room 1 MiB")) == "no_free_place"
    assert lv.because_key(*lv.reason(5, t, why="room 1 MiB", cpu=3, detail={"held_layers": 1})) == "nack_hold"
    assert lv.because_key("price", "no hold: rows_fit 64 < min(target 192, remaining 192) [...]") == "price_no_hold"
    assert lv.because_key("-", "-") == "-"


# ================================================================================================= (b) the steady state: free partner homes are HOMES
# 230v7m: the CPU tier was EMPTY at boot (FORMHP-CPU-PLACE experts=0, cpu_tier=empty); every CPU dweller of the decode was put there at run time -- 435 5090
# experts parked "RESERVED" (V100 homes free but kept for a room), 196 3080 experts parked without a card-to-card path, ~190 V100 ring parks -- and none of them
# left again while 2000+ partner homes were free (cpu>4 76 / cpu>5 26 only as pair exchanges).
TH3080 = 1


def _ring_world(have, cpu_experts=(12, 13, 14, 15), v100_room=True, lent_any=False):
    """tier_of: 0..5 on the 5090 (at its ring seed: no park), 6..8 the 3080, 9..10 the x16, 11 the x4, ``cpu_experts`` on CPU rows; heat = id."""
    Lw, Ew = 2, 16
    tier_of = np.zeros((Lw, Ew), np.int32)
    tier_of[:, 6:9], tier_of[:, 9:11], tier_of[:, 11] = TH3080, T4, T5
    slot_of = np.tile(np.arange(Ew, dtype=np.int32), (Lw, 1))
    cpu_row = np.full((Lw, Ew), -1, np.int32)
    for i, e in enumerate(cpu_experts):
        tier_of[:, e], slot_of[:, e], cpu_row[:, e] = TIER_CPU, -1, 40 + i
    heat = np.tile(np.arange(Ew, dtype=float), (Lw, 1))

    def _spares(l, tier, taken=None):
        return list(range(100, 100 + int(have[tier][l])))

    return types.SimpleNamespace(
        settings=types.SimpleNamespace(ring_slots=2), v100_room=v100_room, room_now=lambda: False, lent_any=lambda: lent_any,
        executor=types.SimpleNamespace(tables=types.SimpleNamespace(tier_of=tier_of, slot_of=slot_of, cpu_row=cpu_row), heat=heat,
                                       cfg=types.SimpleNamespace(pinned={}), peer_link_gbs={TH3080: 20.45, T4: 11.1, T5: 3.3}),
        seat_of_tier={TH3080: 1, T4: 2, T5: 3}, _ring_ewma={},
        _spare_counts=lambda tier: np.asarray(have[tier], np.int64), _spares=_spares,
        _cpu_row_for=lambda l, e, taken: (None, False))


HAVE = {TIER_HOST: [2, 2], TH3080: [2, 2], T4: [5, 5], T5: [3, 3]}   # seed 2: the 3080 none above it, x16 3 free, x4 1 free per layer


def _fill(d, admit=lambda seat: True):
    mv = sc.CascadeSwapDriver._ring_moves(d, lambda seat: True, lambda seat: True, admit)
    sc._ring_book(getattr(sc._AUX_TL, "ring_notes", None) if getattr(sc._AUX_TL, "snap", None) is not None else d._ring_notes)
    return mv


def _cpu_with_free_home(d, mv, have):
    """the checker: per layer, CPU dwellers left behind while a partner home above the ring target stayed free"""
    left = {}
    for l in range(2):
        moved = {m[1] for m in mv if m[0] == l and m[2] == TIER_CPU}
        dwell = [e for e in np.nonzero(np.asarray(d.executor.tables.tier_of[l]) == TIER_CPU)[0].tolist() if e not in moved]
        free = sum(max(0, have[u][l] - 2) for u in (TH3080, T4, T5)) - sum(1 for m in mv if m[0] == l and m[4] != TIER_CPU)
        left[l] = min(len(dwell), max(0, free))
    return sum(left.values())


@pytest.fixture
def _ring_clean(monkeypatch):
    for k in list(sc.RING_PARK):
        sc.RING_PARK[k] = 0
    sc._RING_PARK_SAID.clear()
    monkeypatch.delenv("FLLIPER_FORMHP_RING_HOME_FILL", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_RING_RESERVE_IS_HOME", raising=False)
    yield


def test_home_fill_moves_cpu_dwellers_into_free_partner_homes_hottest_first_fastest_card_first(_ring_clean, caplog):
    import logging

    caplog.set_level(logging.INFO)
    d = _ring_world(HAVE)
    mv = _fill(d)
    for l in range(2):
        got = [(m[1], m[2], m[3], m[4]) for m in mv if m[0] == l]
        assert got == [(15, TIER_CPU, 43, T4), (14, TIER_CPU, 42, T4), (13, TIER_CPU, 41, T4), (12, TIER_CPU, 40, T5)]   # x16 first, then the x4
    assert len({(m[0], m[4], m[5]) for m in mv}) == len(mv)                  # every one its own home
    assert _cpu_with_free_home(d, mv, HAVE) == 0 and sc.RING_PARK["fill"] == 8
    assert "FORMHP-SWAP-RING-FILL ON" in caplog.text


def test_home_fill_keeps_the_ring_target_and_stops_when_no_home_is_free(_ring_clean):
    have = {TIER_HOST: [2, 2], TH3080: [2, 2], T4: [3, 2], T5: [2, 2]}       # layer 0: ONE free home (x16), layer 1: none
    mv = _fill(_ring_world(have))
    assert [(m[0], m[1], m[4]) for m in mv] == [(0, 15, T4)]                # the hottest dweller; the rest stays (physics), the seed's spares untouched


def test_home_fill_is_bounded_by_the_seats_mailbox_share(_ring_clean):
    n = {"x": 0}

    def admit(seat):
        n["x"] += 1
        return n["x"] <= 3
    mv = _fill(_ring_world(HAVE), admit)
    assert len(mv) == 3


def test_home_fill_waits_while_a_room_is_held_or_due_or_a_lend_is_open_and_not_on_the_3card_form(_ring_clean, monkeypatch):
    assert _fill(_ring_world(HAVE, lent_any=True)) == []                    # the lend's victims come back by the hand-back copy
    assert _fill(_ring_world(HAVE, v100_room=False)) == []                  # the 3-card form: unchanged
    d = _ring_world(HAVE)
    d.room_now = lambda: True                                               # a prefill room is held: no fill (the lend happens only in the prefill pause)
    assert _fill(d) == []
    monkeypatch.setenv("FLLIPER_FORMHP_RING_HOME_FILL", "0")
    assert _fill(_ring_world(HAVE)) == []
    sc._AUX_TL.snap = {"room_wanted": False, "lent_any": False}             # on the plan thread the snapshot answers
    try:
        monkeypatch.delenv("FLLIPER_FORMHP_RING_HOME_FILL")
        assert len(_fill(_ring_world(HAVE, lent_any=True))) == 8
        sc._AUX_TL.snap = {"room_wanted": False, "lent_any": True}
        assert _fill(_ring_world(HAVE)) == []
    finally:
        sc._AUX_TL.snap = None
        sc._AUX_TL.ring_notes = None


def test_mutant_no_fill_is_red(_ring_clean, monkeypatch):
    monkeypatch.setattr(sc.CascadeSwapDriver, "_ring_fill", lambda *a, **k: None)
    d = _ring_world(HAVE)
    mv = _fill(d)
    with pytest.raises(AssertionError):
        assert _cpu_with_free_home(d, mv, HAVE) == 0
    assert _cpu_with_free_home(d, mv, HAVE) == 8


def test_reserve_homes_are_homes_for_a_parked_5090_expert_while_a_room_is_held(_ring_clean, monkeypatch):
    monkeypatch.setitem(vr.RESERVE, "room_by_tier", {T4: 3})
    have = {TIER_HOST: [0, 0], TH3080: [2, 2], T4: [5, 5], T5: [2, 2]}
    d = _ring_world(have, cpu_experts=())
    d.room_now = lambda: True
    d._cpu_row_for = lambda l, e, taken: (500 + e, False)
    mv = _fill(d)
    assert {m[4] for m in mv} == {T4} and sc.RING_PARK["cpu"] == 0         # 230v7m: these 435 went "RESERVED" to the CPU
    for k in list(sc.RING_PARK):
        sc.RING_PARK[k] = 0
    monkeypatch.setenv("FLLIPER_FORMHP_RING_RESERVE_IS_HOME", "0")          # mutant / bisect: the old reservation -> CPU
    assert all(m[4] == TIER_CPU for m in _fill(d)) and sc.RING_PARK["cpu_reserved"] == 4


def test_a_home_fill_ring_job_builds_and_commits_cpu_rows_onto_v100_homes(_ring_clean, monkeypatch):
    """the real driver: the aux ring computation with the fill, the launch (build: CPU-source DOWN items to the mailbox), the flip cells."""
    monkeypatch.setattr(sc, "_ring_room_wanted", lambda drv: False)
    d = TR._driver(host_rows=4)
    d.add_spare_slots(T4, [10, 10])   # 10 free homes per layer: seed 2, the 5090's two parks 2, the 3080s' parks over the relay 2 + 2, the fill the other 2
    d.room_tiers, d.v100_room = (T4, T5), True
    d.lent_any = lambda: False
    d.settings = types.SimpleNamespace(flip=True, idle_push=False, ring_slots=2)
    d._ring_ewma, d._idle = {}, False
    d.holder = {}
    caps = {"down": 64, "up": 64, "bdown": 0, "bup": 0}
    used = {s: dict.fromkeys(caps, 0) for s in d.seat_of_tier.values()}
    mv = sc.CascadeSwapDriver._ring_compute(d, caps, used)
    assert sum(1 for m in mv if m[0] == 0 and m[2] in (TIER_PEER1, TR.TIER_PEER2) and m[4] == T4) == 4   # the 3080s' parks take the relay, not the CPU
    fills = [m for m in mv if m[2] == TIER_CPU]
    assert fills and all(m[4] == T4 for m in fills) and used[2]["down"] == sum(1 for m in mv if m[4] == T4)   # parks + fills within the seat's share
    assert {m[1] for m in fills if m[0] == 0} == {15, 14}                    # the two homes left: the two hottest CPU experts (heat = id)
    assert sum(1 for m in mv if m[0] == 0 and m[2] == TIER_HOST and m[4] == T4) == 2   # the 5090's parks come first and find GPU homes
    d._check_flip(mv)
    tt = d.executor.tables
    for l, e, st_, sa, dt, da in fills:
        tt.tier_of[l][e], tt.slot_of[l][e], tt.cpu_row[l][e] = dt, da, sc.NO_ROW
    assert all(int(tt.tier_of[l][e]) == T4 and int(tt.cpu_row[l][e]) == -1 for l, e, *_ in fills)


# ================================================================================================= review a3061ba07: cost, every commit entry, the label
def test_remap_cost_is_one_pass_per_layer_and_tier_not_per_move(monkeypatch):
    """192 moves over 1 layer x 2 tiers: the held homes are built twice, not 192 times (review MITTEL: 1.08 ms at 192 moves in the per-move form)."""
    calls = {"n": 0}
    real = sc._holds_home

    def counting(row, tier, lent=None):
        calls["n"] += 1
        return real(row, tier, lent)

    monkeypatch.setattr(sc, "_holds_home", counting)
    d = _driver()
    victims = list(range(N_HOST - MB, N_HOST))
    job = _launch_room_job(d, victims)
    _grow_releases(d, victims)
    calls["n"] = 0
    out, bad = sc.room_remap_moves(d.executor.tables, job.moves)
    assert bad == [] and len(out) == MB and calls["n"] == 1
    calls["n"] = 0
    assert sc.stale_moves(d.executor.tables, out, flip=True, grouped=True) == [] and calls["n"] == 1   # the room job's STALE-COMMIT check likewise


def test_mutant_per_move_remap_is_red_on_the_call_counter(monkeypatch):
    calls = {"n": 0}
    real = sc._holds_home

    def counting(row, tier, lent=None):
        calls["n"] += 1
        return real(row, tier, lent)

    def per_move(tables, moves, lent=None):   # the reviewed form: one layer-wide pass per move
        for l, e, _st, _sa, dt, da in moves:
            counting(np.asarray(tables.tier_of[int(l)]), int(dt), lent)
        return list(moves), []

    d = _driver()
    job = _launch_room_job(d, list(range(N_HOST - MB, N_HOST)))
    per_move(d.executor.tables, job.moves)
    with pytest.raises(AssertionError):
        assert calls["n"] <= 2
    assert calls["n"] == MB


def test_every_commit_entry_remaps_a_room_job_moved_beside_it_without_a_grow():
    """review NIEDRIG 2: a hand-back / fill moved a victim (CPU row -> another 5090 slot) beside the staged job, no yield_to_kv: no stale drop after the LAND."""
    d = _driver()
    victims = list(range(150, 160))
    job = _launch_room_job(d, victims)
    tt = d.executor.tables
    tt.slot_of[0][victims[2]] = 199 - 20   # moved inside the 5090 beside the job (no grow, kept_through_grow never set)
    assert not getattr(job, "kept_through_grow", False)
    assert _commit(d, job) and _where(d, victims) == (10, 0)


def test_the_old_label_with_the_switch_off(monkeypatch):
    t = {"external": (4, 5), "lane": (4, 5), "static": (), "room": True, "off": ""}
    monkeypatch.setenv(SW, "0")
    k, txt = lv.reason(5, t, why="room 1 MiB", cpu=10, detail={"mailbox_slots": 8})
    assert k == "gap" and "mailbox cap: 8 moves per job < 10 victims" in txt   # A/B like for like
    monkeypatch.delenv(SW)
    assert "mailbox cap" not in lv.reason(5, t, why="room 1 MiB", cpu=10, detail={"mailbox_slots": 8})[1]


# ================================================================================================= review 90f3cbaaa: Fix 1 (cost), Fix 2 (no wait), 3, 4, 5
def _old_stale_moves(tables, moves, *, flip, lent=None):
    """c4345adec's stale_moves, verbatim (the reference for the cost and the verdicts)."""
    out = []
    movers = {(int(m[0]), int(m[1])) for m in moves}
    for l, e, st_, sa, dt, da in moves:
        l, e = int(l), int(e)
        row = np.asarray(tables.tier_of[l])
        t = int(row[e])
        cur = (t, int(tables.cpu_row[l][e]) if t == TIER_CPU else int(tables.slot_of[l][e]))
        if cur != (int(st_), int(sa)):
            out.append(f"L{l}/e{e} is at {cur}, planned from {(int(st_), int(sa))}")
        if int(dt) == TIER_CPU:
            hit = sc._holds_home(row, TIER_CPU, lent) & (np.asarray(tables.cpu_row[l]) == int(da))
        else:
            hit = sc._holds_home(row, int(dt), lent) & (np.asarray(tables.slot_of[l]) == int(da))
        for x in np.nonzero(hit)[0].tolist():
            if int(x) != e and (flip or (l, int(x)) not in movers):
                out.append(f"L{l}/e{e} -> {(int(dt), int(da))} is held by e{int(x)}")
    return out


def _rig_tables(seed=1108):
    """48 x 512 like the rig: ~180 on the 5090, 2 x ~110 on the 3080s, ~45 / ~40 on the V100s, the rest on CPU rows."""
    from flliper.srt.layers.moe.formhp_swaps import TierTables

    rng = np.random.default_rng(seed)
    Lr, Er = 48, 512
    tier = np.full((Lr, Er), TIER_CPU, np.uint8)
    slot = np.full((Lr, Er), -1, np.int16)
    row = np.full((Lr, Er), -1, np.int32)
    for l in range(Lr):
        perm = rng.permutation(Er)
        i = 0
        for t, n in ((TIER_HOST, 180), (TIER_PEER1, 110), (TR.TIER_PEER2, 110), (T4, 45), (T5, 40)):
            for s_ in range(n):
                e = int(perm[i]); i += 1
                tier[l, e], slot[l, e] = t, s_
        for r, e in enumerate(perm[i:].tolist()):
            row[l, e] = r
    return TierTables(tier, slot, row)


def _pair_moves(tt, n, layers):
    """a pair job's net moves: a 5090 expert to a free CPU row and a CPU expert to its 5090 slot, ``n`` moves over ``layers`` layers"""
    out = []
    for i in range(n // 2):
        l = i % layers
        host = np.nonzero(np.asarray(tt.tier_of[l]) == TIER_HOST)[0]
        cpu = np.nonzero(np.asarray(tt.tier_of[l]) == TIER_CPU)[0]
        h, c = int(host[i // layers]), int(cpu[i // layers])
        out.append((l, h, TIER_HOST, int(tt.slot_of[l][h]), TIER_CPU, 900 + i))
        out.append((l, c, TIER_CPU, int(tt.cpu_row[l][c]), TIER_HOST, int(tt.slot_of[l][h])))
    return out


def _best_us(fn, reps=25):
    import time as _t

    best = float("inf")
    for _ in range(reps):
        t0 = _t.perf_counter()
        fn()
        best = min(best, _t.perf_counter() - t0)
    return best * 1e6


def _not_dearer(new, old, tries: int = 6) -> tuple:
    """The two side by side, again while the first one looks dearer: on a busy machine one of them gets the worse moment. (The regressions these limits stand for were a factor of 9 and of 2.4.)"""
    for _ in range(tries):
        took = (_best_us(new), _best_us(old))
        if took[0] <= took[1] * 1.25 + 30.0:
            return True, took
    return False, took


@pytest.mark.parametrize("n,layers", [(16, 16), (128, 32)])
def test_stale_moves_of_a_pair_job_is_the_old_check_and_not_dearer(monkeypatch, n, layers):
    tt = _rig_tables()
    mv = _pair_moves(tt, n, layers)
    assert sc.stale_moves(tt, mv, flip=False) == _old_stale_moves(tt, mv, flip=False)
    calls = {"n": 0}
    real = sc.held_index
    monkeypatch.setattr(sc, "held_index", lambda *a, **k: calls.__setitem__("n", calls["n"] + 1) or real(*a, **k))
    sc.stale_moves(tt, mv, flip=False)
    assert calls["n"] == 0                                                   # the pair path builds no holder index (review 90f3cbaaa HOCH 1)
    monkeypatch.setattr(sc, "held_index", real)
    ok, took = _not_dearer(lambda: sc.stale_moves(tt, mv, flip=False), lambda: _old_stale_moves(tt, mv, flip=False))
    assert ok, took                                                          # 230v7m review: 113 -> 1041 us / 934 -> 2278 us was the regression


def test_mutant_grouped_for_every_job_is_red_on_the_counter(monkeypatch):
    tt = _rig_tables()
    mv = _pair_moves(tt, 16, 16)
    calls = {"n": 0}
    real = sc.held_index
    monkeypatch.setattr(sc, "held_index", lambda *a, **k: calls.__setitem__("n", calls["n"] + 1) or real(*a, **k))
    monkeypatch.setattr(sc, "HELD_INDEX_MIN_MOVES", 1)
    sc.stale_moves(tt, mv, flip=False, grouped=True)                         # mutant: the holder index for every job and every (layer, tier)
    with pytest.raises(AssertionError):
        assert calls["n"] == 0


def test_grouped_and_per_move_verdicts_are_identical_including_a_home_held_twice():
    tt = _rig_tables(7)
    rng = np.random.default_rng(3)
    for _ in range(20):
        mv = []
        for _i in range(40):
            l = int(rng.integers(0, 48))
            e = int(rng.integers(0, 512))
            t = int(tt.tier_of[l][e])
            sa = int(tt.cpu_row[l][e]) if t == TIER_CPU else int(tt.slot_of[l][e])
            if rng.random() < 0.2:
                sa += 1                                                      # a stale source
            dt = int(rng.choice([T4, T5, TIER_HOST]))
            mv.append((l, e, t, sa, dt, int(rng.integers(0, 200))))
        for flip in (True, False):
            assert sc.stale_moves(tt, mv, flip=flip, grouped=True) == _old_stale_moves(tt, mv, flip=flip)
    l = 0
    a, b = [int(x) for x in np.nonzero(np.asarray(tt.tier_of[l]) == T4)[0][:2]]
    tt.slot_of[l][b] = tt.slot_of[l][a]                                      # one home held twice
    mv = [(l, 5, int(tt.tier_of[l][5]), int(tt.slot_of[l][5]) if int(tt.tier_of[l][5]) != TIER_CPU else int(tt.cpu_row[l][5]), T4, int(tt.slot_of[l][a]))]
    assert sc.stale_moves(tt, mv, flip=True, grouped=True) == _old_stale_moves(tt, mv, flip=True)


def test_room_remap_cost_on_the_rig_shape_is_below_the_per_move_form():
    tt = _rig_tables()
    mv = []
    for l in range(48):
        cpu = np.nonzero(np.asarray(tt.tier_of[l]) == TIER_CPU)[0][:4]
        for j, e in enumerate(cpu.tolist()):
            mv.append((l, int(e), TIER_CPU, int(tt.cpu_row[l][e]), T4 if j % 2 == 0 else T5, 100 + j))   # 192 moves, 48 layers, 2 tiers
    out, bad = sc.room_remap_moves(tt, mv)
    assert bad == [] and len(out) == 192

    def per_move():   # a3061ba07's room_remap_moves, verbatim: one layer-wide numpy check per move
        out, bad = [], []
        for l, e, _st, _sa, dt, da in mv:
            l, e, dt, da = int(l), int(e), int(dt), int(da)
            row = np.asarray(tt.tier_of[l])
            t = int(row[e])
            if t == TIER_HOST:
                src = (TIER_HOST, int(tt.slot_of[l][e]))
            elif t == TIER_CPU and int(tt.cpu_row[l][e]) >= 0:
                src = (TIER_CPU, int(tt.cpu_row[l][e]))
            else:
                bad.append("x")
                continue
            hit = sc._holds_home(row, dt, None) & (np.asarray(tt.slot_of[l]) == da)
            held = [int(x) for x in np.nonzero(hit)[0].tolist() if int(x) != e]
            if held:
                bad.append("y")
                continue
            out.append((l, e, src[0], src[1], dt, da))
        return out, bad
    assert per_move()[0] == out
    ok, took = _not_dearer(lambda: sc.room_remap_moves(tt, mv), per_move)
    assert ok, took


def test_fix2_a_non_room_job_in_flight_never_holds_the_lane(monkeypatch):
    import test_formhp_growlane_1107 as GL

    d, ex = GL._stub(room_floor=0)
    d.job = sc._Job(id=77, programs=[], planned={}, link=0, deferred=0)      # a pair / park / fill job in flight (no .room), a room job due
    assert d.room_job_state().inflight is False and d.room_job_state().job_id == 77
    assert ex.hold(ex) is None and ex._lane_note[0] == "gap" and "non-room cascade job is in flight" in ex._lane_note[1]
    assert lv.because_key(*ex._lane_note) == "foreign_job_in_flight"
    assert d.room_job_state().kind == "pair"                                 # partnerbal's field, the rule reads it
    monkeypatch.setenv("FLLIPER_FORMHP_LANE_FOREIGN_NOWAIT", "0")             # mutant / bisect: the old wait -> the stage admission waits out the foreign job
    d2, ex2 = GL._stub(room_floor=0)
    d2.job = sc._Job(id=78, programs=[], planned={}, link=0, deferred=0)
    assert ex2.hold(ex2)                                                     # (red for it waits)


def _back_world(state):
    import test_formhp_growlane_1107 as GL

    d, ex = GL._stub(room_floor=0)
    job = sc._Job(id=90, programs=[], planned={}, link=0, deferred=0)
    job.room, job.moves = "back", [(0, 8, T4, 0, TIER_HOST, 3)]
    d.job, d.state = job, getattr(d, state)
    d._done = types.SimpleNamespace(is_set=lambda: True, wait=lambda s: True)
    d._up_idle = lambda: True
    d._bg_error = d._up_error = None
    d._tick_ev = types.SimpleNamespace(set=lambda: None)
    return d, ex


def test_one_rule_a_back_job_is_dropped_and_the_grow_waits_for_the_out_job_not_the_cpu():
    """review partnerbal-1108 H1: a room 'back' job in flight -> dropped (nothing published), then as 'due': the out job moves THIS grow's victims;
    no victim over the CPU while partner VRAM is free."""
    d, ex = _back_world("STAGING_UP")
    assert d.room_job_state().kind == "back"
    msg = ex.hold(ex)
    assert d.job is None and d.skips["room_back_dropped"] == 1                # dropped, counted
    assert msg and msg.startswith(KE.AHEAD_REFUSAL) and "job due" in msg     # waits for the 'out' job (priced, as before) -- not the CPU
    assert getattr(ex, "_lane_note", None) is None and ex.counters["lane_back_dropped"] == 1


def test_one_rule_a_back_job_already_committing_is_waited_for_not_dropped():
    d, ex = _back_world("PREPARED")                                          # its record is out: its commit is the next event
    msg = ex.hold(ex)
    assert d.job is not None and "room_back_dropped" not in d.skips
    assert msg and msg.startswith(KE.AHEAD_REFUSAL)                         # waits (the out job follows the back job's commit)
    assert ex.counters["lane_back_stopping"] == 1


def test_one_rule_mutant_back_treated_like_pair_sends_victims_to_the_cpu(monkeypatch):
    """mutant 'back like pair' (partnerbal A's form): the grow runs over the CPU while V100 places are free -- red against the rule"""
    d, ex = _back_world("STAGING_UP")
    monkeypatch.setattr(sc.CascadeSwapDriver, "room_job_state",
                        lambda self: sc.RoomJobState(False, True, 0, 90, 0, 0.0, "pair"))   # the job's kind misread as 'pair'
    out = ex.hold(ex)
    with pytest.raises(AssertionError):
        assert out and d.job is None                                         # the rule: dropped + wait for the out job
    assert out is None and ex._lane_note[0] == "gap"                        # over the CPU


def test_one_rule_an_out_job_in_flight_is_waited_for():
    import test_formhp_growlane_1107 as GL

    d, ex = GL._stub(room_floor=0)
    job = sc._Job(id=91, programs=[], planned={}, link=0, deferred=0)
    job.room = "out"
    d.job = job
    assert d.room_job_state().kind == "out" and "job in flight" in ex.hold(ex)


def test_fix4_a_room_out_commit_takes_its_victims_out_of_the_lend_ledger():
    from flliper.srt import formhp_kv_elastic as KE

    kv = KE.HostKvElastic.__new__(KE.HostKvElastic)
    kv.lent = {0: {150: 400, 151: 401}, 1: {7: 9}}
    d = _driver()
    d.lent_forget = kv.lent_forget
    d.lent_any = lambda: bool(kv.lent)
    victims = [150, 151]
    job = _launch_room_job(d, victims)
    _grow_releases(d, victims)
    assert _commit(d, job)
    assert kv.lent == {1: {7: 9}}                                            # layer 0 emptied and gone, the other layer's victim stays
    assert kv.lent_forget([(1, 7)]) == 1 and kv.lent == {} and d.lent_any() is False


def test_fix5_lent_any_is_in_the_key_and_snapshot_only_with_the_fill_on(monkeypatch):
    import test_formhp_noinline_1107 as N

    d = N._aux_driver(v100_room=True)
    d.room_victims = lambda: {}
    d.room_held = lambda: False
    state = {"v": False}
    d.lent_any = lambda: state["v"]
    monkeypatch.setenv("FLLIPER_FORMHP_RING_HOME_FILL", "0")
    k1 = d._aux_key()
    state["v"] = True
    assert d._aux_key() == k1 and "lent_any" not in d._aux_snapshot()
    monkeypatch.delenv("FLLIPER_FORMHP_RING_HOME_FILL")
    k2 = d._aux_key()
    state["v"] = False
    assert d._aux_key() != k2 and "lent_any" in d._aux_snapshot()


def test_fix3_the_fill_stops_for_good_once_no_seat_admits(_ring_clean):
    asked = {"n": 0}

    def admit(seat):
        asked["n"] += 1
        return False
    assert _fill(_ring_world(HAVE), admit) == []
    assert asked["n"] == 2                                                   # one refusal per seat (x16, x4), then the pass ends -- not per layer and candidate


# ================================================================================================= PEER RELAY: 3080 -> V100
# 230v7m: "FORMHP-SWAP-RING-PARK cpu layer=0 from tier 1: DEFECT: a GPU home is free but a partner card's expert has no card-to-card data path",
# free homes per tier {1: 0, 2: 0, 4: 34, 5: 47} -- 196 3080 experts (peer1>cpu 98, peer2>cpu 98) went to the CPU. The relay: the 3080 writes the expert
# into the V100 seat's mailbox DOWN slot at its PREPARE (the mailbox file is mapped and pinned in every rank), the V100 LANDs it from there like a
# host-written DOWN row -- no host copy, no CPU arithmetic, no change in the V100 peer (it never sees the relay cell: its tier is the 3080's).
def _relay_world(have, ext=(2, 3)):
    d = _ring_world(have, cpu_experts=())
    d.external_seats = frozenset(ext)
    return d


HAVE_RELAY = {TIER_HOST: [2, 2], TH3080: [1, 2], T4: [5, 5], T5: [3, 3]}   # the 3080 short on layer 0; x16 / x4 free homes


def test_relay_a_3080_short_of_spares_parks_on_a_free_v100_home_not_the_cpu(_ring_clean, monkeypatch):
    monkeypatch.setattr(sc, "_ring_room_wanted", lambda drv: True)                   # (no fill in this test: only the park)
    d = _relay_world(HAVE_RELAY)
    d._cpu_row_for = lambda l, e, taken: (500 + e, False)
    mv = _fill(d)
    assert len(mv) == 1 and mv[0][2] == TH3080 and mv[0][4] == T4 and mv[0][1] == 6   # the 3080's coldest -> the x16 (fastest free)
    assert sc.RING_PARK["relay"] == 1 and sc.RING_PARK["cpu_no_path"] == 0
    for k in list(sc.RING_PARK):
        sc.RING_PARK[k] = 0
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_RELAY", "0")                            # mutant / bisect: the old CPU park -- red against the rule
    d = _relay_world(HAVE_RELAY)
    d._cpu_row_for = lambda l, e, taken: (500 + e, False)
    mv = _fill(d)
    assert mv[0][4] == TIER_CPU and sc.RING_PARK["cpu_no_path_free"] == 1
    monkeypatch.delenv("FLLIPER_FORMHP_PEER_RELAY")
    full = {TIER_HOST: [2, 2], TH3080: [1, 2], T4: [2, 2], T5: [2, 2]}               # no V100 home free: the CPU row (physics)
    d = _relay_world(full)
    d._cpu_row_for = lambda l, e, taken: (500 + e, False)
    assert _fill(d)[0][4] == TIER_CPU


def _relay_driver():
    d = TR._driver(host_rows=4)
    d.add_spare_slots(T4, [4, 4])
    d.holder = {}
    d.mailbox.note_writer = lambda *a, **k: None   # formhp-putverify-1111: _send_prepare marks the relay slot writer
    return d


def test_relay_build_items_route_both_halves_through_the_mailbox_and_the_prepare_names_the_v100_down_slot(monkeypatch):
    d = _relay_driver()
    tt = d.executor.tables
    e = 4                                                                          # a 3080a expert (tier PEER1, slot 0)
    assert int(tt.tier_of[0][e]) == TIER_PEER1
    job = sc._Job(id=60, programs=[], planned={}, link=0, deferred=0)
    job.ring, job.flip, job.bar_on = True, True, False
    job.moves = [(0, e, TIER_PEER1, int(tt.slot_of[0][e]), T4, 2)]
    d._build_items(job)
    sc._assign_k(job)
    assert job.relay == {(0, e): (0, 2)}
    assert [it[:6] for it in job.down] == [(2, 0, 0, e, TIER_PEER1, 0)]               # the V100 seat's mailbox DOWN slot 0 (LANDed by the V100)
    assert [it[:8] for it in job.up] == [(0, 0, 0, e, TIER_PEER1, 0, T4, 2)]         # the 3080's half (it writes, the host lands nothing)
    assert not job.bdown and not job.bup and not job.local
    sent = []
    d.control.send = lambda cells, fp, kind=None, job=None: sent.append((np.asarray(cells).tolist(), kind))
    d.control.acked = lambda: True
    monkeypatch.setattr(sc, "tier_map_digest", lambda m, **k: 0)
    d.live_map, d._note_record, d.records_sent = None, (lambda: None), 0
    d.job = job
    job.cup_direct = set()
    sc.CascadeSwapDriver._send_prepare(d)
    (cells, kind), = sent
    assert kind == sc.KIND_PREPARE and cells == [[0, e, TIER_PEER1, 0, sc.relay_cell_k(2, 0)]]
    assert sc.relay_cell_split(cells[0][4]) == (2, 0) and cells[0][4] >= sc.DIRECT_K0 and cells[0][4] < 2 ** 31
    job.land_sent = False
    d._mailbox_down_gate = lambda job: None
    assert sc.CascadeSwapDriver._send_land(d)
    land = sent[-1]
    assert land[1] == sc.KIND_LAND and land[0] == [[0, e, T4, 2, 0]]                 # the V100 lands mailbox DOWN slot 0 into its home 2


def test_relay_off_or_without_an_external_seat_keeps_the_no_path_refusal(monkeypatch):
    d = _relay_driver()
    tt = d.executor.tables
    job = sc._Job(id=61, programs=[], planned={}, link=0, deferred=0)
    job.ring, job.flip, job.bar_on = True, True, False
    job.moves = [(0, 4, TIER_PEER1, int(tt.slot_of[0][4]), T4, 2)]
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_RELAY", "0")
    with pytest.raises(sc.FormhpControlError, match="no data path"):
        d._build_items(job)
    monkeypatch.delenv("FLLIPER_FORMHP_PEER_RELAY")
    job2 = sc._Job(id=62, programs=[], planned={}, link=0, deferred=0)
    job2.ring, job2.flip, job2.bar_on = True, True, False
    job2.moves = [(0, 4, TIER_PEER1, int(tt.slot_of[0][4]), TR.TIER_PEER2, 9)]       # 3080 -> 3080: still no path
    d._caps[(0, TR.TIER_PEER2)] = 10
    with pytest.raises(sc.FormhpControlError, match="no data path"):
        d._build_items(job2)


def test_relay_the_3080_writes_into_the_v100_seats_down_slot_at_its_prepare():
    calls = []

    class MB:
        xfer = {"direct": 0, "staged": 0, "chunks": 0}
        bar = None

        def put_block_runs(self, seat, direction, job, items, blocks):
            calls.append((seat, direction, job, list(items)))
            return len(items) * 10

    p = sc.PeerSwapData(MB(), types.SimpleNamespace(blocks={0: object(), 3: object()}), TIER_PEER1, 0, None)
    mine = sorted([(sc.relay_cell_k(2, 0), 0, 4, 0), (sc.relay_cell_k(2, 1), 0, 5, 1), (sc.relay_cell_k(3, 7), 3, 9, 4), (5, 3, 11, 2)])
    p._prepare_copy(mine, 60)
    assert (2, sc.DOWN, 60, [(0, 0, 4, 0), (1, 0, 5, 1)]) in calls                   # one run into the x16 seat's DOWN slots 0..1
    assert (3, sc.DOWN, 60, [(7, 3, 9, 4)]) in calls                                 # the x4 seat's DOWN slot 7
    assert (0, sc.UP, 60, [(5, 3, 11, 2)]) in calls                                  # an ordinary UP item stays in the 3080's own UP slot
    assert p.stats["prepared_relay"] == 3 and p.stats["prepared"] == 4


def test_relay_stage_up_lands_nothing_on_the_host_for_a_relay_half():
    job = types.SimpleNamespace(up=[(0, 0, 0, 4, TIER_PEER1, 0, T4, 2), (0, 1, 0, 6, TIER_PEER1, 2, TIER_CPU, 40)], relay={(0, 4): (0, 2)})
    relay = job.relay
    kept = [it for it in job.up if (int(it[2]), int(it[3])) not in relay]
    assert kept == [job.up[1]]
    import inspect

    src = inspect.getsource(sc.CascadeSwapDriver._stage_up)
    assert "not in relay" in src                                                      # the filter sits in the host's up staging


# einecode S2: the EXACT set of tree modules the V100 peer may import (module-level from-imports, the function-level ones and the constant targets of its
# ``importlib.import_module`` loaders). Adding a module to the peer means adding it here on purpose; "nothing heavy" is checked next to it.
# einecode B1 (12.11.): formhp_graph_ops -- the prebuilt-library tools of the peer entry (``--graphlib``, the boot line HIT / MISS) ask it for the cache path; it is in the hull already (peer_lib loads it).
PEER_TREE_MODULES = [
    "flliper.srt.formhp_card_profile", "flliper.srt.formhp_detach",
    "flliper.srt.formhp_fresh_fill",   # FORMHP-FRESH-FILL: fills what a pass uses without a value, off unless its switch is set (standard library and torch)
    "flliper.srt.formhp_idle_kpi", "flliper.srt.formhp_peer_graph", "flliper.srt.formhp_peer_rows", "flliper.srt.formhp_peerwake",
    "flliper.srt.formhp_pf2b_compute_1cat", "flliper.srt.formhp_pf2b_end2",   # idle_kpi + peerwake: I3B5 (13.11.), the V100's idle wait on the host's events + the idle figure
    "flliper.srt.formhp_pf2b_epreg", "flliper.srt.formhp_pf2b_order", "flliper.srt.formhp_pf2b_stagesvc", "flliper.srt.formhp_placement",
    "flliper.srt.formhp_round_tally",   # FORMHP-ROUND-TALLY: the counting kernel behind this card's answer (ctypes and numpy; the kernel comes out of the peer's own library)
    "flliper.srt.formhp_rows",
    "flliper.srt.formhp_swallowed",   # main-1224: what a handler that goes on asks about its error (standard library only; the swap cascade loads it already)
    "flliper.srt.formhp_v100_events_effect",
    "flliper.srt.formhp_v100_home",   # where the environment of the V100 cards lies (standard library only)
    "flliper.srt.formhp_vram_haus",
    "flliper.srt.layers.moe.formhp_ack_bell", "flliper.srt.layers.moe.formhp_arena_1cat", "flliper.srt.layers.moe.formhp_arena_1cat_raw",
    "flliper.srt.layers.moe.formhp_bufswap_peer",   # formhp-buffer-swap-1119 S5c: the member's own loads (python + torch; lanes / formstore / cascade, all tree modules)
    "flliper.srt.layers.moe.formhp_control", "flliper.srt.layers.moe.formhp_exchange", "flliper.srt.layers.moe.formhp_fs_event",
    "flliper.srt.layers.moe.formhp_graph_ops", "flliper.srt.layers.moe.formhp_peer_memop", "flliper.srt.layers.moe.formhp_peer_pfkern",
    "flliper.srt.layers.moe.formhp_peer_pfpieces", "flliper.srt.layers.moe.formhp_peer_roundclock", "flliper.srt.layers.moe.formhp_rdma_vis",
    "flliper.srt.layers.moe.formhp_shadow", "flliper.srt.layers.moe.formhp_swap_cascade", "flliper.srt.layers.moe.formhp_swap_codec",
    "flliper.srt.layers.moe.formhp_swap_direct", "flliper.srt.layers.moe.formhp_v100_exchange", "flliper.srt.layers.moe.formhp_v100_experts",
    "flliper.srt.layers.moe.formhp_v100_forms", "flliper.srt.layers.moe.formhp_v100_host", "flliper.srt.layers.moe.formhp_v100_rank_notice",
    "flliper.srt.layers.moe.formhp_v100_vramask",   # union of BASIS-2 (rank_notice: rangstart-b) and E4 (graph_ops, shadow, v100_exchange)
    "flliper.srt.pdflip",   # FORMHP-GC-QUIET: gc_instrument, when this process may collect (standard library only; the package's own __init__ imports nothing)
]


def peer_tree_modules(path):
    """The flliper modules a peer source imports, by AST: from-imports (``from flliper.srt import X`` names the module ``flliper.srt.X``), plain imports, and
    the constant (or ``MOE_PKG + ...``) targets of ``importlib.import_module``."""
    import ast

    tree = ast.parse(open(path).read())
    mods = set()

    def targets(x):
        if isinstance(x, ast.Constant):
            return [x.value]
        if isinstance(x, ast.BinOp) and isinstance(x.left, ast.Name) and x.left.id == "MOE_PKG":
            return ["flliper.srt.layers.moe" + s for s in targets(x.right)]
        if isinstance(x, ast.IfExp):
            return targets(x.body) + targets(x.orelse)
        return []

    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] == "flliper":
            # ``from flliper.srt import X`` / ``from flliper.srt.layers.moe import X`` name the MODULE flliper.srt.X / flliper.srt.layers.moe.X
            mods.update([n.module + "." + a.name for a in n.names] if n.module in ("flliper.srt", "flliper.srt.layers.moe") else [n.module])
        elif isinstance(n, ast.Import):
            mods.update(a.name for a in n.names if a.name.split(".")[0] == "flliper")
        elif isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "import_module" and n.args:
            mods.update(t for t in targets(n.args[0]) if str(t).split(".")[0] == "flliper")
    return sorted(mods)


def test_the_v100_peer_imports_only_the_shared_stage_modules_and_nothing_heavy_and_is_unchanged_by_the_relay():
    """S5a / einecode S2 replace the 'import free' pin of 1108 (the peer is a member of the tree, on purpose): the flliper modules the peer imports are EXACTLY
    PEER_TREE_MODULES -- the shared stage service, its compute part, its pin code and END2 plus the sources of the protocol numbers and rules it used to
    restate -- and the peer imports no heavy package (the hull's guard is the runtime check: test_formhp_v100_rank_1109, gate pflicht / schwer=0)."""
    import ast
    import os as _os

    path = _os.path.join(_os.path.dirname(_os.path.abspath(sc.__file__)), "formhp_v100_peer.py")
    tree = ast.parse(open(path).read())
    mods = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)] + [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    got = peer_tree_modules(path)
    assert got == PEER_TREE_MODULES, (sorted(set(got) - set(PEER_TREE_MODULES)), sorted(set(PEER_TREE_MODULES) - set(got)))
    heavy = ("transformers", "sglang", "sgl_kernel", "flashinfer", "msgspec", "vllm")
    assert not any(m.split(".")[0] in heavy for m in mods), [m for m in mods if m.split(".")[0] in heavy]
    assert "RELAY_K0" not in open(path).read()                                       # the V100 never sees a relay cell (it is the 3080's tier)


def test_buffer_swap_form_path_routes_every_card_source_through_the_form_copy(monkeypatch):
    """formhp-buffer-swap-1119: with a Marlin form record the bytes come from the FORM COPY -- a 5090 destination is a
    host form landing (job.form_up), a partner destination a form-mail DOWN item (source tag TIER_CPU, in job.form_only); no UP half, no PREPARE of the source card, no
    relay / v2v; even 3080 -> 3080 has a path now. FLLIPER_FORMHP_FORM_PATH=0 = the old routes."""
    d = _relay_driver()
    tt = d.executor.tables
    d.form_marlin = types.SimpleNamespace(has=lambda l, e: True)
    monkeypatch.setattr(sc, "form_mail_direct_on", lambda: True)
    e = 4
    s0 = int(tt.slot_of[0][e])
    job = sc._Job(id=70, programs=[], planned={}, link=0, deferred=0)
    job.ring, job.flip, job.bar_on = True, True, False
    job.moves = [(0, e, TIER_PEER1, s0, T4, 2)]
    d._build_items(job)
    sc._assign_k(job)
    assert [it[:6] for it in job.down] == [(2, 0, 0, e, TIER_CPU, -1)] and not job.up and not job.relay and job.form_only == {(0, e)}
    host_e = next((x for x in range(len(tt.tier_of[0])) if int(tt.tier_of[0][x]) == TIER_HOST), None)
    used = set(int(tt.slot_of[0][x]) for x in range(len(tt.tier_of[0])) if int(tt.tier_of[0][x]) == TIER_HOST)
    free_host = next((r for r in range(64) if r not in used), 0)
    d._check_flip = lambda moves: None                                                 # (the routing is under test, not the stand-in's spare rule)
    job2 = sc._Job(id=71, programs=[], planned={}, link=0, deferred=0)
    job2.ring, job2.flip, job2.bar_on = True, True, False
    job2.moves = [(0, e, TIER_PEER1, s0, TIER_HOST, free_host)]
    d._build_items(job2)
    assert job2.form_up == [(0, e, TIER_PEER1, s0, TIER_HOST, free_host)] and not job2.up and not job2.down
    if host_e is None:
        return
    job3 = sc._Job(id=72, programs=[], planned={}, link=0, deferred=0)
    job3.ring, job3.flip, job3.bar_on = True, True, False
    job3.moves = [(0, host_e, TIER_HOST, int(tt.slot_of[0][host_e]), T4, 3)]
    d._build_items(job3)
    assert [it[4] for it in job3.down] == [TIER_CPU] and not job3.bdown and (0, host_e) in job3.form_only   # the 5090 is not read
    monkeypatch.setenv("FLLIPER_FORMHP_FORM_PATH", "0")
    job4 = sc._Job(id=73, programs=[], planned={}, link=0, deferred=0)
    job4.ring, job4.flip, job4.bar_on = True, True, False
    job4.moves = [(0, e, TIER_PEER1, s0, T4, 2)]
    d._build_items(job4)
    assert job4.relay == {(0, e): (0, 2)} and job4.up                                  # the old relay
