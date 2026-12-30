# SPDX-License-Identifier: Apache-2.0
"""formhp-ringback-1108 / -ringback2-1108: free 5090 rows are refilled with the hottest experts (A, review partnerbal-1108).

230v7m held 72.9 host experts per layer against 103.1 in 230v7h with the same booked VRAM: since formhp-ringgpu-1107 the ring parks the 5090's coldest
experts on free V100 homes (a real DOWN copy) and nothing brought them back; boot ...1009 had ~60 empty rows per layer after a return beside 1413 cold
lookups per decode round. Pinned (CPU only):
  * the ring job's COMMIT books its parks on a room tier (immutable mapping, incremental: a later commit of a parked expert takes it out); a 3080 park is
    named ``park_3080``, not booked; CPU parks / room jobs are not booked;
  * the room 'back' job refills the 5090 rows free ABOVE the ring's landing target: the room's lent experts first, then the hottest candidates by heat x
    price wherever they lie (V100 parks over their lane, the CPU tier host-local); never while a room is pending / held; switch off = nothing;
  * no double booking of a home between the lent experts and the refill (mutant MA: the ``used`` exclusion removed -> red);
  * a result kept over a commit is cut to the CURRENT ring target at the take (review M1; mutant: no trim -> red);
  * the event "return done" hands the refill to the plan thread at once (no tick); its commit measures event -> refill (``refill_s``);
  * ``RoomJobState.kind`` names the job in flight (out / back / pair); the lane-hold rule itself belongs to the nocpu builder (review 4.);
  * the instrument on FORMHP-SWAP-SUMMARY.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

import os
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_v100_room_1106 as TR  # noqa: E402
from flliper.srt import formhp_kv_elastic as KE  # noqa: E402
from flliper.srt import formhp_v100_room as vr  # noqa: E402
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402

T4, T5 = TR.T4, TR.T5
CAPS = {"down": 8, "up": 8, "bdown": 0, "bup": 0}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(sc.RING_BACK_ENV, raising=False)
    monkeypatch.delenv(sc.RING_BACK_CPU_ENV, raising=False)
    monkeypatch.delenv(sc.RING_BACK_3080_ENV, raising=False)
    monkeypatch.setattr(sc, "_refill_prices", lambda: None)   # no TIER-COST recorder in a unit test: rank by heat (the price tests set their own)
    vr.reset_for_tests()
    for k in list(sc.RING_BACK):
        sc.RING_BACK[k] = None if k in ("last_refill_s", "pf_before") else (0.0 if k == "max_refill_s" else 0)
    from flliper.srt import formhp_chunk_fit as _cf

    _cf._CHAIN.update(open=False, t0=None, listeners=[], r0=None, ends_run=0)
    for k in list(sc.PINGPONG):
        sc.PINGPONG[k] = 0
    yield
    _cf._CHAIN.update(open=False, t0=None, listeners=[], r0=None, ends_run=0)
    from flliper.srt import formhp_partner_balance as _pb

    _pb.set_active(None)
    vr.reset_for_tests()
    sc._AUX_TL.snap = None


def _flip(d, job):
    """the COMMIT's tier flip by the moves (as _flip_local_and_send does with the ring cells / CPU rows)"""
    tt = d.executor.tables
    for l, e, _st, _sa, dt, da in job.moves:
        if int(dt) == TIER_CPU:
            tt.tier_of[l][e], tt.slot_of[l][e], tt.cpu_row[l][e] = TIER_CPU, -1, da
        else:
            tt.tier_of[l][e], tt.slot_of[l][e], tt.cpu_row[l][e] = dt, da, -1


def _commit(d, job):
    _flip(d, job)
    d.holder, d.flip_totals, d._flush = None, {"jobs": 0, "ring_jobs": 0, "moves": 0, "zero_copy": 0, "flip_ms_max": 0.0}, False
    d._commit_finish = lambda job: None
    sc.CascadeSwapDriver._commit_flip_after(d, job, 0.0, 0.0)


def _world(ring_slots=1, host_rows=6, cpu_heat=0.0, peer_heat=0.0):
    d = TR._driver(host_rows=host_rows)
    d.add_spare_slots(T4, [2, 2])
    d.room_tiers, d.v100_room = (T4, T5), True
    room = [False]
    d.room_held = lambda: room[0]
    d.room_victims = lambda: {}
    d.settings.ring_slots = ring_slots
    d.executor.heat[:, 12:] = cpu_heat          # the CPU tier (experts 12-15): cold unless a test heats it
    d.executor.heat[:, 4:8] = peer_heat         # the 3080s (experts 4-5 tier 1, 6-7 tier 2): cold unless a test heats them
    d.executor.heat[:, 8:12] = 0.0              # the V100 residents (experts 8-9 tier 4, 10-11 tier 5): cold unless a test heats them (backheat-1110 A1b: they are candidates of the back-by-heat plan)
    launched = []
    d._launch = lambda job: launched.append(job)
    return d, room, launched


def _job(jid, moves, ring=True, room=None):
    job = sc._Job(id=jid, programs=[], planned={}, link=0, deferred=0)
    job.ring, job.flip, job.room = ring, True, room
    job.moves = list(moves)
    return job


def _park(d, es=(2, 3), tier=T4):
    """a ring job that parked host experts ``es`` of layer 0 on the free homes 2, 3 of ``tier`` (as _ring_moves plans them), committed"""
    job = _job(7, [(0, int(e), TIER_HOST, int(d.executor.tables.slot_of[0][e]), tier, 2 + i) for i, e in enumerate(es)])
    _commit(d, job)
    return job


def test_the_ring_commit_books_its_gpu_parks_and_the_back_job_returns_them_above_the_ring_target():
    d, room, launched = _world(ring_slots=1)
    _park(d)
    assert d.ring_parked == {(0, 2): T4, (0, 3): T4} and sc.RING_BACK["parked"] == 2
    assert isinstance(d.ring_parked, type(sc._EMPTY_MAP))                       # immutable (review M2)
    # the host now: experts 0, 1 in slots 0, 1; free rows 2, 3, 4, 5; the ring keeps 1 -> three rows above it
    assert d._spares(0, TIER_HOST) == [2, 3, 4, 5]
    d.on_handback_done()                                                        # the event (no plan thread in the harness: the next boundary computes)
    assert sc.CascadeSwapDriver._plan_room_v100(d, CAPS) is True
    back = launched[-1]
    assert back.room == "back"
    assert [(m[1], m[2], m[4], m[5]) for m in back.moves] == [(3, T4, TIER_HOST, 3), (2, T4, TIER_HOST, 4)]   # hottest first, the ring's row 2 stays free
    _commit(d, back)
    assert d.ring_parked == {} and sc.RING_BACK["back_moves"] == 2 and sc.RING_BACK["refill_v100"] == 2 and sc.RING_BACK["back_jobs"] == 1
    assert sc.RING_BACK["last_refill_s"] is not None                            # event -> refill committed, measured
    assert vr.STATS["back_moves"] == 0                                         # review N2: the room's own back counter stays the room's
    assert int(d.executor.tables.tier_of[0][2]) == TIER_HOST and int(d.executor.tables.tier_of[0][3]) == TIER_HOST
    assert sc.CascadeSwapDriver._plan_room_v100(d, CAPS) is False      # nothing left out


def test_the_ring_targets_spares_are_never_filled():
    d, room, launched = _world(ring_slots=4)                           # the ring keeps all 4 free rows
    _park(d)
    assert sc.CascadeSwapDriver._plan_room_v100(d, CAPS) is False and not launched
    d.settings.ring_slots = 3                                          # one row above the target -> the hottest park only
    assert sc.CascadeSwapDriver._plan_room_v100(d, CAPS) is True
    assert [m[1] for m in launched[-1].moves] == [3]


def test_the_hottest_by_heat_x_price_wins_wherever_it_lies(monkeypatch):
    d, room, launched = _world(ring_slots=1)
    _park(d)                                                           # parks e2 (heat 2), e3 (heat 3) on the x16
    d.executor.heat[0, 12] = 1.0                                       # a CPU expert, COLDER than both parks ...
    monkeypatch.setattr(sc, "_refill_prices", lambda: {"host": 1.5, "peer": 3.7, "cpu": 30.0})   # ... but on the 20x dearer tier
    assert sc.CascadeSwapDriver._plan_room_v100(d, CAPS) is True
    mv = [(m[1], m[2]) for m in launched[-1].moves]
    assert mv[0] == (12, TIER_CPU) and mv[1:] == [(3, T4), (2, T4)], mv   # 1 x 28.5 > 3 x 2.2 > 2 x 2.2
    _commit(d, launched[-1])
    assert sc.RING_BACK["refill_cpu"] == 1 and sc.RING_BACK["refill_v100"] == 2
    # by heat alone (no recorder) the parks go first, the cold CPU expert after them
    d2, _r, l2 = _world(ring_slots=1)
    _park(d2)
    d2.executor.heat[0, 12] = 1.0
    monkeypatch.setattr(sc, "_refill_prices", lambda: None)
    assert sc.CascadeSwapDriver._plan_room_v100(d2, CAPS) is True
    assert [(m[1], m[2]) for m in l2[-1].moves] == [(3, T4), (2, T4), (12, TIER_CPU)]


def test_cold_rows_stay_empty_and_the_cpu_budget_bounds_a_job(monkeypatch):
    d, room, launched = _world(ring_slots=0, cpu_heat=0.0)             # no park, a cold CPU tier: nothing worth a row
    assert sc.CascadeSwapDriver._plan_room_v100(d, CAPS) is False
    d.executor.heat[:, 12:] = 5.0
    monkeypatch.setenv(sc.RING_BACK_CPU_ENV, "1")
    assert sc.CascadeSwapDriver._plan_room_v100(d, CAPS) is True
    assert sum(1 for m in launched[-1].moves if m[2] == TIER_CPU) == 1


def test_nothing_comes_back_while_a_room_is_pending_or_held():
    d, room, launched = _world()
    _park(d)
    d.seat_of_tier = {t: s for t, s in d.seat_of_tier.items() if t >= 4}   # formhp-opferkette-1110: no live 3080 stage -- the lend chain starts at the x16
    room[0] = True
    assert sc.CascadeSwapDriver._plan_room_v100(d, CAPS) is False
    room[0] = False
    d.room_victims = lambda: {1: [0]}                                  # a pending room's victims: the 'out' job goes first, no back
    assert sc.CascadeSwapDriver._plan_room_v100(d, CAPS) is True and launched[-1].room == "out"


def test_the_switch_off_neither_books_nor_brings_back(monkeypatch):
    monkeypatch.setenv(sc.RING_BACK_ENV, "0")
    d, room, launched = _world()
    _park(d)
    assert not d.__dict__.get("ring_parked") and sc.RING_BACK["parked"] == 0
    d.ring_parked = {(0, 2): T4}
    d.executor.heat[:, 12:] = 9.0
    assert sc.CascadeSwapDriver._plan_room_v100(d, CAPS) is False
    assert d.on_handback_done() is False


def test_3080_and_cpu_parks_are_not_booked_and_a_later_commit_takes_a_park_out():
    d, room, launched = _world()
    _commit(d, _job(8, [(0, 3, TIER_HOST, 3, TIER_CPU, 0)]))           # a CPU park (the standby row): nothing to bring back over a lane
    assert not d.__dict__.get("ring_parked")
    d.add_spare_slots(TIER_PEER1, [1, 1])
    _commit(d, _job(9, [(0, 2, TIER_HOST, 2, TIER_PEER1, 2)]))         # a 3080 park: not booked as a park (review N3; the 3080 refill covers its hottest)
    assert not d.__dict__.get("ring_parked") and sc.RING_BACK["park_3080"] == 1
    d2, _r, _l = _world()
    _park(d2, es=(2,))
    assert d2.ring_parked == {(0, 2): T4}
    before = d2.ring_parked
    _commit(d2, _job(10, [(0, 2, T4, 2, TIER_CPU, 3)], ring=False))    # a pair / grow commit moves the parked expert elsewhere: taken out at THIS commit
    assert d2.ring_parked == {} and before == {(0, 2): T4}             # the old mapping a hand-over may hold is never mutated


def test_the_plan_thread_form_reads_only_the_snapshot(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_BACK_BY_HEAT", "0")   # pins the refill path: with back-by-heat (A1b) a hot V100 RESIDENT (e3 after the park commit) is a candidate whatever the snapshot's parks say
    d, room, launched = _world()
    _park(d, es=(3,))
    d.ring_parked = sc._EMPTY_MAP                                      # the live set is NOT read on the plan thread
    sc._AUX_TL.snap = {"ring_parked": {(0, 3): T4}}                    # what _aux_snapshot hands the plan thread (a reference)
    got = sc.CascadeSwapDriver._plan_room_v100(d, CAPS, None, False, {}, {})
    assert got is not None and got[1] == "back" and [(m[1], m[5]) for m in got[0]] == [(3, 4)]   # free rows 3, 4, 5 above the kept 1 -> row 4
    assert not launched                                                # computed only
    sc._AUX_TL.snap = {"lent": {}}                                     # the snapshot carried no parks: none
    d.ring_parked = {(0, 3): T4}
    assert sc.CascadeSwapDriver._plan_room_v100(d, CAPS, None, False, {}, {}) is None


def test_the_snapshot_passes_the_mapping_by_reference():
    d, room, launched = _world()
    _park(d)
    d._claimed_cpu = lambda: {}
    d._flip_on = lambda: True
    d._room_victims_now = lambda: {}
    d._room_lent_pruned = lambda: {}
    snap = sc.CascadeSwapDriver._aux_snapshot(d)
    assert snap["ring_parked"] is d.ring_parked and "host_keep" not in snap


def test_the_room_lent_experts_go_first_and_share_the_budget():
    d, room, launched = _world(ring_slots=1)
    _park(d, es=(2,))
    d.room_lent = {(0, 3): T4}
    d.executor.tables.tier_of[0][3], d.executor.tables.slot_of[0][3] = T4, 3
    one = {"down": 1, "up": 1, "bdown": 0, "bup": 0}                    # ONE up slot of the seat: the room's lent expert takes it
    assert sc.CascadeSwapDriver._plan_room_v100(d, one) is True
    assert [m[1] for m in launched[-1].moves] == [3]


def test_lent_and_refill_never_book_the_same_home():
    """review MA: keep 0 and a budget for both -- the refill must skip the home the room's lent expert takes (mutant: the ``used`` exclusion removed -> red)."""
    d, room, launched = _world(ring_slots=0)
    _park(d, es=(2,))
    d.room_lent = {(0, 3): T4}
    d.executor.tables.tier_of[0][3], d.executor.tables.slot_of[0][3] = T4, 3
    assert sc.CascadeSwapDriver._plan_room_v100(d, CAPS) is True
    mv = launched[-1].moves
    homes = [(m[0], m[5]) for m in mv if m[4] == TIER_HOST]
    assert sorted(m[1] for m in mv) == [2, 3] and len(homes) == len(set(homes)), mv
    sc.check_permutation  # (the flip's own check of the destinations, below, refuses a doubled one)
    d._check_flip(mv)


def test_a_result_kept_over_a_commit_is_cut_to_the_current_ring_target():
    """review M1: planned under target 1 (three rows above it), taken after the target rose to 3 (one row above it) -> only the hottest refill stays."""
    d, room, launched = _world(ring_slots=1)
    _park(d)
    got = sc.CascadeSwapDriver._plan_room_v100(d, CAPS, None, False, {}, {})
    assert [m[1] for m in got[0]] == [3, 2]
    d.settings.ring_slots = 3                                          # a commit raised the ring's landing target meanwhile
    cut = sc.CascadeSwapDriver._ring_back_take_trim(d, got)
    assert [m[1] for m in cut[0]] == [3] and sc.RING_BACK["take_trim"] == 1
    d.settings.ring_slots = 4
    assert sc.CascadeSwapDriver._ring_back_take_trim(d, got) is None   # no row above the target left: nothing is taken
    d.settings.ring_slots = 1
    assert sc.CascadeSwapDriver._ring_back_take_trim(d, got) is got    # unchanged target: the result as planned


def test_the_return_done_event_hands_the_refill_to_the_plan_thread_at_once(monkeypatch):
    d, room, launched = _world()
    subs = []
    d.settings.background = True
    monkeypatch.setattr(sc, "_plan_async_on", lambda: True)
    d._plan_pool_get = lambda: types.SimpleNamespace(submit=lambda fn, *a: subs.append((fn, a)) or types.SimpleNamespace(done=lambda: False))
    d._aux_key = lambda: ("k",)
    d._aux_snapshot_timed = lambda: {"snap": 1}
    d._aux = {"fut": None, "res": ("old",), "flip": True}
    assert d.on_handback_done() is True
    assert len(subs) == 1 and subs[0][1] == (("k",), {"snap": 1}) and d._aux["res"] is None and sc.RING_BACK["kicks"] == 1
    assert d.on_handback_done() is False and sc.RING_BACK["kick_deferred"] == 1   # a computation in flight: the next boundary asks afresh
    # the kv side calls the hook when a return CLOSES (not when it is interrupted)
    src = open(KE.__file__).read()
    body = src[src.index("    def _handback_log("):src.index("    # -- formhp-handback-gate-1107: cold_total of the first decode rounds")]
    assert 'getattr(drv, "on_handback_done", None)' in body and "not interrupted" in body


def test_room_job_state_names_the_kind_of_the_job_in_flight():
    d, room, launched = _world()
    d.v100_room = False
    d.state = d.STAGING_UP
    for job_room, kind in (("out", "out"), ("back", "back"), (None, "pair")):
        d.job = types.SimpleNamespace(room=job_room, id=5, staged=[], stage_down_ms=0.0, stage_up_ms=0.0)
        assert sc.CascadeSwapDriver.room_job_state(d).kind == kind
    d.state = d.IDLE
    assert sc.CascadeSwapDriver.room_job_state(d).kind == ""
    # the lane hold is untouched by this branch (review 4.: ONE rule, built by the nocpu builder)
    src = open(KE.__file__).read()
    assert "rjs.kind" not in src[src.index("    def _lane_hold("):src.index("    # -- formhp-roomchg-1105 Hebel 4")]


def test_the_summary_line_carries_host_rows():
    d, room, launched = _world(ring_slots=1)
    _park(d)
    txt = sc.CascadeSwapDriver._host_rows_fmt(d)
    # layer 0: 2 experts, 4 free rows - 1 kept = 3 empty; layer 1: 4 experts, 2 free - 1 kept = 1 empty (medians over the 2 layers)
    assert txt.startswith("host_rows filled_med=3.0 empty_med=2.0 empty_sum=4 ring_parked=2 ring_back=0/0 refill_v100=0 refill_cpu=0 refill_3080=0"), txt
    assert "refill_s=-" in txt and "park_3080=0" in txt


# ---------------------------------------------------------------------------------------------------------------------------
# formhp-ringback3-1108: the 3080s' hottest come up ONE WAY into free 5090 rows
# ---------------------------------------------------------------------------------------------------------------------------
class _PB:
    def __init__(self, seq, sums):
        self.snap = types.SimpleNamespace(seq=seq, tiers=(TIER_PEER1, sc.TIER_PEER2, T4, T5), sums_ms=sums)

    def snapshot(self):
        return self.snap


def test_the_3080s_hottest_come_up_one_way_and_leave_a_spare():
    d, room, launched = _world(ring_slots=1)
    d.executor.heat[0, 5] = 50.0                                       # a hot 3080 expert (tier 1, slot 1)
    assert sc.CascadeSwapDriver._plan_room_v100(d, CAPS) is True
    mv = launched[-1].moves
    assert [(m[1], m[2], m[4]) for m in mv if m[0] == 0] == [(5, TIER_PEER1, TIER_HOST)], mv   # one way: nothing goes back down to the 3080
    assert not any(m[4] == TIER_PEER1 for m in mv)
    _commit(d, launched[-1])
    assert sc.RING_BACK["refill_3080"] == 1 and sc.RING_BACK["refill_v100"] == 0
    assert int(d.executor.tables.tier_of[0][5]) == TIER_HOST and 1 in d._spares(0, TIER_PEER1)   # its 3080 home is a spare now (the ring can park there)


def test_the_3080_budget_is_bounded_by_both_lanes_and_the_switch_turns_it_off(monkeypatch):
    d, room, launched = _world(ring_slots=0)                           # four free rows above the target
    d.executor.heat[0, 4], d.executor.heat[0, 5] = 40.0, 50.0
    d.mailbox.bar = types.SimpleNamespace(slots=1, disabled="")        # one BAR1 up slot per seat: never more halves than the narrower lane holds
    assert sc.CascadeSwapDriver._plan_room_v100(d, CAPS) is True
    assert [m[1] for m in launched[-1].moves if m[2] == TIER_PEER1] == [5]
    monkeypatch.setenv(sc.RING_BACK_3080_ENV, "0")
    d2, _r, l2 = _world(ring_slots=0)
    d2.executor.heat[0, 5] = 50.0
    assert sc.CascadeSwapDriver._plan_room_v100(d2, CAPS) is False and not l2


def test_the_late_seat_wins_by_its_measured_finish_time():
    from flliper.srt import formhp_partner_balance as _pb

    d, room, launched = _world(ring_slots=1)                           # ONE free row above the target per layer 0
    d.executor.heat[0, 5], d.executor.heat[0, 7] = 20.0, 20.0         # equally hot on 3080a (tier 1) and 3080b (tier 2) ...
    _pb.set_active(_PB(3, (5.0, 12.0, 6.0, 8.0)))                      # ... 3080b measured late (12 ms against a 7.75 ms mean)
    assert sc.CascadeSwapDriver._plan_room_v100(d, CAPS) is True
    assert [(m[1], m[2]) for m in launched[-1].moves if m[0] == 0] == [(7, sc.TIER_PEER2)]
    _pb.set_active(_PB(3, (12.0, 5.0, 6.0, 8.0)))                      # mirrored measurement: 3080a goes first
    d2, _r, l2 = _world(ring_slots=1)
    d2.executor.heat[0, 5], d2.executor.heat[0, 7] = 20.0, 20.0
    assert sc.CascadeSwapDriver._plan_room_v100(d2, CAPS) is True
    assert [(m[1], m[2]) for m in l2[-1].moves if m[0] == 0] == [(5, TIER_PEER1)]


def test_the_summary_names_refill_3080_and_the_partner_finish_before_and_after():
    from flliper.srt import formhp_partner_balance as _pb

    d, room, launched = _world(ring_slots=1)
    d.executor.heat[0, 5] = 50.0
    _pb.set_active(_PB(3, (12.0, 12.0, 6.0, 8.0)))
    assert sc.CascadeSwapDriver._plan_room_v100(d, CAPS) is True
    _commit(d, launched[-1])
    txt = sc.CascadeSwapDriver._host_rows_fmt(d)
    assert "refill_3080=1" in txt and "partner_finish_ms_before=t1:12.00,t2:12.00,t4:6.00,t5:8.00" in txt and "partner_finish_ms_after=-" in txt, txt
    _pb.set_active(_PB(4, (10.5, 12.0, 6.0, 8.0)))                     # the next PEERSKEW window measured the refill
    assert "partner_finish_ms_after=t1:10.50" in sc.CascadeSwapDriver._host_rows_fmt(d)


def test_a_one_way_3080_up_item_builds_in_the_flip_job():
    """the data plane: the back job's 3080 -> 5090 move is ONE unpaired UP item (a flip job allows it, as the ring's 3080 -> CPU parks)."""
    d, room, launched = _world(ring_slots=1)
    d.executor.heat[0, 5] = 50.0
    assert sc.CascadeSwapDriver._plan_room_v100(d, CAPS) is True
    job = launched[-1]
    d.holder = {}
    sc.CascadeSwapDriver._build_items(d, job)
    ups = list(job.up) + list(job.bup)
    assert [(int(it[3]), int(it[6])) for it in ups] == [(5, TIER_HOST)] and not job.down and not job.bdown


def test_a_room_back_job_never_uses_a_fallen_back_bar1_lane():
    """review partnerbal-1108 Nachtrag 2 H-R1 (the reviewer's probe, red first): after a BAR1 fallback (``bar.disabled``) the 3080 UP half of the refill goes
    through the mailbox, never onto the switched-off lane; a build refusal is named, the cascade is not disabled."""
    d, room, launched = _world(ring_slots=1)
    d.executor.heat[0, 5] = 50.0
    d.mailbox.bar = types.SimpleNamespace(slots=8, disabled="p2pcheck fell back")
    assert sc._plan_bar(d.mailbox) is None
    assert sc.CascadeSwapDriver._plan_room_v100(d, CAPS) is True
    job = launched[-1]
    assert job.bar_on is False
    d.holder = {}
    sc.CascadeSwapDriver._build_items(d, job)
    assert not job.bup and [int(it[3]) for it in job.up] == [5], (list(job.up), list(job.bup))


def test_a_refused_room_build_is_named_not_raised():
    d, room, launched = _world(ring_slots=1)
    d.executor.heat[0, 5] = 50.0

    def _refuse(job):
        raise sc.BuildRefusedError("seat 0: 9 up items exceed the lane's 8 slots (admission)")

    d._launch = _refuse
    assert sc.CascadeSwapDriver._plan_room_v100(d, CAPS) is False
    assert d._pstats()["room_build_refused"] == 1


def test_one_filler_order_fill_free_restores_only_the_lend_victims_during_a_hand_back(monkeypatch):
    """review MITTEL: two fillers with two orders blocked each other -- with the refill armed, fill_free restores only the lend ledger's victims while a hand-back
    is open; the refill takes the rest by heat x price at the return's close."""
    d, room, launched = _world()
    d._flip_on = lambda: True
    assert d.refill_owns_free_rows() is True
    monkeypatch.setenv(sc.RING_BACK_ENV, "0")
    assert d.refill_owns_free_rows() is False
    monkeypatch.delenv(sc.RING_BACK_ENV)
    d.v100_room = False
    assert d.refill_owns_free_rows() is False
    src = open(KE.__file__).read()
    body = src[src.index("    def fill_free("):src.index("        async_ok = handback_async_on()", src.index("    def fill_free("))]
    assert '"refill_owns_free_rows"' in body and "if (hb is not None or _refill_for_rest) and refill_owned and its:" in body and "int(it[0]) in _lent_l" in body   # formhp-stepwait-1110 L2: also for rows owed outside a return that went to the refill (``_owed_refill``)


def test_the_cost_fields_and_the_before_after_reset_per_return():
    d, room, launched = _world(ring_slots=1)
    d.executor.heat[0, 12] = 9.0                                       # a hot CPU expert: a CPU refill
    assert sc.CascadeSwapDriver._plan_room_v100(d, CAPS) is True
    job = launched[-1]
    job.stage_down_ms, job.stage_up_ms = 3.0, 1.5
    _commit(d, job)
    txt = sc.CascadeSwapDriver._host_rows_fmt(d)
    assert "refill_plan_ms=" in txt and "refill_cpu_stage_ms=4.5/max4.5/jobs1" in txt, txt
    sc.RING_BACK["pf_before"] = (3, {1: 12.0})
    d.on_handback_done()
    assert sc.RING_BACK["pf_before"] is None


def test_the_refill_owns_no_rows_it_cannot_fill(monkeypatch):
    """review partnerbal-1108 Nachtrag 3 N3-1 (the reviewer's probe): both V100 room tiers static / locked out -> no room job can plan, so the refill must not
    claim the free rows (fill_free keeps its whole rule)."""
    d, room, launched = _world(ring_slots=0)
    d._flip_on = lambda: True
    d.executor.heat[0, 2] = 50.0
    assert d.refill_owns_free_rows() is True                           # live room tiers: the refill plans
    monkeypatch.setattr(sc, "static_partner_tiers", lambda drv: frozenset(int(t) for t in drv.room_tiers))
    assert sc.CascadeSwapDriver.room_tiers_live(d) == ()
    planned = sc.CascadeSwapDriver._plan_room_v100(d, CAPS)
    owns = sc.CascadeSwapDriver.refill_owns_free_rows(d)
    assert planned is False and owns is False, (planned, owns)


# ---------------------------------------------------------------------------------------------------------------------------
# formhp-ringback6-1108 (collect-stall-230v7p-1108): no out / back ping-pong inside a prefill chain
# ---------------------------------------------------------------------------------------------------------------------------
def _lent_world():
    d, room, launched = _world(ring_slots=1)
    _park(d, es=(2,))
    d.room_lent = {(0, 3): T4}
    d.executor.tables.tier_of[0][3], d.executor.tables.slot_of[0][3] = T4, 3
    return d, room, launched


def test_nothing_comes_back_while_the_prefill_chain_runs_and_all_comes_back_at_its_end():
    from flliper.srt import formhp_chunk_fit as cf

    d, room, launched = _lent_world()
    cf.note_prefill_chain_open()                                       # a pass was sized: the chain runs (between two passes the room is handed back)
    assert sc.CascadeSwapDriver._plan_room_v100(d, CAPS) is False and not launched
    assert sc.PINGPONG["chain_hold"] == 1
    kicks = []
    d.on_prefill_chain_end = lambda: kicks.append(1) or True          # the registered hook (bound at registration)
    assert cf.note_prefill_chain(True, False) is False                # a prefill still waits, no decode: the chain stays open
    assert cf.note_prefill_chain(False, False) is True                # no prefill waits any more: the chain ends -- ONE event
    assert cf.note_prefill_chain(False, False) is False               # no second event for the same end
    assert sc.CascadeSwapDriver._plan_room_v100(d, CAPS) is True
    assert sorted(m[1] for m in launched[-1].moves) == [2, 3]          # the lend victim and the park come back now


def test_a_decode_round_ends_the_chain_too_and_the_end_kicks_the_refill():
    from flliper.srt import formhp_chunk_fit as cf

    d, room, launched = _lent_world()
    sc.CascadeSwapDriver._chain_listen(d)
    kicked = []
    d._refill_kick = lambda: kicked.append(1) or True
    cf.note_prefill_chain_open()
    assert cf.note_prefill_chain(True, True) is True                  # a decode round ran: the chain's end (lendack's chain_end), the victims are needed
    assert kicked == [1] and sc.PINGPONG["chain_kicks"] == 1
    assert d.on_handback_done() is True and kicked == [1, 1]          # a pass's return OUTSIDE a chain kicks too
    cf.note_prefill_chain_open()
    assert d.on_handback_done() is False and kicked == [1, 1]         # inside a chain: a pass's return refills nothing


def test_a_result_planned_before_the_chain_opened_is_not_taken_inside_it():
    from flliper.srt import formhp_chunk_fit as cf

    d, room, launched = _lent_world()
    got = sc.CascadeSwapDriver._plan_room_v100(d, CAPS, None, False, {}, d.room_lent)
    assert got is not None and got[1] == "back"
    cf.note_prefill_chain_open()
    assert sc.CascadeSwapDriver._ring_back_take_trim(d, got) is None


def test_the_pingpong_counter_and_the_hysteresis_source():
    d, room, launched = _world(ring_slots=1)
    _commit(d, _job(20, [(0, 2, TIER_HOST, 2, T4, 2)], ring=True, room="out"))
    assert d.recently_moved(0, 2) is True and d.recently_moved(0, 1) is False
    _commit(d, _job(21, [(0, 2, T4, 2, TIER_HOST, 4)], ring=True, room="back"))   # back within the window
    assert sc.PINGPONG["moves"] == 1 and sc.PINGPONG["back"] == 1
    d._mv_last[(0, 2)] = (d._mv_last[(0, 2)][0] - 100.0, TIER_HOST)  # long ago
    _commit(d, _job(22, [(0, 2, TIER_HOST, 4, T4, 2)], ring=True, room="out"))
    assert sc.PINGPONG["moves"] == 1                                   # outside the window: no ping-pong
    assert "pingpong_moves=1/10s(back1," in sc.CascadeSwapDriver._host_rows_fmt(d)


def test_the_scheduler_tick_carries_the_chain_end():
    from flliper.srt import formhp_scheduler_hooks as hk

    src = open(hk.__file__).read()
    body = src[src.index("def handback_tick("):]
    body = body[: body.index("\ndef ", 10)]
    assert "_cfc.note_prefill_chain(_pfw, _dec, _rr)" in body          # formhp-peerrtt-1108: _dec = last_batch decode OR the RUN's rounds moved
    assert "_dec = _cfd.decode_ran_in_chain(_rr)" in body
    assert "_cfo.note_prefill_chain_open(_run_rounds(self))" in src


def test_the_chain_state_is_in_the_aux_key():
    """review partnerbal-1108 Nachtrag 5 P5-1 (the reviewer's probe): a no-back result computed inside the chain must not stay valid after its end -- the aux key
    changes at the chain's end, so the next boundary computes afresh and the lend victims come back without waiting for a foreign key change."""
    from flliper.srt import formhp_chunk_fit as cf

    d, room, launched = _world(ring_slots=1)
    _park(d)
    d._flip_on = lambda: True
    cf.note_prefill_chain_open()
    k_in = sc.CascadeSwapDriver._aux_key(d)
    in_chain = sc.CascadeSwapDriver._plan_room_v100(d, CAPS, None, False)
    cf.note_prefill_chain(False, True)
    k_out = sc.CascadeSwapDriver._aux_key(d)
    after = sc.CascadeSwapDriver._plan_room_v100(d, CAPS, None, False)
    assert in_chain is None and after is not None and after[1] == "back"
    assert k_in != k_out
