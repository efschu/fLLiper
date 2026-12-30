# SPDX-License-Identifier: Apache-2.0
"""formhp-qmadmit-1111: the flip-era seat scheduler (backfill + SEAT-AGE displacement) on Form B.

THE FINDING (int9 boot 065038, D log): the displacement half of the flip scheduler never ran on Form B.
``d_park_runtime.displace_for_age`` IS called every admission pass (7 SEAT-AGE VIEW-STALE lines prove it),
but every age comparison reads ``seat_age.rid_age`` -- the FRONT arrival counter ``^pdflip-\\d+-(\\d+)``.
Form B's rids are UUIDs (0 pdflip-format rids in the boot): every request is UNKNOWN_AGE, the strict
older/younger comparison of ``displace_victim`` never holds, and ``kv_displace_would_fit``'s young filter
is empty. 0 SEAT-AGE DISPLACE / 0 DISPLACE-VERDICT lines; the heads waited for the natural drain
(head wait p50 67.1 s, p90 244.6 s, max 372.1 s; 1233 of 1653 printed starve_hold refusals fit beside
the running set but were held). The backfill half (hol_overtake, the guard's tiny lane) already ran.

THE PORT (reuse, not a copy): the SAME functions -- ``displace_for_age`` / ``displace_victim`` /
``kv_displace_would_fit`` / ``victims_needed`` / ``_displace_at`` / ``d_seats.admission_gate`` -- with one
new input: the replicated intake arrival ``req.kv_arrival_seq`` (Scheduler._add_request_to_queue assigns
it once, rank-uniform, kept on retraction; ``d_seats._arrival`` already falls back to it for the seat
order). Gate ``FLLIPER_FORMHP_SEAT_AGE_ARRIVAL`` (default AN) AND ``formhp_detach.host_is_detached``:
the flip forms keep the front counter alone, byte for byte.

EVENTS, NOT ROUNDS (hard): the decision falls in the admission pass at a RUN-end event
(new_request / seat ask / leave) -- ``Scheduler._get_new_batch_prefill_raw`` -> ``_pdflip_d_park_admission``
-> ``d_park_runtime.admission`` -> ``displace_for_age``. The C++ round motor (FORMHP-CXXRUN) runs the
decode rounds with python_ms=0; ``loop_step`` returns True while a RUN owns the batch and the event loop
``continue``s BEFORE any admission. The cost pins below show no displacement Python on the round path.

Mutants (each red here): the gate off / the fallback dropped (test_switch_off_is_the_old_silence,
test_morning_case_head_displaces_the_youngest_until_it_fits); displacement without the fit check
(test_no_displacement_when_it_is_not_enough); the victim not the youngest (the order assertion in the
morning case); a younger waiter displacing (test_a_younger_waiter_never_displaces).
"""
from __future__ import annotations

import inspect
import os
import sys
import types
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt.managers import admission_starvation as AS  # noqa: E402
from flliper.srt.mem_cache import lb_evict_budget as lbb  # noqa: E402
from flliper.srt.pdflip import d_admit_refusal as DAR  # noqa: E402
from flliper.srt.pdflip import d_park_runtime as DPR  # noqa: E402
from flliper.srt.pdflip import d_seats as DS  # noqa: E402
from flliper.srt.pdflip import hol_overtake as H  # noqa: E402
from flliper.srt.pdflip import seat_age as SA  # noqa: E402
from flliper.srt.speculative import formhp_round_run_sched as RRS  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

POOL = 1048576                 # the boot's --max-total-tokens
RUN_ROWS = 149184              # 7 running x 149184 = 1044288 rows taken, 4288 free
HEAD_ROWS = 586000             # the morning head (footprint ~586k, gate=loadback_no_room)
FREE0 = POOL - 7 * RUN_ROWS    # 4288


def _uuid(n: int) -> str:
    """A Form B rid: UUID hex, NO front counter (the boot's rids are all of this shape)."""
    return "%032x" % (0xA1B2C3D4E5F60000 + n)


def _r(rid, rows, seq):
    return SimpleNamespace(rid=rid, origin_input_ids=[0] * rows, output_ids=[], prefix_indices=[],
                           kv_arrival_seq=seq, priority=0,
                           full_untruncated_fill_ids=list(range(rows)),
                           sampling_params=SimpleNamespace(max_new_tokens=4096))


def _batch(reqs):
    b = SimpleNamespace(reqs=list(reqs), released=[], spec_algorithm=None)
    b.release_req = lambda idx, rem, sa, retain=False: b.released.append((b.reqs[idx].rid, retain))
    b.filter_batch = lambda keep_indices: setattr(b, "reqs", [b.reqs[i] for i in keep_indices])
    b.is_empty = lambda: not b.reqs
    return b


def _sched(running, waiting, free):
    box = [free]
    b = _batch(running)
    s = SimpleNamespace(
        waiting_queue=list(waiting), running_batch=b, chunked_req=None,
        server_args=SimpleNamespace(max_running_requests=8),
        token_to_kv_pool_allocator=SimpleNamespace(size=POOL, available_size=lambda: box[0]),
        tree_cache=SimpleNamespace(evictable_size=lambda: 0, page_size=1))
    s._add_request_to_queue = lambda req, is_retracted=False: s.waiting_queue.append(req)
    s._free_box = box
    return s


def _morning():
    """The case: pool full through 7 running, the 586k head waiting, small ones behind.

    Age order: the 3 long sessions (seq 1..3) arrived
    BEFORE the head and keep their seats; the 4 backfills (seq 101..104) overtook the waiting head and are
    YOUNGER than it -- they are the ones the head displaces once that is enough (victims_needed). The head
    (seq 100) is older than every backfill, younger than the sessions."""
    running = [_r(_uuid(i), RUN_ROWS, i) for i in (1, 2, 3, 101, 102, 103, 104)]
    head = _r(_uuid(100), HEAD_ROWS, 100)
    small1 = _r(_uuid(105), 8000, 105)                                # tiny followers still queued behind it
    small2 = _r(_uuid(106), 9000, 106)
    s = _sched(running, [head, small1, small2], FREE0)
    s._pdflip_sa_no_token = head.rid                                  # the adder refused the head last pass
    return s, head, small1, small2


@pytest.fixture
def formb(monkeypatch):
    """Form B solo host, group D, the gate AN (default), the park active -- the boot's form."""
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "D")
    monkeypatch.delenv(DPR.FORMB_ARRIVAL_ENV, raising=False)
    monkeypatch.delenv(SA.ENV, raising=False)
    monkeypatch.setattr("flliper.srt.formhp_detach.host_is_detached", lambda: True)
    monkeypatch.setattr(DS, "d_flip_park_active", lambda *a, **k: True)
    monkeypatch.setattr(DPR, "seat_cap", lambda sched: None)          # cap = max_running_requests = 8
    yield


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


# ---------------------------------------------------------------------------
# the mandatory case: small ones pass, then the head displaces the youngest
# ---------------------------------------------------------------------------
def test_morning_case_small_followers_pass_the_head(formb):
    """The backfill half (already alive on Form B): the head is tried first, the small ones behind it run."""
    s, head, small1, small2 = _morning()
    hp = H.HolPass(s)
    assert hp.may_overtake(head) is True                              # NO_TOKEN of the head: the round goes on
    # the guard's tiny lane admits the small follower while the head stands (footprint 8000+4096 <= 16384)
    fe.reset_for_tests(); lbb.reset_for_tests(); AS.reset_for_tests()
    try:
        with mock.patch.object(AS, "_now", Clock()):
            s.__dict__[DAR.STATE_ATTR] = {head.rid: {"t0": 975.0, "k": 64, "gates": {"loadback_no_room": 64},
                                                     "last": ("loadback_no_room", "NO_TOKEN"), "nums": {}}}
            assert AS.pass_begin(s, s.running_batch, s.waiting_queue) == head.rid
            adder = SimpleNamespace(can_run_list=[])
            assert AS.verdict(s, adder, small1, s.running_batch) is None      # tiny: admitted past the head
            assert AS.STATS["tiny_pass"] == 1 and AS.STATS["holds"] == 0
            assert AS.verdict(s, adder, head, s.running_batch) is None        # the head itself is never held
    finally:
        fe.reset_for_tests(); lbb.reset_for_tests(); AS.reset_for_tests()


def test_morning_case_head_displaces_the_youngest_until_it_fits(formb):
    """The displacement half (the port, B4): the head needs k=4 victims -> ALL 4 youngest park AT ONCE
    (youngest first), so the head fits this pass; the 3 older sessions keep their seats."""
    s, head, _s1, _s2 = _morning()
    got = DPR.displace_for_age(s, s.running_batch)                    # 4288 + 4 x 149184 = 601024 >= 586000
    assert got == _uuid(104)                                          # returns the first (youngest) parked
    assert s.running_batch.released == [(_uuid(q), True) for q in (104, 103, 102, 101)]  # youngest first, whole park
    assert s._pdflip_sa_displaced_now == [_uuid(q) for q in (104, 103, 102, 101)]         # all excluded this pass
    assert len(s.running_batch.reqs) == 3                             # the three OLDER sessions keep their seats
    assert [r.kv_arrival_seq for r in s.running_batch.reqs] == [1, 2, 3]
    parked = [q for q in s.waiting_queue if q.kv_arrival_seq in (101, 102, 103, 104)]
    assert len(parked) == 4
    for v in parked:
        assert DS.park_site(v) == DS.SITE_PRESSURE
        assert getattr(v, DS.DISPLACED_FOR_ATTR) == head.rid          # each waits for the head it left for
        assert v.kv_arrival_seq > head.kv_arrival_seq                 # all younger than the head
    # the head now fits free: no further victim (the remaining running are all OLDER than the head)
    s._free_box[0] += 4 * RUN_ROWS
    s._pdflip_sa_no_token = head.rid
    assert DPR.displace_for_age(s, s.running_batch) is None
    assert len(s.running_batch.released) == 4
    # the adder admits the head (simulated): it leaves the queue, its rows are taken
    s.waiting_queue = [q for q in s.waiting_queue if q is not head]
    s._free_box[0] -= HEAD_ROWS
    assert s._free_box[0] == 601024 - HEAD_ROWS
    assert head.rid not in [rid for rid, _ in s.running_batch.released]


def test_b4_spec_batch_morning_case_parks_all_four(formb):
    """B4 under DFLASH: the spec back-only pool would never suffice (B1); Form B parks all 4 younger
    backfills at once even though none of the youngest is the spec back."""
    s, head, _s1, _s2 = _morning()
    s.running_batch.spec_algorithm = _Spec()
    got = DPR.displace_for_age(s, s.running_batch)
    assert got == _uuid(104)
    assert [rid for rid, _ in s.running_batch.released] == [_uuid(q) for q in (104, 103, 102, 101)]
    assert [r.kv_arrival_seq for r in s.running_batch.reqs] == [1, 2, 3]


def test_victim_waits_for_the_head_then_resumes(formb):
    """The reused hold (d_seats.admission_gate, DISPLACED_FOR): the victim stays parked while the head
    waits; once the head is admitted and no older live request stands, it resumes."""
    s, head, _s1, _s2 = _morning()
    victim_rid = DPR.displace_for_age(s, s.running_batch)
    victim = s.waiting_queue[-1]
    gate = DS.admission_gate(s.waiting_queue, running=s.running_batch.reqs)
    assert gate.skip(victim) == "pdflip_d_park_older_live"              # held for the head
    assert getattr(victim, DS.DISPLACED_FOR_ATTR) == head.rid
    # the head admitted, the older sessions finished: the victim is the oldest live -> resumes
    s.waiting_queue = [q for q in s.waiting_queue if q is not head]
    s.running_batch.reqs = []
    gate2 = DS.admission_gate(s.waiting_queue, running=[])
    assert gate2.skip(victim) is None
    assert getattr(victim, DS.DISPLACED_FOR_ATTR, None) is None         # the hold ended for good


def test_b2_hold_persists_while_the_head_chunk_prefills(formb):
    """B2: the head leaves waiting after its FIRST chunk (becomes chunked_req, ~36 chunks). The victim's
    DISPLACED_FOR hold must last until the head is DONE prefilling (still_prefilling carries its rid)."""
    s, head, _s1, _s2 = _morning()
    DPR.displace_for_age(s, s.running_batch)
    victim = next(q for q in s.waiting_queue if q.kv_arrival_seq == 104)
    s.waiting_queue = [q for q in s.waiting_queue if q is not head]     # head admitted as chunked_req
    s.chunked_req = head
    gate = DS.admission_gate(s.waiting_queue, running=s.running_batch.reqs, still_prefilling=[head.rid])
    assert gate.skip(victim) == "pdflip_d_park_older_live"              # still held for the head
    assert getattr(victim, DS.DISPLACED_FOR_ATTR) == head.rid           # the hold did NOT end at chunk 1


def test_b2_without_still_prefilling_the_hold_ends_early(formb):
    """The bug B2 fixes: without still_prefilling, the head leaving waiting clears DISPLACED_FOR after the
    first chunk -- the victim would re-admit and pendulate over the remaining chunks."""
    s, head, _s1, _s2 = _morning()
    DPR.displace_for_age(s, s.running_batch)
    victim = next(q for q in s.waiting_queue if q.kv_arrival_seq == 104)
    s.waiting_queue = [q for q in s.waiting_queue if q is not head]
    s.chunked_req = head
    gate = DS.admission_gate(s.waiting_queue, running=s.running_batch.reqs, still_prefilling=[])
    assert getattr(victim, DS.DISPLACED_FOR_ATTR, None) is None         # hold ended prematurely (the old bug)


def test_b3_displacement_forgets_the_heads_stale_preload_state(formb):
    """B3: after the victims are displaced the head's stale preload verdict (no_fit / space-wait) is cleared,
    so it is re-judged fresh against the freed room instead of loading the old way and stalling decode."""
    from flliper.srt import formhp_preload as FP
    s, head, _s1, _s2 = _morning()
    b = FP.books(s)
    b["state"][head.rid] = "no_fit"
    b["wait"] = {"rid": head.rid, "t0": 0.0, "need": 999999}
    DPR.displace_for_age(s, s.running_batch)
    assert head.rid not in b["state"]
    assert b.get("wait") is None


# ---------------------------------------------------------------------------
# B5 (review 1111): a small newcomer takes a FREE seat, not blocked behind
# parked victims that wait for the head ("kleine werden vorgezogen")
# ---------------------------------------------------------------------------
def _b5_world():
    head = _r(_uuid(100), HEAD_ROWS, 100)
    v1, v2 = _r(_uuid(101), RUN_ROWS, 101), _r(_uuid(102), RUN_ROWS, 102)
    for v in (v1, v2):
        DS.mark_parked(v, DS.SITE_PRESSURE, now=0.0)
        setattr(v, DS.DISPLACED_FOR_ATTR, head.rid)                 # held for the head (still prefilling)
    running = [_r(_uuid(1), RUN_ROWS, 1), _r(_uuid(2), RUN_ROWS, 2)]
    small = _r(_uuid(105), 8000, 105)                               # a small newcomer, younger than the victims
    waiting = [head, v1, v2, small]
    return head, v1, v2, running, small, waiting


def test_b5_small_newcomer_passes_behind_blocked_victims(formb):
    head, v1, v2, running, small, waiting = _b5_world()
    gate = DS.admission_gate(waiting, running=running, seat_cap=8, still_prefilling=[head.rid],
                             formb_small_rows=9000,                                  # uncached(small)=8000 -> small
                             formb_kv_room=400000,                                   # room after head's rest + reserve
                             formb_head_waits=False)                                 # the head chunk-prefills already
    assert gate.formb_free_seats == 8 - 2 - 2                       # 4 free seats beyond running + parked
    assert gate.skip(v1) == "pdflip_d_park_older_live"              # the victim itself stays held for the head
    # the head (oldest) passes the SA age check; the small newcomer takes a FREE seat, not a parked one
    assert gate.skip(head, admitted=[]) is None
    assert gate.skip(small, admitted=[head.rid]) is None


def test_b5_no_free_seat_still_blocks(formb):
    head, v1, v2, running, small, waiting = _b5_world()
    gate = DS.admission_gate(waiting, running=running, seat_cap=4, still_prefilling=[head.rid])
    assert gate.formb_free_seats == 0                               # 4 - 2 running - 2 parked = 0
    assert gate.skip(small, admitted=[head.rid]) == "pdflip_d_park_first"


def test_b5_mutant_gate_off_blocks_small_newcomer(formb, monkeypatch):
    """Mutant B5: without the Form B relaxation (gate off) the small newcomer is blocked behind the victims."""
    monkeypatch.setenv(DPR.FORMB_ARRIVAL_ENV, "0")
    head, v1, v2, running, small, waiting = _b5_world()
    gate = DS.admission_gate(waiting, running=running, seat_cap=8, still_prefilling=[head.rid])
    assert gate.formb_free_seats is None
    assert gate.skip(small, admitted=[head.rid]) == "pdflip_d_park_first"


def test_b5_abgleich_call_site_feeds_the_cap_on_formb(formb, monkeypatch):
    """B5-Abgleich: the CALL SITE hands the replicated seat cap to the gate even when the dual-D
    OLDER-LIVE-FREE switch is off (its default) -- with seat_cap=None the gate keeps
    formb_free_seats None and the relaxation never fires on a real boot. B5 round 2 adds what the same
    call site reads for the three gate inputs (the chunk width, the KV room, the waiting head)."""
    monkeypatch.setattr(DPR, "_phase_seat_n", lambda sched: None)
    monkeypatch.setattr(DPR, "decode_first_facts", lambda sched, b: None)
    monkeypatch.setattr("flliper.srt.pdflip.d_lane.floor_of", lambda sched: 0)
    monkeypatch.delenv(DS.OLDER_LIVE_FREE_ENV, raising=False)
    assert DS.older_live_free_armed() is False                      # the dual-D switch: off by default
    head = _r(_uuid(100), HEAD_ROWS, 100)
    v1 = _r(_uuid(101), RUN_ROWS, 101)
    DS.mark_parked(v1, DS.SITE_PRESSURE, now=0.0)
    setattr(v1, DS.DISPLACED_FOR_ATTR, head.rid)                    # held for the head (still waiting)
    running = [_r(_uuid(1), RUN_ROWS, 1)]
    small = _r(_uuid(105), 8000, 105)                               # a small newcomer
    s = _sched(running, [head, v1, small], 800000)                  # the pool AFTER the head's first chunks
    s.server_args.chunked_prefill_size = 20000                      # small_rows = 0.5 * 20000 = 10000
    s.chunked_req = head                                            # the head is being prefilled -> it waits for nobody
    gate = DPR.admission(s, s.running_batch)
    assert gate is not None
    assert gate.formb_free_seats == 8 - len(running) - 1            # cap - running - parked = 6
    assert gate.formb_small_rows == 10000                           # rows_frac() * chunked_prefill_size
    assert gate.formb_kv_room == 800000 - HEAD_ROWS - RUN_ROWS      # pool - head's rest - victim's return
    assert gate.formb_head_waits is False
    assert gate.skip(small, admitted=[]) is None                    # the small one takes a FREE seat
    assert gate.skip(v1) == "pdflip_d_park_older_live"              # the victim itself stays held


def test_no_displacement_when_it_is_not_enough(formb):
    """The (30.09.): not even all younger seats give the head room -> nobody
    leaves, the backfill stays. Mutant direction: displacement without the fit check."""
    running = [_r(_uuid(i), RUN_ROWS, i) for i in (1, 2, 3, 101, 102, 103, 104)]  # 4 younger backfills exist
    head = _r(_uuid(100), 1200000, 100)                                 # more than the whole pool
    s = _sched(running, [head], FREE0)
    s._pdflip_sa_no_token = head.rid
    assert DPR.displace_for_age(s, s.running_batch) is None             # not even all younger seats: nobody leaves
    assert s.running_batch.released == []


def test_a_younger_waiter_never_displaces(formb):
    running = [_r(_uuid(i), RUN_ROWS, i) for i in range(1, 8)]
    head = _r(_uuid(100), HEAD_ROWS, 200)                               # YOUNGER than every running request
    s = _sched(running, [head], FREE0)
    s._pdflip_sa_no_token = head.rid
    assert DPR.displace_for_age(s, s.running_batch) is None
    assert s.running_batch.released == []


def test_switch_off_is_the_old_silence(formb, monkeypatch):
    """Mutant M1 (the gate off): UUID rids without the arrival fallback -> no candidate, no line, no park --
    exactly the int9 boot's silence. The morning case above goes red with this edit in place."""
    monkeypatch.setenv(DPR.FORMB_ARRIVAL_ENV, "0")
    s, head, _s1, _s2 = _morning()
    assert DPR.displace_for_age(s, s.running_batch) is None
    assert s.running_batch.released == []


# ---------------------------------------------------------------------------
# B4 (review 1111, round 2): all-or-nothing against the bound left, MAX coupled to the seats, the hold ends
# when the head is not admitted in its pass, the per-victim shortfall, the silent sentinel
# ---------------------------------------------------------------------------
def test_b4_1_all_or_nothing_against_the_bound_left(formb, caplog):
    import logging
    s, head, _s1, _s2 = _morning()
    DPR._displace_counts(s)[head.rid] = 6                           # 6 of max 8 already used: 2 left, the head needs k=4
    with caplog.at_level(logging.WARNING):
        got = DPR.displace_for_age(s, s.running_batch)
    assert got is None
    assert s.running_batch.released == []                           # NOBODY parked (not 2 of the 4)
    assert len(s.running_batch.reqs) == 7
    msg = [r.getMessage() for r in caplog.records if "ALL-OR-NOTHING" in r.getMessage()]
    assert msg and _uuid(104)[:16] in msg[0] and "k=4" in msg[0]    # named: the victims it would have taken


def test_b4_1_max_follows_the_seat_count_on_form_b(formb):
    assert DPR.displace_max(12, True) == 12 and DPR.displace_max(4, True) == 8 and DPR.displace_max(12, False) == 8
    s, head, _s1, _s2 = _morning()
    s.server_args.max_running_requests = 12
    DPR._displace_counts(s)[head.rid] = 8                           # at the fixed 8 the old bound stopped here
    got = DPR.displace_for_age(s, s.running_batch)
    assert got == _uuid(104) and len(s.running_batch.released) == 4  # the seat-coupled max (12) still has 4 left


def test_b4_1_flip_forms_keep_the_constant(monkeypatch):
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "D")
    monkeypatch.setattr("flliper.srt.formhp_detach.host_is_detached", lambda: False)
    assert DPR.displace_max(12, DPR._formb_arrival_on()) == 8


def test_b4_2_hold_ends_when_the_head_is_not_admitted_in_its_pass(formb):
    s, head, _s1, _s2 = _morning()
    DPR.displace_for_age(s, s.running_batch)
    victims = [q for q in s.waiting_queue if q.kv_arrival_seq in (101, 102, 103, 104)]
    assert all(getattr(v, DS.DISPLACED_FOR_ATTR) == head.rid for v in victims)
    DPR.end_pass_release(s, SimpleNamespace(can_run_list=[]))       # the pass admitted nothing
    assert all(getattr(v, DS.DISPLACED_FOR_ATTR, None) is None for v in victims)   # the hold ended NOW
    assert getattr(s, "_pdflip_sa_formb_pass", None) is None


def test_b4_2_hold_stays_when_the_head_is_admitted_chunked_or_loading(formb):
    for how in ("admitted", "chunked", "loading"):
        s, head, _s1, _s2 = _morning()
        DPR.displace_for_age(s, s.running_batch)
        victims = [q for q in s.waiting_queue if q.kv_arrival_seq in (101, 102, 103, 104)]
        adder = SimpleNamespace(can_run_list=[head] if how == "admitted" else [])
        if how == "chunked":
            s.chunked_req = head
        if how == "loading":
            s.__dict__["_fp_lb_deferred"] = {head.rid}              # deferred only because its prefix loads beside the decode
        DPR.end_pass_release(s, adder)
        assert all(getattr(v, DS.DISPLACED_FOR_ATTR, None) == head.rid for v in victims), how


def test_b4_2_wiring_in_the_scheduler():
    from flliper.srt.managers import scheduler as SC
    src = inspect.getsource(SC.Scheduler._get_new_batch_prefill_raw)
    assert "self._pdflip_sa_end_pass_release(adder)" in src
    assert src.index("_tp_admission_agree.riegel(") < src.index("self._pdflip_sa_end_pass_release(adder)")   # after the agreement
    assert '_fp_lb_deferred' in src


def test_b4_3_each_victim_window_covers_only_the_rest_of_the_shortfall(formb, monkeypatch):
    from flliper.srt.pdflip import handoff_pending as HP
    calls = []
    monkeypatch.setattr(HP, "keep_role", lambda rid, role, page_range=None, page_size=1: calls.append(page_range) or 0, raising=False)
    s, head, _s1, _s2 = _morning()
    DPR.displace_for_age(s, s.running_batch)
    short = HEAD_ROWS - FREE0                                       # 581712
    assert len(calls) == 4
    spans = [b - a for a, b in calls]
    assert spans[:3] == [RUN_ROWS] * 3                              # the first three give their whole span
    assert spans[3] == short - 3 * RUN_ROWS                         # the fourth only the REST (133), not the whole shortfall again
    assert sum(spans) == short


def test_b4_4_sentinel_is_silent_and_the_form_b_text_is_true(formb, caplog):
    import logging
    s, head, _s1, _s2 = _morning()
    with caplog.at_level(logging.INFO):
        assert DPR.kv_displace_would_fit(s, "gone-rid", s.running_batch.reqs) is False   # older not waiting: the sentinel
        assert not [r for r in caplog.records if "DISPLACE-VERDICT" in r.getMessage()]   # no verdict line for a non-verdict
        assert DPR.kv_displace_would_fit(s, head.rid, s.running_batch.reqs) is True
    line = [r.getMessage() for r in caplog.records if "DISPLACE-VERDICT" in r.getMessage()]
    assert line and "one per pass" not in line[0] and "at once" in line[0]


# ---------------------------------------------------------------------------
# B1 (review 1111): Form B runs DFLASH -- the fit spans ALL younger running,
# the youngest is parked even when it is not the spec back
# ---------------------------------------------------------------------------
class _Spec:
    def is_none(self):
        return False


def test_spec_batch_fit_spans_all_younger_not_just_the_back(formb):
    """displaceable() is the spec back only (one 149184-row victim, never enough for the 586k head);
    the Form B fit reads ALL younger running, so the morning case is admissible by displacement."""
    s, head, _s1, _s2 = _morning()
    s.running_batch.spec_algorithm = _Spec()
    assert DPR._spec_batch(s.running_batch) is True
    assert [r.kv_arrival_seq for r in DPR.displaceable(s.running_batch)] == [104]   # back only
    assert DPR.victims_needed(HEAD_ROWS, FREE0, [RUN_ROWS]) is None                 # one victim never enough
    assert DPR.kv_displace_would_fit(s, head.rid, s.running_batch.reqs) is True     # all 4 younger: enough


def test_spec_batch_youngest_not_back_is_parked_on_form_b(formb):
    """The youngest (104) sits in the MIDDLE of the batch (back is 103): Form B parks it anyway; the
    flip forms' back-only guard would wait. One victim is enough here (the head needs RUN_ROWS)."""
    s, head, _s1, _s2 = _morning()
    reqs = s.running_batch.reqs
    youngest = next(r for r in reqs if r.kv_arrival_seq == 104)
    rest = [r for r in reqs if r.kv_arrival_seq != 104]
    s.running_batch.reqs = rest[:3] + [youngest] + rest[3:]      # [1,2,3,104,101,102,103]: back = 103
    s.running_batch.spec_algorithm = _Spec()
    head.origin_input_ids = [0] * RUN_ROWS                       # one victim suffices
    s._pdflip_sa_no_token = head.rid
    got = DPR.displace_for_age(s, s.running_batch)
    assert got == _uuid(104)                                     # the youngest, NOT the back (103)
    assert s.running_batch.released == [(_uuid(104), True)]


def test_spec_batch_flip_forms_keep_the_back_only_pool(monkeypatch):
    """Not the Form B host: the spec pool stays the BACK only -- the victim is the back (7), not the
    youngest by age (8, in the middle). Byte-identical to the flip forms' NF-C-SITZ rule."""
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "D")
    monkeypatch.delenv(DPR.FORMB_ARRIVAL_ENV, raising=False)
    monkeypatch.setattr("flliper.srt.formhp_detach.host_is_detached", lambda: False)
    monkeypatch.setattr(DS, "d_flip_park_active", lambda *a, **k: True)
    monkeypatch.setattr(DPR, "seat_cap", lambda sched: None)
    running = [_r("pdflip-12-%d" % i, RUN_ROWS, i) for i in (5, 6, 7, 8)]
    head = _r("pdflip-12-2", RUN_ROWS, 1)
    s = _sched(running, [head], FREE0)
    s.running_batch.reqs = [running[3], running[0], running[1], running[2]]  # [8,5,6,7]: back = 7, youngest-by-age = 8
    s.running_batch.spec_algorithm = _Spec()
    s._pdflip_sa_no_token = head.rid
    assert [r.rid for r in DPR.displaceable(s.running_batch)] == ["pdflip-12-7"]   # back only
    got = DPR.displace_for_age(s, s.running_batch)
    assert got == "pdflip-12-7"                                  # the BACK, not the youngest-by-age 8
    assert s.running_batch.released == [("pdflip-12-7", True)]


def test_n1_lanes_branch_orders_by_arrival_age_on_form_b(formb, monkeypatch):
    """N1: the lanes_on branch (PRIO-AS-AGE off) orders the waiters by the arrival age, not the front
    rid counter (UNKNOWN for UUIDs). Queue order is late-first; the OLDEST by arrival must be tried first."""
    monkeypatch.setenv("FLLIPER_PDFLIP_PRIO_AS_AGE", "0")
    monkeypatch.setenv("FLLIPER_PDFLIP_LANES", "1")
    w_early = _r(_uuid(100), 8000, 100)
    w_late = _r(_uuid(200), 8000, 200)
    young = _r(_uuid(300), RUN_ROWS, 300)
    cand = DPR._displace_candidate(None, SA, [w_late, w_early], [young], True)
    assert cand == (w_early.rid, young.rid)                      # oldest by arrival, not queue order


# ---------------------------------------------------------------------------
# the flip forms stay byte for byte; the age source is replicated and clock-free
# ---------------------------------------------------------------------------
def test_flip_forms_keep_the_front_counter(monkeypatch):
    """Not the Form B host: the gate is off even with the switch AN -- the front rid counter alone decides."""
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "D")
    monkeypatch.delenv(DPR.FORMB_ARRIVAL_ENV, raising=False)
    monkeypatch.setattr("flliper.srt.formhp_detach.host_is_detached", lambda: False)
    monkeypatch.setattr(DS, "d_flip_park_active", lambda *a, **k: True)
    monkeypatch.setattr(DPR, "seat_cap", lambda sched: None)
    assert DPR._arrival_age_of([], []) is None
    running = [_r("pdflip-12-%d" % i, RUN_ROWS, 1000 + i) for i in range(5, 12)]  # seq DISAGREES with the front
    head = _r("pdflip-12-2", HEAD_ROWS, 1)
    s = _sched(running, [head], FREE0)
    s._pdflip_sa_no_token = head.rid
    # the front counter decides (2 < 11), not the intake seq: the youngest by FRONT age leaves first
    assert DPR.displace_for_age(s, s.running_batch) == "pdflip-12-11"


def test_front_counter_wins_over_arrival_seq_on_form_b(formb):
    """A rid that carries the front counter keeps it even on Form B (the fallback is for UUID rids only)."""
    af = SA.arrival_age_of([_r("pdflip-12-2", 10, 999), _r(_uuid(5), 10, 5)])
    assert af("pdflip-12-2") == 2                                       # front counter, not 999
    assert af(_uuid(5)) == 5                                            # UUID: the intake arrival
    assert af("unknown-rid") == SA.UNKNOWN_AGE                          # neither: youngest, as before


def test_the_decision_is_replicated_and_clock_free(formb):
    """Rang-Einigkeit: the same replicated inputs (rids, arrival seqs, rows) decide the same victim on two
    ranks; the comparison reads no clock (the age source works with the clock raising)."""
    s1, head1, _a, _b = _morning()
    s2, head2, _c, _d = _morning()
    run_rids = [r.rid for r in s1.running_batch.reqs]                   # the composition BEFORE the displacement
    v1 = DPR.displace_for_age(s1, s1.running_batch)
    v2 = DPR.displace_for_age(s2, s2.running_batch)
    assert v1 == v2 == _uuid(104)
    import time as _time
    with mock.patch.object(_time, "monotonic", side_effect=RuntimeError("no clock in the comparison")):
        af = SA.arrival_age_of(s1.waiting_queue + s1.running_batch.reqs)
        assert SA.displace_victim([head1.rid], run_rids, True, age_of=af) == (head1.rid, _uuid(104))
        assert SA.is_older(head1.rid, _uuid(104), age_of=af) is True


# ---------------------------------------------------------------------------
# cost pins: no displacement Python on the C++ round path (python_ms stays 0)
# ---------------------------------------------------------------------------
def test_round_path_has_no_displacement_python():
    """The round motor's per-round functions never reference the displacement / the age comparison."""
    for fn in (RRS.loop_step, RRS.try_start, RRS.SchedRun._consume, RRS.SchedRun.batch_for):
        src = inspect.getsource(fn)
        for token in ("displace_for_age", "d_park_runtime", "seat_age", "arrival_age_of", "kv_displace_would_fit"):
            assert token not in src, "%s carries %s on the round path" % (fn.__name__, token)


def test_admission_is_the_only_displacement_site():
    """displace_for_age is called by d_park_runtime.admission (the admission pass), and the scheduler reaches
    that only through _get_new_batch_prefill_raw -- never from the RUN's per-round hooks."""
    src = inspect.getsource(DPR.admission)
    assert "displace_for_age(sched, running_batch)" in src
    from flliper.srt.managers import scheduler as SC
    ssrc = inspect.getsource(SC.Scheduler)
    assert ssrc.count("self._pdflip_d_park_admission(") == 1            # one call site
    i = ssrc.index("self._pdflip_d_park_admission(")
    head = ssrc.rfind("def ", 0, i)
    assert "def _get_new_batch_prefill_raw" in ssrc[head:head + 80]     # it sits in the admission pass
    # the event loop skips ALL round planning (admission included) while a RUN owns the batch
    esrc = inspect.getsource(SC.Scheduler.event_loop_overlap)
    j = esrc.index("_cxxrun_sched.loop_step(")
    assert "continue" in esrc[j:j + 700]                                # the RUN guard skips the rest of the iteration
    assert j < esrc.index("get_next_batch_to_run")


def test_loop_step_does_not_displace(formb, monkeypatch):
    """Behavior pin: while a RUN owns the batch, loop_step (the per-round hook) never displaces -- the
    decision belongs to the admission pass after the RUN-end event. The batch composition is untouched."""
    s, head, _s1, _s2 = _morning()
    called = []
    monkeypatch.setattr(DPR, "displace_for_age", lambda *a, **k: called.append(a) or None)
    st = SimpleNamespace(batch=s.running_batch, driver=SimpleNamespace(step=lambda: None, comps=[]),
                         iters=0, rounds=0, side_due=False, park=False, ev_mode=False, leave_on=False,
                         rel=None, seat_ev=None, idle_iters=0, plan=None, n_comps_seen=0, gl5_holds=0,
                         seat_events={}, seat_asks=0, full_t0=None, worker=None)
    st.active = lambda: st.batch is not None
    s.__dict__["_cxxrun"] = st
    monkeypatch.setattr(RRS, "_handback_wanted", lambda: None)
    monkeypatch.setattr(RRS, "_seat_free", lambda *a, **k: False)
    monkeypatch.setattr(RRS, "_full_branch", lambda *a, **k: None)
    monkeypatch.setattr(RRS, "_kvfree_tick", lambda *a, **k: None)
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_handback_nopause", None)
    before = list(s.running_batch.reqs)
    assert RRS.loop_step(s, 0) is True                                  # the RUN goes on, no admission
    assert called == []                                                 # no displacement on the round path
    assert s.running_batch.reqs == before
    assert s.running_batch.released == []


if __name__ == "__main__":
    import unittest

    unittest.main()