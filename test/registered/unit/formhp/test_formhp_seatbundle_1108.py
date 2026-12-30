# SPDX-License-Identifier: Apache-2.0
"""formhp-seatbundle-1108: 230v7m probe, 10 short requests.

Fix 1 (FLLIPER_FORMHP_CXXRUN_SEAT_EVENTS): the RUN held 7.5 s with 4 -> 1 rows of 6 and 5-10 queued (FORMHP-PFPAUSE pass=241 dec_ms=7489,
full_held_rounds 0 -> 354, full_skipped 2): ``_seat_free`` counted ``sched.running_batch`` -- the RUN-start batch, 6/6 -- while the composition after
the leaves is ``st.batch``. Now the seat is counted on the composition, only at events (RUN start, a leave switch taken, an arrival), and a free
seat makes ONE ask (the existing new_request end). Between events nothing runs per round for the seat (no seat read, no DQH held pass, no memo).

Fix 2a (FLLIPER_FORMHP_CHUNK_CHARGE_COMPUTED): pass 242-246 ran one 32-row request each at a 64-row width with 5-9 waiting -- the adder charged
each a whole page (64). A whole-fit request now charges the chunk budget its computed rows; the KV budgets stay page-ceiled.

Fix 2b (FLLIPER_FORMHP_ROOM_SUM_ADDER_UNITS): pass 243 summed 4 x 32 = 128 rows for the room (saves 1 < 2: no lend) while the page-ceiled adder
needed four 64-row passes; the room's rest sum counts each request in the adder's own chunk charge.

Danger directions (mutants named in the commit): the seat read on the RUN-start batch again (a free seat held); a per-round seat read / DQH pass
(work per round); the release list's slots not given back (a free seat read as taken); the page-ceiled chunk charge (one request per pass); the
uncached rows in the room's sum (no lend for a page-ceiled adder).
"""

from __future__ import annotations

import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=30, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

from flliper.srt import formhp_room_gate as rg  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.srt.speculative import formhp_decodeown as dow  # noqa: E402
from flliper.srt.speculative import formhp_round_run_sched as rs  # noqa: E402

MIB = 1 << 20


# ---------------------------------------------------------------------------------------------------------------------------------
# Fix 1 -- the seat on the composition, at events
# ---------------------------------------------------------------------------------------------------------------------------------
class _Clock:
    def __init__(self, dt):
        self.t, self.dt = 1000.0, dt

    def monotonic(self):
        self.t += self.dt
        return self.t

    def monotonic_ns(self):
        return int(self.monotonic() * 1e9)

    def perf_counter(self):
        return self.monotonic()

    def perf_counter_ns(self):
        return int(self.monotonic() * 1e9)


class _Req:
    def __init__(self, rid):
        self.rid = rid
        self.origin_input_ids = []

    def finished(self):
        return False


class _Drv:
    """A RUN: one consumed round every third scheduler iteration; ends at the round after a new_request ask (or at the grant)."""

    def __init__(self, st, grant=400):
        self.st, self.grant, self.done, self.asked, self.tick = st, grant, 0, 0, 0
        self.consumed = types.SimpleNamespace(value=0)
        self.comps = []

    def request(self, ev):
        if ev == "new_request":
            self.asked += 1

    def retire(self, i):
        pass

    def paused_round(self):
        return None

    def step(self):
        self.tick += 1
        if self.tick % 3:
            return None
        self.done += 1
        self.consumed.value = self.done
        self.st.rounds += 1
        if self.asked:
            return types.SimpleNamespace(status="declined", why="boundary", events=["new_request"], error=None, next_round=self.done + 1)
        if self.done >= self.grant:
            return types.SimpleNamespace(status="declined", why="grant", events=[], error=None, next_round=self.done + 1)
        return None


def _world(n_run=6, seats=6, waiting=3, avail_slots=None):
    st = rs.SchedRun(types.SimpleNamespace(cxxrun_end=lambda batch, end: None))
    b6 = types.SimpleNamespace(reqs=[_Req(f"r{i}") for i in range(n_run)])
    sched = types.SimpleNamespace(waiting_queue=[types.SimpleNamespace(rid=f"w{i}", origin_input_ids=[]) for i in range(waiting)],
                                  running_batch=b6, last_batch=None)

    def alloc(n, slot_held=0):
        res = seats - int(n)
        if avail_slots is not None:
            res = min(res, int(avail_slots) + int(slot_held))
        return res

    sched.get_num_allocatable_reqs = alloc
    sched._formhp_solo = True
    sched.full_calls, sched.held_calls = [], []
    sched._formhp_run_full_pass = lambda rb: (sched.full_calls.append(rb), True)[1]
    sched._formhp_run_held_pass = lambda rb: (sched.held_calls.append(rb), True)[1]
    sched.__dict__["_cxxrun"] = st
    drv = _Drv(st)
    st.driver, st.batch = drv, b6
    st.full_round, st.full_last = -1, None
    st.leave_on = True
    st.comps, st.n_comps_seen = [(0, b6)], 0
    st.seat_ev = "start"            # what try_start sets after a forward (the pass between admitted someone)
    return st, sched, drv, b6


def _switch(st, drv, b, keep):
    """A leave switch the engine reported: the successor composition keeps ``keep`` rows (what the worker's cxxrun_switch composes)."""
    nb = types.SimpleNamespace(reqs=[b.reqs[i] for i in keep])
    left = [r for i, r in enumerate(b.reqs) if i not in keep]
    st.plan = types.SimpleNamespace(batch=nb, left=left, joined=[], at_round=None, adopt=True)
    drv.comps.append((drv.done + 1, None))
    return nb


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("FLLIPER_FORMHP_CXXRUN_SEAT_EVENTS", "FLLIPER_FORMHP_CXXRUN_FULL_HOLD", "FLLIPER_FORMHP_CXXRUN_FULL_REEVAL_S",
              "FLLIPER_FORMHP_CXXRUN_FULL_REEVAL_HARD_S", "FLLIPER_FORMHP_CXXRUN_NEWREQ_REEVAL_S", "FLLIPER_FORMHP_CHUNK_CHARGE_COMPUTED",
              "FLLIPER_FORMHP_ROOM_SUM_ADDER_UNITS"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_FULL_REEVAL_S", "0")   # no §72 safety end in these RUNs: only the seat decides
    monkeypatch.setattr(rs, "time", _Clock(0.002))
    yield
    rs.reset_for_tests()


def _count_reads(monkeypatch):
    reads = []
    real = rs._seat_free_at

    def counted(sched, st, rb, slot_held=0):
        reads.append((len(getattr(rb, "reqs", ())), int(slot_held)))
        return real(sched, st, rb, slot_held=slot_held)

    monkeypatch.setattr(rs, "_seat_free_at", counted)
    return reads


def test_repro_230v7m_six_of_six_then_a_leave_makes_exactly_one_seat_ask(monkeypatch):
    reads = _count_reads(monkeypatch)
    st, sched, drv, b6 = _world()
    for _ in range(60):                       # 20 rounds 6/6 with 3 waiting: no pass can seat anybody -- the RUN goes on
        assert rs.loop_step(sched)
    assert drv.asked == 0 and drv.done == 20
    assert reads == [(6, 0)]                  # ONE read: the start event; none per round
    full_before = len(sched.full_calls)       # §69 held work runs only because the composition is really full
    assert full_before == 20
    _switch(st, drv, b6, keep=[0, 1, 2, 3])   # two rows leave inside the RUN (230v7m: 1317f, 2da1)
    n = 0
    while rs.loop_step(sched):
        n += 1
        assert n < 50
    assert drv.asked == 1 and st.seat_asks == 1 and st.nr_src == {"seat": 1}
    assert st.seat_events == {"start": 1, "leave": 1}
    assert reads == [(6, 0), (4, 0)]          # the leave read the COMPOSITION (4 rows), not sched.running_batch (6)
    # at most the held round of round 20 (consumed 6/6 before the switch was seen), none after the seat went free
    assert len(sched.full_calls) <= full_before + 1
    assert sched.held_calls == []             # never a DQH held pass per round in the event mode
    assert sched.running_batch is not b6      # the RUN end adopted the composition (as before)


def test_mutant_seat_on_the_run_start_batch_holds_the_free_seat(monkeypatch):
    """Danger direction 1: the read on ``sched.running_batch`` again = the 230v7m hold (red against the fix)."""
    monkeypatch.setattr(rs, "_comp_batch", lambda sched, st: sched.running_batch)
    st, sched, drv, b6 = _world()
    for _ in range(30):
        rs.loop_step(sched)
    _switch(st, drv, b6, keep=[0, 1, 2, 3])
    for _ in range(120):
        if not rs.loop_step(sched):
            break
    assert drv.asked == 0                     # the mutant holds -- the fixed code asks once (test above)


def test_mutant_per_round_seat_read_is_work_per_round(monkeypatch):
    """Danger direction 2: a seat read per iteration (the guard ``ev is not None or ev_seat is None`` removed) -- counted reads explode."""
    reads = _count_reads(monkeypatch)
    st, sched, drv, b6 = _world()
    for _ in range(60):
        rs.loop_step(sched)
    assert len(reads) == 1
    st.ev_seat = None                         # what the mutant does every iteration
    for _ in range(3):
        st.ev_seat = None
        rs.loop_step(sched)
    assert len(reads) == 4                    # every forced re-read is a read: the fix makes none without an event


def test_a_refused_pass_restarts_without_an_ask_until_the_next_event(monkeypatch):
    """switch_clean (no forward since the last RUN end: the pass admitted nobody) -> no start event; the free seat waits for a leave / an arrival,
    and nothing runs per round meanwhile (no DQH held pass, no memo compare, no full pass)."""
    reads = _count_reads(monkeypatch)
    st, sched, drv, b6 = _world(n_run=3)      # 3 of 6: free seats, but the last pass refused the head
    st.seat_ev = None
    for _ in range(90):
        assert rs.loop_step(sched)
    assert drv.asked == 0 and reads == [(3, 0)]
    assert sched.held_calls == [] and sched.full_calls == [] and st.memo_skips == 0
    assert st.held_work_n == 0                # instrument: no per-round admission work ran
    sched.waiting_queue.append(types.SimpleNamespace(rid="new", origin_input_ids=[]))
    n = 0
    while rs.loop_step(sched, recv_n=1 if n == 0 else 0):   # an arrival is an event
        n += 1
        assert n < 20
    assert drv.asked == 1 and st.seat_events == {"arrival": 1}


def test_gl5_hold_keeps_the_event_until_the_insert_ran(monkeypatch):
    st, sched, drv, b6 = _world(n_run=3)
    st.rel = MagicMock()
    st.rel.matches.return_value = True
    st.rel.__len__.return_value = 0
    for _ in range(9):
        rs.loop_step(sched)
    assert drv.asked == 0 and st.seat_ev == "start"     # held, not dropped
    st.rel.matches.return_value = False
    n = 0
    while rs.loop_step(sched):
        n += 1
        assert n < 20
    assert drv.asked == 1


def test_the_leaving_rows_slots_are_freed_only_after_their_last_round_and_are_counted_as_free():
    """Asked: are the request slots of the rows that left free inside the RUN? Not at the switch: their release (release_kv_cache ->
    req_to_token_pool.free) waits in the release list until the card completed the row's last round (S - 1), at the latest the RUN end's flush --
    which runs BEFORE the pass. So the event read gives them back as ``slot_held`` (else an exhausted slot pool reads a free seat as taken)."""
    freed = []
    rel = dow.ReleaseList()
    for rid in ("a", "b"):
        rel.add(types.SimpleNamespace(origin_input_ids=[1, 2, 3], rid=rid), lambda rid=rid: freed.append(rid))
    rel.seal(41)                               # the switch at S = 42: their last round is 41
    assert rel.due(40) == 0 and freed == []    # not yet: the card has not completed round 41
    st, sched, drv, b6 = _world(n_run=6, avail_slots=0)
    st.rel = rel
    nb = types.SimpleNamespace(reqs=b6.reqs[:4])
    assert rs._pending_release_slots(st) == 2
    assert rs._seat_free_at(sched, st, nb, slot_held=rs._pending_release_slots(st)) is True
    assert rs._seat_free_at(sched, st, nb, slot_held=0) is False   # mutant: slots not given back -> the seat reads taken
    assert rel.due(41) == 2 and freed == ["a", "b"]
    assert rs._pending_release_slots(st) == 0


def test_switch_off_is_the_per_round_read_on_the_run_start_batch(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_SEAT_EVENTS", "0")
    st, sched, drv, b6 = _world()
    for _ in range(30):
        rs.loop_step(sched)
    _switch(st, drv, b6, keep=[0, 1, 2, 3])
    for _ in range(120):
        if not rs.loop_step(sched):
            break
    assert drv.asked == 0 and st.seat_asks == 0   # the old mode: held on the RUN-start batch (the 230v7m behaviour, by switch)


def test_state_key_reads_the_given_composition():
    sched = types.SimpleNamespace(running_batch=types.SimpleNamespace(reqs=[_Req("a"), _Req("b")]), chunked_req=None, admission_limiter=None)
    comp = types.SimpleNamespace(reqs=[_Req("a")])
    assert rg.state_key(sched)[0] == frozenset({"a", "b"})
    assert rg.state_key(sched, rb=comp)[0] == frozenset({"a"})
    assert rs._room_key(sched, comp) != rs._room_key(sched)


def test_the_sched_line_names_the_seat_mode_events_asks_and_held_work():
    src = open(rs.__file__).read()
    for k in ("seat_mode=%s", "seat_events=%s", "seat_asks=%d", "held_work_ms_per_round=%.3f"):
        assert k in src


def test_env_default_on():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_CXXRUN_SEAT_EVENTS.get() is True
    assert envs.FLLIPER_FORMHP_CHUNK_CHARGE_COMPUTED.get() is True
    assert envs.FLLIPER_FORMHP_ROOM_SUM_ADDER_UNITS.get() is True


# ---------------------------------------------------------------------------------------------------------------------------------
# Fix 2a -- the chunk charge of a whole-fit request is its computed rows
# ---------------------------------------------------------------------------------------------------------------------------------
def _adder(rem_chunk=64, page=64):
    from flliper.srt.managers.schedule_policy import PrefillAdder
    from flliper.srt.mem_cache.base_prefix_cache import DecLockRefResult, IncLockRefResult
    from flliper.srt.server_args import ServerArgs, set_global_server_args_for_scheduler

    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
    tc = MagicMock()
    tc.full_evictable_size.return_value = 0
    tc.swa_evictable_size.return_value = 0
    tc.evictable_size.return_value = 0
    tc.disable = False
    tc.inc_lock_ref.return_value = IncLockRefResult()
    tc.dec_lock_ref.return_value = DecLockRefResult()
    al = MagicMock()
    for m in ("full_available_size", "swa_available_size", "available_size"):
        getattr(al, m).return_value = 100000
    rb = MagicMock()
    rb.reqs = []
    return PrefillAdder(page_size=page, tree_cache=tc, token_to_kv_pool_allocator=al, running_batch=rb, new_token_ratio=1.0,
                        rem_input_tokens=16384, rem_chunk_tokens=rem_chunk, num_mixed_decode_tokens=0,
                        priority_scheduling_preemption_threshold=0)


def _fresh(rid, n):
    from flliper.srt.managers.schedule_batch import Req
    from flliper.srt.utils.common import Range

    r = MagicMock(spec=Req)
    r.rid = str(rid)
    r.priority = 0
    r.prefix_indices = []
    r.full_untruncated_fill_ids = list(range(n))
    r.origin_input_ids = list(range(n))
    r.output_ids = []
    r.host_hit_length = 0
    r.swa_host_hit_length = 0
    r.sampling_params = SimpleNamespace(max_new_tokens=24, ignore_eos=False)
    r.time_stats = SimpleNamespace(wait_queue_entry_time=0)
    r.retracted_stain = False
    r.born_spilled = False
    r.born_spilled_deep = False
    r.last_node = None
    r.mamba_pool_idx = None
    r.finished.return_value = False
    r.needs_host_load_back.return_value = False
    r.set_extend_range = MagicMock(side_effect=lambda s, e: setattr(r, "extend_range", Range(s, e)))
    return r


def _admit(adder, reqs):
    """The scheduler's loop (scheduler.py: ``if res != AddReqResult.CONTINUE: break``)."""
    from flliper.srt.managers.schedule_policy import AddReqResult

    for r in reqs:
        res = adder.add_one_req(r, truncation_align_size=None)
        if res != AddReqResult.CONTINUE:
            break
    return [x.rid for x in adder.can_run_list]


def test_repro_230v7m_pass242_two_32_row_requests_share_a_64_row_pass():
    a = _adder(rem_chunk=64)
    kv0 = a.rem_total_token_offset
    got = _admit(a, [_fresh(f"q{i}", 32) for i in range(5)])
    assert got == ["q0", "q1"], got           # was ["q0"]: each charged a whole page (64)
    assert a.rem_chunk_tokens == 0
    # the KV budgets stay page-ceiled: each request books 64 (page) + max_new + one page of overhead
    assert a.rem_total_token_offset - kv0 == 2 * (64 + 24 + 64)


def test_switch_off_is_one_request_per_64_row_pass(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_CHARGE_COMPUTED", "0")
    a = _adder(rem_chunk=64)
    assert _admit(a, [_fresh(f"q{i}", 32) for i in range(5)]) == ["q0"]   # the mutant (page-ceiled charge) = one request: red against the fix


def test_a_request_that_does_not_fit_whole_takes_the_chunked_branch_on_the_page_grid():
    a = _adder(rem_chunk=64)
    _admit(a, [_fresh("q0", 32)])
    assert a.rem_chunk_tokens == 32
    from flliper.srt.managers.schedule_policy import AddReqResult

    res = a.add_one_req(_fresh("big", 40), truncation_align_size=None)   # 40 > 32: not whole; the chunk piece floors to the page -> 0
    assert res != AddReqResult.CONTINUE
    assert [x.rid for x in a.can_run_list] == ["q0"] and a.new_chunked_req is None


# ---------------------------------------------------------------------------------------------------------------------------------
# Fix 2b -- the room's rest sum in the adder's unit
# ---------------------------------------------------------------------------------------------------------------------------------
class _Ex:
    def __init__(self):
        self.transient = 0
        self.k = 74
        self.arena = types.SimpleNamespace(slots_boot=175, mapped=lambda k: int(k) * 127 * MIB)
        self.room_owed = False
        self.sets = []
        self.room_wait = None

    def set_transient(self, n):
        self.transient = int(n)
        self.sets.append(int(n))
        return types.SimpleNamespace(ms=120.0)

    def give_back_fit(self, want, budget):
        return max(int(want), int(self.transient) - max(0, int(budget)))


def _room_fit(monkeypatch):
    from flliper.srt import formhp_chunk_fit as cf
    from flliper.srt import formhp_kv_elastic as ke

    monkeypatch.setattr(cf, "PREFILL_ROUNDS", [(t, 394.0 + 0.168 * t) for t in (64, 64, 200, 500, 900, 1500, 2500, 4000, 9000, 16384)])
    monkeypatch.setattr(cf, "room_min_saved_chunks", lambda: 2)
    ex = _Ex()
    monkeypatch.setattr(ke, "installed", lambda: ex)
    f = cf.ChunkFit(16384, 64)
    f._avail = 146 * MIB
    return f, ex


def _pass243_sum():
    s = types.SimpleNamespace(page_size=64)
    return sum(hooks.adder_chunk_rows(s, 32) for _ in range(4))   # four waiting 32-row prompts (230v7m pass 243)


def test_repro_230v7m_pass243_retries_the_lend_for_a_page_ceiled_adder(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_CHARGE_COMPUTED", "0")   # the adder charges a page per request
    assert _pass243_sum() == 256
    f, ex = _room_fit(monkeypatch)
    f.room(64, _pass243_sum(), decode_live=True, long_queued=False)
    assert ex.sets and ex.transient > 0      # four 64-row passes -> one: saves 3 >= 2, the lend is asked again


def test_mutant_uncached_rows_in_the_sum_lends_nothing(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_CHARGE_COMPUTED", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_SUM_ADDER_UNITS", "0")
    assert _pass243_sum() == 128              # the 230v7m sum
    f, ex = _room_fit(monkeypatch)
    f.room(64, _pass243_sum(), decode_live=True, long_queued=False)
    assert ex.sets == []                      # saves 1 < 2: no lend (the observed pass 243-246)


def test_with_2a_the_unit_is_the_computed_rows_and_the_deadband_judges_the_passes_the_adder_needs(monkeypatch):
    assert _pass243_sum() == 128              # 2a on: 4 x 32 fit two 64-row passes -- a lend would save one (deadband 2): none
    f, ex = _room_fit(monkeypatch)
    f.room(64, _pass243_sum(), decode_live=True, long_queued=False)
    assert ex.sets == []
    s = types.SimpleNamespace(page_size=64)
    f2, ex2 = _room_fit(monkeypatch)
    f2.room(64, sum(hooks.adder_chunk_rows(s, 32) for _ in range(5)), decode_live=True, long_queued=False)   # pass 242: five -> three vs one
    assert ex2.sets and ex2.transient > 0


def test_the_hook_sums_the_queue_in_the_adder_unit(monkeypatch):
    """The wiring: chunk_fit_width's rest sum goes through adder_chunk_rows (its result reaches fit.room's ``remaining``)."""
    src = open(hooks.__file__).read()
    i = src.index("def chunk_fit_width")
    body = src[i:src.index("\ndef ", i + 1)]
    assert "_rows_u = adder_chunk_rows(self, _rows)" in body and "_rem_sum += _rows_u" in body


# ---------------------------------------------------------------------------------------------------------------------------------
# Review A-1 / A-2 (review-seatbundle-outofrun-1108.md): a landing / an ack is an EVENT -- the producer thread rings the RUN's armed
# board request (``drv.request`` = the C++ gate's boundary word, lock-free); nothing per round, no poll, no tick
# ---------------------------------------------------------------------------------------------------------------------------------
def _ring(kind, rid=None, rows=0):
    """What a producer thread does (the read thread's ``note_read_end``, the copier's ``DoneEvent.set_done``) -- from a REAL other thread."""
    import threading

    fn = getattr(rs, "note_landing", None)
    if fn is None:          # before the fix: no bell exists, the landing reaches nobody
        return
    t = threading.Thread(target=fn, args=(kind,), kwargs={"rid": rid, "rows": rows})
    t.start()
    t.join()


def _refused_world(grant=64, margin=None):
    st, sched, drv, b6 = _world(n_run=3)      # 3 of 6: free seats, the last pass refused the head (DQH: its prefetch in flight)
    st.seat_ev = None                         # switch_clean: no start event
    drv.grant = grant
    # A-5: a KV-funds refusal = formhp_dqh_funds armed with (funds then, smallest margin in tokens); None = the pass refused on something else
    sched._formhp_dqh_funds = SimpleNamespace(armed=None if margin is None else (1000.0, float(margin)))
    return st, sched, drv


def test_a1_landing_during_a_refused_grant_asks_at_the_next_round_boundary():
    """RED before A-1: the refused head waited for the grant end (64 rounds) although its prefetch landed after round 10."""
    st, sched, drv = _refused_world()
    for _ in range(30):                       # 10 rounds: the refused situation, nothing asks
        assert rs.loop_step(sched)
    assert drv.asked == 0 and drv.done == 10
    _ring("prefetch", rid="w0")               # the refused head's prefetch lands (read thread)
    n = 0
    while rs.loop_step(sched):
        n += 1
        assert n < 64 * 3
    assert drv.asked == 1
    assert drv.done == 11                     # the next round boundary -- not the grant end (64)
    assert st.nr_src == {"landed": 1}         # by_src names it
    assert st.land_asks == {"prefetch": 1}
    assert sched.held_calls == [] and sched.full_calls == []   # no per-round work while armed


def test_a1_an_ack_is_the_same_event_and_one_bell_asks_once():
    st, sched, drv = _refused_world(margin=64)   # the pass refused on KV funds, 64 tokens short
    for _ in range(9):
        rs.loop_step(sched)
    _ring("ack", rows=128)
    _ring("ack", rows=128)                    # a second ack of the same RUN: the arm is one-shot
    _ring("prefetch", rid="w0")
    while rs.loop_step(sched):
        pass
    assert drv.asked == 1 and st.land_asks == {"ack": 1}
    assert drv.done < 10


def test_a1_a_landing_without_an_armed_run_asks_nothing():
    # every seat taken: a landing seats nobody (the §69 held round serves the drain) -> not armed
    st, sched, drv, b6 = _world(n_run=6)
    drv.grant = 40
    for _ in range(9):
        rs.loop_step(sched)
    _ring("prefetch", rid="w0")
    while rs.loop_step(sched):
        pass
    assert drv.asked == 0 and drv.done == 40 and st.land_asks == {}
    # nothing waits: not armed either
    st, sched, drv, b6 = _world(n_run=3, waiting=0)
    drv.grant = 20
    for _ in range(9):
        rs.loop_step(sched)
    _ring("ack", rows=4096)
    while rs.loop_step(sched):
        pass
    assert drv.asked == 0 and drv.done == 20


def test_a1_the_arm_ends_with_its_run_a_late_landing_never_reaches_the_next_run():
    st, sched, drv = _refused_world(grant=12)
    while rs.loop_step(sched):
        pass
    assert drv.done == 12 and drv.asked == 0  # the grant ended it, no landing
    _ring("prefetch", rid="w0")               # lands after the RUN end: the old driver is never asked
    assert drv.asked == 0
    assert st.land_wait_max == 12             # instrument: the armed RUN waited 12 rounds


def test_a1_switch_off_is_the_grant_bound(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_LAND_EVENTS", "0")
    st, sched, drv = _refused_world()
    for _ in range(30):
        rs.loop_step(sched)
    _ring("prefetch", rid="w0")
    while rs.loop_step(sched):
        pass
    assert drv.asked == 0 and drv.done == 64


def test_a2_a_queue_that_came_without_recv_is_a_seat_event():
    """A-2: the RUN started with an empty queue (no demand); a request enters without recv (pdflip wake / settle, retract) -> asked at once."""
    st, sched, drv, b6 = _world(n_run=3, waiting=0)
    st.start_qsig = rs._queue_sig(sched.waiting_queue)   # what try_start records: an empty queue
    for _ in range(9):
        assert rs.loop_step(sched)
    sched.waiting_queue.append(types.SimpleNamespace(rid="woken", origin_input_ids=[]))
    n = 0
    while rs.loop_step(sched):                # recv_n = 0
        n += 1
        assert n < 20
    assert drv.asked == 1 and st.seat_events == {"queue": 1} and st.nr_src == {"seat": 1}


def test_a2_the_refused_queue_itself_is_no_event():
    st, sched, drv = _refused_world()
    st.start_qsig = rs._queue_sig(sched.waiting_queue)   # the queue the refused pass saw
    for _ in range(60):
        assert rs.loop_step(sched)
    assert drv.asked == 0 and st.seat_events == {}


def test_seat_and_land_switches_are_read_once_per_run_not_per_iteration(monkeypatch):
    calls = []
    real = rs.seat_events_on
    monkeypatch.setattr(rs, "seat_events_on", lambda: (calls.append(1), real())[1])
    st, sched, drv = _refused_world()
    for _ in range(60):
        rs.loop_step(sched)
    assert len(calls) <= 1


def test_the_producers_ring_the_bell():
    from flliper.srt.managers import pdflip_told_ack_early as tae
    from flliper.srt.pdflip import d_turn_end_l2 as te

    rs.reset_for_tests()
    tae.note_read_end(types.SimpleNamespace(request_id="x"))
    ev = te.DoneEvent("t")
    ev.kv_rows = 96
    ev.set_done(None)
    assert rs._LAND_N.get("prefetch") == 1 and rs._LAND_N.get("ack") == 1
    assert "x" in rs._PF_PENDING and rs._ACK["done"] == 96
    ev.land_harvested()                       # the ack drain (_s108_ack) took it: once
    ev.land_harvested()
    assert rs._ACK["harvested"] == 96
    rs.note_harvest_prefetch({"x": True})
    assert "x" not in rs._PF_PENDING
    src = open(__import__("flliper.srt.mem_cache.unified_radix_cache", fromlist=["x"]).__file__).read()
    assert '_lh = getattr(finish_event, "land_harvested", None)' in src


def test_the_sched_line_carries_the_land_instrument_as_its_own_arg():
    src = open(rs.__file__).read()
    assert "land=%s" in src and "_land_str(st)" in src
    st, sched, drv = _refused_world()
    for _ in range(9):
        rs.loop_step(sched)
    _ring("prefetch", rid="w0")
    while rs.loop_step(sched):
        pass
    s = rs._land_str(st)
    assert "%" not in s and "asks=prefetch:1" in s and "arms=1" in s and s.startswith("on")


def test_land_events_default_on():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_CXXRUN_LAND_EVENTS.get() is True


# ---------------------------------------------------------------------------------------------------------------------------------
# Review A-5 (Nachpruefung A-1): the bell rings only for a landing that concerns the refused queue -- a foreign ack (B-3's flush anchor copies)
# ends no RUN; a matching one does. The window before the arm loses nothing; each landing rings once; an exception end leaves no live arm.
# ---------------------------------------------------------------------------------------------------------------------------------
def _run_out(sched):
    n = 0
    while rs.loop_step(sched):
        n += 1
        assert n < 64 * 3 + 10


def test_a5_a_foreign_ack_ends_no_run():
    """B-3 ping-pong: the flush's copies ack 130-214 ms after the RUN end -- the pass refused the head on its PREFETCH (no funds refusal)."""
    st, sched, drv = _refused_world(margin=None)
    for _ in range(9):
        rs.loop_step(sched)
    _ring("ack", rows=4096)                   # a turn-end ack with KV rows: not what this queue waits for
    _ring("ack", rows=0)                      # an anchor-only copy (kv_rows=0)
    _ring("prefetch", rid="other")            # a store read of a request not in the refused queue
    _run_out(sched)
    assert drv.asked == 0 and drv.done == 64 and st.land_asks == {}
    assert rs._LAND_F == {"ack": 2, "prefetch": 1}


def test_a5_an_ack_below_the_margin_waits_a_matching_one_asks():
    st, sched, drv = _refused_world(margin=100)
    for _ in range(9):
        rs.loop_step(sched)
    _ring("ack", rows=0)                      # anchor-only copy: never
    _ring("ack", rows=64)                     # 64 <= 100: the funds cannot have lifted the refusal yet
    assert drv.asked == 0
    for _ in range(9):
        rs.loop_step(sched)
    _ring("ack", rows=64)                     # 128 > 100: the matching ack
    _run_out(sched)
    assert drv.asked == 1 and drv.done < 10 and st.land_asks == {"ack": 1} and st.nr_src == {"landed": 1}


def test_a5_the_window_before_the_arm_loses_no_landing_and_rings_once():
    # the head's read ended after the pass's drain, before the RUN armed: asked at the arm
    st, sched, drv = _refused_world()
    rs.note_landing("prefetch", rid="w1")
    for _ in range(3):
        rs.loop_step(sched)
    assert drv.asked == 1 and st.land_window == 1
    _run_out(sched)
    assert st.land_asks == {"prefetch": 1} and drv.done == 1
    # the next RUN (same refused situation): the landing was consumed -- no second ring (no ping-pong)
    st2, sched2, drv2 = _refused_world()
    for _ in range(30):
        rs.loop_step(sched2)
    assert drv2.asked == 0 and st2.land_window == 0


def test_a5_a_landing_the_pass_harvested_does_not_ring_at_the_arm():
    rs.note_landing("prefetch", rid="w0")
    rs.note_harvest_prefetch({"w0": True, "w1": False})     # the pass's drain took it
    rs.note_landing("ack", rows=500)
    rs.note_harvest_ack(500)                                # the pass's ack drain took it
    st, sched, drv = _refused_world(margin=10)
    for _ in range(30):
        rs.loop_step(sched)
    assert drv.asked == 0 and st.land_window == 0
    rs.note_landing("ack", rows=11)                          # 11 new rows > 10: asks
    _run_out(sched)
    assert drv.asked == 1 and st.land_asks == {"ack": 1}


def test_a5_an_ack_window_rings_at_the_arm():
    rs.note_landing("ack", rows=200)          # acked after the pass's ack drain, before the arm
    st, sched, drv = _refused_world(margin=150)
    for _ in range(3):
        rs.loop_step(sched)
    assert drv.asked == 1 and st.land_window == 1


def test_a5_an_arm_an_exception_end_left_behind_never_asks_the_next_run():
    st, sched, drv = _refused_world()
    for _ in range(9):
        rs.loop_step(sched)
    assert rs._LAND["arm"] is not None        # armed; the RUN now dies without its end handling (exception in drv.step)
    rs._land_reset(st)                        # what try_start does before the next driver.start
    _ring("prefetch", rid="w0")
    assert drv.asked == 0
    import inspect

    src = inspect.getsource(rs.try_start)
    assert src.index("_land_reset(st)") < src.index("driver.start(")


# ---------------------------------------------------------------------------------------------------------------------------------
# formhp-zulassung-1109 F3: the seat event with a queue stamps the phase-choice instrument (an event, never a round)
# ---------------------------------------------------------------------------------------------------------------------------------
def test_f3_the_seat_event_with_a_queue_stamps_seat_free_once_and_full_seats_never_do():
    from flliper.srt import formhp_phase_choice_effect as pce

    pce._SEATFREE["t"] = None
    st, sched, drv, b6 = _world()
    for _ in range(30):                        # 6/6 seats taken with 3 waiting: no free seat, no stamp
        assert rs.loop_step(sched)
    assert pce._SEATFREE["t"] is None
    _switch(st, drv, b6, keep=[0, 1, 2, 3])    # two rows leave in the RUN: the leave event reads a free seat with a queue
    n = 0
    while rs.loop_step(sched):
        n += 1
        assert n < 50
    assert pce._SEATFREE["t"] is not None
    pce._SEATFREE["t"] = None


def test_f3_the_sched_line_carries_end_dead_and_the_counters_exist():
    import inspect

    src = inspect.getsource(rs.loop_step)
    assert "end_dead=%s" in src and 'f"{st.end_dead}/{st.end_dead_q}/{st.end_dead_fwd}"' in src
    st = rs.SchedRun(types.SimpleNamespace())
    assert (st.end_dead, st.end_dead_q, st.end_dead_fwd, st.end_dead_pend) == (0, 0, 0, False)


# ---------------------------------------------------------------------------------------------------------------------------------
# formhp-zulassung-1109 F2 (zulassung-freie-sitze-1109.md D2): the end of a seat MAP job rings a RUN that read its seats as full while the map was in flight
# ---------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def _map_in_flight(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SEATS_BELL", raising=False)
    monkeypatch.setattr(rs, "_seats_wait_pending", lambda: True)
    rs._LAND_SEATS["rung"] = False
    yield
    rs._LAND_SEATS["rung"] = False


def test_f2a_a_full_seat_read_with_a_map_in_flight_arms_the_seats_bell_and_the_maps_end_asks_once(_map_in_flight):
    st, sched, drv, b6 = _world(n_run=6)                       # 6 of 6, 3 waiting: the pass booked a map for more seats (admission_cap) and refused
    drv.grant = 400
    for _ in range(9):
        assert rs.loop_step(sched)
    a = st.land_arm
    assert a is not None and a["seats"] and a["seats_only"] and rs._LAND["arm"] is a
    assert (st.land_seats_arms, st.land_arms) == (1, 0)        # its own counter: ``arms`` stays the free-seat arms
    assert drv.asked == 0
    assert rs.note_landing("seats") is True                    # the map thread's end
    assert rs.note_landing("seats") is False                   # one-shot
    n = 0
    while rs.loop_step(sched):
        n += 1
        assert n < 20
    assert drv.asked == 1 and st.land_asks == {"seats": 1} and st.nr_src == {"landed": 1}
    assert drv.done < 12                                       # the next round boundary, not the §72 hard limit / the grant


def test_f2b_an_arm_without_seats_is_not_rung_by_a_map_end_and_a_seats_arm_is_not_rung_by_other_landings(_map_in_flight, monkeypatch):
    # (1) the free-seat arm of a refused queue (prefetch) stays quiet for a map's end
    monkeypatch.setattr(rs, "_seats_wait_pending", lambda: False)
    st, sched, drv = _refused_world()
    for _ in range(9):
        rs.loop_step(sched)
    assert st.land_arm is not None and not st.land_arm.get("seats")
    assert rs.note_landing("seats") is False and drv.asked == 0 and rs._LAND_F.get("seats") == 1
    # (2) the seats arm of a full-seat RUN: a store read's end / an ack / a vramhaus ring seat nobody
    monkeypatch.setattr(rs, "_seats_wait_pending", lambda: True)
    rs.reset_for_tests()
    st, sched, drv, b6 = _world(n_run=6)
    for _ in range(9):
        rs.loop_step(sched)
    assert st.land_arm is not None and st.land_arm["seats_only"]
    assert rs.note_landing("prefetch", rid="w0") is False and rs.note_landing("vramhaus") is False and drv.asked == 0
    assert rs.note_landing("ack", rows=1 << 20) is False and drv.asked == 0
    assert rs.note_landing("seats") is True and drv.asked == 1


def test_f2c_a_map_that_ended_between_the_seat_read_and_the_arm_asks_at_once(_map_in_flight):
    rs.note_landing("seats")                                   # the map thread's end came before this RUN's arm (no arm: marked)
    assert rs._LAND_SEATS["rung"] is True
    st, sched, drv, b6 = _world(n_run=6)
    for _ in range(9):
        rs.loop_step(sched)
    assert drv.asked == 1 and st.land_seats_window == 1 and st.land_window == 0 and st.land_asks == {"seats": 1} and rs._LAND["arm"] is None   # the RUN ended at the next boundary (arm disarmed, its kind booked)
    assert rs._LAND_SEATS["rung"] is False


def test_a1_a_map_end_before_the_runs_first_seat_read_asks_at_that_read(monkeypatch):
    """Review A1 (rev_zul probe A: asked 0 / done 10): the pass booked a map and refused; the RUN starts switch_clean (no start event); the map ends after ``_land_reset``
    and before the RUN's first seat read; that read drains it and finds the seat FREE with no event -- the mark ('a map ended, no pass read it') makes it a seat event: ONE ask."""
    monkeypatch.setattr(rs, "_seats_wait_pending", lambda: False)   # the read itself drained the map
    st, sched, drv, b6 = _world(n_run=5)
    st.seat_ev = None
    drv.grant = 64
    rs._land_reset(st)
    rs.note_landing("seats")                                        # the map thread's end after the reset, before the read
    assert rs._LAND_SEATS["rung"] is True                           # the reset does not clear it any more
    for _ in range(30):
        if not rs.loop_step(sched):
            break
    assert drv.asked == 1 and st.seat_events == {"seats": 1} and st.seat_asks == 1 and drv.done <= 2
    assert rs._LAND_SEATS["rung"] is False                          # spent by the read


def test_a1_a_map_end_before_the_runs_start_survives_the_reset_and_asks_at_the_first_read(monkeypatch):
    monkeypatch.setattr(rs, "_seats_wait_pending", lambda: False)
    rs._LAND_SEATS["rung"] = True                                   # ended after the pass's drain, before this RUN
    st, sched, drv, b6 = _world(n_run=5)
    st.seat_ev = None
    rs._land_reset(st)                                              # what try_start does before driver.start
    assert rs._LAND_SEATS["rung"] is True
    for _ in range(30):
        if not rs.loop_step(sched):
            break
    assert drv.asked == 1 and st.seat_events == {"seats": 1}


def test_a1_the_mark_with_a_seat_event_asks_once_and_is_spent(monkeypatch):
    monkeypatch.setattr(rs, "_seats_wait_pending", lambda: False)
    st, sched, drv, b6 = _world(n_run=5)                            # seat_ev == "start": the RUN start is a seat event already
    rs._LAND_SEATS["rung"] = True
    for _ in range(30):
        if not rs.loop_step(sched):
            break
    assert drv.asked == 1 and st.seat_events == {"start": 1} and st.seat_asks == 1 and rs._LAND_SEATS["rung"] is False


def test_a1_a_pass_drain_outside_a_run_spends_the_mark_an_in_run_drain_does_not():
    from test_formhp_seats_dyn_1109 import _rt

    rt, a, log, ex, boss = _rt(hold=True)
    ex.release()                                                     # the engage's unmap
    rt.tick(0)
    rs._LAND_SEATS["rung"] = False
    assert rt.want(3) == 2
    ex.release()                                                     # the map thread's end: it rings the mark
    assert rs._LAND_SEATS["rung"] is True
    rt.drain(in_run=True)                                            # read inside a RUN (the RUN's seat read): the mark stays for ``_seats_take_mark``
    assert rs._LAND_SEATS["rung"] is True and rt.granted == 4
    assert rt.want(5) == 4
    ex.release()
    assert rs._LAND_SEATS["rung"] is True
    rt.drain(in_run=False)                                           # read by a pass: spent
    assert rs._LAND_SEATS["rung"] is False and rt.granted == 6


def test_a1_mutant_the_read_ignoring_the_mark_asks_nothing(monkeypatch):
    monkeypatch.setattr(rs, "_seats_wait_pending", lambda: False)
    monkeypatch.setattr(rs, "_seats_take_mark", lambda: False)      # M: the read does not take the mark (the pre-review code)
    st, sched, drv, b6 = _world(n_run=5)
    st.seat_ev = None
    drv.grant = 64
    rs.note_landing("seats")
    for _ in range(30):
        rs.loop_step(sched)
    assert drv.asked == 0                                           # red against the fix (test above asks 1)


def test_n1_a_full_seat_read_voids_the_phase_choice_stamp_and_the_next_freed_seat_stamps_afresh(monkeypatch):
    from flliper.srt import formhp_phase_choice_effect as pce

    monkeypatch.setattr(rs, "_seats_wait_pending", lambda: False)
    pce._SEATFREE["t"] = 123.0                                       # an old free-seat moment
    st, sched, drv, b6 = _world(n_run=6)                             # 6/6 at the start read
    for _ in range(9):
        assert rs.loop_step(sched)
    assert pce._SEATFREE["t"] is None
    pce._SEATFREE["t"] = 123.0
    st, sched, drv, b6 = _world(n_run=6)
    monkeypatch.setattr(rs, "_seats_wait_pending", lambda: True)
    for _ in range(9):
        assert rs.loop_step(sched)
    assert pce._SEATFREE["t"] is None                                # the seats-arm branch voids it too
    pce._SEATFREE["t"] = None


def test_n2_a_seats_only_arm_meets_a_free_seat_with_a_held_head_and_carries_its_ring(monkeypatch):
    monkeypatch.setattr(rs, "_seats_wait_pending", lambda: True)
    st, sched, drv, b6 = _world(n_run=6)
    for _ in range(9):
        rs.loop_step(sched)
    a = st.land_arm
    assert a is not None and a["seats_only"]
    rs._land_arm(st, sched, drv, sched.waiting_queue, vh=True)       # a leave freed a seat; the head is held for a room precondition
    assert st.land_arm is a and a["seats_only"] is False and a["vh"] is True and a["seats"] is True
    assert rs.note_landing("vramhaus") is True and drv.asked == 1    # the household's ring is no longer swallowed


def test_n4_the_window_ask_of_a_map_end_has_its_own_counter(monkeypatch):
    monkeypatch.setattr(rs, "_seats_wait_pending", lambda: True)
    rs._LAND_SEATS["rung"] = True
    st, sched, drv, b6 = _world(n_run=6)
    for _ in range(9):
        rs.loop_step(sched)
    assert st.land_seats_window == 1 and st.land_window == 0 and "seats_window=1" in rs._land_str(st)


def test_the_refused_ask_waiting_for_bytes_arms_the_seats_bell_and_the_waiters_event_rings_it():
    """A refused ask (``_blocked_n``: the Hauptverteiler had no bytes) waits for a redistribute event -- ``_waiter`` rings the bell, the armed RUN ends once."""
    from test_formhp_seats_dyn_1109 import FakeBoss, _rt

    rt, a, log, ex, boss = _rt(boss=FakeBoss(ok=False))
    assert rt.seat_wait_pending() is False
    rt.want(3)                                                       # refused: blocked, no map
    assert rt._blocked_n == 3 and rt.map_pending() is False and rt.seat_wait_pending() is True
    st, sched, drv, b6 = _world(n_run=6)
    import flliper.srt.formhp_seats as FS

    mp = FS._RT
    assert mp is rt
    for _ in range(9):
        rs.loop_step(sched)
    assert st.land_arm is not None and st.land_arm["seats"] and drv.asked == 0
    assert rt._waiter(0) > -1.0                                      # BOSS.redistribute's first step: the bytes are free now
    assert drv.asked == 1 and st.land_arm["kind"] == "seats"
    assert rt.seat_wait_pending() is False                           # the event re-opened the ask (the pass asks again through ``want``)


def test_f2d_the_switch_off_arms_nothing(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SEATS_BELL", "0")
    monkeypatch.setattr(rs, "_seats_wait_pending", lambda: True)
    st, sched, drv, b6 = _world(n_run=6)
    for _ in range(9):
        rs.loop_step(sched)
    assert st.land_arm is None and rs._LAND["arm"] is None and st.land_seats_arms == 0
    assert rs.seats_bell_on() is False


def test_f2e_every_seat_taken_and_no_map_in_flight_stays_disarmed_as_before(monkeypatch):
    monkeypatch.setattr(rs, "_seats_wait_pending", lambda: False)
    st, sched, drv, b6 = _world(n_run=6)
    for _ in range(9):
        rs.loop_step(sched)
    assert st.land_arm is None and rs._LAND["arm"] is None and (st.land_arms, st.land_seats_arms) == (0, 0)


def test_f2f_a_free_seat_arm_that_meets_a_full_read_becomes_seats_only(_map_in_flight):
    st, sched, drv = _refused_world()                          # free-seat arm (a refused head, 3 of 6)
    for _ in range(9):
        rs.loop_step(sched)
    a = st.land_arm
    assert a is not None and not a.get("seats")
    rs._land_arm_seats(st, sched, drv)                         # the composition filled up while a map is in flight
    assert st.land_arm is a and a["seats"] and a["seats_only"] and st.land_seats_arms == 0
    assert rs.note_landing("prefetch", rid="w0") is False
    assert rs.note_landing("seats") is True and drv.asked == 1
    rs._land_arm_seats(st, sched, drv)                         # an arm that rang is not published again
    assert rs._LAND["arm"] is None


def test_f2g_the_sched_line_names_seats_arms():
    st = rs.SchedRun(SimpleNamespace())
    st.land_seats_arms = 3
    assert "seats_arms=3" in rs._land_str(st)
