# SPDX-License-Identifier: Apache-2.0
"""cxx-dauerschleife-1106 §28: the RUN start tops the draft-window free count up to the whole grant. 230dk bs6 02:37-02:40: the exact free count
at the RUN start 184-498 slots against need 288 (no reclaim inside an open RUN since §23 M3, the start reclaimed only the shortfall) -> ~1.4
mapper pauses / s inside the RUNs and RUNs ending "why=mapper" (run=32 rounds=9). The top-up takes only RETAINED rows (never a live window
row, never a window tail); FEATURE-EFFECT run-mapper names the effect (pauses / s, mapper ends) and the price (draft hole rows read)."""

from __future__ import annotations

import types

import pytest
import torch

from flliper.srt.speculative import dflash_solo_pool as sp
from flliper.srt.speculative import formhp_df_run as dfr

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=10, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


def _pool(n=64):
    m = sp.DraftKVSlotMapper(num_global_slots=1000, num_draft_slots=n, ctx_cap=4096, device="cpu")
    return m


def _map(m, slots, epoch, tail=False):
    """Mark draft slots as mapped (global = slot + 100) at ``epoch`` (taken off the free stack)."""
    for s in slots:
        m._slot_global[s] = s + 100
        m.map[s + 100] = s
        m._slot_epoch[s] = epoch
        m._slot_tail[s] = tail
    keep = [int(x) for x in m._free[: m._free_count].tolist() if int(x) not in set(slots)]
    m._free[: len(keep)] = torch.tensor(keep, dtype=torch.int32)
    m._free_count = len(keep)


def test_the_top_up_takes_only_retained_rows_oldest_first():
    m = _pool()
    m._epoch, m._decode_epoch = 10, 9
    _map(m, range(1, 21), epoch=3)                 # retained, old
    _map(m, range(21, 31), epoch=5)                # retained, newer
    _map(m, range(31, 41), epoch=9)                # the running requests' windows (last decode round)
    _map(m, range(41, 46), epoch=4, tail=True)     # window tails
    free0 = m._free_count
    got = m.reclaim_retained(25)
    assert got == 25 and m._free_count == free0 + 25
    assert all(int(m._slot_global[s]) == -1 for s in range(1, 21))          # the oldest first ...
    assert sum(int(m._slot_global[s]) == -1 for s in range(21, 31)) == 5   # ... then the newer ones
    assert all(int(m._slot_global[s]) >= 0 for s in range(31, 46))         # never a live window row, never a tail
    assert m.reclaim_retained(1000) == 5 and m.reclaim_retained(10) == 0  # what is left of the retained rows, then none (no raise)
    assert m.retained_reclaimed_total == 30


def _run_with(m, monkeypatch):
    st = dfr.DfRun.__new__(dfr.DfRun)
    st.counts, st._said = {}, set()
    st._boundary = lambda what, text: None
    m._host_free_lb = m._free_count

    def exact(body):
        r = body()
        m._host_free_lb = m._free_count
        return r

    m._exact_section = exact
    return st


def test_the_run_start_tops_up_to_the_grant_and_a_refresh_does_not(monkeypatch):
    m = _pool(128)
    m._epoch, m._decode_epoch = 10, 9
    _map(m, range(1, 101), epoch=2)                # 100 retained rows, 27 free
    st = _run_with(m, monkeypatch)
    assert st._mapper_boundary(m, need=20, top_to=90) == ""
    assert m._free_count == 90 and st.counts["mapper_topup"] == 1 and st.counts["mapper_topup_slots"] == 63
    m2 = _pool(128)
    m2._epoch, m2._decode_epoch = 10, 9
    _map(m2, range(1, 101), epoch=2)
    st2 = _run_with(m2, monkeypatch)
    assert st2._mapper_boundary(m2, need=20, reclaim=False, top_to=90) == ""   # inside a RUN (§23 M3): no reclaim, no top-up
    assert m2._free_count == 27 and "mapper_topup" not in st2.counts


def test_the_offer_passes_the_capped_grant_as_the_top_up_target(monkeypatch):    # Review M1: the 64-round depth, never the deeper stock
    import inspect

    src = inspect.getsource(dfr.DfRun.offer)
    assert "why = self._mapper_boundary(m, need, top_to=top_cap if _mapper_topup_on() else 0)" in src
    monkeypatch.delenv("FLLIPER_FORMHP_CXXRUN_MAPPER_TOPUP", raising=False)
    assert dfr._mapper_topup_on()
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_MAPPER_TOPUP", "0")
    assert not dfr._mapper_topup_on()


def test_the_effect_line_names_pauses_ends_and_the_hole_price():
    from flliper.srt import feature_effect as fe

    fe.reset_for_tests()
    try:
        m = types.SimpleNamespace(holes_read_total=100)
        dfr._run_mapper_fe("run_ends", 1, m)            # baseline of the hole counter
        m.holes_read_total = 160
        for _ in range(3):
            dfr._run_mapper_fe("refresh_pauses", 1, m)
        dfr._run_mapper_fe("mapper_ends", 1, m)
        dfr._run_mapper_fe("run_ends", 3, m)
        dfr._run_mapper_fe("topup", 2)
        dfr._run_mapper_fe("topup_slots", 700)
        f = fe._FEATURES[dfr.RUN_MAPPER_FE]
        verdict, why, extra = dfr._run_mapper_verdict(f, 60.0)
        assert verdict == "IMPL_GAP"                       # 1 of 4 RUNs ended why=mapper
        assert "mapper_pauses_per_s=0.05 mapper_ends=1 run_ends=4 topups=2 topup_slots=700 draft_hole_rows=60" in extra
        f.counters.update(mapper_ends=0)
        assert dfr._run_mapper_verdict(f, 60.0)[0] == "OK"
    finally:
        fe.reset_for_tests()


def test_mapper_ends_and_refresh_pauses_are_booked():
    import inspect

    assert '_run_mapper_fe("refresh_pauses", 1, m)' in inspect.getsource(dfr.DfRun._mapper_refresh)
    src = inspect.getsource(dfr.DfRun.end)
    assert 'if str(getattr(end, "why", "")) == "mapper":' in src and '_run_mapper_fe("mapper_ends", 1, cur.m)' in src


# -- §28b: an unadmittable waiting request no longer ends every RUN (230dl bs6 04:57-04:59: 1200 RUN starts in 93 s, 1.1 rounds per RUN) ----
class _FakeRun:
    """A RUN of ``grant`` rounds: one round per ``step``; it ends after the grant or at the round after a ``new_request`` request."""

    def __init__(self, grant):
        self.grant, self.done, self.asked = grant, 0, False
        self.consumed = types.SimpleNamespace(value=0)

    def request(self, ev):
        if ev == "new_request":
            self.asked = True

    def paused_round(self):
        return None

    def step(self):
        self.done += 1
        if self.asked:
            return types.SimpleNamespace(status="declined", why="boundary", events=["new_request"], error=None)
        if self.done >= self.grant:
            return types.SimpleNamespace(status="declined", why="grant", events=[], error=None)
        return None


def _sched_with_waiting(waiting, running=6, seats=6):
    from flliper.srt.speculative import formhp_round_run_sched as rs

    worker = types.SimpleNamespace(cxxrun_end=lambda batch, end: None)
    st = rs.SchedRun(worker)
    sched = types.SimpleNamespace(waiting_queue=list(waiting), running_batch=types.SimpleNamespace(reqs=[object()] * running),
                                  last_batch=None)
    # §33: the scheduler's seat count (max_running_requests = seats); §48: on the Form B host (the seat count decides only there)
    sched.get_num_allocatable_reqs = lambda running_bs, slot_held=0: max(0, seats - int(running_bs))
    sched._formhp_solo = True
    sched.__dict__["_cxxrun"] = st
    return rs, st, sched


def _runs(rs, st, sched, n_runs, grant=64):
    lens = []
    for _ in range(n_runs):
        st.driver, st.batch = _FakeRun(grant), types.SimpleNamespace(req_pool_indices=None)
        while rs.loop_step(sched):
            pass
        lens.append(st.driver.done)
    return lens


def test_bs6_runs_reach_the_grant_while_an_unadmittable_request_waits(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_NEWREQ_REEVAL_S", "1000")
    rs, st, sched = _sched_with_waiting([types.SimpleNamespace(rid="r7")])
    lens = _runs(rs, st, sched, 5)
    assert lens[0] == 1                       # the first sight of the waiting request ends the RUN once (the pass may admit it)
    assert all(n >= 64 for n in lens[1:]), lens   # unchanged waiting set: every later RUN runs its whole grant
    assert st.nr_ends == 1 and st.nr_skipped > 0


def test_a_change_of_the_waiting_or_running_set_asks_again(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_NEWREQ_REEVAL_S", "1000")
    rs, st, sched = _sched_with_waiting([types.SimpleNamespace(rid="r7")])
    _runs(rs, st, sched, 2)
    sched.waiting_queue.append(types.SimpleNamespace(rid="r8"))       # a new arrival
    assert _runs(rs, st, sched, 1) == [1]
    sched.running_batch.reqs.pop()                                     # a seat became free
    assert _runs(rs, st, sched, 1) == [1]
    sched.running_batch.reqs.append(object())                          # the pass admitted into it: all seats taken again
    assert _runs(rs, st, sched, 1) == [1]                              # the running set changed once more: one pass
    assert _runs(rs, st, sched, 1)[0] >= 64


def test_the_reeval_interval_and_its_switch(monkeypatch):
    rs, st, sched = _sched_with_waiting([types.SimpleNamespace(rid="r7")])
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_NEWREQ_REEVAL_S", "0")    # 0 = every round asks (the behaviour before §28b)
    assert _runs(rs, st, sched, 3) == [1, 1, 1]
    monkeypatch.delenv("FLLIPER_FORMHP_CXXRUN_NEWREQ_REEVAL_S", raising=False)
    assert rs.newreq_reeval_s() == 0.5


# -- §33: a free seat always gets its pass in the next round (230dn 06:15-06:20, 6 agents: queue_wait p50 17.2 s, free_seat_waits) --------------
def test_a_free_seat_ends_the_run_at_the_next_round_even_with_an_unchanged_waiting_set(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_NEWREQ_REEVAL_S", "1000")
    rs, st, sched = _sched_with_waiting([types.SimpleNamespace(rid="r7")], running=5)
    # §28b alone: [1, 64, 64, 64] -- the head behind a FREE seat waited for the re-ask interval / the grant (the pass that admits it, or
    # PDFLIP D-HEAD-HOLD's re-pricing, needs a scheduler pass)
    assert _runs(rs, st, sched, 4) == [1, 1, 1, 1]
    assert st.nr_skipped == 0 and st.seat_free_rounds >= 4


def test_agent_load_six_running_a_finish_two_waiting(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_NEWREQ_REEVAL_S", "1000")
    rs, st, sched = _sched_with_waiting([types.SimpleNamespace(rid="a7"), types.SimpleNamespace(rid="a8")], running=6)
    assert _runs(rs, st, sched, 3) == [1, 64, 64]          # every seat taken: no pass can admit -- the RUNs keep their grant (§28b)
    sched.running_batch.reqs.pop()                         # agent 3 finished (the RUN ended for the finish; the pass dropped it)
    assert _runs(rs, st, sched, 2) == [1, 1]               # a free seat: a pass at the next round, every round until it is taken
    sched.waiting_queue.pop(0)                             # the pass admitted a7 into the seat
    sched.running_batch.reqs.append(object())
    assert _runs(rs, st, sched, 2) == [1, 64]              # one pass for the changed sets, then full again: held


def test_the_seat_count_is_read_once_per_consumed_round_and_an_unknown_one_counts_as_free(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_NEWREQ_REEVAL_S", "1000")
    rs, st, sched = _sched_with_waiting([types.SimpleNamespace(rid="r7")], running=6)
    calls = []
    inner = sched.get_num_allocatable_reqs
    sched.get_num_allocatable_reqs = lambda n, slot_held=0: (calls.append(n), inner(n))[1]
    st.rounds = 3
    assert rs._seat_free(sched, st) is False and rs._seat_free(sched, st) is False and len(calls) == 1
    st.rounds = 4
    assert rs._seat_free(sched, st) is False and len(calls) == 2
    del sched.get_num_allocatable_reqs                     # a scheduler without the seat count: the pass decides (before §28b)
    st.rounds = 5
    assert rs._seat_free(sched, st) is True
    sched.get_num_allocatable_reqs = lambda n, slot_held=0: 1 // 0
    st.rounds = 6
    assert rs._seat_free(sched, st) is True


# -- §32: no mapper pause for the last rounds of a grant the bound still covers (230dn bs6: 0.22-0.33 pauses / s after the top-up) ----------
def test_the_mapper_pause_margin_never_exceeds_the_rounds_left_in_the_grant():
    drv = types.SimpleNamespace(gate=types.SimpleNamespace(stop_round=1064))
    assert dfr._mapper_pause_need(drv, 1000, 2, 96) == 7 * 96          # far from the stop: the old margin
    assert dfr._mapper_pause_need(drv, 1060, 2, 96) == 4 * 96          # 3 rounds left (1061..1063) + 1
    assert dfr._mapper_pause_need(drv, 1063, 2, 96) == 96              # the last round consumed: nothing left but the margin round
    assert dfr._mapper_pause_need(types.SimpleNamespace(), 5, 2, 96) == 7 * 96   # no gate: as before


def test_result_asks_with_the_grant_aware_margin():
    import inspect

    src = inspect.getsource(dfr.DfRun.result)
    assert "_mapper_pause_need(cur.ent.driver, int(out.round), int(self.lag), n)" in src


@pytest.fixture(autouse=True)
def _seat_rounds_mode(monkeypatch):
    """formhp-seatbundle-1108: this file pins the per-round seat read -- the mode behind FLLIPER_FORMHP_CXXRUN_SEAT_EVENTS=0 (switch 0 = as before); the
    seat-event mode (the default) is pinned in test_formhp_seatbundle_1108.py."""
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_SEAT_EVENTS", "0")
