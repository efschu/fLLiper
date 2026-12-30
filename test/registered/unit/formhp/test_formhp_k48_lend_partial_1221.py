# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1221 (k48 (i), CPU only): the lend gives back only the levels the pass of this batch needs.

Basalt's ``ExpertCache::shrink(keep_bytes)`` (basalt-v010 src/core/expert_cache.cpp:286-321) keeps the segments below ``keep_bytes`` and retires the
rest. Here: the pass post P holds the kept pass pool K, the pass's priced need N (the chunk fit's fresh bytes) and the lend L -- L <= P - K - N; the
give-back switches only the lent experts above the cut of the kept levels and unmaps only those levels. Operation 77940b7d7f: 7 of 8 seats
running, a prefill every ~1 s of 1464 / 1731 new tokens -- S4 gave EVERY level back before each of them.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import types

import pytest

from flliper.srt import formhp_lend_rows as LR

HOST, PEER = 0, 1
MIB = 1 << 20


class _Arena:
    """2 layers, boot rows 10, headroom 40; a level = 2 MiB (one 1 MiB row of each layer)."""

    def __init__(self, boot=10, h=40, layers=2):
        self.elastic = True
        self.slots_boot = boot
        self.k_max = boot + h
        self.rows_on = boot
        self.plan_gen = 0
        self.layer_va = {l: h for l in range(layers)}
        self.tensors = [types.SimpleNamespace(elastic=True, layer=l, geom=types.SimpleNamespace(row_bytes=MIB)) for l in range(layers)]
        self.calls = []

    def rows_of(self, l, k):
        return self.slots_boot + max(0, min(int(k), self.k_max) - self.slots_boot)

    def mapped_rows(self, l):
        return self.rows_on

    def set_k_cap(self, k):
        return 0

    def set_rows(self, k):
        self.calls.append(int(k))
        self.rows_on = int(k)
        return 0


class _Drv:
    def __init__(self):
        self.job, self.state, self.IDLE, self.next_job, self.executor = None, "idle", "idle", 7, None
        self.flips = []

    def bufswap_flip(self, mv):
        self.flips.append(list(mv))
        self.job = types.SimpleNamespace(id=self.next_job)           # the switch's job runs until the driver committed it
        return True


@pytest.fixture
def lend(monkeypatch, tmp_path):
    LR.reset_for_tests()
    monkeypatch.setenv(LR.HOLD_ENV, str(tmp_path / "no.hold"))
    monkeypatch.setattr(LR, "_kept_pool_mib", lambda: 0.0)
    monkeypatch.setattr(LR, "GROW_QUIET_S", 0.0)
    z = LR.LendRows(_Arena(), pass_post_mib=64.0)
    LR._INSTALLED["lend"] = z
    assert z.levels_lendable() == 32
    assert z.grow(32) == 0 and z.lent_levels() == 32
    # the exchange filled one lent row per level of layer 0 from the 3080 (rows 10..41)
    z.note_moves([(0, 100 + i, PEER, 200 + i, HOST, 10 + i) for i in range(32)])
    yield z
    LR.reset_for_tests()


def _commit_back(z, drv):
    """The switch committed: the moves of the last flip land on their standbys (formhp_swap_cascade._commit_finish -> note_moves), the job ends."""
    if drv.job is None:
        return
    z.note_moves([(l, e, HOST, r if r >= 0 else z.lent_row.get(l, {}).get(e, -1), tr, row) for l, e, _h, r, tr, row in drv.flips[-1]])
    drv.job = None


def test_keep_levels_leave_the_pass_its_need_beside_the_kept_pool(lend):
    assert lend.keep_levels(None) == 0                               # no priced pass: every level goes back
    assert lend.keep_levels(20.0, 10.0) == 17                        # (64 - 10 - 20) MiB / 2 MiB a level
    assert lend.keep_levels(80.0, 0.0) == 0 and lend.keep_levels(0.0, 0.0) == 32


def test_a_partial_give_back_switches_and_unmaps_only_the_levels_above_the_cut(lend):
    drv = _Drv()
    assert lend.give_back_start(drv, "test", keep=17)
    moved = sorted(m[1] for m in drv.flips[-1])
    assert moved == [100 + i for i in range(17, 32)]                 # rows 27..41: the levels above the cut of 17 (row 10 + 17)
    assert lend.bound(0) == 27                                        # while draining the exchange places below the cut only
    _commit_back(lend, drv)
    assert lend.give_back_done(drv) and lend.give_back_finish("test") == 0
    assert lend.lent_levels() == 17 and lend.arena.calls[-1] == 27 and lend.stats["partial_backs"] == 1
    assert sorted(lend.standby[0]) == [100 + i for i in range(17)]   # the experts below the cut stay lent, their standbys stand


def test_mutant_the_give_back_without_a_keep_takes_every_level(lend):
    """MUTANT (S4: every level back before every extend)."""
    drv = _Drv()
    assert lend.give_back_start(drv, "test")
    assert len(drv.flips[-1]) == 32
    _commit_back(lend, drv)
    assert lend.give_back_finish("test") == 0 and lend.lent_levels() == 0


def test_the_tick_beside_a_waiting_prefill_keeps_what_its_price_leaves_and_regrows_in_steps(lend, monkeypatch):
    # nemochonk-1222: the step growth beside a waiting prefill is pinned without a height (test_formhp_k48_lend_height_1222 has the rule); no extend is
    # noted here, so the height would not bind either
    monkeypatch.setenv(LR.HEIGHT_STAND_ENV, "0")
    drv = _Drv()
    assert LR.tick(drv, prefill_waits=True, need_mib=40.0) == "back_start"     # keep (64 - 40) / 2 = 12
    assert len(drv.flips[-1]) == 20 and lend.keep_target == 12
    assert LR.tick(drv, prefill_waits=True, need_mib=40.0) is None   # the switch's job still runs
    _commit_back(lend, drv)
    assert LR.tick(drv, prefill_waits=True, need_mib=40.0) == "back_done" and lend.lent_levels() == 12
    # the next pass is cheaper: the lend grows toward it beside the waiting prefill, GROW_STEP_WAITING levels a tick
    assert LR.tick(drv, prefill_waits=True, need_mib=20.0) == "grow" and lend.lent_levels() == 12 + LR.GROW_STEP_WAITING
    # nothing waits: the whole post beyond the kept pool
    assert LR.tick(drv, prefill_waits=False) == "grow" and lend.lent_levels() == 32
    # an unpriced waiting prefill: every level goes back (S4)
    assert LR.tick(drv, prefill_waits=True, need_mib=None) == "back_start" and lend.keep_target == 0


def test_the_give_back_a_prompt_waits_for_is_next_in_the_drivers_line(lend):
    """The driver has another job when the scheduler looks: the switch goes out at the driver's next free boundary, for the levels that go at that time, and nothing is unmapped there."""
    from flliper.srt.layers.moe.formhp_swap_cascade import CascadeSwapDriver

    drv = _Drv()
    drv.skips, drv.job = {}, types.SimpleNamespace(id=1)
    assert LR.tick(drv, prefill_waits=True, need_mib=40.0) is None and len(drv.in_line) == 1 and not drv.flips
    assert not CascadeSwapDriver._first_in_line(drv)                  # (still busy)
    drv.job = None
    assert CascadeSwapDriver._first_in_line(drv) and len(drv.flips[-1]) == 20 and lend.lent_levels() == 32
    assert LR.tick(drv, prefill_waits=True, need_mib=40.0) is None and drv.in_line == []          # it runs: nobody stands there any more
    _commit_back(lend, drv)
    assert LR.tick(drv, prefill_waits=True, need_mib=40.0) == "back_done" and lend.lent_levels() == 12
    drv.job = types.SimpleNamespace(id=1)
    assert LR.tick(drv, prefill_waits=True, need_mib=60.0) is None and len(drv.in_line) == 1
    assert LR.tick(drv, prefill_waits=False) is None and drv.in_line == []                        # the prompt is gone


def test_before_prefill_gives_back_down_to_the_decided_need(lend):
    drv = _Drv()

    def poll():
        _commit_back(lend, drv)                                       # the driver committed the switch meanwhile

    assert LR.before_prefill(drv, wait_s=1.0, poll=poll, need_mib=40.0) == "back_done"
    assert lend.lent_levels() == 12
    assert LR.before_prefill(drv, wait_s=1.0, poll=poll, need_mib=10.0) is None and lend.lent_levels() == 12   # 12 levels leave room for it


def test_the_scheduler_prices_the_pass_the_free_seats_take(monkeypatch):
    """formhp_scheduler_hooks._lend_pass_need_mib: the chunked rest + the waiting requests the free seats take (at least one), page-rounded, capped."""
    from flliper.srt import formhp_chunk_fit as CF
    from flliper.srt import formhp_scheduler_hooks as SH

    monkeypatch.setattr(CF, "effective_need_bytes", lambda rows, sample, mib_per_row=None, fit=None: int(rows) * MIB)
    monkeypatch.setattr(CF, "uncached_rows", lambda r: int(r.rows))
    fit = types.SimpleNamespace(page=64, cap=4096, sample=None, demand_mib_per_row=None, demand_fit=lambda: None, run_need=lambda rows, eff, first, hull: (eff, ""))
    req = lambda n: types.SimpleNamespace(rows=n)                     # noqa: E731
    sched = types.SimpleNamespace(_formhp_chunk_fit=fit, chunked_req=None, waiting_queue=[req(1464), req(9000), req(500)], max_running_requests=8,
                                  running_batch=types.SimpleNamespace(reqs=[object()] * 7))
    assert SH._lend_pass_need_mib(sched) == pytest.approx(1472.0)      # one free seat: the first request, 1464 -> 1472 rows
    sched.running_batch.reqs = [object()] * 5
    assert SH._lend_pass_need_mib(sched) == pytest.approx(4096.0)      # three seats: 10964 rows, capped at the chunk cap
    sched.waiting_queue = []
    assert SH._lend_pass_need_mib(sched) is None
    sched._formhp_chunk_fit = None
    assert SH._lend_pass_need_mib(sched) is None


def test_a_waiting_prompt_is_priced_at_the_piece_it_will_be_read_in(monkeypatch):
    """The pass before was a short one, so its cap is the scheduler's 8 192 rows. The prompt that waits now will be read in one piece of 11 970: priced at 8 192, the lend gave 440 experts back and,
    once the pass was decided, 80 more -- a second switch of every card's tables in front of the prompt."""
    from flliper.srt import formhp_chunk_fit as CF
    from flliper.srt import formhp_piece as PI
    from flliper.srt import formhp_scheduler_hooks as SH

    monkeypatch.setattr(CF, "effective_need_bytes", lambda rows, sample, mib_per_row=None, fit=None: int(rows) * MIB)
    monkeypatch.setattr(CF, "uncached_rows", lambda r: int(r.rows))
    monkeypatch.setenv(PI.ENV, "12288")
    monkeypatch.setattr(PI, "ring", lambda: 2)
    monkeypatch.setattr(PI, "not_ready", lambda rows: None)
    PI.reset()
    fit = types.SimpleNamespace(page=64, cap=8192, sample=None, demand_mib_per_row=None, demand_fit=lambda: None, run_need=lambda rows, eff, first, hull: (eff, ""))
    req = lambda n: types.SimpleNamespace(rows=n)                     # noqa: E731
    sched = types.SimpleNamespace(_formhp_chunk_fit=fit, chunked_req=None, waiting_queue=[req(11970)], max_running_requests=8, running_batch=types.SimpleNamespace(reqs=[]))
    assert PI.cap(8192, 21) == 8192                                   # the short pass before
    assert SH._lend_pass_need_mib(sched) == pytest.approx(12032.0)    # 11 970 rows, page-rounded
    assert PI.STATE["cap"] == 8192                                    # (only asked: the decision itself still says what it does)
    sched.running_batch.reqs = [object()]                             # somebody writes: this prompt is read in the scheduler's pieces, and priced so
    assert SH._lend_pass_need_mib(sched) == pytest.approx(8192.0)
    fit.cap, sched.running_batch.reqs, sched.waiting_queue = 12288, [], [req(300)]          # a short one behind a wide pass
    assert SH._lend_pass_need_mib(sched) == pytest.approx(320.0)
    PI.reset()


def test_the_unmap_waits_for_an_expert_the_tables_place_above_the_cut_that_no_book_names(lend):
    """9f22f5027f: a partial give-back unmapped 2 of 10 levels and the next prefill window routed garbage. Whatever placed an expert there
    without a committed move the books saw, the DRIVER'S tables are the ground truth: no level is unmapped under an expert they place in it.
    MUTANT (the books alone, the call without the driver): the levels go and the expert reads the replacement page."""
    import numpy as np

    T = np.full((2, 512), PEER, np.int8)
    S = np.zeros((2, 512), np.int16)
    for i in range(32):                                              # the fixture's lent experts 100..131 sit in rows 10..41 of layer 0
        T[0, 100 + i], S[0, 100 + i] = HOST, 10 + i
    T[1, 400], S[1, 400] = HOST, 39                                   # ... and one the books never saw, in a lent row of layer 1
    drv = _Drv()
    drv.executor = types.SimpleNamespace(tables=types.SimpleNamespace(tier_of=T, slot_of=S))
    assert lend.table_above(drv, 17) == [(0, 100 + i, 10 + i) for i in range(17, 32)] + [(1, 400, 39)]
    assert lend.give_back_start(drv, "test", keep=17)
    _commit_back(lend, drv)
    for i in range(17, 32):
        T[0, 100 + i] = PEER                                          # the switch's commit: the tables follow it
    assert lend.give_back_done(drv)
    calls = list(lend.arena.calls)
    assert lend.give_back_finish("test", drv) == -4 and lend.arena.calls == calls and lend.lent_levels() == 32
    assert lend.unbacked[1] == {400: 39}
    assert lend.give_back_finish("test") == -3                       # the books now name it too
    lend.unbacked.clear()
    lend.lent_row[1].pop(400)
    assert lend.give_back_finish("test") == 0 and lend.lent_levels() == 17     # MUTANT: without the tables the level under expert 400 goes


def test_an_expert_that_arrives_above_the_cut_while_the_switch_runs_is_switched_by_the_next_step(lend):
    """MUTANT (the give-back before k48 (i) b: one switch, then the unmap asked again and again): the late arrival keeps the unmap at -2 forever and the
    lend stands draining."""
    drv = _Drv()
    assert LR.tick(drv, prefill_waits=True, need_mib=40.0) == "back_start"          # 20 experts above the cut of 12 levels
    lend.note_moves([(1, 200, PEER, 77, HOST, 25)])                                  # the exchange's switch commits one more into row 25 of layer 1
    _commit_back(lend, drv)
    assert lend.give_back_finish("mutant: the old loop's only call") == -2           # the late arrival above the cut blocks the unmap
    assert LR.tick(drv, prefill_waits=True, need_mib=40.0) == "back_start" and [m[1] for m in drv.flips[-1]] == [200]
    _commit_back(lend, drv)
    assert LR.tick(drv, prefill_waits=True, need_mib=40.0) == "back_done" and lend.lent_levels() == 12 and not lend.draining
