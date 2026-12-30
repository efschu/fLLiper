# SPDX-License-Identifier: Apache-2.0
"""ds41-1229: the exchange of experts around the prompts, above all short ones close behind each other (start 90, 29.12.: 691 prompts of up to 100 tokens, and in front of 308 of them the exchange computed for 40 to 138 ms
while no card did). It goes on as before, but beside what runs: beside the recorded rounds that read a prompt as beside an answer's, in one scan in front of a pass, and in the gap behind an answer.

The world is the real driver's steps and the real executor over five stand-in cards (test_formhp_ram_rule_1225): every row carries the name of the expert whose bytes lie in it, and all of them are read behind every step.
Its clock is a played one, and what a thread of its own copies is copied at once: a busy machine changes nothing (:func:`_played`)."""

from __future__ import annotations

import os
import sys
import time
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import test_formhp_ram_rule_1225 as W  # noqa: E402
from no_threads_1229 import no_threads  # noqa: E402
from test_formhp_ram_rule_1225 import _clean  # noqa: E402,F401 -- (its fixture: the switches as they are by default)
from flliper.srt import formhp_graph_window as GW  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_exec as BX  # noqa: E402
from flliper.srt.layers.moe import formhp_promo as PM  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

D, H, C = SC.CascadeSwapDriver, W.H, W.C
REAL = time


class Clock:
    """``time`` of the exchange's modules and of this file: it goes on where somebody sleeps, and by a microsecond at every look at it."""

    def __init__(self):
        self.at = REAL.monotonic()

    def monotonic(self):
        self.at += 1e-6
        return self.at

    perf_counter = thread_time = monotonic

    def monotonic_ns(self):
        return int(1e9 * self.monotonic())

    perf_counter_ns = thread_time_ns = monotonic_ns

    def sleep(self, s):
        self.at += max(0.0, float(s))

    def __getattr__(self, name):
        return getattr(REAL, name)


@pytest.fixture(autouse=True)
def _played(monkeypatch):
    clock = Clock()
    for name, m in list(sys.modules.items()):
        if (name.startswith("flliper.") or m is W or name == __name__) and m is not None and m.__dict__.get("time") is REAL:
            monkeypatch.setattr(m, "time", clock)
    no_threads(monkeypatch)


class Served(W.World):
    """.. with a scheduler around it: its idle steps, a prompt by a pass or by recorded rounds, an answer's rounds. A switch opens in one step of the driver, its record goes out in the next one."""

    def __init__(self, mp, **kw):
        super().__init__(mp, W.KS, W.E_, np.tile(np.arange(W.E_, 0, -1, dtype=np.float64), (W.L_, 1)), **kw)
        d, bx = self.d, self.bx
        self.open, self.door, self.steps, self.waited = False, False, 0, 0
        mp.setattr(SC, "_prefill_chain_open", lambda: self.open)
        mp.setitem(GW.BESIDE, "s", None)
        mp.setitem(GW.BESIDE, "over_at", None)
        mp.setattr(GW, "tick_beside", lambda: True)
        d._door, d._commit_due, d._commit_part = (lambda: self.door), (lambda *a, **k: True), self._record
        d._advance = self._step
        d.jobs_done, d.host = 0, NS(next_layer=0, round_no=1, lanes=None)
        mp.setattr(SC, "_INSTALLED", d)
        bx.prefill_xchg = True
        bx._settle_pass = self._settle
        bx._wake_soon = lambda *a: None

    def _settle(self):
        self.waited += 1

    def _step(self):
        self.steps += 1
        time.sleep(0.001)
        for p in self.peers:
            p.poll()
        D._advance(self.d)
        for p in self.peers:
            p.poll()
        self.check()

    def _record(self):
        d = self.d
        job, T, S, R = d.job, self.tables.tier_of, self.tables.slot_of, self.tables.cpu_row
        for l, e, t, s, r in np.asarray(job.ring_cells, np.int64).tolist():
            T[l][e], S[l][e], R[l][e] = t, s, r
        for own in (False, True):
            for l, e, st, sa, dt, da in job.moves:
                row = int(da) if own and int(dt) == C else int(sa) if not own and int(st) == C else -1
                if row >= 0:
                    d.holder.setdefault(int(l), {})[row] = int(e)
        d.job, d.state = None, d.IDLE
        d.jobs_done += 1

    # -- the scheduler
    def look(self, busy=False):
        """One iteration of the scheduler without an answer: ``scheduler_idle_tick`` with an event pending. -> steps the driver took."""
        n, d = self.steps, self.d
        d._idle, d._s2, d._dev_busy = True, True, busy
        try:
            if not busy or not d.edit_ahead():
                D._advance_chain(d)
        finally:
            d._idle = d._s2 = d._dev_busy = False
        return self.steps - n

    def a_pass(self):
        """A pass launched block by block, as the runtime begins one (``CascadeSwapDriver.tick``)."""
        d, d._replay_tick = self.d, False
        D._advance_pass(d)
        for p in self.peers:
            p.poll()
        self.check()

    def a_round(self, R, reading=None, first=False):
        """A recorded round: what stands behind its launch (``FormhpGraphRuntime.after_replay``). ``reading`` = s it takes, for one that reads a prompt; ``first``: the prompt's first one."""
        d = self.d
        if first:
            GW.reading_begins()
        with GW.takes(reading):
            d._replay_tick, GW.LATE["tick"] = True, True
            try:
                d._advance()
            finally:
                d._replay_tick, GW.LATE["tick"] = False, False
            PM.feed(self.ex, np.asarray(R, np.float64), self.L, self.E, None)
            GW.FormhpGraphRuntime._after_launch_scan(NS(rt=NS(round_after_launch=self.bx.after_launch, lanes=None)))
        for p in self.peers:
            p.poll()
        GW.BESIDE["round"] = True
        try:
            self.bx.late_switch(time.monotonic(), 0.05, None, *(() if reading is None else (time.monotonic() + 0.05,)))
        finally:
            GW.BESIDE["round"] = False
        self.check()


def _hot(w, rng, topic):
    w.ex.heat += 1e-6
    return W._lookups(rng, topic)


def _served(monkeypatch, topic=np.arange(24, 44), rounds=6):
    """An answer has just ended whose experts lie in RAM for the most part: much is due everywhere."""
    w, rng = Served(monkeypatch), np.random.default_rng(1)
    for _ in range(rounds):
        w.a_round(_hot(w, rng, topic))
    return w, rng


def _n(k):
    return int(BX.STATS.get(k, 0))


def test_the_switch_turns_all_of_it_back(monkeypatch):
    """``FLLIPER_FORMHP_PROMPTS_BESIDE`` = 0, also in a running server (the switch file writes the environment): the open prompt's flag decides, the chain goes on whoever waits, one step in front of a pass."""
    from flliper.srt import formhp_pf2b_switches as SW

    assert "FLLIPER_FORMHP_PROMPTS_BESIDE" in SW.NAMES and GW.prompts_beside_on()
    monkeypatch.setenv("FLLIPER_FORMHP_PROMPTS_BESIDE", "0")
    w, rng = _served(monkeypatch)
    w.open, w.door = True, True
    s0 = _n("xchg_scans")
    for _ in range(3):
        w.ex.heat += 1e-6
        w.look()
    assert _n("xchg_scans") >= s0 + 3 and not _n("prefill_scans_left") and not _n("front_scans") and not _n("gap_scans") and w.waited >= 3
    assert not D._pass_begins(w.d) and not D._somebody_waits(w.d)
    l0, w.d._replay_tick = _n("late_switches"), True
    assert w.bx._in_prefill()
    w.d._replay_tick = False
    w.a_round(_hot(w, rng, np.arange(0, 20)), 0.05)
    assert _n("late_switches") == l0
    with GW.takes(0.28):
        assert w.bx.RAM_A_ROUND == 72
    GW.BESIDE["over_at"], GW.LATE["t"] = time.monotonic() + 1.0, 1.0
    assert GW.look_reading() == 0
    monkeypatch.setenv("FLLIPER_FORMHP_PROMPTS_BESIDE", "1")
    w.bx.starts_take, w.bx.front_due = True, False
    assert D._pass_begins(w.d) and D._somebody_waits(w.d)


# ------------------------------------------------------------------------------------------------------------------- beside the rounds that read a prompt
def test_beside_a_round_that_reads_a_prompt_the_exchange_does_what_it_does_beside_an_answers(monkeypatch):
    """MUTANT (the flag of the open prompt decides, as before): the tick waits for the round it has just launched, the scan behind the launch and the late look do nothing, and the 5090 takes no part."""
    seen = []
    for reading in (None, 0.05):
        with monkeypatch.context() as mp:
            w, rng = Served(mp), np.random.default_rng(1)
            w.open = reading is not None
            s0, l0, on = _n("xchg_scans"), _n("late_switches"), (np.asarray(w.tables.tier_of) == H).copy()
            for _ in range(24):
                w.a_round(_hot(w, rng, np.arange(24, 44)), reading)
            seen.append((np.asarray(w.tables.tier_of).copy(), _n("xchg_scans") - s0, _n("late_switches") - l0, w.waited))
            assert ((np.asarray(w.tables.tier_of) == H) & ~on).any()
    assert np.array_equal(seen[0][0], seen[1][0]) and seen[0][1:] == seen[1][1:] and seen[1][3] == 0 and seen[1][2] > 0


def test_the_runtime_says_when_the_exchange_stands_beside_a_round(monkeypatch):
    """Its scan behind the launch and its late look, and nothing else: a pass that follows is a pass again, also behind an error. MUTANT (the flag stays up): the experts of a pass's own rows would switch under it."""
    monkeypatch.setitem(GW.BESIDE, "round", False)
    seen = []

    def scan():
        seen.append(GW.BESIDE["round"])
        if len(seen) == 2:
            raise RuntimeError("no scan")

    run = NS(rt=NS(round_after_launch=scan, lanes=None))
    GW.FormhpGraphRuntime._after_launch_scan(run)
    with pytest.raises(RuntimeError):
        GW.FormhpGraphRuntime._after_launch_scan(run)
    assert seen == [True, True] and GW.BESIDE["round"] is False
    monkeypatch.setattr(SC, "_INSTALLED", NS(late_switch=lambda t, left: seen.append(GW.BESIDE["round"]) or 1))
    GW.LATE["t"] = 1.0
    assert GW.late_switch(0.01) == 1 and seen[-1] is True and GW.BESIDE["round"] is False
    w = Served(monkeypatch)
    w.open = True
    assert w.bx._in_prefill()
    for flag in ("_replay_tick", "_run_tick"):
        setattr(w.d, flag, True)
        assert not w.bx._in_prefill()
        setattr(w.d, flag, False)
    assert w.bx._in_prefill()


def test_whoever_waits_for_a_round_that_reads_a_prompt_looks_once_and_knows_how_long_it_runs(monkeypatch):
    monkeypatch.setitem(GW.BESIDE, "over_at", None)
    monkeypatch.setitem(GW.BESIDE, "s", None)
    asked = []
    monkeypatch.setattr(SC, "_INSTALLED", NS(late_switch=lambda t, left, *reading: asked.append((t, left, *reading)) or 3))
    for s in (0.075, None):                                      # (an answer's round says nothing: it has its own look)
        with GW.takes(s):
            GW._round_out()                                      # (.. says after_replay, see below)
        GW.LATE["t"] = 5.0
        assert GW.look_reading() == (3 if s else 0) and GW.look_reading() == 0
    assert len(asked) == 1 and asked[0][0] == 5.0 and 0.05 < asked[0][1] <= 0.075 and asked[0][2] is True and GW.BESIDE["s"] is None
    import inspect

    launched = inspect.getsource(GW.FormhpGraphRuntime.after_replay)
    assert launched.index("_round_out()") < launched.index("self._round_start(")


class On:
    """A stream's context of the scheduler's: which one the thread stands on."""

    def __init__(self, at, name):
        self.at, self.name = at, name

    def __enter__(self):
        self.at.append(self.name)

    def __exit__(self, *_exc):
        self.at.pop()


def test_the_scheduler_looks_in_front_of_a_prompts_first_token_and_on_the_rounds_stream(monkeypatch):
    """Behind everything that hangs on the round (the sampler among it), and only where this thread waits next. MUTANTS (nobody looks: what the last round's scan has loaded costs the next prompt three steps; it looks where it
    stands, on the scheduler's stream: the table is edited under the round that still reads it; the time of a prompt nobody looked at stays: the next pass looks by it)."""
    from flliper.srt import formhp_prefill_first as PFF

    at, looks, r = ["the scheduler's"], [], NS()
    monkeypatch.setattr(GW, "look_reading", lambda: looks.append(at[-1]) or 0)
    monkeypatch.setattr(PFF, "_raw_on", lambda name: True)
    batch = lambda extend=True, goes_on=None: NS(forward_mode=NS(is_extend=lambda: extend), reqs=[r], chunked_req=goes_on)      # noqa: E731
    solo, now, later = NS(_formhp_solo=True, chunked_req=None, forward_stream_ctx=On(at, "the rounds'")), NS(delay_sample_func=None), NS(delay_sample_func=print)
    monkeypatch.setitem(GW.BESIDE, "over_at", 5.0)
    assert PFF.first_token_at_once(solo, batch(), now) is True and looks == ["the rounds'"] and at == ["the scheduler's"] and GW.BESIDE["over_at"] is None
    assert PFF.first_token_at_once(solo, batch(), now) is True and len(looks) == 1                       # (a pass: no round has said how long it takes)
    for sched, b, res in ((solo, batch(extend=False), now), (solo, batch(goes_on=r), now), (solo, batch(), later), (NS(_formhp_solo=False), batch(), now), (solo, None, now)):
        GW.BESIDE["over_at"] = 5.0
        assert PFF.first_token_at_once(sched, b, res) is False and GW.BESIDE["over_at"] is None
    GW.BESIDE["over_at"] = 5.0
    assert PFF.first_token_at_once(NS(_formhp_solo=True, chunked_req=None), batch(), now) is True        # (no stream of the rounds known: nobody looks)
    assert len(looks) == 1 and GW.BESIDE["over_at"] is None


def test_no_record_goes_out_on_another_stream_than_the_rounds(monkeypatch):
    """MUTANT (it goes out where the thread stands): the edit of the table overtakes the round that is out. The job stays open, the next tick sends it. Which stream the round runs on its launch says, whatever stream the
    scheduler has for that (without the overlap everything runs on one)."""
    w, rng = _served(monkeypatch)
    d, sent, at = w.d, [], [7]
    d._commit, d._bg_finished, d.host.replay_done_event = (lambda: sent.append(1)), (lambda: True), None
    d.job, d.state, d.forward_stream = NS(bufswap=True), d.STAGING_UP, NS(cuda_stream=9)
    monkeypatch.setitem(GW.BESIDE, "stream", None)
    monkeypatch.setattr(GW.torch.cuda, "current_stream", lambda dev=None: NS(cuda_stream=at[0]))
    for card, stands, says in ((True, 9, "another stream"), (True, 7, "refused"), (False, 9, "refused")):      # ("refused": it was tried, and this stand-in sends nothing)
        monkeypatch.setattr(GW.torch.cuda, "is_initialized", lambda c=card: c)
        at[0], n = 7, len(sent)
        GW._round_out()
        at[0] = stands
        assert d._late_record(None) == says and len(sent) - n == (says == "refused") and d.state == d.STAGING_UP


# ------------------------------------------------------------------------------------------------------------------- the look at the end of such a round
def _waiting(monkeypatch, moves=40):
    w = Served(monkeypatch)
    f = object.__new__(BX._Flight)
    f.__dict__.update(gid=1, moves=[(0, e, W.V1, 0, W.P1, 0) for e in range(moves)], loads=[], t0=0.0, rows=[], batch=None, p2p_book=[], t_copy=0.0, t_ready=0.0, copies=[], late=False)
    w.bx.flights = [f]
    return w, f


def test_the_look_waits_for_the_loads_until_the_record_has_to_go_out(monkeypatch):
    """MUTANTS (the part of a usual round: 12 ms; no time left for the switch): what lands later costs the next prompt three steps; the record misses its round."""
    w, f = _waiting(monkeypatch)
    monkeypatch.setattr(BX.BufSwapHost, "_state", lambda self, x: "wait")
    each = w.bx.LATE_EACH_S * (w.bx.LATE_SET + 40)
    for over, last in ((0.080, None), (0.080, 1e-4)):
        if last is not None:
            w.bx._late_each = [last, 1e-5]                        # (the dearest of the last ones: 14 ms for these)
            each = last * (w.bx.LATE_SET + 40)
        t0 = time.monotonic()
        assert w.bx.late_switch(t0, 0.03, None, t0 + over) == 0
        took = time.monotonic() - t0
        assert over - SC.LATE_RECORD_GAP_S - each - 0.001 <= took <= over - each + 0.004, (took, each)
    t0 = time.monotonic()
    assert w.bx.late_switch(t0, 0.03) == 0 and time.monotonic() - t0 < 0.025        # an answer's round, as before
    monkeypatch.setattr(BX.BufSwapHost, "_state", lambda self, x: "ready")
    monkeypatch.setattr(w.bx, "switch", lambda *a: 1 // 0)        # (the scan took as long as the round: no record can go out in time, nobody begins one while the prompt's token waits)
    t0, n = time.monotonic(), _n("late_reading_over")
    assert w.bx.late_switch(t0, 0.03, None, t0 + each) == 0 and time.monotonic() - t0 < 0.005 and _n("late_reading_over") == n + 1


class Ends:
    """A round's end event: over ``s`` from now."""

    def __init__(self, s):
        self.at = time.monotonic() + s

    def query(self):
        return time.monotonic() >= self.at


def test_a_round_that_ends_sooner_than_it_was_said_to_is_not_waited_for(monkeypatch):
    """MUTANT (only the said time ends the waiting): the card is through, the prompt's token is there, and this thread waits on; then it switches as well, and the token waits for that."""
    w, _f = _waiting(monkeypatch)
    monkeypatch.setattr(BX.BufSwapHost, "_state", lambda self, x: "wait")
    monkeypatch.setattr(w.bx, "switch", lambda *a: 1 // 0)
    w.d.host.replay_done_event, t0, n = Ends(0.015), time.monotonic(), _n("late_reading_over")
    assert w.bx.late_switch(t0, 0.03, None, t0 + 0.5) == 0
    assert 0.014 < time.monotonic() - t0 < 0.045 and _n("late_reading_over") == n + 1
    monkeypatch.setattr(BX.BufSwapHost, "_state", lambda self, x: "ready")                              # all there, but too late: the next step of the scheduler switches them
    assert w.bx.late_switch(time.monotonic(), 0.03, None, time.monotonic() + 0.5) == 0


def test_the_cards_own_count_says_when_such_a_round_ends(monkeypatch):
    """40 layers, one every ms: it is over 40 ms from now, and 100 were said. MUTANT (the count of a round before stands for this one's): it says nothing, and the round's end comes first."""
    w, _f = _waiting(monkeypatch)
    monkeypatch.setattr(BX.BufSwapHost, "_state", lambda self, x: "wait")
    for before in (None, (time.perf_counter() - 1.0, 330, 40, None, 0.0)):                                # (the scan of this round did not count it; the last count is of two rounds ago)
        t0 = time.monotonic()
        w.d.host.cpu_tier = NS(layers_per_round=40, door=NS(req=lambda t=t0: 400 + int((time.monotonic() - t) * 1e3)))
        w.d.host.replay_done_event, w.bx._late_each, w.bx._seen = Ends(0.040), [1e-5], before
        assert w.bx.late_switch(t0, 0.03, None, t0 + 0.1) == 0
        took = time.monotonic() - t0
        assert 0.020 < took < 0.040 and not w.d.host.replay_done_event.query(), took                     # (time for the record is left: it may still go out)


def test_a_look_that_finds_everything_there_does_not_wait_and_remembers_what_it_took(monkeypatch):
    w, rng = _served(monkeypatch)
    w.bx.__dict__.pop("_late_each", None)
    w.a_round(_hot(w, rng, np.arange(0, 20)), 0.05)
    took = w.bx.__dict__.get("_late_each")
    assert took and len(took) == 1 and 0 < took[0] < 0.01 and _n("late_reading") >= 1
    for _ in range(12):
        w.a_round(_hot(w, rng, np.arange(24, 44)), 0.05)
    assert len(w.bx._late_each) <= w.bx.LATE_LAST


def test_the_time_behind_such_a_scan_says_nothing_about_an_answers(monkeypatch):
    w, _f = _waiting(monkeypatch)
    monkeypatch.setattr(BX.BufSwapHost, "_state", lambda self, x: "wait")
    now = time.monotonic()
    for over, kept in ((now - 1.0, None), (None, 0.0)):
        w.bx._scan_over = 0.0
        w.bx.late_switch(now - 1.0, 0.03, None, over)
        assert w.bx._scan_over == kept


# ------------------------------------------------------------------------------------------------------------------- in front of a prompt
def test_in_front_of_a_prompt_there_is_one_scan_and_no_switch_is_left_open(monkeypatch):
    """MUTANTS (the chain goes on: switch, scan, switch .. up to 16 steps, and nothing computes meanwhile; it ends behind any step: an open switch goes out behind the prompt's launch, for the round after it)."""
    for behind in ("nothing open", "a switch open"):
        with monkeypatch.context() as mp:
            w, rng = _served(mp)
            if behind == "a switch open":
                w._step()
            w.open, s0, f0 = True, _n("xchg_scans"), _n("front_scans")
            assert w.look() <= 5 and w.d.job is None and w.d.state == w.d.IDLE and _n("xchg_scans") == s0 + 1 and _n("front_scans") == f0 + 1
            for _ in range(3):
                assert w.look() <= 3 and w.d.job is None and _n("xchg_scans") == s0 + 1
            assert _n("prefill_scans_left") >= 3
            w.a_round(_hot(w, rng, np.arange(0, 20)), 0.05, first=True)
            assert _n("xchg_scans") == s0 + 2
            w.look()
            assert _n("front_scans") == f0 + 2                   # (the next prompt has its own)
            w.open = False
            w.a_round(_hot(w, rng, np.arange(0, 20)))
            assert w.look() > 1                                  # (nobody waits: it goes on by itself, as before)


def test_the_scan_in_front_of_a_prompt_finds_the_rows_of_who_has_just_switched(monkeypatch):
    """Whoever has landed, their record, the cards' answers, then the scan. MUTANTS (the scan in the switch's own step: the rows it frees are nobody's yet; a second switch of who lands meanwhile: the scan never comes)."""
    w, rng = _served(monkeypatch)
    for p in w.peers:
        p.poll()
    w.a_round(_hot(w, rng, np.arange(24, 44)))
    if not w.bx.landed():
        w._step()
    order, scan, rec, sw, ask = [], w.bx.exchange_now, w._record, w.bx.switch, w.d._answered_soon
    monkeypatch.setattr(w.bx, "exchange_now", lambda: (order.append("scan"), scan())[1])
    monkeypatch.setattr(w.bx, "switch", lambda f, *a: (order.append("switch") if f else None, sw(f, *a))[1])
    monkeypatch.setattr(w.d, "_answered_soon", lambda: (order.append("answers"), ask())[1], raising=False)
    w.d._commit_part = lambda: (order.append("record"), rec())
    w.open = True
    w.look()
    assert order[-2:] == ["answers", "scan"] and order.count("scan") == 1 and order.count("switch") <= 1 and (order[:2] == ["switch", "record"] or "switch" not in order), order
    for p in w.peers:
        p.poll()
    del order[:]
    w.look()
    assert "scan" not in order and w.d.job is None, order


def test_who_lands_while_a_prompt_is_prepared_is_there_for_its_first_round(monkeypatch):
    """MUTANTS (nobody switches in front of it: he waits for the round after it, and his row is taken as long; the scan is made there, too: it has to run beside the round)."""
    w, rng = _served(monkeypatch)
    w.open = True
    w.look()
    for p in w.peers:
        p.poll()
    assert w.bx.landed()                                         # (the front scan's loads: the prompt has been prepared meanwhile)
    m0, s0, l0 = _n("switched_moves"), _n("xchg_scans"), []
    monkeypatch.setattr(w.bx, "after_launch", lambda: l0.append(1))
    w.d._replay_tick = False
    GW.reading_begins()
    assert _n("switched_moves") > m0 and _n("xchg_scans") == s0 and w.d.job is None and w.d.state == w.d.IDLE and not w.bx.landed()
    assert w.d._replay_tick is False and w.d._pass_start is False and w.bx.front_due and w.bx.starts_take
    n = w.steps
    GW.reading_begins()
    assert w.steps == n                                          # nobody has landed: not a step
    w.d.host.next_layer = 3
    monkeypatch.setattr(w.bx, "landed", lambda: True)
    GW.reading_begins()                                          # in the middle of a round no table is touched
    w.d.host.next_layer, w.bx.prefill_xchg = 0, False
    GW.reading_begins()
    monkeypatch.setenv("FLLIPER_FORMHP_PROMPTS_BESIDE", "0")
    w.bx.prefill_xchg = True
    GW.reading_begins()
    assert w.steps == n
    monkeypatch.setattr(SC, "_INSTALLED", None)
    monkeypatch.delenv("FLLIPER_FORMHP_PROMPTS_BESIDE")
    GW.reading_begins()


def test_an_error_there_ends_the_exchange_by_name_as_at_every_boundary(monkeypatch):
    w, _rng = _served(monkeypatch)
    w.open, said = True, []
    w.look()
    for p in w.peers:
        p.poll()
    w.d._disable, w.d._advance = said.append, lambda: 1 // 0
    GW.reading_begins()
    assert len(said) == 1 and isinstance(said[0], ZeroDivisionError) and w.d._pass_start is False and w.d._replay_tick is False


def test_an_error_of_the_job_alone_drops_the_job_and_the_exchange_goes_on(monkeypatch):
    """As in ``tick``. MUTANT (every error ends it): one bad scale, and nobody changes places any more."""
    w, _rng = _served(monkeypatch)
    w.look()
    for p in w.peers:
        p.poll()
    did, ended = [], []
    for name, n in (("_down_source_check", 1), ("_nonfinite_drop", True), ("_down_gate_diag", 1), ("_lane_drop", True)):
        monkeypatch.setattr(D, name, lambda self, *a, k=name, r=n, **kw: did.append(k) or r)
    w.d._disable = ended.append
    monkeypatch.setattr(w.bx, "landed", lambda: True)
    for error, does in ((SC.ScaleNonfiniteError("zero"), ["_down_source_check", "_nonfinite_drop", "_down_gate_diag"]), (SC.LaneRefusedError("no"), ["_lane_drop"])):
        def fails():
            w.d.job, w.d.state = NS(), w.d.STAGING_UP
            raise error

        w.d.job, w.d.state, w.d._advance = None, w.d.IDLE, fails
        del did[:]
        GW.reading_begins()
        assert did == does and not ended
    monkeypatch.setattr(D, "_lane_drop", lambda self, exc: False)
    w.d.job, w.d.state = None, w.d.IDLE
    GW.reading_begins()
    assert len(ended) == 1


def test_a_scan_nobody_takes_is_made_by_a_later_look(monkeypatch):
    """The prompt is not admitted, or its pieces go through the pipeline: no round and no pass takes the scan. MUTANT (left for good): the exchange stands still as long as the prompt waits."""
    w, _rng = _served(monkeypatch)
    w.open = True
    w.look()                                                     # (the one in front of the prompt)
    s0, looks = _n("xchg_scans"), 0
    while _n("xchg_scans") == s0:
        w.look()
        looks += 1
        assert looks <= w.bx.LOOKS_LEFT + 2
    assert looks > 1 and _n("prefill_scans_taken_back") == 1 and not w.bx.starts_take
    s1 = _n("xchg_scans")
    for _ in range(3):
        w.ex.heat += 1e-6
        w.look()
    assert _n("xchg_scans") >= s1 + 3                            # from then on every look scans, as before
    w.a_pass()
    assert w.bx.starts_take


def test_the_last_prompt_still_computes_and_the_next_one_waits(monkeypatch):
    """Nobody waits for the card in between (MUTANT: the thread stood until the last prompt was over), and what is left is not counted as left behind."""
    w, _rng = _served(monkeypatch)
    w.a_pass()
    w.open, w.waited, w.d.state = True, 0, w.d.IDLE
    w.d.job, w.bx.switched = None, []
    for _ in range(3 * w.bx.LOOKS_LEFT):
        w.look(busy=True)
    assert w.waited == 0 and _n("prefill_busy_looks") == 3 * w.bx.LOOKS_LEFT and w.bx._scan_left == 0 and w.bx.starts_take and w.bx.front_due


def test_a_request_at_the_door_ends_the_chain_and_a_prompt_that_waits_for_a_switch_does_not(monkeypatch):
    steps = {}
    for case in ("nobody", "at the door", "it cannot say", "in line", "a pass through all cards"):
        with monkeypatch.context() as mp:
            w, _rng = _served(mp)
            w.door = case != "nobody"
            if case == "it cannot say":
                w.d._door = lambda: 1 // 0
            if case == "in line":
                w.d.in_line = [lambda: False]
            if case == "a pass through all cards":
                w.bx.pf2b_hold = "a prompt through all cards"
                assert not D._somebody_waits(w.d)
                continue
            steps[case] = w.look()
    assert steps["at the door"] < steps["nobody"] and steps["it cannot say"] == steps["in line"] == steps["nobody"], steps


def test_the_scheduler_gives_its_door(monkeypatch):
    door = lambda: False                                         # noqa: E731
    d = NS(__dict__={}, executor=NS(tuner=None), settings=NS(seed_round_s=0.03), idle_tick=lambda **kw: False)
    monkeypatch.setattr(SC, "_INSTALLED", d)
    monkeypatch.setattr(SC, "note_full_idle", lambda *a: None)
    monkeypatch.setattr(SC, "note_prompt_state", lambda *a: None)
    monkeypatch.setattr(SC, "_forward_in_flight", lambda s: False)
    monkeypatch.setitem(SC._EVENTS, "armed", False)
    SC.scheduler_idle_tick(NS(running_batch=None, request_receiver=NS(control_message_pending=door)))
    assert d._door is door
    SC.scheduler_idle_tick(NS(running_batch=None))
    assert d._door is None


# ------------------------------------------------------------------------------------------------------------------- in front of a pass
def test_in_front_of_a_pass_all_that_landed_is_switched_and_then_one_scan_fills_what_is_free(monkeypatch):
    """MUTANT (one step, as before): the switch opened in it goes out behind the pass, and its rows are nobody's for as long."""
    w, rng = _served(monkeypatch)
    w.open = True
    s0, m0 = _n("xchg_scans"), _n("switched_moves")
    order = []
    scan, rec = w.bx.exchange_now, w._record
    monkeypatch.setattr(w.bx, "exchange_now", lambda: (order.append("scan"), scan())[1])
    w.d._commit_part = lambda: (order.append("record"), rec())
    w.a_pass()
    assert order[-1] == "scan" and order.count("scan") == 1 and _n("xchg_scans") == s0 + 1
    assert w.d.job is None and w.d.state == w.d.IDLE and w.waited >= 1
    for _ in range(4):
        w.open = False
        w.look()
        w.open = True
        w.a_pass()
    assert _n("switched_moves") > m0


def test_a_scan_that_fails_there_is_named_and_the_exchange_goes_on(monkeypatch, caplog):
    """MUTANT (its error reaches the driver): one failed scan ends the exchange for good."""
    w, _rng = _served(monkeypatch)
    w.open = True
    monkeypatch.setattr(w.bx, "exchange_now", lambda: 1 // 0)
    n0 = w.d.skips.get("bufswap_errors", 0)
    with caplog.at_level("WARNING"):
        D._advance_pass(w.d)
    assert w.d.disabled is None and w.d.skips["bufswap_errors"] == n0 + 1 and "in front of a pass failed" in caplog.text and w.d._pass_start is False


def test_a_scan_in_front_of_a_pass_orders_what_fits_beside_the_shortest_of_the_last_ones(monkeypatch):
    w, _rng = _served(monkeypatch)
    w.open, seen = True, []
    monkeypatch.setattr(w.bx, "pass_scan", lambda: seen.append(GW.BESIDE["s"]))
    D._advance_pass(w.d)
    for took in (0.3, 0.14, 0.2):
        w.d._pass_at = time.monotonic() - took
        w.look()
        assert w.d._pass_at is None
        D._advance_pass(w.d)
    assert seen[0] is None and [round(s, 2) for s in seen[1:]] == [0.3, 0.14, 0.14] and GW.BESIDE["s"] is None
    w.d._pass_at, n = time.monotonic() - 0.01, len(w.d._pass_took)
    w.look(busy=True)                                            # (the card is still at it: that is not how long it took)
    assert len(w.d._pass_took) == n and w.d._pass_at is not None


def test_the_scan_in_front_of_a_pass_waits_for_the_cards_answers_but_not_for_long(monkeypatch):
    """MUTANT (nobody waits): what the last record has freed is nobody's yet, and the pass's one scan finds a third of the rows."""
    w, _rng = _served(monkeypatch)
    w.open, seen, asked = True, [], []
    monkeypatch.setattr(w.bx, "pass_scan", lambda: seen.append(len(asked)))
    for answers_after, waits in ((5, True), (10 ** 9, False)):
        del asked[:]
        w.d.control.acked_nowait = lambda n=answers_after: (asked.append(1), len(asked) > n)[1]
        t0 = time.monotonic()
        assert w.d._answered_soon() is waits and time.monotonic() - t0 < SC.ANSWER_S + 0.02
        assert len(asked) == 6 if waits else time.monotonic() - t0 >= SC.ANSWER_S
    del asked[:]
    w.d.control.acked_nowait = lambda: (asked.append(1), len(asked) > 3)[1]
    D._advance_pass(w.d)
    assert seen[-1] >= 4


# ------------------------------------------------------------------------------------------------------------------- how much a scan orders, and the gap behind an answer
def test_a_scan_orders_as_much_as_fits_beside_what_runs(monkeypatch):
    bx = object.__new__(BX.BufSwapHost)
    monkeypatch.setitem(GW.BESIDE, "s", None)
    assert (GW.times(16), bx.RAM_A_ROUND, GW.every_layer()) == (16, 72, False)
    for s, orders in ((0.010, (16, 72, False)), (0.035, (16, 72, False)), (0.0701, (32, 144, True)), (0.2801, (128, 576, True))):
        with GW.takes(s):
            assert (GW.times(16), bx.RAM_A_ROUND, GW.every_layer()) == orders, s
    assert GW.BESIDE["s"] is None
    monkeypatch.setattr(BX.BufSwapHost, "RAM_A_USUAL_ROUND", 3)
    n = {}
    for s in (None, 0.105):
        with monkeypatch.context() as mp:
            w, rng = _served(mp, rounds=1)
            r0 = _n("ram_promotes")
            w.a_round(_hot(w, rng, np.arange(24, 44)), s)
            n[s] = _n("ram_promotes") - r0
    assert n[None] <= 3 + 4 and n[None] < n[0.105] <= 9 + 4, n   # (a layer that has begun is finished: up to four cards more)


def test_beside_a_long_round_the_pairs_of_the_v100s_are_looked_for_in_every_layer(monkeypatch):
    """MUTANT (every other layer, as beside a usual round): there is one scan a prompt, and the V100s keep what belongs on a 3080."""
    from flliper.srt.layers.moe import formhp_heat_order as HO

    looked = []
    monkeypatch.setattr(HO, "straight_pairs", lambda score, T, *a, **k: looked.append(len(T)) or [])
    L = 6
    T, SL = np.tile(np.repeat([H, W.P1, W.V1], 4), (L, 1)), np.tile(np.arange(12), (L, 1))
    bx = NS(_order_n=0, _host_wants=None)
    call = lambda: HO.direct(bx, np.ones((L, 12)), 0.1, T, SL, np.ones((L, 12), bool), codes=[H, W.P1, W.V1], us=[0, 1, 2], tiers=[H, W.P1, W.V1], v100={W.V1}, ways={(W.V1, W.P1)},      # noqa: E731
                             open_=np.ones((L, 3), bool), wanted=np.zeros((L, 3), bool), res={}, launch=None, cr=T, STATS={})
    for s, layers in ((None, L // 2), (0.03, L // 2), (0.08, L)):
        with GW.takes(s):
            call()
        assert looked[-1] == layers, s


def test_the_gap_behind_an_answer_is_used_once_for_every_switch(monkeypatch):
    """Nothing computes, nobody asks yet: what the last switch has freed is filled at once. MUTANTS (as before: no scan for 0.4 s behind a round; without the count: a scan every step for as long as nobody comes)."""
    w, _rng = _served(monkeypatch)
    s0, g0 = _n("xchg_scans"), _n("gap_scans")
    w.look()
    assert _n("gap_scans") > g0 and _n("xchg_scans") > s0
    for _ in range(40):
        w.look()
    done = _n("gap_scans")
    w.look(), w.look()
    assert _n("gap_scans") == done                               # nothing has changed: nobody looks again
    w2, _rng = _served(monkeypatch)
    w2.door, g1 = True, _n("gap_scans")
    w2.look()
    assert _n("gap_scans") == g1


def test_the_gap_waits_for_the_cards_answers(monkeypatch):
    w, _rng = _served(monkeypatch)
    w.d.control.acked_nowait = lambda: False
    g0 = _n("gap_scans")
    w.look()
    assert _n("gap_scans") == g0
    w.d.control.acked_nowait = lambda: True
    w.look()
    assert _n("gap_scans") == g0 + 1


# ------------------------------------------------------------------------------------------------------------------- all of it
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_whatever_comes_every_row_holds_its_expert_and_a_new_topic_comes_onto_the_cards(monkeypatch, seed):
    """Answers, prompts by passes and by rounds, one behind the other, waiting in line or with time between them; all rows are read behind every step (:meth:`World.check`)."""
    w, rng = Served(monkeypatch), np.random.default_rng(seed)
    topics = [np.arange(24, 44), np.arange(0, 20), np.arange(12, 32)]
    for i in range(60):
        topic = topics[(i // 20) % 3]
        kind = rng.integers(0, 4)
        w.open, w.door = bool(kind), bool(rng.integers(0, 2))
        for _ in range(int(rng.integers(1, 3))):
            w.look(busy=bool(rng.integers(0, 4) == 0))
        w.ex.heat += 1e-6
        if kind == 1:
            w.a_pass()
        else:
            for k in range(int(rng.integers(1, 4))):
                w.a_round(_hot(w, rng, topic), None if kind == 0 else 0.05, first=bool(kind) and k == 0)
        w.open, w.door = False, False
    for _ in range(6):
        w.a_round(_hot(w, rng, topic))
        w.look()
    T = np.asarray(w.tables.tier_of)
    assert (T[:, topic] == C).mean() < 0.35 and not _n("failed_groups") and not w.d.skips.get("bufswap_errors"), (w.bx.line(), w.d.skips)
