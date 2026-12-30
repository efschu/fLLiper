# SPDX-License-Identifier: Apache-2.0
"""A request that comes while the C++ engine decodes somebody else's answer (formhp_round_run_sched), where the memory of a seat follows the requests (formhp_seats, formhp_seat_pages). CPU only: the real loop beside a RUN, the
real seats over the real pools, an engine that counts rounds.

While a RUN goes on the scheduler makes no turns: 256 rounds, more than three seconds. A server with one seat open and taken counted as full, and whoever came waited for the RUN's end when the one before him had just ended: his
seat had gone, the RUN had begun meanwhile, and until a turn read that no other was made. A RUN's end costs whoever decodes two to four rounds, so it ends once for each who comes, and for nothing else.

The other models of Form B have no such RUNs today (their drafts come from another worker); their seats are held to the same."""
from __future__ import annotations

import os
import random
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest

import test_ml5_pool_in_one_piece_1228 as ML5
import test_qwen_seats_one_by_one_1228 as ONE
from flliper.srt import formhp_seat_pages as SP
from flliper.srt import formhp_seats as FS
from flliper.srt.speculative import formhp_round_run_sched as rs
from flliper.test.ci.ci_register import register_cpu_ci
from test_formhp_seats_dyn_1109 import _clean as _seats_clean  # noqa: F401 (the autouse fixture)
from test_ml5_pool_in_one_piece_1228 import _clean as _pages_clean  # noqa: F401 (the autouse fixture)

register_cpu_ci(est_time=60, suite="base-a-test-cpu")
ROUND_S, GRANT, PAGES = 0.014, 256, 2                                   # a round; how many a RUN may make; so many rounds the page thread takes for a job
SOON = 8                                                                # rounds until whoever came sits: his pages, and the round that runs when they stand


class Engine:
    """One round at every turn of the loop beside it; the RUN ends behind the round that runs when it is asked to, or when it has made its rounds."""

    def __init__(self, loop):
        self.loop, self.fallbacks, self.consumed, self.comps = loop, {}, types.SimpleNamespace(value=0), []
        self.gate = types.SimpleNamespace(gen=0, len_retired=0)
        self.asked = None

    def start(self, pid, first_round, grant=0, hold_prev=0):
        return True

    def request(self, event):
        self.asked = self.asked or event

    def retire(self, i):
        pass

    def paused_round(self):
        return None

    def step(self):
        end = self.asked or self.consumed.value >= GRANT                # (asked while the round before this one ran)
        self.consumed.value += 1
        self.loop.st.rounds += 1
        self.loop.time_passes()
        return types.SimpleNamespace(status="declined", why=self.asked or "grant", events=[self.asked] if self.asked else [], error=None, next_round=self.consumed.value + 1) if end else None


class Loop:
    """The scheduler's event loop: beside a RUN ``loop_step`` alone, behind its end a turn and the next RUN. Its rows are ``self.running``."""

    def __init__(self, monkeypatch):
        self.t, self.n, self.turns, self.recv, self.busy = 1000.0, 0, 0, 0, 0
        clock = types.SimpleNamespace(monotonic=lambda: self.t, monotonic_ns=lambda: int(self.t * 1e9), perf_counter=lambda: self.t, perf_counter_ns=lambda: int(self.t * 1e9), time=lambda: self.t)
        for m in (rs, FS, SP):
            monkeypatch.setattr(m, "time", clock)
        monkeypatch.setattr(rs, "_leave_unsafe", lambda sched: "")
        rs._LAND.update(arm=None)
        rs._SEATS_READ_FAILS[0] = 0
        rs._LAND_SEATS["rung"] = False
        self.sched = self.world(monkeypatch)
        worker = types.SimpleNamespace(cxxrun_offer=lambda batch: (Engine(self), 1, 0, GRANT), cxxrun_end=lambda batch, end: None, cxxrun_switch=lambda *a: "not asked here")
        self.st = self.sched.__dict__["_cxxrun"] = rs.SchedRun(worker)
        vars(self.sched).update(_formhp_solo=True, get_num_allocatable_reqs=self.allocatable, _formhp_run_full_pass=lambda rb: True, _formhp_run_held_pass=lambda rb: True)

    def time_passes(self):
        self.t += ROUND_S
        self.n += 1
        if self.thread.todo:
            self.busy += 1
            if self.busy > PAGES:
                self.busy = 0
                self.thread.run()

    def round(self):
        """One turn of the event loop."""
        recv, self.recv = self.recv, 0
        if rs.loop_step(self.sched, recv):
            return
        self.turns += 1
        self.turn()
        if self.running:
            batch = self.sched.running_batch
            batch.forward_mode = types.SimpleNamespace(is_decode=lambda: True)
            assert rs.try_start(self.sched, batch)
        else:
            self.time_passes()

    def rounds(self, n):
        for _ in range(n):
            self.round()

    def comes(self):
        self.recv += 1
        return self.ask()

    def ends(self, req):
        """His row leaves the RUN, which goes on with the others; then what he had is free."""
        st, inside = self.st, self.st.active() and len(self.running) > 1
        if inside:
            st.plan = types.SimpleNamespace(batch=types.SimpleNamespace(reqs=[r for r in st.batch.reqs if r is not req]), left=[req], joined=[], at_round=None, adopt=True)
            st.driver.comps.append((st.driver.consumed.value + 1, None))
            self.round()
        self.end(req)
        if inside and st.active():
            st.batch = self.sched.running_batch
        elif st.active():
            st.driver.request("finish")                                 # (nobody is left in it)

    def until(self, what, most=2 * GRANT):
        """-> the rounds until ``what()``."""
        n0 = self.n
        while not what() and self.n - n0 < most:
            self.round()
        return self.n - n0


class Qwen(Loop):
    def world(self, monkeypatch):
        self.w = w = ONE.World(monkeypatch)
        self.thread, self.card = w.thread, w.card
        w.thread.later = True
        self.waiting, self.ask, self.end, self.turn, self.CAP = w.waiting, w.ask, w.end, w.step, ONE.CAP
        w.rt.clock = lambda: self.t
        return w.sched

    @property
    def running(self):
        return self.w.running

    def allocatable(self, n, slot_held=0):
        """``Scheduler.get_num_allocatable_reqs`` as far as the seats go."""
        return min(FS.admission_cap(self.sched, n) - n, FS.free_rows_with_pages(self.w.pool) + slot_held)

    def seats(self):
        return next(n for n in range(1, self.CAP + 1) if self.card.vram() <= self.w.of_seats(n))

    def full(self, is_it):
        self.card.room = self.card.vram() if is_it else 1 << 40


class Mistral(Loop):
    def world(self, monkeypatch):
        from flliper.srt import formhp_detach
        from flliper.srt import formhp_lend_rows as LR

        self.drv, self.pool, self.vf, self.a, self.thread = ML5.engaged(monkeypatch)
        monkeypatch.setattr(formhp_detach, "host_is_detached", lambda: True)
        monkeypatch.setattr(SP.Mapper, "executor", lambda mapper: self.thread)
        monkeypatch.setattr(FS, "_zero_range", self.drv.zero)
        self.free, self.lent, self.gives = None, 0, 0                    # (behind so many turns the lend has given back what somebody waits for; 0 = it gives nothing)
        monkeypatch.setattr(LR, "driver_free_mib", lambda: self.free)
        monkeypatch.setattr(SP, "_lent_levels", lambda: self.lent)
        self.waiting, self.running, self.ids, self.CAP, self.asked = [], [], {}, ML5.CAP, 0
        sched = types.SimpleNamespace(max_running_requests=ML5.CAP, running_batch=types.SimpleNamespace(reqs=[], is_empty=lambda: not self.running), last_batch=None, chunked_req=None, waiting_queue=self.waiting)
        SP.scheduler_tick(sched)
        self.thread.run()
        SP.scheduler_tick(sched)
        self.rt, self.thread.later = SP.runtime(), True
        self.rt.clock = lambda: self.t
        self.rt.in_run = lambda: self.st.active()
        return sched

    def allocatable(self, n, slot_held=0):
        return FS.admission_cap(self.sched, n) - n

    def ask(self):
        self.asked += 1
        self.waiting.append(ONE.Req(f"r{self.asked}"))
        return self.waiting[-1]

    def end(self, req):
        self.running.remove(req)
        self.a.free(ML5.torch.tensor([self.ids.pop(req.rid)]))
        self.batch()

    def batch(self):
        self.sched.running_batch = types.SimpleNamespace(reqs=list(self.running), is_empty=lambda: not self.running)

    def turn(self):
        SP.scheduler_tick(self.sched)
        if self.gives:                                                  # (the lend looks right behind the seats)
            self.gives -= 1
            if not self.gives:
                self.free, self.lent = None, 0
        while self.waiting and self.allocatable(len(self.running)) > 0:
            req = self.waiting.pop(0)
            self.ids[req.rid] = sid = int(self.a.alloc_hot(1)[0])
            assert self.drv.of(ML5.S.one_piece(), sid) is True, "a running request's state lies on the card"
            self.running.append(req)
        self.batch()

    def seats(self):
        return len(ML5.S.hot_mapped())

    def full(self, is_it):
        self.free, self.lent, self.drv.refuse = (100.0, 3, True) if is_it else (None, 0, False)


MODELS = pytest.mark.parametrize("model", [Qwen, Mistral], ids=["Qwen3.8-Flash-Next", "the other models of Form B"])


@MODELS
@pytest.mark.parametrize("before", ["nobody", "one_who_has_just_ended", "one_whose_seat_is_going", "one_whose_seat_has_gone"])
def test_whoever_comes_beside_an_answer_sits_as_soon_as_his_pages_stand(monkeypatch, model, before):
    s = model(monkeypatch)
    s.comes()
    s.rounds(20)
    assert len(s.running) == 1 and s.st.active() and s.seats() == 1
    if before != "nobody":
        b = s.comes()
        assert s.until(lambda: b in s.running) <= SOON
        s.rounds(10)
        s.ends(b)
        if before != "one_who_has_just_ended":
            turns = s.turns
            s.until(lambda: s.turns > turns)                            # (the RUN has made its rounds; the seat goes back, and the next RUN begins at once)
            s.rounds(1 if before == "one_whose_seat_is_going" else 60)
            assert s.seats() == (2 if before == "one_whose_seat_is_going" else 1)
    assert s.st.active()
    c, turns = s.comes(), s.turns
    assert s.until(lambda: c in s.running) <= {"one_who_has_just_ended": 3, "one_whose_seat_is_going": SOON + PAGES}.get(before, SOON)
    assert s.turns == turns + 1, "one end of a RUN, and it lets him in"


@MODELS
def test_several_who_come_at_once_and_one_after_the_other(monkeypatch, model):
    s = model(monkeypatch)
    s.comes()
    s.rounds(20)
    both = [s.comes(), s.comes()]
    assert s.until(lambda: all(r in s.running for r in both)) <= 2 * SOON
    last = s.comes()
    assert s.until(lambda: last in s.running) <= SOON and len(s.running) == 4


@MODELS
def test_a_seat_goes_back_behind_the_run_in_which_his_answer_ended(monkeypatch, model):
    """No RUN ends for it: that would hold up whoever goes on. His pages go at the next end, and the seat is off the books as soon as they are away."""
    s = model(monkeypatch)
    a, b = s.comes(), s.comes()
    s.rounds(30)
    assert s.running == [a, b] and s.seats() == 2 and s.st.active()
    turns, asked = s.turns, s.st.nr_ends
    s.ends(b)
    assert s.until(lambda: s.seats() == 1) <= GRANT + PAGES + 2 and s.turns == turns + 1 and s.st.nr_ends == asked and s.running == [a]
    s.rounds(1)
    assert FS.granted_seats() == 1 and s.st.active()


@MODELS
def test_one_conversation_alone_is_left_alone(monkeypatch, model):
    """Its RUNs end when they have made their rounds, and for nothing else."""
    s = model(monkeypatch)
    s.comes()
    s.rounds(20)
    n0, turns, asked = s.n, s.turns, s.st.nr_ends
    s.rounds(4 * GRANT)
    assert s.turns - turns <= (s.n - n0) // GRANT + 1 and s.st.nr_ends == asked


@MODELS
def test_a_card_without_room_does_not_end_the_run_at_every_round(monkeypatch, model):
    """What he waits for is asked for again once in a second (one end to ask, one to hear that it was refused); as soon as there is room he sits."""
    s = model(monkeypatch)
    s.comes()
    s.rounds(20)
    s.full(True)
    b = s.comes()
    t0, turns = s.t, s.turns
    s.rounds(1000)
    assert b not in s.running and s.turns - turns <= 2 * (s.t - t0) + 4
    s.full(False)
    assert s.until(lambda: b in s.running) <= round(1.1 / ROUND_S) + SOON


def test_the_lend_hears_of_him_at_once(monkeypatch):
    """The other models: his pages lie in rows that are lent, and the lend gives back at a turn between two RUNs."""
    s = Mistral(monkeypatch)
    s.comes()
    s.rounds(20)
    s.free, s.lent, s.gives = 100.0, 3, 1
    b = s.comes()
    assert s.until(lambda: b in s.running) <= SOON + 2


def test_and_as_often_as_it_takes(monkeypatch):
    """What the owner of the card keeps free is not his while the other answer runs: he waits until enough rows have gone, a turn in every second."""
    s = Mistral(monkeypatch)
    s.comes()
    s.rounds(20)
    s.rt.owner.reserve, s.rt.owner.others = lambda: 200.0, lambda: True
    s.free, s.lent, s.gives = 100.0, 3, 4
    b = s.comes()
    assert s.until(lambda: b in s.running) <= round(3 * 1.0 / ROUND_S) + 2 * SOON


def test_pages_that_come_to_rest_in_the_very_moment_he_asks(monkeypatch):
    """Between the look at the page thread and the question for the seat, at the first turn of a RUN, where nothing has happened that would make him ask: the end of the pages is what makes the RUN end for him."""
    s = Mistral(monkeypatch)
    s.comes()
    s.rounds(20)
    real, now = SP.SeatPages.want, []

    def want(rt, n):
        if FS.IN_RUN[0] and s.st.seat_ev is None and s.thread.todo and s.turns > turns:
            now.append(s.n)
            s.thread.run()
        return real(rt, n)

    monkeypatch.setattr(SP.SeatPages, "want", want)
    turns = s.turns
    b = s.comes()
    s.round()
    s.st.driver.request("new_request")                                  # (the RUN ends before his pages stand, and the next one begins without him: nothing has changed for it)
    assert s.until(lambda: b in s.running) <= SOON and now


def test_somebody_still_sits_on_the_seat_that_was_to_go(monkeypatch):
    """The page thread has taken nothing away. That is read at a turn, and whoever waits makes the RUN end for it."""
    s = Qwen(monkeypatch)
    a, b = s.comes(), s.comes()
    s.rounds(30)
    real = s.w.rt.mapper.ops.in_use
    s.w.rt.mapper.ops.in_use = lambda *args: True
    s.ends(b)
    turns = s.turns
    s.until(lambda: s.turns > turns)
    s.rounds(10)
    s.w.rt.mapper.ops.in_use = real
    assert s.w.rt.inflight is not None and s.w.rt.inflight.stranded and s.running == [a]
    c = s.comes()
    assert s.until(lambda: c in s.running) <= SOON


def test_the_memory_of_a_seat_that_went_inside_a_run_is_handed_on_once(monkeypatch):
    """Behind the RUN, and not if somebody has the seat again."""
    s, given = Qwen(monkeypatch), []
    monkeypatch.setattr(s.w.boss, "redistribute", lambda cards, why, returned_mib=None: given.append(dict(returned_mib)), raising=False)
    for again in (False, True):
        a, b = s.comes(), s.comes()
        s.until(lambda: b in s.running)
        s.rounds(10)
        s.ends(b)
        turns = s.turns
        s.until(lambda: s.turns > turns)
        s.rounds(10)
        assert s.w.rt.granted == 1 and not given, "read, and nothing moves while the RUN goes on"
        if again:
            c = s.comes()
            assert s.until(lambda: c in s.running) <= SOON
        turns = s.turns
        s.until(lambda: s.turns > turns + 1)
        assert given == ([] if again else [s.w.rt.per_pair_mib])
        del given[:]
        while s.running:
            s.ends(s.running[0])
            s.rounds(3)
        s.rounds(20)
        del given[:]


class Broken(Exception):
    pass


def _one_seat_is_going(monkeypatch):
    """A RUN has just begun, and the seat of a conversation that is over is on its way out."""
    s = Qwen(monkeypatch)
    a, b = s.comes(), s.comes()
    s.until(lambda: b in s.running)
    s.rounds(10)
    s.ends(b)
    turns = s.turns
    s.until(lambda: s.turns > turns)
    assert s.w.rt.inflight.kind == "unmap" and s.running == [a]
    return s


@pytest.mark.parametrize("what", ["the Hauptverteiler's book", "a line of the protocol"])
@pytest.mark.parametrize("comes", [True, False], ids=["and somebody comes", "and nobody comes"])
def test_a_book_that_fails_ends_neither_the_run_nor_the_server(monkeypatch, caplog, what, comes):
    """The seat has gone, and that is what counts: it is booked once, its memory goes to whoever is next, once, and somebody can have the seat again."""
    s, books, given = _one_seat_is_going(monkeypatch), [], []
    tear = lambda *args, **kw: books.append(1) or (_ for _ in ()).throw(Broken("torn"))
    monkeypatch.setattr(s.w.boss, "seat_return", tear if what == "the Hauptverteiler's book" else lambda *args, **kw: books.append(1))
    if what != "the Hauptverteiler's book":
        real, lines = FS._posts_zones_lines, []
        monkeypatch.setattr(FS, "_posts_zones_lines", lambda rt: lines.append(1) or (real(rt) if len(lines) > 1 else tear()))
        books_too_many = 1                                              # (the line's own try stands in that list as well)
    else:
        books_too_many = 0
    monkeypatch.setattr(s.w.boss, "redistribute", lambda cards, why, returned_mib=None: given.append(dict(returned_mib)), raising=False)
    turns = s.turns
    s.rounds(10)
    assert len(books) - books_too_many == 1 and s.turns == turns and s.st.active() and s.w.rt.granted == 1 and s.w.rt.inflight is None
    assert [r for r in caplog.records if "Broken: torn" in r.getMessage()]
    if comes:
        c = s.comes()
        assert s.until(lambda: c in s.running) <= SOON and s.seats() == 2 and s.w.rt.granted == 2
    turns = s.turns
    s.until(lambda: s.turns > turns)
    assert len(books) - books_too_many == 1 and given == ([] if comes else [s.w.rt.per_pair_mib])


def test_what_fails_before_anything_is_booked_is_read_at_the_turn(monkeypatch, caplog):
    """Tried once beside the rounds, not at every one of them; whoever waits makes the RUN end for it. No id leaves the free list twice (``look`` at every turn)."""
    s = _one_seat_is_going(monkeypatch)
    real, tries = s.w.pool.mamba_allocator.zone_commit, []
    monkeypatch.setattr(s.w.pool.mamba_allocator, "zone_commit", lambda: tries.append(1) or (real() if len(tries) > 1 else (_ for _ in ()).throw(Broken("not now"))))
    turns = s.turns
    s.rounds(20)
    assert tries == [1] and s.turns == turns and s.st.active() and s.w.rt.inflight is not None
    assert [r for r in caplog.records if "the round tick reads it" in r.getMessage()]
    c = s.comes()
    assert s.until(lambda: c in s.running) <= 2 * SOON and tries == [1, 1] and s.seats() == 2
    assert len(set(s.w.pool.mamba_allocator.free_slots.tolist())) == len(s.w.pool.mamba_allocator.free_slots)


def test_nothing_about_the_seats_ends_a_run(monkeypatch, caplog):
    s = Qwen(monkeypatch)
    s.comes()
    s.rounds(20)
    monkeypatch.setattr(FS, "read_in_run", lambda: (_ for _ in ()).throw(Broken("whatever")))
    turns = s.turns
    s.rounds(30)
    assert s.turns == turns and s.st.active() and 0 < len([r for r in caplog.records if "Broken: whatever" in r.getMessage()]) <= 8
    monkeypatch.setattr(FS, "read_in_run", lambda: (_ for _ in ()).throw(type("SeatsFallbackFailed", (Exception,), {})()))
    with pytest.raises(Exception, match="") as said:
        s.rounds(1)
    assert type(said.value).__name__ == "SeatsFallbackFailed"


def test_the_account_is_right_whatever_the_line_about_it_comes_to(monkeypatch):
    from flliper.srt import formhp_vram_haus as VH

    boss = object.__new__(VH.Hauptverteiler)
    boss._seat_mib, boss._seat_booked_n, boss.counters = {0: 760.0}, 3, {}
    monkeypatch.setattr(VH.Hauptverteiler, "brief", lambda self: (_ for _ in ()).throw(Broken("no figures")))
    with pytest.raises(Broken):
        boss.seat_return(2, "test", mib={0: 380.0})
    assert boss._seat_mib == {0: 380.0} and boss._seat_booked_n == 2


@MODELS
@pytest.mark.parametrize("seed", range(6))
def test_they_come_and_go_and_nobody_waits_for_the_end_of_a_run(monkeypatch, model, seed):
    rng, s = random.Random(seed), model(monkeypatch)
    came, worst = {}, 0
    for _ in range(3000):
        x = rng.random()
        if x < 0.02 and len(s.running) + len(s.waiting) < s.CAP:
            came[s.comes()] = s.n
        elif x > 0.985 and s.running and s.st.active():
            s.ends(rng.choice(s.running))
        s.round()
        for r in [r for r in came if r in s.running]:
            worst = max(worst, s.n - came.pop(r))
        assert all(s.n - n0 < 40 for n0 in came.values()), "somebody waits"
    assert worst < 40 and s.seats() <= s.CAP
    while s.running:
        s.ends(s.running[0])
        s.rounds(3)
    s.rounds(40)
    assert s.seats() == 1
