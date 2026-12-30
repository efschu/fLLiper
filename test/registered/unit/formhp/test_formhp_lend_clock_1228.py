# SPDX-License-Identifier: Apache-2.0
"""FORMHP-LEND-CLOCK (CPU only): a give-back of lent expert rows says where its time went -- every kind of driver call of the unmap has a sum of its own, and every moment in front of the unmap belongs either to
work of this process or to what it waited for. A driver whose calls move a clock of their own by known steps stands in for the card."""
from __future__ import annotations

import contextlib
import logging
import re
import time
import types

import pytest

from flliper.srt import formhp_lend_clock as C
from flliper.srt import formhp_lend_rows as LR
from flliper.srt import formhp_lend_vmm as LV
from flliper.srt.layers.moe import formhp_arena_vmm as AV
from flliper.srt.mem_cache import kv_vmm_backing as B
from flliper.test.ci.ci_register import register_cpu_ci
from test_formhp_k48_lend_giveback_parts_1222 import HOST, PEER, _Arena, _Drv

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

G = 1 << 20
#: ms a call of the stand-in takes: powers of two, so a sum says which calls are in it
MS = {"unmap": 1, "map": 2, "access": 4, "release": 8, "card": 16, "guard": 32, "create": 64, "zero": 128, "settle": 256}


class _Clock:
    """The time both modules read; only what is called moves it."""

    def __init__(self):
        self.ms = self.cpu = 0.0                 # (``cpu``: what of it this thread computed)

    def perf_counter(self):
        return self.ms / 1e3

    def thread_time(self):
        return self.cpu / 1e3

    monotonic = perf_counter

    def monotonic_ns(self):
        return int(self.ms * 1e6)

    def sleep(self, s):
        self.ms += s * 1e3


class _Card:
    """The driver's calls the arena makes: each one is written down and takes its time."""

    class CUresult:
        CUDA_SUCCESS, CUDA_ERROR_OUT_OF_MEMORY = "ok", "out of memory"

    def __init__(self, clock):
        self.clock, self.calls = clock, []

    def _call(self, kind, *a):
        self.calls.append((kind, *a))
        self.clock.ms += MS[kind]
        return "ok"

    def cuMemCreate(self, size, _prop, _flags):  # noqa: N802
        return self._call("create", size), len(self.calls)

    def cuMemMap(self, addr, size, _offset, handle, _flags):  # noqa: N802
        return self._call("map", addr, size, handle)

    def cuMemSetAccess(self, addr, size, _desc, _count):  # noqa: N802
        return self._call("access", addr, size)

    def cuMemUnmap(self, addr, size):  # noqa: N802
        return self._call("unmap", addr, size)

    def cuMemRelease(self, handle):  # noqa: N802
        return self._call("release", handle)


def _arena(sink=False):
    """The arena without a card behind it: a page a handle, nothing backed."""
    a = object.__new__(B.KvVmmArena)
    a.__dict__.update(device_id=0, granularity=G, base=1 << 32, reserved=1 << 40, _prop=None, _access=None, _extents_by_offset={}, _committed_by_offset={}, _range_backed=0, _closed=False, _chunk=G,
                      _retain_handles=False, _retained={}, _retained_bytes=0, _coalesce_resume=False, _sink_by_offset={}, **({"_sink_handle": "the replacement page"} if sink else {}))
    return a


@pytest.fixture()
def clock(monkeypatch):
    c = _Clock()
    for m in (B, LV, C):
        monkeypatch.setattr(m, "time", c)
    return c


@pytest.fixture()
def card(clock, monkeypatch):
    d = _Card(clock)

    def through(*_a, **_k):
        clock.ms += MS["card"]

    monkeypatch.setattr(B, "_driver", lambda: d)
    monkeypatch.setattr(B, "torch", types.SimpleNamespace(cuda=types.SimpleNamespace(device=lambda *a, **k: contextlib.nullcontext(), synchronize=through)))
    monkeypatch.setattr(B, "_corridor_preempt", lambda *a, **k: setattr(clock, "ms", clock.ms + 0.5))
    monkeypatch.setattr(B, "_time", clock)
    monkeypatch.setattr(AV, "time", clock)
    return d


# -- the driver calls --------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("together", [True, False])
def test_every_kind_of_driver_call_has_a_sum_of_its_own(card, monkeypatch, together):
    """Pages side by side go with one unmap and one access call (FLLIPER_FORMHP_VMM_BACK_RUNS), or each by itself."""
    monkeypatch.setenv(B.BACK_RUNS_ENV, str(int(together)))
    a = _arena(sink=True)
    a.commit_span(0, 0, 6 * G)
    was = a.back_clock()
    assert set(was) == set(B.BACK_PARTS) and not any(was.values()), "backing memory is no part of giving it back"
    n = len(card.calls)
    assert a.decommit_span(0, G, 4 * G) == 3 * G
    assert [c[0] for c in card.calls[n:]] == (["unmap", *["map"] * 3, "access", *["release"] * 3] if together else ["unmap", "map", "access", "release"] * 3)
    now, calls = a.back_clock(), 1 if together else 3
    assert now["pages"] == 3
    assert {k: round(v * 1e3, 6) for k, v in now.items() if k != "pages"} == {"card": 16, "unmap": calls, "cover": 6, "access": 4 * calls, "release": 24}
    now["unmap"] = -1.0
    assert a.back_clock()["unmap"] > 0, "a copy is handed out, not the book"


def test_an_event_waited_for_counts_as_the_card(card, clock):
    a = _arena(sink=True)
    a.commit_span(0, 0, 2 * G)
    ev = types.SimpleNamespace(synchronize=lambda: setattr(clock, "ms", clock.ms + 5))
    a.decommit_span(0, 0, 2 * G, after=ev)
    assert round(a.back_clock()["card"] * 1e3, 6) == 5


def test_without_a_replacement_page_there_is_nothing_to_cover(card):
    a = _arena()
    a.commit_span(0, 0, 2 * G)
    a.decommit_span(0, 0, 2 * G)
    c = a.back_clock()
    assert c["cover"] == c["access"] == 0 and round(c["unmap"] * 1e3, 6) == 2 and round(c["release"] * 1e3, 6) == 16


# -- one shrink of the lent rows ---------------------------------------------------------------------------------------------------------------
def _lent(card, clock):
    """Two layers, one field of a page a row, two rows from the start and six that can be lent, on the real ledger and the real arena."""
    a = _arena(sink=True)
    led = AV.ChunkLedger(a, {"w": 0}, {"w": 16 * G}, G)
    vf = types.SimpleNamespace(arena=a, claim=led.claim, release_many=led.release_many)
    lend = LV.VmmLendArena(vf, [0, 1], {0: 2, 1: 2}, {0: 6, 1: 6}, {"w": G}, {"w": {0: 0, 1: 8 * G}})
    lend.on_rows = lambda rows: setattr(clock, "ms", clock.ms + MS["guard"])
    return lend


def test_a_shrink_is_taken_apart_and_the_parts_are_the_whole(card, clock):
    lend = _lent(card, clock)
    assert lend.last_back == {} and lend.set_rows(7) == 0 and lend.last_back == {}, "a grow is none"
    t = clock.ms
    assert lend.set_rows(4) == 0
    whole, b = clock.ms - t, dict(lend.last_back)
    assert b.pop("pages") == 2 * 3
    assert b == pytest.approx({"unmap": 2, "cover": 12, "access": 2 * 4, "release": 48, "card": 2 * 16, "thread": 0, "books": 32})    # (two layers, two runs of pages: the card is waited for twice, and each has one unmap and one access call)
    assert sum(b.values()) == pytest.approx(whole)
    assert lend.set_rows(2) == 0 and lend.last_back["pages"] == 4, "the second one has its own, not the sum of both"


def test_rows_on_another_arena_have_no_driver_calls_to_name(clock):
    vf = types.SimpleNamespace(claim=lambda *a: 0, release_many=lambda *a: 0)
    lend = LV.VmmLendArena(vf, [0], {0: 2}, {0: 4}, {"w": 8}, {"w": {0: 0}})
    lend.set_rows(5)
    assert lend.set_rows(2) == 0 and set(lend.last_back) == {"card", "thread", "books"}


# -- the way back ------------------------------------------------------------------------------------------------------------------------------
class _Thread:
    """The page thread, run by the test."""

    def __init__(self):
        self.jobs = []

    def run(self, job):
        self.jobs.append(job)


def _filled(card, clock, lock_ms=0.0, once=False):
    """:func:`_lent` with a ledger that zeroes a page and waits for it, and a page thread the test runs: an order for five levels, begun 3 ms after it was given."""
    lend = _lent(card, clock)
    a = lend.vf.arena
    led = AV.ChunkLedger(a, {"w": 0}, {"w": 16 * G}, G, zero=lambda off, n: setattr(clock, "ms", clock.ms + MS["zero"]), settle=lambda: setattr(clock, "ms", clock.ms + MS["settle"]))
    a.cover_sink(0, 0, 16 * G)
    lend.vf = types.SimpleNamespace(arena=a, ledger=led, claim=led.claim, release_many=led.release_many, **({"claim_many": led.claim_many} if once else {}))
    lend._worker = _Thread()
    if lock_ms:
        class Lock:
            def __enter__(self):
                clock.ms += lock_ms

            def __exit__(self, *a):
                return False

        lend._lock = Lock()
    return lend


@pytest.mark.parametrize("once", [False, True])
def test_an_order_of_the_page_thread_is_taken_apart_and_the_parts_are_the_whole(card, clock, once):
    lend = _filled(card, clock, lock_ms=5.0, once=once)
    lend.prepare(3)
    lend._worker.jobs.pop()()                                              # (an order before it: what that took is not in this one's)
    assert lend.prepare(8) == "started"
    t0, job = clock.ms, lend._job
    clock.ms += 3
    n = len(card.calls)
    lend._worker.jobs.pop()()
    whole, p, pages = clock.ms - t0, dict(job["parts"]), 2 * 5             # (two layers, five levels; six looks: the last one finds nothing to do)
    waits = 5 if once else pages                                           # (FLLIPER_FORMHP_LEND_ZERO_ONCE: the card is waited for once a level)
    assert [c[0] for c in card.calls[n:]] == ["create", "unmap", "map", "access"] * pages, "the calls and their order are what they were"
    assert p.pop("pages") == pages and p.pop("times") == waits and p.pop("ran") == 0 and job["levels"] == 5 and job["ms"] == pytest.approx(whole)
    assert p == pytest.approx({"unsink": 1 * pages, "create": 64 * pages, "probe": 0.5 * pages, "map": 2 * pages, "access": 4 * pages, "zero": 128 * pages, "card": 256 * waits, "lock": 5.0 * 5, "start": 3, "books": 0},
                              abs=1e-6)
    assert sum(p.values()) == pytest.approx(whole - 5.0)                    # (the last look's wait for the lock comes behind the last level)


def test_who_sees_a_level_finds_what_it_took(card, clock):
    lend = _filled(card, clock)
    lend.prepare(4)
    seen = []

    class Watched(type(lend)):
        @property
        def backed_to(self):
            return self.__dict__["backed"]

        @backed_to.setter
        def backed_to(self, v):
            self.__dict__["backed"] = v
            seen.append((v, self._job["levels"], self._job["parts"].get("pages")) if self._job else v)

    now = lend.__dict__.pop("backed_to")
    lend.__class__ = Watched
    lend.__dict__["backed"] = now
    lend._worker.jobs.pop()()
    assert seen == [(3, 1, 2), (4, 2, 4)]


def test_the_grow_line_of_the_orders_last_level_says_it_and_no_other(card, clock, monkeypatch, tmp_path, caplog):
    monkeypatch.setenv(LR.HOLD_ENV, str(tmp_path / "no.hold"))
    monkeypatch.setattr(LR, "_kept_pool_mib", lambda: 0.0)
    lend = _filled(card, clock)
    z = LR.LendRows(lend, pass_post_mib=4096.0)
    with caplog.at_level(logging.INFO, logger=LR.logger.name):
        z.grow(3)
        lend._worker.jobs.pop()()
        whole, lend.backed_to = lend.backed_to, 4                       # (the first look comes while the thread is at the third of the three levels)
        lend._job["done"].clear()
        z.grow(3)
        lend.backed_to = whole
        lend._job["done"].set()
        z.grow(3)
    said = [r.getMessage() for r in caplog.records if " GROW " in r.getMessage()]
    assert len(said) == 2 and "| the pages:" not in said[0]
    got = _numbers(said[1], "the pages")
    assert set(got) == {"n", *C.FILL, *C.FILL_WAITS} and got["n"] == 6 and got["create"] == 384 and got["card"] == 1536 and " card=1536.0(6) " in said[1] and re.search(r"the thread itself ran [0-9.]+$", said[1])
    assert C.fill_text(None) == C.fill_text({}) == ""


# -- in front of the unmap ---------------------------------------------------------------------------------------------------------------------
class _Way:
    """A give-back's clock with the two it asks: the lend (its open switch, its counters) and the driver."""

    def __init__(self, clock):
        self.c, self.clock = C.BackClock(), clock
        self.lend = types.SimpleNamespace(back_job=None, stats={})
        self.drv = types.SimpleNamespace(jobs_done=40, skips={}, job=None)

    def look(self, ms=1.0, **counts):
        self.c.look(self.lend, self.drv)
        for k, v in counts.items():
            self.lend.stats[k] = self.lend.stats.get(k, 0) + v
        self.clock.ms += ms

    def step(self, ms, nap=1.0, through=0, after=None, cpu=0.0, **skips):
        def poll():
            self.clock.ms += ms
            self.clock.cpu += cpu
            self.drv.jobs_done += through
            for k, v in skips.items():
                self.drv.skips[k] = self.drv.skips.get(k, 0) + v
            if after is not None:
                after()

        self.c.step(self.lend, self.drv, poll)
        self.clock.ms += nap

    def ms(self):
        self.c.stop()
        return {k: v for k, v in self.c.ms.items() if v}


@pytest.mark.parametrize("name, looked, stepped", [
    ("acks", {}, {"publish_busy": 1}),
    ("rounds", {}, {"edit_readers": 1}),
    ("rounds", {}, {"edit_card": 1}),
    ("copies", {"back_waits_for_copy": 1}, {}),
    ("copies", {"back_waits_for_job": 1}, {}),
    ("driver", {}, {}),
])
def test_a_step_without_a_switch_and_the_nap_behind_it_belong_to_what_held_the_driver(clock, name, looked, stepped):
    w = _Way(clock)
    w.drv.skips.update(publish_busy=7, edit_readers=7, edit_card=7)        # (what stood there before says nothing)
    w.lend.stats.update(back_waits_for_copy=7, back_waits_for_job=7)
    w.look(2.0, **looked)
    w.step(3.0, **stepped)
    assert w.ms() == pytest.approx({"launch": 2.0, name: 4.0})


def test_what_this_thread_computes_while_it_waits_is_work(clock):
    """The exchange looks for its next moves in the driver's steps: tens of ms on this thread. MUTANT (the step as a whole belongs to what held the driver): they read as a wait for the other processes."""
    w = _Way(clock)
    w.look()
    w.step(30.0, cpu=22.0, publish_busy=1)
    w.look()
    w.step(3.0, cpu=5.0)                                                   # (two clocks: never more work than time)
    assert w.ms() == pytest.approx({"launch": 2.0, "scan": 25.0, "acks": 9.0, "driver": 1.0})
    assert w.c.before_ms() == pytest.approx(clock.ms)


def test_a_step_with_a_switch_is_work_and_says_whose(clock):
    w = _Way(clock)
    w.lend.back_job, w.drv.job = 41, types.SimpleNamespace(id=41)
    w.look()
    w.step(5.0, through=2, cpu=4.0)                                        # two others went through, ours is open still
    w.look()
    w.step(3.0, through=1, after=lambda: setattr(w.drv, "job", None))      # ours
    w.lend.back_job = None
    w.look()
    w.step(4.0, through=1, after=lambda: setattr(w.drv, "job", types.SimpleNamespace(id=50)))
    assert w.c.n_others == 3
    assert w.ms() == pytest.approx({"launch": 3.0, "others": 9.0, "switch": 3.0, "driver": 3.0})


def test_a_switch_the_driver_sends_itself_and_ends_in_the_same_step_is_the_give_backs(clock):
    w = _Way(clock)
    w.look()
    w.step(2.0, through=1, after=lambda: setattr(w.lend, "back_job", 41))
    assert w.c.n_others == 0 and w.ms() == pytest.approx({"launch": 1.0, "switch": 2.0, "driver": 1.0})


def test_switches_that_went_through_beside_the_prompts_planning_are_not_the_steps(clock):
    w = _Way(clock)
    w.look()
    w.c.to("prompt")
    clock.ms += 20
    w.drv.jobs_done += 6
    w.look()
    w.step(2.0, publish_busy=1)
    assert w.c.n_others == 0 and w.ms() == pytest.approx({"launch": 2.0, "prompt": 20.0, "acks": 3.0})


def test_a_driver_that_says_nothing_breaks_nothing(clock):
    w = _Way(clock)
    w.drv = object()
    w.look()
    w.c.step(w.lend, w.drv, lambda: None)
    w.c.switched(w.drv, 3)
    assert w.c.job[0] == 0 and "its switch" not in w.c.text()


# -- the line ----------------------------------------------------------------------------------------------------------------------------------
class _Slow(_Drv):
    """The exchange as the give-back sees it: its switch is through at the third step, the first one finds the record before it not taken, the second lets another switch through."""

    def __init__(self):
        super().__init__()
        self.jobs_done, self.skips, self.n = 0, {}, 0
        self._rev = types.SimpleNamespace(done=[])
        self.lend = None

    def poll(self):
        if self.job is None:
            return
        self.n += 1
        if self.n == 1:
            self.skips["publish_busy"] = 1
        elif self.n == 2:
            self.jobs_done += 1
        else:
            job, self.job = self.job, None
            self._rev.done.append({"id": job.id, "wall_ms": 7.0, "work_ms": 4.0, "waits": {"ack_commit": [0.002, 0.0005, 1.0, 0.0], "staged": [1.0, 0.0, 1.0, 0.0]}})
            self.jobs_done += 1
            self.lend.note_moves([(l, e, HOST, r, tr, row) for l, e, _h, r, tr, row in self.flips[-1]])


@pytest.fixture()
def lend(monkeypatch, tmp_path):
    LR.reset_for_tests()
    monkeypatch.setenv(LR.HOLD_ENV, str(tmp_path / "no.hold"))
    monkeypatch.setattr(LR, "_kept_pool_mib", lambda: 0.0)
    monkeypatch.setattr(LR, "driver_free_mib", lambda: None)
    z = LR.LendRows(_Arena(layers=2), pass_post_mib=4096.0)
    LR._INSTALLED["lend"] = z
    assert z.grow(4) == 0
    z.note_moves([(l, 100 + i, PEER, 200 + i, HOST, 10 + i) for l in range(2) for i in range(4)])
    yield z
    LR.reset_for_tests()


def _numbers(text, head):
    part = next(p for p in text.split(" | ") if p.startswith(head))
    return {k: float(v) for k, v in re.findall(r"(\w+)=([0-9.]+)", part)}


def test_the_line_says_where_the_time_went(lend, caplog, monkeypatch):
    drv = _Slow()
    drv.lend = lend
    rows = lend.arena.set_rows
    monkeypatch.setattr(lend.arena, "set_rows", lambda k: (time.sleep(0.2), rows(k))[1])
    monkeypatch.setattr(lend, "table_above", lambda drv, keep: (time.sleep(0.05), [])[1])
    lend.arena.last_back = {"pages": 8, "unmap": 1.0, "cover": 2.0, "access": 3.0, "release": 4.0, "card": 5.0, "thread": 6.0, "books": 7.0}
    with caplog.at_level(logging.INFO, logger=LR.logger.name):
        assert LR.before_prefill(drv, poll=drv.poll, need_mib=None, wait_s=5.0) == "back_done"
    said = [r.getMessage() for r in caplog.records if "GIVE-BACK done" in r.getMessage()]
    assert len(said) == 1 and re.search(r"unmapped in [0-9.]+ ms \(switch \+ unmap [0-9.]+ ms since the launch, an extend batch launches\) \| before", said[0]), "what stood there stays where it was"
    before, unmap = _numbers(said[0], "before the unmap"), _numbers(said[0], "the unmap")
    assert set(before) == {*C.OWN, *C.WAITS, "prompt", "open", "work", "acks"} and "others=0.0(1)" in said[0]
    assert "its switch in 1 part(s): open=7.0 work=4.0 acks=2.5" in said[0]
    assert 50 <= before["launch"] < 200, "the last look is in it, the unmap itself in none of the names before it"
    assert unmap == {"pages": 8, "unmap": 1, "cover": 2, "access": 3, "release": 4, "card": 5, "thread": 6, "books": 7}
    assert lend.lent_levels() == 0 and not lend.clock.runs and not lend.clock.ms, "the next one starts at nothing"


def test_a_give_back_nobody_answers_goes_on_beside_the_pass_and_ends_with_the_look_that_finds_it_done(lend, caplog):
    drv = _Slow()
    drv.lend = lend
    assert LR.before_prefill(drv, poll=lambda: None, need_mib=None, wait_s=0.005) == "unacked"
    assert lend.clock.runs and lend.clock.name == "prompt", "the pass is no wait of the give-back"
    for _ in range(3):
        drv.poll()
    with caplog.at_level(logging.INFO, logger=LR.logger.name):
        assert LR.tick(drv, prefill_waits=True) == "back_done"
    assert not lend.clock.runs and "beside it prompt=" in caplog.text


def test_the_page_thread_waited_for_is_a_wait_and_what_it_had_ready_is_work(lend, caplog):
    drv = _Slow()
    drv.lend = lend
    lend.arena.stop_prepare = lambda: time.sleep(0.05)
    lend.arena.trim = lambda k: (time.sleep(0.02), 1)[1]
    with caplog.at_level(logging.INFO, logger=LR.logger.name):
        assert LR.before_prefill(drv, poll=drv.poll, need_mib=None, wait_s=5.0) == "back_done"
    before = _numbers(next(r.getMessage() for r in caplog.records if "GIVE-BACK done" in r.getMessage()), "before the unmap")
    assert before["thread"] >= 50 and before["trim"] >= 20 and before["launch"] < 50
    assert re.search(r"TRIM 1 prepared level\(s\) .* in [0-9.]+ ms", caplog.text)


def test_a_pass_that_takes_nothing_leaves_no_clock_running(lend, monkeypatch):
    drv = _Slow()
    monkeypatch.setattr(lend, "keep_levels", lambda *a, **k: 4)
    lend.arena.trim = lambda k: 0
    assert LR.before_prefill(drv, poll=drv.poll, need_mib=10.0) is None and not lend.clock.runs
    assert LR.before_prefill(None, need_mib=10.0) is None and not lend.clock.runs


def test_a_refusal_ends_the_clock(lend, monkeypatch):
    drv = _Slow()
    lend.note_moves([(l, 100 + i, HOST, 10 + i, PEER, 200 + i) for l in range(2) for i in range(4)])
    monkeypatch.setattr(lend, "give_back_finish", lambda why="", drv=None: 3)
    assert LR._back_step(lend, drv, 0, "a test") == "refused:3" and not lend.clock.runs


@pytest.mark.parametrize("what,ends", [("FormhpCommitTorn", True), ("FormhpStampRefused", True), ("RuntimeError", False)])
@pytest.mark.parametrize("who", ["a guest", "a pass"])
def test_a_switch_that_breaks_off_in_the_wait_for_the_rows_ends_the_server(lend, monkeypatch, who, what, ends):
    from flliper.srt import formhp_scheduler_hooks as SH
    from flliper.srt.layers.moe import formhp_control as FC

    kind, drv = getattr(FC, what, RuntimeError), _Slow()
    drv.lend = lend

    def idle_tick(**_k):
        raise kind("broke off")

    drv.idle_tick = idle_tick
    monkeypatch.setattr(SH, "_armed_exchange_driver", lambda: drv)
    monkeypatch.setattr(LR, "driver_free_mib", lambda: 10.0)
    monkeypatch.setenv("FLLIPER_FORMHP_LEND_ROWS_BACK_WAIT_S", "0.05")
    ask = (lambda: SH.lend_give_room(4000.0, "test")) if who == "a guest" else SH._lend_before_prefill
    if ends:
        with pytest.raises(kind, match="broke off"):
            ask()
    else:
        ask()
