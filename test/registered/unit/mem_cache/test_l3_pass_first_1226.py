# SPDX-License-Identifier: Apache-2.0
"""FORMHP-L3-PASS-FIRST (qwen-1226): the disk store's writer and evictor stand while a request waits for its first token, go on as soon as it has it, and work beside a prompt where host RAM or the directory is full or the
prompts never end.

Real are the module, the arenas (the C library), the store, its writer's own thread and its evictor's; the scheduler's calls are made by hand, and :func:`test_the_scheduler_calls_it` reads that it makes them."""
from __future__ import annotations

import collections
import importlib.util
import inspect
import os
import sys
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt.mem_cache import l3_own_requests as own
from flliper.srt.mem_cache import l3_pass_first as pf
from flliper.srt.mem_cache import l3_secured as l3s
from flliper.srt.mem_cache import l3_write_behind as wb
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")
L3_ASYNC_REAL = True                                                                     # (the scheduler's forms of l3_secured, not the bench's writing ones)


def _load(name):
    spec = importlib.util.spec_from_file_location("_t_" + name, os.path.join(os.path.dirname(__file__), name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


R = _load("test_l3_room_1226")
O, B, FILE, CHAINS = R.O, R.B, R.FILE, R.CHAINS
PROMPT = types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_extend=lambda: True))
ROUND = types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_extend=lambda: False))


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_L3_PASS_FIRST", raising=False)
    pf._reset(), wb._reset_for_tests()
    yield
    pf._reset(), wb._reset_for_tests()


@pytest.fixture()
def uhr(monkeypatch):
    t = types.SimpleNamespace(now=1000.0)
    monkeypatch.setattr(pf, "clock", lambda: t.now)
    pf._reset()
    return t


# -- who holds them up -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_from_the_arrival_to_the_first_token_and_a_little_longer(uhr):
    assert not pf.busy() and not pf.hold()
    pf.asked("a")
    assert pf.busy(), "its planning counts already"
    uhr.now += 0.2
    pf.pass_begin(PROMPT)
    uhr.now += 5.0
    assert pf.busy(), "a long pass"
    pf.answered("a"), pf.pass_end(PROMPT)
    assert pf.busy(), "the first rounds of the answer are on their way"
    uhr.now += pf.SETTLE_S + 0.01
    assert not pf.busy() and pf.quiet_for() == pytest.approx(pf.SETTLE_S + 0.01)


def test_a_prompt_in_several_passes_is_one(uhr):
    pf.asked("a")
    for _ in range(3):
        pf.pass_begin(PROMPT)
        uhr.now += 1.0
        pf.pass_end(PROMPT)
        uhr.now += 0.4                                                                   # the next chunk is planned
        assert pf.busy()
    pf.answered("a")
    uhr.now += 0.2
    assert not pf.busy()


def test_who_waits_for_a_seat_holds_nobody_up(uhr):
    pf.asked("a")
    uhr.now += pf.WAITS_S + 0.01
    assert not pf.busy()
    pf.pass_begin(PROMPT)
    assert pf.busy()
    pf.pass_end(PROMPT)
    uhr.now += pf.SETTLE_S + 0.01
    assert pf.busy(), "somebody else's pass ended: the next plan may take him"
    uhr.now += pf.WAITS_S
    assert not pf.busy()


def test_rounds_of_an_answer_hold_nobody_up(uhr):
    pf.pass_begin(ROUND)
    assert not pf.busy()
    pf.pass_end(ROUND)
    assert not pf.busy()


def test_what_was_never_told_is_forgotten(uhr):
    pf.pass_begin(PROMPT)                                                                # (its result never came)
    pf.asked("gone")
    uhr.now += pf.FORGET_S + 1
    assert not pf.busy()
    for i in range(100):
        pf.asked(i)
    assert "gone" not in pf._waiting
    pf.pass_end(PROMPT), pf.pass_end(PROMPT)
    assert pf._st["flight"] == 0


def test_the_switch(uhr, monkeypatch):
    pf.asked("a")
    assert pf.hold()
    monkeypatch.setenv("FLLIPER_FORMHP_L3_PASS_FIRST", "0")
    assert not pf.hold() and pf.turn("write") == 0.0 and pf.busy()


# -- what goes on all the same --------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_prompts_without_a_pause_do_not_stop_it_for_good(uhr, monkeypatch):
    monkeypatch.setattr(pf._cv, "wait", lambda t=None: setattr(uhr, "now", uhr.now + 0.1), raising=False)
    pf.pass_begin(PROMPT)
    assert pf.turn("write") == pytest.approx(pf.MAX_WAIT_S, abs=0.2)
    assert not pf.hold(), "now it has a second"
    uhr.now += pf.OPEN_S + 0.01
    assert pf.hold()
    assert pf.STATS["beside_limit"] == 1 and pf.STATS["stood_write"] == 1


def test_a_server_that_ends_waits_for_no_prompt():
    pf.pass_begin(PROMPT)
    assert pf.turn("write", stop=lambda: True) < 0.05


def test_a_claim_that_failed_for_want_of_a_copy_opens(uhr):
    pf.asked("a")
    assert pf.hold()
    pf.need()
    assert not pf.hold() and pf.turn("write") == 0.0 and pf.STATS["beside_room"] == 1
    uhr.now += pf.NEED_S + 0.01
    pf.asked("b")
    assert pf.hold()
    wb.room_wait_enter()
    assert not pf.hold()
    wb.room_wait_exit()


def test_the_schedulers_word_goes_before_the_time_limit(uhr, monkeypatch):
    """It has looked: nothing without a copy has to leave the card for this prompt. So nobody works beside it, however long it takes; when it says nothing any more the limit counts again."""
    until = uhr.now + 60.0

    def wait(_s=None):
        uhr.now += 0.1
        if uhr.now < until and int(uhr.now * 10) % 15 == 0:                              # (a chunk every 1.5 s)
            pf.fits(5.0)

    monkeypatch.setattr(pf._cv, "wait", wait, raising=False)
    pf.pass_begin(PROMPT)
    pf.fits(5.0)
    pf._st["open"] = uhr.now + 1.0                                                       # (the limit had just opened)
    assert pf.hold()
    monkeypatch.setattr(pf, "FORGET_S", 1000.0)
    assert until + 3.0 < uhr.now + pf.turn("write") <= until + 5.3 and pf.STATS["beside_limit"] == 1


def test_the_last_word_counts(uhr):
    pf.pass_begin(PROMPT)
    pf.need(2.5)
    assert not pf.hold()
    pf.fits(5.0)
    assert pf.hold(), "what had to leave is safe by now"
    pf.need()
    assert not pf.hold(), "something leaves the card this moment, and finds no place"


def test_a_call_while_nobody_waits_is_not_for_the_next_prompt(uhr):
    """In the pauses the idle loop asks for places again and again. The writer is at work then."""
    pf.need(2.5)
    uhr.now += 0.1
    pf.asked("a")
    assert pf.hold()
    pf.need(2.5)
    assert not pf.hold()


def test_only_want_of_room_wakes_a_thread_that_stands(monkeypatch):
    woken = []
    monkeypatch.setattr(pf._cv, "notify_all", lambda: woken.append(1), raising=False)
    pf._st["standing"] = 1
    pf.asked("a"), pf.pass_begin(PROMPT), pf.answered("a"), pf.pass_end(PROMPT)
    assert not woken
    pf.need()
    assert woken == [1]
    pf._st["standing"] = 0
    pf.need()
    assert woken == [1]


def test_the_line_of_a_minute(uhr):
    assert pf.say() is None
    pf.STATS.update(stood=3, stood_write=2, stood_evict=1, ms=1500, longest=900, beside_room=4)
    assert pf.say() is None, "not yet a minute"
    uhr.now += 61
    pf.pass_begin(PROMPT)
    assert pf.say(lambda: pytest.fail("counted beside a prompt")) is None
    pf.pass_end(PROMPT)
    uhr.now += 1
    line = pf.say(lambda: (7, 7 * 2 ** 20))
    assert line.startswith(pf.MARK) and "stood 3 times" in line and "1.5 s together, 900 ms at the longest" in line and "4 because host RAM was wanted" in line and "7 pages, 7 MiB" in line
    uhr.now += 61
    assert pf.say() is None, "nothing happened since"


def _slices(monkeypatch, *slices):
    from flliper.srt import formhp_f2gil as gil

    monkeypatch.setattr(gil, "_SLICES", collections.deque(slices, maxlen=gil.SLICES_MAX)), monkeypatch.setattr(gil, "_OPEN", [None])
    return gil


def test_the_rounds_of_an_answer_while_the_writer_works_and_in_its_pauses(uhr, monkeypatch):
    """Rounds of 20 ms. The writer was at it from 100.000 to 100.050, and from 100.200 on it still is."""
    gil = _slices(monkeypatch, (100.000, 100.050))
    gil._OPEN[0] = 100.200
    rounds = ((99.970, 20.0, None), (100.025, 20.0, "with"), (100.048, 30.0, "with"), (100.065, 20.0, None), (100.100, 24.0, "without"), (100.180, 26.0, "without"), (100.230, 40.0, "with"))
    for end, ms, how in rounds:
        before = dict(pf.STATS)
        pf.answer_round(int(end * 1e9), ms)
        got = [k.removeprefix("rounds_") for k in ("rounds_with", "rounds_without") if pf.STATS[k] != before.get(k, 0)]
        assert got == ([how] if how else []), (end, ms)
    uhr.now += 61
    assert "rounds of answers while the writer worked: 3 of 30.00 ms, in its pauses: 2 of 25.00 ms" in pf.say(lambda: (0, 0))


def test_long_behind_the_writers_last_piece_a_round_says_nothing_about_it(monkeypatch):
    _slices(monkeypatch, (100.0, 100.05))
    pf.answer_round(int(101.0 * 1e9), 20.0), pf.answer_round(int(101.1 * 1e9), 20.0)
    assert pf.STATS["rounds_without"] == 1 and pf.STATS["rounds_with"] == 0


def test_the_two_clocks_are_one():
    """The rounds come with the card's time on the monotonic clock, the writer's pieces with ``time.perf_counter``."""
    assert abs(time.perf_counter() - time.monotonic()) < 0.01


def test_every_round_of_an_answer_is_handed_over(monkeypatch):
    from flliper.srt.speculative import formhp_round_run as rr

    got = []
    monkeypatch.setattr(pf, "answer_round", lambda end_ns, ms: got.append((end_ns, ms)))
    run = object.__new__(rr.RunDriver)
    run.lag, run._pub, run._unseen = 1, {}, 0
    body = inspect.getsource(rr.RunDriver._instrument)
    assert body.index("period = self.card_period(t)") < body.index("_beside_the_writer(self._pub.get(r - self.lag), period)") < body.index("HOSTIDLE.round(")
    for r, end_ns in ((7, 5_000_000_000), (8, 5_021_000_000)):
        t = types.SimpleNamespace(round=r, t_begin_ns=end_ns - 9_000_000, tag_ns={rr.TAG_BP: 0, rr.TAG_LAG: 9_000_000})
        period = run.card_period(t)
        if period is not None:
            rr._beside_the_writer(run._pub.get(r - run.lag), period)
    assert got == [(5_021_000_000, 21.0)], "the round that ended then, and how long the card had it"
    monkeypatch.setattr(pf, "answer_round", lambda *_: 1 / 0)
    rr._beside_the_writer(1, 1.0)                                                        # (an instrument never stops a round)
    monkeypatch.delitem(sys.modules, pf.__name__), monkeypatch.delattr(sys.modules[pf.__package__], "l3_pass_first")     # (as in a process that never had it)
    rr._beside_the_writer(1, 1.0)
    assert pf.__name__ not in sys.modules, "nor does it load anything in the middle of an answer"


# -- the writer's thread, the evictor's -----------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture()
def be(tmp_path, monkeypatch):
    monkeypatch.setenv("FLLIPER_PDFLIP_L3_WRITE_BEHIND_S", "0.05")
    monkeypatch.setenv("FLLIPER_HICACHE_FILE_BACKEND_EVICT_OFFPATH", "1")
    own.reset_for_tests()
    b = B._boot(tmp_path, monkeypatch, "boot1")
    b._evictor._on_evict, b._evictor._on_policy_evict = b._l3sec_on_evict, b._l3sec_on_policy_evict
    b._l3wb_armed = True
    yield b
    pf._reset()
    if getattr(b, "_l3wb_stop", None) is not None:
        b._l3wb_stop.set(), l3s.WAKE.set()
        b._l3wb_thread.join(5)
    own.reset_for_tests()


def _until(cond, s=8.0):
    t = time.monotonic()
    while not cond() and time.monotonic() - t < s:
        time.sleep(0.01)
    return cond()


def _written(be):
    return sum(R._on_disk(be, CHAINS[0]))


def test_the_writer_stands_for_a_prompt_and_goes_on_behind_it(be):
    pf.asked("a"), pf.pass_begin(PROMPT)
    B._prefill(be, CHAINS[0])
    assert be._l3_write_behind_start()
    time.sleep(0.6)
    assert _written(be) == 0, "beside the prompt nothing is written"
    pf.answered("a"), pf.pass_end(PROMPT)
    t = time.monotonic()
    assert _until(lambda: _written(be) == 8)
    assert time.monotonic() - t >= pf.SETTLE_S * 0.8
    assert pf.STATS["stood_write"] >= 1 and pf.STATS["longest"] >= 500


def test_the_writer_that_is_at_it_stops_at_the_next_slice(be, monkeypatch):
    B._prefill(be, CHAINS[0])
    n = []

    def quiet():
        n.append(1)
        if len(n) == 2:                                                                  # (the first question is the pass's own, the second the first slice's)
            pf.pass_begin(PROMPT)
        return be._l3wb_quiet()

    tot = be.l3_write_behind_pass(quiet=quiet)
    assert tot["paused"] == pf.WHY and tot["written"] == 0
    assert be._l3wb_next_wait(tot, 2.0, time.monotonic(), time.monotonic())[1] == be._l3wb_yield_s(), "it asks again at once, not at the next tick"
    pf.pass_end(PROMPT)
    pf._st["ended"] = float("-inf")
    assert O._pass(be)["written"] == 16


def test_the_writers_own_thread_asks_before_every_slice(be, monkeypatch):
    """A prompt that comes in the middle of a pass finds at most the slice under way beside it."""
    for c in CHAINS:
        B._prefill(be, c)
    slices, real = [], be._stat_stems

    def slow(stems):
        slices.append(len(stems))
        if len(slices) == 1:
            pf.asked("a"), pf.pass_begin(PROMPT)
        return real(stems)

    monkeypatch.setattr(be, "_stat_stems", slow)
    monkeypatch.setenv("FLLIPER_PDFLIP_L3_WRITE_BEHIND_SLICE_MS", "5000")                  # (one pass would get through with all of them)
    assert be._l3_write_behind_start()
    time.sleep(0.6)
    assert len(slices) == 1, slices
    pf.answered("a"), pf.pass_end(PROMPT)
    assert _until(lambda: all(all(R._on_disk(be, c)) for c in CHAINS))


def test_what_a_claim_asked_for_is_still_asked_for(be):
    """Of both arenas: the one the pass was at when the prompt came, and the one it did not get to."""
    B._prefill(be, CHAINS[0])
    want = {size: sorted(int(x) for x in O._slots(be, CHAINS[0], size)[:3]) for size in (B.KV_TOTAL, B.Q_TOTAL)}
    for size, slots in want.items():
        l3s.request(be._arenas[size], slots)
    n = []
    tot = be.l3_write_behind_pass(quiet=lambda: n.append(1) or (pf.WHY if len(n) > 1 else None))
    assert tot["paused"] == pf.WHY and {size: sorted(l3s.peek_urgent(be._arenas[size]).tolist()) for size in want} == want


def test_everybody_else_who_calls_the_writer_is_not_held_up(be):
    """The last drain before the server ends, above all."""
    pf.pass_begin(PROMPT)
    B._prefill(be, CHAINS[0])
    assert O._pass(be)["written"] == 16


def _fill(be, n=4):
    for c in CHAINS[:n]:
        B._prefill(be, c)
    O._pass(be)


def test_the_evictor_stands_for_a_prompt(be):
    ev = be._evictor
    ev.set_limits(max_size_bytes=1000 * FILE)
    _fill(be)
    had = ev._directory_bytes_locked()
    ev.eviction_ratio = 0.9
    pf.pass_begin(PROMPT)
    ev.max_size_bytes = int(had / 0.96)                                                  # past the mark that wakes it, not at the cap
    with ev._lock:
        ev._kick_bg_evictor_locked()
    time.sleep(0.5)
    assert ev._directory_bytes_locked() == had, "deleted beside the prompt"
    pf.pass_end(PROMPT)
    assert _until(lambda: ev._directory_bytes_locked() <= 0.9 * ev.max_size_bytes)
    assert pf.STATS["stood_evict"] >= 1


def test_a_directory_full_to_its_cap_does_not_wait(be):
    ev = be._evictor
    ev.set_limits(max_size_bytes=1000 * FILE)
    _fill(be)
    pf.pass_begin(PROMPT)
    ev.max_size_bytes = ev._directory_bytes_locked()
    with ev._lock:
        ev._kick_bg_evictor_locked()
    assert _until(lambda: pf.STATS["beside_cap"] >= 1 and ev._directory_bytes_locked() < ev.max_size_bytes, 4.0)


def test_room_ahead_of_need(be):
    ev = be._evictor
    ev.set_limits(max_size_bytes=1000 * FILE)
    _fill(be)
    ev.eviction_ratio, had = 0.9, ev._directory_bytes_locked()
    ev.max_size_bytes = int(had / 0.905)
    assert not ev.evict_ahead(), "so little is not worth it"
    ev.max_size_bytes = int(had / 0.93)
    assert be._l3_write_behind_start()                                                   # its thread asks behind every cycle, when nobody has waited for a second
    assert _until(lambda: ev._directory_bytes_locked() <= 0.9 * ev.max_size_bytes)


def test_no_room_ahead_while_somebody_asks(be, monkeypatch):
    called = []
    monkeypatch.setattr(be._evictor, "evict_ahead", lambda: called.append(1))
    monkeypatch.setattr(pf, "quiet_for", lambda now=None: 0.5)
    assert be._l3_write_behind_start()
    time.sleep(0.4)
    assert not called
    monkeypatch.setattr(pf, "quiet_for", lambda now=None: 1.5)
    assert _until(lambda: called)


def test_the_line_comes_from_the_writers_thread(be, monkeypatch):
    said = []
    B._prefill(be, CHAINS[0])
    monkeypatch.setattr(be, "l3_write_behind_pass", lambda **k: {})                      # (nothing gets its copy)
    monkeypatch.setattr(pf, "say", lambda behind=None: said.append(behind()))
    assert be._l3_write_behind_start()
    assert _until(lambda: said) and said[0] == (16, 8 * (B.KV_TOTAL + B.Q_TOTAL))


# -- a claim of host RAM -------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_a_claim_opens_the_gate_only_where_a_copy_would_help(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(os.path.dirname(__file__))
    S = _load("test_s109_backup_wall_aux_leaves_1020")
    p, arena, slots = S._unreferenced_full_arena(tmp_path)
    pf.asked("a")
    assert arena.ref_slots(slots, 1) == len(slots)                                       # somebody reads them all: with a copy they would stay just as well
    p._evict_for_claim(arena, 2)
    assert pf.hold()
    assert arena.ref_slots(slots, -1) == len(slots)
    S._write_behind(arena, p._backend._l3idx, slots[:2])
    p._evict_for_claim(arena, 2)
    assert pf.hold(), "it found its room"
    p._evict_for_claim(arena, 2)
    assert not pf.hold(), "pages nobody reads were in its way, and none has a copy"


# -- the calls ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_the_scheduler_calls_it():
    from flliper.srt.managers import scheduler as S
    from flliper.srt.managers.scheduler_components import batch_result_processor as P
    from flliper.srt.mem_cache import unified_radix_cache as U
    from flliper.srt.mem_cache.pool_host import arena_pool as A

    body = inspect.getsource(S.Scheduler._add_request_to_queue)
    assert body.index("_l3_pass_first.asked(") < body.index("_formhp_l3d.on_arrival(")
    body = inspect.getsource(S.Scheduler.run_batch)
    assert body.index("_l3_pass_first.pass_begin(batch)") < body.index("self._run_batch_forward(")
    body = inspect.getsource(S.Scheduler.process_batch_result)
    assert body.index("process_batch_result_prefill(batch, result)") < body.index("_l3_pass_first.pass_end(batch)")
    assert "_l3_pass_first.answered(" in inspect.getsource(P) and "_l3_pass_first.answered(" in inspect.getsource(U.UnifiedRadixCache.cache_finished_req)
    assert "_pf.need()" in inspect.getsource(A.ArenaMHAHostPool._evict_for_claim)
