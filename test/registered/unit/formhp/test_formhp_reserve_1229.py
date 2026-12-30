# SPDX-License-Identifier: Apache-2.0
"""FORMHP-RESERVE: what the owner of the card keeps free is not taken by the pass of a prompt, nor by a page that somebody lays between another one's look and his own. CPU only.

The widths are the real ones (ChunkFit.decide) and so is the question about the lent levels (LendRows' books through formhp_lend_rows._lent_back_bytes); the card is made of numbers."""
from __future__ import annotations

import os
import sys
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_chunk_fit_1026 as CF  # noqa: E402
from flliper.srt import formhp_blocking_sync as BS  # noqa: E402
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_lend_rows as LR  # noqa: E402
from flliper.srt import formhp_reserve as R  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as SH  # noqa: E402
from flliper.srt import formhp_vram_rest as rest  # noqa: E402
from flliper.srt.mem_cache import kv_vmm_backing as B  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")
MIB, PAGE = 1 << 20, 2 << 20


# -- a page and the look in front of it are one
class Driver:
    """Free bytes, torch's unused blocks, and a moment between being asked and being told: there another thread gets its turn."""

    def __init__(self, free, unused=0, moment=0.0):
        self.free, self.unused, self.moment, self.reads, self.least, self.lock = free, unused, moment, 0, free, threading.Lock()
        cuda = types.SimpleNamespace(current_device=lambda: 0, mem_get_info=self._info, memory_reserved=lambda: 9000 * MIB + self.unused, memory_allocated=lambda: 9000 * MIB, empty_cache=self._empty)
        self.torch = types.SimpleNamespace(cuda=cuda)
        self.driver = types.SimpleNamespace(CUresult=types.SimpleNamespace(CUDA_SUCCESS="ok", CUDA_ERROR_OUT_OF_MEMORY="oom"), cuMemCreate=self._create)

    def _info(self):
        self.reads += 1
        free = self.free
        time.sleep(self.moment)
        return free, 32607 * MIB

    def _empty(self):
        self.free, self.unused = self.free + self.unused, 0

    def _create(self, step, _prop, _flags):
        with self.lock:
            if self.free < step:
                return "oom", None
            self.free -= step
            self.least = min(self.least, self.free)
        return "ok", object()


@pytest.fixture
def driver(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")

    def make(*a, **kw):
        d = Driver(*a, **kw)
        monkeypatch.setattr(B, "torch", d.torch), monkeypatch.setattr(B, "_driver", lambda: d.driver), monkeypatch.setattr(B, "_no_second_try_bytes", lambda: 0)
        return d

    monkeypatch.setattr(B, "_WANTED", {"blocks": False, "n": 0, "given": 0})
    monkeypatch.setattr(BS, "_OWED", [None]), monkeypatch.setattr(BS, "_OWER", [None])
    for x in (B._CORRIDOR_SEEN, B._LEFT_BEHIND, B._LEFT):
        x.clear()
    yield make
    for x in (B._CORRIDOR_SEEN, B._LEFT_BEHIND, B._LEFT):
        x.clear()


def _lay(n, keep):
    """Up to ``n`` pages beside ``keep``. -> how many there were"""
    for i in range(n):
        try:
            with B.leaving(keep):
                B._mem_create_reclaiming(PAGE, None)
        except B.PageKept:
            return i
    return n


def test_pages_end_in_front_of_what_is_kept(driver):
    d = driver(600 * MIB)
    assert _lay(1000, 500 * MIB) == 50 and d.free == 500 * MIB
    assert B._mem_create_reclaiming(PAGE, None) is not None and d.free == 498 * MIB, "who does not say it takes what the driver gives, as ever"


def test_nobody_waits_for_the_card_with_the_lock_in_his_hand(driver):
    """Giving torch's unused blocks back does: the card may wait for the scheduler's thread, and that one for the lock. The parked handles of the arena cost no wait."""
    d, parked = driver(500 * MIB, unused=100 * MIB), [30 * MIB]
    assert _lay(1000, 500 * MIB) == 0 and d.unused == 100 * MIB

    def reclaim():
        n, parked[0] = parked[0], 0
        d.free += n
        return n

    with B.leaving(500 * MIB):
        assert B._mem_create_reclaiming(PAGE, None, reclaim=reclaim) is not None and d.free == 528 * MIB


@pytest.mark.parametrize("why", ["another program was faster", "a line above what is kept"])
def test_a_page_the_driver_refuses_lets_go_of_the_lock_before_it_waits_for_the_card(driver, monkeypatch, why):
    """Between the look and the page another program takes the memory. torch's blocks are wanted then, and the card gives them only when the scheduler's thread, who wants the lock himself, has had it."""
    d, had, order = driver(3000 * MIB, unused=400 * MIB), threading.Event(), []
    create, first = d._create, [True]

    def others(step, prop, flags):
        if first[0]:
            first[0] = False
            if why.startswith("another"):
                d.free = 0
        return create(step, prop, flags)

    d.driver.cuMemCreate = others
    if why.startswith("a line"):                                 # (the old line, 1 104 MiB: FLLIPER_FORMHP_KV_VMM_LATE_RETURN=0)
        monkeypatch.setattr(B, "_late_return_on", lambda: False)
        monkeypatch.setattr(B, "_corridor_law_floor_bytes", lambda: 2999 * MIB)

    def scheduler():
        with B._LOOK_AND_TAKE:
            order.append("scheduler")
            had.set()

    def empty():
        threading.Thread(target=scheduler, daemon=True).start()
        assert had.wait(5), "the card waits for a thread that waits for the lock"
        order.append("blocks")
        d._empty()

    d.torch.cuda.empty_cache = empty
    with B.leaving(100 * MIB):
        assert B._mem_create_reclaiming(PAGE, None) is not None
    assert order == ["scheduler", "blocks"] and d.unused == 0 and getattr(B._LEAVES, "turn", 0) == 0
    assert d.free == (398 if why.startswith("another") else 3398) * MIB


def test_a_page_that_is_not_there_after_all_is_refused_once_and_for_all(driver):
    """What another program has taken stays taken: what is left is the owner's, or nothing, and nobody asks round and round."""
    d, back = driver(3000 * MIB, unused=50 * MIB), []
    create = d._create

    def others(step, prop, flags):
        d.free = 0
        return create(step, prop, flags)

    d.driver.cuMemCreate, d.torch.cuda.empty_cache = others, lambda: (back.append(1), d._empty())
    with B.leaving(100 * MIB), pytest.raises(B.PageKept):
        B._mem_create_reclaiming(PAGE, None)
    assert back == [1]
    d.free, d.driver.cuMemCreate = 3000 * MIB, lambda *a: ("oom", None)
    with B.leaving(100 * MIB), pytest.raises(RuntimeError, match="oom"):
        B._mem_create_reclaiming(PAGE, None)                     # (a driver that refuses beside free memory: asked in both turns, and named)
    assert back == [1, 1]


class Drafter:
    """The card empties torch's blocks one by one, and each waits until the card is through. A round is launched behind the first of them: its drafter waits for a word of the scheduler's thread, or gives up."""

    def __init__(self, d, out):
        self.d, self.word, self.lost, self.calls, self.launches = d, threading.Event(), [], 0, not out
        if not out:                                              # (no word is out when the page thread asks)
            self.word.set()

    def empty(self):
        self.calls += 1
        for _block in range(2):
            if not self.word.wait(1.0):
                self.lost.append(1)
                self.word.set()
            if self.launches:
                self.launches = False
                self.word.clear()
        self.d._empty()


def _another_program_was_faster(d):
    create, faster = d._create, [True]

    def others(*a):
        if faster[0]:
            faster[0], d.free = False, 0
        return create(*a)

    d.driver.cuMemCreate = others
    return faster


def _page_beside(lock, got, keep):
    """The page thread asks for one with ``lock`` in his hand; the scheduler's thread comes to that lock (a round's look at the free bytes) and can hand over nothing in front of it. -> what the page thread got"""
    began = threading.Event()

    def beside():
        with lock:
            began.set()
            try:
                with B.leaving(keep):
                    got.append(B._mem_create_reclaiming(PAGE, None))
            except RuntimeError as exc:
                got.append(exc)

    threading.Thread(target=beside, daemon=True).start()
    assert began.wait(20)
    with lock:
        return got[-1]


@pytest.mark.parametrize("keep", [0, 100 * MIB], ids=["no reserve", "with one"])
@pytest.mark.parametrize("out", [True, False], ids=["a word is out", "none is, and a round starts between two blocks"])
@pytest.mark.parametrize("as_it_was", [None, "whatever is owed", "when nothing is owed at the moment"], ids=["as it is", "MUTANT: whatever is owed", "MUTANT: when nothing is owed at the moment"])
def test_a_page_thread_that_holds_a_lock_of_every_round_does_not_wait_for_the_card(driver, monkeypatch, keep, out, as_it_was):
    """Refused a page it does not give torch's blocks back: the page stays refused, the scheduler's thread does it in its next turn, and the page is there when it is asked for again. Before, all of them stood until the drafter
    gave up; and that nothing is owed when he asks does not help."""
    d, lock, got = driver(3000 * MIB, unused=400 * MIB), threading.Lock(), []
    c, faster = Drafter(d, out), _another_program_was_faster(d)
    d.torch.cuda.empty_cache = c.empty
    BS.owe(lambda: c.word.set() or True, lambda: not c.word.is_set())
    if as_it_was:
        monkeypatch.setattr(BS, "OWED_WAIT_S", 0.05)
        monkeypatch.setattr(B, "may_empty_card", (lambda: True) if as_it_was == "whatever is owed" else BS.nothing_owed)
    first = _page_beside(lock, got, keep)
    if as_it_was and not (out and as_it_was.startswith("when")):
        assert c.lost == [1] and not isinstance(first, RuntimeError)
        return
    assert isinstance(first, RuntimeError) and not c.lost and c.calls == 0 and d.unused == 400 * MIB
    if as_it_was:
        return                                                   # (a word was out, and he saw it: that much was right before)
    assert B.blocks_wanted() and B._WANTED["n"] == 1
    c.launches = False                                           # (the scheduler's thread is here, and launches nothing meanwhile)
    assert B.give_blocks() == 400 * MIB and c.calls == 1 and not c.lost and c.word.is_set() and not B.blocks_wanted()
    d.free = 3000 * MIB
    B._LEFT.clear(), B._CORRIDOR_SEEN.clear()
    assert not isinstance(_page_beside(lock, got, keep), RuntimeError)
    assert B.give_blocks() == 0 and c.calls == 1, "nobody wants any"


def test_blocks_go_back_once_the_word_is_due_and_only_where_there_are_any(driver, monkeypatch):
    d, due = driver(0, unused=400 * MIB), []
    monkeypatch.setattr(BS, "OWED_WAIT_S", 0.01)
    BS.owe(lambda: bool(due))
    B._WANTED["blocks"] = True
    assert B.give_blocks() == 0 and d.unused == 400 * MIB and B.blocks_wanted(), "not yet: in the next turn"
    due.append(1)
    assert B.give_blocks() == 400 * MIB and d.free == 400 * MIB and not B.blocks_wanted()
    d.unused = 30 * MIB
    B._WANTED["blocks"] = True
    assert B.give_blocks() == 0 and d.unused == 30 * MIB and not B.blocks_wanted(), "not worth it"
    d.unused = 400 * MIB
    B._LEFT_BEHIND[B._corridor_device_key()] = 380 * MIB         # (the last return left these: they lie in the graphs' own pools)
    B._WANTED["blocks"] = True
    assert B.give_blocks() == 0 and d.unused == 400 * MIB and not B.blocks_wanted()


def test_where_no_thread_hands_the_card_words_the_page_thread_does_it_itself(driver):
    d, lock, got = driver(3000 * MIB, unused=400 * MIB), threading.Lock(), []
    _another_program_was_faster(d)
    assert not isinstance(_page_beside(lock, got, 0), RuntimeError) and d.unused == 0 and not B.blocks_wanted()
    BS.owe(lambda: True)
    BS.owe(None)                                                 # (an answer is over; the next one's rounds may begin while the blocks go back)
    d.unused, d.free = 400 * MIB, 0
    assert isinstance(_page_beside(lock, got, 0), RuntimeError) and d.unused == 400 * MIB and B.blocks_wanted()


def test_nothing_kept_nobody_asked(driver):
    a = driver(3000 * MIB)
    for _ in range(100):
        B._mem_create_reclaiming(PAGE, None)
    b = driver(3000 * MIB)
    B._CORRIDOR_SEEN.clear()
    assert _lay(100, 0) == 100 and b.free == a.free and b.reads == a.reads
    assert type(rest.leaving()).__name__ == "nullcontext"


def test_far_above_the_line_one_look_stands_for_many_pages(driver):
    d = driver(8000 * MIB)
    _lay(200, 500 * MIB)
    assert d.reads < 60


@pytest.mark.parametrize("one", [True, False], ids=["", "MUTANT: the look and the page are two"])
def test_two_threads_that_lay_pages_do_not_meet_in_what_is_kept(driver, monkeypatch, one):
    """A level of experts and a chunk of a conversation, each on its thread, each with a look of its own."""
    d = driver(560 * MIB, moment=0.0005)
    if not one:
        import contextlib

        monkeypatch.setattr(B, "_LOOK_AND_TAKE", contextlib.nullcontext())
    ts = [threading.Thread(target=_lay, args=(100, 500 * MIB)) for _ in range(4)]
    [t.start() for t in ts], [t.join() for t in ts]
    assert (d.least >= 500 * MIB) is one


# -- a pass
class Lend:
    """The lend's books, and whether its levels come when they are asked."""

    level_bytes, disabled = 424 * MIB, None

    def __init__(self, card, levels, comes):
        self.card, self.n, self.comes, self.late, self.asked, self.stats = card, levels, comes, None, 0, {}

    def lent_levels(self):
        return self.n

    claimed_levels = lent_levels

    def unbacked_any(self):
        return False

    def go(self, n=None):
        n = self.n if n is None else n
        self.n, self.card.free = self.n - n, self.card.free + n * self.level_bytes


class House:
    """A scheduler with a prompt that waits; ``turn`` = what one of its turns does about it."""

    def __init__(self, monkeypatch, free, kept, levels=0, comes=True, others=0, half=False, need=lambda rows: (300 + rows // 4) * MIB):
        self.card, self.now, self.away, self.aborted = CF._Torch.cuda, 1000.0, [], []
        self.card.free, self.card.reserved, self.card.alloc, self.card.peak = free * MIB, 0, 0, 0
        self.card.empty_cache = staticmethod(lambda: None)
        import torch

        for name in ("mem_get_info", "memory_reserved", "memory_allocated", "max_memory_reserved", "max_memory_allocated", "reset_peak_memory_stats", "empty_cache"):
            monkeypatch.setattr(torch.cuda, name, getattr(self.card, name))
        CF._fresh_helpers()
        monkeypatch.setattr(cf, "plan_need_bytes", need), monkeypatch.setattr(cf, "effective_need_bytes", lambda rows, *a, **k: need(rows))
        monkeypatch.setattr(cf, "side_transient_bytes", lambda: (0, 0)), monkeypatch.setattr(cf, "fill_transient_bytes", lambda: 0)
        monkeypatch.setitem(cf._USER_RESERVE, "bytes", kept * MIB)
        self.lend = Lend(self.card, levels, comes) if levels else None
        monkeypatch.setitem(LR._INSTALLED, "lend", self.lend)
        monkeypatch.setattr(LR, "job_stuck_s", lambda _d: 0.0)
        monkeypatch.setattr(SH, "_armed_exchange_driver", lambda: None), monkeypatch.setattr(SH, "_lend_before_prefill", self._ask)
        monkeypatch.setattr(LR, "before_prefill", lambda *a, **k: self._ask())
        monkeypatch.setattr(R.time, "monotonic", lambda: self.now)
        monkeypatch.setitem(SH.HAUS_CHAIN, "park", False)
        R.reset_for_tests()
        self.fit = cf.ChunkFit(16384, 64)
        req = types.SimpleNamespace(rid="r", origin_input_ids=list(range(5000)))
        send = types.SimpleNamespace(send_output=lambda out, _r: self.away.append(out))
        self.sched = types.SimpleNamespace(_formhp_chunk_fit=self.fit, waiting_queue=[] if half else [req], chunked_req=req if half else None, running_batch=types.SimpleNamespace(reqs=[object()] * others),
                                           ipc_channels=types.SimpleNamespace(send_to_tokenizer=send), abort_request=self.aborted.append)
        self.side = [0, 0, 0]                                        # what might start beside a pass, the staging of the exchange, and what is promised to the experts' fill
        monkeypatch.setattr(cf, "side_transient_bytes", lambda: (self.side[0], self.side[1])), monkeypatch.setattr(cf, "fill_transient_bytes", lambda: self.side[2])

    def _ask(self):
        if self.lend is not None:
            self.lend.asked += 1
            if self.lend.comes:
                self.lend.go()

    def turn(self, dt=0.05):
        """-> the rows of the pass that is launched, None = no prompt in this turn"""
        self.now += dt
        SH.HAUS_CHAIN["park"], self.fit.sized = False, None
        if hasattr(R, "in_turn"):
            R.in_turn(self.sched)
        w = self.fit.decide(1, first_rem=5000)
        if R.holds(self.sched) or SH.HAUS_CHAIN["park"]:
            return None
        return w

    def until(self, most=400):
        for i in range(most):
            w = self.turn()
            if w is not None or self.away or self.aborted:
                return w, (i + 1) * 0.05
        return None, None


def test_a_pass_that_fits_is_asked_nothing(monkeypatch):
    x = House(monkeypatch, free=6000, kept=2000)
    w = x.turn()
    assert w >= 2500 and x.card.free - (300 + w // 4) * MIB >= 2000 * MIB and not R.STATS["held"]


def test_who_keeps_nothing_free_is_asked_nothing(monkeypatch):
    """Whatever stands on the card: the pass runs as it did, one page at the least."""
    x = House(monkeypatch, free=100, kept=0, levels=2, comes=False)
    monkeypatch.setattr(cf.ChunkFit, "lacks", staticmethod(lambda _s: 1 / 0))
    assert x.turn() is not None and x.fit.sized is None and x.lend.asked == 0


def test_levels_that_come_are_waited_for_and_the_pass_is_as_wide_as_ever(monkeypatch):
    x = House(monkeypatch, free=2100, kept=2000, levels=6)
    w = x.turn()
    assert w > 2048 and x.lend.n == 0 and x.card.free - (300 + w // 4) * MIB >= 2000 * MIB and not R.STATS["held"]


def test_levels_that_do_not_come_make_the_next_pass_narrower_and_nobody_waits_on(monkeypatch):
    x = House(monkeypatch, free=3000, kept=2000, levels=6, comes=False)
    assert x.turn() is None and x.lend.late == 6
    w = x.turn()
    assert w is not None and 64 <= w < 2800 and x.card.free - (300 + w // 4) * MIB >= 2000 * MIB, w
    asked = x.lend.asked
    assert x.turn() == w and x.lend.asked == asked, "who has not come is not waited for in front of every pass"
    x.lend.go(1)
    assert x.turn() is not None and x.lend.late is None or x.lend.late == 5


def test_a_prompt_that_has_no_page_alone_is_refused_with_what_is_missing(monkeypatch, caplog):
    x = House(monkeypatch, free=2200, kept=2000, levels=1, comes=False)
    w, after = x.until()
    assert w is None and R.GIVE_UP_S <= after < R.GIVE_UP_S + 1 and not x.sched.waiting_queue
    why = x.away[0].finished_reason
    assert why["status_code"] == 503 and "116 MiB are missing" in why["message"] and "2000 MiB that are kept free" in why["message"] and "RESERVE_MIB=1884 instead of 2000" in why["message"], why
    assert "1 levels of experts are lent, 424 MiB" in caplog.text and "its next 64 rows are priced at 316 MiB, by the plan" in caplog.text and x.lend.asked > 1


@pytest.mark.parametrize("held_up", [{"_formhp_vision_air_wait": {"picture"}}, {"_formhp_vision_air_behind": {"picture"}}])
def test_whose_picture_waits_for_room_is_not_the_one_who_is_refused(monkeypatch, held_up):
    """He stands first in the queue and no pass is read for him: the one behind him is asked about, waits, and is refused if he has no page. Is everybody of the queue held up so, nobody is asked."""
    x = House(monkeypatch, free=900, kept=640)
    first, second = types.SimpleNamespace(rid="picture", origin_input_ids=[1] * 50), x.sched.waiting_queue[0]
    x.sched.waiting_queue.insert(0, first)
    for name, rids in held_up.items():
        setattr(x.sched, name, rids)
    w, after = x.until()
    assert w is None and R.GIVE_UP_S <= after < R.GIVE_UP_S + 1
    assert x.sched.waiting_queue == [first] and len(x.away) == 1 and x.away[0].rid == second.rid
    x.turn()
    assert not R._WAITS and x.sched.waiting_queue == [first] and len(x.away) == 1


def test_beside_others_it_waits_and_goes_when_they_have_ended(monkeypatch):
    x = House(monkeypatch, free=2200, kept=2000, others=1)
    assert x.until(most=1200) == (None, None) and not x.away
    x.sched.running_batch.reqs.clear()
    x.card.free = 5000 * MIB
    assert x.turn() is not None and not R._WAITS


def test_as_long_as_something_becomes_less_nobody_is_refused(monkeypatch):
    x = House(monkeypatch, free=2010, kept=2000)
    for _ in range(4):
        for _ in range(80):
            assert x.turn() is None and not x.away
        x.card.free += 60 * MIB
    x.card.free += 100 * MIB
    assert x.turn() == 64


def test_a_pass_that_carries_more_than_was_foreseen_is_named(monkeypatch, caplog):
    x = House(monkeypatch, free=4000, kept=2000)
    assert x.turn() is not None
    R.launched(x.sched)
    assert "of what is kept free" not in caplog.text and x.fit.passed is None
    assert x.turn() is not None
    b = x.fit._booked_as
    x.fit._booked_as = (*b[:4], b[4] + 3000 * MIB)                  # (its batch reads what the cache was thought to have)
    R.launched(x.sched)
    assert "of what is kept free" in caplog.text and R.STATS["taken"] == 1


def test_a_half_read_prompt_stays_where_it_is_and_is_answered_in_the_end(monkeypatch):
    x = House(monkeypatch, free=2200, kept=2000, half=True)
    assert x.turn() is None and SH.HAUS_CHAIN["park"], "its rows are not given back, it takes none"
    w, after = x.until()
    assert w is None and SH.HAUS_CHAIN["park"] and after >= R.GIVE_UP_S - 1 and x.aborted[0].rid == "r" and x.aborted[0].finished_reason["status_code"] == 503


def test_a_width_that_ran_before_does_not_reach_into_what_is_kept(monkeypatch):
    """The floor: 8 192 rows had run, the pool that made that possible has gone."""
    x = House(monkeypatch, free=4000, kept=2000)
    monkeypatch.setattr(cf, "_pool_credit", lambda rows: 0)
    x.fit._good, x.fit._good_credit, x.fit._good_reqs = (8192, 1000 * MIB), 0, 1
    w = x.turn()
    assert w is not None and x.card.free - (300 + w // 4) * MIB >= 2000 * MIB, w


# -- how long somebody waits
def _asks(rid, n=5000):
    return types.SimpleNamespace(rid=rid, origin_input_ids=list(range(n)))


def test_who_waited_beside_others_is_not_refused_the_moment_they_end(monkeypatch):
    """What they had is just going back. The five seconds are those in which nobody else is served."""
    x = House(monkeypatch, free=2200, kept=2000, others=1)
    assert x.until(most=600) == (None, None)                         # 30 s
    x.sched.running_batch.reqs.clear()
    for _ in range(20):
        assert x.turn() is None and not x.away, "refused while the memory is on its way"
    x.card.free = 5000 * MIB
    assert x.turn() is not None and not x.away


def test_and_is_refused_five_seconds_later_if_nothing_comes(monkeypatch):
    x = House(monkeypatch, free=2200, kept=2000, others=1)
    x.until(most=600)
    x.sched.running_batch.reqs.clear()
    w, after = x.until()
    assert w is None and x.away and R.GIVE_UP_S <= after < R.GIVE_UP_S + 1


def test_a_server_that_stood_still_has_not_waited(monkeypatch):
    x = House(monkeypatch, free=2200, kept=2000)
    for _ in range(80):
        x.turn()
    assert x.turn(dt=40.0) is None and not x.away
    w, after = x.until()
    assert x.away and R.GIVE_UP_S - 0.5 <= after < R.GIVE_UP_S + 1


@pytest.mark.parametrize("dt", [1.5, 3.0, 30.0])
def test_turns_that_are_all_slow_end_too(monkeypatch, dt):
    x, n = House(monkeypatch, free=2200, kept=2000), 0
    while not x.away and n < 20:
        x.turn(dt=dt)
        n += 1
    assert x.away and n <= 1 + R.UNSEEN + 5 / dt + 1


def test_the_time_that_is_waited_for_levels_is_no_pause(monkeypatch):
    """Alone, every turn asks for them and waits up to two seconds."""
    x = House(monkeypatch, free=2200, kept=2000)
    ask = SH._lend_before_prefill
    monkeypatch.setattr(SH, "_lend_before_prefill", lambda: (ask(), setattr(x, "now", x.now + 2.0)))
    t0, (w, _) = x.now, x.until()
    assert x.away and x.now - t0 <= R.GIVE_UP_S + 2.2


def test_somebody_who_is_read_in_between_counts_for_whoever_waits(monkeypatch):
    """Two in the queue, and its order changes: each has his own clock, and one that is let through is somebody who is served."""
    x = House(monkeypatch, free=2200, kept=2000)
    small, first = _asks("small", 60), x.sched.waiting_queue[0]
    for i in range(80):                                              # 4 s: each looked at in every other turn
        x.sched.waiting_queue[:] = [first, small] if i % 2 else [small, first]
        x.turn()
    assert not x.away and {k: round(x.now - v["t0"]) for k, v in R._WAITS.items()} == {"r": 4, "small": 4}
    x.card.free, was = 5000 * MIB, x.card.free
    x.sched.waiting_queue[:] = [small, first]
    assert x.turn() is not None
    x.sched.waiting_queue[:], x.card.free = [first], was
    w, after = x.until()
    assert x.away[0].rid == "r" and R.GIVE_UP_S - 0.5 <= after < R.GIVE_UP_S + 1


def test_who_has_left_is_forgotten(monkeypatch):
    x = House(monkeypatch, free=2200, kept=2000, others=1)
    x.turn()
    assert set(R._WAITS) == {"r"}
    x.sched.waiting_queue[:] = [_asks("next")]
    x.turn()
    assert set(R._WAITS) == {"next"}


# -- what might start is no reason to hold anybody
@pytest.mark.parametrize("post", [0, 1], ids=["a copy-down", "the exchange's staging"])
def test_what_might_start_beside_a_pass_holds_nobody(monkeypatch, post):
    x = House(monkeypatch, free=2400, kept=2000)                     # (a page: 316 MiB, 84 are left)
    x.side[post] = 256 * MIB
    assert x.turn() == 64 and not R.STATS["held"] and not x.away


def test_and_makes_it_narrower_as_ever(monkeypatch):
    x = House(monkeypatch, free=3000, kept=2000)
    w = x.turn()
    x.side[1] = 256 * MIB
    n = x.turn()
    assert 64 <= n < w and x.card.free - (300 + n // 4 + 256) * MIB >= 2000 * MIB


def test_nor_is_it_taken_off_for_more_than_it_was_booked_at(monkeypatch, caplog):
    """The exchange may stage more beside a pass that leaves room, up to what it was seen to take (256 -> 1024 MiB): that is worked out with the lent levels counted as given back. They do not come, and 400 MiB would take 300 of
    what is kept."""
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    books = []
    monkeypatch.setattr(SC, "measured_uncapped_stage_bytes", lambda: 1024 * MIB), monkeypatch.setattr(SC, "set_pass_stage_book", books.append)
    x = House(monkeypatch, free=2100, kept=2000, levels=7, comes=False, need=lambda rows: 400 * MIB)
    monkeypatch.setattr(cf, "_effective_raw", lambda rows, *a, **k: 400 * MIB)      # (what is left beside the pass is reckoned with this one)
    x.side[1] = 256 * MIB
    assert x.turn() is None and books[-1] == 1024 * MIB and x.lend.late == 7
    assert "for a pass that needs 300 MiB more beside the 2000 MiB kept free" in caplog.text


def test_what_is_promised_does(monkeypatch):
    x = House(monkeypatch, free=2400, kept=2000)
    x.side[2] = 256 * MIB
    assert x.turn() is None and R.STATS["held"] == 1
    x.side[2] = 0
    assert x.turn() == 64


# -- the experts that are lent as a room
class Rows:
    """The arena of the 5090 whose rows give a room up: what is given up is free at the driver."""

    k, room_plain, room_owed, tokens = 200, False, False, 0

    def __init__(self, card, rows, standing=0):
        self.card, self.rows, self.transient, self.calls = card, rows * MIB, standing * MIB, []
        self.arena = types.SimpleNamespace(mapped=lambda k: int(k) * 64 * MIB, slots_boot=200)

    def set_transient(self, n):
        n = min(int(n), self.rows)
        self.calls.append(n // MIB)
        self.card.free, self.transient = self.card.free + n - self.transient, n


def _rows(monkeypatch, x, rows, standing=0):
    from flliper.srt import formhp_kv_elastic as KE
    from flliper.srt import formhp_vram_haus as VH
    from flliper.srt import formhp_vram_mapper as VM

    ex = Rows(x.card, rows, standing)
    monkeypatch.setattr(KE, "installed", lambda: ex), monkeypatch.setattr(VM, "frei", lambda card=0, why="": x.card.free / MIB)
    monkeypatch.setattr(cf, "room_ceiling_bytes", lambda _ex: 8000 * MIB)
    house = VH.Haushalt(0, 32607.0)
    house.state = VH.STANDING if standing else VH.IDLE
    monkeypatch.setattr(VH, "enabled", lambda: True), monkeypatch.setattr(VH, "get", lambda card=0: house)
    return ex


@pytest.mark.parametrize("standing", [0, 640], ids=["nothing is lent", "a room stands between two passes"])
def test_the_experts_are_asked_before_a_prompt_is_refused(monkeypatch, standing):
    """116 MiB are missing: two slots of rows, whatever the household takes for there already, and not one more."""
    x = House(monkeypatch, free=2200, kept=2000)
    ex = _rows(monkeypatch, x, rows=8000, standing=standing)
    monkeypatch.setattr(cf.ChunkFit, "room", lambda *a, **k: 0)
    w, after = x.until()
    assert w is not None and not x.away and after <= R.GO_S + 0.2
    assert ex.calls[-1] == standing + 128 and x.card.free - (300 + w // 4) * MIB >= 2000 * MIB


def test_and_if_they_have_not_enough_he_is_refused_and_told_what_is_missing_then(monkeypatch):
    x = House(monkeypatch, free=2200, kept=2000)
    _rows(monkeypatch, x, rows=64)
    w, after = x.until()
    assert w is None and "52 MiB are missing" in x.away[0].finished_reason["message"] and after < 2 * R.GIVE_UP_S


@pytest.mark.parametrize("gives,asked", [(8000, True), (64, False)])
def test_beside_others_they_are_asked_only_if_that_is_enough(monkeypatch, gives, asked):
    x = House(monkeypatch, free=2200, kept=2000, others=1)
    ex = _rows(monkeypatch, x, rows=gives)
    monkeypatch.setattr(cf, "room_ceiling_bytes", lambda _ex: gives * MIB)
    w, _ = x.until(most=100)
    assert bool(ex.calls) is asked and (w is not None) is asked


# -- his turn
def test_after_a_minute_nobody_who_came_later_goes_past(monkeypatch):
    """The queue's order puts those in front whose text is in the cache. They fit, he does not. Once those have ended who ran when his minute was over he stands in front, whatever the order says, and is read when the last one
    has ended."""
    x = House(monkeypatch, free=2200, kept=2000, others=0)
    him, run, past, n = x.sched.waiting_queue[0], x.sched.running_batch.reqs, [], 0
    run.append(_asks("long answer"))
    lacks = cf.ChunkFit.lacks
    monkeypatch.setattr(cf.ChunkFit, "lacks", staticmethod(lambda sized: lacks(sized) if x.sched.waiting_queue[0] is him else 0))
    for i in range(4000):                                            # 200 s, and every second somebody comes who is ready after two
        if i % 20 == 0:
            n += 1
            x.sched.waiting_queue.insert(0, _asks(f"new{n}", 60))    # (in front: that is the order)
        run[:] = [r for r in run if getattr(r, "ends", 1e18) > x.now]
        w = x.turn()
        if w is not None:
            r = x.sched.waiting_queue.pop(0)
            if r is him:
                break
            r.ends = x.now + 2.0
            run.append(r), past.append((round(x.now - 1000.0), r.rid))
        if i == 1800:                                                # (after 90 s; till then everybody goes past)
            assert past[-1][0] >= 88
            run[:] = [r for r in run if r.rid != "long answer"]
        if not run:
            x.card.free = 5000 * MIB
    assert r is him and past[-1][0] <= 91 and x.now - 1000.0 < 95, (past[-3:], x.now)


def test_two_who_have_their_turn_go_in_the_order_they_came(monkeypatch):
    x = House(monkeypatch, free=2200, kept=2000)
    a, b, c = _asks("a"), _asks("b"), _asks("c")
    R._WAITS.update({r.rid: {"t0": t, "front": None} for r, t in ((b, 900.0), (a, 910.0), (c, 950.0))})
    q = x.sched.waiting_queue = [c, _asks("d"), a, b]
    R.in_turn(x.sched)
    assert [r.rid for r in q] == ["b", "a", "c", "d"]


def test_the_scheduler_asks_behind_every_order_of_its_queue_and_in_front_of_the_width():
    """Whatever sorts the queue later would undo it, and a width that was worked out before would be somebody else's."""
    from pathlib import Path

    text = (Path(SH.__file__).parent / "managers" / "scheduler.py").read_text()
    body = text[text.index("def _get_new_batch_prefill_raw("):]
    steps = ["self.policy.calc_priority(self.waiting_queue", "self._apply_uniform_head_order(", "self._pdflip_prio_age_order()", "_pdflip_skip_first.order(", "self._pdflip_sa_exclude_displaced(", "_formhp_reserve.in_turn(self)",
             "_formhp_hooks.chunk_fit_width(self", "_formhp_reserve.holds(self)", "for req in self.waiting_queue:"]
    at = [body.index(x) for x in steps]
    assert at == sorted(at) and text.count("_formhp_reserve.in_turn(self)") == 1


def test_nobody_waits_and_the_queue_is_as_it_was(monkeypatch):
    x = House(monkeypatch, free=6000, kept=2000)
    x.sched.waiting_queue = types.MappingProxyType({})               # (not even looked at)
    R.in_turn(x.sched)


# -- the look in front of a page
def test_a_card_that_cannot_be_read_is_named_and_the_driver_decides(driver, monkeypatch):
    from flliper.srt import formhp_swallowed as sw

    d, heard = driver(3000 * MIB), []
    monkeypatch.setattr(sw, "note_poison", lambda where, exc: heard.append((where, str(exc))))
    d.torch.cuda.mem_get_info = lambda: (_ for _ in ()).throw(RuntimeError("CUDA error: unspecified launch failure"))
    with B.leaving(100 * MIB):
        assert B._mem_create_reclaiming(PAGE, None) is not None
    assert heard == [("the look in front of a page", "CUDA error: unspecified launch failure")]
