# SPDX-License-Identifier: Apache-2.0
"""FORMHP-TALKS: what the conversations of a server have on the card, as much of it as each of them needs (formhp_talks). Here its arithmetic, with the tables of DeepSeek-V4.1 at the checkpoint's sizes and pages that are
only counted; what a model computes on such memory is in the suites of the models (test_deepseek_v41_tables_1228)."""
import threading
import time
import types

import pytest
import torch

from flliper.srt import formhp_blocking_sync as BS
from flliper.srt import formhp_chunk_fit, formhp_hostkv, formhp_vram_ledger
from flliper.srt import formhp_kv_index_vmm as KI
from flliper.srt import formhp_lend_rows as LR
from flliper.srt import formhp_lend_vmm as VMM
from flliper.srt import formhp_talks as TK
from flliper.srt import formhp_talks_ram as RAM

MIB = 1 << 20


# ---- how much there is ---------------------------------------------------------------------------------------------------------------------------------
#: the checkpoint's: a row of 288 bytes and a key of 128, one a token in block 20's tables, one two tokens in the others'
REAL, WHOLE = {2: 2, 8: 2, 14: 2, 20: 1}, 1048576


def shapes(ratios=REAL, ctx=WHOLE, wide=6, row=288, key=128):
    return [x for s, r in ratios.items() for x in (TK.Part(("rows", s), (ctx + wide) // r + 1, row, r, torch.uint8), TK.Part(("keys", s), (ctx + wide) // r + 1, key, r, torch.uint8))]


class Counted:
    """Pages of the card's own size, only counted."""

    def __init__(self):
        self.ref, self.g, self.dev, self.room = {}, 2 * MIB, None, None
        self.granule = self.g

    def _all(self, spans):
        return [p for _f, lo, hi in spans for p in range(lo // self.g, -(-hi // self.g))]

    def claim_many(self, spans):
        if self.room is not None and len(set(self._all(spans)) - set(self.ref)) > self.room - len(self.ref):
            raise RuntimeError("cuMemCreate: CUDA_ERROR_OUT_OF_MEMORY")
        for p in self._all(spans):
            self.ref[p] = self.ref.get(p, 0) + 1

    def release_many(self, spans, fence=None):
        for p in self._all(spans):
            self.ref[p] -= 1
            if not self.ref[p]:
                del self.ref[p]

    def committed_bytes(self):
        return len(self.ref) * self.g


def counted(talks=1, chunk=32768, worker=None):
    return TK.Talks(Counted(), shapes(), WHOLE + 6, talks, chunk, worker=worker or types.SimpleNamespace(run=lambda f: f()))


@pytest.mark.parametrize("tokens,mib", [(1, 65), (10_000, 65), (32_768, 65), (32_769, 97.5), (100_000, 162.5), (262_144, 292.5), (1_048_576, 1040)])
def test_a_conversation_has_the_memory_of_its_tokens_and_a_chunk(tokens, mib):
    t = counted()
    t.open(0, tokens)
    assert abs(t.bytes_of(t.upto[0]) / MIB - mib) < 0.02 and abs(t.idle_bytes() / MIB - (1040 - mib)) < 0.02 and t.owed_bytes() == 0
    assert 0 <= t.vf.committed_bytes() - t.bytes_of(t.upto[0]) <= 9 * 2 * MIB                                  # (the pages at the edges of eight tables)
    before = dict(t.vf.ref)
    t.open(0, tokens)
    t.shrink(0, tokens)
    assert t.vf.ref == before
    t.shrink(0, 1)
    assert t.upto[0] == 65536 and abs(t.idle_bytes() / MIB - 975) < 0.02
    t.open(0, tokens)
    assert t.vf.ref == before                                    # (the same pages, each counted as often)


def test_what_the_plan_books_is_the_size_of_one_conversation():
    """The plan's post is 1 040 bytes a token of the context; the rows behind it are in the post of the windows (formhp_construct)."""
    t = counted()
    assert t.booked == t.size == 1040 * WHOLE + sum((6 // r + 1) * 416 for r in REAL.values())


def test_four_conversations_lie_one_behind_the_other_and_cost_nothing_until_they_are_opened():
    t = counted(talks=4)
    assert t._last_rows(3) == [(f, a + 3 * t.step, b + 3 * t.step) for f, a, b in t._last_rows(0)] and t._spans(2, 0, 64) == [(f, a + 2 * t.step, b + 2 * t.step) for f, a, b in t._spans(0, 0, 64)]
    assert t.step % (2 * MIB) == 0 and 0 <= t.step - t.size < 2 * MIB                                         # (no page of one of them in another one's region)
    t.open(0, 10_000)
    alone, idle = dict(t.vf.ref), t.idle_bytes()
    t.open(1, 100_000), t.open(3, 1)
    assert abs((idle - t.idle_bytes()) / MIB - 227.5) < 0.02 and t.upto == [65536, 163840, None, 65536]
    t.close(1), t.close(3)
    assert t.vf.ref == alone and t.idle_bytes() == idle and t.upto == [65536, None, None, None]
    t.close(1)                                                   # (it is over already)
    assert t.vf.ref == alone
    t.close(0)                                                   # the first one is no exception
    assert not t.vf.ref and t.idle_bytes() == t.size and t.there(0) == 0
    t.open(0, 10_000)
    assert t.vf.ref == alone


def test_more_than_the_plan_has_booked_is_said(monkeypatch):
    said = {}
    monkeypatch.setattr(formhp_vram_ledger, "hold", lambda name, mib, lent=False, **kw: said.__setitem__(name, (round(mib), lent)))
    t = counted(talks=2)
    t.open(0, WHOLE)
    assert said == {KI.ROOM_NAME: (0, True), TK.MORE_NAME: (0, True)}
    t.open(1, 100_000)
    assert said == {KI.ROOM_NAME: (0, True), TK.MORE_NAME: (163, True)} and t.idle_bytes() == 0
    t.shrink(0, 1)
    assert said[KI.ROOM_NAME][0] in (812, 813) and said[TK.MORE_NAME] == (0, True)


# ---- several, beyond what the plan has booked ----------------------------------------------------------------------------------------------------------
def test_who_comes_takes_nobodys_next_chunk():
    """700 000 tokens stand there, 747.5 MiB. Who comes needs his own memory and leaves the next chunk of 32.5 to the other one; what the lend can give back counts."""
    t, free = counted(talks=4), [0.0]
    t.open(0, 700_000)
    assert t.fits(1, 400_000)                                    # (nobody can say what the card has: the driver does)
    t.spare = lambda lent: int((free[0] + (200 if lent else 0)) * MIB)
    assert t.fits(1, 10_000)                                     # (within the plan's post)
    free[0] = 287.0
    assert not t.fits(1, 400_000)
    free[0] = 288.0
    assert t.fits(1, 400_000)                                    # 455 for him, 780 - 747.5 for the other
    assert not t.fits(1, 400_000, 1000 * MIB)                    # and nothing for the pass that reads him
    free[0] = 1288.0
    assert t.fits(1, 400_000, 1000 * MIB) and not t.fits(1, 400_000, 1001 * MIB)
    free[0] = -1000.0
    assert t.fits(1, 10_000, 1000 * MIB)                         # (within the plan's post: the pass has its own there)
    t.close(0)
    free[0] = -1000.0
    assert t.fits(1, WHOLE)                                      # one alone: the plan has it whole


def test_what_the_card_has_for_conversations_is_less_what_the_user_keeps_free(monkeypatch):
    from flliper.srt import formhp_vram_rest as R

    t, asked = counted(talks=2), []
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (asked.append(1), (3000 * MIB, 32000 * MIB))[1])
    monkeypatch.setattr(R, "no_second_try_mib", lambda: 128.0), monkeypatch.setattr(R, "user_reserve_mib", lambda: 1000.0)
    monkeypatch.setattr(LR, "returnable_bytes", lambda: 500 * MIB), monkeypatch.setattr(KI, "room_bytes", lambda: 100 * MIB)          # (the pages of those who are over are in the first one, and counted here)
    assert t.on_a_card() is t and t.spare(False) == 1872 * MIB and t.spare(True) == 2272 * MIB
    t.pages = types.SimpleNamespace(free_bytes=lambda held=False: (30 if held else 100) * MIB)
    assert t.spare(False) == 2002 * MIB
    t.pages = None
    asked.clear()
    monkeypatch.setattr(R, "user_reserve_mib", lambda: 0.0)
    t.open(0, 1)
    assert not asked                                             # (nothing is kept, and it is within the plan: the driver is not asked)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (_ for _ in ()).throw(RuntimeError("no card")))
    assert t.spare(True) is None and t.lacks(1, 10) == 0


@pytest.mark.parametrize("talks", [1, 2])
@pytest.mark.parametrize("how", ["ahead", "for a prompt", "for a round"])
def test_what_the_owner_of_the_card_keeps_is_nobodys(talks, how):
    """Not ahead of time, not for who needs it now, not for a conversation alone, and not within the plan's post either: with 40 MiB in front of it one chunk is laid, and not the next. Experts go for a prompt; for a round, with
    others in flight, nobody can be waited for."""
    t, went = counted(talks=talks), []
    before = 40 * MIB
    t.driver, t.kept = lambda: before + 2000 * MIB - t.vf.committed_bytes() + 9 * 2 * MIB, lambda: 2000 * MIB          # (and the pages at the edges of eight tables)
    t.experts_go = went.append
    ask = {"ahead": lambda: t.open(0, 40_000, wait=False), "for a prompt": lambda: t.open(0, 40_000), "for a round": lambda: t.open(0, 40_000, beside=True)}[how]
    if how == "ahead":
        ask()
    else:
        with pytest.raises(torch.OutOfMemoryError, match="kept free for other programs"):
            ask()
    assert t.there(0) == 32_768 and t.vf.committed_bytes() <= before + 9 * 2 * MIB
    assert went == ([t.bytes_of(65_536) - t.bytes_of(32_768)] if how == "for a prompt" else [])
    assert t.lacks(0, 32_768) == 0 and 20 * MIB < t.lacks(0, 40_000) <= 33 * MIB
    before = 80 * MIB
    ask()
    assert t.there(0) >= 65_536 and t.lacks(0, 40_000) == 0


def test_the_lend_keeps_off_what_the_owner_of_the_card_keeps_free(monkeypatch):
    """Until a decode of as many requests has been looked at it goes down to the plan line and the staging room: to those, and what is kept on top."""
    from flliper.srt import formhp_vram_rest as R

    monkeypatch.setattr(R, "user_reserve_mib", lambda: 3000.0)
    monkeypatch.setattr(LR, "_kv_owed_mib", lambda: 0.0), monkeypatch.setattr(LR, "_kv_parked_mib", lambda: 0.0), monkeypatch.setattr(LR, "_kv_index_idle_mib", lambda: 0.0)
    lend = types.SimpleNamespace(pass_post_mib=0.0, level_bytes=100 * MIB, seats=1, beside={}, beside_was=({}, {}), beside_cut=float("-inf"), room_free=None, room_t=float("-inf"), blind=False, bare=None, beside_t=0.0, k_boot=0, k_now=0, arena=types.SimpleNamespace(backed_to=0))
    lend.levels_for, lend._others, lend._rest_seen = lambda mib: LR.LendRows.levels_for(lend, mib), lambda: LR.LendRows._others(lend), lambda: LR.LendRows._rest_seen(lend)
    lend.decode_rest_mib = lambda: LR.LendRows.decode_rest_mib(lend)
    assert LR.LendRows.measure_room(lend, 9000.0) == 9000 - 1024 - 256 - 3000
    assert LR.LendRows._beside_a_decode_mib(lend, 9000.0) == 1024 + 3000


def test_a_level_goes_for_the_chunk_a_conversation_waits_for(monkeypatch):
    """The card is at what has to stay free beside a decode, 2 000 MiB of it the owner's. A chunk is wanted, and the lend's own reckoning has room for all its levels: one goes all the same, or the chunk would never come."""
    from flliper.srt import formhp_vram_rest as R

    owed = [0.0]
    monkeypatch.setattr(R, "user_reserve_mib", lambda: 2000.0), monkeypatch.setattr(R, "no_second_try_mib", lambda: 0.0)
    monkeypatch.setattr(LR, "_kv_owed_mib", lambda: owed[0]), monkeypatch.setattr(LR, "_kv_parked_mib", lambda: 0.0), monkeypatch.setattr(LR, "_kv_index_idle_mib", lambda: 0.0)
    monkeypatch.setattr(LR, "driver_free_mib", lambda: 2010.0 - owed[0]), monkeypatch.setattr(LR, "now_bound_on", lambda: True), monkeypatch.setattr(LR, "rest_on", lambda: True)
    lend = LR.LendRows.__new__(LR.LendRows)
    lend.__dict__.update(stopped=None, k_max=20, k_boot=0, pass_post_mib=5000.0, level_bytes=400 * MIB, seats=1, beside={1: [60.0, 0.0]}, beside_was=({}, {}), beside_cut=float("-inf"), room_free=None, room_t=float("-inf"), blind=False, bare=None, beside_t=0.0, rest_said={}, arena=types.SimpleNamespace(backed_to=10, rows_on=10))
    assert lend.keep_levels(0.0, decode=True) == 10
    owed[0] = 32.5
    assert lend.keep_levels(0.0, decode=True) == 9


def test_what_is_on_its_way_to_a_conversation_is_off_the_lends_room_once(monkeypatch):
    lend = LR.LendRows.__new__(LR.LendRows)
    lend.arena, lend.k_boot, lend.k_max, lend.level_bytes, lend.pass_post_mib, lend.stopped, lend.seats = types.SimpleNamespace(backed_to=10, rows_on=10), 10, 40, 100 * MIB, 1e5, None, 1
    monkeypatch.setenv(LR.REST_ENV, "0")
    owed = [0.0]
    monkeypatch.setattr(LR, "_kv_owed_mib", lambda: owed[0]), monkeypatch.setattr(LR, "_kv_index_idle_mib", lambda: 0.0), monkeypatch.setattr(LR, "_kv_parked_mib", lambda: 0.0)
    monkeypatch.setattr(LR, "driver_free_mib", lambda: LR.PLAN_LINE_MIB + 2000.0 - owed[0])
    monkeypatch.setattr(LR.LendRows, "_count_rest", lambda *a: None)
    before = lend.keep_levels(1.0)
    owed[0] = 500.0
    assert before == 19 and lend.keep_levels(1.0) == 14


def test_the_lend_has_less_by_what_goes_beyond_the_plans_post():
    t = counted(talks=2)
    KI.install(t)
    try:
        t.open(0, 700_000)
        assert abs(KI.idle_mib_for_lend() - 292.5) < 0.1 and t.over_bytes() == 0
        t.open(1, 400_000)
        assert t.idle_bytes() == 0 and abs(KI.idle_mib_for_lend() + 162.5) < 0.1
        lend = types.SimpleNamespace(k_max=40, k_boot=0, pass_post_mib=1000.0, level_bytes=100 * MIB, stopped=None)
        lend.levels_for = lambda mib: LR.LendRows.levels_for(lend, mib)
        lend.levels_lendable = lambda: LR.LendRows.levels_lendable(lend)
        assert lend.levels_lendable() == 8 and LR.LendRows.keep_levels(lend, None) == 0          # 1000 - 162.5; and no level "stays" below none
        lend.pass_post_mib = 100.0
        assert lend.levels_lendable() == 0
        one = counted(talks=1)
        KI.install(one)
        one.open(0, WHOLE)
        assert KI.idle_mib_for_lend() == 0.0
    finally:
        KI.reset_for_tests()


def test_beside_the_rounds_nothing_is_laid_that_takes_what_has_to_stay_free():
    """Beyond the plan's post alone; a round that needs its memory now asks nobody."""
    t, free = counted(talks=2), [0]
    t.driver, t.sacred = lambda: free[0] * MIB, lambda: 100 * MIB
    t.open(0, WHOLE, wait=False)
    assert t.there(0) == t.most and t.refused == 0
    t.open(1, 10, wait=False)
    assert t.there(1) == 0 and t.refused == 1
    t.again(1)
    assert t.refused == 1                                        # (there is none yet: nobody is sent)
    free[0] = 140
    t.again(1)
    assert t.there(1) == 65536
    free[0] = 0
    t.open(1, 70_000)
    assert t.there(1) == 131072


def test_a_conversation_is_short_some_thousand_tokens_before_its_memory_ends():
    t = counted(talks=2)
    t.open(0, 1)
    assert t.reach == 4096 and not t.short(0, 61_440) and t.short(0, 61_441) and not t.short(1, 61_441)
    t.open(0, WHOLE)
    assert not t.short(0, WHOLE)                                 # (there is no more to come)


@pytest.mark.parametrize("leaves", [True, False], ids=["the other one is on his way out", "nobody is"])
def test_a_round_without_memory_waits_for_what_the_others_give_back(leaves):
    """The last resort: the page thread gives it back while the round stands."""
    t = counted(talks=2, worker=types.SimpleNamespace(run=lambda f: threading.Thread(target=f, daemon=True).start()))
    t.open(0, 10), t.open(1, 10)
    kept, asked = threading.Event(), []
    t.vf.room, t.hurry = len(t.vf.ref), lambda: asked.append(1)
    if leaves:
        t.close(1, types.SimpleNamespace(wait=kept.wait, kept=lambda: True, why=""), ())
        threading.Timer(0.1, kept.set).start()
        t.grow(0, 65_537)
        assert t.there(0) >= 65_537 and t.there(1) == 0
    else:
        with pytest.raises(torch.OutOfMemoryError, match="CUDA out of memory"):
            t.grow(0, 65_537)
    assert t.late == 1 and asked


class Circle:
    """A round is on the card, its drafter waits there for a word of the scheduler's thread (formhp_blocking_sync.owe), due a moment later; whoever wants the card empty stands until the drafter is through. It gives
    up after a while, as the real one does: then the word came too late."""

    def __init__(self, gives_up=2.0):
        self.word, self.gives_up, self.lost, self.due = threading.Event(), gives_up, 0, time.monotonic() + 0.02

    def hand_over(self):
        if time.monotonic() >= self.due:
            self.word.set()
        return self.word.is_set()

    def empty(self, *_a):
        if not self.word.wait(self.gives_up):
            self.lost += 1
            self.word.set()


def _page_thread():
    return types.SimpleNamespace(run=lambda f: threading.Thread(target=f, daemon=True).start())


def _a_prompt_comes(c):
    t, began = counted(talks=2, worker=_page_thread()), threading.Event()
    t.open(0, 10_000)
    lay = t.vf.claim_many
    t.vf.claim_many = lambda spans: (began.set(), c.empty(), lay(spans))
    t.grow(0, 40_000)
    assert began.wait(20)
    return lambda: t.open(1, 10, beside=True)


def _an_answer_ends(c):
    t, began = counted(talks=2, worker=_page_thread()), threading.Event()
    t.open(0, 10_000), t.open(1, 10)
    lay = t.vf.claim_many
    t.vf.claim_many = lambda spans: (began.set(), c.empty(), lay(spans))
    t.grow(0, 40_000)
    assert began.wait(20)
    return lambda: t.close(0, fence=())


def _what_another_one_gives_back(c):
    t = counted(talks=2, worker=_page_thread())
    t.open(0, 10), t.open(1, 10)
    t.vf.room = len(t.vf.ref)
    t.close(1, None, types.SimpleNamespace(synchronize=c.empty))
    return lambda: t.grow(0, 65_537)


def _a_copy(c):
    s = RAM.Saved()
    threading.Thread(target=lambda: (c.empty(), s.done()), daemon=True).start()
    return s.wait


def _pages(arena):
    def of(c):
        job = {"done": threading.Event(), "cancel": False}
        threading.Thread(target=lambda: (c.empty(), job["done"].set()), daemon=True).start()
        return lambda: arena._stop_job(types.SimpleNamespace(_job=job))

    return of


@pytest.mark.parametrize("as_it_was", [False, True], ids=["as it is", "MUTANT: just waits"])
@pytest.mark.parametrize("who", [_a_prompt_comes, _an_answer_ends, _what_another_one_gives_back, _a_copy, _pages(KI.IndexArena), _pages(VMM.VmmLendArena)],
                         ids=["a prompt comes", "an answer ends", "what another one gives back", "a copy into host RAM", "the index arena's pages", "the lend's pages"])
def test_the_scheduler_the_page_thread_and_the_card_do_not_wait_in_a_circle(monkeypatch, who, as_it_was):
    """The scheduler's thread waits for the page thread, that one for an empty card, and the card for a word of the scheduler's thread. The word is handed over while he waits; before, all three stood until the
    drafter gave up."""
    if as_it_was:
        for m in (TK, KI, VMM, RAM):
            monkeypatch.setattr(m, "wait_done", lambda done, timeout=None: done.wait(timeout))
    c = Circle()
    waits = who(c)
    BS.owe(c.hand_over, lambda: not c.word.is_set())
    try:
        waits()
    finally:
        BS.owe(None)
    assert c.word.is_set() and c.lost == int(as_it_was)


def test_what_the_page_thread_was_refused_is_asked_for_again_once_the_scheduler_has_given_the_blocks_back(monkeypatch):
    """The page thread does not give torch's blocks back itself: the next turn of the scheduler does, and asks again at once, not AGAIN rounds later."""
    wanted, given = [False], [0]
    monkeypatch.setattr(TK, "blocks_wanted", lambda: wanted[0])
    jobs = []
    t = counted(talks=2, worker=types.SimpleNamespace(run=jobs.append))
    t.open(0, 10_000), t.open(1, 10)
    t.vf.room = len(t.vf.ref)
    t.grow(0, 40_000)
    jobs.pop()()
    assert t.refused == 1 and t.upto[0] == 65536 and not jobs
    turn = lambda: t.tick(types.SimpleNamespace(waiting_queue=[], running_batch=types.SimpleNamespace(reqs=[1])))  # noqa: E731
    monkeypatch.setattr(TK, "give_blocks", lambda: given[0])
    turn()
    assert not jobs
    wanted[0] = True
    turn()
    assert not jobs, "not yet, or there was nothing to give back"
    given[0], t.vf.room = 400 * MIB, None
    turn()
    assert len(jobs) == 1
    jobs.pop()()
    assert t.upto[0] == 98304 and t.late == 0


def test_a_wait_with_nothing_owed_or_by_another_thread_is_the_event_s_own():
    asked, done = [], threading.Event()
    assert not BS.wait_done(done, 0.0) and not asked
    BS.owe(lambda: asked.append(threading.get_ident()))          # (never handed over: asked again and again)
    try:
        t = threading.Thread(target=BS.wait_done, args=(done, 0.05))
        t.start(), t.join(20)
        assert not asked, "it is not that thread's word"
        t0 = time.monotonic()
        assert BS.wait_done(done, 0.05) is False and 0.04 < time.monotonic() - t0 < 5 and set(asked) == {threading.get_ident()}
        done.set()
        n = len(asked)
        assert BS.wait_done(done) is True and len(asked) == n, "over already: nobody is asked"
        done.clear()
        BS.owe(lambda: asked.append(0) or True)
        threading.Timer(0.05, done.set).start()
        assert BS.wait_done(done, 20) is True and asked.count(0) == 1, "handed over once, then it just waits"
    finally:
        BS.owe(None)


# ---- who waits, and for what --------------------------------------------------------------------------------------------------------------------------
def test_who_does_not_wait_is_told_how_far_the_memory_goes():
    jobs = []
    t = counted(talks=2, worker=types.SimpleNamespace(run=jobs.append))
    assert t.open(1, 100_000, wait=False) == 0 and len(jobs) == 1 and abs(t.owed_bytes() / MIB - 162.5) < 0.01
    lay, seen = t.vf.claim_many, []
    t.vf.claim_many = lambda spans: (seen.append(t.there(1)), lay(spans))
    jobs.pop()()
    assert seen == [0, 0, 32768, 65536, 98304, 131072] and t.there(1) == 163840 and t.there(0) == 0 and t.owed_bytes() == 0
    assert t.open(1, 100_000, wait=False) == t.open(1, 100_000) == 163840 and not jobs


def test_the_page_thread_lays_a_chunk_beside_the_rounds():
    """Nobody waits for it: the round that asks goes on at once, and the chunk it writes into has been there for as long as a chunk takes."""
    gate, began = threading.Event(), threading.Event()
    t = counted(worker=formhp_hostkv.HostKvWorker())
    t.open(0, 10_000)
    lay = t.vf.claim_many
    t.vf.claim_many = lambda spans: (began.set(), gate.wait(20), lay(spans))
    t0 = time.monotonic()
    t.grow(0, 32_768)
    assert not began.is_set() and t.owed_bytes() == 0            # (the last round of the first chunk: the second one is there)
    t.grow(0, 32_769)
    assert began.wait(20) and t.upto[0] == 65536 and abs(t.owed_bytes() / MIB - 32.5) < 0.01 and abs(t.idle_bytes() / MIB - 942.5) < 0.01
    for end in range(32_770, 32_900):
        t.grow(0, end)
    assert time.monotonic() - t0 < 10 and t.late == 0
    job = t._job
    gate.set()
    job["done"].wait(20)
    assert t.upto[0] == 98304 and t.owed_bytes() == 0 and t.late == 0


def test_a_conversation_ends_while_pages_are_laid_for_another_one():
    """Nobody waits: not the one that ends for the others' pages, nor their next round for it. MUTANT (one job for all, ended by whoever closes): the scheduler stands until the others' chunk is there."""
    gate, began = threading.Event(), threading.Event()
    t = counted(talks=3, worker=formhp_hostkv.HostKvWorker())
    t._out = formhp_hostkv.HostKvWorker()
    t.open(0, 10_000), t.open(1, 10_000)
    lay = t.vf.claim_many
    t.vf.claim_many = lambda spans: (began.set(), gate.wait(20), lay(spans))
    t.grow(0, 40_000)
    assert began.wait(20)
    t0, told = time.monotonic(), threading.Event()
    t.close(1, fence=types.SimpleNamespace(synchronize=lambda: told.wait(20)))
    t.grow(0, 40_001)
    assert t.lost(1) == [(0, 65536)] and t.upto[1] is None and not t.closed(1) and t.take() == 2
    assert time.monotonic() - t0 < 5 and not gate.is_set()
    job = t._job
    gate.set(), job["done"].wait(20)
    assert t.upto[0] == 98304 and not t.closed(1), "the others' pages are there, its own wait for its last round"
    told.set()
    assert t.ends[1].wait(20) and t.closed(1) and t.leaving == 0 and t.late == 0
    one = counted()
    one.open(0, 65536)
    assert t.vf.committed_bytes() == one.vf.committed_bytes()


@pytest.mark.parametrize("how", ["waits for the page thread", "the page thread is at it", "refused"])
def test_a_conversation_ends_before_any_of_its_memory_lies(how):
    """The others go on computing meanwhile. MUTANT (nothing lies there, so there is nothing to do): its room is missing to the experts, and nobody ever gets its region again."""
    gate, began = threading.Event(), threading.Event()
    t = counted(talks=3, worker=formhp_hostkv.HostKvWorker())
    t.open(0, 10_000)
    idle, lay = t.idle_bytes(), t.vf.claim_many
    if how == "refused":
        t.vf.room = len(t.vf.ref)
    else:
        t.vf.claim_many = lambda spans: (began.set(), gate.wait(20), lay(spans))
    if how == "waits for the page thread":
        t.grow(0, 40_000)
        assert began.wait(20)
    t.open(1, 100_000, wait=False)
    if how == "refused":
        while t._works:
            time.sleep(0.001)
        assert t.refused == 1
    assert began.wait(20) or how == "refused"
    assert t.upto[1] is None and t.want[1] == 163840 and t.take() == 2 and t.idle_bytes() < idle
    if how == "the page thread is at it":
        threading.Timer(0.05, gate.set).start()                      # (the chunk in hand is waited for)
    t.close(1, fence=())
    assert t.want[1] == 0 and t.upto[1] is None and not t._todo
    gate.set()
    while t._works or not t.closed(1):
        time.sleep(0.001)
    one = counted()
    one.open(0, t.upto[0] - 32768)
    assert t.idle_bytes() == t.booked - t.bytes_of(t.upto[0]) and t.leaving == 0 and t.owed_bytes() == 0 and t.vf.committed_bytes() == one.vf.committed_bytes()
    assert t.take(1) == 1, "the region is to be had again"
    over = t.over
    t.close(1), t.close(2)                                           # (nothing is there: nothing is done)
    assert t.over == over and t.closed(1) and t.closed(2)


def test_a_request_that_went_away_before_its_memory_lay_gets_none():
    """MUTANT (only what lies there is looked at): the page thread lays it later, for nobody, and there it stays."""
    jobs = []
    t = counted(talks=3, worker=types.SimpleNamespace(run=jobs.append))
    t.open(0, 10_000)
    t.tick(sched(waiting=[100_000], running=[10]))
    assert len(jobs) == 1 and t.asked == (1, 100_000)
    for _ in range(2 * TK.AGAIN):
        t.tick(sched(running=[10]))
    jobs.pop()()
    assert t.upto == [65536, None, None] and not jobs and t.idle_bytes() == t.booked - t.bytes_of(65536)


def test_two_conversations_want_pages_at_once():
    """Both get them, one behind the other; a prompt that cannot wait goes first and the others come behind it."""
    jobs = []
    t = counted(talks=3, worker=types.SimpleNamespace(run=jobs.append))
    t.open(0, 10_000), t.open(1, 10_000)
    t.grow(0, 40_000), t.grow(1, 40_000)
    assert len(jobs) == 1 and t.upto[:2] == [65536, 65536]
    jobs.pop()()
    assert t.upto[:2] == [98304, 98304] and t._job is None and not t._works
    t.grow(0, 70_000), t.grow(1, 70_000)
    order, lay = [], t._lay
    t._lay = lambda talk, tokens, stop=None: (order.append(talk), lay(talk, tokens, stop))[1]
    assert t.open(2, 100_000) == 163840 and order == [2] and t.upto[:2] == [98304, 98304]
    while jobs:
        jobs.pop(0)()
    assert sorted(order[1:]) == [0, 1] and t.upto == [131072, 131072, 163840]


def test_a_card_without_room_is_asked_again_and_only_the_last_row_is_waited_for(caplog):
    t = counted()
    t.open(0, 10_000)
    t.vf.room = len(t.vf.ref)
    for end in range(32_769, 33_200):
        t.grow(0, end)
    assert t.upto[0] == 65536 and 3 <= t.refused <= 10 and t.late == 0                                     # (once every so many rounds)
    t.vf.room = None
    for end in range(33_200, 33_200 + TK.AGAIN):
        t.grow(0, end)
    assert t.upto[0] == 98304
    t.vf.room = len(t.vf.ref)
    t.grow(0, 98_304)
    assert t.late == 0
    with caplog.at_level("ERROR"), pytest.raises(torch.OutOfMemoryError, match="no memory for a conversation of 98305 tokens"):
        t.grow(0, 98_305)
    assert t.late == 1 and "waits for it (no. 1)" in caplog.text and t.upto[0] == 98304
    t.vf.room = None
    t.grow(0, 98_305)
    assert t.upto[0] == 163840 and formhp_vram_ledger.is_oom(torch.OutOfMemoryError("x"))


# ---- who is told -----------------------------------------------------------------------------------------------------------------------------------------
def sched(waiting=(), running=()):
    reqs = lambda ns: [types.SimpleNamespace(origin_input_ids=range(n)) for n in ns]  # noqa: E731
    return types.SimpleNamespace(waiting_queue=reqs(waiting), running_batch=types.SimpleNamespace(reqs=reqs(running)))


def test_a_prompt_that_waits_for_the_free_seat_has_its_memory_on_the_way(monkeypatch):
    """Its price is worked out behind this. The lend and the prices see what is free by the driver's word and spoken for."""
    jobs = []
    t = counted(worker=types.SimpleNamespace(run=jobs.append))
    t.open(0, 10_000)
    KI.reset_for_tests()
    KI.install(t)
    monkeypatch.setattr(KI, "on", lambda: True)
    try:
        assert KI.idle_mib_for_lend() == t.idle_bytes() / MIB and KI.device_bytes() == t.vf.committed_bytes() + KI.REPLACEMENT_BYTES and KI.owed_bytes() == 0
        KI.tick(sched(waiting=[500_000], running=[10]))          # (somebody else has the seat)
        assert not jobs and KI.owed_bytes() == 0
        KI.tick(sched(waiting=[500_000]))
        owed = KI.owed_bytes()
        assert len(jobs) == 1 and abs(owed / MIB - 487.5) < 0.01 and formhp_chunk_fit.seat_map_pending_bytes() == owed and abs(LR._kv_owed_mib() - owed / MIB) < 1e-6
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True), monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (2048 * MIB, 32607 * MIB))
        assert abs(LR.driver_free_mib() - (2048 - owed / MIB)) < 1e-6
        monkeypatch.undo()
        KI.tick(sched(waiting=[500_000]))
        assert len(jobs) == 1
        jobs.pop()()
        assert KI.owed_bytes() == 0 and t.upto[0] == 557056
        KI.tick(sched())                                         # (it runs, or nobody wants it any more: the memory stays until the next beginning)
        t.shrink(0, 10_000)
        assert t.upto[0] == 65536 and abs(t.idle_bytes() / MIB - 487.5) < 0.02 and len(jobs) == 1               # (what it no longer needs is still there: another thread gives it back)
        jobs.pop()()
        assert abs(t.idle_bytes() / MIB - 975) < 0.02
    finally:
        KI.reset_for_tests()


def test_what_was_laid_for_a_request_that_waits_is_what_it_gets():
    """MUTANT (a region with memory is nobody's to give): every look at the queue lays another region, and the request gets a third one."""
    t = counted(talks=4)
    t.open(0, 10_000)
    one, busy = sched(waiting=[100_000], running=[10]), sched(running=[10])
    for _ in range(5):
        t.tick(one)
    assert t.asked == (1, 100_000) and t.upto == [65536, 163840, None, None] and t.take() == 1
    laid = t.laid
    t.open(t.take(), 100_000)
    t.tick(busy)
    assert t.laid == laid and t.want[1] == 163840 and t.take() == 2
    for _ in range(3 * TK.AGAIN):
        t.tick(busy)
    assert t.upto == [65536, 163840, None, None], "it runs: its memory is its own"
    last = list(t._last)
    t.tick(one)
    assert t.upto[2] == 163840 and t.idle_bytes() >= 0
    for _ in range(2 * TK.AGAIN):
        t.tick(busy)
    assert t.upto == [65536, 163840, None, None] and t._last == last, "it went away: the room is the experts' again"


def test_the_index_arena_owes_nothing():
    """The 422B's: its pages are handed out behind their memory, its figures stay what they were."""
    KI.reset_for_tests()
    KI._STATE["arena"] = types.SimpleNamespace(idle_bytes=lambda: 5 * MIB)
    try:
        assert KI.owed_bytes() == 0 and LR._kv_owed_mib() == 0.0 and formhp_chunk_fit.seat_map_pending_bytes() == 0 and KI.idle_mib_for_lend() == 5.0
    finally:
        KI.reset_for_tests()
