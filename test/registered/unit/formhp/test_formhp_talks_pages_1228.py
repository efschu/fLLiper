# SPDX-License-Identifier: Apache-2.0
"""FORMHP-TALKS, whose page it is (formhp_talks_pages): a conversation that comes back finds its rows, or knows which of them it does not. CPU only.

Real ``KvVmmArena``, ledger, lend arena and ``Talks`` over a driver of bytes: memory belongs to a handle, two addresses may show the same one, and it is gone with its last handle and mapping. Who writes when is decided by gates,
never by time."""
from __future__ import annotations

import os
import sys
import threading
import types
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import flliper.srt.mem_cache.kv_vmm_backing as backing  # noqa: E402
from flliper.srt import formhp_blocking_sync as BS  # noqa: E402
from flliper.srt import formhp_kv_index_vmm as KI  # noqa: E402
from flliper.srt import formhp_lend_rows as LR  # noqa: E402
from flliper.srt import formhp_lend_vmm as LV  # noqa: E402
from flliper.srt import formhp_talks as TK  # noqa: E402
from flliper.srt import formhp_talks_pages as TP  # noqa: E402
from flliper.srt import formhp_talks_ram as RAM  # noqa: E402
from flliper.srt.layers.moe import formhp_arena_vmm as VM  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from v100lend_fakes import BAD, OOM, SUCCESS, FakeDriver, _fake_torch  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

G = 1 << 16                                     # this card's page
LEVEL, LAYERS, BOOT = 3 * G // 2, 2, 2          # bytes of an expert's weights: two rows share a page now and then
CHUNK, MOST = 1024, 8 * 1024
INLINE = types.SimpleNamespace(run=lambda f: f())


class Card(FakeDriver):
    def __init__(self, room=400):
        super().__init__()
        self.bytes, self.refs, self.room, self.lines, self.waits, self.where = {}, {}, room, {}, 0, []

    def cuMemGetAllocationGranularity(self, prop, flag):  # noqa: N802
        return (SUCCESS, G)

    def cuMemMap(self, va, size, off, handle, flags):  # noqa: N802
        self.where.append(va)
        return super().cuMemMap(va, size, off, handle, flags)

    def cuMemUnmap(self, va, size):  # noqa: N802
        self.where.append(va)
        return super().cuMemUnmap(va, size)

    def _live(self):
        return {h for h in self.bytes if self.refs.get(h, 0) > 0 or any(x == h for _z, x in self.maps.values())}

    def cuMemCreate(self, size, prop, flags):  # noqa: N802
        self.bytes = {h: self.bytes[h] for h in self._live()}
        if len(self.bytes) >= self.room:
            return (OOM, 0)
        r = super().cuMemCreate(size, prop, flags)
        self.bytes[r[1]], self.refs[r[1]] = np.full(size, 0xAA, np.uint8), 1
        return r

    def cuMemRetainAllocationHandle(self, va):  # noqa: N802
        _z, h = self.maps[va]
        self.refs[h] += 1
        self.handles[h] = G
        return (SUCCESS, h)

    def cuMemRelease(self, h):  # noqa: N802
        assert self.refs[h] > 0, "a handle is given back twice"
        self.refs[h] -= 1
        if not self.refs[h]:
            self.handles.pop(h)
        return (SUCCESS,)

    def held(self):
        return len(self._live())

    def _at(self, va):
        at = va - va % G
        return self.bytes[self.maps[at][1]], va - at

    def write(self, va, data):
        data = np.asarray(data, np.uint8)
        while data.size:
            b, o = self._at(va)
            n = min(G - o, data.size)
            b[o: o + n], va, data = data[:n], va + n, data[n:]

    def read(self, va, n):
        out = []
        while n > 0:
            b, o = self._at(va)
            out.append(b[o: o + min(G - o, n)].copy())
            va, n = va + out[-1].size, n - out[-1].size
        return np.concatenate(out)

    def cuMemsetD8(self, va, value, n):  # noqa: N802
        self.write(va, np.full(n, value, np.uint8))
        return (SUCCESS,)

    def cuStreamCreateWithPriority(self, flags, priority):  # noqa: N802
        self.lines[7001] = []
        return (SUCCESS, 7001)

    def cuMemsetD8Async(self, va, value, n, stream):  # noqa: N802
        if self._fails("cuMemsetD8Async"):
            return (BAD,)
        self.lines[stream].append((va, value, n))
        return (SUCCESS,)

    def cuStreamSynchronize(self, stream):  # noqa: N802
        assert stream in self.lines, "a stream nobody has made"
        self.waits += 1
        for x in self.lines[stream]:
            self.cuMemsetD8(*x)
        self.lines[stream].clear()
        return (SUCCESS,)


@pytest.fixture
def card(monkeypatch):
    c = Card()
    monkeypatch.setattr(VM, "device_attrs", lambda i: {"vmm": 1, "rdma_vmm": -1})
    with mock.patch.multiple(backing, _driver=lambda: c, torch=_fake_torch()):
        yield c


PARTS = [TK.Part("rows", MOST + 1, 96, 1, torch.uint8), TK.Part("keys", MOST // 2 + 1, 32, 2, torch.uint8), TK.Part("window", 40, 256, 0, torch.float32)]


class House:
    """One card: ``talks`` regions, experts in ``LAYERS`` layers with ``head`` rows to lend, and what a model does with both."""

    def __init__(self, card, talks=2, head=12, share=True, worker=INLINE, wait=lambda: None):
        self.card, dev = card, torch.device("cuda", 0)
        probe = TK.step_of(PARTS, G)
        self.tv = VM.VmmFields(dev, {TK.FIELD: talks * probe}, kv=backing, log=lambda s: None)
        self.rv = VM.VmmFields(dev, {f: LAYERS * (BOOT + head) * n for f, n in (("w", LEVEL), ("scale", G // 8))}, kv=backing, log=lambda s: None)
        self.tv.dev = None                                                   # (no torch on this card)
        self.rb = {"w": LEVEL, "scale": G // 8}
        off = {f: {la: la * (BOOT + head) * n for la in range(LAYERS)} for f, n in self.rb.items()}
        self.lend = LV.VmmLendArena(self.rv, range(LAYERS), {la: BOOT for la in range(LAYERS)}, {la: head for la in range(LAYERS)}, self.rb, off)
        self.lend._worker = worker
        for la in range(LAYERS):
            for f, n in self.rb.items():
                self.rv.claim(f, off[f][la], off[f][la] + BOOT * n)
        self.t = TK.Talks(self.tv, PARTS, MOST, talks, CHUNK, worker=worker)
        self.p = self.t.share(self.rv, ["w"], wait=wait) if share else None

    # -- experts
    def grow(self, k):
        assert self.lend.prepare(BOOT + k) in ("started", "ready") and self.lend.set_rows(BOOT + k) == 0

    def row(self, la, r, f="w"):
        return self.rv.va(f, self.lend.off[f][la] + r * self.rb[f]), self.rb[f]

    def experts(self, k, seed=0):
        """An expert in every lent row up to level ``k``; -> who is whole."""
        for la in range(LAYERS):
            for r in range(BOOT, BOOT + k):
                for f in self.rb:
                    va, n = self.row(la, r, f)
                    self.card.write(va, np.full(n, 1 + (seed + 31 * la + r) % 200, np.uint8))

    def whole(self, k, seed=0):
        return all((self.card.read(*self.row(la, r, f)) == 1 + (seed + 31 * la + r) % 200).all() for la in range(LAYERS) for r in range(BOOT, BOOT + k) for f in self.rb)

    # -- a conversation
    def spans(self, talk, a, b):
        return [(self.tv.va(f, lo), hi - lo) for f, lo, hi in self.t._spans(talk, a, b)]

    def says(self, talk, a, b, seed):
        for va, n in self.spans(talk, a, b):
            self.card.write(va, np.random.default_rng((seed, a, n)).integers(1, 256, n, np.uint8))

    def stands(self, talk, a, b, seed):
        return all((self.card.read(va, n) == np.random.default_rng((seed, a, n)).integers(1, 256, n, np.uint8)).all() for va, n in self.spans(talk, a, b))

    def zero(self, talk, a, b):
        return all(not self.card.read(va, n).any() for va, n in self.spans(talk, a, b))

    def talk(self, talk, tokens, seed):
        """A question of a conversation of ``tokens``: opened, what is lost read back (here: written again), every row looked at. -> the chunks that were lost"""
        self.t.open(talk, tokens)
        lost = self.t.lost(talk)
        there = self.t.there(talk)
        for c in range(0, there, CHUNK):                                     # not one byte of an expert, also where nothing will be written (a row nobody sees may still be loaded)
            for va, n in self.spans(talk, c, c + CHUNK):
                got = self.card.read(va, n)
                assert ((got == 0) | (got == np.random.default_rng((seed, c, n)).integers(1, 256, n, np.uint8))).all(), (talk, c)
        for a, b in lost:
            for c in range(a, b, CHUNK):
                self.says(talk, c, min(b, c + CHUNK), seed)
        assert all(self.stands(talk, c, c + CHUNK, seed) for c in range(0, there, CHUNK))
        return lost


# ---- one conversation ------------------------------------------------------------------------------------------------------------------------------------
def test_the_next_question_of_the_only_conversation_costs_nothing(card):
    """Its memory is free the moment it is over, and its rows are still there: no page is made, mapped or zeroed, no row is copied. MUTANT (zeroed at every opening): everything is lost."""
    h = House(card)
    assert h.talk(0, 3000, 1) == [(0, 4096)]
    made, waits = card.creates, card.waits
    for _question in range(3):
        h.t.close(0)
        assert h.t.upto == [None, None] and h.t.closed(0) and h.t.take() == 0 and h.t.idle_bytes() == h.t.booked and h.tv.committed_bytes() == 0
        card.log.clear()
        assert h.talk(0, 3000, 1) == [] and not card.log
    assert card.creates == made and card.waits == waits
    assert h.talk(0, 4000, 1) == [(4096, 5120)], "what it did not have before"


def test_a_conversation_that_is_open_already_brings_its_pages(card):
    """The rounds are recorded on conversation 0 before the experts' rows are known here. MUTANT (its pages are not looked at): the next chunk is laid over memory that is there."""
    h = House(card, share=False)
    assert h.talk(0, 1000, 1) == [(0, 2048)]
    h.p = h.t.share(h.rv, ["w"], wait=lambda: None)
    assert h.p.who.count(TP.TALK) == h.tv.committed_bytes() // G and h.p.hold == {i for i, w in enumerate(h.p.who) if w == TP.TALK} and h.stands(0, 0, CHUNK, 1)
    assert h.talk(0, 3000, 1) == [(2048, 4096)]
    h.t.close(0)
    card.log.clear()
    assert h.talk(0, 3000, 1) == [] and not card.log and card.held() == (h.t.device_bytes() + h.rv.committed_bytes()) // G + 2


def test_what_an_answer_has_added_is_its_own(card):
    """Asked at the end of an answer, thrown away, and asked again when the next question has opened it."""
    h = House(card)
    h.talk(0, 1000, 1)
    for end in range(1000, 5200, 100):
        h.t.grow(0, end)
    assert h.t.there(0) == 6144
    for c in range(0, 6144, CHUNK):
        h.says(0, c, c + CHUNK, 1)
    assert h.t.lost(0) == [(2048, 6144)]
    h.t.close(0)
    assert h.talk(0, 5100, 1) == []


def test_between_two_questions_no_expert_comes_in(card):
    """The lend may grow at any moment: it takes the driver's memory. MUTANT (``lend`` always true): rows of the conversation are gone although nobody computed."""
    h = House(card)
    h.talk(0, 3000, 1)
    h.t.close(0)
    h.grow(6), h.experts(6)
    assert h.t.parked_bytes() == 0 and h.p.stats["let_in"] == 0
    assert h.talk(0, 3000, 1) == [] and h.whole(6)


def test_the_first_conversation_is_over_first_and_the_second_goes_on(card):
    """Experts move into what the first one left while the second computes; the second is the only one then, and its next question costs nothing, as the first one's would have. MUTANT (only region 0 keeps its pages): the
    second one's memory has gone to the driver and everything of it is read back."""
    h = House(card)
    h.talk(0, 7000, 1), h.talk(1, 3000, 2)
    h.t.close(0)
    h.grow(4), h.experts(4)
    inside = h.p.who.count(TP.ROWS)
    mine = lambda end: all(h.stands(1, c, c + CHUNK, 2) for c in range(0, end, CHUNK))  # noqa: E731
    assert inside >= 4 and mine(4096)
    for end in range(3000, 4200, 50):                                        # (it answers on, beside them)
        h.t.grow(1, end)
    assert h.t.there(1) == 6144
    h.says(1, 4096, 5120, 2), h.says(1, 5120, 6144, 2)
    h.t.lost(1), h.t.close(1)
    assert h.t.upto == [None, None] and h.whole(4)
    card.log.clear()
    assert h.t.take(1) == 1 and h.talk(1, 4200, 2) == [] and not card.log and h.whole(4)
    h.t.asked = (0, 7000)
    h.t._hold()
    assert h.lend.set_rows(BOOT) == 0
    h.t.asked = (0, 0)
    lost = h.talk(0, 7000, 1)                                                # the first one comes back: what the experts took is read back, nothing else
    assert lost and h.p.who.count(TP.ROWS) == 0 and mine(5120)


@pytest.mark.parametrize("how", ["it grows", "somebody comes", "by the driver's figure"])
def test_the_pages_of_one_that_is_over_serve_another_ones_region(card, how):
    """They lie in his region and nobody is in them, and the driver has nothing left: they go to it, and it makes the new ones. MUTANT (nobody gives them): "out of memory" beside memory nobody uses."""
    h = House(card, talks=3)
    h.talk(0, 7000, 1), h.talk(1, 1000, 2)
    h.t.close(0)
    lying = h.p.free_bytes()
    card.room = card.held()                                                  # (the driver has not one page)
    if how == "by the driver's figure":
        kept = 2                                                             # (and somebody keeps two of the card's free for others: they stay so)
        card.room += kept
        h.t.driver, h.t.kept = lambda: (card.room - card.held()) * G, lambda: kept * G
    if how == "somebody comes":
        h.t.open(2, 500, wait=False)
        assert h.t.there(2) == 2 * CHUNK
    else:
        for end in range(1000, 2100, 50):
            h.t.grow(1, end)
        assert h.t.there(1) == 4 * CHUNK
    assert h.t.refused == h.t.late == 0 and h.p.free_bytes() < lying and card.held() <= card.room - (kept if how == "by the driver's figure" else 0)
    assert all(h.stands(1, c, c + CHUNK, 2) for c in range(0, 2 * CHUNK, CHUNK))


def test_who_is_new_gets_the_pages_of_the_one_that_has_been_over_longest(card):
    h = House(card, talks=3)
    assert h.t.take() == 0
    h.talk(0, 2000, 1), h.talk(1, 2000, 2)
    h.t.close(1), h.t.close(0)
    assert h.t.take() == 1 and h.t.take(0) == 0 and h.t.take(2) == 2, "none that was never used while there are pages"
    h.t.open(1, 2000)
    assert h.t.take(1) == 0, "his own is taken: any other"
    h.t.open(0, 100)
    assert h.t.take() == 2


def test_the_pages_of_the_one_that_has_been_over_longest_go_first(card):
    h = House(card, talks=3)
    h.talk(0, 3000, 1), h.talk(1, 3000, 2), h.talk(2, 500, 3)
    h.t.close(1), h.t.close(0)
    card.room = card.held() + 3
    h.grow(2), h.experts(2)
    card.room = 400
    who = {i // h.p.per for i, w in enumerate(h.p.who) if w == TP.ROWS}
    assert who == {1} and h.t.make_room(3 * G) == 3 * G and {i // h.p.per for i in h.p.idle} >= {0}
    assert h.talk(0, 3000, 1) == []


# ---- another one computes ---------------------------------------------------------------------------------------------------------------------------------
def test_experts_have_the_pages_while_another_conversation_computes_and_only_what_they_took_is_lost(card):
    h = House(card)
    h.talk(0, 7000, 1), h.talk(1, 500, 2)
    pages = h.tv.committed_bytes()
    h.t.close(0)
    parked = h.t.parked_bytes()
    assert parked == pages - h.tv.committed_bytes() > 20 * G // 2
    card.room = card.held() + 3                                              # (the driver has as good as nothing)
    h.grow(2), h.experts(2)
    s = dict(h.p.stats)
    assert s["let_in"] >= 4 and h.t.parked_bytes() == parked - s["let_in"] * G
    card.room = 400
    assert h.lend.set_rows(BOOT) == 0
    h.p.hold = frozenset()
    lost = h.talk(0, 7000, 1)
    assert lost and lost[0][0] > 0 and lost[-1][1] == h.t.there(0), "the end of the conversation goes first"
    assert h.stands(1, 0, CHUNK, 2)
    kept = h.t.there(0) - sum(b - a for a, b in lost)
    assert kept >= CHUNK


@pytest.mark.parametrize("mine", [0, 1])
@pytest.mark.parametrize("less", [0, 1])
def test_the_owner_changes_without_the_driver(card, less, mine):
    """The second time experts and conversation take turns no page of theirs is made, mapped or given back; only the scales' are."""
    h = House(card, head=16)
    h.talk(1 - mine, 500, 2)
    h.talk(mine, 7000, 1)
    n = h.t.want[mine]
    scales = range(h.rv.va("scale"), h.rv.va("scale") + h.rv.sizes["scale"] + G)
    for turn in range(3):
        h.t.close(mine)
        k = h.t.parked_bytes() // (LAYERS * LEVEL) - less
        card.where.clear()
        h.grow(k), h.experts(k, turn)
        assert h.p.who.count(TP.ROWS) >= k
        assert h.whole(k, turn) and h.stands(1 - mine, 0, CHUNK, 2)
        h.t.asked = (mine, 7000)
        h.t._hold()                                                          # (the question has arrived: from here on what experts leave is the conversation's)
        assert h.lend.set_rows(BOOT) == 0
        h.t.asked = (0, 0)
        assert h.talk(mine, 7000, 1) and h.t.want[mine] == n
        others = {va for va in card.where if va not in scales}
        assert not turn or len(others) <= (0 if less else 2 * LAYERS), "(rows that reach over the end of what the conversation had: the driver's)"


@pytest.mark.parametrize("by_the_page_thread", [True, False])
def test_no_expert_comes_in_once_the_question_has_arrived(card, by_the_page_thread):
    """Neither into a page that was never lent nor into one that was: a lend that still grows takes the driver's memory. MUTANT (``hold`` not looked at): the pages are mapped for him, or he is let in."""
    h = House(card)
    h.talk(1, 500, 2), h.talk(0, 7000, 1), h.t.close(0)

    def arrives(tokens):
        h.t.asked = (0, tokens)
        h.t._hold()

    for lent_before in (False, True):
        if lent_before:
            arrives(0)
            h.grow(3), h.experts(3)
            assert h.p.who.count(TP.ROWS) >= 3
            arrives(7000)
            assert h.lend.set_rows(BOOT) == 0 and any(h.p.twin)
        arrives(7000)
        s = dict(h.p.stats)
        if by_the_page_thread:
            h.grow(3)
        else:                                                                # (the lend's other way: it says nothing of how much is still to come)
            assert h.lend.set_rows(BOOT + 3) == 0
        h.experts(3)
        assert (h.p.stats["let_in"], h.p.stats["mapped"]) == (s["let_in"], s["mapped"]) and h.t.owed_bytes() == 0 == h.p.who.count(TP.ROWS)
        assert h.whole(3) and h.lend.set_rows(BOOT) == 0
    arrives(0)
    assert h.talk(0, 7000, 1)


def test_rows_that_go_for_another_ones_prompt_give_the_driver_their_memory(card):
    """Nobody has asked for the first conversation: what the lend gives back is for a pass, and a pass takes from the driver. MUTANT (the page stays on the card, nobody's): the pass finds nothing."""
    h = House(card)
    h.talk(1, 500, 2), h.talk(0, 7000, 1), h.t.close(0)
    parked = h.t.parked_bytes()
    h.grow(3), h.experts(3)
    inside, before = h.p.who.count(TP.ROWS), card.held()
    assert inside >= 3 and h.lend.set_rows(BOOT) == 0
    assert before - card.held() >= inside and h.t.parked_bytes() == parked - inside * G and h.p.stats["to_driver"] == inside
    assert h.talk(0, 7000, 1) and h.stands(1, 0, CHUNK, 2)


@pytest.mark.parametrize("still", (True, False))
def test_rows_go_a_run_of_pages_at_a_time_when_the_card_stands_still(card, still):
    """RED before: these rows waited for the card themselves and told the arena of an event, so each page went by itself, 130 us each with the prompt waiting. ``still`` False: behind an event they do, for the card may be at
    work beside it."""
    h = House(card, head=24)
    h.grow(20), h.experts(20)
    before, card.log[:] = card.held(), []
    if still:
        assert h.lend.set_rows(BOOT) == 0
    else:
        h.rv.release_many([sp for k in range(20, 0, -1) for sp in h.lend._spans(BOOT + k - 1, BOOT + k)], fence=TP.PAST)
    pages, calls = before - card.held(), len(card.log_of("cuMemUnmap"))
    assert pages >= 60 and (calls <= 2 * LAYERS if still else calls >= pages), (pages, calls)
    assert all(card.mapped(va) is not None for va, _n in (h.row(la, r) for la in range(LAYERS) for r in range(BOOT, BOOT + 20))), "no address is without a mapping"


@pytest.mark.parametrize("who", ("the scheduler's thread", "the page thread"))
def test_nobody_waits_for_the_card_at_the_lock_but_who_gives_it_its_words(card, monkeypatch, who):
    """RED before: the page thread takes a level apart it found no room for, and waits for the card a second time, now with the pages locked. The scheduler's thread has launched a round meanwhile that waits for its word, and
    stands at that lock itself: nobody moves until the round gives up."""
    h = House(card, head=24)
    h.grow(20)
    locked, page = [], who == "the page thread"

    def synchronize(*_a):
        got = []
        other = threading.Thread(target=lambda: got.append(h.p.lock.acquire(blocking=False) and (h.p.lock.release() or True)))
        other.start(), other.join()
        locked.append(not got[0])

    monkeypatch.setattr(backing.torch.cuda, "synchronize", synchronize)
    monkeypatch.setattr(BS, "_OWER", [threading.get_ident()])
    before, card.log[:] = card.held(), []
    spans, failed = [sp for k in range(20, 0, -1) for sp in h.lend._spans(BOOT + k - 1, BOOT + k)], []

    def goes():
        try:
            h.rv.release_many(spans)
        except BaseException as exc:  # noqa: BLE001
            failed.append(exc)

    if page:
        t = threading.Thread(target=goes)
        t.start(), t.join()
    else:
        goes()
    pages, calls = before - card.held(), len(card.log_of("cuMemUnmap"))
    assert not failed and pages >= 60 and any(locked) != page and (calls >= pages if page else calls <= 2 * LAYERS), (failed, pages, calls, locked)


def test_the_lend_takes_the_drivers_memory_first_and_these_pages_last(card):
    """So they lie in its topmost rows, and a few levels less are enough to have them back. MUTANT (these pages first): all lent rows have to go for them."""
    h = House(card, head=24)
    h.talk(1, 500, 2), h.talk(0, 7000, 1), h.t.close(0)
    pages, k = h.t.parked_bytes() // G, 20
    h.grow(k), h.experts(k)
    taken = h.p.who.count(TP.ROWS)
    assert pages - 3 <= taken <= pages
    h.t.asked = (0, 7000)
    h.t._hold()
    stay = k - (pages * G // (LAYERS * LEVEL) + 1)
    assert stay > k // 2 and h.lend.set_rows(BOOT + stay) == 0 and not h.p.who.count(TP.ROWS) and h.t.owed_bytes() == 0
    h.t.asked = (0, 0)
    assert h.talk(0, 7000, 1) and h.whole(stay)


def test_a_page_experts_still_live_in_is_left_to_them(card):
    """A conversation that is opened although nobody has asked the experts to go gets other pages; not one byte of an expert changes."""
    h = House(card)
    h.talk(0, 7000, 1), h.talk(1, 500, 2)
    h.t.close(0)
    k = 5
    card.room = card.held() + 3
    h.grow(k), h.experts(k)
    took, card.room = h.p.who.count(TP.ROWS), 400
    assert took >= k
    assert h.talk(0, 7000, 1) and h.p.stats["split"] == took and h.whole(k)
    h.says(0, 0, CHUNK, 9)
    assert h.whole(k)
    h.t.close(0), h.t.close(1)
    assert h.lend.set_rows(BOOT) == 0


# ---- the order, with gates --------------------------------------------------------------------------------------------------------------------------------
def test_a_page_is_counted_as_written_before_the_expert_can_write(card):
    """The conversation comes back at the worst moment: the row has its page, and not a byte of the expert is there yet. MUTANT (counted behind the zeroing or the copy): the rows look untouched."""
    h = House(card)
    h.talk(0, 7000, 1), h.talk(1, 500, 2)
    h.t.close(0)
    card.room = card.held() + 2
    seen, zero = [], h.rv.ledger.zero

    def at_the_gate(at, n):
        if any(w == TP.ROWS for w in h.p.who):
            i = h.p.who.index(TP.ROWS)
            seen.append(h.p.written[i] != h.p.left[i])
        return zero(at, n)

    h.rv.ledger.zero = at_the_gate
    h.grow(1)
    assert seen and all(seen)


def test_an_expert_on_his_way_is_waited_for_before_the_conversation_writes(card):
    """A copy into a lent row is under way when the question arrives: the page is the conversation's only behind it. MUTANT (nobody's before the wait): the expert lands on the conversation's rows."""
    gate, waiting, done = threading.Event(), threading.Event(), []
    copies = []

    def wait():
        waiting.set()
        assert gate.wait(30)
        for va, data in copies:
            card.write(va, data)
        copies.clear()

    h = House(card, wait=lambda: None)
    h.talk(0, 7000, 1), h.talk(1, 500, 2)
    h.t.close(0)
    card.room = card.held() + 3
    h.grow(3), h.experts(3)
    card.room = 400
    for la in range(LAYERS):
        va, n = h.row(la, BOOT + 2)
        copies.append((va, np.full(n, 0xEE, np.uint8)))
    h.p._card = wait
    h.t.asked = (0, 7000)
    h.t._hold()
    out = threading.Thread(target=lambda: (h.lend.set_rows(BOOT), done.append(1)))
    out.start()
    assert waiting.wait(30)
    mine = [i for i, w in enumerate(h.p.who) if w == TP.ROWS]
    assert mine and not done and h.t.owed_bytes() > 0, "still the experts'"
    gate.set()
    out.join(30)
    assert done and all(h.p.who[i] != TP.ROWS for i in mine)
    h.p._card = lambda: None
    h.t.asked = (0, 0)
    assert h.talk(0, 7000, 1)


def test_a_question_in_the_midst_of_a_copy_gets_the_page_behind_it(card):
    """Three want the 5090's lent rows: the exchange of experts, the seats and the growing K/V. Whoever needs room for a conversation goes in front of the exchange, but never into a copy that has begun: it is written to its end,
    nobody is computed out of that row meanwhile, and only then the page is the conversation's. From the question on the exchange begins nothing new in these rows. MUTANTS (copies not asked for; the exchange still sees the
    rows): the page is another one's under the copy; the next expert is sent into it."""
    h = House(card)
    h.talk(0, 7000, 1), h.talk(1, 500, 2)
    h.t.close(0)
    lend = LR.LendRows(h.lend, pass_post_mib=1.0)
    card.room = card.held() + 3
    h.grow(3), h.experts(3)
    card.room = 400
    through, row = [False], BOOT + 2
    (va, n), late = h.row(1, row), np.full(LEVEL, 0xEE, np.uint8)
    card.write(va, late[: n // 2])                                           # (the copy of an expert into that row has begun)
    copy = types.SimpleNamespace(rows=[(LR.TIER_HOST, 1, row)], loads=[types.SimpleNamespace(kind="host", event=types.SimpleNamespace(query=lambda: through[0]))], moves=())
    drv = types.SimpleNamespace(job=None, executor=None, _bufswap=types.SimpleNamespace(flights=[copy]))
    assert lend.lent_levels() == 3 and lend.bound(1) == BOOT + 3
    lent = [i for i, w in enumerate(h.p.who) if w == TP.ROWS]
    h.t.asked = (0, 7000)                                                    # the question is there
    h.t._hold()
    for _ in range(5):
        assert LR._back_step(lend, drv, 0, "a question") == "busy" and lend.draining
        assert [i for i, w in enumerate(h.p.who) if w == TP.ROWS] == lent and h.t.owed_bytes() > 0, "the page stays the row's, and the lend knows that it is spoken for"
        assert all(lend.bound(la) == BOOT for la in range(LAYERS)), "the exchange has no row left to send anybody into"
    card.write(va + n // 2, late[n // 2:])                                   # (to its end)
    assert (card.read(va, n) == 0xEE).all()
    through[0] = True
    assert LR._back_step(lend, drv, 0, "a question") == "done" and lend.lent_levels() == 0 and TP.ROWS not in h.p.who
    h.t.asked = (0, 0)
    assert h.talk(0, 7000, 1), "nothing of an expert in the conversation's rows"


def test_the_memory_leaves_behind_the_copy_into_host_ram_and_the_last_round(card):
    """``close`` returns at once; no expert comes in and nobody else gets the region before both are through. MUTANT (one of them not waited for): the copy reads an expert."""
    from flliper.srt.formhp_hostkv import HostKvWorker

    h = House(card, talks=2)
    h.talk(0, 7000, 1), h.talk(1, 500, 2)
    h.t._out = HostKvWorker()
    saved, passed, waited = RAM.Saved(), threading.Event(), threading.Event()
    last = types.SimpleNamespace(synchronize=lambda: (waited.set(), passed.wait(30)))
    h.t.close(0, saved, [last])
    assert h.t.upto[0] is None and not h.t.closed(0) and h.t.take() is None and h.t.leaving > 0 and h.t.parked_bytes() == 0
    saved.done()
    assert waited.wait(30) and not h.t.closed(0) and h.t.parked_bytes() == 0 and h.stands(0, 0, CHUNK, 1)
    passed.set()
    assert h.t.ends[0].wait(30) and h.t.take() == 0 and h.t.leaving == 0 and h.t.parked_bytes() > 0


def test_the_order_is_saved_then_the_last_round_then_the_memory(card):
    h, order = House(card), []
    h.talk(0, 3000, 1)
    give = h.tv.release_many
    h.tv.release_many = lambda spans, fence=None: (order.append("memory"), give(spans, fence))
    h.t.close(0, types.SimpleNamespace(wait=lambda: order.append("saved"), kept=lambda: True), [types.SimpleNamespace(synchronize=lambda n=n: order.append(n)) for n in ("round", "round ahead")])
    assert order == ["saved", "round", "round ahead", "memory"]


def test_the_lines_name_the_time_of_the_pages_alone(card, caplog, monkeypatch):
    """Not what was waited for in front of them."""
    now = [100.0]
    monkeypatch.setattr(TK, "time", types.SimpleNamespace(perf_counter=lambda: now[0]))
    h = House(card)

    def takes(name, s):
        f = getattr(h.tv, name)
        setattr(h.tv, name, lambda *a, **kw: (now.__setitem__(0, now[0] + s), f(*a, **kw))[1])

    takes("claim_many", 0.002), takes("release_many", 0.003)
    with caplog.at_level("INFO"):
        h.t.open(0, 1000, wait=False)
        h.t.close(0, types.SimpleNamespace(wait=lambda: now.__setitem__(0, now[0] + 5), kept=lambda: True), [types.SimpleNamespace(synchronize=lambda: now.__setitem__(0, now[0] + 7))])
    assert "2 chunks laid beside the rounds in 6.0 ms" in caplog.text and "were for 2048 before, given back in 3.0 ms" in caplog.text


def test_a_question_that_comes_while_the_memory_leaves_keeps_it(card):
    jobs = []
    h = House(card)
    h.talk(0, 3000, 1)
    h.t._out = types.SimpleNamespace(run=jobs.append)
    h.t.close(0)
    assert not h.t.closed(0) and len(jobs) == 1
    card.log.clear()
    assert h.talk(0, 3000, 1) == []
    jobs.pop()()
    assert h.t.closed(0) and h.stands(0, 0, CHUNK, 1) and not card.log and h.t.leaving == 0
    h.t.close(0), jobs.pop()()
    assert h.tv.committed_bytes() == 0


def test_a_request_never_waits_for_host_ram(card):
    """Every region is taken by a conversation that is over, host RAM has room for one: the older one goes, and where nothing may go the one at hand is not kept. Either way the region is free when the copy has ended.
    MUTANT (saving waits until somebody gives rows back): nobody does, and the request finds no region while nobody computes."""
    h = House(card, talks=2)
    ram, rests, gone = RAM.Store(4, 8), {}, []

    def drop():
        if rests:
            gone.append(next(iter(rests)))
            ram.back(rests.pop(gone[-1]))
        return bool(gone) and gone[-1] not in rests and len(gone) <= 1

    def saver(talk, tokens, key):
        s = RAM.Saved()
        try:
            rests[key] = ram.take_for(tokens // 1000, drop)
            s.done()
        except RAM.NoRoom as exc:
            s.done(str(exc))
        return s

    h.t.saver = saver
    h.talk(0, 3000, 1), h.talk(1, 3000, 2)
    assert h.t.take() is None
    h.t.close(0, h.t.save(0, 3000, "one"), [])
    h.t.close(1, h.t.save(1, 3000, "two"), [])
    assert h.t.take() == 0 and gone == ["one"] and list(rests) == ["two"]
    h.t.open(0, 5000)
    s = h.t.save(0, 5000, "three")
    h.t.close(0, s, [])
    assert s.ended() and not s.kept() and h.t.take() == 1 and h.t.closed(0) and h.t.leaving == 0


def test_a_conversation_that_could_not_be_saved_lets_its_memory_go(card, caplog):
    h = House(card)
    h.talk(0, 3000, 1)
    h.t.saver = lambda talk, tokens, key: (_ for _ in ()).throw(OSError("no"))
    s = h.t.save(0, 3000, "x")
    assert s.ended() and not s.kept() and "OSError" in s.why
    with caplog.at_level("INFO"):
        h.t.close(0, s)
    assert h.t.take() == 0 and "NOT kept (OSError: no)" in caplog.text
    h.t.saver = lambda *a: a
    assert h.t.save(1, 5, "k") == (1, 5, "k") and h.t.save(1, 0).kept()


# ---- what goes wrong ----------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("call", ["cuMemsetD8Async", "cuMemMap"])
def test_a_page_that_could_not_be_made_ready_is_not_believed_later(card, call):
    """Its owner had changed already when the card refused. MUTANT (it counts as left by the conversation): an expert's bytes are read as rows."""
    h = House(card)
    h.talk(0, 7000, 1), h.talk(1, 500, 2)
    h.t.close(0)
    card.room = card.held() + 3
    h.grow(3), h.experts(3)
    card.room = 400
    h.t.asked = (0, 7000)
    h.t._hold()
    assert h.lend.set_rows(BOOT) == 0
    h.t.asked = (0, 0)
    card.fail_on(call, 2)
    try:
        h.t.open(0, 7000)
    except Exception:  # noqa: BLE001 -- it is asked again below
        pass
    h.t.close(0)
    assert h.talk(0, 7000, 1)
    assert h.stands(1, 0, CHUNK, 2)


def test_the_driver_gets_what_a_prompt_needs(card):
    """The conversation that was here before was longer: what the new one has no use for goes to the driver before its prompt runs."""
    h = House(card, talks=1)
    h.talk(0, 8000, 1)
    before = card.held()
    h.t.close(0)
    sched = types.SimpleNamespace(waiting_queue=[types.SimpleNamespace(origin_input_ids=range(500))], running_batch=types.SimpleNamespace(reqs=[]))
    h.t.tick(sched)
    assert card.held() < before - 5 and h.t.parked_bytes() == 0 and h.t.owed_bytes() == 0
    card.log.clear()
    h.t.open(0, 500)
    assert h.t.device_bytes() == h.tv.committed_bytes() and not card.log


def test_a_question_that_arrives_while_pages_go_to_the_driver_keeps_the_rest(card):
    """They go page by page on a thread of their own. MUTANT (what is about to be taken is not looked at again): the conversation finds nothing any more."""
    h = House(card)
    h.talk(0, 7000, 1), h.t.close(0)
    go, idle = h.p._to_driver, len(h.p.idle)

    def one(i):
        go(i)
        if len(h.p.idle) == idle - 2:
            h.t.asked = (0, 7000)
            h.t._hold()

    h.p._to_driver = one
    assert h.p.give() == 2 * G and h.t.owed_bytes() > 0
    h.t.asked = (0, 0)
    lost = h.talk(0, 7000, 1)
    assert lost and lost[0][0] > 0, "the beginning is still there"


def test_a_row_without_memory_shows_0xff_where_a_broken_one_is_recognized(card):
    """The scales take no part in the change of owner."""
    h = House(card)
    h.talk(0, 7000, 1), h.talk(1, 500, 2)
    h.t.close(0)
    card.room = card.held() + 3
    h.grow(3), h.experts(3)
    h.t.asked = (0, 7000)
    h.t._hold()
    assert h.lend.set_rows(BOOT) == 0
    va, n = h.row(0, BOOT + 2, "scale")
    assert (card.read(va, 16) == 0xFF).all() or h.lend._spans(BOOT, BOOT + 1)
    assert all(at[0] == h.rv.offsets["w"] for at in h.p.of)


def test_what_everybody_is_told(card, monkeypatch):
    """The lend counts these pages as room of a decode, never of a prompt's pass; the books have them on the card."""
    h = House(card)
    h.talk(0, 7000, 1), h.talk(1, 500, 2)
    KI.reset_for_tests()
    KI.install(h.t)
    try:
        h.t.close(0)
        parked = h.t.parked_bytes()
        assert parked > 0 and KI.parked_bytes() == parked and LR._kv_parked_mib() == parked / TK_MIB and KI.device_bytes() == h.tv.committed_bytes() + parked + KI.REPLACEMENT_BYTES
        monkeypatch.setattr(LR, "driver_free_mib", lambda: 3000.0)
        monkeypatch.setattr(LR, "rest_on", lambda: False)
        lend = types.SimpleNamespace(stopped=None, arena=types.SimpleNamespace(backed_to=10), k_now=10, k_boot=10, level_bytes=TK_MIB, lent_levels=lambda: 0, pass_post_mib=9000.0, k_max=99999,
                                     levels_lendable=lambda: 99999, levels_for=lambda m: int(m), _count_rest=lambda *a: None)
        keep = lambda need, decode: LR.LendRows.keep_levels(lend, need, 0.0, None, decode)  # noqa: E731
        with_, without = keep(0.0, True), keep(100.0, False)
        monkeypatch.setattr(KI, "parked_bytes", lambda: 0)
        assert with_ - keep(0.0, True) == parked // TK_MIB and without == keep(100.0, False)
    finally:
        KI.reset_for_tests()


TK_MIB = 1 << 20


@pytest.mark.parametrize("lend", [None, "stands"])
def test_a_pass_that_was_priced_with_these_pages_gets_them(card, monkeypatch, lend):
    """Also where nobody lends rows. MUTANT (only a lend asks for them): the pass is as wide as if they were free, and finds the card full."""
    h = House(card)
    h.talk(0, 7000, 1), h.t.close(0)
    KI.reset_for_tests()
    KI.install(h.t)
    try:
        there = h.p.free_bytes()
        monkeypatch.setitem(LR._INSTALLED, "lend", None if lend is None else types.SimpleNamespace(net_need=None, net_short=None))
        monkeypatch.setattr(LR, "pass_net_off", lambda: None)
        monkeypatch.setattr(LR, "_lent_back_bytes", lambda: 0)
        monkeypatch.setattr(LR, "driver_free_mib", lambda: 1500.0)
        monkeypatch.setattr(LR, "_before_prefill", lambda lend, drv, wait_s, poll, need, short, most=None: LR._pages_first(need))
        assert LR.returnable_bytes() == there > 5 * G
        LR.before_prefill(None, need_mib=400.0), LR.before_prefill(None, need_mib=None)
        assert h.p.free_bytes() == there, "the driver has enough, or nobody knows what is needed"
        LR.before_prefill(None, need_mib=1500.0 - LR.PLAN_LINE_MIB + 3 * G / TK_MIB)
        assert h.p.free_bytes() == there - 3 * G
        LR.before_prefill(None, need_mib=9000.0)
        assert h.p.free_bytes() == 0 == LR.returnable_bytes()
    finally:
        KI.reset_for_tests()


# ---- the watch ----------------------------------------------------------------------------------------------------------------------------------------------
def test_the_watch_holds_a_sample_against_host_ram(card, caplog):
    h, passed = House(card), []
    w = TP.Watch(h.p, lambda: types.SimpleNamespace(query=lambda: bool(passed)))
    at = w.sample(5000, 3)
    assert at[0] == 0 and at[-1] == 4999 and 32 < len(at) <= w.SAMPLE and len(w.sample(10, 0)) == 10 and w.sample(5000, 4).tolist() != at.tolist()
    ram = np.random.default_rng(0).integers(0, 256, (len(at), 32), np.uint8)
    w.look(torch.from_numpy(ram.copy()), ram, "conversation 0")
    assert w.tick() == 0 and w.looked == 0, "nobody waits for it"
    passed.append(1)
    assert w.tick() == 0 and w.line() == f"watched 1 conversations, {len(at)} rows, wrong 0" and not h.p.doubt
    h.talk(0, 3000, 1)
    bad = ram.copy()
    bad[5, 7] ^= 1
    w.look(torch.from_numpy(bad), ram, "conversation 0")
    with caplog.at_level("ERROR"):
        assert w.tick() == 1
    assert w.wrong == 1 and "1 of" in caplog.text
    h.t.close(0)
    assert h.talk(0, 3000, 1) == [(0, 4096)], "from now on nothing on the card is believed"


def test_the_watch_names_what_is_wrong(card, caplog):
    """The place, the table and the bytes: who wrote there, or whose copy it is, can be told from the log. Two valid versions of a first row, a last row half written, a row that is somebody else's look different."""
    h = House(card)
    parts = [(("rows", 2), 24), (("keys", 2), 8), (("rows", 20), 32)]
    at = np.array([0, 17, 400, 9000, 50489])
    ram = np.random.default_rng(3).integers(0, 256, (5, 64), np.uint8)

    def said(change, **kw):
        w = TP.Watch(h.p, lambda: types.SimpleNamespace(query=lambda: True))
        got = ram.copy()
        change(got)
        w.look(torch.from_numpy(got), ram, "conversation 0", **kw)
        caplog.clear()
        with caplog.at_level("ERROR"):
            assert w.tick() == 1 == w.wrong
        return caplog.text, got

    def one(got):
        got[0, 25] ^= 1                                                      # (a key's second byte)
    text, got = said(one, at=at, parts=parts)
    assert f"place 0: ('keys', 2) 1 of 8 B from byte 1 on, card {got[0, 25:33].tobytes().hex()} saved {ram[0, 25:33].tobytes().hex()} (looked at 0 .. 50489)" in text and "1 of 5 rows" in text

    def last(got):
        got[4, 30:] = ~got[4, 30:]
    text, _got = said(last, at=at, parts=parts)
    assert "place 50489: ('keys', 2) 2 of 8 B from byte 6 on" in text and "('rows', 20) 32 of 32 B from byte 0 on" in text and "('rows', 2) " not in text

    def every(got):
        got[:] = ~got
    text, _got = said(every, at=at, parts=parts)
    assert text.count("place ") == 4 and "; and 1 more" in text and "place 50489" not in text
    text, _got = said(one)
    assert "from now on every conversation is copied from host RAM" in text and " | " not in text, "as before where nobody says what a row is"
    text, _got = said(one, at=at)
    assert "place 0: row 1 of 64 B from byte 25 on" in text
    text, _got = said(one, at=at, parts=parts[:2])
    assert "1 of 5 rows" in text and "the parts named have 32" in text, "a wrong description takes nothing from the verdict"
    w = TP.Watch(None, lambda: types.SimpleNamespace(query=lambda: True))
    w.passed += 3
    w.look(torch.from_numpy(ram.copy()), ram, "conversation 0", at, parts)
    assert w.tick() == 0 and w.line() == "watched 1 conversations, 5 rows, wrong 0, 3 rows left out, their copy is another conversation's"


# ---- several of them compute, one is over ----------------------------------------------------------------------------------------------------------------
RINGS = [TK.Part("rows", MOST + 1, 96, 1, torch.uint8), TK.Part("keys", MOST // 2 + 1, 32, 2, torch.uint8), TK.Part("window", 3 * 34, 256, 0, torch.float32, False), TK.Part("drafts", 40, 256, 0, torch.float32, False),
         TK.Part(("open", 20, "wkv"), 14, 192, 0, torch.float32, False), TK.Part(("open", 20, "wgate"), 14, 192, 0, torch.float32, False)]


class Rounds:
    """What the rounds of several conversations write, and what must stand there afterwards: arrays beside the card for each of them."""

    def __init__(self, h):
        self.h, self.t, self.is_, self.at = h, h.t, {}, {}

    def place(self, talk, p):
        return self.h.tv.va(TK.FIELD, talk * self.t.step + self.t._at[self.t.parts.index(p)])

    def begin(self, talk, tokens):
        self.t.open(talk, tokens)
        self.is_[talk], self.at[talk] = {p.name: np.zeros((p.rows, p.width), np.uint8) for p in self.t.parts}, 0
        for p in self.t.parts:                                               # (its rings are filled when its prompt is through)
            if not p.ratio:
                self.put(talk, p, range(p.rows), 7 + talk)
        self.round(talk, tokens)

    def put(self, talk, p, rows, seed):
        va = self.place(talk, p)
        for r in rows:
            x = np.random.default_rng((seed, r, p.width)).integers(0, 256, p.width, np.uint8)
            self.h.card.write(va + r * p.width, x)
            self.is_[talk][p.name][r] = x

    def round(self, talk, n):
        """``n`` tokens more: their rows and keys and those of an unfinished group, the open group's values, a row a block in the ring, the drafter's."""
        a, b = self.at[talk], self.at[talk] + n
        self.t.grow(talk, b)
        for p in self.t.parts:
            blocks, ring = (3, 34) if p.name == "window" else (1, p.rows)
            self.put(talk, p, [*range(a // p.ratio, b // p.ratio), p.rows - 1] if p.ratio else [k * ring + x % ring for k in range(blocks) for x in range(max(a, b - 6), b)], 1000 * talk + b)
        self.at[talk] = b

    def right(self, talk):
        """Every byte of the conversation: its rings whole, its tables as far as it goes, and their last rows."""
        for p in self.t.parts:
            va, is_, n = self.place(talk, p), self.is_[talk][p.name], min(p.rows, self.at[talk] // p.ratio) if p.ratio else p.rows
            if not (np.array_equal(self.h.card.read(va, n * p.width), is_[:n].reshape(-1)) and np.array_equal(self.h.card.read(va + (p.rows - 1) * p.width, p.width), is_[-1])):
                return False
        return True


@pytest.mark.parametrize("by_threads", [False, True])
@pytest.mark.parametrize("over", [0, 1, 3])
def test_one_is_over_in_the_midst_of_the_others_rounds(card, monkeypatch, over, by_threads):
    """Four compute and one of them ends; its last round is still on the card. The others' rounds go on in front of that event, while its memory leaves and behind it: byte for byte their rings and tables are what their rounds
    wrote. Its own stand until the event has passed. Then experts have its pages and a new conversation its place. MUTANTS (the memory goes without waiting for the event; the region beside it goes)."""
    from flliper.srt import formhp_hostkv

    monkeypatch.setattr(sys.modules[__name__], "PARTS", RINGS)
    h = House(card, talks=4, head=14, worker=formhp_hostkv.HostKvWorker() if by_threads else INLINE)
    r, passed, seen = Rounds(h), threading.Event(), []
    h.t._out, h.lend._worker = formhp_hostkv.HostKvWorker(), INLINE
    for k in range(4):
        r.begin(k, 900 + 400 * k)
    others = [k for k in range(4) if k != over]
    h.t.close(over, fence=types.SimpleNamespace(synchronize=lambda: (passed.wait(60), seen.append(r.right(over)))))
    for i in range(12):
        for k in others:
            r.round(k, 1 + (i + k) % 6)
        assert all(r.right(k) for k in others)
    assert r.right(over) and not seen and not h.t.closed(over) and h.t.take() is None, "a round on the card may still read it"
    passed.set()
    for i in range(80):                                                      # (its memory leaves meanwhile)
        for k in others:
            r.round(k, 1 + (i + k) % 6)
    assert h.t.ends[over].wait(60) and seen == [True] and h.t.take() == over and h.t.leaving == 0
    assert all(r.right(k) for k in others) and h.t.parked_bytes() > 0
    h.lend.prepare(BOOT + 6)
    k = h.lend.backed_to - BOOT
    assert k > 0 and h.lend.set_rows(BOOT + k) == 0
    h.experts(k)
    for i in range(12):
        for x in others:
            r.round(x, 1 + (i + x) % 6)
    assert h.whole(k) and all(r.right(x) for x in others), "nor does an expert come into anybody's memory"
    r.begin(h.t.take(), 700)
    for i in range(12):
        for x in range(4):
            r.round(x, 1 + (i + x) % 6)
    assert all(r.right(x) for x in range(4)) and h.whole(k) and h.t.late == 0
    for x in range(4):
        h.t.close(x, fence=())
        assert h.t.ends[x].wait(60)
    assert h.lend.set_rows(BOOT) == 0
    h.p.give()
    assert h.tv.committed_bytes() == 0 == h.t.device_bytes() == h.t.leaving and card.held() == h.rv.committed_bytes() // G + 2 and card.invalid_unmaps == 0, "everybody gave back his own, once"


# ---- everything at once --------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(12))
def test_whoever_takes_turns_nobody_loses_a_byte(card, seed):
    rng = np.random.default_rng(seed)
    h, open_, ram, lent = House(card, talks=3, head=14), {}, {}, 0
    told = lambda: h.t.idle_bytes() >= 0 and h.t.owed_bytes() >= 0  # noqa: E731
    for turn in range(60):
        what = rng.choice(["open", "close", "grow", "shrink", "lend", "back", "tight"])
        if what == "open" and h.t.take() is not None:
            who = int(rng.integers(0, 4))
            t = h.t.take(next((r for r, w in ram.items() if w == who), None))
            if who not in open_.values():
                tokens = int(rng.integers(1, MOST - 2 * CHUNK))
                h.t.open(t, tokens)
                lost = {c for a, b in h.t.lost(t) for c in range(a, b, CHUNK)}
                for c in range(0, h.t.there(t), CHUNK):                      # what stands there is what the one before left; the keeper knows whose that is
                    if c in lost or ram.get(t) != who:
                        h.says(t, c, min(MOST, c + CHUNK), who)
                    assert h.stands(t, c, min(MOST, c + CHUNK), who), (turn, t, c)
                if ram.get(t) != who:
                    ram[t] = who
                open_[t] = who
        elif what == "close" and open_:
            t = int(rng.choice(sorted(open_)))
            h.t.close(t)
            open_.pop(t)
        elif what in ("lend", "tight"):
            card.room = 400 if what == "lend" else card.held() + 4
            before = lent
            h.lend.prepare(BOOT + int(rng.integers(1, 15)))
            k = h.lend.backed_to - BOOT
            if k > before:
                assert h.lend.set_rows(BOOT + k) == 0
                lent = k
                h.experts(lent, 5)
            card.room = 400
        elif what == "back" and lent:
            lent = int(rng.integers(0, lent))
            assert h.lend.set_rows(BOOT + lent) == 0
        assert told() and h.whole(lent, 5), (turn, what)
        for t, who in open_.items():
            for c in range(0, h.t.there(t), CHUNK):
                assert h.stands(t, c, min(MOST, c + CHUNK), who), (turn, what, t, c)
        assert card.held() == (h.t.device_bytes() + h.rv.committed_bytes()) // G + 2, (turn, what)
    for t in list(open_):
        h.t.close(t)
    assert h.lend.set_rows(BOOT) == 0
    h.p.give()
    assert card.held() == h.rv.committed_bytes() // G + 2 and card.invalid_unmaps == 0
