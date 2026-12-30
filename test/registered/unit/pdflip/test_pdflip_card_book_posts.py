# SPDX-License-Identifier: Apache-2.0
"""What a change takes of a card beside the pieces of the weights: its bytes in the card's book (VramCredit.hold), and how much of a card a waking group may take early (pdflip/wake_room.py)."""
from __future__ import annotations

import logging
import os
import random
import time
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt.managers import pdflip_memory_saver as ms
from flliper.srt.pdflip import wake_room as WR
from flliper.srt.pdflip.sleep_lmem import LmemPark

MIB = 1 << 20
FLOOR, NEED, POST = 100 * MIB, 600 * MIB, 300 * MIB


@pytest.fixture
def book(tmp_path):
    n = iter(range(100))
    return lambda: ms.VramCredit(f"GPU-{next(n)}", credit_dir=str(tmp_path))


def _granted(credit, free, need=NEED, epoch="7"):
    """Whether a piece of ``need`` bytes gets its room on a card that has ``free`` bytes free: one look through every door of the wait."""
    try:
        credit.wait_for(need, budget_s=0.0, tag="w", free_bytes_now=free, free_reader=lambda: free, floor_bytes=FLOOR, epoch=epoch, alloc_poll_s=0.0)
        return True
    except ms.PdFlipVramCreditRefused:
        return False


DOORS = {"nothing given up yet": (0, False), "the sleeper has given up as much": (NEED, False), "it has given up less": (NEED - 1, False), "and gives nothing more": (NEED - 1, True)}


@pytest.mark.parametrize("door", list(DOORS))
@pytest.mark.parametrize("first", ["the leg", "the post"])
def test_what_is_booked_and_not_yet_taken_is_nobody_elses(book, door, first):
    """The card reads those bytes as free. Every way to a grant leaves them alone, to the byte, and only until they are taken: from then on the reading lacks them itself."""
    given, over = DOORS[door]

    def opened():
        credit = book()
        if first == "the leg":
            credit.begin_leg("7")
        post = credit.hold("rows", POST, epoch="7")
        if first != "the leg":
            credit.begin_leg("7")
        if given:
            credit.publish("w0", given)
        if over:
            credit.leg_complete()
        return credit, post
    assert not _granted(opened()[0], FLOOR + NEED + POST - 1)
    assert _granted(opened()[0], FLOOR + NEED + POST)
    for back in (False, True):
        credit, post = opened()
        post.live()
        if back:
            post()
        assert not _granted(credit, FLOOR + NEED - 1)
        assert _granted(credit, FLOOR + NEED)


def test_a_staging_of_the_weights_leaves_it_alone_too(book):
    credit = book()
    credit.begin_leg("7")
    post = credit.hold("rows", POST, epoch="7")
    ask = lambda free: credit.debit("ipc-stage", NEED, free_bytes=lambda: free, floor_bytes=FLOOR)  # noqa: E731
    assert not ask(FLOOR + NEED + POST - 1)
    post.live()
    assert not ask(FLOOR + NEED - 1) and ask(FLOOR + NEED)
    credit.publish("w0", NEED - 1)                                      # promised to the waking rank: a second staging has to leave that too, and the first one
    assert not ask(FLOOR + NEED + 2 * NEED - 2) and ask(FLOOR + NEED + 2 * NEED - 1)
    assert not credit.debit("ipc-stage", NEED, free_bytes=lambda: None, floor_bytes=FLOOR)


def test_a_change_begins_with_its_own_posts_and_nobody_elses(book):
    credit = book()
    credit.begin_leg("6")
    old = credit.hold("rows", POST, epoch="6")
    credit.publish("w0", 5)
    assert credit.read()["staged_bytes"] == POST
    new = credit.hold("rows", 2 * POST, epoch="7")                       # the first word of the next change, before its leg
    state = credit.read()
    assert (state["epoch"], state["staged_bytes"], state["credit_bytes"], state["leg_complete"]) == ("7", 2 * POST, 0, False)
    old.live()
    old()                                                               # late: it is not this change's
    assert credit.read()["staged_bytes"] == 2 * POST and not credit.read().get("live_bytes")
    new.live()
    for _ in range(2):                                                  # a leg that comes in several requests opens several times
        credit.begin_leg("7")
        state = credit.read()
        assert (state["staged_bytes"], state["live_bytes"], state["overdraw_bytes"], state["consumed_bytes"]) == (2 * POST, 2 * POST, 2 * POST, 0)
    new()
    state = credit.read()
    assert not state["posts"] and (state["staged_bytes"], state["live_bytes"], state["overdraw_bytes"], state["consumed_bytes"]) == (0, 0, 0, 0)
    credit.begin_leg("8")
    assert "posts" not in credit.read() and ms.not_yet_taken(credit.read()) == 0


def test_the_book_adds_up_whatever_comes_in_whatever_order(book):
    """Posts of both processes, stagings and pieces against a plain model of them."""
    rnd = random.Random(3)
    for seed in range(30):
        credit, posts, stages = book(), [], []
        credit.begin_leg("7")
        for step in range(40):
            do = rnd.choice(["hold", "live", "back", "stage", "unstage", "publish", "begin"])
            if do == "hold":
                n = rnd.randrange(1, 900)
                posts.append([credit.hold(rnd.choice(["rows:P", "rows:D"]), n, epoch="7"), n, False])
            elif do == "live" and posts:
                x = rnd.choice(posts)
                x[0].live()
                x[2] = True
            elif do == "back" and posts:
                posts.pop(rnd.randrange(len(posts)))[0]()
            elif do == "stage":
                n = rnd.randrange(1, 900)
                if credit.debit("ipc-stage", n, free_bytes=lambda: 10 ** 6, floor_bytes=0):
                    stages.append([ms.StageBooking(credit, "ipc-stage", n), n, False])
                    if rnd.random() < 0.7:
                        stages[-1][0].live()
                        stages[-1][2] = True
            elif do == "unstage" and stages:
                stages.pop(rnd.randrange(len(stages)))[0]()
            elif do == "publish":
                credit.publish("w", rnd.randrange(900))
            elif do == "begin" and not stages:
                credit.begin_leg("7")
            state, all_ = credit.read(), posts + stages
            assert int(state.get("staged_bytes", 0)) == sum(n for _b, n, _l in all_), (seed, step, do)
            assert int(state.get("live_bytes", 0)) == sum(n for _b, n, live in all_ if live), (seed, step, do)
            assert ms.not_yet_taken(state) == sum(n for _b, n, live in all_ if not live), (seed, step, do)
            assert sum(n for n, _live in (state.get("posts") or {}).values()) == sum(n for _b, n, _l in posts), (seed, step, do)
        for x in posts + stages:
            x[0]()
        state = credit.read()
        assert all(int(state.get(k, 0)) == 0 for k in ("staged_bytes", "live_bytes", "overdraw_bytes", "consumed_bytes")) and not state.get("posts")


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# how much of a card a waking group may take early
# ---------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def _small_numbers(monkeypatch):
    monkeypatch.setattr(WR, "_NEAR_OOM", 0)


class Card:
    """An updater as far as :mod:`wake_room` asks it."""

    def __init__(self, free, floor=1000, park=None):
        self.scheduler, self.free, self.floor, self._pdflip_lmem_park, self.restored, self.book, self.seen = NS(), free, floor, park, 0, None, []

    def _pdflip_free_bytes(self):
        return self.free

    def _pdflip_corridor_floor_bytes(self):
        return self.floor

    def _pdflip_restore_lmem_at_wake(self):
        self._pdflip_lmem_park, self.restored = None, self.restored + 1
        self.seen.append(None if self.book is None else dict(self.book.read()["posts"]))

    def _pdflip_group_name(self):
        return "P"

    def _pdflip_card_uuid(self):
        return "the card"

    def _pdflip_credit_reader(self, epoch):
        return (self.book, epoch)


def test_the_weights_go_on_in_any_order():
    card = Card(10_000)
    assert WR.spare(card, "1", walk=6_000) == 3_000
    assert WR.spare(card, "1", walk=6_000, first=2_500) == 500 and WR.spare(card, "1", walk=6_000, first=3_001) == 0
    assert WR.spare(card, "1", walk=9_500, back=2_000) == 1_500, "the parcels go whatever happens"
    assert WR.spare(card, "1", walk=0, back=5_000) == 9_000, "but what is free now is all there is now"
    card.free = None
    assert WR.spare(card, "1", walk=0) == 0


@pytest.mark.parametrize("floor, reserve_mib, near, stays", [(1000, 0, 0, 1000), (1000, 3, 0, 3 << 20), (4 << 20, 3, 0, 4 << 20), (1000, 0, 2 << 20, 2 << 20), (1000, 1, 2 << 20, 2 << 20)])
def test_what_is_taken_early_leaves_what_the_places_ask_for(monkeypatch, floor, reserve_mib, near, stays):
    """The places of group D want the card's reserve free, and never less than the near-OOM line, whatever the corridor's floor is: what is taken before them may not go below."""
    from flliper.srt.managers import corridor_guard

    monkeypatch.setattr(corridor_guard, "user_reserve_by_card", lambda: {"the card": reserve_mib, "another": 9})
    monkeypatch.setattr(WR, "_NEAR_OOM", near)
    card = Card(8 << 20, floor=floor)
    assert WR.spare(card, "1", walk=0) == (8 << 20) - stays
    assert WR.spare(card, "1", walk=3 << 20, first=1 << 20) == max(0, (4 << 20) - stays)


@pytest.mark.parametrize("kernel, saved, parked, target", [(None, 1024, 0, 1024), (512, 1024, 0, 1024), (2320, 1024, 0, 2320), (2320, 1024, 256, 2320), (2320, 1 << 20, 0, 2320), (None, 1 << 20, 0, 1024)])
def test_the_book_has_the_stack_the_wake_raises_the_limit_to(monkeypatch, kernel, saved, parked, target):
    """A kernel may need more than was given back at the sleep, and an oversized one is not put back: the reservation is booked as large as it becomes."""
    from flliper.srt.pdflip import sleep_lmem
    from flliper.srt.utils import lmem_census

    monkeypatch.setattr(lmem_census, "_census", {} if kernel is None else {"a small one": 8, "the largest": kernel})
    park = LmemPark(saved_stack_bytes=saved, parked_stack_bytes=parked, threads=2048, base_stack_bytes=1024)
    has, limit = (target - parked) * 2048, [parked]
    driver = NS(get_stack_bytes=lambda: limit[0], set_stack_bytes=lambda n: limit.__setitem__(0, n))
    done = sleep_lmem.restore_lmem(driver=driver, park=park, nvml_bytes=lambda: None, booked_stack_bytes=kernel)
    assert (done.restored_stack_bytes - parked) * 2048 == has
    card = Card(0, park=park)
    assert WR.stack(card, "1", has - 1) == 0 and not card.restored
    assert WR.stack(card, "1", has) == has and card.restored == 1


@pytest.mark.parametrize("who", ["the file", "its own value"])
def test_switched_off_the_stack_reservation_comes_at_the_end(tmp_path, monkeypatch, who):
    monkeypatch.setenv("FLLIPER_PDFLIP_SWITCH_FILE", str(tmp_path / "switches.json"))
    card = Card(0, park=LmemPark(saved_stack_bytes=1024, parked_stack_bytes=0, threads=1))
    if who == "the file":
        (tmp_path / "switches.json").write_text('{"FLLIPER_PDFLIP_WAKE_STACK_FIRST": "0"}')
    else:
        monkeypatch.setenv("FLLIPER_PDFLIP_WAKE_STACK_FIRST", "0")
    assert WR.stack(card, "1", 1024) == 0 and not card.restored
    (tmp_path / "switches.json").write_text('{"FLLIPER_PDFLIP_WAKE_STACK_FIRST": "1"}')
    assert WR.stack(card, "2", 1024) == 1024 and card.restored == 1


def test_no_piece_waits_for_what_was_taken_early():
    """The tightest moment of the last leg says how much there was; what had been taken early in it counts as if it had not."""
    card = Card(10_000)
    WR.took(card, "1", 700)
    for free, need in ((9_000, 1_000), (4_000, 1_800), (6_000, 1_000)):
        WR.asked(card, "1", free, need, 1_000)
    WR.asked(card, "1", None, 5, 1_000)
    assert WR.spare(card, "1", walk=0) == 9_000, "a leg does not go by itself"
    assert WR.spare(card, "2", walk=0) == 1_200 + 700 and WR.spare(card, "2", walk=0, first=500) == 1_400
    WR.took(card, "2", 900)
    assert WR.spare(card, "2", walk=0) == 1_000
    WR.asked(card, "2", 1_500, 1_000, 1_000)                             # this piece had to wait for 500: so much less may be gone early the next time
    WR.asked(card, "2", 9_000, 1_000, 1_000)
    assert WR.spare(card, 3, walk=0) == 400
    assert WR.spare(card, "4", walk=0) == 400, "a leg without a word of the pieces changes nothing"
    WR.took(card, "4", 100)
    WR.asked(card, "4", 1_000, 700, 1_000)
    assert WR.spare(card, "5", walk=0) == 0
    WR.asked(NS(scheduler=None), "5", 1, 1, 1)


def test_the_stack_reservation_comes_first_where_there_is_room(caplog):
    caplog.set_level(logging.INFO)
    park = LmemPark(saved_stack_bytes=1024, parked_stack_bytes=0, threads=68 * 1536)
    size = 1024 * 68 * 1536
    card = Card(0, park=park)
    assert WR.stack(card, "1", size - 1) == 0 and not card.restored and "comes at the end of the leg: 102 MiB, and 101 MiB are to spare now" in caplog.text
    assert WR.stack(card, "1", size) == size and card.restored == 1 and WR._tight(card, "1").taken == size
    assert WR.stack(card, "1", size) == 0 and card.restored == 1, "once a change"
    card = Card(0, park=LmemPark(saved_stack_bytes=1024, parked_stack_bytes=1024, threads=1, refused="the driver says no"))
    assert WR.stack(card, "1", size) == 0 and not card.restored


def test_the_stack_reservation_stands_in_the_book_until_the_leg_is_over(book):
    size = 1024 * 2048
    card = Card(0, park=LmemPark(saved_stack_bytes=1024, parked_stack_bytes=0, threads=2048))
    card.book = book()
    assert WR.stack(card, "7", size) == size and card.seen == [{"stack:P": [size, 0]}], "booked before the driver is asked for it"
    card.book.begin_leg("7")
    assert card.book.read()["posts"] == {"stack:P": [size, size]} and ms.not_yet_taken(card.book.read()) == 0
    WR.over(card)
    assert not card.book.read()["posts"] and card.book.read()["staged_bytes"] == 0
    WR.over(card)
    WR.over(NS(scheduler=None))

    def full(*_a, **_k):
        raise OSError("no space left")
    card = Card(0, park=LmemPark(saved_stack_bytes=1024, parked_stack_bytes=0, threads=2048))
    card.book = NS(hold=full, read=lambda: {"posts": {}})
    assert WR.stack(card, "7", size) == size and card.restored == 1, "a book that cannot be written stops nothing"


def test_a_post_is_nothing_the_other_side_still_gives_back(book):
    """Behind its last word the sleeper gives back its staging only: the waking rank does not wait for its own posts, it hears at once that there is no more."""
    credit = book()
    credit.begin_leg("7")
    credit.hold("stack:D", 10 * NEED, epoch="7").live()
    credit.leg_complete()
    t0 = time.monotonic()
    with pytest.raises(ms.PdFlipVramCreditRefused, match="will release nothing further"):
        credit.wait_for(NEED, budget_s=8.0, tag="w", free_bytes_now=0, free_reader=lambda: FLOOR, floor_bytes=FLOOR, epoch="7", alloc_poll_s=8.0)
    assert time.monotonic() - t0 < 4, "it has waited for its own"
