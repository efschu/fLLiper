# SPDX-License-Identifier: Apache-2.0
"""A piece of the weights is mapped as soon as its card has room for it above what is kept free there: the reserve that is set for the card, never less than 400 MiB (pdflip/wake_room.py). Before, it
waited for 1 024 MiB more, a planning figure nobody had measured. What is booked on the card and not taken yet is left alone, once, whichever of the two groups asks (VramCredit.take)."""
from __future__ import annotations

import json
import logging
import os
import random
import threading
import time
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt.managers import corridor_guard as CG
from flliper.srt.managers import pdflip_memory_saver as MS
from flliper.srt.managers.scheduler_components.weight_updater import SchedulerWeightUpdaterManager as M
from flliper.srt.pdflip import change_switches as CS
from flliper.srt.pdflip import wake_room as WR
from flliper.srt.pdflip import weight_exchange_bounce as bx

MiB, EPOCH = 1 << 20, "17.4"


class Card:
    """The memory of one card: what is free is what nobody has taken. ``tightest``: the least there ever was."""

    def __init__(self, free_mib: int):
        self.free, self.lock = free_mib * MiB, threading.Lock()
        self.tightest = self.free

    def take(self, n: int) -> None:
        with self.lock:
            self.free -= n
            self.tightest = min(self.tightest, self.free)
            assert self.free >= 0, "the driver says out of memory"

    def give(self, n: int) -> None:
        with self.lock:
            self.free += n

    def read(self) -> int:
        return self.free


@pytest.fixture
def book(tmp_path):
    b = MS.VramCredit("card", credit_dir=str(tmp_path / "book"))
    b.begin_leg(EPOCH)
    return b


def take(book, card, need_mib, keep_mib=400, staging_mib=0, tag="weights_1", epoch=EPOCH):
    return book.take(tag, need_mib * MiB, epoch=epoch, keep=keep_mib * MiB, staging=staging_mib * MiB, free_reader=card.read)


def test_the_room_is_what_is_free_above_the_line_and_the_piece_is_booked_until_it_is_mapped(book):
    card = Card(3000)
    booked, seen = take(book, card, 2601)
    assert booked is None and seen["left_bytes"] == -1 * MiB and "posts" not in book.read(), "not now, and nothing is written"
    booked, seen = take(book, card, 2600)
    assert seen["left_bytes"] == 0 and MS.not_yet_taken(book.read()) == 2600 * MiB and book.read()["consumed_bytes"] == 2600 * MiB
    card.take(2600 * MiB)
    booked()
    state = book.read()
    assert not state["posts"] and not any(state[k] for k in ("staged_bytes", "live_bytes", "overdraw_bytes")) and state["consumed_bytes"] == 2600 * MiB


def test_what_the_other_group_has_booked_is_left_to_it_once(book):
    """The depositor's staging: booked and not taken it is taken off the reading, taken it is missing there already."""
    card = Card(5000)
    assert book.debit("ipc-stage", 1657 * MiB, free_bytes=card.read, floor_bytes=400 * MiB)
    assert take(book, card, 2944)[0] is None and take(book, card, 2943)[1]["hidden_bytes"] == 1657 * MiB
    booked = MS.StageBooking(book, "ipc-stage", 1657 * MiB)
    card.take(1657 * MiB)
    booked.live()
    book.refund("piece weights_1", 2943 * MiB, epoch=EPOCH)
    assert take(book, card, 2944)[0] is None and take(book, card, 2943)[1]["hidden_bytes"] == 0


def test_the_other_group_leaves_a_piece_alone_that_is_not_mapped_yet(book):
    card = Card(5000)
    booked, _seen = take(book, card, 2000)
    assert not book.debit("ipc-stage", 2601 * MiB, free_bytes=card.read, floor_bytes=400 * MiB)
    card.take(2000 * MiB)
    booked()
    assert not book.debit("ipc-stage", 2601 * MiB, free_bytes=card.read, floor_bytes=400 * MiB) and book.debit("ipc-stage", 2600 * MiB, free_bytes=card.read, floor_bytes=400 * MiB)


@pytest.mark.parametrize("reserve", [0, 1800])
def test_both_groups_ask_at_once_and_the_line_holds(book, monkeypatch, reserve):
    """Two groups on one card, each taking and giving back at random. Nobody ever goes below the line, and nothing stays in the book."""
    monkeypatch.setenv(CG.USER_RESERVE_ENV, json.dumps({"the card": reserve}))
    keep = WR.keep(NS(_pdflip_card_uuid=lambda: "the card"))
    assert keep == max(400, reserve) * MiB
    card, end, bad, did = Card(6000), time.monotonic() + 6, [], {"piece": 0, "staging": 0}

    def wakes(seed, name):
        rng, held = random.Random(seed), []
        try:
            while time.monotonic() < end:
                n = rng.randrange(1, 2500) * MiB
                booked, _seen = book.take(name, n, epoch=EPOCH, keep=keep, staging=0, free_reader=card.read)
                if booked is None:
                    if held:
                        card.give(held.pop())
                    continue
                time.sleep(rng.random() / 2000)
                card.take(n)
                booked()
                held.append(n)
                did["piece"] += 1
        except BaseException as exc:  # noqa: BLE001
            bad.append(exc)

    def sleeps():
        rng = random.Random(7)
        try:
            while time.monotonic() < end:
                n = rng.randrange(1, 2500) * MiB
                if not book.debit("ipc-stage", n, free_bytes=card.read, floor_bytes=keep):
                    continue
                booked = MS.StageBooking(book, "ipc-stage", n)
                time.sleep(rng.random() / 2000)
                card.take(n)
                booked.live()
                time.sleep(rng.random() / 2000)
                card.give(n)
                booked()
                did["staging"] += 1
        except BaseException as exc:  # noqa: BLE001
            bad.append(exc)
    threads = [threading.Thread(target=wakes, args=(1, "a")), threading.Thread(target=sleeps)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not bad and min(did.values()) > 50, (bad, did)
    assert keep <= card.tightest < keep + 1000 * MiB, f"{card.tightest / MiB:.0f} MiB at the tightest"
    assert not book.read().get("posts") and MS.not_yet_taken(book.read()) == 0


def test_room_is_left_for_a_staging_that_is_still_to_be_taken(book):
    """Without it a piece that stays on the card would have to go over the host's RAM."""
    card = Card(5000)
    assert take(book, card, 2944, staging_mib=1657)[0] is None
    assert take(book, card, 2943, staging_mib=1657)[1]["staging_owed_bytes"] == 1657 * MiB
    book.refund("piece weights_1", 2943 * MiB, epoch=EPOCH)
    assert book.debit("ipc-stage", 1000 * MiB, free_bytes=card.read, floor_bytes=400 * MiB)          # a smaller one stands: the rest is still owed
    assert take(book, card, 2944, staging_mib=1657)[1]["staging_owed_bytes"] == 657 * MiB
    book.no_staging()
    assert take(book, card, 3600, staging_mib=1657)[0] is not None
    book.begin_leg("17.5")
    assert take(book, card, 3600, staging_mib=1657, epoch="17.5")[0] is None, "the next leg asks anew"
    book.leg_complete()
    assert take(book, card, 3600, staging_mib=1657, epoch="17.5")[0] is not None


def test_a_piece_that_comes_before_the_other_groups_leg_is_open_stays_booked(book):
    card = Card(5000)
    booked, _seen = take(book, card, 2000, epoch="17.5")
    book.begin_leg("17.5")
    assert MS.not_yet_taken(book.read()) == 2000 * MiB
    booked()
    assert MS.not_yet_taken(book.read()) == 0


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# the waiting itself, through the updater
# ---------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def updater(book, monkeypatch, tmp_path):
    """A waking rank on a card with a reserve of 1 800 MiB and a corridor's floor of 1 024 more; its leg has two pieces that stay on the card, 1 657 and 829 MiB."""
    monkeypatch.setenv(CG.USER_RESERVE_ENV, json.dumps({"the card": 1800}))
    monkeypatch.setenv(CS.FILE_ENV, str(tmp_path / "switches.json"))
    CS.reset_for_tests()
    card = Card(0)
    d = lambda tag, mib: NS(tag=tag, src_rank=0, dst_rank=0, nbytes=mib * MiB)  # noqa: E731
    cls = type("Updater", (M,), {"__slots__": (), "card": card, "book": book, "_pdflip_card_uuid": lambda _s: "the card", "_pdflip_free_bytes": lambda _s: card.read(), "_pdflip_corridor_floor_bytes": lambda _s: 2824 * MiB,
                                 "_pdflip_rank": lambda _s: 0, "_pdflip_group_name": lambda _s: "D", "_pdflip_foreign_leg_aborts": lambda _s: ""})
    wu = object.__new__(cls)
    wu.scheduler, wu._pdflip_bar1, wu._pdflip_leg_credit = NS(), None, book
    wu._pdflip_leg_tag_order = ["w0", "w1", "w2"]
    wu._pdflip_xchg_leg_cache = {("join", "authoritative", "D", 0): (None, NS(descs=[d("w0", 1657), d("w1", 829)]))}
    monkeypatch.setattr(bx, "seq_oncard_ipc", lambda: True)
    yield wu
    CS.reset_for_tests()


def ask(wu, need_mib, tag="w2"):
    t0 = time.perf_counter()
    booked = wu._pdflip_await_vram_credit(wu.book, tag, need_mib * MiB, EPOCH)
    return booked, (time.perf_counter() - t0) * 1e3


@pytest.mark.parametrize("on", [True, False])
def test_a_piece_waits_for_the_reserve_and_not_for_a_gigabyte_more(updater, monkeypatch, on):
    """3 836 MiB free and a piece of 1 678, as it was on the 5090: 2 158 stay, and that is more than the reserve."""
    monkeypatch.setenv(WR.RESERVE_LINE, "1" if on else "0")
    updater.card.free = 3836 * MiB
    later = threading.Timer(0.4, lambda: updater.card.give(2918 * MiB))
    later.start()
    booked, ms = ask(updater, 1678)
    later.join()
    assert (ms < 200) is on and (booked is not None) is on
    if on:
        updater.card.take(1678 * MiB)
        WR.mapped(updater, updater.book, EPOCH, "w2", booked)
        assert not updater.book.read()["posts"]


def test_what_does_not_fit_waits_for_the_next_release(updater):
    updater.card.free = 3477 * MiB                                      # 1 799 would stay
    later = threading.Timer(0.3, lambda: updater.card.give(1 * MiB))
    later.start()
    booked, ms = ask(updater, 1678)
    later.join()
    assert booked is not None and 250 < ms < 3000
    updater.card.take(1678 * MiB)
    assert updater.card.free == 1800 * MiB


def test_without_a_reserve_four_hundred_stay(updater, monkeypatch):
    monkeypatch.setenv(CG.USER_RESERVE_ENV, "")
    updater.card.free = 2077 * MiB                                      # 399 would stay
    later = threading.Timer(0.3, lambda: updater.card.give(1 * MiB))
    later.start()
    booked, ms = ask(updater, 1678)
    later.join()
    assert booked is not None and 250 < ms < 3000


def test_it_is_refused_by_name_only_when_nothing_is_released_any_more(updater):
    updater.card.free = 2000 * MiB
    later = threading.Timer(0.3, updater.book.leg_complete)
    later.start()
    t0 = time.perf_counter()
    with pytest.raises(MS.PdFlipVramCreditRefused, match="W35"):
        ask(updater, 1678)
    later.join()
    assert time.perf_counter() - t0 > 0.25


def test_the_staging_to_come_is_of_the_pieces_from_here_on(updater):
    of = updater._pdflip_staging_to_come
    assert [of(t) for t in ("w0", "w1", "w2")] == [1657 * MiB, 1657 * MiB, 0] and of("w9") is None
    updater._pdflip_xchg_leg_cache = {}
    assert of("w0") is None
    updater.card.free = 9000 * MiB
    assert ask(updater, 1000, "w0")[0] is None, "without the plan: by the corridor's floor, as before"


def test_a_late_staging_is_no_reason_to_wait_longer_than_a_second(updater):
    updater.card.free = (1800 + 1678) * MiB                             # it fits, but not beside a staging of 1 657
    booked, ms = ask(updater, 1678, "w0")
    assert booked is not None and 900 < ms < 4000


@pytest.mark.parametrize("on", [True, False])
def test_the_depositors_staging_keeps_to_the_same_line(updater, monkeypatch, on):
    monkeypatch.setenv(WR.RESERVE_LINE, "1" if on else "0")
    updater.card.free = (1800 + 1657) * MiB
    booked = updater._pdflip_stage_charge()(1657 * MiB)
    assert (booked is not None) is on
    if on:
        updater.card.take(1657 * MiB)
        booked.live()
        assert updater._pdflip_stage_charge()(1 * MiB) is None


def test_nobody_leaves_room_for_a_staging_only_where_the_piece_goes_without_one(updater):
    """The largest of the leg does not fit, the piece's own size does: the room for the ones behind it is still left. In no size, and the piece goes over the host: nobody waits for one, until a later
    piece takes one."""
    updater.card.free, log, key = (1800 + 1000) * MiB, [], ("n", "lane")
    ops = NS(raw_malloc=lambda _dev, n: updater.card.take(n) or 4096, raw_free=lambda _ptr: None)
    alloc = lambda n: bx._stage_alloc(ops, 0, key, n * MiB, log.append, "c0", largest=1657 * MiB, charge=updater._pdflip_stage_charge())  # noqa: E731
    try:
        assert alloc(829) and not updater.book.read().get("no_staging") and bx._SEQ_STAGE[key]["size"] == 829 * MiB
        updater.card.give(829 * MiB)                                     # it goes, and the next one is too large for the card in its own size too
        with pytest.raises(bx.NoRoomOnCard, match="refused by the card's VRAM credit"):
            alloc(1500)
        assert not updater.book.read().get("no_staging")
        updater._pdflip_stage_charge().none_at_all()
        assert updater.book.read()["no_staging"] is True
        assert updater.book.take("w1", 1000 * MiB, epoch=EPOCH, keep=1800 * MiB, staging=1657 * MiB, free_reader=updater.card.read)[0] is not None
        updater.book.refund("piece w1", 1000 * MiB, epoch=EPOCH)
        assert alloc(424) and "no_staging" not in updater.book.read()
    finally:
        bx._SEQ_STAGE.clear()


def test_a_staging_that_is_waited_for_comes_before_the_next_piece(updater):
    """The other group gives up the piece this one waits for only behind its staging: whoever has waited longer than that does not take its room."""
    updater.card.free = (1800 + 1678) * MiB
    charge = updater._pdflip_stage_charge()
    assert charge(1700 * MiB) is None                                    # 22 are missing
    charge.waits(1700 * MiB)
    first = threading.Timer(1.5, lambda: updater.card.give(30 * MiB))    # for the staging alone
    first.start()
    done = []
    waits = threading.Thread(target=lambda: done.append(ask(updater, 1678, "w0")))
    waits.start()
    waits.join(1.3)
    assert not done, "it has waited longer than for a staging that nobody asks for, and still leaves the room"
    first.join()
    staged = charge(1700 * MiB)
    assert staged is not None and "staging_waits" not in updater.book.read()
    updater.card.take(1700 * MiB)
    staged.live()
    updater.card.give(1757 * MiB)                                        # the piece the other group had here
    waits.join(20)
    assert done and done[0][0] is not None


def test_a_piece_that_is_just_being_mapped_is_no_reason_to_send_another_one_over_ram(updater):
    """Its pages are gone and its post still stands: for that moment it counts twice."""
    updater.card.free = 5200 * MiB
    piece, _seen = updater.book.take("w0", 1678 * MiB, epoch=EPOCH, keep=1800 * MiB, staging=1657 * MiB, free_reader=updater.card.read)
    updater.card.take(1678 * MiB)
    later = threading.Timer(0.05, piece)
    later.start()
    assert updater._pdflip_stage_charge()(1657 * MiB) is not None
    later.join()


def test_the_fewest_free_bytes_of_a_change_are_said_with_what_was_booked_then(updater, caplog):
    updater.card.free = 9000 * MiB
    for tag, need, back in (("w0", 2000, 0), ("w1", 3000, 2500), ("w2", 1000, 0)):
        booked, _ms = ask(updater, need, tag)
        updater.card.take(need * MiB)
        held = updater.book.hold("stack:D", 311 * MiB, epoch=EPOCH) if tag == "w1" else None
        WR.mapped(updater, updater.book, EPOCH, tag, booked)
        if held is not None:
            held()
        updater.card.give(back * MiB)
    with caplog.at_level(logging.INFO):
        WR.least(updater, updater.book, EPOCH)
    said = [r.getMessage() for r in caplog.records if "LEAST" in r.getMessage()]
    assert len(said) == 1 and "4000 MiB free behind w1, 311 MiB booked and not taken then; 1800 MiB are to stay free" in said[0], said
    updater.book.begin_leg("17.5")
    caplog.clear()
    WR.least(updater, updater.book, "17.5")
    assert not caplog.records, "each change has its own"
