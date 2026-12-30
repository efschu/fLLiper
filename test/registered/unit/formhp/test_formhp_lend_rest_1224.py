# SPDX-License-Identifier: Apache-2.0
"""FORMHP-LEND-ROWS-REST and FORMHP-VRAM-REST: what stays free beside lent expert rows and beside a pass is measured, not the plan line's gigabyte.

The real tick over an arena of 2 MiB levels and a card made of numbers: what the rows hold and what the decode takes beside them goes off its free bytes. The plan line is 20 MiB here, the exchange's staging 4, what
gets no second try 1. CPU only."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt import formhp_lend_rows as LR
from flliper.srt import formhp_vram_rest as R

from test_formhp_k48_lend_height_1222 import _Arena, _World

CARD = 80.0


class _Card(_World):
    def __init__(self, monkeypatch, post=10.0):
        super().__init__(monkeypatch)
        self.z = LR.LendRows(_Arena(), pass_post_mib=post)
        LR._INSTALLED["lend"] = self.z
        self.beside, self.low, self.seats = 0.0, CARD, 1
        monkeypatch.setattr(LR, "driver_free_mib", self.free)

    def free(self):
        f = CARD - 2.0 * self.z.lent_levels() - self.beside
        self.low = min(self.low, f)
        return f

    def tick(self, waits=False, need=None):
        lent = self.z.lent_levels()
        LR.tick(self, prefill_waits=waits, need_mib=need, seats=self.seats)
        self.commit()
        if not self.z.draining:              # (the exchange places nobody into a row about to go: LendRows.bound)
            self._fill()
        return self.z.lent_levels() - lent

    def answers(self, takes, seconds, beside=0.0):
        """The next answer: a prompt went before it (:func:`formhp_lend_rows.tick` forgets what the decode began with), its first round, and what it takes from then on. ``beside`` = another program's."""
        self.z.room_free, self.z.blind, self.beside = None, False, beside
        self.run(0.2)
        self.beside += takes
        return self.run(seconds)

    def begins(self, beside):
        """The decode's first round, and what it takes from then on."""
        self.run(0.05)
        self.beside = beside
        return self

    def run(self, seconds, dt=0.05):
        for _ in range(int(round(seconds / dt))):
            self.now += dt
            if self.z.lent_levels() == 0 and LR._kept_pool_mib() <= 0.0:
                self.z.measure_room(self.free())
            self.tick()
        return self.z.lent_levels()


@pytest.fixture
def card(monkeypatch):
    monkeypatch.setattr(LR, "PLAN_LINE_MIB", 20.0)
    monkeypatch.setattr(LR, "STAGING_MIB", 4.0)
    monkeypatch.setattr(LR, "HEIGHT_SAY_S", 0.0)
    monkeypatch.setattr(LR, "_beside_a_pass_mib", lambda: 2.0)
    monkeypatch.setattr(R, "no_second_try_mib", lambda: 1.0)
    monkeypatch.setattr(R, "nudge_others", lambda now=None: None)
    monkeypatch.setattr(R, "_begun_with", lambda: 3.0)
    monkeypatch.setenv(LR.HEIGHT_STAND_ENV, "0")
    monkeypatch.setenv(LR.GROW_ASYNC_ENV, "0")
    monkeypatch.delenv(LR.REST_ENV, raising=False)
    monkeypatch.setattr(LR, "GROW_MIN_LEVELS", 1)
    monkeypatch.setattr(LR, "GROW_QUIET_S", 0.0)
    was = LR._INSTALLED["lend"]
    R.reset_for_tests()
    yield lambda **kw: _Card(monkeypatch, **kw)
    LR._INSTALLED["lend"] = was
    R.reset_for_tests()


def test_a_decode_is_lent_what_it_leaves_and_not_a_level_more(card):
    c = card().begins(6.0)
    assert c.run(0.5) == (80 - 6 - 20) // 2 == 27                          # not looked at for long enough: the plan line and the staging, and what is taken already
    assert c.run(3.0) == 36                                                # 80 - 6 taken - 1 without a second try = 73 -> 36 levels
    assert c.free() == 2.0 and c.low >= 1.0                                # .. they fit; a level more would leave 0, less than what has to stay
    assert c.run(5.0) == 36                                                # and no swinging


@pytest.mark.parametrize("measured", ["1", "0"], ids=["measured", "the plan line"])
def test_no_more_levels_stand_than_whoever_waits_for_room_allows(card, monkeypatch, measured):
    """Beside a decode, whichever way what stays free is known. MUTANT (asked where it is measured alone): with FLLIPER_FORMHP_LEND_ROWS_REST=0 the lend keeps what a conversation waits for."""
    monkeypatch.setenv(LR.REST_ENV, measured)
    c = card().begins(6.0)
    c.run(3.0)
    free = c.z.keep_levels(0.0, decode=True)
    assert free > 5
    monkeypatch.setattr(LR, "_most_levels", lambda: 5)
    assert c.z.keep_levels(0.0, decode=True) == 5
    monkeypatch.setattr(LR, "_most_levels", lambda: 0)
    assert c.z.keep_levels(0.0, decode=True) == 0
    monkeypatch.setattr(LR, "_most_levels", lambda: 10 ** 6)
    assert c.z.keep_levels(0.0, decode=True) == free


def test_what_the_decode_takes_later_comes_out_of_the_lent_rows(card):
    c = card().begins(4.0)
    assert c.run(4.0) == 37 and c.free() == 2.0
    for _ in range(8):                                                     # it grows by a MiB: the rows yield, two rounds later (the experts go home, then the pages)
        c.beside += 1.0
        assert c.free() >= 0.0
        c.run(0.1)
        assert c.free() >= 1.0
    assert c.z.lent_levels() == (80 - 12 - 1) // 2 == 33
    c.beside = 5.0                                                         # it lets go again: the rows leave it what it took before
    assert c.run(2.0) == 33


class _Real(_Card):
    """The same with a model's own figures: MiB of a level, MiB the card has for lent rows and what is beside them."""

    def __init__(self, monkeypatch, level, room):
        super().__init__(monkeypatch)
        arena = _Arena(h=120)
        for t in arena.tensors:
            t.geom.row_bytes = (level << 20) // len(arena.tensors)
        self.level, self.room = float(level), float(room)
        self.z = LR.LendRows(arena, pass_post_mib=10.0)
        LR._INSTALLED["lend"] = self.z

    def free(self):
        f = self.room - self.level * self.z.lent_levels() - self.beside
        self.low = min(self.low, f)
        return f


@pytest.mark.parametrize("level, room, takes, keys", [(284, 6500.0, 325.0, 173.25), (284, 6500.0, 325.0, 618.75), (284, 6500.0, 325.0, 1584.0), (88, 8200.0, 200.0, 412.5), (88, 8200.0, 200.0, 1056.0)],
                         ids=["422B, 100 000 tokens", "422B, 400 000", "422B, a million", "95B, 400 000", "95B, a million"])
def test_the_keys_that_come_back_beside_an_answer_find_their_room(card, monkeypatch, level, room, takes, keys):
    """A conversation rests, its index keys have left the card and experts lie there; somebody else is being answered. A question asks for the keys: rows go before they come, and what the answer may still take is free all the
    time. MUTANT (the driver's word alone): too few rows go for them, they come all the same, and more is taken than the card has."""
    card()                                                                 # (its lines and its clock)
    monkeypatch.setattr(R, "no_second_try_mib", lambda: 56.0)
    c, idle, coming = _Real(monkeypatch, level, room), [keys], [0.0]
    monkeypatch.setattr(LR, "_kv_index_idle_mib", lambda: idle[0])
    monkeypatch.setattr(LR, "_keys_coming_mib", lambda: coming[0])
    c.begins(takes)
    stood = c.run(3.0)
    assert stood == int((room - takes - 56.0) // level)
    c.z.pass_post_mib = 1e5                                                # measured in a decode that had more: what the card has now is what counts
    assert c.run(0.5) == stood
    idle[0], coming[0] = 0.0, keys                                         # the question is there, its keys are not
    c.run(0.5)
    assert c.free() - keys >= 56.0 and stood - c.z.lent_levels() <= keys // level + 1, "room for them, and no more than that"
    c.beside, coming[0], c.low = c.beside + keys, 0.0, room                # they are back
    c.run(1.0)
    assert c.low >= 56.0 and c.z.lent_levels() == int((room - takes - keys - 56.0) // level)


def test_more_requests_than_were_ever_seen_keep_the_plan_line(card):
    c = card().begins(6.0)
    c.run(4.0)
    c.seats = 2
    c.run(0.2)
    assert c.z.lent_levels() == (80 - 6 - 20) // 2 == 27                   # nobody has seen what two take
    assert c.run(3.0) == 36                                                # now somebody has


@pytest.mark.parametrize("need, by_rest, by_line", [(0.0, 34, 27), (30.0, 19, 12), (68.0, 0, 0), (67.0, 0, 0), (66.0, 1, 0)])
def test_beside_a_pass_stays_what_a_pass_has_taken_over_its_booking(card, monkeypatch, need, by_rest, by_line):
    """80 free (6 of them taken): the need, 1 without a second try, 3 over a booking, 2 booked beside it."""
    c = card(post=200.0)
    c.beside = 6.0
    assert c.z.keep_levels(need) == by_rest
    monkeypatch.setenv(LR.REST_ENV, "0")
    assert c.z.keep_levels(need) == by_line


def test_what_a_pass_holds_is_not_what_a_decode_takes(card, monkeypatch):
    c = card().begins(6.0)
    assert c.run(4.0) == 36
    c.tick(waits=True, need=40.0)                                          # a prompt in between: its pass takes 40 while the decode's looks go on in front of and behind it
    c.run_mib, c.beside = 40.0, 46.0
    for _ in range(4):
        c.now += 0.05
        c.tick()
        assert c.z.room_free is None
    c.run_mib, c.beside = 0.0, 0.0                                         # the pass is over, what it held is given back; the next decode takes its 6 again
    c.begins(6.0)
    assert c.run(4.0) == 36 and max(m for _s, m in c.z.beside.values()) == 6.0
    monkeypatch.setattr(LR, "_kept_pool_mib", lambda: 5.0)                 # nor is the pass pool that is still there behind it
    monkeypatch.setattr(LR, "_drop_kept_pool", lambda kept: kept)
    c.now += 0.05
    c.tick()
    assert c.z.room_free is None


def test_what_the_user_keeps_free_stays_free(card, monkeypatch):
    monkeypatch.setattr(R, "user_reserve_mib", lambda: 9.0)
    c = card().begins(6.0)
    assert c.run(4.0) == (80 - 6 - 1 - 9) // 2 == 32 and c.free() >= 10.0 and c.low >= 10.0
    c = card(post=200.0)
    c.beside = 6.0
    assert c.z.keep_levels(30.0) == 19 - 5 == (80 - 6 - 30 - 6 - 9) // 2       # beside a pass, too


@pytest.mark.parametrize("known", [False, True], ids=["nothing is known", "a decode has been looked at"])
def test_an_answer_nothing_is_learned_from_leaves_the_users_part_free(card, monkeypatch, known):
    """Another program moved as it began (``blind``). Beside it stays free what is known of a decode, else the plan line -- and the user's part in either case. MUTANT (the plan line alone, as this line came out of a
    merge once): with nothing known five levels stand in the user's part."""
    monkeypatch.setattr(R, "user_reserve_mib", lambda: 9.0)
    c = card()
    if known:
        c.z.beside = {1: [LR.BESIDE_SURE_S, 6.0]}
    c.z.room_free, c.z.room_t, c.z.blind = CARD, c.now, True
    stays = 1.0 + 9.0 + 6.0 if known else 20.0 + 9.0
    assert c.z._beside_a_decode_mib(CARD) == stays
    c.beside = 6.0
    assert 0 < c.run(4.0) <= (CARD - 6 - stays) // 2 and c.z.blind and c.free() >= stays


def test_a_pass_that_takes_more_than_its_booking_is_what_the_next_ones_leave(card, caplog):
    c = card(post=200.0)
    R.note_pass(8192, 1000.0, 990.0)
    R.note_pass(8192, 1000.0, 1002.5)
    assert R.pass_rest_mib() == 4.0 and "FORMHP-VRAM-REST" not in caplog.text       # less than what the starts before have shown
    R.note_pass(16320, 1402.0, 1412.0)
    assert R.pass_over_mib() == 10.0 and R.pass_rest_mib() == 11.0
    assert "a pass of 16320 rows took 1412 MiB, 10 over its booking (the most before it: 3)" in caplog.text
    assert c.z.keep_levels(30.0) == (80 - 30 - 11 - 2) // 2
    R.note_pass(16320, None, 5000.0)                                       # a pass nobody booked (a stage of another form): nothing is learned from it
    assert R.pass_over_mib() == 10.0


def test_the_switch_brings_the_fixed_lines_back_in_the_running_server(card, monkeypatch):
    """Off: a decode leaves the ledger's runtime line and the exchange's staging room free, a pass the plan line."""
    c = card().begins(6.0)
    assert c.run(4.0) == 36
    monkeypatch.setattr(LR, "decode_line_mib", lambda: 9.0)
    monkeypatch.setenv(LR.REST_ENV, "0")
    c.run(0.2)
    assert c.z.lent_levels() == int((80 - 6 - 9 - LR.STAGING_MIB) // 2) and c.free() >= 9 + LR.STAGING_MIB
    c = card(post=200.0)
    assert c.z.keep_levels(30.0) == (80 - 30 - 20) // 2 == 15


def test_the_line_counts_both(card, caplog):
    c = card().begins(6.0)
    with caplog.at_level("INFO", logger=LR.logger.name):
        c.run(4.0)
    assert "REST beside a decode: 1 MiB stay free, 36 levels may stand, 27 by the plan line 20" in caplog.text


def test_the_models_begin_with_what_their_starts_have_shown():
    from flliper.srt import formhp_construct as C
    from flliper.srt import formhp_plan as P

    was = P.model_profile()
    try:
        P.set_model_profile(None)
        assert R.pass_over_mib() == R.PASS_OVER_MIB == 316.0               # the Qwen
        for mib in (C.ML5_PASS_OVER_MIB, C.EXL3_PASS_OVER_MIB):
            P.set_model_profile({"pass_over_mib": mib})
            assert R.pass_over_mib() == mib
    finally:
        P.set_model_profile(was or None)


class _Game:
    """Another program: its memory is gone at once, and it is seen some looks later."""

    def __init__(self, monkeypatch, c, late=0.3):
        self.c, self.late, self.says, self.own = c, late, [(0.0, 0.0)], c.beside
        monkeypatch.setattr(R, "MOVED_MIB", 2.0)
        monkeypatch.setattr(R, "others_held_mib", lambda: next(m for t, m in reversed(self.says) if t <= c.now))

    def holds(self, mib):
        self.c.beside += mib - self.says[-1][1]
        self.says.append((self.c.now + self.late, float(mib)))


@pytest.mark.parametrize("late", [0.0, 0.3, 1.6])
def test_a_program_that_came_and_went_leaves_nothing_behind(card, monkeypatch, late):
    """It took 30 of the card in the middle of an answer. MUTANT (the most ever taken is kept): 15 levels stay unlent until the server's end."""
    c = card().begins(0.0)
    c.run(1.0)
    c.beside = 6.0
    before = c.run(4.0)
    assert before == 36
    game = _Game(monkeypatch, c, late)
    c.run(1.0)
    game.holds(30.0)
    beside = c.run(4.0)
    assert beside <= before - 14 and c.free() >= 1.0, "the rows make room for it"
    game.holds(0.0)
    assert c.run(4.0) == before, "in the same answer"
    c.beside, c.z.room_free, c.low = c.beside - 6.0, None, CARD            # the next answer
    c.run(1.0)
    c.beside += 6.0
    assert c.run(4.0) == before and c.low >= 0.0


@pytest.mark.parametrize("late", [0.3, 1.5])
@pytest.mark.parametrize("comes", [False, True], ids=["it ends", "it begins"])
def test_an_answer_that_begins_while_a_program_is_seen_late(card, monkeypatch, late, comes):
    """The free bytes have its memory already, or have lost it, and it still counts as held, or not yet: the answer begins with a sum that is off by all of it. MUTANT (that beginning is kept): when it is seen to have
    ended, all of its memory looks like what the answer took, and stays the most an answer ever took."""
    c = card()
    c.answers(6.0, 3.0)
    before = c.answers(6.0, 8.0)
    game = _Game(monkeypatch, c, late)
    game.says = [(0.0, 0.0 if comes else 30.0)]
    if not comes:
        c.answers(6.0, 8.0, beside=30.0)
    game.says.append((c.now + late, 30.0 if comes else 0.0))               # it moves, and the next answer begins at once
    c.answers(6.0, 8.0, beside=30.0 if comes else 0.0)
    assert max(m for _s, m in c.z.beside.values()) == pytest.approx(6.0)
    game.says.append((c.now, 0.0))
    c.low = CARD
    assert c.answers(6.0, 6.0) == before and c.low >= 0.0


def test_a_program_that_was_there_before_the_first_answer_is_no_part_of_it(card, monkeypatch):
    """Without a reserve nobody has looked for it yet: it is seen a moment after the answer asked who is there, and that moment lies inside the answer. MUTANT (this answer is learned from all the same): it seems to
    take nothing, and the next one finds its own room lent away -- 56 MiB free instead of 356."""
    seen = [float("inf")]
    monkeypatch.setattr(R, "MOVED_MIB", 2.0)
    c = card()
    monkeypatch.setattr(R, "nudge_others", lambda now=None: seen.__setitem__(0, min(seen[0], c.now + 0.3)))
    monkeypatch.setattr(R, "others_held_mib", lambda: 30.0 if c.now >= seen[0] else 0.0)
    c.answers(6.0, 8.0, beside=30.0)
    assert not any(s >= LR.BESIDE_SURE_S and m < 6.0 for s, m in c.z.beside.values()), "nothing is known, or what is so"
    c.low = CARD
    c.answers(6.0, 8.0, beside=30.0)
    assert c.low >= 0.0 and max(m for _s, m in c.z.beside.values()) == pytest.approx(6.0)
    c.low = CARD
    c.answers(6.0, 4.0, beside=30.0)
    assert 1.0 <= c.low, "it keeps free what an answer takes"


def test_the_next_answer_finds_its_own_room(card, monkeypatch):
    """MUTANT (all of it is forgotten): the rows take what an answer needs, and the next one begins with a full card."""
    c = card().begins(0.0)
    c.run(1.0)
    c.beside = 6.0
    c.run(4.0)
    game = _Game(monkeypatch, c)
    game.holds(30.0)
    c.run(4.0)
    assert max(m for _s, m in c.z.beside.values()) == 6.0


def test_a_run_ends_for_another_program_and_for_nobody_else(card, monkeypatch):
    """A RUN of a few thousand tokens has no round of the scheduler's own, and only that gives rows back. MUTANTS: nobody ends it (the game waits for the answer's end); it ends whenever fewer levels may stand (a
    decode that takes a little more would tear its own RUN)."""
    c, nudged = card().begins(6.0), []
    c.run(4.0)
    monkeypatch.setattr(LR, "_kept_pool_mib", lambda: 0.0)
    monkeypatch.setattr(R, "nudge_others", lambda now=None: nudged.append(c.now))
    held = [0.0]
    monkeypatch.setattr(R, "others_held_mib", lambda: held[0])

    def rounds(n):
        ends = []
        for i in range(n):
            c.now += 0.03
            LR.grow_in_run()
            if LR.rows_must_go():
                ends.append(i)
        return ends

    assert rounds(40) == [] and not nudged
    c.beside += 30.0                                                       # somebody takes 30 of the card
    assert rounds(LR.RUN_LOOK_ROUNDS) == [] and nudged, "whose it is is asked"
    held[0] = 30.0
    assert rounds(1) == [0], "it is known now: the RUN ends at once"
    lent = c.z.lent_levels()
    c.run(0.3)
    assert c.z.lent_levels() <= lent - 14 and rounds(40) == [], "the rows are gone, and the next RUN runs"


def test_without_a_reserve_somebody_is_looked_for_when_more_is_gone_than_a_decode_ever_took(card, monkeypatch):
    asked = []
    monkeypatch.setattr(R, "MOVED_MIB", 2.0)
    monkeypatch.setattr(R, "nudge_others", lambda now=None: asked.append(1))
    c = card().begins(0.0)
    c.run(1.0)
    c.beside = 6.0
    c.run(4.0)
    asked.clear()
    c.run(2.0)
    c.beside += 1.0
    c.run(2.0)
    assert not asked, "a decode like those before it asks nobody"
    c.beside += 10.0
    c.run(0.1)
    assert asked


@pytest.mark.parametrize("reserve", [True, False])
@pytest.mark.parametrize("part", [10.0, 20.0], ids=["a half of it", "all of it at once"])
def test_a_program_that_moves_within_the_users_part_costs_no_level(card, monkeypatch, reserve, part):
    """Its memory is gone from the free bytes at once and off the reserve 0.3 s later. MUTANT (rows go at once): they go and come back at every such move. On the card a program took its whole part: 17 of 85 levels went and
    were back a second later, for only 218 MiB were free then -- as many as the server leaves beside a decode anyway."""
    held, kept = [(0.0, 0.0)], 20.0
    monkeypatch.setattr(LR, "HARD_MIB", 400.0)                             # (all of this small card: it must not be what decides here)
    monkeypatch.setattr(R, "MOVED_MIB", 2.0)
    monkeypatch.setattr(R, "reserve_set_mib", lambda: kept if reserve else 0.0)
    c = card().begins(6.0)
    monkeypatch.setattr(R, "others_held_mib", lambda: next(m for t, m in reversed(held) if t <= c.now))
    monkeypatch.setattr(R, "user_reserve_mib", lambda: max(0.0, kept - R.others_held_mib()) if reserve else 0.0)
    before = c.run(8.0)                                                   # (what a decode takes is known for longer than another program can stay unseen)
    lowest = before
    for mib in (part, 0.0, part):
        c.beside += mib - held[-1][1]
        held.append((c.now + 0.3, mib))
        for _ in range(30):
            lowest = min(lowest, c.run(0.05))
    if reserve:
        assert lowest == before, "nothing changes for the server"
    else:
        assert lowest < before, "(without a reserve nobody has a part: rows go at once)"


def test_what_is_really_missing_is_given_within_a_second(card, monkeypatch):
    held, kept = [(0.0, 0.0)], 20.0
    monkeypatch.setattr(LR, "HARD_MIB", 400.0)
    monkeypatch.setattr(R, "MOVED_MIB", 2.0)
    monkeypatch.setattr(R, "reserve_set_mib", lambda: kept)
    c = card().begins(6.0)
    monkeypatch.setattr(R, "others_held_mib", lambda: next(m for t, m in reversed(held) if t <= c.now))
    monkeypatch.setattr(R, "user_reserve_mib", lambda: max(0.0, kept - R.others_held_mib()))
    before = c.run(8.0)                                                   # (what a decode takes is known for longer than another program can stay unseen)
    c.beside += kept                                                       # it takes all of its part ..
    held.append((c.now + 0.3, kept))
    assert c.run(2.0) == before
    t0 = c.now
    c.beside += 1.5                                                        # .. and then more
    assert c.free() < 1.0
    while c.free() < 1.0 and c.now - t0 < 5.0:
        c.run(0.05)
    assert c.now - t0 < 0.25 and c.z.lent_levels() == before - 1, "beyond its part nobody waits"


def test_the_next_piece_of_a_program_that_is_loading_finds_room(card, monkeypatch):
    """Beyond its part, in pieces of 8 every 0.4 s. MUTANT (nothing is kept ahead of it): 2 MiB are free, and the second piece is refused."""
    held, kept, grew = [(0.0, 0.0)], 20.0, [float("-inf")]
    monkeypatch.setattr(R, "MOVED_MIB", 2.0), monkeypatch.setattr(R, "AHEAD_MIB", 9.0)
    monkeypatch.setattr(R, "reserve_set_mib", lambda: kept)
    c = card().begins(6.0)
    monkeypatch.setattr(R, "others_held_mib", lambda: next(m for t, m in reversed(held) if t <= c.now))
    monkeypatch.setattr(R, "user_reserve_mib", lambda: max(0.0, kept - R.others_held_mib()))
    monkeypatch.setattr(R, "ahead_mib", lambda: R.AHEAD_MIB if R.others_held_mib() > kept and c.now - grew[0] <= 30.0 else 0.0)
    before = c.run(8.0)

    def takes(mib):
        c.beside += mib
        held.append((c.now + 0.3, held[-1][1] + mib))
        grew[0] = c.now + 0.3
        c.run(0.4)

    takes(kept)
    assert c.z.lent_levels() == before, "its part costs nothing"
    takes(1.0)                                                             # (the first piece beyond it has what lies free anyway)
    for _ in range(3):
        assert c.free() >= 8.0
        takes(8.0)
    c.run(31.0)
    assert c.free() < 3.0, "it loads no more: the experts have the room again"

