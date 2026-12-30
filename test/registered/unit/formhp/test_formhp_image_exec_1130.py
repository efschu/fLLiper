# SPDX-License-Identifier: Apache-2.0
"""(383) / (386) formhp-image-exec-1130: the order in which the 5090 is given to the image part and taken back (CPU, no torch).

The card here is a small model with the day's numbers (account of the 5090, Z1E22 29.11.: free 1119 MiB; the room ceiling 12578, the dense
weights of PF2b's stage layers 2600 with a host mirror, the other 28 layers 133 MiB each for the spill file) and the image part's need in the
DRIVER's view (30.11.: 1024x1024 17576 MiB, 2048x2048 19562). Every hand books what it did; the tests read the ORDER
and the card's state. The household of the model lends like the real one: room = need + plan line - free, at most the ceiling."""
from __future__ import annotations

import logging

import pytest

from flliper.srt import formhp_image_exec as IX
from flliper.srt import formhp_image_phase as IP

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=5, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

LAYER = 133.0
CEILING = 12578.0
PLAN_LINE = 1024.0
NEED_1024, NEED_2048 = 17576.0, 19562.0


class Card:
    """The 5090 as the executor's hands see it."""

    def __init__(self, free=1119.0, need=NEED_1024):
        self.free, self.need = float(free), float(need)
        self.room = 0.0
        self.dense_out = 0.0
        self.mirror_out = False
        self.rest_layers_out = 0
        self.booked = 0.0
        self.loaded = False
        self.held = False
        self.idle_after = 0            # exchange_idle answers False this many times first
        self.ev = []
        self.fail = {}                 # hand name -> exception (raised once) or a list of exceptions (one per call)
        self.lose_mib = 0.0            # MiB the dense release gives less than asked (paper against the card)
        self.room_refuses = False      # the arena refuses the lend (nothing lent)
        self.rest_rows = 0.0           # (391) MiB of expert rows above a pass's ceiling (the source 'experts-rest'; 0 = none)

    def _maybe(self, name):
        exc = self.fail.get(name)
        if isinstance(exc, list):
            if exc:
                raise exc.pop(0)
            return
        if exc is not None:
            del self.fail[name]
            raise exc

    def hands(self):
        c = self

        def free_mib():
            return c.free

        def sources():
            return IP.host_sources(lend_cap_mib=max(0.0, CEILING - c.room), dense_mirror_mib=0.0 if c.mirror_out else 2600.0,
                                   dense_rest_mib=(28 - c.rest_layers_out) * LAYER, dense_layer_mib=LAYER,
                                   arena_rest_mib=max(0.0, CEILING + c.rest_rows - max(CEILING, c.room)), arena_rest_built=c.rest_rows > 0.0)

        def exchange_hold(on):
            c.ev.append(("hold", bool(on)))
            c._maybe("exchange_hold")
            c.held = bool(on)

        def exchange_idle():
            if c.idle_after > 0:
                c.idle_after -= 1
                return False
            return True

        def room_ask(need, full_arena=False):
            assert c.held, "rows asked while the exchange was running"
            c._maybe("room_ask")
            if c.room_refuses:
                c.ev.append(("room", 0.0))
                return c.room
            top = CEILING + (c.rest_rows if full_arena else 0.0)
            # the household: the room that is there + what is missing to need above the plan line, <= this ask's ceiling, never a shrink
            target = max(c.room, min(top, c.room + float(need) + PLAN_LINE - c.free))
            c.free += target - c.room
            c.room = target
            c.ev.append(("room", target, "full-arena") if full_arena else ("room", target))
            return c.room

        def room_back():
            c.ev.append(("room_back",))
            c._maybe("room_back")
            assert c.dense_out == 0.0, "the room went back over missing dense weights"
            c.free -= c.room
            c.room = 0.0

        def dense_release(mirrored, rest_mib):
            layers = 0
            if rest_mib > 0.0:
                layers = min(28, int(-(-float(rest_mib) // LAYER)))           # whole layers
            c.ev.append(("dense_out", bool(mirrored), layers))
            c._maybe("dense_release")
            got = (2600.0 if mirrored else 0.0) + layers * LAYER - c.lose_mib
            c.mirror_out, c.rest_layers_out = bool(mirrored), layers
            c.dense_out += got
            c.free += got
            return got

        def dense_reload():
            c.ev.append(("dense_back",))
            c._maybe("dense_reload")
            assert not c.loaded, "the dense weights came back while the image model still lay on the card"
            c.free -= c.dense_out
            c.dense_out, c.mirror_out, c.rest_layers_out = 0.0, False, 0

        def book(mib):
            c.ev.append(("book", float(mib)))
            c._maybe("book")
            c.booked = float(mib)

        def need_mib(w, h):
            c._maybe("model_need_mib")
            return NEED_2048 if int(w) * int(h) > 1024 * 1024 else c.need

        def load():
            c.ev.append(("load",))
            assert c.free >= c.need + 400.0, "the image model was loaded into a card that is short"
            assert c.booked == c.need, "loaded without a booking"
            c._maybe("model_load")
            c.loaded = True
            c.free -= c.need

        def generate(prompt, width, height, **kw):
            c.ev.append(("image", prompt, width, height))
            c._maybe("model_generate")
            assert c.loaded
            return b"PNG:" + prompt.encode()

        def unload():
            c.ev.append(("unload",))
            c._maybe("model_unload")
            if c.loaded:
                c.loaded = False
                c.free += c.need

        return IX.Hands(free_mib, sources, exchange_hold, exchange_idle, room_ask, room_back, dense_release, dense_reload, book, need_mib, load,
                        generate, unload)

    def home(self):
        return (self.room, self.dense_out, self.booked, self.loaded, self.held, self.free)


HOME = (0.0, 0.0, 0.0, False, False, 1119.0)


def _exec(card):
    t = [0.0]

    def clock():
        t[0] += 0.001
        return t[0]

    return IX.ImagePhaseExec(card.hands(), clock=clock)


def test_the_order_of_a_whole_phase(caplog):
    """1024 x 1024: the household lends the room to its ceiling, the mirrored block and 13 layers of the rest cover what is still missing."""
    c = Card()
    ex = _exec(c)
    with caplog.at_level(logging.INFO):
        assert ex.begin(1024, 1024) is True
    # after the room: free 1119 + 12578 = 13697; missing to 17576 + 400: 4279 -> the block 2600 + 1679 = 13 layers of 133
    assert c.ev == [("hold", True), ("room", CEILING), ("dense_out", True, 13), ("book", NEED_1024), ("load",)]
    assert ex.state == ex.OPEN and c.loaded and c.booked == NEED_1024
    assert c.free == pytest.approx(1119.0 + CEILING + 2600.0 + 13 * LAYER - NEED_1024) and c.free >= 400.0
    assert "BEGIN for 1024x1024" in caplog.text and "room 12578 MiB, dense 4329 MiB given" in caplog.text and "-> fits" in caplog.text
    assert ex.generate("a cat", 1024, 1024, seed=1) == b"PNG:a cat"
    assert ex.begin(1024, 1024) is True and c.ev.count(("load",)) == 1, "a second request joins the open phase: nothing is released or loaded again"
    del c.ev[:]
    with caplog.at_level(logging.INFO):
        assert ex.end() is True
    assert c.ev == [("unload",), ("book", 0.0), ("dense_back",), ("room_back",), ("hold", False)], \
        "the way back in the order PF2b's episode end has proven: the dense weights are home before the room's rows return"
    assert c.home() == HOME and ex.state == ex.IDLE
    assert "END: the card is the text server's again" in caplog.text
    assert ex.counters["begun"] == 1 and ex.counters["images"] == 1 and ex.counters["ended"] == 1
    assert ex.end() is True, "idempotent"


def test_2048_takes_every_layer_and_keeps_the_hard_line():
    """The larger image's need (19562 MiB in the driver's view): every source goes, 59 MiB stay over the hard line."""
    c = Card(need=NEED_2048)
    ex = _exec(c)
    assert ex.begin(1024, 1024) is True
    assert ("dense_out", True, 28) in c.ev and ("book", NEED_2048) in c.ev
    assert c.free == pytest.approx(1119.0 + CEILING + 2600.0 + 28 * LAYER - NEED_2048) and c.free == pytest.approx(459.0) and c.free >= 400.0
    assert ex.end() is True and c.home() == HOME


def test_391_the_rows_kept_for_the_decoding_seats_leave_last_and_only_when_needed():
    """Device Z1E27 30.11., 2048 x 2048: "gives dense-mirrored 2482 + experts-room 11650 + dense-rest 3561 = 17693 MiB ... SHORT by
    1772 MiB" while 2.6 GiB of expert rows stood above a pass's ceiling. They are a source now -- the LAST one: the room to a pass's ceiling
    and every dense weight go first, and an ordinary 1024 phase does not touch them."""
    c = Card(free=497.0, need=NEED_2048)
    c.rest_rows = 2611.0
    ex = _exec(c)
    plan = IP.plan_release(NEED_2048, 497.0, c.hands().sources())
    assert [s.name for s in plan.steps] == ["dense-mirrored", "experts-room", "dense-rest", "experts-rest"] and plan.ok
    assert ex.begin(2048, 2048) is True
    # room to the pass ceiling: 497 + 12578 = 13075; every dense weight: + 2600 + 28 x 133 = 19399; missing to 19562 + 400: 563 MiB of the rows
    assert c.ev[:3] == [("hold", True), ("room", CEILING), ("dense_out", True, 28)]
    assert c.ev[3][0] == "room" and c.ev[3][2] == "full-arena" and CEILING + 563.0 <= c.ev[3][1] <= CEILING + 2611.0
    assert c.ev[4:] == [("book", NEED_2048), ("load",)] and c.free >= 400.0
    assert [n for n, _ms in ex.last["steps"]].count("rest out") == 1
    assert ex.end() is True and c.room == 0.0 and c.dense_out == 0.0 and c.free == pytest.approx(497.0)
    # 1024 x 1024 on the same card: the rows above the pass ceiling stay where they are
    c2 = Card(free=497.0)
    c2.rest_rows = 2611.0
    ex2 = _exec(c2)
    assert ex2.begin(1024, 1024) is True
    assert all(not (e[0] == "room" and len(e) == 3) for e in c2.ev) and c2.room == CEILING
    # without the source (an arena that has nothing above the pass ceiling) the larger need is refused on paper, as before
    c3 = Card(free=497.0, need=NEED_2048)
    with pytest.raises(IX.PhaseRefused, match="SHORT by"):
        _exec(c3).begin(2048, 2048)
    assert c3.ev == []


def test_a_plan_that_is_short_changes_nothing():
    c = Card(need=40000.0)
    ex = _exec(c)
    with pytest.raises(IX.PhaseRefused, match="SHORT by"):
        ex.begin(1024, 1024)
    assert c.ev == [] and c.home() == HOME and ex.state == ex.IDLE and ex.counters["refused"] == 1


def test_a_need_that_cannot_be_read_refuses_and_changes_nothing():
    """The image part's packages are missing in this server image: ``need_mib`` raises -- named, nothing touched (never the loop's end)."""
    c = Card()
    c.fail["model_need_mib"] = ModuleNotFoundError("No module named 'diffusers'")
    ex = _exec(c)
    with pytest.raises(IX.PhaseRefused, match="cannot be planned.*ModuleNotFoundError.*diffusers"):
        ex.begin(1024, 1024)
    assert c.ev == [] and c.home() == HOME and ex.state == ex.IDLE


def test_the_rows_wait_until_the_exchange_has_no_load_in_flight():
    c = Card()
    c.idle_after = 2
    ex = _exec(c)
    assert ex.begin(1024, 1024) is False and ex.begin(1024, 1024) is False
    assert c.ev == [("hold", True)] and ex.state == ex.HOLDING, "nothing leaves the card while a load of the exchange is in flight"
    assert ex.begin(1024, 1024) is True and c.loaded
    assert c.ev.count(("hold", True)) == 1, "the hold is asked once"


def test_an_exchange_that_does_not_end_is_waited_for_so_long_and_no_longer():
    c, t, why = Card(), [0.0], None
    c.idle_after = 10 ** 9                                                      # a card that never answers its copy
    ex = IX.ImagePhaseExec(c.hands(), clock=lambda: t[0])
    assert ex.begin(1024, 1024) is False
    t[0] += 600.0                                                               # text came in between and was computed: no time the exchange was given
    begun = t[0]
    while why is None and t[0] - begun < 100:
        t[0] += 0.05                                                            # an idle server looks some twenty times a second
        try:
            assert ex.begin(1024, 1024) is False
        except IX.PhaseRefused as exc:
            why = str(exc)
    assert why is not None and "the exchange of experts between the cards has not come to its end within 30 s" in why
    assert 28.9 < t[0] - begun < 30.1
    assert c.ev == [("hold", True), ("hold", False)] and ex.state == ex.IDLE and ex.counters["refused"] == 1, "nothing left the card, the exchange goes on"
    c.idle_after = 1                                                            # the next image has a wait of its own
    assert ex.begin(1024, 1024) is False
    t[0] += 0.05
    assert ex.begin(1024, 1024) is True and c.loaded


def test_what_fits_behind_the_free_bytes_releases_nothing_but_still_books():
    c = Card(free=20000.0)
    ex = _exec(c)
    assert ex.begin(1024, 1024) is True
    assert c.ev == [("hold", True), ("book", NEED_1024), ("load",)]
    del c.ev[:]
    assert ex.end() is True and c.ev == [("unload",), ("book", 0.0), ("hold", False)]


def test_a_small_need_takes_room_only_and_no_dense_weight():
    """The household lends what the need lacks; the card then has the need + its plan line free -- no dense weight leaves."""
    c = Card()
    ex = _exec(c)
    assert ex.begin(0, 0, need_mib=6000.0, load=False) is True
    assert c.ev == [("hold", True), ("room", 6000.0 + PLAN_LINE - 1119.0), ("book", 6000.0)], "a dry phase: no model is asked, none is loaded"
    assert c.free == pytest.approx(6000.0 + PLAN_LINE) and not c.loaded
    with pytest.raises(IX.PhaseRefused, match="a dry one"):
        ex.generate("x", 1024, 1024)
    del c.ev[:]
    assert ex.end() is True and c.ev == [("book", 0.0), ("room_back",), ("hold", False)] and c.home() == HOME


def test_metal_paper_is_not_the_card_a_release_that_gives_less_is_taken_back():
    """DANGER DIRECTION (and the OOM of Z1E21): the dense release gives 300 MiB
    less than asked -- the card is read again before the load, the phase is taken back, the request is refused with the numbers."""
    c = Card()
    c.lose_mib = 300.0
    ex = _exec(c)
    with pytest.raises(IX.PhaseRefused, match=r"after the release the card has 17726 MiB free, the image part needs 17576 \+ the line 400"):
        ex.begin(1024, 1024)
    assert ("load",) not in c.ev and ("book", NEED_1024) not in c.ev
    assert c.ev[-3:] == [("dense_back",), ("room_back",), ("hold", False)]
    assert c.home() == HOME and ex.state == ex.IDLE and ex.counters["taken_back"] == 1


def test_an_arena_that_refuses_the_lend_ends_in_a_named_refusal():
    c = Card()
    c.room_refuses = True
    ex = _exec(c)
    with pytest.raises(IX.PhaseRefused, match=r"after the release the card has \d+ MiB free.*room 0 MiB"):
        ex.begin(1024, 1024)
    assert ("load",) not in c.ev and c.home() == HOME, "everything that was given is back"


@pytest.mark.parametrize("hand,undone", [
    ("room_ask", [("room_back",), ("hold", False)]),
    ("dense_release", [("dense_back",), ("room_back",), ("hold", False)]),
    ("book", [("book", 0.0), ("dense_back",), ("room_back",), ("hold", False)]),
    ("model_load", [("unload",), ("book", 0.0), ("dense_back",), ("room_back",), ("hold", False)]),
])
def test_a_step_that_fails_takes_back_every_step_taken_in_the_one_order(hand, undone):
    c = Card()
    c.fail[hand] = RuntimeError("boom")
    ex = _exec(c)
    with pytest.raises(IX.PhaseRefused, match="RuntimeError: boom"):
        ex.begin(1024, 1024)
    assert c.ev[-len(undone):] == undone, c.ev
    assert c.home() == HOME and ex.state == ex.IDLE
    assert ex.begin(1024, 1024) is True, "the next request can have its phase"


def test_a_failed_image_answers_its_request_and_the_phase_stands():
    c = Card()
    ex = _exec(c)
    ex.begin(1024, 1024)
    c.fail["model_generate"] = ValueError("bad prompt")
    with pytest.raises(ValueError):
        ex.generate("x", 1024, 1024)
    assert ex.state == ex.OPEN and c.loaded and ex.counters["image_errors"] == 1
    assert ex.generate("y", 1024, 1024) == b"PNG:y"


def test_a_reload_that_fails_stops_the_way_back_there_and_is_tried_again(caplog):
    """No rows and no exchange over missing dense weights: the way back stops AT the reload; the phase is ``restoring`` (a new phase is refused),
    the next tick tries the reload again and finishes."""
    c = Card()
    ex = _exec(c)
    ex.begin(1024, 1024)
    c.fail["dense_reload"] = [RuntimeError("set_spans rc=2"), RuntimeError("set_spans rc=2")]
    del c.ev[:]
    with caplog.at_level(logging.ERROR):
        assert ex.end() is False
    assert c.ev == [("unload",), ("book", 0.0), ("dense_back",)] and ex.state == ex.RESTORING
    assert c.room == CEILING and c.held is True, "rows / the exchange were given back over missing dense weights"
    assert "the way back stopped at 'dense'" in caplog.text
    with pytest.raises(IX.PhaseRefused, match="still being taken back"):
        ex.begin(1024, 1024)
    assert ex.end() is False and ex.counters["reload_retries"] == 1
    assert ex.end() is True and c.home() == HOME and ex.state == ex.IDLE
    assert c.ev[-3:] == [("dense_back",), ("room_back",), ("hold", False)]


def test_generate_without_a_phase_and_the_switch(monkeypatch):
    ex = _exec(Card())
    with pytest.raises(IX.PhaseRefused, match="no phase is open"):
        ex.generate("x", 1024, 1024)
    monkeypatch.setenv(IP.ENV, "0")
    with pytest.raises(IX.PhaseRefused, match="switched off"):
        ex.begin(1024, 1024)
    assert ex.status()["state"] == "idle" and ex.status()["undo"] == []


def test_the_status_names_the_back_steps_in_their_order():
    c = Card()
    ex = _exec(c)
    assert ex.begin(1024, 1024) is True
    assert ex.status()["undo"] == ["model", "book", "dense", "room", "exchange"] == list(IX.BACK_ORDER)[:5]
    assert IX.BACK_ORDER[-1] == "experts"      # (399) the settle step stands LAST; hands without it (this double) register none


def _with_settle(c, fail=None):
    """(399) the double's hands plus a settle step that records itself."""
    import dataclasses as _dc

    def settle():
        c.ev.append(("settle",))
        if fail is not None:
            raise fail
        return {"closed": True}

    return _dc.replace(c.hands(), room_settle=settle)


def test_399_the_experts_come_back_as_the_last_step_behind_the_exchange():
    c = Card()
    ex = IX.ImagePhaseExec(_with_settle(c))
    assert ex.begin(1024, 1024) is True
    assert ex.status()["undo"] == list(IX.BACK_ORDER)
    c.ev.clear()
    assert ex.end() is True
    assert c.ev[-3:] == [("room_back",), ("hold", False), ("settle",)], c.ev      # the room starts back, the exchange goes on, THEN the wait
    assert [n for n, _ms in ex.last["steps"] if n.startswith("back:")][-1] == "back:experts"
    assert ex.status()["undo"] == [] and ex.state == ex.IDLE


def test_399_no_room_asked_no_settle_step():
    c = Card()
    c.free = 1.0e6                                  # the card has the need free already: nothing is lent, nothing to wait for
    ex = IX.ImagePhaseExec(_with_settle(c))
    assert ex.begin(1024, 1024) is True
    assert "experts" not in ex.status()["undo"] and "room" not in ex.status()["undo"]
    c.ev.clear()
    assert ex.end() is True and ("settle",) not in c.ev


def test_399_a_settle_step_that_raises_leaves_the_phase_restoring_and_is_tried_again():
    c = Card()
    boom = RuntimeError("the gate broke")
    h = _with_settle(c, fail=boom)
    ex = IX.ImagePhaseExec(h)
    assert ex.begin(1024, 1024) is True
    c.ev.clear()
    assert ex.end() is False and ex.state == ex.RESTORING and ex.status()["undo"] == ["experts"]     # everything under it is back already
    h2 = _with_settle(c)
    ex.h = h2
    ex._undo["experts"] = h2.room_settle
    assert ex.end() is True and ex.state == ex.IDLE


def test_391_a_caught_failure_names_where_it_happened():
    """Device Z1E27: the load's ValueError was answered and named, but the log of that boot did not say where it was raised."""
    def inner():
        return int("GPU-3a000004")

    def outer():
        return inner()

    try:
        outer()
    except ValueError as exc:
        line = IX.where(exc)
    assert line.split(" <- ")[0].endswith(" inner") and " outer" in line and "test_formhp_image_exec_1130.py:" in line
    assert IX.where(ValueError("never raised")) == "no frames"
