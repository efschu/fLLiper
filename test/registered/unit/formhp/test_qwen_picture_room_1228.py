# SPDX-License-Identifier: Apache-2.0
"""The encode of a picture beside experts that fill the card (pdflip.vision_rank_runner._weights_lease, formhp_scheduler_hooks.room_for_a_picture). CPU only.

The place of the next seat, 702 MiB, stood free until somebody came for it, and the encode of a large picture worked in it unasked. The experts have it now: a picture that needs more than is free asks for its room instead of being
refused, and one that has enough asks nobody."""
from __future__ import annotations

import itertools
import os
import sys
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import formhp_scheduler_hooks as SH
from flliper.srt import formhp_vram_rest as REST
from flliper.srt.pdflip import vision_rank_runner as VR
from flliper.srt.pdflip import vision_victim as VV
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
MIB = 1 << 20


class Card:
    """``free`` MiB, and a household that gives up to ``rows`` MiB of its experts' rows."""

    def __init__(self, monkeypatch, free, rows, work):
        self.free, self.rows, self.asked, self.opened = free, rows, [], []
        monkeypatch.setitem(__import__("sys").modules, "flliper.srt.formhp_kv_elastic", types.SimpleNamespace(installed=lambda: types.SimpleNamespace(transient=0)))
        monkeypatch.setattr(VR, "tower_family", lambda cfg: types.SimpleNamespace(work=lambda vc, items, backend: work * MIB))
        monkeypatch.setattr(VR, "wait_pp0_forward", lambda sched, clock: 0.0)
        monkeypatch.setattr(VV.VictimLease, "open", classmethod(lambda cls, victims, module, clock=None: self.opened.append(self.free) or "lease"))
        self.sched = types.SimpleNamespace(_formhp_chunk_fit=types.SimpleNamespace(lend_extern=self.lend))
        self.out = types.SimpleNamespace(planned_work_bytes=0, sync_ms=0.0)

    def lend(self, consumer, need_bytes, full_arena=False):
        self.asked.append((consumer, need_bytes // MIB))
        got = min(self.rows, max(0, need_bytes // MIB + 1104 - self.free))               # (need - free above the plan line)
        self.free += got
        return got * MIB, "test"

    def encode(self, items=None):
        items = items or [types.SimpleNamespace(image_grid_thw=torch.tensor([[1, 256, 256]]))]
        return VR._weights_lease(self.sched, None, items, None, types.SimpleNamespace(vision_config=object()), torch.device("cpu"), object(), lambda dev: (self.free * MIB, 300 * MIB), __import__("time").perf_counter, self.out)


def test_the_largest_picture_gets_its_room_from_the_experts(monkeypatch):
    c = Card(monkeypatch, free=1300, rows=4000, work=1573)
    assert c.encode() == "lease" and c.asked == [("a picture's encode", 1573)]
    assert c.opened == [1573 + 1104], "the room stands before a row of the tower's is borrowed, and the line stays free beside it"


def test_a_picture_that_fits_but_would_leave_the_card_full_asks_too(monkeypatch):
    c = Card(monkeypatch, free=1300, rows=4000, work=1000)
    assert c.encode() == "lease" and len(c.asked) == 1 and c.free - 1000 >= 400


@pytest.mark.parametrize("kept,coming", [(700, 0), (0, 378), (700, 378)], ids=["the user's reserve", "a seat's pages on their way", "both"])
def test_what_is_free_and_not_the_pictures_is_not_worked_in(monkeypatch, kept, coming):
    """Beside them the picture leaves the 400 MiB as well: it asks where it had not asked, and gets the room beside them."""
    monkeypatch.setattr(REST, "user_reserve_mib", lambda: float(kept))
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_seats", types.SimpleNamespace(map_pending_mib=lambda: float(coming)))
    c = Card(monkeypatch, free=1300, rows=4000, work=850)
    assert c.encode() == "lease" and c.asked == [("a picture's encode", 850 + kept + coming)]
    assert c.free - 850 - kept - coming >= 400
    c = Card(monkeypatch, free=850 + 400 + kept + coming, rows=4000, work=850)
    assert c.encode() == "lease" and c.asked == []
    c = Card(monkeypatch, free=850 + kept + coming - 1, rows=0, work=850)
    with pytest.raises(VV.VisionVictimShort, match=f"needs 850 MiB of work memory, the card's air is {849 + kept + coming} MiB, {kept + coming} MiB of it are the user's reserve"):
        c.encode()                                                                         # nobody has rows to give: neither is touched
    assert c.opened == []


def test_the_pages_that_land_while_the_experts_give_rows_up_are_not_counted_twice(monkeypatch):
    way = [378.0]
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_seats", types.SimpleNamespace(map_pending_mib=lambda: way[0]))
    c = Card(monkeypatch, free=1300, rows=700, work=1573)
    give = c.lend

    def lend(consumer, need_bytes, full_arena=False):
        got = give(consumer, need_bytes)
        c.free, way[0] = c.free - 378, 0.0                                                 # the map job is through
        return got

    c.sched._formhp_chunk_fit.lend_extern = lend
    assert c.encode() == "lease" and c.opened == [1300 + 700 - 378]                        # (1 622: with the pages taken off once more it had been refused)


@pytest.mark.parametrize("asks", [False, True], ids=["at the first look", "behind the experts"])
def test_nor_those_that_land_while_the_card_is_read(monkeypatch, asks):
    """The page thread works beside the scheduler's: its 378 MiB are gone at the driver and stood a moment ago in the figure of what is on its way."""
    way = [378.0]
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_seats", types.SimpleNamespace(map_pending_mib=lambda: way[0]))
    c = Card(monkeypatch, free=1300 if asks else 1700, rows=700, work=1573 if asks else 900)
    read, k = VR.settle_encode_air, []

    def looks(*a, **kw):
        k.append(1)
        if len(k) == (2 if asks else 1):
            c.free, way[0] = c.free - 378, 0.0
        return read(*a, **kw)

    monkeypatch.setattr(VR, "settle_encode_air", looks)
    assert c.encode() == "lease" and len(c.asked) == int(asks) and c.opened == [2000 - 378 if asks else 1700 - 378]


@pytest.mark.parametrize("kept,coming,want", [(0, 0, True), (1, 0, False), (0, 1, False)])
def test_nor_does_a_tower_stand_in_them(monkeypatch, kept, coming, want):
    monkeypatch.setattr(REST, "user_reserve_mib", lambda: float(kept))
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_seats", types.SimpleNamespace(map_pending_mib=lambda: float(coming)))
    assert VR.in_free_room(4123.0, 3237.0, 486.0) is want


@pytest.mark.parametrize("kept,coming", [(0, 0), (700, 0), (700, 378)], ids=["nothing", "a reserve", "a reserve and a seat"])
def test_where_experts_lie_in_lent_rows_they_are_asked_for_what_is_kept_as_well(monkeypatch, kept, coming):
    """The other models of Form B: the lend gives rows back until the driver has as much free as it was asked for. Asked for tower and encode alone it stopped too early, and the picture was refused while experts lay there."""
    monkeypatch.setattr(REST, "user_reserve_mib", lambda: float(kept))
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_seats", types.SimpleNamespace(map_pending_mib=lambda: float(coming)))
    asked = []
    monkeypatch.setattr(SH, "lend_give_room", lambda mib, why: asked.append(mib) or max(500.0, mib + 1024))
    monkeypatch.setattr(VR, "tower_file_mib", lambda: 3237.0)
    monkeypatch.setattr(VR, "unstaged_items", lambda r: [1])
    monkeypatch.setattr(VR, "lease_book_room", lambda m: None)
    sched = types.SimpleNamespace(_formhp_vision_family=types.SimpleNamespace(book_work=True, work=lambda vc, items, b: 486 << 20),
                                  model_config=types.SimpleNamespace(hf_config=types.SimpleNamespace(vision_config=None)))
    assert VR.lease_waits_for_room(sched, [types.SimpleNamespace(rid="r")]) is False
    assert asked == [486.0 + 3237.0 + kept + coming] and sched._formhp_vision_in_free is True


def test_a_picture_with_room_enough_asks_nobody(monkeypatch):
    c = Card(monkeypatch, free=1300, rows=4000, work=212)
    assert c.encode() == "lease" and c.asked == [] and c.free == 1300


@pytest.mark.parametrize("who", ["no_household", "a_household_without_rows"])
def test_without_anybody_to_give_it_is_refused_by_name_as_before(monkeypatch, who):
    c = Card(monkeypatch, free=1300, rows=0, work=1573)
    if who == "no_household":
        c.sched._formhp_chunk_fit = None
    with pytest.raises(VV.VisionVictimShort, match="needs 1573 MiB of work memory, the card's air is 1300 MiB"):
        c.encode()
    short = c.out.air_short
    assert c.opened == [] and (short.work, short.kept, short.coming, short.air.free_after, short.patches * short.patch ** 2) == (1573 * MIB, 0, 0, 1300 * MIB, 4096 * 4096)
    assert SH.room_for_a_picture(c.sched, 5 * MIB) is False


# ------------------------------------------------------------------------------------------------------------------------------------------- it waits, or it is refused
class Asked:
    """Somebody's request, in the order in which they come; with a picture whose encode works in ``work`` MiB, or without."""

    def __init__(self, rid, work=0):
        self.rid, self.work, self.over, self.kv_arrival_seq = rid, work, False, next(NTH)

    def finished(self):
        return self.over


NTH = itertools.count()


class Server(Card):
    """The scheduler's pass over pictures (``vision_rank_pass``) in front of that card. An answer that runs holds ``beside`` MiB until it ends. ``give``: what the experts could give up at the most, as it is reckoned (they do give
    ``rows``); ``most``: what would be free with nobody else there."""

    def __init__(self, monkeypatch, free, beside=0, rows=0, give=0, most=None):
        super().__init__(monkeypatch, free=free, rows=rows, work=0)
        self.now, self.tries, self.said, self.done, self.give, self.most, self.beside, self.other = 100.0, [], [], [], give, most, beside, Asked("other")
        picture = lambda r: [types.SimpleNamespace(mib=r.work, image_grid_thw=torch.tensor([[1, 256, 256]]))] if r.work and r.rid not in self.done else []
        monkeypatch.setattr(VR, "tower_family", lambda cfg: types.SimpleNamespace(work=lambda vc, items, backend: max(it.mib for it in items) * MIB))
        monkeypatch.setattr(VR, "pending_items", picture)
        monkeypatch.setattr(VR, "unstaged_items", picture)
        monkeypatch.setattr(VR, "skip_cached", lambda sched, pending: (list(pending), []))
        monkeypatch.setattr(VR, "_rank_device", lambda: torch.device("cpu"))
        monkeypatch.setattr(VR, "card_air", lambda dev: (self.free * MIB, 0))
        monkeypatch.setattr(VR, "tower_dir", lambda args: "")
        monkeypatch.setattr(VR, "run_rank_stage", self._stage)
        monkeypatch.setattr(VR, "log_outcome", lambda out, rids, run: self.said.append((out.ok, tuple(rids))))
        monkeypatch.setattr(VR, "_log_lease", lambda *a: None)
        monkeypatch.setattr(SH, "experts_give_mib", lambda sched: float(self.give))
        monkeypatch.setattr(SH, "most_free_mib", lambda sched, free: self.most)
        for name in ("pictures_due", "air_again", "behind_the_turn"):
            real = getattr(VR, name)
            monkeypatch.setattr(VR, name, lambda *a, _real=real: _real(*a, clock=lambda: self.now))
        vars(self.sched).update(waiting_queue=[], running_batch=types.SimpleNamespace(reqs=[self.other] if beside else []), _pdflip_vision_refused=set(), _pdflip_vision_origin_aborts=[], _pdflip_vision_arm_refusal=None,
                                _formhp_vision_lease=True, _pdflip_vision_runs=0, _pdflip_vision_place=VR.vrs.PLACE_WEIGHTS, server_args=None, model_config=types.SimpleNamespace(hf_config=None))

    def _stage(self, sched, pending, outcome=None, **_k):
        self.tries.append(tuple(r.rid for r in pending))
        self.out = outcome
        try:
            self.encode([it for r in pending for it in VR.unstaged_items(r)])
        except VV.VisionVictimShort as exc:
            outcome.ok, outcome.code, outcome.detail = False, VV.W_VICTIM_SHORT, f"reserve: {exc}"
        else:
            outcome.ok = True
            self.done += [r.rid for r in pending]
        return outcome

    def asks(self, *reqs):
        self.sched.waiting_queue.extend(reqs)

    def passes(self, seconds, every=0.02):
        """The rounds of so many seconds. -> the rids that were held out of the last one"""
        for _ in range(round(seconds / every)):
            held = VR.vision_rank_pass(self.sched)
            VR.vision_unpark(self.sched, held)
            self.now += every
        return [r.rid for _i, r in held]

    def refused(self):
        return [rid for rid, _why in self.sched._pdflip_vision_origin_aborts]

    def ends(self):
        self.other.over, self.sched.running_batch.reqs = True, []
        self.free += self.beside


@pytest.mark.parametrize("give,tries", [(0, 1), (249, 1), (250, 3)], ids=["the experts have nothing", "too little", "enough, as it is reckoned"])
def test_beside_an_answer_that_is_being_written_the_picture_waits_until_that_one_is_through(monkeypatch, give, tries):
    """A try takes rows off the experts. Where they cannot give what is missing, whoever is served does not lose them every five seconds for nothing."""
    s = Server(monkeypatch, free=600, beside=700, give=give)
    s.asks(Asked("picture", 850), Asked("text"))
    assert s.passes(12.0) == ["picture"], "the question without a picture is not held up"
    assert not s.refused() and s.said == [] and len(s.tries) == tries and len(s.asked) == tries, "at once, and every five seconds at the most; not in every round"
    s.ends()
    assert s.passes(0.1) == [] and s.done == ["picture"] and s.said == [(True, ("picture",))] and not s.sched._formhp_vision_air_wait


def test_room_that_comes_free_is_taken_at_once(monkeypatch):
    s = Server(monkeypatch, free=600, beside=700)
    s.asks(Asked("picture", 850))
    s.passes(1.0)
    s.free = 1300                                                                          # (experts moved, the other one writes on)
    s.passes(0.2)
    assert len(s.tries) == 2 and s.done == ["picture"]


@pytest.mark.parametrize("ends", [True, False])
def test_when_one_of_several_has_ended_it_is_tried_at_once(monkeypatch, ends):
    """The driver shows nothing of it: the experts had his place in the same moment, and give it up again. Whoever begins to run changes nothing for the picture."""
    s = Server(monkeypatch, free=600, beside=700)
    third = Asked("third")
    s.sched.running_batch.reqs = [s.other, third] if ends else [s.other]
    s.asks(Asked("picture", 850))
    s.passes(1.0)
    s.sched.running_batch.reqs = [s.other] if ends else [s.other, third]
    s.give = s.rows = 700
    s.passes(0.2)
    assert s.done == (["picture"] if ends else []) and len(s.tries) == (2 if ends else 1)


def test_the_pages_of_a_seat_that_have_landed_are_not_waited_for(monkeypatch):
    """The first try saw 378 MiB on their way beside the 850 it works in. They are mapped now, and the card has 850 free."""
    way = [378.0]
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_seats", types.SimpleNamespace(map_pending_mib=lambda: way[0]))
    s = Server(monkeypatch, free=1000, beside=700)
    s.asks(Asked("picture", 850))
    s.passes(0.5)
    assert not s.done
    s.free, way[0] = 850, 0.0
    s.passes(0.2)
    assert s.done == ["picture"]


HELP = {600: "RESERVE_MIB=350 instead of 600 (--rank-user-reserve-mib) or MAX_PIXELS=", 0: "MAX_PIXELS="}


@pytest.mark.parametrize("kept", [600, 0], ids=["with a reserve", "without"])
def test_alone_on_the_server_it_is_refused_and_told_what_is_missing_and_what_helps(monkeypatch, kept):
    monkeypatch.setattr(REST, "user_reserve_mib", lambda: float(kept))
    s = Server(monkeypatch, free=600 + kept)
    s.asks(Asked("picture", 850))
    s.passes(1.9)
    assert not s.refused() and len(s.tries) == 2, "what has to move may be on its way"
    s.passes(0.5)
    (rid, why), = s.sched._pdflip_vision_origin_aborts
    assert len(s.tries) == 3 and rid == "picture" and why.startswith(VV.W_VICTIM_SHORT) and f"; 250 MiB are missing; what helps at the start: {HELP[kept]}" in why, why
    s.passes(10.0)
    assert len(s.tries) == 3 and s.said == [(False, ("picture",))]


@pytest.mark.parametrize("most,at_once", [(1449, True), (1450, False)])
def test_what_would_not_fit_with_everything_gone_does_not_wait_for_anybody(monkeypatch, most, at_once):
    """850 MiB of work and 600 that the user keeps: 1 450 have to be free on an empty server with every expert gone."""
    monkeypatch.setattr(REST, "user_reserve_mib", lambda: 600.0)
    s = Server(monkeypatch, free=1200, beside=100, most=most)
    s.asks(Asked("picture", 850))
    s.passes(4.0)
    assert s.refused() == (["picture"] if at_once else []) and len(s.tries) == 1
    if at_once:
        (_rid, why), = s.sched._pdflip_vision_origin_aborts
        assert "; with nobody else on the server and every expert gone that can go at least 1 MiB are missing; what helps at the start: RESERVE_MIB=599 instead of 600" in why, why


@pytest.mark.parametrize("most,refused", [(849, ["picture"]), (850, [])])
def test_that_it_will_never_fit_may_be_clear_only_later(monkeypatch, most, refused):
    """At its first try somebody's prompt was half read, and nobody could say what would be free. He writes his answer now."""
    s = Server(monkeypatch, free=600, beside=700, most=None)
    s.asks(Asked("picture", 850))
    s.passes(1.0)
    assert not s.refused()
    s.most = most
    s.passes(5.0)
    assert s.refused() == refused and len(s.tries) == 1 + len(refused)


def _another_goes_on(s):
    """The answer that ran has ended, and one that came in meanwhile has what it gave back. -> that one"""
    late = Asked("late")
    s.other.over, s.sched.running_batch.reqs = True, [late]
    return late


def test_under_a_load_that_never_ends_it_has_its_turn(monkeypatch):
    """A long answer holds it up: it helps nobody that the others wait as well, and they go on past it for as long as that one is written. Then nobody is let in any more who asked behind the picture; it waits for the one who came in
    meanwhile, and is next. Whoever asked before it goes in as ever."""
    s = Server(monkeypatch, free=600, beside=700)
    before = Asked("before")
    s.asks(Asked("picture", 850), before)
    before.kv_arrival_seq = -1
    assert s.passes(59.0) == ["picture"]
    s.asks(Asked("text"), Asked("small", 100))
    assert s.passes(600.0, every=0.1) == ["picture"] and s.done == ["small"], "everybody else goes in, a small picture as well"
    late = _another_goes_on(s)
    s.asks(Asked("small too", 100))
    assert s.passes(30.0) == ["picture", "text", "small", "small too"] and s.done == ["small"], "(who was let in is in the queue here still)"
    late.over, s.sched.running_batch.reqs = True, []
    s.free += s.beside
    s.passes(0.02)
    assert s.done == ["small", "picture"], "alone, and before those who asked behind it"
    assert s.passes(0.1) == [] and s.done == ["small", "picture", "small too"] and not s.refused()


def test_whoever_ends_within_its_first_minute_does_not_make_it_its_turn(monkeypatch):
    s = Server(monkeypatch, free=600, beside=700)
    s.asks(Asked("picture", 850), Asked("text"))
    s.passes(30.0)
    late = _another_goes_on(s)
    assert s.passes(29.0) == ["picture"] and s.passes(60.0) == ["picture"], "that one ran when the minute was over: it is he who holds it up"
    s.sched.running_batch.reqs = [Asked("later still")]
    late.over = True
    assert s.passes(1.0) == ["picture", "text"]


def test_a_small_picture_does_not_wait_with_a_large_one(monkeypatch):
    """They are encoded together, in the memory of the largest. Who does not fit alone either is not tried a second time for that."""
    s = Server(monkeypatch, free=600, beside=700)
    s.asks(Asked("small", 100), Asked("large", 850), Asked("middle", 600), Asked("larger", 601))
    assert s.passes(0.02) == ["small", "large", "middle", "larger"]
    assert s.passes(0.02) == ["large", "larger"] and s.done == ["small", "middle"] and s.tries == [("small", "large", "middle", "larger"), ("small", "middle")]


def test_alone_the_large_one_is_refused_and_the_small_one_answered(monkeypatch):
    s = Server(monkeypatch, free=600)
    s.asks(Asked("large", 850), Asked("small", 100))
    s.passes(3.0)
    assert s.refused() == ["large"] and s.done == ["small"]


def test_who_has_waited_beside_others_is_not_refused_at_the_first_try_alone(monkeypatch):
    s = Server(monkeypatch, free=100, beside=300, give=1000)
    s.asks(Asked("picture", 850))
    s.passes(20.0)
    tries = len(s.tries)
    assert tries >= VR.AIR_TRIES_ALONE
    s.ends()
    s.passes(1.0)
    assert len(s.tries) == tries + 1 and not s.refused()
    s.passes(2.0)
    assert s.refused() == ["picture"]


def test_the_next_picture_does_not_pay_for_one_that_went_away(monkeypatch):
    s = Server(monkeypatch, free=600)
    s.asks(Asked("gone", 850))
    s.passes(1.5)
    s.sched.waiting_queue[:] = [Asked("next", 850)]
    s.passes(1.5)
    assert len(s.tries) == 4 and not s.refused() and list(s.sched._formhp_vision_air_wait) == ["next"], "two tries each, it takes three to refuse one"


def test_a_picture_that_waits_is_no_prompt_that_waits(monkeypatch):
    """The scheduler's tick takes experts off the cards for the prompt a pass reads next. For one that cannot be read they would be missing to everybody who is served."""
    s = Server(monkeypatch, free=600, beside=700)
    s.sched.chunked_req = None
    assert not SH._prompt_waits(s.sched)
    s.asks(Asked("picture", 850))
    assert SH._prompt_waits(s.sched)
    s.passes(0.1)
    assert not SH._prompt_waits(s.sched) and SH.reads_next(s.sched) == []
    s.asks(Asked("text"))
    assert [r.rid for r in SH.reads_next(s.sched)] == ["text"] and SH._prompt_waits(s.sched)
    s.passes(61.0)
    assert SH._prompt_waits(s.sched)
    _another_goes_on(s)
    s.passes(0.1)
    assert not SH._prompt_waits(s.sched), "it asked behind the picture, whose turn it is, and is not let in either"
    s.sched.chunked_req = object()
    assert SH._prompt_waits(s.sched)
    s.sched.chunked_req = None
    s.ends()
    s.passes(0.1)
    assert [r.rid for r in SH.reads_next(s.sched)] == ["picture", "text"], "its rows are there: now it is read"


def test_nor_does_it_take_a_room_a_seat_or_a_stage(monkeypatch):
    """Each of them is memory that the experts of whoever is served would give up, for a prompt that is not read yet."""
    from flliper.srt import formhp_kv_elastic as KE
    from flliper.srt import formhp_kv_floor as KF
    from flliper.srt import formhp_kv_index_vmm as KI
    from flliper.srt import formhp_preload as FP
    from flliper.srt import formhp_seat_pages as SP
    from flliper.srt import formhp_seats as FS

    asked = []
    want = lambda n: asked.append(n) or n
    monkeypatch.setattr(FS, "_RT", types.SimpleNamespace(tick=lambda live, need: asked.append(need), want=want, engaged=True, live=0, granted=8, drain=lambda in_run: None, v100_seat_limit=lambda: 0))
    monkeypatch.setitem(SP._RT, "rt", types.SimpleNamespace(tick=asked.append, want=want))
    monkeypatch.setattr(KE, "_room_for_rows", lambda fit, ex, rows: rows)
    prompt = lambda rid, n: types.SimpleNamespace(rid=rid, origin_input_ids=range(n), prefix_indices=range(0), output_ids=[], kv_arrival_seq=next(NTH), sampling_params=types.SimpleNamespace(max_new_tokens=8), last_node=None)
    sched = types.SimpleNamespace(waiting_queue=[prompt("picture", 5000), prompt("text", 3000)], running_batch=types.SimpleNamespace(reqs=[]), chunked_req=None, last_batch=None, max_running_requests=8,
                                  get_num_allocatable_reqs=lambda bs: 8, server_args=types.SimpleNamespace(max_running_requests=8), _formhp_chunk_fit=types.SimpleNamespace())

    def all_of_them():
        del asked[:]
        FS.scheduler_tick(sched)
        FS.admission_cap(sched, 0)
        SP.scheduler_tick(sched)
        SP.admission_cap(sched, 0)
        return (*asked, SH.long_prefill_waiting(sched, min_rows=1), SH.prefill_can_start(sched), KE.first_token_waits(sched), KE.predict_room(sched, types.SimpleNamespace(_host_tight=True))[0])

    class Priced(Exception):
        pass

    def heads():
        """Whose prefix is fetched ahead, and by whose price the K/V's floor and the smaller stage are judged."""
        out, price = [getattr(FP.pick_head(sched), "rid", None)], lambda *args: (_ for _ in ()).throw(Priced(args[-2].rid if len(args) == 3 else args[0].rid))
        with monkeypatch.context() as m:
            for name, fn in (("on", lambda: True), ("_state", lambda ex: {"first": {}, "granted": set()}), ("effective_floor", lambda *a: 1), ("_head_price", price)):
                m.setattr(KF, name, fn)
            m.setattr(KE, "_req_tokens", price)
            for ask in (lambda: KF._decide(sched, None, None, types.SimpleNamespace(incoming=1), 0.0), lambda: KE.stage_fallback_grow(sched, None, types.SimpleNamespace(stage_tokens=[1]), None, 1, None, sync_max=None, waiting="", x_room0=None)):
                try:
                    ask()
                    out.append(None)
                except Priced as exc:
                    out.append(str(exc))
                except AttributeError:                                  # (behind the head's price: nobody had one)
                    out.append(None)
        return out

    assert all_of_them() == (2, 2, 2, 2, 2, True, True, 5000) and heads() == ["picture"] * 3
    two, index = KE.demand_census(sched).incoming, KI._need_tokens(sched)
    sched._formhp_vision_air_wait = {"picture": {}}
    assert all_of_them() == (1, 1, 1, 1, 1, True, True, 3000) and 0 < KE.demand_census(sched).incoming < two and 0 < KI._need_tokens(sched) < index and heads() == ["text"] * 3
    sched._formhp_vision_air_behind = frozenset(["picture", "text"])
    assert all_of_them() == (0, 0, 0, 0, 0, False, False, 0) and KE.demand_census(sched).incoming == 0 == KI._need_tokens(sched) and heads() == [None] * 3


def _empty_server(monkeypatch, **mods):
    for k in ("formhp_kv_elastic", "formhp_lend_rows", "formhp_seats", "formhp_seat_pages", "formhp_kv_index_vmm", "formhp_vram_ledger"):
        monkeypatch.setitem(sys.modules, f"flliper.srt.{k}", types.SimpleNamespace(**mods.get(k, {})))


def test_the_most_that_can_be_free_on_the_qwen(monkeypatch):
    from flliper.srt import formhp_chunk_fit as CF
    from flliper.srt import formhp_vram_haus as HAUS
    from flliper.srt.formhp_kv_elastic import HostKvElastic
    from flliper.srt.formhp_seats import SeatRuntime

    ex, rt = object.__new__(HostKvElastic), object.__new__(SeatRuntime)
    ex.transient, ex.tokens, ex.boot_tokens, ex.gdn, ex.seat_hold = 200 * MIB, 300, 100, None, 40 * MIB
    ex.kv, rt.inflight = types.SimpleNamespace(need=lambda tokens, boot: (tokens - boot) * MIB), None
    rt.per_pair_mib, rt.mapped_pairs = {0: 378.0, 1: 5.0}, 2
    graphs = HAUS.GraphAccount()
    graphs.register(16, 8)
    graphs.report_mib(16, 90.0)
    monkeypatch.setattr(HAUS, "GRAPHS", graphs)
    ceiling = [5000 * MIB]
    monkeypatch.setattr(CF, "room_ceiling_bytes", lambda e: ceiling[0])
    _empty_server(monkeypatch, formhp_kv_elastic=dict(installed=lambda: ex), formhp_seats=dict(runtime=lambda: rt))
    sched = types.SimpleNamespace(_formhp_chunk_fit=object(), chunked_req=None)
    assert SH.experts_give_mib(sched) == 4800 and SH.most_free_mib(sched, 1000.0) == 1000 + 4800 + 200 + 40 + 2 * 378 + 90
    sched.chunked_req = object()
    assert SH.most_free_mib(sched, 1000.0) is None and SH.experts_give_mib(sched) == 4800, "a prompt is half read: what its passes keep is in no figure"
    sched.chunked_req, rt.inflight = None, object()
    assert SH.most_free_mib(sched, 1000.0) is None, "a seat's pages are gone at the driver, and the seats do not count them yet"
    rt.inflight, ceiling[0] = None, 0
    assert SH.most_free_mib(sched, 1000.0) is None, "an arena that cannot say what it can give"


def test_the_most_that_can_be_free_on_the_other_models(monkeypatch):
    from flliper.srt.formhp_kv_index_vmm import IndexArena
    from flliper.srt import formhp_vram_ledger as VL
    from flliper.srt.formhp_lend_rows import LEDGER_NAME as lend_rows
    from flliper.srt.formhp_lend_rows import LendRows
    from flliper.srt.formhp_seat_pages import SeatPages

    lend, pages = object.__new__(LendRows), object.__new__(SeatPages)
    lend.arena, lend.k_boot, lend.level_bytes = types.SimpleNamespace(rows_on=13, backed_to=14, _job=None), 10, 400 * MIB
    pages.cap, pages.spare, pages.slot_bytes, pages.row_bytes, pages.ids, pages.rows, pages.ring, pages.ring_on = 8, 0, 100 * MIB, 25 * MIB, {0, 1}, 2, None, 30 * MIB
    drawn, going_on = threading.Event(), threading.Event()
    index = IndexArena(types.SimpleNamespace(claim=lambda *a: (drawn.set(), going_on.wait(5.0)) if index.mapped == 30 else None), layers=4, rows=1000, width=MIB, chunk_rows=1)
    assert index.set_mapped(30) == 30
    pages.job = None
    monkeypatch.setitem(VL._CARD, "ledger", VL.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=None, key="k", boot="b", mem=object(), async_io=False))
    monkeypatch.setattr(VL.CardLedger, "_overbook_note", lambda self, name: None)
    VL.hold(lend_rows, 3 * 400, lent=True, reserved=True)                                  # (the rows themselves say that better: one more is on its way)
    VL.hold("kept by the passes", 60, lent=True, reserved=True)
    VL.hold("a pass that is decided", 700, lent=True)                                      # (reckoned, and not on the card)
    _empty_server(monkeypatch, formhp_lend_rows=dict(installed=lambda: lend), formhp_seat_pages=dict(runtime=lambda: pages), formhp_kv_index_vmm=dict(arena=lambda: index), formhp_vram_ledger=vars(VL))
    sched = types.SimpleNamespace(chunked_req=None)
    assert SH.experts_give_mib(sched) == 4 * 400 + 60 and SH.most_free_mib(sched, 1000.0) == 1000 + 1660 + 280 + 120, "the rows on the card or on their way and what is lent to the passes; then the seats and the K/V index"
    pages.job = object()
    assert SH.most_free_mib(sched, 1000.0) is None and SH.experts_give_mib(sched) == 1660
    pages.job = None
    assert index.prepare(31) == "started" and drawn.wait(5.0), "a chunk is laid ahead beside the rounds"
    assert index.mapped == 30 and SH.most_free_mib(sched, 996.0) is None, "its memory is gone, and it is not counted yet"
    going_on.set()
    assert index._job["done"].wait(5.0) and index.mapped == 31 and SH.most_free_mib(sched, 996.0) == 1000 + 1660 + 280 + 120


def test_what_cannot_be_read_refuses_nobody(monkeypatch):
    _empty_server(monkeypatch)
    sched = types.SimpleNamespace(_formhp_chunk_fit=object(), chunked_req=None)
    assert SH.experts_give_mib(sched) is None and SH.most_free_mib(sched, 1000.0) is None, "nobody here gives rows up"
    _empty_server(monkeypatch, formhp_lend_rows=dict(installed=lambda: types.SimpleNamespace(level_bytes=MIB)))
    assert SH.experts_give_mib(sched) is None and SH.most_free_mib(sched, 1000.0) is None
    _empty_server(monkeypatch, formhp_lend_rows=dict(installed=lambda: types.SimpleNamespace(level_bytes=MIB, claimed_levels=lambda: 1)), formhp_seat_pages=dict(runtime=lambda: object()))
    assert SH.experts_give_mib(sched) == 1 and SH.most_free_mib(sched, 1000.0) is None
