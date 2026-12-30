"""qwen-sitzraum-1223, second part: no missing measurement -- and no price -- keeps somebody waiting beside a free seat, and the 5090 is not filled under its hard line on the way.

Device, 23.12.2026 (cbfa805182):
* eight requests, six seats open: "Gewinn/Preis nicht belegt: T(6)=60.9 ms T(8)=39.9 ms; Preis nicht messbar (Messfehler: keine Verlagerungsmessung trotz Erkundung); der Request wartet":
  two waited 6 s. The seat had been opened once without a price; the second time the price had to be there. 7.12.-18.12.: 32 of 56 refused seats read "Gewinn 94.9 <= Preis 522.7 tok/s".
* the place made for three pairs was 41 MiB short and went back whole; the ask for two pairs read the bytes of the returning rows as free: 355 MiB were left at the peak.
* four seats closed, the experts took their rows back past what the card had: "arm_floor=-201 ... nicht gewachsen"; the booked staging came, 395 MiB were left at the peak.

The Hauptverteiler, the seat runtime, the 5090's arena and its tables are the real ones (``_World`` of ``test_formhp_qwen_seat_room_1223``).
"""

from __future__ import annotations

import importlib.util
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_chunk_fit as cf
from flliper.srt import formhp_kv_elastic as ke
from flliper.srt import formhp_seats as fs
from flliper.srt import formhp_vram_haus as vh
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
MIB = 1 << 20


def _load(name, rel):
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    spec = importlib.util.spec_from_file_location(name, os.path.join(here, rel))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


RM = _load("_seat_price_room", "test_formhp_qwen_seat_room_1223.py")
A3 = _load("_seat_price_a3", "test_formhp_a3width_1110.py")
PAIR, LEVEL, FLOOR = RM.PAIR, RM.LEVEL, RM.FLOOR


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SEAT_REASK_S", raising=False)
    monkeypatch.setitem(ke._INSTALLED, "ex", ke._INSTALLED["ex"])                         # the worlds install their arena: put back what stood there
    monkeypatch.delenv("FLLIPER_FORMHP_SEAT_EXPLORE_UNMEASURED", raising=False)
    yield
    fs.reset_for_tests()
    vh.reset_for_tests()


def _measured(boss, t6=60.9, t8=39.9, price=False, life=2.0):
    """T(6) and T(8) as the device measured them; ``price`` = the victims' move line and a seat's life as in December."""
    for _ in range(4):
        boss.note_seat_window(48, t6)
        boss.note_seat_window(64, t8)
    if price:
        h = vh._CARDS[0]
        with h._lock:
            h._publish(move_mib=2.6)
        boss.note_seat_life(life)
        boss._dest_jobs[-1] = [(100, 2000.0), (200, 4000.0), (300, 6000.0)]


def _close(w):
    """The last pair's seats end: the pages go back as the map thread reports them."""
    w.rt.mapped_pairs = w.rt._cap_pairs = 2
    w.boss.seat_return(6, "test: the request ended", mib={0: PAIR})
    w.rt.event("request_end")


# ---------------------------------------------------------------------------------------------------------------------------------- gain and price beside a waiting request
def test_the_seat_opens_every_time_though_nobody_can_measure_the_price(monkeypatch):
    w = RM._World(monkeypatch, over=750.0)
    _measured(w.boss)
    assert w.boss._seat_price_ms(vh._CARDS[0], 600.0) is None
    for _ in range(3):                                                                 # once it opened, once it did not
        assert w.want() == 8
        _close(w)


@pytest.mark.parametrize("t8", [39.9, 90.0])                                          # a measured gain under the price (December), and a measured loss
def test_a_price_above_the_gain_is_named_and_the_seat_opens(monkeypatch, t8):
    w = RM._World(monkeypatch, over=750.0)
    _measured(w.boss, t6=44.0, t8=t8, price=True)
    w.rt.live = 6
    g = w.boss.seat_book(w.rt._ask(8, {0: PAIR + 400.0}, "test"))                       # 352 MiB of it must come from experts
    assert g.ok and g.rule == "anfrage" and g.price_ms > 0.0 and "<= Preis" in g.reason and "nicht entscheidend" in g.reason, (g.rule, g.reason)


def test_with_the_switch_off_the_old_rule_answers(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SEAT_EXPLORE_UNMEASURED", "0")
    w = RM._World(monkeypatch, over=750.0)
    _measured(w.boss, t6=44.0, t8=39.9, price=True)
    w.rt.live = 6
    g = w.boss.seat_book(w.rt._ask(8, {0: PAIR + 400.0}, "test"))
    assert not g.ok and g.rule == "warten" and "<= Preis" in g.reason


def test_nobody_waits_the_price_decides_as_before(monkeypatch):
    w = RM._World(monkeypatch, over=750.0)
    _measured(w.boss, t6=44.0, t8=39.9, price=True)
    w.rt.live = 8
    g = w.boss.seat_book(w.rt._ask(8, {0: PAIR + 400.0}, "test"))
    assert not g.ok and g.rule == "warten"


def test_the_seat_still_waits_when_an_expert_would_be_left_on_the_cpu(monkeypatch):
    """What holds a seat back is its bytes: no free place on a partner card for the experts that go."""
    w = RM._World(monkeypatch, over=59.0, grown=3, places=0)
    _measured(w.boss)
    assert w.want() == 6 and w.rt._blocked_n == 8


def test_no_snapshot_the_drivers_own_reading_is_the_measurement(monkeypatch):
    w = RM._World(monkeypatch, over=750.0)
    a = vh._CARDS[0]
    assert w.boss._seat_phys_fit(a, False, None) == pytest.approx(w.free() - FLOOR)
    monkeypatch.setattr(w.boss, "live_cap_mib", lambda card: None)
    assert w.boss._seat_phys_fit(a, False, None) is None                                # nothing readable: named, as before


def test_the_partner_room_is_not_refused_for_a_price_only_a_lend_can_make(monkeypatch):
    """Device 23.12. (9a82c284cd): the 3080s had 571 MiB free, the partner's room was not valued because the price of card 1's victims was not measured -- the first long prompt went in pieces of 1 024: 29.9 s."""
    A3._boss_cold()
    monkeypatch.setattr(vh.BOSS, "pass_line", lambda: (500.0, 0.05))                    # prompts were read: the pass line is measured, no expert ever left a partner card
    pw = vh.BOSS.plan_width(14848, 1538163, 64, 64, {1: dict(A3._a3_peer2(), w=14848.0), 2: A3._a3_peer2()}, rooms=A3._a3_rooms(), host_targets=[(3, 500), (-1, 1 << 30)])
    assert pw.w >= 4000 and 2 in pw.room_mib and "Preis der Opfer von Karte 2 ungemessen (0)" in pw.why, (pw.w, pw.why)


# ---------------------------------------------------------------------------------------------------------------------------------- the bytes of rows that are on their way
def _rows_come_back(w, monkeypatch, levels):
    """A map-up of ``levels`` rows a layer runs on the map thread: the driver still calls their bytes free."""
    ex = w.ex
    k = int(ex.k)
    monkeypatch.setattr(ke, "installed", lambda: ex)
    monkeypatch.setattr(ex, "_mapup", {"a0": ex.arena.mapped(k - levels), "k_to": k}, raising=False)
    got = cf.ceiling_mapup_pending_bytes() / MIB
    assert got == pytest.approx(levels * LEVEL)
    return got


def test_the_seats_check_leaves_the_rows_on_the_way_their_bytes(monkeypatch):
    w = RM._World(monkeypatch, over=1500.0)
    assert w.rt._phys_fits(1400.0)[0]
    back = _rows_come_back(w, monkeypatch, 1)
    ok, why = w.rt._phys_fits(1400.0)
    assert not ok and f"- {back:.0f} MiB the experts' rows on the way take" in why
    assert w.rt._phys_fits(1500.0 - back)[0]


# ---------------------------------------------------------------------------------------------------------------------------------- a room that pays some of the pairs
def test_a_room_that_pays_two_of_three_pairs_opens_two_at_once(monkeypatch):
    w = RM._World(monkeypatch, over=750.0, grown=0)
    w.rt.mapped_pairs = w.rt._cap_pairs = 0                                             # only the engage's two seats are open
    w.rest += FLOOR + 650.0 - w.free()                                                  # not even one pair fits before the experts give
    vh.arm(0, 32607.0).measure(free_mib=w.free(), src={"frei": "test"})

    def room(sizes, total, why):
        made, _ = w.rt.make_graph_room(3 * LEVEL)
        return vh.GraphGrant(False, total, w.free() - FLOOR, made, f"{total:.0f} MiB do not fit: live free {w.free() - FLOOR:.0f} MiB above the hard floor after {made:.0f} MiB made free")

    monkeypatch.setattr(w.rt, "_graph_room", room)
    w.rt.live = 2
    w.rt.want(8)
    assert w.free() - FLOOR == pytest.approx(650.0 + 3 * LEVEL) and 2 * PAIR < 650.0 + 3 * LEVEL < 3 * PAIR
    assert w.rt.stats.get("ladder_steps") == 1 and list(w.rt.inflight.pairs) == [0, 1] and w.rt.inflight.room_made
    assert w.boss.seat_booked_mib(0) == pytest.approx(2 * PAIR)                         # booked for two; the third pair's booking went back
    w.rt.tick(2, need=8)
    assert w.rt.granted == 6 and w.rt._hold_mib > 0.0 and w.free() >= FLOOR             # the place stays the seats' while their pages are mapped


def _eight_at_once(monkeypatch):
    """Start 12b, 23.12.: eight sessions at once, two seats open, the card pays two of the three pairs -- and a part of the third."""
    w = RM._World(monkeypatch, over=750.0, grown=0)
    w.rt.mapped_pairs = w.rt._cap_pairs = 0
    w.rest += FLOOR + 2 * PAIR + 1.5 * LEVEL + 1024.0 - w.free()                        # after the two pairs the plan line would let the experts grow by a level
    vh.arm(0, 32607.0).measure(free_mib=w.free(), src={"frei": "test"})
    monkeypatch.setattr(w.rt, "_phys_fits", lambda mib, settle=False: (mib <= 2 * PAIR, "test: two pairs fit"))
    seen = []
    notify = w.ex.surplus_notify
    monkeypatch.setattr(w.ex, "surplus_notify", lambda source: (seen.append((source, w.boss.seat_waiting(), w.rt.rest_wanted())), notify(source))[1])
    w.rt.live = 2
    w.rt.want(8)
    assert list(w.rt.inflight.pairs) == [0, 1]
    return w, seen


def test_a_wish_served_in_part_keeps_the_free_bytes_for_its_rest(monkeypatch):
    w, seen = _eight_at_once(monkeypatch)
    cap = int(w.ex.arena.k_cap)
    w.rt.drain()
    assert w.rt.granted == 6 and seen == [("seat-served", True, True)] and int(w.ex.arena.k_cap) == cap      # the experts stay where they are, the seat asks first
    monkeypatch.setattr(w.rt, "_phys_fits", lambda mib, settle=False: (True, "test"))
    w.rt.want(8)
    assert w.rt.inflight is not None and list(w.rt.inflight.pairs) == [2]                                     # the very next ask: no event, no second gone by
    w.rt.drain()
    assert w.rt.granted == 8 and not w.rt.rest_wanted() and seen[-1] == ("seat-served", False, False)         # all of them sit: now the surplus is the experts'


def test_mutant_without_the_rest_the_experts_take_what_the_last_pair_needs(monkeypatch):
    w, seen = _eight_at_once(monkeypatch)
    monkeypatch.setattr(fs.SeatRuntime, "rest_wanted", lambda self: False)
    cap = int(w.ex.arena.k_cap)
    w.rt.drain()
    assert seen == [("seat-served", False, False)] and int(w.ex.arena.k_cap) > cap


def test_a_wish_whose_requests_went_away_holds_nothing(monkeypatch):
    w, _seen = _eight_at_once(monkeypatch)
    w.rt.drain()
    assert w.rt.rest_wanted() and w.boss.seat_waiting()
    w.t += fs.REST_S
    assert not w.rt.rest_wanted() and not w.boss.seat_waiting()                          # nobody asked again: the bytes are free for everybody
    w.t -= fs.REST_S
    w.rt.want(3)
    assert not w.rt.rest_wanted()                                                        # the wish shrank to what is open


def test_a_room_that_pays_no_pair_goes_back_whole(monkeypatch):
    w = RM._World(monkeypatch, over=750.0, grown=0)
    w.rt.mapped_pairs = w.rt._cap_pairs = 0
    w.rest += FLOOR + 100.0 - w.free()
    vh.arm(0, 32607.0).measure(free_mib=w.free(), src={"frei": "test"})

    def room(sizes, total, why):
        made, _ = w.rt.make_graph_room(LEVEL)
        return vh.GraphGrant(False, total, w.free() - FLOOR, made, f"{total:.0f} MiB do not fit")

    monkeypatch.setattr(w.rt, "_graph_room", room)
    released = []
    monkeypatch.setattr(w.rt, "_hold_release_step", lambda why: released.append(why))
    w.rt.live = 2
    assert w.rt.want(8) == 2 and w.rt.inflight is None and released == ["graph room unused"]
    assert w.boss.seat_booked_mib(0) == pytest.approx(0.0)


# ---------------------------------------------------------------------------------------------------------------------------------- at rest under the hard line
def _rest(w, monkeypatch, arm_floor, laid=0.0):
    """Nobody waits, no pass: the card stands ``arm_floor`` MiB over (under) the hard line, the books of 403 MiB taken off."""
    w.rt.live = 6
    w.rest += FLOOR + arm_floor - w.free()
    monkeypatch.setattr(w.boss, "books_laid_fn", lambda: int(laid * MIB))
    monkeypatch.setattr(vh, "boot_holds_surplus", lambda: False)


def test_the_grown_rows_give_what_the_line_lacks(monkeypatch):
    w = RM._World(monkeypatch, over=750.0, grown=3)
    _rest(w, monkeypatch, -201.0)
    cap0, before = int(w.ex.arena.k_cap), w.tiers()
    w.boss.surplus_event("mapup-commit")
    assert int(w.ex.arena.k_cap) == cap0 - 1 and w.free() == pytest.approx(FLOOR - 201.0 + LEVEL)      # one level, no more
    assert sum(len(v) for v in RM._down(before, w.tiers()).values()) > 0 and w.boss.counters.get("surplus_under_line") == 1
    w.boss.surplus_event("handback-closed")
    assert int(w.ex.arena.k_cap) == cap0 - 1                                                           # over the line again: nothing more goes, nothing grows back


def test_booked_bytes_that_lie_on_the_card_are_not_missing_twice(monkeypatch):
    w = RM._World(monkeypatch, over=750.0, grown=3)
    _rest(w, monkeypatch, -201.0, laid=224.0)
    cap0 = int(w.ex.arena.k_cap)
    w.boss.surplus_event("mapup-commit")
    assert int(w.ex.arena.k_cap) == cap0 and not w.boss.counters.get("surplus_under_line")


def test_at_the_plan_there_is_nothing_to_give_and_a_pass_keeps_its_room(monkeypatch):
    w = RM._World(monkeypatch, over=750.0, grown=0)
    _rest(w, monkeypatch, -201.0)
    before = w.tiers()
    w.boss.surplus_event("mapup-commit")
    assert (w.tiers() == before).all()
    w = RM._World(monkeypatch, over=750.0, grown=3)
    _rest(w, monkeypatch, -201.0)
    vh._CARDS[0].state = vh.IN_USE                                                       # a pass has the room: its end is the event
    cap0 = int(w.ex.arena.k_cap)
    w.boss.surplus_event("mapup-commit")
    assert int(w.ex.arena.k_cap) == cap0


def test_what_the_books_hold_on_the_card_already_is_read_from_the_streams(monkeypatch):
    monkeypatch.setattr(cf, "fill_transient_bytes", lambda: 84 * MIB)
    monkeypatch.setattr(cf, "side_transient_bytes", lambda: (63 * MIB, 256 * MIB))
    monkeypatch.setattr(cf, "general_cache_bytes", lambda tc, device=None: 874 * MIB)
    monkeypatch.setattr(cf, "graph_private_free_bytes", lambda: 945 * MIB)
    seen = {}
    monkeypatch.setattr(cf, "streams_sample", lambda tc, general, priv, force=False: dict(other_whole=seen["whole"]))
    monkeypatch.setattr(cf, "stage_use_note", lambda: seen["use"])
    for whole, use, want in ((224, "pending: planning", 224), (0, "in use: job", 256), (224, "in use: job", 403), (900, "pending: planning", 403), (0, "pending: planning", 0)):
        seen.update(whole=whole * MIB, use=use)
        assert cf.books_laid_bytes(object()) == want * MIB, (whole, use)
    monkeypatch.setattr(cf, "streams_sample", lambda *a, **k: None)
    monkeypatch.setitem(cf.STREAMS, "last", None)
    seen["use"] = "pending: planning"
    assert cf.books_laid_bytes(object()) == 0                                            # nothing readable: the books count whole
