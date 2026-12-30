# SPDX-License-Identifier: Apache-2.0
"""formhp-sitze2-1111 Abstufung der Sitzleiter (with the capture-side half already pinned in test_formhp_seats_capturescope_1111): at the admission EVENT, when the WHOLE map
does not pay the physical line, the largest n' that fits maps NOW -- the seat ladder advances pair by pair at its events instead of sitting on unused place until all pairs
fit at once. World of test_formhp_sitze2a_1111: cap 8 seats, one pair 704 MiB, seat floor 912; a card with 1800 MiB free pays TWO pairs? no: ``1800 - 1408 < 912`` refuses the
full two-pair map while ``1800 - 704 >= 912`` pays ONE pair -- the step. The rung plan stays for the full ask (one plan, one book) and its MiB rides on every candidate.
Nothing else moves: a card that fits from the start keeps the old path byte-equal, a card where even the smallest step does not pay keeps the room/wait path byte-equal."""

from __future__ import annotations

import logging
import types

import pytest

from flliper.srt import formhp_seats as FS
from test_formhp_sitze2a_1111 import RoomBoss, FreeCard, _world  # noqa: F401


# ------------------------------------------------------------------------------------------------------------------------------------------
# (a) short-by-one-pair card: the largest n' that fits maps NOW -- one pair, named, no room asked
# ------------------------------------------------------------------------------------------------------------------------------------------
def test_a_a_card_that_pays_one_pair_of_two_maps_the_one_pair_at_this_event(monkeypatch, caplog):
    rt, card, log, boss = _world(1800.0, monkeypatch=monkeypatch)          # full map 1408 fails the line (392 < 912), one pair 704 pays it (1096 >= 912)
    assert rt.granted == 4
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        assert rt.want(9) == 4                                             # the step opens at THIS event: the map posts with the fitting subset
    assert len(boss.asks) == 1 and boss.asks[-1].mib == pytest.approx({0: 704.0}), \
        "ONE seat_book carries the MiB of the pairs that fit -- not the full two-pair ask"
    assert boss.books == [], "the step already pays the line: no room was needed at this event"
    assert rt.inflight is not None and rt.inflight.kind == "map" and len(rt.inflight.pairs) == 1
    assert rt.stats.get("ladder_steps", 0) == 1 and rt.stats["books"] == 1
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "SEAT-LADDER step" in text and "largest n' that fits" in text, text
    rt.tick(0)
    assert rt.granted == 6, "the step maps its pair: 4 -> 6 seats at this event"


# ------------------------------------------------------------------------------------------------------------------------------------------
# (b) the rest follows at the next event: the ladder climbs pair by pair, never over the line
# ------------------------------------------------------------------------------------------------------------------------------------------
def test_b_the_rest_of_the_ladder_follows_at_the_next_event(monkeypatch):
    rt, card, log, boss = _world(1800.0, monkeypatch=monkeypatch)
    rt.want(9)
    rt.tick(0)
    assert rt.granted == 6 and rt.inflight is None
    assert rt.want(9) == 6                                                 # the second pair is the whole remaining ask: it fits as it stands, no step needed again
    rt.tick(0)
    assert rt.granted == 8, "pair by pair the ladder reaches the full seat count"
    assert rt.stats.get("ladder_steps", 0) == 1, "only the ask that was short of the full map stepped; the plain fitting asks take the old path"


# ------------------------------------------------------------------------------------------------------------------------------------------
# (c) where even the smallest pair does not pay the line, the room/wait path stands byte-equal (no phantom step)
# ------------------------------------------------------------------------------------------------------------------------------------------
def test_c_where_no_step_pays_the_line_the_room_path_is_the_wait_as_before(monkeypatch, caplog):
    rt, card, log, boss = _world(841.0, refuse=True, monkeypatch=monkeypatch)   # even one pair leaves only 137 MiB beside the line of 912; the arena refuses the room too
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        assert rt.want(9) == 4
    assert rt.inflight is None and rt.stats.get("ladder_steps", 0) == 0, "no candidate pays the line: the wait is exactly the old wait"
    assert boss.books and boss.books[0][0] == 0, "the pure map still books its room on the existing path"
    assert rt.stats["waits"] == 1 and rt.stats["phys_waits"] == 1
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "SEAT-PHYS wait" in text and "SEAT-LADDER step" not in text, text


# ------------------------------------------------------------------------------------------------------------------------------------------
# (d) a card that fits from the start keeps the old path byte-equal (full MiB on the ask, no step counter)
# ------------------------------------------------------------------------------------------------------------------------------------------
def test_d_a_fitting_card_keeps_the_full_ask_and_no_step(monkeypatch):
    rt, card, log, boss = _world(3000.0, monkeypatch=monkeypatch)          # 3000 - 1408 = 1592 >= 912: the full map pays the line
    assert rt.want(9) == 4
    assert len(boss.asks) == 1 and boss.asks[-1].mib == pytest.approx({0: 1408.0}), "the full ask rides on the fitting card, byte-equal to before"
    assert rt.stats.get("ladder_steps", 0) == 0 and boss.books == []
    rt.tick(0)
    assert rt.granted == 8 and rt._blocked_n == 0


# ------------------------------------------------------------------------------------------------------------------------------------------
# formhp-sitze2-1111 Abstufung-Fix (review R4 on f9d8355659): contiguous prefix, n' = seats_for_pairs, rung plan per candidate
# ------------------------------------------------------------------------------------------------------------------------------------------
def _stand_pair(monkeypatch, mapped):
    """A pair a failed job left mapped (review A4): the zone flags the ``want`` filter reads (hot and track both mapped for the standing pair)."""
    from flliper.srt import formhp_statecache as SC

    zones = {"hot": {"mapped": list(mapped)}, "track": {"mapped": list(mapped)}}
    monkeypatch.setattr(SC, "zone_state", lambda: {"zones": zones})


def test_e_the_step_after_a_standing_a4_pair_maps_a_contiguous_prefix_never_a_duplicate(monkeypatch, caplog):
    rt, card, log, boss = _world(1800.0, monkeypatch=monkeypatch, cap=10)      # 4 zone pairs; pair 0 mapped (cap_pairs 1 = pair 0), pairs 1..3 are the ask
    _stand_pair(monkeypatch, [True, True, False, False])                       # pair 1 stands mapped (a failed job left it): NEED = [2, 3], GROW = [1, 2, 3]
    assert rt._cap_pairs == 1
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        assert rt.want(11) == 4
    job = rt.inflight
    assert job is not None and job.kind == "map"
    assert list(job.pairs) == [1, 2], "the step maps the contiguous prefix from the admission cap up to the first NEEDED pair (the standing pair rides in the job, as on a full ask)"
    assert boss.asks[-1].mib == pytest.approx({0: 704.0}), "only the pair that is not mapped is booked: the standing pair's MiB was booked with its failed job"
    assert rt.stats.get("ladder_steps", 0) == 1
    rt.tick(0)
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "MAP DUPLICATE" not in text and rt.stats.get("map_duplicates", 0) == 0, text
    assert rt._cap_pairs == 3 and rt.granted == 8, "the cap follows the contiguous prefix: 1 -> 3 pairs, the seats of three pairs"
    assert not [r for r in boss.returns if "duplicate" in r[1]], "no booking goes back for a duplicate: the pages mapped are the pages booked"


def test_f_the_ask_names_n_prime_the_seats_of_the_pairs_it_maps(monkeypatch):
    rt, card, log, boss = _world(1800.0, monkeypatch=monkeypatch, cap=10)
    _stand_pair(monkeypatch, [True, True, False, False])
    rt.want(11)
    assert boss.asks[-1].n_want == rt.zp.seats_for_pairs(3) == 8, "SeatAsk.n_want is n' = seats_for_pairs of the map's pairs, not the full wish (10)"
    assert rt.inflight.seats == 8, "the Job's seats marker names the same n'"


def test_f_no_standing_pair_n_prime_is_the_seats_of_the_one_pair_and_a_fitting_card_keeps_n(monkeypatch):
    rt2, card2, log2, boss2 = _world(1800.0, monkeypatch=monkeypatch)           # cap 8 world, 9 wanted -> one pair of two
    rt2.want(9)
    assert boss2.asks[-1].n_want == rt2.zp.seats_for_pairs(2) == 6 and rt2.inflight.seats == 6
    rt3, card3, log3, boss3 = _world(3000.0, monkeypatch=monkeypatch)           # a fitting card: the FULL ask keeps the wanted n byte-equal
    rt3.want(9)
    assert boss3.asks[-1].n_want == 8


def test_g_the_rung_plan_is_asked_per_candidate_no_rungs_for_seats_that_do_not_exist(monkeypatch):
    rt, card, log, boss = _world(1700.0, monkeypatch=monkeypatch)              # full: 1408 + rung 250 = 1658 -> 42 left < 912; one pair at 6 seats (no rung): 704 -> 996 >= 912
    asked = []

    def plan(n_seats, why=""):
        asked.append(int(n_seats))
        return ((16,), 250.0) if n_seats > 6 else ((), 0.0)                    # rung 16 is needed only above 6 seats

    boss.graph_plan_map = plan
    monkeypatch.setattr(FS, "big_pool", lambda: types.SimpleNamespace(rung=lambda sz: None))
    assert rt.want(9) == 4
    assert asked == [8, 6], "the full ask's plan (8 seats), then the candidate's OWN plan (6 seats)"
    assert rt.inflight is not None and len(rt.inflight.pairs) == 1
    assert rt.inflight.graph_map == (), "the step does not carry the rung of seats it does not map"
    assert boss.asks[-1].mib == pytest.approx({0: 704.0}), "no MiB for a rung the candidate does not need"
    assert rt.stats.get("ladder_steps", 0) == 1 and boss.books == []


# ------------------------------------------------------------------------------------------------------------------------------------------
# formhp-sitze2-1111 part 2: the Abstufung ALSO when the HAUPTVERTEILER himself refuses the book -- his grant's ``fit_mib`` names how much still fits,
# the seat ladder steps down to it and re-asks ONCE with fewer pairs. Without his number (None), without a candidate, or on a second refusal the wait
# stands byte-equal to today. The boss is simulated by overriding ``seat_book`` with an ordered answer list [(ok, fit_mib), ...]; the FULL first ask of
# the cap-8 world is 2 pairs x 704 = 1408 MiB (> the 1000-MiB refusal line the doubles use), its one-pair step is 704.
# ------------------------------------------------------------------------------------------------------------------------------------------
def _answers(boss, answers):
    """The Hauptverteiler's seat_book in miniature: answer the asks in ORDER from ``answers``; his grant is a plain namespace so the runtime's
    ``getattr(grant, "fit_mib", None)`` reads the number without the real SeatGrant (fields: ok/reason/fit_mib/n/victims_mib/price_ms/gain/rule)."""

    def seat_book(ask):
        boss.asks.append(ask)
        if len(boss.asks) == 1:
            assert float(ask.mib[0]) > 1000.0, "geometry: the FULL first ask (2 pairs = 1408 MiB) is the big one (> 1000) the refusal answers"
        ok, fit = answers[min(len(boss.asks) - 1, len(answers) - 1)]   # past the list, the last answer stands
        return types.SimpleNamespace(ok=bool(ok), reason="test-refusal", fit_mib=fit, n=int(ask.n_want),
                                     victims_mib=0.0, price_ms=0.0, gain=0.0, rule="test")

    boss.seat_book = seat_book


def test_h_a_refused_book_that_names_fit_mib_steps_the_ladder_and_rebooks_once(monkeypatch):
    rt, card, log, boss = _world(3000.0, monkeypatch=monkeypatch)          # the card pays BOTH asks; only the Hauptverteiler refuses the full one
    _answers(boss, [(False, 800.0), (True, None)])                          # first refusal names 800 MiB of fit; the one-pair ask is booked
    n_ret = len(boss.returns)                                              # returns from the engage of _world are not this ask's doing
    assert rt.want(9) == 4
    assert len(boss.asks) == 2, "the refusal WITH a named fit re-asks ONCE with fewer pairs"
    assert boss.asks[0].mib == pytest.approx({0: 1408.0}), "the first ask is the full wish"
    assert boss.asks[1].mib == pytest.approx({0: 704.0}), "the second ask carries the candidate's MiB"
    assert boss.asks[1].n_want == rt.zp.seats_for_pairs(2) == 6, "the second ask names n' = the seats of the candidate's pairs"
    job = rt.inflight
    assert job is not None and job.kind == "map" and len(job.pairs) == 1 and job.seats == 6, "a booked candidate posts like any booked wish -- no room path"
    assert rt.stats.get("ladder_steps", 0) == 1 and rt.stats["waits"] == 0
    assert len(boss.returns) == n_ret, "the refused first book booked nothing -- nothing goes back"


def test_i_a_refused_book_without_a_named_fit_waits_exactly_as_before(monkeypatch):
    rt, card, log, boss = _world(3000.0, monkeypatch=monkeypatch)
    _answers(boss, [(False, None)])                                         # fit_mib None = unknown
    assert rt.want(9) == 4
    assert len(boss.asks) == 1, "no measured fit: no second ask, the wait is byte-equal to today"
    assert rt.inflight is None and rt.stats["waits"] == 1 and rt._blocked_n == 8
    assert rt.stats.get("ladder_steps", 0) == 0


def test_j_a_fit_below_one_pair_finds_no_candidate_and_waits_with_the_full_ask(monkeypatch):
    rt, card, log, boss = _world(3000.0, monkeypatch=monkeypatch)
    _answers(boss, [(False, 500.0)])                                        # 500 MiB of fit: one pair (704) does not stay on the limit -> no candidate
    assert rt.want(9) == 4
    assert len(boss.asks) == 1, "no candidate pays his limit: the whole wish waits, no re-ask"
    assert boss.asks[0].mib == pytest.approx({0: 1408.0})
    assert rt.inflight is None and rt._blocked_n and rt.stats["waits"] == 1


def test_k_a_second_refusal_waits_and_returns_nothing_it_never_booked(monkeypatch):
    rt, card, log, boss = _world(3000.0, monkeypatch=monkeypatch)
    _answers(boss, [(False, 800.0), (False, None)])                         # he refuses the stepped-down ask too
    n_ret = len(boss.returns)                                              # returns from the engage of _world are not this ask's doing
    assert rt.want(9) == 4
    assert len(boss.asks) == 2, "the candidate re-ask runs once; after the second refusal the wait stands"
    assert boss.asks[1].mib == pytest.approx({0: 704.0})
    assert rt.inflight is None and rt.stats["waits"] == 1 and rt._blocked_n == 8
    assert len(boss.returns) == n_ret, "the first refusal booked nothing, so nothing goes back for it"
