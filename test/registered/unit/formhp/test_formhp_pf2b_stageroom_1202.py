# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-stageroom-1202 (473): the room a PF2b stage takes on a release card (a V100) is the room of ITS grant.

Device, 02.12., twice -- Z1E91 (e21b28c637, g25zr38ks), Z1E93 (7cf29133c1, g25zr38kg): "FORMHP-PF2B-STAGE card=v100a episode=2 ARM
refused: ... VramRefused: reason=vram need=4538 free=1367 floor=400", the 1 008 556-token request ran today's path (277.1 / 279.8 s; 155-163 s over five
cards). Episode 1 had run without the V100s; in it the width decision asked them for a room of its own ("FORMHP-PEER-ROOM tier=4 seq=1 YIELD room of
1103 MiB asked", "grund=Peer-Raum k3 1103 MiB, k4 1103 MiB ...") -- a yield room waits for an episode's placement. Episode 2's booking found "a room
of this card already stands" and took the 1103 MiB for the stage's 8 700: "peer_room_landed card=3 mib=1103", "YIELD: 387 resident(s) of 20 layer(s)"
where the episodes that ran say "landed card=3 mib=8708", "3353 resident(s) of 43 layer(s)".

Danger directions, a mutant each: the switch off (the device's refusal), a LENT room closed under the cards' feet, a room of the same episode asked
twice. CPU only. Fremdprojekte: none -- the mechanism's own abort of a waiting room (formhp_swap_cascade._peer_room_exec_return) is used."""
import inspect
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_vram_haus as vh  # noqa: E402

SMALL, STAGE = 1103.0, 8708.0
ENV = "FLLIPER_FORMHP_PF2B_STAGE_ROOM_OWN"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    yield


def world(monkeypatch, wire_free=True, start=None):
    """A Hauptverteiler with the mechanism's two hooks: the executor closes a room whose LEND is not on the wire (``wire_free``), the starter takes an
    ask (``start``: card -> the refusal text)."""
    b = vh.Hauptverteiler()
    log = {"closed": [], "asked": [], "lines": []}

    def executor(card, why):
        if wire_free:
            log["closed"].append((int(card), str(why)))
        return bool(wire_free)

    def starter(card, kept, mib):
        log["asked"].append((int(card), float(mib)))
        return (start or {}).get(int(card))

    b.peer_room_executor, b.peer_room_starter = executor, starter
    monkeypatch.setattr(b, "brief", lambda: "-")
    monkeypatch.setattr(b, "_boss_line", lambda ev, what, before, after, decision, reason: log["lines"].append((ev, what, decision, reason)) or "")
    return b, log


def standing(b, card, mib, state="out"):
    b._peer_room[int(card)] = {"kept": {}, "mib": float(mib), "job": -1, "state": state}


def grant(mib):
    return types.SimpleNamespace(room_target_mib=float(mib))


# ---- the device's case ------------------------------------------------------------------------------------------------------------------------------------
def check_the_stage_gets_the_room_of_its_grant(monkeypatch):
    b, log = world(monkeypatch)
    standing(b, 3, SMALL)                                                   # the width decision's yield room of episode 1: asked, never sent
    why = b._start_release_rooms({3: {}}, {3: grant(STAGE)})
    assert why == "", why
    assert [c for c, _w in log["closed"]] == [3] and "(473)" in log["closed"][0][1]
    assert log["asked"] == [(3, STAGE)]
    assert b._peer_room[3]["mib"] == STAGE and b._peer_room[3]["state"] == "out"
    assert (b.counters.get("stage_room_small"), b.counters.get("stage_room_reasked")) == (1, 1)
    assert any(ev == "peer_room_lend" and "RELEASE" in reason for ev, _w, _d, reason in log["lines"])


def test_473_a_smaller_waiting_room_of_another_decision_is_closed_and_the_stage_asks_its_own(monkeypatch):
    check_the_stage_gets_the_room_of_its_grant(monkeypatch)


def test_mutant_473_the_switch_off_is_the_1103_mib_of_the_device(monkeypatch):
    monkeypatch.setenv(ENV, "0")
    b, log = world(monkeypatch)
    standing(b, 3, SMALL)
    assert b._start_release_rooms({3: {}}, {3: grant(STAGE)}) == ""
    assert b._peer_room[3]["mib"] == SMALL and log["asked"] == [] and log["closed"] == []     # "peer_room_landed card=3 mib=1103"
    with pytest.raises(AssertionError):
        check_the_stage_gets_the_room_of_its_grant(monkeypatch)


# ---- the room of the same episode stays the same room -----------------------------------------------------------------------------------------------------
def check_a_room_of_the_grants_size_is_not_asked_twice(monkeypatch):
    for have in (STAGE, STAGE + 94.0):
        for state in ("out", "lent"):
            b, log = world(monkeypatch)
            standing(b, 3, have, state)
            assert b._start_release_rooms({3: {}}, {3: grant(STAGE)}) == ""
            assert log["closed"] == [] and log["asked"] == [] and b._peer_room[3]["mib"] == have
            assert "stage_room_small" not in b.counters


def test_473_a_standing_room_of_the_grants_size_or_more_is_the_same_room(monkeypatch):
    check_a_room_of_the_grants_size_is_not_asked_twice(monkeypatch)


def test_mutant_473_closing_whatever_stands_is_red(monkeypatch):
    real = vh.Hauptverteiler._stage_room_own
    monkeypatch.setattr(vh.Hauptverteiler, "_stage_room_own", lambda self, card, want: real(self, card, float("inf")))
    with pytest.raises(AssertionError):
        check_a_room_of_the_grants_size_is_not_asked_twice(monkeypatch)


# ---- a room that cannot be closed any more stays -----------------------------------------------------------------------------------------------------------
def check_a_lent_room_is_not_closed(monkeypatch):
    b, log = world(monkeypatch)
    standing(b, 3, SMALL, "lent")
    assert b._start_release_rooms({3: {}}, {3: grant(STAGE)}) == ""
    assert log["closed"] == [] and log["asked"] == [], "the residents are away: nothing is closed inside the booking event"
    assert b._peer_room[3] == {"kept": {}, "mib": SMALL, "job": -1, "state": "lent"}
    small = [(what, decision, reason) for ev, what, decision, reason in log["lines"] if ev == "peer_room_small"]
    assert len(small) == 1 and small[0][0] == "card=3 mib=1103 stufe_mib=8708" and small[0][1] == "bleibt" and "7605 MiB weniger" in small[0][2]
    assert b.counters.get("stage_room_small") == 1 and "stage_room_reasked" not in b.counters


def test_473_a_lent_room_stays_and_the_line_says_how_much_is_missing(monkeypatch):
    check_a_lent_room_is_not_closed(monkeypatch)


def test_mutant_473_a_lent_room_taken_for_a_waiting_one_is_red(monkeypatch):
    real = vh.Hauptverteiler._stage_room_own

    def blind(self, card, want):
        self._peer_room[int(card)]["state"] = "out"                        # "any standing room can be closed"
        return real(self, card, want)

    monkeypatch.setattr(vh.Hauptverteiler, "_stage_room_own", blind)
    with pytest.raises(AssertionError):
        check_a_lent_room_is_not_closed(monkeypatch)


def test_473_a_lend_on_the_wire_cannot_be_recalled_the_room_stays(monkeypatch):
    b, log = world(monkeypatch, wire_free=False)                             # the mechanism: "a LEND already on the wire (lend-sent) cannot be recalled: False"
    standing(b, 3, SMALL)
    assert b._start_release_rooms({3: {}}, {3: grant(STAGE)}) == ""
    assert log["asked"] == [] and b._peer_room[3]["mib"] == SMALL and b._peer_room[3]["state"] == "out"
    assert any(ev == "peer_room_small" for ev, _w, _d, _r in log["lines"])


# ---- several cards, and the refusal of before -------------------------------------------------------------------------------------------------------------
def test_473_every_release_card_of_the_booking_gets_its_own_room(monkeypatch):
    b, log = world(monkeypatch)
    standing(b, 3, SMALL)
    standing(b, 4, 1112.0)
    assert b._start_release_rooms({3: {}, 4: {}}, {3: grant(STAGE), 4: grant(1103.0)}) == ""
    assert log["asked"] == [(3, STAGE)] and [c for c, _w in log["closed"]] == [3]              # card 4's 1112 covers its 1103: the same room
    assert b._peer_room[3]["mib"] == STAGE and b._peer_room[4]["mib"] == 1112.0


def test_473_a_stage_room_that_cannot_start_refuses_the_episode_and_leaves_no_small_room(monkeypatch):
    b, log = world(monkeypatch, start={3: "Schwanz unmöglich (test)"})
    standing(b, 3, SMALL)
    why = b._start_release_rooms({3: {}}, {3: grant(STAGE)})
    assert "card 3" in why and "8708 MiB could not start" in why
    assert 3 not in b._peer_room, "the 1103 MiB of the other decision are closed, not kept as the stage's"


def test_473_nothing_raises_out_of_the_booking(monkeypatch):
    b, log = world(monkeypatch)
    b._peer_room[3] = {"mib": "x", "state": "out"}                           # a broken entry: named, the room stands as before
    seen = []
    monkeypatch.setattr(b, "instrument_error", lambda where, exc: seen.append(where))
    assert b._start_release_rooms({3: {}}, {3: grant(STAGE)}) == ""
    assert seen == ["stage_room_own"] and log["asked"] == []


# ---- the wiring ---------------------------------------------------------------------------------------------------------------------------------------------
def test_473_the_booking_asks_before_it_says_the_same_room():
    src = inspect.getsource(vh.Hauptverteiler._start_release_rooms)
    assert src.index("self._stage_room_own(c, float(g.room_target_mib))") < src.index("started.append(c)   # a room of this card already stands")


def test_473_the_mechanism_aborts_a_waiting_yield_room_and_never_a_sent_one():
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    src = inspect.getsource(sc.CascadeSwapDriver._peer_room_exec_return)
    assert 'if st in ("want-out", "out-launched", "want-lend", "want-yield"):' in src
    assert "lend-sent" not in src.split("if st in (")[1].split(")")[0]
