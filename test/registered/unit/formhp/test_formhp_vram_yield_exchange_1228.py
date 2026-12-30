# SPDX-License-Identifier: Apache-2.0
"""A card gives no memory while the exchange of experts between the cards has a copy under way (``formhp_vram_yield``).

A V100 that is asked for its rows waits for its own rounds and for the copies OUT of a row; a copy that is on its way INTO one it does not wait for. The LEND of a yield came behind the last round of a decode with the
exchange's last loads still in flight: such a load writes into memory that has gone back to the driver, a fault that ends the card's process. PF2b and card 0 have always waited.

Real here: the exchange (its groups, its hold, the wait for it) on the rig of test_formhp_bufswap_integration_1120, the yield, card 0's phase. The V100 and the Hauptverteiler are the stand-ins of
test_formhp_vram_yield_1130."""
from __future__ import annotations

import dataclasses
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

import test_formhp_pf2b_bufswap_1121 as B  # noqa: E402
import test_formhp_vram_yield_1130 as T  # noqa: E402
from flliper.srt import formhp_pf2b_swapbuild as SB  # noqa: E402
from flliper.srt import formhp_vram_yield as VY  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

_reset = B._reset
HOLD = "vram yield"
#: what the front sends: nothing while the card gives its rows up, the resume, nothing while its residents come home
GIVEN_AND_BACK = lambda: [[], [T._resume()], [], []]  # noqa: E731


class Cards(VY._RealPeer):
    """The partner cards of the yield's own tests, over the real exchange of ``drv``."""

    def __init__(self, drv):
        super().__init__()
        self.p, self.drv, self.under_way = T.Peer(), drv, []
        self.p.stands = True                                                     # (who stands clear is the real exchange's business here)
        for n in ("cards", "kind", "free", "ceiling", "step", "back", "home"):
            setattr(self, n, getattr(self.p, n))

    def _driver(self):
        return self.drv

    def lend(self, card, mib):
        """The LEND goes out: from here on the card's memory goes."""
        bx = getattr(self.drv, "_bufswap", None)
        self.under_way.append(0 if bx is None else len(bx.flights) + len(bx.switched))
        return self.p.lend(card, mib)


def _behind_the_last_round(monkeypatch, card=4, script=()):
    rig = B._rig_with_groups_in_flight(monkeypatch)
    w = T.World(peer=Cards(rig.d), script=script)
    assert w.y.handle(T._yield(8000, card=card)) is None and w.intake.on
    return rig, w


def _hold(rig):
    return rig.bx.__dict__.get("pf2b_hold")


def _exchanges_again(rig):
    n = B._launched()
    rig.heat[:, 9] = 40.0
    rig.settle()
    assert B._launched() > n, "the exchange did not go on"
    rig.finish()


@pytest.mark.parametrize("switch", ["1", "0"])
def test_a_v100_gives_no_row_before_the_last_copy_is_over(monkeypatch, switch):
    monkeypatch.setenv(SB.BUFSWAP_CLEAR_ENV, switch)                             # "0": PF2b builds beside the exchange -- no reason to take rows from under a copy
    rig, w = _behind_the_last_round(monkeypatch, script=GIVEN_AND_BACK())
    p, n0 = w.peer, B._launched()
    w.y.on_idle()
    assert p.under_way == [] and w.answers == [] and rig.bx.flights, "the card was asked for its rows with a copy under way"
    for _ in range(60):
        rig.run(1)                                                               # the idle loop: the copies come to their end, nothing new begins
        w.y.on_idle()
        if w.answers:
            break
    (_y, yans), (_r, rans) = w.answers
    assert p.under_way == [0] and yans.success and rans.success and p.p.rooms == {} and not w.intake.on
    assert B._launched() == n0 and _hold(rig) is None
    _exchanges_again(rig)


@pytest.mark.parametrize("card", [4, 0])
def test_an_exchange_that_does_not_end_is_named_and_the_server_goes_on(monkeypatch, caplog, card):
    rig, w = _behind_the_last_round(monkeypatch, card)
    rig.peers_on, away = False, []                                               # a card that answers nothing any more
    if card == 0:
        w.ex.h = dataclasses.replace(w.ex.h, exchange_idle=lambda: False)
    t0 = w.t[0]
    with caplog.at_level(logging.INFO, logger=VY.logger.name):
        while not w.answers and w.t[0] - t0 < 100:
            w.t[0] += 0.25
            rig.run(1)
            w.y.on_idle()
            away.append(w.intake.on)
    assert w.answers, "the yield waits for good, and every new request behind it"
    (_y, ans), = w.answers
    assert not ans.success and "the exchange of experts between the cards has not come to its end within 30 s" in ans.message
    assert 30 < w.t[0] - t0 < 32 and all(away[:-1]) and not w.intake.on and not w.y.pending()
    assert len([r for r in caplog.records if "comes to its end first" in r.getMessage()]) == (card != 0), "said once"
    assert w.peer.under_way == [] and _hold(rig) is None and rig.bx.flights, "its rows stay the exchange's"
    if card == 0:
        assert w.ex.state == w.ex.IDLE and w.card.ev == [("hold", True), ("hold", False)]
    # the next one has its own 30 s
    w.y.handle(T._yield(8000, card=card, rid="y2"))
    w.y.on_idle()
    assert len(w.answers) == 1 and w.y.pending()


@pytest.mark.parametrize("card", [4, 0])
def test_a_yield_that_is_withdrawn_while_it_waits_lets_the_exchange_go(monkeypatch, card):
    rig, w = _behind_the_last_round(monkeypatch, card)
    if card == 0:
        w.ex.h = dataclasses.replace(w.ex.h, exchange_idle=lambda: False)
    w.y.on_idle()
    assert w.y.pending() and (_hold(rig) == HOLD if card else w.ex.state == w.ex.HOLDING)
    out = w.y.handle(T._resume())
    assert out.success and "withdrawn" in out.message and not w.intake.on and w.peer.under_way == []
    assert _hold(rig) is None and w.ex.state == w.ex.IDLE and not w.card.held
    if card:
        _exchanges_again(rig)


def test_the_image_phase_that_waits_for_the_exchange_is_not_the_yields_to_end(monkeypatch):
    w = T.World()
    w.ex.h = dataclasses.replace(w.ex.h, exchange_idle=lambda: False)
    assert w.ex.begin(1024, 1024, need_mib=9000.0, load=False) is False          # an image waits
    w.y.handle(T._yield())
    assert w.y.handle(T._resume()).success and w.ex.state == w.ex.HOLDING and w.card.held


def test_the_hold_of_a_pf2b_episode_ends_with_the_episode(monkeypatch):
    rig = B.Rig(monkeypatch, plan_thread=False, xchg=True)
    rig.settle()
    rig.bx.hold_for_pf2b(True, "pf2b place swap")
    w = T.World(peer=Cards(rig.d), script=GIVEN_AND_BACK())
    w.y.handle(T._yield(8000, card=4))
    w.y.on_idle()
    assert [a.success for _r, a in w.answers] == [True, True] and _hold(rig) == "pf2b place swap"
    rig.bx.hold_for_pf2b(False)
    rig.finish()


def test_what_cannot_be_read_is_not_clear_and_a_server_without_the_exchange_does_not_wait(monkeypatch):
    p = Cards(object())                                                          # a driver without an exchange between the cards
    w = T.World(peer=p, script=GIVEN_AND_BACK())
    w.y.handle(T._yield(8000, card=4))
    w.y.on_idle()
    assert p.under_way == [0] and len(w.answers) == 2

    p = Cards(object())
    w = T.World(peer=p)
    monkeypatch.setattr(p, "clear", lambda: 1 // 0, raising=False)
    w.y.handle(T._yield(8000, card=4))
    for _ in range(40):
        w.t[0] += 1.0
        w.y.on_idle()
    (_y, ans), = w.answers
    assert not ans.success and "it cannot be read: ZeroDivisionError" in ans.message and p.under_way == [] and not w.intake.on
