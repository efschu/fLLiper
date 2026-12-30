# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223 (Qwen 2639e5248a, 23.12.): the x16 V100 was missing in the chain of cards for a whole boot, and no line said so.

The device: the plan had filled the card to its last row, the wiring took only cards with a free place ("external partner seats [3]"). The scan knew nothing of the card and ranked its 4 001 experts with
the CPU tier: loaded into a free row of a faster card, dropped at the switch (their source is the V100), loaded again -- xchg_up_free=210086, stale_groups=212165. Beside it a seat waited for bytes and
the 5090 was taken out of the exchange for 22 s. (The wiring itself: test_formhp_z2b_member_room_1116; the ladder that emptied layers 0-6: test_formhp_ladderfloor_1119.)

In the rig of five cards (the real driver, scan, lane board and card loaders: test_formhp_xchg_batch_five_1223):
  * a card outside the chain stays as it is: nobody of it moves, nothing is loaded for it, the other cards go on -- MUTANT (its experts not fixed): hundreds of groups thrown away;
  * it is named: a WARNING at the start and at the first scan, its experts counted in the line; with the whole chain the line says who takes part, and a rule's exception is no alarm;
  * while a seat waits the 5090 exchanges one for one and fills no free row; when the seat has its bytes the rows are filled -- MUTANT (the 5090 out of the scan): not one exchange with it;
  * a group that is thrown away says why."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import test_formhp_xchg_batch_five_1223 as F5  # noqa: E402
import test_formhp_z2b_member_room_1116 as Z  # noqa: E402
from flliper.srt import formhp_construct as FC  # noqa: E402
from flliper.srt import formhp_topology as topo  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_exec as BX  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=40, suite="base-a-test-cpu")
_world = pytest.fixture(autouse=True)(F5._world.__wrapped__ if hasattr(F5._world, "__wrapped__") else F5._world)
H, P1, P2, VA, VB, L = F5.H, F5.P1, F5.P2, F5.VA, F5.VB, F5.L
REAL_CHAIN = SC.CascadeSwapDriver.lend_chain                                # (the rig's own is a stand-in: every V100 of the boot)
FREE_ON_THE_3080S = {H: 11, P1: 11, P2: 9, VA: 8, VB: 9}                    # as on the device: rows to spare on both 3080s


def _chain(monkeypatch, v100):
    monkeypatch.setattr(SC.CascadeSwapDriver, "lend_chain", lambda self, drv_order=True: NS(t3080=(P1, P2), v100=tuple(v100)))


@pytest.mark.parametrize("batch", ["1", "0"])
def test_a_card_outside_the_chain_is_not_the_cpu_tier(monkeypatch, caplog, batch):
    _chain(monkeypatch, (VB,))
    w = F5.Five(monkeypatch, seed=1, batch=batch, held=FREE_ON_THE_3080S)
    was = np.asarray(w.tabs.tier_of).copy()
    with caplog.at_level("INFO"):
        for i in range(120):
            w.round(w.counts(i // 60))
            w.check()
    S, now = BX.STATS, np.asarray(w.tabs.tier_of)
    assert np.array_equal(was == VA, now == VA) and not any(VA in k for k in w.launched)
    assert not S.get("stale_groups") and not S.get("switch_refused")            # MUTANT: ``strange`` not fixed -> stale_groups in the hundreds
    assert w.launched[(P1, H)] + w.launched[(P2, H)] > 30 and sum(n for (a, b), n in w.launched.items() if VB in (a, b)) > 5      # the others go on
    assert S["xchg_left_out"] == FREE_ON_THE_3080S[VA] * L and f" xchg_left_out={FREE_ON_THE_3080S[VA] * L}" in w.bx.line()
    said = [r for r in caplog.records if BX.CARDS_MARK + " MISSING" in r.getMessage()]
    assert len(said) == 1 and said[0].levelname == "WARNING" and f"MISSING tier{VA}[seat2 experts={FREE_ON_THE_3080S[VA] * L}]" in said[0].getMessage()


def test_a_v100_filled_to_its_last_row_takes_part_from_the_start(monkeypatch, caplog):
    """The device's case through the real wiring: the plan bought the x16 V100 as many places as it gave it experts; the x2 V100 has some to spare. MUTANT (only cards with a free place): MISSING."""
    monkeypatch.setattr(SC.CascadeSwapDriver, "lend_chain", REAL_CHAIN)
    monkeypatch.setattr(SC, "_boss_target_order", lambda t3, drv=None: tuple(t3))
    held = {H: 11, P1: 13, P2: 12, VA: 8, VB: 4}
    for t in (VA, VB):
        monkeypatch.setitem(F5.CAP, t, held[t])                                 # what the driver knows before the wiring: the places the plan filled
    w = F5.Five(monkeypatch, seed=1, held=held)
    boot = Z._boot({t: [held[t]] * L for t in (P1, P2, VA, VB)}, slots=(12, 13, 12, 8, 10))
    v100 = dict(kernel=topo.KERNEL_SM70_NVFP4_FP16, act_dtype="fp16", vram_mib=16144)
    cards = (topo.PeerCard(name="3080a", link_gbs=20.0), topo.PeerCard(name="3080b", link_gbs=20.0), topo.PeerCard(name="v100a", link_gbs=11.1, **v100), topo.PeerCard(name="v100b", link_gbs=3.3, **v100))
    with caplog.at_level("INFO"):
        FC._wire_v100_room(w.d, w.ex, NS(), boot, cards, FC.external_swap_seats(cards))
        FC._name_exchange_cards(w.d)
    assert w.d.room_tiers == (VA, VB) and w.d.central_chain().v100 == (VA, VB) and w.d.central_chain().t3080 == (P1, P2)
    line = [r.getMessage() for r in caplog.records if BX.CARDS_MARK in r.getMessage()]
    assert len(line) == 1 and " OK 5 cards exchange" in line[0] and f"tier{VA}[seat2 experts={8 * L} free=0 fewest=0]" in line[0]
    # ... and its rows count for what the 5090 may give up in a layer: the partners' places less one buffer row each
    assert w.d.host_floor_rows() == {l: F5.E - (F5.CAP[P1] - 1) - (F5.CAP[P2] - 1) - (8 - 1) - (4 + 6 - 1) for l in range(L)}


def test_with_the_whole_chain_nobody_is_left_out(monkeypatch, caplog):
    w = F5.Five(monkeypatch, seed=1, held=FREE_ON_THE_3080S)
    with caplog.at_level("INFO"):
        for i in range(120):
            w.round(w.counts(i // 60))
            w.check()
    assert not BX.STATS.get("xchg_left_out") and not BX.STATS.get("stale_groups") and not [r for r in caplog.records if BX.CARDS_MARK in r.getMessage()]
    assert any(VA in k for k in w.launched)


def test_the_start_says_who_takes_part(monkeypatch, caplog):
    w = F5.Five(monkeypatch, seed=1)

    def say():
        caplog.clear()
        with caplog.at_level("INFO"):
            FC._name_exchange_cards(w.d)
        got = [r for r in caplog.records if BX.CARDS_MARK in r.getMessage()]
        assert len(got) == 1
        return got[0].levelname, got[0].getMessage()

    lv, m = say()
    assert lv == "INFO" and m.startswith("FORMHP-XCHG-CARDS OK 5 cards exchange: tier0[5090 ") and m.index("tier1[") < m.index("tier2[") < m.index("tier4[") < m.index("tier5[")
    assert f"tier{VB}[seat3 experts={F5.HELD[VB] * L} free={F5.FREE[VB] * L} fewest={F5.FREE[VB]}]" in m and "left out" not in m
    _chain(monkeypatch, (VB,))
    lv, m = say()
    assert lv == "WARNING" and m.startswith(f"FORMHP-XCHG-CARDS MISSING tier{VA}[seat2 experts={F5.HELD[VA] * L}]") and "4 cards exchange" in m
    monkeypatch.setattr(SC, "static_partner_tiers", lambda drv: frozenset({VA}))       # a seat a rule left out is named, and is no alarm
    lv, m = say()
    assert lv == "INFO" and " OK 4 cards exchange" in m and f"left out: tier{VA}[seat2 static]" in m
    w.d._bufswap = None
    caplog.clear()
    FC._name_exchange_cards(w.d)
    assert not caplog.records
    w.d._bufswap = NS()                                                                # an instrument: it never stops a start
    monkeypatch.setattr(SC, "static_partner_tiers", lambda drv: 1 // 0)
    FC._name_exchange_cards(w.d)
    assert "FORMHP-XCHG-CARDS line failed: ZeroDivisionError" in caplog.text


def test_the_alarm_never_costs_a_scan(monkeypatch, caplog):
    _chain(monkeypatch, (VB,))
    w = F5.Five(monkeypatch, seed=1, held=FREE_ON_THE_3080S)
    monkeypatch.setattr(BX, "cards_line", lambda *a, **k: 1 // 0)
    for i in range(30):
        w.round(w.counts(0))
        w.check()
    assert sum(w.launched.values()) > 20 and caplog.text.count("FORMHP-XCHG-CARDS MISSING tiers {4: 64}") == 1 and "ZeroDivisionError" in caplog.text


@pytest.mark.parametrize("batch", ["1", "0"])
@pytest.mark.parametrize("exact", [False, True])
def test_while_a_seat_waits_the_5090_exchanges_and_fills_nothing(monkeypatch, batch, exact):
    if exact:
        monkeypatch.setattr(BX, "XCHG_EXACT_EVERY", 1)                          # every scan without the estimate
    waits = [True]
    monkeypatch.setattr(SC, "_host_seat_waiting", lambda: waits[0])
    w = F5.Five(monkeypatch, seed=1, batch=batch, held={H: 8, P1: 13, P2: 12, VA: 8, VB: 7})      # three more free rows a layer on the 5090 than its buffer row
    on = lambda: (np.asarray(w.tabs.tier_of) == H).sum(1)                       # noqa: E731
    assert (on() == 8).all()
    for i in range(80):
        w.round(w.counts(i // 60))
        w.check()
        assert (on() <= 8).all(), "a free row of the 5090 was filled while a seat waited for its bytes"
    up, down = sum(n for (a, b), n in w.launched.items() if b == H), sum(n for (a, b), n in w.launched.items() if a == H)
    assert up > 40 and up == down and BX.STATS["xchg_host_full"] > 20           # MUTANT: the 5090 left out -> 0
    assert not BX.STATS.get("stale_groups")
    waits[0] = False
    for i in range(20):
        w.round(w.counts(1))
        w.check()
    assert (on() == 11).all()                                                   # its bytes are there: the rows are filled up to the buffer row


def test_a_lent_room_still_leaves_the_5090_out(monkeypatch):
    monkeypatch.setattr(SC, "_host_seat_waiting", lambda: True)
    w = F5.Five(monkeypatch, seed=1)
    w.d.room_held = True
    for i in range(40):
        w.round(w.counts(0))
        w.check()
    assert not any(H in k for k in w.launched) and not BX.STATS.get("xchg_host_full")


def test_a_group_thrown_away_says_why(monkeypatch, caplog):
    w = F5.Five(monkeypatch, seed=1, held=FREE_ON_THE_3080S)
    real = SC.CascadeSwapDriver._check_flip
    broken = [True]

    def check(self, moves):
        if broken[0]:
            raise ValueError("expert is at (4, 7), its move starts at (3, -1)")
        return real(self, moves)

    monkeypatch.setattr(SC.CascadeSwapDriver, "_check_flip", check)
    monkeypatch.setattr(BX.BufSwapHost, "_all_free", lambda self, moves: not broken[0])        # (the look at all moves at once finds what the driver's finds)
    monkeypatch.setattr(SC.CascadeSwapDriver, "flip_clean", lambda self, moves: not broken[0])
    monkeypatch.setattr(BX.XB, "valid", lambda bx, fl: not broken[0])
    with caplog.at_level("INFO"):
        for i in range(30):
            w.round(w.counts(0))
    said = [r.getMessage() for r in caplog.records if "FORMHP-BUFSWAP STALE group" in r.getMessage()]
    assert BX.STATS["stale_groups"] > 10 and len(said) == 3 and "ValueError: expert is at (4, 7), its move starts at (3, -1)" in said[0] and "tier" in said[0]
    monkeypatch.setattr(SC.CascadeSwapDriver, "_cap", lambda self, l, t: 0)
    f = NS(moves=[(3, 9, VB, 2, P2, 5)])
    assert w.bx._still_valid(f) is False and w.bx._stale_why == f"row 5 of tier {P2} is no memory of layer 3 now"
