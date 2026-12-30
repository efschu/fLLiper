# SPDX-License-Identifier: Apache-2.0
"""Decision 11.11.: the STANDARD planner plans over ALL X cards of the form -- X comes from the available cards, nothing is fixed to five,
no card is left out by the wall clock.

Pinned (CPU):
  * for several FORMS (3, 4 and 5 cards; with one and two measured V100s): the standard planner WITHOUT ``order=`` puts a stage with
    layers > 0 on EVERY card of the form -- the count of stages follows len(cards) of the INPUT, never a fixed number;
  * the chain names exactly the cards of the form (one chain over the whole pool);
  * a card that is NOT in the pool (no current free figure -> ``Rates.unmeasured``) stays named-out as always (formhp-v100vramask-1110) --
    the rule is about the cards the form DOES offer, it does not invent a second fitting gate.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

import pytest

from flliper.srt import formhp_pf2b_stages as S

# vramask-1110 pattern (as in test_formhp_pf2b_program_1108): the forms with V100 cards reason about plans WITH V100 stages -> the V100s
# carry a measured free figure (conftest ``v100_measured``); the explicit rs still narrows to each FORM's own cards.
pytestmark = pytest.mark.usefixtures("v100_measured")

#: the forms planned here; the LENGTH of the tuple is the expected stage count (derived, never the literal five)
FORMS = [
    ("5090", "3080a", "3080b"),
    ("5090", "3080a", "3080b", "v100a"),
    ("5090", "3080a", "3080b", "v100a", "v100b"),
    ("5090", "3080a", "v100a", "v100b"),
]


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(S.ORDER_ENV, raising=False)
    S.reset_for_tests()
    yield
    S.reset_for_tests()


def _rs_for(cards):
    """rates() (the V100s measured via the fixture), narrowed to the FORM's cards: every card of the form can take a stage."""
    base = S.rates()
    return {c: base[c] for c in cards}


@pytest.mark.parametrize("cards", FORMS, ids=["+".join(c) for c in FORMS])
def test_standard_plan_holds_every_card_of_the_form(cards):
    """No fixed order: the plan covers ALL X cards of the form; X = len(cards) of the input, every stage layers > 0."""
    S.set_qsa_capable(set(cards))                       # the V100s of the form REPORT their capability (text-only episode, v100_qsa=True)
    rs = _rs_for(cards)
    # episode long enough that even the 3-card form clears MIN_GAIN (measured: three 13440-row requests land ~+8.9 %,
    # three 26880-row requests ~+14.8 %); the length is the INPUT of the count rule, the expectation stays stages == cards
    p = S.plan([26880] * 3, 0, widths=(4096,), rs=rs, v100_qsa=True)
    assert p.verdict == "stages", p.reason
    held = {}
    for st in p.stages:
        held[st.card] = held.get(st.card, 0) + st.layers
    assert set(held) == set(cards)                                          # every card of the form holds layers ...
    assert all(n > 0 for n in held.values())                                # ... and none of them is an empty stage
    assert len({st.card for st in p.stages if st.layers > 0}) == len(cards)  # stages == cards of the form (INPUT length, not a fixed five)
    assert sum(held.values()) == S.LAYERS                                   # every layer sits on some stage
    assert p.chain == "+".join(c for c in S.CARDS5 if c in set(cards))      # the single chain names exactly the form


def test_a_card_without_a_current_figure_stays_named_out():
    """The form WITHOUT measured V100 figures: both V100s sit in Rates.unmeasured -> they stay expert owners and hold no stage; the CUDA cards of
    the form all hold layers. This is the pool rule (vramask-1110), untouched by the decision -- named-out, not wall-dropped."""
    cards = ("5090", "3080a", "3080b")
    rs = S.rates(v100_free={})                                              # explicit empty snapshot: the V100s have no figure
    assert rs.unmeasured == frozenset(S.V100_CARDS)
    rs = {c: rs[c] for c in cards}
    p = S.plan([26880] * 3, 0, widths=(4096,), rs=rs)   # same episode as above: clears MIN_GAIN on the CUDA-only form
    assert p.verdict == "stages", p.reason
    assert set(st.card for st in p.stages if st.layers > 0) == set(cards)   # the three cards the form offers, all of them
    assert len({st.card for st in p.stages if st.layers > 0}) == len(cards)


def test_a_card_without_room_still_holds_its_layer_and_the_plan_carries_the_need():
    """Decision 11.11. (PF2b = fester Schichtsplit ueber alle Karten der Form, VRAM-neutral): a card of the form whose OFFER cannot hold even a
    one-layer stage (ceiling 0, no lend path) is NOT left out and does NOT refuse the plan. Every card of the form holds layers (count again from
    the INPUT tuple), and the card's room need rides on the plan -- need_mib over limit_mib, vram_ok False -- for the episode's booking to ask the
    Hauptverteiler for the room (exec._book)."""
    cards = ("5090", "3080a", "v100a")                                       # three cards in the FORM -> three stage holders; the count is the INPUT's length
    S.set_qsa_capable(set(cards))
    rs = _rs_for(cards)
    offs = {c: S.Offer(c, 3000.0, 9000.0, True) for c in cards if c != "5090"}
    offs["v100a"] = S.Offer("v100a", 35.0, 0.0, False)                       # no lend path, ceiling 0: the offer of this card is tiny
    p = S.plan([26880] * 3, 0, widths=(4096,), rs=rs, v100_qsa=True, offers=offs)
    assert p.verdict == "stages", p.reason
    held = {}
    for st in p.stages:
        held[st.card] = held.get(st.card, 0) + st.layers
    assert set(held) == set(cards) and all(n > 0 for n in held.values())     # no card of the form is left out by room
    assert p.need_mib["v100a"] > p.limit_mib["v100a"]                        # the short rides on the plan ...
    assert p.vram_ok is False                                                # ... and `ok` did NOT refuse the plan with it
