"""#77 (21.09.): the bounce terms belong to the EXCHANGE arm, not to
the host pin.

fnFL2w3 died from that. The chain, each stage measured:

    PDFLIP-XCHG-DEPOSIT-SKIPPED group=D rank=1: the arm published no bounce
    terms (FLLIPER_PDFLIP_XCHG_BOUNCE_TERMS), so this rank cannot size a deposit

  -> of 16 chunk tags D deposited EXACTLY ONE (weights_0, 643/682/693 ms per
     rank); for the other 15 `deposit_ms=0` stands beside `pause_ms=1`.
  -> P waited its full lane budget on `unit 0` of `weights_9`:
     "W68: 3 lane(s) of this leg refused: p0/weights_9: budget expired at
     unit 0". The budget is 120,0 s (weight_exchange_bounce.py) and the
     front bound is likewise 120,0 s -- the lane wait can structurally never give up before
     the front STALL.
  -> PDFLIP-FLIP STALL epoch=0 elapsed=129,2 s, then W29 PdFlipRankDisagree
     on resume_memory_occupation, 0/6 ranks.

The root is ONE predicate for TWO questions. `xchg_bounce_arm_pins_host`
answers "does this arm pin host bytes?" -- for `oncard=ipc` correctly
FALSE. The publication of the terms depended on that, even though the rank requires them in EVERY
exchange arm.
"""

import inspect

from flliper.srt.pdflip import launcher
from flliper.srt.pdflip import weight_exchange_transport as wxt


def test_the_host_pin_predicate_still_answers_only_its_own_question():
    """It is NOT widened -- the ledger question stays narrow, otherwise an
    ipc boot pays host bytes it never allocated."""
    assert launcher.xchg_bounce_arm_pins_host("exchange",
                                              wxt.ONCARD_MODE_HOST) is True
    assert launcher.xchg_bounce_arm_pins_host("exchange", "ipc") is False
    # `ring` creates no region at all -- independent of the oncard mode.
    assert launcher.xchg_bounce_arm_pins_host(launcher.WEIGHT_SOURCE_DEFAULT,
                                              wxt.ONCARD_MODE_HOST) is False


def test_the_terms_now_hang_on_the_exchange_arm_not_on_the_host_pin():
    """The fix itself: the publication stands behind `_xchg_armed`, and that
    is true for EVERY arm except `ring`."""
    src = inspect.getsource(launcher.main)
    assert "_xchg_armed = str(ns.pdflip_weight_source) != WEIGHT_SOURCE_DEFAULT" in src
    i_armed = src.index("_xchg_armed = ")
    i_pub = src.index("bounce_terms_for_ranks, _widest_line")
    i_pin = src.find("xchg_bounce_arm_pins_host(ns.pdflip_weight_source", i_armed)
    assert i_armed < i_pub, "the terms must stand behind the exchange arm"
    assert i_pin == -1 or i_pin > i_pub, (
        "the Host-Pin must no longer watchdog the publication")


def test_a_ring_boot_still_publishes_nothing():
    """The counter-direction that must remain: without an exchange there is nothing to
    deposit, so no term either -- `read_published_terms` answers
    None and the seam refuses NAMED instead of defaulting."""
    from flliper.srt.pdflip import xchg_bounce

    assert xchg_bounce.read_published_terms("") is None
    assert launcher.xchg_bounce_arm_pins_host(launcher.WEIGHT_SOURCE_DEFAULT,
                                              "ipc") is False


def test_the_lane_budget_is_not_the_front_bound():
    """The second part of the same death: a lane budget that is exactly as long
    as the front bound can never give up first -- the boot dies of stall
    instead of a named lane refusal. This test holds the number
    that fnFL2w3 measured, so that the tie stands out."""
    from flliper.srt.pdflip import weight_exchange_bounce as wxb

    sig = inspect.signature(wxb.run_sequential_units)
    budget = sig.parameters["budget_s"].default
    assert budget == 120.0, (
        f"Lane-Budget {budget}s -- fnFL2w3 mass 120,0 s against a "
        f"Front-Bound of likewise 120,0 s (STALL at elapsed=129,2 s). "
        f"If one of the two numbers changes, the other must be checked.")
