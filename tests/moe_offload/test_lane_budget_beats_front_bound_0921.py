"""#81 (21.09.): the lane budget must take effect BEFORE the front bound.

Both were set to 120,0 -- `weight_exchange_bounce` and
`front.DRAIN_DEADLINE_DEFAULT_S` -- from two specs, without knowing about
each other. In case of a tie, the front reports its STALL, while the lane wait
is still running, and the boot dies from the unspecific message instead of the
lane denial, which NAMES tensor and lane.

MEASURED, three times in a row:
    w3: PDFLIP-FLIP STALL epoch=0 elapsed=129,2 s bound=120,0 s
    w5: ... elapsed=125,x s
    w7: ... elapsed=125,2 s bound=120,0 s
and the lane denial ("c1/weights_9: budget expired at unit 0
'model.layers.29.attn_hyper_connection.block_inject_weight.weight'") was only
found in the traceback.
"""

import inspect


def test_the_lane_gives_up_before_the_front_calls_a_stall():
    from flliper.srt.pdflip import front
    from flliper.srt.pdflip import weight_exchange_bounce as wxb

    assert wxb.SEQ_LANE_BUDGET_S < front.DRAIN_DEADLINE_DEFAULT_S, (
        f"Lane {wxb.SEQ_LANE_BUDGET_S}s gegen Front "
        f"{front.DRAIN_DEADLINE_DEFAULT_S}s -- in case of a tie or more can "
        f"never grab the lane first (w3/w5/w7 died exactly from that)")


def test_the_lead_is_big_enough_to_be_read():
    """Not tight: the message must arrive before the front clears up."""
    from flliper.srt.pdflip import front
    from flliper.srt.pdflip import weight_exchange_bounce as wxb

    lead = front.DRAIN_DEADLINE_DEFAULT_S - wxb.SEQ_LANE_BUDGET_S
    assert lead >= 15.0, f"only {lead}s warmup"


def test_both_entry_points_use_the_constant():
    """Two signatures carried the 120,0 separately; one constant holds them
    together, otherwise the next change drifts apart again."""
    from flliper.srt.pdflip import weight_exchange_bounce as wxb

    assert (inspect.signature(wxb.run_sequential_units)
            .parameters["budget_s"].default == wxb.SEQ_LANE_BUDGET_S)
    assert (inspect.signature(wxb.CrossSlotRendezvous.__init__)
            .parameters["budget_s"].default == wxb.SEQ_LANE_BUDGET_S)


def test_the_budget_stays_far_above_a_healthy_deposit():
    """No tolerance band for slow deposits: the source deposits a
    chunk tag in 643-1412 ms (fnFL2w7), that is, two orders of magnitude
    below that. Whoever waits 90 s is waiting for something that does not come."""
    from flliper.srt.pdflip import weight_exchange_bounce as wxb

    assert wxb.SEQ_LANE_BUDGET_S > 50 * 1.412
