"""pf2bplan-1110: the stage chain is built from the cards that CAN take a stage -- never from a fixed five that one card turns into "no cut fits".

Boot 0512 (image 6507664c3): episode 1's booking was refused for 3080a ("covers -87"), the refusal was stored as a household cap of 0 MiB
on 3080a for good, and from then on every plan (``require_all``: every card of the five holds a layer) found "no cut fits": 33 x FORMHP-PF2B-RUN fallback=pf2a. The V100
had no stage service (``pf2b_stage`` != 1) yet stood in every chain -- the next episode would have died in ``exec._v100_check``.

* a card without a stage service (a V100 whose handshake lacks ``pf2b_stage`` = 1 / sent no reply) is left out of the chain, named, and stays an expert owner in the price;
* ROOM is no boundary of the chain (decision 11.11.): a household cap or an Ae2 offer below what a stage needs keeps its card IN the chain -- the cap
  stays the card's limit, the need over it rides on the plan and the episode's booking asks the Hauptverteiler for the room;
* ``FLLIPER_FORMHP_PF2B_STAGE_CARDS`` fixes the SET (the order is still searched); an explicit ``order=`` / STAGE_ORDER wins as before;
* the plan line of the gate carries the cut, both prices and the dropped cards.

Mutants (named danger direction): M1 a pool that narrows by caps AGAIN is the old form -> the mutant loses 3080a to room, the real planner keeps the card and carries the need;
M2 ``refresh_capability`` does not set the
no-stage cards -> a V100 without a stage service stands in the chain.
"""
import os

import pytest

from flliper.srt import formhp_pf2b_qsa as Q
from flliper.srt import formhp_pf2b_stages as S

# formhp-v100vramask-1110: the planner plans a V100 stage only on a MEASURED free figure; without one the V100 leaves the pool BEFORE the
# naming in stage_pool (it stays an expert owner). This suite reasons about the NAMED-OUT cases of cards that COULD take a stage, so its
# V100s carry a measured figure -- the honest precondition of the new rule (conftest ``v100_measured``, same stand-in as test_formhp_pf2b_program_1108).
pytestmark = pytest.mark.usefixtures("v100_measured")

ROWS = [13440] * 5
NO_STAGE = {"v100a": "no reply", "v100b": "no reply"}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(S.STAGE_CARDS_ENV, raising=False)
    monkeypatch.delenv(S.ORDER_ENV, raising=False)
    S.reset_for_tests()
    yield
    S.reset_for_tests()


def cards_of(p):
    return {st.card for st in p.stages if st.layers > 0}


def rep(rank, stage=1, qsa=1):
    return {"rank": rank, "pf2b_stage": stage, "pf2b_stage_info": {"qsa": qsa, "qsa_ring": 1}}


def test_a_no_stage_cards_leave_the_chain_and_the_plan_runs_on_the_others():
    S.set_no_stage_cards(NO_STAGE)
    p = S.plan(ROWS, 0)
    assert p.verdict == "stages" and cards_of(p) <= {"5090", "3080a", "3080b"} and {"3080a", "3080b"} <= cards_of(p), p.stages
    assert p.dropped == NO_STAGE, p.dropped
    # the V100 stay expert owners in the price (rs keeps them): the same plan priced with them dropped from ``rs`` is not the same number
    assert p.pf2a_ms > 0 and p.gain >= S.MIN_GAIN


def test_b_a_household_cap_is_a_need_on_the_plan_not_a_pool_boundary():
    """Decision 11.11. (PF2b = fester Schichtsplit ueber alle Karten der Form, VRAM-neutral): a cap below what a stage needs no longer takes the card
    out of the chain and no longer refuses the plan -- the card holds its stage, the cap stays the card's LIMIT, and the need over it rides on the plan
    for the episode's booking to ask the Hauptverteiler. (Old Ae5/boot-0512 form: named-out by room.)"""
    S.set_no_stage_cards(NO_STAGE)
    for cap in (0.0, 133.0):
        p = S.plan(ROWS, 0, cap_mib={"3080a": cap})
        assert p.verdict == "stages", (cap, p.verdict, p.reason)
        assert "3080a" in cards_of(p) and "3080b" in cards_of(p), p.stages                     # every card of the form keeps its place
        assert "household cap" not in str(p.dropped) and "3080a" not in p.dropped, p.dropped   # room is no dropping reason anymore
        assert p.limit_mib["3080a"] <= cap + 1e-6 and "3080a" in p.need_mib                    # the cap stands as the LIMIT, the need rides on the plan
        assert "no cut fits" not in p.reason


def test_c_a_cap_that_covers_one_layer_stays_a_cap_and_a_need_on_the_plan():
    """D1 fits-first: a fitting cut EXISTS here (the reviewer's numbers: 2908 <= 3012 vs the unfit 3361 > 3012 on the other split), so the plan
    must take it -- every card within its limit -- and not out-price it with the unfit one."""
    S.set_no_stage_cards(NO_STAGE)
    p = S.plan(ROWS, 0, cap_mib={"3080a": 3012.0})
    assert p.verdict == "stages" and "3080a" in cards_of(p) and "3080a" not in p.dropped
    assert p.limit_mib["3080a"] <= 3012.0                                                      # the cap is still the card's limit (vram())
    assert p.vram_ok and all(p.need_mib[c] <= p.limit_mib[c] + 1e-6 for c in p.limit_mib), (p.need_mib, p.limit_mib)   # fits first, then faster


def test_d_both_3080_caps_stay_needs_the_plan_runs_on_all_cards_of_the_form():
    """Caps of 0 on both 3080s: under decision 11.11. NOTHING is left out for room -- both 3080s hold stages and carry their need; only the SERVICE
    refusals (here: the V100s without a stage service) name cards out."""
    S.set_no_stage_cards(NO_STAGE)
    p = S.plan(ROWS, 0, cap_mib={"3080a": 0.0, "3080b": 0.0})
    assert {"3080a", "3080b"} <= cards_of(p), p.stages
    assert set(p.dropped) == {"v100a", "v100b"}, p.dropped                                     # named-out only for missing stage service
    assert p.verdict == "stages", (p.verdict, p.reason)                                        # the caps ride on the plan as needs, they refuse nothing


def test_e_stage_cards_env_fixes_the_set_the_order_is_still_searched(monkeypatch):
    monkeypatch.setenv(S.STAGE_CARDS_ENV, "5090,3080a,3080b")
    p = S.plan(ROWS, 0)
    assert p.verdict == "stages" and cards_of(p) == {"5090", "3080a", "3080b"} and set(p.dropped) == {"v100a", "v100b"}
    assert all("STAGE_CARDS" in w for w in p.dropped.values())
    for bad in ("3080a,3080b", "5090,5090,3080a", "5090,nope"):
        monkeypatch.setenv(S.STAGE_CARDS_ENV, bad)
        with pytest.raises(ValueError):
            S.plan(ROWS, 0)


def test_f_an_explicit_order_wins_over_the_pool(monkeypatch):
    S.set_no_stage_cards(NO_STAGE)
    p = S.plan(ROWS, 0, order=("5090", "v100a"), require_all=True)   # the caller named it: no silent substitution
    assert p.dropped == {} and (p.verdict == "pf2a" or "v100a" in cards_of(p))


def test_g_refresh_capability_names_the_cards_without_a_stage_service():
    assert Q.refresh_capability([rep(3), rep(4)]) == {"v100a", "v100b"} and dict(S.no_stage_cards()) == {}
    Q.refresh_capability([rep(3, stage=0), rep(4, qsa=0)])
    assert dict(S.no_stage_cards()) == {"v100a": "no stage service (pf2b_stage != 1)"}            # v100b speaks STAGE without QSA: it keeps its (GDN) stage
    Q.refresh_capability([rep(3)])
    assert dict(S.no_stage_cards()) == {"v100b": "no reply"}                                         # a peer that went away
    Q.refresh_capability([])
    assert set(S.no_stage_cards()) == {"v100a", "v100b"}


def test_h_set_no_stage_cards_never_takes_the_host_out_and_says_a_change_once(caplog):
    import logging

    caplog.set_level(logging.INFO, logger=S.__name__)
    S.set_no_stage_cards({"5090": "x", "v100a": "no reply"})
    S.set_no_stage_cards({"v100a": "no reply"})                 # same set: no second line
    assert dict(S.no_stage_cards()) == {"v100a": "no reply"}
    assert sum("STAGE-CARDS no stage on" in r.getMessage() for r in caplog.records) == 1


def test_m1_mutant_a_pool_narrowed_by_caps_again_is_the_old_form(monkeypatch):
    """Danger (the direction the decision 11.11. closes): an implementation that takes a card out of the chain for ROOM again loses that card's
    stage. The pin runs GREEN on the real planner and RED under the old-room-gate mutant (pytest.raises form, as ropecache/paddry do)."""
    S.set_no_stage_cards(NO_STAGE)

    def pinned(p):                                                     # what this suite pins on the shipping planner
        assert {"3080a", "3080b"} <= cards_of(p), p.stages             # every card of the form holds a layer
        assert p.verdict == "stages", (p.verdict, p.reason)            # the short rides on the plan, it refuses nothing

    pr = S.plan(ROWS, 0, cap_mib={"3080a": 0.0})
    pinned(pr)                                                         # the real planner: green

    CAPS = {"3080a": 0.0}        # the household's figures for this episode, as the OLD Ae5 pool gate read them

    real = S.stage_pool

    def narrowed(rs, *, width, prefix_end, requests, episode_tokens, fam, cap_mib=None):   # MUTANT: the old Ae5 room gate in the pool
        pool, dropped = real(rs, width=width, prefix_end=prefix_end, requests=requests, episode_tokens=episode_tokens, fam=fam, cap_mib=cap_mib)
        for c in list(pool):
            need, *_rest = S.vram([S.Stage(c, 0, 1, 0)], width, prefix_end, requests, fam, rs, 2, episode_tokens=int(episode_tokens), cap_mib={})
            if float(CAPS.get(c, need.get(c, 0.0))) + 1e-6 < float(need.get(c, 0.0)):
                pool.remove(c)
                dropped[c] = "mutant: narrowed by caps again"
        return pool, dropped

    monkeypatch.setattr(S, "stage_pool", narrowed)
    pm = S.plan(ROWS, 0, cap_mib={"3080a": 0.0})
    assert pm.verdict == "stages"                                      # the mutant keeps a stages verdict ...
    with pytest.raises(AssertionError):
        pinned(pm)                                                     # ... but its chain lost 3080a to room: the pin goes red under it


def test_m2_mutant_refresh_that_does_not_name_the_no_stage_cards_leaves_the_v100_in_the_chain(monkeypatch):
    """Danger: the household is asked for a V100 stage that exec refuses afterwards (``v100 peer without stage``)."""
    monkeypatch.setattr(S, "set_no_stage_cards", lambda cards: S.no_stage_cards())
    monkeypatch.setattr(S, "_v100_free", lambda card: (9000.0, "nvml"))        # measured (vramask-1110): a V100 without a figure is out of the chain anyway; this mutant is about the stage service
    Q.refresh_capability([])
    p = S.plan(ROWS, 0)
    assert cards_of(p) & {"v100a", "v100b"}                        # the mutant's plan names a V100 stage; with the real hook it never does (test_a / test_g)


def test_d1_the_fitting_cut_wins_over_the_faster_unfit_one():
    """D1 (review to 787a436596): with the cap 3012 on 3080a there is a fitting split (reviewer: need 2908 <= 3012) and a faster unfit one
    (need ~3361 > 3012). Selection ranks FITS FIRST, THEN WALL -- the fitting plan wins."""
    S.set_no_stage_cards(NO_STAGE)
    p = S.plan([16384] * 4, 32768, widths=(4096,), cap_mib={"3080a": 3012.0})
    assert p.verdict == "stages", p.reason
    assert p.vram_ok and all(p.need_mib[c] <= p.limit_mib[c] + 1e-6 for c in p.need_mib), (p.need_mib, p.limit_mib)


def test_d2_reprice_end_keeps_the_plan_and_names_the_short():
    """D2 (review): reprice_end no longer refuses -- it hands back the re-priced PLAN with its figures (vram_ok False when need is over
    limit at the actual end) and names the short in the reason; the booking decides it at the Hauptverteiler."""
    S.set_no_stage_cards(NO_STAGE)
    caps = {"3080a": 1.0, "3080b": 1.0, "v100a": 1.0, "v100b": 1.0}     # no card can hold even a layer: no fitting cut exists at all
    p = S.plan([13440] * 3, 0, widths=(4096,), cap_mib=caps)
    assert p.verdict == "stages" and p.vram_ok is False, (p.verdict, p.reason)          # the short rides on the plan, it refuses nothing
    assert all(p.need_mib[c] > p.limit_mib[c] for c in p.need_mib if c in caps), p.need_mib
    end = int(p.tokens) + 20000
    q, why = S.reprice_end(p, end, requests=1, cap_mib=caps)
    assert q is not None and q.end_repriced == end, (q, why)                            # not None: the plan stays
    assert q.vram_ok is False and why, (q.vram_ok, why)                                 # the short is re-priced and named, never silent
