# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1225 (FORMHP-PARTNER-LEND), the plan: which rows of the partner cards are lent, what the boot puts there (nobody), and the books of a card whose staging lies in its arena."""

import os
import sys
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pytest

from flliper.srt import formhp_construct as FC
from flliper.srt import formhp_partner_lend as PL
from flliper.srt import formhp_plan as FP
from flliper.srt import formhp_vram_ledger as VL
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.srt.layers.moe import formhp_v100_experts_exl3 as VX
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

RINGS = {False: (3, 2), True: (3, 3)}


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in (PL.ENV, PL.ENV_RING, "FLLIPER_FORMHP_PEER_COLD_WAVE", "FLLIPER_FORMHP_COLD_STREAM_WAVE"):
        monkeypatch.delenv(k, raising=False)


def test_the_tails_lie_where_a_card_holds_most_and_no_two_cards_take_the_same_layer(monkeypatch):
    monkeypatch.setattr(PL, "_v100_takes_rows", lambda d: True)
    have = {1: [30, 30, 29, 28, 9, 8, 7], 2: [30, 30, 29, 28, 9, 8, 7], 4: [20, 21, 22, 19, 18, 17, 4]}
    out, line = PL.plan_tails({1: False, 2: False, 4: True}, have, ring=RINGS)
    assert out == {1: [4, 4, 0, 0, 0, 0, 0], 2: [0, 0, 4, 4, 0, 0, 0], 4: [0, 0, 4, 0, 4, 4, 0]}      # (the V100 has three buffers; layers 4 and 5 are nobody's yet, then its fullest)
    assert "tier 1: 2 x 4 rows (layers 0, 1), a ring of 3" in line and "tier 4: 3 x 4 rows" in line
    # a card keeps an expert in every layer it lends from; too small a card lends nothing, the others all the same
    out, line = PL.plan_tails({1: False, 2: False}, {1: [4, 4, 4], 2: [5, 5, 4]}, ring=RINGS)
    assert out == {2: [4, 4, 0]} and "tier 1: no 2 layers with more than 4 experts" in line
    monkeypatch.setattr(PL, "_v100_takes_rows", lambda d: False)
    assert PL.plan_tails({1: False, 4: True}, have, ring=RINGS)[0].keys() == {1}                        # a V100 that is born without free rows
    assert PL.plan_tails({1: False}, have, ring={False: (0, 2)})[0] == {}


def test_the_ring_is_the_hosts_wave_and_never_more_than_the_cards_own(monkeypatch):
    monkeypatch.setattr(PC, "host_wave", lambda: 32)
    monkeypatch.setattr(PC, "peer_wave", lambda: 64)
    monkeypatch.setattr(PC, "peer_ring_blobs", lambda: 2)
    assert PL.rings() == {False: (32, 2), True: (min(32, VX.COLD_WAVE), 3)}
    monkeypatch.setenv(PL.ENV_RING, "peer:38,v100:12")
    assert PL.rings() == {False: (38, 2), True: (12, 3)}
    monkeypatch.setenv(PL.ENV_RING, "peer:400,v100:x")
    assert PL.rings() == {False: (64, 2), True: (VX.COLD_WAVE, 3)}
    # a V100 stages as many as its lent rows are made for, not 16 at the most; without the lend 16, they would be free memory
    monkeypatch.setenv(PL.ENV_RING, "peer:48,v100:24")
    assert PL.rings() == {False: (48, 2), True: (24, 3)} and VX.cold_wave() == 24
    monkeypatch.setenv(PL.ENV_RING, "peer:48,v100:400")
    assert PL.rings()[True] == (64, 3)
    monkeypatch.setenv(PL.ENV_RING, "peer:48,v100:24")
    monkeypatch.setenv(PL.ENV, "0")
    assert VX.cold_wave() == VX.COLD_WAVE == 16


def test_it_says_why_there_is_none(monkeypatch):
    from flliper.srt import formhp_expert_format as EF

    monkeypatch.setattr(EF, "current", lambda: NS(name="exl3"))
    monkeypatch.setattr(PC, "peer_cold_enabled", lambda: True)
    assert PL.why_none() == ""
    monkeypatch.setattr(PC, "peer_cold_enabled", lambda: False)
    assert "PEER_COLD=0" in PL.why_none()
    monkeypatch.setattr(EF, "current", lambda: NS(name="nvfp4"))
    assert "is not the arena's row" in PL.why_none()
    monkeypatch.setenv(PL.ENV, "0")
    assert PL.why_none() == PL.ENV + "=0"


def _boot(tmp_path, monkeypatch, lend):
    """4 layers of 64 experts; the cards buy 10 / 20 / 16 rows a layer, a buffer row of them each."""
    from test_formhp_construct_wp11b import tiny_inputs

    monkeypatch.setattr(FC, "plan_buffer_rows", lambda inputs, cards: (1, "the buffer swap attaches (test)"))
    monkeypatch.setattr(PL, "why_none", lambda model_dir="": "" if lend else PL.ENV + "=0")
    monkeypatch.setattr(PL, "rings", lambda: RINGS)
    inp = tiny_inputs(tmp_path, experts=64, caps=(10 * 256, 20 * 256, 16 * 256))
    real = FC._layer_slot_plan
    bought = {TIER_HOST: np.array([10] * 4), TIER_PEER1: np.array([24, 20, 18, 18]), TIER_PEER2: np.array([18, 18, 16, 12])}

    def per_layer(*a, **kw):
        import dataclasses

        lp, note = real(*a, **kw)
        return dataclasses.replace(lp, counts={**{t: v.copy() for t, v in bought.items()}, TIER_CPU: 64 - sum(bought.values())}, source="test: per layer"), note

    monkeypatch.setattr(FC, "_layer_slot_plan", per_layer)
    return FC.solve_boot_plan(inp), bought


def test_the_boot_puts_nobody_into_the_lent_rows_and_the_arenas_stay_what_was_bought(tmp_path, monkeypatch):
    before, bought = _boot(tmp_path, monkeypatch, False)
    boot, _ = _boot(tmp_path, monkeypatch, True)
    assert before.lent_rows == {} and any(PL.MARK + " none: " + PL.ENV + "=0" in ln for ln in FC.plan_lines(before))
    assert boot.lent_rows == {TIER_PEER1: [4, 4, 0, 0], TIER_PEER2: [0, 0, 4, 4]}
    for role, t in (("host", TIER_HOST), ("peer1", TIER_PEER1), ("peer2", TIER_PEER2)):
        for l in range(4):
            lent = boot.lent_rows.get(t, [0] * 4)[l]
            assert boot.rows_of(role, l) == before.rows_of(role, l) == int(bought[t][l])
            assert boot.slots_of(role, l) == before.slots_of(role, l) - lent and boot.buffer_rows_of(role, l) == 1 + lent
            assert sorted(boot.tables.slot_of[l][boot.tables.tier_of[l] == t].tolist()) == list(range(boot.slots_of(role, l)))      # the lent rows are the last ones, behind the buffer row
    assert [int(x) for x in boot.tables.layer_counts(TIER_CPU)] == [int(x) + 4 for x in before.tables.layer_counts(TIER_CPU)]
    assert boot.expert_bytes_of("peer1") == before.expert_bytes_of("peer1")
    line = next(ln for ln in FC.plan_lines(boot) if PL.MARK in ln)
    assert "16 rows of the partner cards hold no expert at the boot" in line and "tier 1: 2 x 4 rows (layers 0, 1)" in line
    buf = next(ln for ln in FC.plan_lines(boot) if "buffer rows: 1 per card and layer" in ln)
    assert "peer1 4 rows" in buf and "peer2 4 rows" in buf                                       # (the buffer rows' line counts the buffer rows)
    # the host by its driver's book and a card by its own arena read the same rows; a card with another arena lends nothing
    rows = {t: boot.arena_rows[t] for t in boot.lent_rows}
    want = {TIER_PEER1: {0: (20, 4), 1: (16, 4)}, TIER_PEER2: {2: (12, 4), 3: (8, 4)}}
    assert PL.tails_of(boot, lambda t, l: rows[t][l]) == want and PL.tails_of(boot, lambda t, l: rows[t][l], only=TIER_PEER2) == {TIER_PEER2: want[TIER_PEER2]}
    assert PL.tails_of(boot, lambda t, l: rows[t][l] - (t == TIER_PEER1)) == {TIER_PEER2: want[TIER_PEER2]}
    assert PL.tails_of(before, lambda t, l: 0) == {} == PL.tails_of(NS(), lambda t, l: 0)


def test_a_start_without_a_heat_record_lends_too(tmp_path, monkeypatch):
    """The first start of a model buys the same rows on every layer. Its prompts stage like any other's: without lent rows the experts hold the memory the staging looks for (241 MiB over the book on a 3080, 265 on
    a V100)."""
    from test_formhp_construct_wp11b import tiny_inputs

    monkeypatch.setattr(FC, "plan_buffer_rows", lambda inputs, cards: (1, "the buffer swap attaches (test)"))
    monkeypatch.setattr(PL, "rings", lambda: RINGS)
    monkeypatch.setenv(FP.PEER_SIDE_ENV, "peer:0,v100:-334")
    got = {}
    for lend in (False, True):
        monkeypatch.setattr(PL, "why_none", lambda model_dir="", lend=lend: "" if lend else "nothing to lend (test)")
        got[lend] = FC.solve_boot_plan(tiny_inputs(tmp_path, experts=64, caps=(4 * 10 * 256, 4 * 20 * 256, 4 * 16 * 256)))
    before, boot = got[False], got[True]
    assert boot.layer_plan.is_uniform and before.tables.uniform and before.lent_rows == {}
    assert boot.lent_rows == {TIER_PEER1: [4, 4, 0, 0], TIER_PEER2: [0, 0, 4, 4]}
    for role, t in (("host", TIER_HOST), ("peer1", TIER_PEER1), ("peer2", TIER_PEER2)):
        assert boot.arena_rows[t] == before.arena_rows[t] and boot.expert_bytes_of(role) == before.expert_bytes_of(role)            # not a byte more of the card
        for l in range(4):
            lent = boot.lent_rows.get(t, [0] * 4)[l]
            assert boot.slots_of(role, l) == before.slots_of(role, l) - lent and boot.buffer_rows_of(role, l) == 1 + lent
            assert sorted(boot.tables.slot_of[l][boot.tables.tier_of[l] == t].tolist()) == list(range(boot.slots_of(role, l)))
    assert [int(x) for x in boot.tables.layer_counts(TIER_CPU)] == [int(x) + 4 for x in before.tables.layer_counts(TIER_CPU)]
    said = {k: "".join(ln for ln in FC.plan_lines(b) if PL.MARK in ln) for k, b in got.items()}
    assert "16 rows of the partner cards hold no expert at the boot" in said[True] and "WRONG START VALUES" not in said[True]
    assert "none: nothing to lend (test)" in said[False] and "tier 1, 2, which lend none" in said[False]


def test_the_host_lends_what_its_driver_has(tmp_path, monkeypatch):
    boot, _ = _boot(tmp_path, monkeypatch, True)
    monkeypatch.setitem(PL._ST, "lend", None)
    drv = NS(_cap=lambda l, t: boot.arena_rows[t][l], seat_of_tier={TIER_PEER1: 0, TIER_PEER2: 1})
    got = PL.install(drv, boot)
    assert got is PL.installed() and got.cells == [(TIER_PEER1, 0), (TIER_PEER2, 2), (TIER_PEER1, 1), (TIER_PEER2, 3)]      # the cards take turns
    assert PL.reserved()[(TIER_PEER1, 0)] == {20, 21, 22, 23} and got._mib(TIER_PEER1, "ST_PV_LENT_N") == -1
    assert PL.install(NS(_cap=lambda l, t: 0, seat_of_tier={}), boot) is None and PL.reserved() == {} and PL.tick(False, int, True) is None and PL.before_prefill(4096, lambda: None) is None


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- the card's posts
def test_the_measured_post_may_give_back_what_the_runtime_posts_hold_too_much(monkeypatch):
    """The staging lies in the arena: the measured remainder falls below zero, the experts get it."""
    from test_formhp_peer_side_1225 import _cards

    monkeypatch.setenv(FP.PEER_SIDE_ENV, "peer:-587,v100:-61")
    assert (FP.peer_side_measured_mib("peer"), FP.peer_side_measured_mib("v100"), FP.peer_side_measured_mib("host")) == (-587, -61, None)
    new = _cards(monkeypatch, "peer:-587,v100:-61")
    assert new[1] == {FP.PEER_SIDE_MEASURED_ITEM: -587} and new[2] == {FP.PEER_SIDE_MEASURED_ITEM: -61, FP.V100_STATION_ITEM: 46}      # (the landing area is no part of what was measured)


def test_a_start_with_the_lends_posts_and_without_its_rows_is_named(tmp_path, monkeypatch):
    """The two start values belong together: with the posts of a lend and no lent rows the experts have the memory a prefill stages in."""
    monkeypatch.delenv(FP.PEER_SIDE_ENV, raising=False)
    assert "WRONG START VALUES" not in "".join(FC.plan_lines(_boot(tmp_path, monkeypatch, False)[0]))
    monkeypatch.setenv(FP.PEER_SIDE_ENV, "peer:-587,v100:-61")
    assert "WRONG START VALUES" not in "".join(FC.plan_lines(_boot(tmp_path, monkeypatch, True)[0]))
    line = next(ln for ln in FC.plan_lines(_boot(tmp_path, monkeypatch, False)[0]) if "WRONG START VALUES" in ln)
    assert PL.MARK + " none: " + PL.ENV + "=0" in line and "tier 1, 2" in line
    kinds = {1: False, 2: False, 4: True, 5: True}
    assert "tier 4, 5," in PL.bare_posts(kinds, {1: [], 2: []}) and "tier 2," in PL.bare_posts(kinds, {1: [], 4: [], 5: []}) and PL.bare_posts(kinds, dict.fromkeys(kinds, [])) == ""
    monkeypatch.setenv(FP.PEER_SIDE_ENV, "peer:30,v100:343")
    assert PL.bare_posts(kinds, {}) == ""


def test_with_the_lend_switched_off_a_card_books_its_staging(monkeypatch):
    """A post measured beside lent rows (nothing or less beyond the runtime posts) holds no staging: without the lend the same bytes are booked, now as free memory."""
    from flliper.srt import formhp_expert_format as EF
    from test_formhp_peer_side_1225 import _cards

    row = 11 * 2**20
    monkeypatch.setattr(FP, "expert_layer_bytes", lambda *a, **kw: row)
    monkeypatch.setattr(EF, "current", lambda: NS(name="exl3"))
    monkeypatch.setattr(PC, "peer_cold_enabled", lambda: True)
    monkeypatch.setattr(PL, "rings", lambda: {False: (36, 2), True: (16, 3)})
    values, item = "peer:0,v100:-334", FP.PEER_SIDE_MEASURED_ITEM
    assert _cards(monkeypatch, values)[1:] == [{item: 0}, {item: -334}]
    monkeypatch.setenv(PL.ENV, "0")
    assert _cards(monkeypatch, values)[1:] == [{item: 0, PL.STAGE_ITEM: 2 * 37 * 11}, {item: -334, PL.STAGE_ITEM: 3 * 17 * 11}]
    assert _cards(monkeypatch, "peer:30,v100:343")[1:] == [{item: 30}, {item: 343}]                       # measured with the staging in it
    assert PL.bare_posts({1: False, 4: True}, {}) == ""                                                   # (booked: nothing to warn of)
    assert VL._TERM_PHASE[PL.STAGE_ITEM] == "serve"
    monkeypatch.setattr(PC, "peer_cold_enabled", lambda: False)
    assert PL.STAGE_ITEM not in _cards(monkeypatch, values)[1]                                            # nobody stages
    monkeypatch.setattr(PC, "peer_cold_enabled", lambda: True)
    monkeypatch.setattr(EF, "current", lambda: NS(name="nvfp4"))
    assert PL.STAGE_ITEM not in _cards(monkeypatch, values)[1]


@pytest.mark.parametrize("mib,phase", [(-587, "capture"), (30, "serve")])
def test_it_is_taken_back_when_the_posts_it_stands_against_are_booked(mib, phase):
    """MUTANT (booked at "serve"): between the capture and the first prefill the book holds 587 MiB more than the card has."""
    plan = NS(card_terms=[{}, {FP.PEER_SIDE_MEASURED_ITEM: mib / 1024.0}], posts=None, expert_layers=[0, 10], slots=[0, 0], cards=[],
              geometry=NS(expert_layer_bytes=1 << 20, num_layers=1, uniform_bytes=True), expert_bytes=None)
    e = {x.name: x for x in VL.entries_for_card(NS(plan=plan, inputs=None), 1)}
    assert e[FP.PEER_SIDE_MEASURED_ITEM].phase == phase and e[FP.PEER_SIDE_MEASURED_ITEM].mib == pytest.approx(mib) and e["experts"].mib == 10


def test_the_switches_of_a_running_server_are_in_the_file(monkeypatch):
    from flliper.srt import formhp_pf2b_switches as SW

    assert PL.ENV_FILL in SW.NAMES and PL.ENV_ROWS in SW.NAMES and PL.ENV_RING in SW.NAMES and PL.ENV not in SW.NAMES
    monkeypatch.delenv(PL.ENV_FILL, raising=False)
    monkeypatch.delenv(PL.ENV_ROWS, raising=False)
    assert PL.on() and PL.fill_on() and PL.from_rows() == PL.FROM_ROWS == 400
    monkeypatch.setenv(PL.ENV_FILL, "0")
    monkeypatch.setenv(PL.ENV_ROWS, "x")
    assert not PL.fill_on() and PL.from_rows() == 400
