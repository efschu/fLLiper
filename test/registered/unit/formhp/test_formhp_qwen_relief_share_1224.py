# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PFRELIEF-SHARE: how many experts of a layer a partner card takes over is turned in the running server, up to what its block was made for at the start.

One layer with more relieved experts than the two 3080s have slots for keeps the faster V100 in the whole pass (391 wide passes: 58 ms the mean, 152 from 100 000 tokens on). A start that makes the
block for 96 a card instead of 72 needs no new booking: it lies in the post of the cold ring the Qwen's 3080s do not build.

The real host and three partner cards of the test beside it (WP11 rig): every pass's sum is the unrelieved one, bit for bit, while the switch turns between the passes."""
from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest
import torch

import test_formhp_qwen_relief_wavefront_1223 as q9
import test_formhp_qwen_sit_out_part_1223 as S
from flliper.srt.layers.moe import formhp_pf_relief as pr
from flliper.test.ci.ci_register import register_cpu_ci
from test_formhp_qwen_sit_out_part_1223 import rigs  # noqa: F401 -- the fixture

register_cpu_ci(est_time=40, suite="stage-a-test-cpu")
FAST, SLOW, L = S.FAST, S.SLOW, S.L
FIVE = S.COUNTS[S.T_FAST] + S.COUNTS[S.T_SLOW]                    # the relieved experts a layer


def test_more_places_and_both_sit_out_fewer_and_only_the_slow_one(rigs, monkeypatch):  # noqa: F811
    """an / aus / an in one run, as on the device: 8 places at the start, 4 of them used, then all, then 4 again."""
    monkeypatch.setenv(pr.ENV_SIT_OUT_COLD, "0")
    T, cuts = 40, [16]
    toy, x, want = S._reference(rigs, T)
    r = rigs(slots=8)
    seen = []
    for share in ("4", None, "4", "0", "6"):
        if share is None:
            monkeypatch.delenv(pr.ENV_SHARE)
        else:
            monkeypatch.setenv(pr.ENV_SHARE, share)
        r.looked[FAST].clear()
        assert torch.equal(q9._wave(r, toy, x, cuts), want) and not r.errors, share
        seen.append(r.rl.promised(r.rl._pass[0]))
        assert (not r.looked[FAST]) == (FAST in seen[-1]) and not r.looked[SLOW]
        assert max(len(r.rl._plan(l, True).owners) for l in range(L)) <= {"4": 4, "6": 6}.get(share, 8)
    assert seen == [(SLOW,), (FAST, SLOW), (SLOW,), (FAST, SLOW), (FAST, SLOW)]


def test_the_plans_are_made_anew_at_a_turn_and_only_there(rigs, monkeypatch):  # noqa: F811
    r = rigs(slots=8)
    made = []
    real = pr.redirect_expert
    monkeypatch.setattr(pr, "redirect_expert", lambda *a: made.append(1) or real(*a))
    n = []
    for share in ("8", "8", "3", "3", "8"):
        monkeypatch.setenv(pr.ENV_SHARE, share)
        r.rl.refresh_ring()
        assert all(len(r.rl._plan(l, False).experts) == min(FIVE, int(share)) and r.rl._plan(l, False).over == max(0, FIVE - int(share)) for l in range(L))
        n.append(len(made))
    assert n[0] == n[1] < n[2] == n[3] < n[4]


def test_what_passes_took_with_another_share_is_forgotten(rigs, monkeypatch):  # noqa: F811
    """FORMHP-RELIEF-PRICE goes by the last passes; a turned share makes them another machine's."""
    r = rigs(slots=8)
    monkeypatch.setenv(pr.ENV_SHARE, "8")
    r.rl._switches(False)
    r.rl.limits[True][1].note("all", 4096, 0, 700.0, 0)
    r.rl._switches(False)
    assert len(r.rl.limits[True][1].seen) == 1
    monkeypatch.setenv(pr.ENV_SHARE, "4")
    r.rl._switches(False)
    assert not r.rl.limits[True][1].seen


def test_never_more_than_the_block_was_made_for(rigs, monkeypatch):  # noqa: F811
    r = rigs(slots=8)
    monkeypatch.setenv(pr.ENV_SHARE, "5")
    assert r.rl._each() == 5 and r.rl.table.peer_slots == 8
    monkeypatch.setenv(pr.ENV_SHARE, "50")
    assert r.rl._each() == 8


@pytest.mark.parametrize("asked, share, block", [(None, 72, 144), ("72", 72, 144), ("84", 84, 168), ("96", 96, 192), ("200", 96, 192), ("40", 40, 80)])
def test_the_block_lies_in_the_post_the_plan_books(monkeypatch, asked, share, block):
    """Qwen's 3080s: a cold ring of 192 experts is booked and not built (506 MiB of each card, formhp_plan.peer_cold_ring_mib)."""
    from flliper.srt import formhp_plan as fp

    monkeypatch.setattr(fp, "peer_post_books_cold_ring", lambda: True)
    monkeypatch.delenv(pr.ENV_PEER_SLOTS, raising=False)
    if asked is not None:
        monkeypatch.setenv(pr.ENV_PEER_SLOTS, asked)
    assert pr.post_slots() == 192 and pr.share_slots() == share and pr.block_slots(cold_built=False) == block <= pr.post_slots()
    eb = fp.expert_layer_bytes()
    assert block * eb <= fp.peer_cold_ring_mib() * (1 << 20) + 1
    assert pr.block_slots(cold_built=True) == pr.peer_slots()                     # a card that builds its cold ring: one share, as ever


def test_a_model_without_that_post_is_as_before(monkeypatch):
    from flliper.srt import formhp_plan as fp

    monkeypatch.setattr(fp, "peer_post_books_cold_ring", lambda: False)
    monkeypatch.setenv(pr.ENV_PEER_SLOTS, "130")
    assert pr.share_slots() == pr.block_slots(cold_built=False) == 130            # (Mistral: the block has a post of its own, sized by this number)


def test_the_switch_reaches_the_running_server():
    from flliper.srt import formhp_pf2b_switches as sw

    assert pr.ENV_SHARE in sw.NAMES and pr.share_now(96, {}) == pr.share_now(96, {pr.ENV_SHARE: "0"}) == pr.share_now(96, {pr.ENV_SHARE: "x"}) == 96 and pr.share_now(96, {pr.ENV_SHARE: "72"}) == 72
