# SPDX-License-Identifier: Apache-2.0
"""armskip x S5a host (10.11.): a broadcast ARM whose owner set leaves this card out is ACKED without a build -- in the shared stage service, for EVERY card.

``formhp_pf2b_order.arm_not_for(order, rank, lent_episode)`` is True exactly when the decoded ARM names owners (the owner cell is set) and the rank
is not one of them, NO segment of the order belongs to the rank, and no LEND of this episode stands. Empty owners (no owner cell) = every seat:
False; unreadable input: False (never an ack of what was not understood). Tests (b) / (c) cover the SERVICE side (handler of WorkerStageService --
the same code path on a 3080 as on every card, no V100 reference); they wait for the OP_ARM hunk in formhp_pf2b_stagesvc.handler (B1 first)."""

from __future__ import annotations

import types

import pytest
import torch

from flliper.srt import formhp_pf2b_order as OR
from flliper.srt import formhp_pf2b_stagesvc as SV
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _decoded(owners, plan=(("5090", 0, 20), ("3080a", 20, 48)), episode=5):
    """The ARM of ``episode`` as the service sees it: order_from_plan -> arm_cells -> decode (the payload the handler gets)."""
    order = OR.order_from_plan(list(plan), 16, 2, episode=episode, owners=owners)
    return OR.decode(OR.arm_cells(order), OR.job_word(OR.OP_ARM, episode))[2]


# -- (a) the pure predicate ---------------------------------------------------------------------------------------------------------------

def test_arm_not_for_skips_a_foreign_rank():
    # owners (0,1,2), rank 3 owns nothing and names no segment, no LEND: armskip
    assert OR.arm_not_for(_decoded((0, 1, 2)), 3, None) is True


def test_arm_not_for_is_false_for_an_owner():
    assert OR.arm_not_for(_decoded((0, 1, 2, 3)), 3, None) is False


def test_arm_not_for_is_false_without_an_owner_cell():
    # no owner cell = every seat of the geometry (the rule as before)
    assert OR.arm_not_for(_decoded(()), 3, None) is False


def test_arm_not_for_is_false_with_a_lent_region():
    # a LEND of THIS episode stands (lent_episode == the order's episode 5): the seat holds a region, it builds
    assert OR.arm_not_for(_decoded((0, 1, 2)), 3, 5) is False


def test_arm_not_for_is_false_when_a_segment_names_the_rank():
    # the plan's SECOND segment runs on v100a (board rank 3): the seat has a segment although the owner cell leaves it out
    order = _decoded((0, 1, 2), plan=(("5090", 0, 20), ("v100a", 20, 48)))
    assert OR.arm_not_for(order, 3, None) is False


def test_arm_not_for_never_acks_the_unreadable():
    assert OR.arm_not_for(None, 3, None) is False
    assert OR.arm_not_for(7, 3, None) is False


# -- (b) the service: handler acks a foreign ARM without a build (every card, the 3080 likewise) --------------------------------------------

def _service_with(rank, calls):
    def build(order, svc):
        calls.append(order)
        return types.SimpleNamespace(sender=None, host_layers=[], sender_layers={})

    rt = types.SimpleNamespace(device=torch.device("cpu"), exchange=types.SimpleNamespace(rank=rank, geometry=None))
    svc = SV.WorkerStageService(rt, rank=rank, build=build)
    svc.arm_async = False                      # the synchronous path: handler answers with the build's outcome (as in test_formhp_pf2b_stagesvc_1109)
    return svc


def test_service_acks_foreign_arm_without_build():
    calls: list = []
    svc = _service_with(3, calls)
    why = svc.handler(OR.OP_ARM, 5, _decoded((0, 1, 2)))
    assert why is None                         # acked (None = ack in the handler contract)
    assert calls == []                         # the builder was NOT called


def test_service_builds_for_an_owner_rank():
    order = _decoded((0, 1, 2, 3))
    calls: list = []
    svc = _service_with(3, calls)
    why = svc.handler(OR.OP_ARM, 5, order)
    assert calls == [order]                    # rank 3 is an owner: the ARM builds as before
    assert why is None


# -- (c) MUTANTE: predicate always False -> the foreign ARM is no longer acked without a build ---------------------------------------------

def test_mutant_predicate_false_breaks_the_armskip(monkeypatch):
    monkeypatch.setattr(OR, "arm_not_for", lambda *a, **k: False)
    with pytest.raises(AssertionError):
        calls: list = []
        svc = _service_with(3, calls)
        why = svc.handler(OR.OP_ARM, 5, _decoded((0, 1, 2)))
        assert why is None
        assert calls == []                     # with the mutant the builder runs despite the foreign ARM -> the check goes red
