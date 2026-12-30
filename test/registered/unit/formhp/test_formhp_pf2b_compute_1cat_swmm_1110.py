# SPDX-License-Identifier: Apache-2.0
"""S5a x pf2bswmm (10.11., planner reconciliation): the V100 seat and the episode's OWNER SET (desk/formhp-pf2bswmm-1110 @ 2518568e3).

The planner's rule: an owner / sender of a stage episode is every TP rank plus the seats whose handshake carries ``pf2b_owner`` = 1; the host decides alone
and hands the set to every other rank in the ARM's owner cell (``formhp_pf2b_order._H_OWN``), which the shared decoder and ``EPR.apply_order_owners`` read.

  (1) a V100 peer WITH its stage service reports ``pf2b_owner`` = 1 (the field every card uses, formhp_pf2b_boot.OWNER_FLAG) -> ``episode_owner_ranks`` makes
      it an owner of the episode; WITHOUT the service (switched off / failed) it reports 0 -> excluded, and as long as its tier holds experts the episode
      refuses BY NAME ("owner coverage");
  (2) the seat's region config (``install_config``) carries the FULL geometry, so the ARM's owner cell cuts the seat's geometry exactly as it does on a 3080
      (``apply_order_owners``): owners (0,1,2,3) -> the V100 is in the episode's geometry, (0,1,2) -> it is not;
  (3) the field name and the semantics are the one of formhp_pf2b_compute_1cat.owner_capability (1 only with a running service, an expert tier, the stream ops).

Skipped on a tree without the pf2bswmm branch (it is merged for 7xc5b)."""

from __future__ import annotations

import dataclasses
import types

import numpy as np
import pytest
import torch

from flliper.srt import formhp_devorder as DO
from flliper.srt import formhp_pf2b_boot as B
from flliper.srt import formhp_pf2b_compute_1cat as C1
from flliper.srt import formhp_pf2b_epreg as EPR
from flliper.srt import formhp_pf2b_order as OR
from flliper.srt import formhp_pf2b_stagesvc as SV
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

if not hasattr(B, "episode_owner_ranks"):
    pytest.skip("the pf2bswmm owner-set rule (formhp_pf2b_boot.episode_owner_ranks) is not in this tree", allow_module_level=True)

from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry  # noqa: E402


def _base():
    return FormhpExchangeGeometry(host_rank=0, peers=(1, 2, 3, 4), hidden_size=2560, top_k=10, dtype_bytes=2, max_decode_rows=8,
                                  prefill_sub_chunk_rows=2048, buffer_depth=2, layers_per_round=48, window_bytes=256 << 20,
                                  prefill_partial_bytes=2, decode_partial_bytes=2, partial_slot_bytes=2)


class _Map:
    def __init__(self, tier_of):
        self._t = np.asarray(tier_of)

    def host_tables(self):
        return self._t, self._t


def _peer_reply(monkeypatch, rank, with_service):
    """The handshake reply of a V100 peer after ``_start_stage`` (the real function, a stub peer, the service faked)."""
    from flliper.srt.layers.moe import formhp_v100_peer as vp

    svc = types.SimpleNamespace(rt=types.SimpleNamespace(device=torch.device("cpu")), _end2_ready=lambda: False, reply_info=lambda: {})
    monkeypatch.setattr(DO, "available", lambda kind="cuda": True)
    monkeypatch.setattr(SV, "install_seat", (lambda **kw: svc) if with_service else (lambda **kw: None))
    p = types.SimpleNamespace(rank=rank, dev=torch.device("cpu"), bdf="0000:41:00.0", reply={}, request_quiet=lambda r: None, g=_base(),
                              _partial=lambda *a: torch.zeros(1))
    vp.V100Peer._start_stage(p, dataclasses.asdict(_base()))
    C1.set_expert_tier(None)
    return dict(p.reply, rank=rank)


def test_the_field_is_the_planners_and_a_v100_joins_the_episode_only_with_its_service(monkeypatch):
    assert C1.OWNER_FIELD == B.OWNER_FLAG == "pf2b_owner"
    full = B.all_owner_geometry(_base())
    with_svc = [_peer_reply(monkeypatch, 3, True), _peer_reply(monkeypatch, 4, True)]
    without = [_peer_reply(monkeypatch, 3, False), _peer_reply(monkeypatch, 4, False)]
    assert [r["pf2b_owner"] for r in with_svc] == [1, 1] and [r["pf2b_owner"] for r in without] == [0, 0]
    owners, excluded = B.episode_owner_ranks(full, 3, with_svc)
    assert owners == (0, 1, 2, 3, 4) and excluded == ()                       # no V100 rule: the seats say it themselves
    owners0, excluded0 = B.episode_owner_ranks(full, 3, without)
    assert owners0 == (0, 1, 2) and excluded0 == (3, 4)
    # a V100 seat whose tier holds experts and that serves no owner service: the episode refuses by name
    from flliper.srt.formhp_placement import peer_tier

    tiers = np.array([[0, 1, 2, 0, 1, 2, 0, 1]])
    tiers[0, 3] = peer_tier(2)                                                # one expert on v100a's tier (peers (1, 2, 3, 4): index 2 = rank 3)
    why = B.uncovered_experts(B.restrict_owners(full, owners0), _Map(tiers))
    assert why and why.startswith("owner coverage") and "rank 3 holds 1 experts" in why and "pf2b_owner" in why, why
    assert B.uncovered_experts(B.restrict_owners(full, owners), _Map(tiers)) is None   # with the service: covered, the episode runs


def test_the_seat_config_carries_the_full_geometry_so_the_arm_owner_cell_cuts_it_like_a_3080s(monkeypatch):
    B.reset_for_tests()
    try:
        cfg = B.install_config(rank=3, tp_world=3, host_rank=0, geometry=_base(), device=None, bdfs={3: "0000:41:00.0"})
        assert cfg.ms_full is not None, "the seat config has no full geometry: apply_order_owners cannot cut it (the V100 would plan with every seat)"
        o_in = OR.order_from_plan([("5090", 0, 20), ("3080a", 20, 48)], 16, 2, episode=5, owners=(0, 1, 2, 3))
        o_out = OR.order_from_plan([("5090", 0, 20), ("3080a", 20, 48)], 16, 2, episode=5, owners=(0, 1, 2))
        # the shared decoder understands the owner cell (the V100 process decodes with the same module)
        _op, _ep, dec = OR.decode(OR.arm_cells(o_in), OR.job_word(OR.OP_ARM, 5))
        assert dec.owners == (0, 1, 2, 3)
        EPR.apply_order_owners(cfg, o_in)
        assert cfg.ms.owners == (0, 1, 2, 3)                                   # the V100 is in the episode's geometry
        EPR.apply_order_owners(cfg, o_out)
        assert cfg.ms.owners == (0, 1, 2)                                      # ... and out of it when the host excluded it
        no_cell = OR.order_from_plan([("5090", 0, 20), ("3080a", 20, 48)], 16, 2, episode=5)
        EPR.apply_order_owners(cfg, no_cell)
        assert cfg.ms.owners == (0, 1, 2, 3, 4)                                # no cell = every seat, as before
    finally:
        B.reset_for_tests()
