# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2bswmm-1110 (decision, risk 1): in a 5-card boot ``all_owner_geometry`` made EVERY seat of the
exchange geometry an owner and a sender (boot 7xc4d: ``FORMHP-PF2B-REGIONS ... owners=(0, 1, 2, 3, 4)``), the V100s too. ``plan_regions`` then laid
``external:v100x`` routes for them although the plan has no V100 stage, ``StageMoeSender`` wrote request rows to all seats although only ranks 0 / 1 / 2 run
an ``OwnerService``, and the 3080 ARM refused at "window views" (ExternalViewMissing: nobody registered the provider).

Now the owners and senders of a stage episode are every TP rank plus the seats whose handshake reply carries ``pf2b_owner`` = 1 (the same pattern as
``pf2b_stage`` / ``pf2b_lease`` / ``pf2b_end2``; decision 10.11.): ``formhp_pf2b_boot.episode_owner_ranks`` / ``restrict_owners``, decided by the HOST alone
(it alone reads the V100 handshakes) and handed to every other rank in the ARM's owner cell (``formhp_pf2b_order._H_OWN``, ``formhp_pf2b_epreg.apply_order_owners``); the others stay out, named
(``owners=0,1,2 excluded=3,4(why=no_owner_service)`` in FORMHP-PF2B-REGIONS and FORMHP-PF2B-RUN), and a stage episode whose excluded seat still holds
experts refuses BY NAME (``uncovered_experts``: its partial would be dropped from every MoE sum -- a silent wrong answer).

Pinned (CPU, the real geometry classes): the owner / excluded sets by handshake flag (no V100 rule: a seat that says pf2b_owner = 1 is in);
the 3-card plan in a 5-seat geometry has no external route and no row for a V100 seat; MUTANT "every seat an owner" (the old call) is red; the
parser key; the lines; the coverage refusal; boot_open names it.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import logging
import types

import numpy as np
import pytest

from flliper.srt import formhp_pf2b_boot as B
from flliper.srt import formhp_pf2b_epreg as EPR
from flliper.srt import formhp_pf2b_exec as EX
from flliper.srt import formhp_pf2b_order as OR
from flliper.srt import formhp_pf2b_program as P
from flliper.srt import formhp_pf2b_regions as G
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry
from flliper.srt.layers.moe.formhp_exchange_multi import MultiSenderGeometry

RANKS = P.RANKS
PLAN = [("3080b", 0, 13), ("3080a", 13, 27), ("5090", 27, 48)]      # the live plan of boot 7xc4d: stages=3080b[0,13)3080a[13,27)5090[27,48)


def _base(peers=(1, 2, 3, 4)):
    return FormhpExchangeGeometry(host_rank=0, peers=peers, hidden_size=2560, top_k=10, dtype_bytes=2, max_decode_rows=8,
                                  prefill_sub_chunk_rows=2048, buffer_depth=2, layers_per_round=48, window_bytes=256 << 20,
                                  prefill_partial_bytes=2, decode_partial_bytes=2, partial_slot_bytes=2)


def _reps(*ranks, others=()):
    """The V100 peers' handshake replies: ``pf2b_owner`` = 1 for ``ranks``, the stage flags for every V100 (they speak STAGE, which is not an owner service)."""
    out = [{"rank": r, "pf2b_stage": 1, "pf2b_owner": 1} for r in ranks]
    out += [{"rank": r, "pf2b_stage": 1} for r in (3, 4) if r not in ranks]
    return out + list(others)


def _v100_routes(plan_routes):
    """Ein Code S5a: there is no "external window" kind of route any more (a V100 owner has a REGION of its own, ``dst`` = its rank). What the old
    ``external:v100x`` check pinned -- no route for a V100 seat that is no episode owner -- is: no route that names a V100 rank (3, 4) at all."""
    return sorted(k for k in plan_routes if any(isinstance(r, int) and r in (3, 4) for r in k[1:3]))


def _plan(ms, segs=PLAN):
    # the exec's call (formhp_pf2b_exec._arm): ``owners`` = the TP ranks + the seats of the episode's geometry (ms.owners)
    return G.plan_regions(ms, segs, P.HandoffLayout(width=2048), ranks=RANKS, tp_world=3, kv_rows=2048, kv_depth=4, requests=2,
                          owners=tuple(ms.owners))


def _ep(ranks=(), reps=None):
    full = B.all_owner_geometry(_base())
    owners, excluded = B.episode_owner_ranks(full, 3, _reps(*ranks) if reps is None else reps)
    return full, B.restrict_owners(full, owners), owners, excluded


def test_the_owners_are_the_tp_ranks_and_the_seats_that_report_pf2b_owner():
    full = B.all_owner_geometry(_base())
    assert full.owners == (0, 1, 2, 3, 4)
    assert B.episode_owner_ranks(full, 3, _reps()) == ((0, 1, 2), (3, 4))                      # STAGE-capable V100s are no owners
    assert B.episode_owner_ranks(full, 3, _reps(3)) == ((0, 1, 2, 3), (4,))                    # no V100 rule: a seat that reports it is in
    assert B.episode_owner_ranks(full, 3, _reps(3, 4)) == ((0, 1, 2, 3, 4), ())
    assert B.episode_owner_ranks(full, 3, []) == ((0, 1, 2), (3, 4)) and B.episode_owner_ranks(full, 3, None) == ((0, 1, 2), (3, 4))
    assert B.episode_owner_ranks(full, 3, [{"pf2b_owner": 1}, {"rank": "x", "pf2b_owner": 1}]) == ((0, 1, 2), (3, 4))      # no rank = cannot be attributed
    assert B.episode_owner_ranks(full, 3, [{"rank": 3, "pf2b_owner": 0}, {"rank": 4, "pf2b_owner": "1"}]) == ((0, 1, 2, 4), (3,))
    assert B.episode_owner_ranks(B.all_owner_geometry(_base((1, 2))), 3, []) == ((0, 1, 2), ())   # the 3-card boot: every rank is a TP rank
    assert B.OWNER_FLAG == "pf2b_owner"
    full, boot = B.boot_geometry(_base(), 3)
    assert full.owners == (0, 1, 2, 3, 4) and boot.owners == (0, 1, 2) and boot.senders == (0, 1, 2)       # the boot regions: TP ranks only
    f3, b3 = B.boot_geometry(_base((1, 2)), 3)
    assert b3 is f3 and b3.owners == (0, 1, 2)


def test_the_three_card_plan_in_a_five_seat_geometry_has_no_external_route_and_no_row_for_a_v100():
    full, ms, owners, excluded = _ep()
    assert ms.owners == (0, 1, 2) and ms.senders == (0, 1, 2) and ms.seats_of(0) == (1, 2)      # StageMoeSender(seats = ms.seats_of(rank))
    plan = _plan(ms)
    assert _v100_routes(plan.routes) == [] and not any(r in (3, 4) for k in plan.routes for r in k[1:3] if isinstance(r, int))
    assert ms.base.peers == (1, 2, 3, 4)                                                         # the exchange geometry itself is untouched
    # offsets of the TP ranks equal the full geometry's (ascending order, the V100 blocks come last): every rank derives the same layout
    for o in (0, 1, 2):
        for s in ms.foreign_senders(o):
            assert ms.owner_req_slot(o, s, 0) == full.owner_req_slot(o, s, 0)
    assert ms.required_owner_window_bytes(0) < full.required_owner_window_bytes(0)
    # a seat that reports pf2b_owner = 1 is in the episode: its windows exist again (S5a: REGION routes of rank 3's own region, the planner's V100 owner service)
    ms3 = _ep((3,))[1]
    assert ms3.owners == (0, 1, 2, 3) and ms3.seats_of(0) == (1, 2, 3) and _v100_routes(_plan(ms3).routes) != []
    assert all(k[2] != 4 and k[1] != 4 for k in _plan(ms3).routes)                                # rank 4 stays out


def test_mutant_every_seat_an_owner_is_red():
    full = B.all_owner_geometry(_base())                                                         # the call of 7xc4d: no cut
    assert full.owners == (0, 1, 2, 3, 4) and full.seats_of(0) == (1, 2, 3, 4)
    assert _v100_routes(_plan(full).routes), "the all-owner geometry lays V100 routes for a plan without a V100 stage (the 7xc4d refusal)"
    assert _v100_routes(_plan(_ep()[1]).routes) == []
    assert _ep()[1].owners != full.owners
    assert _ep((3, 4))[1].owners == full.owners and _ep((3, 4))[3] == ()                         # every seat reports it: nothing is cut
    assert B.boot_geometry(_base((1, 2)), 3)[1].owners == (0, 1, 2)


def test_a_v100_stage_without_an_owner_service_refuses_by_name():
    ranks = lambda segs: [RANKS[c] for c, _a, _b in segs]          # noqa: E731
    v100_plan = [("v100a", 0, 10), ("5090", 10, 48)]
    ms = _ep()[1]
    assert B.stage_cards_without_role(ms, ranks(PLAN)) is None
    why = B.stage_cards_without_role(ms, ranks(v100_plan))
    assert why and "rank 3 is no sender" in why and "excluded=3,4" in why
    assert B.stage_cards_without_role(_ep((3,))[1], ranks(v100_plan)) is None
    assert B.stage_cards_without_role(None, [3]) is None and B.stage_cards_without_role(types.SimpleNamespace(senders=()), [3]) is None


class _Map:
    def __init__(self, tier_of):
        self._t = np.asarray(tier_of)

    def host_tables(self):
        return self._t, self._t


def test_uncovered_experts_refuses_a_tier_without_an_owner():
    from flliper.srt.formhp_placement import peer_tier

    ms = _ep()[1]
    tiers = np.array([[0, 1, 2, 0, 1, 2, 0, 1]])
    assert B.uncovered_experts(ms, _Map(tiers)) is None                                          # no expert on a V100 tier: nothing is dropped
    tiers2 = tiers.copy()
    tiers2[0, 3] = peer_tier(2)                                                                  # one expert on v100a's tier
    why = B.uncovered_experts(ms, _Map(tiers2))
    assert why and "rank 3 holds 1 experts" in why and "no owner service" in why and "excluded=3,4" in why and "pf2b_owner" in why
    assert B.uncovered_experts(_ep((3, 4))[1], _Map(tiers2)) is None                             # the seats report it: covered
    assert B.uncovered_experts(_ep((3,))[1], _Map(tiers2)) is None
    assert B.uncovered_experts(ms, None) is None
    assert "owner coverage unknown" in B.uncovered_experts(ms, object())                         # never claims a coverage it cannot read


def _bare_run(replies, live_map, ms_full, tp_world=3):
    bw = types.SimpleNamespace(ms=None, ms_full=ms_full)
    env = EX.HostEnv(boot=lambda: bw, live_map=live_map, tp_world=tp_world, v100_replies=(lambda: replies))
    run = object.__new__(EX.EpisodeRun)
    run.env = env
    return run, bw, env


def test_the_episode_decides_its_owners_from_the_handshakes_and_refuses_what_would_drop_experts():
    from flliper.srt.formhp_placement import peer_tier

    full = B.all_owner_geometry(_base())
    quiet = _Map(np.array([[0, 1, 2, 0, 1, 2]]))
    run, bw, env = _bare_run(_reps(), quiet, full)
    assert run._episode_owners(bw, PLAN) is None
    assert bw.ms.owners == (0, 1, 2) and env.ms is bw.ms and run.owners_ep == (0, 1, 2)          # cut for this episode, named in the ARM
    holds = _Map(np.array([[0, 1, 2, peer_tier(2), 1, 2]]))                                       # v100a's tier holds an expert
    run, bw, env = _bare_run(_reps(), holds, full)
    why = run._episode_owners(bw, PLAN)
    assert why and "owner coverage" in why and "rank 3 holds 1 experts" in why
    run, bw, env = _bare_run(_reps(3, 4), holds, full)                                           # both seats report an owner service: nothing is cut or refused
    assert run._episode_owners(bw, PLAN) is None and bw.ms.owners == (0, 1, 2, 3, 4) and run.owners_ep == ()
    run, bw, env = _bare_run(_reps(), quiet, full)
    assert "no sender" in run._episode_owners(bw, [("v100a", 0, 10), ("5090", 10, 48)])
    run, bw, env = _bare_run(_reps(), quiet, None)                                                # no cut possible (a bare config): nothing changes
    assert run._episode_owners(bw, PLAN) is None and bw.ms is None and run.owners_ep == ()


def test_the_arm_carries_the_owner_cell_and_every_rank_cuts_its_geometry_to_it():
    segs = [("3080b", 0, 13), ("3080a", 13, 27), ("5090", 27, 48)]
    plain = OR.order_from_plan(segs, 2048, 2, episode=1)
    cut = OR.order_from_plan(segs, 2048, 2, episode=1, owners=(2, 0, 1))
    assert cut.owners == (0, 1, 2) and plain.owners == ()
    cp, cc = OR.arm_cells(plain), OR.arm_cells(cut)
    assert not (cp[:, 0] == OR._H_OWN).any() and int((cc[:, 0] == OR._H_OWN).sum()) == 1         # absent = every seat: the bytes of before
    assert cc.shape[0] == cp.shape[0] + 1
    job = OR.job_word(OR.OP_ARM, 1)
    assert OR.decode(cc, job)[2].owners == (0, 1, 2) and OR.decode(cp, job)[2].owners == ()
    with pytest.raises(OR.OrderError):
        OR.arm_cells(OR.order_from_plan(segs, 2048, 2, episode=1, owners=(0, 40)))
    # Ein Code S5a: formhp_v100_stage (the import-free V100 decoder with its own H_OWN copy) is gone on purpose -- a V100 is a normal rank of the stage
    # service and decodes with THE SAME ``formhp_pf2b_order.decode`` as a 3080: it skips nothing, the owner cell is part of the order and the rest stays.
    vo = OR.decode(cc, job)[2]
    assert [(s.l0, s.l1) for s in vo.segments] == [(0, 13), (13, 27), (27, 48)] and vo.owners == (0, 1, 2)
    assert [(s.l0, s.l1) for s in OR.decode(cp, job)[2].segments] == [(0, 13), (13, 27), (27, 48)]      # the plain order: the same segments
    # a TP rank: the ARM's cell cuts its configured geometry, no cell restores the full one
    full = B.all_owner_geometry(_base())
    cfg = EPR.EpisodeConfig(rank=1, tp_world=3, host_rank=0, ms=B.boot_geometry(_base(), 3)[1], capacity=None, ms_full=full)
    EPR.apply_order_owners(cfg, cut)
    assert cfg.ms.owners == (0, 1, 2) and cfg.ms.seats_of(1) == (0, 2)
    EPR.apply_order_owners(cfg, OR.order_from_plan(segs, 2048, 2, episode=2, owners=(0, 1, 2, 3)))
    assert cfg.ms.owners == (0, 1, 2, 3)                                                         # a V100 joined the next episode
    EPR.apply_order_owners(cfg, plain)
    assert cfg.ms is full
    cfg2 = EPR.EpisodeConfig(rank=1, tp_world=3, host_rank=0, ms="x", capacity=None)             # no full geometry (the emergency boot windows): untouched
    EPR.apply_order_owners(cfg2, cut)
    assert cfg2.ms == "x"


def test_the_owner_lines():
    assert B.owners_line(_ep()[1]) == "owners=0,1,2 excluded=3,4(why=no_owner_service)"
    assert B.owners_line(_ep((3, 4))[1]) == "owners=0,1,2,3,4 excluded=-"
    run = types.SimpleNamespace(env=types.SimpleNamespace(ms=_ep()[1]))
    ex = EX.HostPassExecutor(env_factory=lambda: None, ep_source=lambda: None)
    assert ex._owners_str(run) == "owners=0,1,2 excluded=3,4(why=no_owner_service)"


def test_boot_open_names_the_owners_and_excluded_seats(monkeypatch, caplog):
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_EPISODE_REGIONS", raising=False)
    monkeypatch.setattr(B, "rebook_ledger", lambda *a, **k: None)
    g = _base()
    try:
        with caplog.at_level(logging.INFO):
            cfg = B.boot_open(types.SimpleNamespace(cpu_group=None, unique_name="tp"), None, g, rank=0, tp_world=3, host_rank=0,
                              gather=lambda own: ["0000:15:00.0", "0000:18:00.0", "0000:19:00.0"])
        assert cfg is not None and cfg.ms.owners == (0, 1, 2) and cfg.ms_full.owners == (0, 1, 2, 3, 4)
        msgs = [r.getMessage() for r in caplog.records if "FORMHP-PF2B-REGIONS ON" in r.getMessage()]
        assert msgs and "owners=0,1,2 excluded=3,4(why=no_owner_service)" in msgs[0]
    finally:
        B.install(None)
