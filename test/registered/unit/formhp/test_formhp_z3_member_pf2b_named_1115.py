# SPDX-License-Identifier: Apache-2.0
"""Z3 / LA14d -- a V100 member is a PF2b stage seat only when PF2b NAMES its card.

``formhp_pf2b_stagesvc._member_seat`` built, for every V100 world member whose profile asks for graphs, the stage seat: profile, 1Cat builder, boot capture (V100Stage with its own MemPool / CUDAGraph:
boot LA14b aborted both V100 ranks there, D log ..._03befb7780_1115_181542.D.log Z.8340-8433), the owner service and the reply file -- with no PF2b condition at all (``enabled()`` of the stage service is default ON).
Now the card has to be named by ``FLLIPER_FORMHP_PF2B_STAGE_ORDER`` / ``..._STAGE_CARDS`` / ``..._FORCE_CARDS`` (the planner's own lists); unset = an ordinary scheduler_TP rank: no stage seat, no capture, no
reply file ('no reply' = 'no stage on v100a' to the planner, the way of the LA13 boots).

  Z1  nothing named: ``boot_capture`` is not called, the service stays the plain one (no profile / builder), the owner service is not registered; the rank writes ONLY the seatless reply (LA14f)
  Z2  the planner reads 'no stage service' for both V100 and plans no stage segment there (the 3080s and the 5090 carry the plan)
  Z5  LA14f (review a744130b): with the seatless replies ``EpisodeRun._v100_check`` (v100_seats = 2) does not refuse a 3-card episode ('no peer replies registered' = the defect of no reply at all)
  Z6  FLLIPER_FORMHP_PF2B_FIXED_CUT names a card as ``card:l0-l1`` (the name before the colon counts)
  Z3  named (any of the three lists, either V100 alone): the old path -- profile, capture hook, reply (control)
  Z4  a 3080 rank is unchanged (``_member_profile`` None: no capture, no reply, either way)
MUTANT: the old path without the condition is caught."""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import sys
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import formhp_pf2b_compute_1cat as C1  # noqa: E402
from flliper.srt import formhp_pf2b_qsa as QSA  # noqa: E402
from flliper.srt import formhp_pf2b_stagesvc as SS  # noqa: E402
from flliper.srt import formhp_pf2b_stages as S  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_host as VH  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

pytestmark = pytest.mark.usefixtures("v100_measured")      # the planner plans a V100 stage only on a measured free figure (conftest)

SRT = pathlib.Path(SS.__file__).parent
ROWS = [13440] * 5
_N = [0]


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    monkeypatch.setenv("FLLIPER_FOREIGN_RANKS", json.dumps([{"tp_rank": 3, "mode": "scheduler"}, {"tp_rank": 4, "mode": "scheduler"}]))
    monkeypatch.setenv("FLLIPER_FORMHP_SHM_DIR", str(tmp_path))
    monkeypatch.delenv("FLLIPER_BOOT_TAG", raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_MEMBER_OWNER", "0")      # z1b28: this file pins the SEATLESS reply of LA14f; the owner-only answer has its own file (test_formhp_pf2b_memberowner_z1b28_1115)
    for k in SS.PF2B_CARD_ENVS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(VH, "_PF2B_JOINED", [])
    S.reset_for_tests()
    yield tmp_path
    S.reset_for_tests()


def _prof(graph=True):
    return NS(kernel_lib="1cat", graph_required=graph, stage_builder=lambda: "sm70-builder")


def _svc(rank=3):
    return NS(rank=rank, card=f"rank{rank}", rt=NS(device="cpu"), _end2_ready=lambda: True, profile=None, quiet=None, build_fn=None, qsa_info={}, compute_info={}, stage_bytes=None,
              reply_info=lambda: {"card": "x", "rank": rank, "state": "listening", "qsa": 1, "qsa_ring": 1})


def _seat(monkeypatch, mod=SS, rank=3, member=True, real_write=False):
    seen = []
    monkeypatch.setattr(mod, "_member_profile", lambda r, dev: _prof() if member else None)
    monkeypatch.setattr(mod, "_member_boot_spec", lambda rt, r: seen.append("spec") or {"layers": (16, 19)})
    monkeypatch.setattr(mod, "_member_expert_tier", lambda: seen.append("tier"))
    monkeypatch.setattr(mod, "_read_compute_infos", lambda svc: seen.append("infos"))
    if not real_write:
        monkeypatch.setattr(mod, "write_member_reply", lambda s, error="": seen.append("write"))
    monkeypatch.setattr(C1, "boot_capture", lambda s: seen.append("capture"))
    monkeypatch.setattr(C1, "owner_capability", lambda s, device=None: 1)
    svc = _svc(rank)
    mod._member_seat(svc, None)
    return svc, seen


def test_z1_nothing_named_the_member_is_an_ordinary_rank(monkeypatch):
    svc, seen = _seat(monkeypatch)
    assert seen == ["write"], seen                                     # no spec, no tier, no infos, no capture; only the (seatless) reply
    assert svc.profile is None and svc.build_fn is None and svc.card == "rank3" and svc.seatless == "v100a"


def test_z1_other_cards_named_does_not_name_the_v100(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_STAGE_ORDER", "5090,3080a,3080b")
    svc, seen = _seat(monkeypatch)
    assert seen == ["write"] and svc.profile is None


@pytest.mark.parametrize("env,val,rank", [("FLLIPER_FORMHP_PF2B_STAGE_ORDER", "v100a,5090,3080a,3080b", 3), ("FLLIPER_FORMHP_PF2B_STAGE_CARDS", "5090,v100b,3080a", 4),
                                          ("FLLIPER_FORMHP_PF2B_FORCE_CARDS", "5090, V100A", 3), ("FLLIPER_FORMHP_PF2B_STAGE_CARDS", "5090,v100a", 3)])
def test_z3_control_named_the_old_path_runs(monkeypatch, env, val, rank):
    monkeypatch.setenv(env, val)
    svc, seen = _seat(monkeypatch, rank=rank)
    assert seen == ["infos", "spec", "tier", "capture", "infos", "write"], seen
    assert svc.card == {3: "v100a", 4: "v100b"}[rank] and svc.build_fn == "sm70-builder"


def test_z3_control_each_v100_is_named_alone(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_STAGE_ORDER", "v100b,5090")
    assert _seat(monkeypatch, rank=3)[1] == ["write"]                   # v100a is not named: the seatless reply only
    assert "capture" in _seat(monkeypatch, rank=4)[1]                   # v100b is


@pytest.mark.parametrize("val,rank,named", [("v100a:20-30,v100b:30-39", 3, True), ("v100a:20-30,v100b:30-39", 4, True), ("v100b:30-39", 3, False), ("5090:0-10", 4, False)])
def test_z6_fixed_cut_names_the_card_before_the_colon(monkeypatch, val, rank, named):
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_FIXED_CUT", val)
    assert ("capture" in _seat(monkeypatch, rank=rank)[1]) is named


def test_z4_a_3080_rank_is_unchanged_either_way(monkeypatch):
    assert _seat(monkeypatch, rank=1, member=False)[1] == []
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_STAGE_ORDER", "v100a,v100b,5090")
    assert _seat(monkeypatch, rank=1, member=False)[1] == []


def _write_unnamed_replies(monkeypatch):
    for rank in (3, 4):
        _seat(monkeypatch, rank=rank, real_write=True)
    return VH.pf2b_peer_replies()


def test_z2_the_planner_reads_no_stage_and_plans_no_v100_stage(monkeypatch, _env):
    reps = _write_unnamed_replies(monkeypatch)
    assert sorted(r["rank"] for r in reps) == [3, 4]
    assert all(r["pf2b_stage"] == 0 and r["pf2b_unused_ok"] == 1 and r["pf2b_owner"] == 0 for r in reps), reps
    assert sorted(r["card"] for r in reps) == ["v100a", "v100b"] and "capture" not in str(reps)
    QSA.refresh_capability(reps)
    ns = dict(S.no_stage_cards())
    assert set(ns) == {"v100a", "v100b"} and all(w.startswith("no stage service") for w in ns.values()), ns
    p = S.plan(ROWS, 0)
    assert {st.card for st in p.stages if st.layers > 0}.isdisjoint({"v100a", "v100b"}), p.stages
    assert p.verdict == "stages", (p.verdict, p.reason)


def _v100_run(stages, replies):
    from flliper.srt import formhp_pf2b_exec as EX

    plan = NS(stages=list(stages))
    env = NS(v100_seats=2, v100_replies=(lambda: replies) if replies is not None else None)
    run = NS(env=env, plan=plan, layout=None, episode=7, _v100_said=False, ends=[])
    run._plan_v100_ranks = lambda: EX.EpisodeRun._plan_v100_ranks(run)
    run._decide_end2 = lambda reps: None
    return EX, run


def _stage(card, layers=10):
    return NS(card=card, layers=layers, l0=0, l1=layers)


PLAN3 = [_stage("5090", 20), _stage("3080a", 14), _stage("3080b", 14)]


def test_z5_a_three_card_episode_is_not_refused_in_lend_for_want_of_a_reply(monkeypatch, _env):
    reps = _write_unnamed_replies(monkeypatch)
    EX, run = _v100_run(PLAN3, reps)
    assert EX.EpisodeRun._v100_check(run) is None
    # the defect this closes: NO reply file at all (what LA14d wrote for an unnamed member) refuses every episode, also this one
    EX, none_run = _v100_run(PLAN3, None)
    assert "no peer replies registered" in EX.EpisodeRun._v100_check(none_run)
    # a plan that USES a V100 the PF2b lists did not name is still refused by name (the planner never makes one: no stage service)
    EX, used = _v100_run([_stage("5090", 20), _stage("v100a", 10)], reps)
    assert "v100 peer without stage" in EX.EpisodeRun._v100_check(used)


def _mutant(old, new, tag):
    path = SRT / "formhp_pf2b_stagesvc.py"
    src = path.read_text()
    assert src.count(old) == 1, old
    _N[0] += 1
    name = f"_mutant_la14d_{tag}_{_N[0]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(path), "exec"), m.__dict__)
    return m


def test_mutant_the_member_seat_without_the_condition_is_caught(monkeypatch):
    mut = _mutant("if not pf2b_names_card(card):", "if False:", "cond")
    _, seen = _seat(monkeypatch, mod=mut)
    assert "capture" in seen, "the mutant must run the old path (else the scenario cannot see the condition)"
    with pytest.raises(AssertionError):
        assert seen == []
