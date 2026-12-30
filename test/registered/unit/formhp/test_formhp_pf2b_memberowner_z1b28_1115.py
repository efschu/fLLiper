# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-z1b28-1115: a V100 world member PF2b names no stage on answers OWNER-ONLY.

Boot Z1B26 / Z1B27 (8313e102f8 / d6c351024d): 12 of 16 / all 14 episodes end at ``owner coverage: rank 3 holds 3959 experts, rank 4 holds 1686 experts but serves no owner service (owners=0,1,2 excluded=3,4
(why=no_owner_service)): a stage episode would drop their partials`` (formhp_pf2b_boot.uncovered_experts) -- a correct protection: the members hold experts of their tier and, without an owner service, their tier gets no
request row and falls out of every MoE sum of the stage episode. The seatless reply of LA14f (pf2b_owner 0, pf2b_lease 0) kept them out. Owner-only: ``pf2b_owner`` 1 + ``pf2b_lease`` 1 + ``pf2b_lease_ver`` 2, still no
stage, no capture. The owner service itself (formhp_pf2b_stagesvc.build_real: ``if b.sender_layers: b.owner = make_owner_service(...)``, then ``if not mine: return b``) is the code of every TP rank.

  O1  the reply of an unnamed member: owner 1, lease 1, lease_ver 2, stage 0, unused_ok 1 (opens_region true); the switch off = the seatless one of LA14f
  O2  the host over such replies of rank 3 and 4 in a world of 5: ``episode_owner_ranks`` = (0..4), ``uncovered_experts`` is None with the boot's 3959 / 1686 experts; with the seatless replies it refuses with those numbers
  O3  the executor's ``_owner_ranks`` = (0, 1, 2, 3, 4)
  O4  the regions of the two members (323 MiB each) are granted by the households at the boot's free figures (2309 / 8345 MiB: plan line 1024, hard floor 400); with no reading they are refused as in Z1B25
  O5  the breaker: the first failure of the owner path (LEND, ARM, a pass) turns the member back to the seatless reply, named, once, never raising; a failing ARM returns the NACK and trips it
  O6  the owner service's tier partial: the first exception of a kind is logged with traceback and the operands, then raised

MUTANTS (each must fail on its own): no owner-only fields, no breaker at the ARM, no log in the traced partial."""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import pathlib
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_pf2bowner_1110 as T  # noqa: E402

from flliper.srt import formhp_pf2b_boot as B  # noqa: E402
from flliper.srt import formhp_pf2b_exec as EX  # noqa: E402
from flliper.srt import formhp_pf2b_order as OR  # noqa: E402
from flliper.srt import formhp_pf2b_stagesvc as SS  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

SRT = pathlib.Path(SS.__file__).parent
CAUGHT = (AssertionError, pytest.fail.Exception, AttributeError, KeyError, TypeError)
_N = [0]


def _mutant(fname, old, new, tag):
    path = SRT / fname
    src = path.read_text()
    assert src.count(old) == 1, old
    _N[0] += 1
    name = f"_mutant_z1b28_{tag}_{_N[0]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(path), "exec"), m.__dict__)
    return m


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    monkeypatch.setenv("FLLIPER_FORMHP_SHM_DIR", str(tmp_path))
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_MEMBER_OWNER", raising=False)
    monkeypatch.delenv("FLLIPER_BOOT_TAG", raising=False)
    SS._PARTIAL_SAID.clear()
    vh.reset_for_tests()
    yield tmp_path
    vh.reset_for_tests()


def _svc(rank=3, owner=True, mod=SS):
    svc = object.__new__(mod.WorkerStageService)
    svc.rank, svc.card, svc.vram, svc.vramask, svc.seatless, svc.member_owner = rank, f"rank{rank}", {}, None, f"v100{'ab'[rank - 3]}", owner
    svc._end2_ready = lambda: True
    return svc


# ---------------------------------------------------------------------------------------------------------------------------------------------- O1
def scenario_reply(mod=SS):
    rep = mod.member_reply(_svc(mod=mod))
    assert (rep["pf2b_stage"], rep["pf2b_owner"], rep["pf2b_lease"], rep["pf2b_lease_ver"], rep["pf2b_unused_ok"]) == (0, 1, 1, 2, 1), rep
    assert OR.opens_region(rep) and rep["pf2b_stage_info"]["state"] == "owner_only"
    return rep


def test_o1_an_unnamed_member_answers_owner_only():
    scenario_reply()


def test_mutant_o1_no_owner_only_fields_is_caught():
    mut = _mutant("formhp_pf2b_stagesvc.py", "        if getattr(svc, \"member_owner\", False):\n            # z1b28-1115: OWNER-ONLY", "        if False:\n            # z1b28-1115: OWNER-ONLY", "o1")
    with pytest.raises(CAUGHT):
        scenario_reply(mut)


def test_o1_the_switch_off_is_the_seatless_reply_of_la14f(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_MEMBER_OWNER", "0")
    assert SS.member_owner_on() is False
    rep = SS.member_reply(_svc(owner=False))
    assert (rep["pf2b_stage"], rep["pf2b_owner"], rep["pf2b_lease"], rep["pf2b_unused_ok"]) == (0, 0, 0, 1) and not OR.opens_region(rep)


# ---------------------------------------------------------------------------------------------------------------------------------------------- O2 / O3
class _Map:
    """the live tier map of boot Z1B26: rank 3 (seat 2) holds 3959 experts, rank 4 (seat 3) 1686"""

    def __init__(self):
        from flliper.srt.formhp_placement import peer_tier

        t = np.zeros((48, 256), np.uint8)
        t.reshape(-1)[:3959] = int(peer_tier(2))
        t.reshape(-1)[3959:3959 + 1686] = int(peer_tier(3))
        self.t = t

    def host_tables(self):
        return (self.t, np.zeros_like(self.t, np.int16))


def _reps(owner):
    out = []
    for r in (3, 4):
        d = {"rank": r, "card": f"v100{'ab'[r - 3]}", "pf2b_stage": 0, "pf2b_unused_ok": 1, "pf2b_lease": 0, "pf2b_owner": 0, "pf2b_end2": 0}
        if owner:
            d.update(pf2b_owner=1, pf2b_lease=1, pf2b_lease_ver=2, pf2b_end2=1)
        out.append(d)
    return out


def test_o2_the_coverage_check_passes_with_owner_replies_and_refuses_with_the_seatless_ones():
    full = B.all_owner_geometry(T._base())
    owners, excluded = B.episode_owner_ranks(full, 5, _reps(True))
    assert owners == (0, 1, 2, 3, 4) and excluded == ()
    assert B.uncovered_experts(B.restrict_owners(full, owners), _Map()) is None
    owners, excluded = B.episode_owner_ranks(full, 5, _reps(False))
    assert owners == (0, 1, 2) and excluded == (3, 4)
    why = B.uncovered_experts(B.restrict_owners(full, owners), _Map())
    assert why and "rank 3 holds 3959 experts, rank 4 holds 1686 experts" in why, why


def test_o3_the_executors_owner_ranks_include_the_owner_only_members():
    def run(reps):
        r = object.__new__(EX.EpisodeRun)
        r.env = types.SimpleNamespace(boot=lambda: types.SimpleNamespace(tp_world=5), tp_world=5, v100_replies=lambda: reps, ms=None)
        r.plan = types.SimpleNamespace(stages=[types.SimpleNamespace(card=c, layers=10, l0=0, l1=10) for c in ("5090", "3080a", "3080b")])
        return EX.EpisodeRun._owner_ranks(r)

    assert run(_reps(True)) == (0, 1, 2, 3, 4)
    assert run(_reps(False)) == (0, 1, 2)


# ---------------------------------------------------------------------------------------------------------------------------------------------- O4
class _Clk:
    t = 1000.0

    def __call__(self):
        return self.t


def _acct(card, free):
    s = vh._LineSink()
    s.keep_lines = 100
    h = vh.arm(card, 16144.0, plan_line_mib=1024.0, hard_floor_mib=400.0, clock=_Clk(), sink=s)
    h.measure(free_mib=free, live_free_mib=free, src={"frei": "test"}) if free is not None else None
    return h


def test_o4_the_households_grant_the_members_regions_at_the_boots_free_figures():
    a3, a4 = _acct(3, 2309.0), _acct(4, 8345.0)
    ok, grants, why = vh.BOSS.regions_lend(7, {3: (a3, 323.0), 4: (a4, 323.0)}, rows=2048)
    assert ok and grants[3].ok and grants[4].ok, (why, {c: g.reason for c, g in grants.items()})
    assert vh.BOSS.regions_mib(3) == 323.0 and vh.BOSS.regions_mib(4) == 323.0


def test_o4_without_a_reading_the_region_is_refused_as_in_z1b25():
    a3 = _acct(3, 0.0)                     # the household armed but nothing measured (free 0): the boot's refusal
    ok, _g, why = vh.BOSS.regions_lend(8, {3: (a3, 323.0)}, rows=2048)
    assert not ok and "card 3: household refused 323 MiB" in why, why


# ---------------------------------------------------------------------------------------------------------------------------------------------- O5
def test_o5_the_first_failure_turns_the_member_back_to_the_seatless_reply(_env, caplog):
    svc = _svc()
    with caplog.at_level(logging.ERROR):
        SS.member_owner_failed(svc, "ARM of episode 5", RuntimeError("rt.experts: CUDA error: invalid device function"))
        SS.member_owner_failed(svc, "pass of episode 5", RuntimeError("again"))          # once: the member is seatless already
    assert svc.member_owner is False
    msgs = [r.getMessage() for r in caplog.records if "OWNER-ONLY FAILED" in r.getMessage()]
    assert len(msgs) == 1 and "ARM of episode 5" in msgs[0] and "invalid device function" in msgs[0], msgs
    rep = json.loads((pathlib.Path(_env) / SS.MEMBER_REPLY_NAME.format(rank=3)).read_text())
    assert (rep["pf2b_owner"], rep["pf2b_lease"]) == (0, 0) and rep["pf2b_unused_ok"] == 1, rep


def test_o5_a_failing_arm_returns_the_nack_and_trips_the_breaker(_env):
    svc = _svc()
    svc.rt = None
    svc.build_fn = lambda payload, s: (_ for _ in ()).throw(RuntimeError("owner service: boom"))
    res = SS.WorkerStageService._arm(svc, object(), 5)
    assert res and "boom" in res and svc.member_owner is False


def test_mutant_o5_no_breaker_at_the_arm_is_caught(_env):
    mut = _mutant("formhp_pf2b_stagesvc.py", "            member_owner_failed(self, f\"ARM of episode {int(episode)}\", exc)\n            return _nack(\"build\", exc)", "            return _nack(\"build\", exc)", "o5")
    svc = _svc(mod=mut)
    svc.rt = None
    svc.build_fn = lambda payload, s: (_ for _ in ()).throw(RuntimeError("boom"))
    mut.WorkerStageService._arm(svc, object(), 5)
    with pytest.raises(CAUGHT):
        assert svc.member_owner is False


def test_o5_a_member_that_is_no_owner_never_trips_anything(_env):
    svc = _svc(owner=False)
    SS.member_owner_failed(svc, "ARM", RuntimeError("x"))
    assert not (pathlib.Path(_env) / SS.MEMBER_REPLY_NAME.format(rank=3)).exists()


# ---------------------------------------------------------------------------------------------------------------------------------------------- O6
def scenario_partial(mod=SS, caplog=None):
    def bad(layer, h, ids, w):
        raise RuntimeError("marlin_1cat: unsupported dtype bfloat16 on sm70")

    fn = mod._traced_partial(bad, types.SimpleNamespace(rank=3, card="rank3"))
    h, ids, w = torch.zeros(4, 8, dtype=torch.bfloat16), torch.zeros(4, 2, dtype=torch.int64), torch.zeros(4, 2)
    with caplog.at_level(logging.ERROR):
        for _ in range(3):
            with pytest.raises(RuntimeError, match="unsupported dtype"):
                fn(7, h, ids, w)
    msgs = [r for r in caplog.records if "OWNER PARTIAL failed at layer 7" in r.getMessage()]
    assert len(msgs) == 1 and "torch.bfloat16" in msgs[0].getMessage() and msgs[0].exc_info is not None, [r.getMessage() for r in caplog.records]


def test_o6_the_first_partial_failure_of_a_kind_is_logged_with_traceback_and_operands(caplog):
    scenario_partial(caplog=caplog)


def test_mutant_o6_no_log_in_the_traced_partial_is_caught(caplog):
    mut = _mutant("formhp_pf2b_stagesvc.py", "            if key not in _PARTIAL_SAID:", "            if False:", "o6")
    with pytest.raises(CAUGHT):
        scenario_partial(mut, caplog)
