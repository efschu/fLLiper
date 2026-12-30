# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-z1b26-1115: a world member PF2b names no stage on is no owner of the episode and gets no region lease.

Boot Z1B25 (109cc2feee, D log boot_..._109cc2feee_1116_031551.D.log): Z.47908 ``episode=5 refused: regions not lent: Hauptverteiler refused the regions: card 3: household refused 323 MiB (no live free reading ...;
Peer-Leihweg fehlt ...; min 323 MiB does not fit (covers 0))`` (also episodes 7 and 9), next to ``V100 check: plan uses no V100; unused seats [3, 4] take the records without a service`` and ``owners=0,1,2,3,4 ...
regions_mib=...3:322.6,4:322.6``. Cause: in the member world (LA14) the V100 ranks are ranks of the TP group (``tp_world`` = 5); ``formhp_pf2b_exec.EpisodeRun._owner_ranks`` made every rank ``< tpw`` an owner and
``formhp_pf2b_boot.episode_owner_ranks`` did the same ("every TP rank ... the stage service runs the owner service") -- but a member PF2b names no stage on (LA14d / LA14f) runs no stage service, no owner service and
opens no region (its reply is the SEATLESS one: pf2b_stage 0, pf2b_owner 0, pf2b_lease 0, pf2b_unused_ok 1). The layout gave it a 323 MiB part, the lender asked the Hauptverteiler for card 3's MiB (no household reading
for a V100 member yet: Plan step V100H) and the whole episode was refused.

  S1  ``seatless_ranks`` names exactly the seatless replies (a stage seat, an owner, a region opener or a reply without the flag is not)
  S2  ``episode_owner_ranks`` over a 5-rank world with seatless members 3 / 4: owners (0, 1, 2), excluded (3, 4); a member that reports pf2b_owner stays
  S3  the executor's ``_owner_ranks`` (tp_world 5, plan 5090 + 3080a + 3080b, seatless replies of 3 / 4) = (0, 1, 2); with FORCE_CARDS naming the V100 (stage replies) = (0, 1, 2, 3, 4) as before; the plan's own ranks are never dropped
  S4  the region plan over owners (0, 1, 2) in a world of 5 has no part for rank 3 / 4 (nothing to lease)

MUTANTS (each must fail on its own): no seatless exclusion in the boot helper, none in the executor."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_pf2bowner_1110 as T  # noqa: E402

from flliper.srt import formhp_pf2b_boot as B  # noqa: E402
from flliper.srt import formhp_pf2b_exec as EX  # noqa: E402
from flliper.srt import formhp_pf2b_regions as G  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

SRT = pathlib.Path(EX.__file__).parent
CAUGHT = (AssertionError, pytest.fail.Exception, AttributeError)
_N = [0]


def _mutant(fname, old, new, tag):
    path = SRT / fname
    src = path.read_text()
    assert src.count(old) == 1, old
    _N[0] += 1
    name = f"_mutant_z1b26_{tag}_{_N[0]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(path), "exec"), m.__dict__)
    return m


def _seatless(*ranks):
    return [{"rank": r, "card": "v100x", "pf2b_stage": 0, "pf2b_unused_ok": 1, "pf2b_lease": 0, "pf2b_end2": 0, "pf2b_owner": 0} for r in ranks]


def _stage(*ranks):
    return [{"rank": r, "pf2b_stage": 1, "pf2b_owner": 1, "pf2b_lease": 1, "pf2b_lease_ver": 2} for r in ranks]


def test_s1_seatless_ranks_are_exactly_the_seatless_replies():
    reps = _seatless(3) + [{"rank": 4, "pf2b_stage": 1, "pf2b_unused_ok": 1}, {"rank": 5, "pf2b_unused_ok": 1, "pf2b_owner": 1}, {"rank": 6, "pf2b_unused_ok": 1, "pf2b_lease": 1},
                           {"rank": 7}, {"pf2b_unused_ok": 1}, {"rank": "x", "pf2b_unused_ok": 1}]
    assert B.seatless_ranks(reps) == frozenset({3}) and B.seatless_ranks(None) == frozenset() and B.seatless_ranks([]) == frozenset()


def test_s2_the_boot_helper_leaves_the_seatless_members_out():
    full = B.all_owner_geometry(T._base())
    assert B.episode_owner_ranks(full, 5, _seatless(3, 4)) == ((0, 1, 2), (3, 4))
    assert B.episode_owner_ranks(full, 5, _seatless(3) + _stage(4)) == ((0, 1, 2, 4), (3,))
    assert B.episode_owner_ranks(full, 5, []) == ((0, 1, 2, 3, 4), ())                      # no reply: a TP rank, as before (the 3-card tp_world 3 cases of pf2bowner_1110 are untouched)


def test_mutant_s2_no_exclusion_in_the_boot_helper_is_caught():
    mut = _mutant("formhp_pf2b_boot.py", "(r < int(tp_world) and r not in seatless) or r in declared", "r < int(tp_world) or r in declared", "s2")
    full = mut.all_owner_geometry(T._base())
    with pytest.raises(CAUGHT):
        assert mut.episode_owner_ranks(full, 5, _seatless(3, 4)) == ((0, 1, 2), (3, 4))


def _run(mod, reps, stages=("5090", "3080a", "3080b")):
    run = object.__new__(mod.EpisodeRun)
    cfg = types.SimpleNamespace(tp_world=5)
    run.env = types.SimpleNamespace(boot=lambda: cfg, tp_world=5, v100_replies=lambda: reps, ms=None)
    run.plan = types.SimpleNamespace(stages=[types.SimpleNamespace(card=c, layers=10, l0=0, l1=10) for c in stages])
    return run


def test_s3_the_executors_owners_are_the_ranks_that_serve_the_episode():
    assert EX.EpisodeRun._owner_ranks(_run(EX, _seatless(3, 4))) == (0, 1, 2)
    assert EX.EpisodeRun._owner_ranks(_run(EX, _stage(3, 4), ("5090", "3080a", "3080b", "v100a", "v100b"))) == (0, 1, 2, 3, 4)
    # a rank the plan USES is never dropped, whatever its reply says
    assert 3 in EX.EpisodeRun._owner_ranks(_run(EX, _seatless(3, 4), ("5090", "3080a", "3080b", "v100a")))


def test_mutant_s3_no_exclusion_in_the_executor_is_caught():
    mut = _mutant("formhp_pf2b_exec.py", "        tp = tuple(r for r in range(tpw) if r not in seatless)", "        tp = tuple(range(tpw))", "s3")
    with pytest.raises(CAUGHT):
        assert mut.EpisodeRun._owner_ranks(_run(mut, _seatless(3, 4))) == (0, 1, 2)


def test_s4_the_region_plan_over_three_owners_in_a_world_of_five_has_no_part_for_the_members():
    full = B.all_owner_geometry(T._base())
    owners, _ex = B.episode_owner_ranks(full, 5, _seatless(3, 4))
    ms = B.restrict_owners(full, owners)
    plan = G.plan_regions(ms, T.PLAN, T.P.HandoffLayout(width=2048), ranks=T.RANKS, tp_world=5, kv_rows=2048, kv_depth=4, requests=2, owners=owners)
    assert sorted(plan.owners if hasattr(plan, "owners") else owners) == [0, 1, 2]
    assert not T._v100_routes(plan.routes)
