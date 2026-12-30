# SPDX-License-Identifier: Apache-2.0
"""formhp-p2b-1107 (Plan 5K P2b, HC read): the chunk height of the row-chunked dots is a boot-timed, bit-checked lever; its effect is booked per round.

What the plan called "16-row blocks -> full-M MMA / split-K": the port already runs the down projection split-K over ALL padded rows (RP <= 64) in one MMA tile
(phase B, ``_down_order``) and the up / router dots whole-tile or in RC_ROWS chunks (formhp-hcrowchunk-1029, 16 rows, to keep two CTAs per SM). The open
question is only the chunk height per rows class (bs5 / bs6 = 40-48 rows = three trips of 16); the card decides: ``rm`` = 32 / 64 enters the existing descent
(candidate must stay within the TOLERANCE of the base, >= 3 % faster), see test_hc_phases_1101 for the launch plumbing. CPU only."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import feature_effect as fe
from flliper.srt.layers import hc_read_fused as hr
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def test_the_chunk_height_effect_is_booked_per_round_for_a_chosen_rm():
    fe._FEATURES.pop(hr.RM_FE, None)
    hr._rm_effect("attn", 48, {"rc": True, "rm": 32}, 40_000.0, 30_000.0, 48)      # 10 us per read x 48 layers
    f = fe._FEATURES[hr.RM_FE]
    assert f.hyp.metric == "saved_us_per_round" and f.hyp.lower_is_better is False
    assert "cell_attn_rows48_rm32" in f.counters


def test_no_booking_without_the_rm_lever_in_the_verdict():
    fe._FEATURES.pop(hr.RM_FE, None)
    hr._rm_effect("attn", 48, {"bg": 2}, 40_000.0, 30_000.0, 48)
    assert hr.RM_FE not in fe._FEATURES


def test_rm_is_a_phases_lever_with_its_own_switch_and_values():
    assert "rm" in hr.PH_LEVERS and hr.PH_RM_VALUES == (16, 32, 64) and hr.RC_ROWS == 16
    base = dict(bg=4, nw=4, cs=True, rc=True, pf=False)
    assert [(k, v) for k, v in hr.phases_candidates(base, 32, True, True) if k == "rm"] == [("rm", 32), ("rm", 64)]
    assert not [1 for k, _v in hr.phases_candidates(dict(base, rc=False), 32, True, False) if k == "rm"]


def test_candidates_are_judged_by_a_tolerance_not_by_bits():
    """No bit-identity criterion. Summation order, split-K and atomics are free; a deviation beyond ~4 ulp of the dtype is not."""
    import types

    import torch

    fields = ("x", "mixed", "inj", "ids", "weights", "gate_sh")
    g = torch.Generator().manual_seed(2)
    ref = [torch.randn(8, 16, generator=g).to(torch.bfloat16), torch.randn(8, 16, generator=g).to(torch.bfloat16), torch.randn(8, 4, generator=g),
           torch.stack([torch.randperm(64, generator=g)[:10] for _ in range(8)]).to(torch.int32), torch.rand(8, 10, generator=g), None]
    got = [t if t is None else t.clone() for t in ref]
    got[0] = (ref[0].float() * (1 + 2.0 ** -9)).to(torch.bfloat16)            # a summation-order sized deviation (1 bf16 ulp class)
    got[2] = ref[2] * (1 + 2.0 ** -16)
    got[3], got[4] = ref[3].flip(-1), ref[4].flip(-1)                         # the same routing in another order: ids AND weights move together (review R1)
    ok, why = hr.within_tolerance(ref, types.SimpleNamespace(**dict(zip(fields, got))), fields)
    assert ok, why
    bad = list(got)
    bad[1] = (ref[1].float() * 1.2).to(torch.bfloat16)                         # 20 % off: a real error
    ok, why = hr.within_tolerance(ref, types.SimpleNamespace(**dict(zip(fields, bad))), fields)
    assert not ok and "mixed" in why
    bad = list(got)
    bad[4] = ref[4]                                                           # the ids reordered, the weights left: a weight at the wrong expert (review R1)
    ok, why = hr.within_tolerance(ref, types.SimpleNamespace(**dict(zip(fields, bad))), fields)
    assert not ok and "ids/weights" in why
    bad = list(got)
    bad[3] = ref[3] + 1                                                       # other experts
    ok, why = hr.within_tolerance(ref, types.SimpleNamespace(**dict(zip(fields, bad))), fields)
    assert not ok and "id sets" in why
    assert hr.within_tolerance(ref, None, fields) == (False, "declined")
    import inspect

    src = inspect.getsource(hr.phases_tune)
    assert "torch.equal" not in src and "within_tolerance" in src             # the descent no longer compares bits
