# SPDX-License-Identifier: Apache-2.0
"""formhp-routerfold-1101: why the HC-READ router fold failed, and the router held against today's UNFUSED router chain.

formb229c NVFP4 (f8a23d8ad), boot_weg2_dkrnfnvfp4bbar1sw311010206_f8a23d8ad4_1101_020648.D.log:
  FORMHP-HC-READ router self-test FAILED -> router as today (mix less accurate than today's unfused chain rows=48: fused mean_abs 4.922e-06 >
  unfused 4.810e-06 (FUSED max_abs=7.812e-03 mean_abs=4.922e-06 max_ulp=94.51 tol_use=0.711 equal=0.9958 | UNFUSED max_abs=7.812e-03
  mean_abs=4.810e-06 max_ulp=94.51 tol_use=0.711 equal=0.9958))
Root: not the router -- the router self-test re-runs the whole read on the FFN layer and its MIX stage tripped ``as_good_as``'s 2 % mean
slack (4.922 / 4.810 = 1.023) with every other figure identical: at ~0.4 % differing elements one rounding flip moves the mean by a few %.
The router stage was never evaluated. Fix: the mean may exceed by one element-flip of today's worst size (max_abs / n). The router stage
now also faces today's unfused router chain (moe.gate + moe.topk on the same mixed): logits no worse vs the fp64 oracle, IDENTICAL expert
sets (no tie exception), weights no worse vs the oracle.

CPU only, one file, plain pytest, never -n.
"""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch  # noqa: E402

from flliper.srt.layers import hc_mix_fp8_fused as fm  # noqa: E402
from flliper.srt.layers import hc_read_fused as hr  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _st(max_abs, mean_abs, max_ulp, use, eq=0.9958, n=48 * 2048):
    s = fm.ErrStats.__new__(fm.ErrStats)
    s.max_abs, s.mean_abs, s.max_ulp, s.use, s.eq, s.n = max_abs, mean_abs, max_ulp, use, eq, n
    return s


def test_repro_boot_router_selftest_mix_figures_now_pass_and_the_flip_has_teeth():
    f = _st(7.812e-03, 4.922e-06, 94.51, 0.711)
    u = _st(7.812e-03, 4.810e-06, 94.51, 0.711)
    ok, why = fm.as_good_as(f, u)
    assert ok, why                                                        # was: "fused mean_abs 4.922e-06 > unfused 4.810e-06"
    assert not fm.as_good_as(_st(7.812e-03, 5.2e-06, 94.51, 0.711), u)[0]  # beyond 2 % + one worst-sized flip: refused
    assert not fm.as_good_as(_st(7.812e-03, 4.922e-06, 94.51, 0.711, n=0), _st(7.812e-03, 4.810e-06, 94.51, 0.711, n=0))[0]  # no n: 2 %


def _topk_today(m, lg, k=4):
    p = torch.softmax(lg.float(), -1)
    w, i = torch.topk(p, k, dim=-1)       # distinct p here: no tie in these cases
    return i.to(torch.int32), (w / w.sum(-1, keepdim=True)).float()


def _case(seed=0, T=6, E=32, H=64):
    g = torch.Generator().manual_seed(seed)
    mixed = torch.randn(T, H, generator=g).to(torch.bfloat16)
    wr = (torch.randn(E, H, generator=g) * 0.2).to(torch.bfloat16)
    ref = mixed.double() @ wr.double().t()
    sab = mixed.double().abs() @ wr.double().abs().t()
    lg_t = ref.float().to(torch.bfloat16)                        # today's router GEMM: the rounded exact dot
    lg = ref.float()                                             # the fold's fp32 logits
    ids, w = _topk_today(mixed, lg.to(torch.bfloat16))
    o = types.SimpleNamespace(ids=ids, weights=w, mixed=mixed)
    return o, lg, lg_t, ref, sab


def test_router_chain_identical_sets_and_no_worse_weights_pass():
    o, lg, lg_t, ref, sab = _case()
    ok, (why, n) = hr._same_as_chain(o, lg, lg_t, ref, sab, torch.bfloat16, _topk_today, {"renormalize": True})
    assert ok and n == 6, why


def test_router_chain_refuses_a_swapped_expert_even_at_a_near_tie():
    o, lg, lg_t, ref, sab = _case(1)
    ids = o.ids.clone()
    others = [e for e in range(32) if e not in ids[0].tolist()]
    ids[0, -1] = others[0]                                      # one expert of row 0 swapped
    o.ids = ids
    ok, (why, n) = hr._same_as_chain(o, lg, lg_t, ref, sab, torch.bfloat16, _topk_today, {"renormalize": True})
    assert not ok and "beyond a logit tie in 1 row" in why and n == 5, why   # formhp-hckern-1101: the wording names the tie rule


def test_router_chain_refuses_worse_weights_and_worse_logits():
    o, lg, lg_t, ref, sab = _case(2)
    o.weights = o.weights * (1 + 1e-2)
    ok, (why, _n) = hr._same_as_chain(o, lg, lg_t, ref, sab, torch.bfloat16, _topk_today, {"renormalize": True})
    assert not ok and "weights" in why, why
    o, lg, lg_t, ref, sab = _case(3)
    bad = lg * (1 + 2 ** -4)                                    # far outside the 4-ulp contract, worse than today's rounded logits
    ok, (why, _n) = hr._same_as_chain(o, bad, lg_t, ref, sab, torch.bfloat16, _topk_today, {"renormalize": True})
    assert not ok and "logits" in why, why


def test_router_today_and_switch(monkeypatch):
    moe = types.SimpleNamespace(gate=lambda m: (m.float() * 2, None))
    assert torch.equal(hr._router_today(moe, torch.ones(2, 3)), torch.full((2, 3), 2.0))
    assert hr._router_today(types.SimpleNamespace(gate=None), torch.ones(1, 1)) is None
    monkeypatch.delenv("FLLIPER_FORMHP_HC_ROUTER_CHAIN_CHECK", raising=False)
    assert hr.chain_check_on() is True
    monkeypatch.setenv("FLLIPER_FORMHP_HC_ROUTER_CHAIN_CHECK", "0")
    assert hr.chain_check_on() is False


def test_hckern_1101_a_set_may_differ_at_a_logit_tie_not_elsewhere():
    """formhp-hckern-1101 (formb230a "chain_ids_equal=2/3 rows"): the k-th and (k+1)-th logits within 2 ulps are one logit to either chain."""
    k, E = 4, 8
    mixed = torch.zeros(1, 4, dtype=torch.bfloat16)
    base = torch.tensor([[5.0, 4.0, 3.0, 2.0, 2.0 - 1e-2, 0.0, -1.0, -2.0]], dtype=torch.float64)
    sab = base.abs()

    def mk(ids_fused):
        lg_t = base.float().to(torch.bfloat16)
        p = torch.softmax(base.float(), -1)
        ids = torch.tensor([ids_fused], dtype=torch.int32)
        w = torch.gather(p, 1, ids.long())
        w = (w / w.sum(-1, keepdim=True)).float()
        return types.SimpleNamespace(ids=ids, weights=w, mixed=mixed), base.float(), lg_t

    before = hr._CHAIN_TIE_ROWS[0]
    o, lg, lg_t = mk([0, 1, 2, 4])                  # expert 4 at 1.99 against today's expert 3 at 2.0: a tie
    ok, (why, n) = hr._same_as_chain(o, lg, lg_t, base, sab, torch.bfloat16, _topk_today, {"renormalize": True})
    assert ok, why
    assert hr._CHAIN_TIE_ROWS[0] == before + 1 and n == 0
    o, lg, lg_t = mk([0, 1, 2, 5])                  # expert 5 at 0.0, nowhere near the boundary 2.0: refused
    ok, (why, n) = hr._same_as_chain(o, lg, lg_t, base, sab, torch.bfloat16, _topk_today, {"renormalize": True})
    assert not ok and "beyond a logit tie" in why, why


def test_hckern_1101_tie_window_is_two_ulps_of_the_kth_logit():
    ref = torch.tensor([6.0, 3.0, 2.0, 1.9, 1.2, 0.5], dtype=torch.float64)
    k = 3                                            # k-th logit 2.0, bf16 spacing there 2^-7 * 2 = 0.015625, window 0.03125
    assert hr._tie_at_boundary(ref, [2, 3], k, torch.bfloat16) is False   # 1.9 is 0.1 away: five ulps
    ref2 = ref.clone()
    ref2[3] = 2.0 - 0.03
    assert hr._tie_at_boundary(ref2, [2, 3], k, torch.bfloat16) is True   # inside two ulps
    ref2[3] = 2.0 - 0.04
    assert hr._tie_at_boundary(ref2, [2, 3], k, torch.bfloat16) is False
