# SPDX-License-Identifier: Apache-2.0
"""formhp-p2b-1107, review conditions F1-F6 (+ the small ones) on top of 9ab973de3. CPU only.

F1 a tie at the top-k boundary (an expert whose logit ties the one it replaces) is no routing fault; F2 verify_conv_direct judges by the tolerance; F3 the core tune's
raw-k residual is judged by the precise-k contract; F4 (the HC-read tests judge ids + weights together: see those tests); F5 / F6 the descent skips clamped / duplicate
chunk heights and survives a candidate that raises; small: a zero reference, integer tensors."""

from __future__ import annotations

import inspect
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch  # noqa: E402

from flliper.srt.layers import formhp_tolerance as tol  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


# ---- F1 --------------------------------------------------------------------------------------------------------------------------------------
def _tie_case():
    E, k = 12, 3
    lg = torch.linspace(1.0, 2.0, E).repeat(2, 1)
    lg[:, 5] = lg[:, 4] + 1e-6                                   # experts 4 and 5 tie at the k-th place of row 0 / 1
    ref_ids = torch.tensor([[11, 10, 5], [11, 10, 5]], dtype=torch.int32)
    ref_w = torch.tensor([[0.5, 0.3, 0.2]] * 2)
    cand_ids = torch.tensor([[11, 10, 4], [10, 11, 5]], dtype=torch.int32)   # row 0: 4 instead of 5; row 1: the same set in another order
    cand_w = torch.tensor([[0.5, 0.3, 0.2], [0.3, 0.5, 0.2]])
    return lg, ref_ids, ref_w, cand_ids, cand_w


def test_a_tie_at_the_boundary_passes_with_the_logits_and_is_red_without_or_beyond_it():
    lg, ri, rw, ci, cw = _tie_case()
    ok, why, _ = tol.tol_topk(ri, rw, ci, cw, lg)
    assert ok, why
    assert not tol.tol_topk(ri, rw, ci, cw)[0]                    # no logits: the id sets must be equal
    lg2 = lg.clone()
    lg2[0, 4] -= 0.3                                              # not a tie any more: a real routing fault
    ok2, why2, _ = tol.tol_topk(ri, rw, ci, cw, lg2)
    assert not ok2 and "beyond a tie" in why2
    cw_bad = cw.clone()
    cw_bad[0, 0] = 0.4                                            # a tie does not excuse a wrong weight on a COMMON expert
    assert not tol.tol_topk(ri, rw, ci, cw_bad, lg)[0]
    ids_all = ci + 1                                              # every expert different, weights untouched: the logits say they do not tie
    assert not tol.tol_topk(ri, rw, ids_all.clamp(max=11), cw, lg)[0]
    assert tol.tol_named(("ids", "weights", "logits"), [ri, rw, lg], [ci, cw, lg])[0]   # the named form takes the logits from the field list


# ---- small ones --------------------------------------------------------------------------------------------------------------------------------
def test_a_zero_reference_takes_an_absolute_tolerance_and_integers_are_refused_unless_ids():
    z = torch.zeros(4, 8)
    assert tol.tol_pair(z, z + 1e-7)[0]                           # noise around zero is no fault
    ok, why, _ = tol.tol_pair(z, z + 0.01)
    assert not ok and "all zero" in why
    a = torch.arange(6).reshape(2, 3)
    ok, why, _ = tol.tol_pair(a, a)
    assert not ok and "integer" in why and "ids=True" in why
    assert tol.tol_pair(a, a.flip(-1), ids=True)[0]               # the one set semantics: top-k ids
    assert not tol.tol_pair(a, a + 1, ids=True)[0]


# ---- F3 ----------------------------------------------------------------------------------------------------------------------------------------
def _st(kc, rk):
    n = kc.shape[0]
    z = torch.zeros(n, 4)
    return dict(o=z.clone(), d=z.clone(), kc=kc, g=z.clone(), rv=None, rk=rk)


def test_the_core_tune_judges_the_raw_k_residual_by_the_precise_k_contract():
    from flliper.srt.layers import gdn_core_tune as ct

    g = torch.Generator().manual_seed(5)
    k = torch.randn(8, 64, generator=g).to(torch.bfloat16)
    rk = (torch.randn(8, 64, generator=g) * 2.0 ** -10)            # the residual: below one bf16 ulp of k
    ref = _st(k.clone(), rk.clone())
    up = (k.view(torch.int16) + torch.where(k >= 0, 1, -1).to(torch.int16)).view(torch.bfloat16)   # one bf16 ulp away from zero on every 5th element, the residual compensates
    k2, rk2 = k.clone(), rk.clone()
    sel = torch.zeros_like(k, dtype=torch.bool)
    sel[:, ::5] = True
    k2[sel] = up[sel]
    rk2[sel] = rk[sel] + (k[sel].float() - up[sel].float())
    got = _st(k2, rk2)
    assert tol.tol_pair(rk, rk2)[0] is False                      # the residual alone moved by ulp(k): the old per-field verdict refused this
    assert ct._differs(ref, got) == []                            # the sum k + rk is the same: inside the contract
    rk3 = rk2.clone()
    rk3[0, 0] += 0.5                                              # a real error in the precise k
    assert ct._differs(ref, _st(k2, rk3)) == ["raw k cache"]


# ---- F2 ----------------------------------------------------------------------------------------------------------------------------------------
def test_verify_conv_direct_judges_by_the_tolerance_and_keeps_the_pool_check_exact():
    from flliper.srt.layers.attention.linear import verify_conv_direct as vcd

    src = inspect.getsource(vcd)
    assert "_same_bits" not in src and "tol_pair" in src and "_bytes_untouched" in src
    a = torch.randn(4, 8)
    assert vcd._bytes_untouched(a, a.clone()) and not vcd._bytes_untouched(a, a * (1 + 2.0 ** -20))


# ---- F5 / F6 ------------------------------------------------------------------------------------------------------------------------------------
def test_the_chunk_height_the_kernel_runs_is_clamped_by_the_tile_and_the_descent_skips_the_same_compile():
    from flliper.srt.layers import hc_read_fused as hr

    assert hr.rm_height(64, 16) == 16 and hr.rm_height(32, 16) == 16 and hr.rm_height(32, 48) == 32 and hr.rm_height(64, 48) == 48
    src = inspect.getsource(hr.phases_tune)
    assert "rm_seen" in src and "rm_height(val, sig[1])" in src       # F5: eff <= base or already timed -> skipped
    body = src[src.index("run(trial)") - 200: src.index("run(trial)") + 600]
    assert "try:" in body and "except Exception" in body              # F6: a candidate that raises is refused, the descent goes on
