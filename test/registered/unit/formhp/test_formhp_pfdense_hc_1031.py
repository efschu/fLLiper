# SPDX-License-Identifier: Apache-2.0
"""formhp-hcfuse-1031: FORMHP-PFDENSE names how much of ``other_ex_moe`` the hyper-connection steps are (CPU only).

Metal (formb227, 11136 rows): ``other_ex_moe=2195.0/2646.7`` ms is "the layer less its children less moe.window" -- HC mixing, prepare / post,
router, anything that is a method and not a module -- not HC alone. The hyper-connection kernels (hyperconnection.py) now open explicit
``hc.*`` spans (apply / norm / mix down / silu+up / gate / combine / fused read / fused mix) on the sampled prefill pass; the line adds
``hc.total`` (their sum) and ``other_ex_moe_ex_hc`` (what is left). Unsampled passes pay one global load and one flag check.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_pfdense as pf
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def test_unsampled_pass_opens_no_span():
    pf._PFDENSE = None
    assert pf.sp_begin() is None
    pf.sp_end(None, "hc.norm")   # no instrument, no token: nothing happens
    p = pf.PfDense(cuda=False, emit=lambda _l: None)
    pf._PFDENSE = p
    try:
        assert p.active is False and pf.sp_begin() is None
    finally:
        pf._PFDENSE = None


def test_line_splits_other_ex_moe_into_hc_and_the_rest():
    lines = []
    p = pf.PfDense(cuda=False, emit=lines.append)
    p.layers = 1
    pf._PFDENSE = p
    try:
        p.active, p.rows = True, 4096
        tok = pf.sp_begin()
        assert tok is not None
        pf.sp_end(tok, "hc.norm")
        # the layer: 100 ms, its children 10 ms, the MoE window 50 ms -> other 90, other_ex_moe 40; hc spans 25 ms in total
        p._rec = [("lin.layer", None, None, 0.0, 0.100), ("lin.linear_attn", None, None, 0.0, 0.010), ("moe.window", None, None, 0.0, 0.050),
                  ("hc.norm", None, None, 0.0, 0.005), ("hc.mix_down", None, None, 0.0, 0.012), ("hc.combine", None, None, 0.0, 0.008)]
        line = p.end()
    finally:
        pf._PFDENSE = None
    assert line is not None and lines and "other_ex_moe=" in line
    def fig(key):
        return float(line.split(f" {key}=")[1].split("/")[0])
    assert abs(fig("other_ex_moe") - 40.0) < 1e-6
    assert abs(fig("hc.total") - 25.0) < 1e-6 and abs(fig("other_ex_moe_ex_hc") - 15.0) < 1e-6
    assert " hc.norm=" in line and " hc.mix_down=" in line and "hc.combine=" in line


def test_hyperconnection_spans_are_wired():
    import importlib
    import inspect

    src = inspect.getsource(importlib.import_module("flliper.srt.layers.hyperconnection"))
    for key in ("hc.read_fused", "hc.apply", "hc.norm", "hc.mix_fused", "hc.mix_unfused", "hc.mix_down", "hc.mix_silu_up", "hc.mix_gate", "hc.combine"):
        assert f'"{key}"' in src, key
