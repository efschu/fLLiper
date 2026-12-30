"""v100 2c:
on the prompt kernels' path a prefill pass's conv, SiLU, q / k L2 norms and decay / beta prep run as ONE
kernel reading the in-projection's bf16 rows in place (Basalt gdp_conv_prep_rows_kernel, ops.cu:293-357, ADAPTED: bf16 proj), and the
gated group norm as ONE kernel reading the bf16 gate (Basalt gdp_gate_norm_kernel, ops.cu:682-713, ADAPTED: bf16 gate in, bf16 y out).
No card here (the nvcc build for sm_120 is test_v100_gdp_prompt_scan_1221's compile probe, which now holds both adapted kernels):

  * the adapted conv prep's fp32 form (gdp_prompt_basalt.conv_prep_reference) = the conv chain of today's path (GDPMixer._conv_chain, fp32
    rows, no rounding) followed by gdp_prep's form -- and its new tail = the conv chain's, bit for bit (GDPMixer.new_tail);
  * the adapted gated norm's form (gate_norm_reference) = the torch chain of GDPMixer.forward (equal or one bf16 step);
  * the boot selftest (gdp_conv_prep_selftest) holds with the forms in place of the kernels -- strided bf16 rows and gate, the 2b path
    (conv kernel's bf16 output widened + gdp_prep) named -- and STOPS a wrong kernel;
  * GDPMixer.prep_fits: never on CPU, off with FLLIPER_ML5_GDP_CONV_PREP=0;
  * MUTANTS: the taps read newest first in the conv prep; the norm over the sum instead of the mean -- caught.
"""
import os
import sys
import types

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nc_ref as R  # noqa: E402

from flliper.jit_kernel import gdp_prompt_basalt as gpb  # noqa: E402
from flliper.srt.configs.mistral_large_5 import mistral_large_5_config_from_params  # noqa: E402
from flliper.srt.models import mistral_large_5 as M  # noqa: E402


def _mixer(monkeypatch):
    monkeypatch.setenv("FLLIPER_ML5_MXFP8", "0")
    p = R.small_params(dim=128)
    p["gdp"] = dict(p["gdp"], n_qk_heads=2, n_v_heads=2, qk_head_dim=gpb.GDP_K, v_head_dim=gpb.GDP_V, conv_kernel_size=4,
                    num_householder=3)
    cfg = mistral_large_5_config_from_params(p)
    m = M.GDPMixer(cfg, torch.bfloat16)
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for n, par in m.named_parameters():
            par.copy_((torch.randn(par.shape, generator=g, dtype=torch.float32) * (0.5 if "conv1d" in n else 0.2)).to(par.dtype))
    return m


def _fns():
    def prep(conv, ab, a_log, dt_bias, h, n, lower):
        gpb.prep_reference(conv, ab, a_log, dt_bias, h, n, lower)

    return {"conv_prep": gpb.conv_prep_reference, "gate_norm": gpb.gate_norm_reference, "prep": prep}


def test_the_conv_prep_form_is_todays_conv_chain_then_prep(monkeypatch):
    m = _mixer(monkeypatch)
    h, r = m.h, m.r
    c = int(m.q_conv1d.shape[0]) + int(m.k_conv1d.shape[0]) + int(m.v_conv1d.shape[0])
    g = torch.Generator().manual_seed(1)
    for rows in (1, 2, 5, 40):
        raw = torch.randn(rows, c, generator=g, dtype=torch.float32)
        for tail in (None, torch.randn(3, c, generator=g, dtype=torch.float32)):
            decay, beta_l = torch.randn(rows, h, generator=g) * 2.0, torch.randn(rows, h * r, generator=g) * 2.0
            tail32 = tail if tail is not None else torch.zeros(3, c)
            ab_a = gpb.ab_rows(decay, beta_l, h, r)
            conv_a = gpb.conv_prep_reference(raw, m._conv_taps32(raw.device), tail32, ab_a, m.A_log, m.dt_bias, h, r)
            mixed, tail_b = m._conv_chain(raw, tail)                         # today's conv (fp32 rows: no rounding)
            conv_b, ab_b = gpb.pack_rows(mixed, decay, beta_l, h, r)
            gpb.prep_reference(conv_b, ab_b, m.A_log, m.dt_bias, h, r)
            assert M._rel_floor(conv_a, conv_b) < 1e-6, (rows, tail is None, M._rel_floor(conv_a, conv_b))
            assert torch.equal(ab_a[:, : h * (1 + r)], ab_b[:, : h * (1 + r)])
            assert torch.equal(M.GDPMixer.new_tail(tail, raw), tail_b), (rows, tail is None)


def test_the_gate_norm_form_is_the_forward_chain(monkeypatch):
    m = _mixer(monkeypatch)
    g = torch.Generator().manual_seed(2)
    x = torch.randn(33, m.h * m.vd, generator=g, dtype=torch.float32)
    gate = (torch.randn(33, m.h * m.vd + 16, generator=g, dtype=torch.float32) * 2.0).to(torch.bfloat16)[:, 16:]
    w = m.o_norm.float()
    y_a = gpb.gate_norm_reference(x, gate, w, float(m.eps), m.h)
    y_t = (x * torch.nn.functional.silu(gate.float())).reshape(33, m.h, m.vd)
    y_t = y_t * torch.rsqrt(y_t.pow(2).mean(-1, keepdim=True) + m.eps)
    y_t = (y_t.reshape(33, m.h * m.vd) * w).to(torch.bfloat16)
    n_diff, worst = M._bf16_steps(y_a, y_t)
    assert worst <= 1.0 + 1e-6, (n_diff, worst)


def test_the_selftest_holds_the_forms_and_stops_wrong_kernels(monkeypatch):
    m = _mixer(monkeypatch)
    txt = M.gdp_conv_prep_selftest(m, "cpu", rows=24, fns=_fns())
    assert "against its fp32 form" in txt and "tail = the conv kernel's" in txt, txt

    def newest_first(proj, w, state, ab, a_log, dt_bias, heads, n, lower):    # MUTANT: the taps read newest first
        return gpb.conv_prep_reference(proj, w.flip(-1), state, ab, a_log, dt_bias, heads, n, lower)

    with pytest.raises(RuntimeError, match="GDP-CONV-PREP SELFTEST: the adapted conv prep against its fp32 form"):
        M.gdp_conv_prep_selftest(m, "cpu", rows=24, fns=dict(_fns(), conv_prep=newest_first))

    def sum_not_mean(x, gate, w, eps, heads):                                  # MUTANT: the norm over the sum of squares
        g = gate.float()
        t = (x.float() * (g / (1.0 + torch.exp(-g)))).view(x.shape[0], heads, gpb.GDP_V)
        return (t / torch.sqrt((t * t).sum(-1, keepdim=True) + eps) * w.view(1, heads, gpb.GDP_V)).reshape(x.shape[0], -1).to(torch.bfloat16)

    with pytest.raises(RuntimeError, match="gated norm differs"):
        M.gdp_conv_prep_selftest(m, "cpu", rows=24, fns=dict(_fns(), gate_norm=sum_not_mean))


def test_a_wrong_2b_path_is_no_way_back(monkeypatch):
    """nemochonk-1222: a failure hands the pass to 2b's form, so that one is held to the fp32 form first."""
    m = _mixer(monkeypatch)
    fns = _fns()
    good = fns["prep"]

    def off(conv, *rest):
        good(conv, *rest)
        conv.mul_(1.1)

    with pytest.raises(RuntimeError, match=r"^GDP-CONV-PREP: 2b's path is .* from the fp32 form itself .*no way back"):
        M.gdp_conv_prep_selftest(m, "cpu", rows=24, fns=dict(fns, prep=off))


def test_prep_fits_never_on_cpu_and_follows_the_switch(monkeypatch):
    m = _mixer(monkeypatch)
    raw = torch.zeros(4, int(m.q_conv1d.shape[0]) + int(m.k_conv1d.shape[0]) + int(m.v_conv1d.shape[0]), dtype=torch.bfloat16)
    gate = torch.zeros(4, m.h * m.vd, dtype=torch.bfloat16)
    monkeypatch.delenv("FLLIPER_ML5_GDP_CONV_PREP", raising=False)
    assert M.gdp_conv_prep_on(), "on by default"
    assert not m.prep_fits(raw, gate), "CPU"
    monkeypatch.setenv("FLLIPER_ML5_GDP_CONV_PREP", "0")
    assert not M.gdp_conv_prep_on()
