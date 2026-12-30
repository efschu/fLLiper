# SPDX-License-Identifier: Apache-2.0
"""formhp-pffp4decode-1030: the "pf_fp4 costs decode" regression was the per-layer slot plan, not pf_fp4.

Measured (formb199b A/B on image 1fc8d9fce, bs6 probe): pf_fp4=on wall 45.0 ms / door_wait 9.3 / cold 206, pf_fp4=off 32.9 / 1.8 /
75. Both boots decoded with Marlin W4A16 on the 5090 (``FORMHP-EXPREC role=host card=5090 phase=decode arith=w4a16 kernel=marlin``).
What differed was ``FORMHP-PLAN layer-slots``: host [52..509], expected cold 3.04 % -> 4.07 % (on) against host [87..184], 2.94 % ->
2.34 % (off), from the SAME heat prior (formb20, 5.373e7 lookups, byte-equal),
because each boot priced the layers with the FORMHP-TIER-COST entry the previous boot wrote: cpu 373.8+27.1 us (boot
0300084193da, read by five boots in a row) vs 93.11+74.39 (7823b8034dcb). pf_fp4's 0.082 GiB (6881 vs 6962 host expert-layers)
moves nothing. Fix: the window objective may not hand on a plan colder than the uniform counts (``allocate_layer_slots``).
The prior here is a drawn one (``formhp_heat_drawn_48x512.json.gz``, test_formhp_layerslots_1026): the same three cost sets go the
same three ways on it, with its own figures.

Prefill (30.10., formb202pd 5476 vs formb187 6437 tok/s): formb187 computed the RESIDENT 5090 experts with Marlin
W4A16 (image b07aeda1c3 has no exprec; 0 FORMHP-WP16 lines) and only the cold ring with PFFP4; since exprec the resident experts run
w4a4 through pffp4_resident (host_tier 209 -> 556 ms per 16k chunk, every other term equal). Pinned: resident w4a4 takes the int8
chain by default (PFFP4 over the arena is slower at every size), PFFP4 stays opt-in there, and the arena arithmetic can be set apart
from the cold ring (``FLLIPER_FORMHP_EXP_PREFILL_5090_ARENA``; w4a16 = the formb187 form).

Also pinned: the 10d5674b6 bound (``formhp_exprec.mapped_slots``) is reached only from the PFFP4 resident prefill -- never from the
exprec chain or the decode path (formb200 cohgate question 30.10.).
"""

from __future__ import annotations

import gzip
import json
import os

import numpy as np
import pytest
import torch

from flliper.srt import formhp_layer_slots as ls
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

PRIOR_GZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "formhp_heat_drawn_48x512.json.gz")


def _mk(h, p, c):
    return ls.BranchCosts(h[1], p[1], c[1], h[0], p[0], c[0], "log", 8)


#: the three FORMHP-TIER-COST entries as the boots logged them (fixed, per expert) host / peer / cpu
COST_0300084193DA = _mk((18.37, 2.235), (31.14, 4.774), (373.8, 27.1))   # read by 001158 (pf_fp4 on) and four boots before
COST_7823B8034DCB = _mk((3.536, 3.217), (44.84, 7.79), (93.11, 74.39))  # read by 002633 (pf_fp4 off)
COST_2F19CB7488C8 = _mk((18.66, 2.05), (55.2, 6.065), (211.4, 58.27))   # read by formb200 (pf_fp4 on)
UNI = {TIER_HOST: 143, TIER_PEER1: 138, TIER_PEER2: 136, TIER_CPU: 512 - 417}  # FORMHP-CONSTRUCT "tier slots=143 of 512"


def _heat():
    with gzip.open(PRIOR_GZ, "rt") as handle:
        d = json.load(handle)
    return np.array([d[str(l)] for l in range(len(d))], np.float64)


def _plan(heat, costs, host_units=6881, uniform=UNI):
    return ls.allocate_layer_slots(heat, {TIER_HOST: host_units, TIER_PEER1: 6644, TIER_PEER2: 6547}, num_experts=512, top_k=10,
                                   rows=(48,), costs=costs, uniform_slots=uniform)


def test_formb199b_tangent_is_refused_and_the_lookup_greedy_stands():
    heat = _heat()
    lp = _plan(heat, COST_0300084193DA)
    m = lp.metrics
    assert m["window_refused_share"] == pytest.approx(0.0381, abs=5e-4)  # (4.07 % in the boot, on its own prior)
    assert int(m["window_refused_host_max"]) == 509 and m["window_refused_share"] > m["window_refused_uniform_share"]
    h = lp.counts[TIER_HOST]
    assert int(h.max()) < 200 and m["after_share"] < m["before_share"]
    line = [ln for ln in ls.plan_lines(lp) if "REFUSED" in ln]
    assert line and "3.81%" in line[0] and "2.90%" in line[0]
    # the plan that stands is (within 1 %) as good as each OTHER measured cost set's own optimum
    curves = -np.sort(-heat, axis=1)
    g = 512 - lp.counts[TIER_CPU]
    for other in (COST_7823B8034DCB, COST_2F19CB7488C8):
        own = _plan(heat, other)
        t_here = float(ls.window_times(curves, h, g, other, n_peers=2, top_k=10)[0].sum())
        t_own = float(ls.window_times(curves, own.counts[TIER_HOST], 512 - own.counts[TIER_CPU], other, n_peers=2,
                                      top_k=10)[0].sum())
        assert t_here <= 1.01 * t_own, (t_here, t_own)


@pytest.mark.parametrize("costs,host_lo,host_hi", [(COST_7823B8034DCB, 88, 177), (COST_2F19CB7488C8, 104, 165)])
def test_plans_warmer_than_uniform_are_unchanged(costs, host_lo, host_hi):
    lp = _plan(_heat(), costs, host_units=6962 if costs is COST_7823B8034DCB else 6881)
    assert "window_refused_share" not in lp.metrics
    h = lp.counts[TIER_HOST]
    assert abs(int(h.min()) - host_lo) <= 3 and abs(int(h.max()) - host_hi) <= 3
    assert not [ln for ln in ls.plan_lines(lp) if "REFUSED" in ln]


def test_pf_fp4_budget_does_not_move_the_plan():
    heat = _heat()
    for c in (COST_0300084193DA, COST_7823B8034DCB):
        a, b = _plan(heat, c, 6881).metrics["after_share"], _plan(heat, c, 6962).metrics["after_share"]
        assert abs(a - b) < 1.5e-3


def test_guard_is_the_uniform_cold_share_exactly(monkeypatch):
    """Deterministic: an optimiser result colder than uniform by one lookup's worth is refused, one at uniform is kept (the guard's uniform reference
    alone: §70's greedy reference is switched off here -- it has its own test, test_formhp_hostslots_f1f2_1106)."""
    monkeypatch.setenv("FLLIPER_FORMHP_LAYERSLOTS_GUARD_GREEDY", "0")
    heat = _heat()
    curves = -np.sort(-heat, axis=1)
    g_uni = np.full(48, 417, np.int64)
    h_uni = np.full(48, 143, np.int64)
    calls = []

    def fake(cur, h, g, costs, **kw):
        calls.append(1)
        return fake.out

    monkeypatch.setattr(ls, "optimise_window", fake)
    fake.out = (h_uni, g_uni)  # exactly the uniform cold set: not colder -> kept
    lp = _plan(heat, COST_7823B8034DCB)
    assert "window_refused_share" not in lp.metrics and np.array_equal(lp.counts[TIER_HOST], h_uni)
    g_cold = g_uni.copy()
    g_cold[0] -= 1  # one more cold expert than uniform, same bytes elsewhere: colder
    fake.out = (h_uni, g_cold)
    lp = _plan(heat, COST_7823B8034DCB)
    assert "window_refused_share" in lp.metrics and not np.array_equal(lp.counts[TIER_HOST], h_uni)
    no_uni = _plan(heat, COST_7823B8034DCB, uniform=None)  # without the uniform counts there is no reference: unchanged
    assert "window_refused_share" not in no_uni.metrics and np.array_equal(no_uni.counts[TIER_HOST], h_uni)
    assert len(calls) == 3 and curves.shape == (48, 512)


def test_the_mapped_slot_bound_is_never_reached_from_the_exprec_chain(monkeypatch):
    from flliper.srt.layers.moe import formhp_exprec as xp

    def boom(*a, **k):
        raise AssertionError("mapped_slots reached outside the PFFP4 resident prefill")

    monkeypatch.setattr(xp, "mapped_slots", boom)
    seen = []
    monkeypatch.setattr(xp, "run_chain", lambda h, *a, **k: seen.append(int(h.shape[0])) or torch.zeros_like(h))
    h = torch.zeros(4, 128)
    for phase, arith in (("decode", "w4a4"), ("prefill", "w4a4"), ("prefill", "w4a8")):
        xp.masked_moe(h, object(), torch.zeros(4, 2, dtype=torch.int32), torch.ones(4, 2),
                      xp.Decision("5090", phase, arith, "exprec"))
    assert seen == [4, 4, 4]


# ---------------------------------------------------------------------------------------------------------------------------------
# prefill: the resident 5090 chain (formhp-pffp4decode-1030 part 2)
# ---------------------------------------------------------------------------------------------------------------------------------
class _H:
    """Stands for a CUDA hidden-state tensor: decide() reads only its device and row count."""

    def __init__(self, rows):
        self.device = torch.device("cuda", 0)
        self.shape = (rows, 2560)


@pytest.fixture
def card5090(monkeypatch):
    from flliper.srt.layers.moe import formhp_exprec as xp

    for n in list(xp.ENV.values()) + [xp.MASTER_ENV, xp.W16_KERNEL_ENV, xp.PF_FP4_ENV, xp.ARENA_5090_PREFILL_ENV,
                                      xp.ARENA_3080_PREFILL_ENV]:
        monkeypatch.delenv(n, raising=False)
    card = {"c": xp.CARD_5090}
    monkeypatch.setattr(xp, "card_of", lambda dev: card["c"])
    monkeypatch.setattr(xp, "_capturing", lambda: False)
    monkeypatch.setattr(xp, "_pffp4_engine", lambda dev: object())
    monkeypatch.setattr(xp, "_FAILED", {})
    return xp, card


def _decide(xp, rows, phase):
    with xp.phase_scope(phase) if hasattr(xp, "phase_scope") else _scope(xp, phase):
        return xp.decide(_H(rows))


class _scope:
    def __init__(self, xp, phase):
        self.xp, self.phase = xp, phase

    def __enter__(self):
        self.tok = self.xp._scope.set(self.phase)

    def __exit__(self, *a):
        self.xp._scope.reset(self.tok)


def test_resident_5090_prefill_w4a4_takes_the_int8_chain_when_the_arena_follows(card5090, monkeypatch):
    """formhp-prec12-1030: the arena default is w4a16 (Marlin); "follow" gives the pffp4decode-1030 behaviour (w4a4 int8 chain)."""
    xp, _ = card5090
    for rows in (512, 2048, 8192, 16384):
        assert _decide(xp, rows, xp.PREFILL) is None, rows   # default: Marlin W4A16, the unchanged call
    assert "pf_fp4=off" in xp.summary_line() and "5090.prefill.arena=w4a16" in xp.summary_line()
    monkeypatch.setenv(xp.ARENA_5090_PREFILL_ENV, "follow")
    assert _decide(xp, 8192, xp.PREFILL) is None   # desk/formhp-prefill-w4a16-1030: follow = the w4a16 prefill default
    monkeypatch.setenv("FLLIPER_FORMHP_EXP_PREFILL_5090", "w4a4")   # the measurement switch
    for rows in (512, 2048, 8192, 16384):
        d = _decide(xp, rows, xp.PREFILL)
        assert d is not None and (d.arith, d.kernel) == (xp.W4A4, "exprec"), (rows, d)
    assert not xp.pf_fp4_on()
    assert "5090.prefill.arena=follow" in xp.summary_line()


def test_resident_pffp4_stays_opt_in(card5090, monkeypatch):
    xp, _ = card5090
    monkeypatch.setenv("FLLIPER_FORMHP_EXP_PREFILL_5090", "w4a4")   # desk/formhp-prefill-w4a16-1030: measurement only
    monkeypatch.setenv(xp.PF_FP4_ENV, "1")
    assert _decide(xp, 2048, xp.PREFILL) is None   # formhp-prec12-1030: the w4a16 arena default wins over the PFFP4 opt-in
    monkeypatch.setenv(xp.ARENA_5090_PREFILL_ENV, "follow")
    assert _decide(xp, 2048, xp.PREFILL).kernel == "pffp4"
    assert _decide(xp, 256, xp.PREFILL).kernel == "exprec"  # below PF_FP4_MIN_ROWS as before


def test_environ_default_is_off():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_EXPREC_PF_FP4.get() is False
    assert envs.FLLIPER_FORMHP_EXP_PREFILL_5090_ARENA.get() == "w4a16"   # formhp-prec12-1030
    assert envs.FLLIPER_FORMHP_EXP_PREFILL_3080_ARENA.get() == ""


def test_arena_w4a16_is_the_formb187_form_and_keeps_the_pffp4_cold_ring(card5090, monkeypatch):
    xp, card = card5090
    from flliper.srt.layers.moe import formhp_pffp4 as pf

    monkeypatch.setenv(xp.ARENA_5090_PREFILL_ENV, "w4a16")
    # desk/formhp-prefill-w4a16-1030: the formb187 form (cold ring PFFP4 W4A4) is a MEASUREMENT now, reached by the explicit switch
    monkeypatch.setenv("FLLIPER_FORMHP_EXP_PREFILL_5090", "w4a4")
    assert _decide(xp, 8192, xp.PREFILL) is None  # Marlin W4A16, the unchanged call
    assert xp.configured(xp.CARD_5090, xp.PREFILL) == xp.W4A4  # the cold ring's switch is untouched ...
    said = []

    class _Cs:
        device = torch.device("cpu")

    assert pf.attach_pffp4(_Cs(), emit=said.append) is None
    assert "not a CUDA card" in said[-1]  # ... so the PFFP4 cold ring still attaches (it went on to the card check)
    d = _decide(xp, 8, xp.DECODE)
    assert d is None  # decode stays w4a16 Marlin
    card["c"] = xp.CARD_3080
    assert _decide(xp, 8192, xp.PREFILL) is None  # the 3080 prefill keeps its own switch (w4a16)
    monkeypatch.setenv(xp.ARENA_5090_PREFILL_ENV, "w4a8")
    card["c"] = xp.CARD_5090
    assert _decide(xp, 8192, xp.PREFILL).arith == xp.W4A8
    monkeypatch.setenv(xp.MASTER_ENV, "0")
    assert _decide(xp, 8192, xp.PREFILL) is None  # Notaus wins


def test_arena_switch_wrong_value_is_named(card5090, monkeypatch):
    xp, _ = card5090
    monkeypatch.setenv(xp.ARENA_5090_PREFILL_ENV, "w4a2")
    with pytest.raises(ValueError, match="FLLIPER_FORMHP_EXP_PREFILL_5090_ARENA"):
        _decide(xp, 8192, xp.PREFILL)
