# SPDX-License-Identifier: Apache-2.0
"""desk/formhp-prefill-w4a16-1030: the routed experts compute W4A16 in decode AND prefill on every card and every path by default.

The rule 29./30.10.: precision as in the original checkpoint; W4A4 / W4A8 are only
MEASURED, never the serving default. Found in formb208 (bc166d928): the arena switch was already w4a16, but the 5090 prefill default
``FLLIPER_FORMHP_EXP_PREFILL_5090=w4a4`` kept the PFFP4 cold ring (NVFP4 activations, FP4 tensor cores) in force
(``FORMHP-PFFP4 ... path=fused``), while the switches line read ``pf_fp4=off`` (that is the RESIDENT-arena switch).

Pinned here (CPU only): the defaults; no card x phase x row count and no cold ring runs W4A4 / W4A8 without a switch; the explicit
measurement switch still reaches PFFP4; the switches line names the cold ring; the FORMHP-PRECISION ``cold_ring`` field reports
what ``attach_pffp4`` put in force (incl. a runtime FALLBACK), not what the switches would allow.
"""

from __future__ import annotations

import types

import pytest
import torch

from flliper.srt import formhp_precision as FP
from flliper.srt.layers.moe import formhp_exprec as xp
from flliper.srt.layers.moe import formhp_pffp4 as P
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

ENV_ALL = list(xp.ENV.values()) + [xp.MASTER_ENV, xp.W16_KERNEL_ENV, xp.PF_FP4_ENV, xp.PF_WAVE_ENV, xp.ON_FAIL_ENV,
                                   xp.ARENA_5090_PREFILL_ENV, xp.ARENA_3080_PREFILL_ENV, "FLLIPER_FORMHP_PFFP4"]


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for n in ENV_ALL:
        monkeypatch.delenv(n, raising=False)
    monkeypatch.setattr(P, "_COLD_RING", {})
    yield


class _H:
    def __init__(self, rows):
        self.device = torch.device("cuda", 0)
        self.shape = (rows, 2560)


@pytest.fixture
def card(monkeypatch):
    c = {"c": xp.CARD_5090}
    monkeypatch.setattr(xp, "card_of", lambda dev: c["c"])
    monkeypatch.setattr(xp, "_capturing", lambda: False)
    monkeypatch.setattr(xp, "_pffp4_engine", lambda dev: object())
    monkeypatch.setattr(xp, "_FAILED", {})
    return c


def _decide(rows, phase):
    with xp.phase_scope(phase):
        return xp.decide(_H(rows))


def test_defaults_are_w4a16_everywhere():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_EXP_PREFILL_5090.get() == "w4a16"
    assert xp.DEFAULTS[(xp.CARD_5090, xp.PREFILL)] == xp.W4A16
    for c in xp.CARDS:
        for p in xp.PHASES:
            assert xp.configured(c, p) == xp.W4A16, (c, p)
            assert xp.effective_prefill(c) == (xp.W4A16, None), c
    assert xp.cold_ring_configured() == "w4a16/convert"
    assert "5090.prefill.cold_ring=w4a16/convert" in xp.summary_line() and "5090.prefill=w4a16" in xp.summary_line()


@pytest.mark.parametrize("c", [xp.CARD_5090, xp.CARD_3080])
@pytest.mark.parametrize("rows", [1, 8, 48, 64, 65, 512, 2048, 16384])
def test_no_call_leaves_marlin_w4a16_by_default(card, c, rows):
    card["c"] = c
    for p in xp.PHASES:
        assert _decide(rows, p) is None, (c, rows, p)
    assert _decide(rows, None) is None   # the row rule without a published phase


def test_cold_ring_does_not_attach_by_default_and_the_bench_switch_reaches_it(monkeypatch):
    said = []
    cs = types.SimpleNamespace(device=torch.device("cpu"))
    assert P.attach_pffp4(cs, emit=said.append) is None
    assert "off (expert precision 5090 prefill = w4a16" in said[-1] and "tier call (w4a16/marlin" in said[-1]
    assert P.cold_ring_state("cpu") == ("convert", "5090 prefill = w4a16")
    monkeypatch.setenv("FLLIPER_FORMHP_EXP_PREFILL_5090", "w4a4")   # explicit measurement switch
    assert xp.cold_ring_configured() == "w4a4/pffp4"
    assert P.attach_pffp4(cs, emit=said.append) is None and "not a CUDA card" in said[-1]   # went on to the card check
    monkeypatch.setenv(xp.MASTER_ENV, "0")   # Notaus wins
    assert P.attach_pffp4(cs, emit=said.append) is None and "5090 prefill = w4a16" in said[-1]


def test_precision_cold_ring_reports_what_runs(monkeypatch):
    dev = torch.device("cuda", 0)
    got = {"decode": ("w4a16", "marlin"), "prefill": ("w4a16", "marlin")}
    assert FP.cold_ring_label(dev, got) == "none"   # attach never ran for this card
    P._COLD_RING["cuda:0"] = "5090 prefill = w4a16"
    assert FP.cold_ring_label(dev, got) == "w4a16/convert+marlin"
    fz = types.SimpleNamespace(ready=True, reason="")
    P._COLD_RING["cuda:0"] = fz
    assert FP.cold_ring_label(dev, got) == "w4a4/pffp4"
    fz.ready, fz.reason = False, "a/b over bound"   # runtime FALLBACK: the waves convert + take the arena's tier call
    assert P.cold_ring_state(dev) == ("convert", "FALLBACK: a/b over bound")
    assert FP.cold_ring_label(dev, got) == "w4a16/convert+marlin"
    assert FP.cold_ring_label(dev, {"prefill": ("w4a8", "marlin_w4a8")}) == "w4a8/convert+marlin_w4a8"


def test_precision_experts_part_has_no_w4a4_by_default(monkeypatch):
    monkeypatch.setattr(xp, "card_of", lambda dev: xp.CARD_5090)
    monkeypatch.setattr(xp, "in_force", lambda dev: {"decode": ("w4a16", "marlin"), "prefill": ("w4a16", "marlin")})
    P._COLD_RING["cuda:0"] = "5090 prefill = w4a16"
    card, s = FP.experts_part(torch.device("cuda", 0))
    assert card == "5090"
    assert s == "5090:decode=w4a16/marlin,prefill=w4a16/marlin,arena_prefill=w4a16,cold_ring=w4a16/convert+marlin"
    assert "w4a4" not in s and "pffp4" not in s
