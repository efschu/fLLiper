"""REAL_RUNNER 09.11. (V100 seat F10): no V100 segment holds a PLE layer (the V100 stage has no PLE port) -- a hard rule of the cut, in the
partition DP (``_range_ok``) and in the segment refinement; the 5090 / 3080 take PLE layers as before; the layer set is configurable."""

from __future__ import annotations

import pytest

from flliper.srt import formhp_pf2b_stages as S
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

# vramask-1110: these planner cases reason about plans WITH V100 cards -> they say so, explicitly (conftest ``v100_measured``: a measured free figure stands in for the seat's answer)
pytestmark = pytest.mark.usefixtures("v100_measured")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in (S.ENV, S.RUNNER_ENV, S.ORDER_ENV, "FLLIPER_FORMHP_PF2B_PLE_LAYERS"):
        monkeypatch.delenv(k, raising=False)
    S.reset_for_tests()
    S.set_ple_layers({1})
    yield
    S.set_ple_layers({1})
    S.reset_for_tests()


def test_range_ok_refuses_a_v100_range_with_the_ple_layer():
    fam = S.families()
    assert not S._range_ok("v100a", fam, 0, 3)
    assert not S._range_ok("v100b", fam, 1, 2)
    assert S._range_ok("v100a", fam, 0, 1) and S._range_ok("v100b", fam, 4, 7)
    assert S._range_ok("3080a", fam, 0, 3) and S._range_ok("5090", fam, 0, 3)


@pytest.mark.parametrize("prefix0", [0, 32768])
def test_no_plan_puts_the_ple_layer_on_a_v100(prefix0):
    p = S.plan([13440] * 5, prefix0)
    assert p.verdict == "stages", p.reason
    for st in p.stages:
        if st.card in S.V100_CARDS:
            assert not (st.l0 <= 1 < st.l1), (st, p.stages)
    # Decision 11.11.: the standard planner plans over ALL cards of the form -- every pool card holds layers, none is wall-dropped; the expected cards
    # follow the FORM's rates (both V100s measured via the fixture), never a hardwired count. ``_range_ok`` still pins the GDN-only rule per card (above).
    rs = S.rates()                                                    # the same figures the order-less plan priced with
    assert {st.card for st in p.stages if st.layers} == {c for c in rs if c not in rs.unmeasured}


def test_env_override_moves_the_rule(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_PLE_LAYERS", "5")
    fam = S.families()
    assert S._range_ok("v100a", fam, 0, 3) and not S._range_ok("v100a", fam, 4, 7)
