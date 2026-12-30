# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1225: a partner card's posts beyond its runtime post as one measured figure (FLLIPER_FORMHP_PEER_SIDE_MIB); unset = the single estimates."""
import pytest

from flliper.srt import formhp_plan as FP
from flliper.srt import formhp_vram_ledger as VL
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _cards(monkeypatch, value):
    monkeypatch.setattr(VL, "_foreign_cards", lambda: {2})
    monkeypatch.setattr(FP, "peer_relief_block_mib", lambda cards=None, seat=None: (760.0, "test"))
    if value is None:
        monkeypatch.delenv(FP.PEER_SIDE_ENV, raising=False)
    else:
        monkeypatch.setenv(FP.PEER_SIDE_ENV, value)
    pl = VL.plan_ledger(key="t", totals_mib=(32607, 20480, 16144), user_reserve_mib=(0, 0, 0), roles=("host", "peer", "peer"), path="/nirgends/x.json", names=("host", "peer1", "v100a"),
                        peer_ladder_rungs=8)
    return [dict(c.side_mib) for c in pl.cards]


def test_the_measured_figure_takes_the_estimates_place(monkeypatch):
    old, new = _cards(monkeypatch, None), _cards(monkeypatch, "peer:330,v100:338")
    assert old[1][FP.PEER_RELIEF_ITEM] == 760 and FP.PEER_SIDE_MEASURED_ITEM not in old[1] and len(old[2]) >= 2
    assert new[1] == {FP.PEER_SIDE_MEASURED_ITEM: 330} and new[2] == {FP.PEER_SIDE_MEASURED_ITEM: 338, FP.V100_STATION_ITEM: 46}      # (the landing area is no part of what was measured)
    assert new[0] == old[0]                                                     # the 5090's posts are not touched


@pytest.mark.parametrize("value", ["", "peer:x", "host:5"])
def test_nothing_readable_keeps_the_estimates(monkeypatch, value):
    assert _cards(monkeypatch, value)[1:] == _cards(monkeypatch, None)[1:]


def test_the_item_has_a_phase_of_its_own():
    assert VL._TERM_PHASE[FP.PEER_SIDE_MEASURED_ITEM] == "serve"
