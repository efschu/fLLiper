# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1225: a prompt's rest that clears the hard budget is not cut in two for the plan line (an agent's step of 5 124 rows on the 422B: 2 x 2 562 rows, 1.0 s of each before the first row)."""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as CF  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
MIB = 1 << 20
need = lambda r: int(r * 0.8 * MIB)  # noqa: E731


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.delenv(CF.WHOLE_REST_ENV, raising=False)
    monkeypatch.setattr(CF, "chunk_fit_soft_plan_on", lambda: True)


@pytest.mark.parametrize("rest,cap,hard,want", [
    (5124, 6144, 4110, 5124),      # fits the hard budget: one pass
    (5124, 6144, 4000, 4096),      # one MiB short is short: the hard line stands
    (5124, 4096, 9999, 4096),      # above the cap: as before
    (3000, 6144, 4110, 4096),      # no longer than what fits already
    (None, 6144, 4110, 4096), (5124, 6144, None, 4096)])
def test_the_rest_goes_in_one_pass_only_where_the_hard_budget_carries_it(rest, cap, hard, want):
    assert CF.whole_rest(4096, rest, cap, 1, need, None if hard is None else hard * MIB) == want


def test_the_page_rounds_up_and_the_rounded_width_is_what_is_priced():
    assert CF.whole_rest(4096, 5000, 6144, 64, need, need(5056)) == 5056
    assert CF.whole_rest(4096, 5000, 6144, 64, need, need(5056) - 1) == 4096


def test_both_switches_cut_as_before(monkeypatch):
    monkeypatch.setenv(CF.WHOLE_REST_ENV, "0")
    assert CF.whole_rest(4096, 5124, 6144, 1, need, 9999 * MIB) == 4096
    monkeypatch.delenv(CF.WHOLE_REST_ENV)
    monkeypatch.setattr(CF, "chunk_fit_soft_plan_on", lambda: False)
    assert CF.whole_rest(4096, 5124, 6144, 1, need, 9999 * MIB) == 4096
