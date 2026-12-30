# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1225: FLLIPER_FORMHP_PASS_POST_MIB books a larger prefill post, never a smaller one, and only where a post is booked at all."""
import pytest

from flliper.srt import formhp_vram_ledger as VL
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


@pytest.mark.parametrize("asked,want", [("", 2574), ("4622", 4622), ("1000", 2574), ("x", 2574), ("-5", 2574)])
def test_the_post_grows_and_never_shrinks(monkeypatch, asked, want):
    monkeypatch.setattr(VL, "_model_profile", lambda: {"side_by_need": True, "pass_mib_at_4096": 2574.0})
    monkeypatch.setattr(VL, "room_lender_armed", lambda: False)
    monkeypatch.setenv(VL.PASS_POST_ENV, asked)
    assert VL.pass_post_mib(4096) == want


def test_no_post_where_none_is_booked(monkeypatch):
    monkeypatch.setenv(VL.PASS_POST_ENV, "4622")
    monkeypatch.setattr(VL, "room_lender_armed", lambda: True)
    monkeypatch.setattr(VL, "_model_profile", lambda: {"side_by_need": True, "pass_mib_at_4096": 2574.0})
    assert VL.pass_post_mib(4096) == 0
    monkeypatch.setattr(VL, "room_lender_armed", lambda: False)
    monkeypatch.setattr(VL, "_model_profile", lambda: {"side_by_need": True})
    assert VL.pass_post_mib(4096) == 0
