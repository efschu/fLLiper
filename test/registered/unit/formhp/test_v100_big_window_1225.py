# SPDX-License-Identifier: Apache-2.0
"""FLLIPER_FORMHP_PFHYB_CPU_MAX_ROWS: from so many rows on a wide pass streams every cold expert and leaves the CPU nothing. 6144 where experts are small; no limit where a pass costs its distinct experts (the
422B: 7 041 rows took twice as long as 5 280, with all 9 626 experts on the link instead of 3 000)."""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("FLLIPER_FORMHP_PFHYB_WAIT_MEASURED", "0")

import pytest  # noqa: E402

from test_formhp_pfhyb_bigwindow_1029 import _hyb  # noqa: E402
from flliper.srt import formhp_plan as FP  # noqa: E402
from flliper.srt.layers.moe import formhp_pfhyb as HY  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

SWITCH = "FLLIPER_FORMHP_PFHYB_CPU_MAX_ROWS"


def _drops(T):
    h = _hyb()
    h.freeze(T, 0.1)
    kept, drop, _ = h.select(0, list(range(12)), T)
    assert sorted(kept + drop) == list(range(12))
    return bool(drop), h


@pytest.mark.parametrize("raw, saturates, limit", [(None, True, 0), ("", True, 0), (None, False, 6144), ("0", False, 0), ("6144", True, 6144), ("9000", True, 9000), ("9000", False, 9000), ("x", True, 6144)])
def test_the_limit(monkeypatch, raw, saturates, limit):
    monkeypatch.delenv(SWITCH, raising=False)
    if raw is not None:
        monkeypatch.setenv(SWITCH, raw)
    monkeypatch.setattr(FP, "model_profile", lambda: {"pass_saturates": saturates})
    assert HY.cpu_max_rows() == limit
    for T in (4096, 6143, 6144, 8192, 16384):
        assert _drops(T)[0] is (not limit or T < limit), T


def test_without_a_plan_the_rule_stands(monkeypatch):
    monkeypatch.delenv(SWITCH, raising=False)
    for prof in (None, lambda: 1 / 0):
        monkeypatch.setattr(FP, "model_profile", prof)
        assert HY.cpu_max_rows() == 6144


def test_it_is_turned_in_the_running_server_and_the_line_says_so(monkeypatch):
    from flliper.srt import formhp_pf2b_switches as sw

    assert SWITCH in sw.NAMES
    monkeypatch.setattr(FP, "model_profile", lambda: {"pass_saturates": True})
    monkeypatch.delenv(SWITCH, raising=False)
    for raw, big in ((None, False), ("6144", True), ("0", False)):
        if raw is not None:
            monkeypatch.setenv(SWITCH, raw)
        drop, h = _drops(8353)
        assert drop is not big
        h.note_window(12, 12, 0, 0.0)
        assert ("big_window=stream-all(T>=6144" in h.end_round(1, 8353)) is big
