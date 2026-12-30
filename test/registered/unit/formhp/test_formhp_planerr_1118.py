# SPDX-License-Identifier: Apache-2.0
"""formhp-holdsnap-1118 / formhp-planerr-1118 (P2B25 f5f9d9f7df: 'dictionary changed size during iteration' in _live_holds disabled the cascade for the boot):
(1) _live_holds iterates a copy (a dict whose live iteration raises still yields the set); (2) an error while only planning (idle, no job, nothing written) is recovered,
counted and the cascade stays on; a job in flight / an OOM / the switch off -> the old disable path (False); more than PLAN_ERR_MAX -> False."""
from __future__ import annotations

import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
from types import SimpleNamespace  # noqa: E402

from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402


class _Racy(dict):
    def items(self):
        raise RuntimeError("dictionary changed size during iteration")


def test_live_holds_iterates_a_copy():
    holds = _Racy({(3, 4): time.monotonic() + 30, (5, 4): time.monotonic() - 1})
    assert SC.CascadeSwapDriver._live_holds(SimpleNamespace(v100_hold=holds)) == frozenset({(3, 4)})


def _drv(**kw):
    d = SC.CascadeSwapDriver.__new__(SC.CascadeSwapDriver)
    d.state = d.IDLE
    d.job = None
    d.skips = {}
    d._plan_cancel = lambda: None
    for k, v in kw.items():
        setattr(d, k, v)
    return d


def test_plan_error_is_recovered(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PLAN_ERROR_RECOVER", raising=False)
    d = _drv()
    assert SC.CascadeSwapDriver._plan_error_recover(d, RuntimeError("dictionary changed size during iteration"))
    assert d.skips["plan_error_recovered"] == 1


def test_not_recovered_with_a_job_in_commit_or_switch_off(monkeypatch):
    assert not SC.CascadeSwapDriver._plan_error_recover(_drv(job=object()), RuntimeError("x"))
    assert not SC.CascadeSwapDriver._plan_error_recover(_drv(_in_commit=True), RuntimeError("x"))
    d = _drv()
    d.state = "staging_up"
    assert not SC.CascadeSwapDriver._plan_error_recover(d, RuntimeError("x"))
    monkeypatch.setenv("FLLIPER_FORMHP_PLAN_ERROR_RECOVER", "0")
    assert not SC.CascadeSwapDriver._plan_error_recover(_drv(), RuntimeError("x"))


def test_a_persistent_error_still_disables(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PLAN_ERROR_RECOVER", raising=False)
    d = _drv(_plan_err_n=SC.PLAN_ERR_MAX)
    assert not SC.CascadeSwapDriver._plan_error_recover(d, RuntimeError("x"))
