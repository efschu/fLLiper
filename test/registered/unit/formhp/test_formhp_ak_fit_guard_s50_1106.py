# SPDX-License-Identifier: Apache-2.0
"""§50: the adaptive-K window fit takes no sample from a FORMHP-CXXWARM round and no period that spans a C++ RUN (230dx bs6: k_hist
1:0.63|8:0.36, accept 1.38 -- the bs6 fit -118.7+965.9U from warm windows of 336 ms, then RUN-spanning periods let through by
``per < 4 x prev``; 230dw recovered with smaller warm outliers)."""

import inspect
import types
from collections import deque

import torch

from flliper.srt.speculative import formhp_adaptive_k_rt as akrt
from flliper.srt.speculative import formhp_df_run as dfr


class _Ctrl:
    enabled = False
    disabled_reason = "test"

    def __init__(self):
        self.period = {6: 50.0}
        self.periods = []

    def observe_period(self, bs, rows, ms):
        self.periods.append((bs, rows, ms))

    def observe_span(self, *a):
        pass

    def period_plausible(self, bs, per):
        # §61 added this to the real controller after the test was written; the fake follows the EWMA half of the rule
        # (no period history here) with the module's own factor
        from flliper.srt.speculative.formhp_adaptive_k import PERIOD_GAP_X

        prev = self.period.get(bs)
        return prev is None or per < PERIOD_GAP_X * prev

    def choose_full(self, keys, reason="other"):
        return [8] * len(keys)

    def disable(self, why):
        pass

    def maybe_line(self):
        return None


def _rt(monkeypatch):
    monkeypatch.setattr(akrt, "_rank_uniform", lambda: True)
    rt = akrt.AdaptiveKRuntime.__new__(akrt.AdaptiveKRuntime)
    rt.arm = types.SimpleNamespace(armed=False, rows=64, reset=lambda force=False: None, arm=lambda w, bs: False)
    rt.device = torch.device("cpu")
    rt.ctrl = _Ctrl()
    rt.tested = True
    rt.other_forwards = 0
    rt._last = None
    rt._spans = deque()
    rt._ev0 = None
    rt._cur = None
    rt.block = 8
    rt.rank = 1
    rt._masked_on = False
    rt.narrowed = rt.masked = False
    return rt


def _batch(*rids):
    return types.SimpleNamespace(reqs=[types.SimpleNamespace(rid=r) for r in rids])


def test_a_normal_window_period_is_observed_a_warm_one_never(monkeypatch):
    rt = _rt(monkeypatch)
    rt.before_verify(_batch(*"abcdef"), 6)
    rt._last = (rt._last[0] - 0.05, 6, 0, 48)                       # 50 ms ago
    rt.before_verify(_batch(*"abcdef"), 6)
    assert len(rt.ctrl.periods) == 1 and 40 < rt.ctrl.periods[0][2] < 200
    rt.before_verify(_batch("formhp-cxxwarm-default-bs6-0-1", *"bcdef"), 6)   # a warm round: no sample, no period starts here
    assert len(rt.ctrl.periods) == 1 and rt._last is None
    rt.before_verify(_batch(*"abcdef"), 6)
    assert len(rt.ctrl.periods) == 1


def test_no_period_spans_a_run(monkeypatch):
    rt = _rt(monkeypatch)
    rt.before_verify(_batch(*"abcdef"), 6)
    rt.run_started()                                                  # the RUN takes the rounds
    rt.before_verify(_batch(*"abcdef"), 6)                            # the first Python window after it
    assert rt.ctrl.periods == []
    assert "_akrt.run_started()" in inspect.getsource(dfr.DfRun.offer)
