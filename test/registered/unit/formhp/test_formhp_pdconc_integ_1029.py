# SPDX-License-Identifier: Apache-2.0
"""formhp-pdconc-1029 stage 1b: 1b-S finds 1b-T through formhp_side_thread; without 1b-L's lane the side path stays off (named)."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_pdconc as P
from flliper.srt import formhp_pdconc_tsafe as T
from flliper.srt import formhp_side_thread as ST
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class Runner:
    def __init__(self):
        self.attn_backend = "decode-backend"


def test_side_adapters_resolve_to_the_tsafe_module():
    P.reset_adapters_for_tests()
    ctx, where = P.side_thread_context()
    assert ctx is ST.side_context, where
    fn, where = P._adapter("side_prefill_backend", P.SIDE_BACKEND_AT)
    assert fn is ST.side_prefill_backend, where


def test_backend_scope_swaps_attn_backend_only_inside(monkeypatch):
    side = object()
    monkeypatch.setattr(T, "side_prefill_backend", lambda mr, build=True: side)
    mr = Runner()
    with ST.side_prefill_backend(mr) as be:
        assert be is side and mr.attn_backend is side
    assert mr.attn_backend == "decode-backend"


def test_side_path_off_without_the_lane_and_named():
    P.reset_adapters_for_tests()
    ok, why = P.side_path_ready()
    lane_ok, _ = P.lane_ready()
    if not lane_ok:  # 1b-L not merged / not ready: the side path stays on stage 1, named
        assert not ok and why
