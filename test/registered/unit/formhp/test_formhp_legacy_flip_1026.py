# SPDX-License-Identifier: Apache-2.0
"""formhp-legacy-1026, category 4: the P/D flip machinery (python/flliper/srt/pdflip/*) on the Form B boot/serving path.

Form B is one group with no P side and no flip, yet it still ran:
  * the weight-exchange coverage census / plan / placement manifests at load (formb14: 2474 PDFLIP-XCHG-PLAN-PARAM
    lines, four manifest files) -- skipped under FLLIPER_FORMHP (memory-saver tags unchanged);
  * the flip lanes at scheduler init (BAR1 p-lanes, join prewarm, c-lane ring files 2 x 1 GiB pinned tmpfs per rank,
    draft park image) -- skipped under FLLIPER_FORMHP;
  * the D-DECODE-GAP tracker (lend / seat / wake / flip causes) -- was off under FLLIPER_FORMHP in 1026; P0C (03.11.) runs it there (switch
    FLLIPER_FORMHP_DECODE_GAP, default on): the causes that exist on the host (result_host, round_tick_host, d_prefill ...) are the blind spot between the rounds (FORMHP-HOSTCLOCK priced
    the host side).
The per-round flip hooks (D-TRANSIENT-LEND, DUAL KV stage, resume-warm) are gated by the solo-host flag (category 2,
test_formhp_legacy_perround_1026.py). One test per item; the Form A side is checked where it is cheap.
"""

from __future__ import annotations

import os
import types
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

from flliper.srt.pdflip import d_decode_gap as gap


def test_decode_gap_tracker_off_under_formhp():
    # P0C (03.11.): the tracker is ON under FLLIPER_FORMHP by default now (``FLLIPER_FORMHP_DECODE_GAP``, the gaps between the rounds were the
    # blind spot of boot A; its flip causes simply never occur there); the switch at 0 is the form of 1026 -- off. See test_p0c_sched_instruments_1103.
    s = types.SimpleNamespace(tp_rank=0)
    with mock.patch.dict(os.environ, {"FLLIPER_FORMHP": "1", "FLLIPER_PDFLIP_GROUP": "D", gap.ENV_FORMB: "0"}):
        assert gap.tracker(s) is None
    s_on = types.SimpleNamespace(tp_rank=0)
    with mock.patch.dict(os.environ, {"FLLIPER_FORMHP": "1", "FLLIPER_PDFLIP_GROUP": "D"}):
        assert gap.tracker(s_on) is not None
    s2 = types.SimpleNamespace(tp_rank=0)
    with mock.patch.dict(os.environ, {"FLLIPER_FORMHP": "0", "FLLIPER_PDFLIP_GROUP": "D"}):
        assert gap.tracker(s2) is not None  # Form A D group: unchanged


def test_exchange_coverage_census_skipped_under_formhp():
    from flliper.srt.pdflip import weight_exchange as wx

    class _Model:
        def named_parameters(self, *a, **k):
            raise AssertionError("the exchange census walked the model under FLLIPER_FORMHP")

    lines = []
    with mock.patch.dict(os.environ, {"FLLIPER_FORMHP": "1", wx.WEIGHT_SOURCE_ENV: wx.WEIGHT_SOURCE_EXCHANGE}):
        assert wx.arm_coverage_at_load(_Model(), rank=0, tag_bytes=lambda t: 0, region_tag="weights",
                                       log=lines.append) is None
    assert lines and "PDFLIP-XCHG skipped under FLLIPER_FORMHP" in lines[0]


def test_flip_lanes_not_built_under_formhp():
    from flliper.srt.managers.scheduler_components import weight_updater as wu
    from flliper.srt.pdflip import weight_exchange as wx

    def _boom(*_a, **_k):
        raise AssertionError("flip lane machinery started under FLLIPER_FORMHP")

    stub = types.SimpleNamespace(_pdflip_bar1_start=_boom, _pdflip_join_prewarm_start=_boom,
                                 _pdflip_ring_preregister_start=_boom, _pdflip_draft_prealloc_at_boot=_boom)
    with mock.patch.dict(os.environ, {"FLLIPER_FORMHP": "1", wx.WEIGHT_SOURCE_ENV: wx.WEIGHT_SOURCE_EXCHANGE}), \
            mock.patch.object(wu.logger, "info") as info:
        wu.SchedulerWeightUpdaterManager._pdflip_prewarm_lanes_start(stub)
    assert any("PDFLIP-LANES skipped under FLLIPER_FORMHP" in str(c.args[0]) for c in info.call_args_list)
    # red side: without FORMHP the same stub reaches the lane start (the boom is swallowed and logged by name)
    with mock.patch.dict(os.environ, {"FLLIPER_FORMHP": "0", wx.WEIGHT_SOURCE_ENV: wx.WEIGHT_SOURCE_EXCHANGE}), \
            mock.patch.object(wu.logger, "info") as info2:
        wu.SchedulerWeightUpdaterManager._pdflip_prewarm_lanes_start(stub)
    assert any("PDFLIP-LANE-PREWARM not started" in str(c.args[0]) for c in info2.call_args_list)
