# SPDX-License-Identifier: Apache-2.0
"""formhp-reviewm-1031 (H2): the dead ``_live_tail`` helper (no caller anywhere, grep over the tree) is gone -- CPU only."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_kv_elastic as ke
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def test_dead_live_tail_helper_is_gone():
    assert not hasattr(ke, "_live_tail")
    assert hasattr(ke, "_verify_back") and hasattr(ke, "_alias_bytes")
