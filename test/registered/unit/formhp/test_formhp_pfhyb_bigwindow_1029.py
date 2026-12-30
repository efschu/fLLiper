# SPDX-License-Identifier: Apache-2.0
"""formhp-pfumbau-1029 P1.2 (S6-U5): no PFHYB CPU part in a window of >= FLLIPER_FORMHP_PFHYB_CPU_MAX_ROWS rows (Basalt
stream_all_min 6144, prefill.cpp:79/2173). formb188: an 8353-row window, cpu_ms=4024, chunk 5618 ms. CPU only."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("FLLIPER_FORMHP_PFHYB_WAIT_MEASURED", "0")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt.layers.moe import formhp_pfhyb as HY  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

L, E = 2, 16


def _hyb():
    hr = np.full((L, E), -1, dtype=np.int32)
    for l in range(L):
        for e in range(4, E):
            hr[l, e] = e - 4
    heat = np.zeros((L, E))
    heat[:, :4] = 1e6
    heat[:, 4:] = 1.0  # cold rows: dropped by the old rule at any T
    h = HY.HybridColdSet(heat_fn=lambda: heat, rows_fn=lambda: hr, cpu_costs_fn=lambda: (1.0, 0.1, 1.0),
                         expert_bytes=2_764_824, emit=lambda s: None)
    h.min_stream_ms = 0.0
    h.card_cap_on = False
    return h


@pytest.mark.parametrize("T,dropped", [(4096, True), (6143, True), (6144, False), (8353, False), (16384, False)])
def test_big_windows_stream_everything(monkeypatch, T, dropped):
    monkeypatch.delenv("FLLIPER_FORMHP_PFHYB_CPU_MAX_ROWS", raising=False)
    h = _hyb()
    h.freeze(T, 0.1)
    kept, drop, _pred = h.select(0, list(range(12)), T)
    assert bool(drop) is dropped
    assert sorted(kept + drop) == list(range(12))


def test_the_line_names_a_big_window(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PFHYB_CPU_MAX_ROWS", raising=False)
    h = _hyb()
    h.freeze(8353, 0.1)
    h.note_window(12, 12, 0, 0.0)
    assert "big_window=stream-all(T>=6144" in h.end_round(1, 8353)


def test_zero_is_the_old_rule(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PFHYB_CPU_MAX_ROWS", "0")
    h = _hyb()
    h.freeze(16384, 0.1)
    assert h.select(0, list(range(12)), 16384)[1]
