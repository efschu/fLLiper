# SPDX-License-Identifier: Apache-2.0
"""formhp-pfgapfix-1029 FORMHP-PFHYB MISS RESCUE. CPU only, one file, plain pytest, never -n.

formb188 (``boot_..._902af4c93e_1029_085421``) round 10748, the first prefill after a 290 s decode phase: the heat said
cold, the router routed 217451 lookups onto 2838 dropped experts (``misses=1381``) -> ``cpu_ms=4024.1``, ``FORMHP-PREFILLCLOCK
tokens=8353 wall_ms=5618.1 cold_cpu_ms=3931.5`` (the next 8353-row chunk 1461.7 ms). The rescue applies the select's own per-row
bound (kappa x t_s) to the ROUTED count: such rows stream on the host card instead.

Pinned: the rule (bound, live terms, switch), the line's counters, and the rescued partial's adds (dense first, then compact,
over the whole window and over a hand-off range).
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.moe import formhp_pfhyb as HY  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _hyb(pe_us=59.9, pr_us=23.5, scale=1.0, kappa=3.0):
    h = HY.HybridColdSet(heat_fn=lambda: np.ones((2, 8)), rows_fn=lambda: np.full((2, 8), -1, np.int32),
                         cpu_costs_fn=lambda: (pe_us, pr_us, scale), expert_bytes=2_764_800, kappa=kappa, emit=lambda s: None)
    h._t_s = 0.1063  # formb188: t_s_ms=0.1063
    h._costs = (pe_us / 1000.0, pr_us / 1000.0, scale)
    return h


def test_rows_past_the_selects_bound_are_rescued(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PFHYB_RESCUE", raising=False)
    h = _hyb()
    # bound = 3 x 0.1063 = 0.3189 ms; cost = 0.0599 + n x 0.0235 -> n >= 12 crosses it
    rows, ms = h.rescue_rows({0: 1, 1: 11, 2: 12, 3: 77, 4: 3})
    assert rows == [2, 3]
    assert ms == pytest.approx((0.0599 + 12 * 0.0235) + (0.0599 + 77 * 0.0235))


def test_formb188_round_10748_shape_is_rescued_almost_whole(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PFHYB_RESCUE", raising=False)
    h = _hyb()
    counts = {r: 77 for r in range(60)}  # one window: ~60 dropped experts at the round's mean 77 lookups each
    counts.update({100 + r: 2 for r in range(20)})  # light ones stay on the CPU
    rows, ms = h.rescue_rows(counts)
    assert len(rows) == 60 and ms > 100.0  # ~110 ms of CPU per window move to ~6 ms of host-card streaming


def test_a_row_nobody_registered_stays_unless_the_call_is_shorter(monkeypatch):
    """ds41-1228: the driver stages such a row inside the copy call, behind all that the card has queued: 50 ms and 5 a row, and the thread that serves all cards stands there."""
    monkeypatch.delenv("FLLIPER_FORMHP_PFHYB_RESCUE", raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_LANDED", "0")
    h = _hyb(pe_us=300.0, pr_us=200.0)
    h.expert_bytes, h._t_s = 11_106_816, 0.4272                            # DeepSeek-V4.1: the bound is 1.28 ms, five lookups
    counts = {1: 2, 2: 9, 100: 2, 101: 12, 102: 20}
    assert h.rescue_rows(counts)[0] == h.rescue_rows(counts, 200)[0] == [2, 101, 102]
    assert h.rescue_rows(counts, 100) == ([2], pytest.approx(2.1))
    assert h.rescue_rows({**counts, 103: 200}, 100)[0] == [2]              # 40.3 ms of the CPU's against 55
    rows, ms = h.rescue_rows({**counts, 103: 200, 104: 150}, 100)          # 40.3 + 30.3 against 60: both, and none of the light ones beside them
    assert rows == [2, 103, 104] and ms == pytest.approx(2.1 + 40.3 + 30.3)
    assert h.rescue_rows({r: 24 for r in range(100, 140)}, 100)[0] == []   # 5.1 ms each, 5.05 the call: forty of them cannot make up for the wait in front
    monkeypatch.setenv("FLLIPER_FORMHP_LANDED", "1")                       # through the landing place nobody stands in front of anything: the ones that take the CPU longer than their bytes
    assert h.rescue_rows({**counts, 103: 200}, 100)[0] == [2, 103] and h.rescue_rows(counts, 100)[0] == [2]
    monkeypatch.setenv("FLLIPER_FORMHP_PFHYB_RESCUE", "0")
    assert h.rescue_rows({103: 5000}, 100) == ([], 0.0)


def test_live_scale_is_used_and_switch_off(monkeypatch):
    h = _hyb(scale=0.1)  # a CPU measured 10x faster than its seed: nothing crosses the bound
    assert h.rescue_rows({0: 77})[0] == []
    monkeypatch.setenv("FLLIPER_FORMHP_PFHYB_RESCUE", "0")
    assert _hyb().rescue_rows({0: 500}) == ([], 0.0)


def test_line_carries_the_rescue_counters(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PFHYB_RESCUE", raising=False)
    h = _hyb()
    h.note_window(10, 6, 4, 1.0)
    h.note_rescue(3, 231, 5.4)
    line = h.end_round(7, 8353)
    assert "rescued=3 rescued_rows=231 rescued_cpu_ms=5.4 rescue=on" in line


def test_rescued_partial_adds_like_the_two_parts():
    T, H = 6, 4
    dense = torch.arange(T * H, dtype=torch.float32).view(T, H)
    cp = HY.CompactPartial(torch.tensor([1, 4]), torch.ones(2, H), T, H)
    rp = HY.RescuedPartial(dense, cp)
    tot = torch.full((T, H), 0.5)
    ref = tot.clone() + dense
    ref[1] += 1.0
    ref[4] += 1.0
    assert torch.equal(rp.add_into(tot.clone()), ref)
    a = torch.full((3, H), 0.5)
    assert torch.equal(rp.range_added(a, 3, 3), ref[3:6])
    assert torch.equal(HY.RescuedPartial(dense, None).range_added(torch.zeros(2, H), 0, 2), dense[:2])
