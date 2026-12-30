# SPDX-License-Identifier: Apache-2.0
"""§73 (prefill-fixkosten-230eb-1106 Hebel 1): the copy-ahead selection size of a small agent pass is a knob -- FLLIPER_FORMHP_COPY_AHEAD_ROWS_PER_SLOT
(default 32 = Basalt's ahead_slots, UNCHANGED). T p50 212 selects 6 experts a window at 32; fewer rows per slot lets it reach wave / 2. Nothing else moves:
the per-window break-even gate, the stride sampling and the instrument lines stay."""

import pytest

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=10, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

from flliper.srt.layers.moe import formhp_copy_ahead as CA


def test_the_default_is_basalts_t_over_32_unchanged(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_COPY_AHEAD_ROWS_PER_SLOT", raising=False)
    assert CA.rows_per_slot() == 32 == CA.AHEAD_ROWS_PER_SLOT
    assert CA.ahead_slots(31) == 0 and CA.ahead_slots(182) == 5 and CA.ahead_slots(212) == 6 and CA.ahead_slots(4096) == 64
    assert CA.ahead_n(212, 32) == 6


@pytest.mark.parametrize("rps,want", [(16, 13), (8, 26), (4, 53), (1, 64)])
def test_fewer_rows_per_slot_select_more_experts_capped_at_half_a_wave(monkeypatch, rps, want):
    monkeypatch.setenv("FLLIPER_FORMHP_COPY_AHEAD_ROWS_PER_SLOT", str(rps))
    assert CA.ahead_slots(212) == want
    assert CA.ahead_n(212, 32) == min(want, 16)          # at most half a wave: both parities = one wave of the routed ring
    assert CA.ahead_n(212, 64) == min(want, 32)


def test_a_bad_value_never_selects_zero_rows_per_slot(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_COPY_AHEAD_ROWS_PER_SLOT", "0")
    assert CA.rows_per_slot() == 1
    monkeypatch.setenv("FLLIPER_FORMHP_COPY_AHEAD_ROWS_PER_SLOT", "-5")
    assert CA.rows_per_slot() == 1


def test_the_on_line_names_the_knob(monkeypatch):
    import inspect

    src = inspect.getsource(CA)
    assert "T/{rows_per_slot()}" in src and "T/{AHEAD_ROWS_PER_SLOT}" not in src
