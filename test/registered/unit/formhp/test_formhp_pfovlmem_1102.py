# SPDX-License-Identifier: Apache-2.0
"""formhp-pfovlmem-1102 (FORMHP-PFOVERLAP-MEM): which range held what when the card filled. CPU only, plain pytest.

FAB0 (e8e668f19): a 12288-row / 3-range LAYERPF window priced 2913 MiB peaked at 7786 MiB. The design promises the transient of the LARGEST range
(1/k); the five first windows measured so far peaked at 0.62-1.09 MiB per TOTAL window row. The layer frames hold only the layer-boundary state while a range
is suspended at its MoE window (hidden + hc residual, ~0.03-0.05 MiB/row: checked in qwen4_exp.py), so the figure cannot be settled from the code: the baton
hand-overs now write the allocated / reserved bytes, the change since the last hand-over and the running high, and the run's summary names the high per total
row against per largest-range row. Counters only (no sync, no peak reset -- CHUNK-FIT owns the peaks).
"""

from __future__ import annotations

import logging
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_pf_overlap as pfo

MIB = 1 << 20


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PF_MEMTRACE", raising=False)
    pfo._MEMTRACE_SAID[0] = 0


def _run(monkeypatch, probe, *, green):
    monkeypatch.setattr(pfo, "greenlet_baton", lambda: green)
    monkeypatch.setattr(pfo, "_mem_probe", probe)
    wf = pfo.Wavefront(8, 4)  # two ranges of 4 rows

    def child(n):
        def fn():
            for _ in range(n):
                wf.switch()
            return n
        return fn

    wf.run(child(3), child(2))
    return wf


def _growing():
    state = {"a": 1000 * MIB}

    def probe():
        state["a"] += 100 * MIB
        return state["a"], state["a"] + 500 * MIB

    return probe


@pytest.mark.parametrize("green", [True, False])
def test_every_hand_over_and_the_run_summary_are_named(monkeypatch, caplog, green):
    with caplog.at_level(logging.INFO):
        wf = _run(monkeypatch, _growing(), green=green)
    lines = [r.getMessage() for r in caplog.records if "FORMHP-PFOVERLAP-MEM switch=" in r.getMessage()]
    assert len(lines) == wf.switches >= 4
    assert "range 0(4 rows) -> 1(4 rows)" in lines[0] and "d_alloc_mib=+100" in lines[0] and "reserved_mib=" in lines[0]
    run = [r.getMessage() for r in caplog.records if "FORMHP-PFOVERLAP-MEM RUN" in r.getMessage()]
    assert len(run) == 1
    # start 1100 (the _mem_start probe), high 1100 + 100 x switches; over_start = 100 x switches; per total row = that / 8 rows; per largest range row = / 4
    over = 100 * wf.switches
    assert f"over_start_mib={over}" in run[0] and f"per_total_row_mib={over / 8:.3f}" in run[0] and f"per_largest_range_row_mib={over / 4:.3f}" in run[0]


def test_the_notaus_and_a_missing_card_write_nothing(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_PF_MEMTRACE", "0")
    calls = []
    with caplog.at_level(logging.INFO):
        _run(monkeypatch, lambda: calls.append(1) or (MIB, MIB), green=True)
    assert "PFOVERLAP-MEM" not in caplog.text and calls == []
    monkeypatch.delenv("FLLIPER_FORMHP_PF_MEMTRACE")
    caplog.clear()
    with caplog.at_level(logging.INFO):
        _run(monkeypatch, lambda: None, green=True)  # no CUDA: the run is unharmed, no line
    assert "PFOVERLAP-MEM" not in caplog.text


def test_after_the_line_budget_only_every_64th_switch_is_written(monkeypatch, caplog):
    monkeypatch.setattr(pfo, "MEMTRACE_MAX_LINES", 2)
    monkeypatch.setattr(pfo, "greenlet_baton", lambda: True)
    monkeypatch.setattr(pfo, "_mem_probe", _growing())
    wf = pfo.Wavefront(8, 4)

    def child(n):
        def fn():
            for _ in range(n):
                wf.switch()
        return fn

    with caplog.at_level(logging.INFO):
        wf.run(child(70), child(70))
    lines = [r.getMessage() for r in caplog.records if "FORMHP-PFOVERLAP-MEM switch=" in r.getMessage()]
    assert 3 <= len(lines) <= 6 and wf.switches > 100  # the first 2, then the 64th (and the 128th if reached)
    assert "switch=64 " in " ".join(lines)
