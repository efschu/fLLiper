"""v100 (d) FORMHP-PFTIER: one line a prefill round with the routed (row, expert) pairs each
tier computes -- the 5090 (host), the partner cards, the CPU tier -- from the routed counts the round end already read (no extra device
read), and the host experts' pairs an expert (what the host tier's Marlin time divides into).

  * the sums per tier and the host experts' figures (touched a layer, mean / p50 / max pairs) from hand-made counts and a tier map;
  * a window without counts is skipped, a round without any writes nothing, a broken tier map never raises (an instrument);
  * the switch: FLLIPER_FORMHP_PFTIER=0 = no line; the round flush calls it only where the counts are read anyway.
"""
from __future__ import annotations

import inspect
import logging
import types

import numpy as np
import torch

from flliper.srt import formhp_worker_forward as fw
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2


def _rt(tiers):
    tm = types.SimpleNamespace(host_tables=lambda: (torch.tensor(tiers, dtype=torch.uint8), None, None), has_prefill_copies=lambda: False)
    return types.SimpleNamespace(tier_map=tm)


def test_the_line_sums_the_pairs_by_tier(caplog):
    tiers = [[TIER_HOST, TIER_HOST, TIER_PEER1, TIER_PEER2, TIER_CPU, TIER_HOST],
             [TIER_PEER1, TIER_HOST, TIER_HOST, TIER_PEER2, TIER_PEER2, TIER_CPU]]
    rows = [(0, None, None, None, 0.0, 0.0), (1, None, None, None, 0.0, 0.0), (0, None, None, None, 0.0, 0.0)]
    ct = [torch.tensor([3, 0, 5, 7, 1, 9]), torch.tensor([2, 4, 6, 0, 8, 1]), None]
    with caplog.at_level(logging.INFO):
        fw.FormhpHostRuntime._note_pftier(_rt(tiers), 77, rows, ct)
    lines = [r.getMessage() for r in caplog.records if "FORMHP-PFTIER" in r.getMessage()]
    assert len(lines) == 1, caplog.text
    ln = lines[0]
    # host: layer 0 experts 0, 1, 5 -> 3 + 0 + 9 = 12; layer 1 experts 1, 2 -> 4 + 6 = 10; total 22 of 46
    assert "round=77 layers=2 pairs=46 " in ln, ln
    want = {TIER_HOST: 22, TIER_PEER1: 5 + 2, TIER_PEER2: 7 + 0 + 8, TIER_CPU: 1 + 1}
    for t, n in want.items():
        assert f"{fw.TIER_NAME[t]}={n} (" in ln, (t, ln)
    hp = np.array([3, 9, 4, 6])                                                   # the host experts with pairs (> 0)
    assert f"host experts touched {hp.size / 2:.1f} a layer, pairs an expert mean {hp.mean():.1f} p50 {np.median(hp):.0f} max {hp.max()} | " in ln
    assert "| cold experts touched 2, pairs one mean 1.0 p50 1, of one row 2 (" in ln


def test_the_cold_experts_with_a_row_are_told_apart_from_the_ones_without(caplog):
    """v100-1224: of 10 400 experts in host RAM a pass of the 422B loads 5 800; which of them had a row nobody counted."""
    tiers = [[TIER_CPU, TIER_CPU, TIER_CPU, TIER_CPU, TIER_HOST], [TIER_CPU, TIER_CPU, TIER_PEER1, TIER_HOST, TIER_HOST]]
    with caplog.at_level(logging.INFO):
        fw.FormhpHostRuntime._note_pftier(_rt(tiers), 5, [(0, None, None, None, 0.0, 0.0), (1, None, None, None, 0.0, 0.0)], [torch.tensor([0, 1, 40, 0, 7]), torch.tensor([10, 0, 3, 0, 0])])
        fw.FormhpHostRuntime._note_pftier(_rt([[TIER_HOST, TIER_CPU]]), 6, [(0, None, None, None, 0.0, 0.0)], [torch.tensor([4, 0])])
    first, second = [r.getMessage() for r in caplog.records if "FORMHP-PFTIER round=" in r.getMessage()]
    assert "cold experts touched 3, pairs one mean 17.0 p50 10, of one row 1 (" in first
    assert "cold experts touched 0, pairs one mean 0.0 p50 0, of one row 0 (" in second


def test_nothing_to_say_and_a_broken_map_stay_silent(caplog):
    with caplog.at_level(logging.DEBUG):
        fw.FormhpHostRuntime._note_pftier(_rt([[TIER_HOST]]), 1, [(0, None, None, None, 0.0, 0.0)], [None])
        broken = types.SimpleNamespace(tier_map=types.SimpleNamespace(host_tables=lambda: 1 / 0))
        fw.FormhpHostRuntime._note_pftier(broken, 2, [(0, None, None, None, 0.0, 0.0)], [torch.tensor([1])])
    assert not any("FORMHP-PFTIER round=" in r.getMessage() for r in caplog.records)


def test_the_switch_and_the_call_site(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PFTIER", raising=False)
    assert fw._pftier_on()
    monkeypatch.setenv("FLLIPER_FORMHP_PFTIER", "0")
    assert not fw._pftier_on()
    src = inspect.getsource(fw.FormhpHostRuntime._flush_prefill_round)
    assert "if want_counts and _pftier_on() and self._pf_quiet_round != round_no:" in src and "self._note_pftier(round_no, rows, ct)" in src
