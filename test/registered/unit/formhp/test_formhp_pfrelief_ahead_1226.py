"""FORMHP-PFRELIEF: a prompt pass that is not relieved copies the experts of host RAM ahead that it is going to stream, not those the relief of an earlier pass left the host.

The REAL host runtime, partner threads, relief and cold stream (GpuStreamColdWave with its ring, on tensors of the host). A relieved pass leaves the host none of them, or the ones without a record in the
shared ring; the pass behind it is too narrow for the relief and streams them all: every group behind the first layer's has to be on the card already."""

from __future__ import annotations

import pytest
import torch

import formhp_wp11_kit as kit
import test_formhp_pfovl_1026 as ovl
import test_formhp_qwen_relief_wavefront_1223 as wv
import test_formhp_wide_after_exchange_1225 as wide
from flliper.srt.layers.moe import formhp_pf_relief as pr
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="stage-a-test-cpu")

L, E = kit.L, kit.E
rigs = wv.rigs
WAVES = -(-wv.N_CPU // 2)                         # of a layer's experts in host RAM, two to a group


def _pass(rigs, r, T):
    """One pass of ``T`` rows, its sum held against the one of a rig without a relief. -> (groups found ahead, groups dropped, groups copied ahead)."""
    toy, x, want = wv._reference(rigs, T)
    keys = ("prefetch_hits", "prefetch_dropped", "prefetched_waves")
    before = [int(r.host.cold_stream.stats[k]) for k in keys]
    y, _ = ovl.sequential(r, toy, x, [0])
    r.host.cold_stream.end_round()
    assert torch.equal(y, want)
    return tuple(int(r.host.cold_stream.stats[k]) - b for k, b in zip(keys, before))


@pytest.mark.parametrize("T", [7, 8])
@pytest.mark.parametrize("lack", [0, 1], ids=["every record there", "one a layer missing"])
def test_the_copies_ahead_of_a_narrow_pass_are_its_own(rigs, T, lack):
    r = rigs()
    r.host.cold_stream = wide.real_stream(r)
    cold = {l: [e for e in range(E) if int(r.tmap.tier_of[l, e]) == 3 or int(r.tmap.cpu_row[l, e]) >= 0] for l in range(L)}
    if lack:                                      # the relief leaves the host this one of every layer
        r.rl.cpu_store.have = {(l, e) for l in range(L) for e in range(E)} - {(l, cold[l][-1]) for l in range(L)}
    fresh = _pass(rigs, r, T)
    assert fresh == (WAVES * (L - 1), 0, WAVES * (L - 1)), fresh                # nothing was relieved before: as ever
    windows = r.rl.stats["remote_windows"]
    _pass(rigs, r, 40)
    assert r.rl.stats["remote_windows"] == windows + L and r.rl.stats["cpu_experts"] == (wv.N_CPU - lack) * L
    assert _pass(rigs, r, T) == fresh and r.rl.stats["remote_windows"] == windows + L


def test_a_relief_that_was_switched_off_leaves_no_wrong_copies_either(rigs, monkeypatch):
    r = rigs()
    r.host.cold_stream = wide.real_stream(r)
    _pass(rigs, r, 40)
    monkeypatch.setenv(pr.ENV, "off")
    assert _pass(rigs, r, 40) == (WAVES * (L - 1), 0, WAVES * (L - 1))


@pytest.mark.parametrize("lack, got", [(0, (0, 0, 0)), (1, (0, 3, 6))], ids=["every record there", "one a layer missing"])
def test_counter_check_with_what_the_pass_before_left_the_host(rigs, monkeypatch, lack, got):
    r = rigs()
    r.host.cold_stream = wide.real_stream(r)
    if lack:
        r.rl.cpu_store.have = {(l, e) for l in range(L) for e in range(E)} - {(l, max(e for e in range(E) if int(r.tmap.cpu_row[l, e]) >= 0)) for l in range(L)}
    _pass(rigs, r, 40)
    real = pr.PfRelief.open_window

    def stale(self, *a, **k):
        was, win = self._last_cpu, real(self, *a, **k)
        self._last_cpu = was if win is None else self._last_cpu
        return win

    monkeypatch.setattr(pr.PfRelief, "open_window", stale)
    hits, dropped, copied = _pass(rigs, r, 8)
    assert hits < WAVES * (L - 1) and (hits, dropped, copied) == got, (hits, dropped, copied)
