# SPDX-License-Identifier: Apache-2.0
"""formhp-smallpf-1030: the CPU price scale of the routed prefill CPU split never stays pinned (FORMHP-PREFILL-CPUSPLIT).

formb205 (int205 @ bcf569c18, boot ..._1030_080901): round 22's ONE window at 5.2x its price set the scale to its bound 8; from
then on 8 x 81 us = 648 us lay above the uplink rule's candidate bound kappa x t_s = 3 x 106.3 us, no expert was a candidate, no
CPU part ran, nothing re-measured the price -- every small prefill streamed every cold expert (round 350: 167 tokens, 1641
experts, 4.3 GB, 375 ms, cold_cpu_ms=0.0). The terms below are that boot's (FORMHP-PREFILL-CPUSPLIT / uplink price lines)."""

import numpy as np
import pytest
import torch

from flliper.srt.layers.moe import formhp_prefill_cpu_split as cs

PE, PR = 81.0, 23.5  # FORMHP-TIER-COST store entry boot=1d5f792469e3
T_S_MS, KAPPA = 0.1063, 3.0  # FORMHP-PREFILL-CPUSPLIT uplink price on: t_s=0.1063 ms/expert kappa=3


def _split(engine=None):
    sp = cs.PrefillCpuSplit(engine, cpu_per_expert_us=PE, cpu_per_row_us=PR, rates=lambda: (0.103, 0.030, 0.00024))
    sp.uplink = lambda: (T_S_MS, KAPPA)
    return sp


def _small_window(seed=0):
    """One MoE window of a 167-token chunk: ~41 routed cold experts (1641 host + 314 peer over 48 windows), 1-4 rows each."""
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(np.arange(4000), size=41, replace=False)).astype(np.int64)
    cnt = rng.choice([1, 1, 1, 2, 2, 3, 4], size=41).astype(np.int64)
    return rows, cnt


def _clocked_engine(monkeypatch, true_ratio):
    """An engine whose wall is ``true_ratio`` x the UNSCALED price of what it was given (the prediction carries the scale)."""
    clock = {"t": 0.0}

    class _T:
        @staticmethod
        def perf_counter():
            return clock["t"]

    monkeypatch.setattr(cs, "time", _T)
    state = {}

    def engine(layer, h, slots, w):
        clock["t"] += state["unscaled_ms"] * true_ratio / 1000.0
        return torch.zeros(h.shape[0], 4)

    return engine, state


def _run_round(sp, state, n_windows=48, seed=0):
    """A prefill round: every window decided, its CPU part run with the split's own prediction."""
    for w in range(n_windows):
        rows, cnt = _small_window(seed * 1000 + w)
        cpu, stream, pred = sp.decide_arrays(rows, cnt)
        if cpu:
            c = dict(zip(rows.tolist(), cnt.tolist()))
            state["unscaled_ms"] = sum(max(PE, PR * c[r]) for r in cpu) / 1000.0
            sp.run(w, torch.zeros(2, 4), torch.zeros(2, 2, dtype=torch.int32), torch.zeros(2, 2), len(cpu),
                   sum(c[r] for r in cpu), pred)
    return sp.take_round()


def test_the_formb205_pinned_scale_takes_no_expert_and_says_so(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PF_SPLIT_SCALE_RECOVER", raising=False)
    sp = _split()
    sp.scale = cs.SCALE_MAX
    rows, cnt = _small_window()
    cpu, stream, _ = sp.decide_arrays(rows, cnt)
    assert cpu == [] and len(stream) == 41
    r = sp.take_round()
    assert r["decided"] == 1 and r["stream_experts"] == 41 and r["scale_blocked"] == 41 and r["windows"] == 0


def test_a_round_without_a_cpu_part_pulls_the_pinned_scale_back_and_the_split_takes_experts_again(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PF_SPLIT_SCALE_RECOVER", raising=False)
    engine, state = _clocked_engine(monkeypatch, true_ratio=1.07)  # formb205 round 0: measured 73.6 / predicted 68.7
    sp = _split(engine)
    sp.scale = cs.SCALE_MAX
    taken = []
    for k in range(8):
        r = _run_round(sp, state, seed=k)
        taken.append(r["windows"])
    assert taken[0] == 0  # the pinned round itself: nothing
    assert any(taken[:4]), taken  # within a few rounds the CPU part is back
    assert taken[-1] == 48 and 0.9 < sp.scale < 1.3  # and the price settles at the measured 1.07, not at the bound
    r = _run_round(sp, state, seed=99)
    assert r["decided_cpu_experts"] > 0.3 * (r["decided_cpu_experts"] + r["stream_experts"])


def test_the_old_update_keeps_the_scale_pinned_forever(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF_SPLIT_SCALE_RECOVER", "0")  # mutant = the formb205 behaviour
    engine, state = _clocked_engine(monkeypatch, true_ratio=1.07)
    sp = _split(engine)
    sp.scale = cs.SCALE_MAX
    assert all(_run_round(sp, state, seed=k)["windows"] == 0 for k in range(8)) and sp.scale == cs.SCALE_MAX


def test_one_outlier_window_moves_the_scale_by_at_most_the_clip(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PF_SPLIT_SCALE_RECOVER", raising=False)
    engine, state = _clocked_engine(monkeypatch, true_ratio=5.2)  # formb205 round 22: 11.4 ms against 2.2 ms
    sp = _split(engine)
    sp.scale = 3.88
    state["unscaled_ms"] = 2.2  # the engine runs 5.2 x 2.2 = 11.4 ms
    sp.run(0, torch.zeros(2, 4), torch.zeros(2, 2, dtype=torch.int32), torch.zeros(2, 2), 7, 7, 2.2)
    assert abs(sp.scale - 3.88 * cs.RATIO_CLIP) < 1e-9 and sp.take_round()["clipped"] == 1


def test_a_cpu_that_really_is_slow_is_priced_up_again_after_the_decay(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PF_SPLIT_SCALE_RECOVER", raising=False)
    engine, state = _clocked_engine(monkeypatch, true_ratio=6.0)  # the CPU really costs 6x the store price
    sp = _split(engine)
    sp.scale = 1.0
    seen = []
    for k in range(10):
        _run_round(sp, state, seed=k)
        seen.append(sp.scale)
    assert max(seen) > 3.5  # priced up by the measurements (the rule bounds the mispriced part to the uplink of the rest)
    rows, cnt = _small_window(5)
    assert len(sp.decide_arrays(rows, cnt)[0]) < 41  # and never the whole window


def test_the_decay_snaps_to_one_and_never_crosses_it():
    sp = _split()
    sp.scale = 1.005
    sp.take_round()
    assert sp.scale == 1.0
    sp.scale = 0.5
    for _ in range(30):
        sp.take_round()
    assert sp.scale == 1.0


@pytest.mark.parametrize("vec", ["1", "0"])
def test_the_loop_reference_counts_the_same_decision(monkeypatch, vec):
    monkeypatch.setenv("FLLIPER_FORMHP_PF_SPLIT_VEC", vec)
    sp = _split()
    rows, cnt = _small_window(3)
    cpu, stream, _ = sp.decide(dict(zip(rows.tolist(), cnt.tolist())))
    r = sp.take_round()
    assert r["decided"] == 1 and r["decided_cpu_experts"] == len(cpu) and r["stream_experts"] == len(stream) and cpu
