# SPDX-License-Identifier: Apache-2.0
"""formhp-pflearn-1106 (item 11c): a small agent pass (211 tokens, 983 cold experts) pays cold_h2d 210 ms of which 169 ms
unhidden, while the CPU W4A16 part runs 141 ms beside it. The routed split decided with a STATIC uplink price (t_s 106 us from a configured 26 GB/s) and a fixed
candidate bound kappa = 3. Now the stream side is priced by THIS boot's measurement (the round's cold h2d ms over all cards' streamed experts) and the CPU part is
bounded by the measured balance alone; a line names the learned price and the imbalance. 230dy numbers: 177 ms over 1369 experts = 129 us/expert."""

import logging
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt.layers.moe import formhp_prefill_cpu_split as cs  # noqa: E402
from flliper.srt.layers.moe.formhp_prefill_cpu_split import PrefillCpuSplit  # noqa: E402

T_S_MS = 0.1063


def _split(scale=2.45):
    sp = PrefillCpuSplit(None, cpu_per_expert_us=52.9, cpu_per_row_us=23.5, rates=lambda: (0.103, 0.030, 0.00024))
    sp.scale = scale   # 230dy: scale 2.38-2.55 (measured / predicted CPU wall)
    sp.uplink = lambda: (T_S_MS, 3.0)
    return sp


def _window(seed=0, n=20):
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(256, size=n, replace=False)).astype(np.int64)
    cnt = np.minimum(rng.geometric(0.6, size=n), 40).astype(np.int64)   # ~1.15 rows per cold expert: the small pass
    return rows, cnt


def _learn(sp, rounds=3, h2d_ms=177.0, experts=1369, cpu_ms=141.0):
    for _ in range(rounds):
        sp.note_round_stream(h2d_ms, experts, cpu_ms, now=1e9)


def test_the_price_is_learned_from_the_rounds_and_needs_a_few_of_them():
    sp = _split()
    assert sp._uplink_terms() == (T_S_MS * 1000.0, 3.0)          # nothing measured: the static terms
    _learn(sp, rounds=2)
    assert sp._uplink_terms()[0] == pytest.approx(T_S_MS * 1000.0)   # two rounds are not enough
    _learn(sp, rounds=1)
    t_s, kappa = sp._uplink_terms()
    assert t_s == pytest.approx(177.0 * 1000.0 / 1369, rel=1e-6) and kappa == cs.LEARNED_KAPPA


def test_a_slower_measured_uplink_moves_more_experts_to_the_cpu_and_keeps_the_balance():
    static, learned = _split(), _split()
    _learn(learned, rounds=4)
    rows, cnt = _window()
    cpu_s, str_s, _ = static.decide_arrays(rows, cnt)
    cpu_l, str_l, pred = learned.decide_arrays(rows, cnt)
    assert len(cpu_l) >= len(cpu_s) and sorted(cpu_l + str_l) == sorted(rows.tolist())
    c = dict(zip(rows.tolist(), cnt.tolist()))
    t_s = learned.ts_meas_us
    cpu_t = sum(learned.cpu_us(c[r]) for r in cpu_l)
    assert cpu_t <= t_s * len(str_l) + 1e-6        # the CPU part never outlasts the measured uplink time of the rest
    assert abs(pred - cpu_t / 1000.0) < 1e-9


@pytest.mark.parametrize("seed", range(6))
def test_every_lookup_runs_exactly_once_and_the_cap_holds_on_random_windows(seed):
    sp = _split(scale=1.0 + seed * 0.4)
    _learn(sp, h2d_ms=100.0 + 60 * seed, experts=900)
    rows, cnt = _window(seed, n=30 + 4 * seed)
    cpu, stream, _ = sp.decide_arrays(rows, cnt)
    assert sorted(cpu + stream) == sorted(rows.tolist()) and len(set(cpu)) == len(cpu)
    c = dict(zip(rows.tolist(), cnt.tolist()))
    assert sum(sp.cpu_us(c[r]) for r in cpu) <= sp.ts_meas_us * len(stream) + 1e-6


def test_danger_a_capless_mutant_goes_red(monkeypatch):
    """Danger: with the fixed kappa gone the balance cap is the only bound -- a mutant that drops it lets the CPU part outlast the uplink of the rest."""
    real = PrefillCpuSplit._decide_uplink

    def capless(self, rows, cnt, t_s, kappa):
        return real(self, rows, cnt, t_s * 1e6, kappa)   # the rest looks endlessly long: every candidate goes

    monkeypatch.setattr(PrefillCpuSplit, "_decide_uplink", capless)
    with pytest.raises(AssertionError):
        test_every_lookup_runs_exactly_once_and_the_cap_holds_on_random_windows(3)


def test_switch_off_keeps_the_static_terms(monkeypatch):
    monkeypatch.setattr(cs, "learn_enabled", lambda: False)
    sp = _split()
    _learn(sp, rounds=5)
    assert sp._uplink_terms() == (T_S_MS * 1000.0, 3.0)


def test_the_line_and_the_feature_effect_name_the_learned_price_and_the_imbalance(caplog):
    from flliper.srt import feature_effect as fe

    fe.reset_for_tests()
    sp = _split()
    with caplog.at_level(logging.INFO, logger=cs.logger.name):
        _learn(sp, rounds=3)
    txt = " ".join(r.getMessage() for r in caplog.records)
    assert "FORMHP-PREFILL-CPUSPLIT LEARN ON t_s_measured_us=129" in txt and "static 106 us/expert" in txt and "imbalance_ms_ewma=36.0" in txt
    assert "pfsplit-balance" in fe._FEATURES
