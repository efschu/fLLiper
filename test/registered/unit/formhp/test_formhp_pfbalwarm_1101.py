"""formhp-pfbalwarm-1101: a prefill round that spans a JIT cold build is not folded into the per-card rates.

Pins: cold_build_seconds() counts closed and open windows and is monotone; RateModel.update skips the fold of a round with
> JIT_SKIP_MIN_S of build time since the previous fold (the measured round totals ST_M_* are still written), folds the next warm
round as the FIRST rate (not averaged with the compile time), ignores sub-threshold cached loads, and the switch-off folds every
round as before.
"""

import numpy as np
import pytest

from flliper.srt.layers.moe import formhp_peer_cold as pc
from flliper.srt.utils import jit_cold_build as jcb


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(pc, "_JIT_SEEN", [None])
    monkeypatch.setattr(pc, "JIT_SKIPPED", [0])
    monkeypatch.setattr(jcb, "_build_s", 0.0)
    monkeypatch.setattr(jcb, "_open_since", None)
    monkeypatch.setattr(jcb, "_depth", 0)
    monkeypatch.delenv("FLLIPER_FORMHP_PFBAL_JIT_SKIP", raising=False)
    yield


def _row():
    return np.zeros(pc.N_ST, dtype=np.float64)


def _fold(row, comp_ms):
    pc.RateModel.update(row, h2d_ms=10.0, conv_ms=8.0, comp_ms=comp_ms, experts=40, lookups=400, res_ms=50.0, tokens=4096,
                        chunk_rows=4096, wait_ms=1.0, windows=1)


def test_cold_build_seconds_counts_closed_and_open_windows(monkeypatch):
    t = [100.0]
    monkeypatch.setattr(jcb.time, "monotonic", lambda: t[0])
    monkeypatch.setattr(jcb, "_publish_build_window", lambda r: None)
    monkeypatch.setattr(jcb, "_withdraw_build_window", lambda: None)
    assert jcb.cold_build_seconds() == 0.0
    with jcb.cold_build_window("nvcc"):
        t[0] = 102.5
        assert jcb.cold_build_seconds() == pytest.approx(2.5)       # the open window counts up to now
        with jcb.cold_build_window("nested"):
            t[0] = 103.0
    assert jcb.cold_build_seconds() == pytest.approx(3.0)           # the outermost span only
    t[0] = 200.0
    assert jcb.cold_build_seconds() == pytest.approx(3.0)           # no window: unchanged


def test_a_round_that_spans_a_build_is_not_folded_and_the_next_warm_round_is_the_first_rate(monkeypatch):
    row = _row()
    monkeypatch.setattr(jcb, "_build_s", 12.0)                      # 12 s of nvcc during the first round
    _fold(row, comp_ms=4000.0)
    assert row[pc.ST_VALID] == 0 and row[pc.ST_CET] == 0            # the compile time is not a rate
    assert row[pc.ST_M_N] == 1 and row[pc.ST_M_TOK] == 4096         # the round's totals are written as measured
    assert pc.JIT_SKIPPED[0] == 1
    _fold(row, comp_ms=40.0)                                        # warm, no build since
    assert row[pc.ST_VALID] == 1
    assert row[pc.ST_CET] == pytest.approx(40.0 / (40 * 4096.0))   # the FIRST rate, not an average with the cold round


def test_a_cached_module_load_below_the_threshold_does_not_skip(monkeypatch):
    row = _row()
    monkeypatch.setattr(jcb, "_build_s", pc.JIT_SKIP_MIN_S / 2)
    _fold(row, comp_ms=40.0)
    assert row[pc.ST_VALID] == 1 and pc.JIT_SKIPPED[0] == 0


def test_the_switch_off_folds_every_round(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PFBAL_JIT_SKIP", "0")
    row = _row()
    monkeypatch.setattr(jcb, "_build_s", 12.0)
    _fold(row, comp_ms=4000.0)
    assert row[pc.ST_VALID] == 1 and pc.JIT_SKIPPED[0] == 0


def test_issue_cost_outlier_is_neither_adopted_nor_priced():
    # formhp-issueguard-1101: formb230j NVFP4 round 1 (25 tokens, cold boot) adopted ~6.8 ms per expert of host-thread issue as the first
    # value; the host then got share 0 and never re-measured -- shunned in every prefill, the split changing run to run
    from flliper.srt.layers.moe import formhp_pfbal as PB

    hs = PB.HostSide(gbps=24.0)
    win = [{"issue_ms": 6.8 * 20, "host_n": 20, "pull_ms": None} for _ in range(4)]
    hs.update(win, 25, 0)
    assert hs.issue_pe == 0.0 and hs.issue_rounds == 0 and hs.issue_rejected == 1     # the stall sample is not folded
    hs.update([{"issue_ms": 0.05 * 20, "host_n": 20, "pull_ms": None} for _ in range(4)], 8960, 0)
    assert abs(hs.issue_pe - 0.05) < 1e-12 and hs.issue_rounds == 1                    # a sane sample is the first value
    hs.issue_pe = 7.0                                                                   # a poisoned value however it got there
    from flliper.srt.layers.moe import formhp_peer_cold as PC
    import numpy as np

    tab = np.zeros((PC.N_CARDS, 64), dtype=np.float64)   # every ST_* column (unmeasured: the seeds price)
    bal = PB.PfBal(cuda=False, emit=lambda line: None, rt_on=False, copy_mode="stall", dense_overlap=0.0, hostside=True)
    bal.hs = hs
    t = bal.terms(tab, 8960, None)
    assert t.per_expert[0] < 1.0 and ("issue_ms_per_expert" in {k[1] for k in bal.guarded})   # priced with the seed, named
