"""formhp-gdnchoice-1028: the rule that picks the fused GDN kernels (FORMHP-GDN-IN / -OUT) or the unfused pair per row count.

formb170 A/B on one image: bs6 dense 13.6 ms a round with both fused kernels on, 10.9 ms off (+2.7 ms at 48 rows; the 27B line's estimate:
qkvz 41.9 MB, cutlass ~27.5 us vs W8A16 GEMV ~48.8 us). Pinned: (1) the cap FLLIPER_FORMHP_GDN_FUSE_MAX_ROWS (default 8) -- above it the
pair, always, even when the fused path measures faster, but measured and logged; (2) at or under it the faster measured path; (3) without a
measurement (calibration off, a capture, no CUDA) the cap alone, not cached; (4) one measurement per (stage, shape, rows); (5) a timing
failure keeps the pair; (6) formb170's case reproduced -- 48 rows, fused 48.8 us vs pair 27.5 us -> pair; (7) both call sites decide
BEFORE their kernel runs.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

import logging
import os

import pytest

from flliper.srt.layers import gdn_fuse_choice as gfc

_PY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "python"))


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    gfc.GdnFuseChoice.decisions.clear()
    gfc.GdnFuseChoice.times.clear()
    monkeypatch.delenv("FLLIPER_FORMHP_GDN_FUSE_MAX_ROWS", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_GDN_FUSE_CALIB", raising=False)
    yield
    gfc.GdnFuseChoice.decisions.clear()


def _timer(times):
    calls = []

    def timer(fn):
        tag = fn()
        calls.append(tag)
        v = times[tag]
        if isinstance(v, Exception):
            raise v
        return v

    return timer, calls


def _decide(rows, t_fused, t_pair, **kw):
    timer, calls = _timer({"f": t_fused, "p": t_pair})
    d = gfc.decide("in", (2560, 16384), rows, lambda: "f", lambda: "p", None, can_time=True, timer=timer, **kw)
    return d, calls


def test_default_cap_is_bs1_and_switchable(monkeypatch):
    assert gfc.max_rows() == 8 and gfc.calib_on() is True
    monkeypatch.setenv("FLLIPER_FORMHP_GDN_FUSE_MAX_ROWS", "48")
    assert gfc.max_rows() == 48


def test_under_the_cap_the_faster_measured_path():
    assert _decide(8, 10.0, 20.0)[0] is True
    gfc.GdnFuseChoice.decisions.clear()
    assert _decide(8, 30.0, 20.0)[0] is False


def test_above_the_cap_the_pair_but_measured_and_logged(caplog):
    with caplog.at_level(logging.INFO):
        d, calls = _decide(24, 10.0, 20.0)
    assert d is False and calls == ["f", "p"]
    assert gfc.GdnFuseChoice.times[("in", (2560, 16384), 24)] == (10.0, 20.0)
    line = [r.getMessage() for r in caplog.records if "FORMHP-GDN-FUSE-CALIB" in r.getMessage()][0]
    assert "rows=24" in line and "faster=fused" in line and "cap=8" in line and line.endswith("-> pair")


def test_formb170_case_48_rows_takes_the_pair(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_GDN_FUSE_MAX_ROWS", "64")  # even with the cap raised: the measurement decides
    assert _decide(48, 48.8, 27.5)[0] is False


def test_without_measurement_the_cap_alone_not_cached(monkeypatch):
    timer, calls = _timer({"f": 1.0, "p": 2.0})
    assert gfc.decide("out", (1, 2), 6, lambda: "f", lambda: "p", None, can_time=False, timer=timer) is True
    assert gfc.decide("out", (1, 2), 48, lambda: "f", lambda: "p", None, can_time=False, timer=timer) is False
    monkeypatch.setenv("FLLIPER_FORMHP_GDN_FUSE_CALIB", "0")
    assert gfc.decide("out", (1, 2), 6, lambda: "f", lambda: "p", None, can_time=True, timer=timer) is True
    assert calls == [] and gfc.GdnFuseChoice.decisions == {}


def test_one_measurement_per_key_and_failure_keeps_the_pair():
    d1, c1 = _decide(6, 5.0, 9.0)
    d2, c2 = _decide(6, 50.0, 9.0)          # cached: the second timer is never called
    assert d1 is True and d2 is True and c2 == []
    d3, _ = _decide(7, RuntimeError("graph"), 9.0)
    assert d3 is False


def test_call_sites_decide_before_the_kernel_runs():
    out = open(os.path.join(_PY, "flliper", "srt", "layers", "gdn_out_fused.py")).read()
    body = out[out.index("def maybe(mod, core"):]
    assert body.index("gfc.decide(") < body.index("return gdn_out(*prep)")
    inn = open(os.path.join(_PY, "flliper", "srt", "layers", "gdn_in_fused.py")).read()
    body = inn[inn.index("def maybe(mod, h"):]
    assert body.index("gfc.decide(") < body.index("ba = ba_layer(h)[0]") < body.index("got = gdn_in(")
