# SPDX-License-Identifier: Apache-2.0
"""Schema + behaviour test of the Form-B FORMHP-ROUND line (spec 6 WP13).

CPU only, no model. Pins:
  * the emitted line carries exactly ROUND_KEYS in order, round-trips
    through the parser, and the verdict recomputes from the numbers;
  * the two gates on the line (COLD_KILL at the spec 3.2 4.1/layer line,
    WINDOW_OVERFLOW at spec 3.3's > 6 unique cold per layer);
  * the parser REFUSES prose mentions, internally inconsistent lines and a
    verdict that disagrees with its own numbers;
  * the collector refuses a half-recorded round;
  * the numerics harness (KLD / top-1 / noise band) on synthetic logits.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import formhp_instruments as fi


def _counts(n=48, fill=1):
    return [fill] * n


def test_line_has_exactly_the_schema_keys_in_order():
    line = fi.round_line(7, _counts(), [0.01, 0.02], [0.03], [])
    assert line.startswith(fi.ROUND_PREFIX + " round=7 ")
    keys = [tok.split("=", 1)[0] for tok in line.split()[1:]]
    assert tuple(keys) == fi.ROUND_KEYS
    assert "\n" not in line


def test_round_trip_and_fields():
    counts = [0, 1, 2, 3] * 12
    line = fi.round_line(
        12, counts, [0.5, 0.1, 0.9], [0.2], overflow_layers=[], swap_bytes=123456
    )
    rec = fi.parse_round_line(line)
    assert rec["round"] == 12 and rec["layers"] == 48
    assert rec["cold_counts"] == counts
    assert rec["cold_total"] == sum(counts) and rec["cold_max"] == 3
    assert abs(rec["cold_mean"] - 1.5) < 1e-9
    assert rec["swap_bytes"] == 123456
    assert rec["door_wait_p50_ms"] == pytest.approx(0.5)
    assert rec["door_wait_p90_ms"] == pytest.approx(0.9)
    assert rec["xchg_wait_p90_ms"] == pytest.approx(0.2)
    assert rec["verdict"] == "OK"


def test_no_samples_emit_dash_not_zero():
    rec = fi.parse_round_line(fi.round_line(0, _counts()))
    assert rec["door_wait_p50_ms"] is None and rec["xchg_wait_p90_ms"] is None
    assert rec["overflow_layers"] == [] and rec["swap_bytes"] == 0


def test_percentile_is_an_observed_value():
    vals = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    assert fi.percentile_nearest(vals, 0.9) == 9.0
    assert fi.percentile_nearest(vals, 0.5) == 5.0
    assert fi.percentile_nearest([3.0], 0.9) == 3.0
    with pytest.raises(ValueError):
        fi.percentile_nearest([], 0.5)


def test_verdicts():
    # spec 3.2: mean cold per layer above 4.1 -> COLD_KILL
    assert fi.round_verdict(4.1) == "OK"
    assert fi.round_verdict(4.11) == "COLD_KILL"
    # spec 3.3: an overflow layer -> WINDOW_OVERFLOW; COLD_KILL outranks it
    assert fi.round_verdict(1.0, [5]) == "WINDOW_OVERFLOW"
    assert fi.round_verdict(5.0, [5]) == "COLD_KILL"
    c = _counts(fill=1)
    c[5] = 7
    line = fi.round_line(1, c, overflow_layers=[5])
    assert fi.parse_round_line(line)["verdict"] == "WINDOW_OVERFLOW"
    assert fi.parse_round_line(fi.round_line(1, _counts(fill=5)))["verdict"] == "COLD_KILL"


def test_emitter_refuses_bad_inputs():
    with pytest.raises(fi.FormhpInstrumentsError):
        fi.round_line(-1, _counts())
    with pytest.raises(fi.FormhpInstrumentsError):
        fi.round_line(0, [])
    with pytest.raises(fi.FormhpInstrumentsError):
        fi.round_line(0, [1, -1])
    with pytest.raises(fi.FormhpInstrumentsError):
        fi.round_line(0, _counts(), [float("nan")])
    with pytest.raises(fi.FormhpInstrumentsError):
        fi.round_line(0, _counts(), overflow_layers=[48])
    with pytest.raises(fi.FormhpInstrumentsError):
        fi.round_line(0, _counts(), swap_bytes=-1)


def test_parser_none_prose_and_malformed():
    assert fi.parse_round_line("nothing to see here") is None
    for prose in (
        "the FORMHP-ROUND line is documented in the spec",
        "FORMHP-ROUNDED round=1",
        "FORMHP-ROUND: counts follow",
    ):
        with pytest.raises(fi.FormhpInstrumentsError):
            fi.parse_round_line(prose)
    good = fi.round_line(3, _counts(), [0.1])
    # a field missing
    with pytest.raises(fi.FormhpInstrumentsError, match="missing"):
        fi.parse_round_line(good.replace(" swap_bytes=0", ""))
    # cold_total disagreeing with the histogram
    with pytest.raises(fi.FormhpInstrumentsError, match="cold_total"):
        fi.parse_round_line(good.replace("cold_total=48", "cold_total=49"))
    # layers disagreeing with the histogram length
    with pytest.raises(fi.FormhpInstrumentsError, match="layers"):
        fi.parse_round_line(good.replace("layers=48", "layers=47"))
    # a verdict that contradicts its own numbers
    with pytest.raises(fi.FormhpInstrumentsError, match="verdict"):
        fi.parse_round_line(good.replace("verdict=OK", "verdict=COLD_KILL"))
    with pytest.raises(fi.FormhpInstrumentsError, match="verdict"):
        fi.parse_round_line(good.replace("verdict=OK", "verdict=MAYBE"))
    # a non-numeric field
    with pytest.raises(fi.FormhpInstrumentsError, match="non-numeric"):
        fi.parse_round_line(good.replace("swap_bytes=0", "swap_bytes=x"))


def test_parser_finds_the_marker_inside_a_log_prefix():
    line = "[2026-10-25 21:00:00 TP0] INFO " + fi.round_line(9, _counts())
    assert fi.parse_round_line(line)["round"] == 9


def test_collector_round(caplog):
    col = fi.FormhpRoundCollector(layers=4)
    col.start_round(5)
    for layer in range(4):
        col.record_layer(layer, cold=layer, door_wait_ms=0.1 * layer,
                         xchg_wait_ms=0.2, overflow=(layer == 3))
    col.record_swap_bytes(1000)
    col.record_swap_bytes(24)
    with caplog.at_level("INFO"):
        line = col.finish_round()
    rec = fi.parse_round_line(line)
    assert rec["cold_counts"] == [0, 1, 2, 3] and rec["overflow_layers"] == [3]
    assert rec["swap_bytes"] == 1024
    assert any(fi.ROUND_PREFIX in r.getMessage() for r in caplog.records)
    # next round starts clean
    col.start_round(6)
    for layer in range(4):
        col.record_layer(layer, cold=0)
    assert fi.parse_round_line(col.finish_round())["swap_bytes"] == 0


def test_collector_refuses_misuse():
    col = fi.FormhpRoundCollector(layers=3)
    with pytest.raises(fi.FormhpInstrumentsError):
        col.record_layer(0, 0)  # no open round
    with pytest.raises(fi.FormhpInstrumentsError):
        col.record_swap_bytes(1)
    with pytest.raises(fi.FormhpInstrumentsError):
        col.finish_round()
    col.start_round(0)
    col.record_layer(0, 1)
    with pytest.raises(fi.FormhpInstrumentsError, match="twice"):
        col.record_layer(0, 1)
    with pytest.raises(fi.FormhpInstrumentsError, match="outside"):
        col.record_layer(3, 1)
    with pytest.raises(fi.FormhpInstrumentsError, match="unrecorded"):
        col.finish_round()  # layers 1, 2 never recorded
    with pytest.raises(fi.FormhpInstrumentsError, match="never finished"):
        col.start_round(1)


# --- numerics harness (logit level) ---------------------------------------
def test_compare_tensors_cosine_and_refusals():
    a = torch.randn(64)
    d = fi.compare_formhp_tensors(a, a.clone())
    assert d.max_abs == 0.0 and d.cosine == pytest.approx(1.0) and d.rel_l2 == 0.0
    d2 = fi.compare_formhp_tensors(a, -a)
    assert d2.cosine == pytest.approx(-1.0)
    with pytest.raises(fi.FormhpNumericsRefusal):
        fi.compare_formhp_tensors(a, torch.randn(63))
    with pytest.raises(fi.FormhpNumericsRefusal):
        fi.compare_formhp_tensors(torch.arange(4), torch.arange(4))


def test_kld_known_value_and_gate():
    ref = torch.tensor([[0.0, 0.0]])
    assert fi.kld_from_logits(ref, ref.clone()) == (0.0, 0.0)
    # KL(uniform || [e^1, 1]/(e+1)) closed form
    test = torch.tensor([[1.0, 0.0]])
    q = torch.softmax(test.double(), -1)[0]
    want = float((0.5 * (torch.log(torch.tensor(0.5, dtype=torch.float64)) - torch.log(q))).sum())
    mean, mx = fi.kld_from_logits(ref, test)
    assert mean == pytest.approx(want) and mx == pytest.approx(want)

    g = torch.Generator().manual_seed(0)
    logits = torch.randn(256, 512, generator=g)
    tiny = logits + 1e-4 * torch.randn(256, 512, generator=g)
    res = fi.tier_ab_gate(logits, tiny)
    assert res.ok and res.top1_total == 256
    assert fi.within_noise(0.0)
    assert not fi.within_noise(0.01)
    bad = logits + 2.0 * torch.randn(256, 512, generator=g)
    res2 = fi.tier_ab_gate(logits, bad)
    assert not res2.ok
    assert any(r.startswith("kld exceed") for r in res2.reasons)
    assert res2.max_kld >= res2.mean_kld
