# SPDX-License-Identifier: Apache-2.0
"""formhp-zca16-1029: the CPU-tier W4A16-vs-Q8 A/B script (scripts/formhp/formhp_cpu_arith_ab.py) without a server.

Pinned: the arithmetic proof from the boot log (old and new marker texts; a FAILED self-test is never an arm), the refusal to measure a
server whose log contradicts the arm, the top-20 KLD (zero on identical distributions, positive and finite otherwise, missing tokens
bounded through the rest bucket), decode comparison only over positions with the same context, and the compare report end to end.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os

import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
SCRIPT = os.path.join(REPO, "scripts", "formhp", "formhp_cpu_arith_ab.py")


@pytest.fixture(scope="module")
def m():
    spec = importlib.util.spec_from_file_location("formhp_cpu_arith_ab", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TS = "[2026-10-29 19:00:00 TP0] "


@pytest.mark.parametrize("text,want", [
    ("FORMHP-CPU-W4A16 selftest=PASSED rows=3 -> ON: the CPU tier ...", "w4a16"),
    ("FORMHP-CPU-W4A16 q8 BY EXPLICIT CHOICE (FLLIPER_FORMHP_CPU_ARITH=q8, ...)", "q8"),
    ("FORMHP-CPU-W4A16 off (FLLIPER_FORMHP_CPU_W4A16=0, A/B only): the CPU tier ...", "q8"),     # 1131d9447 images
    ("FORMHP-CPU-W4A16 selftest=FAILED(x) -> fall-back Q8_0 kernel 2: ...", None),                 # old silent fall-back
    ("FORMHP-CPU-W4A16 selftest=FAILED(x) -> STOP: ...", None),
    ("something else", None),
])
def test_arith_from_line(m, text, want):
    assert m.arith_from_line(TS + text) == want


def test_arith_from_log_takes_the_last_tp0_line(m, tmp_path):
    p = tmp_path / "boot_x.D.log"
    p.write_text(TS + "FORMHP-CPU-W4A16 selftest=PASSED a -> ON\n"
                 + "[2026-10-29 19:00:01 TP0] FORMHP-CPU-W4A16 q8 BY EXPLICIT CHOICE (b)\n"
                 + "[2026-10-29 19:00:02 TP1] FORMHP-CPU-W4A16 selftest=PASSED c -> ON\n")
    arith, line = m.arith_from_log(str(p))
    assert arith == "q8" and "TP0" in line


def test_run_refuses_a_server_of_the_other_arm(m, tmp_path, capsys):
    p = tmp_path / "boot_x.D.log"
    p.write_text(TS + "FORMHP-CPU-W4A16 selftest=PASSED a -> ON\n")
    rc = m.main(["run", "--arm", "q8", "--out", str(tmp_path / "o.json"), "--log", str(p), "--url", "http://127.0.0.1:9"])
    assert rc == 3 and not (tmp_path / "o.json").exists()
    assert "FLLIPER_FORMHP_CPU_ARITH=q8" in capsys.readouterr().err


def _dist(probs):
    return {k: math.log(v) for k, v in probs.items()}


def test_kl_topk(m):
    p = _dist({"a": 0.6, "b": 0.3, "c": 0.05})
    assert m.kl_topk(p, p) == pytest.approx(0.0, abs=1e-12)
    q = _dist({"a": 0.5, "b": 0.35, "c": 0.1})
    exact = 0.6 * math.log(0.6 / 0.5) + 0.3 * math.log(0.3 / 0.35) + 0.05 * math.log(0.05 / 0.1) + 0.05 * math.log(0.05 / 0.05)
    assert m.kl_topk(p, q) == pytest.approx(exact, rel=1e-9)
    # a token in only one list goes into the rest bucket: P rest = 0.1 (c + tail), Q rest = 0.1 (d + tail) -> zero here, and in
    # general never above the true KL (coarse-graining lowers KL)
    q2 = _dist({"a": 0.6, "b": 0.3, "d": 0.08})
    assert m.kl_topk(p, q2) == pytest.approx(0.0, abs=1e-12)
    full_p = {"a": 0.6, "b": 0.3, "c": 0.05, "d": 0.01, "e": 0.04}
    full_q = {"a": 0.5, "b": 0.3, "c": 0.01, "d": 0.15, "e": 0.04}
    true_kl = sum(full_p[k] * math.log(full_p[k] / full_q[k]) for k in full_p)
    approx = m.kl_topk(_dist({k: full_p[k] for k in "abc"}), _dist({k: full_q[k] for k in "abd"}))
    assert 0.0 < approx <= true_kl + 1e-12 and math.isfinite(approx)
    assert math.isnan(m.kl_topk({}, q))


def test_topk_dict_merges_duplicate_keys(m):
    d = m.topk_dict([("x", math.log(0.2)), ("x", math.log(0.1)), ("y", None)])
    assert d == {"x": pytest.approx(math.log(0.3))}


def test_decode_compares_only_same_context_positions(m):
    pa = _dist({"a": 0.9, "b": 0.1})
    pb = _dist({"a": 0.2, "b": 0.8})
    ref = [dict(tokens=["a", "a", "a", "a"], top=[pa, pa, pa, pa])]
    oth = [dict(tokens=["a", "b", "x", "y"], top=[pa, pb, pb, pb])]
    c = m.compare_decode(ref, oth)
    # positions 0 (same) and 1 (first divergence, same context) -- never 2 and 3
    assert c["positions"] == 2 and c["greedy_prefix_mean"] == 1 and c["greedy_identical"] == 0
    assert c["top1_agree"] == pytest.approx(0.5)
    assert c["kl_ref_oth"]["max"] > 0.5 and c["kl_ref_oth"]["p50"] in (0.0, c["kl_ref_oth"]["max"])


def test_prefill_skips_different_inputs(m):
    pa = _dist({"1": 0.9, "2": 0.1})
    ref = [dict(ids=[1, 2], top=[pa, pa]), dict(ids=[5], top=[pa])]
    oth = [dict(ids=[1, 2], top=[pa, pa]), dict(ids=[6], top=[pa])]
    c = m.compare_prefill(ref, oth)
    assert c["positions"] == 2 and c["kl_ref_oth"]["max"] == pytest.approx(0.0, abs=1e-12) and c["top1_agree"] == 1.0


def _run(arm, door, toks):
    pa = _dist({"a": 0.7, "b": 0.3})
    t = lambda d: dict(gc={k: (d if k == "door_wait_ms" else 1.0) for k in ("door_wait_ms", "span_ms", "host_tier_ms", "peer_wait_ms",  # noqa: E731
                                                                            "cpu_rtt_ms", "dense_ms")},
                       hc_wall_ms=30.0, client_tok_s=200.0, running_max=1)
    dec = [dict(tokens=toks, top=[pa] * len(toks))]
    pre = [dict(ids=[1, 2], top=[pa, pa])]
    return dict(arm=arm, arith_log=arm, log="/x/boot_a.D.log", timing={"dec1": [t(door), t(door)], "dec6": [t(door * 2)]},
                decode=[dec, dec], prefill=[pre, pre])


def test_compare_report_end_to_end(m, tmp_path, capsys):
    a, b = tmp_path / "A.json", tmp_path / "B.json"
    a.write_text(json.dumps(_run("w4a16", 4.0, ["a", "a"])))
    b.write_text(json.dumps(_run("q8", 3.0, ["a", "b"])))
    assert m.main(["compare", str(a), str(b)]) == 0
    out = capsys.readouterr().out
    assert "| dec1 | door_wait_ms | 4.00 | 3.00 | -25.0 |" in out
    assert "| dec6 | door_wait_ms | 8.00 | 6.00 | -25.0 |" in out
    assert "decode (gleicher Kontext)" in out and "Rauschboden decode w4a16 rep0/rep1" in out
    assert "Greedy-Folgen identisch 0/1" in out
