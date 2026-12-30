# SPDX-License-Identifier: Apache-2.0
"""formhp-exl3-1121 (warm 2): a family whose sweep left variants out is swept again at its next round (CPU only, plain pytest, never -n).

FINDING 22.11. -- ``FORMHP-CXXWARM BOOT FAIL key=seg:bs8 by=11 of 12 selacc variants captured`` (EXL3 332b77a3d6) and the same self-test line in 10 of the last 70 boots, NVFP4
and EXL3 alike: ``FORMHP-SEGGRAPH name=selacc SELFTEST FAIL ... first_diff=out[1] (8,):int64 n_diff=1 first=6 eager=208719 replay=208720`` -- ONE sampled token, one or two ids beside the
eager one (77178/77177, 111343/111344, 198059/198060, 242630/242628, ...), each time another variant and another rung. The same kernels on the same inputs with the same RNG word: a draw
on a rounding boundary of the cumulative mass. The probe was forgotten, the family stayed "swept" and nothing asked again; the scheduler-side recording has no variant phases.
Pinned: the family is swept again on the NEXT round's inputs, at most ``SWEEP_RETRIES`` times; a variant that fails every time stays out and named; a retry is no estimate of a family.
"""

from __future__ import annotations

import logging
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_cxxwarm_direkt_b3_1113 as B3  # noqa: E402
from flliper.srt.speculative import formhp_segment_graph as sg  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(sg.ENV_SWEEP_RETRIES, raising=False)
    yield


def _noisy_body(st, tag, off_calls):
    """A body whose result is one beside the right one at the calls of ``off_calls`` (counted per body): the draw on a rounding boundary."""
    n = [0]

    def body(c):
        n[0] += 1
        st.calls.append(tag)
        out = c * tag + st.stats[0] + (1 if n[0] in off_calls else 0)
        st.stats[0] += 1
        return (out.to(torch.int32),)

    return body


def _done(seg, st):
    return seg.sweep_done((5, "x"), [torch.tensor([1, 2])], [st.stats, st.probs])


def test_the_default_is_two_retries_and_the_switch_reads_numbers(monkeypatch):
    assert sg.SWEEP_RETRIES == 2 and sg.sweep_retries() == 2
    monkeypatch.setenv(sg.ENV_SWEEP_RETRIES, "0")
    assert sg.sweep_retries() == 0
    monkeypatch.setenv(sg.ENV_SWEEP_RETRIES, "5")
    assert sg.sweep_retries() == 5
    monkeypatch.setenv(sg.ENV_SWEEP_RETRIES, "quatsch")
    assert sg.sweep_retries() == 2
    monkeypatch.setenv(sg.ENV_SWEEP_RETRIES, "-3")
    assert sg.sweep_retries() == 0


def test_a_variant_one_beside_at_its_first_self_test_is_captured_at_the_familys_next_round(monkeypatch, caplog):
    seg, st = B3._seg(monkeypatch), B3._St()
    # a probe calls its body three times (the warm-up rounds return without it): 1 = the eager run of the self-test, 2 = the capture, 3 = the replay -> the replay is one
    # beside (the failed boots' line)
    vs = [(("ok", 0), B3._variant_body(st, 2)), (("edge", 1), _noisy_body(st, 3, {3})), (("ok", 2), B3._variant_body(st, 4))]
    with caplog.at_level(logging.INFO):
        assert B3._sweep(seg, st, vs) == (2, 0, 1)
        assert not _done(seg, st), "the family is not handled: a variant is missing"
        assert seg.family_counts() == {5: 2}
        assert B3._sweep(seg, st, vs, cands=torch.tensor([7, 9])) == (1, 2, 0), "the next round's inputs: the two that exist are counted, the missing one is captured"
    assert _done(seg, st) and seg.family_counts() == {5: 3} and seg.sweep_retried == 1
    assert any("SELFTEST FAIL" in m and "('edge', 1)" in m for m in caplog.messages), "the first mismatch stays named"
    assert any("SWEEP RETRY 1/2 bs=5: captured=1 already=2 failed=0 -- every variant of the family is captured now" in m for m in caplog.messages)
    n = len(st.calls)
    assert B3._sweep(seg, st, vs) == (0, 3, 0) and len(st.calls) == n, "(a further call probes nothing)"


def test_a_variant_that_fails_every_time_stays_out_after_the_bound_and_is_named(monkeypatch, caplog):
    seg, st = B3._seg(monkeypatch), B3._St()
    wrong = _noisy_body(st, 3, set(range(3, 400, 3)))                  # every replay is beside: a graph that is really wrong
    vs = [(("ok", 0), B3._variant_body(st, 2)), (("wrong", 1), wrong)]
    with caplog.at_level(logging.INFO):
        assert B3._sweep(seg, st, vs) == (1, 0, 1) and not _done(seg, st)
        assert B3._sweep(seg, st, vs) == (0, 1, 1) and not _done(seg, st)
        assert B3._sweep(seg, st, vs) == (0, 1, 1) and _done(seg, st), "1 sweep + 2 retries: the family counts as handled"
    assert seg.family_counts() == {5: 1}, "the boot's verdict still sees the missing variant (seg:bs5 by=1 of 2)"
    assert seg.sweep_retried == 2
    assert any("SWEEP RETRY 2/2 bs=5: captured=0 already=1 failed=1 -- the variants left out stay eager until their first real round" in m for m in caplog.messages)
    key, _fam = seg._keys((5, "x"), [torch.tensor([1, 2])], [st.stats, st.probs], ("wrong", 1))
    assert key not in seg._ents, "forgotten, not dead (the rule of before)"


def test_without_retries_the_family_is_swept_once_as_before(monkeypatch):
    monkeypatch.setenv(sg.ENV_SWEEP_RETRIES, "0")
    seg, st = B3._seg(monkeypatch), B3._St()
    vs = [(("ok", 0), B3._variant_body(st, 2)), (("edge", 1), _noisy_body(st, 3, {3}))]
    assert B3._sweep(seg, st, vs) == (1, 0, 1)
    assert _done(seg, st) and seg.sweep_retried == 0, "MUTANT of the fix = this form: the failed boots (11 of 12, nothing asks again)"


def test_a_sweep_without_a_failure_is_one_sweep(monkeypatch):
    seg, st = B3._seg(monkeypatch), B3._St()
    assert B3._sweep(seg, st, [(("v", i), B3._variant_body(st, i + 2)) for i in range(3)]) == (3, 0, 0)
    assert _done(seg, st) and seg.sweep_retried == 0


def test_a_retry_is_no_estimate_of_a_family(monkeypatch):
    """The next family's ask at the distributor is the measured growth of the LAST family (x formula ratio): a retry that captures one variant must not shrink it."""
    seg, st = B3._seg(monkeypatch), B3._St()
    mib = 1 << 20
    snaps = iter([(0, 9000 * mib), (272 * mib, 8728 * mib),            # the family's sweep: +272 MiB (the running boot's figure at bs 8)
                  (272 * mib, 8728 * mib), (274 * mib, 8726 * mib)])   # the retry: +2 MiB
    monkeypatch.setattr(sg, "_mem_snapshot", lambda: next(snaps))
    vs = [(("ok", 0), B3._variant_body(st, 2)), (("edge", 1), _noisy_body(st, 3, {3}))]
    kw = dict(key_extra=(5, "x"), staged=[torch.tensor([1, 2])], pinned=[st.stats, st.probs], mutable=[st.stats], zero_check=st.probs, variants=vs, formula_mib=181.9)
    assert seg.sweep(**kw) == (1, 0, 1)
    assert seg.last_family_mib == 272.0 and abs(seg.last_ratio - 272.0 / 181.9) < 1e-9
    assert seg.sweep(**kw) == (1, 1, 0)
    assert seg.last_family_mib == 272.0 and abs(seg.last_ratio - 272.0 / 181.9) < 1e-9, "the retry's +2 MiB is not the family's figure"
    assert seg.sweep_mib == 274.0, "(the booked sum carries both)"
