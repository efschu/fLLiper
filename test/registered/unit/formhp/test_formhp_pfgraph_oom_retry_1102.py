# SPDX-License-Identifier: Apache-2.0
"""formhp-pfgraphoom-1102: a Form B host prefill-graph capture that runs out of memory is retried without its largest bucket, one
bucket per step, instead of taking every prefill eager (formb230ah/ai 1102: FALLBACK eager on 'CUDA error: out of memory' at bucket 96
after 512..128 captured). CPU only.

Pinned:
  * OOM -> the largest bucket goes, one per step, until a set captures; the captured line names the reduced set;
  * the failed capture's memory is released AFTER the except block (the traceback no longer holds the half-built runner);
  * a non-OOM failure, an OOM with one bucket left, and FLLIPER_FORMHP_PFGRAPH_OOM_RETRY=0 are the FALLBACK as before;
  * review 73 MUSS: the set that fit is stored per form key + card in the VRAM ledger store; the next boot starts there (no second
    OOM), probes one bucket up once its free MiB rose PROBE_UP_MIB above the failed set's (or no failure is recorded), and a boot
    where everything fits clears the record; the RETRY line names ms and the free MiB before the build / now.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import gc
import logging
import types
import weakref

import pytest

from flliper.srt import formhp_pfgraph as pf
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

BUCKETS = (64, 96, 128, 192, 256, 384, 512)


@pytest.fixture
def quiet(monkeypatch):
    monkeypatch.setattr(pf, "_free_mib", lambda m: 1000.0)
    monkeypatch.setattr(pf, "_ledger", lambda: None)
    monkeypatch.setattr(pf, "cursor_snapshot", lambda: None)
    monkeypatch.delenv("FLLIPER_FORMHP_PFGRAPH_OOM_RETRY", raising=False)


def _fits_up_to(limit, seen, exc_text="CUDA error: out of memory"):
    class Runner:
        def __init__(self, mr, buckets):
            seen.append(tuple(buckets))
            self.backend = types.SimpleNamespace(cleanup=lambda: None)
            if max(buckets) > limit:
                raise RuntimeError(exc_text)
            self._pf_ok = {b: "gain" for b in buckets}
            self._pf_report = [{"bucket": b, "on": True} for b in buckets]

        def selftest(self, gain):
            pass

    return Runner


def test_oom_drops_the_largest_bucket_step_by_step(monkeypatch, caplog, quiet):
    seen = []
    monkeypatch.setattr(pf, "_make_runner_class", lambda: _fits_up_to(256, seen))
    with caplog.at_level(logging.INFO, logger=pf.logger.name):
        r = pf._build_guarded(object(), BUCKETS, "EAGER")
    assert r != "EAGER"
    assert seen == [BUCKETS, BUCKETS[:-1], BUCKETS[:-2]]
    assert caplog.text.count("FORMHP-PFGRAPH RETRY") == 2
    assert "without the largest bucket 512" in caplog.text and "without the largest bucket 384" in caplog.text
    assert "FORMHP-PFGRAPH captured buckets=[64, 96, 128, 192, 256] on=[64, 96, 128, 192, 256]" in caplog.text
    assert "FALLBACK" not in caplog.text


def test_the_half_built_runner_is_gone_before_the_release(monkeypatch, quiet):
    """The release after a failed capture must see the half-built runner already unreachable (inside the except block the
    traceback pins it, and with it its graphs and pool)."""
    refs = []
    alive_at_release = []

    class Runner:
        def __init__(self, mr, buckets):
            refs.append(weakref.ref(self))
            if max(buckets) > 64:
                raise RuntimeError("CUDA error: out of memory")
            self._pf_ok = {64: "gain"}
            self._pf_report = [{"bucket": 64, "on": True}]

        def selftest(self, gain):
            pass

    def release():
        gc.collect()
        alive_at_release.append(refs[-1]() is not None)

    monkeypatch.setattr(pf, "_make_runner_class", lambda: Runner)
    monkeypatch.setattr(pf, "_release_after_failure", release)
    r = pf._build_guarded(object(), (64, 96), "EAGER")
    assert isinstance(r, Runner)
    assert alive_at_release == [False]


def test_accelerator_error_text_counts_as_oom():
    class AcceleratorError(RuntimeError):
        pass

    assert pf.capture_oom(AcceleratorError("CUDA error: out of memory\nSearch for `cudaErrorMemoryAllocation'"))
    assert not pf.capture_oom(RuntimeError("CUDA error: invalid argument"))


@pytest.mark.parametrize("case", ["not_oom", "one_bucket", "switch_off"])
def test_fallback_as_before(monkeypatch, caplog, quiet, case):
    seen = []
    text = "capture refused: whatever" if case == "not_oom" else "CUDA error: out of memory"
    buckets = (512,) if case == "one_bucket" else BUCKETS
    if case == "switch_off":
        monkeypatch.setenv("FLLIPER_FORMHP_PFGRAPH_OOM_RETRY", "0")
    monkeypatch.setattr(pf, "_make_runner_class", lambda: _fits_up_to(0, seen, text))
    with caplog.at_level(logging.INFO, logger=pf.logger.name):
        assert pf._build_guarded(object(), buckets, "EAGER") == "EAGER"
    assert seen == [buckets]
    assert "FORMHP-PFGRAPH RETRY" not in caplog.text
    assert "FORMHP-PFGRAPH FALLBACK eager: the prefill graph capture failed (RuntimeError: " + text[:20] in caplog.text


def test_oom_down_to_one_bucket_then_fallback(monkeypatch, caplog, quiet):
    seen = []
    monkeypatch.setattr(pf, "_make_runner_class", lambda: _fits_up_to(0, seen))
    with caplog.at_level(logging.INFO, logger=pf.logger.name):
        assert pf._build_guarded(object(), (64, 96, 128), "EAGER") == "EAGER"
    assert seen == [(64, 96, 128), (64, 96), (64,)]
    assert caplog.text.count("FORMHP-PFGRAPH RETRY") == 2 and "FALLBACK eager" in caplog.text


# ---------------------------------------------------------------------------------------------------------------------------------
# review 73 MUSS: the fit set persisted per form key + card (VRAM ledger store)
# ---------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def store(monkeypatch, tmp_path):
    led = types.SimpleNamespace(key="formkey", card=0, boot="boot-a", path=str(tmp_path / "formhp-vram-ledger.json"))
    monkeypatch.setattr(pf, "_ledger", lambda: led)
    monkeypatch.setattr(pf, "cursor_snapshot", lambda: None)
    monkeypatch.delenv("FLLIPER_FORMHP_PFGRAPH_OOM_RETRY", raising=False)
    free = {"mib": 1000.0}
    monkeypatch.setattr(pf, "_free_mib", lambda m: free["mib"])
    return led, free


def _rec(led):
    from flliper.srt import formhp_vram_ledger as vl

    return vl.card_entry(led.key, led.card, led.path).get(pf.STORE_FIELD)


def test_the_fit_is_stored_and_the_next_boot_starts_there(monkeypatch, caplog, store):
    led, free = store
    seen = []
    monkeypatch.setattr(pf, "_make_runner_class", lambda: _fits_up_to(256, seen))
    with caplog.at_level(logging.INFO, logger=pf.logger.name):
        pf._build_guarded(object(), BUCKETS, "EAGER")
    rec = _rec(led)
    assert rec["fit"] == [64, 96, 128, 192, 256] and rec["configured"] == list(BUCKETS) and rec["fail_free_mib"] == 1000.0
    assert "FORMHP-PFGRAPH STORED card=0 fit=[64, 96, 128, 192, 256]" in caplog.text
    assert "ran out of memory after" in caplog.text and "free MiB before the build 1000, before this attempt 1000, now 1000" in caplog.text
    # next boot, same free: starts at the stored fit -- no OOM again
    seen.clear()
    caplog.clear()
    led.boot = "boot-b"
    with caplog.at_level(logging.INFO, logger=pf.logger.name):
        r = pf._build_guarded(object(), BUCKETS, "EAGER")
    assert r != "EAGER" and seen == [BUCKETS[:-2]]
    assert "FORMHP-PFGRAPH RETRY" not in caplog.text and "START buckets=[64, 96, 128, 192, 256]" in caplog.text
    assert _rec(led)["fail_free_mib"] == 1000.0  # kept: the failed set was not tried again


def test_more_free_probes_one_bucket_up_and_falls_back_to_the_fit(monkeypatch, store):
    led, free = store
    seen = []
    monkeypatch.setattr(pf, "_make_runner_class", lambda: _fits_up_to(256, seen))
    pf._build_guarded(object(), BUCKETS, "EAGER")
    seen.clear()
    free["mib"] = 1000.0 + pf.PROBE_UP_MIB
    pf._build_guarded(object(), BUCKETS, "EAGER")
    assert seen == [BUCKETS[:-1], BUCKETS[:-2]]  # one step up, OOM, back to the fit
    assert _rec(led)["fail_free_mib"] == 1000.0 + pf.PROBE_UP_MIB
    # the code got fixed: 384 fits now -> stored; no failure of 512 recorded yet -> the boot after probes 512 at once
    seen.clear()
    free["mib"] = 2000.0
    monkeypatch.setattr(pf, "_make_runner_class", lambda: _fits_up_to(384, seen))
    pf._build_guarded(object(), BUCKETS, "EAGER")
    assert seen == [BUCKETS[:-1]] and _rec(led) == {**_rec(led), "fit": list(BUCKETS[:-1]), "fail_free_mib": None}
    seen.clear()
    monkeypatch.setattr(pf, "_make_runner_class", lambda: _fits_up_to(512, seen))
    pf._build_guarded(object(), BUCKETS, "EAGER")
    assert seen == [BUCKETS] and _rec(led) is None  # everything fits: the record is cleared


def test_an_empty_fit_skips_the_capture_until_free_rises(monkeypatch, caplog, store):
    led, free = store
    seen = []
    monkeypatch.setattr(pf, "_make_runner_class", lambda: _fits_up_to(0, seen))
    assert pf._build_guarded(object(), (64, 96), "EAGER") == "EAGER"
    assert _rec(led)["fit"] == [] and _rec(led)["fail_free_mib"] == 1000.0
    seen.clear()
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=pf.logger.name):
        assert pf._build_guarded(object(), (64, 96), "EAGER") == "EAGER"
    assert seen == [] and "stored fit is empty" in caplog.text
    free["mib"] = 1000.0 + pf.PROBE_UP_MIB
    monkeypatch.setattr(pf, "_make_runner_class", lambda: _fits_up_to(64, seen))
    assert pf._build_guarded(object(), (64, 96), "EAGER") != "EAGER"
    assert seen == [(64,)] and _rec(led)["fit"] == [64]


def test_another_configured_set_ignores_the_record_and_a_non_oom_stores_nothing(monkeypatch, store):
    led, free = store
    seen = []
    monkeypatch.setattr(pf, "_make_runner_class", lambda: _fits_up_to(256, seen))
    pf._build_guarded(object(), BUCKETS, "EAGER")
    seen.clear()
    pf._build_guarded(object(), (64, 96, 128, 192, 256, 384), "EAGER")
    assert seen[0] == (64, 96, 128, 192, 256, 384)
    assert pf.start_buckets(BUCKETS, {"fit": [64, 128]}, 1e9)[0] == BUCKETS
    led2 = types.SimpleNamespace(key="other", card=0, boot="x", path=led.path)
    monkeypatch.setattr(pf, "_ledger", lambda: led2)
    monkeypatch.setattr(pf, "_make_runner_class", lambda: _fits_up_to(0, seen, "capture refused: whatever"))
    assert pf._build_guarded(object(), BUCKETS, "EAGER") == "EAGER"
    assert _rec(led2) is None
