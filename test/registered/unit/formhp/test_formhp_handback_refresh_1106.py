# SPDX-License-Identifier: Apache-2.0
"""§84 (plan-1106 item 3, step 2): the hand-back's side result is kept young while its second phase waits for the scheduler's boundary.

Evidence (+ boot 230ed ``..._1106_135545.D.log``): the C++ RUN puts the scheduler's boundaries ~3 s apart, the side
thread answers in tens of ms, the result is applied at a boundary and was older than MAX_AGE_S (0.5 s) at the next one: stale, posted again, stale, posted
again, stale -> ``starved()`` -> the block on the round path after three boundaries: post -> give-back = 10 s (11 of 42 give-backs of
that boot inline). Now the side thread re-measures the two cheap values (general cache left, resident free blocks) while the request is pending; the
empty_cache stays done. The age rule remains the safety net.

CPU only, plain pytest, never -n."""

from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as CF  # noqa: E402
from flliper.srt import formhp_handback_side as HB  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20


@pytest.fixture(autouse=True)
def _world(monkeypatch):
    monkeypatch.delenv(HB.ENV, raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_HANDBACK_SIDE_REFRESH", raising=False)
    HB.reset_for_tests()
    import torch

    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    gcs = iter(range(100, 10000, 10))
    monkeypatch.setattr(CF, "_host_general_cache", lambda: next(gcs) * MIB)
    monkeypatch.setattr(CF, "resident_cache_free_bytes", lambda device=None, stream=None: 7 * MIB)
    yield
    HB.reset_for_tests()


def _post(need_resident=True):
    HB.post({"ev": None, "dev": 0, "stream": 0, "why": "prefill-done", "need_resident": need_resident, "ring_mib": 0.0, "stg": (0.0, 0)})


def _first():
    r = HB._tick(None)
    assert r is not None
    return r


def test_a_pending_result_is_measured_again_on_the_side_thread():
    _post()
    r1 = _first()
    time.sleep(0.005)
    r2 = HB._tick(None)                      # nothing new requested, the request still pending: re-measured
    assert r2 is not None and r2["seq"] == r1["seq"] and r2["t"] > r1["t"] and r2["gc1"] != r1["gc1"]
    assert r2["sync_ms"] == r1["sync_ms"] and r2["empty_ms"] == r1["empty_ms"]   # the empty_cache is not repeated
    assert HB.stats()["refreshed"] == 1


def _late_boundary_check():
    """The boundary applies the freshest result of the box 3 s after the first measurement: the second phase accepts it."""
    _post()
    r1 = _first()
    r1["t"] = time.monotonic() - 3.0         # what the unrefreshed result looks like at the next RUN boundary
    r2 = HB._tick(None)                      # None without a refresh
    HB._apply(r2 if r2 is not None else r1)
    got = HB.take()
    assert got is not None, HB.stats()
    assert HB.stats()["stale"] == 0 and HB.stats()["applied"] == 1


def test_the_result_a_late_boundary_applies_is_not_stale():
    _late_boundary_check()


def test_mutant_no_refresh_is_stale_at_the_late_boundary(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_SIDE_REFRESH", "0")
    with pytest.raises(AssertionError):
        _late_boundary_check()
    assert HB.stats()["stale"] == 1          # the old behaviour: dropped, posted again


def test_the_age_rule_stays_as_the_safety_net():
    _post()
    r = _first()
    r["t"] = time.monotonic() - 3.0
    HB._apply(r)                             # applied, but not refreshed (taken only now): dropped as before
    assert HB.take() is None and HB.stats()["stale"] == 1


def test_no_refresh_once_taken_or_without_a_request():
    assert HB._tick(None) is None
    _post()
    _first()
    HB._apply(HB._tick(None))
    assert HB.take() is not None
    assert HB._tick(None) is None            # nothing pending any more: the side thread is idle again


def test_the_refresh_ends_after_its_bound(monkeypatch):
    monkeypatch.setattr(HB, "REFRESH_MAX_S", -1.0)
    _post()
    _first()
    assert HB._tick(None) is None            # a request nobody takes in time ends stale as before


def test_a_new_request_replaces_the_old_ones_refresh():
    _post()
    r1 = _first()
    time.sleep(0.002)
    _post()                                   # a second give-back posts again before the first was taken
    r2 = _first()
    assert r2["seq"] != r1["seq"]
    r3 = HB._tick(None)
    assert r3 is not None and r3["seq"] == r2["seq"]


def test_without_a_resident_snapshot_only_the_host_counter_is_read(monkeypatch):
    calls = []
    monkeypatch.setattr(CF, "resident_cache_free_bytes", lambda device=None, stream=None: calls.append(1) or 7 * MIB)
    _post(need_resident=False)
    _first()
    HB._tick(None)
    assert calls == []


def test_take_names_the_wait_for_the_second_phase(caplog):
    import logging

    _post()
    r = _first()
    HB._apply(r)
    with caplog.at_level(logging.INFO, logger=HB.logger.name):
        assert HB.take() is not None
    assert "FORMHP-HANDBACK-SIDE TAKE: post -> take" in caplog.text
    assert HB.stats()["delay_ms_max"] >= 0.0
