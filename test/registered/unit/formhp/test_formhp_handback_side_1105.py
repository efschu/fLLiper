# SPDX-License-Identifier: Apache-2.0
"""formhp-handbackside-1105 (FORMHP-HANDBACK-SIDE, order A2 item 5): the chunk room's hand-back runs empty_cache + the residency snapshot
on the side thread; room() records an event, returns, and maps back at a later boundary with the side thread's figures. CPU only.

Pinned (on the formb139 hand-back repro of test_formhp_alloccache_1028):
  * the decision is bit-identical: rows paid back, credit, general-cache residue -- side form against the round-path form;
  * SYNC GUARD: 0 synchronize / empty_cache / memory_snapshot on the scheduler thread in the side form; the side thread ran them;
  * nothing is mapped back before the side result is there (the rows stay lent: never a map-back onto bytes the driver has not got back);
  * a stale result (older than MAX_AGE_S) is dropped and posted again; three in a row run the block on the round path once;
  * switch 0 / no side worker: the old block (mutant "back in the path" -> red);
  * ON line once ("Zeile fehlt" -> red), FEATURE-EFFECT handback-side with the round-path ms.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
import threading
import time
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_chunk_fit as CF  # noqa: E402
from flliper.srt import formhp_handback_side as HB  # noqa: E402
from flliper.srt import formhp_kv_elastic as KE  # noqa: E402
from flliper.srt import formhp_round_side as rs  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

try:
    from flliper.srt.layers.moe import formhp_swap_cascade as _SC  # noqa: F401
except Exception:  # noqa: BLE001
    _SC = None

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

MIB = 1 << 20
MAIN = threading.main_thread()


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_hb_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


AC = _sibling("test_formhp_alloccache_1028")


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    for e in (HB.ENV, rs.ENV):
        monkeypatch.delenv(e, raising=False)
    monkeypatch.setenv(rs.TICK_ENV, "1")
    rs.reset_for_tests()
    HB.reset_for_tests()
    fe.reset_for_tests()
    yield
    rs.reset_for_tests()
    HB.reset_for_tests()
    fe.reset_for_tests()


def _card(monkeypatch, side=True):
    f, ex, calls, gc = AC._card(monkeypatch, free0_mib=2769, held_mib=3036, gc_before_mib=1314, gc_after_mib=660, resident_mib=700)
    cuda = sys.modules["torch"].cuda
    by = {"main": [], "side": []}

    def wrap(name, fn):
        def f2(*a, **k):
            by["main" if threading.current_thread() is MAIN else "side"].append(name)
            return fn(*a, **k)
        return f2

    for name in ("synchronize", "empty_cache", "memory_snapshot"):
        setattr(cuda, name, wrap(name, getattr(cuda, name)))

    class _Ev:
        def record(self, stream=None):
            by["main"].append("Event.record")

        def synchronize(self):
            by["main" if threading.current_thread() is MAIN else "side"].append("Event.synchronize")

    if side:
        cuda.Event = _Ev
        rs.register("host-jobs", lambda st: None, lambda r: None)   # the side worker the host's jobs started
    return f, ex, calls, gc, by


def _drive(f, ex, held0, n=400):
    for _ in range(n):
        rs.round_boundary(None)
        f.room(16384, 0, decode_live=False, long_queued=False)
        if ex.transient != held0:
            return True
        time.sleep(0.002)
    return False


def test_side_form_is_bit_identical_and_the_round_path_never_syncs(monkeypatch):
    f0, ex0, calls0, _g0, by0 = _card(monkeypatch, side=False)
    f0.room(16384, 0, decode_live=False, long_queued=False)
    want = (ex0.transient, f0._cache_resid, f0._cache_credit)
    assert "empty_cache" in by0["main"]                                       # the old form: on the round path

    rs.reset_for_tests()
    HB.reset_for_tests()
    f, ex, calls, gc, by = _card(monkeypatch, side=True)
    held0 = ex.transient
    f.room(16384, 0, decode_live=False, long_queued=False)
    assert ex.transient == held0 and HB.pending()                             # phase 1: nothing mapped back yet
    assert _drive(f, ex, held0)
    assert (ex.transient, f._cache_resid, f._cache_credit) == want, ((ex.transient, f._cache_resid, f._cache_credit), want)
    bad = [c for c in by["main"] if c != "Event.record"]
    assert bad == [], bad                                                      # SYNC GUARD on the scheduler thread
    assert "empty_cache" in by["side"] and "Event.synchronize" in by["side"] and "memory_snapshot" in by["side"]
    assert HB.stats()["applied"] == 1 and CF.EMPTY_CACHE_STATS.get("side_calls", 0) >= 1


def test_mutant_back_in_the_path_is_red(monkeypatch):
    monkeypatch.setenv(HB.ENV, "0")
    HB.reset_for_tests()
    f, ex, calls, gc, by = _card(monkeypatch, side=True)
    f.room(16384, 0, decode_live=False, long_queued=False)
    assert "empty_cache" in by["main"]                # what the guard above refuses


def test_no_side_worker_is_the_old_block(monkeypatch):
    f, ex, calls, gc, by = _card(monkeypatch, side=False)
    f.room(16384, 0, decode_live=False, long_queued=False)
    assert calls["empty"] == 1 and not HB.pending()


def test_stale_result_is_posted_again_and_three_run_the_old_block(monkeypatch):
    f, ex, calls, gc, by = _card(monkeypatch, side=True)
    held0 = ex.transient
    monkeypatch.setattr(HB, "MAX_AGE_S", -1.0)        # every result arrives too late
    for _ in range(600):
        rs.round_boundary(None)
        f.room(16384, 0, decode_live=False, long_queued=False)
        if ex.transient != held0:
            break
        time.sleep(0.002)
    assert HB.stats()["stale"] >= 3 and "empty_cache" in by["main"]     # starved -> once on the round path
    assert ex.transient != held0


def test_on_line_and_fe(monkeypatch, caplog):
    t = {"now": 0.0}
    monkeypatch.setattr(fe, "_clock", lambda: t["now"])
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT_WINDOW_S", "1")
    f, ex, calls, gc, by = _card(monkeypatch, side=True)
    with caplog.at_level(logging.INFO):
        held0 = ex.transient
        f.room(16384, 0, decode_live=False, long_queued=False)
        assert _drive(f, ex, held0)
    assert sum(1 for r in caplog.records if r.getMessage().startswith(HB.MARK + " ON")) == 1
    assert any("empty_cache ON THE SIDE THREAD" in r.getMessage() for r in caplog.records)
    t["now"] = 5.0
    lines = [ln for ln in fe.tick() if f"name={HB.FE_NAME}" in ln]
    assert lines and "metric=path_ms" in lines[0], lines


def test_mutant_line_missing_is_red(monkeypatch, caplog):
    HB._S["said"] = True                              # mutant: the ON line suppressed
    f, ex, calls, gc, by = _card(monkeypatch, side=True)
    with caplog.at_level(logging.INFO):
        f.room(16384, 0, decode_live=False, long_queued=False)
    assert not any(r.getMessage().startswith(HB.MARK + " ON") for r in caplog.records)
