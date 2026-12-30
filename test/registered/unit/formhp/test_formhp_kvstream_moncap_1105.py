# SPDX-License-Identifier: MIT AND Apache-2.0
"""formhp-kvstream-moncap-1105 -- the ADDENDUM on formhp-oom230ce-1105 (which moved the KVSTREAM monitor's poll inside the barlink capture
exclusion and unwinds a failed capture's allocator route). What this file adds on top, stacked on that fix:
  * capture skips are COUNTED -- the gate-closed skip and a late collision alike -- and every periodic FORMHP-KVSTREAM line carries
    capture_skips=N (an uncounted, unshown skip leaves the boot blind to how often the monitor yielded);
  * a late capture collision (a global-mode capture outside graph_capture's wrapper) is classified from the CUDA wording and costs the TICK,
    not the monitor -- the 230ce death shape; "monitor stopped" stays reserved for real faults, named;
  * the gate pass functions are read through the module EVERY tick, so a rebind takes effect on the next tick;
  * the loud import-fallback (a process without the gate polls ungated, by name) is pinned as surviving.
CPU only through the host simulation (no CUDA on the monitor path there; the gate is pure-Python state -- the simulated capture is the same
pause the real parallel_state.graph_capture holds). CUDA_VISIBLE_DEVICES=, TRITON_INTERPRET=1, no -n."""

from __future__ import annotations

import inspect
import logging
import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ["TRITON_INTERPRET"] = "1"

import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

import test_formhp_kvstream_missclass_1104 as M  # the package's own helpers: make_layer / sel / _pool

ks = M.ks

CAPTURE_MSG = "CUDA error: CUDA error: operation not permitted when stream is capturing"


def _wait(cond, secs):
    end = time.monotonic() + secs
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.1)
    return False


def test_capture_collision_classifier():
    from flliper.srt import formhp_kvstream as ksm

    assert ksm._capture_collision(Exception(CAPTURE_MSG))                       # the exact boot wording
    assert ksm._capture_collision(Exception("cudaErrorStreamCaptureUnsupported"))
    assert not ksm._capture_collision(RuntimeError("CUDA error: out of memory"))  # a real fault stays fatal
    assert not ksm._capture_collision(RuntimeError("boom"))


def test_monitor_source_keeps_the_loud_import_fallback_and_the_per_tick_lookup():
    from flliper.srt import formhp_kvstream as ksm

    src = inspect.getsource(ksm)
    assert "monitor without the capture exclusion" in src                       # the fix's named ungated fallback survives
    assert "not _gate._enter_poll_pass()" in src and "not _enter()" not in src  # looked up through the module every tick


def test_gate_open_skips_are_counted_and_the_monitor_survives(ks, monkeypatch, caplog):
    """Gate closed (a capture open) -> ticks skipped WITH a tally, nothing prints, the thread lives; once the exclusion lifts the line comes,
    carrying capture_skips."""
    import flliper.srt.distributed.device_communicators.barlink_abort_gate as bag

    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM_LOG_S", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM_LOG_ROUNDS", "1")
    layer = M.make_layer(ks)
    pool = M._pool(ks, layer)
    layer.resolve(M.sel(range(20)))
    monkeypatch.setattr(bag, "_enter_poll_pass", lambda: False)  # what pause_polling holds for the length of every capture
    with caplog.at_level(logging.INFO, logger="flliper.srt.formhp_kvstream"):
        t = pool.start_monitor()
        assert t is not None
        assert _wait(lambda: int(getattr(pool, "_capture_skips", 0)) >= 2, 6.0), "ticks were not counted as capture skips"
        assert t.is_alive()
        assert not any("FORMHP-KVSTREAM calls=" in r.getMessage() for r in caplog.records)  # nothing printed while the gate was closed
        monkeypatch.setattr(bag, "_enter_poll_pass", lambda: True)  # the per-tick lookup must pick the rebind up without a restart
        assert _wait(lambda: any("FORMHP-KVSTREAM calls=" in r.getMessage() for r in caplog.records), 6.0), "no line after the capture lifted"
        t._stop_event.set()
    line = next(r.getMessage() for r in caplog.records if "FORMHP-KVSTREAM calls=" in r.getMessage())
    assert "capture_skips=" in line and "misses_new=20" in line, line


def test_late_collision_is_counted_not_fatal(ks, monkeypatch, caplog):
    """Belt: a capture error landing inside the read (a capture path outside graph_capture's wrapper) skips the tick, is counted, and the
    monitor keeps working on the next tick -- the 230ce death shape, now survivable."""
    layer = M.make_layer(ks)
    pool = M._pool(ks, layer)
    layer.resolve(M.sel(range(30)))
    real = pool.counters_read
    state = {"n": 0}

    def flaky():
        state["n"] += 1
        if state["n"] <= 2:
            raise Exception(CAPTURE_MSG)
        return real()

    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM_LOG_S", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM_LOG_ROUNDS", "1")
    pool.counters_read = flaky
    with caplog.at_level(logging.INFO, logger="flliper.srt.formhp_kvstream"):
        t = pool.start_monitor()
        assert _wait(lambda: any("FORMHP-KVSTREAM calls=" in r.getMessage() for r in caplog.records), 8.0), caplog.text
        assert t.is_alive()
        t._stop_event.set()
    assert int(pool._capture_skips) >= 2
    assert not any("monitor stopped" in r.getMessage() for r in caplog.records)


def test_real_error_still_stops_named(ks, monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM_LOG_S", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM_LOG_ROUNDS", "0")
    layer = M.make_layer(ks)
    pool = M._pool(ks, layer)
    layer.resolve(M.sel(range(5)))

    def boom():
        raise RuntimeError("boom-monitor-test")

    pool.counters_read = boom
    with caplog.at_level(logging.WARNING, logger="flliper.srt.formhp_kvstream"):
        t = pool.start_monitor()
        assert _wait(lambda: any("monitor stopped" in r.getMessage() for r in caplog.records), 6.0), caplog.text
        assert "boom-monitor-test" in "".join(r.getMessage() for r in caplog.records)
        t.join(2.0)
    assert not t.is_alive()


def test_counters_line_always_names_the_tally(ks):
    layer = M.make_layer(ks)
    pool = M._pool(ks, layer)
    layer.resolve(M.sel(range(3)))
    line = pool.counters_line()
    assert line is not None and "capture_skips=0" in line, line
