# SPDX-License-Identifier: Apache-2.0
"""formhp-roomchg-1105 (CPU only) instrument of the KV-elastic room change.

230ci: room change 61-90 ms in the steady state, 20-40 per minute; per grow unmap 61 ms (tms set_spans), plan 28, pre 20 (outliers
to 500 ms: adoption in ahead_stop("grow")), sync1 10 (outliers 86-98 ms: device-wide, waits for foreign copy streams), move 8.

Pinned:
  (1) ``ArenaRows.set_rows`` counts its saver calls and the handles they make / release -- exactly the lattice cells that come or go
      (checked against the plans' cell sets), and its set_spans time;
  (2) the grow line names the 'pre' split (check / stop / adopted / ready / kfor), ``streams_busy`` and ``set_rows=...``; the shrink
      line ``set_rows=...``; the parts carry reader / driver / handles;
  (3) STREAMS-BUSY: the device-wide sync is still the LAST call (danger direction: an unmap after a fence that skipped a reader),
      busy named streams are waited for and named first, off = the plain sync; the grow fences before its first set_spans with the
      split wired;
  (4) FEATURE-EFFECT room-price: physics = p90 of (reader + driver) per change -- AT_PHYSICS when the change is its page work,
      IMPL_GAP naming the largest gap part otherwise.
"""
from __future__ import annotations

import os
import random
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import pytest  # noqa: E402

import test_formhp_kv_elastic_1026 as kt  # noqa: E402
import test_formhp_roomprice_1103 as rp  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_stream_names as fsn  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


# ---------------------------------------------------------------------------------------------------------------------
# (1) set_rows stats
# ---------------------------------------------------------------------------------------------------------------------
def test_set_rows_counts_exactly_the_cells_that_come_or_go():
    ar = rp._arena(L=6, seed=4)
    rng = random.Random(5)
    for _ in range(25):
        k = rng.randrange(ke.MIN_HOST_SLOTS, ar.slots_boot + 1)
        want = 0
        for b, size, ms in ar._allocs:
            old = set(ar._plan(size, ms, ar.rows_on))
            new = set(ar._plan(size, ms, k))
            want += len(old ^ new)            # cells unmapped + cells mapped fresh (each one handle)
        assert ar.set_rows(k) == 0
        st = ar.last_stats
        assert st["calls"] == len(ar._allocs)
        assert st["handles"] == want, (k, st, want)
        assert st["spans_ms"] >= 0.0 and st["total_ms"] >= st["spans_ms"]
        assert st["dir"] in ("up", "down", "same")


def test_set_rows_after_a_failed_call_recounts_from_the_mapped_plan():
    ar = rp._arena(L=3, seed=6)
    calls = {"n": 0}
    real = ar.spans.set_spans

    def flaky(ptr, sp, now):
        calls["n"] += 1
        return 2 if calls["n"] == 2 else real(ptr, sp, now)   # the second allocation fails once

    ar.spans.set_spans = flaky
    k0 = ar.rows_on
    assert ar.set_rows(k0 - 8) == 2 and ar.rows_on == k0     # rolled back
    ar.spans.set_spans = real
    k = k0 - 8
    want = sum(len(set(ar._plan(s, ms, ar.rows_on)) ^ set(ar._plan(s, ms, k))) for _b, s, ms in ar._allocs)
    assert ar.set_rows(k) == 0 and ar.last_stats["handles"] == want


# ---------------------------------------------------------------------------------------------------------------------
# (2) the lines and parts
# ---------------------------------------------------------------------------------------------------------------------
def test_grow_and_shrink_lines_carry_the_split(caplog):
    w = rp._room_world()
    ex = w.ex
    ex.transient = 400
    with caplog.at_level("INFO"):
        ch = ex.grow(1000)
    assert "pre_split=check:" in ch.note and ",stop:" in ch.note and ",adopted:" in ch.note and ",kfor:" in ch.note
    assert "streams_busy=-" in ch.note          # no CUDA fence wired in the test: named as such
    assert "set_rows=calls:" in ch.note and "handles:" in ch.note and "us_per_handle:" in ch.note
    for k in ("reader", "driver", "handles", "stop", "plan", "pre"):
        assert k in ch.parts, (k, ch.parts)
    assert ch.parts["handles"] == ex.arena.last_stats["handles"] > 0
    ex.transient = 0
    sh = ex.shrink(1000)
    assert "set_rows=calls:" in sh.note
    assert sh.parts["reader"] == 0.0 and sh.parts["handles"] > 0   # a give-back that only maps up waits for no reader


# ---------------------------------------------------------------------------------------------------------------------
# (3) STREAMS-BUSY
# ---------------------------------------------------------------------------------------------------------------------
class _S:
    def __init__(self, log, name, busy):
        self.log, self.name, self.busy = log, name, busy

    def query(self):
        self.log.append(("q", self.name))
        return not self.busy

    def synchronize(self):
        self.log.append(("s", self.name))
        self.busy = False


@pytest.fixture
def fake_cur(monkeypatch):
    import torch

    log = []
    cur = _S(log, "cur", False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: cur)
    fsn._reset_for_tests()
    yield log
    fsn._reset_for_tests()


def test_timed_sync_waits_named_busy_streams_then_the_device(fake_cur):
    log = fake_cur
    a, b, c = _S(log, "a", True), _S(log, "b", False), _S(log, "c", True)
    fsn.note("hicache_write", a)
    fsn.note("cold_copy", b)
    _ms, txt = fsn.timed_sync([("fill", c)], sync=lambda: log.append(("device", None)))
    assert log[-1] == ("device", None), log                 # the device-wide fence is ALWAYS the last call
    assert ("s", "a") in log and ("s", "c") in log and ("s", "b") not in log
    assert "hicache_write:" in txt and "fill:" in txt and "cold_copy" not in txt


def test_timed_sync_off_is_the_plain_fence(fake_cur, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_SYNC_ATTRIB", "0")
    log = fake_cur
    fsn.note("hicache_write", _S(log, "a", True))
    _ms, txt = fsn.timed_sync(sync=lambda: log.append(("device", None)))
    assert log == [("device", None)] and txt == "off"


def test_timed_sync_survives_a_broken_stream_and_still_fences(fake_cur):
    log = fake_cur

    class Bad:
        def query(self):
            raise RuntimeError("torn down")

    fsn.note("dead", Bad())
    _ms, txt = fsn.timed_sync(sync=lambda: log.append(("device", None)))
    assert log[-1] == ("device", None)


def test_grow_with_the_split_wired_fences_before_any_page_goes():
    w = rp._room_world()
    ex = w.ex

    def named(extra=()):
        w.calls.append("sync")                              # the wired split ends in the device fence
        return "none"

    ex.sync_named = named
    ex.transient = 400
    ch = ex.grow(1000)
    sp = [i for i, c in enumerate(w.calls) if isinstance(c, tuple) and c[0] == "spans"]
    assert "sync" in w.calls and sp and w.calls.index("sync") < sp[0], w.calls
    assert "streams_busy=none" in ch.note


# ---------------------------------------------------------------------------------------------------------------------
# (4) FEATURE-EFFECT room-price
# ---------------------------------------------------------------------------------------------------------------------
def _ch(direction, ms, **parts):
    return types.SimpleNamespace(direction=direction, ms=ms, parts=parts)


def _line(monkeypatch, changes):
    from flliper.srt import feature_effect as fe
    from flliper.srt import formhp_roomprice_effect as rpe

    fe.reset_for_tests()
    t = {"now": 0.0}
    monkeypatch.setattr(fe, "_clock", lambda: t["now"])
    for ch, fence in changes:
        rpe.observe(ch, fence)
    t["now"] = 120.0
    lines = [ln for ln in fe.tick() if "name=room-price" in ln]
    fe.reset_for_tests()
    assert lines
    return lines[0]


def test_room_price_physics_is_reader_plus_driver(monkeypatch):
    # every change is its page work: 60 ms driver + 2 ms readers + 5 ms rest -> AT_PHYSICS
    chs = [(_ch("grow", 67.0, plan=3.0, pre=1.0, move=1.0, reader=2.0, driver=60.0, handles=800.0, stop=0.5), 0.1) for _ in range(10)]
    ln = _line(monkeypatch, chs)
    assert "verdict=AT_PHYSICS" in ln and "physics=62" in ln, ln
    for f in ("reader_ms_p90=2", "driver_ms_p90=60", "handles_p90=800", "us_per_handle_p50=75", "gap_top=plan:3"):
        assert f in ln, (f, ln)


def test_room_price_names_the_gap_when_planning_dominates(monkeypatch):
    chs = [(_ch("grow", 95.0, plan=28.0, pre=20.0, move=8.0, reader=1.0, driver=30.0, handles=400.0), 0.1) for _ in range(10)]
    ln = _line(monkeypatch, chs)
    assert "verdict=IMPL_GAP" in ln and "gap_top=plan:28" in ln, ln
