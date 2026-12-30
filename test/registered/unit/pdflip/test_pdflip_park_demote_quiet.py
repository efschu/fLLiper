# SPDX-License-Identifier: Apache-2.0
"""The copy of what group P has read to L3 runs beside the first pass of group D and costs it next to nothing (pdflip/park_demote.py): what it computes in Python is a small part of the time, whatever else happens."""
from __future__ import annotations

import logging
import re
import time
from types import SimpleNamespace as NS

import pytest

from flliper.srt.mem_cache import l3_write_behind
from flliper.srt.mem_cache.storage.file import pageio
from flliper.srt.pdflip import handoff_pending, park_demote
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

POOL = NS(arena="the arena")


class Clock:
    """A thread's three clocks. ``batches``: per batch what it computes in Python, what in the library, what it waits (seconds)."""

    def __init__(self, batches):
        self.now, self.cpu, self.lib, self.batches, self.rests = 1000.0, 5.0, 2.0, list(batches), []
        self.copied = 0

    def perf_counter(self):
        return self.now

    def time(self):
        return 1.7e9 + self.now

    def thread_time(self):
        return self.cpu

    def outside_s(self):
        return self.lib

    def copy(self, _arena, stems):
        python, lib, waits = self.batches[self.copied]
        self.copied += 1
        self.now, self.cpu, self.lib = self.now + python + lib + waits, self.cpu + python + lib, self.lib + lib
        return {"written": len(stems), "bytes": len(stems)}

    def rest(self, seconds):
        self.rests.append(seconds)
        self.now += seconds


def _run(monkeypatch, batches, pages=None):
    c = Clock(batches)
    monkeypatch.setattr(park_demote, "time", c)
    monkeypatch.setattr(pageio, "outside_s", c.outside_s)
    monkeypatch.setattr(handoff_pending, "rid_spans", lambda _pool: [("handoff", "r1", [f"p{i}" for i in range(pages or 256 * len(batches))])])
    recs = park_demote.demote_once(NS(arena_copy_to_disk=c.copy), [POOL], batch=256, rest=c.rest)
    return c, recs


def test_behind_a_batch_it_rests_until_its_python_was_a_small_part_of_the_time(monkeypatch):
    c, recs = _run(monkeypatch, [(0.003, 0.020, 0.0), (0.001, 0.020, 0.0), (0.003, 0.004, 0.010), (0.0, 0.0, 0.0)])
    assert c.rests == pytest.approx([0.003 / park_demote.SHARE - 0.023, 0.003 / park_demote.SHARE - 0.017])      # (the second wrote for longer than that anyway)
    assert recs[0]["written"] == 1024 and recs[0]["ms"] == pytest.approx((c.now - 1000.0) * 1e3)
    assert 0.007 <= park_demote.SHARE * (c.now - 1000.0) * 1.001


def test_it_never_rests_long_whatever_a_batch_took(monkeypatch):
    c, _ = _run(monkeypatch, [(16.0, 0.0, 0.0), (0.05, 0.0, 0.0)])                # (a module that is loaded the first time)
    assert c.rests == [park_demote.REST_S] * 2 and park_demote.REST_S <= 0.2


def test_while_a_read_waits_for_room_in_host_ram_it_does_not_rest(monkeypatch):
    monkeypatch.setitem(l3_write_behind._room, "waiting", 1)
    c, recs = _run(monkeypatch, [(0.01, 0.0, 0.0)] * 3)
    assert c.rests == [] and recs[0]["written"] == 768


def test_the_line_says_when_it_ran_and_what_it_took_from_the_others(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    c, _ = _run(monkeypatch, [(0.004, 0.020, 0.0)] * 5, pages=5 * 256 - 100)
    line, = [r.getMessage() for r in caplog.records if "#248 PARK-DEMOTE rid=r1" in r.getMessage()]
    got = {k: float(v) for k, v in re.findall(r" (ms|python_ms|t0_unix_ms)=(\d+)", line)}
    assert got == {"ms": round((c.now - 1000.0) * 1e3), "python_ms": 20, "t0_unix_ms": 1.7e12 + 1e6}


def test_a_stopped_thread_does_not_rest_to_the_end(monkeypatch):
    monkeypatch.setattr(handoff_pending, "rid_spans", lambda _pool: [("handoff", "r1", [f"p{i}" for i in range(2560)])])
    monkeypatch.setattr(park_demote, "REST_S", 30.0)
    monkeypatch.setattr(park_demote, "SHARE", 0.0005)

    def copy(_arena, stems):
        t = time.thread_time()
        while time.thread_time() - t < 0.02:
            pass
        d.stop.set()
        return {"written": len(stems)}

    d = park_demote._Demoter(NS(arena_copy_to_disk=copy), lambda: [POOL], 0.01)
    t0 = time.monotonic()
    d.thread.start()
    d.thread.join(20)
    assert not d.thread.is_alive() and time.monotonic() - t0 < 15


def test_what_the_library_computes_is_counted_for_the_thread_that_asked(tmp_path):
    import threading

    pio, before = pageio.load(), pageio.outside_s()
    if pio is None:
        pytest.skip("needs gcc")
    names, data = [f"{i:02x}page" for i in range(200)], bytes(1 << 18)
    import ctypes

    at = ctypes.cast(ctypes.c_char_p(data), ctypes.c_void_p).value
    pio.write_names(str(tmp_path), names, len(data), [at] * 200, False)
    mine, seen = pageio.outside_s() - before, []
    t = threading.Thread(target=lambda: seen.append(pageio.outside_s()))
    t.start()
    t.join()
    assert mine > 0.0005 and seen == [0.0]
