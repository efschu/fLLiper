# SPDX-License-Identifier: Apache-2.0
"""anker-stall-3a-1104 F3 v2: OWNED drains (writing_check(write_back=True) with ``only`` set) POLL bounded first (budget_ms,
Vorgabe 250) -- cheap 1 ms wakeups instead of an open-ended block on the scheduler thread. The ack of a needed write ALWAYS
still closes through synchronize(): an expired poll NAMES the overrun (held_over_budget + harm500 outside the planned
fallback bucket), it never reports an open ack as landed. Drains without ``only`` (evict tail, flip writeback, flush,
reset) keep the plain blocking form. budget<=0 = the plain form everywhere. Vorgabe AN, ON-Zeile once per boot.

Pinned (review s3a-review-1104, MUSS 1-4): expiry = named overrun, never "fertig"; scope = only-set drains; overrun is
counted as held_over_budget (liveness named, not a stuck walk); the tests sit over the CALLERS (own-drain through
_s108_drain_own's seam) and the two doubles -- lands-while-polled and NEVER-done -- both run. The s108 seam itself is held
by its own file (test_s108_d_turn_end_l2_1103/1020), green untouched with this form. Mutants: skip the barrier on expiry
(other.synced would stay 0), budget without ``only``, harm missing on overrun.
"""
from __future__ import annotations

import logging
import os
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache as URC, _OngoingWriteThrough  # noqa: E402


class Ev:
    """Double A: the copy LANDS while the bounded poll runs (query true after ``lands`` looks)."""

    def __init__(self, lands=2):
        self.done = False
        self.synced = 0
        self._tries = 0
        self._lands = lands

    def query(self):
        if self.done:
            return True
        self._tries += 1
        self.done = self._tries >= self._lands
        return self.done

    def synchronize(self):
        self.synced += 1
        self.done = True


class EvNever:
    """Double B (review: the never-done case of its own): query NEVER true; only the barrier closes it."""

    def __init__(self):
        self.done = False
        self.synced = 0

    def query(self):
        return False

    def synchronize(self):
        self.synced += 1
        self.done = True


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    fe.reset_for_tests()
    monkeypatch.setattr(URC, "_join_on_said", False, raising=False)
    monkeypatch.delenv("FLLIPER_PDFLIP_JOIN_BUDGET_MS", raising=False)
    monkeypatch.delenv("FLLIPER_PDFLIP_JOIN_HARM_MS", raising=False)
    yield
    fe.reset_for_tests()


def _mk(ev):
    t = types.SimpleNamespace()
    t.cache_controller = types.SimpleNamespace(ack_write_queue=[(None, ev, [7])])
    t.ongoing_write_through = {7: _OngoingWriteThrough(object(), None, [object()])}
    t.__dict__["_s108_drain_only"] = {7}
    t.calls = []
    t.writing_check = types.MethodType(URC.writing_check, t)
    return t


def _ack_stub(t):
    return lambda self_, ack_id, finish_event: (
        t.calls.append(ack_id), t.ongoing_write_through.pop(ack_id, None))


def test_landing_inside_the_budget_acks_through_the_barrier(monkeypatch):
    ev = Ev(lands=2)
    t = _mk(ev)
    monkeypatch.setattr(URC, "_s108_ack", staticmethod(_ack_stub(t)))
    t.writing_check(write_back=True)
    assert ev.synced == 1 and t.calls == [7]                       # the ack ran THROUGH synchronize()
    assert not t.cache_controller.ack_write_queue and 7 not in t.ongoing_write_through
    f = fe._FEATURES["evict_nowait"]
    assert int(f.counters.get("held_over_budget", 0)) == 0


def test_never_done_expiry_names_the_overrun_and_the_barrier_still_closes(monkeypatch):
    """The MUSS point: after the budget the caller does NOT see "landed" -- it sees a named overrun -- and the ack is
    closed by the barrier, not skipped. Returns in roughly budget_ms, not the 2-6 s of the open-ended form."""
    ev = EvNever()
    t = _mk(ev)
    monkeypatch.setattr(URC, "_s108_ack", staticmethod(_ack_stub(t)))
    monkeypatch.setenv("FLLIPER_PDFLIP_JOIN_BUDGET_MS", "60")
    t0 = time.perf_counter()
    t.writing_check(write_back=True)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5                                           # bounded poll: returned on its own, roughly at budget
    assert ev.synced == 1 and t.calls == [7]                       # closed THROUGH the barrier, never early
    f = fe._FEATURES["evict_nowait"]
    assert int(f.counters.get("held_over_budget", 0)) >= 1         # liveness named
    assert int(f.counters.get("harm500", 0)) >= 1                  # overrun outside the fallback harms


def test_drain_all_without_only_keeps_the_plain_blocking_form(monkeypatch):
    """flip writeback / flush / reset seam: no poll, one synchronize per needed ack."""
    ev = EvNever()
    t = _mk(ev)
    t.__dict__.pop("_s108_drain_only")
    monkeypatch.setattr(URC, "_s108_ack", staticmethod(_ack_stub(t)))
    monkeypatch.setenv("FLLIPER_PDFLIP_JOIN_BUDGET_MS", "60")      # would bound the POLL -- must not change drain-all
    t0 = time.perf_counter()
    t.writing_check(write_back=True)                               # only=None: the old blocking form
    assert time.perf_counter() - t0 < 0.5                          # double closes on synchronize immediately
    assert ev.synced == 1 and t.calls == [7]


def test_zero_budget_restores_the_plain_join_for_owned_drains(monkeypatch):
    ev = EvNever()
    t = _mk(ev)
    monkeypatch.setattr(URC, "_s108_ack", staticmethod(_ack_stub(t)))
    monkeypatch.setenv("FLLIPER_PDFLIP_JOIN_BUDGET_MS", "0")
    t.writing_check(write_back=True)
    assert ev.synced == 1 and t.calls == [7]
    assert int(fe._FEATURES["evict_nowait"].counters.get("held_over_budget", 0)) == 0


def test_harm_rule_threshold_and_fallback_buckets(monkeypatch):
    """Duration past harm_ms harms in EVERY bucket; a pure overrun harms only outside the planned fallback."""
    ev = Ev(lands=2)
    t = _mk(ev)
    monkeypatch.setattr(URC, "_s108_ack", staticmethod(_ack_stub(t)))
    monkeypatch.setenv("FLLIPER_PDFLIP_JOIN_HARM_MS", "0")
    t.__dict__["_nw_fallback"] = True
    t.writing_check(write_back=True)
    v = URC._evict_nowait_verdict(fe._FEATURES["evict_nowait"], 60)
    assert v[0] == "HARM" and "harm500=1" in v[2]                  # threshold bites in the fallback bucket too
    fe.reset_for_tests()
    ev2 = EvNever()
    t2 = _mk(ev2)
    monkeypatch.setattr(URC, "_s108_ack", staticmethod(_ack_stub(t2)))
    monkeypatch.setenv("FLLIPER_PDFLIP_JOIN_BUDGET_MS", "40")
    monkeypatch.delenv("FLLIPER_PDFLIP_JOIN_HARM_MS")
    t2.__dict__["_nw_fallback"] = True
    t2.writing_check(write_back=True)
    f = fe._FEATURES["evict_nowait"]
    assert int(f.counters.get("held_over_budget", 0)) >= 1         # planned fallback: named
    assert int(f.counters.get("harm500", 0)) == 0                  # ... not harmed for a mere overrun


def test_on_line_fires_once_per_boot(caplog, monkeypatch):
    caplog.set_level(logging.INFO, logger="flliper.srt.mem_cache.unified_radix_cache")
    ev = Ev(lands=1)
    t = _mk(ev)
    monkeypatch.setattr(URC, "_s108_ack", staticmethod(lambda self_, ack_id, finish_event: None))
    t.writing_check(write_back=True)
    t.writing_check(write_back=True)
    msgs = [r.getMessage() for r in caplog.records if "P0E-JOIN-BUDGET ON" in r.getMessage()]
    assert len(msgs) == 1 and "budget_ms=250" in msgs[0] and "scope=only" in msgs[0]
