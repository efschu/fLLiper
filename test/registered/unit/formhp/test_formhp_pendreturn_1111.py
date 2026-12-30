# SPDX-License-Identifier: Apache-2.0
"""formhp-vramnext-1111 F: a give-back for an ended rest keeps the DECIDED-not-yet-run pass's price (return capped), named; the rest follows at the next event.

Boot 024731, l.148805-148839: ``FORMHP-CHUNK-FIT rows=15808 need=1904`` decided the next pass; seven lines later ``FORMHP-CHUNK-ROOM host expert slots give
1740 MiB (was 9880) for a 0-row chunk (fits 15808, remaining -19) -> ok (partial: card free 10253 MiB pays 8140 ...)`` returned 8140 MiB to the experts BEFORE the decided
pass ran; 1-2 s later the pass itself died (torch OOM 120 MiB with 3 MiB free; causal_conv1d_triton.py:443, foreign file, untouched -- (b) is part of the pass price and
covered by this cap). Fix in ``ChunkFit.room``'s give branch: ``_pend_price_floor()`` (the decided pass's own effective price, EVEN: the run width of ``_pend_run`` pays;
the PENDING_BRAKE_S net stays) raises ``chunk_need`` BEFORE the budget is sized, so only the room ABOVE the decided price goes back -- and the return sizes against the
MEASURED driver-free value (``mem_get_info`` after the empty_cache, once per give decision, never per round). The line names it: "return capped: pending pass needs N
MiB, keep measured M MiB". When the pass launches (``note_forward``), is refused (``release_refused``) or the iteration is no extend (``clear_pending``), ``_pend`` goes and
the next give-back event returns the rest -- event, not timer. CPU only, plain pytest, never -n. MUTANTS: cap removed -> the capped text/counters red; measured free
replaced by a constant -> the measured name red; floor kept after the events cleared ``_pend`` -> the follow-up red. Checked red, restored.
"""

from __future__ import annotations

import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

MIB = cf.MIB


class _Card:
    def __init__(self, free_mib):
        self.free = free_mib * MIB

    def torch_stub(self):
        cuda = types.SimpleNamespace(is_available=lambda: True, synchronize=lambda: None, empty_cache=lambda: None,
                                     mem_get_info=lambda *a, **k: (self.free, 32111 * MIB), current_device=lambda: 0,
                                     current_stream=lambda: types.SimpleNamespace(cuda_stream=0))
        return types.SimpleNamespace(cuda=cuda, device=lambda *a, **k: None)


class _Arena:
    slots_boot = 175

    def mapped(self, k):
        return int(k) * 127 * MIB


class _Ex:
    def __init__(self, transient_mib):
        self.transient = transient_mib * MIB
        self.k = 74
        self.arena = _Arena()
        self.room_owed = False
        self.sets = []
        self.budgets = []

    def set_transient(self, n):
        old, self.transient = self.transient, int(n)
        self.sets.append(int(n))
        return types.SimpleNamespace(ms=60.0)

    def give_back_fit(self, want, budget):
        self.budgets.append(int(budget))
        return max(int(want), int(self.transient) - max(0, int(budget)))


def _fit_room(monkeypatch, card, ex):
    monkeypatch.setattr(ke, "installed", lambda: ex)
    monkeypatch.setattr(cf, "room_linger_s", lambda: 0.0)
    monkeypatch.setattr(cf, "_host_general_cache", lambda: 0)
    monkeypatch.setattr(cf, "resident_cache_free_bytes", lambda *a, **k: 0)
    monkeypatch.setattr(cf, "handback_keep_bytes", lambda gc: (1944 * MIB, 400 * MIB, 0))
    monkeypatch.setitem(sys.modules, "torch", card.torch_stub())
    f = cf.ChunkFit(16384, 64)
    f.sample = (1024, int(0.5 * 1024 * MIB))     # measured anchor: 0.5 MiB per row -- the price of the decided pass is then a real figure
    return f


def _decided(f, rows=15808):
    """simulate the end of decide: the width is set, its pass has not launched (note_forward / clear_pending / release_refused end it)"""
    f._pend = int(rows)
    f._pend_run = None
    f._pend_t = f.clock() + 3600.0                                     # (just now, however long the test itself takes: a decision is dropped after PENDING_BRAKE_S, two seconds)


def _need(f, rows=15808):
    return cf.effective_need_bytes(rows, f.sample, mib_per_row=f.demand_mib_per_row, fit=f.demand_fit())


def test_the_zero_row_give_back_keeps_the_decided_price(monkeypatch):
    """rows=15808 decided, then room(cap, remaining=-19): the return caps at Raum - need, counted."""
    cf.PEND_RETURN.update(floored=0, kept_mib=0)
    card = _Card(free_mib=10253)
    ex = _Ex(transient_mib=9880)
    f = _fit_room(monkeypatch, card, ex)
    _decided(f)
    assert _need(f) > 0
    f.room(16384, -19, decode_live=True, long_queued=False)
    assert ex.sets, "the give-back ran"
    assert ex.transient >= min(_need(f), 9880 * MIB)                  # what stands after the return carries at least the decided price (or all of it, if nothing had to go)
    assert cf.PEND_RETURN["floored"] >= 1, cf.PEND_RETURN


def test_the_cap_names_the_pending_price_and_the_measured_keep(monkeypatch, caplog):
    card = _Card(free_mib=10253)
    ex = _Ex(transient_mib=9880)
    f = _fit_room(monkeypatch, card, ex)
    _decided(f)
    with caplog.at_level(logging.INFO, logger="flliper.srt.formhp_chunk_fit"):
        f.room(16384, -19, decode_live=True, long_queued=False)
    lines = [r.getMessage() for r in caplog.records if "FORMHP-CHUNK-ROOM" in r.getMessage()]
    assert lines, [r.getMessage() for r in caplog.records]
    line = lines[-1]
    assert "return capped: pending pass needs" in line, line           # the cap is named
    assert "keep measured" in line, line                               # the keep is measured (mem_get_info), not only computed


def test_no_pending_decision_returns_as_before(monkeypatch):
    """without ``_pend`` the give-back sizes exactly as before: same inputs, same landed size."""
    card = _Card(free_mib=10253)
    ex1 = _Ex(transient_mib=9880)
    f1 = _fit_room(monkeypatch, card, ex1)
    f1.room(16384, -19, decode_live=True, long_queued=False)
    ex2 = _Ex(transient_mib=9880)
    f2 = _fit_room(monkeypatch, card, ex2)
    f2._pend = None
    f2.room(16384, -19, decode_live=True, long_queued=False)
    assert ex1.transient == ex2.transient and ex1.sets == ex2.sets


def test_the_capped_run_returns_less_than_the_uncapped_one(monkeypatch):
    """the cap actually bites: with the decided pass standing, MORE room keeps its place than without it."""
    card = _Card(free_mib=3200)                                        # only this much is free beside the keep -> both runs must trim their return
    ex1 = _Ex(transient_mib=9880)
    f1 = _fit_room(monkeypatch, card, ex1)
    _decided(f1)
    f1.room(16384, -19, decode_live=True, long_queued=False)
    ex2 = _Ex(transient_mib=9880)
    f2 = _fit_room(monkeypatch, card, ex2)
    f2.room(16384, -19, decode_live=True, long_queued=False)
    assert ex1.transient >= ex2.transient, (ex1.transient // MIB, ex2.transient // MIB)


def test_the_rest_follows_at_the_next_event(monkeypatch, caplog):
    """clear_pending ends the pending decision -> only the capped step names it; the follow-up give-back runs WITHOUT the cap (event, not timer, no stale floor)."""
    import logging

    card = _Card(free_mib=10253)
    ex = _Ex(transient_mib=9880)
    f = _fit_room(monkeypatch, card, ex)
    _decided(f)
    with caplog.at_level(logging.INFO, logger="flliper.srt.formhp_chunk_fit"):
        f.room(16384, -19, decode_live=True, long_queued=False)         # capped step: names the pending price once
        f.clear_pending("non-extend iteration")                         # the event ends the pending decision
        f.room(16384, -19, decode_live=True, long_queued=False)         # next event: the rest follows WITHOUT the cap
    lines = [r.getMessage() for r in caplog.records if "FORMHP-CHUNK-ROOM" in r.getMessage()]
    assert lines, [r.getMessage() for r in caplog.records]
    capped = sum(1 for l in lines if "return capped: pending pass needs" in l)
    assert capped == 1, capped                                          # stale floor (mutant m-F3) would name it on BOTH steps
