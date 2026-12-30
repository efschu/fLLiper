# SPDX-License-Identifier: Apache-2.0
"""formhp-roomnow-1027: the chunk room lent for a long prefill is used by the SAME pass that asked for it.

Fix order 27.10. (formb45 =
408267d94,
PREFILLCLOCK wall_ms=377 tok_s=170 per 64-row chunk). Findings pinned here (CPU only, one file):

  * the formb45 cap itself is gone on c0dc803df: its one decision "FORMHP-CHUNK-FIT rows=64 cap=16384 need=2669 MiB
    avail=2940 MiB ... source=plan" (log line 1272) now prices 3520 rows (SMALL-CHUNK NEED, formhp-prefill-1027);
  * what is left: beside decoding requests' KV the card has ~1 GB and decide() says 192-384 rows (formb84
    7b5337f398 "rows=384 ... avail=1318 MiB", "rows=192 ... avail=1069 MiB"); the room that would lend 4117 MiB
    ("give 4117 MiB (was 26) for a 8000-row chunk (fits 384 ...)") was taken AFTER the decision
    (formhp_scheduler_hooks.chunk_fit_width: decide, then room), so the pass that asked ran the small chunk anyway and every
    first chunk of a long prompt paid the ~190 ms fixed per-chunk cost for a few hundred rows. Now a room that GREW in this
    pass re-decides the width at once.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import types

import pytest

from flliper.srt import formhp_chunk_fit as F
from flliper.srt import formhp_scheduler_hooks as H
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _k4_serial_line_hermetic():
    """formhp-k4-deadline-1102: these stand-in schedulers have decoding seats, so the decode deadline bounds the pass width (the fit's
    cap, which the room converge targets). Its serial prefill line is process-global (fed by every FORMHP-PREFILLCLOCK): a line left
    by an earlier test moved the cap (a=51 ms b=1.30 ms/row -> 704 rows). Each test starts from no serial round (the seed line)."""
    from flliper.srt import formhp_pdconc as _P

    _P.reset_serial_rounds_for_tests()
    yield
    _P.reset_serial_rounds_for_tests()


def test_formb45_decision_now_prices_thousands_of_rows_not_64():
    assert F.fit_rows(16384, 2940 * F.MIB, 64, None) >= 3072


class _Fit:
    """A ChunkFit whose avail is a number: the room lends ``lend`` MiB when asked for a long remainder."""

    def __init__(self, avail_mib: float, lend_mib: float):
        self.cap, self.page = 16384, 64
        self.avail, self.lend = avail_mib, lend_mib
        self.held = 0.0
        self.decides = 0
        self.last_room_grow = False

    def decide(self, forward_ct: int, first_rem=None, more_waiting=False) -> int:
        self.decides += 1
        return F.fit_rows(self.cap, int((self.avail + self.held) * F.MIB), self.page,
                          (4564, 5429 * F.MIB), mib_per_row=0.89)

    def room(self, rows_fit: int, remaining: int, decoding: bool = False, **_facts) -> None:  # handback-1027 facts
        if remaining > rows_fit and self.held == 0:
            self.held = self.lend
            self.last_room_grow = True


def _sched(fit, remaining=24171):
    req = types.SimpleNamespace(origin_input_ids=list(range(remaining)), prefix_indices=[])
    return types.SimpleNamespace(_formhp_chunk_fit=fit, forward_ct=7, chunked_req=req, waiting_queue=[], page_size=64)


def test_formb84_the_room_lent_in_this_pass_widens_this_pass():
    fit = _Fit(avail_mib=1069, lend_mib=4117)  # formb84 avail room
    rows = H.chunk_fit_width(_sched(fit), 16384)
    lent = F.fit_rows(16384, int((1069 + 4117) * F.MIB), 64, (4564, 5429 * F.MIB), mib_per_row=0.89)
    # formhp-roomconverge-1102 (eb09ff84c): decide, re-decide after the grow, and the converge step's decide after its top-up
    assert fit.decides == 3 and rows == lent and rows >= 16 * 192  # 192 rows before (the pass that asked ran small)


def test_no_growth_no_second_decision():
    fit = _Fit(avail_mib=8000, lend_mib=0)  # it fits as it is: the room asks for nothing
    rows = H.chunk_fit_width(_sched(fit, remaining=2000), 16384)
    assert fit.decides == 1 and rows == F.fit_rows(16384, 8000 * F.MIB, 64, (4564, 5429 * F.MIB), mib_per_row=0.89)


def test_chunkfit_room_names_a_growth(monkeypatch):
    """The real ChunkFit.room sets last_room_grow when set_transient took more than was held, and only then."""
    from flliper.srt import formhp_kv_elastic as KE

    class _Arena:
        slots_boot = 100

        def mapped(self, n):
            return 40000 * F.MIB

    class _Ex:
        transient, k, arena = 0, 120, _Arena()

        def set_transient(self, b):
            self.transient = int(b)

    ex = _Ex()
    monkeypatch.setattr(KE, "installed", lambda: ex)
    fit = F.ChunkFit(16384, 64)
    fit._avail = 1069 * F.MIB
    fit.room(192, 24171)
    assert ex.transient > 0 and fit.last_room_grow is True
    fit.room(16384, 24171)  # fits now (rows_fit >= target, no sample): nothing to grow
    assert fit.last_room_grow is False
