# SPDX-License-Identifier: Apache-2.0
"""formhp-vramhaus-1108 EVEN-PEND: the chunk room's give-back keeps the price of the width the pass RUNS at (after CHUNK-EVEN), not of the fit
before EVEN narrowed it. CPU only.

Evidence: boot 230v7x2 (image rev e8c8224e6, ``boot_weg2_dkrnfnvfp4bbar1sw311090608_e8c8224e66_1109_060911.D.log``), card 0 = RTX 5090:
  * "FORMHP-CHUNK-EVEN rest=134129 fit=16384 cap=16384 -> width=14912 parts=9"; CHUNK-FIT priced rows=16384 need=5774 MiB (beyond the kept
    pool's widest 14912 rows: WIDEN price, pool credit 171 MiB) while the 14912-row passes ran inside the kept pool ("CREDIT-USABLE ON rows=14912
    mode=packed credit=3742 MiB"); in-pass transient 3332 MiB, card free start = end ~6.5 GiB on every pass;
  * "keep 10578 MiB for a 16384-row chunk (fits 14912, remaining 104305): card free 6805 MiB - keep 1024 ... - next chunk 5774 MiB pays no
    row back yet (waits for the pass end)" -- held until pass_end (the watcher: "6540 MiB frei seit mehr als 10 s").
One file, plain pytest, never -n.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20
WIDE, RUN = 16384, 14912
PRICE_WIDE, PRICE_RUN = 5774, 2000   # WIDEN price (credit 171) vs the running width inside the kept pool (credit 3742)


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_ep_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


OB = _sibling("test_formhp_overbook_1107")


def _world(monkeypatch, pend_run):
    f, ex, card = OB._room_230v7d(monkeypatch, free_mib=6541, lent_mib=10578)
    monkeypatch.setattr(cf, "effective_need_bytes",
                        lambda rows, *a, **k: (PRICE_WIDE if rows > RUN else PRICE_RUN if rows > 0 else 0) * MIB)
    f._pend = WIDE
    f._pend_run = pend_run
    return f, ex, card


def test_repro_230v7x2_the_decided_fit_holds_the_room_for_a_widen_that_never_runs(monkeypatch):
    """Pre-fix reference (no running width known): free 6541 - keep 1024 - 5774 < 0 -> not one row goes back."""
    f, ex, card = _world(monkeypatch, None)
    f.room(WIDE, 0, decode_live=False, long_queued=False)
    assert 10578 - ex.transient // MIB <= 1


def test_the_give_back_keeps_the_running_widths_price_free(monkeypatch):
    f, ex, card = _world(monkeypatch, (WIDE, RUN))
    f.room(WIDE, 0, decode_live=False, long_queued=False)
    paid = 10578 - ex.transient // MIB
    assert paid >= 6541 - 1024 - PRICE_RUN - 1, paid      # 3517 MiB of expert slots back during the chain
    assert (card.free // MIB) - paid >= 1024 + PRICE_RUN - 1, "the card still has keep + the running pass's price free"


def test_a_running_width_of_an_older_decision_is_not_used(monkeypatch):
    f, ex, card = _world(monkeypatch, (8192, 4096))
    assert f._pending_decision_rows() == WIDE
    f.room(WIDE, 0, decode_live=False, long_queued=False)
    assert 10578 - ex.transient // MIB <= 1


def test_the_running_width_only_ever_narrows_the_pending_pass(monkeypatch):
    f, ex, card = _world(monkeypatch, (WIDE, RUN))
    assert f._pending_decision_rows() == RUN
    assert f._pend == WIDE   # note_forward's rebook still compares the rows that ran against the decided rows
    f._pend_run = (WIDE, WIDE + 64)
    assert f._pending_decision_rows() == WIDE
    f._pend_run = (WIDE, 0)
    assert f._pending_decision_rows() == WIDE


def test_cleared_pending_holds_nothing_whatever_the_running_width(monkeypatch):
    f, ex, card = _world(monkeypatch, (WIDE, RUN))
    f.clear_pending("adder refused")
    assert f._pending_decision_rows() == 0


def test_decide_records_the_even_width_beside_the_decided_rows():
    """Source check of the one assignment (a full decide() needs the whole pricing world): ``_pend_run`` is set from ``_even``'s result."""
    src = Path(cf.__file__).read_text()
    i = src.index("self._pend = int(rows)   # formhp-overbook-1107")
    tail = src[i:src.index("\n    def ", i)]                    # to the end of ``decide``
    assert "w = self._even(rows, first_rem)" in tail and "self._pend_run = (int(rows), int(w))" in tail and "return w" in tail
