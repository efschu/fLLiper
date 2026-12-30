# SPDX-License-Identifier: Apache-2.0
"""formhp-handback-owedledger-1107 (CPU only): a hand-back closed as OWED keeps the lend ledger of the unpaid rest, so the later repay
restores the real victims first (not the hottest CPU experts by the prefill's heat); the repay is accounted in an OWED-TAIL record.

Evidence: boot_weg2_dkrnfnvfp4bbar1sw311070652_c88eb111a8_1107_065248 ``FORMHP-ROOM-HANDBACK ... owed_mib=186.0`` and
boot_..._1106_164545 ``owed_mib=1112.0`` / ``2852.0``: every owed close cleared ``self.lent``; the rest's victims
were filled back later by heat (``plan_layer_restore`` without a ledger).

Pinned:
  (1) owed close: only the entries still on CPU / RESERVE rows stay in the ledger (restored ones and elsewhere-placed ones go);
  (2) the repay (no hand-back open) restores exactly the kept victims; OWED-TAIL closes with rows / lent_back / back_frac / return_ms;
  (3) a new lend before the repay: the tail ends, the next hand-back counts the kept victims once (lent_rows == lent_back, no double count);
  (4) bounded: repeated owed cycles never grow the ledger past one entry per (layer, expert); a rest repaid while the KV took the rows
      closes the tail and clears the ledger (displaced, as at a full close);
  (5) switch off = the ledger cleared at the owed close as before.
"""
from __future__ import annotations

import importlib.util
import logging
import os
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

H, C = ke.TIER_HOST, ke.TIER_CPU


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_hbo_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


KV = _sibling("test_formhp_kv_elastic_1026")  # the fake card world (FakeStore / ArenaRows / the card mover)


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    ke.set_boot_tokens(None)
    ke.install(None)
    monkeypatch.delenv("FLLIPER_FORMHP_HANDBACK_OWED_LEDGER", raising=False)
    monkeypatch.setattr(ke, "room_hold_s", lambda: 0.0)  # a give-back without a hand-back open (the repay) is not held
    yield
    ke.set_boot_tokens(None)
    ke.install(None)


def _lent_world():
    w = KV._card_world()
    w.ex.set_transient(600)  # the chunk room lends 3 rows per layer: the 3 coldest host experts 1, 3, 5 go to the CPU tier
    assert w.ex.k == 3
    for l in range(w.L):
        assert w.ex.lent[l] == {1: 4, 3: 6, 5: 8}
    return w


def _owed_close(w, rest=200):
    """The boot's owed close: the give-back pays all but ``rest`` (the card cannot pay it yet), the paid rows' victims come back."""
    w.ex.handback_start("prefill-done")
    w.ex.handback_mark_end()
    w.ex.set_transient(rest)
    w.ex.room_owed = True
    w.ex._want_fill = False
    hb = w.ex.handback_check()
    assert hb is not None and hb["owed_mib"] > 0.0, hb
    return hb


def _host_set(w, l):
    return sorted(np.nonzero(w.live.tier_of[l].numpy() == H)[0].tolist())


def _n_ledger(w):
    return sum(len(d) for d in (w.ex.lent or {}).values())


def test_owed_close_keeps_the_unpaid_rests_victims_and_the_repay_restores_them(caplog):
    w = _lent_world()
    hb = _owed_close(w)
    assert hb["lent_rows"] == 6 and hb["lent_back"] == 4 and hb["owed_rows"] == 2
    for l in range(w.L):
        assert w.ex.lent[l] == {1: 4}                  # (1) only the victim still on its CPU row (5 and 3 came back, hottest first)
    assert w.ex._owed_tail is not None and w.ex._owed_tail["rows"] == 2
    with caplog.at_level(logging.INFO, logger=ke.logger.name):
        w.ex.set_transient(0)                          # (2) the repay, no hand-back open
        tail = w.ex.owed_tail_check()
    for l in range(w.L):
        assert _host_set(w, l) == [0, 1, 2, 3, 4, 5]   # the victim, not the prefill-hot CPU expert 10
    KV._host_bytes_match(w)
    assert tail and tail["rows"] == 2 and tail["lent_back"] == 2 and tail["back_frac"] == pytest.approx(1.0) and tail["return_ms"] >= 0.0
    assert w.ex._owed_tail is None and _n_ledger(w) == 0
    line = [r.getMessage() for r in caplog.records if "OWED-TAIL" in r.getMessage()]
    assert line and "rows=2 lent_back=2 back_frac=1.00" in line[-1] and "why=every kept row back" in line[-1]


def test_elsewhere_placed_entries_are_pruned_at_the_owed_close():
    w = _lent_world()
    for l in range(w.L):                               # the cascade placed victim 1 on a 3080 meanwhile
        w.mirror.tier_of[l][1] = KV.P1
        w.mirror.cpu_row[l][1] = -1
    hb = _owed_close(w)
    assert hb["owed_rows"] == 0 and hb["lent_back"] == 4 and _n_ledger(w) == 0 and w.ex._owed_tail is None


def test_a_new_lend_before_the_repay_counts_the_kept_victims_once():
    w = _lent_world()
    _owed_close(w)
    assert _n_ledger(w) == 2
    w.ex.set_transient(600)                            # (3) the next long prompt lends again: 2 more rows per layer
    assert w.ex._owed_tail is None and w.ex.last_owed_tail["why"] == "superseded by a new chunk-room lend"
    assert w.ex.last_owed_tail["lent_back"] == 0
    for l in range(w.L):
        assert sorted(w.ex.lent[l]) == [1, 3, 5]       # the kept victim + the new ones, one entry each
    w.ex.handback_start("prefill-done")
    w.ex.handback_mark_end()
    assert w.ex._handback["lent_rows"] == 6            # counted once
    w.ex.set_transient(0)
    hb = w.ex.handback_check()
    assert hb and hb["lent_rows"] == 6 and hb["lent_back"] == 6 and hb["back_frac"] == pytest.approx(1.0)
    for l in range(w.L):
        assert _host_set(w, l) == [0, 1, 2, 3, 4, 5]
    assert _n_ledger(w) == 0


def test_the_ledger_stays_bounded_and_a_displaced_rest_is_cleared():
    w = _lent_world()
    for _ in range(3):                                 # (4) repeated owed cycles
        _owed_close(w)
        assert _n_ledger(w) <= w.L * 3
        w.ex.set_transient(600)
        assert _n_ledger(w) <= w.L * 3
    _owed_close(w)
    kept = _n_ledger(w)
    assert 0 < kept <= w.L * 3
    w.ex.tokens = 2000                                 # the KV stage took the rows the rest would come back into
    w.ex._k_cache.clear()
    w.ex.set_transient(0)
    tail = w.ex.owed_tail_check()
    assert tail and tail["still_lent"] > 0 and tail["why"] == "rest repaid, fill done"
    assert _n_ledger(w) == 0 and w.ex._owed_tail is None


def test_switch_off_clears_the_ledger_as_before(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_OWED_LEDGER", "0")
    w = _lent_world()
    hb = _owed_close(w)
    assert hb["owed_rows"] == 0 and w.ex.lent == {} and w.ex._owed_tail is None
