# SPDX-License-Identifier: Apache-2.0
"""formhp-fewirkung-1108b (7) pf-peer-early: the Wirkungszeile of the silent Default-AN feature.

The feature itself (§90: the peer stages its cold share from the host's owners stamp) and its behavior tests
(test_formhp_peer_early_1106.py) are untouched. Pinned here (CPU only, fake clock, never -n), always through the real entries
(review B-T: ``EarlyStager`` init, ``formhp_zc.attach_peer_zc``, ``from_env``) and the real FEATURE-EFFECT close (collectors
inline); no test calls the collector by hand:

  * the counters grow with every intervention (windows / staged / taken / stale / timeout / backoff) and the closing window's
    FEATURE-EFFECT line carries those numbers next to the graded lead_ms rule; each window books only its NEW deltas;
  * a rank without staging closes ONE line per boot (review B-2) with a FINDING label (review B-1): ``inactive`` only for a
    boot fact PEEREARLY really hangs on -- no shared board (fed by the ZC seat setup) or the knob off -- ``idle`` for the
    window otherwise, the stager's backoff named (review B-3);
  * the ZC seat's own switches never become the reason (review B-4): they go to ``zc_seat=`` only;
  * Schalter 0 behaves like before: enabled() False, from_env None, the old order; defaults stay AN.
"""
from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest

from flliper.srt import feature_effect as fe
from flliper.srt import formhp_peer_early as PE
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

L, R = 6, 8


class Share:
    def __init__(self):
        self.L = L
        self.active = True
        self.owners = np.zeros((L, R + 1), dtype=np.int64)

    def header_mismatch(self):
        return ""

    def stamp(self, layer, seq, rows_by_card):
        self.owners[layer, 1:] = -1
        for c, rows in rows_by_card.items():
            for r in rows:
                self.owners[layer, 1 + r] = c
        self.owners[layer, 0] = seq + 1


class Cold:
    def __init__(self, card=1):
        self.share = Share()
        self.card = card
        self.cuda = True
        self.stager = None
        self.ring_max = 4
        self._next = None
        self.log = []

    def stage_copy(self, layer, rows):
        self.log.append(("copy", layer, tuple(rows)))
        return ("cuda", layer, tuple(rows))


class Clk:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += 0.001

    def adv_ms(self, ms):
        self.t += ms / 1000.0


def _st(clk=None):
    clk = clk or Clk()
    st = PE.EarlyStager(rank=1, card=1, budget_s=0.05, clock=clk, sleep=clk.sleep, emit=lambda m: None,
                        log_every_s=1e9, fe_on=True)
    st.clk = clk
    return st


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PEER_EARLY", raising=False)
    monkeypatch.delenv("FLLIPER_FEATURE_EFFECT", raising=False)
    fe.reset_for_tests()
    PE.reset_for_tests()
    yield
    fe.reset_for_tests()
    PE.reset_for_tests()


_CLOSE_N = [0]


def _close() -> str:
    """One due FEATURE-EFFECT close through ``fe.tick`` (its collectors run inline); returns this feature's line(s)."""
    _CLOSE_N[0] += 1
    fe.tick()
    out = fe.tick(now=fe._clock() + 10000.0 * _CLOSE_N[0])
    return "\n".join(ln for ln in out if "name=pf-peer-early" in ln)


# -------------------------------------------------------------------------------------------- the counters of the interventions
def test_counters_grow_with_every_stage_and_the_line_carries_them():
    """Mb5 analogue: the stager's init arms the collector -- without it the counts never reach a line (red)."""
    c = Cold()
    c.share.stamp(2, 100, {1: [3, 5]})
    st = _st()
    assert st.prestage(c, 2, 100, L, 7) == "staged"
    st.note_request()                          # request lands 3 ms after the copy was issued
    st.clk.adv_ms(0.0)
    st.take(2, 100, [3, 5])
    line = _close()
    assert "FEATURE-EFFECT name=pf-peer-early" in line, line
    assert "windows=1 staged=1 taken=1 stale=0 timeout=0 backoff=0" in line


def test_lead_above_the_soll_grades_ok():
    c = Cold()
    c.share.stamp(2, 100, {1: [3]})
    st = _st()
    st.prestage(c, 2, 100, L, 1)
    st.clk.adv_ms(3.0)                         # lead 3 ms >= target 2.5 ms
    st.note_request()
    line = _close()
    assert "verdict=OK" in line and "windows=1 staged=1 taken=0 stale=0 timeout=0 backoff=0" in line


def test_second_window_books_only_the_new_delta():
    c = Cold()
    c.share.stamp(2, 100, {1: [3]})
    st = _st()
    st.prestage(c, 2, 100, L, 1)
    assert "windows=1 staged=1 taken=0 stale=0 timeout=0 backoff=0" in _close()
    st.prestage(c, 2, 100, L, 2)               # next round, fresh stamp
    assert "windows=1 staged=1 taken=0 stale=0 timeout=0 backoff=0" in _close()


# -------------------------------------------------------------------------------------------- the reasons, through the ZC seat setup
class _Exchange:
    rank = 1
    geometry = types.SimpleNamespace(seat_of=lambda r: 1, hidden_size=8, top_k=2, max_decode_rows=4)


def _attach(monkeypatch, share):
    from flliper.srt.layers.moe import formhp_zc as Z

    monkeypatch.setattr(Z, "_SHARE", share)
    monkeypatch.setattr(Z, "zc_wfmt", lambda: 0)
    return Z.attach_peer_zc(types.SimpleNamespace(exchange=_Exchange()), device="cpu")


def test_no_shared_board_from_the_zc_seat_setup_reads_inactive(monkeypatch):
    """Mb2 analogue: ``attach_peer_zc`` without a shared board feeds the reason -- without the feed no line (red)."""
    monkeypatch.delenv("FLLIPER_FORMHP_ZC", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_ZC_PEERS", raising=False)
    assert _attach(monkeypatch, None) is None
    line = _close()
    assert "FEATURE-EFFECT name=pf-peer-early" in line, line
    assert "verdict=inactive" in line and "why=inactive:_no_shared_board" in line and "zc_seat=off:no_shared_board" in line
    assert "NO_EFFECT" not in line
    assert _close() == ""                      # B-2: once per boot


def test_zc_switch_off_with_an_open_board_is_not_the_reason(monkeypatch):
    """B-4: the ZC peer seat off by its own switch leaves the cold share (PEEREARLY's condition) open -- the line reads idle
    with the seat state as an extra field, never inactive:zc_peers_switch_0."""
    monkeypatch.setenv("FLLIPER_FORMHP_ZC_PEERS", "0")
    assert _attach(monkeypatch, object()) is None
    line = _close()
    assert "verdict=idle" in line and "zc_seat=off:zc_peers_switch_0" in line, line
    assert "inactive" not in line


def test_zc_switch_off_without_a_board_names_the_board(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ZC_PEERS", "0")
    assert _attach(monkeypatch, None) is None
    line = _close()
    assert "why=inactive:_no_shared_board" in line and "zc_seat=off:zc_peers_switch_0" in line


def test_armed_stager_empty_window_reads_idle_for_the_window():
    _st()
    line = _close()
    assert "verdict=idle" in line and "in_this_window" in line, line
    assert "in_this_profile" not in line and "NO_EFFECT" not in line


def test_backoff_window_is_named():
    c = Cold()
    st = _st()
    st._off_until = 10                         # the stager backs off after a timeout (a real state, not "inactive")
    assert st.prestage(c, 2, 100, L, 1) == "backoff"
    line = _close()
    assert "verdict=idle" in line and "backed_off_1_time" in line and "backoff=1" in line, line


def test_switch_off_behaves_like_before_and_names_the_knob(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_EARLY", "0")
    assert PE.enabled() is False               # the old order: stage at the request, byte for byte as before
    assert PE.from_env(rank=1, card=1) is None
    line = _close()
    assert "verdict=inactive" in line and "FLLIPER_FORMHP_PEER_EARLY=0" in line
    monkeypatch.delenv("FLLIPER_FORMHP_PEER_EARLY", raising=False)
    assert PE.enabled() is True and PE.from_env(rank=1, card=1) is not None   # Vorgabe AN
