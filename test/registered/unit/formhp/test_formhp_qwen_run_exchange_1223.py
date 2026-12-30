# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223 (q1): a round of the C++ decode RUN is a round of its own for the expert exchange.

nemochonk-1221 (k46e) lets one scan a round run: the tick of a captured Python round defers its scan to ``after_launch`` and a second tick of the SAME
round does not scan again (``_round_scanned``). The mark is taken back by the next REPLAY tick only. Mistral's decode launches every round from Python, so
the next replay tick comes with the next round. Qwen3.8-Flash-Next decodes in the C++ RUN (speculative/formhp_df_run: hundreds of rounds behind ONE
Python round); its rounds tick the cascade through ``tick_run`` (``_run_tick``) and never through a replay tick -- the mark of the Python round in front
of the RUN stood for the whole RUN and the exchange never scanned: no expert moved by heat while the server decoded (the exchange runs at
every round of the running decode).

Pinned: every consumed round of a RUN scans (once), also behind a Python round whose after-launch scan ran; the Python round's own second tick still does
not. MUTANT: the rule before (the mark only a replay tick takes back) -> not one scan in the RUN.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=30, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

import test_formhp_bufswap_after_launch_1220 as AL  # noqa: E402


def _run_round(rig):
    """One consumed round of the C++ RUN: ``CascadeSwapDriver.tick_run`` sets ``_run_tick`` around the boundary's advance."""
    rig.d._run_tick = True
    try:
        rig.boundary()
    finally:
        rig.d._run_tick = False


def _python_round(rig, SC):
    AL._replay_boundary(rig)
    SC.CascadeSwapDriver.after_launch(rig.d)


def test_every_round_of_a_run_scans_behind_a_python_round(monkeypatch):
    BI, rig = AL._rig(monkeypatch)
    BX, SC = BI.BX, BI.SC
    try:
        rig.heat += 1e-6
        _python_round(rig, SC)                                   # the round in front of the RUN: its scan ran after the launch
        assert rig.bx._round_scanned is True
        s0 = BX.STATS["xchg_scans"]
        for n in range(1, 13):
            rig.heat += 1e-6                                     # every round brings lookups
            _run_round(rig)
            assert BX.STATS["xchg_scans"] == s0 + n, f"round {n} of the RUN did not scan"
        rig.finish()
    finally:
        BI.ke.install(None)


def test_the_second_tick_of_a_python_round_still_does_not_scan(monkeypatch):
    BI, rig = AL._rig(monkeypatch)
    BX, SC = BI.BX, BI.SC
    try:
        rig.heat += 1e-6
        _python_round(rig, SC)
        s0 = BX.STATS["xchg_scans"]
        rig.heat += 1e-6
        rig.boundary()                                           # an idle / switched tick inside the same Python round (k46e)
        assert BX.STATS["xchg_scans"] == s0
        rig.finish()
    finally:
        BI.ke.install(None)


def test_an_exchange_moves_during_a_run(monkeypatch):
    """The point of it: hot experts below the 5090 come up while the RUN decodes, not only at its next Python round."""
    BI, rig = AL._rig(monkeypatch)
    BX, SC = BI.BX, BI.SC
    try:
        _python_round(rig, SC)
        rig.heat[:, 7] = 20.0
        rig.heat[:, 8] = 15.0
        g0, f0 = BX.STATS["groups"], rig.flips
        for _ in range(40):
            rig.heat += 1e-6
            _run_round(rig)
        assert BX.STATS["groups"] > g0, "no exchange was launched in 40 rounds of a RUN"
        assert rig.flips > f0, "no exchange was committed in 40 rounds of a RUN"
        assert not rig.violations, rig.violations
        rig.finish()
    finally:
        BI.ke.install(None)


def test_mutant_the_mark_only_a_replay_tick_takes_back(monkeypatch):
    BI, rig = AL._rig(monkeypatch)
    BX, SC = BI.BX, BI.SC

    def before(self):                                            # the rule of k46e, word for word
        if self.__dict__.get("after_launch_on", False) and self.__dict__.get("_round_scanned", False):
            BX.STATS["tick_scans_skipped"] = BX.STATS.get("tick_scans_skipped", 0) + 1
            return False
        return True

    monkeypatch.setattr(BX.BufSwapHost, "_tick_scan_ok", before)
    try:
        rig.heat += 1e-6
        _python_round(rig, SC)
        s0 = BX.STATS["xchg_scans"]
        for _ in range(12):
            rig.heat += 1e-6
            _run_round(rig)
        assert BX.STATS["xchg_scans"] == s0, "the mutant must stand still in the RUN"
        rig.finish()
    finally:
        BI.ke.install(None)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
