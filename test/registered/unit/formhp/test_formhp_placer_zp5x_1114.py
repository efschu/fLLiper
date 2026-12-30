# SPDX-License-Identifier: Apache-2.0
"""formhp-placer-1113 ZP5B5x (decision 14.11., boot bc02f4fa33_1113_213437, 1238 FORMHP-PLATZ lines): (1) a V100 has P (the Hauptverteiler's reading of that card, not ``?``) -- the host's NVML does
not see it; unreadable stays ``?`` and is named; (2) the placer plans in the DECODE only: while a prefill chain is open no job is handed over and no line is written (the pending events wait for the first decode
boundary), counted ``skipped_prefill``. CPU doubles only."""
from __future__ import annotations

import inspect
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt.layers.moe import formhp_placer as PL  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PLACER", raising=False)
    PL.reset_for_tests()
    yield
    PL.reset_for_tests()


def _vh(monkeypatch, v100=(3,), cap=None, floor=400.0):
    from flliper.srt import formhp_peer_vram as PV
    from flliper.srt import formhp_vram_haus as VH

    monkeypatch.setattr(PV, "nvml_free_mib", lambda card: None)                               # the host's NVML does not see the V100
    acct = types.SimpleNamespace(snapshot=types.SimpleNamespace(hard_floor_mib=floor))
    monkeypatch.setattr(VH, "_CARDS", {3: acct})
    monkeypatch.setattr(VH, "_V100", {c: {} for c in v100})
    monkeypatch.setattr(VH.BOSS, "live_cap_mib", lambda card=0: cap)
    return VH


def test_a_v100_has_p_from_the_hauptverteiler_and_an_unreadable_one_stays_named(monkeypatch):
    _vh(monkeypatch, cap=5022.0)
    p, why = PL._p_peer(3)
    assert p == 5022.0 and "v100-frei-boden" in why                                           # it was ``3:p2[P=? ...]`` on every line
    _vh(monkeypatch, cap=None)
    p, why = PL._p_peer(3)
    assert p is None and "v100-nicht-lesbar" in why                                           # unreadable: ``?``, named -- never a mirror, never 0


def test_a_3080_keeps_its_nvml_reading(monkeypatch):
    from flliper.srt import formhp_peer_vram as PV

    VH = _vh(monkeypatch, v100=(3,), cap=1.0)
    monkeypatch.setattr(PV, "nvml_free_mib", lambda card: 900.0)
    monkeypatch.setattr(VH, "_CARDS", {1: types.SimpleNamespace(snapshot=types.SimpleNamespace(hard_floor_mib=400.0))})
    p, why = PL._p_peer(1)
    assert p == 500.0 and why.startswith("c1:nvml_frei-boden(400)")


class _Driver:
    device = None


def test_no_job_and_no_line_while_a_prefill_chain_is_open_and_the_events_wait(monkeypatch):
    monkeypatch.setattr(PL, "_prefill_open", lambda: True)
    pl = PL.PLACER
    pl.sync = True
    called = []
    monkeypatch.setattr(pl, "_job", lambda *a, **k: called.append(a))
    pl.pending = {"commit": 1}
    assert pl.step(_Driver()) is False
    assert not called and pl.counters["skipped_prefill"] >= 1 and pl.pending                  # nothing handed over, the events stay
    monkeypatch.setattr(PL, "_prefill_open", lambda: False)                                   # the first decode boundary
    assert pl.step(_Driver()) is True and called                                              # now the job runs


def test_source_pins():
    src = inspect.getsource(PL)
    assert "def _prefill_open() -> bool:" in src and "skipped_prefill" in src and "prefill_skipped=" in src
    assert 'cap = VH.BOSS.live_cap_mib(int(card))' in src
