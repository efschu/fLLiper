# SPDX-License-Identifier: Apache-2.0
"""formhp-fewirkung-1108b (8) pf2b-owners-price: the Episodesummen-Zeile of the silent Default-AN feature.

The price model and its contract tests stay in test_formhp_pf2b_1107.py. Pinned here (CPU only): the effect feed, always through
the real entries (review B-T) -- the FORMHP-PFGAP pass (``formhp_pfgap.emit``) and a priced episode (``note_price``) -- and the
real FEATURE-EFFECT close (collectors inline, no side thread in tests); no test calls the collector by hand.

  * a boot without long-rest episodes closes the Episodesummen-Zeile ONCE (boot marker, review B-2) with a FINDING label
    (review B-1): ``idle`` for the window (review B-3), ``inactive`` with the owners switch when it is off (read at the arm);
  * with episodes the existing graded rule holds and the line carries the episode sums per class (episodes=N + per-class n=);
  * the arm happens on the FIRST PFGAP extend pass only: later passes do not call into the instrument, and with
    ``FLLIPER_FORMHP_PF2B_EFFECT=0`` the decision is made once, no later env read (review B-5);
  * the Schalter FLLIPER_FORMHP_PF2B_EFFECT=0 registers nothing (explicit, named silence); default stays AN.
"""
from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import feature_effect as fe
from flliper.srt import formhp_pf2b_effect as fx
from flliper.srt import formhp_pfgap as G
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.delenv(fx.ENV, raising=False)
    monkeypatch.delenv(fx.OWNERS_ENV, raising=False)
    monkeypatch.delenv("FLLIPER_FEATURE_EFFECT", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PFGAP", raising=False)
    fe.reset_for_tests()
    fx.reset_for_tests()
    G._P["pf2b_armed"] = False           # a fresh process: the first PFGAP pass has not run
    yield
    fe.reset_for_tests()
    fx.reset_for_tests()
    G._P["pf2b_armed"] = False


_CLOSE_N = [0]


def _close() -> str:
    """One due FEATURE-EFFECT close through ``fe.tick`` (its collectors run inline); returns this feature's line(s)."""
    _CLOSE_N[0] += 1
    fe.tick()
    out = fe.tick(now=fe._clock() + 10000.0 * _CLOSE_N[0])
    return "\n".join(ln for ln in out if "name=pf2b-owners-price" in ln)


def _pass():
    """One FORMHP-PFGAP extend pass through its real writer."""
    G.begin()
    fm = types.SimpleNamespace(is_extend=lambda: True)
    batch = types.SimpleNamespace(forward_mode=fm, reqs=[], extend_num_tokens=4096)
    return G.emit(types.SimpleNamespace(chunked_req=None), batch, 12.0)


# -------------------------------------------------------------------------------------------- the line of the priced window
def test_first_pfgap_pass_arms_and_zero_episodes_close_one_idle_line():
    """Mb3 analogue: the pfgap pass is the arm point -- without its ``_pf2b._arm()`` (deleted or commented out) no line (red)."""
    assert _pass() is not None
    line = _close()
    assert "FEATURE-EFFECT name=pf2b-owners-price" in line, line
    assert "episodes=0" in line and "verdict=idle" in line and "in_this_window" in line
    assert "NO_EFFECT" not in line and "in_this_boot" not in line          # B-1 / B-3
    _pass()
    assert _close() == ""                                                   # B-2: once per boot, not every window


def test_only_the_first_pfgap_pass_calls_into_the_instrument(monkeypatch):
    calls = []
    monkeypatch.setattr(fx, "_arm", lambda: calls.append(1))
    for _ in range(5):
        _pass()
    assert calls == [1]


def test_effect_switch_off_decides_once_and_reads_no_env_later(monkeypatch):
    monkeypatch.setenv(fx.ENV, "0")
    _pass()
    assert fx.NAME not in fe._FEATURES                                      # named silence: no record, no collector
    reads = []
    monkeypatch.setattr(fx, "enabled", lambda: reads.append(1) or False)
    for _ in range(5):
        _pass()
        fx._arm()
    assert reads == []                                                      # B-5: no env read per pass after the decision
    assert _close() == ""
    monkeypatch.undo()
    fx.reset_for_tests()                                                    # a fresh process with the default (AN)
    G._P["pf2b_armed"] = False
    _pass()
    assert "FEATURE-EFFECT name=pf2b-owners-price" in _close()


def test_priced_episodes_grade_against_the_soll_with_sums():
    fx.note_price(16384, 10000.0, 9000.0)
    fx.note_price(6000, 6000.0, 5000.0)
    line = _close()
    assert "FEATURE-EFFECT name=pf2b-owners-price" in line
    assert "episodes=2" in line and "12k+[n=1 priced_tok_s_p50=10000 soll=9000]" in line \
        and "4k-8k[n=1 priced_tok_s_p50=6000 soll=5000]" in line
    assert "verdict=OK" in line


def test_a_below_soll_class_still_harms():
    fx.note_price(16384, 7000.0, 9000.0)
    fx.note_price(16384, 7100.0, 9000.0)
    fx.note_price(16384, 7200.0, 9000.0)
    line = _close()
    assert "verdict=HARM" in line and "12k+" in line and "episodes=3" in line


def test_owners_switch_off_reads_inactive_with_the_switch(monkeypatch):
    monkeypatch.setenv(fx.OWNERS_ENV, "0")
    _pass()
    line = _close()
    assert "verdict=inactive" in line and "FLLIPER_FORMHP_PF2B_OWNERS_PRICE=0" in line


def test_env_layer_defaults_on():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_PF2B_OWNERS_PRICE.get() is True and envs.FLLIPER_FORMHP_PF2B_EFFECT.get() is True  # Vorgabe AN
