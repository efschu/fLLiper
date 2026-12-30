# SPDX-License-Identifier: Apache-2.0
"""formhp-verein-1111 (review on 65b05d399b, pre-existing gap for ALL oom_caught callers): _maybe_rescind gives the caught
OOM step back after the grace ONLY if no further OOM was raised since the catch. A real fatal OOM shortly before the
deadline (self.ooms grew) means the fallback did not save the boot -- the step STAYS.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_formhp_vramledger_1029 import Clock, FakeMem, _booking  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _led():
    clk = Clock()
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=_booking(rem=1408, reserve=0),
                        key="k", boot="b1", mem=FakeMem(), clock=clk)
    return led, clk


def _caught_step(led, clk, ooms_at_catch=0):
    led.ooms = ooms_at_catch
    led._step = {"old": 0, "new": 128, "t": clk(), "caught": True, "rescinded": False, "ooms_at_catch": ooms_at_catch}
    led._rescind_due = clk() + vl.OOM_CAUGHT_GRACE_S


def test_a_caught_step_is_rescinded_when_no_further_oom(monkeypatch):
    led, clk = _led()
    _caught_step(led, clk, ooms_at_catch=0)
    writes = []
    monkeypatch.setattr(vl, "update_card", lambda key, card, fn, path=None: writes.append(1) or fn({}))
    clk.t += vl.OOM_CAUGHT_GRACE_S + 1.0          # the grace elapses
    led._maybe_rescind(clk())
    assert led._step["rescinded"] is True and led._rescind_due is None and writes == [1]


def test_a_further_oom_after_the_catch_keeps_the_step(monkeypatch):
    """The review gap: a real OOM raised after the catch (ooms grew) -> the step is NOT given back, even though the grace
    elapsed before the next background record."""
    led, clk = _led()
    _caught_step(led, clk, ooms_at_catch=0)
    led.ooms = 1                                   # a further (fatal) OOM was raised after the catch
    writes = []
    monkeypatch.setattr(vl, "update_card", lambda key, card, fn, path=None: writes.append(1) or fn({}))
    clk.t += vl.OOM_CAUGHT_GRACE_S + 1.0
    led._maybe_rescind(clk())
    assert led._step["rescinded"] is False         # the step STAYS
    assert led._step["caught"] is False and led._rescind_due is None
    assert writes == []                            # nothing given back


def test_oom_caught_snapshots_the_counter():
    led, clk = _led()
    led.ooms = 3
    led._step = {"old": 0, "new": 128, "t": clk(), "caught": False, "rescinded": False}
    led._rescind_due = None
    led.oom_caught("gemv-race")
    assert led._step["caught"] is True and led._step["ooms_at_catch"] == 3   # snapshot at catch time
    assert led._rescind_due is not None


def test_a_real_oom_inside_the_grace_that_is_caught_again_restarts_the_grace_and_the_step_still_goes_back(monkeypatch):
    """Follow-up (review on 4bd2c9fd0b): ooms 0 at the first catch; inside the grace a second real OOM (ooms 1) is caught by a back-off again. The snapshot is taken at THAT
    catch (ooms_at_catch == 1) and the grace restarts; after it the step is given back (before: 'a further OOM came' -> KEPT, although the boot was saved twice)."""
    led, clk = _led()
    _caught_step(led, clk, ooms_at_catch=0)
    clk.t += vl.OOM_CAUGHT_GRACE_S / 2
    led.ooms = 1
    first_due = led._rescind_due
    led.oom_caught("second-race")
    assert led._step["ooms_at_catch"] == 1 and led._rescind_due > first_due
    writes = []
    monkeypatch.setattr(vl, "update_card", lambda key, card, fn, path=None: writes.append(1) or fn({}))
    clk.t = first_due + 1.0                          # the FIRST grace would be over: not yet
    led._maybe_rescind(clk())
    assert led._step["rescinded"] is False and writes == []
    clk.t = led._rescind_due + 1.0
    led._maybe_rescind(clk())
    assert led._step["rescinded"] is True and writes == [1]


def test_an_uncaught_oom_between_the_catches_keeps_the_step(monkeypatch):
    """Fang1, ungefangen, Fang2 -> Schritt bleibt: catch 1 snapshots ooms (0); ONE OOM then stays UNCAUGHT (ooms 1) and a
    second one (ooms 2) is what this catch handles. Because ooms grew by MORE than one since the snapshot, the catch must
    NOT re-take the snapshot and must NOT restart the grace -- otherwise the later rescind would see ooms == snapshot and
    give the step back, masking the uncaught OOM. The snapshot stays 0, the rescind sees ooms != snapshot and KEEPS the step."""
    led, clk = _led()
    _caught_step(led, clk, ooms_at_catch=0)         # catch 1: snapshot 0, grace armed
    led.ooms = 2                                    # one UNCAUGHT OOM (ooms 1) + the caught second one (ooms 2)
    due_before = led._rescind_due
    out = led.oom_caught("second-race")
    assert led._step["ooms_at_catch"] == 0          # snapshot NOT re-taken (> snapshot + 1)
    assert led._rescind_due == due_before           # grace NOT restarted
    assert out is None or "an uncaught OOM stands between the catches" in out
    monkeypatch.setattr(vl, "update_card", lambda key, card, fn, path=None: pytest.fail("given back"))
    clk.t = led._rescind_due + 1                    # the grace elapses
    led._maybe_rescind(clk())
    assert led._step["rescinded"] is False          # the step is kept
    assert led._step["caught"] is False


def test_an_oom_that_is_not_caught_after_the_second_catch_still_keeps_the_step(monkeypatch):
    led, clk = _led()
    _caught_step(led, clk, ooms_at_catch=0)
    led.ooms = 1
    led.oom_caught("second-race")
    led.ooms = 2                                     # a third OOM, not caught
    monkeypatch.setattr(vl, "update_card", lambda key, card, fn, path=None: pytest.fail("given back"))
    clk.t = led._rescind_due + 1.0
    led._maybe_rescind(clk())
    assert led._step["rescinded"] is False and led._step["caught"] is False
