# SPDX-License-Identifier: Apache-2.0
"""formhp-gate-fillwait-1111 (standing):
NO price rule releases the decode before the returned room is fully expert places again. C1 removes the price release for EVERY stage
(map-up / fill-start included, not only fill-copy / fill-land); the gate waits until back, and only the named breaks release (timeout, peer-ack,
room-held, fill-held, no-progress). gate_price stays as the instrument / GATE line. CPU only.

Pinned: with a price that RELEASES at every stage, the gate still waits until every victim is back (gate_released False, gate_why back/closed).
With the merge onto the B2 form (ee18fd252c / 24b1f69244: no price release at all) the helper _gate_price_releases was removed; this test
pins that the price is measurement only.
"""

from __future__ import annotations

import importlib.util
import os
import threading
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_gfw_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


NW = _sibling("test_formhp_handback_nowait_1107")
GT, TK, hooks = NW.GT, NW.TK, NW.hooks
_reset = NW._reset          # autouse: the gate / anlauf / handback-side reset
mapthread = NW.mapthread    # the map-up's thread pool


@pytest.fixture(autouse=True)
def _big_brake(monkeypatch):
    # the wait-until-back must not be cut by the emergency brake (the env registry caches the value, so patch the reader)
    monkeypatch.setattr(ke, "handback_gate_ms", lambda: 30000.0)


def _release_price(monkeypatch):
    """A price that RELEASES at every stage (a dear rest) -- C1 must ignore it and wait until back."""
    def price(self, hb, stage, **kw):
        return {"verdict": "release", "why": "test: dear rest", "stage": stage, "rem_ms": 9999.0, "thr_ms": 1.0,
                "e_ms": 1.0, "w_ms": 40.0, "h": 1, "text": "test price"}
    monkeypatch.setattr(ke.HostKvElastic, "gate_price", price)


def _run_gate(w, s):
    out = {}
    th = threading.Thread(target=lambda: out.setdefault("did", hooks.handback_gate(s, TK._batch("DECODE"))))
    th.start()
    return th, out


def test_c1_no_price_release_at_any_stage_waits_until_back(mapthread, monkeypatch):
    _release_price(monkeypatch)
    w = GT._lent_world()
    gate, inside = TK._gated(w, 2)                 # the fill thread blocks inside its 2nd conversion
    s = GT._sched()
    GT._open_handback(w)
    th, out = _run_gate(w, s)
    assert inside.wait(10.0)                       # the copies are running (the gate did not release at map-up)
    time.sleep(0.15)
    assert th.is_alive() and "did" not in out, "C1: no price releases the decode; the gate waits until back"
    gate.set()
    th.join(10.0)
    assert not th.is_alive()
    hb = w.ex.last_handback
    assert hb["gate_why"] in ("closed", "back") and not hb["gate_released"], hb["gate_why"]
    assert hb["lent_back"] == hb["lent_rows"] == 6
