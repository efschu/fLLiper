# SPDX-License-Identifier: Apache-2.0
"""formhp-onepause-1107 (TEMPORARY, seat R's S-E3 step 4 deletes the unmap-model return it belongs to; CPU only, plain pytest, never -n): FEWER pauses per
hand-back (realistic 2-3 instead of 3-4: the side/room step is its own pause when its result is late; the commit and the land share one).

Base 230v7h (ee6724ad8): pauses at the round border 173 -> 611 ms/min (swap commits + the hand-back-nowait serves), RUNCAD card loss 156 -> 912 ms/min,
back-pressure 162 -> 372 ms/min. In the pipelined return the map-up usually finishes BEFORE the copies: its commit was served in one pause and the land in
the next (plus the side/room step). ``safe_point_ready`` / ``handback_serve`` now treat the map-up commit as ready only when the copies are done too (their
own end asks the pause), so ONE pause commits and lands.

Pinned:
  (a) pipelined return, map-up done, copy still running: not ready, a serve commits nothing; the copy end makes it ready; ONE serve commits + lands and closes
      the record (safe_point_served counts 1);
  (b) not pipelined (the commit starts the fill): the commit stays its own step;
  (c) a failed copy job releases the commit (no deadlock);
  (d) the mutant "commit as soon as the map-up is done" is red (a);
  (e) the instrument: serve_pauses / serve_pause_ms_sum / serve_pause_ms on FEATURE-EFFECT handback-return; pauses / empty_pauses counted by note_pause (every pause, the
      empty ones apart); serve_pause_ms is Python time only (acceptance: the RUNCAD pause line).
"""
from __future__ import annotations

import concurrent.futures
import importlib.util
import os
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_handback_side as HB  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_op_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GT = _sibling("test_formhp_handback_gate_1107")   # _lent_world, _open_handback, _sched
TK = GT.TK                                        # _gated, _batch


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    ke.set_boot_tokens(None)
    ke.install(None)
    for k in ("FLLIPER_FORMHP_HANDBACK_GATE", "FLLIPER_FORMHP_HANDBACK_GATE_MS", "FLLIPER_FORMHP_HANDBACK_EAGER", "FLLIPER_FORMHP_HANDBACK_PIPE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_MAPUP_COMMIT_PRIORITY", "0")   # formhp-7xb5-1109: this file pins the ONE-PAUSE form (commit waits for the copy end); the priority form is test_formhp_mapup_priority_1109.py
    ke._WAIT_MAPUP_SAID.clear()
    ke.gate_price_reset()
    HB.reset_for_tests()
    yield
    HB.reset_for_tests()
    ke.set_boot_tokens(None)
    ke.install(None)


@pytest.fixture
def mapthread(monkeypatch):
    ex = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="pdflip-lend-map")
    monkeypatch.setattr(ke, "_mapup_executor", lambda: ex)
    yield ex
    ex.shutdown(wait=True)


def _released_return(monkeypatch=None):
    """A return mid-flight: the fill thread hangs in its 2nd conversion (copy running), the map-up future is done but NOT committed yet --
    the state a round-boundary pause serves. formhp-verein-1111 B2: the gate itself now waits through the whole return, so this file drives
    the SERVE path directly on the mid-flight state (which is what it pins); no gate call is needed to build it."""
    w = GT._lent_world()
    gate, inside = TK._gated(w, 2)
    s = GT._sched()
    GT._open_handback(w)
    assert inside.wait(10.0)                                     # the copies are running
    fut = w.ex._mapup["fut"] if w.ex.__dict__.get("_mapup") else None
    assert fut is not None, "precondition: the pipelined return runs its map-up beside the copies"
    concurrent.futures.wait([fut], timeout=10.0)
    assert w.ex._mapup is not None, "precondition: the map-up is not committed yet"
    return w, gate, s


def test_a_the_map_up_commit_waits_for_the_copy_end_and_one_pause_commits_and_lands(mapthread):
    w, gate, s = _released_return()
    job = w.ex._fill_job
    assert job is not None and job.get("pipe") is not None, "precondition: the pipelined form"
    served0 = w.ex.counters.get("safe_point_served", 0)
    assert w.ex.safe_point_ready() is False                      # map-up done, copy running: NOT a pause
    assert w.ex.handback_serve() is None and w.ex._mapup is not None
    gate.set()                                                   # the copy ends -> its event asks the pause
    assert job["copied"].wait(10.0)
    assert w.ex._sp_wanted == "fill copied" and w.ex.safe_point_ready() is True
    deadline = time.monotonic() + 10.0
    did = None
    while time.monotonic() < deadline:
        did = w.ex.handback_serve()
        if did is not None:
            break
        time.sleep(0.005)
    assert did is not None and "map-up" in did, did                     # the commit (it lands the finished fill in the same call: mapup_finish -> fill_free) in ONE pause
    assert w.ex._handback is None and w.ex.last_handback["lent_back"] == w.ex.last_handback["lent_rows"] == 6
    assert w.ex.counters.get("safe_point_served", 0) - served0 == 1, "exactly one pause served the whole return"


def test_b_not_pipelined_the_commit_is_its_own_step(mapthread, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_PIPE", "0")
    w = GT._lent_world()
    s = GT._sched()
    GT._open_handback(w)
    fut = w.ex._mapup["fut"] if w.ex.__dict__.get("_mapup") else None
    assert fut is not None
    concurrent.futures.wait([fut], timeout=10.0)
    job = getattr(w.ex, "_fill_job", None)
    assert job is None or job.get("pipe") is None
    assert w.ex._mapup_commit_ready(w.ex._mapup) is True and w.ex.safe_point_ready() is True


def test_c_a_failed_copy_job_releases_the_commit(mapthread):
    w, gate, s = _released_return()
    job = w.ex._fill_job
    assert w.ex._mapup_commit_ready(w.ex._mapup) is False
    job["error"] = RuntimeError("copy failed")                   # the job failed: no copy end will ever come
    assert w.ex._mapup_commit_ready(w.ex._mapup) is True
    gate.set()


def test_d_mutant_commit_as_soon_as_the_map_up_is_done_turns_a_red(mapthread, monkeypatch):
    monkeypatch.setattr(ke.HostKvElastic, "_mapup_commit_ready", lambda self, m: m is not None and m["fut"].done())
    w, gate, s = _released_return()
    served0 = w.ex.counters.get("safe_point_served", 0)
    assert w.ex.safe_point_ready() is True, "the mutant is ready early: this is what test (a) asserts against"
    did1 = w.ex.handback_serve()                                 # pause 1: the commit alone (the copy still runs)
    assert did1 is not None and "map-up" in did1 and w.ex._handback is not None
    gate.set()
    assert w.ex._fill_job["copied"].wait(60.0)
    deadline = time.monotonic() + 10.0
    while w.ex._handback is not None and time.monotonic() < deadline:
        w.ex.handback_serve()
        time.sleep(0.005)
    assert w.ex.counters.get("safe_point_served", 0) - served0 >= 2, "the mutant needs TWO pauses (commit, then land): test (a) pins exactly one"


def test_f_every_pause_is_counted_the_empty_ones_apart(monkeypatch):
    from flliper.srt import feature_effect as fe
    from flliper.srt.speculative import formhp_round_run_sched as RS

    seen = []
    monkeypatch.setattr(fe, "count", lambda name, key, n=1.0: seen.append(key))
    monkeypatch.setattr(fe, "observe", lambda *a, **k: None)
    monkeypatch.setattr(fe, "register", lambda *a, **k: None)
    ke.note_pause(False)
    ke.note_pause(True)
    assert seen.count("pauses") == 2 and seen.count("empty_pauses") == 1
    src = Path(RS.__file__).read_text()
    assert "_KE.note_pause(not did)" in src          # the one place that already sees every pause (_HB_SERVED["pauses"])


def test_e_the_serve_is_counted_on_the_feature_effect(mapthread, monkeypatch):
    from flliper.srt import feature_effect as fe

    seen = []
    monkeypatch.setattr(fe, "count", lambda name, key, n=1.0: seen.append(("c", key, n)))
    monkeypatch.setattr(fe, "observe", lambda name, value, key="metric": seen.append(("o", key, value)))
    monkeypatch.setattr(fe, "register", lambda *a, **k: None)
    w, gate, s = _released_return()
    gate.set()
    assert w.ex._fill_job["copied"].wait(10.0)
    deadline = time.monotonic() + 10.0
    while w.ex._handback is not None and time.monotonic() < deadline:
        w.ex.handback_serve()
        time.sleep(0.005)
    keys = [k for _t, k, _v in seen]
    assert "serve_pauses" in keys and "serve_pause_ms_sum" in keys and "serve_pause_ms" in keys
