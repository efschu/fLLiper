# SPDX-License-Identifier: Apache-2.0
"""formhp-7xb5-1109 (V69): a return's finished map-up is committed at the first safe point, NOT held for the pipelined fill's copies.

7xb5 live (b3f5678528): 954 return episodes, 628 with a refusal, delay refusal -> map-up commit p50 4 s / p90 18 s / max 61 s. By the first refusal's class the biggest is
``mapup-busy`` (247 episodes, 1785 s): the next room ask finds the PREVIOUS return's map-up still uncommitted, because the one-pause form (formhp-onepause-1107) held its commit until the
fill's copies (6-12 GB of experts: seconds) had ended. Rule (Planer): return map-ups have priority, no waiting for the copy end beyond a round. ``FLLIPER_FORMHP_MAPUP_COMMIT_PRIORITY``
(default on; 0 = the one-pause form, pinned in test_formhp_onepause_1107.py).
Pinned on the scaffold of the one-pause tests (real world, real map thread): map-up done + copy running -> ready NOW, the pause is asked at "map-up done", one serve commits the map-up
while the copies still run (rows_on / ``k`` moved), the land follows at the copy end as its own step and closes the record. MUTANT: the one-pause form (switch 0) leaves the commit waiting.
CPU only. One file, plain pytest, never -n.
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
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_mp_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


OP = _sibling("test_formhp_onepause_1107")


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    ke.set_boot_tokens(None)
    ke.install(None)
    for k in ("FLLIPER_FORMHP_HANDBACK_GATE", "FLLIPER_FORMHP_HANDBACK_GATE_MS", "FLLIPER_FORMHP_HANDBACK_EAGER", "FLLIPER_FORMHP_HANDBACK_PIPE", "FLLIPER_FORMHP_MAPUP_COMMIT_PRIORITY"):
        monkeypatch.delenv(k, raising=False)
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


def test_the_finished_map_up_is_ready_while_the_copies_still_run_and_one_serve_commits_it(mapthread):
    w, gate, s = OP._released_return()
    job = w.ex._fill_job
    assert job is not None and job.get("pipe") is not None and not w.ex._copy_done(job), "precondition: pipelined, the copy running, the map-up done and uncommitted"
    assert w.ex._mapup_commit_ready(w.ex._mapup) is True and w.ex.safe_point_ready() is True
    k0 = w.ex.k
    did = None
    t_end = time.monotonic() + 10.0
    while time.monotonic() < t_end:
        did = w.ex.handback_serve()
        if did is not None:
            break
        time.sleep(0.005)
    assert did is not None and "map-up" in did, did
    assert w.ex._mapup is None and w.ex.k > k0, "the map-up committed (rows_on / k moved) while the copies still run"
    assert not w.ex._copy_done(job)
    gate.set()                                                   # the copies end: the land is its own step
    assert job["copied"].wait(10.0)
    t_end = time.monotonic() + 10.0
    while time.monotonic() < t_end and w.ex._handback is not None:
        w.ex.handback_serve()
        time.sleep(0.005)
    assert w.ex._handback is None and w.ex.last_handback["lent_back"] == w.ex.last_handback["lent_rows"], "the land followed and closed the record"


def test_the_pause_is_asked_at_map_up_done_not_only_at_the_copy_end(mapthread):
    w, gate, s = OP._released_return()
    w.ex._sp_wanted = None
    w.ex.request_safe_point("map-up done")
    assert w.ex._sp_wanted == "map-up done" and w.ex.sp_flag_valid() is True
    gate.set()


def test_mutant_the_one_pause_form_leaves_the_commit_waiting(mapthread, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_MAPUP_COMMIT_PRIORITY", "0")
    w, gate, s = OP._released_return()
    assert not w.ex._copy_done(w.ex._fill_job)
    assert w.ex._mapup_commit_ready(w.ex._mapup) is False and w.ex.safe_point_ready() is False
    assert w.ex.handback_serve() is None and w.ex._mapup is not None, "the old form: nothing committed until the copy end"
    gate.set()
    with pytest.raises(AssertionError):
        assert w.ex._mapup_commit_ready(w.ex._mapup) is True, "the real rule: ready as soon as the map-up is done"
