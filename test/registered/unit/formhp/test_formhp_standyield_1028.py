# SPDX-License-Identifier: Apache-2.0
"""formhp-standyield-1028: the STANDING room's copy-down yields to a lagging swap cascade while a decode runs. CPU only.

bs6 probe windows (formb_ctx_probe 4096/6/150/60, TP0 FORMHP-SWAP job= / FORMHP-KV-AHEAD copy / FORMHP-ROUND):
  formb154 b9ac7eed6 (no standing room): KV-AHEAD copied 34 rows / 89 MiB in 90 s (target_k=266 = none), cascade converged
  (inversions_sig 7, deferred 1, host_cap 96 not saturated) -> cold 79 per round, 36.1 ms;
  formb155 c771eb0a5 (roomstand) .. formb168 57376eae9: the standing target sat at target_k 109-120 beside the decode and
  copied 2300-5555 rows / 6-14.6 GB per 90 s; the cascade stayed saturated (host_cap 384, host<->peer at 64 per job) with
  inversions_sig 1225 (formb156) .. 13763 (formb164) -> cold 106-135 per round, 38.3-41.2 ms.

Pinned (CPU only, one file, plain pytest, never -n):
  * repro: a standing target, a decode running, the cascade behind -> no copy-down starts ("yield"), counted, one line;
  * a converged cascade / no decode (the pause the standing room is for) -> the copy-down starts as before;
  * MUTANT GUARD (danger direction: a pending long prefill's first chunks run narrow again, formb111): a PENDING prefill's
    target is never held back, cascade behind or not;
  * FLLIPER_FORMHP_KV_STANDING_YIELD=0 = the old form; ``ahead_tick`` derives ``decoding`` from the running batch and
    keeps ``ahead_pump``'s call signature (``ex._decoding``; the kvahead / kvdown stubs ``lambda now=None`` stay valid);
  * ``cascade_behind_of``: saturated, or inversions_sig above FLLIPER_FORMHP_KV_STANDING_YIELD_INV (64).
"""

from __future__ import annotations

import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import pytest  # noqa: E402

import test_formhp_kvahead_1027 as KA  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _knobs(monkeypatch):
    ke.set_boot_tokens(None)
    ke.install(None)
    monkeypatch.setattr(ke, "ahead_on", lambda: True)
    monkeypatch.setattr(ke, "ahead_sync_max", lambda: 0)
    monkeypatch.setattr(ke, "ladder_wait_s", lambda: 3.0)
    monkeypatch.setattr(ke, "room_hold_s", lambda: 10.0)
    monkeypatch.delenv("FLLIPER_FORMHP_KV_STANDING_YIELD", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_KV_STANDING_YIELD_INV", raising=False)
    # formhp-standpause-1028 (default on) replaces this form while a request decodes: no standing copy at all, cascade behind
    # or not (formb170: 37.3 GiB beside the decode, bs6 41.0 vs 34.3 ms). These tests pin standyield's own form = pause off;
    # the pause is pinned in test_formhp_standpause_1028.py
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STANDING_PAUSE", "0")
    yield
    ke.set_boot_tokens(None)
    ke.install(None)


def _exe(saturated=False, sig=0):
    return types.SimpleNamespace(saturated=saturated, inversions=(sig * 2, sig))


def _world(behind: bool):
    w = KA._world()
    w.ex.cascade_behind = ke.cascade_behind_of(_exe(saturated=behind, sig=13196 if behind else 7))
    return w


# ------------------------------------------------------------------------------------------------------------------------------
# 1. the repro and its neighbours
# ------------------------------------------------------------------------------------------------------------------------------
def test_repro_formb156_standing_copy_down_beside_a_decode_waits_for_a_lagging_cascade(caplog):
    """RED on the old code: the standing target copies its victims at once beside the decode ("started") while the cascade
    is saturated with 13196 significant inversions (formb167)."""
    w = _world(behind=True)
    ex = w.ex
    ex.ahead_target(3, why="stage 72896 standing room 1823 MiB", standing=True)
    with caplog.at_level(logging.INFO):
        assert ex.ahead_pump(decoding=True) == "yield"
    assert ex._ahead_job is None and ex.counters["standing_yield"] == 1
    assert "FORMHP-KV-AHEAD standing yield n=1" in caplog.text
    w.ex.clock = lambda: 1e9  # the next scan, the cascade caught up: the copies are made in the slack
    ex.cascade_behind = ke.cascade_behind_of(_exe(saturated=False, sig=7))
    assert ex.ahead_pump(decoding=True) == "started"


def test_a_converged_cascade_lets_the_standing_room_copy_beside_the_decode():
    w = _world(behind=False)
    w.ex.ahead_target(3, why="standing room", standing=True)
    assert w.ex.ahead_pump(decoding=True) == "started"


def test_the_pause_copies_the_standing_room_even_with_a_lagging_cascade():
    w = _world(behind=True)
    w.ex.ahead_target(3, why="standing room", standing=True)
    assert w.ex.ahead_pump(decoding=False) == "started"


def test_mutant_guard_a_pending_long_prefill_is_never_held_back():
    """Danger direction: holding a PENDING prefill's copy-down would run its first chunks narrow again (formb111
    'KV-AHEAD: 1176 of 1248 victim(s) have no CPU copy yet'). A pending target is urgent and not standing."""
    w = _world(behind=True)
    w.ex.ahead_target(3, why="room 1823 MiB", urgent=True)
    assert w.ex._ahead["standing"] is False
    assert w.ex.ahead_pump(decoding=True) == "started"
    w2 = _world(behind=True)
    w2.ex.ahead_target(3, why="stage 131072")  # a stage grow's target (not standing): copies as before
    assert w2.ex.ahead_pump(decoding=True) != "yield"


def test_switch_off_is_the_old_form(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STANDING_YIELD", "0")
    w = _world(behind=True)
    w.ex.ahead_target(3, why="standing room", standing=True)
    assert w.ex.ahead_pump(decoding=True) == "started"


def test_unwired_or_raising_predicate_copies_as_before():
    w = KA._world()
    w.ex.ahead_target(3, why="standing room", standing=True)
    assert w.ex.ahead_pump(decoding=True) == "started"  # no cascade_behind wired
    w2 = KA._world()
    w2.ex.cascade_behind = lambda: 1 / 0
    w2.ex.ahead_target(3, why="standing room", standing=True)
    assert w2.ex.ahead_pump(decoding=True) == "started"


# ------------------------------------------------------------------------------------------------------------------------------
# 2. the predicate and the tick
# ------------------------------------------------------------------------------------------------------------------------------
def test_cascade_behind_numbers_from_the_probe_windows(monkeypatch):
    b = ke.cascade_behind_of
    assert b(_exe(saturated=False, sig=7))() is False  # formb154
    assert b(_exe(saturated=False, sig=1225))() is True  # formb156
    assert b(_exe(saturated=True, sig=0))() is True  # host_cap 384 saturated=1
    assert b(_exe(saturated=False, sig=64))() is False and b(_exe(saturated=False, sig=65))() is True
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STANDING_YIELD_INV", "2000")
    assert b(_exe(saturated=False, sig=1225))() is False
    assert b(types.SimpleNamespace())() is False  # an executor without the fields: never behind


def test_ahead_tick_reads_the_running_batch(monkeypatch):
    seen = []
    w = KA._world()
    monkeypatch.setattr(w.ex, "ahead_pump", lambda now=None: seen.append(w.ex._decoding))  # the old call signature
    ms = types.SimpleNamespace(air_tokens=0, stage_tokens=(1000,), _smallest_holding=lambda look: 0)
    cen = types.SimpleNamespace(used=0, incoming=0)
    sched = types.SimpleNamespace(chunked_req=None, waiting_queue=[], _formhp_chunk_fit=None,
                                  running_batch=types.SimpleNamespace(reqs=[object()] * 6))
    ke.ahead_tick(sched, w.ex, ms, cen, now=100.0)
    sched.running_batch = types.SimpleNamespace(reqs=[])
    ke.ahead_tick(sched, w.ex, ms, cen, now=101.0)
    sched.running_batch = None
    ke.ahead_tick(sched, w.ex, ms, cen, now=102.0)
    assert seen == [True, False, False]
