# SPDX-License-Identifier: Apache-2.0
"""formhp-standpause-1028: the STANDING room's copy-down makes no load while a request decodes; its prefill use stays. CPU only.

formb170 6f9e1d294, A/B by FLLIPER_FORMHP_KV_ROOM_STANDING (evidence/boot_weg2_dkrnfnvfp4bbar1sw3102822{42,56}_6f9e1d2941_*.D.log,
TP0 FORMHP-KV-AHEAD copy against FORMHP-ROUND / FORMHP-DSTEP):
  * with the copy: 563 copy-downs / 12651 rows / 37.3 GiB beside the decode, ALL before the first grow
    ("gdn_slots=34->35"); first "standing yield" line; bs6 41.0 ms, peer_wait 8.2, cold 127;
    ladder_total 42608. Without: every copy at target_k=467 with 468 slots (the stage alone predicts a grow by ONE slot
    while GDN holds 34 of its 35), 249 rows beside the decode, ladder_total 251; bs6 34.3 ms, peer_wait 2.5, cold 84.
  * root: ``ahead_tick`` marked a target as standing only when the stage predicts NO grow -- k0 = k - 1 made the whole
    standing-room target (target_k=117) a stage target: standyield never applied and the ladder took the room's victims.
  * a copy-down of 1103 rows started at the request change ran 11.7 s beside 135 decode rounds (standyield only
    keeps a job from STARTING, and only while the cascade is behind).
  * the room's prefill use: the pause copied it whole -> first grow "victims=768 standby=768 converted=0".

Pinned (one file, plain pytest, never -n):
  * repro (RED before): the mixed target copies only its stage part beside the decode and feeds only that to the ladder;
  * repro (RED before): a standing copy-down started in a pause stops after its current batch when a decode begins;
  * repro (RED before): a converged cascade does not let the standing room copy beside the decode either;
  * MUTANT GUARD (danger: the first chunks of a long prompt run narrow again, formb111): in the pause the whole room is
    copied and the room grow FLIPS it (converted=0); a pending prefill's / stage grow's target copies beside the decode;
  * a standing target is not re-picked while a request decodes; FLLIPER_FORMHP_KV_STANDING_PAUSE=0 = the old form.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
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
    monkeypatch.setattr(ke, "ahead_sync_max", lambda: 0)  # a missing copy is never converted on the scheduler thread
    monkeypatch.setattr(ke, "ladder_wait_s", lambda: 3.0)
    monkeypatch.setattr(ke, "room_hold_s", lambda: 10.0)
    monkeypatch.setattr(ke, "AHEAD_ROOM_STEP", 1)  # the fake card counts bytes in hundreds
    for n in ("FLLIPER_FORMHP_KV_STANDING_PAUSE", "FLLIPER_FORMHP_KV_STANDING_YIELD", "FLLIPER_FORMHP_KV_STANDING_YIELD_INV",
              "FLLIPER_FORMHP_KV_AHEAD_STICKY"):
        monkeypatch.delenv(n, raising=False)
    yield
    ke.set_boot_tokens(None)
    ke.install(None)


def _behind(sig):
    return ke.cascade_behind_of(types.SimpleNamespace(saturated=sig > 64, inversions=(2 * sig, sig)))


def _world(sig=13246):
    """kvahead's fake card (2 layers, host experts 0..5 heat 9,1,8,2,7,3 -> coldest 1, 3, 5; 6 slots of 100 B per layer, KV 1 B per
    10 tokens over boot 1000), no copies; the cascade's last plan at formb170 (job=9 inversions_sig=13246)."""
    w = KA._world()
    w.ex.cascade_behind = _behind(sig)
    return w


def _tick(w, monkeypatch, *, decoding, stage=2000, room=400):
    """One ``ahead_tick`` as the scheduler runs it: the stage one reaction ahead needs ``stage`` tokens (2000 = 100 B = one
    slot per layer: the GDN 34 -> 35 situation, k0 = k - 1), the STANDING room predicts ``room`` bytes (400 B: k = 3)."""
    monkeypatch.setattr(ke, "predict_room", lambda sched, ex, now=None: (int(room), True))
    ms = types.SimpleNamespace(air_tokens=0, stage_tokens=(int(stage),), _smallest_holding=lambda look: 0)
    cen = types.SimpleNamespace(used=0, incoming=0)
    sched = types.SimpleNamespace(running_batch=types.SimpleNamespace(reqs=[object()] * 6 if decoding else []))
    return ke.ahead_tick(sched, w.ex, ms, cen, now=w.t["now"])


def _copied(ex):
    return {l: sorted(KA._copies(ex, l)) for l in range(2)}


# ------------------------------------------------------------------------------------------------------------------------------
# 1. the repros
# ------------------------------------------------------------------------------------------------------------------------------
def test_repro_formb170_mixed_target_copies_only_its_stage_part_beside_the_decode(monkeypatch, caplog):
    """RED on the old code: the stage predicts k0 = 5 (one slot), the standing room k = 3 -> the whole target was a stage
    target: all 6 victims copied beside the bs6 decode (formb170: 37.3 GiB) and the ladder fed all 6."""
    w = _world()
    ex = w.ex
    with caplog.at_level(logging.INFO, logger=ke.logger.name):
        r = _tick(w, monkeypatch, decoding=True)
    a = ex._ahead
    assert a is not None and a["k"] == 3 and a["k_stage"] == 5 and a["standing"] is False
    assert r == "started"
    ex.ahead_pump(decoding=True, now=w.t["now"])  # adopt the inline job
    assert _copied(ex) == {0: [1], 1: [1]}  # the stage part's victim only (coldest of a grow to 5)
    assert ex.ahead_victims() == {0: [1], 1: [1]}  # the ladder: the stage part only
    assert ex.counters["standing_stage_only"] >= 1
    assert any("FORMHP-KV-AHEAD standing pause" in r.getMessage() and "k_stage=5" in r.getMessage()
               for r in caplog.records)
    # the stage part is held like a stage target (its grow is predicted): ready is not claimed for the whole room
    w.t["now"] += 1.0
    assert _tick(w, monkeypatch, decoding=True) == "ready" and ex._ahead["t_ready"] is None
    assert _copied(ex) == {0: [1], 1: [1]}


def test_repro_formb170_a_standing_copy_down_started_in_a_pause_stops_when_a_decode_begins():
    """RED on the old code: the job started at the request change ran on beside the decode (formb170: 1103 rows over
    11.7 s beside 135 rounds). Now it ends after its current batch (layer 0), what it copied is adopted."""
    w = _world(sig=7)  # converged: standyield would not even hold a new one
    ex = w.ex
    ex.background = True
    gate, entered = threading.Event(), threading.Event()
    base = ex.store.read

    def read(tier, l, addr):
        entered.set()
        assert gate.wait(5.0)
        return base(tier, l, addr)

    ex.store.read = read
    ex.ahead_target(3, why="stage 74048 standing room 1567 MiB", standing=True)
    assert ex.ahead_pump(decoding=False) == "started" and entered.wait(5.0)
    assert ex.ahead_pump(decoding=True) == "running"  # the decode begins
    assert ex._ahead_job["stop"].is_set() and ex.counters["standing_pause_stop"] == 1
    gate.set()
    ex._ahead_job["thread"].join(5.0)
    w.t["now"] += 1.0
    assert ex.ahead_pump(decoding=True) == "pause"  # adopted, then nothing new beside the decode
    assert _copied(ex) == {0: [1, 3, 5], 1: []}
    assert ex._ahead_job is None
    w.t["now"] += 1.0
    assert ex.ahead_pump(decoding=False) == "started"  # the next pause finishes the room
    ex._ahead_job["thread"].join(5.0)
    ex.ahead_pump(decoding=False, now=w.t["now"] + 0.5)
    assert _copied(ex) == {0: [1, 3, 5], 1: [1, 3, 5]}


def test_repro_a_converged_cascade_does_not_let_the_standing_room_copy_beside_the_decode():
    """RED on the old code (standyield copies when the cascade is converged): no swap / PCIe / GIL load beside the decode."""
    w = _world(sig=7)
    w.ex.ahead_target(3, why="standing room", standing=True)
    assert w.ex.ahead_pump(decoding=True) == "pause"
    assert w.ex._ahead_job is None and w.ex.counters["standing_pause"] == 1 and _copied(w.ex) == {0: [], 1: []}
    w.t["now"] += 1.0
    assert w.ex.ahead_pump(decoding=False) == "started"  # the pause


# ------------------------------------------------------------------------------------------------------------------------------
# 2. the danger direction: the room still stands before the first chunk
# ------------------------------------------------------------------------------------------------------------------------------
def test_mutant_guard_the_pause_copies_the_whole_room_and_the_room_grow_flips_it(monkeypatch, caplog):
    """formb170: the pause after the decode copied the room, the first chunk's grow FLIPPED 768 of 768."""
    w = _world()
    ex = w.ex
    _tick(w, monkeypatch, decoding=True)  # decode: the stage part only
    ex.ahead_pump(decoding=True, now=w.t["now"])
    w.t["now"] += 1.0
    assert _tick(w, monkeypatch, decoding=False) == "started"  # the pause: the standing rest
    ex.ahead_pump(decoding=False, now=w.t["now"] + 0.1)
    assert _copied(ex) == {0: [1, 3, 5], 1: [1, 3, 5]}
    w.t["now"] += 0.5
    with caplog.at_level(logging.INFO, logger=ke.logger.name):
        ch = ex.set_transient(600)  # the long prompt's first chunk asks for the room (k = 3)
    assert ch is not None and ch.k_to == 3 and ch.converted == 0 and ch.standby == 6


def test_mutant_guard_a_pending_prefill_and_a_stage_grow_copy_beside_the_decode():
    """A PENDING long prefill's target (urgent, not standing) and a stage grow's target (no room) copy as before."""
    w = _world()
    w.ex.ahead_target(3, why="room 400 B", urgent=True)
    assert w.ex._ahead["standing"] is False and w.ex._ahead["k_stage"] is None
    assert w.ex.ahead_pump(decoding=True) == "started"
    w.ex.ahead_pump(decoding=True, now=w.t["now"])
    assert _copied(w.ex) == {0: [1, 3, 5], 1: [1, 3, 5]}
    w2 = _world()
    w2.ex.ahead_target(3, why="stage 7000")
    assert w2.ex.ahead_pump(decoding=True) == "started" and w2.ex.ahead_victims() == {0: [1, 3, 5], 1: [1, 3, 5]}
    # k_stage outside (k, self.k) or with an urgent target: ignored
    w3 = _world()
    w3.ex.ahead_target(3, why="room", urgent=True, k_stage=5)
    assert w3.ex._ahead["k_stage"] is None
    w3.ex.ahead_target(4, why="stage", k_stage=3)
    assert w3.ex._ahead["k_stage"] is None


def test_the_stage_alone_predicting_nothing_is_a_pure_standing_target(monkeypatch):
    w = _world()
    _tick(w, monkeypatch, decoding=True, stage=1000)  # k0 = 6 = self.k: no stage grow
    assert w.ex._ahead["standing"] is True and w.ex._ahead["k_stage"] is None
    assert w.ex._ahead_job is None and w.ex.ahead_victims() == {}


def test_a_standing_target_is_not_re_picked_while_a_request_decodes():
    w = _world()
    ex = w.ex
    ex._decoding = False
    ex.ahead_target(3, why="standing room", standing=True)
    t0 = ex._ahead["t_victims"]
    ex._decoding = True
    w.t["now"] += 5.0
    ex.ahead_target(3, why="standing room", standing=True)
    assert ex._ahead["t_victims"] == t0  # no victim walk on the scheduler thread beside the decode
    ex._decoding = False
    ex.ahead_target(3, why="standing room", standing=True)
    assert ex._ahead["t_victims"] == w.t["now"]  # the pause re-picks


# ------------------------------------------------------------------------------------------------------------------------------
# 3. the switch
# ------------------------------------------------------------------------------------------------------------------------------
def test_switch_off_is_the_old_form(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STANDING_PAUSE", "0")
    assert ke.standing_pause_on() is False
    w = _world()
    assert _tick(w, monkeypatch, decoding=True) == "started"  # the whole target as a stage target, as before
    assert w.ex._ahead["standing"] is False and w.ex._ahead["k_stage"] is None
    w.ex.ahead_pump(decoding=True, now=w.t["now"])
    assert _copied(w.ex) == {0: [1, 3, 5], 1: [1, 3, 5]} and w.ex.ahead_victims() == {0: [1, 3, 5], 1: [1, 3, 5]}
    w2 = _world(sig=7)
    w2.ex.ahead_target(3, why="standing room", standing=True)
    assert w2.ex.ahead_pump(decoding=True) == "started"  # standyield's form: a converged cascade copies beside the decode
    w3 = _world()
    w3.ex.ahead_target(3, why="standing room", standing=True)
    assert w3.ex.ahead_pump(decoding=True) == "yield"


def test_default_on():
    assert ke.standing_pause_on() is True
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_KV_STANDING_PAUSE.get() is True
