# SPDX-License-Identifier: Apache-2.0
"""formhp-a2-review-1108 (CPU only): review fixes on formhp-a2-handback-ec-1108.

  (1) race: a side read that ends between the look's question (side_read_active -> True) and its deferred flag must still wake
      the look (drafted: the flag went up after the question -- the read's end found none and the look stayed parked);
  (2) no spin: the asks come once per scheduler iteration inside a RUN (safe_point_ready); one unserved demand = one kick, a
      standing result younger than RELOOK_S asks for no re-measure, an older one for exactly one;
  (3) a look deferred beside a side read is not kicked by asks (each kick was a defer loop) -- the read's end kicks it;
  (4) old form (FLLIPER_FORMHP_HANDBACK_EC_EVENTS=0): asks and the read's end kick nothing (post kicks as it did before);
  (5) the gate truth table (result_for_pending / wait_result(0) / take) over pending x slot is the old one.
"""
from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_handback_side as HB  # noqa: E402
from flliper.srt import formhp_pdconc as PDC  # noqa: E402
from flliper.srt import formhp_round_side as rs  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _StubWorker:
    def __init__(self) -> None:
        self.kicks: list = []
        self.jobs: dict = {}

    def register(self, name, tick_fn, apply_fn, period_s=None, *, state_fn=None, on_result=None, event_only=False, info_fn=None):
        return True

    def kick(self, name=None, after_s=None) -> None:
        self.kicks.append((name, after_s))

    def apply_ready(self) -> int:
        return 0


@pytest.fixture(autouse=True)
def _world(monkeypatch):
    for e in (HB.ENV, HB.ENV_EC, rs.ENV):
        monkeypatch.delenv(e, raising=False)
    HB.reset_for_tests()
    fe.reset_for_tests()
    stub = _StubWorker()
    monkeypatch.setattr(rs, "_W", [stub])
    yield stub
    HB.reset_for_tests()
    fe.reset_for_tests()


def _post():
    HB.post({"ev": None, "dev": 0, "stream": 0, "why": "t", "need_resident": False})


def _res(seq, age_s=0.0):
    return {"seq": seq, "t": time.monotonic() - age_s, "resident": None, "gc1": 0, "sync_ms": 0.0, "empty_ms": 0.0, "snap_ms": 0.0,
            "why": "t", "t_first": time.monotonic()}


def test_1_a_read_ending_at_the_question_still_wakes_the_look(_world, monkeypatch):
    def active():
        HB.side_read_ended()       # the read ends right at the question -- the question itself still saw it live
        return True
    monkeypatch.setattr(PDC, "side_read_active", active)
    HB.available()
    _post()
    _world.kicks.clear()
    assert HB._tick(None) is None  # deferred
    assert (HB.JOB, None) in _world.kicks, "a read that ended at the question must wake the deferred look (else parked until an ask)"


def test_2_per_iteration_asks_make_one_kick_and_a_fresh_result_none(_world):
    HB.available()
    _post()
    _world.kicks.clear()
    for _ in range(200):           # 200 scheduler iterations inside a RUN, no result yet
        HB.result_for_pending()
    assert _world.kicks == [(HB.JOB, None)], len(_world.kicks)
    HB._S["ask_out"] = False       # served
    HB._S["last_res"] = _res(HB.pending_post())   # the side measured it just now (in the job box, not handed over)
    for _ in range(200):
        HB.result_for_pending()
    assert len(_world.kicks) == 1, "a result younger than RELOOK_S needs no re-measure per ask"
    HB._S["last_res"] = _res(HB.pending_post(), age_s=HB.RELOOK_S * 2)
    for _ in range(200):
        HB.result_for_pending()
    assert len(_world.kicks) == 2  # older than RELOOK_S: exactly one re-measure demanded


def test_3_a_deferred_look_is_not_kicked_by_asks_only_by_the_reads_end(_world, monkeypatch):
    monkeypatch.setattr(PDC, "side_read_active", lambda: True)
    HB.available()
    _post()
    assert HB._tick(None) is None
    _world.kicks.clear()
    for _ in range(200):
        HB.result_for_pending()
        HB.take()
    assert _world.kicks == [], len(_world.kicks)
    HB.side_read_ended()
    assert _world.kicks == [(HB.JOB, None)]


def test_3_a_refresh_held_beside_a_read_waits_for_its_end(_world, monkeypatch):
    HB.available()
    _post()
    HB._REQ.clear()                # measured once already
    HB._S["last_res"] = _res(HB.pending_post(), age_s=1.0)
    monkeypatch.setattr(PDC, "side_read_active", lambda: True)
    assert HB._tick(None) is None  # the refresh is held beside the read
    _world.kicks.clear()
    HB.result_for_pending()
    assert _world.kicks == []
    HB.side_read_ended()
    assert _world.kicks == [(HB.JOB, None)]


def test_4_old_form_asks_and_read_end_kick_nothing(_world, monkeypatch):
    monkeypatch.setenv(HB.ENV_EC, "0")
    monkeypatch.setattr(PDC, "side_read_active", lambda: True)
    HB.available()
    _post()
    assert _world.kicks == [(HB.JOB, None)]      # post's own kick existed before this work
    _world.kicks.clear()
    HB.result_for_pending()
    HB.wait_result(0.0)
    HB.take()
    HB._tick(None)
    HB.side_read_ended()
    assert _world.kicks == []


@pytest.mark.parametrize("pending,slot,rfp,wr,take_ok", [
    (False, None, False, False, False),
    (False, "old", False, True, False),         # a left-over result, nothing pending: wait_result sees the slot, take drops it
    (True, None, False, False, False),
    (True, "mine", True, True, True),
    (True, "mine_old", True, True, False),      # older than MAX_AGE_S: ready, but take drops it (stale)
    (True, "old", False, True, False),          # a left-over of an older request: not ready, take drops it
])
def test_5_gate_truth_table(_world, pending, slot, rfp, wr, take_ok):
    HB.available()
    if pending:
        _post()
    seq = HB.pending_post()
    if slot == "mine":
        HB._apply(_res(seq))
    elif slot == "mine_old":
        HB._apply(_res(seq, age_s=HB.MAX_AGE_S * 2))
    elif slot == "old":
        HB._apply(_res(-1.0))
    assert HB.result_for_pending() is rfp
    assert HB.wait_result(0.0) is wr
    got = HB.take()
    assert (got is not None) is take_ok


def test_6_a_newer_post_during_a_deferred_look_is_never_dropped(_world, monkeypatch):
    """(vorbestehend) A post that lands while the side thread holds the older request for its side-read question must win: the
    slot then names the newer request -- the one ``pending`` names. Before, the older one was pushed back with appendleft on the full
    deque(maxlen=1), which dropped the newer from the right end: every later result carried the old seq (stale) until starved()."""
    newer = {}

    def active():
        if not newer:
            time.sleep(0.001)      # monotonic t_post strictly later
            _post()                # the scheduler thread posts a newer give-back right now
            newer["t"] = HB.pending_post()
        return True
    monkeypatch.setattr(PDC, "side_read_active", active)
    HB.available()
    _post()
    older = HB.pending_post()
    assert HB._tick(None) is None                     # deferred beside the read
    assert newer["t"] != older
    assert len(HB._REQ) == 1 and HB._REQ[0]["t_post"] == newer["t"] == HB.pending_post(), \
        "the newer post was dropped: the slot holds the older request while pending names the newer"
