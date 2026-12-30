# SPDX-License-Identifier: Apache-2.0
"""Reviewer repros for nanfix v4 + nanpurge + absorbqueued. CPU only, plain pytest (never -n).

MUSS (red on the diff as submitted):
  m1  the hand-back fill that lands INSIDE handback_pre_run (handback_advance -> fill_free -> _done) enqueues its sweep AFTER
      _sweep_before_prefill ran -> the prefill launches with that sweep still open (MUSS-v2-2 not met for this landing).
  m2  a TARGET_VERIFY batch (is_extend() is True for it) waits for the sweep / ticks -- the docstring says verify rounds never wait;
      the module's own _long_forward excludes TARGET_VERIFY for exactly this reason.
SOLL (xfail strict -- they document a gap; an XPASS means it was closed):
  s1  absorb swallows a hit that ALSO carries a request no purge names (a co-batched request + a second defect).
  s2  past the lock cap (SYSTEMIC) the refused slot stays plannable -> the fill re-plans the same slot every round.
  s3  a poisoned request that FINISHED before the purge landed: its finish insert is not suppressed, its nodes stay matchable.
"""

from __future__ import annotations

import os
import sys
from array import array
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.moe import formhp_nan_purge as P  # noqa: E402
from flliper.srt.layers.moe import formhp_nan_response as NR  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_NAN_PURGE", raising=False)
    NR._reset_for_tests()
    P._reset_for_tests()
    yield
    NR._reset_for_tests()
    P._reset_for_tests()


class _Ev:
    def __init__(self):
        self.done, self.synced = False, 0

    def query(self):
        return self.done

    def synchronize(self):
        self.synced += 1
        self.done = True


def _queue_sweep():
    tt = SimpleNamespace(tier_of=np.full((1, 4), 3, np.int64), slot_of=np.arange(4, dtype=np.int64).reshape(1, 4))
    ev = _Ev()
    NR._SWEEP["q"].append((ev, torch.ones(4, dtype=torch.bool), 4, [(0, "gs13", 4)], tt.tier_of.copy(), tt.slot_of.copy(), tt,
                           {0: None}, "kvelastic fill", "x", 0.0))
    return ev


def test_rv4_m1_the_pre_run_handback_fill_sweep_is_waited_before_the_prefill(monkeypatch):
    from flliper.srt import formhp_kv_elastic as ke
    from flliper.srt import formhp_scheduler_hooks as hooks

    evs = []

    class _Ex:
        _handback = {"fills": 0}

        def handback_advance(self, wait_ms=0.0, room_step=None):
            evs.append(_queue_sweep())     # fill_free -> land -> _done -> sweep_live_host_slots(sync=False): queued
            return "landed"

    monkeypatch.setattr(ke, "installed", lambda: _Ex())
    monkeypatch.setattr(ke, "handback_eager_on", lambda: True)
    monkeypatch.setattr(ke, "handback_eager_wait_ms", lambda: 0.0)
    monkeypatch.setattr(hooks, "_side_pause", lambda why: False)
    sched = SimpleNamespace(_formhp_kvelastic_broken=None)
    extend = SimpleNamespace(forward_mode=SimpleNamespace(is_extend=lambda: True, is_target_verify=lambda: False), reqs=())
    hooks.handback_pre_run(sched, extend)
    assert evs, "the stub hand-back did not run"
    assert NR.sweep_pending() == 0 and evs[0].synced == 1, "the prefill launches with the landing's sweep still open"


def test_rv4_m2_a_verify_round_never_waits_for_a_sweep():
    from flliper.srt import formhp_scheduler_hooks as hooks
    from flliper.srt.model_executor.forward_batch_info import ForwardMode

    ev = _queue_sweep()
    hooks._sweep_before_prefill(SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY))
    assert ev.synced == 0 and NR.sweep_pending() == 1


# review v4 s1: closed in nanfix v5 / nanpurge v2 (was xfail strict)
def test_rv4_s1_absorb_does_not_swallow_a_foreign_request(monkeypatch):
    halted = []
    monkeypatch.setattr(NR, "_halt", lambda why: halted.append(why))
    drv = SimpleNamespace()
    NR.arm(drv)
    P._ST["purged"]["aaaa0000purged00"] = 100.0
    NR.note_hit(10, "mlp_out", rids=("aaaa0000purged00", "cccc0000healthy0"), starts=(5000, 70))   # a second defect in layer 10
    NR.tick(drv, now=101.0)
    named = {r for rec in P._ST["records"] for r in rec["rids"]} | set(getattr(getattr(drv, "_nan_incident", None), "rids", ()) or ())
    assert "cccc0000healthy0" in named or halted, "the foreign request is neither purged nor in an incident"


# review v4 s2: closed in nanfix v5 / nanpurge v2 (was xfail strict)
def test_rv4_s2_systemic_refusal_keeps_the_slot_out_of_the_next_plan(monkeypatch):
    from flliper.srt import formhp_kv_elastic as ke

    import test_formhp_nanscale_1029 as nz

    monkeypatch.setenv("FLLIPER_FORMHP_KV_FILL_LOCK_MAX_LAYER", "0")
    ke._reset_fill_gate_for_tests()
    blk = nz._block(5)
    blk.gs13[3] = float("nan")
    store = SimpleNamespace(host=SimpleNamespace(blocks={0: blk}), cpu={0: [nz._row() for _ in range(3)]}, row_seq=lambda l, r: 1)
    assert ke.fill_scale_bad(store, [(0, 8, 0, 3, -1)], [(0, 8, 1)], "async").tolist() == [True]
    tier = np.full(16, 3, np.int64)
    slot = np.full(16, -1, np.int64)
    rows = np.arange(16, dtype=np.int64)
    ex, sl = ke.fill_exclusions(0)
    plan = ke.plan_layer_grow(tier, slot, rows, np.zeros(16), 5, (ex, sl, frozenset()) if (ex or sl) else None)
    ke._reset_fill_gate_for_tests()
    assert 3 not in {s for _e, _r, s in plan}, f"slot 3 is planned again: {plan}"


# review v4 s3: closed in nanfix v5 / nanpurge v2 (was xfail strict)
def test_rv4_s3_a_finished_poisoned_request_does_not_insert(monkeypatch):
    from flliper.srt.mem_cache import common as C

    drv = SimpleNamespace()
    NR.arm(drv)
    NR.note_hit(43, "mlp_out", rids=("ffff0000finished",), starts=(128,))
    req = SimpleNamespace(rid="ffff0000finished", skip_radix_cache_insert=False, kv_committed_len=256)
    class _Tree:
        _nan_marks_live = 0

    # release_kv_cache inserts iff ``is_insert and not skip_radix_cache_insert and not _nan_mark_on_path(...)``
    suppressed = bool(req.skip_radix_cache_insert) or C._nan_mark_on_path(req, _Tree(), int(req.kv_committed_len))
    assert suppressed, "the finish insert of a request with an unresolved hit goes into the tree"


# -- proposed pins for the two surviving C mutants (C3, C4): green on the diff, red under the mutant ---------------------------------
def test_rv4_k3_a_queued_record_older_than_the_window_absorbs_nothing():
    """C3: the queued (not yet applied) purge record absorbs only within ``absorb_s`` of its RESOLVED (a purge that never lands must
    not swallow its requests' hits forever)."""
    rid = "aaaa0000queued00"
    P._ST["records"].append({"rids": {rid}, "start": {rid: 1}, "why": "x", "kind": "expert", "t": 10.0, "applied": False,
                             "paths": [], "marked": [], "reqs": [], "n": 1})
    hits = [(46, 0.0, "mlp_out", (rid,), None)]
    assert P.absorb(list(hits), now=10.5) == []
    assert P.absorb(list(hits), now=10.0 + P.absorb_s() + 1.0) == hits


def test_rv4_k4_a_hit_without_rids_is_never_absorbed():
    """C4: a hit that names no request (a forward without rids) is never explained by a purge -- it opens its incident."""
    P._ST["purged"]["aaaa0000purged00"] = 100.0
    hits = [(10, 0.0, "mlp_out", (), None)]
    assert P.absorb(list(hits), now=100.5) == hits
