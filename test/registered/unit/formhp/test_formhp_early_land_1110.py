# SPDX-License-Identifier: Apache-2.0
"""formhp-tausch-1110 T0.2: a one-way job (flip, no UP/BUP half) that reaches the flip straight from STAGING_DOWN sends its LAND in THAT step -- the same early
send ``_start_stage_up`` does -- so ONE RUN pause (``_run_held``) is enough: the LAND is out while the commit entry holds, and the next entry flips behind the
ack the LAND already has (RUN-Pause 2 disappears). Same condition as ``_start_stage_up``: no v2v half and (flip or pair LAND cells); a refused early send is
no error, ``_commit_body`` sends later as before. v2v jobs keep the rule of 3294084b33: their LAND waits for the ``v2v_copy`` at the commit entry. CPU only.

Mutant note (documented here, not committed): WITHOUT the early send, step 1 of the RUN-pause test is only the halt -- ``_run_held`` returns before
``_commit_body`` ever reaches the flip branch, so the LAND goes out in the NEXT pause and the job needs two RUN pauses. The test pins the order
["land", halt, flip] of the fixed form and the single ``run_hold``.
"""

from __future__ import annotations

import os
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

D = sc.CascadeSwapDriver
T1, T4, T5 = 1, 4, 5


def _driver(state=None, **job_kw):
    d = object.__new__(D)
    d.disabled = None
    d.executor = types.SimpleNamespace(tuner=None)
    d.settings = types.SimpleNamespace(seed_round_s=0.05, lfu=False)
    d.ticks = d.idle_ticks = 0
    d._done, d._up_done = threading.Event(), threading.Event()
    d._done.set()
    d._up_done.set()
    d.skips = {}
    d.state = state or D.STAGING_DOWN
    d.job = types.SimpleNamespace(id=3, flip=True, land_sent=False, prepared=False, up=[], bup=[], down=[], bdown=[],
                                  path={}, moves=[], room=None, flip_dst={}, cdirect=set())
    for k, v in job_kw.items():
        setattr(d.job, k, v)
    d._cancel = False
    d._idle = False
    d.mailbox = types.SimpleNamespace(slots=64, bar=None, vlanes={})
    d.external_seats = frozenset({2, 3})
    d.control = types.SimpleNamespace(acked=lambda: True, acked_nowait=lambda: True, send=lambda *a, **k: None)
    d._commit_pending = []
    d.live_map = None
    d._commit_fence = lambda: None
    d._bg_finished = lambda: True
    return d


def test_a_one_way_flip_job_sends_the_land_before_the_commit_in_the_same_step():
    calls = []
    d = _driver()
    d._send_land = lambda: calls.append("land") or True
    d._commit_due = lambda *a, **k: True
    d._commit = lambda: calls.append("commit")
    D._advance(d)
    assert calls == ["land", "commit"] and d.state == D.STAGING_UP      # exactly one LAND, ahead of the commit entry


def test_the_early_land_makes_one_run_pause_enough(monkeypatch):
    monkeypatch.setattr(sc, "tier_map_digest", lambda m, prefer_host=False: b"\0" * 8)
    rec = []

    def send(cells, fp, kind=None, job=None):
        assert kind == sc.KIND_LAND and fp == b"\0" * 8 and int(np.asarray(cells).shape[-1]) == 5
        rec.append("send")

    d = _driver()
    job = d.job
    job.down = [(0, 0, 0, 1, T1, 0)]                                     # (seat, k, layer, expert, tier, addr)
    job.flip_dst = {(0, 1): (T1, 0)}                                     # the spare home the LAND copies into
    d.control = types.SimpleNamespace(acked=lambda: True, acked_nowait=lambda: True, send=send)
    d._run_hold_commit = True
    d._commit_due = lambda *a, **k: True
    d._commit_flip = lambda: rec.append("flip")
    D._advance(d)                                                        # step 1: LAND out, THEN the RUN halt
    assert rec == ["send"] and job.land_sent and d.skips["run_hold"] == 1 and "flip" not in rec
    d._run_hold_commit = False
    D._advance(d)                                                        # step 2 (STAGING_UP): no second send, straight to the flip
    assert rec == ["send", "flip"] and d.skips["run_hold"] == 1          # one pause for the LAND, one flip -- the second LAND rides the land_sent shortcut


def test_a_record_still_outstanding_refuses_the_early_send_without_a_publish_busy_skip():
    calls = []
    d = _driver()
    d.control = types.SimpleNamespace(acked=lambda: False, acked_nowait=lambda: False, send=lambda *a, **k: None)
    d._send_land = lambda: calls.append("land") or True
    d._commit_due = lambda *a, **k: False
    D._advance(d)
    assert calls == [] and d.skips.get("publish_busy", 0) == 0     # the early send is best effort: refused quietly, the commit entry asks again


def test_a_v2v_job_is_not_landed_early_in_the_staging_down_step():
    calls = []
    d = _driver(v2v={(0, 8): (T4, 3)}, down=[(2, 0, 0, 8, T4, 0)], moves=[(0, 8, T4, 0, T5, 2)], flip_dst={(0, 8): (T5, 3)})
    assert sc.CascadeSwapDriver._pair_land_cells(d, d.job), "the premise: DOWN halves of external seats give LAND cells"
    d._send_land = lambda: calls.append("land") or True
    d._commit_due = lambda *a, **k: False                                # the commit entry stays a later step -- what is pinned is the EARLY send
    D._advance(d)
    assert calls == [] and d.skips["commit_cadence"] == 1 and d.state == D.STAGING_UP   # the v2v rule (3294084b33): LAND only at the commit entry, after v2v_copy
    calls2 = []
    d2 = _driver(v2v={}, down=[(2, 0, 0, 8, T4, 0)], moves=[(0, 8, T4, 0, T5, 2)], flip_dst={(0, 8): (T5, 3)})
    d2._send_land = lambda: calls2.append("land") or True
    d2._commit_due = lambda *a, **k: False
    D._advance(d2)
    assert calls2 == ["land"]                                            # without the v2v half the early send goes, cells present or not


def test_a_plain_pair_job_without_land_cells_sends_nothing_early():
    calls = []
    d = _driver(flip=False)
    d._send_land = lambda: calls.append("land") or True
    d._commit_due = lambda *a, **k: False
    D._advance(d)
    assert calls == [] and d.skips["commit_cadence"] == 1
    d.job.moves = [(0, 8, T4, 0, T5, 2)]
    d.job.down = [(2, 0, 0, 8, T4, 0)]                                   # now the external seat has DOWN halves to land
    assert sc.CascadeSwapDriver._pair_land_cells(d, d.job)
    D._advance(d)                                                        # the job moved on to STAGING_UP in step one
    assert calls == []                                                   # the early send lives in the STAGING_DOWN step only
    calls2 = []
    d2 = _driver(flip=False, moves=[(0, 8, T4, 0, T5, 2)], down=[(2, 0, 0, 8, T4, 0)])
    d2._send_land = lambda: calls2.append("land") or True
    d2._commit_due = lambda *a, **k: False
    D._advance(d2)
    assert calls2 == ["land"]                                            # pair LAND cells: the same early send as for a flip job


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
