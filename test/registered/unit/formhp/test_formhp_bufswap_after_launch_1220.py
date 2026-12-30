# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1220 (v19): the buffer-swap executor's scan half of a replay tick runs right after the replay launch.

Device 11a2cb6806 (production, 20.12.): "xchg_scan_ms_sum=72332.0" over "ticks=34222" = 2.11 ms a round, 13 751 scans of 5.26 ms in the tick BEFORE the
replay (DSTEP: v_tick mean 3.675 / median 6.82 ms of a 25.26 ms round; s_rest 21.94 ms -- the host spins for the card after the launch). Only
the commit (the table flip in place, on the replay stream) needs the boundary; the scan reads the committed host mirror, reserves rows no table points
to, lands on the host's copy stream and posts the peers' commands. Pinned:
  * a replay tick (the driver's ``_replay_tick``) runs collect / switch but no scan, after_launch scans (same thread, right after the launch);
  * what after_launch launches is committed at a LATER boundary at the earliest -- never inside after_launch -- and after_launch touches no commit
    and no stream (main);
  * a scan a replay tick left without an after_launch is caught up in front at the next tick; a tick that is no replay tick scans as before;
  * the graph window calls the hook after consume_pending, marks v_post before and v_scan after it (DSTEP);
  * the per-round cost at the device's frozen heap size (1.2 M objects): no heap-sized work in the replay tick + after_launch.
MUTANT (the code before: the scan in the replay tick): the replay tick scans.
"""

from __future__ import annotations

import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=40, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


def _rig(monkeypatch):
    import test_formhp_bufswap_integration_1120 as BI

    BI.ke.set_boot_tokens(None)
    BI.ke.install(None)
    for key in list(BI.BX.STATS):
        BI.BX.STATS[key] = 0.0 if isinstance(BI.BX.STATS[key], float) else (0 if isinstance(BI.BX.STATS[key], int) else BI.BX.STATS[key])
    monkeypatch.setenv("FLLIPER_FORMHP_BUFSWAP_XCHG_LAZY", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_BUFSWAP_AFTER_LAUNCH", "1")
    rig = BI.Rig(monkeypatch, plan_thread=False, xchg=True)
    rig.settle()
    return BI, rig


def _replay_boundary(rig):
    """The captured decode round's tick: the cascade's tick_deferred sets ``_replay_tick`` around the boundary's advance."""
    rig.d._replay_tick = True
    try:
        rig.boundary()
    finally:
        rig.d._replay_tick = False


def test_a_replay_tick_leaves_its_scan_to_after_launch(monkeypatch):
    BI, rig = _rig(monkeypatch)
    BX, SC = BI.BX, BI.SC
    try:
        assert rig.bx.after_launch_on is True                                             # default ON
        for _ in range(4):
            rig.heat += 1e-6                                                              # a new signature: every round wants a scan
            s0 = BX.STATS["xchg_scans"]
            _replay_boundary(rig)
            assert BX.STATS["xchg_scans"] == s0 and rig.bx._scan_due is True            # the tick before the replay: no scan
            SC.CascadeSwapDriver.after_launch(rig.d)                                      # right after the launch
            assert BX.STATS["xchg_scans"] == s0 + 1 and rig.bx._scan_due is False
        assert BX.STATS["after_launch_scans"] >= 4 and BX.STATS["scans_deferred"] >= 4 and BX.STATS.get("scan_catchups", 0) == 0
        assert " after_launch_ms_sum=" in rig.bx.line()
        rig.finish()
    finally:
        BI.ke.install(None)


def test_what_after_launch_launches_is_committed_at_a_later_boundary_and_it_touches_no_commit_no_stream(monkeypatch):
    BI, rig = _rig(monkeypatch)
    BX, SC = BI.BX, BI.SC
    try:
        touched = []
        for name in ("_commit_part", "_advance", "tick", "tick_deferred"):
            if hasattr(SC.CascadeSwapDriver, name):
                real = getattr(SC.CascadeSwapDriver, name)
                monkeypatch.setattr(SC.CascadeSwapDriver, name,
                                    (lambda r, n: (lambda *a, **k: (touched.append(n) if rig.__dict__.get("_in_al") else None) or r(*a, **k)))(real, name))
        import torch

        for name in ("current_stream", "Event", "synchronize", "stream"):
            if hasattr(torch.cuda, name):
                real_c = getattr(torch.cuda, name)
                monkeypatch.setattr(torch.cuda, name,
                                    (lambda r, n: (lambda *a, **k: (touched.append("cuda." + n) if rig.__dict__.get("_in_al") else None) or r(*a, **k)))(real_c, name))
        real_commit = rig.commit

        def _commit():
            if rig.__dict__.get("_in_al"):
                touched.append("rig.commit")
            return real_commit()

        rig.commit = _commit
        rig.heat[:, 7] = 20.0                                                             # hot experts that WOULD be exchanged (as test_formhp_expert_kind_1219)
        rig.heat[:, 8] = 15.0
        flips_at_launch = None
        for rnd in range(40):
            rig.heat += 1e-6
            _replay_boundary(rig)
            g0, f0 = BX.STATS["groups"], rig.flips
            rig._in_al = True
            try:
                SC.CascadeSwapDriver.after_launch(rig.d)
            finally:
                rig._in_al = False
            assert rig.flips == f0                                                        # nothing is committed inside after_launch
            if BX.STATS["groups"] > g0 and flips_at_launch is None:
                flips_at_launch = (rnd, f0)                                               # the first group launched AFTER a launch
        assert touched == []                                                              # no commit, no advance, no tick, no stream inside after_launch
        assert flips_at_launch is not None, "the rig launched no group in after_launch"
        assert rig.flips > flips_at_launch[1]                                             # ... and it was committed later, at a boundary
        assert not rig.violations, rig.violations
        rig.finish()
    finally:
        BI.ke.install(None)


def test_a_scan_without_after_launch_is_caught_up_at_the_next_tick(monkeypatch):
    BI, rig = _rig(monkeypatch)
    BX, SC = BI.BX, BI.SC
    try:
        rig.heat += 1e-6
        _replay_boundary(rig)                                                             # left its scan; no after_launch follows (a path without the hook)
        assert rig.bx._scan_due is True
        rig.heat += 1e-6
        s0 = BX.STATS["xchg_scans"]
        _replay_boundary(rig)                                                             # the next replay tick catches it up, in front
        assert BX.STATS["scan_catchups"] == 1 and BX.STATS["xchg_scans"] == s0 + 1 and rig.bx._scan_due is False
        rig.heat += 1e-6
        s1 = BX.STATS["xchg_scans"]
        rig.boundary()                                                                    # no replay tick (prefill pass / eager round): in front, as before
        assert BX.STATS["xchg_scans"] == s1 + 1 and rig.bx._scan_due is False
        assert SC.CascadeSwapDriver.after_launch(rig.d) is None and BX.STATS["xchg_scans"] == s1 + 1   # nothing due: after_launch does nothing
        rig.finish()
    finally:
        BI.ke.install(None)


def test_the_switch_off_scans_in_the_tick_as_before(monkeypatch):
    BI, rig = _rig(monkeypatch)
    BX = BI.BX
    try:
        rig.bx.after_launch_on = False                                                    # FLLIPER_FORMHP_BUFSWAP_AFTER_LAUNCH=0
        rig.heat += 1e-6
        s0 = BX.STATS["xchg_scans"]
        _replay_boundary(rig)
        assert BX.STATS["xchg_scans"] == s0 + 1 and rig.bx._scan_due is False
        rig.finish()
    finally:
        BI.ke.install(None)


def test_mutant_the_scan_back_in_the_replay_tick(monkeypatch):
    BI, rig = _rig(monkeypatch)
    BX = BI.BX
    try:
        monkeypatch.setattr(BX.BufSwapHost, "_defer_scan", lambda self: False)            # MUTANT: the code before
        rig.heat += 1e-6
        s0 = BX.STATS["xchg_scans"]
        _replay_boundary(rig)
        assert BX.STATS["xchg_scans"] == s0 + 1                                           # the scan in the pre-replay stretch again
        rig.finish()
    finally:
        BI.ke.install(None)


def test_the_graph_window_calls_the_hook_after_consume_pending_with_its_dstep_marks(monkeypatch):
    from flliper.srt import formhp_dstep as D
    from flliper.srt import formhp_graph_window as gw

    k = D.MARKS.index("v_post")
    assert D.MARKS[k:k + 3] == ("v_post", "v_switch", "v_scan")                # (v_switch: the switch behind the launch, nemochonk-1223)
    order = []
    monkeypatch.setattr(gw, "_dstep_mark", lambda name: order.append(("mark", name)))
    g = object.__new__(gw.FormhpGraphRuntime)
    g.rt = types.SimpleNamespace(round_after_launch=lambda: order.append(("hook",)), lanes=None)
    gw.FormhpGraphRuntime._after_launch_scan(g)
    assert order == [("mark", "v_post"), ("hook",), ("mark", "v_scan")]
    g.rt = types.SimpleNamespace()                                                        # a runtime without the hook (a stub): nothing
    order.clear()
    gw.FormhpGraphRuntime._after_launch_scan(g)
    assert order == []
    import inspect

    src = inspect.getsource(gw.FormhpGraphRuntime.after_replay)
    assert src.index("self.consume_pending()") < src.index("self._after_launch_scan()")   # behind the lagged round's heat


_HEAP_PROBE = r"""
import gc, json, os, sys, time
sys.path.insert(0, sys.argv[2])
import pytest
import test_formhp_bufswap_integration_1120 as BI
n = int(sys.argv[1])
keep, junk = [], []
for i in range(n):                                   # the device's frozen boot heap, allocated between freed temporaries
    keep.append([i])
    junk.append(bytearray(64 + (i * 37) % 1984))
    if len(junk) > 4000:
        junk = junk[2000:]
del junk
gc.collect()
gc.freeze()
mp = pytest.MonkeyPatch()
mp.setenv("FLLIPER_FORMHP_BUFSWAP_XCHG_LAZY", "1")
mp.setenv("FLLIPER_FORMHP_BUFSWAP_AFTER_LAUNCH", "1")
BI.ke.set_boot_tokens(None)
BI.ke.install(None)
rig = BI.Rig(mp, plan_thread=False, xchg=True)
rig.settle()
ts = []
for _ in range(60):
    rig.heat += 1e-6
    t = time.perf_counter()
    rig.d._replay_tick = True
    try:
        rig.boundary()
    finally:
        rig.d._replay_tick = False
    BI.SC.CascadeSwapDriver.after_launch(rig.d)
    ts.append((time.perf_counter() - t) * 1e3)
ts.sort()
print(json.dumps({"frozen": gc.get_freeze_count(), "round_ms_p50": ts[len(ts) // 2], "round_ms_max": ts[-1],
                  "after_launch_scans": BI.BX.STATS.get("after_launch_scans", 0)}))
BI.ke.install(None)
mp.undo()
"""


def test_the_replay_round_costs_no_heap_sized_work_at_the_devices_heap_size():
    """A fresh process with the device's frozen boot heap (TP0 "GC-FREEZE
    frozen=1227167"): the rig's replay tick + after_launch stay in the rig's milliseconds (v18's per-scan heap walk cost 67.8 ms a call there)."""
    import json
    import subprocess

    here = os.path.dirname(os.path.abspath(__file__))
    r = subprocess.run([sys.executable, "-c", _HEAP_PROBE, "1227167", here], capture_output=True, text=True, timeout=900, env=dict(os.environ))
    assert r.returncode == 0, r.stderr[-3000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    print(f"V19-HEAP-ROUND {out}")
    assert out["frozen"] >= 1_200_000 and out["after_launch_scans"] >= 30, out
    assert out["round_ms_p50"] < 15.0, out                                             # no O(heap) step (a walk of 1.2 M objects: tens of ms)
