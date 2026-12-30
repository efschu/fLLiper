# SPDX-License-Identifier: Apache-2.0
"""formhp-recvms-1108: FORMHP-PFGAP recv_ms gets its start stamp. CPU only, plain pytest, never -n.

The tokenizer's created_time (time.perf_counter in the front/API-server process: serving_base.py:149 monotonic_time ->
tokenizer_manager.py:3582 -> set_created_time) reached the scheduler through APIServerReqTimeStats.__getstate__, which carried
only disagg_mode / trace / diff_realtime_monotonic -- so c == 0.0 in formhp_pfgap._req_clock and recv_ms was "-" in every line.
created_time now rides in both __getstate__s (API server; DP controller second hop); Req.__init__ copies it with
SchedulerReqTimeStats.new_from_obj (schedule_batch.py:1798-1799). Clock note: perf_counter is read per-process, but this module
bridges the two processes over the carried wall-clock diff (time.time() - perf_counter()): __setstate__ re-bases every
"*time" value with convert_time_cross_thread, which makes the tokenizer stamp comparable to the scheduler's own stamps.
"""

from __future__ import annotations

import os
import pickle
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_pfgap as G  # noqa: E402
from flliper.srt.observability.req_time_stats import (  # noqa: E402
    APIServerReqTimeStats,
    DPControllerReqTimeStats,
    SchedulerReqTimeStats,
)
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _hop(stats):
    """The front -> scheduler wire hop: pickle bytes on one side, loads on the other (both IPC modes go through this)."""
    return pickle.loads(pickle.dumps(stats))


def _recv_ms(out: str) -> str:
    return dict(part.split("=", 1) for part in out.split())["recv_ms"]


def test_created_time_survives_the_hop_and_recv_ms_is_set():
    stats = APIServerReqTimeStats()
    stats.set_created_time(time.perf_counter())
    ts = SchedulerReqTimeStats.new_from_obj(_hop(stats))
    assert ts.created_time > 0.0
    ts.scheduler_recv_time = ts.created_time + 0.1  # the scheduler-side stamp, in the scheduler's clock domain
    req = types.SimpleNamespace(rid="r1", time_stats=ts)
    out = G._req_clock(req, time.perf_counter())
    recv = _recv_ms(out)
    assert recv != "-"
    assert abs(float(recv) - 100.0) < 0.5  # 0.1 s of recv, same-process pickling keeps the value exact


def test_dp_controller_second_hop_also_carries_created_time():
    stats = APIServerReqTimeStats()
    stats.set_created_time(time.perf_counter())
    dp = DPControllerReqTimeStats.new_from_obj(_hop(stats))
    dp = _hop(dp)
    ts = SchedulerReqTimeStats.new_from_obj(dp)
    assert ts.created_time > 0.0


def test_missing_created_time_stays_dash():
    stats = APIServerReqTimeStats()  # never stamped: the getstate must not invent a 0.0 start
    ts = SchedulerReqTimeStats.new_from_obj(_hop(stats))
    assert ts.created_time == 0.0
    ts.scheduler_recv_time = time.perf_counter()
    req = types.SimpleNamespace(rid="r2", time_stats=ts)
    assert _recv_ms(G._req_clock(req, time.perf_counter())) == "-"
