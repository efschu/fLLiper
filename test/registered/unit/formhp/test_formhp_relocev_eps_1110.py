# SPDX-License-Identifier: Apache-2.0
"""formhp-relocev eps-1110 (Schritt S0 follow-up): the gate SUMS hide how many separate hold EPISODES they were -- one job can stand on the RUN pause twice
(LAND pause, flip pause). Pinned (CPU only, scripted driver, the REAL ``wrap_advance`` tracer):

  * an episode is a run of consecutive booked intervals with the SAME gate cause; an interval of another cause (event wait ``staged`` / ``ack_*``, ``other``) ends it;
  * the line gains, behind every real gate token and BEFORE ``fence:``, one token ``eps_<g>:<count>/<longest ms>`` -- every previous token keeps its place;
  * ``gate_other`` gets NO eps token; a job without gates gets no eps token at all;
  * the old sums stay byte-identical: ``gates`` / ``waits`` / ``mode_s`` are unchanged by the eps accounting (the one-episode case proves sum == longest);
  * the ``rec`` gains ``gate_eps`` = {gate: [count, longest s]} and nothing else changes.

One file, plain pytest, never -n.
"""

from __future__ import annotations

import logging
import os
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt.layers.moe import formhp_control as fc  # noqa: E402
from flliper.srt.layers.moe import formhp_reloc_ev as rev  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class _Job:
    def __init__(self, jid=1, moves=3, ring=True):
        self.id, self.ring = jid, ring
        self.room = None
        self.moves = [(0, i, 0, 0, 1, 0) for i in range(moves)]
        self.programs = []
        self.t_plan = time.monotonic()
        self.commit_pos = 0
        self.land_sent = False
        self.prepared = False


class _Driver:
    """The attributes the tracer reads; ``_advance`` is a script wrapped by the REAL tracer (same shape as test_formhp_relocev_s0_1109)."""

    IDLE, STAGING_DOWN, STAGING_UP, PREPARED, COMMITTING = "idle", "staging_down", "staging_up", "prepared", "committing"

    def __init__(self, script):
        self.state = self.IDLE
        self.job = None
        self.jobs_done = 0
        self.records_sent = 0
        self.skips = {"publish_busy": 0, "bg_busy": 0, "commit_cadence": 0, "run_hold": 0}
        self.control = types.SimpleNamespace(n_sent=0, last_kind=fc.KIND_COMMIT, _rung_n=-1, t_sent=0.0, _rev_ack={})
        self._idle = True
        self._run_tick = False
        self.commit_ev_stats = {"fence_ms": 0.0}
        self.script = list(script)
        self.room_now = lambda: False
        self.__dict__["_advance"] = rev.wrap_advance(lambda d: d.script.pop(0)(d))

    def step(self):
        self.__dict__["_advance"](self)


@pytest.fixture(autouse=True)
def _clean():
    rev.set_on(True)
    rev._CFG["said"] = True
    rev._PLAN.update(submit=0.0, ready=0.0)
    yield
    rev.reset_for_tests()


def _lines(caplog):
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith(rev.MARK + " job=")]


def _field(line, name):
    for tok in line.split():
        if tok.startswith(name + "="):
            return tok[len(name) + 1:]
    raise AssertionError(f"{name} not in {line}")


def _parts(caplog):
    (line,) = _lines(caplog)
    return line, [p for p in _field(line, "waits").split(",")]


def _born(job):
    def born(d):
        d.job, d.state = job, d.COMMITTING
        rev.begin_job(d, job)

    return born


def _commit(job):
    def commit(d):
        d.jobs_done += 1
        rev.end_job(d, job, time.monotonic() - job.t_plan)
        d.job, d.state = None, d.IDLE

    return commit


def _hold(d):
    d.skips["run_hold"] = d.skips.get("run_hold", 0) + 1      # the step ends on the RUN pause -> the next interval belongs to gate_run_hold


def _ack_land(d):
    d.control.n_sent, d.control.last_kind, d.control.t_sent = 1, fc.KIND_LAND, time.monotonic()
    d.records_sent += 1                                        # not rung in yet -> the next interval waits on the LAND ack


def _eps_token(parts, gate):
    hits = [p for p in parts if p.startswith(f"eps_{gate}:")]
    assert len(hits) == 1, parts
    n, mx = hits[0].split(":", 1)[1].split("/")
    return int(n), float(mx)


def test_two_run_hold_episodes_split_by_an_ack_land_count_two(caplog):
    """The job stands on the RUN pause, an ack_land wait interrupts, the pause holds again -> eps_run_hold:2/<longest>, the sums unchanged."""
    caplog.set_level(logging.INFO, logger=rev.logger.name)
    job = _Job(7)
    d = _Driver([_born(job), _hold, _hold, _ack_land, _hold, _commit(job)])
    for s in (0.01, 0.03, 0.02, 0.02, 0.06, 0.0):
        d.step()
        if s:
            time.sleep(s)
    line, parts = _parts(caplog)
    assert any(p.startswith("gate_run_hold:") for p in parts) and any(p.startswith("ack_land:") for p in parts), parts
    n, mx = _eps_token(parts, "run_hold")
    assert n == 2, parts                                       # two separate holds: the episode logic, not the sum
    assert 55 <= mx <= 130, parts                             # the LONGEST episode (the 60 ms one), not the ~110 ms sum
    g = float([p for p in parts if p.startswith("gate_run_hold:")][0].split(":")[1])
    assert g > mx, parts                                       # the old sum still covers BOTH episodes
    gi = max(i for i, p in enumerate(parts) if p.startswith("gate_"))
    ei = next(i for i, p in enumerate(parts) if p.startswith("eps_"))
    fi = next(i for i, p in enumerate(parts) if p.startswith("fence:"))
    assert gi < ei < fi, parts                                 # eps tokens: behind the gates, before fence
    rec = list(d._rev.done)[0]
    assert rec["gate_eps"]["run_hold"][0] == 2
    assert rec["gate_eps"]["run_hold"][1] == pytest.approx(mx / 1e3, abs=0.01)     # the rec keeps seconds
    assert rec["gates"]["run_hold"] == pytest.approx(g / 1e3, abs=0.01)             # the old gates dict unchanged


def test_three_consecutive_run_hold_intervals_are_one_episode_whose_max_is_the_sum(caplog):
    caplog.set_level(logging.INFO, logger=rev.logger.name)
    job = _Job(8)
    d = _Driver([_born(job), _hold, _hold, _hold, _commit(job)])
    for s in (0.01, 0.02, 0.03, 0.04, 0.0):
        d.step()
        if s:
            time.sleep(s)
    line, parts = _parts(caplog)
    n, mx = _eps_token(parts, "run_hold")
    assert n == 1, parts                                       # consecutive intervals with the SAME gate cause = ONE episode
    assert 85 <= mx <= 160, parts                              # its length = 20 + 30 + 40 ms (+ the commit's tail)
    g = float([p for p in parts if p.startswith("gate_run_hold:")][0].split(":")[1])
    assert g == pytest.approx(mx, abs=20.0), parts              # one episode: the old sum == the longest == the whole hold (the sums unchanged)
    assert not [p for p in parts if p.startswith("eps_lendack")], parts


def test_the_gate_sum_is_the_old_sum_of_all_intervals(caplog):
    """The eps accounting must not move the sums: gates[g] is still the sum of EVERY interval that ended on g (here: both episodes of test a's shape)."""
    caplog.set_level(logging.INFO, logger=rev.logger.name)
    job = _Job(9)
    d = _Driver([_born(job), _hold, _ack_land, _hold, _commit(job)])
    for s in (0.01, 0.03, 0.02, 0.05, 0.0):
        d.step()
        if s:
            time.sleep(s)
    line, parts = _parts(caplog)
    n, mx = _eps_token(parts, "run_hold")
    assert n == 2, parts
    g = float([p for p in parts if p.startswith("gate_run_hold:")][0].split(":")[1])
    assert 70 <= g <= 150, parts                               # 30 + 50 ms of held intervals, summed over BOTH episodes (the old account)
    assert mx <= g + 5, parts                                  # max <= sum
    assert g - mx >= 20, parts                                 # the sum holds what the second episode alone does not show


def test_a_job_without_gates_and_the_other_bucket_get_no_eps_token(caplog):
    caplog.set_level(logging.INFO, logger=rev.logger.name)
    job = _Job(10)
    d = _Driver([_born(job), _commit(job)])                    # born -> commit: the only interval ends on ``other``, no gate ever holds
    d.step()
    time.sleep(0.02)
    d.step()
    line, parts = _parts(caplog)
    assert any(p.startswith("gate_other:") for p in parts), parts
    assert not [p for p in parts if p.startswith("eps_")], parts    # gate_other gets no eps token; no other gate exists in this job
    assert "eps_" not in line, line
    rec = list(d._rev.done)[0]
    assert rec["gate_eps"] == {} and rec["gates"].get("other", 0.0) > 0.0
