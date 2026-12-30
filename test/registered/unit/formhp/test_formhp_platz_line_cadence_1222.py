# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222 (CPU only): beside the buffer-swap executor the placer computes for its LINE only -- once in FLLIPER_FORMHP_PLACER_LINE_S.

77940b7d7f (the agent load of 21.12., 100 min): events:86354 computed:86183, rechen_ms_p50 6.66 -- one full Soll per exchange commit, because every commit
changes the tier table (the same-input brake never held) -- and nothing read one of them (decide=plans:0, platz_park=asked:0). db629b87f7, decode windows
with the exchange running: formhp-placer_0 5.1 ms CPU a round, the scheduler thread waited 3.0 ms a round for the interpreter (0.08 without).
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import json
import re
import types

import numpy as np
import pytest

from flliper.srt.layers.moe import formhp_placer as PL

HOST, P1, P2, CPU = 0, 1, 2, 3
ST4 = (PL.Stage("5090", HOST, 0), PL.Stage("p0", P1, 1), PL.Stage("p1", P2, 2), PL.Stage("cpu", CPU, None))
LINE = "FLLIPER_FORMHP_PLACER_LINE_S"
HEAT = [100, 90, 80, 70, 30, 20, 50, 40]
TIER = [HOST, HOST, HOST, HOST, P1, P1, P2, P2]
ROWS = {HOST: 5, P1: 5, P2: 5}
BUFSWAP = types.SimpleNamespace(_bufswap=object())                    # CascadeSwapDriver with the buffer-swap executor
OLD = types.SimpleNamespace(_bufswap=None)                            # the pair planner / the ring: they read the result


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in ("FLLIPER_FORMHP_PLACER", LINE, "FLLIPER_FORMHP_PLACER_SAME_INPUT_S"):
        monkeypatch.delenv(k, raising=False)
    PL.reset_for_tests()
    yield
    PL.reset_for_tests()


def _snap(ep, events, swap):
    """Every commit changed the tier table: two experts trade places (the device's case the same-input brake cannot hold)."""
    tier = list(TIER)
    if swap % 2:
        tier[3], tier[6] = tier[6], tier[3]
    return PL.Snapshot(epoch=ep, mode="decode", heat=np.asarray([HEAT], np.float64), tier_of=np.asarray([tier]), stages=ST4,
                       rows={t: np.full(1, v, np.int64) for t, v in ROWS.items()}, lent=np.zeros(1, np.int64), inflight={}, events=events)


class _Rig:
    def __init__(self, monkeypatch):
        self.now, self.snaps = 1000.0, 0
        self.pl = PL.Placer()
        self.pl.sync, self.pl.keep_lines = True, 64
        monkeypatch.setattr(PL.time, "monotonic", lambda: self.now)

    def commits(self, drv, n, every=0.02):
        def mk(_d, ep, ev):
            self.snaps += 1
            return _snap(ep, ev, self.snaps)

        for _ in range(n):
            self.now += every
            self.pl.note_event("commit")
            self.pl.step(drv, mk)


@pytest.fixture
def rig(monkeypatch):
    return _Rig(monkeypatch)


def test_beside_the_buffer_swap_a_minute_of_commits_is_one_computation(rig):
    rig.commits(BUFSWAP, 2500)                                        # 50 s, a commit every 20 ms
    c = rig.pl.counters
    assert c["computed"] == 1 and len(rig.pl.lines) == 1 and rig.snaps == 1 and c["skipped_line_only"] == 2499
    rig.commits(BUFSWAP, 600)                                         # the minute is over: one more line, it carries every event since the last
    assert c["computed"] == 2 and len(rig.pl.lines) == 2 and rig.snaps == 2
    n = int(re.search(r"ereignis=commitx(\d+) ", rig.pl.lines[1]).group(1))
    assert abs(n - 3000) <= 1 and f"line_only={c['skipped_line_only']}" in rig.pl.summary_text() and c["skipped_line_only"] == 3100 - 2


def test_a_driver_whose_planner_reads_the_result_still_computes_at_every_commit(rig):
    rig.commits(OLD, 50)
    assert rig.pl.counters["computed"] == 50 and rig.pl.counters["skipped_line_only"] == 0
    assert PL.line_only_s(OLD) == 0.0 and PL.line_only_s(BUFSWAP) == 60.0


def test_a_result_discarded_as_stale_does_not_wait_a_whole_cadence(rig, monkeypatch):
    orig, bumps = PL.solve, []

    def solve(s):
        if not bumps:
            bumps.append(1)
            rig.pl.note_event("commit")                               # a commit lands while the worker computes: the result is stale, discarded
        return orig(s)

    monkeypatch.setattr(PL, "solve", solve)
    rig.commits(BUFSWAP, 1)
    assert rig.pl.counters["stale"] == 1 and not rig.pl.lines
    rig.commits(BUFSWAP, 1)                                           # the next boundary asks again at once
    assert len(rig.pl.lines) == 1


def test_mutant_without_the_cadence_every_commit_computes_a_full_soll_nobody_reads(rig, monkeypatch):
    """MUTANT (the placer before nemochonk-1222, FLLIPER_FORMHP_PLACER_LINE_S=0): 500 commits, 500 computations -- the same-input brake holds none of them."""
    monkeypatch.setenv(LINE, "0")
    rig.commits(BUFSWAP, 500)
    assert rig.pl.counters["computed"] == 500 and rig.pl.counters["skipped_same_input"] == 0


def test_the_cadence_rides_the_runtime_switch_file(monkeypatch, tmp_path):
    """A/B in one boot: the file sets the cadence to 0 (a computation per commit), removing the entry gives the boot's value back."""
    from flliper.srt import formhp_pf2b_switches as SW

    f = tmp_path / "pf2b-switches.json"
    monkeypatch.setenv(SW.FILE_ENV, str(f))
    monkeypatch.setitem(SW._ST, "sig", None)
    monkeypatch.setitem(SW._ST, "boot", {})
    monkeypatch.setitem(SW._ST, "set", {})
    f.write_text(json.dumps({LINE: "0", "label": "A"}))
    SW.apply("test")
    assert PL.line_only_s(BUFSWAP) == 0.0
    f.write_text(json.dumps({"label": "B, the boot's value"}))
    SW.apply("test")
    assert PL.line_only_s(BUFSWAP) == 60.0
