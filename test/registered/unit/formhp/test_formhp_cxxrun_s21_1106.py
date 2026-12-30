# SPDX-License-Identifier: Apache-2.0
"""cxx-dauerschleife-1106 §21 (230df: inside the RUN 2.4-3.1x fewer swap moves than on 230dc's tail path -- jobs of p50 4 moves, 15
rounds each; inversions_rule stuck at 550-830 vs 150-350; a RUN pause costs ~10 ms of card): (1) a COMMIT part at a RUN pause lands the
WHOLE staged job (bounded by one control record) instead of k x commit_lane_items -- the card waits at the pause anyway; (2) the RUN's
commit cadence follows the placement debt (``FLLIPER_FORMHP_SWAP_COMMIT_EVERY_RUN=auto``): k_debt while a repair window is open, the job
deferred pairs or inversions_rule >= INV_HI, k_conv once converged, linear in between; (3) FORMHP-SWAP-RUNCAD names k, the debt, the
pause's card wait and the moves per pause."""

from __future__ import annotations

import logging
import types

import pytest

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=10, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


def _pw():
    import test_formhp_bs1_postwait_1027 as pw

    return pw


def _sc():
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    return sc


def test_a_pause_part_takes_the_whole_job_up_to_one_record():
    d, _cpu, _reg = _pw()._bare(30)
    take, _mv, pos = d._select_part(d.job, everything=False)
    assert take == [0] and pos == 1  # the lane budget: one unit per part
    take, _mv, pos = d._select_part(d.job, everything=True, cell_cap=10)
    assert take == [0, 1, 2, 3, 4] and pos == 5  # 2 cells per pair program: 5 units fill a 10-cell record
    take, _mv, pos = d._select_part(d.job, everything=True, cell_cap=1024)
    assert len(take) == 30 and pos == 30


def test_commit_part_at_a_run_pause_asks_for_the_whole_job(monkeypatch):
    d, _cpu, _reg = _pw()._bare(30)
    d._prerow = None
    got = {}

    class Stop(Exception):
        pass

    def sel(job, everything, min_pos=None, rounds=1, cell_cap=None):
        got.update(everything=everything, cell_cap=cell_cap)
        raise Stop()

    d._select_part = sel
    d.control = types.SimpleNamespace(acked=lambda: True, layout=types.SimpleNamespace(max_cells=512))
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_RUN_PAUSE_WHOLE", raising=False)
    d._run_pause_commit = True
    with pytest.raises(Stop):
        d._commit_part()
    assert got == {"everything": True, "cell_cap": 512}
    d._run_pause_commit = False
    with pytest.raises(Stop):
        d._commit_part()
    assert got == {"everything": False, "cell_cap": None}  # outside a pause: the lane budget as before (no cell_cap keyword passed)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_RUN_PAUSE_WHOLE", "0")
    d._run_pause_commit = True
    with pytest.raises(Stop):
        d._commit_part()
    assert got == {"everything": False, "cell_cap": None}


def _deb(inv=None, deferred=0, urgent=False):
    d, _cpu, _reg = _pw()._bare(3)
    d.job.deferred = deferred
    d.urgent_now = lambda: urgent
    d.executor = types.SimpleNamespace(rule_inversions=lambda: inv, settings=types.SimpleNamespace(lfu=inv is not None))
    return d


@pytest.mark.parametrize("kw,k", [({"inv": 800}, 3), ({"inv": 600}, 3), ({"inv": 100}, 16), ({"inv": 300}, 16), ({"inv": 450}, 10),
                                  ({"inv": 100, "deferred": 200}, 3), ({"inv": 100, "deferred": 5}, 16),  # §24 review: deferred counts above one job's cap (96)
                                  ({"inv": 100, "urgent": True}, 3), ({}, 16)])
def test_the_run_cadence_follows_the_placement_debt(monkeypatch, kw, k):
    for v in ("FLLIPER_FORMHP_SWAP_COMMIT_EVERY_RUN", "FLLIPER_FORMHP_SWAP_RUN_K_DEBT", "FLLIPER_FORMHP_SWAP_RUN_K_CONV",
              "FLLIPER_FORMHP_SWAP_RUN_INV_LO", "FLLIPER_FORMHP_SWAP_RUN_INV_HI"):
        monkeypatch.delenv(v, raising=False)
    d = _deb(**kw)
    assert d._run_every() == k
    assert d._run_debt_last["k"] == k


def test_the_run_cadence_is_read_once_per_job_and_can_be_fixed(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_COMMIT_EVERY_RUN", raising=False)
    d = _deb(inv=800)
    assert d._run_every() == 3
    d.executor.rule_inversions = lambda: 0
    assert d._run_every() == 3  # cached on the job
    d.job = types.SimpleNamespace(**{k: v for k, v in vars(d.job).items() if k != "_run_every"})  # the next job (no cached k)
    assert d._run_every() == 16
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_COMMIT_EVERY_RUN", "5")
    assert d._run_every() == 5


def test_commit_due_inside_the_run_uses_the_debt_cadence(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_COMMIT_EVERY_RUN", raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_COMMIT_EVERY", "12")
    d = _deb(inv=800)  # debt: k = 3
    d.ticks, d._last_record_tick, d._replay_tick, d._run_cadence = 103, 100, False, True
    assert d._commit_due() and d._part_rounds() == 3
    d2 = _deb(inv=100)  # converged: k = 16
    d2.ticks, d2._last_record_tick, d2._replay_tick, d2._run_cadence = 103, 100, False, True
    assert not d2._commit_due()
    d2.ticks = 116
    assert d2._commit_due() and d2._part_rounds() == 16
    d2._run_cadence = False  # off the RUN: the classic cadence (12 on replay ticks, every boundary else)
    d2._replay_tick = True
    d2.ticks = 111
    assert not d2._commit_due()


def test_the_pause_boundary_marks_the_tick_and_names_the_cadence(caplog):
    from flliper.srt.speculative import formhp_df_run as dfr

    caplog.set_level(logging.INFO)
    st = dfr.DfRun.__new__(dfr.DfRun)
    st.counts, st._said, st.lag = {}, set(), 2
    seen = []

    class Sw:
        _run_commit_wanted = True
        _run_hold_commit = True
        _run_debt_last = {"k": 3, "inv": 812, "urgent": False, "deferred": 0}

        def tick(self):
            seen.append(self._run_pause_commit)
            self._last_commit_moves = 57

    sw = Sw()
    cur = types.SimpleNamespace(mapper_asked=False, swap=sw, swap_asked=True,
                                ent=types.SimpleNamespace(driver=types.SimpleNamespace(pause_ms=[9.0, 11.0, 10.0])))
    st.cur = cur
    st.boundary(None, 77)
    assert seen == [True] and sw._run_pause_commit is False and sw._run_hold_commit is True
    assert st._pause_moves == [57] and st.counts["run_boundary_commits"] == 1
    line = [m for m in caplog.messages if "FORMHP-SWAP-RUNCAD commits=1 " in m]
    assert line and "k=3" in line[0] and "inv=812" in line[0] and "pause_ms=10.0/" in line[0] and "moves_per_pause=57.0/57.0" in line[0]


def test_switches_are_on_by_default(monkeypatch):
    sc = _sc()
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_RUN_PAUSE_WHOLE", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_COMMIT_EVERY_RUN", raising=False)
    assert sc._run_pause_whole_on() is True
    d = _deb(inv=800)
    assert d._run_every() == 3  # auto
