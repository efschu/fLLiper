# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223: formhp_swallowed, and the places that use it."""
from __future__ import annotations

import json
import logging
import os
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pytest

from flliper.srt import formhp_swallowed as SW
from flliper.srt.layers.moe import formhp_promo as PM
from flliper.srt.layers.moe import formhp_swap_cascade as SC
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def said(monkeypatch, caplog):
    monkeypatch.setattr(SW, "COUNTS", {})
    monkeypatch.setattr(SW, "_SAID", {})
    caplog.set_level(logging.INFO)
    return lambda: [r.getMessage() for r in caplog.records if SW.MARK in r.getMessage()]


def _err(text="gone"):
    try:
        raise KeyError(text)
    except KeyError as exc:
        return exc


def test_every_error_is_counted_and_a_place_speaks_once_a_minute(monkeypatch, said):
    t = [1000.0]
    monkeypatch.setattr(SW, "time", NS(monotonic=lambda: t[0]))
    assert SW.text() == ""
    for i in range(500):
        assert SW.note("here", _err(), "nothing moves") == i + 1
        t[0] += 0.1
    (one,) = said()
    assert "where=here n=1 new=1 last=KeyError: 'gone' at test_formhp_swallowed_1223.py:" in one and " in _err -- nothing moves" in one
    SW.note("there", _err())
    assert len(said()) == 2                                               # another place does not wait for this one
    t[0] += 60
    SW.note("here", _err())
    assert "where=here n=501 new=500" in said()[-1] and len(said()) == 3
    assert SW.text() == " swallowed=here:501,there:1"
    assert SW.at(KeyError("never raised")) == "?"


def test_a_broken_scheduler_does_not_hide_that_the_prompt_state_is_not_read(said):
    class Sched:
        @property
        def running_batch(self):
            raise RuntimeError("no batch")

    ex = NS()
    SC.note_prompt_state(NS(executor=ex), Sched())
    assert SW.COUNTS == {"note_prompt_state": 1} and "RuntimeError: no batch" in said()[0] and "_prompt_state" not in ex.__dict__
    SC.note_prompt_state(NS(executor=ex), NS(running_batch=NS(reqs=[1, 2]), last_batch=None, chunked_req=None))
    assert ex._prompt_state == (False, 2) and SW.COUNTS == {"note_prompt_state": 1}


def test_an_idle_tick_that_fails_a_thousand_times_writes_one_line(monkeypatch, said):
    def idle(running):
        raise ValueError("torn plan")

    monkeypatch.setattr(SC, "_INSTALLED", NS(executor=NS(), idle_tick=idle, _nan_restart_due=None))
    monkeypatch.setitem(SC._EVENTS, "armed", False)
    s = NS(running_batch=None)
    assert all(SC.scheduler_idle_tick(s) is False for _ in range(1000))
    assert SW.COUNTS["scheduler_idle_tick"] == 1000 and len([x for x in said() if "where=scheduler_idle_tick" in x]) == 1
    assert "ValueError: torn plan" in said()[-1]
    monkeypatch.setattr(SC, "_INSTALLED", NS(executor=NS(), idle_tick=lambda running: (_ for _ in ()).throw(SC.FormhpCommitTorn("fatal")), _nan_restart_due=None))
    with pytest.raises(SC.FormhpCommitTorn):                              # what must stop the process still does
        SC.scheduler_idle_tick(s)


def test_a_measure_behind_a_prompt_that_breaks_is_named(said):
    ex = NS(prefill_windows=0, _prompt_state=(False, 1))
    PM.AfterPrompt.prompt(ex, 10.0)
    a = ex._after
    a.round(ex, NS(heat_peek=lambda: (_ for _ in ()).throw(OSError("the mirror is gone"))))
    assert SW.COUNTS == {"after_prompt": 1} and "OSError: the mirror is gone" in said()[0] and "_after" not in ex.__dict__


def test_a_drain_the_counters_cannot_take_is_named(said):
    ex = NS(L=2, E=4)
    PM.feed(ex, np.ones((2, 4)), 2, 4)                                    # (no tuner, no tables: nothing to feed)
    assert SW.COUNTS.get("promo_feed", 0) <= 1 and all("where=promo_feed" in x for x in said())
    ex._promo = NS(looks=None)
    PM.feed(ex, "no matrix", 2, 4)
    assert SW.COUNTS["promo_feed"] >= 1


def test_the_last_boots_heat_file_missing_is_normal_broken_is_not(tmp_path, said):
    L, E = 2, 4
    live = np.arange(1, 9, dtype=np.float64).reshape(L, E)
    p = tmp_path / "formhp-heat-live.json"
    p.write_text(json.dumps({str(l): live[l].tolist() for l in range(L)}))
    assert (SC.HeatRecorder(L, E, path="", prior_path=str(p)).prior == live).all() and not SW.COUNTS
    (tmp_path / SC.DECODE_FILE).write_text("{ half a file")
    r = SC.HeatRecorder(L, E, path="", prior_path=str(p))
    assert SW.COUNTS == {"decode_heat_file": 1} and (r.prior == live).all() and "whole heat of the last boot" in said()[0]


# -- real objects, by their own constructors (a boot died of an attribute only the real one lacked) ------------------------------------------------------------


@pytest.fixture
def world(monkeypatch):
    from test_formhp_xchg_batch_1223 import TG, World

    w = World(monkeypatch, seed=1)
    for _ in range(20):
        w.round(w.traffic(0))
    yield w
    TG.reset_for_tests()


def test_the_minutes_line_of_a_driver_carries_the_totals(world, monkeypatch):
    d = world.d
    a = d._commit_ev_fmt()
    assert a.startswith("ev1=") and "table_acks_wrong=0" in a and "swallowed" not in a
    SW.note("after_prompt", _err())
    assert d._commit_ev_fmt() == a + " swallowed=after_prompt:1"
    monkeypatch.setattr(d, "commit_ev_stats", None)
    assert d._commit_ev_fmt() == "- swallowed=after_prompt:1"


def test_the_idle_tick_runs_on_a_driver_and_a_schedulers_own_batches(world, monkeypatch):
    from flliper.srt.managers.schedule_batch import ScheduleBatch

    monkeypatch.setattr(SC, "_INSTALLED", world.d)
    monkeypatch.setitem(SC._EVENTS, "armed", False)
    s = NS(running_batch=ScheduleBatch(reqs=[], batch_is_full=False), last_batch=None, chunked_req=None, waiting_queue=[], result_queue=[], idle_sleeper=None)
    assert SC.scheduler_idle_tick(s) in (True, False)
    assert not SW.COUNTS, SW.COUNTS
    assert world.ex._prompt_state == (False, 0)


def test_the_measurements_start_rule_by_its_own_constructor(monkeypatch):
    monkeypatch.setenv(PM.RULE_ENV, "start")
    p = np.arange(1, 13, dtype=np.float64).reshape(2, 6)
    ex = NS(_heat_prior=p, tables=NS(tier_of=np.zeros((2, 6), int)))
    r = PM.rule_of(ex, PM.Counters(2, 6, 3))
    assert isinstance(r, PM.StartHeat) and r.consume_admitted() == 0 and np.allclose(r.looks.sum(1), 64.0 * 3) and (np.diff(r.looks, axis=1) > 0).all()
