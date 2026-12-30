# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-pf5l3e-1113 (B): the rows the place swap needs are booked for NATURAL stage episodes too, and the host extra is not asked for them twice.

Boot 6db857a49d (PF5L3d): NOT ONE ``ROWS-BOOK`` line in 10 episodes. Only the first FORCE_THREE_FIRST episodes were allowed to book (review point b), so every natural stage episode -- the ones with a
real gain: episode 8 (89 758 tokens, +43.5 %), episode 10 (95 069 tokens, +29.8 %) -- met the 5090's 27-29 MAPPED free rows against a need of >= 1240 ("episode=3 refused: place swap refused:
XferRefused ... the stages' dense weights (3776 MiB) need at least 1240 5090 expert rows ... the 5090 has 29 MAPPED free row(s)") or the household ("episodes 4 / 5 refused: booking refused: card 0:
household refused 5344 MiB (F5-1 net sizing off: state=in-use ..., room=8382 MiB, gave=False ...; room ceiling 12282 MiB ...; min 5344 MiB does not fit (covers 3628))").

  L1  ``rows_book_late``: the first room decision after a published STAGES plan that needs the place swap books the rows -- once; pf2a / 5090-only / V100-only plans never; one booking at a time;
      an episode the gate did not arm (a stand-in) never
  L2  ``rows_decision_open`` + the executor: a published stages plan waits (bounded, ROWS_LATE_WAIT_EVENTS forwards) for that decision before it is booked
  L3  the sweep keeps a published stages plan's rows and gives a guess that turned out pf2a back
  L4  every episode's begin says why its rows were not booked at the begin (``rows_book_why_not``), never silent
  H1  ``_net_rows``: the host extra is netted by the booked, MAPPED rows, capped by the rows the swap really takes; waits (bounded) while the map-up is in flight; unreadable = asked in full

MUTANTS (each scenario must fail on its own): booking twice, booking without a plan, no wait for the decision, no netting, netting by the booking instead of the swap's rows, the sweep releasing a published plan."""

from __future__ import annotations

import importlib.util
import logging
import os
import pathlib
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from test_formhp_pf2b_rowsbook_pf5l2_1113 import _env  # noqa: E402,F401  (the household fixture of the booking tests)
from test_formhp_pf2b_rowsorder_pf5l3b_1113 import _Rec, _unpatch_boss  # noqa: E402,F401

from flliper.srt import formhp_pf2b_exec as X  # noqa: E402
from flliper.srt import formhp_pf2b_gate as G  # noqa: E402
from flliper.srt import formhp_pf2b_swapbuild as SB  # noqa: E402
from flliper.srt import formhp_vram_haus as VH  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

SRT = pathlib.Path(G.__file__).parent
CAUGHT = (AssertionError, pytest.fail.Exception, AttributeError)
_N = [0]


def _mutant(fname, old, new, tag):
    path = SRT / fname
    src = path.read_text()
    assert src.count(old) == 1, (fname, old)
    _N[0] += 1
    name = f"_mutant_pf5l3e_{tag}_{_N[0]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(path), "exec"), m.__dict__)
    return m


@pytest.fixture(autouse=True)
def _clean():
    G._ROWS_LIVE.clear()
    yield
    G._ROWS_LIVE.clear()
    for k in ("pf2b_rows_release", "pf2b_rows_book", "pf2b_rows_state", "pf2b_rows_booked_mib"):
        VH.BOSS.__dict__.pop(k, None)


def _stage(card, layers=8):
    return types.SimpleNamespace(card=card, layers=layers, l0=0, l1=layers)


def _plan(*cards):
    return types.SimpleNamespace(verdict="stages", stages=[_stage(c) for c in cards])


def _ep(plan=None, armed=True):
    ep = G.Episode(25694, 0)
    ep.rows_late_armed = armed
    ep.plan = plan
    return ep


class _Boss:
    def __init__(self):
        self.calls = []

    def __call__(self, episode, mib, why=""):
        self.calls.append((int(episode), float(mib), why))
        return True, f"{mib:.0f} MiB"


def _boss():
    b = _Boss()
    VH.BOSS.pf2b_rows_book = b
    return b


# ---------------------------------------------------------------------------------------------------------------------------------------------- L1
def scenario_late(mod=G):
    b = _boss()
    assert mod.rows_book_late(_ep(None)) is False and not b.calls, "no plan published yet: nothing to book"
    assert mod.rows_book_late(_ep(_plan("5090"), armed=True)) is False and not b.calls, "a plan without a 3080 stage needs no place swap"
    assert mod.rows_book_late(_ep(_plan("3080a", "5090"), armed=False)) is False and not b.calls, "an episode the gate did not arm never books"
    ep = _ep(_plan("3080a", "3080b", "5090"))
    assert mod.rows_book_late(ep) is True and len(b.calls) == 1 and b.calls[0][1] == 4096.0
    assert ep.rows_kind == "late" and ep.rows_booked[0] is True and ep.rows_episode in mod._ROWS_LIVE
    assert mod.rows_book_late(ep) is False and len(b.calls) == 1, "booked ONCE per episode"
    ep2 = _ep(_plan("3080a", "5090"))
    assert mod.rows_book_late(ep2) is False and len(b.calls) == 1, "one booking at a time"
    assert getattr(ep2, "rows_late_tried", False) is True
    mod._ROWS_LIVE.clear()                                # the booking is gone from the list (released): the episode still asked only ONCE
    assert mod.rows_book_late(ep) is False and len(b.calls) == 1, "the once-guard of the episode itself"


def test_l1_the_first_room_decision_after_a_stages_plan_books_the_rows_once():
    scenario_late()


def test_mutant_l1_booking_without_the_once_guard_is_caught():
    mut = _mutant("formhp_pf2b_gate.py", '        if getattr(ep, "rows_episode", None) is not None or getattr(ep, "rows_late_tried", False):\n            return False', "        pass", "l1")
    with pytest.raises(CAUGHT):
        scenario_late(mut)


def test_mutant_l1_booking_for_a_plan_without_a_3080_stage_is_caught():
    mut = _mutant("formhp_pf2b_gate.py", "        return any(int(_R[s.card]) in (1, 2) and int(getattr(s, \"layers\", 1)) > 0 for s in getattr(plan, \"stages\", ()))", "        return True", "l1b")
    with pytest.raises(CAUGHT):
        scenario_late(mut)


# ---------------------------------------------------------------------------------------------------------------------------------------------- L2
def test_l2_a_published_stages_plan_waits_for_the_rows_decision_then_goes(monkeypatch):
    import test_formhp_pf2b_exec_1109 as T

    monkeypatch.setattr(T.RG, "plan_regions", lambda ms, segs, ho, **kw: types.SimpleNamespace(routes=T._all_routes(segs), regions={}))
    monkeypatch.setattr(T.BT, "fits", lambda rp, specs: None)
    monkeypatch.setattr(T.FC, "tier_map_digest", lambda m, prefer_host=False: b"fp000000")
    X.reset_for_tests()
    ex, ep, ctl, holder, finals, haus = T.make([("5090", 0, 4), ("3080a", 4, 8)], swap=T.FakeSwap())
    ep.rows_late_armed = True
    assert G.rows_decision_open(ep) is True
    for k in range(1, X.ROWS_LATE_WAIT_EVENTS + 1):
        ex.on_forward(T.MR, T.batch([8]))
        assert ex.run.phase == "plan" and f"{k}/{X.ROWS_LATE_WAIT_EVENTS}" in ex.run.wait_note, (k, ex.run.phase, ex.run.wait_note)
    ep.rows_late_tried = True                            # the room decision came (booked or refused): the episode is booked now
    ex.on_forward(T.MR, T.batch([8]))
    assert ex.run.phase != "plan" or ex.run.phase == "ended", ex.run.phase
    X.reset_for_tests()


def test_l2_the_wait_is_bounded_and_an_unarmed_episode_never_waits(monkeypatch):
    import test_formhp_pf2b_exec_1109 as T

    monkeypatch.setattr(T.RG, "plan_regions", lambda ms, segs, ho, **kw: types.SimpleNamespace(routes=T._all_routes(segs), regions={}))
    monkeypatch.setattr(T.BT, "fits", lambda rp, specs: None)
    monkeypatch.setattr(T.FC, "tier_map_digest", lambda m, prefer_host=False: b"fp000000")
    X.reset_for_tests()
    ex, ep, ctl, holder, finals, haus = T.make([("5090", 0, 4), ("3080a", 4, 8)], swap=T.FakeSwap())
    for _ in range(2):                                   # not armed (a stand-in episode)
        ex.on_forward(T.MR, T.batch([8]))
    assert ex.run.phase != "plan"
    ex2, ep2, *_ = T.make([("5090", 0, 4), ("3080a", 4, 8)], swap=T.FakeSwap())
    ep2.rows_late_armed = True
    for _ in range(X.ROWS_LATE_WAIT_EVENTS + 2):         # armed, the decision never comes: after the bound the episode is booked anyway
        ex2.on_forward(T.MR, T.batch([8]))
    assert ex2.run.rows_late_wait == X.ROWS_LATE_WAIT_EVENTS and ex2.run.phase != "plan"
    X.reset_for_tests()


def test_mutant_l2_no_wait_for_the_decision_is_caught(monkeypatch):
    mut = _mutant("formhp_pf2b_exec.py", "                if _wait_rows:\n", "                if False:\n", "l2")
    import test_formhp_pf2b_exec_1109 as T

    monkeypatch.setattr(T.RG, "plan_regions", lambda ms, segs, ho, **kw: types.SimpleNamespace(routes=T._all_routes(segs), regions={}))
    monkeypatch.setattr(T.BT, "fits", lambda rp, specs: None)
    monkeypatch.setattr(T.FC, "tier_map_digest", lambda m, prefer_host=False: b"fp000000")
    T.X = mut
    try:
        mut.reset_for_tests()
        ex, ep, *_ = T.make([("5090", 0, 4), ("3080a", 4, 8)], swap=T.FakeSwap())
        ep.rows_late_armed = True
        ex.on_forward(T.MR, T.batch([8]))
        with pytest.raises(CAUGHT):
            assert ex.run.phase == "plan" and "rows booking waits" in ex.run.wait_note
    finally:
        T.X = X


# ---------------------------------------------------------------------------------------------------------------------------------------------- L3
def scenario_sweep(mod=G):
    rec = _Rec([])
    VH.BOSS.pf2b_rows_release = rec
    kept = types.SimpleNamespace(rows_episode=1, plan_done=True, forced=None, ended=False, plan=_plan("3080a", "5090"))          # a published stages plan (late / natural): its rows stay
    guess = types.SimpleNamespace(rows_episode=2, plan_done=True, forced=None, ended=False, plan=None)                              # an early guess that turned out pf2a: back
    for e in (kept, guess):
        mod._ROWS_LIVE[e.rows_episode] = e
    mod.rows_sweep(current=kept)
    assert rec.calls == [2], rec.calls
    mod._ROWS_LIVE.clear()


def test_l3_the_sweep_keeps_a_published_plans_rows_and_gives_a_pf2a_guess_back():
    scenario_sweep()


def test_mutant_l3_the_sweep_releasing_a_published_plan_is_caught():
    mut = _mutant("formhp_pf2b_gate.py", 'and getattr(ep, "plan", None) is None and not getattr(ep, "forced", None)', "and not getattr(ep, 'forced', None)", "l3")
    with pytest.raises(CAUGHT):
        scenario_sweep(mut)


# ---------------------------------------------------------------------------------------------------------------------------------------------- L4
def test_l4_the_begin_says_why_it_did_not_book(monkeypatch):
    G.reset_for_tests()
    assert "forced" in G.rows_book_why_not(25694) or "booked late" in G.rows_book_why_not(25694) or G.early_slot_next(25694)
    G._FORCE["n"] = G.force_three_first()
    assert "booked late if its plan is stages" in G.rows_book_why_not(25694)
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_ROWS_BOOK", "0")
    assert "switch" in G.rows_book_why_not(25694)
    import inspect

    assert 'ROWS-BOOK episode begin (%d rows): not booked at the begin' in inspect.getsource(G.episode_begin)


# ---------------------------------------------------------------------------------------------------------------------------------------------- H1
def _run_obj(booked=True, rid=7):
    run = object.__new__(X.EpisodeRun)
    run.__dict__.update(ep=types.SimpleNamespace(rows_episode=rid if booked else None, rows_booked=(True, "4096 MiB") if booked else None), plan=_plan("3080a", "5090"), episode=4, rows_book_wait=0, wait_note="")
    return run


def _wire(state="mapped", booked_mib=4096.0, planned=3274.0):
    VH.BOSS.pf2b_rows_state = lambda: (state, "")
    VH.BOSS.pf2b_rows_booked_mib = lambda e: booked_mib
    SB.planned_rows_mib = (lambda plan, mr: planned)


@pytest.fixture
def _restore_sb():
    old = SB.planned_rows_mib
    yield
    SB.planned_rows_mib = old
    VH.BOSS.__dict__.pop("pf2b_rows_state", None)
    VH.BOSS.__dict__.pop("pf2b_rows_booked_mib", None)


def scenario_net(mod=X):
    run = _run_obj()
    _wire("mapped", 4096.0, 3274.0)
    ask, wait = mod.EpisodeRun._net_rows(run, 5344.0, None)
    assert wait is False and abs(ask - (5344.0 - 3274.0)) < 1e-6, (ask, wait)            # the swap's rows are paid by the booking: capped by what the swap takes
    _wire("mapped", 1000.0, 3274.0)
    assert mod.EpisodeRun._net_rows(_run_obj(), 5344.0, None) == (5344.0 - 1000.0, False)  # capped by the booking
    _wire("mapped", 4096.0, 3274.0)
    assert mod.EpisodeRun._net_rows(_run_obj(), 2000.0, None) == (0.0, False)              # never below 0
    _wire("mapped", 4096.0, None)
    assert mod.EpisodeRun._net_rows(_run_obj(), 5344.0, None) == (5344.0, False), "the swap's rows unknown: asked in full"
    _wire("mapped", 4096.0, 3274.0)
    assert mod.EpisodeRun._net_rows(_run_obj(booked=False), 5344.0, None) == (5344.0, False), "no booking: asked in full"
    _wire("none", 4096.0, 3274.0)
    assert mod.EpisodeRun._net_rows(_run_obj(), 5344.0, None) == (5344.0, False)
    _wire("pending", 4096.0, 3274.0)
    run = _run_obj()
    for k in range(1, mod.ROWS_WAIT_EVENTS + 1):
        assert mod.EpisodeRun._net_rows(run, 5344.0, None) == (5344.0, True) and f"{k}/{mod.ROWS_WAIT_EVENTS}" in run.wait_note
    assert mod.EpisodeRun._net_rows(run, 5344.0, None) == (5344.0, False), "the wait is bounded"


def test_h1_the_host_extra_is_netted_by_the_booked_mapped_rows_and_waits_while_they_map(_restore_sb):
    scenario_net()


def test_mutant_h1_no_netting_is_caught(_restore_sb):
    mut = _mutant("formhp_pf2b_exec.py", "            return float(host_extra) - net, False", "            return float(host_extra), False", "h1")
    with pytest.raises(CAUGHT):
        scenario_net(mut)


def test_mutant_h1_netting_by_the_booking_instead_of_the_swaps_rows_is_caught(_restore_sb):
    mut = _mutant("formhp_pf2b_exec.py", "            net = min(float(host_extra), mapped, float(planned))", "            net = min(float(host_extra), mapped)", "h1b")
    with pytest.raises(CAUGHT):
        scenario_net(mut)


def test_mutant_h1_no_wait_for_pending_rows_is_caught(_restore_sb):
    mut = _mutant("formhp_pf2b_exec.py", '            if st == "pending":\n                self.rows_book_wait += 1', '            if False:\n                self.rows_book_wait += 1', "h1c")
    with pytest.raises(CAUGHT):
        scenario_net(mut)
