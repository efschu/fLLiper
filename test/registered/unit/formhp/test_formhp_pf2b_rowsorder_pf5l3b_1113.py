# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-pf5l3b-1113: the five points of the review of PF5L3 (8b0f370bd9, verdict /tmp/boot_urteil_PF5L3.txt).

  O1  BLOCKER: the rows an episode booked above the plan (ROWS-BOOK) go back only AFTER its place swap wrote the moved experts back to their original 3080 slots, committed the moved-back cells
      and gave the host rows back (formhp_pf2b_xfer.py:21-22; PlaceSwap.release_host_rows) -- ``shrink_ceiling`` unmaps exactly the rows above the lowered ceiling (kv_elastic:5404-5411) = the rows that hold
      the moved experts: Xid / wrong weights. Enforced here with a fake device that logs every op: restore < commit-back < release_host_rows < rows release; the gate's episode end (and the executor's
      ``_line``) before that only DEFER (``ep.rows_release_due``); the swap's own return callback does it.
  O2  nothing else steps an ending swap (formhp_construct never attaches ``_pf2b_swap`` to the cascade): the executor lists it (``_ENDING_SWAPS``) and steps it at the cascade's record site (``tick("ack")``), not at
      an arbitrary host forward; ``closing_due`` is True while one is listed
  O3  (a) a non-RuntimeError out of ``grow_ceiling`` does not leave the fill hold (``ex._pf2b_rows``) set for ever
  O4  (b) a rows booking belongs to an episode that WILL take an early forced slot (``early_slot_next``); a booking whose planning ended without a forced slot, or whose episode is gone (an aborted request: the
      executor's per-forward ``rows_sweep``, review (c)), goes back -- deferred while a swap still holds experts on the rows
  O5  (d)/(e) live in test_formhp_pf2b_bootvram_pf5l3_1113.py (graph pool in the boot-capture need; the seed OOM step bound to the card NAME)

MUTANTS (each scenario must fail on its own): release before the swap returned, the ending swap never stepped, the exception path leaving the hold, a booking without the early-slot condition, the sweep ignoring
an unforced plan."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_pf2b_xfer_1108 as X108  # noqa: E402
from test_formhp_pf2b_rowsbook_pf5l2_1113 import F2, _acct, _env  # noqa: E402,F401  (the autouse household fixture of the booking tests)

from flliper.srt import formhp_pf2b_exec as EX  # noqa: E402
from flliper.srt import formhp_pf2b_gate as G  # noqa: E402
from flliper.srt import formhp_pf2b_xfer as X  # noqa: E402
from flliper.srt import formhp_vram_haus as VH  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

SRT = pathlib.Path(G.__file__).parent
CAUGHT = (AssertionError, pytest.fail.Exception, AttributeError)
_N = [0]


def _mutant(fname: str, old: str, new: str, tag: str):
    path = SRT / fname
    src = path.read_text()
    assert src.count(old) == 1, (fname, old)
    _N[0] += 1
    name = f"_mutant_pf5l3b_{tag}_{_N[0]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(path), "exec"), m.__dict__)
    return m


@pytest.fixture(autouse=True)
def _unpatch_boss():
    yield
    for k in ("pf2b_rows_release", "pf2b_rows_book", "pf2b_rows_state", "pf2b_rows_booked_mib"):
        VH.BOSS.__dict__.pop(k, None)


class _Rec:
    """The household's release, recorded into the fake device's op log (the order is the test)."""

    def __init__(self, log):
        self.log, self.calls = log, []

    def __call__(self, episode, why="x"):
        self.calls.append(int(episode))
        self.log.append("ROWS_RELEASE")
        return 0.0


def _swap():
    arenas, heat, mem, cells, fields = X108._setup()
    need = {1: [("a/w", 150), ("a/b", 20), ("c/w", 64)], 2: [("d/w", 90)]}
    plan = X.plan_xfer(arenas, heat, need, {l: list(range(100, 110)) for l in range(X108.L)}, host_tier=X108.HOST, align=16)
    ops = X108.FakeOps(mem, cells, fields)
    src = {k: torch.full((n,), (hash(k) % 200) + 3, dtype=torch.uint8) for c in need for k, n in need[c]}
    sw = X.PlaceSwap(plan, ops)
    sw.begin(src)
    assert sw.ready
    return sw, ops


def _wire(gate, rec_target=None):
    sw, ops = _swap()
    rec = _Rec(ops.log)
    VH.BOSS.pf2b_rows_release = rec                       # instance attribute: the singleton's method replaced for this test (reset by VH.reset_for_tests in the fixture)
    ep = types.SimpleNamespace(rows_episode=7, rows_swap=sw, forced={"n": 1})
    sw.on_returned = lambda: gate.rows_release(ep, force=True)
    return sw, ops, rec, ep


# ---------------------------------------------------------------------------------------------------------------------------------------------- O1
def scenario_order(gate=G):
    sw, ops, rec, ep = _wire(gate)
    # the episode ends (the gate's episode_end / the executor's _line): the swap still holds experts on the booked rows -> only deferred
    assert gate.rows_release(ep) is False and rec.calls == [] and ep.rows_release_due is True, (rec.calls, getattr(ep, "rows_release_due", None))
    sw.request_end()
    ops.slow = 4                                           # the copies finish over several boundaries
    steps = 0
    while sw.state != "idle" and steps < 64:
        sw.step()
        steps += 1
        if sw.state != "idle":
            assert rec.calls == [], f"rows released in swap state {sw.state!r} (log {ops.log})"
    assert sw.state == "idle" and rec.calls == [7], (sw.state, rec.calls)
    i = {k: ops.log.index(k) for k in ("restore", "release", "ROWS_RELEASE")}
    assert i["restore"] < i["release"] < i["ROWS_RELEASE"], ops.log
    last_commit = max(n for n, k in enumerate(ops.log) if k == "commit")
    assert last_commit < i["release"] < i["ROWS_RELEASE"], ops.log      # the moved-back cells are committed before the host rows go
    gate.rows_release(ep)                                  # idempotent: the household's own release is idempotent, the gate does not touch a second swap
    return ops.log


def test_o1_rows_go_back_only_after_the_swap_wrote_the_experts_back_and_gave_the_host_rows_back():
    log = scenario_order()
    assert log.count("ROWS_RELEASE") >= 1


def test_mutant_o1_a_release_before_the_swap_returned_is_caught():
    mut = _mutant("formhp_pf2b_gate.py", '        if sw is not None and getattr(sw, "state", "idle") != "idle":', "        if False:", "o1")
    with pytest.raises(CAUGHT):
        scenario_order(mut)


def test_control_o1_an_unchanged_reload_passes():
    old = '        if sw is not None and getattr(sw, "state", "idle") != "idle":'
    scenario_order(_mutant("formhp_pf2b_gate.py", old, old, "o1c"))


def test_o1_without_a_swap_the_release_is_immediate():
    VH.BOSS.pf2b_rows_release = rec = _Rec([])
    ep = types.SimpleNamespace(rows_episode=3)             # the build refused (RowsPending / XferRefused): nothing sits on the rows
    assert G.rows_release(ep) is True and rec.calls == [3]


def test_o1_the_executors_swap_end_and_line_use_the_deferring_release():
    src = (SRT / "formhp_pf2b_exec.py").read_text()
    assert '_gt0.rows_release(getattr(run, "ep", None))' in src                       # no force=True there
    assert "self.swap.on_returned = lambda ep=self.ep: _gt1.rows_release(ep, force=True)" in src
    assert "self.ep.rows_swap = self.swap" in src


# ---------------------------------------------------------------------------------------------------------------------------------------------- O2
def _ex():
    ex = object.__new__(EX.HostPassExecutor)
    ex.closing = []
    return ex


def scenario_ending_swap_is_stepped(mod=EX):
    sw, ops, rec, ep = _wire(G)
    sw.request_end()
    mod._ENDING_SWAPS.clear()
    mod._ENDING_SWAPS.append(mod._EndingSwap(sw, None, 1))      # pf5l3c: the executor lists a guard; a guard without a driver is stepped at tick("ack")
    ex = _ex()
    mod._EX["ex"] = ex
    try:
        ex.tick("tick")                                    # an arbitrary host forward does not step a swap's commits
        assert sw.state != "idle" and "restore" not in ops.log, ops.log
        assert mod.closing_due() is True
        ops.slow = 3
        for _ in range(64):
            ex.tick("ack")                                 # the cascade's record site after an ack
            if sw.state == "idle":
                break
        assert sw.state == "idle" and rec.calls == [7] and not mod._ENDING_SWAPS, (sw.state, rec.calls, mod._ENDING_SWAPS)
        assert mod.closing_due() is False
    finally:
        mod._EX["ex"] = None
        mod._ENDING_SWAPS.clear()


def test_o2_an_ending_swap_is_stepped_at_the_cascades_record_site_until_idle():
    scenario_ending_swap_is_stepped()


def test_mutant_o2_an_ending_swap_never_stepped_is_caught():
    mut = _mutant("formhp_pf2b_exec.py", '            if g.driver is None and src == "ack" and not g.stuck:', "            if False:", "o2")
    with pytest.raises(CAUGHT):
        scenario_ending_swap_is_stepped(mut)


def test_o2_a_swap_end_lists_the_swap():
    EX._ENDING_SWAPS.clear()
    sw, ops = _swap()
    run = object.__new__(EX.EpisodeRun)
    run.swap, run.swap_ended, run.swap_end_due, run.episode = sw, False, False, 1
    run.env = types.SimpleNamespace(cascade=None)
    ops.busy = "an ack is out"                              # the end's first step waits for the record's ack: the swap is not idle after it
    run._swap_end()
    assert sw.state != "idle" and [g.swap for g in EX._ENDING_SWAPS] == [sw]
    EX._ENDING_SWAPS.clear()


# ---------------------------------------------------------------------------------------------------------------------------------------------- O3
class _Boom(F2.FakeCeiling):
    def grow_ceiling(self, want):
        raise ValueError("a non-RuntimeError out of the map-up (kv_elastic:5370-5374 re-raises it)")


def scenario_exception_clears_the_hold(vh=VH):
    b = vh.BOSS
    _acct(900.0)
    ex = b.surplus_exec = _Boom(k_max=160)
    b.surplus_probe = F2.probe(6000.0)
    ok, note = b.pf2b_rows_book(9, 4096.0, why="forced")
    assert ok is False, note
    assert getattr(ex, "_pf2b_rows", None) is None, "the fill hold stayed set after the exception: it would never be cleared (no booking entry, no release)"
    assert 9 not in b._pf2b_rows


def test_o3_an_exception_out_of_the_map_up_does_not_leave_the_fill_hold():
    scenario_exception_clears_the_hold()


def test_mutant_o3_the_exception_path_leaving_the_hold_is_caught():
    mut = _mutant("formhp_vram_haus.py", "        except BaseException:\n            # pf5l3b-1113 (review (a))", "        except KeyboardInterrupt:\n            # pf5l3b-1113 (review (a))", "o3")
    b = mut.BOSS if hasattr(mut, "BOSS") else None
    assert b is not None
    # the mutant module has its own household singleton: wire it the same way
    h = mut.arm(0, 32607.0)
    h.measure(free_mib=900.0, src={"frei": "test"})
    ex = b.surplus_exec = _Boom(k_max=160)
    b.surplus_probe = F2.probe(6000.0)
    b.pf2b_rows_book(9, 4096.0, why="forced")
    with pytest.raises(CAUGHT):
        assert getattr(ex, "_pf2b_rows", None) is None


# ---------------------------------------------------------------------------------------------------------------------------------------------- O4
def test_o4_only_an_episode_that_takes_an_early_forced_slot_books(monkeypatch):
    G.reset_for_tests()
    assert G.early_slot_next(100_000) is True and G.rows_book_mib(100_000) == 4096.0
    assert G.early_slot_next(4000) is False                                        # too short for a slot
    G._FORCE["n"] = G.force_three_first()                                          # the early slots are used up: the next forced episode is planned late (_maybe_force, natural verdict) -- not covered
    assert G.early_slot_next(100_000) is False and G.rows_book_mib(100_000) == 0.0
    G.reset_for_tests()
    monkeypatch.setenv(G.FORCE_EARLY_ENV, "0")
    assert G.early_slot_next(100_000) is False
    monkeypatch.delenv(G.FORCE_EARLY_ENV)
    monkeypatch.setenv(G.FORCE_CARDS_ENV, "5090,v100a")                            # a V100 in the forced set: no early plan
    assert G.early_slot_next(100_000) is False
    monkeypatch.setenv(G.FORCE_CARDS_ENV, "5090,3080a,3080b")
    assert G.early_slot_next(100_000) is True


def test_mutant_o4_a_booking_without_the_early_slot_condition_is_caught():
    mut = _mutant("formhp_pf2b_gate.py", "    if n_next > force_three_first():\n        return False\n    raw =", "    raw =", "o4")
    mut.reset_for_tests()
    mut._FORCE["n"] = mut.force_three_first()
    with pytest.raises(CAUGHT):
        assert mut.early_slot_next(100_000) is False


def _sweep_once(gate, eps, current):
    VH.BOSS.pf2b_rows_release = rec = _Rec([])
    gate._ROWS_LIVE.clear()
    for e in eps:
        gate._ROWS_LIVE[e.rows_episode] = e
    gate.rows_sweep(current=current)
    gate._ROWS_LIVE.clear()
    return sorted(rec.calls)


def scenario_sweep(gate=G):
    forced = types.SimpleNamespace(rows_episode=1, plan_done=True, forced={"n": 1}, ended=False)
    unforced = types.SimpleNamespace(rows_episode=2, plan_done=True, forced=None, ended=False)
    planning = types.SimpleNamespace(rows_episode=3, plan_done=False, forced=None, ended=False)
    assert _sweep_once(gate, [forced], forced) == [], "a live forced episode keeps its rows"
    assert _sweep_once(gate, [planning], planning) == [], "an episode still planning keeps its rows"
    assert _sweep_once(gate, [unforced], unforced) == [2], "planning finished without a forced slot: the booking was a guess, it goes back"
    assert _sweep_once(gate, [forced], None) == [1], "the episode is gone (an aborted request: the next forward has no episode): back"
    ended = types.SimpleNamespace(rows_episode=4, plan_done=True, forced={"n": 1}, ended=True)
    assert _sweep_once(gate, [ended], ended) == [4]
    # a swap still holding experts on the rows defers the sweep's release
    VH.BOSS.pf2b_rows_release = rec2 = _Rec([])
    sw, ops = _swap()
    held = types.SimpleNamespace(rows_episode=5, plan_done=True, forced={"n": 2}, ended=True, rows_swap=sw)
    gate._ROWS_LIVE.clear()
    gate._ROWS_LIVE[5] = held
    gate.rows_sweep(current=None)
    assert rec2.calls == [] and held.rows_release_due is True, rec2.calls
    gate._ROWS_LIVE.clear()


def test_o4_the_sweep_gives_back_unforced_and_orphaned_bookings_but_defers_for_a_swap():
    scenario_sweep()


def test_mutant_o4_a_sweep_ignoring_an_unforced_plan_is_caught():
    mut = _mutant("formhp_pf2b_gate.py", '        unforced = bool(getattr(ep, "plan_done", False)) and getattr(ep, "plan", None) is None and not getattr(ep, "forced", None)', "        unforced = False", "o4s")
    with pytest.raises(CAUGHT):
        scenario_sweep(mut)


def test_o4_the_executor_sweeps_at_every_forward():
    src = (SRT / "formhp_pf2b_exec.py").read_text()
    i = src.index("    def _on_forward(self")
    assert "_gt2.rows_sweep(ep)" in src[i:i + 1500]
