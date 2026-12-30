# SPDX-License-Identifier: Apache-2.0
"""(376) formhp-fillrest-1129: the hand-back's fill takes EVERY free 5090 row when no refill of the cascade is ever planned (CPU only, plain pytest, never -n).

THE METAL (boot ..._1b794ae832_1129_205834.D.log, image Z1E19, chain g25zr38k). A 126k request: "FORMHP-LEND-VICTIMS why=stage victims=1392
partner=0 ... cpu=1392", then three room lends (720 + 1152 + 287 victims), the PF2b episode, and at its end "FORMHP-ROOM-HANDBACK GATE ok why=back ...
lent_back=2159/2159" with, one second later, "FORMHP-PLATZ ... 0:5090[... ist=3763 soll=5299 d=+1536] ... cpu[ist=1434 soll=0 d=-1434]": 1434 experts on the CPU
tier beside 1536 FREE rows of the 5090. The continuous exchange filled them over the next 14 s ("ist=5203 soll=5203"); the decode windows of that time:
"FORMHP-TIER-HITS ... lookups=367680 host=196857 ... cpu=2208" (54 % / 0.6 %), "lookups=295680 host=134120 ... cpu=10588" (45 % / 3.6 %).

WHY. ``HostKvElastic.fill_free`` restores only the lend ledger's victims inside an open return while ``CascadeSwapDriver.refill_owns_free_rows`` says the cascade's
refill takes the rest -- and that refill is planned by ``_plan_room_v100`` and taken by ``_aux_step``, neither of which runs under the buffer-swap executor
(formhp-buffer-swap-1119 S5c; ``room_planner_live``). The victims of the STAGE grow are in no ledger: nobody brought them back.

Pinned here:
  * the driver: a refill that no planner plans owns no row, computes nothing (``_refill_kick``), and names the executor's buffer row as the rows the fill's rest
    leaves free (``fill_rest_keep_rows``); with a planner (the old cascade) and with the switch off everything is as before;
  * the fill (REAL HostKvElastic, the world of test_formhp_handback_gate_1107): the wall -- an owner that never plans leaves a CPU expert beside a free row; with
    (376) the ledger's victims come first, then the hottest other CPU experts, one row per layer stays free for the executor; a driver without the question keeps
    no row; the line names the count.

Fremdprojekte: none taken -- the rule "the lent set first, then the hottest" is this tree's own ``plan_layer_restore`` (Basalt generate.cpp "refill the lent slots"
is its source, MIT); the change is who is asked before a row is left to a planner."""
from __future__ import annotations

import concurrent.futures
import importlib.util
import logging
import os
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt.layers.moe import formhp_buffer_swap as BS  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_fillrest_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GT = _sibling("test_formhp_handback_gate_1107")      # _lent_world: 2 layers, 6 host rows, the room lends experts 1, 3, 5; CPU experts 9, 10, 11 (heat 5, 6, 4)
RB = _sibling("test_formhp_ringback_1108")           # _world: the cascade driver double with a V100 room


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(sc.REFILL_NEEDS_PLANNER_ENV, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_KV_ROOM_HOLD_S", "0")
    monkeypatch.setattr(ke.HostKvElastic, "gate_price", GT._WAIT_PRICE)
    monkeypatch.setattr(ke, "_chain_open", lambda: False)
    keep = dict(ke.FILL_REST)
    kick0 = sc.RING_BACK.get("kick_no_planner", None)
    for k in ke.FILL_REST:
        ke.FILL_REST[k] = 0
    ke.set_boot_tokens(None)
    ke.install(None)
    yield
    ke.FILL_REST.update(keep)
    if kick0 is None:
        sc.RING_BACK.pop("kick_no_planner", None)
    else:
        sc.RING_BACK["kick_no_planner"] = kick0
    ke.set_boot_tokens(None)
    ke.install(None)


@pytest.fixture
def mapthread(monkeypatch):
    ex = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="pdflip-lend-map")
    monkeypatch.setattr(ke, "_mapup_executor", lambda: ex)
    yield ex
    ex.shutdown(wait=True)


# ----------------------------------------------------------------------------------------------------------------------------- the driver
def _driver():
    d, _room, _launched = RB._world()
    d._flip_on = lambda: True
    return d


def test_with_a_planner_the_refill_owns_the_rows_as_before():
    d = _driver()
    assert getattr(d, "_bufswap", None) is None and sc.CascadeSwapDriver.room_planner_live(d) is True
    assert d.refill_owns_free_rows() is True
    assert sc.CascadeSwapDriver.fill_rest_keep_rows(d) == 0, "the old cascade keeps no buffer row: the fill's rest takes every row, as before"


def test_metal_under_the_executor_no_refill_is_planned_so_it_owns_no_row():
    """The state of the metal: ring-back on, a V100 room, the flip on, live room tiers -- and ``_bufswap`` set. Before (376) the answer was True."""
    d = _driver()
    d._bufswap = object()
    assert sc.CascadeSwapDriver.room_planner_live(d) is False
    assert d.refill_owns_free_rows() is False
    assert sc.CascadeSwapDriver.fill_rest_keep_rows(d) == BS.BUFFER_ROWS == 1


def test_the_switch_restores_the_old_answers(monkeypatch):
    d = _driver()
    d._bufswap = object()
    monkeypatch.setenv(sc.REFILL_NEEDS_PLANNER_ENV, "0")
    assert sc.refill_needs_planner_on() is False
    assert d.refill_owns_free_rows() is True and sc.CascadeSwapDriver.fill_rest_keep_rows(d) == 0


def test_the_older_reasons_for_not_owning_still_come_first(monkeypatch):
    d = _driver()
    monkeypatch.setenv(sc.RING_BACK_ENV, "0")
    assert d.refill_owns_free_rows() is False
    monkeypatch.delenv(sc.RING_BACK_ENV)
    d.v100_room = False
    assert d.refill_owns_free_rows() is False


def test_no_computation_is_handed_to_a_plan_thread_nobody_reads():
    """``_refill_kick`` under the executor: no future is left in ``_aux`` (before: the first kick's future stood there for the whole boot), the caller is told no."""
    d = _driver()
    d._bufswap = object()
    submitted = []
    d._plan_pool_get = lambda: (_ for _ in ()).throw(AssertionError("a refill was submitted although no planner takes it"))
    d._aux_snapshot_timed = lambda: submitted.append(1)
    n0 = int(sc.RING_BACK.get("kick_no_planner", 0) or 0)
    assert sc.CascadeSwapDriver._refill_kick(d) is False
    assert submitted == [] and (d.__dict__.get("_aux") or {}).get("fut") is None
    assert int(sc.RING_BACK["kick_no_planner"]) == n0 + 1
    assert d.on_handback_done() is False


def test_fill_rest_keep_never_raises_and_answers_zero_when_unreadable():
    class Odd:
        @property
        def _bufswap(self):
            raise RuntimeError("unreadable")

    assert sc.CascadeSwapDriver.fill_rest_keep_rows(Odd()) == 0
    assert ke._fill_rest_keep(None) == 0 and ke._fill_rest_keep(object()) == 0

    class Raises:
        def fill_rest_keep_rows(self):
            raise RuntimeError("x")

    assert ke._fill_rest_keep(Raises()) == 0


# ----------------------------------------------------------------------------------------------------------------------------- the fill
class Drv:
    """The cascade as the fill sees it."""

    def __init__(self, owns, keep=None):
        self.owns = owns
        if keep is not None:
            self.fill_rest_keep_rows = lambda: keep

    def refill_owns_free_rows(self):
        return self.owns


def _planned(drv):
    """The world of the metal in small: the room lent experts 1, 3, 5 per layer; the ledger knows only expert 1 (3 and 5 stand for the victims of a stage grow --
    on the CPU tier with their rows, in no ledger). The return is open, the room is given back (3 free rows per layer). -> the experts the fill plans, per layer."""
    w = GT._lent_world()
    ex = w.ex
    for l in range(w.L):
        ex.lent[l].pop(3)
        ex.lent[l].pop(5)
    seen = []
    ex._fill_async_start = lambda per_layer, n_items, mv, max_ms: seen.append([(l, [e for e, _r, _s in its]) for l, its in per_layer]) or None
    ex.v100_room = drv
    ex.handback_start("test")
    ex.set_transient(0)
    t_end = time.monotonic() + 5.0
    while not seen and time.monotonic() < t_end:
        ex.fill_free()
        if not seen:
            time.sleep(0.02)
    assert seen, "the fill planned nothing"
    assert ex._handback is not None, "the premise: the return is open"
    return seen[0], w


def test_metal_an_owner_that_never_plans_leaves_cpu_experts_beside_free_rows(mapthread):
    """The wall: the driver claims the rest (the answer of every boot since 19.11.) -- the fill carries the ledger's one victim, two rows per layer stay empty."""
    plan, w = _planned(Drv(owns=True, keep=1))
    assert plan == [(0, [1]), (1, [1])]
    assert ke.FILL_REST["fills"] == 0


def test_the_fill_takes_the_rest_and_leaves_the_executors_buffer_row(mapthread, caplog):
    """(376): the ledger's victim first, then the HOTTEST other CPU expert (10, heat 6) -- 3 free rows, less the ledger's 1, less the buffer row = 1 more."""
    with caplog.at_level(logging.INFO, logger=ke.logger.name):
        plan, w = _planned(Drv(owns=False, keep=1))
    assert plan == [(0, [1, 10]), (1, [1, 10])]
    assert ke.FILL_REST == {"fills": 1, "rest": 2, "items": 4, "keep": 1}
    said = [r.getMessage() for r in caplog.records if "FILL-REST" in r.getMessage()]
    assert len(said) == 1 and "carries 2 expert(s) of the CPU tier that are NOT in the lend ledger beside 2 of the ledger" in said[0] and "1 row(s) per layer" in said[0], said
    assert w.ex._handback.get("rest_n") == 2


def test_a_driver_without_the_question_keeps_no_row(mapthread):
    """An older driver / a stub that owns nothing: the whole rule as it always was -- every free row is filled (the ledger's, then 10 and 9 by heat)."""
    plan, _w = _planned(Drv(owns=False))
    assert plan == [(0, [1, 10, 9]), (1, [1, 10, 9])]
    assert ke.FILL_REST["keep"] == 0 and ke.FILL_REST["rest"] == 4


def test_the_ledgers_victims_still_take_every_free_row(mapthread):
    """DANGER DIRECTION: the kept row is taken from the REST only -- a full ledger (the ordinary return) restores all three victims, buffer row or not."""
    w = GT._lent_world()
    ex = w.ex
    seen = []
    ex._fill_async_start = lambda per_layer, n_items, mv, max_ms: seen.append([(l, sorted(e for e, _r, _s in its)) for l, its in per_layer]) or None
    ex.v100_room = Drv(owns=False, keep=1)
    ex.handback_start("test")
    ex.set_transient(0)
    t_end = time.monotonic() + 5.0
    while not seen and time.monotonic() < t_end:
        ex.fill_free()
        if not seen:
            time.sleep(0.02)
    assert seen and seen[0] == [(0, [1, 3, 5]), (1, [1, 3, 5])]
    assert ke.FILL_REST["fills"] == 0, "no expert outside the ledger was carried: nothing to name"


def test_wiring_the_fill_asks_the_driver_and_adds_the_kept_rows_to_the_reserve():
    src = open(ke.__file__, encoding="utf-8").read()
    body = src[src.index("    def fill_free("):src.index("        async_ok = handback_async_on()", src.index("    def fill_free("))]
    assert 'rest_keep = _fill_rest_keep(getattr(self, "v100_room", None)) if not refill_owned else 0' in body
    assert "pl_by_layer.get(l, 0) + rest_keep)" in body
    assert "_fill_rest_note(self, hb, n_rest, n_items, rest_keep)" in body
    csrc = open(sc.__file__, encoding="utf-8").read()
    own = csrc[csrc.index("    def refill_owns_free_rows("):csrc.index("    def fill_rest_keep_rows(")]
    assert "refill_needs_planner_on() and not CascadeSwapDriver.room_planner_live(self)" in own
