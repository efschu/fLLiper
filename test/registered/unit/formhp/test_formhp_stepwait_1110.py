# SPDX-License-Identifier: Apache-2.0
"""formhp-stepwait-1110 L2 + L3 (residency-luecken-design-1110, CPU only, plain pytest, never -n): the steps that a refused / owed ask WAITS for are delivered AT THE EVENT, not at the
scheduler tick a C++ RUN skips (``round_run_sched.loop_step`` returns True and drops the rest of the iteration).

7xc3c: E chain (owed host rows -> started) p50 3-7 s, p90 11-37 s; A chain (a stage map-up a prefill waits for -> committed) p50 0 s, p90 7 s (37 s before), 54 ``mapup-busy`` refusals in 20 min.
  L2  an owed row (``want_fill`` / ``_fill_owed``) goes to the cascade's refill AT THE EVENT (``_refill_kick``) and the fill's step is a SAFE-POINT step (``_step_waited``: ``safe_point_ready``
      / ``request_safe_point`` / ``sp_flag_valid`` outside a return) served by the EXISTING ``loop_step -> _handback_wanted -> _handback_nopause`` way; ``fill_free`` restores only the lend
      ledger's victims once the rows went to the refill (the hot candidates by heat x price instead of the cold CPU experts);
  L3  ``mapup_busy`` remembers that a prefill WAITS (``_mapup_waited``); the finished stage map-up commits at the RUN's iteration through the same way.
Also pinned: no new scheduler hook (AST / spy), no timer, no pause for a step that is not a return's, the switches are on from the factory."""
from __future__ import annotations

import ast
import concurrent.futures
import importlib.util
import inspect
import os
import time
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402,F401
from flliper.srt.speculative import formhp_round_run_sched as RS  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_stepwait_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GT = _sibling("test_formhp_handback_gate_1107")      # _lent_world, _sched, _no_tick, _host_count
NPT = _sibling("test_formhp_handbacknopause_1108")   # _world (the fake RUN with the REAL post words), PDrv


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in ("FLLIPER_FORMHP_FILL_OWED_EVENT", "FLLIPER_FORMHP_MAPUP_WAITED_COMMIT", "FLLIPER_FORMHP_HANDBACK_NOPAUSE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_MAPUP_COMMIT_PRIORITY", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_KV_ROOM_HOLD_S", "0")   # (no stabilization window: the give-back right after the lend is the scene)
    monkeypatch.setattr(ke.HostKvElastic, "gate_price", GT._WAIT_PRICE)
    ke.reset_step_wait_for_tests()
    fe._FEATURES.pop("fill-owed-event", None)
    fe._FEATURES.pop("mapup-waited", None)
    ke.set_boot_tokens(None)
    ke.install(None)
    ke.gate_price_reset()
    NPT.NP.reset_for_tests()
    yield
    NPT.NP.SINK_FACTORY = None
    NPT.NP.reset_for_tests()
    ke.reset_step_wait_for_tests()
    fe._FEATURES.pop("fill-owed-event", None)
    fe._FEATURES.pop("mapup-waited", None)
    ke.set_boot_tokens(None)
    ke.install(None)


@pytest.fixture
def mapthread(monkeypatch):
    ex = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="pdflip-lend-map")
    monkeypatch.setattr(ke, "_mapup_executor", lambda: ex)
    yield ex
    ex.shutdown(wait=True)


# ------------------------------------------------------------------------------------------------------------------------ a light stub
class Casc:
    """The cascade as the owed event sees it: ``refill_owns_free_rows`` and ``_refill_kick`` (counted)."""

    def __init__(self, owns=True, accepts=True):
        self.owns, self.accepts, self.kicks = owns, accepts, 0

    def refill_owns_free_rows(self):
        return self.owns

    def _refill_kick(self):
        self.kicks += 1
        return self.accepts


class Stub:
    want_fill = ke.HostKvElastic.want_fill
    _fill_owed = ke.HostKvElastic._fill_owed
    _owed_event = ke.HostKvElastic._owed_event
    _owed_resolved = ke.HostKvElastic._owed_resolved
    _step_waited = ke.HostKvElastic._step_waited
    _step_wait_asks = ke.HostKvElastic._step_wait_asks
    step_wait_deferred = ke.HostKvElastic.step_wait_deferred
    return_open = ke.HostKvElastic.return_open
    request_safe_point = ke.HostKvElastic.request_safe_point
    safe_point_ready = ke.HostKvElastic.safe_point_ready
    sp_flag_valid = ke.HostKvElastic.sp_flag_valid
    mapup_busy = ke.HostKvElastic.mapup_busy

    def __init__(self, casc=None):
        self.v100_room, self.counters = casc, {}
        self._want_fill = False
        self._fill_job = None
        self._fill_gen = 0
        self._handback = self._owed_tail = None

    def _mapup_commit_ready(self, m):
        return m is not None and m["fut"].done()


def test_the_switches_are_on_from_the_factory_and_registered():
    from flliper.srt.environ import envs

    assert ke.fill_owed_event_on() is True and ke.mapup_waited_commit_on() is True
    assert envs.FLLIPER_FORMHP_FILL_OWED_EVENT.get() is True and envs.FLLIPER_FORMHP_MAPUP_WAITED_COMMIT.get() is True


# ------------------------------------------------------------------------------------------------------------------------ L2 (stub)
def test_l2_an_owed_row_goes_to_the_refill_at_the_event_synchronously_and_not_through_the_tick(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("scheduler_tick ran: an owed row must not wait for the tick")

    monkeypatch.setattr(ke, "scheduler_tick", boom)
    monkeypatch.setattr(ke, "_chain_open", lambda: False)
    c = Casc()
    s = Stub(c)
    s.want_fill("shrink")
    assert c.kicks == 1, "the owed row was not handed to the cascade's refill at the event"
    assert s._want_fill is True and s._owed_refill is True and s._owed_pending == "shrink"
    S = ke.STEP_WAIT
    assert S["owed_events"] == 1 and S["owed_to_refill"] == 1 and len(S["owed_to_start_ms"]) == 1   # the E chain's sample: handed over
    s._fill_owed("fill-rest")                                   # the other owed places: the same event
    assert c.kicks == 2 and S["owed_to_refill"] == 2


def test_l2_a_kick_that_was_deferred_leaves_fill_free_its_whole_rule(monkeypatch):
    monkeypatch.setattr(ke, "_chain_open", lambda: False)
    c = Casc(accepts=False)
    s = Stub(c)
    s.want_fill("x")
    assert s._owed_refill is False and ke.STEP_WAIT["owed_kick_deferred"] == 1 and s._owed_pending == "x"   # the step below / the tick keeps the old way


def test_l2_not_inside_an_open_return_and_not_during_a_prefill_chain(monkeypatch):
    monkeypatch.setattr(ke, "_chain_open", lambda: False)
    c = Casc()
    s = Stub(c)
    s._handback = {"open": True}
    s.want_fill("x")
    assert c.kicks == 0 and s.__dict__.get("_owed_pending") is None          # the return's own events carry the rows
    s._handback = None
    monkeypatch.setattr(ke, "_chain_open", lambda: True)
    s2 = Stub(c)
    s2.want_fill("x")
    assert c.kicks == 0 and ke.STEP_WAIT["owed_chain_wait"] == 1 and s2.__dict__.get("_owed_pending") is None   # the chain's end hands the free rows to the refill


def test_l2_the_step_is_ready_exactly_while_rows_are_owed_and_pending(monkeypatch):
    monkeypatch.setattr(ke, "_chain_open", lambda: False)
    s = Stub(None)                                           # no cascade: the step itself is served
    assert s.safe_point_ready() is False
    s.want_fill("shrink")
    assert s.safe_point_ready() is True and s.sp_flag_valid() is False   # (no hint set: the state is the readiness)
    s.__dict__.pop("_owed_pending")
    assert s.safe_point_ready() is False                     # served / dropped: not asked again every iteration
    s._owed_pending = "x"
    s._want_fill = False
    assert s.safe_point_ready() is False                     # nothing owed any more
    s._want_fill = True
    monkeypatch.setattr(ke, "_chain_open", lambda: True)
    assert s.safe_point_ready() is False                     # a prefill chain runs: the chain's end hands the rows over


def test_l2_the_switch_off_is_the_tick(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_FILL_OWED_EVENT", "0")
    monkeypatch.setattr(ke, "_chain_open", lambda: False)
    c = Casc()
    s = Stub(c)
    s.want_fill("x")
    assert c.kicks == 0 and s.__dict__.get("_owed_pending") is None and s.safe_point_ready() is False and ke.STEP_WAIT["owed_events"] == 0


def test_l2_fill_free_restores_only_the_lent_once_the_rows_went_to_the_refill(mapthread, monkeypatch):
    """The rows owed outside a return, handed to the refill: ``fill_free`` takes only the lend ledger's victims (the hot candidates are the refill's: heat x price) -- the cold CPU expert is NOT filled here."""
    w = GT._lent_world()
    ex = w.ex
    seen = []
    ex._fill_async_start = lambda per_layer, n_items, mv, max_ms: seen.append([(l, [e for e, _r, _s in its]) for l, its in per_layer]) or None
    ex.v100_room = Casc()
    monkeypatch.setattr(ke, "_chain_open", lambda: False)
    lent = {l: set(ex.lent[l]) for l in range(w.L)}
    assert all(lent.values())
    def plan(tier_row, slot_row, cpu_row_row, heat, bound, lent_l, prot, pl):
        # free rows exist (the give-back happened): the lend ledger's victims 1 and 3 AND a hot-looking CPU expert 99 that is no victim
        return [(1, 4, 0), (3, 6, 1), (99, 5, 2)]

    monkeypatch.setattr(ke, "plan_layer_restore", plan)
    ex._want_fill = True
    ex._owed_refill = False
    ex.fill_free()
    old = [list(x) for x in seen]
    seen.clear()
    ex._want_fill = True
    ex._owed_refill = True
    ex.fill_free()
    # (the stub refill owns the free rows: ``refill_owns_free_rows`` is True)
    new_experts = {e for entry in seen for _l, es in entry for e in es}
    old_experts = {e for entry in old for _l, es in entry for e in es}
    assert 99 in old_experts, "the old rule must fill the hot-looking CPU expert (the test's premise)"
    assert 99 not in new_experts and new_experts, "the cold CPU expert was filled although the rows went to the refill (or the lent victims were not restored)"


# ------------------------------------------------------------------------------------------------------------------------ L3 (stub)
def _done_future():
    f = concurrent.futures.Future()
    f.set_result((0, 1.0, 1.0))
    return f


def test_l3_a_refusal_remembers_the_waiting_prefill_and_asks_the_serve_once_when_the_map_up_is_done(monkeypatch):
    s = Stub(None)
    s._mapup = {"k_to": 5, "fut": _done_future()}
    assert s.safe_point_ready() is False                      # no waiter: the tick keeps the commit (no pause-ask without a waiting prefill)
    msg = s.mapup_busy()
    assert msg and s._mapup_waited is not None and ke.STEP_WAIT["mapup_waited"] == 1
    assert s._sp_wanted == "map-up waited" and s.safe_point_ready() is True and s.sp_flag_valid() is True
    s._sp_wanted = None
    s.mapup_busy()                                            # the next refusal: asked once, not per retry
    assert s._sp_wanted is None and ke.STEP_WAIT["mapup_waited"] == 1


def test_l3_a_map_up_that_ends_later_is_asked_by_its_own_done_event(monkeypatch):
    s = Stub(None)
    fut = concurrent.futures.Future()
    s._mapup = {"k_to": 5, "fut": fut}
    s.mapup_busy()
    assert s.__dict__.get("_sp_wanted") is None and s.safe_point_ready() is False   # still running: nothing to commit
    fut.set_result((0, 1.0, 1.0))
    s.request_safe_point("map-up done")                      # the map thread's done callback
    assert s._sp_wanted == "map-up done" and s.safe_point_ready() is True


def test_l3_the_switch_off_is_the_tick(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_MAPUP_WAITED_COMMIT", "0")
    s = Stub(None)
    s._mapup = {"k_to": 5, "fut": _done_future()}
    assert s.mapup_busy() and s.__dict__.get("_mapup_waited") is None and s.safe_point_ready() is False and ke.STEP_WAIT["mapup_waited"] == 0


# ------------------------------------------------------------------------------------------------------------------------ L3 / L2 inside a RUN (real world, fake RUN with the real post words)
def test_l3_the_waited_map_up_commits_inside_a_run_without_a_tick_a_pause_or_a_run_end(mapthread, monkeypatch):
    t = NPT._world(monkeypatch)
    w, drv = t.w, t.drv
    ex = w.ex
    ex.set_transient(0)                                       # a shrink's map-up on the map thread, NO return open
    assert ex.__dict__.get("_mapup") is not None and ex.k == 3 and not ex.return_open()
    concurrent.futures.wait([ex._mapup["fut"]], timeout=10.0)
    time.sleep(0.02)
    assert RS.loop_step(t.sched) is True and ex.__dict__.get("_mapup") is not None and ex.k == 3, "committed without a waiting prefill"
    assert ex.mapup_busy()                                     # a prefill asks: refused, and it WAITS
    assert RS.loop_step(t.sched) is True
    assert ex.__dict__.get("_mapup") is None and ex.k == 6, "the waited map-up was not committed at the RUN's iteration"
    assert drv.pauses == 0 and drv.ends == [] and t.bounds == [], "the commit asked a pause / ended the RUN"
    S = ke.STEP_WAIT
    assert S["mapup_commit_waited"] == 1 and len(S["mapup_to_commit_ms"]) == 1 and "mapup-waited" in fe._FEATURES


def test_l2_owed_rows_are_served_inside_a_run_without_a_tick_through_the_return_serve_way(mapthread, monkeypatch):
    t = NPT._world(monkeypatch)
    w, drv = t.w, t.drv
    ex = w.ex
    monkeypatch.setattr(ke, "_chain_open", lambda: False)
    real_fill = ex.fill_free
    ex.fill_free = lambda *a, **k: None                       # the commit's own fill start is not the point here
    ex.set_transient(0)
    concurrent.futures.wait([ex._mapup["fut"]], timeout=10.0)
    ex.mapup_busy()
    assert RS.loop_step(t.sched) is True and ex.k == 6 and ex.__dict__.get("_mapup") is None
    del ex.fill_free                                          # (back to the real method before any further iteration)
    assert ex.fill_free.__func__ is real_fill.__func__
    assert ex._want_fill is True and ex.__dict__.get("_owed_pending") == "shrink", "the commit's owed rows are not an event"
    for _ in range(4):                                        # the commit's post (the readers' bound) reaches the card at the next round head, its books follow, THEN the owed start is served:
        if ex._fill_job is not None:                          # no tick (GT._no_tick), no pause, no RUN end
            break
        if drv.post_pending():
            drv.head(101 + _)
        assert RS.loop_step(t.sched) is True
    assert ex.__dict__.get("_owed_pending") is None and drv.pauses == 0 and drv.ends == []
    assert ex._fill_job is not None, f"the owed rows were not started at the RUN's iteration: {ke.STEP_WAIT} want={ex._want_fill} cnt={ {k: v for k, v in ex.counters.items() if 'fill' in k or 'np' in k or 'safe' in k} } ahead={ex._ahead} held={ex._fill_held_for_room()} land={ex.__dict__.get('_land_post')}"
    S = ke.STEP_WAIT
    assert S["owed_served"] >= 1 and S["owed_fill_started"] >= 1 and "fill-owed-event" in fe._FEATURES


def test_a_waited_step_the_post_cannot_carry_asks_no_pause_it_is_deferred_and_counted(mapthread, monkeypatch):
    w = GT._lent_world()
    GT._no_tick(monkeypatch)
    sched = GT._sched()

    class Drv:      # no post op: the pause way (``pause_reason`` "no post op")
        def __init__(self):
            self.consumed = types.SimpleNamespace(value=100)
            self.pause = types.SimpleNamespace(req=0, at=0, resume=0)
            self.pauses, self.ends = 0, []

        def request(self, ev, payload=None):
            self.ends.append(ev)

        def request_pause(self):
            self.pauses += 1
            return 101

        def step(self):
            return None

        def paused_round(self):
            return None

    st = RS.SchedRun(types.SimpleNamespace(cxxrun_boundary=lambda batch, p: None))
    st.batch = types.SimpleNamespace()
    st.driver = Drv()
    sched.__dict__["_cxxrun"] = st
    w.ex.set_transient(0)
    concurrent.futures.wait([w.ex._mapup["fut"]], timeout=10.0)
    assert w.ex.mapup_busy()
    assert RS.loop_step(sched) is True
    assert st.driver.pauses == 0, "a step outside a return asked the round-boundary pause"
    assert ke.STEP_WAIT["deferred"] == 1 and w.ex.__dict__.get("_mapup_waited") is None and w.ex.__dict__.get("_mapup") is not None
    assert RS.loop_step(sched) is True and st.driver.pauses == 0 and ke.STEP_WAIT["deferred"] == 1, "asked again every iteration"
    # a RETURN's step still pauses, as before
    w2 = GT._lent_world()
    ke.install(w2.ex)
    w2.ex.handback_start("prefill-done")
    w2.ex.handback_mark_end()
    w2.ex.set_transient(0)
    concurrent.futures.wait([w2.ex._mapup["fut"]], timeout=10.0)
    time.sleep(0.02)
    w2.ex.request_safe_point("fill copied")
    assert RS.loop_step(sched) is True and st.driver.pauses == 1


# ------------------------------------------------------------------------------------------------------------------------ no new hook, no timer
def _code_only(fn) -> str:
    """The function's code without its docstring (the docstrings NAME the tick on purpose)."""
    import textwrap

    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    f = tree.body[0]
    if f.body and isinstance(f.body[0], ast.Expr) and isinstance(getattr(f.body[0], "value", None), ast.Constant) and isinstance(f.body[0].value.value, str):
        f.body = f.body[1:] or [ast.Pass()]
    return ast.unparse(f)


def _calls_in(fn_src: str):
    tree = ast.parse(fn_src)
    return {n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", "") for n in ast.walk(tree) if isinstance(n, ast.Call)}


def test_no_new_scheduler_hook_no_timer_no_thread_in_the_new_code():
    kv_src = inspect.getsource(ke)
    # (1) the tick / the round tick do not call the new code (they run NOT during a RUN: the point of the change)
    for fn in (ke.scheduler_tick, hooks.round_tick):
        names = _calls_in(inspect.getsource(fn))
        assert not names & {"_owed_event", "_step_waited", "_fill_owed", "step_wait_deferred", "_owed_resolved"}, (fn.__name__, names & {"_owed_event", "_step_waited"})
    # (2) the owed event is called from the two places that owe rows, and from nowhere else
    tree = ast.parse(kv_src)
    callers = set()
    for cls_or_fn in ast.walk(tree):
        if isinstance(cls_or_fn, ast.FunctionDef):
            if "_owed_event" in _calls_in(ast.get_source_segment(kv_src, cls_or_fn) or "pass") and cls_or_fn.name != "_owed_event":
                callers.add(cls_or_fn.name)
    assert callers <= {"want_fill", "_fill_owed"}, callers
    # (3) the loop_step gained NO new call into the executor except the deferral inside the not-served branch
    ls = inspect.getsource(RS.loop_step)
    assert ls.count("step_wait_deferred") == 1 and "_owed_event" not in ls and "_step_waited" not in ls
    # (4) nothing timed / threaded in the new functions
    for fn in (ke.HostKvElastic._owed_event, ke.HostKvElastic._owed_resolved, ke.HostKvElastic._step_waited, ke.HostKvElastic._step_wait_asks, ke.HostKvElastic.step_wait_deferred,
               ke.HostKvElastic._fill_owed, ke._sw_sample):
        src = _code_only(fn)
        for bad in ("time.sleep", "threading.Timer", "Thread(", "scheduler_tick", "round_tick", "call_later"):
            assert bad not in src, (fn.__name__, bad)


def test_the_effect_carries_the_chains_p50_p90():
    S = ke.STEP_WAIT
    S["owed_to_start_ms"][:] = [100.0] * 9 + [900.0]
    S["mapup_to_commit_ms"][:] = [10.0, 20.0, 30.0, 40.0]
    e = ke.step_wait_effect()
    assert e["owed_to_start_ms_p50"] == 100.0 and e["owed_to_start_ms_p90"] == 100.0
    S["owed_to_start_ms"][:] = [100.0] * 8 + [900.0, 900.0]
    assert ke.step_wait_effect()["owed_to_start_ms_p90"] == 900.0
    assert e["mapup_to_commit_ms_p90"] == 40.0 and e["mapup_to_commit_ms_p50"] == 20.0
