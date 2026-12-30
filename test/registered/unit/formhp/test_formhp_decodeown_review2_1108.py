"""Review 7ad8e3c5c..e94a8359f (08.11.): H-A (a switch seen and the RUN's end in ONE drv.step()), H-B (statics before the lead span), M1 (mapper bound of the switch round),
M3 (a join with penalties / custom logit processor is refused before it can touch the running batch's sampling info), M4 / M5 (instruments), L3 / L4 / L1.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
import types

import pytest

torch = pytest.importorskip("torch")

from flliper.srt.speculative import formhp_decodeown as fdo  # noqa: E402
from flliper.srt.speculative import formhp_df_run as dfr  # noqa: E402
from flliper.srt.speculative import formhp_round_run as rr  # noqa: E402
from flliper.srt.speculative import formhp_round_run_sched as rs  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=90, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


def _load(name, fname):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), fname)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


S2 = _load("_s2_world_rv2", "test_formhp_decodeown_s2_switch_1107.py")
B4 = _load("_b4_world_rv2", "test_formhp_decodeown_b4_1107.py")
L = S2.L
_fresh = S2._fresh


def _step_with_end_in_the_switch_step(state):
    """RunDriver.step replacement: the step in which the switch becomes visible also takes the RUN's end (a consumer that was behind the engine thread)."""
    def step(self):
        n0 = len(getattr(self, "comps", []) or [])
        self.poll()
        if self.running is None:
            return None
        if len(self.comps) > n0 and not state.get("fired"):
            import time as _t

            state["fired"] = 1
            S = int(self.comps[-1][0])
            t_end = _t.monotonic() + 10
            while int(self.consumed.value) <= S + 1 and _t.monotonic() < t_end:
                self.poll()
                _t.sleep(0.001)
            state["S"], state["consumed"] = S, int(self.consumed.value)
            self.request("user")
            while True:
                self.poll()
                res = self.engine.wait(0.002)
                if res is not None:
                    return self._end(res)
        res = self.engine.wait(0.0)
        if res is None:
            return None
        return self._end(res)
    return step


def test_ha_a_switch_seen_in_the_same_step_as_the_runs_end_is_registered_and_adopted(L, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    state = {}
    monkeypatch.setattr(rr.RunDriver, "step", _step_with_end_in_the_switch_step(state))
    s, w, c = S2._run(L, monkeypatch)
    try:
        st = s.__dict__["_cxxrun"]
        assert state.get("fired") == 1
        assert st.joins == 1 and st.plan is None, (st.joins, st.plan)                  # the plan was registered, not dropped
        # (formhp-zulassung-1109 F1: the RUN's last composition is (1, 2); its row 1 finished in the RUN, the end drop took it out before the pass -- the adopted batch holds the survivor)
        assert tuple(sorted(s.log[-1][0])) == (1, 2) and sorted(r.rid for r in s.batch.reqs) == [2] and len(c.out) > 21      # the NEW batch object was adopted (the stub's batch follows running_batch); the joined request went on
        assert not any("DEFECT end_batch_mismatch" in m for m in caplog.messages)
        assert w.run.counts.get("end_batch_mismatch", 0) == 0 and w.run.counts.get("switch_activated", 0) == 1
        assert not w.mismatch
        S2._replay(s.log, {0: (5, 100), 1: (9, 200), 2: (13, 150)}, pre_rounds=len(w.py_rounds))
    finally:
        os.close(w.pipe_r)
        w.pipe_w.close()


def test_ha_leave_only_variant_the_end_in_the_switch_step_ends_with_the_new_batch(L, monkeypatch):
    """The same race on the sim worker of B4 (any row count): a finished row leaves, the RUN's end lands in the switch step -- cxxrun_end gets the NEW composition."""
    state = {}
    monkeypatch.setattr(rr.RunDriver, "step", _step_with_end_in_the_switch_step(state))
    ended = []
    orig = B4.Worker3.cxxrun_end

    def end(self, batch, e):
        ended.append([r.rid for r in batch.reqs])
        return orig(self, batch, e)
    monkeypatch.setattr(B4.Worker3, "cxxrun_end", end)
    reqs = [B4.Req(0, 400), B4.Req(1, 40), B4.Req(2, 400)]
    s, w, worker = B4._run_with(L, monkeypatch, reqs)
    assert state.get("fired") == 1
    assert ended and ended[0] == [0, 2], ended


def test_ha_a_switch_that_never_ran_a_round_is_no_composition_and_the_join_goes_back_to_the_queue(monkeypatch):
    sched = types.SimpleNamespace()
    old, new = types.SimpleNamespace(reqs=[1, 2, 3]), types.SimpleNamespace(reqs=[1, 3])
    st = rs.SchedRun.__new__(rs.SchedRun)
    st.comps = [(10, old)]
    st.plan = types.SimpleNamespace(batch=new)
    st.plan_join = "JOIN"
    st.batch, st.adopt = old, False
    rs._end_unseen_switch(sched, st, types.SimpleNamespace(next_round=40))
    assert st.plan is None and list(sched.__dict__["_cxxrun_join_q"]) == ["JOIN"] and st.batch is old
    # reported by the engine, but its first round S >= next_round: registered earlier, reverted now
    st.comps = [(10, old), (40, new)]
    st.batch, st.adopt, st.taken_join = new, True, "JOIN2"
    rs._end_unseen_switch(sched, st, types.SimpleNamespace(next_round=40))
    assert st.batch is old and st.adopt is False and list(sched.__dict__["_cxxrun_join_q"]) == ["JOIN2", "JOIN"]


def test_hb_the_statics_stand_before_the_lead_span_in_the_installed_body(L, monkeypatch):
    s, w, c = S2._run(L, monkeypatch)
    try:
        progs = []
        for key, ent in w.run.entries.items():
            if isinstance(key, tuple) and key and key[0] == "switch":
                progs.append(ent.driver.programs.get(ent.pid))
        assert progs and all(p is not None for p in progs)
        for p in progs:
            names = [o.name for o in p.ops]
            first_static = next(i for i, n in enumerate(names) if n.startswith("switch.static."))
            first_lead = next(i for i, n in enumerate(names) if n.startswith("lead."))
            assert first_static < first_lead, names[:12]
    finally:
        os.close(w.pipe_r)
        w.pipe_w.close()


def test_m1_the_template_bound_is_corrected_by_the_rounds_that_passed_since_the_compose():
    calls = {}
    tm = types.SimpleNamespace(mapper_lb=1000)
    plan = types.SimpleNamespace(batch=types.SimpleNamespace(reqs=[]), rows=2, pid=5, keep=[], left=[], joined=[], order=True, adopt=True, at_round=10, template=tm, per_old=48)
    st = rs.SchedRun.__new__(rs.SchedRun)
    st.rel, st.plan, st.leave_on, st.dead, st.batch, st.leave_refused = None, None, True, {1: 3}, types.SimpleNamespace(reqs=[1, 2, 3]), {}
    st.n_comps_seen = 0
    st.comps = [(0, st.batch)]
    drv = types.SimpleNamespace(comps=[], consumed=types.SimpleNamespace(value=5), engine=types.SimpleNamespace(next_round=lambda: 20),
                                request=lambda *a, **k: None, switch=lambda pid, rows, at_round=None, keep=None, order=False: calls.setdefault("at", at_round) or 1)
    sched = types.SimpleNamespace(__dict__={})
    st.worker = types.SimpleNamespace(cxxrun_switch=lambda b, d, j: plan)
    rs._leave_step(sched, st, drv)
    assert calls["at"] == 22 and tm.mapper_lb == 1000 - 12 * 48           # S_est 10 -> the first round it can take is 22: 12 rounds x per_old fewer free slots


def test_m1_the_composer_hands_the_bound_without_the_lead_twice():
    src = open(sys.modules["flliper.srt.speculative.formhp_df_switch"].__file__).read()
    assert "mapper_lb=lb, mapper_per_round=per_new" in src and "mapper_lb=lb + bs * block" not in src


def test_m3_a_join_with_a_custom_logit_processor_is_refused_before_it_touches_the_running_batch(L, monkeypatch):
    from flliper.srt.managers.scheduler import Scheduler  # noqa: F401  (the sched world imports it)

    orig = S2.SBatch.merge_batch
    merged = []
    monkeypatch.setattr(S2.SBatch, "merge_batch", lambda self, other: (merged.append(1), orig(self, other))[1])
    real_run = S2._run

    w_ref = {}

    def run_with_bad_join(L_, mp):
        import collections as _c

        orig_init = S2.SwitchStub.__init__

        def init(self, world, join_batch, join_at):
            join_batch.has_custom_logit_processor = True
            orig_init(self, world, join_batch, join_at)
        mp.setattr(S2.SwitchStub, "__init__", init)
        return real_run(L_, mp)

    s, w, c = run_with_bad_join(L, monkeypatch)
    try:
        st = s.__dict__["_cxxrun"]
        assert any(k.startswith("switch_join_unsupported") for k in st.leave_refused), st.leave_refused
        assert not merged and st.joins == 0                                        # refused BEFORE successor_batch merged anything
    finally:
        os.close(w.pipe_r)
        w.pipe_w.close()


def test_m4_m5_the_instruments_name_compose_time_switch_lag_and_the_switch_rounds(L, monkeypatch):
    fdo.reset_for_tests()
    s, w, c = S2._run(L, monkeypatch)
    try:
        assert fdo._S["compose_us"] and fdo._S["switch_lag"], (fdo._S["compose_us"], fdo._S["switch_lag"])
        cnt = fdo.snapshot()["counts"]
        assert cnt.get("switch_round", 0) >= 1 and cnt.get("switch", 0) >= 1
        os.environ["FLLIPER_FORMHP_DECODEOWN_EVERY"] = "1"
        try:
            fdo.note_round()
            line = fdo.note_round()
        finally:
            os.environ.pop("FLLIPER_FORMHP_DECODEOWN_EVERY", None)
        assert line and "compose_ms_p50/p90=" in line and "switch_lag_rounds_p50/max=" in line
    finally:
        os.close(w.pipe_r)
        w.pipe_w.close()


def test_l3_the_adaptive_k_pin_pool_never_returns_a_buffer_of_the_wrong_size_and_never_allocates_in_a_run():
    st = dfr.DfRun.__new__(dfr.DfRun)
    mk = lambda is_cuda, fn, rows, dtype, what: torch.zeros(rows, dtype=dtype)  # noqa: E731
    a = st._ak_pin_take(16, False, mk)
    assert int(a.numel()) == 16 and len(st._ak_pins) == 3
    st.cur = types.SimpleNamespace(pins=[a])
    assert st._ak_pin_take(32, False, mk) is None and st._ak_pin_take(16, False, mk) is not a           # inside a RUN: another size = refusal, same size = a free one
    st.cur = None
    b = st._ak_pin_take(32, False, mk)
    assert int(b.numel()) == 32 and all(int(t.numel()) == 32 for t in st._ak_pins)                       # refilled at an offer


def test_l4_compose_refuses_an_unstamped_ring():
    from flliper.srt.speculative import formhp_df_switch as sw

    st = dfr.DfRun.__new__(dfr.DfRun)
    st.counts, st._said = {}, set()
    cur = types.SimpleNamespace(batch="B", ent=types.SimpleNamespace(driver=types.SimpleNamespace(stamped=False)))
    st.cur = cur
    assert sw.compose(st, "B", [0], None).startswith("switch_keys")
