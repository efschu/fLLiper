"""Image branch fixes of the review of a976f3e60 (08.11.): A1 (no new switch ask before the registered successor ran its first round), N-4 (compose_us only for
successful compositions), N-3 helpers live in the lent_wait test file."""
import types

import pytest

torch = pytest.importorskip("torch")
from flliper.srt.speculative import formhp_round_run_sched as rs


class Req:
    def __init__(self, done):
        self.done = done

    def finished(self):
        return self.done


def _setup(monkeypatch, consumed):
    monkeypatch.setattr(rs, "_finished", lambda r: bool(getattr(r, "done", False)))
    old = types.SimpleNamespace(reqs=[Req(True), Req(False), Req(False)])
    new = types.SimpleNamespace(reqs=[Req(False), Req(True)])      # row 1 finished while the plan was composed
    asked, finish = [], []
    plan = types.SimpleNamespace(batch=new, rows=2, pid=5, keep=[], left=[old.reqs[0]], joined=[], order=True, adopt=True)
    st = rs.SchedRun.__new__(rs.SchedRun)
    st.rel, st.plan, st.leave_on, st.dead, st.batch, st.leave_refused = None, plan, True, {}, old, {}
    st.comps, st.n_comps_seen, st.leaves, st.joins, st.plan_join = [(0, old)], 0, 0, 0, None
    cons = types.SimpleNamespace(value=consumed)
    drv = types.SimpleNamespace(comps=[(40, 2)], consumed=cons, engine=types.SimpleNamespace(next_round=lambda: 41),
                                request=lambda ev, *a: finish.append(ev), retire=lambda i: None,
                                switch=lambda *a, **k: 1)
    st.worker = types.SimpleNamespace(cxxrun_switch=lambda b, d, j: (asked.append((b is new, int(cons.value), list(d))),
                                                                     "switch_no_run: no open RUN for this batch")[1])
    return st, drv, asked, finish, cons


def test_a1_no_ask_before_the_registered_successor_ran_its_first_round(monkeypatch):
    st, drv, asked, finish, cons = _setup(monkeypatch, 38)
    assert rs._take_switch(st, drv, ended=False)
    rs._leave_step(types.SimpleNamespace(), st, drv)
    assert asked == [] and finish == []            # round 40 not consumed (38): DfRun still sits in the previous composition -> nothing is asked, the RUN goes on
    cons.value = 40                                  # round 40 is the successor's FIRST round: still not consumed (consumed = count)
    rs._leave_step(types.SimpleNamespace(), st, drv)
    assert asked == [] and finish == []
    cons.value = 41                                  # round 40 consumed -> the successor is active -> the next ask is allowed (and, refused here, named)
    rs._leave_step(types.SimpleNamespace(), st, drv)
    assert asked == [(True, 41, [1])] and finish == ["finish"]


def test_n4_a_refused_composition_is_booked_apart_from_compose_us():
    from flliper.srt.speculative import formhp_df_switch as sw

    seen = []
    dfr = types.SimpleNamespace(counts={}, cur=None, _no=lambda name, detail: seen.append(name))
    out = sw.compose(dfr, object(), [], None)
    assert isinstance(out, str) and out.startswith("switch_no_run") or out.startswith("switch_off")
    assert "switch_compose_us" not in dfr.counts                       # the mean over switch_composed stays the price of real compositions
    assert dfr.counts.get("switch_refuse_us", -1) >= 0 and "switch_refuse_us_max" in dfr.counts


def test_n3_the_off_switch_of_the_lent_wait_is_a_constant_not_a_system_scope_load():
    import pathlib
    import re

    root = pathlib.Path(__file__).resolve().parents[4] / "python/flliper/srt/layers/moe/formhp_csrc"
    src = (root / "formhp_xchg_kernels.cu").read_text()
    assert "__constant__ uint32_t g_formhp_lent_code;" in src
    body = src[src.index("static __device__ __forceinline__ void formhp_lent_wait("):]
    first = body[: body.index("return;") + 7]
    assert "g_formhp_lent_code" in first and "vc->lent_code" not in first and "volatile" not in first   # the off path reads no volatile / system-scope word
    assert re.search(r"g_formhp_lent_code\s*=\s*cfg->lent_code", src)                                   # the sim config sets the switch
    assert "cudaMemcpyToSymbol(g_formhp_lent_code" in src                                               # ... and so does the device config (words first, switch last)
    assert "#define __constant__" in (root / "formhp_host_sim.h").read_text()
