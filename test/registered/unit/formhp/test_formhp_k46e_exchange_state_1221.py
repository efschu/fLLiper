# SPDX-License-Identifier: Apache-2.0
"""k46e-ex
(the form v1 of Linie anzeige): /get_server_info -> internal_states[0]["formhp_exchange"] -- copies of the exchange's existing counters, read only
at the query, only where a CascadeSwapDriver is armed.

Pinned: no armed driver -> no key; a driver that is gone -> no key (weak); the v1 fields equal the driver's counters, the bufswap STATS' numbers
(bools and texts out) and the residency LAST with the line's time; numpy numbers come out as Python numbers (json.dumps goes); two reads around
a commit only grow; bytes_by_route sums the jobs' route_bytes; the residency time is set when a line was written, not otherwise; any failure is
{"v": 1, "error": ...}; the scheduler's hook sets the key only with a snapshot and names an exception instead of failing the state request.
MUTANTS caught: the numpy conversion left out, the arming strong, route bytes not summed, the residency time set at every commit. CPU only."""
from __future__ import annotations

import gc
import inspect
import json
import os
import sys
import textwrap
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

D = sc.CascadeSwapDriver
HOST, P1, P2, CPU = sc.TIER_HOST, sc.TIER_PEER1, sc.TIER_PEER2, sc.TIER_CPU


@pytest.fixture(autouse=True)
def _no_armed_driver(monkeypatch):
    monkeypatch.setattr(sc, "_EXCHANGE", [None, 0.0])


def _driver():
    d = object.__new__(D)
    tier = np.array([[HOST, HOST, P1, P2, CPU, CPU], [HOST, P1, P1, P2, CPU, HOST]], np.int8)
    d.executor = types.SimpleNamespace(tables=types.SimpleNamespace(tier_of=tier), tier_lookups={HOST: np.int64(70), P1: 20, P2: 6, CPU: 4})
    d.flip_totals = {"jobs": 3, "ring_jobs": 3, "moves": 9, "zero_copy": 1, "flip_ms_max": 0.5}
    d.dir_totals = dict.fromkeys(sc.DIRECTIONS, 0)
    d.dir_totals["peer1>host"] = 5
    d.totals = {"pairs": 0, "link_bytes": 123}
    d.jobs_done = 4
    d.mailbox = types.SimpleNamespace(codec=types.SimpleNamespace(nbytes=np.int64(4096)))
    return d


@pytest.fixture
def stats(monkeypatch):
    bx = types.ModuleType("flliper.srt.layers.moe.formhp_bufswap_exec")
    bx.STATS = {"loads_host": 7, "xchg_p2p_bytes": np.int64(1 << 20), "promo_budget": 2.5, "on": True, "why": "text"}
    rx = types.ModuleType("flliper.srt.formhp_residency")
    rx.LAST = {}
    monkeypatch.setitem(sys.modules, bx.__name__, bx)
    monkeypatch.setitem(sys.modules, rx.__name__, rx)
    return bx, rx


def test_without_an_armed_driver_there_is_no_key():
    assert sc.exchange_snapshot() is None


def test_the_v1_form_from_the_drivers_counters(stats):
    bx, rx = stats
    d = _driver()
    sc.exchange_arm(d)
    snap = sc.exchange_snapshot()
    json.dumps(snap)                                                        # numpy numbers came out as Python numbers
    assert snap["v"] == 1 and snap["since"] <= snap["ts"]
    assert snap["tiers"]["host"] == {"rank": 0} and snap["tiers"]["peer1"] == {"rank": 1} and snap["tiers"]["peer2"] == {"rank": 2}
    assert snap["tiers"]["cpu"] == {"rank": None}
    assert snap["experts"] == {"host": 4, "peer1": 3, "peer2": 2, "cpu": 3, "layers": 2, "experts_per_layer": 6}
    assert snap["expert_bytes"] == 4096 and type(snap["expert_bytes"]) is int
    assert (snap["jobs_total"], snap["moves_total"], snap["ring_jobs_total"], snap["zero_copy_total"], snap["jobs_done_total"]) == (3, 9, 3, 1, 4)
    assert snap["moves_by_dir"]["peer1>host"] == 5 and snap["bytes_total"] == 123 and snap["bytes_by_route"] == {}
    assert snap["tier_lookups"] == {"host": 70, "peer1": 20, "peer2": 6, "cpu": 4}
    assert snap["bufswap"] == {"loads_host": 7, "xchg_p2p_bytes": 1 << 20, "promo_budget": 2.5}   # bools / texts out
    assert snap["residency"] == {}                                            # before the first line


def test_two_reads_around_a_commit_only_grow_and_the_route_bytes_are_summed(stats):
    d = _driver()
    sc.exchange_arm(d)
    a = sc.exchange_snapshot()
    job = types.SimpleNamespace(route_bytes={"host_peer1": 1000, "host_cpu": 24}, moves=[(0, 2, P1, 0, HOST, 3)], id=5)
    sc._route_bytes_note(d, job)
    sc._route_bytes_note(d, job)
    d.flip_totals["jobs"] += 1
    d.flip_totals["moves"] += 1
    d.dir_totals["peer1>host"] += 1
    b = sc.exchange_snapshot()
    assert b["bytes_by_route"] == {"host_peer1": 2000, "host_cpu": 48}
    for k in ("jobs_total", "moves_total", "bytes_total", "ring_jobs_total", "zero_copy_total"):
        assert b[k] >= a[k], k
    assert b["jobs_total"] == a["jobs_total"] + 1 and b["moves_by_dir"]["peer1>host"] == a["moves_by_dir"]["peer1>host"] + 1


def test_the_residency_numbers_carry_the_time_of_their_line(stats):
    _bx, rx = stats
    d = _driver()
    sc.exchange_arm(d)

    class Res:
        lines = 0

        def on_commit(self, n, job_id):
            if job_id % 2 == 0:
                self.lines += 1
                rx.LAST.clear()
                rx.LAST.update({"hit_cum_pct": 81.5, "resident_win_pct": 77.0, "jobs": job_id})

    d._residency = Res()
    sc._resline_note(d, d._residency, types.SimpleNamespace(moves=[], id=1))   # no line written: no time
    assert "_resline_ts" not in d.__dict__
    sc._resline_note(d, d._residency, types.SimpleNamespace(moves=[], id=2))
    t2 = d.__dict__["_resline_ts"]
    snap = sc.exchange_snapshot()
    assert snap["residency"] == {"hit_cum_pct": 81.5, "resident_win_pct": 77.0, "jobs": 2, "ts": t2}
    sc._resline_note(d, d._residency, types.SimpleNamespace(moves=[], id=3))
    assert d.__dict__["_resline_ts"] == t2                                   # the line's time, not the last commit's


def test_a_driver_that_is_gone_takes_the_key_away(stats):
    d = _driver()
    sc.exchange_arm(d)
    assert sc.exchange_snapshot() is not None
    del d
    gc.collect()
    assert sc.exchange_snapshot() is None


def test_a_failure_is_named_and_never_raised(stats):
    d = _driver()
    d.executor.tables = types.SimpleNamespace(tier_of="not a table")
    sc.exchange_arm(d)
    snap = sc.exchange_snapshot()
    assert snap["v"] == 1 and set(snap) == {"v", "error"} and snap["error"]


def _sched_ns(ret) -> dict:
    """k46e-ex3: the hook runs in the scheduler MODULE's own namespace (plus ``ret``) -- the test used to hand it ``json`` itself, so the
    module's missing ``import json`` reached the device (candidate 319636b9f9, anzeige: formhp_exchange = {"v": 1, "error": "NameError:
    name 'json' is not defined"})."""
    from flliper.srt.managers import scheduler as sch

    ns = dict(vars(sch))
    ns["ret"] = ret
    return ns


def _hook_src() -> str:
    from flliper.srt.managers import scheduler as sch

    src = inspect.getsource(sch.Scheduler.get_internal_state)
    i = src.index("_fx = sys.modules.get(")
    i = src.rindex("\n", 0, src.rindex("try:", 0, i)) + 1
    j = src.index('ret["formhp_exchange"] = {"v": 1, "error"', i)
    j = src.index("\n", j) + 1
    return textwrap.dedent(src[i:j])


def test_the_schedulers_hook_sets_the_key_only_with_a_snapshot_and_names_an_exception(stats, monkeypatch):
    code = _hook_src()
    ret = {}
    exec(code, _sched_ns(ret))
    assert "formhp_exchange" not in ret                                       # no driver: no key
    d = _driver()
    sc.exchange_arm(d)
    exec(code, _sched_ns(ret))
    assert ret["formhp_exchange"]["v"] == 1 and "error" not in ret["formhp_exchange"]
    monkeypatch.setattr(sc, "exchange_snapshot", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    ret2 = {}
    exec(code, _sched_ns(ret2))
    assert ret2["formhp_exchange"] == {"v": 1, "error": "RuntimeError: boom"}
    # k46e-ex2: a field that is no strict JSON never reaches the answer (it would fail the WHOLE state request)
    monkeypatch.setattr(sc, "exchange_snapshot", lambda: {"v": 1, "x": float("nan")})
    ret3 = {}
    exec(code, _sched_ns(ret3))
    assert ret3["formhp_exchange"]["v"] == 1 and "error" in ret3["formhp_exchange"] and "x" not in ret3["formhp_exchange"]
    json.dumps(ret3, allow_nan=False)


# -- mutants ----------------------------------------------------------------------------------------------------------------------------
def _mut(fn, old, new):
    src = textwrap.dedent(inspect.getsource(fn))
    assert src.count(old) == 1, old
    ns = dict(sc.__dict__)
    exec(src.replace(old, new), ns)
    return ns[fn.__name__]


def test_mutant_the_numpy_conversion_left_out_is_caught(stats, monkeypatch):
    monkeypatch.setattr(sc, "_plain", lambda v: v)
    with pytest.raises((AssertionError, TypeError)):
        test_the_v1_form_from_the_drivers_counters(stats)


def test_mutant_a_strong_arming_is_caught(stats, monkeypatch):
    monkeypatch.setattr(sc, "exchange_arm", _mut(sc.exchange_arm, "_EXCHANGE[0] = weakref.ref(driver)", "_EXCHANGE[0] = (lambda: driver)"))
    with pytest.raises(AssertionError):
        test_a_driver_that_is_gone_takes_the_key_away(stats)


def test_mutant_route_bytes_not_summed_is_caught(stats, monkeypatch):
    monkeypatch.setattr(sc, "_route_bytes_note", _mut(sc._route_bytes_note, "rbt[str(k)] = rbt.get(str(k), 0) + int(v)", "rbt[str(k)] = int(v)"))
    with pytest.raises(AssertionError):
        test_two_reads_around_a_commit_only_grow_and_the_route_bytes_are_summed(stats)


def test_mutant_the_residency_time_at_every_commit_is_caught(stats, monkeypatch):
    monkeypatch.setattr(sc, "_resline_note", _mut(sc._resline_note, "if n0 is not None and getattr(res, \"lines\", n0) != n0:", "if True:"))
    with pytest.raises(AssertionError):
        test_the_residency_numbers_carry_the_time_of_their_line(stats)


def test_a_float_that_is_not_finite_comes_out_as_none_and_the_field_is_strict_json(stats):
    """k46e-ex2 (candidate 4f62aa210a): /get_server_info is strict JSON -- a NaN of formhp_residency.LAST (rel_win before it is
    defined) or of a STATS float failed every query ("Out of range float values are not JSON compliant: nan"). Every non-finite float -> None,
    at any depth; the finite numbers stay."""
    bx, rx = stats
    bx.STATS.update({"lat_ms_max": float("nan"), "rate": float("inf"), "neg": float("-inf"), "f32": np.float32("nan"), "ok": 1.5})
    d = _driver()
    d.executor.tier_lookups[HOST] = np.float64("nan")
    sc.exchange_arm(d)
    rx.LAST.update({"rel_win": float("nan"), "hit_cum_pct": 81.5})
    d._resline_ts = 12.0
    snap = sc.exchange_snapshot()
    json.dumps(snap, allow_nan=False)                                        # strict: raises on any NaN / inf left
    b = snap["bufswap"]
    assert b["lat_ms_max"] is None and b["rate"] is None and b["neg"] is None and b["f32"] is None and b["ok"] == 1.5
    assert snap["residency"] == {"rel_win": None, "hit_cum_pct": 81.5, "ts": 12.0} and snap["tier_lookups"]["host"] is None
    assert sc._plain({"a": [float("nan"), {"b": float("inf")}], "c": 2.0}) == {"a": [None, {"b": None}], "c": 2.0}


def test_mutant_non_finite_floats_passed_through_are_caught(stats, monkeypatch):
    monkeypatch.setattr(sc, "_plain", _mut(sc._plain, "        return v if math.isfinite(v) else None\n", "        return v\n"))
    with pytest.raises((AssertionError, ValueError)):
        test_a_float_that_is_not_finite_comes_out_as_none_and_the_field_is_strict_json(stats)


def test_the_hook_finds_json_in_the_scheduler_module_itself():
    """k46e-ex3 MUTANT: the scheduler module without ``json`` -- the hook names a NameError instead of the snapshot (the device's)."""
    d = _driver()
    sc.exchange_arm(d)
    code = _hook_src()
    ret = {}
    exec(code, _sched_ns(ret))
    assert "error" not in ret["formhp_exchange"], ret["formhp_exchange"]
    ns = _sched_ns({})
    ns.pop("json", None)
    exec(code, ns)
    assert ns["ret"]["formhp_exchange"]["error"].startswith("NameError"), ns["ret"]
