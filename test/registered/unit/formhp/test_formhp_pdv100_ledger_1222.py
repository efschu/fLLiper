"""The idle ledger knows the rows a running V100 job holds, and says after every job whether they came back
(formhp_pdv100_adopt.rows_out / ledger_after_jobs, invariant_checker._check_full_pool).

a1f1ae8c18: "PDFLIP-POOL-LEAK WARN ... pool memory leak detected" with 58872, 2127 and 57 rows -- each time exactly the job the V100 group was computing
while D was idle, in every boot with a group.

The REAL checker over the REAL tree and allocators (the fixture of test_formhp_pdv100_adopt_1221). Mutants: the job's rows not named (the state before),
a job whose rows are not given back, given back twice."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_formhp_pdv100_adopt_1221 import Pools, _fx, _req, _sched, _views, group  # noqa: E402,F401  (the fixture)

from flliper.srt import formhp_pdv100_adopt as AD  # noqa: E402
from flliper.srt import formhp_pdv100_handoff as HO  # noqa: E402
from flliper.srt.managers.scheduler_components.invariant_checker import SchedulerInvariantChecker  # noqa: E402
from flliper.srt.managers.scheduler_components.pool_stats_observer import PoolStats  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(AD, "_ENDED", [0])
    monkeypatch.setattr(AD, "_STATS", dict(AD._STATS, ledger_ok=0, ledger_off=0))


@pytest.fixture
def said(monkeypatch):
    out = []
    monkeypatch.setattr(AD, "_say", lambda x: out.append(str(x)))
    return out


def _idle_check(fx):
    """One idle pass of the server's own checker -> (leak?, its line)."""
    none = SimpleNamespace(session_held_tokens=lambda: 0, session_held_full_tokens=lambda: 0, session_held_req_count=lambda: 0)
    chk = SchedulerInvariantChecker(
        is_hybrid_swa=False, is_hybrid_ssm=False, disaggregation_mode=None, page_size=1, full_tokens_per_layer=None, swa_tokens_per_layer=None,
        max_total_num_tokens=int(fx.allocator.size), server_args=SimpleNamespace(dcp_size=1), tree_cache=fx.cache, token_to_kv_pool_allocator=fx.allocator,
        req_to_token_pool=fx.pool, pool_stats_observer=none, get_last_batch=lambda: None, get_running_batch=lambda: None)
    return chk._check_full_pool(PoolStats(full_num_used=0, full_token_usage=0.0, full_available_size=int(fx.allocator.available_size()),
                                          full_evictable_size=int(fx.cache.full_evictable_size())))


def _finish(group, fx, monkeypatch, s, rid, n):
    """Both stages' packages for a parked job of ``n`` tokens -> imported, adopted, re-queued."""
    v = _views(n - 2)
    keep = [HO.write_package(AD.package_path(group, rid, "s1"), {"index.3": v["index.3"]}, {"rid": rid}),
            HO.write_package(AD.package_path(group, rid, "s2"), {"gdp.0.S": v["gdp.0.S"], "gdp.0.conv": v["gdp.0.conv"]}, {"rid": rid})]
    pools = Pools(fx)
    monkeypatch.setattr(AD.Targets, "of_scheduler", classmethod(lambda cls, sched: pools.targets))
    AD.poll(s)
    return keep


def test_a_running_jobs_rows_are_no_leak_and_every_end_is_checked_once(group, said, monkeypatch):
    m, fx = _fx(True)
    s = _sched(fx)
    assert _idle_check(fx)[0] is False and not said                               # no job yet: nothing to say
    assert AD.maybe_divert(s, _req(range(500, 560), "a"))
    assert AD.rows_out() == 60
    leak, line = _idle_check(fx)
    assert leak is False and "withheld=60" in line, line
    assert not [x for x in said if "ledger after" in x], "a job that still runs has not ended"
    keep = _finish(group, fx, monkeypatch, s, "a", 60)
    assert not AD._PARKED and AD.rows_out() == 0
    assert _idle_check(fx)[0] is False and _idle_check(fx)[0] is False
    got = [x for x in said if "ledger after" in x]
    assert len(got) == 1 and "ledger after 1 ended job(s): difference 0 row(s)" in got[0], got
    assert (AD._STATS["ledger_ok"], AD._STATS["ledger_off"]) == (1, 0)
    del keep


def test_mutant_without_the_rows_named_a_running_job_reads_as_a_leak(group, said, monkeypatch):
    """The state of a1f1ae8c18."""
    m, fx = _fx(True)
    assert AD.maybe_divert(_sched(fx), _req(range(500, 560), "a"))
    monkeypatch.setattr(AD, "rows_out", lambda: 0)
    leak, line = _idle_check(fx)
    assert leak is True and "deficit of 60 row(s)" in line, line


def test_a_job_that_does_not_give_its_rows_back_is_red(group, said):
    """The leak that must be seen: the job is over, its rows are nobody's."""
    m, fx = _fx(True)
    s = _sched(fx)
    assert AD.maybe_divert(s, _req(range(500, 560), "a")) and AD.maybe_divert(s, _req(range(700, 740), "b"))
    AD._PARKED.pop("a")
    AD._ENDED[0] += 1                                                              # ended as in poll / _fallback -- the free forgotten
    leak, line = _idle_check(fx)
    assert leak is True and "deficit of 60 row(s)" in line, line                    # b still runs: ITS 40 rows are named, a's are not
    got = [x for x in said if "ledger after" in x]
    assert len(got) == 1 and "difference 60 row(s) -- NOT GIVEN BACK" in got[0], got
    assert (AD._STATS["ledger_ok"], AD._STATS["ledger_off"]) == (0, 1)


def test_rows_given_back_twice_are_red_too(group, said):
    m, fx = _fx(True)
    s = _sched(fx)
    assert AD.maybe_divert(s, _req(range(500, 560), "a"))
    fx.allocator.free(AD._PARKED["a"].rows)                                        # free while the job still holds them
    leak, _line = _idle_check(fx)
    AD._ENDED[0] += 1
    _idle_check(fx)
    assert any("difference -60 row(s) -- NOT GIVEN BACK" in x for x in said), said


def test_a_given_back_job_holds_its_rows_until_both_stages_are_through(group, said, monkeypatch):
    m, fx = _fx(True)
    s = _sched(fx)
    assert AD.maybe_divert(s, _req(range(600, 621), "b"))
    AD._PARKED["b"].t_post -= 10_000                                               # long overdue
    AD.poll(s)
    assert "b" in AD._HELD and AD.rows_out() == 21
    leak, line = _idle_check(fx)
    assert leak is False and "withheld=21" in line, line
    for x in AD.STAGES:
        open(AD.end_path(group, "b", x), "w").close()
    AD._release_held(s, force=True)
    assert AD.rows_out() == 0 and _idle_check(fx)[0] is False
    assert (AD._STATS["ledger_ok"], AD._STATS["ledger_off"]) == (2, 0), said       # after the give-back and after the release


def test_a_prefix_job_names_only_its_own_rows(group):
    p = AD.Parked(None, torch.arange(100), 100, 0.0, "j", prefix=70)
    AD._PARKED["p"] = p
    assert AD.rows_out() == 30                                                     # [0, 70) are the tree's: counted there (protected)


def test_the_checker_never_brings_the_module_in(monkeypatch):
    """A server without a V100 group pays nothing: the checker looks the module up, it does not import it."""
    m, fx = _fx(True)
    monkeypatch.delitem(sys.modules, "flliper.srt.formhp_pdv100_adopt")
    assert _idle_check(fx)[0] is False
    assert "flliper.srt.formhp_pdv100_adopt" not in sys.modules
