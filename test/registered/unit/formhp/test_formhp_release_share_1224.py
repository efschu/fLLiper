# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1224 (FORMHP-KVELASTIC RESERVE release): giving host rows back has a share of the scheduler's thread, and a small give waits behind somebody's first token.

On the metal. The MTP with a presence penalty (Python drives every round): one row a round, some 11 ms each, in front of rounds of 16. Another start: the host 552 MiB short of its
floor, 159 rows went back in front of a prompt, the planner's tick took 84.5 ms and a first token waited for it.

The elastic object, its scan, its candidates and its host account are the real ones over the world of test_formhp_hostram_1027; what a row takes is this test's."""
from __future__ import annotations

import importlib.util
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_kv_elastic as ke
from flliper.srt import formhp_pf2b_switches as S
from flliper.srt.environ import envs
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
ENV = "FLLIPER_FORMHP_KV_RESERVE_RELEASE_SHARE"
_spec = importlib.util.spec_from_file_location("_release_share_host", os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_formhp_hostram_1027.py"))
HR = importlib.util.module_from_spec(_spec)
sys.modules["_release_share_host"] = HR
_spec.loader.exec_module(HR)


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)


def _slow(monkeypatch, ms=11.0):
    """A world whose rows take ``ms`` each to give back, on a clock that only the release moves."""
    w, now = HR._world(), [0.0]
    real = w.store.release_cpu_row

    def release(l, r):
        now[0] += ms / 1e3
        return real(l, r)

    w.store.release_cpu_row = release
    monkeypatch.setattr(ke, "time", types.SimpleNamespace(perf_counter=lambda: now[0], monotonic=lambda: now[0]))
    return w, now


def _rounds(w, now, rows, round_ms, start):
    """Rounds of a decode, a tick in front of each, until ``rows`` rows are back. -> (rounds, ms of the thread they took, ms in all)"""
    ex, t, spent, n = w.ex, start, 0.0, 0
    while rows > 0 and n < 1000:
        before = now[0]
        rep = ex.release_reserve(now=t, hold_s=10.0, every_s=1e9)
        took = now[0] - before
        rows, spent, n = rows - (0 if rep is None else rep["rows"]), spent + took, n + 1
        t += took + round_ms / 1e3
    assert rows == 0
    return n, spent * 1e3, (t - start) * 1e3


def test_beside_a_decode_in_python_it_takes_a_tenth_of_the_thread(monkeypatch):
    w, now = _slow(monkeypatch)
    w.ex.release_reserve(now=0.0, hold_s=10.0, every_s=0.0)
    assert w.ex.release_reserve(now=100.0, hold_s=10.0, every_s=0.0)["rows"] == 1                                     # the look itself takes the first row: 11 ms are over the budget of 5
    n, spent, in_all = _rounds(w, now, 11, 16.0, 100.011)
    assert n > 60 and spent - 11.0 <= 0.1 * in_all                                                          # (the last row's rest lies behind the count) all twelve are back in the end ...
    w, now = _slow(monkeypatch)
    monkeypatch.setenv(ENV, "1")
    w.ex.release_reserve(now=0.0, hold_s=10.0, every_s=0.0), w.ex.release_reserve(now=100.0, hold_s=10.0, every_s=0.0)
    n, spent, in_all = _rounds(w, now, 11, 16.0, 100.011)
    assert n == 11 and spent > 0.38 * in_all                                                                      # ... before, in front of the first eleven rounds


def test_a_decode_in_cpp_that_comes_by_once_a_run_gives_a_row_each_time(monkeypatch):
    w, now = _slow(monkeypatch)
    w.ex.release_reserve(now=0.0, hold_s=10.0, every_s=0.0), w.ex.release_reserve(now=100.0, hold_s=10.0, every_s=0.0)
    assert _rounds(w, now, 11, 1000.0, 100.011)[0] == 12                                                             # (the first comes 11 ms behind the look, within its rest)


def test_what_fits_the_budget_owes_no_rest(monkeypatch):
    w, now = _slow(monkeypatch, ms=0.1)
    w.ex.release_reserve(now=0.0, hold_s=10.0, every_s=0.0)
    assert w.ex.release_reserve(now=100.0, hold_s=10.0, every_s=0.0)["rows"] == 12 and "_release_rest_until" not in w.ex.__dict__


def _short(monkeypatch, missing, step=400):
    """The host ``missing`` bytes below its floor, a give of ``step`` on top; rows of 100 bytes."""
    monkeypatch.setattr(ke, "host_give_step_bytes", lambda: step)
    monkeypatch.setenv("FLLIPER_FORMHP_KV_RESERVE_STANDING_HEADROOM_MIB", "0")
    avail = [10_000]
    HR._account(monkeypatch, avail)
    w = HR._world()
    HR._sized(w)
    ke.attach_host_konto(w.ex)
    w.ex.release_reserve(now=1.0, hold_s=100.0, every_s=0.0)
    avail[0] = 1000 - missing
    return w, avail


@pytest.mark.parametrize("missing,waits", [(1, True), (400, True), (401, False), (900, False)])
def test_a_give_waits_behind_a_first_token_while_the_host_is_short_of_no_more_than_a_step(missing, waits, monkeypatch):
    w, _avail = _short(monkeypatch, missing)
    ex = w.ex
    ex._first_token_waits = True
    rep = ex.release_reserve(now=2.0, hold_s=100.0, every_s=0.0)
    want = min(12, -(-(missing + 400) // 100))
    if not waits:
        assert rep["rows"] == want
        return
    assert rep["rows"] == 0 and "first token" in rep["skipped"] and ex._host_give is not None and w.store.released == []
    assert ex.release_reserve(now=2.1, hold_s=100.0, every_s=1e9)["rows"] == 0                                       # still waiting: nobody is asked twice for the scan
    ex._first_token_waits = False
    assert ex.release_reserve(now=2.2, hold_s=100.0, every_s=1e9)["rows"] == want                                    # the next tick behind the token
    assert ex._host_give["given"] == 100 * want


def test_a_give_that_waited_and_grew_goes_first(monkeypatch):
    w, avail = _short(monkeypatch, 100)
    ex = w.ex
    ex._first_token_waits = True
    assert ex.release_reserve(now=2.0, hold_s=100.0, every_s=0.0)["rows"] == 0
    avail[0] = 1000 - 500                                                                                             # the next look (every 5 s) finds more missing than a step
    assert ex.release_reserve(now=7.1, hold_s=100.0, every_s=5.0)["rows"] == 9


def test_a_give_never_rests_and_the_switch_brings_the_old_ways_back(monkeypatch):
    w, _avail = _short(monkeypatch, 100)
    w.ex._release_rest_until = 1e18
    assert w.ex.release_reserve(now=2.0, hold_s=100.0, every_s=0.0)["rows"] == 5
    monkeypatch.setenv(ENV, "1")
    w, _avail = _short(monkeypatch, 100)
    w.ex._first_token_waits = True
    assert w.ex.release_reserve(now=2.0, hold_s=100.0, every_s=0.0)["rows"] == 5                                     # in front of the token, as before


def test_the_switch(monkeypatch):
    assert float(getattr(envs, ENV).get()) == ke.release_share() == 0.1 and ENV in S.NAMES
    for v, want in (("0.5", 0.5), ("7", 1.0), ("0", 0.01)):
        monkeypatch.setenv(ENV, v)
        assert ke.release_share() == want
