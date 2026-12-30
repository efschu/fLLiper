# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PFGAP parts: what the scheduler's pass in front of a prompt spends its time on, by the marks it has in it already -- also where no decode gap is open (behind a RUN, or with nobody decoding), where
nothing printed them."""

import os
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_pfgap as G  # noqa: E402
from flliper.srt import formhp_roundgap as RG  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _pass(marks, extend=True):
    """One pass with these marks ({name: ms}). -> its line"""
    G.begin()
    for name, ms in marks:
        if name.startswith("s_"):
            RG.span_next(name, time.perf_counter() - ms / 1e3)
        else:
            RG.span(name, time.perf_counter() - ms / 1e3)
    batch = types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_extend=lambda: extend), reqs=[], extend_num_tokens=64)
    return G.emit(types.SimpleNamespace(chunked_req=None), batch, 40.0)


def _parts(line):
    return [p.split(":") for p in line.split(" parts=")[1].split()[0].split(",")]


@pytest.mark.parametrize("gap_open", [False, True])
def test_the_longest_first_the_short_ones_left_out(monkeypatch, gap_open):
    monkeypatch.setitem(RG._S, "t_res", time.perf_counter() if gap_open else None)
    monkeypatch.setitem(RG._S, "spans", {})
    got = _parts(_pass([("rt_kv", 6.0), ("rt_zc", 0.1), ("rt_swap", 9.0), ("s_tick", 16.0), ("s_admit", 22.0), ("rt_kv", 5.0)]))
    assert [k for k, _ in got] == ["s_admit", "rt_kv", "rt_swap"]                   # (the same mark twice is one figure; the tick as a whole stands in tick_ms)
    assert [round(float(v)) for _, v in got] == [22, 11, 9]
    assert bool(RG._S["spans"]) == gap_open                                         # the gap's own books as before


def test_nothing_worth_a_name_and_nothing_left_of_the_pass_before():
    _pass([("rt_kv", 6.0)])
    assert " parts=- " in _pass([])
    assert _pass([("rt_kv", 6.0)], extend=False) is None
    RG.span("rt_kv", time.perf_counter() - 1.0)                                      # no pass in flight
    assert " parts=- " in _pass([])


def test_the_tick_marks_its_hooks():
    """Every hook of the round tick has its mark, so whichever takes long is named."""
    import inspect

    from flliper.srt import formhp_scheduler_hooks as H

    src = inspect.getsource(H._round_tick_bound)
    for name in ("rt_kv", "rt_pincache", "rt_hostmem", "rt_zc", "rt_handback", "rt_swap"):
        assert f'_rg.span("{name}"' in src
