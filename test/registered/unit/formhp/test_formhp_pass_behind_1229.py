"""What a prompt's short pass was is reckoned behind the launch of the next round, not in front of its answer's first token (FormhpHostRuntime.pass_reckoned). The in-process world of test_formhp_worker_forward_wp11."""
import re
import time
import types

import pytest
import test_formhp_worker_forward_wp11 as wp11
from test_formhp_pfovl_1026 import make_toy, rig_factory, sequential, tokens, wavefront  # noqa: F401

from flliper.srt import formhp_plan
from flliper.srt import formhp_worker_forward as wf


@pytest.fixture
def rig(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PASS_BEHIND", raising=False)
    monkeypatch.setattr(formhp_plan, "_MODEL_PROFILE", {"waits_each_round": True})
    r = wp11.Rig()
    r.lines = []
    r.host.prefillclock.emit = r.lines.append
    if r.host.pfpy is not None:
        r.host.pfpy.emit = r.lines.append
    yield r
    r.close()


def short(rig):
    """Rows of a prompt's window of one chunk."""
    g = rig.host.exchange.geometry
    return next(n for n in range(int(rig.host.cpu_tier.max_rows) + 1, int(g.prefill_sub_chunk_rows) + 1))


def wall(line):
    return float(re.search(r"wall_ms=([\d.]+)", line)[1])


def test_a_short_pass_is_reckoned_later_and_as_what_it_was(rig):
    """MUTANT (the time is read when the line is written): the pass has lasted until the next round."""
    t0 = time.perf_counter()
    rig.forward(short(rig))
    took = (time.perf_counter() - t0) * 1e3
    assert not rig.lines and rig.host._left is not None
    time.sleep(0.2 + took / 1e3)
    rig.host.pass_reckoned()
    assert rig.lines and rig.host._left is None and all(0 < wall(x) <= took for x in rig.lines), (took, rig.lines)
    n = len(rig.lines)
    rig.host.pass_reckoned()
    assert len(rig.lines) == n


def test_the_next_window_comes_behind_it(rig):
    rig.forward(short(rig))
    seen, real = [], rig.host._window_body
    rig.host._window_body = lambda *a, **kw: (real(*a, **kw), seen.append(len(rig.lines)))[0]
    rig.forward(short(rig))
    assert seen[0] == seen[-1] > 0 and rig.host._left is not None          # (of the first pass, in front of anything the second one writes down)


@pytest.mark.parametrize("why", ["several chunks", "switch", "another model"])
def test_at_once_where_somebody_plans_by_it_or_nothing_comes_behind(rig, monkeypatch, why):
    rows = short(rig)
    if why == "several chunks":
        rows = int(rig.host.exchange.geometry.prefill_sub_chunk_rows) + 2
    elif why == "switch":
        monkeypatch.setenv("FLLIPER_FORMHP_PASS_BEHIND", "0")
    else:
        monkeypatch.setattr(formhp_plan, "_MODEL_PROFILE", {})
    rig.forward(rows)
    assert rig.lines and rig.host._left is None
    assert wf._pass_behind() is (why == "several chunks")


def test_a_pass_in_two_parts_comes_behind_it_too(rig_factory, monkeypatch):  # noqa: F811
    """A long prompt right behind a short pass, no round between them: its first part opens the pass, its clocks and its way, before any window's body is asked for. MUTANT (the short pass is left until then): it is
    reckoned by the new one's clock, a negative time, and ends that clock."""
    monkeypatch.delenv("FLLIPER_FORMHP_PASS_BEHIND", raising=False)
    monkeypatch.setattr(formhp_plan, "_MODEL_PROFILE", {"waits_each_round": True})
    r = rig_factory()
    toy, few, seen, begin = make_toy(r), short(types.SimpleNamespace(host=r.host)), [], r.host.pfovl.begin
    r.host.pfovl.begin = lambda *a, **kw: (seen.append(r.host._left is None), begin(*a, **kw))[1]
    sequential(r, toy, tokens(few), [0])
    assert r.host._left is not None and not [x for x in r.lines if "PFOVERLAP" in x]
    m = r.host.a_rows(21)
    wavefront(r, toy, tokens(21), m)
    lines = [x for x in r.lines if "PFOVERLAP" in x]
    r.close()
    assert [re.search(r"mode=(\w+) tokens=(\d+)", x).groups() for x in lines] == [("sequential", str(few)), ("wavefront", "21")] and all(wall(x) > 0 for x in lines), lines
    assert seen == [True, True]
