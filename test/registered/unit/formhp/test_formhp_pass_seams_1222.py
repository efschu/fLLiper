# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222 (v100): the measuring switch of a short prefill pass times named functions of the scheduler's thread and NOTHING of it stays on.

22.12.: its first form (cProfile, 0ac9be4787) kept running on the serving host because the switch had been taken out between the top and the bottom of
an iteration: one-row passes 99 instead of 70 ms, the decode a fifth slower, and a line that read those requests as a regression of its own change. Pinned here: the
switch taken out or changed in the MIDDLE of an iteration, an iteration left by ``continue``, the limits in passes and seconds, an error -- after each of them no
monitoring slot is held and no function carries an event; another thread is never recorded and an unnamed function never slowed; the lines that say when it is on."""
import inspect
import logging
import os
import sys
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_pass_profile as P  # noqa: E402
from flliper.srt import formhp_pf2b_switches as S  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

pytestmark = pytest.mark.skipif(not hasattr(sys, "monitoring"), reason="NOT RUN: Python 3.12 is the server's")

M = types.ModuleType("flliper.srt._pass_seams_stand_in")
exec('''
import time
def leaf(ms=0.0):
    time.sleep(ms / 1e3)
def launch(ms):
    leaf(ms); leaf(ms)
    unnamed()
def unnamed():
    pass
def result():
    leaf(1.0)
def raises():
    raise ValueError("x")
''', M.__dict__)


@pytest.fixture(autouse=True)
def _rest(monkeypatch, tmp_path):
    sys.modules[M.__name__] = M
    monkeypatch.setattr(P, "folder", lambda: str(tmp_path))
    monkeypatch.setattr(P, "SEAMS", tuple("_pass_seams_stand_in:" + n for n in ("launch", "leaf", "result", "raises")))
    P.reset_for_tests()
    yield
    P.reset_for_tests()
    sys.modules.pop(M.__name__, None)


def batch(rows, extend=True):
    return types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_extend=lambda: extend), extend_lens=[rows] if extend else None)


def off():
    """Nothing of a measurement is left: no slot held, no event on any function (a freed slot keeps the events on the code in Python 3.12, so the slot is taken to look)."""
    mon = sys.monitoring
    if P._ST["have"] is not None or any(mon.get_tool(i) == P.TOOL for i in range(6)):
        return False
    left = 0
    for i in (3, 4):
        if mon.get_tool(i) is None:
            mon.use_tool_id(i, "look")
            left += sum(mon.get_local_events(i, f.__code__) for f in (M.leaf, M.launch, M.result, M.raises))
            mon.free_tool_id(i)
    return left == 0


def loop(batches, inside=None, leave=()):
    """The scheduler loop as far as the switch sees it. ``inside(i)`` runs in the middle of iteration i, where the switch file's thread may strike."""
    for i, b in enumerate(batches):
        if P.LIVE[0]:
            P.top()
        if b is not None and b.forward_mode.is_extend():
            M.launch(1.0)
        else:
            M.result()
        if inside is not None:
            inside(i)
        if i in leave:
            continue
        if P.LIVE[0]:
            P.bottom(b)


def files(d):
    return sorted(f.rsplit("-", 1)[1] for f in os.listdir(d))


def test_the_passes_in_range_are_taken_with_the_operations_times_and_then_it_is_off(tmp_path, caplog):
    with caplog.at_level(logging.INFO):
        P.on_switches({P.ENV: "2:1-64"})
        loop([None, batch(4000), batch(8, extend=False), batch(1), None, batch(64), batch(4, extend=False), batch(5), None])
    assert files(tmp_path) == ["1rows.txt", "64rows.txt"] and off() and P.LIVE[0] == 0
    txt = open(tmp_path / next(f for f in os.listdir(tmp_path) if f.endswith("-1rows.txt"))).read()
    a, b = txt.split("==== the next iteration")
    row = {ln.split()[3]: ln.split() for ln in a.splitlines() if len(ln.split()) == 4 and ln.split()[0][0].isdigit()}
    assert row["launch"][2] == "1" and row["leaf"][2] == "2" and "unnamed" not in txt and "result" in b
    assert float(row["leaf"][0]) >= 2.0 and abs(float(row["launch"][0]) - float(row["launch"][1]) - float(row["leaf"][0])) < 0.02       # own = inside less the named calls in it
    said = [r.getMessage() for r in caplog.records if P.MARK in r.getMessage()]
    assert sum(" begins: " in s for s in said) == 1 and [s for s in said if " ends after " in s][0].endswith("all taken, 2 of 2 pass(es) taken")


@pytest.mark.parametrize("value,why", [(None, "switched off"), ("1:9-9", "another order"), ("nonsense", "switched off")])
def test_the_switch_changed_in_the_middle_of_an_iteration_leaves_nothing_on(tmp_path, caplog, value, why):
    """The case of 22.12.: the file's thread strikes between the loop's top and its bottom."""
    for at in range(4):
        P.reset_for_tests()
        caplog.clear()
        with caplog.at_level(logging.INFO):
            P.on_switches({P.ENV: "3:100-400"})
            loop([None, batch(200), None, None, None, None], inside=lambda i: P.on_switches({P.ENV: value}) if i == at else None)
        if value == "1:9-9":                                                       # the new order holds, the old one is gone
            assert P._ST["have"].lo == 9 and P._ST["taken"] == 0
            P.on_switches({P.ENV: None})
            loop([None])
        assert off() and P.LIVE[0] == 0, at
        assert any(f": {why}," in r.getMessage() for r in caplog.records if " ends after " in r.getMessage()), at


def test_an_iteration_left_by_continue_is_not_mixed_into_the_next(tmp_path):
    P.on_switches({P.ENV: "1:1-64"})
    loop([batch(1), None, batch(2), None], leave=(0,))
    assert files(tmp_path) == ["2rows.txt"] and off()
    P.on_switches({P.ENV: "1:1-64"})
    loop([batch(1)] * 3, inside=lambda i: P.on_switches({P.ENV: None}) if i == 1 else None, leave=(0, 1, 2))      # an iteration that never reaches the bottom
    assert off()


def test_it_ends_after_its_seconds_whatever_comes(caplog, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(P.time, "monotonic", lambda: clock[0])
    with caplog.at_level(logging.INFO):
        P.on_switches({P.ENV: "3:100-400"})                                        # no pass of that width comes
        for _ in range(70):
            loop([None])
            clock[0] += 1.0
    assert off() and P.LIVE[0] == 0
    said = [r.getMessage() for r in caplog.records]
    assert sum(" still on after " in s for s in said) == 3 and any("its time is up, 0 of 3" in s for s in said)
    assert P.parse("3:1-2:9999").seconds == P.MAX_S and P.parse("500:1-2").passes == P.MAX_PASSES and P.parse("3:1-2").seconds == P.DEFAULT_S


def test_an_error_inside_ends_it(caplog, monkeypatch):
    monkeypatch.setattr(P, "_write", lambda *a: (_ for _ in ()).throw(RuntimeError("disk")))
    P.on_switches({P.ENV: "2:1-64"})
    loop([batch(1), None, None])
    assert off() and P.LIVE[0] == 0


def test_a_call_that_raises_and_calls_that_overlap_keep_their_times():
    a, b, c = (f.__code__ for f in (M.launch, M.leaf, M.raises))
    names = {a: "a", b: "b", c: "c"}
    ms = 1_000_000
    got = {w: (n, x, y) for w, n, x, y in P.tree([(0, a, 1), (1 * ms, c, 1), (3 * ms, b, 1), (4 * ms, b, 0), (9 * ms, a, 0)], 10 * ms, names)}
    assert got[("a",)] == (1, 9.0, 9.0 - 0.0) or got[("a",)][1] == 9.0            # c never returned: it lies open under a, a still ends at 9
    got = P.tree([(0, a, 1), (2 * ms, b, 1), (5 * ms, a, 0), (7 * ms, b, 0)], 10 * ms, names)       # two halves taking turns
    assert [(w, x) for w, _n, x, _y in got] == [(("a",), 5.0), (("a", "b"), 5.0)]
    assert P.tree([(1 * ms, a, 0)], 2 * ms, names) == []                            # entered before the iteration


def test_another_thread_is_not_recorded_and_an_unnamed_function_not_slowed(tmp_path):
    stop = [False]

    def busy():
        while not stop[0]:
            M.leaf(0.2)

    th = threading.Thread(target=busy)
    th.start()
    try:
        P.on_switches({P.ENV: "1:1-64"})
        loop([batch(1), None])
    finally:
        stop[0] = True
        th.join()
    txt = open(tmp_path / os.listdir(tmp_path)[0]).read().split("==== the next iteration")[0]
    assert [ln.split()[2] for ln in txt.splitlines() if ln.split()[-1:] == ["leaf"]] == ["2"]        # its own two calls, none of the other thread's

    def cost(n=20000):
        t = time.perf_counter()
        for _ in range(n):
            M.unnamed()
        return (time.perf_counter() - t) / n * 1e9

    rest = min(cost() for _ in range(5))
    P.on_switches({P.ENV: "1:9-9"})
    P.top()
    try:
        assert sys.monitoring.get_local_events(P._ST["tool"], M.leaf.__code__) and not sys.monitoring.get_local_events(P._ST["tool"], M.unnamed.__code__)
        on = min(cost() for _ in range(5))
        named = min(_named() for _ in range(5))
    finally:
        P.on_switches({P.ENV: None})
        P.top()
    assert off() and on < rest * 1.5 + 20 and named < 5000, (rest, on, named)       # ns a call


def _named(n=2000):
    f = M.leaf.__globals__["leaf"]
    saved, M.time.sleep = M.time.sleep, lambda s: None
    try:
        t = time.perf_counter()
        for _ in range(n):
            f()
        return (time.perf_counter() - t) / n * 1e9
    finally:
        M.time.sleep = saved


def test_a_line_others_compare_says_so_while_it_is_on():
    from flliper.srt.managers.scheduler_components import decode_host_split as D

    assert P.mark() == ""
    P.on_switches({P.ENV: "2:1-64"})
    P.top()
    assert "is on (0 of 2 passes taken)" in P.mark()
    P.on_switches({P.ENV: None})
    P.top()
    assert P.mark() == "" and off() and "was on until 0 s ago" in P.mark(5.0)
    assert inspect.getsource(D).count("_pprof.mark(5.0)") == 2                      # both forms of the decode's line


def test_the_minutes_line_says_so_also_when_it_was_on_only_for_a_part_of_it(monkeypatch):
    from flliper.srt import formhp_reprefill as R

    clock, out = [100.0], []
    monkeypatch.setattr(P.time, "monotonic", lambda: clock[0])
    monkeypatch.setitem(R._AGG, "by", {})

    def minute(on_for=None):
        R._AGG.update(t0=clock[0], reqs=1, computed=5)
        clock[0] += 20.0
        if on_for:
            P.on_switches({P.ENV: "2:1-64"})
            P.top()
            clock[0] += on_for
            P.on_switches({P.ENV: None})
            P.top()
        clock[0] += 60.0 - 20.0 - (on_for or 0.0)
        R._flush(clock[0], lambda f, *a: out.append(f % a))

    minute()
    minute(on_for=10.0)
    minute()
    assert [P.MARK in s for s in out] == [False, True, False] and out[1].endswith("was on until 30 s ago") and all("FORMHP-REPREFILL-MIN window=60s" in s for s in out)


def test_every_named_function_is_there(monkeypatch):
    """The names against the server's own modules: one that is gone is not timed in silence."""
    import importlib

    monkeypatch.undo()
    missing = []
    for n in P.SEAMS:
        importlib.import_module("flliper.srt." + n.split(":")[0])
        if P.find(n) is None:
            missing.append(n)
    assert not missing
    assert P.find("formhp_pass_profile:nothing") is None and P.find("no.such.module:f") is None


def test_the_loop_and_the_switch_file_carry_it():
    from flliper.srt.managers.scheduler import Scheduler

    src = inspect.getsource(Scheduler.event_loop_overlap)
    assert src.count("if _formhp_pprof.LIVE[0]:") == 2 and src.index("_formhp_pprof.top()") < src.index("self.request_receiver.recv_requests()")
    assert src.index("self.last_batch = batch\n\n            if envs") < src.index("_formhp_pprof.bottom(batch)")
    assert P.ENV in S.NAMES and "_pprof.on_switches(changed)" in inspect.getsource(S.start)


def test_what_is_no_order_is_named(caplog):
    for v in ("yes", "3", "0:1-64", "3:64-1", "3:1-64+x"):
        P.on_switches({P.ENV: v})
        P.top()
        assert off() and P.LIVE[0] == 0
    assert sum("is not <passes>" in r.getMessage() for r in caplog.records) == 5
    P.on_switches({"OTHER": "1"})
    assert P.LIVE[0] == 0
