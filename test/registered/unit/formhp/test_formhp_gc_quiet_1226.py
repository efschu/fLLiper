# SPDX-License-Identifier: Apache-2.0
"""FORMHP-GC-QUIET: the garbage collector's full pass runs where nobody waits for it, and stays as short after hours as it was at the start (flliper/srt/pdflip/gc_instrument.Quiet)."""
from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import subprocess
import sys
import threading
import time
import types

import pytest

from flliper.srt.pdflip import gc_instrument as G
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")


# -- hours of serving, in an interpreter of their own ---------------------------------------------------------------------------------------------------------------------
_HOURS = r"""
import collections, gc, json, sys, types, weakref
from flliper.srt.pdflip import gc_instrument as G
idle = sys.argv[1] == "idle"
keep, passing = [], collections.deque(maxlen=4000)
gc.set_threshold(50, 3, 3)                                   # the same schedule with fewer objects
G.REFREEZE_MS = 0.0                                          # every full pass of CPython's marks a refreeze
G.clock_on()
G.arm_after_boot(types.SimpleNamespace(gc_warning_threshold_secs=0.0), 0)
now, walks, own = [0.0], [], [0]
if G._QUIET is not None:
    G._QUIET.clock = lambda: now[0]
    G._QUIET.last = 0.0
    run = G._QUIET.run
    def noted(why):
        own[0] += 1
        return run(why)
    G._QUIET.run = noted
def seen(phase, info):
    if phase == "start" and info["generation"] == 2:
        walks.append((int(now[0] // 60), len(gc.get_objects())))
gc.callbacks.append(seen)
class Ring:
    pass
rings, made = [], 0
for minute in range(120):
    for r in range(20):                                      # a round every 3 s: something stays (the prefix cache, a record), something lives for some rounds, something is garbage
        keep.extend([made, i] for i in range(200))
        passing.extend([made, i] for i in range(800))
        for _ in range(5):
            x = Ring(); x.me = x; rings.append(weakref.ref(x)); made += 1
        del x
        now[0] += 3.0
        G.round_tick()
    if idle:                                                 # the answer is out, the next question comes later
        G.quiet_idle(minute); now[0] += 0.4; G.quiet_idle(minute)
print("RESULT " + json.dumps(dict(walks=walks, own=own[0], alive=sum(r() is not None for r in rings), made=made, frozen=G._CLOCK["frozen"], refreezes=G._CLOCK["refreezes"])))
"""


def _hours(kind, **env):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("FLLIPER_FORMHP", "FLLIPER_PDFLIP_GC"))}
    r = subprocess.run([sys.executable, "-c", _HOURS, kind], env={**e, "FLLIPER_FORMHP": "1", **env}, capture_output=True, text=True, timeout=600)
    line = [x for x in r.stdout.splitlines() if x.startswith("RESULT ")]
    assert line, r.stdout[-600:] + r.stderr[-2500:]
    return json.loads(line[0][7:])


def _parts(out):
    """The longest full pass (objects walked) of the first and of the last twenty minutes."""
    return max((n for m, n in out["walks"] if m < 20), default=0), max((n for m, n in out["walks"] if m >= 100), default=0)


@pytest.mark.parametrize("kind", ["idle", "always at work"])
def test_after_hours_a_full_pass_is_as_short_as_at_the_start(kind):
    was = _hours(kind, FLLIPER_FORMHP_GC_QUIET="0")                                    # before: eight freezes, then every pass walks what was built since once more
    early, late = _parts(was)
    assert was["own"] == 0 and was["refreezes"] == G.REFREEZE_MAX and late > 5 * early, (early, late, len(was["walks"]))
    out = _hours(kind)
    early, late = _parts(out)
    assert out["own"] == len(out["walks"]) == out["refreezes"] and out["own"] in ((120,) if kind == "idle" else (59, 60))      # none but ours: one a minute without work, one in two minutes under load
    assert 0 < late <= 1.2 * early and sum(n for _m, n in out["walks"]) < 0.2 * sum(n for _m, n in was["walks"]), (early, late)
    assert out["made"] == 12000 and out["alive"] <= 250                                # what was garbage by a pass is gone, not frozen with the rest
    print("GC-QUIET", kind, "objects a full pass walks, first and last twenty minutes: before", _parts(was), "now", (early, late), "| full passes", len(was["walks"]), "->", len(out["walks"]))


def test_a_process_whose_loop_never_calls_is_collected_by_cpython_after_all():
    code = ("import gc, types\nfrom flliper.srt.pdflip import gc_instrument as G\nG.QUIET_NET = 20\ngc.set_threshold(50, 3, 3)\n"
            "G.arm_after_boot(types.SimpleNamespace(gc_warning_threshold_secs=0.0), 0)\nassert gc.get_threshold() == (50, 3, 3)\nG.round_tick()\nassert gc.get_threshold() == (50, 3, 20)\n"
            "n = gc.get_stats()[2]['collections']\nkeep = [[i] for i in range(400000)]\nprint('RESULT', gc.get_stats()[2]['collections'] - n)")
    r = subprocess.run([sys.executable, "-c", code], env={**os.environ, "FLLIPER_FORMHP": "1", "FLLIPER_FORMHP_GC_QUIET": "1"}, capture_output=True, text=True, timeout=300)
    assert "RESULT " in r.stdout and int(r.stdout.split("RESULT ")[1]) >= 1, r.stdout[-300:] + r.stderr[-1500:]


# -- when, on a collector of the test's own -------------------------------------------------------------------------------------------------------------------------------
class _Gc:
    """The collector as :class:`Quiet` sees it; this test process's heap is never frozen."""

    def __init__(self):
        self.threshold, self.count, self.did, self.on = (700, 10, 10), 0, [], True

    def get_threshold(self):
        return self.threshold

    def set_threshold(self, *t):
        self.threshold = t

    def get_count(self):
        return 0, 0, self.count

    def isenabled(self):
        return self.on

    def collect(self):
        self.did.append("collect")
        self.count = 0
        return 7

    def get_objects(self, generation=None):
        return [None] * 40

    def freeze(self):
        self.did.append("freeze")


@pytest.fixture
def rig(monkeypatch):
    fake, now = _Gc(), [0.0]
    monkeypatch.setattr(G, "gc", fake)
    monkeypatch.delenv(G.QUIET_ENV, raising=False)
    monkeypatch.setattr(G, "_CLOCK", dict(G._CLOCK, frozen=1000, refreezes=0))
    monkeypatch.setattr(G, "_QUIET_SAID", [False])
    monkeypatch.setattr(G, "_QUIET", None)
    q = G.quiet_start("TP0", {"FLLIPER_FORMHP": "1"})
    q.clock = lambda: now[0]
    q.last = q.since = 0.0
    return types.SimpleNamespace(gc=fake, now=now, q=q)


def test_a_due_pass_waits_until_there_was_no_work_for_a_while(rig):
    assert rig.gc.threshold == (700, 10, 10)                                           # nothing changes before a loop calls
    assert not G.quiet_idle(1) and rig.gc.threshold == (700, 10, G.QUIET_NET)
    rig.now[0] = 1.0
    assert not G.quiet_idle(1) and not G.quiet_due()                                   # CPython would not want one either
    rig.gc.count = 11
    assert G.quiet_due() and not G.quiet_idle(2)                                       # there was work since the last step
    rig.now[0] = 1.29
    assert not G.quiet_idle(2)
    rig.now[0] = 1.31
    rig.gc.on = False
    assert not G.quiet_idle(2)                                                         # somebody holds the collector off
    rig.gc.on = True
    assert G.quiet_idle(2) and rig.gc.did == ["collect", "freeze"] and not G.quiet_idle(2)
    assert G._CLOCK["frozen"] == 1040 and G._CLOCK["refreezes"] == 1                   # the exchange's line shows it


def test_with_work_all_the_time_it_runs_seldom(rig):
    G.round_tick()
    rig.gc.count = 500
    for t in range(0, 720, 2):
        rig.now[0] = float(t)
        G.round_tick()
        rig.gc.count = 500
    assert rig.q.passes == {"idle": 0, "busy": 5} and rig.gc.did == ["collect", "freeze"] * 5


def test_the_switch_turns_it_off_and_on_while_the_process_serves(rig, monkeypatch, caplog):
    before = []
    monkeypatch.setattr(G, "refreeze_if_due", lambda: before.append(1))
    G.round_tick()
    assert not before
    monkeypatch.setenv(G.QUIET_ENV, "0")
    rig.gc.count, rig.now[0] = 500, 1000.0
    with caplog.at_level(logging.INFO, logger=G.logger.name):
        G.round_tick()
        assert before == [1] and rig.gc.threshold == (700, 10, 10) and not G.quiet_due() and not G.quiet_idle() and "CPython's own schedule again" in caplog.text
        monkeypatch.setenv(G.QUIET_ENV, "1")
        G.round_tick()
    assert before == [1] and rig.gc.threshold == (700, 10, G.QUIET_NET) and not rig.gc.did       # the first pass under load a while after that


def test_the_line_says_time_objects_and_memory_once_a_minute_and_a_long_pass_at_once(rig, monkeypatch, caplog):
    monkeypatch.setattr(G, "memory_mib", lambda: (24100, 12))
    rig.q.memory = 24000
    ticks = [0.0]
    monkeypatch.setattr(G, "time", types.SimpleNamespace(perf_counter=lambda: ticks.append(ticks[-1] + took[0]) or ticks[-1], monotonic=time.monotonic))
    took = [0.008]
    with caplog.at_level(logging.INFO, logger=G.logger.name):
        for t, took[0] in ((1.0, 0.008), (30.0, 0.008), (40.0, 0.070), (99.0, 0.008), (101.0, 0.008)):
            rig.now[0] = t
            G.quiet_idle()
            rig.gc.count = 11
            G.quiet_idle()
    said = [r.getMessage() for r in caplog.records if "a full pass" in r.getMessage()]
    assert len(said) == 3 and said[0].startswith("FORMHP-GC-QUIET TP0: a full pass without work, 8.0 ms: 40 new objects put aside, 7 were garbage | since the start: 1 without work (longest 8.0 ms), 0 under load")
    assert said[0].endswith("| memory 24100 MiB (+100 since the start), 12 of it in the swap") and "without work, 70.0 ms" in said[1] and ": 5 without work (longest 70.0 ms)" in said[2]


def test_the_memory_of_a_real_process():
    whole, swap = G.memory_mib()
    assert whole > 5 and 0 <= swap <= whole


def test_only_a_form_b_server_and_only_where_the_start_froze(rig, monkeypatch):
    for env in ({}, {"FLLIPER_FORMHP": "0"}, {"FLLIPER_FORMHP": "1", "FLLIPER_PDFLIP_GC_FREEZE": "0"}, {"FLLIPER_PDFLIP_GC_FREEZE": "1"}):
        assert G.quiet_start("TP0", env) is None
        rig.gc.count = 500
        assert not G.quiet_due() and not G.quiet_idle() and not G.partner_idle(None, 0)
        monkeypatch.setattr(G, "refreeze_if_due", lambda: None)
        G.round_tick()
    assert rig.gc.threshold == (700, 10, 10) and not rig.gc.did


def test_a_collector_that_raises_never_ends_a_loop(rig, monkeypatch, caplog):
    G.round_tick()
    rig.gc.count, rig.now[0] = 500, 1000.0
    monkeypatch.setattr(rig.gc, "collect", lambda: 1 / 0)
    with caplog.at_level(logging.WARNING, logger=G.logger.name):
        for _ in range(3):
            assert not G.quiet_idle()
            G.round_tick()
    assert len([r for r in caplog.records if "ZeroDivisionError" in r.getMessage()]) == 1


# -- the loops ------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_a_partner_waits_a_moment_in_front_of_its_block(rig, tmp_path):
    from flliper.srt.formhp_peerwake import PeerWake

    pw = PeerWake(str(tmp_path / "wake"), 1)
    assert not G.partner_idle(pw, pw.mark())                                           # nothing due
    rig.gc.count = 11
    t0 = time.monotonic()
    assert G.partner_idle(pw, pw.mark()) and time.monotonic() - t0 >= G.QUIET_AFTER_S and rig.gc.did == ["collect", "freeze"]
    rig.gc.count = 11
    mark = pw.mark()
    t = threading.Timer(0.05, pw.poke)                                                 # the host rings: straight back to work
    t.start()
    t0 = time.monotonic()
    assert not G.partner_idle(pw, mark) and time.monotonic() - t0 < G.QUIET_AFTER_S and len(rig.gc.did) == 2
    t.join()
    assert not pw.still(mark, 5.0)


def test_the_detokenizer_collects_between_two_messages(rig, monkeypatch):
    from flliper.srt.managers import detokenizer_manager as D

    polled, sent, todo = [], [], [("a", 0), ("b", 11), ("c", 11), ("end", 0)]

    class Sock:
        def poll(self, ms):
            polled.append((todo[0][0], ms))
            return 1 if todo[0][0] == "b" else 0                                       # the next message is there already: no time for it

    def recv(_sock):
        name, _ = todo.pop(0)
        if name == "end":
            raise SystemExit
        rig.gc.count = todo[0][1]
        return name

    monkeypatch.setattr(D, "sock_recv", recv)
    monkeypatch.setattr(D, "sock_send", lambda _s, x: sent.append((x, len(rig.gc.did))))
    held = types.SimpleNamespace(__enter__=None)

    class Off:
        def __enter__(self):
            return held

        def __exit__(self, *a):
            return False

    me = types.SimpleNamespace(soft_watchdog=types.SimpleNamespace(disable=Off, feed=lambda: None), recv_from_scheduler=Sock(), send_to_tokenizer=None, _request_dispatcher=lambda x: x)
    with pytest.raises(SystemExit):
        D.DetokenizerManager.event_loop(me)
    assert polled == [("b", 300), ("c", 300)] and sent == [("a", 0), ("b", 0), ("c", 2)]


def test_the_tokenizers_loop_collects_once_no_request_is_on_its_way(rig):
    from flliper.srt.managers.mm_tokenize_offload import loop_lag_sampler

    work, seen = [True], []

    async def go():
        task = asyncio.ensure_future(loop_lag_sampler(period_s=0.01, at_work=lambda: work[0]))
        await asyncio.sleep(0.06)
        rig.gc.count = 11
        await asyncio.sleep(0.06)
        seen.append(list(rig.gc.did))                                                  # at work, and the last one is not long ago
        work[0] = False
        await asyncio.sleep(0.1)
        seen.append(list(rig.gc.did))
        task.cancel()

    asyncio.run(go())
    assert seen == [[], ["collect", "freeze"]]


def test_every_loop_calls_it_where_it_costs_least():
    from flliper.srt import formhp_peer_graph, formhp_worker_forward
    from flliper.srt.layers.moe import formhp_swap_cascade as SC
    from flliper.srt.layers.moe import formhp_v100_peer as V
    from flliper.srt.managers import scheduler as S
    from flliper.srt.managers import tokenizer_manager as T

    src = inspect.getsource(S.Scheduler.on_idle)
    assert src.index("if not self.is_fully_idle():") < src.index("self._check_tree_cache_bounded()") < src.index("_gci_idle.quiet_idle(") < src.index("self.maybe_sleep_on_idle()")
    assert 'return "gc_pass_due"' in inspect.getsource(S.Scheduler._idle_quiet_why)    # the loop goes on stepping until it ran
    assert "_gci.round_tick()" in inspect.getsource(SC.CascadeSwapDriver._refreeze)
    for text, before in ((inspect.getsource(V), "        _gci.partner_idle(pw, mark)"), (inspect.getsource(formhp_worker_forward), "                            _gci.partner_idle(_pw, _mark)")):
        lines = text.splitlines()
        at = [i for i, x in enumerate(lines) if x.startswith(before)]
        assert len(at) == 1 and ".wait_change(" in lines[at[0] + 1]
    assert "_gci.round_tick()" in inspect.getsource(formhp_peer_graph) and "_gci.round_tick()" in inspect.getsource(V)
    assert "loop_lag_sampler(at_work=lambda: bool(self.rid_to_state))" in inspect.getsource(T)


def test_the_switch_is_known_everywhere():
    from flliper.srt import environ, formhp_pf2b_switches as SW

    assert G.QUIET_ENV in SW.NAMES and environ.envs.FLLIPER_FORMHP_GC_QUIET.get() is True


# -- a count beside the other threads ------------------------------------------------------------------------------------------------------------------------------------
_BESIDE = r"""
import gc, sys, threading, time
from flliper.srt.pdflip import gc_instrument as G
ballast, errs, stop = [[i] for i in range(200_000)], [], threading.Event()
def item(i):
    if i % 10 == 0: time.sleep(0.001)                        # gives the lock away in the middle of the tuple
    return i
def build():
    while not stop.is_set():
        try: tuple(item(i) for i in range(200))
        except SystemError as e: errs.append(str(e))
t = threading.Thread(target=build, daemon=True); t.start()
if sys.argv[1] == "len": G.objects_tracked = lambda generation=None: len(gc.get_objects(generation))      # as it was
q, end, n = G.Quiet("test"), time.monotonic() + 3.0, 0
while time.monotonic() < end and not errs:
    q.run("idle"); G.objects_tracked(); n += 1; time.sleep(0.001)
stop.set(); t.join(10)
print(n, len(errs), errs[:1])
"""


@pytest.mark.parametrize("how, broken", [("len", True), ("as it is", False)])
def test_the_count_of_a_pass_does_not_end_another_thread(how, broken):
    """The Qwen's scheduler, 27.12.2026: "SystemError: tupleobject.c:909" while a second thread held the list of all objects. A thread that builds a tuple must stay its only owner."""
    done = subprocess.run([sys.executable, "-c", _BESIDE, how], capture_output=True, text=True, timeout=60, env=dict(os.environ))
    assert done.returncode == 0, done.stderr[-2000:]
    n, errors = (int(x) for x in done.stdout.strip().splitlines()[-1].split()[:2])
    assert n > 0 and (errors > 0) == broken, done.stdout


def test_the_count_is_the_one_of_before():
    import gc

    was = gc.isenabled()
    gc.disable()
    try:
        assert abs(G.objects_tracked() - len(gc.get_objects())) < 50 and abs(G.objects_tracked(2) - len(gc.get_objects(2))) < 50
    finally:
        if was:
            gc.enable()
