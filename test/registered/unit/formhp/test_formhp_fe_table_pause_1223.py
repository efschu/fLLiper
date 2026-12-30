# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223: writing the FEATURE-EFFECT table never pauses the round thread for 5 ms.

c12 / c13 (Mistral): the decode stood still 150-235 ms in the second the table was written, once a minute, with one session as with eight. The side
thread that closes the window was never started there (its only caller sat in the KV elastic tick), so the scheduler thread closed it; and one of the
~55 lines, ``cold_stream_major_faults``, walked the process's page tables (/proc/self/smaps_rollup): 165-193 of the 171-197 ms. The walk holds the
process's mmap lock, so it may not run beside a round on another thread either.
"""
from __future__ import annotations

import ast
import builtins
import inspect
import os
import random
import re
import sys
import textwrap
import threading
import time
import types

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_majflt_effect as mf  # noqa: E402

LIMIT_S = 0.005          # the order: the round thread's longest pause while the table is written
WALK_S = 0.165           # c13: the page walk of the 5090 rank
FEATURES = 60            # c13: 40-61 lines a table
IDLE_MOD = "flliper.srt.managers.scheduler_components.idle_sleeper"


class _Log:
    def __init__(self):
        self.lines = []

    def info(self, msg, *a):
        self.lines.append((threading.current_thread().name, msg % a if a else msg))

    warning = info

    def debug(self, *a, **k):
        pass

    def table(self):
        return [ln for _, ln in self.lines if ln.startswith("FEATURE-EFFECT name=")]


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    fe.reset_for_tests()
    mf._S.update(flt=None, t=None, cur=None, prev=None)
    mf._TH.clear()
    mf._PSS.update(v={}, t=None, t_try=None, quiet=None)
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT", "1")
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT_SIDE", "1")
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT_COLLECT_S", "0.05")
    monkeypatch.delenv("PROMETHEUS_MULTIPROC_DIR", raising=False)
    log = _Log()
    monkeypatch.setattr(fe, "logger", log)
    old = sys.getswitchinterval()
    sys.setswitchinterval(0.0002)     # the server's value (FLLIPER_GIL_SWITCH_INTERVAL_MS=0.2)
    yield log
    sys.setswitchinterval(old)
    fe.reset_for_tests()
    mf._PSS.update(v={}, t=None, t_try=None, quiet=None)


@pytest.fixture
def walks(monkeypatch):
    """The kernel's page walk: as long as in the server, without the GIL, every one recorded with its thread."""
    seen = []

    def walk():
        seen.append(threading.current_thread().name)
        time.sleep(WALK_S)
        return {"Swap": 0.0, "Pss_Anon": 3548.0, "Pss_File": 3421.0, "Pss_Shmem": 12093.0}

    monkeypatch.setattr(mf, "rollup_mib", walk)
    return seen


def _quiet(monkeypatch, state):
    monkeypatch.setitem(sys.modules, IDLE_MOD, types.SimpleNamespace(quiet_now=lambda: state[0]))


def _wait(pred, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.005)
    return False


def _batch(extend, rows=0):
    return types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_extend=lambda: extend), extend_num_tokens=rows)


def _full_table():
    """Every line of a busy minute at its largest: 60 features, each with a full metric (4096 samples), a component and counters, half of them with a
    verdict that takes percentiles itself; and the real line that used to walk the page tables."""
    rnd = random.Random(7)
    vals = [rnd.random() * 20 for _ in range(fe.MAX_SAMPLES)]

    def verdict(f, win_s):
        parts = [f"{q}={fe.fmt(fe.pct(f.samples['part'], q))}" for q in (0.5, 0.9, 0.99)]
        return "OK", "components read", " ".join(parts)

    for k in range(FEATURES):
        f = fe.register(f"feat-{k:02d}", "ms", 1.0, None, verdict_fn=verdict if k % 2 else None)
        f.samples["metric"] = vals[k:] + vals[:k]
        f.samples["part"] = list(vals)
        f.seen["metric"] = len(vals)
        f.counters.update({f"c{i}": float(i) for i in range(12)})
    mf.on_begin(now=0.0, flt=0)
    mf.note_batch(_batch(True, 4096))
    mf.on_begin(now=1.0, flt=0)
    mf.note_batch(_batch(False))
    mf.on_begin(now=2.0, flt=0)


_NULL = os.open(os.devnull, os.O_WRONLY)


def _round_step():
    """One round's host part as the table meets it: the pass start (:func:`formhp_pfgap.begin` books and asks for the window), then 40 driver-like
    calls that give the GIL away and need it back (~0.05 ms in all on a quiet interpreter: what it takes beyond that is waiting)."""
    mf.on_begin()
    mf.note_batch(_batch(False))
    fe.tick()
    for _ in range(40):
        os.write(_NULL, b"x")


def _longest_step_while_written(log, start_side=True):
    """The window is due at the first step; steps until every line is out (and the table's own second has passed). The longest one, in s."""
    fe._STATE["t0"] = fe._clock()
    _full_table()
    if start_side:
        assert fe.start_side()
        _wait(lambda: not fe._SIDE["wake"].is_set(), 1.0)
    for _ in range(50):
        _round_step()
    n0 = len(log.table())
    fe._STATE["t0"] = fe._clock() - 61.0
    worst, end = 0.0, time.monotonic() + 20.0
    while time.monotonic() < end:
        t = time.perf_counter()
        _round_step()
        worst = max(worst, time.perf_counter() - t)
        if len(log.table()) - n0 >= FEATURES + 1:
            return worst
    raise AssertionError(f"only {len(log.table()) - n0} lines of the table were written")


def _best_of(n, log, **kw):
    """A pause the table makes is there every time; one the machine makes (this box is shared) is not: the smallest of ``n`` tables."""
    got = []
    for _ in range(n):
        got.append(_longest_step_while_written(log, **kw))
        fe.reset_for_tests()
        if got[-1] < LIMIT_S:
            break
    return min(got), got


# -- the order ---------------------------------------------------------------------------------------------------------------------------------


def test_the_round_thread_never_pauses_5_ms_while_a_full_table_is_written(_fresh, walks):
    worst, got = _best_of(8, _fresh)
    assert worst < LIMIT_S, [f"{g * 1e3:.1f} ms" for g in got]
    writers = {who for who, ln in _fresh.lines if ln.startswith("FEATURE-EFFECT name=")}
    assert writers == {fe.SIDE_THREAD}       # the round thread wrote none of the lines
    assert walks == []                       # and nobody walked the page tables beside a round


def test_the_old_way_is_seen_by_this_measure(_fresh, walks, monkeypatch):
    """c12 / c13: no side thread, the close inline, the walk inside the line."""
    monkeypatch.setattr(mf, "where_text", lambda: f"swap_mib={mf.rollup_mib()['Swap']:.0f} ")
    worst, _ = _best_of(1, _fresh, start_side=False)
    assert worst > WALK_S
    assert walks == ["MainThread"]


def _longest_stretch(log, monkeypatch):
    """The side thread's CPU time between two of its pauses while it writes the full table, the longest one in s: the time every GIL release of the
    round may queue behind it. Its own CPU clock, so a busy machine does not lengthen it."""
    last, got = [None], []

    def mark():
        if threading.current_thread().name == fe.SIDE_THREAD:
            now = time.thread_time()
            last[0] = now if last[0] is None else last[0]
            got.append(now - last[0])

    def sleep(s):
        mark()
        time.sleep(s)
        if threading.current_thread().name == fe.SIDE_THREAD:
            last[0] = time.thread_time()

    monkeypatch.setattr(fe, "time", types.SimpleNamespace(sleep=sleep, perf_counter=time.perf_counter, monotonic=time.monotonic))
    info = log.info
    monkeypatch.setattr(log, "info", lambda *a: (mark(), info(*a)))
    _full_table()
    assert fe.start_side()
    fe._STATE["t0"] = fe._clock() - 61.0
    fe.tick()
    assert _wait(lambda: len(log.table()) >= FEATURES + 1, 60.0)
    return max(got)


def test_the_side_thread_never_works_5_ms_at_a_stretch(_fresh, walks, monkeypatch):
    assert _longest_stretch(_fresh, monkeypatch) < LIMIT_S


def test_a_table_in_one_piece_is_seen_by_this_measure(_fresh, walks, monkeypatch):
    """The side thread alone is not enough: without the slices the whole table stands before the round's next GIL request."""
    monkeypatch.setattr(fe, "SLICE_S", 1e9)
    assert _longest_stretch(_fresh, monkeypatch) > 4 * LIMIT_S


# -- who arms the thread -------------------------------------------------------------------------------------------------------------------------


def test_every_rank_arms_the_side_thread_before_its_scheduler_exists():
    from flliper.srt.managers import scheduler as S

    fn = ast.parse(textwrap.dedent(inspect.getsource(S.run_scheduler_process))).body[0]
    arm = [n.lineno for n in ast.walk(fn) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "_start_feature_effect_side"]
    made = [n.lineno for n in ast.walk(fn) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "Scheduler"]
    assert len(arm) == 1 and made and arm[0] < min(made)
    # at the function's own level (inside its try): no model, no KV elastic, no rank decides about it
    top = [n for n in fn.body if isinstance(n, ast.Try) and any(getattr(getattr(c, "func", None), "id", "") == "_start_feature_effect_side"
                                                              for c in ast.walk(n) if isinstance(c, ast.Call))]
    assert len(top) == 1 and not [n for n in ast.walk(top[0]) if isinstance(n, ast.If)]


def test_the_kv_elastic_hand_over_still_works_beside_it(_fresh, monkeypatch):
    from flliper.srt import formhp_side_elastic as se

    se._reset_for_tests()
    ran = []
    monkeypatch.setattr(se, "effect", lambda: ran.append(threading.current_thread().name))
    assert fe.start_side()
    th = fe._SIDE["thread"]
    se.effect_handover()
    assert fe._SIDE["thread"] is th          # one thread, whoever asks first
    assert _wait(lambda: ran) and set(ran) == {fe.SIDE_THREAD}
    se._reset_for_tests()


# -- the page walk: idle only, the figures with their age ------------------------------------------------------------------------------------------


def _fields(ln):
    return dict(re.findall(r"(\w+)=(\S+)", ln))


def _majflt_line(log):
    n0 = len(log.table())
    fe._STATE["t0"] = fe._clock() - 61.0
    mf.on_begin(flt=0)
    mf.note_batch(_batch(False))
    fe.tick()
    assert _wait(lambda: any("name=cold_stream_major_faults" in ln for ln in log.table()[n0:]))
    return _fields(next(ln for ln in log.table()[n0:] if "name=cold_stream_major_faults" in ln))


def _book_a_pass():
    for k in range(3):                       # the first booking is the third pass start: it closes the first pass's own iteration
        mf.on_begin(now=float(k), flt=0)
        mf.note_batch(_batch(False))
    assert mf.NAME in fe._FEATURES and mf.pss_collect in fe._COLLECTORS


def test_no_walk_under_load_and_no_made_up_number(_fresh, walks, monkeypatch):
    busy = [False]
    _quiet(monkeypatch, busy)
    _book_a_pass()
    assert fe.start_side()
    time.sleep(0.3)                          # six collector turns, none of them quiet
    f = _majflt_line(_fresh)
    assert walks == []
    assert [f[k] for k in ("swap_mib", "pss_anon_mib", "pss_file_mib", "pss_shmem_mib", "pss_age_s")] == ["-"] * 5, f
    assert int(f["rss_anon_mib"]) > 0 and int(f["rss_file_mib"]) > 0 and int(f["vmswap_mib"]) >= 0 and int(f["rss_shmem_mib"]) >= 0, f


def test_the_walk_runs_in_the_quiet_state_only_and_its_age_is_told(_fresh, walks, monkeypatch):
    monkeypatch.setattr(mf, "PSS_QUIET_S", 0.1)
    state = [True]
    _quiet(monkeypatch, state)
    _book_a_pass()
    assert fe.start_side()
    assert _wait(lambda: mf._PSS["t"] is not None)
    assert walks == [fe.SIDE_THREAD]
    state[0] = False
    mf._PSS["t"] -= 700.0                    # eleven busy minutes later: the same figures, their age beside them
    mf._PSS["t_try"] -= 700.0
    time.sleep(0.2)
    f = _majflt_line(_fresh)
    assert walks == [fe.SIDE_THREAD]         # due again, but the server is busy
    assert (f["swap_mib"], f["pss_anon_mib"], f["pss_file_mib"], f["pss_shmem_mib"]) == ("0", "3548", "3421", "12093"), f
    assert 700 <= int(f["pss_age_s"]) <= 760, f
    state[0] = True
    assert _wait(lambda: len(walks) == 2)    # quiet again: a fresh walk
    assert set(walks) == {fe.SIDE_THREAD}


def test_the_walk_waits_for_a_settled_quiet_state_and_keeps_its_distance(_fresh, walks, monkeypatch):
    monkeypatch.setattr(fe, "on_side", lambda: True)
    state = [True]
    _quiet(monkeypatch, state)
    now = [1000.0]
    monkeypatch.setattr(mf, "time", types.SimpleNamespace(monotonic=lambda: now[0], perf_counter=time.perf_counter))
    assert not mf.pss_collect()              # quiet since this moment
    now[0] += mf.PSS_QUIET_S - 0.1
    assert not mf.pss_collect()
    state[0] = False
    assert not mf.pss_collect()              # a request: the count starts over
    state[0] = True
    now[0] += 1.0
    assert not mf.pss_collect()
    now[0] += mf.PSS_QUIET_S
    assert mf.pss_collect() and len(walks) == 1
    now[0] += mf.PSS_EVERY_S - 1.0
    assert not mf.pss_collect() and len(walks) == 1
    now[0] += 2.0
    assert mf.pss_collect() and len(walks) == 2


def test_without_the_side_thread_nobody_walks(_fresh, walks, monkeypatch):
    """FLLIPER_FEATURE_EFFECT_SIDE=0 or a thread that did not start: the collectors run inline on the round path, the walk does not."""
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT_SIDE", "0")
    monkeypatch.setattr(mf, "PSS_QUIET_S", 0.0)
    _quiet(monkeypatch, [True])
    _book_a_pass()
    assert not fe.start_side()
    fe._STATE["t0"] = fe._clock() - 61.0
    lines = fe.tick()
    assert any("name=cold_stream_major_faults" in ln and "pss_age_s=- " in ln for ln in lines)
    assert walks == []


def test_the_line_never_opens_a_page_walk(_fresh, monkeypatch):
    """Not by the stand-in's name: the files the verdict really opens."""
    opened = []
    real = builtins.open

    def spy(path, *a, **k):
        opened.append(str(path))
        return real(path, *a, **k)

    monkeypatch.setattr(builtins, "open", spy)
    f = fe.register(mf.NAME, "majflt_per_prefill_pass", 0.0, None, verdict_fn=mf._verdict)
    f.counters["decode_passes"] = 3.0
    assert "top_threads=" in fe.line_for(f, 60.0)
    assert "/proc/self/status" in opened
    assert not [p for p in opened if "smaps" in p or p.endswith(("/maps", "/pagemap"))], opened


# -- the table itself ----------------------------------------------------------------------------------------------------------------------------


def test_one_failing_line_costs_no_other_line(_fresh):
    def broken(f, win_s):
        raise KeyError("gone")

    turns = []

    def live_dict(f, win_s):
        turns.append(1)
        if len(turns) < 3:
            raise RuntimeError("dictionary changed size during iteration")
        return "OK", "read at the third try", ""

    fe.register("a-first", "x", 0.0, None)
    fe.register("b-broken", "x", 0.0, None, verdict_fn=broken)
    fe.register("c-live", "x", 0.0, None, verdict_fn=live_dict)
    fe.register("d-last", "x", 0.0, None)
    for _ in range(2):
        for n in ("a-first", "b-broken", "c-live", "d-last"):
            fe._FEATURES[n].counters["k"] = 1.0
        fe._STATE["t0"] = fe._clock() - 61.0
        lines = fe.tick()
        assert [re.search(r"name=(\S+)", ln).group(1) for ln in lines] == ["a-first", "c-live", "d-last"]
    said = [ln for _, ln in _fresh.lines if "b-broken" in ln]
    assert len(said) == 1 and "KeyError" in said[0]


def test_a_due_window_is_handed_over_once(_fresh, monkeypatch):
    fe.register("cnt", "x", 0.0, None)
    assert fe.start_side()
    sets = []
    wake = fe._SIDE["wake"]
    monkeypatch.setattr(fe, "_clock", lambda: 1000.0)
    fe._STATE["t0"] = 900.0
    monkeypatch.setitem(fe._SIDE, "wake", types.SimpleNamespace(set=lambda: sets.append(1)))
    with fe._LOCK:                           # the close cannot finish: the bookings of a long round meanwhile
        for _ in range(100):
            fe.count("cnt", "k")
    assert sets == [1]
    monkeypatch.setitem(fe._SIDE, "wake", wake)
    assert _wait(lambda: any("name=cnt" in ln for ln in _fresh.table()))


def test_a_collector_is_never_put_to_sleep_inside_its_work(_fresh, monkeypatch):
    """It may hold its instrument's lock: the pause comes between two collectors, a percentile inside one does not sleep."""
    slept, inside = [], [False]
    real = time.sleep

    def sleep(s):
        if threading.current_thread().name == fe.SIDE_THREAD:
            slept.append(inside[0])
        real(s)

    monkeypatch.setattr(fe, "time", types.SimpleNamespace(sleep=sleep, perf_counter=time.perf_counter, monotonic=time.monotonic))
    ran = []

    def collector():
        inside[0] = True
        t = time.perf_counter()
        while time.perf_counter() - t < 3 * fe.SLICE_S:
            fe.pct([3.0, 1.0, 2.0], 0.5)
            fe.breathe()
        inside[0] = False
        ran.append(1)

    fe.add_collector(collector)
    assert fe.start_side()
    assert _wait(lambda: len(ran) >= 3)
    assert slept and not any(slept)


def test_the_side_thread_leaves_the_reserved_cpus_and_is_not_niced(_fresh, monkeypatch):
    from flliper.srt import formhp_bg_pin as bg

    reserved, pins = [()], []
    monkeypatch.setattr(bg, "reserved_cpus", lambda: reserved[0])
    monkeypatch.setattr(bg, "pin_background_thread", lambda name, nice=None: pins.append((threading.current_thread().name, name, nice)))
    assert fe.start_side()
    time.sleep(0.2)
    assert pins == []                        # nothing reserved yet: the thread starts before the CPU tier and the scheduler's own core exist
    reserved[0] = (0, 1, 7, 23)
    assert _wait(lambda: pins)
    time.sleep(0.2)
    assert pins == [(fe.SIDE_THREAD, fe.SIDE_THREAD, 0)]      # once per change
