# SPDX-License-Identifier: Apache-2.0
"""formhp-pinning-1027: every NON-tier runner of a Form B rank keeps off the CPU tier's cpus.

Measured (formhp-cpucold2-1026): ONE foreign runnable thread on ONE worker cpu = a door request from 84 us to 441-592 us.
Before this change only the swap-staging thread of the host process was pinned; the peer processes, the PLE pread worker
processes and the instrument / helper threads ran on any cpu. What is pinned here (CPU only, real child processes where
affinity is the subject, never a wall time):

  * the registry (stdlib-only ``formhp_bg_pin``): listeners, the published (peer-side) reservation, nothing reserved =
    nothing changes (affinity AND nice);
  * ``pin_tids`` / ``pin_process``: EVERY thread of a process (also one born later from a pinned thread) lands on the free
    cpus; the reservation going away restores the baseline;
  * the detach board carries the host's reserved cpus (192-bit mask behind a sequence word, torn read = None) and the
    host listener keeps it current; a peer process reads it on its heartbeat and pins itself;
  * the PLE pread worker processes get cpus + nice in their config, pin themselves before any thread exists and follow a
    reservation change made later (door poller / predictors reserve after the workers started);
  * the first line of every named background thread is the pin call (AST), the threads that are testable by running
    (heartbeat, peer health, pfhyb executor) call it.

Plain pytest, one file, never -n.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import threading
import time

import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

from flliper.srt import formhp_bg_pin as bg
from flliper.srt import formhp_detach as d

SRT = os.path.join(os.path.dirname(bg.__file__))
ALLOWED = sorted(os.sched_getaffinity(0))


def _need(n):
    if len(ALLOWED) < n:
        pytest.skip(f"needs {n} allowed cpus")


def _tids_affinity(pid):
    out = {}
    for t in os.listdir(f"/proc/{pid}/task"):
        try:
            out[int(t)] = sorted(os.sched_getaffinity(int(t)))
        except OSError:
            pass
    return out


def _child(code, *args, timeout=120):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    r = subprocess.run([sys.executable, "-c", textwrap.dedent(code), *map(str, args)], capture_output=True, text=True,
                       timeout=timeout, env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


@pytest.fixture(autouse=True)
def _clean_registry():
    before_local = dict(bg._RESERVED)
    before_pub = bg._PUBLISHED
    before_listeners = list(bg._LISTENERS)
    yield
    with bg._RESERVED_LOCK:
        bg._RESERVED.clear()
        bg._RESERVED.update(before_local)
        bg._PUBLISHED = before_pub
    with bg._LISTENERS_LOCK:
        bg._LISTENERS[:] = before_listeners


# ---------------------------------------------------------------------------------------------------------------------
# the registry
# ---------------------------------------------------------------------------------------------------------------------
def test_cpu_tier_reexports_the_registry_of_the_light_module():
    from flliper.srt.layers.moe import formhp_cpu_tier as T

    assert T._RESERVED is bg._RESERVED and T.reserve_cpus is bg.reserve_cpus
    assert T.pin_background_thread is bg.pin_background_thread and T.reserved_cpus is bg.reserved_cpus


def test_listener_runs_on_reserve_release_and_publish_and_bound_methods_are_weak():
    seen = []
    bg.add_listener(lambda: seen.append(bg.reserved_cpus()))
    bg.reserve_cpus([ALLOWED[0]])
    bg.release_cpus([ALLOWED[0]])
    assert bg.set_published_reserved([ALLOWED[1]]) is True
    assert bg.set_published_reserved([ALLOWED[1]]) is False  # unchanged: no listener call
    assert seen == [(ALLOWED[0],), (), (ALLOWED[1],)]

    class Owner:
        def __init__(self):
            self.n = 0

        def hook(self):
            self.n += 1

    o = Owner()
    bg.add_listener(o.hook)
    bg.reserve_cpus([ALLOWED[2 % len(ALLOWED)]])
    assert o.n == 1
    import gc

    del o
    gc.collect()
    bg.reserve_cpus([ALLOWED[0]])  # the dead weak listener is dropped, nothing raises
    assert not [r for r in bg._LISTENERS if isinstance(r, bg.weakref.WeakMethod) and r() is None]


def test_a_raising_listener_never_breaks_the_reservation():
    def boom():
        raise RuntimeError("x")

    bg.add_listener(boom)
    bg.reserve_cpus([ALLOWED[0]])
    assert ALLOWED[0] in bg.reserved_cpus()


def test_reserved_cpus_is_local_union_published():
    bg.reserve_cpus([ALLOWED[0]])
    bg.set_published_reserved([ALLOWED[1]])
    assert set(bg.reserved_cpus()) == {ALLOWED[0], ALLOWED[1]}
    assert bg.local_reserved_cpus() == (ALLOWED[0],)
    assert bg.background_cpus(ALLOWED[:3]) == [c for c in ALLOWED[:3] if c not in (ALLOWED[0], ALLOWED[1])]


def test_nothing_reserved_changes_nothing_not_even_nice(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_BG_PIN", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_BG_NICE", "5")
    assert not bg.reserved_cpus()
    box = {}

    def run():
        box["line"] = bg.pin_background_thread("t")
        box["aff"] = sorted(os.sched_getaffinity(0))
        box["nice"] = os.getpriority(os.PRIO_PROCESS, threading.get_native_id())

    base_nice = os.getpriority(os.PRIO_PROCESS, threading.get_native_id())
    t = threading.Thread(target=run)
    t.start()
    t.join()
    assert box["aff"] == ALLOWED and box["nice"] == base_nice and "unchanged" in box["line"]
    assert bg.pin_process("x") == ""  # no reservation, nothing applied before


def test_safe_pin_swallows_errors(monkeypatch):
    monkeypatch.setattr(bg, "pin_background_thread", lambda name: (_ for _ in ()).throw(RuntimeError("boom")))
    bg.safe_pin_background_thread("t")  # does not raise


def test_mask_roundtrip_and_range():
    cpus = (0, 1, 17, 63, 64, 100, 191)
    assert bg.decode_mask(bg.encode_mask(cpus)) == cpus
    assert bg.decode_mask(bg.encode_mask([])) == ()
    with pytest.raises(ValueError):
        bg.encode_mask([192])


# ---------------------------------------------------------------------------------------------------------------------
# threads of OTHER processes / of a peer process
# ---------------------------------------------------------------------------------------------------------------------
def test_pin_tids_pins_every_thread_of_another_process():
    _need(3)
    code = """
        import threading, time, os, sys
        stop = threading.Event()
        ts = [threading.Thread(target=stop.wait, daemon=True) for _ in range(4)]
        [t.start() for t in ts]
        print(os.getpid(), flush=True)
        sys.stdin.readline()
    """
    p = subprocess.Popen([sys.executable, "-c", textwrap.dedent(code)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         text=True)
    try:
        pid = int(p.stdout.readline())
        want = ALLOWED[2:]
        n = bg.pin_tids(pid, want, nice=3)
        aff = _tids_affinity(pid)
        assert n == len(aff) >= 5
        assert all(a == want for a in aff.values()), aff
        assert os.getpriority(os.PRIO_PROCESS, pid) >= 3
        assert bg.pin_tids(pid, []) == 0
    finally:
        p.stdin.write("\n")
        p.stdin.flush()
        p.wait(timeout=10)
    assert bg.pin_tids(p.pid, want) == 0  # the process is gone: no raise, nothing set


_PEER_SCRIPT = """
    import json, os, sys, threading
    from flliper.srt import formhp_bg_pin as bg
    reserved = json.loads(sys.argv[1])
    bg.capture_baseline()
    stop = threading.Event()
    ts = [threading.Thread(target=stop.wait) for _ in range(3)]
    [t.start() for t in ts]
    def aff():
        return {int(t): sorted(os.sched_getaffinity(int(t))) for t in os.listdir('/proc/self/task')}
    res = {'base': aff()}
    bg.set_published_reserved(reserved)
    res['line1'] = bg.pin_process('peer')
    res['pinned'] = aff()
    late = threading.Thread(target=stop.wait); late.start()   # born AFTER the pin, from a pinned thread
    res['late'] = aff()
    res['line_again'] = bg.pin_process('peer')                # same reservation: silent
    bg.set_published_reserved([])
    res['line2'] = bg.pin_process('peer')
    res['restored'] = aff()
    stop.set()
    print(json.dumps(res))
"""


def test_peer_process_pin_moves_all_threads_inherits_and_restores():
    _need(3)
    reserved = ALLOWED[:2]
    r = _child(_PEER_SCRIPT, json.dumps(reserved))
    free = ALLOWED[2:]
    assert all(a == ALLOWED for a in r["base"].values())
    assert r["pinned"] and all(a == free for a in r["pinned"].values()), r["pinned"]
    assert all(a == free for a in r["late"].values()), r["late"]
    assert f"cpus={free}" in r["line1"] and "threads=" in r["line1"]
    assert r["line_again"] == ""
    assert "baseline" in r["line2"]
    assert all(a == ALLOWED for a in r["restored"].values()), r["restored"]


def test_peer_process_pin_with_every_cpu_reserved_stays_unchanged_and_is_named():
    r = _child(_PEER_SCRIPT, json.dumps(ALLOWED))
    assert all(a == ALLOWED for a in r["pinned"].values())
    assert "no free cpu" in r["line1"]


def test_peer_process_pin_off_by_env(monkeypatch):
    _need(3)
    monkeypatch.setenv("FLLIPER_FORMHP_BG_PIN_PEER", "0")
    r = _child(_PEER_SCRIPT, json.dumps(ALLOWED[:2]))
    assert r["line1"] == "" and all(a == ALLOWED for a in r["pinned"].values())


# ---------------------------------------------------------------------------------------------------------------------
# the detach board carries the host's reservation
# ---------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def board(tmp_path):
    b = d.DetachBoard(str(tmp_path / "pin.board"), 3, create=True)
    yield b
    b.close()


def test_board_publish_read_roundtrip_and_never_published_is_none(board):
    assert board.read_reserved() is None
    board.publish_reserved([0, 1, 16, 31])
    assert board.read_reserved() == (0, 1, 16, 31)
    board.publish_reserved([])
    assert board.read_reserved() == ()
    board.publish_reserved([5])
    assert board.read_reserved() == (5,)
    assert int(board._u64[4]) % 2 == 0 and int(board._u64[4]) == 6  # three publishes after the empty first one
    with pytest.raises(ValueError):
        board.publish_reserved([192])
    # the header words 0..3 (magic, world, shutdown) are untouched
    assert not board.shutdown_requested() and int(board._u64[1]) == 3


def test_board_torn_write_reads_none_not_garbage(board):
    board.publish_reserved([1, 2, 3])
    board._u64[4] = int(board._u64[4]) + 1  # odd = a write in progress
    assert board.read_reserved() is None


def test_host_listener_keeps_the_board_current(board):
    bg.reserve_cpus([ALLOWED[0], ALLOWED[1]])
    pub = d.publish_reservations(board)
    assert pub is not None
    assert board.read_reserved() == bg.local_reserved_cpus()
    bg.reserve_cpus([ALLOWED[2 % len(ALLOWED)]])  # the door poller reserves later
    assert board.read_reserved() == bg.local_reserved_cpus()
    bg.release_cpus([ALLOWED[0]])
    assert ALLOWED[0] not in bg.local_reserved_cpus()
    assert board.read_reserved() == bg.local_reserved_cpus()


def test_a_published_board_failure_is_logged_not_raised(board, caplog):
    import logging

    d.publish_reservations(board)
    board.close()  # the mapping is gone
    with caplog.at_level(logging.WARNING):
        bg.reserve_cpus([ALLOWED[0]])  # the listener hits a closed board
    assert any("publish failed" in r.getMessage() for r in caplog.records)


def test_peer_process_reads_the_board_on_its_tick_and_pins_itself(board):
    _need(3)
    board.publish_reserved(ALLOWED[:2])
    code = """
        import json, os, sys, threading
        from flliper.srt import formhp_detach as d
        b = d.DetachBoard(sys.argv[1], 3, create=False)
        stop = threading.Event()
        ts = [threading.Thread(target=stop.wait) for _ in range(2)]
        [t.start() for t in ts]
        tick = d.peer_pin_tick(b, 1)
        tick()
        a1 = {int(t): sorted(os.sched_getaffinity(int(t))) for t in os.listdir('/proc/self/task')}
        b.publish_reserved([])   # (written from the reader here, standing in for the host)
        tick()
        a2 = {int(t): sorted(os.sched_getaffinity(int(t))) for t in os.listdir('/proc/self/task')}
        stop.set()
        print(json.dumps({'a1': a1, 'a2': a2}))
    """
    r = _child(code, board.path)
    free = ALLOWED[2:]
    assert all(a == free for a in r["a1"].values()), r["a1"]
    assert all(a == ALLOWED for a in r["a2"].values()), r["a2"]


def test_peer_tick_without_a_publication_changes_nothing(board):
    code = """
        import json, os, sys
        from flliper.srt import formhp_detach as d
        b = d.DetachBoard(sys.argv[1], 3, create=False)
        d.peer_pin_tick(b, 1)()
        print(json.dumps(sorted(os.sched_getaffinity(0))))
    """
    assert _child(code, board.path) == ALLOWED


def test_heartbeat_tick_hook_first_call_on_start_and_thread_pins_itself(board, monkeypatch):
    names = []
    monkeypatch.setattr(bg, "pin_background_thread", lambda name, nice=None: names.append(name) or "")
    ticks = []
    hb = d.Heartbeat(board, 1, 0.02, on_tick=lambda: ticks.append(threading.get_ident())).start()
    try:
        deadline = time.monotonic() + 5
        while len(ticks) < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        hb.stop()
    assert ticks[0] == threading.get_ident(), "the first tick runs on the starting thread (baseline capture)"
    assert len(ticks) >= 3 and ticks[1] != ticks[0]
    assert "formhp-detach-beat" in names


def test_heartbeat_tick_hook_failure_does_not_stop_the_beat(board):
    def bad():
        raise RuntimeError("x")

    hb = d.Heartbeat(board, 1, 0.02, on_tick=bad).start()
    try:
        s0 = board.beat_seq(1)
        time.sleep(0.2)
        assert board.beat_seq(1) > s0 + 2
    finally:
        hb.stop()


def test_peer_health_thread_pins_itself(board, monkeypatch):
    names = []
    monkeypatch.setattr(bg, "pin_background_thread", lambda name, nice=None: names.append(name) or "")
    mon = d.PeerHealthMonitor(board, [1], interval_s=0.02).start()
    try:
        deadline = time.monotonic() + 5
        while not names and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        mon.stop()
    assert names == ["formhp-detach-peer-health"]


def test_detach_seam_wires_the_publisher_on_the_host_and_the_tick_on_the_peer():
    import inspect

    src = inspect.getsource(d.detach_after_scheduler_init)
    assert 'on_tick=None if role == "host" else peer_pin_tick(board, rv.rank)' in src
    assert "publish_reservations(board)" in src
    assert src.index("Heartbeat(board, rv.rank, beat_s") < src.index("publish_reservations(board)")


# ---------------------------------------------------------------------------------------------------------------------
# the PLE pread worker processes
# ---------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def ple_file(tmp_path):
    p = tmp_path / "table.bin"
    p.write_bytes(os.urandom(64 * 128))
    return str(p)


def _ple(ple_file):
    from flliper.srt.models import qwen4_exp_ple_prefetch as pf

    return pf.PlePreadProcs([ple_file], 64, procs=2, threads=2, depth=2)


def test_ple_workers_pin_themselves_from_the_config_and_follow_a_later_reservation(monkeypatch, ple_file):
    _need(4)
    monkeypatch.setenv("FLLIPER_QWEN4_PLE_PREAD_DIRECT", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_BG_PIN", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_BG_NICE", "5")
    bg.reserve_cpus(ALLOWED[:2])  # the tier's workers
    w = _ple(ple_file)
    try:
        free1 = ALLOWED[2:]
        for pid in w.pids():
            aff = _tids_affinity(pid)
            assert aff and all(a == free1 for a in aff.values()), (pid, aff)
            assert os.getpriority(os.PRIO_PROCESS, pid) >= 5
        # the door poller and a predictor reserve AFTER the workers started: the listener re-pins them
        bg.reserve_cpus([ALLOWED[2]])
        free2 = ALLOWED[3:]
        for pid in w.pids():
            aff = _tids_affinity(pid)
            assert all(a == free2 for a in aff.values()), (pid, aff)
        # the same cpus again: nothing to do (no raise, same placement)
        bg.reserve_cpus([ALLOWED[2]])
        assert all(a == free2 for pid in w.pids() for a in _tids_affinity(pid).values())
    finally:
        w.close()
    bg.reserve_cpus([ALLOWED[3]])  # after close the listener is gone: no raise, nothing to re-pin
    assert not any(r for r in bg._LISTENERS if getattr(r, "__self__", None) is w)


def test_ple_workers_stay_unchanged_when_nothing_is_reserved(monkeypatch, ple_file):
    monkeypatch.setenv("FLLIPER_QWEN4_PLE_PREAD_DIRECT", "0")
    assert not bg.reserved_cpus()
    base_nice = os.getpriority(os.PRIO_PROCESS, os.getpid())
    w = _ple(ple_file)
    try:
        for pid in w.pids():
            assert all(a == ALLOWED for a in _tids_affinity(pid).values())
            assert os.getpriority(os.PRIO_PROCESS, pid) == base_nice
    finally:
        w.close()


def test_ple_workers_pin_off_by_env(monkeypatch, ple_file):
    _need(3)
    monkeypatch.setenv("FLLIPER_QWEN4_PLE_PREAD_DIRECT", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_BG_PIN_PLE", "0")
    bg.reserve_cpus(ALLOWED[:2])
    w = _ple(ple_file)
    try:
        bg.reserve_cpus([ALLOWED[2]])
        for pid in w.pids():
            assert all(a == ALLOWED for a in _tids_affinity(pid).values())
    finally:
        w.close()


def test_worker_place_self_unit(monkeypatch, capsys):
    from flliper.srt.models import qwen4_exp_ple_pread_worker as W

    assert W._place_self({}) == [] and W._place_self({"cpus": None, "nice": 5}) == []
    code = f"""
        import json, os, sys
        sys.path.insert(0, {os.path.dirname(W.__file__)!r})
        import qwen4_exp_ple_pread_worker as W
        parts = W._place_self({{"cpus": json.loads(sys.argv[1]), "nice": 4}})
        print(json.dumps({{"parts": parts, "aff": sorted(os.sched_getaffinity(0)),
                          "nice": os.getpriority(os.PRIO_PROCESS, 0)}}))
    """
    _need(3)
    r = _child(code, json.dumps(ALLOWED[2:] + [9999]))  # a cpu that is not allowed here is dropped
    assert r["aff"] == ALLOWED[2:] and r["nice"] >= 4 and any("cpus=" in p for p in r["parts"])
    r = _child(code, json.dumps([9998, 9999]))
    assert r["aff"] == ALLOWED and any("unchanged" in p for p in r["parts"])


# ---------------------------------------------------------------------------------------------------------------------
# the first line of the named background threads
# ---------------------------------------------------------------------------------------------------------------------
_PIN_CALLS = ("safe_pin_background_thread", "_pin_bg", "_pin_background")

#: (file below srt/, function that is the thread's body, thread name given to the pin)
SITES = [
    ("layers/moe/formhp_swap_cascade.py", "_worker", "formhp-reserve-pin"),
    ("layers/moe/formhp_swap_cascade.py", "_worker", "formhp-swap-peer"),
    ("layers/moe/formhp_swap_cascade.py", "run", "formhp-heat-dump"),
    ("formhp_hostmem.py", "run", "formhp-hostmem"),
    ("formhp_detach.py", "_run", "formhp-detach-beat"),
    ("formhp_detach.py", "_run", "formhp-detach-peer-health"),
    ("mem_ledger/corridor_trace.py", "_loop", "corridor-trace"),
    ("pdflip/rankstats.py", "_run", "pdflip-rankstats"),
    ("pdflip/park_demote.py", "_run", "pdflip-park-demote"),
    ("pdflip/mem_rank.py", "_run", "pdflip-mem-rank"),
    ("pdflip/d_turn_end_l2.py", "_run", "d-turn-end-l2"),
    ("utils/watchdog.py", "_watchdog_thread", "watchdog"),
    ("utils/watchdog.py", "_monitor_loop", "subprocess-watchdog"),
]


def _first_statements_pin(fn: ast.AST, thread: str) -> bool:
    for st in fn.body:
        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant):
            continue  # docstring
        if isinstance(st, (ast.Import, ast.ImportFrom)):
            continue
        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
            f = st.value.func
            name = f.id if isinstance(f, ast.Name) else getattr(f, "attr", "")
            if name in _PIN_CALLS and st.value.args and thread in ast.unparse(st.value.args[0]):
                return True
        if isinstance(st, (ast.While, ast.For, ast.Try, ast.With)):
            return False
    return False


@pytest.mark.parametrize("path,func,thread", SITES)
def test_background_thread_pins_before_it_does_anything(path, func, thread):
    with open(os.path.join(SRT, path)) as fh:
        tree = ast.parse(fh.read())
    fns = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == func]
    assert fns, f"{path}: no {func}"
    assert any(_first_statements_pin(f, thread) for f in fns), f"{path}: {func} does not pin {thread!r} first"


def test_pfhyb_executor_initializer_pins_its_thread(monkeypatch):
    from flliper.srt.layers.moe import formhp_cpu_tier as T
    from flliper.srt.layers.moe import formhp_pfhyb as P

    calls = []
    monkeypatch.setattr(T, "pin_background_thread", lambda name, nice=None: calls.append((name, nice)) or "")
    monkeypatch.setattr(P, "_EXEC", None)
    try:
        assert P.submit_cpu(lambda: 7).result(timeout=10) == 7
        assert calls == [("formhp-pfhyb-cpu", 0)]
    finally:
        ex = P._EXEC
        if ex is not None:
            ex.shutdown(wait=True)


def test_swap_cascade_helper_never_raises_and_names_the_thread(monkeypatch, caplog):
    from flliper.srt.layers.moe import formhp_cpu_tier as T
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    calls = []
    monkeypatch.setattr(T, "pin_background_thread", lambda name, nice=None: calls.append(name) or "")
    SC._pin_bg("formhp-heat-dump")
    assert calls == ["formhp-heat-dump"]
    monkeypatch.setattr(T, "pin_background_thread", lambda name, nice=None: (_ for _ in ()).throw(RuntimeError("x")))
    SC._pin_bg("formhp-heat-dump")  # swallowed (warning)
