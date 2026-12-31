# SPDX-License-Identifier: Apache-2.0
"""FORMHP-CRASH-END: when one process of the server fails, all of them are gone within seconds.

The main card of a DeepSeek-V4.1 server had run out of memory. Its rank said so at once and signalled the HTTP process, and that one stood for 71 s: 5 s for the cards to settle, then a py-spy of every rank, then 60 s for core
dumps of the cards that nobody had asked for, because no process had the pipe for one. Meanwhile every request hung, and the partner cards waited.

Here the real handler ends real processes: a small server that waits, and three ranks that hang and do not listen to SIGTERM, one of which signals it. And each wait in front of the end alone."""

import asyncio
import os
import signal
import subprocess
import sys
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import psutil  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import formhp_named_end as NE  # noqa: E402
from flliper.srt.managers import tokenizer_manager as T  # noqa: E402
from flliper.srt.utils import cudacore_pyspy_dump_utils as DU  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

RANK = """
import os, signal, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
time.sleep(0.5)
if sys.argv[1:]:
    open(sys.argv[1], "w").write(repr(time.time()))
    os.kill(os.getppid(), signal.SIGQUIT)
time.sleep(1000)
"""
SERVER = """
import os, signal, subprocess, sys, time, types
from flliper.srt.managers import tokenizer_manager as T
kind, stamp, rank = sys.argv[1:]
tm = T.TokenizerManager.__new__(T.TokenizerManager)
tm.rid_to_state, tm.crash_dump_folder, tm.crash_dump_performed, tm.crash_dump_request_list, tm._subprocess_watchdog = {}, "", False, [], None
exec(kind)
signal.signal(signal.SIGQUIT, T.SignalHandler(tm).running_phase_sigquit_handler)
ranks = [subprocess.Popen(["flliper::scheduler_TP%d" % i, "-c", rank, *([stamp] if not i else [])], executable=sys.executable) for i in range(3)]
print("PIDS", os.getpid(), *[r.pid for r in ranks], flush=True)
time.sleep(1000)
"""


def gone(pid):
    try:
        return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


IN_TIME, BY_ITSELF = "T.CRASH_END_S = 2.0; ", "T.CRASH_END_S = 1000.0; "
NUMBER_1 = "import psutil; kills = psutil.Process.kill; psutil.Process.kill = lambda p: None if p.pid == os.getpid() else kills(p); "      # (the kernel does not give a SIGKILL of its own to such a process)
KINDS = {
    "as it is": ("", ["a stack"] * 3),
    "the diagnostics hang": (IN_TIME + "T.TokenizerManager.dump_requests_before_crash = lambda self: time.sleep(1000)", ["has not ended in time"]),
    "the watch hangs": (IN_TIME + "tm._subprocess_watchdog = types.SimpleNamespace(stop=lambda: time.sleep(1000))", ["has not ended in time"]),
    "the diagnostics hang, and it is number 1 of its container": (IN_TIME + NUMBER_1 + "T.TokenizerManager.dump_requests_before_crash = lambda self: time.sleep(1000)", ["has not ended in time"]),
    "it is number 1 of its container": (BY_ITSELF + NUMBER_1, ["a stack"] * 3),
    "nobody reads the log any more": (IN_TIME + "T.logger.error = lambda *a, **k: time.sleep(1000)", []),
    "the diagnostics fail": (BY_ITSELF + "T.TokenizerManager.dump_requests_before_crash = lambda self: 1 / 0", ["the diagnostics failed"]),
    "nobody can say how long": (BY_ITSELF + "T.crash_dump_s = lambda tm: 1 / 0", ["how long the dumps may take is not known"] + ["a stack"] * 3),
}


@pytest.mark.parametrize("kind", KINDS)
def test_one_fails_and_all_are_gone_within_seconds(tmp_path, kind):
    """RED before: ``as it is`` took 65 s. What stands in front of the end may hang or fail, and it comes all the same: RED before, it never did."""
    how, says = KINDS[kind]
    stamp, spy = tmp_path / "failed at", tmp_path / "py-spy"
    spy.write_text("#!/bin/sh\necho a stack\n")
    spy.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CUDA_COREDUMP", "CUDA_ENABLE", "FLLIPER_CUDA_COREDUMP"))}
    server = subprocess.Popen([sys.executable, "-c", SERVER, how, str(stamp), RANK], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=tmp_path, env=dict(env, FLLIPER_PYSPY_BIN=str(spy)))
    pids, said = [], []
    try:
        for line in server.stdout:
            said.append(line)
            if line.startswith("PIDS"):
                pids = [int(x) for x in line.split()[1:]]
                break
        assert len(pids) == 4, "".join(said)
        until = time.time() + 120
        while time.time() < until and not (stamp.exists() and stamp.read_text() and all(map(gone, pids)) and server.poll() is not None):
            time.sleep(0.05)
        took = time.time() - float(stamp.read_text())
        assert all(map(gone, pids)), f"{[p for p in pids if not gone(p)]} still there after {took:.0f} s"
        assert took < 20, f"{took:.0f} s"
        out = server.stdout.read()
        assert [x for x in ("has not ended in time", "how long the dumps may take is not known", "the diagnostics failed", "a stack") for _ in range(out.count(x))] == says, out[-3000:]
    finally:
        for p in pids or [server.pid]:
            if not gone(p):
                os.kill(p, signal.SIGKILL)
        server.wait()


@pytest.fixture
def killed(monkeypatch):
    """-> who has killed the server, by the name of its thread. (Nobody has: this is the process the tests run in)"""
    by, kills = [], lambda _: by.append(threading.current_thread().name)
    monkeypatch.setattr(T, "CRASH_END_S", 0.4), monkeypatch.setattr(T, "kill_process_tree", kills), monkeypatch.setattr(os, "_exit", kills)
    yield by
    assert not [t.join(5) for t in threading.enumerate() if t.name == "crash-end" and (t.join(5) or t.is_alive())], "and nobody kills it later"


def manager(**kw):
    return types.SimpleNamespace(**{**dict(rid_to_state={}, crash_dump_folder="", _subprocess_watchdog=None, dump_requests_before_crash=lambda: None), **kw})


def test_an_event_loop_that_hangs_and_three_ranks_that_fail(monkeypatch, killed):
    """An open request has a second to hear why, by the loop the handler runs in. That loop hangs: the end comes, and once."""
    monkeypatch.setattr(NE, "WORDS_S", 1000.0), monkeypatch.setattr(NE, "GRACE_S", 1000.0)
    tm = manager(rid_to_state={"r": types.SimpleNamespace(finished=False)})

    async def serves():
        for _ in range(3):
            T.SignalHandler(tm).running_phase_sigquit_handler()
        assert killed == []
        time.sleep(1.5)

    asyncio.run(serves())
    assert killed == ["crash-end"]


def test_whoever_writes_a_dump_has_the_time_for_it(monkeypatch, killed):
    """The 0.4 s are over before the dump is, and it is not cut."""
    monkeypatch.setattr(T, "crash_dump_s", lambda tm: 1000.0, raising=False)
    T.SignalHandler(manager(dump_requests_before_crash=lambda: time.sleep(1.5))).running_phase_sigquit_handler()
    assert killed == ["MainThread"]


@pytest.fixture
def ranks(monkeypatch, tmp_path):
    """Two ranks, and what the diagnostics wait for. -> (their numbers, [s slept])"""
    slept = []
    monkeypatch.setattr(DU, "collect_scheduler_processes", lambda: [types.SimpleNamespace(pid=p, cwd=lambda: str(tmp_path)) for p in (71, 72)])
    monkeypatch.setattr(T, "collect_scheduler_processes", DU.collect_scheduler_processes)
    monkeypatch.setattr(T, "time", types.SimpleNamespace(sleep=slept.append))
    monkeypatch.setenv("CUDA_COREDUMP_PIPE", str(tmp_path / "pipe.%p"))
    for k in ("FLLIPER_CUDA_COREDUMP_BEFORE_CRASH", "FLLIPER_CUDA_COREDUMP_BEFORE_CRASH_WAIT_SECS", "FLLIPER_PYSPY_DUMP_BEFORE_CRASH", "FLLIPER_CUDA_COREDUMP"):
        monkeypatch.delenv(k, raising=False)
    return (71, 72), slept


def crash():
    tm = types.SimpleNamespace(crash_dump_folder="", crash_dump_performed=False)
    T.TokenizerManager.dump_requests_before_crash(tm)


def test_nobody_waits_for_a_core_dump_nobody_can_be_asked_for(ranks, monkeypatch):
    """RED before: 5 and 60 s."""
    looked = []
    monkeypatch.setattr(T, "pyspy_dump_schedulers", lambda scheduler_only: looked.append(scheduler_only))
    crash()
    assert ranks[1] == [] and looked == [True] and DU.user_coredump_pipes() == []
    assert T.crash_dump_s(None) == 0.0 and T.CRASH_END_S == 20.0


def test_a_core_dump_that_was_asked_for_is_waited_for(ranks, monkeypatch, tmp_path):
    """As before, where a process has the pipe: the card settles, the dump is asked for, and there is time to write it."""
    monkeypatch.setattr(T, "pyspy_dump_schedulers", lambda scheduler_only: None)
    os.mkfifo(tmp_path / "pipe.72")
    hears = os.open(tmp_path / "pipe.72", os.O_RDONLY | os.O_NONBLOCK)
    try:
        crash()
        assert os.read(hears, 8) == b"1" and ranks[1] == [5, 60.0]
        assert T.crash_dump_s(None) == 65.0, "whoever watches the end leaves it the time"
        monkeypatch.setenv("FLLIPER_CUDA_COREDUMP_BEFORE_CRASH", "0")
        ranks[1].clear()
        crash()
        assert ranks[1] == [] and T.crash_dump_s(None) == 0.0
    finally:
        os.close(hears)


def test_a_pipe_that_is_not_ours_to_look_at_is_none(ranks, monkeypatch, caplog):
    """The rank runs as somebody else: nothing can be asked for, and the end goes on."""
    monkeypatch.setattr(T, "pyspy_dump_schedulers", lambda scheduler_only: None)
    monkeypatch.setattr(DU.Path, "is_fifo", lambda self: (_ for _ in ()).throw(PermissionError(13, "Permission denied")))
    crash()
    assert ranks[1] == [] and T.crash_dump_s(None) == 0.0 and "No CUDA core dump of PID 72" in caplog.text


def test_a_rank_that_does_not_let_itself_be_looked_at(ranks, monkeypatch, tmp_path, caplog):
    """RED before: the end waited for its py-spy for ever. 71 says nothing at all, 72 nothing of its C code: that one's stack is there, and nobody waits for them one after the other."""
    spy = tmp_path / "py-spy"
    spy.write_text('#!/bin/sh\ncase "$*" in *--native*|*71) exec sleep 1000;; esac\necho the stack of 72\n')
    spy.chmod(0o755)
    monkeypatch.setenv("FLLIPER_PYSPY_BIN", str(spy))
    monkeypatch.setattr(DU, "PYSPY_S", 3.0, raising=False)
    t0 = time.monotonic()
    DU.pyspy_dump_schedulers(scheduler_only=True)
    assert time.monotonic() - t0 < 7.5 and caplog.text.count("said nothing for 3.0 s") == 3 and "All pyspy dump attempts failed for PID 71" in caplog.text and "the stack of 72" in caplog.text
