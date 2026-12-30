# SPDX-License-Identifier: Apache-2.0
"""Two V100s register another card's memory one after the other (barlink_iomap.Turns): their driver looks for that card at every page in a list both share, and together they are half as fast as one alone.

Each case names the fault it would find:

* two processes at once -> ``in_turn``: their registrations overlap;
* a process that dies with the lock keeps it -> ``dies``: the next one waits out its 60 s;
* a card whose driver is fast waits for the slow ones -> ``fast``;
* a registration that fails, or a turn that never comes, keeps everybody else out -> ``fails``, ``never``;
* the lock is taken but not around the driver's call -> ``driver_call``.
"""

from __future__ import annotations

import fcntl
import os
import signal
import subprocess
import sys
import threading
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt.distributed.device_communicators import barlink_bar1 as bb
from flliper.srt.distributed.device_communicators import barlink_iomap as iom
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

BIG = 456 << 20                                      # (a layer's experts on a 3080)


def free(path) -> bool:
    fd = os.open(path, os.O_RDWR | os.O_CREAT)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False
    finally:
        os.close(fd)


def turns(tmp_path, page_s=None):
    t = iom.Turns(str(tmp_path / "turn"))
    t.page_s = page_s
    return t


def test_in_turn_two_slow_ones_never_overlap(tmp_path):
    at, inside, seen = threading.Lock(), [0], []

    def work(t):
        for _ in range(4):
            with t.one(BIG):
                with at:
                    inside[0] += 1
                    seen.append(inside[0])
                time.sleep(0.01)
                with at:
                    inside[0] -= 1

    two = [turns(tmp_path, 3e-6), turns(tmp_path, 3e-6)]                 # (each opens the file itself, as two processes do)
    for t in two:
        t.SLOW_PAGE_S = 0.0                                              # (10 ms here are fast: they stay slow all the same)
    threads = [threading.Thread(target=work, args=(t,)) for t in two]
    [th.start() for th in threads]
    [th.join() for th in threads]
    assert seen == [1] * 8
    assert max(t.waited for t in two) >= 0.01


def test_a_process_that_dies_leaves_the_lock(tmp_path):
    path = tmp_path / "turn"
    child = subprocess.Popen([sys.executable, "-c", f"import fcntl, os, time; f = os.open({str(path)!r}, os.O_RDWR | os.O_CREAT); fcntl.flock(f, fcntl.LOCK_EX); print('has it', flush=True); time.sleep(60)"],
                             stdout=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == "has it"
        assert not free(path)
    finally:
        child.send_signal(signal.SIGKILL)
        child.wait()
        child.stdout.close()
    t, t0 = turns(tmp_path), time.monotonic()
    with t.one(BIG):
        assert not free(path)
    assert time.monotonic() - t0 < 5.0
    assert free(path)


def test_a_child_forked_meanwhile_does_not_keep_the_lock(tmp_path):
    t = turns(tmp_path)
    r, w = os.pipe()
    with t.one(BIG):
        pid = os.fork()
        if pid == 0:
            os.close(w)
            os.read(r, 1)                            # (lives on with a copy of the file until the parent says so)
            os._exit(0)
    try:
        assert free(tmp_path / "turn")
    finally:
        os.close(w)
        os.waitpid(pid, 0)
        os.close(r)


def test_a_fast_one_does_not_wait_for_the_slow_ones(tmp_path):
    held = os.open(tmp_path / "turn", os.O_RDWR | os.O_CREAT)
    fcntl.flock(held, fcntl.LOCK_EX)
    try:
        t = turns(tmp_path, 9e-8)
        with t.one(BIG):
            pass
        assert t.waited == 0.0
        assert t.page_s < t.SLOW_PAGE_S
        t.page_s = 3e-6
        with t.one(4 << 20):                         # a small piece does not wait, and says nothing about the driver
            pass
        assert (t.waited, t.page_s) == (0.0, 3e-6)
    finally:
        os.close(held)


def test_a_slow_one_is_known_by_the_clock_and_a_faster_driver_too(tmp_path):
    t = turns(tmp_path)
    t.TELLS = 4096 * 100
    with t.one(4096 * 100):
        time.sleep(0.002)
    assert t.page_s >= 2e-5
    t.page_s, t.SLOW_PAGE_S = 1.0, 1e-2              # (whatever it was before: the last one counts)
    with t.one(4096 * 100):
        pass
    assert t.page_s < 1e-2


def test_a_turn_that_never_comes(tmp_path, caplog):
    held = os.open(tmp_path / "turn", os.O_RDWR | os.O_CREAT)
    fcntl.flock(held, fcntl.LOCK_EX)
    try:
        t = turns(tmp_path)
        t.TURN_S = 0.05
        with caplog.at_level("WARNING"), t.one(BIG):
            pass
        assert "out of turn" in caplog.text and "somebody else" in caplog.text
        assert 0.05 <= t.waited < 5.0
        before, t.page_s = t.waited, 3e-6
        with t.one(BIG):                             # (80 pieces a start: whoever hangs is waited for once, not 80 times)
            pass
        assert t.waited == before
        assert not free(tmp_path / "turn")           # (whoever has it keeps it)
    finally:
        os.close(held)


def test_no_file_is_no_reason_to_stop(tmp_path, caplog):
    t = iom.Turns(str(tmp_path / "not there" / "turn"))
    with caplog.at_level("WARNING"), t.one(BIG):
        pass
    assert "FileNotFoundError" in caplog.text


def test_switched_off(tmp_path, monkeypatch):
    monkeypatch.setenv("FLLIPER_BARLINK_TURNS", "0")
    with turns(tmp_path).one(BIG):
        assert not (tmp_path / "turn").exists()


class Rt:
    def __init__(self, path, rc=0):
        self.path, self.rc, self.free = path, rc, []

    def cudaHostRegister(self, _at, _n, _flags):
        self.free.append(free(self.path))
        return self.rc

    def cudaGetLastError(self):
        return 0


@pytest.mark.parametrize("rc", [0, 2])
def test_the_drivers_call_is_made_with_the_lock_and_a_refusal_gives_it_back(tmp_path, monkeypatch, rc):
    from flliper.srt import formhp_registered

    said = []
    monkeypatch.setattr(iom, "TURNS", turns(tmp_path))
    monkeypatch.setattr(formhp_registered, "refused", lambda *a: said.append(a[:3]))
    cuda = bb._Cuda.__new__(bb._Cuda)
    cuda.rt = Rt(tmp_path / "turn", rc)
    if rc:
        with pytest.raises(bb.Bar1Unavailable):
            cuda.register_io(1 << 30, BIG)
    else:
        cuda.register_io(1 << 30, BIG)
    assert cuda.rt.free == [False]
    assert free(tmp_path / "turn")
    assert said == ([("another card's memory", BIG, 2)] if rc else [])
    assert (iom.TURNS.page_s is None) == bool(rc)
