# SPDX-License-Identifier: Apache-2.0
"""A server that is over ends, also when one of its threads never comes back.

Why. The main process of a server in a container is PID 1, and its own SIGKILL does nothing to it: it leaves through the interpreter's end, which waits for every thread that is no daemon and for the workers of
every pool. One stop in twenty-nine never got through there. All ranks had been gone for 98 seconds when ``docker stop`` lost its patience, and the log did not say which thread it was.
``utils.common.end_within`` sets the standard library's watchdog behind the last ``kill_process_tree``: the stack of every thread, then the end.

The real ``flliper/launch_server.py`` runs as ``__main__`` in a process of its own; only the server it would start is a stand-in that returns at once.

RED before: the two cases with a thread that never comes back, by the time limit of the process."""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import time

import pytest

DRIVER = textwrap.dedent(r'''
    import concurrent.futures, runpy, sys, threading, time, types
    import flliper.srt.utils.common                                 # the real one, before the stand-ins below
    kind, never = sys.argv[1], threading.Event()

    def nobody_sets_it():
        never.wait()

    def launch_server(server_args):
        if kind == "thread":
            threading.Thread(target=nobody_sets_it).start()
        elif kind == "pool":
            concurrent.futures.ThreadPoolExecutor(1).submit(nobody_sets_it)
        print("SERVER OVER", time.time(), flush=True)

    def stand_in(name, **kw):
        sys.modules[name] = m = types.ModuleType(name)
        m.__dict__.update(kw)

    stand_in("flliper.srt.entrypoints.http_server", launch_server=launch_server)
    stand_in("flliper.srt.server_args", prepare_server_args=lambda argv: types.SimpleNamespace(encoder_only=False, smg_grpc_mode=False, grpc_mode=False, use_ray=False))
    stand_in("flliper.srt.plugins", load_plugins=lambda: None)
    stand_in("flliper._compat_boot", link_state_dir=lambda: None)
    stand_in("flliper.srt.rank_template", start=lambda: False)      # it forks what the ranks are forked from: here is no rank, and it has tests of its own
    sys.argv = ["launch_server"]
    runpy.run_module("flliper.launch_server", run_name="__main__", alter_sys=True)
''')


def _start(kind, exit_s):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", FLLIPER_EXIT_S=exit_s)
    p = subprocess.Popen([sys.executable, "-c", DRIVER, kind], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    for line in p.stdout:
        if line.startswith("SERVER OVER"):
            return p, float(line.split()[2])
    raise AssertionError(p.communicate()[1][-2000:])


@pytest.mark.parametrize("kind", ["thread", "pool"])
def test_a_thread_that_never_comes_back_is_named_and_the_process_ends(kind):
    p, over = _start(kind, "2")
    try:
        _, err = p.communicate(timeout=30)
    finally:
        p.kill()
    assert 1.5 < time.time() - over < 15 and p.returncode == 1
    assert "Timeout (0:00:02)" in err and "nobody_sets_it" in err, err[-2000:]


def test_a_server_whose_threads_all_end_says_nothing(monkeypatch):
    p, over = _start("none", "")                                  # the default, 20 s
    try:
        _, err = p.communicate(timeout=30)
    finally:
        p.kill()
    assert p.returncode == 0 and time.time() - over < 15 and "Timeout (" not in err, err[-2000:]


def test_0_waits_for_as_long_as_it_takes():
    p, _ = _start("thread", "0")
    try:
        with pytest.raises(subprocess.TimeoutExpired):
            p.communicate(timeout=6)
    finally:
        p.kill()
        p.communicate()
