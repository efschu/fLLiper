"""formhp-l3drain-1102: the SHUTDOWN path of kill_process_tree gives the children SIGTERM and at most ``graceful_s`` before SIGKILL, so the
storage owner's S104 L3-FINAL-DRAIN runs (203908 / 205149: "armed" but no drain line -- SIGKILL first). Real processes, CPU only."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

import pytest

DRIVER = textwrap.dedent(r'''
    import json, os, signal, subprocess, sys, time
    from flliper.srt.utils.common import kill_process_tree
    tmp, grace, kinds = sys.argv[1], float(sys.argv[2]), sys.argv[3].split(",")
    CHILD = {
        # S104's shape: the handler drains (0.6 s), writes its witness, re-raises SIGTERM
        "drain": "import signal,time,os,sys\n"
                 "def h(s,f):\n time.sleep(0.6); open(sys.argv[1]+'/drained','w').write('1'); signal.signal(signal.SIGTERM, signal.SIG_DFL); os.kill(os.getpid(), signal.SIGTERM)\n"
                 "signal.signal(signal.SIGTERM, h); open(sys.argv[1]+'/ready_drain','w').write('1')\n"
                 "while True: time.sleep(1)\n",
        "ignore": "import signal,time,sys\nsignal.signal(signal.SIGTERM, signal.SIG_IGN); open(sys.argv[1]+'/ready_ignore','w').write('1')\nwhile True: time.sleep(1)\n",
        "plain": "import time,sys\nopen(sys.argv[1]+'/ready_plain','w').write('1')\nwhile True: time.sleep(1)\n",
        # a handler that never finishes (a drain stuck on a lock): the deadline's SIGKILL takes it
        "stuck": "import signal,time,sys\ndef h(s,f):\n time.sleep(1000)\nsignal.signal(signal.SIGTERM, h); open(sys.argv[1]+'/ready_stuck','w').write('1')\nwhile True: time.sleep(1)\n",
        # review 82: the SIGTERM handler forks a grandchild (sleeps forever), writes its pid, and exits
        "forker": "import signal,time,os,sys,subprocess\n"
                  "def h(s,f):\n g=subprocess.Popen([sys.executable,'-c','import time\\nwhile True: time.sleep(1)']); open(sys.argv[1]+'/grandchild','w').write(str(g.pid)); os._exit(0)\n"
                  "signal.signal(signal.SIGTERM, h); open(sys.argv[1]+'/ready_forker','w').write('1')\n"
                  "while True: time.sleep(1)\n",
    }
    procs = {k: subprocess.Popen([sys.executable, "-c", CHILD[k], tmp]) for k in kinds}
    for k in kinds:
        while not os.path.exists(os.path.join(tmp, "ready_" + k)):
            time.sleep(0.02)
    t0 = time.monotonic()
    try:
        kill_process_tree(os.getpid(), include_parent=False, graceful_s=(grace if grace > 0 else None))
    except BaseException:
        for p in procs.values():  # never leave the children behind (a red run on an older tree)
            p.kill()
        raise
    for p in procs.values():
        p.wait(timeout=10)
    gpath = os.path.join(tmp, "grandchild")
    galive = None
    if os.path.exists(gpath):
        import psutil
        gpid = int(open(gpath).read())
        try:
            galive = psutil.Process(gpid).status() != psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            galive = False
        if galive:
            os.kill(gpid, 9)  # never leave it behind, whatever the verdict
    print(json.dumps({"ms": (time.monotonic() - t0) * 1000.0, "drained": os.path.exists(os.path.join(tmp, "drained")),
                      "grandchild_alive": galive,
                      "rc": {k: p.returncode for k, p in procs.items()}}))
''')


def _run(tmp_path, grace, kinds):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    out = subprocess.run([sys.executable, "-c", DRIVER, str(tmp_path), str(grace), ",".join(kinds)], capture_output=True, text=True,
                         timeout=60, env=env)
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_the_drain_runs_and_a_child_that_ignores_sigterm_is_killed_without_waiting(tmp_path):
    r = _run(tmp_path, 1.5, ["drain", "ignore", "plain"])
    assert r["drained"] is True, r                      # the SIGTERM handler finished its drain
    # SIGTERM ended drain and plain (psutil.wait_procs reaps them, so Popen sees 0, never -9); only the ignoring child got SIGKILL
    assert r["rc"]["ignore"] == -9 and r["rc"]["plain"] != -9 and r["rc"]["drain"] != -9, r
    # review 84 (1b): the SIGTERM-ignoring child costs no grace any more -- the drain child's 0.6 s, well below the 1.5-s grace
    assert 500 <= r["ms"] < 1400, r


def test_without_a_handler_the_shutdown_stays_fast(tmp_path):
    r = _run(tmp_path, 4.0, ["plain"])
    assert r["rc"]["plain"] != -9 and r["ms"] < 1000, r


def test_without_graceful_s_it_is_the_old_sigkill_path(tmp_path):
    r = _run(tmp_path, 0, ["drain", "plain"])
    assert r["drained"] is False and r["rc"]["drain"] == -9 and r["rc"]["plain"] == -9 and r["ms"] < 1000, r


def test_shutdown_grace_is_the_drain_budget_plus_one(monkeypatch):
    from flliper.srt.mem_cache import l3_final_drain as fd
    from flliper.srt.utils.common import shutdown_grace_s

    monkeypatch.delenv("FLLIPER_SHUTDOWN_GRACE_S", raising=False)
    assert shutdown_grace_s() == pytest.approx(fd.FINAL_DRAIN_S + 1.0)
    monkeypatch.setenv("FLLIPER_SHUTDOWN_GRACE_S", "0")
    assert shutdown_grace_s() == 0.0


def test_a_grandchild_forked_in_the_sigterm_handler_does_not_survive(tmp_path):
    """Review 82: the forker's SIGTERM handler forks a grandchild and exits -- the grandchild is reparented to the subreaper and
    killed by the re-enumeration after the wait."""
    r = _run(tmp_path, 1.0, ["forker", "plain"])
    assert r["grandchild_alive"] is False, r


def test_a_handler_that_never_finishes_is_killed_at_the_deadline(tmp_path):
    r = _run(tmp_path, 1.0, ["stuck"])
    assert r["rc"]["stuck"] == -9 and 950 <= r["ms"] < 3000, r
