# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode-rangstart-f (12.11.2026, Linie A): the ordered TEARDOWN of the foreign ranks (review: only the shutdown path, hosts REAPED, board stop, per exact pid).

``utils/common.kill_process_tree`` keeps the registered late ranks (``register_late_stop``, called by ``foreign_rank.launch_scheduler_rank``) out of its sweeps and stops them AFTER the host
side -- but ONLY in the SHUTDOWN path (``graceful_s``: the SIGTERM shutdown of the tokenizer manager, whose watchdog is stopped first); a crash path kills everything at once. Order:
the host side SIGKILLed and REAPED (a zombie still answers kill(pid, 0): the peers' stop predicate would see a live host), the registered hooks (the board stop), then
FLLIPER_LATE_STOP_EXIT_S for the late ranks to end by themselves, SIGTERM per exact pid, FLLIPER_LATE_STOP_KILL_S later SIGKILL. Real processes in a driver subprocess:
  A. a cooperative late rank probes the host with kill(pid, 0), sees it gone (only possible once the server reaped it) and ends by itself with rc 0 -- never signalled
  B. a stubborn late rank gets SIGTERM, then SIGKILL (windows 1 s / 1 s)
  C. FLLIPER_LATE_STOP=0 -> the old kill-all-at-once
  D. a rank that was never registered is killed with the host side like any child
  E. the launcher registers the pid of every foreign rank it starts
  F. a CRASH path (no graceful_s) kills the late rank at once too
  G. the hooks run once, after the host side is reaped and while the late rank still lives
  H. the board stop: ``request_board_stop`` sets the shutdown request on a real DetachBoard (the peers' stop predicate reads it)
Mutants: late ranks not partitioned out of the first kill (A red), the late stop never TERM/KILLing (B red), no reaping of the host side (A red).
"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from flliper.srt.entrypoints import foreign_rank as fr  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
COMMON = os.path.join(ROOT, "python", "flliper", "srt", "utils", "common.py")

COOPERATIVE = textwrap.dedent(
    """
    import os, sys, time
    host = int(sys.argv[1]); out = sys.argv[2]
    def alive(pid):          # the peers' predicate (formhp_detach.pid_alive): kill(pid, 0) -- a ZOMBIE still answers, until its parent reaped it
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
    while alive(host):
        time.sleep(0.02)
    open(out, "w").write("saw host gone\\n")
    sys.exit(0)
    """
)
STUBBORN = textwrap.dedent(
    """
    import signal, sys, time
    signal.signal(signal.SIGTERM, lambda *a: open(sys.argv[1], "a").write("term\\n"))
    time.sleep(120)
    """
)
HOSTCHILD = "import time\ntime.sleep(120)\n"

DRIVER = textwrap.dedent(
    """
    import os, signal, subprocess, sys, time, logging
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    sys.path.insert(0, {py!r})
    import flliper.srt.utils  # the package first (its init imports the real common); a mutant then replaces it under the same name
    {load_common}
    wd = {wd!r}
    host = subprocess.Popen([sys.executable, "-c", {host!r}])
    late = subprocess.Popen([sys.executable, "-c", {late!r}, str(host.pid), wd + "/late_out"] if {coop!r} else [sys.executable, "-c", {late!r}, wd + "/late_out"])
    other = subprocess.Popen([sys.executable, "-c", {host!r}])
    if {register!r}:
        common.register_late_stop(late.pid)
    if {hooks!r}:
        common.register_late_stop_hook(lambda: open(wd + "/hook_order", "a").write("hook host_reaped=%s late_alive=%s\\n" % (not os.path.exists("/proc/%d" % host.pid), late.poll() is None)))
    time.sleep(0.5)
    t0 = time.monotonic()
    common.kill_process_tree(os.getpid(), include_parent=False, wait_timeout=60, **{kw!r})
    print("DRIVER killed after %.1f s" % (time.monotonic() - t0))
    for name, p in (("host", host), ("late", late), ("other", other)):
        try:
            rc = p.wait(30)
        except Exception:
            rc = "alive"
        print("RC", name, rc)
    """
)
LOAD_REAL = "from flliper.srt.utils import common"
LOAD_MUT = (
    "import importlib.util as _u\n_s = _u.spec_from_file_location('flliper.srt.utils.common', {mut!r})\ncommon = _u.module_from_spec(_s)\n"
    "sys.modules['flliper.srt.utils.common'] = common\n_s.loader.exec_module(common)"
)


def _drive(tmp_path, *, late_src, coop, register=True, env=None, graceful=True, hooks=False, mutated=None):
    load = LOAD_REAL
    if mutated is not None:
        (tmp_path / "common_mut.py").write_text(mutated)
        load = LOAD_MUT.format(mut=str(tmp_path / "common_mut.py"))
    drv = tmp_path / "driver.py"
    drv.write_text(DRIVER.format(py=os.path.join(ROOT, "python"), wd=str(tmp_path), host=HOSTCHILD, late=late_src, coop=coop, register=register, hooks=hooks,
                                 kw=dict(graceful_s=1.0) if graceful else {}, load_common=load))
    e = {k: v for k, v in os.environ.items() if not k.startswith("FLLIPER_LATE_STOP")}
    e.update(env or {})
    e.setdefault("FLLIPER_LATE_STOP_EXIT_S", "20")
    p = subprocess.run([sys.executable, str(drv)], env=e, capture_output=True, text=True, timeout=120, cwd=str(tmp_path))
    out = p.stdout + p.stderr
    rcs = {ln.split()[1]: ln.split()[2] for ln in out.splitlines() if ln.startswith("RC ")}
    return out, rcs


def test_a_cooperative_late_rank_sees_the_reaped_host_gone_and_ends_by_itself(tmp_path):
    out, rcs = _drive(tmp_path, late_src=COOPERATIVE, coop=True)
    # the host side was SIGTERMed and then REAPED by the server (psutil wait), so the driver's own Popen.wait() finds no child any more and reports 0: both are "ended"
    assert rcs["late"] == "0" and rcs["host"] in ("-15", "0") and rcs["other"] in ("-15", "0"), (rcs, out)
    assert (tmp_path / "late_out").read_text() == "saw host gone\n"
    assert "1 of 1 late rank(s) ended by themselves" in out, out
    assert "-> SIGTERM" not in out and "-> SIGKILL" not in out


def test_a_stubborn_late_rank_gets_sigterm_then_sigkill(tmp_path):
    out, rcs = _drive(tmp_path, late_src=STUBBORN, coop=False, env={"FLLIPER_LATE_STOP_EXIT_S": "1", "FLLIPER_LATE_STOP_KILL_S": "1"})
    assert rcs["late"] == "-9" and rcs["host"] in ("-15", "0") and rcs["other"] in ("-15", "0"), (rcs, out)
    assert "still up 1 s after the host -> SIGTERM" in out and "still up 1 s after SIGTERM -> SIGKILL" in out, out
    assert (tmp_path / "late_out").read_text() == "term\n", "the late rank saw its SIGTERM before the KILL"


def test_switch_off_is_the_old_kill_everything(tmp_path):
    out, rcs = _drive(tmp_path, late_src=COOPERATIVE, coop=True, env={"FLLIPER_LATE_STOP": "0"})
    assert rcs["late"] == "-15" and "LATE-STOP" not in out and not (tmp_path / "late_out").exists(), (rcs, out)


def test_an_unregistered_rank_is_killed_with_the_host_side(tmp_path):
    out, rcs = _drive(tmp_path, late_src=COOPERATIVE, coop=True, register=False)
    assert rcs["late"] == "-15" and "LATE-STOP" not in out, (rcs, out)


def test_a_crash_path_without_graceful_s_kills_everything_at_once(tmp_path):
    out, rcs = _drive(tmp_path, late_src=COOPERATIVE, coop=True, graceful=False)
    assert rcs == {"host": "-9", "late": "-9", "other": "-9"} and "LATE-STOP" not in out and not (tmp_path / "late_out").exists(), (rcs, out)


def test_the_hooks_run_once_after_the_host_side_is_reaped_and_while_the_late_rank_lives(tmp_path):
    out, rcs = _drive(tmp_path, late_src=COOPERATIVE, coop=True, hooks=True)
    assert (tmp_path / "hook_order").read_text() == "hook host_reaped=True late_alive=True\n", (out, rcs)


def test_the_launcher_registers_the_pid_of_every_foreign_rank(tmp_path):
    from flliper.srt.utils import common

    entry = tmp_path / "entry.py"
    entry.write_text("import sys\nfrom multiprocessing.connection import Connection\na = dict(zip(sys.argv[1::2], sys.argv[2::2]))\nc = Connection(int(a['--ready-fd']), readable=False)\nc.send({'status': 'ready'})\nc.close()\n")
    spec = fr.ForeignRankSpec(tp_rank=3, python=sys.executable, wrapper="", entry=str(entry), bdf="b")
    proc, reader = fr.launch_scheduler_rank(spec, "/tmp/p.pkl")
    try:
        assert proc.pid in common.late_stop_pids()
        reader.poll(30)
        reader.recv()
    finally:
        proc.join(30)
        common._LATE_STOP_PIDS.discard(proc.pid)


def test_the_board_stop_sets_the_shutdown_request_the_peers_stop_predicate_reads(tmp_path):
    from flliper.srt import formhp_detach as D
    from flliper.srt.entrypoints import foreign_rank_gate as g

    board_path = str(tmp_path / "formhp-detach-testboot.board")
    board = D.DetachBoard(board_path, 5, create=True)
    assert not board.shutdown_requested()
    assert g.request_board_stop(shm_dir=str(tmp_path), world=5) is True
    assert board.shutdown_requested(), "the host's shared view sees the request"
    assert D.peer_stop_predicate(board, host_rank=0)() == D.SHUTDOWN_REASON
    assert g.request_board_stop(shm_dir=str(tmp_path / "empty-nowhere"), world=5) is False, "no board = False, no raise"


def test_gate_all_arms_the_board_stop_with_the_world_size():
    src = open(os.path.join(ROOT, "python", "flliper", "srt", "entrypoints", "foreign_rank_gate.py")).read()
    a = src.index("def gate_all(")
    assert "arm_board_stop(int(tp_size) + len([r for r in ranks if r >= int(tp_size)]))" in src[a:a + 3200]
    assert "register_late_stop_hook(request_board_stop)" in src


# ---------------------------------------------------------------------------------------------------------------- mutants
def _mutant_common(old, new):
    src = open(COMMON).read()
    assert src.count(old) == 1, old
    return src.replace(old, new)


def test_mutant_late_ranks_not_partitioned_out_is_red(tmp_path):
    mut = _mutant_common("            children = [c for c in children if c.pid not in _LATE_STOP_PIDS]\n", "            pass\n")
    out, rcs = _drive(tmp_path, late_src=COOPERATIVE, coop=True, mutated=mut)
    assert not (tmp_path / "late_out").exists(), "the mutant SIGTERMs the late rank with the host side: it never gets to see the host gone and end by itself (A pins the file)"


def test_mutant_late_stop_never_signals_is_red(tmp_path):
    mut = _mutant_common("        for p in left:\n            logger.info(\"LATE-STOP rank pid %d still up %.0f s after the host -> SIGTERM\", p.pid, exit_s)\n            try:\n                p.terminate()",
                         "        for p in []:\n            logger.info(\"LATE-STOP rank pid %d still up %.0f s after the host -> SIGTERM\", p.pid, exit_s)\n            try:\n                p.terminate()")
    out, rcs = _drive(tmp_path, late_src=STUBBORN, coop=False, mutated=mut, env={"FLLIPER_LATE_STOP_EXIT_S": "1", "FLLIPER_LATE_STOP_KILL_S": "1"})
    assert not (tmp_path / "late_out").exists(), "the mutant never sends SIGTERM (B pins that the rank saw it)"


def test_mutant_no_reaping_of_the_host_side_is_red(tmp_path):
    mut = _mutant_common("        for p in host_side:\n            try:\n                p.wait(timeout=0.5)\n            except (psutil.TimeoutExpired, psutil.NoSuchProcess, OSError):\n                pass\n",
                         "        pass\n")
    out, rcs = _drive(tmp_path, late_src=COOPERATIVE, coop=True, mutated=mut, env={"FLLIPER_LATE_STOP_EXIT_S": "2", "FLLIPER_LATE_STOP_KILL_S": "1"})
    assert not (tmp_path / "late_out").exists(), "without the reaping the zombie answers kill(pid, 0): the peer never sees the host gone, it is TERMed (A pins the file)"
