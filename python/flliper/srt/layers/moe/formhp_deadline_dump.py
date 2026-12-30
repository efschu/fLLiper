"""formhp-hang1135-1030: FORMHP-DEADLINE-DUMP -- name what the silent rank was doing BEFORE a peer deadline kills the boot.

formb206 (``boot_..._12725d3289_1030_112606``): TP0 (5090, host rank) logged round 4233, then nothing for
10 s; both peers raised ``FormhpPeerDeadline: arrival wait on rank 0 ... layer 3 of round 4234`` and the boot died. The
peers' message says only WHO went silent, not WHY -- a Python lock, a stream sync under a mutex, a host stall, or (what it
was, from ``gpucore.715`` with cuda-gdb) a device exception in the Marlin MoE decode kernel while the CUDA driver wrote its
GPU coredump. The host's own faulthandler output appeared only because the driver aborted the process in the end; a true
wedge (no abort) leaves nothing.

So, right before a deadline is raised, the waiting rank looks at the silent counterpart (once per counterpart pid,
cross-process via an O_EXCL marker, so two peers waiting on the same host dump it once):

1. ``gpu_core``: the counterpart's CUDA coredump file (``CUDA_COREDUMP_FILE`` with ``%p``/``%h``/``%t``) exists -- then the
   silence is a DEVICE EXCEPTION being written out, not a host lock (named in the line; read it with
   ``cuda-gdb -ex 'target cudacore <file>'``).
2. ``faulthandler``: a real-time signal to the counterpart, whose ``arm_self()`` registered ``faulthandler`` for it: the
   counterpart's C signal handler writes every thread's Python stack into ITS log (no GIL needed, works while its main
   thread sits in a CUDA call).
3. ``py-spy dump --native --pid`` of the counterpart (``resolve_pyspy_binary``), output into THIS rank's log -- native frames
   (driver, NCCL, a mutex) that faulthandler cannot show.

Never masks the deadline: every step is bounded and swallowed; the caller raises right after. Default ON;
``FLLIPER_FORMHP_DEADLINE_DUMP=0`` = Notaus. ``FLLIPER_FORMHP_DEADLINE_DUMP_PYSPY_S`` bounds the py-spy call (default 30 s).
"""

from __future__ import annotations

import logging
import os
import platform
import signal
import subprocess
import time
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

MARK = "FORMHP-DEADLINE-DUMP"
#: SIGUSR1 = barlink launch dump, SIGUSR2 = expert stats: a real-time signal of its own
DUMP_SIGNAL_OFFSET = 7
MARKER_DIR = "/tmp"

_armed: Dict[str, Any] = {}
_dumped: set = set()
#: formhp-unmapfix-1030: the process-wide pid resolver (the detach board's ``pid``), set by ``formhp_detach._wire_deadline_dump``.
#: ``FormhpPeerDeadline.__init__`` dumps through it, so EVERY raise site is covered -- formb207 the peers raised from
#: ``formhp_peer_graph._verdict`` (the C++ serve loop's device window), a site the exchange-level hook never saw: only the
#: ``armed`` lines were in the log.
_default_pid_of: Dict[str, Any] = {"fn": None}


def set_default_pid_of(fn: Optional[Callable[[int], int]]) -> None:
    _default_pid_of["fn"] = fn


def on_deadline_raised(counterparty: int, kind: str, expectation: str, waited_s: float) -> None:
    """Called from ``FormhpPeerDeadline.__init__``: dump the silent counterpart through the process-wide resolver (no resolver
    registered = a test / a process without a detach board: nothing). Never raises."""
    fn = _default_pid_of.get("fn")
    if fn is None:
        return
    try:
        dump_counterparty(counterparty, kind, expectation, waited_s, pid_of=fn)
    except Exception:  # noqa: BLE001
        pass


def _env(name: str, default: str) -> str:
    try:
        from flliper.srt.environ import envs

        return str(getattr(envs, name).get())
    except Exception:  # noqa: BLE001 -- the knob missing (a stub env): the process env, then the default
        return os.environ.get(name, default)


def on() -> bool:
    return _env("FLLIPER_FORMHP_DEADLINE_DUMP", "1").strip().lower() not in ("0", "false", "off", "no", "")


def pyspy_timeout_s() -> float:
    try:
        return max(1.0, float(_env("FLLIPER_FORMHP_DEADLINE_DUMP_PYSPY_S", "30")))
    except ValueError:
        return 30.0


def dump_signal() -> int:
    return int(signal.SIGRTMIN) + DUMP_SIGNAL_OFFSET


def arm_self() -> Optional[str]:
    """Register ``faulthandler`` for the dump signal in THIS process (into stderr = the boot log). Idempotent. Returns why it was not armed, or None.

    7xc5c4: ``all_threads=False`` -- the dump covers the signalled thread (the MainThread, which carries the serve loop) only. faulthandler walks the
    frames WITHOUT the GIL; walking another thread's frames while that thread builds and drops them (a busy release / worker thread) read a half-built
    frame and crashed the whole peer (SIGSEGV in ``_creator``, a follow-up damage of the dump, not a cause). The py-spy part of the dump (``--native``,
    out of process) still lists every thread."""
    if not on():
        return "off (FLLIPER_FORMHP_DEADLINE_DUMP=0)"
    if _armed.get("pid") == os.getpid():
        return None
    try:
        import faulthandler
        import sys

        faulthandler.register(dump_signal(), file=sys.stderr, all_threads=False, chain=False)
    except Exception as exc:  # noqa: BLE001 -- named; the py-spy part still works
        logger.warning("%s not armed in pid %d: %s: %s", MARK, os.getpid(), type(exc).__name__, exc)
        return f"{type(exc).__name__}: {exc}"
    _armed["pid"] = os.getpid()
    logger.info("%s armed: pid %d dumps its main thread stack on signal %d (all_threads=False; py-spy lists the rest) (a peer deadline on it sends it; "
                "FLLIPER_FORMHP_DEADLINE_DUMP=0 = Notaus)", MARK, os.getpid(), dump_signal())
    return None


def gpu_core_path(pid: int, template: Optional[str] = None) -> Optional[str]:
    """The counterpart's CUDA coredump file per ``CUDA_COREDUMP_FILE`` (None = no template / no ``%p`` in it)."""
    tpl = os.environ.get("CUDA_COREDUMP_FILE") if template is None else template
    if not tpl or "%p" not in tpl:
        return None
    return tpl.replace("%p", str(int(pid))).replace("%h", platform.node()).replace("%t", "*")


def _gpu_core_state(pid: int, template: Optional[str] = None) -> str:
    path = gpu_core_path(pid, template)
    if path is None:
        return "gpu_core=- (no CUDA_COREDUMP_FILE with %p)"
    if "*" in path:
        import glob

        hits = sorted(glob.glob(path))
        path = hits[-1] if hits else path
    try:
        st = os.stat(path)
    except OSError:
        return f"gpu_core=none ({path} absent: no device exception written by pid {pid})"
    return (f"gpu_core=WRITING {path} {st.st_size} B mtime_age_s={time.time() - st.st_mtime:.1f} -- the silent rank hit a "
            f"DEVICE EXCEPTION and the CUDA driver is writing its GPU coredump: not a host lock; read it with "
            f"cuda-gdb -batch -ex 'target cudacore {path}' -ex 'info cuda kernels' -ex 'p $errorpc'")


def _claim(pid: int, marker_dir: str) -> bool:
    """One dump per counterpart pid across processes (both peers wait on the same host)."""
    if pid in _dumped:
        return False
    _dumped.add(pid)
    try:
        fd = os.open(os.path.join(marker_dir, f"formhp-deadline-dump-{int(pid)}.claim"), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        return True
    except FileExistsError:
        return False
    except OSError:
        return True  # no marker dir: dump anyway (a duplicate beats none)


def dump_counterparty(counterparty: int, kind: str, expectation: str, waited_s: float, *,
                      pid_of: Optional[Callable[[int], int]], me: Optional[int] = None,
                      kill: Callable[[int, int], None] = os.kill,
                      run: Callable[..., Any] = subprocess.run,
                      pyspy: Optional[Callable[[], Optional[str]]] = None,
                      marker_dir: str = MARKER_DIR, core_template: Optional[str] = None) -> List[str]:
    """The three looks at the silent counterpart (module doc). Returns the steps taken (for the tests); never raises."""
    steps: List[str] = []
    try:
        if not on():
            return ["off"]
        if pid_of is None:
            logger.error("%s rank=%s counterparty=%d kind=%s waited_s=%.1f: no pid resolver wired (no detach board) -- "
                         "nothing to dump; expected %s", MARK, me, counterparty, kind, waited_s, expectation)
            return ["no_pid_resolver"]
        try:
            pid = int(pid_of(int(counterparty)) or 0)
        except Exception as exc:  # noqa: BLE001
            logger.error("%s counterparty=%d: pid lookup failed: %s: %s", MARK, counterparty, type(exc).__name__, exc)
            return ["pid_lookup_failed"]
        if pid <= 0 or pid == os.getpid():
            return ["no_pid"]
        if not _claim(pid, marker_dir):
            return ["claimed_elsewhere"]
        core = _gpu_core_state(pid, core_template)
        steps.append("gpu_core")
        logger.error("%s rank=%s counterparty=%d pid=%d kind=%s waited_s=%.1f expected=%s %s -- stacks follow "
                     "(faulthandler in the counterpart's log, py-spy --native here)",
                     MARK, me, counterparty, pid, kind, waited_s, expectation, core)
        try:
            kill(pid, dump_signal())
            steps.append("faulthandler")
        except Exception as exc:  # noqa: BLE001
            logger.error("%s pid=%d: dump signal failed: %s: %s", MARK, pid, type(exc).__name__, exc)
        if pyspy is None:
            from flliper.srt.utils.cudacore_pyspy_dump_utils import resolve_pyspy_binary as pyspy
        binary = pyspy()
        if binary is None:
            logger.error("%s pid=%d: py-spy not found (FLLIPER_PYSPY_BIN) -- only the faulthandler dump", MARK, pid)
            return steps
        argv = [binary, "dump", "--native", "--pid", str(pid)]
        try:
            res = run(argv, capture_output=True, text=True, timeout=pyspy_timeout_s())
            out = (getattr(res, "stdout", "") or "") + (getattr(res, "stderr", "") or "")
            logger.error("%s pid=%d py-spy rc=%s (%s):\n%s", MARK, pid, getattr(res, "returncode", "?"), " ".join(argv), out)
            steps.append("pyspy")
        except Exception as exc:  # noqa: BLE001 -- timeout / ptrace refused: named
            logger.error("%s pid=%d py-spy failed (%s): %s: %s", MARK, pid, " ".join(argv), type(exc).__name__, exc)
    except Exception as exc:  # noqa: BLE001 -- the deadline is raised by the caller in any case
        logger.error("%s failed: %s: %s", MARK, type(exc).__name__, exc)
    return steps
