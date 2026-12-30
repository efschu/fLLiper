# SPDX-License-Identifier: Apache-2.0
"""formhp-schedcore-1104 (H4): the host rank's scheduler-main owns ONE WHOLE physical core.

Why (boot ..._1104_220450, b1c70c41c): ``FORMHP-BG-PIN thread=scheduler-main`` sat on cpus [17-21,24-29] -- the SMT siblings of
cores 1-5 and 8-13, every one of them the other hardware thread of a SCHED_FIFO door worker (FORMHP-CPU-RT, 16 threads on
[0-16,22,23,30,31]), shared with formhp-swapcpp, ~20 nice-5 helper threads, 8 PLE pread processes x 8 threads (20 us poll) and
the container (cpuset 0-7,16-23). Without RT: rq 0.16-0.67 ms per round, pace_x 2.2-2.6 (the host runs at half speed
inside the GPU window), bs6 41.3 ms against the best 37.0 ms with 25.2 ms "GIL-Warten" (DSTEP sleep_ms) and 13.0 ms scheduler CPU.

What: ONE core, both hardware threads, for scheduler-main alone (the thread that runs the scheduler loop AND the verify
prep / launch -- one thread identity). The topology is read at run time from sysfs (``topology/thread_siblings_list``,
``core_id``, ``cache/index3/shared_cpu_list`` -- the files lscpu reads), nothing is hard-coded:

  * :func:`claim` (host rank only, before the CPU tier is built): picks a core whose every hardware thread the process may use,
    takes a per-core ``flock`` (two processes never take the same core; a peer additionally sees the host's core in the
    reservation the host publishes on the detach board), and registers it in :mod:`flliper.srt.formhp_bg_pin`: the cpus are
    RESERVED there, so the CPU tier, the door poller, the warm-up predictors, every background thread, the PLE pread
    workers and the peer processes keep off it. The CPU tier gives exactly that one core (15 instead of 16 workers here).
  * :func:`on_main_pinned` (from ``pin_main_thread``): scheduler-main's affinity = the core; a light RT priority
    (``SCHED_FIFO`` prio 1 by default, ``SCHED_RESET_ON_FORK`` so no thread or child it starts inherits RT); the
    ``FORMHP-SCHED-CORE on`` line.
  * the guard thread (a background thread itself, off the core): every 50 ms the main thread's on-CPU time
    (``/proc/self/task/<tid>/schedstat``); above 90 % over 500 ms (a spin on its own core) the thread drops to SCHED_OTHER
    until the share is below it again, at least 2 s (:class:`DutyGuard`, the FORMHP-CPU-RT "give back and throttle" idea -- a
    long prefill reads the same and stays SCHED_OTHER, named as INFO); every second it checks that scheduler-main still sits
    on its core (a shrinking cpuset resets the affinity: SCHED_OTHER, ``rt=lost-core``, RT again once the pin holds) and
    :func:`sweep` moves any NEW thread / child process that inherited the core from scheduler-main onto the background cpus
    (everything again every 30 s).

Choice (auto): cores whose hardware threads are all allowed and not taken; preference = not in
``FLLIPER_FORMHP_SCHED_OWN_CORE_AVOID`` (e.g. a foreign container's cpuset) > the LAST L3 group (CCD) -- the FIRST one when a
guest seat is flagged (``FLLIPER_FORMHP_CPU_SEAT``: the seat rule keeps the LLM on CCD0) -- > the highest core id (the door
poller takes the lowest free cpu, the CPU tier's first worker the lowest core). ``FLLIPER_FORMHP_SCHED_OWN_CORE_ID`` forces a
core (lscpu CORE column); an impossible force falls back to auto by name. Fallback (old placement, named line): switch off,
unreadable topology, fewer than ``FLLIPER_FORMHP_SCHED_OWN_CORE_MIN_CORES`` usable cores, no core whose every thread is ours
(a cpuset holding one sibling per core), every candidate locked by another process. No SMT: the core is its one cpu (named).

Why RT at all on an exclusive core: the only things left that can queue before scheduler-main there are kernel threads
(kworker/ksoftirqd of those two cpus) and a thread that inherited the core before the next sweep; RT keeps the round's wake
(after ``d_wait``) ahead of them. The danger -- a RT thread that spins starves those kernel threads on its core -- is bounded
three ways: the duty guard (<= 0.55 s at 100 %), the kernel's RT throttle (sched_rt_runtime_us, named in the ON line) and the
sweep (nothing of ours stays on the core). No other thread of ours shares the core, so nothing of ours can be starved.

FEATURE-EFFECT ``sched-own-core`` (fed by FORMHP-DSTEP and FORMHP-GRAPHCLOCK rank 0, no extra clock read): the main thread's
run-queue wait per round (DSTEP ``rq_ms``, schedstat) against the state before (bs1 0.27 / bs2 0.41 / bs3 0.54 / bs6 0.67 ms,
H-1ms table 1.2), with pace_x (DSTEP), the "GIL-Warten" field of formb_ctx_probe_eval (DSTEP ``sleep_ms``), the scheduler CPU
(``cpu_ms``) and the door stage's price (GRAPHCLOCK ``door_wait_ms`` / ``cpu_rtt_layer_us``).

Switch ``FLLIPER_FORMHP_SCHED_OWN_CORE`` (default ON; 0 = the old FORMHP-BG-PIN placement), ``FLLIPER_FORMHP_SCHED_RT``
(fifo | rr | off, default fifo), ``FLLIPER_FORMHP_SCHED_RT_PRIO`` (1). Stdlib only.

Fremdprojekte: Linux ``sched_setaffinity`` / ``sched_setscheduler`` / ``SCHED_RESET_ON_FORK`` / ``flock`` (stdlib ``os`` /
``fcntl``); the core-isolation idea is the one of DPDK / SPDK lcore pinning and of the kernel's ``isolcpus`` (not usable from
inside a container); ``psutil`` / ``hwloc`` were looked at for the topology -- sysfs gives the three files directly.
"""

from __future__ import annotations

import collections
import dataclasses
import errno
import glob
import logging
import os
import re
import threading
import time
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence, Tuple

from flliper.srt import formhp_bg_pin as bg

logger = logging.getLogger(__name__)

MARK = "FORMHP-SCHED-CORE"
FEATURE = "sched-own-core"
#: run-queue wait per round of scheduler-main BEFORE H4 (H-1ms analysis table 1.2, medians of the 64-round medians, by bs)
RQ_REF_MS: Dict[int, float] = {1: 0.27, 2: 0.41, 3: 0.54, 6: 0.67}
#: target / physics of the run-queue wait per round on an own core (only kernel threads / IRQs may queue before it)
RQ_TARGET_MS = 0.05

_STATE: Dict[str, Any] = {}
_LOCK = threading.Lock()


def reset_for_tests() -> None:
    with _LOCK:
        fd = _STATE.get("lock_fd")
        g = _STATE.get("guard")
        _STATE.clear()
    if g is not None:
        g.stop.set()
    if fd is not None:
        try:
            os.close(fd)
        except OSError:
            pass
    bg.clear_sched_core()


def _env(name: str, default: Any) -> Any:
    try:
        from flliper.srt.environ import envs

        return getattr(envs, name).get()
    except Exception:  # noqa: BLE001 -- bare unit context: the default
        raw = os.environ.get(name)
        if raw is None or raw == "":
            return default
        if isinstance(default, bool):
            return raw.strip().lower() in ("1", "true", "yes", "y")
        return type(default)(raw)


def _parse_cpulist(s: str) -> List[int]:
    out: List[int] = []
    for part in str(s or "").strip().split(","):
        part = part.strip()
        if not part:
            continue
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# topology (sysfs = what lscpu reads)
# ---------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class Core:
    key: Tuple[int, int]      # (physical package, core id)
    core_id: int              # lscpu CORE column
    cpus: Tuple[int, ...]     # every hardware thread of the core (thread_siblings_list)
    ccd: int                  # index of its L3 group, sorted by lowest cpu (-1 = unknown)


def _read(path: str) -> Optional[str]:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def read_cores(sysfs: str = "/sys/devices/system/cpu") -> List[Core]:
    """The physical cores of this host (online cpus only), from sysfs. [] when unreadable."""
    sib: Dict[Tuple[int, ...], Tuple[int, int]] = {}
    l3: Dict[int, Tuple[int, ...]] = {}
    for p in glob.glob(os.path.join(sysfs, "cpu[0-9]*")):
        m = re.search(r"cpu(\d+)$", p)
        if not m:
            continue
        cpu = int(m.group(1))
        s = _read(os.path.join(p, "topology", "thread_siblings_list"))
        cid = _read(os.path.join(p, "topology", "core_id"))
        if s is None or cid is None:
            continue
        try:
            group = tuple(sorted(_parse_cpulist(s)))
            pkg = int(_read(os.path.join(p, "topology", "physical_package_id")) or 0)
            sib.setdefault(group, (pkg, int(cid)))
            shared = _read(os.path.join(p, "cache", "index3", "shared_cpu_list"))
            if shared is not None:
                l3[cpu] = tuple(sorted(_parse_cpulist(shared)))
        except ValueError:
            continue
    groups = sorted(set(l3.values()), key=min)
    out = []
    for cpus, (pkg, cid) in sib.items():
        g = l3.get(cpus[0])
        out.append(Core((pkg, cid), cid, cpus, groups.index(g) if g in groups else -1))
    return sorted(out, key=lambda c: c.cpus[0])


@dataclasses.dataclass
class Choice:
    core: Optional[Core]
    reason: str = ""               # fallback reason when core is None
    note: str = ""                 # e.g. an impossible force
    candidates: List[Core] = dataclasses.field(default_factory=list)
    usable: int = 0                # cores with at least one allowed cpu
    smt: int = 0                   # hardware threads of the chosen core


def choose(cores: Sequence[Core], allowed: Iterable[int], *, taken: Iterable[int] = (), avoid: Iterable[int] = (),
           forced: int = -1, min_cores: int = 4, seat: bool = False) -> Choice:
    """Pure policy (module doc). ``candidates`` = the preference order (the claim walks it until a lock holds)."""
    allowed, taken, avoid = set(int(c) for c in allowed), set(int(c) for c in taken), set(int(c) for c in avoid)
    if not cores:
        return Choice(None, "no-topology")
    usable = [c for c in cores if set(c.cpus) & allowed]
    if len(usable) < max(2, int(min_cores)):
        return Choice(None, f"few-cores usable={len(usable)}<min={max(2, int(min_cores))}", usable=len(usable))
    whole = [c for c in usable if set(c.cpus) <= allowed and not set(c.cpus) & taken]
    if not whole:
        return Choice(None, "no-whole-core (the cpuset holds no core with every hardware thread, or each one is taken)",
                      usable=len(usable))
    ccds = sorted({c.ccd for c in whole})
    pref_ccd = ccds[0] if seat else ccds[-1]

    def rank(c: Core) -> Tuple[int, int, int]:
        return (1 if set(c.cpus) & avoid else 0, 0 if c.ccd == pref_ccd else 1, -c.core_id)

    order = sorted(whole, key=rank)
    note = ""
    if forced is not None and int(forced) >= 0:
        hit = [c for c in order if c.core_id == int(forced)]
        if hit:
            order = hit + [c for c in order if c is not hit[0]]
        else:
            note = f"forced={int(forced)} refused (not a whole allowed free core) -> auto"
    return Choice(order[0], note=note, candidates=order, usable=len(usable), smt=len(order[0].cpus))


# ---------------------------------------------------------------------------------------------------------------------
# claim (host rank, once, before the CPU tier is built)
# ---------------------------------------------------------------------------------------------------------------------
def lock_path(lock_dir: str, cpus: Iterable[int]) -> str:
    """One lock file per core, named by its LOWEST cpu (unique per host; a core id may repeat across dies). The lock sits on the
    open file description, not the file: a stale file is harmless, a dead holder frees it. /dev/shm is per container (no
    --ipc=host on the formb container): two Form B hosts in DIFFERENT containers would not see each other's locks."""
    return os.path.join(lock_dir, f"flliper-sched-core-cpu{min(int(c) for c in cpus)}.lock")


def _try_lock(path: str) -> Optional[int]:
    import fcntl

    try:
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)  # O_CLOEXEC by default in Python: an exec'd child holds nothing
    except OSError:
        return None
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return None
    try:
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()}\n".encode())
    except OSError:
        pass
    return fd


def claimed() -> Optional[Dict[str, Any]]:
    return _STATE.get("claimed")


def claim(name: str = "scheduler-main", *, sysfs: str = "/sys/devices/system/cpu", allowed: Optional[Iterable[int]] = None,
          reserve: bool = True) -> Optional[Dict[str, Any]]:
    """Choose and lock the scheduler's own core; register + reserve it (``reserve``) in formhp_bg_pin. Logs ONE line (claim /
    fallback / off). Returns ``{"core", "cpus", "ccd", "smt", "lock"}`` or None. Never raises."""
    try:
        with _LOCK:
            if _STATE.get("claimed"):
                return _STATE["claimed"]
            if not _env("FLLIPER_FORMHP_SCHED_OWN_CORE", True):
                _STATE["mode"] = "off"
                logger.info("%s off (FLLIPER_FORMHP_SCHED_OWN_CORE=0): %s keeps the FORMHP-BG-PIN set (allowed minus the CPU tier), "
                            "no RT", MARK, name)
                return None
            if not _env("FLLIPER_FORMHP_MAIN_PIN", True):
                # H4 review F3: pin_main_thread does nothing with FLLIPER_FORMHP_MAIN_PIN=0 -- a claimed core would be given up by
                # the CPU tier and used by nobody
                _STATE["mode"] = "fallback"
                logger.info("%s fallback=main-pin-off (FLLIPER_FORMHP_MAIN_PIN=0: scheduler-main is not pinned, so no core is "
                            "claimed): %s runs unpinned as configured, no RT", MARK, name)
                return None
            allowed = sorted(set(int(c) for c in (os.sched_getaffinity(0) if allowed is None else allowed)))
            taken = set(bg.reserved_cpus())
            pc = str(_env("FLLIPER_FORMHP_DOOR_POLLER_CPUS", "") or "")
            taken |= set(_parse_cpulist(pc))  # an explicitly configured door poller cpu is not ours to take
            avoid = _parse_cpulist(str(_env("FLLIPER_FORMHP_SCHED_OWN_CORE_AVOID", "") or ""))
            seat_raw = str(_env("FLLIPER_FORMHP_CPU_SEAT", "") or "").strip().lower()
            ch = choose(read_cores(sysfs), allowed, taken=taken, avoid=avoid,
                        forced=int(_env("FLLIPER_FORMHP_SCHED_OWN_CORE_ID", -1)),
                        min_cores=int(_env("FLLIPER_FORMHP_SCHED_OWN_CORE_MIN_CORES", 4)),
                        seat=seat_raw in ("1", "true", "yes", "y"))
            if ch.core is None:
                _STATE["mode"] = "fallback"
                logger.info("%s fallback=%s allowed=%s: %s keeps the FORMHP-BG-PIN set (allowed minus the CPU tier), no RT",
                            MARK, ch.reason, allowed, name)
                return None
            lock_dir = str(_env("FLLIPER_FORMHP_SCHED_OWN_CORE_LOCK_DIR", "/dev/shm") or "/dev/shm")
            if not os.path.isdir(lock_dir):
                lock_dir = "/tmp"
            got = None
            for c in ch.candidates:
                p = lock_path(lock_dir, c.cpus)
                fd = _try_lock(p)
                if fd is not None:
                    got = (c, fd, p)
                    break
            if got is None:
                _STATE["mode"] = "fallback"
                logger.info("%s fallback=all-claimed candidates=%s (every whole core is locked by another process in %s): %s keeps "
                            "the FORMHP-BG-PIN set, no RT", MARK, [c.core_id for c in ch.candidates], lock_dir, name)
                return None
            c, fd, p = got
            info = {"core": c.core_id, "cpus": c.cpus, "ccd": c.ccd, "smt": len(c.cpus), "lock": p, "allowed": tuple(allowed)}
            _STATE.update(claimed=info, lock_fd=fd, mode="on")
        if reserve:
            bg.set_sched_core(c.cpus, c.core_id, allowed)
        smt_note = "" if len(c.cpus) > 1 else " (no SMT sibling: the core is its one cpu)"
        logger.info("%s claim core=%d cpus=%s ccd=%d smt=%d%s lock=%s usable_cores=%d candidates=%s%s -- reserved before the CPU "
                    "tier is built: the tier, the door poller, the predictors, the background threads, the PLE workers and the "
                    "peers keep off it", MARK, c.core_id, list(c.cpus), c.ccd, len(c.cpus), smt_note, p, ch.usable,
                    [x.core_id for x in ch.candidates[:6]], (" " + ch.note) if ch.note else "")
        return info
    except Exception as e:  # noqa: BLE001 -- a placement failure never breaks the construction
        logger.warning("%s fallback=error (%s: %s): the old placement holds", MARK, type(e).__name__, e)
        return None


# ---------------------------------------------------------------------------------------------------------------------
# RT for scheduler-main
# ---------------------------------------------------------------------------------------------------------------------
def _setsched(tid: int, policy: int, prio: int) -> None:
    os.sched_setscheduler(int(tid), int(policy), os.sched_param(int(prio)))


def _policy() -> Tuple[Optional[int], str, int]:
    want = str(_env("FLLIPER_FORMHP_SCHED_RT", "fifo") or "fifo").strip().lower()
    prio = max(1, int(_env("FLLIPER_FORMHP_SCHED_RT_PRIO", 1)))
    if want in ("0", "off", "no", "false", "cfs", "other"):
        return None, "off", prio
    if want == "rr":
        return os.SCHED_RR, "rr", prio
    return os.SCHED_FIFO, "fifo", prio


def apply_rt(tid: int) -> str:
    """Raise ``tid`` to the configured RT policy with SCHED_RESET_ON_FORK (threads / processes it starts later run
    SCHED_OTHER at nice 0, never inherit RT). Returns ``fifo/1`` / ``rr/1`` / ``off`` / ``cfs(refused ...)``."""
    pol, name, prio = _policy()
    if pol is None:
        _STATE["rt"] = "off"
        return "off"
    try:
        _setsched(tid, pol | os.SCHED_RESET_ON_FORK, prio)
        _STATE["rt"] = f"{name}/{prio}"
        _STATE["rt_want"] = (pol, prio)
    except OSError as e:
        why = errno.errorcode.get(e.errno or 0, str(e.errno))
        _STATE["rt"] = f"cfs(refused {why}: no CAP_SYS_NICE / RT budget)"
        _STATE["rt_want"] = None
    return _STATE["rt"]


def _demote(tid: int) -> None:
    try:
        _setsched(tid, os.SCHED_OTHER | os.SCHED_RESET_ON_FORK, 0)
    except OSError:
        pass


def _raise(tid: int) -> None:
    w = _STATE.get("rt_want")
    if w is None:
        return
    try:
        _setsched(tid, w[0] | os.SCHED_RESET_ON_FORK, w[1])
    except OSError:
        pass


class DutyGuard:
    """Pure duty bound of the RT scheduler-main: ``step(now_s, run_ns)`` with the thread's cumulative on-CPU ns returns
    ``"demote"`` when the on-CPU share over the last ``window_s`` reached ``duty`` (a spin on its own core would starve the
    core's kernel threads), ``"raise"`` once ``cooldown_s`` passed AND the share fell below ``duty`` again, else None."""

    def __init__(self, window_s: float = 0.5, duty: float = 0.9, cooldown_s: float = 2.0):
        self.window_s, self.duty, self.cooldown_s = float(window_s), float(duty), float(cooldown_s)
        self.samples: Deque[Tuple[float, float]] = collections.deque()
        self.demoted_at: Optional[float] = None
        self.demotes = 0
        self.raises = 0
        self.last_share = 0.0

    def share(self) -> float:
        if len(self.samples) < 2:
            return 0.0
        (t0, r0), (t1, r1) = self.samples[0], self.samples[-1]
        return (r1 - r0) / 1e9 / (t1 - t0) if t1 > t0 else 0.0

    def step(self, now: float, run_ns: float) -> Optional[str]:
        self.samples.append((float(now), float(run_ns)))
        while len(self.samples) > 2 and self.samples[-1][0] - self.samples[1][0] >= self.window_s:
            self.samples.popleft()
        full = self.samples[-1][0] - self.samples[0][0] >= self.window_s * 0.999
        s = self.share()
        self.last_share = s
        if self.demoted_at is None:
            if full and s >= self.duty:
                self.demoted_at = now
                self.demotes += 1
                return "demote"
            return None
        if now - self.demoted_at >= self.cooldown_s and s < self.duty:
            self.demoted_at = None
            self.raises += 1
            return "raise"
        return None


def _schedstat_run_ns(tid: int) -> Optional[float]:
    try:
        with open(f"/proc/self/task/{int(tid)}/schedstat", "rb") as f:
            return float(f.read().split()[0])
    except (OSError, ValueError, IndexError):
        return None


# ---------------------------------------------------------------------------------------------------------------------
# sweep: whatever inherited the core from scheduler-main moves off it
# ---------------------------------------------------------------------------------------------------------------------
def _children(pid: int) -> List[int]:
    out: List[int] = []
    try:
        for t in os.listdir(f"/proc/{pid}/task"):
            raw = _read(f"/proc/{pid}/task/{t}/children")
            if raw:
                out.extend(int(x) for x in raw.split())
    except OSError:
        pass
    return out


def _move_off(tid: int, core: set) -> bool:
    try:
        aff = set(os.sched_getaffinity(tid))
    except OSError:
        return False
    if not aff & core:
        return False
    new = sorted(aff - core) or bg.background_cpus(_STATE.get("claimed", {}).get("allowed") or None)
    if not new:
        return False
    try:
        os.sched_setaffinity(tid, new)
        return True
    except OSError:
        return False


#: qwen-1224: 0 = a thread scheduler-main starts stays on its core until the guard's next sweep, as before (formhp_pf2b_switches, read at every thread's start)
LEAVE_ENV = "FLLIPER_FORMHP_SCHED_CORE_LEAVE"


def leave_core() -> bool:
    """qwen-1224: the CALLING thread, just started (``formhp_thread_names``: in its bootstrap, before ``run``), goes off scheduler-main's core if it inherited it. The guard's sweep did that within a second -- a second in
    which the new thread computed on the core's other hardware thread beside a prompt's pass: 24.12.2026 the slot audit (1.3 s of work, one every 25 to 60 s) and a pass of 300 rows, 394 ms instead of 250; 797
    threads a serving hour started that way. True = it was on the core and left. Never raises; without an own core one attribute read."""
    try:
        core = bg.sched_core_cpus()
        if str(os.environ.get(LEAVE_ENV, "1")).strip().lower() in ("0", "false", "off", "no"):
            return False                                        # the sweep takes it, as before
        if not core or threading.get_native_id() == _STATE.get("main_tid") or not _move_off(threading.get_native_id(), set(core)):
            return False
        _STATE["left"] = int(_STATE.get("left", 0)) + 1
        return True
    except Exception:  # noqa: BLE001 -- the sweep takes it, as before
        return False


def sweep(main_tid: int, full: bool = True) -> Dict[str, int]:
    """Threads of this process except ``main_tid``, and threads of its child processes (/proc/.../children, three levels), whose
    affinity touches the core: the core's cpus are taken out (an affinity that was ONLY the core -- inherited from scheduler-main --
    becomes the background set). A CPU-tier worker (one cpu elsewhere) is never touched. ``full=False`` (the guard's 1-s tick)
    checks only tids / child pids it has not seen yet -- what scheduler-main started since the last sweep; ``full=True`` (at the
    pin and every FLLIPER_FORMHP_SCHED_OWN_CORE_SWEEP_FULL_S) checks everything again."""
    core = set(bg.sched_core_cpus())
    moved = {"threads": 0, "children": 0, "checked": 0}
    if not core:
        return moved
    seen_t = _STATE.setdefault("seen_tids", set())
    seen_p = _STATE.setdefault("seen_pids", set())
    try:
        tids = {int(t) for t in os.listdir("/proc/self/task")}
    except OSError:
        tids = set()
    todo = tids if full else tids - seen_t
    seen_t.intersection_update(tids)  # a dead thread's tid may come back for a new one
    seen_t.update(tids)
    for t in sorted(todo):
        if t == int(main_tid):
            continue
        moved["checked"] += 1
        if _move_off(t, core):
            moved["threads"] += 1
    level, walked = [os.getpid()], {os.getpid()}
    alive_p: set = set()
    for _ in range(3):
        nxt = []
        for p in level:
            for c in _children(p):
                if c in walked:
                    continue
                walked.add(c)
                alive_p.add(c)
                nxt.append(c)
                if not full and c in seen_p:
                    continue
                try:
                    ctids = [int(t) for t in os.listdir(f"/proc/{c}/task")]
                except OSError:
                    continue
                for t in ctids:
                    moved["checked"] += 1
                    if _move_off(t, core):
                        moved["children"] += 1
        level = nxt
    seen_p.intersection_update(alive_p)
    seen_p.update(alive_p)
    tot = _STATE.setdefault("swept", {"threads": 0, "children": 0})
    tot["threads"] += moved["threads"]
    tot["children"] += moved["children"]
    return moved


# ---------------------------------------------------------------------------------------------------------------------
# the guard thread
# ---------------------------------------------------------------------------------------------------------------------
class _Guard(threading.Thread):
    """Duty bound + core check + sweep for scheduler-main, every ``every`` s from a background thread (off the core). The RT
    state is derived each tick: RT only while (a) RT was granted at the pin, (b) the duty bound does not hold it down and
    (c) the thread still sits on its own core (H4 review F4: a shrinking cpuset resets its affinity to the new set, where the
    FIFO-1 door workers spin -- equal FIFO priorities do not time-slice). ``read_run`` / ``read_aff`` / ``set_aff`` are
    injectable for tests; :meth:`tick` is the whole loop body."""

    def __init__(self, tid: int, read_run=None, read_aff=None, set_aff=None):
        super().__init__(name="formhp-sched-core-guard", daemon=True)
        self.tid = int(tid)
        self.stop = threading.Event()
        self.duty = DutyGuard(window_s=float(_env("FLLIPER_FORMHP_SCHED_RT_WINDOW_MS", 500)) / 1e3,
                              duty=float(_env("FLLIPER_FORMHP_SCHED_RT_DUTY_PCT", 90)) / 100.0,
                              cooldown_s=float(_env("FLLIPER_FORMHP_SCHED_RT_COOLDOWN_MS", 2000)) / 1e3)
        self.every = max(0.01, float(_env("FLLIPER_FORMHP_SCHED_RT_GUARD_MS", 50)) / 1e3)
        self.guard_on = bool(_env("FLLIPER_FORMHP_SCHED_RT_GUARD", True))
        self.sweep_on = bool(_env("FLLIPER_FORMHP_SCHED_OWN_CORE_SWEEP", True)) and int(_env("FLLIPER_FORMHP_SCHED_OWN_CORE_SWEEP_MS", 1000)) > 0
        self.sweep_every = max(0.1, float(_env("FLLIPER_FORMHP_SCHED_OWN_CORE_SWEEP_MS", 1000)) / 1e3)
        self.full_every = max(self.sweep_every, float(_env("FLLIPER_FORMHP_SCHED_OWN_CORE_SWEEP_FULL_S", 30)))
        self.read_run = read_run or _schedstat_run_ns
        self.read_aff = read_aff or os.sched_getaffinity
        self.set_aff = set_aff or os.sched_setaffinity
        self.duty_down = False
        self.lost = False
        self.rt_now = _STATE.get("rt_want") is not None
        self.last_check = self.last_sweep = self.last_full = -1e18
        self.last_note = -1e18
        self.left_said, self.left_note = 0, -1e18

    def _core_ok(self, core: set) -> bool:
        try:
            return set(self.read_aff(self.tid)) == core
        except OSError:
            return False

    def tick(self, now: float) -> None:
        if _STATE.get("rt_want") is not None and self.guard_on:
            run = self.read_run(self.tid)
            if run is None:
                self.stop.set()  # the thread is gone
                return
            act = self.duty.step(now, run)
            if act == "demote":
                self.duty_down = True
                _STATE["rt_demotes"] = self.duty.demotes
                if now - self.last_note >= 60.0:
                    self.last_note = now
                    logger.info("%s rt-demote tid=%d on_cpu=%.0f%% over %.0f ms >= %.0f%% (a long prefill or a spin): SCHED_OTHER until "
                                "the share falls below it again, at least %.1f s; demotes=%d (expected once per long prefill; the core "
                                "is its own either way)", MARK, self.tid, 100 * self.duty.last_share, 1e3 * self.duty.window_s,
                                100 * self.duty.duty, self.duty.cooldown_s, self.duty.demotes)
            elif act == "raise":
                self.duty_down = False
        if now - self.last_check >= self.sweep_every:
            self.last_check = now
            core = set(bg.sched_core_cpus())
            if core:
                ok = self._core_ok(core)
                if not ok:
                    try:  # the pin again (EINVAL while the cpuset lacks the core: stays lost, retried every check)
                        self.set_aff(self.tid, sorted(core))
                    except OSError:
                        pass
                    ok = self._core_ok(core)
                if not ok and not self.lost:
                    self.lost = True
                    _STATE["rt_lost"] = int(_STATE.get("rt_lost", 0)) + 1
                    aff = "-"
                    try:
                        aff = sorted(self.read_aff(self.tid))
                    except OSError:
                        pass
                    logger.warning("%s rt=lost-core tid=%d affinity=%s is not the own core %s (cpuset changed?): SCHED_OTHER until "
                                   "the pin holds again (FIFO 1 beside the FIFO-1 door workers would block them)", MARK, self.tid,
                                   aff, sorted(core))
                elif ok and self.lost:
                    self.lost = False
                    logger.info("%s core regained tid=%d cpus=%s: RT again (unless the duty bound holds it)", MARK, self.tid, sorted(core))
        want = _STATE.get("rt_want") is not None and not self.duty_down and not self.lost
        if want != self.rt_now:
            (_raise if want else _demote)(self.tid)
            self.rt_now = want
        _STATE["rt_state"] = "rt" if want else ("lost-core" if self.lost else ("duty-demoted" if self.duty_down else "cfs"))
        if self.sweep_on and now - self.last_sweep >= self.sweep_every:
            self.last_sweep = now
            full = now - self.last_full >= self.full_every
            if full:
                self.last_full = now
            sweep(self.tid, full=full)
            left = int(_STATE.get("left", 0))
            if left > self.left_said and now - self.left_note >= 300.0:           # qwen-1224: whether FLLIPER_FORMHP_SCHED_CORE_LEAVE acts, and what is left for the sweep to find
                self.left_said, self.left_note = left, now
                logger.info("%s %d thread(s) scheduler-main started went off its core before their first line, %d were found there later by the sweep (%s=0 = all by the sweep; line at most every 5 min)",
                            MARK, left, int((_STATE.get("swept") or {}).get("threads", 0)), LEAVE_ENV)

    def run(self) -> None:
        try:
            bg.pin_background_thread(self.name)  # off the core like every other helper
        except Exception:  # noqa: BLE001
            pass
        self.last_full = time.monotonic()  # on_main_pinned just ran a full sweep
        while not self.stop.wait(self.every):
            try:
                self.tick(time.monotonic())
            except Exception:  # noqa: BLE001 -- the guard never dies of an instrument error
                logger.debug("%s guard tick raised", MARK, exc_info=True)


def _start_guard(tid: int) -> None:
    g = _Guard(tid)
    _STATE["guard"] = g
    g.start()


# ---------------------------------------------------------------------------------------------------------------------
# the ON line + the overlap audit
# ---------------------------------------------------------------------------------------------------------------------
def _rt_runtime() -> str:
    v = _read("/proc/sys/kernel/sched_rt_runtime_us")
    return v if v is not None else "-"


def audit() -> Tuple[Dict[str, List[int]], List[int]]:
    """(placements, overlap): the cpus of the CPU tier (every other reservation of this process), the PLE workers' placement and
    the background set, and which of them touch the scheduler's core (must be [])."""
    core = set(bg.sched_core_cpus())
    tier = [c for c in bg.local_reserved_cpus() if c not in core]
    with bg._RESERVED_LOCK:
        doubled = [c for c in core if bg._RESERVED.get(c, 0) > 1]  # somebody else reserved a cpu of the core as well
    base = (_STATE.get("claimed") or {}).get("allowed") or None
    ple, _nice = bg.worker_placement(base)
    bgc = bg.background_cpus(base)
    over = sorted((set(tier) | set(ple or ()) | set(bgc)) & core | set(doubled))
    return {"cpu_tier_cpus": tier, "ple_cpus": list(ple or []), "bg_cpus": bgc}, over


def on_main_pinned(tid: int, name: str = "scheduler-main") -> str:
    """From ``formhp_bg_pin.pin_main_thread`` (first pin onto the core): RT, the guard thread, the ON line. Never raises."""
    try:
        info = _STATE.get("claimed") or {"core": bg._SCHED.get("core"), "cpus": bg.sched_core_cpus()}
        _STATE["main_tid"] = int(tid)
        rt = apply_rt(tid)
        if _env("FLLIPER_FORMHP_SCHED_RT_GUARD", True) or _env("FLLIPER_FORMHP_SCHED_OWN_CORE_SWEEP", True):
            _start_guard(tid)
        pl, over = audit()
        line = (f"{MARK} on core={info.get('core')} cpus={list(info.get('cpus') or ())} rt={rt} cpu_tier_cpus={pl['cpu_tier_cpus']} "
                f"ple_cpus={pl['ple_cpus'] or 'unpinned'} bg_cpus={pl['bg_cpus']} thread={name} tid={int(tid)} "
                f"smt={len(info.get('cpus') or ())} guard=duty<{int(_env('FLLIPER_FORMHP_SCHED_RT_DUTY_PCT', 90))}%/"
                f"{int(_env('FLLIPER_FORMHP_SCHED_RT_WINDOW_MS', 500))}ms cooldown={int(_env('FLLIPER_FORMHP_SCHED_RT_COOLDOWN_MS', 2000))}ms "
                f"sweep={int(_env('FLLIPER_FORMHP_SCHED_OWN_CORE_SWEEP_MS', 1000))}ms rt_runtime_us={_rt_runtime()} "
                f"reset_on_fork=1 overlap={'none' if not over else over}")
        _STATE["on_line"] = line
        logger.info(line)
        if over:
            logger.warning("%s WARN the scheduler's core %s is also placed for %s -- double booking", MARK, list(bg.sched_core_cpus()), over)
        moved = sweep(tid, full=True)
        if moved["threads"] or moved["children"]:
            logger.info("%s sweep at pin: %d threads, %d child threads moved off the core", MARK, moved["threads"], moved["children"])
        return line
    except Exception as e:  # noqa: BLE001
        logger.warning("%s on-hook failed (%s: %s): the pin holds, RT / guard may be missing", MARK, type(e).__name__, e)
        return ""


def last_on_line() -> str:
    return str(_STATE.get("on_line", ""))


# ---------------------------------------------------------------------------------------------------------------------
# FEATURE-EFFECT sched-own-core
# ---------------------------------------------------------------------------------------------------------------------
def rq_ref_ms(bs: float) -> float:
    """The state before H4 for batch size ``bs`` (linear between the measured points, clamped at the ends);
    ``FLLIPER_FORMHP_SCHED_OWN_CORE_RQ_REF_MS`` > 0 replaces the table (an A/B window with the switch 0)."""
    try:
        o = float(_env("FLLIPER_FORMHP_SCHED_OWN_CORE_RQ_REF_MS", 0.0) or 0.0)
    except (TypeError, ValueError):
        o = 0.0
    if o > 0:
        return o
    ks = sorted(RQ_REF_MS)
    b = float(bs)
    if b <= ks[0]:
        return RQ_REF_MS[ks[0]]
    if b >= ks[-1]:
        return RQ_REF_MS[ks[-1]]
    for lo, hi in zip(ks, ks[1:]):
        if lo <= b <= hi:
            return RQ_REF_MS[lo] + (RQ_REF_MS[hi] - RQ_REF_MS[lo]) * (b - lo) / (hi - lo)
    return RQ_REF_MS[ks[-1]]


def _verdict(f, win_s):
    from flliper.srt import feature_effect as fe

    rq = f.samples.get("metric", [])
    p50 = lambda k: fe.pct(f.samples.get(k, []), 0.5)  # noqa: E731
    bs = p50("bs") or 1.0
    ref = rq_ref_ms(bs)
    info = _STATE.get("claimed")
    sw = _STATE.get("swept", {})
    extra = (f"own_core={info['core'] if info else '-'} cpus={list(info['cpus']) if info else '-'} rt={_STATE.get('rt', '-')} "
             f"rt_state={_STATE.get('rt_state', '-')} rt_demotes={int(_STATE.get('rt_demotes', 0))} rt_lost={int(_STATE.get('rt_lost', 0))} swept={int(sw.get('threads', 0))}/{int(sw.get('children', 0))} left_at_start={int(_STATE.get('left', 0))} "
             f"bs_p50={fe.fmt(bs)} rq_ref_ms={fe.fmt(ref)} pace_x_p50={fe.fmt(p50('pace_x'))} "
             f"gil_wait_ms_p50={fe.fmt(p50('gil_wait_ms'))} sched_cpu_ms_p50={fe.fmt(p50('sched_cpu_ms'))} "
             f"door_wait_ms_p50={fe.fmt(p50('door_wait_ms'))} cpu_rtt_layer_us_p50={fe.fmt(p50('cpu_rtt_layer_us'))} "
             f"mode={_STATE.get('mode', '-')} tid_match={_STATE.get('tid_match', '-')}")
    if not rq:
        return "NO_EFFECT", "no_DSTEP_line_in_the_window", extra
    p90 = fe.pct(rq, 0.9)
    if not info:
        return "OK", f"own_core_off_(reference)_rq_p90_{fe.fmt(p90)}", extra
    if p90 > ref:
        return "HARM", f"rq_p90_{fe.fmt(p90)}_>_before_{fe.fmt(ref)}_(something_queues_on_the_own_core)", extra
    if p90 <= RQ_TARGET_MS:
        return "OK", f"rq_p90_{fe.fmt(p90)}_<=_{fe.fmt(RQ_TARGET_MS)}", extra
    return "IMPL_GAP", f"rq_p90_{fe.fmt(p90)}_>_{fe.fmt(RQ_TARGET_MS)}_on_an_own_core_(kernel_threads/inherited_threads?)", extra


def _feature():
    from flliper.srt import feature_effect as fe

    if FEATURE not in fe._FEATURES:
        fe.register(FEATURE, "rq_ms_per_round", RQ_TARGET_MS, 0.0, cost="one_core_less_for_the_CPU_tier(door_wait/cpu_rtt)",
                    lower_is_better=True, physics_src="own_core:_only_kernel_threads/IRQs_queue_before_scheduler-main",
                    verdict_fn=_verdict)
    return fe


def dstep_note(rq_ms: Optional[float], sleep_ms: Optional[float], cpu_ms: Optional[float], pace_x: Optional[float],
               rows: Optional[int]) -> None:
    """One FORMHP-DSTEP line (medians / per-round values of its rounds). Never raises."""
    try:
        fe = _feature()
        if rq_ms is None:
            return
        fe.observe(FEATURE, float(rq_ms))
        for key, v in (("gil_wait_ms", sleep_ms), ("sched_cpu_ms", cpu_ms), ("pace_x", pace_x)):
            if v is not None and v == v:
                fe.observe(FEATURE, float(v), key=key)
        if rows:
            fe.observe(FEATURE, max(1.0, float(rows) / 8.0), key="bs")
        fe.set_active(FEATURE, 1 if _STATE.get("claimed") else 0)
        mt = _STATE.get("main_tid")
        if mt is not None:  # the DSTEP thread must be the pinned one (scheduler loop + verify launch = one thread identity)
            _STATE["tid_match"] = int(threading.get_native_id() == int(mt))
    except Exception:  # noqa: BLE001 -- an instrument never breaks the round
        pass


def graphclock_note(door_wait_ms: Optional[float], cpu_rtt_layer_us: Optional[float]) -> None:
    """One FORMHP-GRAPHCLOCK rank 0 line: the door stage's price of the core it gave. Never raises."""
    try:
        fe = _feature()
        if door_wait_ms is not None:
            fe.observe(FEATURE, float(door_wait_ms), key="door_wait_ms")
        if cpu_rtt_layer_us is not None:
            fe.observe(FEATURE, float(cpu_rtt_layer_us), key="cpu_rtt_layer_us")
    except Exception:  # noqa: BLE001
        pass
