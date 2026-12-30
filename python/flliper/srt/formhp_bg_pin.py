# SPDX-License-Identifier: Apache-2.0
"""formhp-pinning-1027: where the NON-tier runners of a Form B rank run -- off the CPU tier's hot cpus.

Stdlib only (no torch, no flliper import beyond ``environ``): the instrument threads of the scheduler, the peer processes
and the PLE pread workers all import this one small module; :mod:`flliper.srt.layers.moe.formhp_cpu_tier` re-exports the
registry (``reserve_cpus`` / ``release_cpus`` / ``reserved_cpus`` / ``background_cpus`` / ``pin_background_thread``) so
the callers of formhp-cpucold2-1026 keep their import path.

Why (measured, formhp-cpucold2-1026): a door request waits for every worker it handed work to; ONE foreign runnable thread
on ONE worker cpu turns a request from 84 us into 441-592 us. The CPU tier's cpus (workers, door poller, warm-up
predictors) are therefore RESERVED (:func:`reserve_cpus`, refcounted) and everything else keeps off them:

  * background THREADS of the host process: :func:`pin_background_thread` (affinity of the calling thread = allowed cpus
    minus the reserved ones, nice up), called as the first line of the thread;
  * the PEER PROCESSES (detach path): the reservations exist only in the host process, so the host PUBLISHES them on the
    detach board (``DetachBoard.publish_reserved``); a peer reads them (:func:`set_published_reserved`) and moves ALL its
    threads onto the free cpus (:func:`pin_process`, per-tid ``sched_setaffinity`` over ``/proc/<pid>/task``);
  * the PLE pread WORKER processes: the owner computes the free cpus and hands them to the worker in its config (the worker
    sets its own affinity + nice before it starts a thread); when the reservations change later (the door poller and the
    predictors reserve after the workers started) the owner re-pins the workers' threads through a reservation listener
    (:func:`add_listener`, :func:`pin_tids`).

Nothing changes when no cpu is reserved (CPU-only tests, Form B off): every function is then a no-op. Default ON
(``FLLIPER_FORMHP_BG_PIN``, ``FLLIPER_FORMHP_BG_PIN_PEER``, ``FLLIPER_FORMHP_BG_PIN_PLE``; nice ``FLLIPER_FORMHP_BG_NICE``).
"""

from __future__ import annotations

import collections
import inspect
import logging
import os
import threading
import weakref
from typing import Any, Callable, Iterable, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

# cpus held by a hot thread of THIS process (refcounted), and the ones a peer was told about by the host
_RESERVED: "collections.Counter[int]" = collections.Counter()
_RESERVED_LOCK = threading.Lock()
_PUBLISHED: Tuple[int, ...] = ()
_LISTENERS: List[Any] = []
_LISTENERS_LOCK = threading.Lock()


def _call_listeners() -> None:
    with _LISTENERS_LOCK:
        snap = list(_LISTENERS)
    for ref in snap:
        fn = ref() if isinstance(ref, weakref.ref) else ref
        if fn is None:
            with _LISTENERS_LOCK:
                if ref in _LISTENERS:
                    _LISTENERS.remove(ref)
            continue
        try:
            fn()
        except Exception:  # noqa: BLE001 - a placement hook never breaks the reservation itself
            logger.exception("FORMHP-BG-PIN reservation listener raised")


def add_listener(fn: Callable[[], None]) -> None:
    """``fn()`` runs after every change of the reserved set (bound methods are held weakly). Must not raise into the caller."""
    ref: Any = weakref.WeakMethod(fn) if inspect.ismethod(fn) else fn
    with _LISTENERS_LOCK:
        _LISTENERS.append(ref)


def remove_listener(fn: Callable[[], None]) -> None:
    with _LISTENERS_LOCK:
        for ref in list(_LISTENERS):
            if (ref() if isinstance(ref, weakref.ref) else ref) == fn:
                _LISTENERS.remove(ref)


def reserve_cpus(cpus: Iterable[int]) -> None:
    """Mark cpus as taken by a hot thread of the CPU tier (refcounted; :func:`release_cpus` undoes it)."""
    with _RESERVED_LOCK:
        _RESERVED.update(int(c) for c in cpus)
    _call_listeners()


def release_cpus(cpus: Iterable[int]) -> None:
    with _RESERVED_LOCK:
        _RESERVED.subtract(int(c) for c in cpus)
        for c in [c for c, n in _RESERVED.items() if n <= 0]:
            del _RESERVED[c]
    _call_listeners()


def local_reserved_cpus() -> Tuple[int, ...]:
    """The cpus a hot thread of THIS process holds (what the host publishes to its peers)."""
    with _RESERVED_LOCK:
        return tuple(sorted(_RESERVED))


def reserved_cpus() -> Tuple[int, ...]:
    """Local reservations plus the ones the host published to this (peer) process."""
    with _RESERVED_LOCK:
        return tuple(sorted(set(_RESERVED) | set(_PUBLISHED)))


def set_published_reserved(cpus: Iterable[int]) -> bool:
    """Peer side: the host's reserved cpus. True = the set changed (listeners ran)."""
    global _PUBLISHED
    new = tuple(sorted({int(c) for c in cpus}))
    with _RESERVED_LOCK:
        if new == _PUBLISHED:
            return False
        _PUBLISHED = new
    _call_listeners()
    return True


# formhp-schedcore-1104 (H4): the WHOLE physical core the host rank's scheduler-main owns (formhp_sched_core.claim). Its cpus are
# also in _RESERVED (so the background threads, the PLE workers and -- published on the detach board -- the peers keep off it);
# ``allowed`` = the process's cpus at the claim: the placement base for a thread / child that inherited the core from the
# pinned scheduler-main (its own affinity would be the core alone, and "core minus reserved" is empty).
_SCHED: dict = {}


def set_sched_core(cpus: Iterable[int], core: int, allowed: Iterable[int]) -> None:
    """Register (and reserve) the scheduler's own core. Called once by :func:`flliper.srt.formhp_sched_core.claim`."""
    cpus = tuple(sorted({int(c) for c in cpus}))
    if _SCHED:
        clear_sched_core()
    _SCHED.update(cpus=cpus, core=int(core), allowed=tuple(sorted({int(c) for c in allowed})))
    reserve_cpus(cpus)


def clear_sched_core() -> None:
    cpus = tuple(_SCHED.get("cpus", ()))
    _SCHED.clear()
    if cpus:
        release_cpus(cpus)


def sched_core_cpus() -> Tuple[int, ...]:
    """The cpus of the scheduler's own core (() = none claimed in this process)."""
    return tuple(_SCHED.get("cpus", ()))


def process_cpus(aff: Optional[Iterable[int]] = None, include_core: bool = False) -> List[int]:
    """The cpus a placement decision may start from: ``aff`` (default the calling thread's affinity). With a claimed scheduler
    core, an ``aff`` that lies INSIDE that core (a thread or child process the pinned scheduler-main started inherited it) is
    widened to the process's cpus at the claim, and the core itself is taken out (``include_core`` keeps it: a count of the
    process's cpus). No claim: ``aff`` unchanged -- the old behaviour bit for bit."""
    a = set(os.sched_getaffinity(0) if aff is None else (int(c) for c in aff))
    core = set(_SCHED.get("cpus", ()))
    if not core:
        return sorted(a)
    if a <= core:
        a = set(_SCHED.get("allowed", ())) or a
    return sorted(a if include_core else a - core)


def background_cpus(allowed: Optional[Iterable[int]] = None) -> List[int]:
    """Allowed cpus (default: the calling thread's affinity) that no CPU-tier hot thread holds (nor the scheduler's own core:
    it is reserved; an affinity inherited from the pinned scheduler-main widens to the process, :func:`process_cpus`)."""
    allowed = process_cpus(allowed)
    taken = set(reserved_cpus())
    return [c for c in allowed if c not in taken]


def pin_background_thread(name: str, nice: Optional[int] = None) -> str:
    """Call FROM the background thread itself (Linux affinity and nice are per thread). Env FLLIPER_FORMHP_BG_PIN (default
    on) / FLLIPER_FORMHP_BG_NICE (default 5). Returns the FORMHP-BG-PIN line it logged."""
    from flliper.srt.environ import envs

    if not envs.FLLIPER_FORMHP_BG_PIN.get():
        return ""
    nice = envs.FLLIPER_FORMHP_BG_NICE.get() if nice is None else int(nice)
    reserved = reserved_cpus()
    free = background_cpus()
    if not reserved:
        # formhp-pinning-1027: nothing reserved (CPU-only world, a process without a tier) -> NOTHING changes, nice included
        line = f"FORMHP-BG-PIN thread={name} unchanged (no CPU-tier cpus reserved in this process)"
        logger.debug(line)
        return line
    elif not free:
        line = f"FORMHP-BG-PIN thread={name} unchanged: every allowed cpu is a CPU-tier cpu {list(reserved)} (no free cpu)"
    else:
        try:
            os.sched_setaffinity(0, free)  # pid 0 = the calling THREAD on Linux
            line = f"FORMHP-BG-PIN thread={name} cpus={free} (CPU-tier cpus {list(reserved)} excluded)"
        except OSError as e:
            line = f"FORMHP-BG-PIN thread={name} affinity refused ({e}); unchanged"
    if nice:
        try:
            tid = threading.get_native_id()
            os.setpriority(os.PRIO_PROCESS, tid, max(os.getpriority(os.PRIO_PROCESS, tid), nice))  # per thread on Linux
            line += f" nice={os.getpriority(os.PRIO_PROCESS, tid)}"
        except OSError as e:
            line += f" nice refused ({e})"
    logger.info(line)
    return line


def safe_pin_background_thread(name: str) -> None:
    """The first line of an instrument thread: never raises (a placement failure must not kill the thread)."""
    try:
        pin_background_thread(name)
    except Exception:  # noqa: BLE001
        logger.debug("FORMHP-BG-PIN thread=%s: pin raised", name, exc_info=True)


# ---------------------------------------------------------------------------------------------------------------------
# other processes' threads (a peer process pins itself; the owner of a worker process pins the worker)
# ---------------------------------------------------------------------------------------------------------------------
def pin_tids(pid: int, cpus: Iterable[int], nice: Optional[int] = None) -> int:
    """Affinity (and nice, raised only) of EVERY thread of process ``pid`` -- Linux ``sched_setaffinity`` is per thread, so the
    process's threads are listed in ``/proc/<pid>/task`` (a few passes: a thread born from a not-yet-pinned parent thread
    during the sweep shows up in the next listing). Returns the number of threads set; threads that vanish are skipped."""
    cpus = sorted({int(c) for c in cpus})
    if not cpus:
        return 0
    done: set = set()
    ok = 0
    for _ in range(4):
        try:
            tids = [int(t) for t in os.listdir(f"/proc/{int(pid)}/task")]
        except (OSError, ValueError):
            break
        new = [t for t in tids if t not in done]
        if not new:
            break
        for t in sorted(new):
            done.add(t)
            try:
                os.sched_setaffinity(t, cpus)
                ok += 1
            except OSError:
                continue
            if nice:
                try:
                    os.setpriority(os.PRIO_PROCESS, t, max(os.getpriority(os.PRIO_PROCESS, t), int(nice)))
                except OSError:
                    pass
    return ok


_BASE: Optional[Tuple[int, ...]] = None  # this process's allowed cpus before the first process pin
_PROC_APPLIED: Optional[Tuple[int, ...]] = None


def capture_baseline() -> Tuple[int, ...]:
    """Call once, from the main thread, before the first :func:`pin_process` (the calling thread's affinity = the process's
    own allowed set, e.g. the cgroup / numa_utils choice)."""
    global _BASE
    if _BASE is None:
        _BASE = tuple(sorted(os.sched_getaffinity(0)))
    return _BASE


def pin_process(name: str) -> str:
    """Peer process: every thread of THIS process onto (baseline cpus minus the reserved ones). No reservation -> unchanged
    (or back to the baseline when a pin was applied before). No free cpu -> unchanged, named. Same line on every call is
    suppressed (returns ""). Env FLLIPER_FORMHP_BG_PIN and FLLIPER_FORMHP_BG_PIN_PEER (default on)."""
    global _PROC_APPLIED
    from flliper.srt.environ import envs

    if not envs.FLLIPER_FORMHP_BG_PIN.get() or not envs.FLLIPER_FORMHP_BG_PIN_PEER.get():
        return ""
    base = capture_baseline()
    reserved = reserved_cpus()
    free = tuple(c for c in base if c not in set(reserved))
    if reserved and free:
        target: Optional[Tuple[int, ...]] = free
    else:
        target = base if _PROC_APPLIED is not None and not reserved else None
    if target is None:
        if not reserved:
            return ""
        line = f"FORMHP-BG-PIN process={name} unchanged: every allowed cpu is a CPU-tier cpu {list(reserved)} (no free cpu)"
        logger.info(line)
        return line
    if target == _PROC_APPLIED or (_PROC_APPLIED is None and target == base):
        return ""
    n = pin_tids(os.getpid(), target)
    _PROC_APPLIED = target if reserved else None
    line = (f"FORMHP-BG-PIN process={name} cpus={list(target)} threads={n} "
            f"(CPU-tier cpus {list(reserved)} excluded)" if reserved else
            f"FORMHP-BG-PIN process={name} cpus={list(target)} threads={n} (no CPU-tier cpus reserved any more: baseline)")
    logger.info(line)
    return line


def worker_placement(base: Optional[Iterable[int]] = None) -> Tuple[Optional[List[int]], int]:
    """(cpus, nice) for a CHILD process an owner is about to start: cpus = ``base`` (default the owner's affinity) minus the
    reserved ones, or None when nothing is reserved / no cpu is free / ``FLLIPER_FORMHP_BG_PIN`` or
    ``FLLIPER_FORMHP_BG_PIN_PLE`` is off; nice = ``FLLIPER_FORMHP_BG_NICE``."""
    from flliper.srt.environ import envs

    if not envs.FLLIPER_FORMHP_BG_PIN.get() or not envs.FLLIPER_FORMHP_BG_PIN_PLE.get():
        return None, 0
    nice = int(envs.FLLIPER_FORMHP_BG_NICE.get() or 0)
    if not reserved_cpus():
        return None, nice
    free = background_cpus(base)
    return (free or None), nice


# ---------------------------------------------------------------------------------------------------------------------
# the cpu mask the host publishes on the detach board: 192 bits (3 u64 words) behind a sequence word (odd = writing)
# ---------------------------------------------------------------------------------------------------------------------
MASK_WORDS = 3
MASK_BITS = 64 * MASK_WORDS


def encode_mask(cpus: Iterable[int]) -> List[int]:
    words = [0] * MASK_WORDS
    for c in cpus:
        c = int(c)
        if not 0 <= c < MASK_BITS:
            raise ValueError(f"cpu {c} outside the {MASK_BITS}-bit published mask")
        words[c // 64] |= 1 << (c % 64)
    return words


def decode_mask(words: Sequence[int]) -> Tuple[int, ...]:
    return tuple(i * 64 + b for i, w in enumerate(words) for b in range(64) if (int(w) >> b) & 1)


# ---------------------------------------------------------------------------------------------------------------------
# formhp-pfhost-1028: where the host rank's MAIN thread (TP0's forward) runs -- an instrument, no placement
# ---------------------------------------------------------------------------------------------------------------------
_WATCH: Optional[threading.Thread] = None
_WATCH_LOCK = threading.Lock()


def psr_of_stat(raw: str) -> Optional[int]:
    """Field 39 (``processor``) of a ``/proc/.../stat`` line. The command name (field 2) may hold spaces and parentheses, so the
    fields are counted after its LAST ')': field 3 is the first one there."""
    try:
        return int(raw.rsplit(")", 1)[1].split()[39 - 3])
    except (IndexError, ValueError):
        return None


def thread_psr(tid: int, pid: Optional[int] = None) -> Optional[int]:
    """The cpu thread ``tid`` last ran on (``/proc/<pid>/task/<tid>/stat`` field 39)."""
    try:
        with open(f"/proc/{'self' if pid is None else int(pid)}/task/{int(tid)}/stat", "rb") as f:
            return psr_of_stat(f.read().decode("ascii", "replace"))
    except OSError:
        return None


_MAIN_PIN: dict = {}  # formhp-mainpin-1028: {"tid": int, "allowed": [cpus at the first pin]} once the main thread is pinned


def pin_main_thread(tid: Optional[int] = None, name: str = "scheduler-main") -> str:
    """formhp-mainpin-1028: keep the process's main thread off the CPU tier's cpus.

    formb150/152 (FORMHP-BG-PIN WARN): ``scheduler-main`` -- TP0's prefill long pole and the decode's host round -- ran on any of
    the 32 cpus, among them the CPU tier's, where 16 SCHED_FIFO pool workers spin (a SCHED_OTHER thread there gets up to 8 ms of
    every 10 ms taken). Its affinity becomes the BG-PIN set (the allowed cpus minus the reserved ones): there it shares only
    with the nice-5 helper threads, which it outranks. Threads it starts later inherit that set, so they keep off the
    spinning cpus as well. Re-applied by a reservation listener when the CPU tier reserves more cpus (predictors reserve
    after the workers started). No reservation (CPU-only tests, Form B off) or no free cpu: nothing changes. Env
    ``FLLIPER_FORMHP_MAIN_PIN`` (default on). Never raises; returns the FORMHP-BG-PIN line it logged ("" when off)."""
    try:
        from flliper.srt.environ import envs

        if not envs.FLLIPER_FORMHP_MAIN_PIN.get():
            return ""
    except Exception:  # noqa: BLE001 -- bare unit context: on
        pass
    try:
        t = int(threading.main_thread().native_id if tid is None else tid)
        if not _MAIN_PIN:
            _MAIN_PIN["tid"] = t
            _MAIN_PIN["allowed"] = sorted(os.sched_getaffinity(t))
            add_listener(_repin_main)
        core = sched_core_cpus()
        if core:
            # formhp-schedcore-1104 (H4): its own WHOLE core (both SMT siblings), nothing else runs there; RT, the duty guard and the
            # sweep of inherited threads come from formhp_sched_core (one FORMHP-SCHED-CORE on line, the first time only)
            os.sched_setaffinity(t, core)
            first = not _MAIN_PIN.get("own_core")
            _MAIN_PIN["pinned"] = True
            _MAIN_PIN["own_core"] = True
            line = (f"FORMHP-BG-PIN thread={name} tid={t} pinned cpus={list(core)} (own core {_SCHED.get('core')}, "
                    f"FORMHP-SCHED-CORE; CPU-tier cpus {[c for c in reserved_cpus() if c not in core]} elsewhere)")
            if first:
                logger.info(line)
                try:
                    from flliper.srt import formhp_sched_core as _sc

                    _sc.on_main_pinned(t, name)
                except Exception as e:  # noqa: BLE001 -- the pin holds; RT / guard / ON line are named by their own module
                    logger.warning("FORMHP-SCHED-CORE main-thread hook failed: %s", e)
            return line
        reserved = reserved_cpus()
        if not reserved:
            if _MAIN_PIN.get("pinned"):  # the reservation went away: back to the affinity it had before the first pin
                os.sched_setaffinity(t, _MAIN_PIN["allowed"])
                _MAIN_PIN["pinned"] = False
            return ""
        free = background_cpus(_MAIN_PIN["allowed"])
        if not free:
            line = f"FORMHP-BG-PIN thread={name} tid={t} unchanged: every allowed cpu is a CPU-tier cpu {list(reserved)}"
        else:
            os.sched_setaffinity(t, free)
            _MAIN_PIN["pinned"] = True
            line = f"FORMHP-BG-PIN thread={name} tid={t} pinned cpus={free} (CPU-tier cpus {list(reserved)} excluded)"
        logger.info(line)
        return line
    except Exception as e:  # noqa: BLE001 -- a placement failure never breaks the caller
        logger.warning("FORMHP-BG-PIN thread=%s main-thread pin failed: %s", name, e)
        return ""


def _repin_main() -> None:
    if _MAIN_PIN:
        pin_main_thread(_MAIN_PIN["tid"])


def main_thread_lines(tid: int, name: str = "scheduler-main") -> Tuple[str, Optional[str]]:
    """(``FORMHP-BG-PIN thread=<name> cpus=<affinity> psr=<cpu>``, a WARN line or None): WARN when the thread sits on a CPU-tier
    cpu (pool workers of formhp_nvfp4_avx2.cpp, door poller, predictors: :func:`reserved_cpus`) or on a cpu of the background
    set the BG-PIN moves the helper threads to (allowed minus reserved: :func:`background_cpus`) -- the host thread is the
    prefill's long pole (formb135: the 3080s wait 78-84 %) and shares that cpu with them."""
    try:
        aff = sorted(os.sched_getaffinity(int(tid)))
    except OSError:
        aff = []
    psr = thread_psr(tid)
    line = f"FORMHP-BG-PIN thread={name} tid={int(tid)} cpus={aff} psr={'-' if psr is None else psr}"
    if psr is None:
        return line, None
    reserved = set(reserved_cpus())
    if not reserved:
        return line, None  # nothing reserved: no CPU tier and no BG set in this process (every function here is a no-op)
    core = set(sched_core_cpus())
    if psr in core:
        if _MAIN_PIN.get("tid") == int(tid) and _MAIN_PIN.get("own_core"):
            return line, None  # formhp-schedcore-1104: the scheduler's own core, on purpose
        where = "the scheduler's own core (FORMHP-SCHED-CORE) -- only scheduler-main belongs there"
    elif psr in reserved:
        where = "a CPU-tier cpu (pool worker / door poller / predictor)"
    elif psr in set(background_cpus()):
        if _MAIN_PIN.get("tid") == int(tid):
            return line, None  # formhp-mainpin-1028: pinned to the BG-PIN set on purpose (off the spinning CPU-tier cpus)
        where = "a BG-PIN cpu (the background threads' set, allowed minus the CPU tier's)"
    else:
        return line, None
    warn = (f"FORMHP-BG-PIN WARN thread={name} tid={int(tid)} psr={psr} is {where}; CPU-tier cpus {sorted(reserved)}, "
            f"BG-PIN cpus {background_cpus()} (the host thread is the prefill's long pole and shares this cpu)")
    return line, warn


def _emit_main(tid: int, name: str) -> None:
    line, warn = main_thread_lines(tid, name)
    logger.info(line)
    if warn:
        logger.warning(warn)


def start_main_thread_watch(name: str = "scheduler-main", interval_s: Optional[float] = None,
                            tid: Optional[int] = None) -> Optional[threading.Thread]:
    """One FORMHP-BG-PIN line for the process's main thread now and every ``interval_s`` (``FLLIPER_FORMHP_BG_PIN_WATCH_S``,
    default 60) from a daemon thread (itself pinned as a background thread); a WARN line beside it when the main thread sits on
    a CPU-tier or BG-PIN cpu. Off the hot path (one /proc read a minute). Once per process; ``FLLIPER_FORMHP_BG_PIN_WATCH``
    (default on)."""
    global _WATCH
    try:
        from flliper.srt.environ import envs

        if not envs.FLLIPER_FORMHP_BG_PIN_WATCH.get():
            return None
        if interval_s is None:
            interval_s = float(envs.FLLIPER_FORMHP_BG_PIN_WATCH_S.get())
    except Exception:  # noqa: BLE001 -- bare unit context: the defaults
        interval_s = 60.0 if interval_s is None else interval_s
    with _WATCH_LOCK:
        if _WATCH is not None and _WATCH.is_alive():
            return _WATCH
        mt = int(threading.main_thread().native_id if tid is None else tid)
        _emit_main(mt, name)
        stop = threading.Event()

        def run() -> None:
            try:
                pin_background_thread("formhp-bg-pin-watch")
            except Exception:  # noqa: BLE001
                pass
            while not stop.wait(max(1.0, float(interval_s))):
                try:
                    _emit_main(mt, name)
                except Exception:  # noqa: BLE001 -- an instrument never raises
                    logger.debug("FORMHP-BG-PIN watch raised", exc_info=True)

        t = threading.Thread(target=run, name="formhp-bg-pin-watch", daemon=True)
        t.stop = stop  # type: ignore[attr-defined]
        t.start()
        _WATCH = t
        return t
