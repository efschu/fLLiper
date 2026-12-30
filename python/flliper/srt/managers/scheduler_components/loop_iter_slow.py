"""Instrument 2: LOOP-ITER-SLOW -- one line per overlap-loop iteration that took longer than ``THRESHOLD_S``.

Log only, no behaviour. Boot dkr27bggufrabar1fs10100058 (10.10.): D's scheduler took its first intake, the
front's /flush_cache was issued and D's `#1458 CTRL-RECV` came only -- 23 s inside ONE
iteration, and none of its steps (recv, lane tick, WAR barrier, schedule, run, result) writes a line. The fnFL2 H58 spans
already time recv/sched/result; this collects them per iteration plus lane/war/run and prints the split when the
iteration was slow. Bounded: at most ``MAX_LINES`` lines per process for the host-side causes plus ``MAX_LINES`` for iterations that are
their own forward (``run_ms`` >= half: a large prefill chunk -- P0C review P6, so legitimately long chunks do not use up the lines of the stalls); a
line carrying a sampler stack is never withheld.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Callable, Dict, Optional

THRESHOLD_S = 2.0
MAX_LINES = 20

# -- DUAL-ARENA-NOSLEEP S2 (25.10.): the scheduler thread's stack when the sched span passes THRESHOLD_S ---------------
#
# Boot dkr27bnvfp4dualbar1drei10250016 (rc42b b33bdbeeae), D TP0: ``LOOP-ITER-SLOW iter=10213
# total_ms=12201.9 ... sched_ms=12182.7`` on all three D ranks while P PP0 paused its ``weights`` tag 13306 ms. The
# line names the span (get_next_batch_to_run), not the call inside it; P has a stack sampler for its sleep tags
# (TAG-STALL-SENTINEL), D had none -- which call blocked (a driver call, a lock, a host page) stayed a guess.
#
# One daemon thread per process (started at the first sched span, never per iteration), polling every POLL_S: when the
# span that is open has run THRESHOLD_S, it writes the scheduler thread's Python stack (pdflip/stall_sampler.dump_stacks,
# under the GIL, only that thread, innermost STACK_FRAMES) to a file in the evidence dir and one
# ``LOOP-ITER-SLOW-STACK`` line with the path and the innermost frames; a second dump after REPEAT_S if the span still
# runs. A span that passed the bound with NO dump means the sampler never got the GIL until the span ended -- a C call
# held it (the stall_sampler caveat); the LOOP-ITER-SLOW line then says ``stack=missed(gil)``. The hot path pays two
# attribute writes per iteration. Bounded: STACK_MAX_PER_PROCESS dumps per process. Switch FLLIPER_LOOP_ITER_SLOW_STACK
# (default on, "0" = off); every scheduler process (both groups, every form) -- the bound keeps it to a few files.
STACK_ENV = "FLLIPER_LOOP_ITER_SLOW_STACK"
#: P0C (review P6): the sampler's bound in seconds (default: the line's THRESHOLD_S = 2 s). The ~1 s publish storms of boot A are below it -- the
#: ``FORMHP-KV-DOWN minute`` line covers those; a lower bound here costs one dump per slow sched span (at most STACK_MAX_PER_PROCESS per process).
STACK_THRESHOLD_ENV = "FLLIPER_LOOP_ITER_SLOW_STACK_S"
STACK_MARK = "LOOP-ITER-SLOW-STACK"
STACK_MAX_PER_PROCESS = 12
STACK_FRAMES = 60
POLL_S = 0.1
REPEAT_S = 8.0

# -- M1'b (forward-paketplan-v4-1103 §3, review v3 H-4.2): the TAIL tier -------------------------------------------------------
#
# The 2-s tier names stalls; the K1/K2 budget's unnamed remainder (K1 2.5-3.2 ms per round on average, K2 s_rest spikes up to
# 786 ms per 64 rounds, rt_kv ~0.5 s) lives in sched spans of 20-500 ms that never reach 2 s. The tail tier writes the same
# scheduler-thread stack once a sched span has run TAIL_S (default 30 ms), rate-limited to one dump per TAIL_EVERY_S (10 s)
# and TAIL_MAX (240) dumps per process -- a sample of the slow spans weighted by how often they occur, i.e. by their share of
# the round budget. The tail tier never touches the 2-s tier's quota, per-span repeat or ``stack=`` bookkeeping.
# POLL COST (measured 03.11. on the rig CPU, Python 3.12, switch interval 0.2 ms as live, m1p_bench.py): every wake of the watch
# thread costs the busy scheduler thread ~90 us (GIL hand-over both ways) -- a permanent 15-ms poll would be ~0.6 % of the
# scheduler thread. So the fast poll (TAIL_S / 2, >= 5 ms; or POLL_S from the env) runs only in a HUNT window of TAIL_HUNT_S
# (2 s) that opens TAIL_EVERY_S after the last tail dump (or after the last fruitless hunt); outside it the thread polls at
# the 2-s tier's IDLE poll (0.1 s) as before. Extra wakes <= (66 - 10) x 2 / 12 ~ 9 per second ~ 0.1 % of the thread.
# Envs (all read once per process): FLLIPER_LOOP_ITER_SLOW_STACK_POLL_S, FLLIPER_LOOP_ITER_SLOW_STACK_MAX (2-s tier dumps per
# process), FLLIPER_LOOP_ITER_SLOW_STACK_TAIL_S (0 = tail tier off), FLLIPER_LOOP_ITER_SLOW_STACK_TAIL_EVERY_S,
# FLLIPER_LOOP_ITER_SLOW_STACK_TAIL_MAX. Default ON (new features on).
STACK_POLL_ENV = "FLLIPER_LOOP_ITER_SLOW_STACK_POLL_S"
STACK_MAX_ENV = "FLLIPER_LOOP_ITER_SLOW_STACK_MAX"
TAIL_ENV = "FLLIPER_LOOP_ITER_SLOW_STACK_TAIL_S"
TAIL_EVERY_ENV = "FLLIPER_LOOP_ITER_SLOW_STACK_TAIL_EVERY_S"
TAIL_MAX_ENV = "FLLIPER_LOOP_ITER_SLOW_STACK_TAIL_MAX"
TAIL_S = 0.03
TAIL_EVERY_S = 10.0
TAIL_MAX = 240
#: the fast poll runs this long once the rate limit allows the next tail dump
TAIL_HUNT_S = 2.0
#: the poll the tail tier needs: TAIL_S / 2, never below this
TAIL_POLL_FLOOR_S = 0.005


def stack_threshold_s(default: float = THRESHOLD_S, env=None) -> float:
    e = os.environ if env is None else env
    try:
        v = float(e.get(STACK_THRESHOLD_ENV, "") or default)
    except ValueError:
        return float(default)
    return v if v > 0 else float(default)


def _env_num(name: str, default: float, env=None, *, minimum: float = 0.0) -> float:
    """``name`` as a float >= ``minimum``; unset, empty, unparsable or below the minimum -> ``default``."""
    e = os.environ if env is None else env
    raw = (e.get(name, "") or "").strip()
    if not raw:
        return float(default)
    try:
        v = float(raw)
    except ValueError:
        return float(default)
    return v if v >= minimum else float(default)


def watch_settings(env=None) -> Dict[str, float]:
    """M1'b: the sampler's knobs from the env (see the TAIL tier block above)."""
    tail_s = _env_num(TAIL_ENV, TAIL_S, env)
    poll_default = POLL_S if tail_s <= 0 else min(POLL_S, max(TAIL_POLL_FLOOR_S, tail_s / 2.0))
    return {
        "threshold_s": stack_threshold_s(env=env),
        "poll_s": _env_num(STACK_POLL_ENV, poll_default, env, minimum=0.001),
        "max_dumps": int(_env_num(STACK_MAX_ENV, STACK_MAX_PER_PROCESS, env)),
        "tail_s": tail_s,
        "tail_every_s": _env_num(TAIL_EVERY_ENV, TAIL_EVERY_S, env),
        "tail_max": int(_env_num(TAIL_MAX_ENV, TAIL_MAX, env)),
    }


def stack_enabled(env=None) -> bool:
    e = os.environ if env is None else env
    return (e.get(STACK_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _dump_dir() -> Optional[str]:
    # P0C (Form B): the Form B host's other dumps go to $FLLIPER_PDFLIP_EVIDENCE_DIR (formhp_owed_alloc, formhp_vram_ledger) and have no rig root
    # behind them; with it unset the file is not written and the whole stack goes into the log (``_dump``: path None), which outlives the container
    if (os.environ.get("FLLIPER_FORMHP", "0") or "0").strip().lower() in ("1", "true", "yes", "on"):
        return (os.environ.get("FLLIPER_PDFLIP_EVIDENCE_DIR") or "").strip() or None
    try:
        from flliper.srt.pdflip import tag_stall_sentinel

        return tag_stall_sentinel.dump_dir()
    except Exception:  # noqa: BLE001
        return os.environ.get("FLLIPER_PDFLIP_EVIDENCE_DIR") or None


class SchedStallWatch:
    """The sched-span stack sampler. ``arm``/``disarm`` run on the scheduler thread (two attribute writes);
    ``poll_once`` runs on the watch thread (or a test) and writes the dump."""

    def __init__(self, threshold_s: float = THRESHOLD_S, max_dumps: int = STACK_MAX_PER_PROCESS,
                 poll_s: float = POLL_S, repeat_s: float = REPEAT_S, directory: Optional[str] = None,
                 clock: Callable[[], float] = time.perf_counter, logger: Optional[logging.Logger] = None,
                 start_thread: bool = True, tail_s: float = 0.0, tail_every_s: float = TAIL_EVERY_S,
                 tail_max: int = TAIL_MAX):
        self.threshold_s = float(threshold_s)
        #: §77: "sched" = the sched-span sampler, "iter" = the whole-iteration watch (IterStallWatch)
        self.label = "sched"
        #: M1'b tail tier (0 = off): one dump per span past tail_s, at most one per tail_every_s and tail_max per process
        self.tail_s = max(0.0, float(tail_s))
        self.tail_every_s = max(0.0, float(tail_every_s))
        self.tail_max = int(tail_max)
        self.tail_dumps = 0
        self._tail_gen = 0
        self._tail_last: Optional[float] = None

        self.max_dumps = int(max_dumps)
        self.poll_s = float(poll_s)
        #: M1'b: the fast poll is for the tail tier's hunt only; between hunts the 2-s tier's poll (never faster than POLL_S)
        self.idle_poll_s = max(self.poll_s, POLL_S) if self.tail_s > 0 else self.poll_s
        self.tail_hunt_s = TAIL_HUNT_S
        self._hunt_from: Optional[float] = None
        self.repeat_s = float(repeat_s)
        self.directory = directory
        self.clock = clock
        self.logger = logger or logging.getLogger(__name__)
        self.start_thread = bool(start_thread)
        self.dumps = 0
        self._armed_at: Optional[float] = None
        self._gen = 0
        self._ident: Optional[int] = None
        self._dumped: Dict[int, int] = {}       # gen -> dumps written in that span
        self._paths: Dict[int, str] = {}         # gen -> first dump path
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    # scheduler thread
    def arm(self) -> None:
        self._gen += 1
        self._ident = threading.get_ident()
        self._armed_at = self.clock()
        if self._thread is None and self.start_thread:
            self._thread = threading.Thread(target=self._run, name="loop-iter-slow-stack", daemon=True)
            self._thread.start()
            self.logger.info("%s ON the scheduler thread's stack is written once the sched span (get_next_batch_to_run: round_tick, KV-DOWN, "
                             "the batch plan) runs %.1f s; the hot path pays two attribute writes per round inputs: threshold_s=%.1f poll_s=%.3f "
                             "repeat_s=%.1f max_dumps=%d dir=%s form=%s tail_s=%.3f tail_every_s=%.1f tail_max=%d idle_poll_s=%.2f "
                             "hunt_s=%.1f (M1'b tail tier: one stack per span past tail_s, rate-limited; the fast poll only in a hunt "
                             "window; tail_s=0 = off)", STACK_MARK, self.threshold_s, self.threshold_s,
                             self.poll_s, self.repeat_s, self.max_dumps, self.directory or _dump_dir() or "log-only",
                             "B" if os.environ.get("FLLIPER_FORMHP", "0").strip().lower() in ("1", "true", "yes", "on") else "-",
                             self.tail_s, self.tail_every_s, self.tail_max, self.idle_poll_s, self.tail_hunt_s)

    #: review SOLL-3: what ``disarm`` returns when this span's dump was counted but its file is still being written
    IN_FLIGHT = "dump-in-flight"

    def disarm(self) -> Optional[str]:
        """Close the span; the first dump path of this span, ``IN_FLIGHT`` when a dump of it is still being written
        (review SOLL-3: never read as ``missed(gil)``), or None."""
        self._armed_at = None
        g = self._gen
        with self._lock:
            path = self._paths.pop(g, None)
            n = self._dumped.pop(g, 0)
        if path is None and n > 0:
            return self.IN_FLIGHT
        return path

    # watch thread
    def next_sleep_s(self, now: Optional[float] = None) -> float:
        """M1'b: the watch thread's next sleep -- ``poll_s`` inside a hunt window, ``idle_poll_s`` outside."""
        if self.tail_s <= 0 or self.idle_poll_s <= self.poll_s:
            return self.poll_s
        if self.tail_dumps >= self.tail_max:
            return self.idle_poll_s  # the tail quota is used up: no more hunting
        now = self.clock() if now is None else float(now)
        last = self._tail_last
        start = self._hunt_from
        if start is None:
            start = self._hunt_from = now if last is None else last + self.tail_every_s
        if last is not None and last + self.tail_every_s > start:
            start = self._hunt_from = last + self.tail_every_s  # a dump since: the next hunt after the rate limit
        if now < start:
            return min(self.idle_poll_s, max(start - now, self.poll_s))
        if now <= start + self.tail_hunt_s:
            return self.poll_s
        self._hunt_from = now + self.tail_every_s  # a fruitless hunt: pause as long as after a dump
        return self.idle_poll_s

    def _run(self) -> None:
        while True:
            time.sleep(self.next_sleep_s())
            try:
                self.poll_once()
            except Exception:  # noqa: BLE001 -- an instrument never dies loud
                pass

    def poll_once(self, now: Optional[float] = None) -> Optional[str]:
        a, g, ident = self._armed_at, self._gen, self._ident
        if a is None or ident is None:
            return None
        if self.dumps >= self.max_dumps:
            return self._poll_tail(a, g, ident, now)
        now = self.clock() if now is None else float(now)
        open_s = now - a
        with self._lock:
            n = self._dumped.get(g, 0)
            due = self.threshold_s + (self.repeat_s if n else 0.0)
            if n >= (2 if self.repeat_s > 0 else 1) or open_s < due:
                stall = False
            else:
                stall = True
                self._dumped[g] = n + 1
                self.dumps += 1
                k = self.dumps
        if not stall:
            return self._poll_tail(a, g, ident, now)
        path = self._dump(ident, open_s, n + 1, k)
        if path is not None:
            with self._lock:
                if self._gen == g and self._armed_at is not None:   # a closed span keeps nothing behind
                    self._paths.setdefault(g, path)
        return path

    def _poll_tail(self, a: float, g: int, ident: int, now: Optional[float]) -> Optional[str]:
        """M1'b tail tier: one dump of span ``g`` once it ran ``tail_s`` (and stays below the 2-s tier), rate-limited."""
        if self.tail_s <= 0 or self.tail_dumps >= self.tail_max or self._tail_gen == g:
            return None
        now = self.clock() if now is None else float(now)
        open_s = now - a
        if open_s < self.tail_s or open_s >= self.threshold_s:
            return None
        with self._lock:
            if self._tail_gen == g or (self._tail_last is not None and now - self._tail_last < self.tail_every_s):
                return None
            self._tail_gen = g
            self._tail_last = now
            self.tail_dumps += 1
            k = self.tail_dumps
        return self._dump(ident, open_s, 1, k, tier="tail")

    def _dump(self, ident: int, open_s: float, nth: int, k: int, tier: str = "stall") -> Optional[str]:
        import io

        from flliper.srt.pdflip import stall_sampler

        group = (os.environ.get("FLLIPER_PDFLIP_GROUP", "") or "-").strip() or "-"
        d = self.directory or _dump_dir()
        now = time.time()
        tail = tier == "tail"
        cap = self.tail_max if tail else self.max_dumps
        where = ("the loop iteration (any span: RUN-mode loop_step, a turn-end write, a held round, a forward)" if self.label == "iter"
                 else "the sched span (get_next_batch_to_run)")
        title = ("%s%s%s group=%s pid=%d open_ms=%.0f dump=%d n=%d/%d unix=%.3f: the scheduler thread's stack inside "
                 "%s, outermost first" % (
                     STACK_MARK, " tier=tail" if tail else "", " scope=iter" if self.label == "iter" else "", group, os.getpid(),
                     open_s * 1000.0, nth, k, cap, now, where))
        buf = io.StringIO()
        stall_sampler.dump_stacks(buf, title, only_ident=ident, max_frames=STACK_FRAMES)
        text = buf.getvalue()
        path = None
        try:
            if d is None:
                raise OSError("no evidence directory (FLLIPER_PDFLIP_EVIDENCE_DIR unset)")
            os.makedirs(d, exist_ok=True)
            path = os.path.join(d, "loopiter_%s_stack_%s_p%d_%d.txt" % ("tail" if tail else ("iter" if self.label == "iter" else "sched"), group, os.getpid(),
                                                                         int(now * 1000)))
            with open(path, "w") as fh:
                fh.write(text)
        except OSError as exc:
            self.logger.warning("%s file not written (%s: %s); the stack follows in the log", STACK_MARK,
                                type(exc).__name__, exc)
            path = None
        frames = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("File ")][-3:]
        self.logger.warning("%s%s%s open_ms=%.0f dump=%d n=%d/%d file=%s innermost=%s", STACK_MARK, " tier=tail" if tail else "",
                            " scope=iter" if self.label == "iter" else "", open_s * 1000.0, nth, k, cap, path or "-", " | ".join(frames) or "-")
        if path is None:
            self.logger.warning("%s", text.rstrip("\n"))
            path = "log"
        return path


ITER_ENV = "FLLIPER_LOOP_ITER_WATCH"
ITER_MAX_DUMPS = 12
#: 07.11. host-death root cause (pids 917/896/789/741, 06.-07.11.): faulthandler.dump_traceback_later's C watchdog thread (it inherits the creating thread's
#: name "loop-iter-watch") walks every other thread's frames WITHOUT the GIL; when the scheduler thread changes its stack meanwhile, the watchdog reads freed
#: memory and the process dies by SIGSEGV -- traced live: tracefs signal_generate sig=11 code=1 comm=loop-iter-watch, one second after
#: "Timeout (0:00:03)!", the dump cut before the main thread, no Python line. The in-process timer is therefore NOT armed by default; the GIL-held-C stall's
#: stack is taken from OUTSIDE (py-spy --native, read-only, via LOOP-ITER-NATIVE-DUMP below). 1 = arm it again (bisect only: it can kill the host).
ITER_FH_ENV = "FLLIPER_LOOP_ITER_FAULTHANDLER"


def iter_fh_enabled(env=None) -> bool:
    e = os.environ if env is None else env
    return (e.get(ITER_FH_ENV, "0") or "0").strip().lower() in ("1", "true", "yes", "on")

# -- LOOP-ITER-NATIVE-DUMP (host deaths 230ef
#    pid 917 / 230eh pid 896) ------------------------------------------------------
#
# Both host ranks died inside a C call. The faulthandler backstop above printed its
# ``Timeout (0:00:03)!`` block -- Python frames only -- and the rank was gone 0-1 s later,
# so the call that held the GIL was never named (230eh had FOUR such timeouts in its last
# minute; 230ef had one, immediately before the death). faulthandler cannot reach native
# frames, and nothing inside the process can: while a C call holds the GIL no Python
# thread runs, including a would-be dumper.
#
# So the dumper lives OUTSIDE the process. ``IterStallWatch.arm`` (once per process, on
# the watch-thread-start branch -- never in the round path) spawns a tiny stdlib-only
# child that watches the heartbeat file the WATCH THREAD touches on every poll. The child
# needs no GIL: when the touch goes stale while an iteration is open it runs
# ``py-spy dump --native --pid <rank>`` (process_vm_readv, exactly what one runs
# by hand) into the evidence dir and exits. One dump per process per boot. When the
# heartbeat is fresh the child does nothing at all.
#
# This is also the replacement for the in-process backstop: the 5k line ships
# ``FLLIPER_LOOP_ITER_FAULTHANDLER`` defaulting to 0 because ``dump_traceback_later``'s own
# C timer thread segfaulted (tracefs: sig=11 code=1 comm=loop-iter-watch, 1 s
# after its ``Timeout (0:00:03)!``), so the outside dumper carries the naming of the stall
# either way -- with the timer armed OR off.
#
# HONEST LIMIT: the heartbeat only exists once the watch thread has polled at least once,
# so a C call that grabs the GIL before the very first poll is still uncovered; the parent
# says so on its ON line. If the parent is still alive when the dump lands, its next poll
# logs the ``FIRED`` line with the path.
NATIVE_ENV = "FLLIPER_LOOP_ITER_NATIVE_DUMP"
NATIVE_STALE_ENV = "FLLIPER_LOOP_ITER_NATIVE_DUMP_STALE_S"
NATIVE_LIFE_ENV = "FLLIPER_LOOP_ITER_NATIVE_DUMP_MAX_LIFE_S"
NATIVE_MARK = "LOOP-ITER-NATIVE-DUMP"
#: how long the heartbeat may go untouched before the external dumper acts; the
#: faulthandler timer (threshold + 1 s) is the natural companion value
NATIVE_STALE_S = 3.0
#: the child's own lifetime bound; it also exits when its parent dies (PDEATHSIG)
NATIVE_LIFE_S = 4 * 3600.0
NATIVE_POLL_S = 0.5

#: The watcher child, as a stdlib-only program run through ``python -c``: importing this
#: module in the child would drag the scheduler's import graph into a process whose whole
#: job is to survive a wedged scheduler. argv: heartbeat, pid, ppid, py-spy, out, done,
#: stale_s, life_s, poll_s. The string is handed to ``python -c`` verbatim, so it
#: carries its own ``%`` placeholders and is never run through ``%`` itself.
NATIVE_WATCHER_SRC = r"""
import os, sys, time, ctypes, subprocess
hb, pid, ppid, pyspy, out, done, stale, life, poll = sys.argv[1:10]
pid, ppid = int(pid), int(ppid)
stale, life, poll = float(stale), float(life), float(poll)
try:
    ctypes.CDLL("libc.so.6").prctl(1, 9)      # PR_SET_PDEATHSIG: never outlive the rank
except Exception:
    pass
t0 = time.time()
while True:
    if os.getppid() != ppid:                  # the rank is gone by any other means
        break
    try:
        st = os.stat(hb)
        state = open(hb).read(4)
    except OSError:
        break                                 # the watch removed its heartbeat
    if state.startswith("open") and (time.time() - st.st_mtime) >= stale:
        with open(out, "w") as fh:
            fh.write("%s native dump of pid %s: heartbeat untouched %.1f s (bound %.1f)\n"
                     % (time.strftime("%Y-%m-%d %H:%M:%S"), pid, time.time() - st.st_mtime, stale))
            fh.write("command: %s dump --native --pid %s\n\n" % (pyspy, pid))
            fh.flush()
            try:
                subprocess.run([pyspy, "dump", "--native", "--pid", str(pid)],
                               stdout=fh, stderr=subprocess.STDOUT, timeout=180)
            except Exception as exc:
                fh.write("\npy-spy failed: %r\n" % (exc,))
        try:
            open(done, "w").write(out)        # the parent logs the effect from its own poll
        except OSError:
            pass
        break
    if time.time() - t0 > life:
        break
    time.sleep(poll)
"""


def native_enabled(env=None) -> bool:
    e = os.environ if env is None else env
    return (e.get(NATIVE_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def native_stale_s(default: float = NATIVE_STALE_S, env=None) -> float:
    return _env_num(NATIVE_STALE_ENV, default, env, minimum=0.5)


def native_life_s(default: float = NATIVE_LIFE_S, env=None) -> float:
    return _env_num(NATIVE_LIFE_ENV, default, env, minimum=5.0)


def iter_watch_enabled(env=None) -> bool:
    e = os.environ if env is None else env
    return (e.get(ITER_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


class IterStallWatch(SchedStallWatch):
    """§77 (crash 230ee 15:00: TP0 logs nothing for 13 s; the sched-span sampler above sees only ``get_next_batch_to_run`` -- a stall in a RUN-mode
    ``loop_step`` iteration, a turn-end write, a held round, a launch or a result is invisible to it): the same sampler armed for the WHOLE loop iteration
    (``LoopIterSlow.begin`` arms, ``end`` disarms; a RUN-mode iteration that ``continue``s is re-armed by the next ``begin``). Two tiers, no tail tier:
    the watch thread writes the scheduler thread's Python stack once an iteration ran ``threshold_s`` (2 s; ``LOOP-ITER-SLOW-STACK scope=iter``); and --
    for a stall in a C call that holds the GIL, which the watch thread can never run through -- it keeps ``faulthandler.dump_traceback_later`` armed
    (re-armed every poll while the loop is alive, cancelled when no iteration is open): if no poll happens for ``threshold_s + 1`` s the interpreter's own timer
    thread prints every thread's Python stack to stderr (``Timeout (0:00:03)!``). The hot path pays the three attribute writes of ``arm``."""

    def __init__(self, threshold_s: float = THRESHOLD_S, max_dumps: int = ITER_MAX_DUMPS, poll_s: float = 0.25, **kw: Any):
        kw.setdefault("tail_s", 0.0)
        kw.setdefault("repeat_s", 0.0)    # one stack per iteration (a legitimately long forward of 2+ s costs one dump, not a series)
        super().__init__(threshold_s=threshold_s, max_dumps=max_dumps, poll_s=poll_s, **kw)
        self.label = "iter"
        self.fh_armed = 0
        self.fh_enabled = iter_fh_enabled()   # 07.11.: off by default -- the faulthandler watchdog's frame walk without the GIL killed the host (SIGSEGV)
        #: LOOP-ITER-NATIVE-DUMP state (paths + the once-per-boot bookkeeping)
        self.native_hb: Optional[str] = None
        self.native_out: Optional[str] = None
        self.native_done: Optional[str] = None
        self.native_child_pid: Optional[int] = None
        #: the dump's mtime once logged; None until the child has fired
        self.native_logged_at: Optional[float] = None

    def arm(self) -> None:
        self._gen += 1
        self._ident = threading.get_ident()
        self._armed_at = self.clock()
        if self._thread is None and self.start_thread:
            self._thread = threading.Thread(target=self._run, name="loop-iter-watch", daemon=True)
            self._thread.start()
            self._native_start()
            self.logger.info("%s ON scope=iter the scheduler thread's stack is written once ONE loop iteration (any span) runs %.1f s; faulthandler timer %s "
                             "for a GIL-holding C call (%s); poll_s=%.2f max_dumps=%d dir=%s (§77, switch %s=0, faulthandler %s=1)", STACK_MARK,
                             self.threshold_s, "ARMED" if self.fh_enabled else "OFF",
                             (f"{self.threshold_s + 1.0:.1f} s without a poll prints all stacks to stderr -- CAN KILL THE HOST (SIGSEGV in the watchdog's frame "
                              "walk, 07.11.)") if self.fh_enabled else
                             "that stack comes from outside: py-spy --native on a heartbeat silence (LOOP-ITER-NATIVE-DUMP); the in-process watchdog's GIL-free "
                             "frame walk killed the host by SIGSEGV 4 times, 06.-07.11.", self.poll_s, self.max_dumps,
                             self.directory or _dump_dir() or "log-only", ITER_ENV, ITER_FH_ENV)

    def fh_tick(self, now: Optional[float] = None) -> str:
        """Called by the watch thread each poll: keep the faulthandler timer armed while the loop is alive, cancel it when no iteration is open or the
        open one is already past the threshold (the Python dump is due then). Returns what it did (tests)."""
        # The heartbeat runs whether or not the in-process timer is armed -- on the shipping
        # line FLLIPER_LOOP_ITER_FAULTHANDLER defaults to 0, and the outside dumper is then the
        # only thing that still names a stalled call. Keep this above the fh_enabled gate.
        a = self._armed_at
        now = self.clock() if now is None else float(now)
        if a is None:
            self._hb_write("idle")              # an idle loop must not trigger the dumper
            if self.fh_enabled:
                try:
                    import faulthandler

                    faulthandler.cancel_dump_traceback_later()
                except Exception:  # noqa: BLE001 -- an instrument
                    self.fh_enabled = False
            return "cancel(idle)" if self.fh_enabled else "off"
        self._hb_touch()                         # proof that a thread of this process runs
        self._native_check_done()
        if not self.fh_enabled:
            return "off"
        try:
            import faulthandler
            import sys

            if now - a >= self.threshold_s:
                return "hold(stalled)"          # the timer set at the last live poll runs out by itself
            faulthandler.dump_traceback_later(self.threshold_s + 1.0, repeat=False, file=sys.stderr)
            self.fh_armed += 1
            return "armed"
        except Exception:  # noqa: BLE001 -- an instrument
            self.fh_enabled = False
            return "error"

    # -- LOOP-ITER-NATIVE-DUMP (see the block above the class) --------------------------
    def _native_start(self) -> None:
        """Spawn the external native dumper once per process. Never raises, never on the round path.

        Called from ``arm`` on the watch-thread-start branch, so exactly once per scheduler
        process and never per iteration. Costs one fork at startup and one sleeping child.
        """
        try:
            if not native_enabled():
                self.logger.info("%s OFF (switch %s=0): a GIL-holding C call leaves only its "
                                 "Python frames behind", NATIVE_MARK, NATIVE_ENV)
                return
            d = self.directory or _dump_dir()
            if not d:
                self.logger.info("%s OFF: no evidence dir (FLLIPER_PDFLIP_EVIDENCE_DIR unset), "
                                 "the native dump has nowhere to land", NATIVE_MARK)
                return
            try:
                os.makedirs(d, exist_ok=True)
            except OSError:
                pass
            stem = "%s_%s_p%d" % (NATIVE_MARK.lower(), self.label, os.getpid())
            self.native_hb = os.path.join(d, stem + ".hb")
            self.native_out = os.path.join(d, stem + ".txt")
            self.native_done = os.path.join(d, stem + ".done")
            pyspy = None
            try:
                from flliper.srt.utils.cudacore_pyspy_dump_utils import resolve_pyspy_binary

                pyspy = resolve_pyspy_binary()
            except Exception:  # noqa: BLE001 -- an instrument
                pyspy = None
            if not pyspy:
                self.logger.info("%s OFF: no py-spy executable found next to this interpreter "
                                 "nor on PATH", NATIVE_MARK)
                return
            stale = native_stale_s(max(NATIVE_STALE_S, self.threshold_s + 1.0))
            life = native_life_s()
            self._hb_write("open")
            import subprocess
            import sys

            # arg 3 is the pid the child expects as ITS parent: that is this process,
            # so the child's ``os.getppid() != ppid`` test detects reparenting
            self.native_child_pid = subprocess.Popen(
                [sys.executable, "-S", "-c", NATIVE_WATCHER_SRC, self.native_hb, str(os.getpid()),
                 str(os.getpid()), pyspy, self.native_out, self.native_done, str(stale), str(life),
                 str(NATIVE_POLL_S)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            ).pid
            self.logger.info("%s ON pid=%d child=%d stale_s=%.1f py_spy=%s out=%s life_s=%.0f "
                             "-- this is the outside-stack path and it stands on its own: it names the "
                             "stalled call whether the in-process faulthandler timer is armed or off "
                             "(FLLIPER_LOOP_ITER_FAULTHANDLER=0 on the 5k line). When a C call holds the GIL, this watch "
                             "thread cannot run at all, so the native stack comes from outside: the "
                             "child dumps --native once when the heartbeat this thread touches goes "
                             "stale with an iteration open, then exits. Limit: a stall before this "
                             "thread's first poll is not covered (switch %s=0)",
                             NATIVE_MARK, os.getpid(), self.native_child_pid, stale, pyspy,
                             self.native_out, life, NATIVE_ENV)
        except Exception:  # noqa: BLE001 -- an instrument never breaks the loop
            pass

    def _hb_write(self, state: str) -> None:
        if self.native_hb is None:
            return
        try:
            with open(self.native_hb, "w") as fh:
                fh.write("%s %d\n" % (state, os.getpid()))
        except OSError:
            pass

    def _hb_touch(self) -> None:
        """One small content write per poll, on the WATCH thread -- the round path pays nothing.

        The child's gate reads the heartbeat's CONTENT (``open`` before a stale mtime is a
        dump; ``idle`` must stay quiet, see NATIVE_WATCHER_SRC). A pure ``utime`` refreshed
        only the mtime, so after the first idle poll the armed loop's touches kept the old
        ``idle`` body and the child never acted again (review B1, 07.11.). Writing through
        ``_hb_write`` refreshes mtime AND body in one short write."""
        if self.native_hb is None:
            return
        try:
            self._hb_write("open")
        except Exception:  # noqa: BLE001
            pass

    def _native_check_done(self) -> None:
        """Log the effect once (§3b): the child's dump exists, here is its path."""
        if self.native_logged_at is None and self.native_done and os.path.exists(self.native_done):
            try:
                with open(self.native_done) as fh:
                    path = fh.read().strip() or (self.native_out or "")
                ms = os.path.getmtime(self.native_done) * 1000.0
            except OSError:
                path, ms = self.native_out or "", 0.0
            self.native_logged_at = ms
            self.logger.warning("%s FIRED file=%s child_pid=%s after a %.1f s stall: the innermost "
                                "frames (native) of the call this process was stuck in are in that file",
                                NATIVE_MARK, path, self.native_child_pid, self.threshold_s + 1.0)

    def _run(self) -> None:
        while True:
            time.sleep(self.next_sleep_s())
            try:
                self.fh_tick()
                self.poll_once()
            except Exception:  # noqa: BLE001 -- an instrument never dies loud
                pass


class LoopIterSlow:
    def __init__(self, threshold_s: float = THRESHOLD_S, max_lines: int = MAX_LINES,
                 watch: Optional[SchedStallWatch] = None):
        self.threshold_s = threshold_s
        self.lines_left = max_lines
        #: P0C (review P6): an iteration that is its own forward (``run_ms`` at least half of it: a big prefill chunk of ~2 s is NORMAL on the Form B host --
        #: boot A used up all 20 lines by 11:28) is counted against its own quota, so the 20 lines of the host-side causes (sched, recv, result ...)
        #: stay for the stalls that matter; a line that carries a stack is never withheld (the sampler bounds those itself)
        self.run_lines_left = max_lines
        self.iter = 0
        self._t0 = 0.0
        self._spans: Dict[str, float] = {}
        #: S2: the sched-span stack sampler (default on; None with FLLIPER_LOOP_ITER_SLOW_STACK=0)
        if watch is None and stack_enabled():
            ws = watch_settings()
            # the 2-s tier's bound follows the line's own threshold unless FLLIPER_LOOP_ITER_SLOW_STACK_S sets it (as before)
            watch = SchedStallWatch(stack_threshold_s(threshold_s), max_dumps=ws["max_dumps"], poll_s=ws["poll_s"],
                                    tail_s=ws["tail_s"], tail_every_s=ws["tail_every_s"], tail_max=ws["tail_max"])
        self.watch = watch
        #: §77: the whole-iteration watch (default on; FLLIPER_LOOP_ITER_WATCH=0 / FLLIPER_LOOP_ITER_SLOW_STACK=0 = off)
        self.iter_watch: Optional[IterStallWatch] = None
        if stack_enabled() and iter_watch_enabled():
            self.iter_watch = IterStallWatch(stack_threshold_s(threshold_s))
        if self.watch is None:
            logging.getLogger(__name__).info("%s BLOCKED reason=switch_off (%s=0): LOOP-ITER-SLOW names the span but not the call inside it",
                                             STACK_MARK, STACK_ENV)
        self._stack: Optional[str] = None
        self._sched_t0: Optional[float] = None

    def begin(self) -> None:
        self.iter += 1
        self._t0 = time.perf_counter()
        if self.iter_watch is not None:
            self.iter_watch.arm()   # §77: three attribute writes; a RUN-mode iteration that continue's is re-armed by the next begin
        self._spans = {}
        self._stack = None

    def sched_begin(self) -> None:
        """S2: the sched span opens (before get_next_batch_to_run)."""
        self._sched_t0 = time.perf_counter()
        if self.watch is not None:
            self.watch.arm()

    def sched_end(self) -> None:
        """S2: the sched span closed; a span past the bound without a dump is ``missed(gil)``."""
        if self.watch is None:
            return
        path = self.watch.disarm()
        t0 = self._sched_t0
        if path is not None:
            self._stack = path
        elif t0 is not None and time.perf_counter() - t0 >= self.watch.threshold_s + 2 * self.watch.poll_s \
                and self.watch.dumps < self.watch.max_dumps:
            # two polls past the bound and no dump: the watch thread never got the GIL inside the span
            self._stack = "missed(gil)"

    def span(self, name: str, t0: float) -> None:
        self._spans[name] = self._spans.get(name, 0.0) + (time.perf_counter() - t0) * 1e3

    def end(self, logger: logging.Logger) -> None:
        if self.iter_watch is not None:
            self.iter_watch.disarm()
        total_s = time.perf_counter() - self._t0
        if total_s < self.threshold_s:
            return
        if self._stack is None:
            if float(self._spans.get("run_ms", 0.0)) >= 0.5 * total_s * 1e3:
                if self.run_lines_left <= 0:
                    return
                self.run_lines_left -= 1
            else:
                if self.lines_left <= 0:
                    return
                self.lines_left -= 1
        split = " ".join(f"{k}={v:.1f}" for k, v in self._spans.items())
        logger.warning("LOOP-ITER-SLOW iter=%d total_ms=%.1f %s t=%.3f%s", self.iter, total_s * 1e3, split, time.time(),
                       "" if self._stack is None else " stack=%s" % self._stack)
