# SPDX-License-Identifier: Apache-2.0
"""FORMHP-DSTEP: the Form B host's decode round cut at named marks (formhp-dstep-1026).

Why. DECODE-HOST-SPLIT (H58, fed by ``dflash_host_split``) prices the round in seven host spans, and its six device marks
show that the forward stream is busy for nearly the whole round (formb46 bs1: wall 31 ms = gpu draft 4.5 + gap 0.3 + gpu
verify 25.7 + accept/dext 0.6 + gap 0.3; formb46 bs6: wall 63 = 3.2 + 0.2 + 59.3 + 1.1). What those spans cannot say is
WHICH host work the card waits for: the verify's device span is 4 ms (bs1) to 9 ms (bs6) longer than the captured graph
(FORMHP-GRAPHCLOCK span) and the draft's device span equals the host's draft time after its wait -- both stretches are
host-paced (the card runs each kernel as the host issues it), and both lie between the round's host wait and the verify
replay, where nothing overlaps them. This line cuts the round finer, at marks that already run:

    FORMHP-DSTEP rank=0 n=<rounds> rows=<bs x block> wall_ms=<med> <mark>_ms=<med>/<max> ... (legend)

Marks, in round order (each = host ms since the previous mark of the same round; a mark the round did not reach is 0):

* ``d_prep``   draft begin -> the draft's host length wait (block prep, DCP prebuild, embed, envelope rebuild queued);
* ``d_pw``     -> the FORMHP-PREWAIT hooks (formhp-hostrunde-1027: the swap cascade's next IDLE plan, run before the wait);
* ``d_wait``   the length wait itself (``seq_lens_cpu_ready``: round N-1's publish; the host meets the previous verify here);
* ``d_build``  -> the draft ForwardBatch built and the sampler staged (window rebuild, req->token rows, the sum);
* ``d_load``   -> the draft graph's inputs copied and its attention planned (FlashInfer plan; with a device-length plan its
  three ``.to("cpu")`` reads drain the stream here);
* ``d_replay`` -> the draft graph launched;
* ``d_fwd``    -> the draft forward returned (output slicing, eager runners);
* ``d_sel``    -> the drafted block sampled (the eager DFlash2 selector / greedy head; ~0 when folded into the graph);
* ``d_blk``    -> the block copied (and broadcast to the shadows);
* ``v_prep``   -> the verify ForwardBatch prepared;
* ``v_ple``    -> the verify round's PLE stage posted;
* ``v_load``   -> the verify graph's inputs copied and its attention planned;
* ``v_drain``  -> the Form B window's pre-replay checks + the lagged stats / heat drain;
* ``v_tick``   -> the swap cascade's round tick (``FormhpHostRuntime.round_start``);
* ``v_pre``    -> the rest before the launch (graph clock, census probes);
* ``v_replay`` -> the verify graph launched;
* ``v_post``   -> after-replay bookkeeping + the post-replay hooks (PLE stage gated on the device);
* ``v_scan``   -> nemochonk-1220 (v19): the buffer-swap executor's scan half of the round's tick, run right after the launch (was in ``v_tick``);
* ``v_tail``   -> the target forward returned (output slicing);
* ``a_pred``   -> the target prediction (vocab argmax / logits adjustments / argmax);
* ``a_acc``    -> accept + bonus (kernel + rank sync);
* ``a_mamba``  -> the mamba / GDN state commit;
* ``a_pub``    -> PLE bonus stage + publish of the new lengths;
* ``x_kv``     -> the committed tokens into the draft KV;
* ``x_end``    -> the round's return value built;
* ``s_rest``   round end -> the next round's begin (scheduler: result processing, recv, schedule, HiCache, loop).

* ``sr_*``     the ``s_rest`` gap split by batch kind over the line's window (formhp-a0-srest-1104): ``sr_iters`` = scheduler
  iterations PFPAUSE filed between the rounds (extend/decode/idle/other), ``sr_ms`` their planning ms per round,
  ``sr_res_ms`` the result parts per round, ``sr_prefill`` the extend passes among them (0 = decode-only window, the K2a
  flag). Shares PFPAUSE's lifetime counters; no extra clock reads on the round path.

``wall`` = begin -> next begin (consecutive decode rounds only; a gap over 1 s restarts the window). Host ``perf_counter``
only: no device read, no sync, no collective. COST: one ``perf_counter`` and a dict add per mark (~25 per round), one line
per ``every`` rounds; off (``FLLIPER_FORMHP_DSTEP_EVERY=0`` or not a Form B host): one global read per mark.

CPU / GIL / RUN QUEUE (formhp-rundenaufwand-1027). The marks above say WHERE the round's wall goes, not WHY: on formb69
(5ab17f691, bs1) the host never waits for the card (``d_wait`` 0.04 ms, H58 ``sync`` 0), the round is host-bound (wall 30.2 ms
against a 20.5 ms GRAPHCLOCK span), and every host step grows together with the swap cascade's job size (formb69,
jobs of 0.6-1.7 GB: wall 27.4-29.0, jobs of 3.4-3.6 GB: wall 32-36 ms, ``x_kv`` 2.2 -> 5-7,
``a_acc`` 3.0 -> 4.5-6.4, ``s_rest`` 3.4 -> 4.6-5.2) and doubled on formb66 under the KV flapping (``d_load`` 1.25 -> 2.83,
``v_prep`` 0.68 -> 1.38). A step that is pure host work but takes twice as long is waiting for something that is not the
card: the GIL (the cascade's staging thread, the KV refill thread, the heat dump -- ``FLLIPER_GIL_SWITCH_INTERVAL_MS`` 0.2
hands the GIL over every 0.2 ms) or a CPU (the run queue: the SCHED_FIFO CPU-tier workers). The line therefore also carries:

* ``cpu_ms`` -- the scheduler thread's own CPU per round (``time.thread_time``, begin -> next begin), ``offcpu_ms`` = wall -
  cpu (GIL waits + device waits + run-queue waits), and ``cpu_by=<mark>:<med>,...`` the CPU of each mark (a mark whose wall
  is far above its CPU is waiting);
* ``run_ms`` / ``rq_ms`` / ``sleep_ms`` per round from the kernel's ``/proc/thread-self/schedstat`` (on-CPU / runnable but
  not running / the rest = blocked: GIL futex, device sync) over the line's rounds; §38 ``idle_wait_ms`` = the part of ``sleep`` the
  thread waited ON PURPOSE (§36: the RUN's idle iteration on the next round's seq word, GIL released) and ``blocked_ms`` = sleep - idle
  (GIL futex, device syncs, I/O) -- since §36 ``sleep_ms`` alone is no GIL measure any more;
* ``thr=<name>:<cpu ms per round>,...`` -- the other Python threads of the process (top 6 by CPU, schedstat), and
  ``proc_cpu_ms`` -- the whole process's CPU per round (``/proc/self/stat``; native pool threads included).

Cost: one ``thread_time`` per mark (~25 per round) and, once per line, ~20 small ``/proc`` reads. Linux only; elsewhere the
schedstat fields read ``-``.

HOSTPACE (formhp-hostrunde-1027). Clean formb75 (753fd0c40, bs1, same GPU window ~18.7 ms) read the post-replay marks
DOUBLED on (``a_acc`` 2.0 -> 4.4, ``a_mamba`` 1.0 -> 2.3, ``x_kv`` 1.7 -> 4.1, ``s_rest`` 2.7 -> 4.8 ms, ``d_wait``
5.0 -> 0.03) while the pre-replay marks stayed (``d_load`` 1.25 -> 1.1, ``v_prep`` 0.68 -> 0.63) -- the moment FORMHP-CPU-WARM
began reading (0 -> 349 MiB per window) and ``proc_cpu`` rose 250 -> 420 ms per round. Same work, slower host: the scheduler
thread competes for its core / L3 / DRAM with the CPU tier during the GPU window. To make that a number per boot, every
``FLLIPER_FORMHP_DSTEP_PACE_EVERY`` rounds (default 16, 0 = off) the line times two FIXED probes on the scheduler thread at
two points: ``pre`` = right after ``d_wait`` (the card and the CPU tier idle) and ``post`` = right after ``a_pub`` (inside the
GPU window, the CPU tier serving the verify). ``cpu`` = a 256-step dict loop (L1-resident: core / SMT / frequency); ``mem`` =
1024 reads of a 131072-int list in random order (~4.7 MB, beyond L2, inside an idle L3: L3 eviction / DRAM bandwidth).
Fields: ``pace_cpu_us=<pre med>/<post med> pace_mem_us=<pre>/<post> pace_x=<cpu post/pre>/<mem post/pre>``; ``pace_x`` ~1
= the post-replay marks are work, ~2 = the host runs at half speed in the window. The probe time is charged to no mark
(the round wall carries it: ~4 x 30 us every 16th round).

Fremdprojekte: the mark-chain shape is the in-tree H58 ``DflashRoundSplit`` and pdflip ``#DGAP-SPLIT``; Basalt
(MIT, Basalt) prices the same stretches with its ``decode_gaps().mark(n)`` stations
(src/program/generate.cpp, src/core/verify.cpp:3536-3591) -- the idea, not code.
"""

from __future__ import annotations

import contextlib
import logging
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

__all__ = [
    "MARKS",
    "FormhpDStep",
    "ThreadCensus",
    "active",
    "begin",
    "decode_rounds_total",
    "eff_round",
    "end",
    "install",
    "mark",
    "note_eff_round",
    "parse_dstep_line",
    "reset_for_tests",
]

MARKS: Tuple[str, ...] = (
    "d_prep", "d_pw", "d_wait", "d_build", "d_load", "d_replay", "d_fwd", "d_sel", "d_blk",
    "v_prep", "v_ple", "v_load", "v_drain", "v_tick", "v_pre", "v_replay", "v_post", "v_switch", "v_scan", "v_tail",
    "a_pred", "a_acc", "a_mamba", "a_pub", "x_kv", "x_end", "x_chain", "x_cxx", "s_rest",
)
#: nemochonk-1223: ``v_switch`` = the exchange's switch behind the round's launch (BufSwapHost.after_launch), ``v_scan`` then only the search and its copies; the switch at a boundary, before
#: the launch, stays in ``v_tick``; ``v_post`` holds the round's counters.
#: formhp-cxxloop-1029: ``x_cxx`` = the post-verify stretch run as ONE C++ round-engine command (FORMHP-CXXLOOP stage TAIL): the host
#: time to stage its inputs, queue it and do its bookkeeping; a_acc .. x_chain stay 0 in such a round.
#: formhp-devdraft-b3-1028: ``x_chain`` = the draft of round N+1 launched at the end of round N (FORMHP-DRAFT-CHAIN); the marks the
#: chained draft passes on its way (d_build / d_load / d_replay / ...) are suspended (:func:`suspended`), so its whole host time lands
#: on ``x_chain`` and the next round's ``d_*`` stay that round's own draft work (0 in a round that verifies a chained block).
_MARK_SET = frozenset(MARKS)
#: a round that begins this long after the previous one ended did not follow it (no request, a prefill phase)
IDLE_RESTART_S = 1.0
DEFAULT_EVERY = 64
#: formhp-hostrunde-1027: HOSTPACE probes every N rounds (FLLIPER_FORMHP_DSTEP_PACE_EVERY)
DEFAULT_PACE_EVERY = 16
_PACE_D = {i: i * 2654435761 % 4093 for i in range(32)}
_PACE_LIST: Optional[List[int]] = None
_PACE_IDX: Optional[List[int]] = None

#: formhp-holdprice-1108 THE EFFECTIVE DECODE ROUND, published per line (no per-round work): the merge gate's quantity
#: (devtools/merge_tor.py: ``eff = (wall_sum_ms - n x (sr_ms.extend + sr_res_ms.extend)) / n`` -- begin -> next begin of the window's
#: consecutive decode rounds, pauses > IDLE_RESTART_S restart the window and never count, the prefill passes between the rounds
#: taken out). The CHUNK-ROOM hold price reads it (``formhp_chunk_fit.ChunkFit.hold_round_price``) instead of a lend window's wall
#: clock over its few decode rounds (230v7n: 5524 -> 5958 -> 4358 ms "per round" against 20-50 ms real rounds, the price then
#: refused every lend for the rest of the boot). ``ms`` = EMA over the windows (EFF_ROUND_EMA), ``last`` = the latest window's value,
#: ``n`` = its rounds, ``rows`` = its median verify rows, ``windows`` = windows folded, ``t`` = perf_counter of the latest window.
#: A window whose prefill share cannot be separated (no PFPAUSE counters) publishes nothing -- merge_tor counts such lines out too.
EFF_ROUND: Dict[str, Any] = {"ms": None, "last": None, "n": 0, "rows": 0, "windows": 0, "t": None, "rounds_total": 0}
#: review holdprice-1108 A1: ``rounds_total`` = decode rounds of every CLOSED window (line or pause restart, separable or not), folded
#: in ``_reset`` -- the C++ RUN engine feeds DSTEP only (``formhp_round_run._dstep_round``), never ``note_round_cold``'s DECODE_COLD
#: (230v7n: 1531 FORMHP-ROUND lines TP0 for the whole boot against >= 3136 DSTEP rounds in 21 min); read via ``decode_rounds_total``.
EFF_ROUND_EMA = 0.3
#: a window shorter than this is no round measurement (the line's own every is 64)
EFF_ROUND_MIN_N = 8


def note_eff_round(wall_sum_ms: float, n: int, pf_ms: Optional[float], rows: int = 0, t: Optional[float] = None) -> Optional[float]:
    """Fold one window's effective round into EFF_ROUND (see there); returns the window's value or None (not separable / too short /
    not positive). Never raises."""
    try:
        n = int(n)
        if pf_ms is None or n < EFF_ROUND_MIN_N or wall_sum_ms <= 0.0:
            return None
        eff = min(float(wall_sum_ms) / n, (float(wall_sum_ms) - max(0.0, float(pf_ms))) / n)
        if eff <= 0.0:
            return None  # the +-1 iteration edge of the PFPAUSE delta took a prefill pass whose wall is not in the window
        old = EFF_ROUND["ms"]
        EFF_ROUND["ms"] = eff if old is None else (1.0 - EFF_ROUND_EMA) * float(old) + EFF_ROUND_EMA * eff
        EFF_ROUND["last"] = eff
        EFF_ROUND["n"] = n
        EFF_ROUND["rows"] = int(rows)
        EFF_ROUND["windows"] = int(EFF_ROUND["windows"]) + 1
        EFF_ROUND["t"] = time.perf_counter() if t is None else float(t)
        return eff
    except Exception:  # noqa: BLE001 -- an instrument feed never breaks the round
        return None


def decode_rounds_total() -> int:
    """review holdprice-1108 A1: every decode round DSTEP saw so far -- the closed windows plus the open one (no work per round: one
    int and one len read). 0 while DSTEP is off."""
    d = _ACTIVE
    try:
        return int(EFF_ROUND.get("rounds_total", 0) or 0) + (len(d._wall) if d is not None else 0)
    except Exception:  # noqa: BLE001 -- an instrument read never raises
        return 0


def eff_round() -> Dict[str, Any]:
    """A copy of EFF_ROUND (``ms`` None = no window published yet)."""
    return dict(EFF_ROUND)


def _pace_cpu(n: int = 256) -> int:
    d = _PACE_D
    s = 0
    for i in range(n):
        s += d[i & 31] ^ i
    return s


def _pace_mem() -> int:
    global _PACE_LIST, _PACE_IDX
    if _PACE_LIST is None:
        import random

        _PACE_LIST = [i * 7919 + 100003 for i in range(1 << 17)]  # distinct int objects (no small-int cache)
        rng = random.Random(1027)
        _PACE_IDX = [rng.randrange(1 << 17) for _ in range(1024)]
    lst = _PACE_LIST
    s = 0
    for j in _PACE_IDX:
        s += lst[j]
    return s


def pace_every() -> int:
    try:
        return max(0, int(os.environ.get("FLLIPER_FORMHP_DSTEP_PACE_EVERY", DEFAULT_PACE_EVERY)))
    except ValueError:
        return DEFAULT_PACE_EVERY


def _med_max(xs: List[float]) -> str:
    if not xs:
        return "-"
    s = sorted(xs)
    return f"{s[len(s) // 2]:.2f}/{s[-1]:.2f}"


def _mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _med(xs: List[float]) -> float:
    s = sorted(xs)
    return s[len(s) // 2] if s else 0.0


#: §38: ns the scheduler thread spent in DELIBERATE GIL-free idle waits (§36: the RUN's idle iteration on the next round's seq word) -- off
#: CPU and not runnable, so schedstat counts them as ``sleep``; ``blocked_ms`` = sleep - this (GIL futex, device syncs, I/O)
_IDLE_WAIT_NS = [0]


def note_idle_wait(ns: int) -> None:
    """§38: the scheduler thread waited ``ns`` on purpose (GIL released, nothing to do) -- kept apart from GIL / device blocking."""
    _IDLE_WAIT_NS[0] += max(0, int(ns))


def _read_schedstat(path: str) -> Optional[Tuple[float, float]]:
    """(on-CPU ns, run-queue wait ns) of one task from ``.../schedstat``; None when unreadable."""
    try:
        with open(path, "rb") as fh:
            f = fh.read().split()
        return float(f[0]), float(f[1])
    except (OSError, ValueError, IndexError):
        return None


def _proc_cpu_s() -> Optional[float]:
    """utime + stime of the whole process (``/proc/self/stat``, clock ticks) in seconds."""
    try:
        with open("/proc/self/stat", "rb") as fh:
            raw = fh.read()
        rest = raw[raw.rindex(b")") + 2:].split()
        hz = float(os.sysconf("SC_CLK_TCK"))
        return (float(rest[11]) + float(rest[12])) / hz
    except (OSError, ValueError, IndexError, AttributeError):
        return None


class ThreadCensus:
    """Per line: the calling (scheduler) thread's schedstat and every Python thread's on-CPU time, as deltas since the
    previous line. ``read`` injectable for tests: ``read(path) -> (on_cpu_ns, runq_ns) | None``."""

    def __init__(self, read: Callable[[str], Optional[Tuple[float, float]]] = _read_schedstat,
                 proc_cpu: Callable[[], Optional[float]] = _proc_cpu_s,
                 threads: Callable[[], List[Tuple[str, Optional[int]]]] = None):
        self._read = read
        self._proc_cpu = proc_cpu
        self._threads = threads or (lambda: [(t.name, getattr(t, "native_id", None)) for t in threading.enumerate()])
        self._prev_main: Optional[Tuple[float, float]] = None
        self._prev_idle: Optional[int] = None
        self._prev_thr: Dict[Tuple[str, int], float] = {}
        self._prev_proc: Optional[float] = None
        self._main_tid: Optional[int] = None

    def sample(self, rounds: int, wall_ms_total: float) -> List[str]:
        """Fields for one line covering ``rounds`` rounds and ``wall_ms_total`` ms; the first call only primes."""
        out: List[str] = []
        n = max(1, int(rounds))
        tid = threading.get_native_id() if hasattr(threading, "get_native_id") else None
        self._main_tid = tid
        main = self._read(f"/proc/self/task/{tid}/schedstat") if tid is not None else None
        prev, self._prev_main = self._prev_main, main
        idle_now = int(_IDLE_WAIT_NS[0])
        prev_idle, self._prev_idle = self._prev_idle, idle_now
        if main is not None and prev is not None:
            run = (main[0] - prev[0]) / 1e6 / n
            rq = (main[1] - prev[1]) / 1e6 / n
            sleep = max(0.0, wall_ms_total / n - run - rq)
            idle = max(0.0, (idle_now - (prev_idle if prev_idle is not None else idle_now)) / 1e6 / n)
            out.append(f"run_ms={run:.2f} rq_ms={rq:.2f} sleep_ms={sleep:.2f} idle_wait_ms={idle:.2f} blocked_ms={max(0.0, sleep - idle):.2f}")
        else:
            out.append("run_ms=- rq_ms=- sleep_ms=- idle_wait_ms=- blocked_ms=-")
        thr: List[Tuple[float, str]] = []
        seen: Dict[Tuple[str, int], float] = {}
        for name, ntid in self._threads():
            if ntid is None or ntid == tid:
                continue
            st = self._read(f"/proc/self/task/{ntid}/schedstat")
            if st is None:
                continue
            key = (str(name), int(ntid))
            seen[key] = st[0]
            p = self._prev_thr.get(key)
            if p is not None:
                thr.append(((st[0] - p) / 1e6 / n, str(name).replace(",", "_").replace(" ", "_").replace(":", "_")))
        self._prev_thr = seen
        thr.sort(reverse=True)
        out.append("thr=" + (",".join(f"{nm}:{ms:.2f}" for ms, nm in thr[:6]) if thr else "-"))
        pc = self._proc_cpu()
        pp, self._prev_proc = self._prev_proc, pc
        out.append(f"proc_cpu_ms={(pc - pp) * 1000.0 / n:.2f}" if pc is not None and pp is not None else "proc_cpu_ms=-")
        return out


class FormhpDStep:
    """Mark chain of one decode round; one ``FORMHP-DSTEP`` line every ``every`` rounds."""

    def __init__(
        self,
        every: int = DEFAULT_EVERY,
        *,
        rank: int = 0,
        clock: Callable[[], float] = time.perf_counter,
        emit: Optional[Callable[[str], None]] = None,
        cpu_clock: Optional[Callable[[], float]] = time.thread_time,
        census: Optional["ThreadCensus"] = None,
        pace: Optional[int] = None,
        tags: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.every = max(0, int(every))
        self.rank = int(rank)
        # formhp-dstep-mtp-1105: fixed key=value fields of this worker, written last before the legend (the MTP/NEXTN round: ``spec=mtp
        # rows_per_req=4``, so evaluators take bs = rows / rows_per_req; the DFlash line carries none -- their fallback is 8)
        self.tags: Dict[str, Any] = dict(tags or {})
        self._clock = clock
        self._emit = emit if emit is not None else logger.info
        self._t: Optional[float] = None  # last mark of the open round (None = no round open)
        self._cur: Dict[str, float] = {}
        self._rows = 0
        self._begin_t: Optional[float] = None
        self._end_t: Optional[float] = None
        self._series: Dict[str, List[float]] = {k: [] for k in MARKS}
        self._wall: List[float] = []
        self._marked: List[float] = []  # M1'c: per wall, that round's marked ms (marks + s_rest)
        self._rows_seen: List[int] = []
        self.lines = 0
        # formhp-rundenaufwand-1027: the scheduler thread's CPU beside the wall (None = off)
        self._cpu_clock = cpu_clock
        self._c: Optional[float] = None
        self._ccur: Dict[str, float] = {}
        self._cbegin: Optional[float] = None
        self._cend: Optional[float] = None
        self._cseries: Dict[str, List[float]] = {k: [] for k in MARKS}
        self._cpu: List[float] = []
        self._census = census if census is not None else (ThreadCensus() if cpu_clock is not None else None)
        # formhp-hostrunde-1027: HOSTPACE (probe medians per point, us)
        self._pace_every = pace_every() if pace is None else max(0, int(pace))
        self._pace_round = 0
        self._pace_due = False
        self._pace: Dict[str, List[float]] = {"pre_cpu": [], "pre_mem": [], "post_cpu": [], "post_mem": []}
        # formhp-draftclock-1029: measured values outside the mark chain (e.g. ``draft_gpu`` = the draft's card time by events)
        self._vals: Dict[str, List[float]] = {}
        # formhp-a0-srest-1104 (+ review fix): PFPAUSE lifetime snapshot at the WINDOW start (None until the first begin)
        self._sr_prev: Optional[Dict[str, float]] = None

    # -- the round ------------------------------------------------------------------------------------------------------
    def begin(self, rows: int = 0) -> None:
        now = self._clock()
        cnow = self._cpu_clock() if self._cpu_clock is not None else None
        if self._begin_t is None and self._census is not None:
            try:  # prime the census at the first round of the process
                self._census.sample(1, 0.0)
            except Exception:  # noqa: BLE001
                pass
        if self._begin_t is None and self._sr_prev is None:
            self._sr_snapshot()  # the first window starts here; boot/warmup iterations before it are not its delta
        if self._begin_t is not None and self._end_t is not None and now - self._end_t <= IDLE_RESTART_S:
            self._wall.append((now - self._begin_t) * 1000.0)
            self._series["s_rest"].append((now - self._end_t) * 1000.0)
            # M1'c: the marked time of the SAME round as this wall (the mark series run one round ahead of the walls)
            self._marked.append(sum(self._cur.values()) + (now - self._end_t) * 1000.0)
            if cnow is not None and self._cbegin is not None and self._cend is not None:
                self._cpu.append((cnow - self._cbegin) * 1000.0)
                self._cseries["s_rest"].append((cnow - self._cend) * 1000.0)
        elif self._begin_t is not None and self._end_t is not None:
            self._reset()  # a pause: the window restarts
            if self._census is not None:
                try:  # the census deltas restart with the window (a pause is not round time)
                    self._census.sample(1, 0.0)
                except Exception:  # noqa: BLE001
                    pass
        self._begin_t = now
        self._end_t = None
        self._t = now
        self._cur = {}
        self._rows = int(rows)
        self._cbegin = self._c = cnow
        self._cend = None
        self._ccur = {}
        self._pace_round += 1
        self._pace_due = bool(self._pace_every) and self._pace_round % self._pace_every == 0

    def mark(self, name: str) -> None:
        t0 = self._t
        if t0 is None or name not in _MARK_SET:
            return
        now = self._clock()
        self._cur[name] = self._cur.get(name, 0.0) + (now - t0) * 1000.0
        self._t = now
        c0 = self._c
        if c0 is not None:
            c = self._cpu_clock()
            self._ccur[name] = self._ccur.get(name, 0.0) + (c - c0) * 1000.0
            self._c = c
        if self._pace_due and (name == "d_wait" or name == "a_pub"):
            self._probe("pre" if name == "d_wait" else "post")

    def value(self, name: str, ms: float) -> None:
        """formhp-draftclock-1029: one measured value (ms) for the line's ``<name>_ms=med/max`` field (any round of the window)."""
        self._vals.setdefault(str(name), []).append(float(ms))

    def _probe(self, point: str) -> None:
        """HOSTPACE: the two fixed probes, charged to no mark (the chain restarts after them)."""
        clk = self._clock
        t0 = clk()
        _pace_cpu()
        t1 = clk()
        _pace_mem()
        t2 = clk()
        self._pace[point + "_cpu"].append((t1 - t0) * 1e6)
        self._pace[point + "_mem"].append((t2 - t1) * 1e6)
        self._t = clk()
        if self._c is not None:
            self._c = self._cpu_clock()

    def _mean_fields(self) -> List[str]:
        """M1'c (forward-paketplan-v4-1103 §3, review v3 M-1/H-4.3): MEANS beside the medians. Medians are never added (a
        budget of medians does not close); the mean of a mark times n is its share of the window's wall. ``wall_mean`` x n =
        ``wall_sum``; ``mean_by`` = every mark's mean (marks with a mean below 0.5 us left out); ``mean_cover_pct`` = the marked
        time (marks + s_rest) of exactly the rounds whose wall is counted / their wall: the rest is the stretch after a round's
        last mark that no mark takes. Per round one dict sum at ``begin`` (~1 us); the rest once per line."""
        if not self._wall:
            return []
        wm = _mean(self._wall)
        means = [(k, _mean(self._series[k])) for k in MARKS if self._series[k]]
        sw = sum(self._wall)
        cover = 100.0 * sum(self._marked) / sw if sw > 0 else 0.0
        out = [f"wall_mean_ms={wm:.2f} wall_sum_ms={sum(self._wall):.1f}",
               "mean_by=" + (",".join(f"{k}:{m:.3f}" for k, m in means if m >= 0.0005) or "-"),
               f"mean_cover_pct={cover:.1f}"]
        if self._cpu:
            out.append(f"cpu_mean_ms={_mean(self._cpu):.2f}")
        return out

    def _sr_snapshot(self) -> None:
        """formhp-a0-srest-1104 review fix: the base snapshot belongs to the WINDOW start, not to the line.
        ``_reset()`` runs after every line and restarts every pause; the first ``begin()`` seeds the very first
        window. A pause (or the boot phase before the first round) therefore stays out of the NEXT window's
        delta instead of being charged to it. A dict copy, no clock read, never raises."""
        try:
            from flliper.srt import formhp_pfpause as _pf

            now = _pf.lifetime()
        except Exception:  # noqa: BLE001 -- an instrument never breaks the round
            return
        if now:
            self._sr_prev = dict(now)

    def _sr_fields(self) -> List[str]:
        """formhp-a0-srest-1104 (forward-paketplan-v7 §A0-b): the ``s_rest`` gap split by batch kind, without extra clock
        reads. FORMHP-PFPAUSE already files every scheduler iteration between two rounds under its batch kind
        (extend / decode / idle / other) and every popped result under the kind of the PROCESSED batch; this reads that
        module's lifetime counters (``lifetime()``) and reports the delta since the WINDOW start
        (``_sr_snapshot``): ``sr_iters`` counts the iterations the gap held, ``sr_ms`` their planning ms per round,
        ``sr_res_ms`` the result parts per round, ``sr_prefill`` the extend passes among them (0 = a decode-only
        window -- the K2a flag of the plan). Reads never raise; without PFPAUSE state the fields stay away."""
        try:
            from flliper.srt import formhp_pfpause as _pf

            now = _pf.lifetime()
        except Exception:  # noqa: BLE001 -- an instrument never breaks the line
            return []
        if not now:
            return []
        prev = self._sr_prev or {}

        def d(key: str) -> float:
            return float(now.get(key, 0.0)) - float(prev.get(key, 0.0))

        kinds = ("extend", "decode", "idle", "other")
        resk = ("extend", "decode", "other")
        n = max(1, len(self._wall))
        it = {k: int(d(k)) for k in kinds}
        return ["sr_iters=" + ",".join(f"{k}:{it[k]}" for k in kinds),
                "sr_ms=" + ",".join(f"{k}:{d(k + '_ms') / n:.1f}" for k in kinds),
                "sr_res_ms=" + ",".join(f"{k}:{d('res_' + k + '_ms') / n:.1f}" for k in resk),
                f"sr_prefill={it['extend']}"]

    def _sr_extend_ms(self) -> Optional[float]:
        """formhp-holdprice-1108: the prefill ms inside this window -- the PFPAUSE extend iterations' planning + run (``extend_ms``) and
        their result parts (``res_extend_ms``) since the window start, i.e. merge_tor's ``n x (sr_ms.extend + sr_res_ms.extend)``.
        None = no PFPAUSE counters (not separable). Never raises."""
        try:
            from flliper.srt import formhp_pfpause as _pf

            now = _pf.lifetime()
        except Exception:  # noqa: BLE001 -- an instrument never breaks the line
            return None
        if not now:
            return None
        prev = self._sr_prev or {}
        return sum(float(now.get(k, 0.0)) - float(prev.get(k, 0.0)) for k in ("extend_ms", "res_extend_ms"))

    def _pace_fields(self) -> List[str]:
        p = self._pace
        if not (p["pre_cpu"] and p["post_cpu"]):
            return []
        pc, qc, pm, qm = (_med(p[k]) for k in ("pre_cpu", "post_cpu", "pre_mem", "post_mem"))
        xc = qc / pc if pc > 0 else float("nan")
        xm = qm / pm if pm > 0 else float("nan")
        return [f"pace_cpu_us={pc:.1f}/{qc:.1f} pace_mem_us={pm:.1f}/{qm:.1f} pace_x={xc:.2f}/{xm:.2f} "
                f"pace_n={len(p['pre_cpu'])}/{len(p['post_cpu'])}"]

    def end(self) -> Optional[str]:
        if self._t is None:
            return None
        self._end_t = self._clock()
        self._t = None
        if self._c is not None:
            self._cend = self._cpu_clock()
            self._c = None
            for k in MARKS:
                if k != "s_rest":
                    self._cseries[k].append(self._ccur.get(k, 0.0))
        for k in MARKS:
            if k != "s_rest":
                self._series[k].append(self._cur.get(k, 0.0))
        self._rows_seen.append(self._rows)
        if self.every and len(self._wall) >= self.every:
            return self._line()
        return None

    # -- the line -------------------------------------------------------------------------------------------------------
    def _line(self) -> str:
        n = len(self._wall)
        rows = sorted(self._rows_seen)[len(self._rows_seen) // 2] if self._rows_seen else 0
        parts = [f"FORMHP-DSTEP rank={self.rank} n={n} rows={rows} wall_ms={_med_max(self._wall)}"]
        try:  # formhp-draftq-1030: the drafter numerics of this boot, named on every line when not the default bf16
            from flliper.srt.formhp_draft_quant import effective_mode

            _dq = effective_mode()
        except Exception:  # noqa: BLE001 -- an instrument never breaks the round
            _dq = "bf16"
        if _dq != "bf16":
            parts.append(f"dq={_dq}")
        parts += [f"{k}_ms={_med_max(self._series[k])}" for k in MARKS]
        parts += self._mean_fields()
        parts += self._sr_fields()
        # formhp-holdprice-1108: the window's effective round (merge_tor's eff) for the CHUNK-ROOM hold price -- once per line
        note_eff_round(sum(self._wall), n, self._sr_extend_ms(), rows)
        if self._cpu:
            off = [max(0.0, w - c) for w, c in zip(self._wall, self._cpu)]
            parts.append(f"cpu_ms={_med_max(self._cpu)} offcpu_ms={_med_max(off)}")
            parts.append("cpu_by=" + ",".join(f"{k}:{_med(self._cseries[k]):.2f}" for k in MARKS if self._cseries[k]))
        parts += self._pace_fields()
        for k in sorted(self._vals):  # formhp-draftclock-1029 (draft_gpu_ms: CUDA events around the draft forward + selection)
            if self._vals[k]:
                parts.append(f"{k}_ms={_med_max(self._vals[k])} {k}_n={len(self._vals[k])} {k}_mean_ms={_mean(self._vals[k]):.2f}")
        if self._census is not None:
            try:
                _cs = self._census.sample(n, sum(self._wall))
                parts += _cs
                # P0F v2: FEATURE-EFFECT publish_blocking reads this line's run-queue wait and the length wait (d_wait) with its CPU
                try:
                    import re as _re

                    from flliper.srt.managers.overlap_utils import p0f_publish_note

                    _m = _re.search(r"rq_ms=([0-9.]+)", " ".join(_cs))
                    p0f_publish_note(float(_m.group(1)) if _m else None,
                                     _med(self._series["d_wait"]) if self._series.get("d_wait") else None,
                                     _med(self._cseries["d_wait"]) if self._cseries.get("d_wait") else None)
                except Exception:  # noqa: BLE001 -- an instrument never breaks the round
                    pass
                try:  # formhp-schedcore-1104 (H4): FEATURE-EFFECT sched-own-core reads the same line (rq, sleep = the eval's
                    # "GIL-Warten", cpu, pace_x cpu post/pre, rows) -- no extra clock or /proc read
                    import re as _re2

                    from flliper.srt.formhp_sched_core import dstep_note as _sc_note

                    _j = " ".join(_cs)
                    _rq = _re2.search(r"rq_ms=([0-9.]+)", _j)
                    # §38: the GIL / device blocking without the deliberate idle wait of §36 (sleep_ms where the line has no split)
                    _sl = _re2.search(r"blocked_ms=([0-9.]+)", _j) or _re2.search(r"sleep_ms=([0-9.]+)", _j)
                    _p = self._pace
                    _px = None
                    if _p["pre_cpu"] and _p["post_cpu"] and _med(_p["pre_cpu"]) > 0:
                        _px = _med(_p["post_cpu"]) / _med(_p["pre_cpu"])
                    _sc_note(float(_rq.group(1)) if _rq else None, float(_sl.group(1)) if _sl else None,
                             _med(self._cpu) if self._cpu else None, _px, rows)
                except Exception:  # noqa: BLE001 -- an instrument never breaks the round
                    pass
            except Exception:  # noqa: BLE001 -- an instrument never breaks the round
                pass
        # formhp-dstep-mtp-1105: the worker's fixed tags LAST among the fields (before the legend), so every reader that matches
        # " n=.. rows=.. wall_ms=.." keeps working
        parts += [f"{k}={v}" for k, v in self.tags.items()]
        parts.append(
            "(med/max over n consecutive decode rounds, host perf_counter ms between named marks of the round: d_* draft, "
            "wall_mean/mean_by = means (x n = sums; medians never add up), mean_cover_pct = marked time (marks + s_rest) / wall of the same rounds, "
            "v_* verify launch path, a_* accept, x_* draft-KV append, s_rest = round end -> next begin; sr_* = the s_rest gap "
            "split by PFPAUSE\'s per-kind iteration counters since this window's first begin -- pause / line reset restart the window, "
            "±1 iteration at the edges (per-round means; sr_prefill = "
            "extend passes between the rounds, 0 = decode-only window; sr_ms excludes the sr_res_ms result parts); the card idles "
            "for the host between the round's wait (d_wait) and v_replay; cpu = the scheduler thread's own CPU "
            "(thread_time), offcpu = wall - cpu, cpu_by = CPU per mark (med); run/rq/sleep = schedstat per round of this "
            "thread: on CPU / runnable without a CPU / blocked (GIL, device); thr = other Python threads' CPU per round; "
            "proc_cpu = the whole process per round; pace = fixed host probes pre (after d_wait) / post (after a_pub, inside the "
            "GPU window), pace_x = post/pre: ~1 work, ~2 the host runs at half speed in the window)"
        )
        line = " ".join(parts)
        try:  # formhp-phase-choice-effect-1102: the round bound of 'phase-choice' rides this line's own median
            from flliper.srt import formhp_phase_choice_effect as _pce

            _pce.round_ms(_med(self._wall))
        except Exception:  # noqa: BLE001 -- an instrument never breaks the round
            pass
        self.lines += 1
        try:
            self._emit(line)
        except Exception:  # noqa: BLE001 -- an instrument never breaks the round
            pass
        self._reset()
        return line

    def _reset(self) -> None:
        if self is _ACTIVE:  # review holdprice-1108 A1: the window's rounds into the process-wide count before they are cleared
            EFF_ROUND["rounds_total"] = int(EFF_ROUND.get("rounds_total", 0) or 0) + len(self._wall)
        for v in self._series.values():
            v.clear()
        for v in self._cseries.values():
            v.clear()
        self._wall.clear()
        self._marked.clear()
        self._cpu.clear()
        self._rows_seen.clear()
        for v in self._pace.values():
            v.clear()
        for v in self._vals.values():
            v.clear()
        self._sr_snapshot()  # formhp-a0-srest-1104 review fix: the next window's delta starts at its first mark


def parse_dstep_line(line: str) -> Dict[str, str]:
    """``key=value`` pairs of one FORMHP-DSTEP line (the legend in parentheses is dropped)."""
    i = line.find("FORMHP-DSTEP")
    if i < 0:
        raise ValueError("not a FORMHP-DSTEP line")
    body = line[i + len("FORMHP-DSTEP"):]
    j = body.find("(")
    if j >= 0:
        body = body[:j]
    out: Dict[str, str] = {}
    for tok in body.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


# -- process-wide hook (one decode worker per process) ---------------------------------------------------------------------
_ACTIVE: Optional[FormhpDStep] = None


def install(every: Optional[int] = None, *, rank: int = 0, tags: Optional[Dict[str, Any]] = None) -> Optional[FormhpDStep]:
    """Arm the instrument for this process (the Form B host's DFLASH worker, and -- formhp-dstep-mtp-1105 -- its NEXTN/EAGLE worker
    under the MTP drafter, calls it once). ``every`` None = the env ``FLLIPER_FORMHP_DSTEP_EVERY`` (default 64); 0 = off (nothing armed,
    every mark stays one global read). ``tags``: fixed ``key=value`` fields of the line after ``rows=``."""
    global _ACTIVE
    if every is None:
        try:
            from flliper.srt.environ import envs

            every = int(envs.FLLIPER_FORMHP_DSTEP_EVERY.get())
        except Exception:  # noqa: BLE001 -- an instrument never breaks construction
            every = DEFAULT_EVERY
    if int(every) <= 0:
        _ACTIVE = None
        return None
    _ACTIVE = FormhpDStep(int(every), rank=rank, tags=tags)
    logger.info(
        "FORMHP-DSTEP on: one line every %d decode rounds, marks %s (FLLIPER_FORMHP_DSTEP_EVERY; 0 = off)",
        int(every), ",".join(MARKS))
    return _ACTIVE


def active() -> Optional[FormhpDStep]:
    return _ACTIVE


def begin(rows: int = 0) -> None:
    d = _ACTIVE
    if d is not None:
        d.begin(rows)


def mark(name: str) -> None:
    d = _ACTIVE
    if d is not None and not _SUSPENDED:
        d.mark(name)


_SUSPENDED = 0


def value(name: str, ms: float) -> None:
    """formhp-draftclock-1029: a measured value for the active instance's line (no-op when DSTEP is off)."""
    d = _ACTIVE  # also inside suspended(): a value is no mark of the chain
    if d is not None:
        d.value(name, ms)


@contextlib.contextmanager
def suspended():
    """formhp-devdraft-b3-1028: marks inside the block are dropped; the clock runs on, so the first mark after it takes the time."""
    global _SUSPENDED
    _SUSPENDED += 1
    try:
        yield
    finally:
        _SUSPENDED -= 1


def end() -> None:
    d = _ACTIVE
    if d is not None:
        d.end()


def reset_for_tests() -> None:
    global _ACTIVE
    _ACTIVE = None
