# SPDX-License-Identifier: Apache-2.0
"""formhp-idle-kpi-1113 (I2B5): the IDLE-LOAD target figure of a detached peer, written to the peer's log -- idle power of ITS card and the spin share.

WHY. Idle current is lowered only by REMOVING the idle load (spin / poll), never by touching the cards' clocks. I1B2's event-driven idle
wait (formhp_peerwake + the armed round's period-free engine wait) removes the load; whether it is GONE is a number, and the boot has to print it. This module is
that instrument: when the host says IDLE and the peer is blocked, ONE bounded measuring window per idle episode reads

  * the card's power / P-state / SM clock / utilisation through NVML (READ calls only -- formhp_power_probe.make_reader; nothing is ever set, locked or reset),
  * the process' CPU time (``time.process_time``) over the window = the HOST spin share (a spinning core reads ~1.0, a blocked process ~0.0), and the busiest
    THREAD of the process by /proc/self/task (it names the thread that spins),
  * the card's utilisation mean = the DEVICE spin share (a resident kernel that spins reads ~100 %, an idle card ~0 %),

and prints ONE line ``FORMHP-IDLEKPI``. The line carries the verdict against formhp_power_probe's per-card ceilings (limits_for), named, never a silent pass.

NOT A POLL, NOT A GOVERNOR. The measuring thread blocks in ``PeerWake.wait_change`` (no timeout) until the host's state changes; only when the wake says
IDLE (``idle_signalled``) does it run its window -- settle, then ``hz`` NVML reads for ``window_s`` seconds, a handful of calls per idle episode -- and it
abandons the window at the first BUSY / stop. After the window it blocks again until the next change. It never writes to the card, never changes a clock,
and a failure of the instrument (no NVML, no /proc) is ONE named warning and the thread ends: the peer serves as before.

I3B5b: the episode needs the host to stay IDLE for settle + window (24 s by default since I4B5: 20 + 4) -- under the real agent load (15 requests/min, 2-8 concurrent) the host is empty for at most ~2-5 s
between requests, so no episode may come. The TICK line closes that: ``FORMHP-IDLEKPI-TICK`` every ``FLLIPER_FORMHP_IDLE_KPI_TICK_S`` seconds (default 5, 0 = off), ONE line with the card's power /
P-state / SM clock / utilisation, the host state (IDLE / BUSY / NOWAKE) and the age of that state, and the process CPU share since the previous tick -- it needs no episode and never stops the load.
It judges against the ceiling only when the host has been IDLE for at least the settle time (the burst's clocks are gone by then); otherwise ``vs_ceiling=-``.

Switch ``FLLIPER_FORMHP_IDLE_KPI`` (default ON, 0 / off / false / no = the instrument is not started). Window numbers (measuring parameters, not behaviour):
``FLLIPER_FORMHP_IDLE_KPI_SETTLE_S`` (20.0, I4B5: was 3.0), ``_WINDOW_S`` (4.0), ``_HZ`` (4.0).

Adopted, not rebuilt: NVML sampling + ceilings from formhp_power_probe.py (same repo, the G0 probe's reader), the wake's mark / wait_change from
formhp_peerwake.py. Nothing else new.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

TAG = "FORMHP-IDLEKPI"
ENV_SWITCH = "FLLIPER_FORMHP_IDLE_KPI"
ENV_SETTLE = "FLLIPER_FORMHP_IDLE_KPI_SETTLE_S"
ENV_WINDOW = "FLLIPER_FORMHP_IDLE_KPI_WINDOW_S"
ENV_HZ = "FLLIPER_FORMHP_IDLE_KPI_HZ"
ENV_TICK = "FLLIPER_FORMHP_IDLE_KPI_TICK_S"
TICK_TAG = "FORMHP-IDLEKPI-TICK"
DEFAULT_TICK_S = 5.0
#: I4B5: the settle time is the driver's own hysteresis, MEASURED: boot 6f1a3e2b93 (1114_004430), RTX 3080 18:00.0 (VictoriaMetrics nvidia_smi_*, 1 s): last kernel (utilisation > 0),
#: the card stayed at P2 / 1710 MHz / 117-118 W with utilisation 0 for 16 s and dropped to P8 / 210 MHz / 24 -> 20 W -- with the same processes, 19.1 GiB resident, no
#: software change in between. The first I3B5 episode (settle 3 s) therefore read the DECAY (117-127 W, max 153 W, verdict OVER) of a card that went on to idle at 20 W. 20 s = 16 s + margin.
DEFAULT_SETTLE_S = 20.0
DEFAULT_WINDOW_S = 4.0
DEFAULT_HZ = 4.0
#: the first episodes of a boot are all printed, later ones every 16th (plus every change of verdict): a long idle night must not fill the log
LOG_ALL_FIRST = 32
LOG_EVERY = 16


def enabled(env=None) -> bool:
    """``FLLIPER_FORMHP_IDLE_KPI``: default ON; 0 / off / false / no switches the instrument off."""
    src = os.environ if env is None else env
    return str(src.get(ENV_SWITCH, "1")).strip().lower() not in ("0", "off", "false", "no")


def _num(env, name: str, default: float, lo: float) -> float:
    src = os.environ if env is None else env
    raw = str(src.get(name, "") or "").strip()
    if not raw:
        return default
    try:
        v = float(raw)
    except ValueError:
        v = -1.0
    if not (v >= lo):
        logger.warning("%s=%r is not a number >= %g: the default %g stays", name, raw, lo, default)
        return default
    return v


def window_params(env=None) -> Tuple[float, float, float]:
    """(settle_s, window_s, hz) from the environment; a bad value keeps the default with a warning."""
    return (_num(env, ENV_SETTLE, DEFAULT_SETTLE_S, 0.0), _num(env, ENV_WINDOW, DEFAULT_WINDOW_S, 0.25), _num(env, ENV_HZ, DEFAULT_HZ, 0.1))


def card_label(name: Optional[str]) -> str:
    """The kind key of ``formhp_power_probe.limits_for`` from a CUDA device name ("NVIDIA GeForce RTX 3080" -> "3080"); an unknown name stays as it is (limits_for names the ceiling it used)."""
    n = str(name or "")
    if "3080" in n:
        return "3080"
    if "V100" in n.upper():
        return "v100"
    return n or "?"


def pci_bus_id(props: Any) -> Optional[str]:
    """``dddd:bb:dd.0`` from a torch device-properties object (pci_domain_id / pci_bus_id / pci_device_id); None when it does not carry them (the NVML reader then says it fell back to the index)."""
    try:
        return "%04x:%02x:%02x.0" % (int(props.pci_domain_id), int(props.pci_bus_id), int(props.pci_device_id))
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------------------------------------------------------------- process CPU
def thread_cpu_ticks(task_dir: str = "/proc/self/task") -> Dict[str, Tuple[str, int]]:
    """{tid: (thread name, utime + stime in clock ticks)} from /proc/self/task/*/stat. A thread that ended between the listing and the read is skipped, not guessed."""
    out: Dict[str, Tuple[str, int]] = {}
    try:
        tids = os.listdir(task_dir)
    except OSError:
        return out
    for tid in tids:
        try:
            with open(os.path.join(task_dir, tid, "stat"), "r") as f:
                raw = f.read()
        except OSError:
            continue
        lp, rp = raw.find("("), raw.rfind(")")
        if lp < 0 or rp < lp:
            continue
        rest = raw[rp + 2:].split()   # fields from "state" (index 0): utime = field 14 -> rest[11], stime = field 15 -> rest[12]
        try:
            out[tid] = (raw[lp + 1:rp], int(rest[11]) + int(rest[12]))
        except (IndexError, ValueError):
            continue
    return out


def busiest_thread(before: Dict[str, Tuple[str, int]], after: Dict[str, Tuple[str, int]], wall_s: float, hz: Optional[int] = None) -> Optional[Tuple[str, str, float]]:
    """(tid, name, share) of the thread with the most CPU between two ``thread_cpu_ticks`` readings (share = CPU seconds / wall seconds), or None when nothing could be read."""
    if hz is None:
        try:
            hz = int(os.sysconf("SC_CLK_TCK"))
        except (ValueError, OSError, AttributeError):
            hz = 100
    best: Optional[Tuple[str, str, float]] = None
    for tid, (name, ticks) in after.items():
        prev = before.get(tid)
        if prev is None or wall_s <= 0:
            continue
        share = max(0, ticks - prev[1]) / float(hz) / float(wall_s)
        if best is None or share > best[2]:
            best = (tid, name, share)
    return best


# ---------------------------------------------------------------------------------------------------------------------------------- the line
def _fmt(v: Any, spec: str = "g") -> str:
    return "n/a" if v is None else format(v, spec)


def build_line(*, rank: int, card: str, bus_id: Optional[str], episode: int, over: int, samples: int, window_s: float, summary: dict, util_mean: Optional[float],
               cpu_share: Optional[float], top_thread: Optional[Tuple[str, str, float]], verdict_ok: bool, verdict_text: str, notes: List[str]) -> str:
    """The one line. ``spin_share_gpu`` = utilisation mean / 100 (a resident spinning kernel reads ~1.0), ``spin_share_cpu`` = process CPU seconds / wall seconds (a spinning core reads
    ~1.0). A field the card or /proc did not answer is ``n/a`` -- never 0."""
    def med(field: str):
        e = summary.get(field) if summary else None
        return None if e is None else e.get("median")

    def mx(field: str):
        e = summary.get(field) if summary else None
        return None if e is None else e.get("max")

    top = "n/a" if top_thread is None else f"{top_thread[1]}[{top_thread[0]}]:{top_thread[2]:.3f}"
    note = f" notes={'; '.join(notes)[:200]}" if notes else ""
    return (f"{TAG} rank={rank} card={card} bus={bus_id or 'n/a'} episode={episode} samples={samples} window={window_s:.1f}s "
            f"idle_power_w median={_fmt(med('watts'))} max={_fmt(mx('watts'))} pstate={_fmt(med('pstate'))} sm_mhz={_fmt(med('sm_mhz'))} "
            f"spin_share_gpu={_fmt(None if util_mean is None else util_mean / 100.0, '.3f')} spin_share_cpu={_fmt(cpu_share, '.3f')} top_thread={top} "
            f"verdict={'OK' if verdict_ok else 'OVER'} over_episodes={over} [{verdict_text}]{note}")


def should_log(episode: int, verdict_ok: bool, last_ok: Optional[bool]) -> bool:
    """The first LOG_ALL_FIRST episodes, every LOG_EVERY-th after that, and every CHANGE of the verdict."""
    return episode <= LOG_ALL_FIRST or episode % LOG_EVERY == 0 or (last_ok is not None and verdict_ok != last_ok)


# ---------------------------------------------------------------------------------------------------------------------------------- the instrument
class IdleKpi:
    """One measuring thread per peer process. ``wake`` is the process' PeerWake (mark / wait_change / idle_signalled); ``reader_factory`` returns an object with ``read()`` -> sample
    dict and ``notes`` (formhp_power_probe.make_reader's shape). All clocks and the sleeper are injectable for the tests."""

    def __init__(self, wake: Any, rank: int, card: str, bus_id: Optional[str], reader_factory: Callable[[], Any], *, settle_s: float = DEFAULT_SETTLE_S,
                 window_s: float = DEFAULT_WINDOW_S, hz: float = DEFAULT_HZ, cpu_clock: Callable[[], float] = time.process_time, wall_clock: Callable[[], float] = time.monotonic,
                 sleeper: Callable[[float], None] = time.sleep, thread_ticks: Callable[[], Dict[str, Tuple[str, int]]] = thread_cpu_ticks,
                 log: Callable[[str], None] = lambda s: logger.info("%s", s)) -> None:
        self.wake, self.rank, self.card, self.bus_id = wake, int(rank), str(card), bus_id
        self.reader_factory = reader_factory
        self.settle_s, self.window_s, self.hz = float(settle_s), float(window_s), float(hz)
        self.cpu_clock, self.wall_clock, self.sleeper, self.thread_ticks, self.log = cpu_clock, wall_clock, sleeper, thread_ticks, log
        self.episode = 0
        self.over = 0
        self.aborted = 0
        self.last_ok: Optional[bool] = None
        self.last_line: Optional[str] = None
        self._reader: Any = None
        self._thread: Optional[threading.Thread] = None
        self._dead = False

    # -------------------------------------------------------------------------------------------------------------- one window
    def _still_idle(self) -> bool:
        return bool(self.wake.idle_signalled())

    def _ended(self) -> bool:
        """The instrument is stopped or the wake is closed (``wait_change`` returns at once after a close: the loop must end there, never spin on it)."""
        return self._dead or bool(getattr(self.wake, "_closed", False))

    def measure_once(self) -> Optional[str]:
        """Run ONE idle episode's window; returns the line (also logged when ``should_log``) or None when the host left idle before the window finished (counted in ``aborted``).
        Settle first (the card needs its time to leave the burst's clocks), then CPU / thread ticks at both ends of the sampling span and ``hz`` NVML reads in between."""
        from flliper.srt.layers.moe import formhp_power_probe as pp

        if self._reader is None:
            self._reader = self.reader_factory()
        dt = 1.0 / max(self.hz, 1e-6)
        t_end_settle = self.wall_clock() + self.settle_s
        while True:
            left = t_end_settle - self.wall_clock()
            if left <= 0:
                break
            self.sleeper(min(left, max(dt, 1.0)))   # I4B5: a 20 s settle is checked once a second (an abort at BUSY is not time critical), not at the sampling rate
            if not self._still_idle():
                self.aborted += 1
                return None
        cpu0, wall0, ticks0 = self.cpu_clock(), self.wall_clock(), self.thread_ticks()
        samples: List[dict] = []
        n_target = max(1, int(round(self.window_s * self.hz)))
        for _ in range(n_target):
            samples.append(self._reader.read())
            self.sleeper(dt)
            if not self._still_idle():
                self.aborted += 1
                return None
        wall1, cpu1, ticks1 = self.wall_clock(), self.cpu_clock(), self.thread_ticks()
        wall = max(wall1 - wall0, 1e-9)
        cpu_share = (cpu1 - cpu0) / wall
        top = busiest_thread(ticks0, ticks1, wall)
        if top is not None:   # the OS comm of a Python thread is often just "python3": name it by its Python thread name when the tid is one of ours
            py_names = {str(t.native_id): t.name for t in threading.enumerate() if getattr(t, "native_id", None)}
            top = (top[0], py_names.get(top[0], top[1]), top[2])
        summary = pp.summarize(samples)
        utils = [s["util"] for s in samples if s and s.get("util") is not None]
        util_mean = (sum(utils) / len(utils)) if utils else None
        max_w, max_sm, key = pp.limits_for(self.card)
        ok, text = pp.PowerAcceptance(max_w, max_sm).evaluate(summary)
        self.episode += 1
        if not ok:
            self.over += 1
        notes = list(getattr(self._reader, "notes", []) or [])
        if key != self.card:
            notes.append(f"ceiling of '{key}' used for card '{self.card}'")
        line = build_line(rank=self.rank, card=self.card, bus_id=self.bus_id, episode=self.episode, over=self.over, samples=len(samples), window_s=wall, summary=summary,
                          util_mean=util_mean, cpu_share=cpu_share, top_thread=top, verdict_ok=ok, verdict_text=text, notes=notes)
        self.last_line = line
        if should_log(self.episode, ok, self.last_ok):
            self.log(line)
        self.last_ok = ok
        return line

    # -------------------------------------------------------------------------------------------------------------- the thread
    def run(self) -> None:
        """Blocks in ``wake.wait_change`` (no timeout) between host state changes; a window only while the wake says IDLE. Any failure of the instrument ends the thread with ONE warning."""
        try:
            while not self._ended():
                mark = self.wake.mark()
                if self._still_idle():
                    self.measure_once()
                    # the window is done (or abandoned): sleep until the host's state changes -- BUSY, then the next IDLE, is the next episode
                    mark = self.wake.mark()
                    while self._still_idle() and not self._ended():
                        self.wake.wait_change(mark)
                        mark = self.wake.mark()
                    continue
                self.wake.wait_change(mark)
        except BaseException as exc:  # noqa: BLE001 -- an instrument never stops the peer
            logger.warning("%s rank %s: the idle measurement ends (%s: %s) -- the peer serves as before", TAG, self.rank, type(exc).__name__, exc)

    def start(self) -> bool:
        if self._thread is not None:
            return True
        self._thread = threading.Thread(target=self.run, name="formhp-idlekpi", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._dead = True


def tick_period(env=None) -> float:
    """Seconds between TICK lines (``FLLIPER_FORMHP_IDLE_KPI_TICK_S``, default 5; 0 / off = no tick thread). A value that is not a number >= 0 keeps the default with a warning."""
    src = os.environ if env is None else env
    raw = str(src.get(ENV_TICK, "") or "").strip().lower()
    if not raw:
        return DEFAULT_TICK_S
    if raw in ("off", "false", "no"):
        return 0.0
    try:
        v = float(raw)
    except ValueError:
        v = -1.0
    if not (v >= 0.0) or (0.0 < v < 0.5):
        logger.warning("%s=%r is not 0 or a number >= 0.5: the default %g stays", ENV_TICK, raw, DEFAULT_TICK_S)
        return DEFAULT_TICK_S
    return v


def host_state(wake: Any) -> Tuple[str, Optional[float]]:
    """(state, age_s) of the host as this peer knows it: IDLE (the host said IDLE, no BUSY since, a complete ringer), BUSY (a complete ringer, work is on), NOWAKE (no wake, an incomplete
    one, a stop source fired: the host's state is not known -- the old release timer / poll rules). The age is the time since the last BUSY / IDLE change when the wake carries it."""
    if wake is None:
        return "NOWAKE", None
    try:
        since = getattr(wake, "state_since", None)
        age = None if since is None else max(0.0, time.monotonic() - float(since))
        if not wake.armed or getattr(wake, "stop_pending", False):
            return "NOWAKE", None
        return ("IDLE" if wake.idle_signalled() else "BUSY"), age
    except Exception:  # noqa: BLE001
        return "NOWAKE", None


def build_tick_line(*, rank: int, card: str, bus_id: Optional[str], state: str, age_s: Optional[float], sample: dict, cpu_share: Optional[float], ceiling_w: float, judge: bool) -> str:
    """ONE line: card power / P-state / SM clock / utilisation of this peer's card + the host state and its age + the process CPU share since the last tick. A field the card did not answer is
    ``n/a`` (never 0). ``vs_ceiling`` is judged only for ``judge`` (host IDLE for at least the settle time): ``OVER`` / ``ok``, else ``-``."""
    w = sample.get("watts") if sample else None
    verdict = "-"
    if judge:
        verdict = "n/a" if w is None else ("OVER" if float(w) > float(ceiling_w) else "ok")
    return (f"{TICK_TAG} rank={rank} card={card} bus={bus_id or 'n/a'} host={state} age_s={_fmt(None if age_s is None else round(age_s, 1), 'g')} "
            f"power_w={_fmt(w)} pstate={_fmt((sample or {}).get('pstate'))} sm_mhz={_fmt((sample or {}).get('sm_mhz'))} util={_fmt((sample or {}).get('util'))} "
            f"cpu_share={_fmt(cpu_share, '.3f')} ceiling_w={ceiling_w:g} vs_ceiling={verdict}")


class IdleTick:
    """One thread per peer process: every ``period_s`` ONE TICK line (see :func:`build_tick_line`), whatever the host does. The only wait is ``Event.wait(period_s)`` (the stop event ends
    it at once); the only card access is the reader's ``read()`` (NVML reads, nothing is set). A failure of the instrument is ONE named warning and the thread ends."""

    def __init__(self, wake: Any, rank: int, card: str, bus_id: Optional[str], reader_factory: Callable[[], Any], *, period_s: float = DEFAULT_TICK_S, settle_s: float = DEFAULT_SETTLE_S,
                 cpu_clock: Callable[[], float] = time.process_time, wall_clock: Callable[[], float] = time.monotonic,
                 log: Callable[[str], None] = lambda s: logger.info("%s", s)) -> None:
        self.wake, self.rank, self.card, self.bus_id = wake, int(rank), str(card), bus_id
        self.reader_factory, self.period_s, self.settle_s = reader_factory, float(period_s), float(settle_s)
        self.cpu_clock, self.wall_clock, self.log = cpu_clock, wall_clock, log
        self.ticks = 0
        self.lines: List[str] = []
        self._stop_ev = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._reader: Any = None
        self._cpu0: Optional[float] = None
        self._wall0: Optional[float] = None

    def tick_once(self) -> str:
        from flliper.srt.layers.moe import formhp_power_probe as pp

        if self._reader is None:
            self._reader = self.reader_factory()
        sample = self._reader.read()
        cpu1, wall1 = self.cpu_clock(), self.wall_clock()
        share = None
        if self._cpu0 is not None and wall1 > self._wall0:
            share = (cpu1 - self._cpu0) / (wall1 - self._wall0)
        self._cpu0, self._wall0 = cpu1, wall1
        state, age = host_state(self.wake)
        max_w, _max_sm, _key = pp.limits_for(self.card)
        judge = state == "IDLE" and age is not None and age >= self.settle_s
        line = build_tick_line(rank=self.rank, card=self.card, bus_id=self.bus_id, state=state, age_s=age, sample=sample, cpu_share=share, ceiling_w=max_w, judge=judge)
        self.ticks += 1
        self.lines.append(line) if len(self.lines) < 8 else None
        self.log(line)
        return line

    def run(self) -> None:
        try:
            self._cpu0, self._wall0 = self.cpu_clock(), self.wall_clock()
            while not self._stop_ev.is_set():
                self.tick_once()
                if self._stop_ev.wait(self.period_s):
                    break
        except BaseException as exc:  # noqa: BLE001 -- an instrument never stops the peer
            logger.warning("%s rank %s: the tick ends (%s: %s) -- the peer serves as before", TICK_TAG, self.rank, type(exc).__name__, exc)

    def start(self) -> bool:
        if self._thread is not None:
            return True
        self._thread = threading.Thread(target=self.run, name="formhp-idlekpi-tick", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop_ev.set()


_KPI: Optional[IdleKpi] = None
_TICK: Optional[IdleTick] = None


def start_for_peer(wake: Any, rank: int, device: Any, env=None, log: Optional[Callable[[str], None]] = None) -> Optional[IdleKpi]:
    """Called once from the peer's ``serve_forever`` with the process' PeerWake (None = no wake) and its CUDA device. Starts (a) the TICK thread -- with or without a wake (host=NOWAKE then) --
    and (b) the episode instrument when there is a wake. Returns the episode instrument (None = switched off, no wake, or no card identity).
    ``log``: where the lines go (the V100 process has no logging configuration: its own ``log`` is passed; None = the module logger, the 3080 peers' way)."""
    global _KPI, _TICK
    if _KPI is not None:
        return _KPI
    if not enabled(env) or (wake is None and _TICK is not None):
        return None
    try:
        import torch

        props = torch.cuda.get_device_properties(device)
        card, bus = card_label(getattr(props, "name", None)), pci_bus_id(props)
        settle_s, window_s, hz = window_params(env)
        tick_s = tick_period(env)

        def factory():
            from flliper.srt.layers.moe import formhp_power_probe as pp

            return pp.make_reader(bus_id=bus, index=int(getattr(device, "index", 0) or 0))

        kw = {} if log is None else {"log": log}
        say = (lambda t: logger.info("%s", t)) if log is None else log
        max_w, max_sm, key = _ceiling(card)
        if tick_s > 0.0 and _TICK is None:
            _TICK = IdleTick(wake, rank, card, bus, factory, period_s=tick_s, settle_s=settle_s, **kw)
            _TICK.start()
            say("%s rank %s: tick armed card=%s bus=%s every %.1fs (ONE line: card power + host IDLE/BUSY/NOWAKE + its age + process CPU share; NVML reads only, no clock is touched)" % (
                TICK_TAG, rank, card, bus or "n/a", tick_s))
        if wake is None:
            return None
        _KPI = IdleKpi(wake, rank, card, bus, factory, settle_s=settle_s, window_s=window_s, hz=hz, **kw)
        _KPI.start()
        say("%s rank %s: idle measurement armed card=%s bus=%s settle=%.1fs window=%.1fs hz=%.1f ceiling=%gW/%dMHz(%s) (one window per idle episode, NVML reads only, no clock is touched)" % (
            TAG, rank, card, bus or "n/a", settle_s, window_s, hz, max_w, max_sm, key))
        return _KPI
    except Exception as exc:  # noqa: BLE001
        logger.warning("%s rank %s: not started (%s: %s)", TAG, rank, type(exc).__name__, exc)
        return None


def _ceiling(card: str) -> Tuple[float, int, str]:
    """(watts, sm MHz, key) of ``formhp_power_probe.limits_for`` for the arming line; a missing probe module is named, never a crash."""
    try:
        from flliper.srt.layers.moe import formhp_power_probe as pp

        return pp.limits_for(card)
    except Exception:  # noqa: BLE001
        return (float("nan"), 0, "n/a")


def reset_for_tests() -> None:
    global _KPI, _TICK
    if _KPI is not None:
        _KPI.stop()
    _KPI = None
    if _TICK is not None:
        _TICK.stop()
    _TICK = None
