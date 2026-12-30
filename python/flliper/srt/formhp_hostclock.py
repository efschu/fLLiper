# SPDX-License-Identifier: Apache-2.0
"""FORMHP-HOSTCLOCK: where the Form B host's time goes, per speculative window (formhp-q-1025).

One window = one target forward of the host = one pass over the L MoE layers (decode: the verify of the
draft block, T = bs x block rows). The line is written every ``FLLIPER_FORMHP_HOSTCLOCK_EVERY`` decode
windows (default 64; 0 = off) by the HOST rank only, so the first metal boot measures the host/GPU split
directly instead of inferring it::

    FORMHP-HOSTCLOCK rank=0 n=64 prefill_windows=<k> rows=<T> wall_ms=<med>/<max> moe_span_ms=..
        moe_host_ms=.. dense_ms=.. route_ms=.. classify_ms=.. door_submit_ms=.. cold_wave_ms=.. put_ms=..
        host_tier_ms=.. collect_ms=.. door_collect_ms=.. tail_ms=.. syncs=<per window>
        recv_ms=.. sched_ms=.. hicache_ms=.. draft_ms=.. vprep_ms=.. launch_ms=.. accept_ms=.. dext_ms=..
        result_ms=.. bcast_ms=.. bcast_n=.. gpu_moe_span_ms=<med>/<max> gpu_n=<k> gpu_unread=<k> (legend)

(one physical line). Terms, all ``perf_counter`` wall on the scheduler thread, med/max over the n windows:

* ``wall`` -- end of the previous decode window's last MoE layer -> end of this one (consecutive decode
  windows only): the whole host cycle (scheduler + draft + verify + accept), the number that has to reach
  ~8-9 ms for Basalt-class decode.
* ``moe_span`` -- layer 0 window start -> layer L-1 window end (the eager verify body: MoE windows plus the
  dense layers between them). ``moe_host`` = sum of the MoE phases below; ``dense = moe_span - moe_host``
  (attention / GDN / norms of the eager target, launched between the windows).
* MoE phases (``FormhpHostRuntime._window`` + the route in ``formhp_host_mlp``): ``route`` (router top-k +
  shared expert launch), ``classify`` (tier classify + the window's ONE fused device read), ``door_submit``,
  ``cold_wave`` (prefill / overflow waves), ``put`` (request puts to the peers incl. credit spins),
  ``host_tier`` (host Marlin call + shared add), ``collect`` (peer partial spins + accumulate), ``door_collect``
  (CPU tier wait), ``tail`` (instrument record + dtype cast).
* ``syncs`` -- device->host reads the window itself issues (the fused classify read; exchange spins are counted
  in ``put``/``collect`` time, not here).
* scheduler steps (deltas of ``decode_host_split.SPLIT`` / H49 ``COUNTERS`` between two window ends, the
  same leaf spans DECODE-HOST-SPLIT reports): ``recv`` (request broadcast), ``sched`` (incl. ``hicache``),
  ``draft``, ``vprep``/``launch``/``accept`` (parts of verify; ``launch`` contains the eager verify, i.e.
  ``moe_span``), ``dext``, ``result``, ``bcast`` (host-path barlink broadcasts) with ``bcast_n``.
* ``gpu_moe_span`` -- CUDA events on the forward stream at layer 0 start and layer L-1 end, read a window or
  more later with ``query()`` (never ``synchronize``); ``gpu_unread`` = windows whose events had not completed
  when the line was written. CPU-only processes print ``-``.

COST: ~20 ``perf_counter`` calls and float adds per window, two event records per decode window, one line per
``every`` windows. Nothing here takes a lock, a collective or a sync.

Fremdprojekte: the split itself is the in-tree DECODE-HOST-SPLIT (fnFL2 H58) counters, re-read here per Form B
window; no external code.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

__all__ = [
    "MOE_PHASES",
    "SCHED_FIELDS",
    "FormhpHostClock",
    "hostclock_every",
    "hostclock_from_env",
    "parse_hostclock_line",
]

MOE_PHASES: Tuple[str, ...] = (
    "route", "classify", "door_submit", "cold_wave", "put", "host_tier", "collect", "door_collect", "tail",
)
#: scheduler leaf spans read from decode_host_split.SPLIT (ms) + the H49 hicache poll + the broadcast count
SCHED_FIELDS: Tuple[str, ...] = (
    "recv_ms", "sched_ms", "hicache_ms", "draft_ms", "vprep_ms", "launch_ms", "accept_ms", "dext_ms",
    "result_ms", "bcast_ms",
)
DEFAULT_EVERY = 64


def hostclock_every() -> int:
    """FLLIPER_FORMHP_HOSTCLOCK_EVERY (default 64, 0 = off)."""
    try:
        from flliper.srt.environ import envs

        return max(0, int(envs.FLLIPER_FORMHP_HOSTCLOCK_EVERY.get()))
    except Exception:  # noqa: BLE001 -- an instrument never breaks construction
        return DEFAULT_EVERY


def _split_source() -> Optional[Dict[str, float]]:
    """The process-wide DECODE-HOST-SPLIT and H49 counters, read without side effects."""
    try:
        from flliper.srt.managers.scheduler_components.decode_host_split import SPLIT
        from flliper.srt.managers.scheduler_components.host_round_cost import COUNTERS
    except Exception:  # noqa: BLE001
        return None
    out = {name: float(getattr(SPLIT, name, 0.0)) for name in SCHED_FIELDS if name != "hicache_ms"}
    out["bcast_n"] = float(getattr(SPLIT, "bcast_n", 0.0))
    out["hicache_ms"] = float(getattr(COUNTERS, "hc_ms", 0.0))
    return out


def _med_max(xs: Sequence[float]) -> str:
    if not xs:
        return "-"
    s = sorted(xs)
    return f"{s[len(s) // 2]:.2f}/{s[-1]:.2f}"


class FormhpHostClock:
    """Per-window accumulator of the Form B host's time; one line every ``every`` decode windows."""

    def __init__(
        self,
        every: int = DEFAULT_EVERY,
        *,
        rank: int = 0,
        decode_rows_max: int = 8,
        split_source: Optional[Callable[[], Optional[Dict[str, float]]]] = _split_source,
        device_events: bool = True,
        emit: Optional[Callable[[str], None]] = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.every = max(0, int(every))
        self.rank = int(rank)
        self.decode_rows_max = int(decode_rows_max)
        self.split_source = split_source
        self.device_events = bool(device_events)
        self.emit = emit if emit is not None else logger.info
        self.clock = clock
        self._open = False
        self._round: Optional[int] = None
        self._rows = 0
        self._t0 = 0.0
        self._phase: Dict[str, float] = {}
        self._syncs = 0
        self._ev0: Any = None
        self._last_end: Optional[float] = None
        self._last_was_decode = False
        self._split_prev: Optional[Dict[str, float]] = split_source() if split_source is not None else None
        self._recs: List[Dict[str, float]] = []
        self._prefill = 0
        self._gpu_pending: Deque[Tuple[Any, Any]] = deque()
        self._gpu_ms: List[float] = []
        self.lines_written = 0

    @property
    def enabled(self) -> bool:
        return self.every > 0

    @property
    def is_open(self) -> bool:
        return self._open

    # -- hot path ---------------------------------------------------------------------------------------
    def begin_window(self, round_no: int, rows: int, h: Optional[torch.Tensor] = None) -> None:
        """Layer 0 of a round (idempotent within the round)."""
        if not self.enabled or (self._open and self._round == round_no):
            return
        self._open = True
        self._round = int(round_no)
        self._rows = int(rows)
        self._t0 = self.clock()
        self._phase = dict.fromkeys(MOE_PHASES, 0.0)
        self._syncs = 0
        self._ev0 = None
        if self.device_events and h is not None and h.is_cuda and self._rows <= self.decode_rows_max:
            try:
                self._ev0 = torch.cuda.Event(enable_timing=True)
                self._ev0.record()
            except Exception:  # noqa: BLE001
                self._ev0 = None

    def add(self, phase: str, ms: float) -> None:
        if self._open:
            self._phase[phase] = self._phase.get(phase, 0.0) + float(ms)

    def note_sync(self, n: int = 1) -> None:
        if self._open:
            self._syncs += int(n)

    def end_window(self) -> Optional[str]:
        """Layer L-1 done: close the window; returns the line when one was written."""
        if not self._open:
            return None
        self._open = False
        now = self.clock()
        decode = self._rows <= self.decode_rows_max
        split_now = self.split_source() if self.split_source is not None else None
        delta: Dict[str, float] = {}
        if split_now is not None and self._split_prev is not None:
            delta = {k: split_now.get(k, 0.0) - self._split_prev.get(k, 0.0) for k in split_now}
        self._split_prev = split_now
        if self._ev0 is not None:
            try:
                ev1 = torch.cuda.Event(enable_timing=True)
                ev1.record()
                self._gpu_pending.append((self._ev0, ev1))
            except Exception:  # noqa: BLE001
                pass
            self._ev0 = None
        self._poll_gpu()
        if not decode:
            self._prefill += 1
            self._last_end, self._last_was_decode = now, False
            return None
        moe_span = (now - self._t0) * 1000.0
        moe_host = sum(self._phase.values())
        rec: Dict[str, float] = {f"{p}_ms": v for p, v in self._phase.items()}
        rec.update(
            moe_span_ms=moe_span, moe_host_ms=moe_host, dense_ms=max(moe_span - moe_host, 0.0),
            syncs=float(self._syncs), rows=float(self._rows), **delta,
        )
        if self._last_end is not None and self._last_was_decode:
            rec["wall_ms"] = (now - self._last_end) * 1000.0
        self._last_end, self._last_was_decode = now, True
        self._recs.append(rec)
        if len(self._recs) >= self.every:
            return self._write()
        return None

    # -- reading ----------------------------------------------------------------------------------------
    def _poll_gpu(self) -> None:
        while self._gpu_pending:
            e0, e1 = self._gpu_pending[0]
            try:
                if not e1.query():
                    return
                self._gpu_ms.append(float(e0.elapsed_time(e1)))
            except Exception:  # noqa: BLE001
                pass
            self._gpu_pending.popleft()

    def _write(self) -> str:
        recs, self._recs = self._recs, []
        self._poll_gpu()
        gpu, self._gpu_ms = self._gpu_ms, []

        def col(key: str) -> List[float]:
            return [r[key] for r in recs if key in r]

        rows = sorted(col("rows"))
        parts = [
            f"FORMHP-HOSTCLOCK rank={self.rank} n={len(recs)} prefill_windows={self._prefill}",
            f"rows={int(rows[len(rows) // 2]) if rows else 0}",
            f"wall_ms={_med_max(col('wall_ms'))}",
            f"moe_span_ms={_med_max(col('moe_span_ms'))}",
            f"moe_host_ms={_med_max(col('moe_host_ms'))}",
            f"dense_ms={_med_max(col('dense_ms'))}",
        ]
        parts += [f"{p}_ms={_med_max(col(p + '_ms'))}" for p in MOE_PHASES]
        syncs = col("syncs")
        parts.append(f"syncs={sum(syncs) / max(len(syncs), 1):.1f}")
        parts += [f"{k}={_med_max(col(k))}" for k in SCHED_FIELDS]
        bn = col("bcast_n")
        parts.append(f"bcast_n={sum(bn) / max(len(bn), 1):.1f}" if bn else "bcast_n=-")
        parts.append(f"gpu_moe_span_ms={_med_max(gpu)} gpu_n={len(gpu)} gpu_unread={len(self._gpu_pending)}")
        parts.append(
            "(med/max over n decode windows; wall = previous decode window end -> this end, the host cycle; "
            "moe_span = layer-0 start -> layer-L-1 end of the eager verify; moe_host = sum of the MoE phases; "
            "dense = moe_span - moe_host; scheduler terms = DECODE-HOST-SPLIT deltas per window; "
            "gpu_moe_span = CUDA events read by query())"
        )
        self._prefill = 0
        line = " ".join(parts)
        self.lines_written += 1
        try:
            self.emit(line)
        except Exception:  # noqa: BLE001
            pass
        return line


def hostclock_from_env(*, rank: int = 0, decode_rows_max: int = 8) -> Optional[FormhpHostClock]:
    every = hostclock_every()
    if every <= 0:
        return None
    return FormhpHostClock(every, rank=rank, decode_rows_max=decode_rows_max,
                           device_events=torch.cuda.is_available())


def parse_hostclock_line(line: str) -> Dict[str, str]:
    """``key=value`` pairs of one FORMHP-HOSTCLOCK line (the legend in parentheses is dropped)."""
    i = line.find("FORMHP-HOSTCLOCK")
    if i < 0:
        raise ValueError("not a FORMHP-HOSTCLOCK line")
    body = line[i + len("FORMHP-HOSTCLOCK"):]
    j = body.find("(")
    if j >= 0:
        body = body[:j]
    out: Dict[str, str] = {}
    for tok in body.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out
