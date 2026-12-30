# SPDX-License-Identifier: Apache-2.0
"""Form-B (FormHP) exchange v2: rows+ids+weights put, N experts peers (v1: two), sequence flags.

Form A's ``HostMoEExchange`` (``host_moe_exchange.py``) broadcasts the MoE
input and reduces partial sums back into the host. Form B keeps the directed
reduce -- the partial-sum inbox per peer and the fixed ascending-seat summing
order are reused from there (this module imports the seat arithmetic of
``ExchangeGeometry`` instead of re-deriving it, and subclasses its error
family) -- and replaces the broadcast half:

  * the host PUTS ``[header | h | ids | weights]`` into each peer's request
    inbox (spec 3.1 step s3: one posted write per peer + flag), so a peer
    never pays for a broadcast of rows it shares no experts in;
  * ids and weights travel with the rows (top-k ids as int32, renormalised
    weights as fp32 -- the "20 KiB + 0.3 KiB" of spec 3.1); the peer needs
    both to run its own masked-id expert pass without another round trip;
  * synchronisation is monotone sequence flags (spec 3.1): release-store by
    the writer, acquire-spin with a deadline by the reader, no collective,
    no barrier. Two number spaces exist on purpose:
      - the PROTOCOL sequence ``seq = round * layers_per_round + layer``
        (mod 2**32) identifies the (round, layer) slot in the round; it is
        carried in the payload header and checked by exact match;
      - the per-slot USE COUNTER is what the flag word carries. It counts
        how often this physical buffer slot has been filled, strictly
        monotonically per slot, so chunk k and chunk k + depth on the same
        slot cannot be confused even though they share one protocol seq.
        Comparisons use NCCL-style serial arithmetic (half-space of the
        2**32 modulus), so wrap is normal, not an event.
  * prefill uses the SAME layout, chunked (spec 3.3): rows go in sub-chunks
    (default 2048 rows ~ 10 MiB, R8: the 3080 BAR1 window is 256 MiB and
    must hold depth x (rows+out) x both directions x both peers),
    double-buffered with credit wait; the chunk plan must cover T rows
    exactly.
  * the degradation is NAMED (the Form A rule carried over): a transport
    without put cannot run the directed exchange and falls back to the
    collective shape, which is reported through ``exchange_mode`` and
    logged once -- never silent.

Transport contract (duck-typed; the real one is barlink_bar1's ``put`` at
``barlink_bar1.py:3564`` + the sliding-window flag discipline already adopted
in ``barlink_bar1_pipe_ext.py``; the test one is the fake fabric in
``test/registered/unit/formhp/test_formhp_exchange_1025.py``):

    put(dst, source_ptr, nbytes, offset=0)   required for "put"/"in_band_flag"
    set_flag(dst, offset, value)              -> exchange_mode "put"
    read_flag(offset) -> int                  own window, acquire read
    ordered_puts == True                      required for "in_band_flag"
    broadcast(tensor, src)                    -> collective fallback
    reduce(tensor, dst) / all_reduce(tensor)  -> collective fallback

Every refusal names itself: window too small, deadline exceeded (naming the
counterpart rank that went silent), shape/dtype mismatch against the window
geometry, header (seq, chunk) mismatch after a wake-up.
"""

from __future__ import annotations

import functools
import math
import os
import struct
import threading
import time
import contextlib
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import torch

from flliper.srt import formhp_fresh_fill as _fresh
from flliper.srt import formhp_oom_retry as _oomr
from flliper.srt import formhp_pendfree as _pendfree
from flliper.srt import formhp_pf_line as _pf_line
# the ONE classification source of a window (formhp-pfrefuse-1110 S2a/F1). formhp_rows itself imports only logging + typing, so this
# module-level import cannot cycle. ``window_refusal`` is aliased so the method of the same name keeps the plain name.
from flliper.srt.formhp_rows import window_class, window_refusal as _window_refusal
from flliper.srt.layers.moe import formhp_pass_end as _pass_end
from flliper.srt.layers.moe.host_moe_exchange import (
    ExchangeGeometry,
    HostMoEExchangeError,
    HostMoEShapeMismatch,
    HostMoETransportUnusable,
    HostMoEWindowTooSmall,
)

__all__ = [
    "SEQ_MODULUS",
    "SEQ_LAYERS_PER_ROUND",
    "HEADER_WORDS",
    "HEADER_BYTES",
    "DEFAULT_PREFILL_SUB_CHUNK_ROWS",
    "DEFAULT_BUFFER_DEPTH",
    "seq_of",
    "seq_delta",
    "seq_not_older",
    "seq_is_stale",
    "FormhpShapeMismatch",
    "FormhpWindowTooSmall",
    "FormhpTransportUnusable",
    "FormhpPeerDeadline",
    "FormhpPeerGone",
    "FormhpHeaderMismatch",
    "FormhpChunkPlan",
    "plan_chunks",
    "FormhpExchangeGeometry",
    "FormhpExchangeV2",
]

# ---------------------------------------------------------------------------
# Sequence arithmetic (spec 3.1: seq = round*48 + layer, monotone, wrapping)
# ---------------------------------------------------------------------------

SEQ_MODULUS = 2**32
SEQ_HALF = SEQ_MODULUS // 2
SEQ_LAYERS_PER_ROUND = 48  # Qwen3.8-Flash-Next has 48 MoE layers

HEADER_WORDS = 4  # [seq, chunk_index, n_chunks, rows] as u32
HEADER_BYTES = HEADER_WORDS * 4
IDS_BYTES_PER_ID = 4  # int32: logical expert ids stay int32 on the wire
WEIGHT_BYTES_PER_WEIGHT = 4  # fp32: weights, and the slot size of a partial (the wire dtype of a partial: ``partial_dtype``)

DEFAULT_PREFILL_SUB_CHUNK_ROWS = 2048  # spec 3.3: 2048 rows = 10 MiB
DEFAULT_BUFFER_DEPTH = 2  # double-buffered (spec 3.3, risk R8)
#: formhp-pfbal-1026 (R2/R3): how often a host spin hands its thread to the caller's idle work (puts, the cold ring's refill)
IDLE_EVERY_S = 0.0005
_SCAN_WARNED = False   # formhp-pfcollect-1107: the once-per-boot WARN of a Python scan in the ready-order collect (a test resets it)


def formhp_pfcpp_why() -> str:
    """Why the C++ multi-flag wait did not serve (switched off, or the last refusal's reason)."""
    from flliper.srt.layers.moe import formhp_pfcpp

    return formhp_pfcpp.LAST_WHY or ("the C++ path is switched off (FLLIPER_FORMHP_PF_CPP=0)" if not formhp_pfcpp.enabled() else "")
#: formhp-pfcollect-1107: a collect wait of at least this many ms means the host was BLOCKED for the flag (its seen-time is the arrival itself)
ARR_EXACT_MIN_MS = 0.05
#: formhp-pfbal-1026 (R1): the pull area in a PEER's window (its own BAR1 region): consumed flags, then the out-slots its prefill
#: partials wait in until the host READS them. It lives in the space the window already has between the peer's request slots
#: and the control tail (the window is sized by the host's fp32 partial inbox, ~4x the peer's need) -- no VRAM is added.
PULL_ALIGN = 256
PULL_FLAG_BYTES = 64
PULL_DEPTH_MAX = 8


def _env_on(name: str, default: bool) -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(getattr(envs, name).get())
    except Exception:  # noqa: BLE001 -- the knob missing (a stub env): the default
        return default


def _env_rows(name: str, default: str) -> int:
    """nemochonk-1224: a switch that may hold for the passes of up to so many rows: 0 = off, 1 (on, true, yes) = every pass, a larger number = passes of at most that many rows. -> the most rows a pass may
    have, 0 = none. Anything else is ``default``."""
    try:
        from flliper.srt.environ import envs

        v = str(getattr(envs, name).get()).strip().lower()
    except Exception:  # noqa: BLE001 -- the knob missing (a stub env): the default
        v = default
    for text in (v, default):
        if text in ("0", "off", "false", "no", "none"):
            return 0
        if text in ("1", "on", "true", "yes"):
            return 1 << 62
        if text.isdigit():
            return int(text)
    return 0


#: formhp-dcgate-1109: the default of FLLIPER_FORMHP_SE5_DEVCOLLECT_MIN_ROWS (environ.py) when the knob cannot be read (a stub env) -- the measured break-even
DC_MIN_ROWS_DEFAULT = 641


def _env_int(name: str, default: int) -> int:
    try:
        from flliper.srt.environ import envs

        return int(getattr(envs, name).get())
    except Exception:  # noqa: BLE001 -- the knob missing (a stub env): the default
        return default


#: formhp-landbook-1111: the ONE name the device collect's landing buffers are booked under (``formhp_vram_ledger.hold``) --
#: one post per card/process, replaced by the next one, dropped at 0 (the ledger's own hold semantics). Same name the
#: landing's ``alloc_staged`` stage log carries.
DEVCOLLECT_LAND_BOOK_NAME = "devcollect-land"


#: formhp-landbook-1111 (review, cost): the post is re-sent to the ledger only when its ROUNDED-UP value changes (steps of this many MiB), never per landing --
#: 1536 landings and 384 chunk refreshes per round at 13 / 7.7 us measured ~25 ms (7 % of issue_ms). Rounding UP keeps it the safe side (booked a little too much,
#: never too little); a landing is ~10 MiB, so a step is a handful of landings.
LAND_BOOK_STEP_MIB = 32
_FVL: Any = None


def _fvl_mod() -> Any:
    global _FVL
    if _FVL is None:
        from flliper.srt import formhp_vram_ledger as _m

        _FVL = _m
    return _FVL



def _boot_floor_s(deadline_s: float) -> float:
    """formhp-bootwindow-1220 (dflash b16): the host's EAGER waits on its peers have the boot window's floor too -- while THIS host's
    window stands (``formhp_boot_window.host_floor_ns``: 0 on a peer, 0 outside the window) a deadline is never below the boot's.
    Device 20.12. (the first MTP boot of a tree whose door / exchange sources changed): the peers rebuilt their libraries,
    silent 20 s, and the first prefill's arrival wait ended the boot -- "FormhpPeerDeadline: arrival wait on rank 3 exceeded its
    deadline after 10.000002s: expected seq 0 chunk 0 (pulled, arrival order; still waiting: peers [3, 4])". 0 (no deadline) stays 0."""
    if not deadline_s:
        return deadline_s
    try:
        from flliper.srt import formhp_boot_window as _bw

        floor_ns = _bw.host_floor_ns()
    except Exception:  # noqa: BLE001 -- the floor never breaks a wait
        return deadline_s
    return max(float(deadline_s), floor_ns / 1e9) if floor_ns else deadline_s

class _LandBook:
    """formhp-landbook-1111 (v3, review 2): the bytes of the device collect's landing buffers that are IN FLIGHT, booked at the distributor BEFORE they
    allocate (every runtime allocation is booked, nothing on stock). The unit is the CHUNK, not the landing:

    * ``chunk_begin(nbytes)`` ONCE per chunk, before the first seat's landing: the sum of the seats' landing bytes (4 seats x ~10 MiB). Up: the hold is re-posted
      at once, ROUNDED UP to ``LAND_BOOK_STEP_MIB`` (never under-books);
    * ``chunk_free(nbytes)`` when the chunk's buffers go back to the pool: the PendFree ticket that holds them runs it from the poll that drops the payload
      (``on_free``; the polling thread, outside PendFree's lock, no GC), or the chunk itself when no ticket was made. No finalizer, no per-landing call;
    * HYSTERESIS: down only when the rounded value fell by MORE THAN TWO steps, or exactly at the round's end / window change / the idle check -- a chunk saw-tooth
      (+40 MiB at the begin, -40 MiB at a later free) crosses no step line, the posts stay a handful per round (review: 768 posts / ~13 ms before);
    * an EMPTY book is not dropped at the free that emptied it (the next chunk is ms away) and no clock thread does it either: the ledger's room readers PULL --
      ``settle()`` (registered with ``formhp_vram_ledger.register_pull``) runs before ``hard_room_mib`` / ``lendable_mib`` compute and drops the post of an empty book
      (no phantom post for a reader, in a decode phase too; what stands in between is at most 2 steps, ended by the round's end);
    * a chunk with NO ticket (PENDFREE off, a capture, record_stream) defers its free to the round's end (``defer_free`` / ``refresh``): torch parks those frees until
      the pass ends, the booking must not end with the chunk;
    * ``hard_room_mib`` is asked only on a RISE of the post and not inside the 10 s warning window; the ledger is called UNDER this book's lock (order book ->
      ledger, the ledger never calls back);
    * never brakes, never throws: every ledger call is wrapped (instrument); the runtime line is SOFT: a negative room earns ONE rate-limited
      warning, nothing else. The physical check stays in ``alloc_staged``."""

    __slots__ = ("_inflight", "_deferred", "begins", "frees", "peak_mib", "_last_warn", "_lock", "_posted", "_on", "posts", "__weakref__")

    def __init__(self) -> None:
        self._inflight = 0          # chunk landing bytes booked and not yet freed
        self._deferred = 0          # freed by a chunk WITHOUT a ticket: held to the round's end (torch parks those frees until the pass ends)
        self.begins = 0
        self.frees = 0
        self.peak_mib = 0.0
        self.posts = 0              # ledger posts actually sent (the cost figure)
        self._last_warn = 0.0
        self._posted = 0.0          # the MiB currently posted (rounded up to the step; 0 = no post)
        self._on = _env_on("FLLIPER_FORMHP_DEVCOLLECT_LANDBOOK", True)   # read ONCE per book: the switch is a boot setting, the import behind it costs microseconds per call
        self._lock = threading.Lock()
        if self._on:
            try:
                _fvl_mod().register_pull(self.settle)   # the ledger's room readers ask the empty book to settle first (no clock thread)
            except Exception:  # noqa: BLE001 -- an instrument
                pass

    @property
    def inflight_bytes(self) -> int:
        with self._lock:
            return self._inflight

    def chunk_begin(self, nbytes: int) -> None:
        with self._lock:
            self._inflight += int(nbytes)
            self.begins += 1
            mib = self._inflight / 1048576.0
            if mib > self.peak_mib:
                self.peak_mib = mib
            self._post_locked(mib, exact=False)

    def chunk_free(self, nbytes: int) -> None:
        with self._lock:
            self._inflight -= int(nbytes)
            self.frees += 1
            self._post_locked(self._inflight / 1048576.0, exact=False)

    def defer_free(self, nbytes: int) -> None:
        """A chunk whose buffers no ticket owns (PENDFREE off, a capture, the record_stream path): torch PARKS those frees until the pass ends (measured: 800 MiB alive, 64 booked
        when the booking ended with the chunk), so the booking stays until the round's end -- ``refresh()`` there releases it exactly."""
        with self._lock:
            self._deferred += int(nbytes)

    def refresh(self) -> None:
        """EXACT re-sync (round end, window change): the deferred frees go, the post follows the sum down to the last step, also to 0."""
        with self._lock:
            if self._deferred:
                self._inflight -= self._deferred
                self.frees += 1
                self._deferred = 0
            self._post_locked(self._inflight / 1048576.0, exact=True)

    def settle(self) -> None:
        """The ledger's PULL hook (formhp_vram_ledger.register_pull): called before ``hard_room_mib`` / ``lendable_mib`` compute. An EMPTY book (nothing in flight, nothing
        deferred) drops its post; a non-empty one keeps it. Not blocking: when this book's own lock is taken (the caller is inside a post of this book, or another thread
        is) the hook skips -- the reader then sees at most the standing post (<= 2 steps of phantom, ended at the round's end by ``refresh``)."""
        if not self._lock.acquire(blocking=False):
            return
        try:
            if self._inflight <= 0 and self._deferred <= 0 and self._posted > 0.0:
                self._post_locked(0.0, exact=True)
        finally:
            self._lock.release()

    def _post_locked(self, mib: float, exact: bool) -> None:
        """Caller holds ``_lock``. The post is the sum rounded UP to the step; up at once, down by hysteresis (or exactly); unchanged = no ledger call."""
        if not self._on:   # switch off = the pre-booked path alone (no post)
            return
        step = float(LAND_BOOK_STEP_MIB)
        target = 0.0 if mib <= 0.0 else math.ceil(mib / step) * step
        posted = self._posted
        if target == posted:
            return
        rising = target > posted
        if not rising and not exact and (posted - target) <= 2.0 * step:
            return                                             # the saw-tooth: no post
        try:
            led = _fvl_mod()
            # nemochonk-1224: the landing goes ahead whatever the book says -- booked, not asked (FLLIPER_FORMHP_LAND_BOOK_ASK=1 = asked first, 0.65 ms a post, as before)
            (led.hold if _env_on("FLLIPER_FORMHP_LAND_BOOK_ASK", False) else getattr(led, "post", led.hold))(DEVCOLLECT_LAND_BOOK_NAME, target)
            self._posted = target
            self.posts += 1
            if not rising or target <= 0.0:
                return
            now = time.monotonic()
            if now - self._last_warn < 10.0:   # rate limit: inside the window the room is not even asked
                return
            room = led.hard_room_mib(DEVCOLLECT_LAND_BOOK_NAME)
        except Exception:  # noqa: BLE001 -- the booking is an instrument, never a reason to brake the landing
            return
        if room is None or room >= 0.0:
            return
        self._last_warn = now
        import logging

        logging.getLogger(__name__).warning("FORMHP-SE5-DEVCOLLECT land booking: room %.0f MiB < need %.0f MiB", room, target)


def seq_of(round_no: int, layer: int, layers_per_round: int = SEQ_LAYERS_PER_ROUND) -> int:
    """The protocol sequence of window (round, layer), wrapped mod 2**32."""
    if round_no < 0:
        raise FormhpShapeMismatch(f"round_no must be >= 0, got {round_no}.")
    if not 0 <= layer < layers_per_round:
        raise FormhpShapeMismatch(
            f"layer {layer} is outside the round's {layers_per_round} layers."
        )
    return (round_no * layers_per_round + layer) % SEQ_MODULUS


def seq_delta(a: int, b: int) -> int:
    """Signed-as-modulus distance b -> a. The NCCL step-counter rule."""
    return (a - b) % SEQ_MODULUS


def seq_not_older(a: int, b: int) -> bool:
    """True when a >= b in serial arithmetic (equal or newer)."""
    return seq_delta(a, b) < SEQ_HALF


def seq_is_stale(a: int, b: int) -> bool:
    """True when a is strictly OLDER than b in serial arithmetic."""
    return a != b and seq_delta(b, a) <= SEQ_HALF


# ---------------------------------------------------------------------------
# Refusals -- each one is named, per the Form A rule
# ---------------------------------------------------------------------------


class FormhpShapeMismatch(HostMoEShapeMismatch):
    """A tensor handed in does not match the geometry the window was sized for."""


class FormhpWindowTooSmall(HostMoEWindowTooSmall):
    """The BAR1 window cannot hold flags + buffers for this geometry."""


class FormhpTransportUnusable(HostMoETransportUnusable):
    """The transport lacks an operation this exchange cannot do without."""


# Wait bound between MoE windows (was 10 s). A first-use Triton compile/autotune on the host can exceed 10 s and
# killed nothing but the peer; dead peers are caught by the board liveness check long before this fires.
PEER_DEADLINE_S = float(__import__("os").environ.get("FLLIPER_FORMHP_PEER_DEADLINE_S", "300"))


def silent_s() -> float:
    """formhp-quiet-1224: how long a prompt pass's watchdog waits for the next answer of ANY partner; then the waits are released, the pass ends by name and the server with it. Until the warm phases have their
    verdict ``PEER_DEADLINE_S``: kernels are compiled there (117 s for one of them). Afterwards ``FLLIPER_FORMHP_PEER_SILENT_S``, 60 s: in 26 logs of December the longest WHOLE pass whose cards
    all answered took 4.4 s on Qwen3.8-Flash-Next, 0.84 s on the 95B, 6.6 s on the 422B (9.9 s in its warm phases), and no kernel took more than 0.1 s to load. A partner that is gone is found by its
    heartbeat, long before."""
    from flliper.srt import formhp_boot_window as bw
    from flliper.srt.environ import envs

    if not bw.verdict_in():
        return PEER_DEADLINE_S
    s = float(envs.FLLIPER_FORMHP_PEER_SILENT_S.get())
    return min(PEER_DEADLINE_S, s) if s > 0.0 else PEER_DEADLINE_S


class FormhpPeerDeadline(HostMoEExchangeError):
    """An acquire-spin hit its deadline. The message NAMES the counterpart.

    Spec 3.1 s7: the combine spins on {peer1, peer2} with a deadline; the
    abort must say which rank went silent, because a silent rank is either
    a wedged spin kernel or a dead worker and the two are debugged in
    different places.
    """

    def __init__(self, counterparty: int, kind: str, expectation: str, waited_s: float):
        try:  # formhp-unmapfix-1030: FORMHP-DEADLINE-DUMP at EVERY raise site (once per counterpart pid, never raises)
            from flliper.srt.layers.moe import formhp_deadline_dump as _dd

            _dd.on_deadline_raised(int(counterparty), str(kind), str(expectation), float(waited_s))
        except Exception:  # noqa: BLE001
            pass
        self.counterparty = counterparty
        self.kind = kind  # "arrival" | "credit"
        self.expectation = expectation
        self.waited_s = waited_s
        super().__init__(
            f"{kind} wait on rank {counterparty} exceeded its deadline after "
            f"{waited_s:.6f}s: expected {expectation}. A silent writer is a "
            "wedged store kernel or a dead rank -- check the peer's "
            "spin-kernel liveness before blaming the transport."
        )


class FormhpWindowRefused(HostMoEExchangeError):
    """formhp-pfrefuse-1110 S4: the geometry refused a window BEFORE anything was sent. The key names the reason
    (``n_chunks_budget`` / ``seat_prefill_off``, see :func:`formhp_rows.window_refusal` -- an ``eager`` count is not a refusal, see S4b); a refusal in
    normal operation is a DEFECT alarm, never a retry. Nothing is put, no state changes."""

    def __init__(self, key: str, text: str, rows: int, n_chunks: int):
        self.key = key
        self.rows = rows
        self.n_chunks = n_chunks
        super().__init__(
            f"FORMHP-WINDOW-REFUSED key={key} rows={rows} n_chunks={n_chunks}: {text}"
        )


class FormhpPeerGone(HostMoEExchangeError):
    """formhp-t (peer detach): the counterpart of a wait is DEAD, not slow -- the detach board's liveness verdict
    (process gone, error/exit record, heartbeat silent), raised from inside the spin instead of waiting for the
    deadline. Names the rank and the reason."""

    def __init__(self, counterparty: int, kind: str, reason: str, waited_s: float):
        self.counterparty = counterparty
        super().__init__(
            f"{kind} wait on rank {counterparty} aborted after {waited_s * 1000.0:.1f} ms: rank {counterparty} is "
            f"gone ({reason}). Form B peer detach: refusing by name instead of hanging."
        )



class PassEndedReason(str):
    """formhp-pf2b-end2-1109 P1: the reason string a ``liveness`` hook returns when it is NOT the counterpart's death but the END of a PF2b stage
    episode the host announced (the 3080's stage pass ends at its first wait): the spin raises :class:`FormhpPassEnded` instead of
    :class:`FormhpPeerGone`."""


class FormhpPassEnded(FormhpPeerGone):
    """formhp-pf2b-end2-1109 P1: a spin ended because the host ended the stage episode, not because the counterpart died. ``first_wait`` is set by
    the window loop when nothing of the window was consumed yet (the first wait of a window): then the window is simply not served and the cursor
    stays UNBROKEN on its boundary (``FormhpPeerRuntime.serve_layer``)."""

    first_wait = False

class FormhpSitsOut(HostMoEExchangeError):
    """qwen-uebertrag-1223 (q14): not a failure -- the host runs THIS round without this card (:meth:`FormhpExchangeV2.sit_out`): one header at the round's first
    slot instead of the round's requests. The peer moves its round count on and waits for the next round."""


class FormhpHeaderMismatch(HostMoEExchangeError):
    """The payload header contradicts what the flag announced."""


# ---------------------------------------------------------------------------
# Chunk plan (spec 3.3: sub-chunks must cover T rows exactly)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FormhpChunkPlan:
    """Exact cover of ``rows`` by sub-chunks. Sum(counts) == rows by check."""

    rows: int
    sub_chunk_rows: int
    counts: Tuple[int, ...]

    def __post_init__(self) -> None:
        if sum(self.counts) != self.rows:
            raise FormhpShapeMismatch(
                f"chunk plan does not cover the rows: counts sum to "
                f"{sum(self.counts)}, rows is {self.rows}."
            )

    @property
    def n_chunks(self) -> int:
        return len(self.counts)

    def __iter__(self) -> Iterator[Tuple[int, int]]:
        start = 0
        for c in self.counts:
            yield start, c
            start += c

    def rows_of(self, chunk_k: int) -> int:
        return self.counts[chunk_k]


def plan_chunks(rows: int, sub_chunk_rows: int) -> FormhpChunkPlan:
    """Split ``rows`` into sub-chunks of at most ``sub_chunk_rows``.

    The tail chunk carries the remainder, so the plan covers T rows exactly
    -- no rounding up to the sub-chunk, because the exchange moves the actual
    bytes of each chunk, not the slot stride.
    """
    if rows < 1:
        raise FormhpShapeMismatch(f"plan_chunks: rows must be >= 1, got {rows}.")
    if sub_chunk_rows < 1:
        raise FormhpShapeMismatch(
            f"plan_chunks: sub_chunk_rows must be >= 1, got {sub_chunk_rows}."
        )
    n = -(-rows // sub_chunk_rows)
    counts = [sub_chunk_rows] * (n - 1) + [rows - (n - 1) * sub_chunk_rows]
    return FormhpChunkPlan(rows=rows, sub_chunk_rows=sub_chunk_rows, counts=tuple(counts))


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


#: payload slots start on this boundary (16 B stores / loads of the captured exchange kernels)
SLOT_ALIGN = 16


def _align_slot(nbytes: int) -> int:
    return -(-int(nbytes) // SLOT_ALIGN) * SLOT_ALIGN


@dataclass(frozen=True)
class FormhpExchangeGeometry:
    """Everything the two BAR1 windows and the refusals are computed from.

    One geometry describes both sides: the host's PARTIAL inbox (one slot per
    peer per buffer parity, fp32 partial rows) and every peer's REQUEST inbox
    (``[header | h | ids | weights]``). Slot strides are FIXED at construction
    (``stride_rows = max(max_decode_rows, prefill_sub_chunk_rows)``); a
    shorter round uses only the front of its slot, exactly as Form A's
    exchange does. This is what keeps re-mapping out of the hot path.
    """

    host_rank: int
    peers: Tuple[int, ...]
    hidden_size: int = 2560
    top_k: int = 10
    dtype_bytes: int = 2  # bf16 rows
    max_decode_rows: int = 8  # spec 3.1: T <= 8 (4 for MTP depth 3)
    prefill_sub_chunk_rows: int = DEFAULT_PREFILL_SUB_CHUNK_ROWS
    buffer_depth: int = DEFAULT_BUFFER_DEPTH
    layers_per_round: int = SEQ_LAYERS_PER_ROUND
    window_bytes: int = 0
    # WP11 fix: per-slot fills one (round, layer) window may use. The flag a
    # slot carries must be strictly monotone ACROSS windows, so each window owns
    # a disjoint block of ``max_uses_per_window`` counter values
    # (``slot_use``). 64 uses x buffer_depth 2 x 2048 rows = 262144 rows.
    max_uses_per_window: int = 64
    # formhp-prefill2-1026: bytes per element of a peer's partial in a PREFILL window -- the expert
    # tier's own arithmetic precision. 4 = fp32 (the CPU reference tiers compute fp32); a CUDA rank (Marlin W4A16, BF16
    # output) builds 2. Agreed at boot like every geometry field (``formhp_declaration``). Decode windows stay fp32.
    prefill_partial_bytes: int = 4
    # formhp-peerrtt-1026: the same for DECODE-size windows -- the peer's partial
    # travels in the Marlin output's own precision (bf16), 20 KiB per peer and layer at 4 rows instead of 40 KiB. Boot-agreed like every
    # geometry field. The captured host / peer window kernels carry both wire dtypes (``part_bytes`` of their endpoints).
    decode_partial_bytes: int = 4
    # formhp-collect-1029 FORMHP-XCHG-RING: bytes per element a host PARTIAL SLOT is sized for. 4 = fp32 (every slot holds a
    # full-stride fp32 partial, the layout before 29.10.); 2 = the prefill wire precision (bf16) -- a prefill partial is never
    # wider (``partial_dtype``) and a decode window (<= max_decode_rows rows) fits at fp32 either way (``part_chunk_bytes``), so
    # a 4-deep ring costs the window of the old 2-deep fp32 one. Boot-agreed like every geometry field.
    partial_slot_bytes: int = WEIGHT_BYTES_PER_WEIGHT
    # formhp-pfrefuse-1110 (S2a): the row counts of the DECODE rungs -- the ladder the peers capture their graphs for
    # (``formhp_construct.peer_graph_rows_for`` over ``formhp_rows.decode_ladder``), boot-agreed like every geometry field so BOTH
    # sides classify a window with the one function ``formhp_rows.window_class``. Empty = the wire rule only (more than one chunk,
    # or more rows than ``max_decode_rows``), the behavior before 10.11.
    decode_buckets: Tuple[int, ...] = ()
    #: v100-direkt-1228: partners whose window ends behind what is written there -- flags, request slots, the control inbox -- and is ``short_bytes`` long. Every other window has the size of the largest, the host's: a partner's
    #: is empty from its last request slot to the control tail, with four partners 117 of 160 MiB. Where nobody else can use that (a V100's window lies in memory made for it), it is not there
    short_windows: Tuple[int, ...] = ()
    short_bytes: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "short_windows", tuple(sorted(int(r) for r in self.short_windows if r in self.peers)))
        if self.partial_slot_bytes not in (2, 4):
            raise FormhpShapeMismatch(
                f"partial_slot_bytes must be 2 (bf16) or 4 (fp32), got {self.partial_slot_bytes}.")
        if self.partial_slot_bytes < self.prefill_partial_bytes:
            raise FormhpShapeMismatch(
                f"partial_slot_bytes {self.partial_slot_bytes} cannot hold a prefill partial of "
                f"{self.prefill_partial_bytes} bytes per element.")
        if self.prefill_partial_bytes not in (2, 4):
            raise FormhpShapeMismatch(
                f"prefill_partial_bytes must be 2 (bf16) or 4 (fp32), got {self.prefill_partial_bytes}.")
        if self.decode_partial_bytes not in (2, 4):
            raise FormhpShapeMismatch(
                f"decode_partial_bytes must be 2 (bf16) or 4 (fp32), got {self.decode_partial_bytes}.")
        # formhp-v100-1106 (S5): any number of experts peers (the rule 02.11.: up to
        # 4 partners at the switch -- 2x 3080 + 2x V100). The layout is a pure function of n_peers = len(peers): the host window
        # holds one arrival flag and one partial slot per peer per buffer parity, a peer window is the same for every peer, and
        # the sum runs host first, then the peers by ascending rank (= seat). Two peers give the v1 layout byte for byte.
        if len(self.peers) < 1:
            raise FormhpShapeMismatch(
                f"a Form B exchange needs at least one experts peer; got peers {self.peers}."
            )
        if len(set(self.peers)) != len(self.peers):
            raise FormhpShapeMismatch(f"peers {self.peers} repeat a rank.")
        if self.host_rank in self.peers:
            raise FormhpShapeMismatch(
                f"host_rank {self.host_rank} is also listed as a peer."
            )
        object.__setattr__(self, "decode_buckets", tuple(int(x) for x in self.decode_buckets))
        # F1: the rungs as ONE frozenset, built here once so window_class's membership test needs no set build per window
        object.__setattr__(self, "_decode_rungs", frozenset(self.decode_buckets))
        object.__setattr__(self, "_seat_order", tuple(sorted(self.peers)))
        world = max((self.host_rank, *self.peers)) + 1
        for name in ("hidden_size", "top_k", "dtype_bytes", "max_decode_rows",
                     "prefill_sub_chunk_rows", "buffer_depth", "layers_per_round",
                     "max_uses_per_window"):
            if getattr(self, name) <= 0:
                raise FormhpShapeMismatch(f"{name} must be positive, got {getattr(self, name)}.")
        if self.window_bytes <= 0:
            raise FormhpShapeMismatch(
                f"window_bytes must be positive, got {self.window_bytes}."
            )
        # Seat arithmetic is Form A's, reused rather than re-derived:
        # ascending rank order with the host skipped (ExchangeGeometry).
        object.__setattr__(
            self,
            "_reduce_geo",
            ExchangeGeometry(
                world=world,
                host_rank=self.host_rank,
                hidden_size=self.hidden_size,
                max_rows=self.stride_rows,
                dtype_bytes=WEIGHT_BYTES_PER_WEIGHT,  # partials are fp32
                window_bytes=self.window_bytes,
            ),
        )

    @property
    def stride_rows(self) -> int:
        return max(self.max_decode_rows, self.prefill_sub_chunk_rows)

    def slot_use(self, round_no: int, layer: int, chunk_k: int) -> int:
        """Per-slot USE COUNTER (before ``counter_start`` and the 2**32 wrap)
        of chunk ``chunk_k`` in window (round, layer).

        Strictly increasing per physical slot across windows: window ``w`` owns
        the block ``[w*U + 1, w*U + U]`` (``U = max_uses_per_window``) and
        chunk ``k`` fills use ``k // depth`` of it. A bare ``k // depth + 1``
        (the first WP4 cut) repeats the same value for chunk 0 of EVERY
        window, so a peer that starts waiting for window w+1 while the flag
        still carries window w's value wakes on the stale flag and reads a
        half-written or old payload.
        """
        in_window = chunk_k // self.buffer_depth
        if in_window >= self.max_uses_per_window:
            raise FormhpShapeMismatch(
                f"chunk {chunk_k} needs use {in_window + 1} of its window but "
                f"max_uses_per_window is {self.max_uses_per_window} "
                f"(buffer_depth {self.buffer_depth}); raise max_uses_per_window."
            )
        window = round_no * self.layers_per_round + layer
        return window * self.max_uses_per_window + in_window + 1

    def window_bytes_of(self, rank: int) -> int:
        """The size of ``rank``'s own window."""
        return int(self.short_bytes) if int(rank) in self.short_windows and self.short_bytes > 0 else int(self.window_bytes)

    @property
    def world(self) -> int:
        return self._reduce_geo.world

    @property
    def n_peers(self) -> int:
        return len(self.peers)

    @property
    def seat_order(self) -> Tuple[int, ...]:
        """The peers in seat order (ascending rank): the summing order and the order of the host window's per-peer blocks."""
        return self._seat_order

    def seat_of(self, peer: int) -> int:
        """The fixed seat index of ``peer`` (0-based): its position in ascending rank order. formhp-v100-1106: the index in
        ``seat_order``, so a peer rank that is not contiguous with the TP ranks (an external partner process, e.g. a V100 on
        another driver, joining as rank 3 / 4 or any id) still lands in the host window's per-peer block 0..n_peers-1. For
        contiguous ranks around the host (the TP world) this is Form A's ``slot_offset`` arithmetic, value for value."""
        if peer == self.host_rank or peer not in self.peers:
            raise FormhpShapeMismatch(f"{peer} is not a peer of host {self.host_rank}.")
        return self.seat_order.index(peer)

    # -- window layout ------------------------------------------------------
    # Host window:  [req_consumed flags | partial arrival flags | partial slots]
    # Peer window:  [request arrival flags | partial consumed flags | request slots]
    # Flags are u32; arrival/consumed values are the per-slot USE counters.
    @property
    def req_chunk_bytes(self) -> int:
        return (
            HEADER_BYTES
            + self.stride_rows * self.hidden_size * self.dtype_bytes
            + self.stride_rows * self.top_k * IDS_BYTES_PER_ID
            + self.stride_rows * self.top_k * WEIGHT_BYTES_PER_WEIGHT
        )

    @property
    def part_chunk_bytes(self) -> int:
        """One host partial slot: header + the widest partial it can carry -- a prefill sub-chunk at ``partial_slot_bytes``
        (formhp-collect-1029; 4 = the fp32 slot of before) or a decode window at fp32, whichever is larger."""
        return HEADER_BYTES + max(self.stride_rows * self.hidden_size * self.partial_slot_bytes,
                                  self.max_decode_rows * self.hidden_size * WEIGHT_BYTES_PER_WEIGHT)

    def partial_dtype(self, rows: int, n_chunks: int) -> torch.dtype:
        """The wire dtype of a peer's partial in a window of ``n_chunks`` chunks, this chunk ``rows`` rows (both sides
        derive it from the same header numbers). formhp-prefill2-1026, the partial travels in the
        experts' own arithmetic precision (the Marlin W4A16 call's BF16 output; the fp32 widening added nothing but
        bytes). A PREFILL window (= :meth:`is_prefill_window`, the ONE classification both sides share since F1) follows
        ``prefill_partial_bytes``; formhp-peerrtt-1026 G: a decode-size window follows ``decode_partial_bytes`` (the captured host / peer
        window kernels read and write both). 2 = bf16, 4 = fp32; the slots are sized by ``partial_slot_bytes`` (fp32 unless formhp-collect-1029's wire slots are on), a
        bf16 partial in an fp32 slot uses its front."""
        prefill = self.is_prefill_window(rows, n_chunks)
        if (self.prefill_partial_bytes if prefill else self.decode_partial_bytes) == 2:
            return torch.bfloat16
        return torch.float32

    # The flag block is padded to a multiple of SLOT_ALIGN (16 B) so every payload slot starts 16 B aligned (formhp-v2-1026): the captured
    # kernels move the slot payload with 16 B loads / stores (uint4 / float4), which fault or are refused on an 8 B aligned base. GPU
    # smoke 26.10.: host_flag_bytes was 24 at buffer_depth 2 -> partial slots at 24 and 327736 (both == 8 mod 16) ->
    # formhp_xchg_launch_put returned cudaErrorInvalidValue. The padding words are never flags; every rank derives the offsets from this
    # one class, so peers and host agree.
    @property
    def host_flag_bytes(self) -> int:
        return _align_slot(4 * self.buffer_depth + 4 * len(self.peers) * self.buffer_depth)

    @property
    def peer_flag_bytes(self) -> int:
        return _align_slot(4 * self.buffer_depth + 4 * self.buffer_depth)

    @property
    def required_host_window_bytes(self) -> int:
        return self.host_flag_bytes + len(self.peers) * self.buffer_depth * self.part_chunk_bytes

    @property
    def required_peer_window_bytes(self) -> int:
        return self.peer_flag_bytes + self.buffer_depth * self.req_chunk_bytes

    # offsets (window-relative, bytes)
    def host_req_consumed_flag(self, slot: int) -> int:
        return 4 * slot

    def host_part_arrive_flag(self, seat: int, slot: int) -> int:
        return 4 * self.buffer_depth + 4 * (seat * self.buffer_depth + slot)

    def host_part_slot(self, seat: int, slot: int) -> int:
        j = seat * self.buffer_depth + slot
        return self.host_flag_bytes + j * self.part_chunk_bytes

    def peer_req_arrive_flag(self, slot: int) -> int:
        return 4 * slot

    def peer_part_consumed_flag(self, slot: int) -> int:
        return 4 * self.buffer_depth + 4 * slot

    def peer_req_slot(self, slot: int) -> int:
        return self.peer_flag_bytes + slot * self.req_chunk_bytes

    # -- formhp-pfbal-1026 (R1): the pull area of a peer window ------------------------------------------------------
    @property
    def pull_base(self) -> int:
        return -(-self.required_peer_window_bytes // PULL_ALIGN) * PULL_ALIGN

    @property
    def pull_slot_bytes(self) -> int:
        """One prefill partial at the wire precision (``prefill_partial_bytes``) behind its header."""
        return _align_slot(HEADER_BYTES + self.stride_rows * self.hidden_size * self.prefill_partial_bytes)

    @property
    def pull_depth(self) -> int:
        """Out-slots per peer: what fits between the request slots and the end of the MoE slots of the window (the control
        tail starts after both sides' MoE slots), at most ``PULL_DEPTH_MAX``. 0 = no pull area (the host-staged inbox)."""
        end = max(self.required_host_window_bytes, self.required_peer_window_bytes)
        n = (end - self.pull_base - PULL_FLAG_BYTES) // self.pull_slot_bytes
        return int(max(0, min(PULL_DEPTH_MAX, n)))

    def peer_out_consumed_flag(self, slot: int) -> int:
        return self.pull_base + 4 * slot

    def peer_out_slot(self, slot: int) -> int:
        return self.pull_base + PULL_FLAG_BYTES + slot * self.pull_slot_bytes

    def pull_use(self, round_no: int, layer: int, chunk_k: int) -> int:
        """Per-out-slot use counter (strictly increasing across windows, like ``slot_use``) of chunk ``chunk_k``."""
        P = max(1, self.pull_depth)
        in_window = chunk_k // P
        if in_window >= self.max_uses_per_window:
            raise FormhpShapeMismatch(
                f"chunk {chunk_k} needs pull use {in_window + 1} of its window but max_uses_per_window is "
                f"{self.max_uses_per_window} (pull depth {P}).")
        window = round_no * self.layers_per_round + layer
        return window * self.max_uses_per_window + in_window + 1

    def host_window_map(self) -> Dict[str, Any]:
        """formhp-v100-1106: the host window as data (what an external partner process must write into): per seat its rank,
        its partial-arrival flag offsets and its partial slot offsets (one per buffer parity), plus the shared request-consumed
        flags. Window-relative bytes; every rank derives them from this one class."""
        D = self.buffer_depth
        return {
            "n_peers": self.n_peers, "buffer_depth": D, "flag_bytes": self.host_flag_bytes,
            "required_bytes": self.required_host_window_bytes, "part_chunk_bytes": self.part_chunk_bytes,
            "req_consumed_flags": [self.host_req_consumed_flag(s) for s in range(D)],
            "seats": [{"seat": seat, "rank": peer,
                       "part_arrive_flags": [self.host_part_arrive_flag(seat, s) for s in range(D)],
                       "part_slots": [self.host_part_slot(seat, s) for s in range(D)]}
                      for seat, peer in enumerate(self.seat_order)],
        }

    def peer_window_map(self) -> Dict[str, Any]:
        """formhp-v100-1106: a peer's own window as data (the same for every seat): request arrival flags, partial-consumed
        flags, request slots ``[header | h | ids | weights]`` and, when the window has room, the pull area."""
        D = self.buffer_depth
        return {
            "buffer_depth": D, "flag_bytes": self.peer_flag_bytes, "required_bytes": self.required_peer_window_bytes,
            "req_chunk_bytes": self.req_chunk_bytes,
            "req_arrive_flags": [self.peer_req_arrive_flag(s) for s in range(D)],
            "part_consumed_flags": [self.peer_part_consumed_flag(s) for s in range(D)],
            "req_slots": [self.peer_req_slot(s) for s in range(D)],
            "pull_depth": self.pull_depth,
            "pull_base": self.pull_base if self.pull_depth else None,
        }

    def layout_violation(self) -> Optional[str]:
        """formhp-collect-1029 FORMHP-XCHG-RING self-test (pure arithmetic, the same on every rank): None when every MoE slot of
        both window sides lies behind its flag block, inside the MoE part of the window, 16 B aligned and disjoint from every
        other slot, and when a full-stride prefill partial (``prefill_partial_bytes``) and a decode window at fp32 both fit a
        partial slot; else the first violation, named with its numbers."""
        hb = self.required_host_window_bytes
        spans = []
        for seat in range(len(self.peers)):
            for slot in range(self.buffer_depth):
                off = self.host_part_slot(seat, slot)
                spans.append(("host", f"partial seat {seat} slot {slot}", off, off + self.part_chunk_bytes))
        for slot in range(self.buffer_depth):
            off = self.peer_req_slot(slot)
            spans.append(("peer", f"request slot {slot}", off, off + self.req_chunk_bytes))
        for side, name, a, b in spans:
            lo, hi = (self.host_flag_bytes, hb) if side == "host" else (self.peer_flag_bytes, self.required_peer_window_bytes)
            if a % SLOT_ALIGN:
                return f"{side} {name} starts at {a}, not {SLOT_ALIGN} B aligned"
            if a < lo or b > hi or b > self.window_bytes:
                return f"{side} {name} [{a}, {b}) leaves its MoE area [{lo}, {min(hi, self.window_bytes)})"
        for side in ("host", "peer"):
            iv = sorted((a, b, n) for sd, n, a, b in spans if sd == side)
            for (a0, b0, n0), (a1, _b1, n1) in zip(iv, iv[1:]):
                if a1 < b0:
                    return f"{side} {n0} [{a0}, {b0}) overlaps {n1} at {a1}"
        need_pf = HEADER_BYTES + self.stride_rows * self.hidden_size * self.prefill_partial_bytes
        need_dec = HEADER_BYTES + self.max_decode_rows * self.hidden_size * WEIGHT_BYTES_PER_WEIGHT
        if max(need_pf, need_dec) > self.part_chunk_bytes:
            return f"a partial needs {max(need_pf, need_dec)} B, the slot holds {self.part_chunk_bytes}"
        return None

    def is_prefill_window(self, rows: int, n_chunks: int) -> bool:
        """THE one rule both sides use (formhp-pfrefuse-1110 S2a): the wire rule first (several chunks, or more rows than a decode
        window), then -- with the boot-agreed decode ladder in ``decode_buckets`` -- exactly the peers' classification
        ``formhp_rows.window_class``, so host and peers call the SAME window the same way and a one-chunk window that sits on no
        decode rung above the prefill floor is a prefill piece on both sides. Without a ladder: the wire rule alone, as before 10.11.
        The rung lookup uses the frozenset :meth:`__post_init__` caches, so a window costs no set build."""
        if int(n_chunks) > 1 or int(rows) > self.max_decode_rows:
            return True
        if self.decode_buckets:
            return window_class(int(rows), int(n_chunks), self.max_decode_rows, self._decode_rungs) == "prefill"
        return False

    def window_refusal(self, rows: int, n_chunks: int, seat_prefill: bool = True) -> Optional[Tuple[str, str]]:
        """formhp-pfrefuse-1110 S4: the geometry's own verdict on ONE window, from the numbers this geometry was booted with
        (``max_decode_rows``, the ladder, ``buffer_depth``, ``max_uses_per_window``) -- the one source :func:`formhp_rows.window_refusal`.
        Without a ladder there is nothing to check beyond the wire rule the class already applies, so: None.
        S4b: ``window_eager`` stays a COUNT, never a refusal -- see the comment at the return."""
        if not self.decode_buckets:
            return None
        bad = _window_refusal(int(rows), int(n_chunks), max_decode_rows=self.max_decode_rows, decode_buckets=self._decode_rungs,
                             buffer_depth=self.buffer_depth, max_uses_per_window=self.max_uses_per_window, seat_prefill=seat_prefill)
        # S4b: an ``eager`` count (rows below the prefill floor on no rung of THIS ladder) only shows up with a hand-pinned, thin ladder
        # (FLLIPER_FORMHP_PEER_GRAPH_ROWS). It ran as a counted peer-eager pass before and still does -- the pin's own warning names it.
        # Refusing it here would fail a healthy user request at the host's send entry, so the send entry stays quiet about it.
        if bad is not None and bad[0] == "window_eager":
            return None
        return bad


# ---------------------------------------------------------------------------
# The exchange
# ---------------------------------------------------------------------------


def _dc_hold(tensors: Sequence[Any], stream: Any, rows: int = 0, on_free: Optional[Callable[[], Any]] = None) -> Optional[Any]:
    """oomfix-1109 F1: the device collect's buffers that ``stream`` reads are kept alive in :mod:`formhp_pendfree` (an event of ``stream`` recorded
    at :func:`formhp_pendfree.release`, polled at every prefill window entry) instead of ``Tensor.record_stream`` -- under the pass pool's route
    torch 2.11 parks every record_stream'd free until the pass ends (230v7x9: 0.94 MiB per row and pass, OOM on the 5090 at 2752 / 2048 rows with a
    short context). None = the old ``record_stream`` ran (switch ``FLLIPER_FORMHP_PENDFREE`` off, a capture, or no stream: the CPU build records
    nothing)."""
    streams = list(stream) if isinstance(stream, (list, tuple)) else [stream]
    tk = _pendfree.hold(tensors, streams, rows=int(rows), on_free=on_free)
    if tk is None:
        for s in streams:
            if s is not None:
                for t in tensors:
                    t.record_stream(s)
    return tk


def _route_stands() -> bool:
    """rsrest-1109 (review H3): a pass pool route stands (``formhp_pfpool._PASS["active"]``) -- the only place where torch 2.11 parks a record_stream'd free. Without one
    (eager decode rounds, the CPU build, a pass the pool does not route) ``record_stream`` is event-ordered by the allocator and costs no ticket / event / poll. Unreadable = True
    (the pendfree path is correct everywhere)."""
    try:
        from flliper.srt import formhp_pfpool as _pp

        return bool(_pp._PASS["active"])
    except Exception:  # noqa: BLE001 -- unknown: the always-correct pendfree path
        return True


def _dc_hold_consumed(tensors: Sequence[Any], stream: Any, tickets: Optional[List[Any]]) -> None:
    """rsrest-1109 (the host-collect landing buffers ``_pull_finish`` / ``_inbox_to_device``): :func:`_dc_hold` for a buffer whose
    consumer (the ``+=`` into the accumulator on ``stream``) runs AFTER the function that made it returns. ``tickets`` (the caller's list) collects the ticket: the caller
    releases it with :func:`_release_all` once its adds are queued (one event per read, recorded where the old code dropped the buffer -- never before the last consumer).
    No route standing (:func:`_route_stands`): the old ``record_stream`` (review H3). No list (a caller that cannot release): the old ``record_stream`` -- a ticket nobody releases would hold the buffer until its finalizer, and the ticket cannot ride on the
    tensor (the held entry references the tensor: a cycle)."""
    tk = _pendfree.hold(tensors, [stream] if (tickets is not None and _route_stands()) else [])
    if tk is None and stream is not None:
        for t in tensors:
            t.record_stream(stream)
    elif tk is not None:
        tickets.append(tk)


def _release_all(tickets: List[Any]) -> None:
    """7xb integration (review rsrest-1109 H1, on top of pfchunk's head poll): every ticket but the last is released with ``poll="none"``, the last one with
    ``poll="head"`` -- one cheap head poll per list instead of one full queue poll per ticket (O(n*Q), pfchunk measured +5.5 ms per pass)."""
    n = len(tickets)
    for i, tk in enumerate(tickets):
        _pendfree.release(tk, poll="head" if i == n - 1 else "none")
    tickets.clear()


class FormhpExchangeV2:
    """Put the MoE input to every peer (formhp-v100-1106: any number), collect the partials back.

    One instance per rank. The host side calls ``send_request`` /
    ``collect_partials``; a peer calls ``await_request`` / ``send_partial``.
    ``clock`` is injectable so the deadline and spin behaviour are testable
    without wall time; the CPU reference spins (this module is the protocol
    model -- the captured-graph kernels are WP15).
    """

    def __init__(
        self,
        transport,
        geometry: FormhpExchangeGeometry,
        rank: int,
        *,
        dtype: torch.dtype = torch.bfloat16,
        counter_start: int = 0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if rank != geometry.host_rank and rank not in geometry.peers:
            raise FormhpShapeMismatch(
                f"rank {rank} is neither the host {geometry.host_rank} nor a "
                f"peer {geometry.peers}."
            )
        if dtype.itemsize != geometry.dtype_bytes:
            raise FormhpShapeMismatch(
                f"dtype {dtype} is {dtype.itemsize} bytes but the geometry "
                f"was sized for {geometry.dtype_bytes}."
            )
        if counter_start < 0 or counter_start >= SEQ_MODULUS:
            raise FormhpShapeMismatch(
                f"counter_start {counter_start} is outside [0, 2**32)."
            )
        self.transport = transport
        self.geometry = geometry
        self.rank = rank
        self.dtype = dtype
        self.clock = clock
        # Test seam: start the per-slot use counters next to the wrap point
        # to exercise serial arithmetic at the modulus boundary.
        self._counter_base = counter_start
        self._mode = self._resolve_mode()
        # WP11b: a transport that OWNS the local landing zone (barlink: the BAR-mapped window the peers put into)
        # hands it out; the CPU reference transports leave this to the exchange.
        local_window = getattr(transport, "local_window", None)
        self.window = (
            local_window(geometry.window_bytes_of(rank)) if callable(local_window)
            else torch.zeros(geometry.window_bytes_of(rank), dtype=torch.uint8)
        )
        if self._mode in ("put", "in_band_flag"):
            self._check_window()
            # Steady-state init: every flag word starts at counter_start, so
            # an unwritten flag reads as "nothing newer than the start has
            # arrived" -- the same relation it had before the last wrap. A
            # zero init against a wrapped (near-modulus) expectation would
            # read as FRESH, which is the one corner serial arithmetic cannot
            # repair by itself.
            n_flag_words = max(geometry.host_flag_bytes, geometry.peer_flag_bytes) // 4
            if counter_start:
                self.window[: n_flag_words * 4].view(torch.uint32).fill_(counter_start)
        self._open_inboxes(n_flag_words if self._mode in ("put", "in_band_flag") else 0, counter_start)
        # formhp-pfbal-1026 (R1): prefill partials are PULLED (the transport's group verdict, the same on every rank, and a
        # geometry with a pull area)
        self._idle_span = self.idle_span_of(geometry)       # q18: where no put of ours into a partner's window may land
        # (a window that ends behind its requests has no place for answers that wait to be read)
        places = set(geometry.peers) - set(geometry.short_windows) if rank == geometry.host_rank else {rank} - set(geometry.short_windows)
        self.pull = bool(getattr(transport, "pull_partials", False)) and geometry.pull_depth >= 1 and self._mode == "put" and bool(places)
        if self.pull and counter_start and not self.is_host:
            b = geometry.pull_base
            self.window[b: b + PULL_FLAG_BYTES].view(torch.uint32).fill_(counter_start)
        self.stats = {"waits": 0, "stale": 0, "aborts": 0, "waited_s": 0.0, "pulls": 0, "pull_bytes": 0, "idle_calls": 0}
        #: formhp-prefill4-1027 HOST-SIDE: (ms waited for the later flag, ms read after it) of the last collected chunk; None =
        #: not measured (a decode window). formhp-pfbalpush-1028: the serial collect (push_bar1_write, host-staged, seat-order
        #: pull) sets it too -- (sum of the per-seat flag spins, sum of the per-seat work after its flag)
        self.last_collect: Optional[Tuple[float, float]] = None
        #: nemochonk-422b-1225 (FORMHP-PFLEVEL): the last prefill chunk's collect in the order the partials came: (perf_counter s at its start, {seat: (ms from there until its flag was
        #: seen, the host was waiting for it: seen at its arrival)}); None = another way of collecting
        self.last_arrivals: Optional[Tuple[float, Dict[int, Tuple[float, bool]]]] = None
        #: formhp-pfbal-1026 (R2/R3): called while a host spin waits (puts that became possible, the cold ring's refill)
        self.idle: Optional[Callable[[], None]] = None
        #: formhp-pfbal-1026: a pulled prefill chunk is served in arrival order, one pull stream per seat
        #: (FLLIPER_FORMHP_COLLECT_ARRIVAL, default on; 0 = seat order on one inbox stream)
        self.arrival_order = _env_on("FLLIPER_FORMHP_COLLECT_ARRIVAL", True)
        #: formhp-pfcollect-1107 FORMHP-PFCOLLECT (FLLIPER_FORMHP_COLLECT_READY, default on): a PUT-mode prefill chunk is collected in READY order
        #: (the seat whose flag is in first is read first, its credit handed back at once) instead of seat order; 0 = the serial seat-order loop
        self.collect_ready = _env_on("FLLIPER_FORMHP_COLLECT_READY", True)
        self.last_wait_blocked = False   # the last _wait_any_flags found no seat ready at its first scan (the host was blocked for it)
        self.pfcollect = None
        try:
            from flliper.srt import formhp_pfcollect as _pcc

            if _pcc.enabled():
                self.pfcollect = _pcc.PfCollectClock()
        except Exception:  # noqa: BLE001 -- an instrument never breaks construction
            self.pfcollect = None
        #: formhp-pfcollect-1027 FORMHP-PULL-AHEAD: reads of arrived chunks queued before their collect, keyed
        #: (seq, chunk, seat) -> (buf, event, stream, payload dtype, host perf_counter at issue). Only the CURRENT window's
        #: chunks live here; the collect pops its entry and finishes it exactly like a read it issued itself.
        self.pull_ahead_on = _env_on("FLLIPER_FORMHP_PULL_AHEAD", True)
        self._ahead: Dict[Tuple[int, int, int], Tuple[Any, ...]] = {}
        #: formhp-pfpipe-1027 XWIN-CREDIT (FLLIPER_FORMHP_PF_XWIN_CREDIT, default on): a peer never overwrites a host partial slot
        #: the host has not consumed yet, also ACROSS a window boundary (chunk < depth of window (r, l) after window (r, l - 1)):
        #: with it the host may put the next window's early chunks once the peer READ the previous occupant of the request
        #: slot (its partial of that chunk arrived), without waiting for its own collect of it. Per slot: (round, layer, use)
        #: of this peer's last partial written there.
        self.xwin_credit = _env_on("FLLIPER_FORMHP_PF_XWIN_CREDIT", True)
        self._last_part: Dict[int, Tuple[int, int, int]] = {}
        # formhp-t (peer detach): ``liveness(counterparty) -> None | reason`` -- asked from inside a spin at most
        # every ``liveness_every_s``; a reason ends the wait with FormhpPeerGone. None = no liveness (the
        # deadline alone, the pre-detach behaviour).
        self.liveness: Optional[Callable[[int], Optional[str]]] = None
        self.liveness_every_s = 0.002
        # formhp-hang1135-1030 FORMHP-DEADLINE-DUMP: ``counterparty_pid(rank) -> pid`` (the detach board), asked right before a
        # FormhpPeerDeadline is raised: the silent rank's GPU-coredump state + all-thread stacks go into the log first.
        self.counterparty_pid: Optional[Callable[[int], int]] = None
        # formhp-pfcpp-1026: FORMHP-PFPY section clock of the running prefill round (formhp_pfpy.PfPyClock, set by the host / peer
        # runtime while a prefill round runs; None = untimed). Its sections: put_* / coll_* (host), await_* / send_* (peer).
        self.pfpy: Optional[Any] = None
        #: ds41-1227 (peer side): the card whose serve loop takes the requests (it says so: FormhpPeerRuntime._serve), and whether the last one's rows came straight onto it
        self.rows_device: Optional[torch.device] = None
        self.rows_direct = False
        # formhp-pfcompact-1106 FORMHP-PFCOMPACT (layers/moe/formhp_prefill_compact.py): {peer rank: its tier code} of the seats whose
        # PREFILL rows go compact (``set_compact_peers``); empty = every seat dense, the exchange exactly as before.
        self._compact: Dict[int, int] = {}
        self._compact_src: Optional[Callable[[], Any]] = None
        #: formhp-einecode LA12f (boot LA12B5d: FormhpHeaderMismatch header rows 0x8080002a on rank 4): PEER side of FORMHP-PFCOMPACT for the rank path -- True on a peer whose
        #: seat the host compacts (set by formhp_construct from the same cards + FLLIPER_FORMHP_PF_COMPACT the host reads); ``await_request`` then decodes a compact
        #: header (n hit rows in the slot) and publishes the chunk's DENSE rows in ``request_dense_rows`` (None = the request was dense). Default False: unchanged.
        self.request_compact: bool = False
        self.request_dense_rows: Optional[int] = None
        #: (seq, chunk, seat) -> (ridx on the window's device, n: int | pinned i32 word) of a compact put, popped by its collect
        self._compact_puts: Dict[Tuple[int, int, int], Tuple[Any, Any]] = {}
        self._compact_win: Dict[int, Optional[torch.Tensor]] = {}
        self.compact_stats: Optional[Any] = None
        #: qwen-uebertrag-1223 (FORMHP-PFSEND-ASIDE): (begin, end) of every answer copied on a stream of its own, while the card's clock runs (formhp_peer_cardclock); None = nobody reads them
        self.aside_spans: Optional[List[Tuple[Any, Any]]] = None
        #: qwen-uebertrag-1223 (FORMHP-SEATPUT): the sub-chunks whose rows :meth:`compact_open` has found and nobody has put yet: the key of ``_compact_puts`` -> where the put reads back to
        self._compact_open: Dict[Tuple[int, int, int], torch.Tensor] = {}
        # nemochonk-1223 FORMHP-COLLECT-WINDOW (formhp_collect_window.py): the answers of a prefill window queued as a whole; made with the first prefill round
        self._cw: Optional[Any] = None
        #: nemochonk-1224 FORMHP-SEND-WINDOW: the counterpart for the requests (:meth:`send_window_begin`)
        self._sw: Optional[Any] = None
        #: FORMHP-FLAG-VIEW: a partner's own window as its processor reads it (:meth:`take_flag_view`), None = its words are copied off the card
        self._flag_view: Optional[torch.Tensor] = None

    # -- capability resolution ----------------------------------------------
    @property
    def is_host(self) -> bool:
        return self.rank == self.geometry.host_rank

    @property
    def exchange_mode(self) -> str:
        """"put" | "in_band_flag" | "collective". The last one is DEGRADED:
        it is the broadcast/all-reduce shape Form B exists to delete, so it
        is named through this property and logged once, never silent."""
        return self._mode

    def _resolve_mode(self) -> str:
        t = self.transport
        if hasattr(t, "put") and hasattr(t, "read_flag"):
            if hasattr(t, "set_flag"):
                return "put"
            if getattr(t, "ordered_puts", False):
                import logging

                logging.getLogger(__name__).warning(
                    "FormHP exchange: transport has no set_flag, falling back "
                    "to the IN-BAND header flag (seq+chunk word leads every "
                    "put). Correct only while the link orders posted writes "
                    "per direction (ordered_puts); barlink's put is ordered "
                    "intra-window but this must be re-verified per transport."
                )
                return "in_band_flag"
            raise FormhpTransportUnusable(
                "the transport can put and read flags but declares "
                "ordered_puts=False and has no set_flag: nothing writes the "
                "arrival flag the reader would spin on."
            )
        if hasattr(t, "broadcast") and (hasattr(t, "reduce") or hasattr(t, "all_reduce")):
            import logging

            logging.getLogger(__name__).warning(
                "FormHP exchange: the transport has no put(+flags), so rows "
                "go back through broadcast and partials through the "
                "collective. That is the shape Form B exists to delete "
                "(0 collectives per round, spec 3.2). Directed seam: "
                "barlink_bar1.py:3564 (put).",
            )
            return "collective"
        raise FormhpTransportUnusable(
            "the transport offers neither put+read_flag nor broadcast+reduce: "
            "the host cannot reach the peers and the peers cannot answer."
        )

    def _check_window(self) -> None:
        g = self.geometry
        need = g.required_host_window_bytes if self.is_host else g.required_peer_window_bytes
        side = "host partial inbox" if self.is_host else "peer request inbox"
        if g.window_bytes_of(self.rank) < need:
            raise FormhpWindowTooSmall(
                f"the {side} needs {need} bytes of BAR1 window on rank "
                f"{self.rank} ({g.host_flag_bytes if self.is_host else g.peer_flag_bytes} "
                f"flags + {g.buffer_depth} buffer depth x "
                f"{g.part_chunk_bytes if self.is_host else g.req_chunk_bytes} "
                f"bytes per slot at {g.stride_rows} stride rows), but the "
                f"window is {g.window_bytes} bytes. Raise "
                f"--barlink-bar1-window-mib to at least "
                f"{-(-need // 2**20)} or lower prefill_sub_chunk_rows / "
                f"buffer_depth. Risk R8: the 3080 window is 256 MiB and has "
                "to hold both directions for every co-located rank."
            )

    # -- low-level window access --------------------------------------------
    # -- qwen-uebertrag-1223 (q16): a host inbox in two places --------------------------------------------------------------------
    #: an address in the region seat ``s`` answers into (this card's memory) is handed around as ``window offset + NEAR_BASE * (s + 1)``: every reader below takes both
    NEAR_BASE = 1 << 44
    #: seat -> the start of the region of THIS card its answers land in (flag block + its slots, at the window's own offsets); a seat that is not here answers into ``window``
    _near: Dict[int, torch.Tensor] = {}

    def _open_inboxes(self, n_flag_words: int, counter_start: int) -> None:
        """The host side: ask the transport, partner by partner, where its answers land (``RoutedExchangeTransport.inbox_window``)."""
        self._near = {}
        f = getattr(self.transport, "inbox_window", None)
        if not self.is_host or f is None or self._mode != "put":
            return
        g = self.geometry
        for seat, peer in enumerate(sorted(g.peers)):
            w = f(int(peer), int(g.host_part_slot(seat + 1, 0)))
            if w is None:
                continue
            if w.dtype != torch.uint8 or int(w.numel()) < int(g.host_part_slot(seat + 1, 0)):
                raise FormhpShapeMismatch(f"seat {seat} (rank {peer}): its region in the host card holds {int(w.numel())} bytes, its slots end at {g.host_part_slot(seat + 1, 0)}")
            if counter_start and n_flag_words:
                w[: n_flag_words * 4].view(torch.uint32).fill_(counter_start)
            self._near[seat] = w
        self.fenced_seats = frozenset(g.seat_of(int(r)) for r in getattr(self.transport, "fenced", ()))

    @property
    def near_seats(self) -> Tuple[int, ...]:
        """The seats that write their answers straight into the host card although the inbox (``window``) is a staged one; () = one inbox, as ever."""
        return tuple(sorted(self._near))

    def _home(self, seat: int) -> int:
        """What an address of seat ``seat`` in the host's inbox is moved by (0 = it lies in ``window``)."""
        return (int(seat) + 1) * self.NEAR_BASE if int(seat) in self._near else 0

    def _at(self, offset: int) -> Tuple[torch.Tensor, int]:
        """``(tensor, offset inside it)`` of an address of this rank's window."""
        if offset < self.NEAR_BASE:
            return self.window, offset
        return self._near[int(offset) // self.NEAR_BASE - 1], int(offset) % self.NEAR_BASE

    def _slot_bytes(self, base: int, nbytes: int) -> torch.Tensor:
        """``nbytes`` behind the header of the slot at ``base`` (an address of either kind)."""
        win, b = self._at(base)
        return win[b + HEADER_BYTES: b + HEADER_BYTES + int(nbytes)]

    def inbox_ptr(self, seat: int) -> int:
        """The device-visible address the window offsets of seat ``seat`` count from (the captured kernels add ``host_part_*`` to it)."""
        w = self._near.get(int(seat))
        return int((self.window if w is None else w).data_ptr())

    def _use(self, round_no: int, layer: int, chunk_k: int) -> int:
        """The flag value chunk ``chunk_k`` of window (round, layer) carries."""
        return (
            self._counter_base + self.geometry.slot_use(round_no, layer, chunk_k)
        ) % SEQ_MODULUS

    # -- FORMHP-FLAG-VIEW ------------------------------------------------------------------------------------------------------------------------------------
    def take_flag_view(self, rounds: int = 16, force: bool = False) -> str:
        """A partner card reads the words of its own window with its PROCESSOR, through the card's BAR1 -> one line for the boot ("" = nothing to do on this rank).

        WHY (24 passes of 16 384 rows written down mark by mark). A 3080's thread asks for the next request with a 4-byte copy off the card. Its own answer, 10 MB, leaves through the same copy
        engine, and it stands there already, waiting for the sub-chunk that is still computed: the 4 bytes line up behind it. So the thread never ran ahead of its card. In 270 to 280 of a pass's 380
        sub-chunks the request had long arrived, and the card stood 0.42 to 0.83 ms before it went on, exactly until its answer was out: 153 and 161 ms a pass. (The V100's process has read its window
        this way since S5a: formhp_v100_peer.OwnWindow.)

        WHAT CHANGES. Where the word is read, nothing else: same window, same words, the header still out of the slot itself. The thread now queues up to ``buffer_depth`` sub-chunks ahead (the credit of
        an answer's slot holds it there); a request is copied out of its slot on the card's own stream before anything reads it, and the card's receipt, behind which the host may write the slot again, stands on
        that stream behind the copy: the thread's being ahead changes neither.

        ADMITTED by a proof on this card: patterns the card writes at the head and the end of every request slot (nobody writes there before the first round) come out of the view as they went in, and
        the flag words read the same both ways. Else the copies stay, by name. ``FLLIPER_FORMHP_FLAG_VIEW=0`` (also in the runtime switch file) = the copies."""
        if self.is_host or self._mode != "put" or not (self.window.is_cuda or force):
            return ""
        from flliper.srt.layers.moe import formhp_pfcpp

        g = self.geometry
        view, why = None, ""
        try:
            f = getattr(self.transport, "host_view", None)
            view = f(g.window_bytes_of(self.rank)) if callable(f) else None
            if view is None:
                why = "nobody said where this window lies in the card's BAR1"
        except Exception as exc:  # noqa: BLE001 -- no mapping: the copies, as before
            why = f"{type(exc).__name__}: {exc}"
        looks = "?"
        if view is not None:
            spots = [g.peer_req_slot(i) + at for i in range(g.buffer_depth) for at in (0, (g.req_chunk_bytes - 16) // 16 * 16)]

            def settle() -> None:
                if self.window.is_cuda:
                    torch.cuda.current_stream(self.window.device).synchronize()

            try:
                gen, wrong = torch.Generator().manual_seed(1224), 0
                for _ in range(max(1, int(rounds))):
                    want = torch.randint(1, 2 ** 31 - 1, (len(spots), 4), dtype=torch.int32, generator=gen)
                    for at, w in zip(spots, want):
                        self.window[at: at + 16].view(torch.int32).copy_(w)
                    settle()
                    wrong += sum(not torch.equal(view[at: at + 16].clone().view(torch.int32), w) for at, w in zip(spots, want))
                for at in spots:
                    self.window[at: at + 16].zero_()
                settle()
                if wrong:
                    why = f"{wrong} of {len(spots) * max(1, int(rounds))} patterns read wrong"
                elif not torch.equal(self.window[: g.peer_flag_bytes].cpu(), view[: g.peer_flag_bytes].clone()):
                    why = "the flag words read differently"
                else:
                    now = formhp_pfcpp.read_words(view, 0, 1)
                    if now is None:
                        # the first start with other C++ sources builds the library beside it, for half a minute, while the main card is still being filled: a proof that did not wait for it
                        # kept the copies until the next start
                        formhp_pfcpp.prepare(("cpu",), wait=True)
                        now = formhp_pfcpp.read_words(view, 0, 1)
                    got = None if now is None else formhp_pfcpp.wait_u32(view, 0, (now[0] + 1000) % SEQ_MODULUS, 0.0005)
                    if got is None:
                        why = "no C++ wait for the processor's memory in this process"
                    else:
                        looks = f"{500.0 / max(1, got[2]):.2f}"
            except Exception as exc:  # noqa: BLE001 -- an unproven view is no view
                why = f"the proof failed: {type(exc).__name__}: {exc}"
        if why:
            self._flag_view = None
            return f"FORMHP-FLAG-VIEW OFF rank={self.rank}: {why} -- this card's words are copied off it, behind its own answers"
        self._flag_view = view
        return (f"FORMHP-FLAG-VIEW ON rank={self.rank}: this card's window ({g.window_bytes_of(self.rank) / (1 << 20):.0f} MiB) is read by the processor, {len(spots) * int(rounds)} patterns right, {looks} us a look; the "
                "next request is seen while the last answer still leaves (FLLIPER_FORMHP_FLAG_VIEW=0, also in the switch file: a copy off the card, as before)")

    def _view_of(self, win: torch.Tensor) -> Optional[torch.Tensor]:
        """The processor's view of ``win`` where there is one and it is switched on."""
        v = self._flag_view
        if v is None or win is not self.window or os.environ.get("FLLIPER_FORMHP_FLAG_VIEW", "1").strip().lower() in ("0", "off", "false", "no"):
            return None
        return v

    def _read_u32(self, offset: int) -> int:
        win, offset = (self.window, offset) if offset < self.NEAR_BASE else self._at(offset)
        view = self._view_of(win)
        if view is not None:
            from flliper.srt.layers.moe import formhp_pfcpp

            got = formhp_pfcpp.read_words(view, offset, 1)
            if got is not None:
                return got[0]
        if win.is_cuda and self._pf_on():
            from flliper.srt.layers.moe import formhp_pfcpp  # formhp-pfcpp-1026: off the compute stream

            got = formhp_pfcpp.read_words(win, offset, 1)
            if got is not None:
                return got[0]
        word = win[offset : offset + 4].view(torch.uint32)
        return int(word.item())

    def _try_read_u32(self, offset: int, budget_s: float) -> Optional[int]:
        """formhp-pdconcfix-1030: ``_read_u32`` that never blocks longer than ``budget_s`` -- None when the word could not be read in
        time (a device copy that did not land, or no non-blocking read for a device window: the Python ``.item()`` would wait for
        the whole compute stream). A host window is a plain load. For lane D's ack-release poll inside the armed round
        (formhp_control.PeerControl.ack_due_nowait): that thread must keep its own release duties, so it may not stall in a read."""
        win, off = self._at(offset)
        if not win.is_cuda:
            return self._read_u32(offset)
        if not self._pf_on():
            return None
        from flliper.srt.layers.moe import formhp_pfcpp

        got = formhp_pfcpp.read_words_try(win, off, 1, budget_s)
        if got is None or got is formhp_pfcpp.BUSY:
            return None
        return got[0]

    def _put_payload(self, dst: int, payload: torch.Tensor, offset: int) -> None:
        if self.is_host and int(dst) in self.geometry.short_windows:
            end = self.geometry.window_bytes_of(dst)
            if int(offset) < 0 or int(offset) + int(payload.numel()) > end:
                raise FormhpShapeMismatch(f"a put of {int(payload.numel())} B at {int(offset)} would write behind the end {end} of rank {dst}'s window")
        elif self.is_host:
            a, b = self._idle_span
            if int(offset) < b and int(offset) + int(payload.numel()) > a:
                raise FormhpShapeMismatch(f"a put of {int(payload.numel())} B at {int(offset)} would write into [{a}, {b}) of rank {dst}'s window: no request, flag or control record lies there, "
                                          "the partner keeps relieved experts in it (formhp_pf_relief)")
        if hasattr(self.transport, "stage"):
            self.transport.stage(payload)
        self.transport.put(dst, payload.data_ptr(), payload.numel(), offset)

    def _write_flag(self, dst: int, offset: int, value: int) -> None:
        if hasattr(self.transport, "set_flag"):
            if self.pfpy is not None:  # formhp-pfcpp-1026: name a flag the C++ path wrote (stream flag / BAR1 flag put)
                from flliper.srt.layers.moe import formhp_pfcpp as _pc

                said = lambda: _pc.stats["stream_flags"] + _pc.stats["flags"] + _pc.stats.get("stream_writes", 0)  # noqa: E731
                n0 = said()
                self.transport.set_flag(dst, offset, value)
                if said() != n0:
                    self.pfpy.note_cpp("flag")
                return
            self.transport.set_flag(dst, offset, value)
            return
        word = torch.frombuffer(
            bytearray(struct.pack("<I", value)), dtype=torch.uint8
        ).clone()
        self._put_payload(dst, word, offset)

    def _gone_in_window(self, live: Callable[[int], Optional[str]], counterparty: int) -> Optional[Tuple[int, str]]:
        """formhp-xwincredit-1109 F-B: ``(rank, reason)`` of a DEAD seat of this wait's window, or None. Asked from the spins' liveness slices.

        Before: only the counterparty of the wait was asked. 230v7x9 (09.11.): V100 rank 4 died, the host (rank 0) spun on a credit of
        rank 1 -- alive -- for 10 s and then raised a deadline NAMING RANK 1 while the card sat wedged behind device waits for the dead seat's
        partials. The host asks the detach board for EVERY seat of its prefill window (the seats that answer
        its windows: a window cannot complete with one of them gone) and names the dead one at once; a peer asks only its host.
        The counterparty is asked first, so an unchanged case raises exactly what it raised."""
        gone = live(counterparty)
        if gone is not None:
            return counterparty, gone
        if self.is_host:
            for p in self.prefill_peers:
                if p != counterparty:
                    g = live(p)
                    if g is not None:
                        return p, g
        return None

    def _spin(self, ready: Callable[[], bool], *, counterparty: int, kind: str,
              expectation: str, deadline_s: float, is_stale: Optional[Callable[[], bool]] = None) -> None:
        deadline_s = _boot_floor_s(deadline_s)   # b16: the host's boot window floor (0 on a peer)
        t0 = self.clock()
        live = self.liveness
        next_live = t0 + self.liveness_every_s
        idle = self.idle
        next_idle = t0
        while True:
            if ready():
                self.stats["waits"] += 1
                self.stats["waited_s"] += self.clock() - t0
                return
            now = self.clock()
            if idle is not None and now >= next_idle:
                next_idle = now + IDLE_EVERY_S
                self._call_idle(idle)
            if live is not None and now >= next_live:
                next_live = now + self.liveness_every_s
                gone = self._gone_in_window(live, counterparty)
                if gone is not None and not ready():
                    self.stats["aborts"] += 1
                    self._dc_release_seat(gone[0])
                    raise (FormhpPassEnded if isinstance(gone[1], PassEndedReason) else FormhpPeerGone)(gone[0], kind, gone[1], now - t0)
            if now - t0 >= deadline_s:
                self.stats["aborts"] += 1
                self._deadline_dump(counterparty, kind, expectation, now - t0)
                self._dc_release_all(f"deadline on rank {counterparty} ({kind})")
                raise FormhpPeerDeadline(counterparty, kind, expectation, now - t0)
            if is_stale is not None and is_stale():
                self.stats["stale"] += 1

    def _spin_flag(self, offset: int, want: int, *, counterparty: int, kind: str, expectation: str,
                   deadline_s: float, hdr_base: Optional[int] = None) -> Optional[Tuple[int, int, int, int]]:
        """``_spin`` on ``seq_not_older(window[offset], want)`` (stale: ``seq_is_stale``) -- formhp-pfcpp-1026: the polls run in C++
        (``formhp_pfcpp.wait_u32``, one call per slice of ``liveness_every_s``, GIL released; a device window is read off the
        compute stream), deadline + liveness stay here with ``_spin``'s semantics. The Python spin runs when the C++ path is off /
        unavailable or the clock is injected (tests that drive time). formhp-pfglue-1028: ``hdr_base`` = also read the slot
        header there once the flag is in, in the same C++ call; returns those 4 words, None = the caller reads the header."""
        deadline_s = _boot_floor_s(deadline_s)   # b16: the host's boot window floor (0 on a peer)
        if self.clock is time.monotonic and self.window is not None and self._pf_on():
            from flliper.srt.layers.moe import formhp_pfcpp

            t0 = self.clock()
            live = self.liveness
            next_live = t0 + self.liveness_every_s
            idle = self.idle
            slice_s = min(self.liveness_every_s, IDLE_EVERY_S) if idle is not None else self.liveness_every_s
            win, w_off = self._at(offset)                                    # q16: the flag and its slot's header lie in the same window
            w_hdr = None if hdr_base is None else self._at(hdr_base)[1]
            view = self._view_of(win)                                        # a partner's own window, read by its processor
            while True:
                now = self.clock()
                budget = max(0.0, min(slice_s, deadline_s - (now - t0)))
                got = None if view is None else formhp_pfcpp.wait_u32(view, w_off, want, budget)
                if got is not None:
                    # two calls: the card's memory is write-combining for the processor, two loads in a row may come out of order; what lies between two calls holds them apart
                    hdr = formhp_pfcpp.read_words(view, w_hdr, HEADER_WORDS) if (got[0] and w_hdr is not None) else None
                    if got[0]:
                        self.stats["flag_views"] = self.stats.get("flag_views", 0) + 1
                elif hdr_base is not None:
                    got = formhp_pfcpp.wait_u32_hdr(win, w_off, want, budget, w_hdr)
                    hdr = got[4] if got is not None else None
                else:
                    got = formhp_pfcpp.wait_u32(win, w_off, want, budget)
                    hdr = None
                if got is None:
                    break  # named by formhp_pfcpp; the Python spin below takes over (its own deadline from now)
                ready, _v, _polls, stale = got[:4]
                if stale:
                    self.stats["stale"] += stale
                if ready:
                    self.stats["waits"] += 1
                    self.stats["waited_s"] += self.clock() - t0
                    self.stats["pf_cpp_waits"] = self.stats.get("pf_cpp_waits", 0) + 1
                    if self.pfpy is not None:
                        self.pfpy.note_cpp("spin")
                        if hdr is not None:
                            self.pfpy.note_cpp("spinhdr")
                    return hdr
                if idle is not None:
                    self._call_idle(idle)
                now = self.clock()
                if live is not None and now >= next_live:
                    next_live = now + self.liveness_every_s
                    gone = self._gone_in_window(live, counterparty)
                    if gone is not None and not seq_not_older(self._read_u32(offset), want):
                        self.stats["aborts"] += 1
                        self._dc_release_seat(gone[0])
                        raise (FormhpPassEnded if isinstance(gone[1], PassEndedReason) else FormhpPeerGone)(gone[0], kind, gone[1], now - t0)
                if now - t0 >= deadline_s:
                    self.stats["aborts"] += 1
                    self._deadline_dump(counterparty, kind, expectation, now - t0)
                    self._dc_release_all(f"deadline on rank {counterparty} ({kind})")
                    raise FormhpPeerDeadline(counterparty, kind, expectation, now - t0)
            deadline_s = max(0.0, deadline_s - (self.clock() - t0))
        self._spin(
            lambda: seq_not_older(self._read_u32(offset), want),
            counterparty=counterparty, kind=kind, expectation=expectation, deadline_s=deadline_s,
            is_stale=lambda: seq_is_stale(self._read_u32(offset), want),
        )
        return None

    def _deadline_dump(self, counterparty: int, kind: str, expectation: str, waited_s: float) -> None:
        """formhp-hang1135-1030: FORMHP-DEADLINE-DUMP of the silent counterpart before the deadline is raised (never raises)."""
        try:
            from flliper.srt.layers.moe import formhp_deadline_dump as _dd

            _dd.dump_counterparty(counterparty, kind, expectation, waited_s, pid_of=self.counterparty_pid,
                                  me=getattr(self, "rank", None))
        except Exception:  # noqa: BLE001 -- the deadline itself is what the caller raises next
            import logging

            logging.getLogger(__name__).exception("FORMHP-DEADLINE-DUMP hook raised")

    def _call_idle(self, idle: Callable[[], None]) -> None:
        """formhp-pfbal-1026: the caller's work while this spin waits (never re-entered, never fatal to the wait)."""
        if getattr(self, "_in_idle", False):
            return
        self._in_idle = True
        try:
            self.stats["idle_calls"] += 1
            idle()
        finally:
            self._in_idle = False

    # -- formhp-pfbal-1026 (R2): per-peer put credit from the peer's own progress -----------------------------------------
    def put_ready(self, peer: int, round_no: int, layer: int, chunk_k: int) -> bool:
        """Can request chunk ``chunk_k`` go to ``peer`` WITHOUT waiting? Its slot held chunk ``chunk_k - depth``; that peer's
        partial of that chunk has arrived (its arrival flag, per peer, in this window) -- so it read that request long ago. The
        request-consumed word is shared by all peers and cannot say which one consumed; the partial's flag can. Never
        blocks (one read of a host-memory word)."""
        g = self.geometry
        if chunk_k < g.buffer_depth:
            return True
        prev = chunk_k - g.buffer_depth
        seat = g.seat_of(peer)
        flag = self._read_u32(g.host_part_arrive_flag(seat, prev % g.buffer_depth) + self._home(seat))
        return seq_not_older(flag, self._use(round_no, layer, prev))

    def partial_arrived(self, peer: int, round_no: int, layer: int, chunk_k: int) -> bool:
        """formhp-pfpipe-1027: has ``peer``'s partial of chunk ``chunk_k`` of window (round, layer) arrived (its arrival flag on
        the chunk's slot is at least that chunk's use)? Then the peer READ that request long ago: its request slot may be
        refilled. Never blocks (one read of a host-window word)."""
        g = self.geometry
        seat = g.seat_of(peer)
        flag = self._read_u32(g.host_part_arrive_flag(seat, int(chunk_k) % g.buffer_depth) + self._home(seat))
        return seq_not_older(flag, self._use(round_no, layer, chunk_k))

    def _order_flag_after_current(self, dst: int) -> None:
        """The next flag to ``dst`` waits for everything queued on the current stream (R1: the out-slot copy)."""
        f = getattr(self.transport, "order_after_current", None)
        if f is not None:
            try:
                f(dst)
            except TypeError:
                f()

    def _consumed_inbox_on(self) -> bool:
        v = getattr(self, "_pf1_consumed_on", None)
        if v is None:
            try:
                from flliper.srt.environ import envs

                v = bool(envs.FLLIPER_FORMHP_PF1_CONSUMED_INBOX.get())
            except Exception:  # noqa: BLE001 -- a stub env (tests): on
                v = True
            self._pf1_consumed_on = v
        return v

    @staticmethod
    def _on_stream(st: Any) -> Any:
        return torch.cuda.stream(st)  # (a test replaces it: no CUDA on the CPU box)

    def _write_consumed(self, peer: int, offset: int, value: int, inbox_n0: int) -> None:
        """formhp-pf1-1107 (PF1 part 3): the host's "request slot consumed" flag to ``peer``. When this seat's partial was copied out of
        the host-staged inbox on the INBOX stream (``_inbox_to_device`` ran since ``inbox_n0``; the host waited for that copy's event, i.e.
        the slot is read) and the flag to ``peer`` never blocks the host (a V100 route on the put ring), the flag is issued with the INBOX
        stream as the current stream: the route stream then waits (``wait_stream``) for the inbox stream -- whose copy is retired -- and
        no longer for the COMPUTE stream's backlog. The flag has no data dependency on the compute stream: the accumulate reads the
        device copy, not the slot, and the host already waited for the copy out of the slot.
        What it does NOT remove: the route stream is IN ORDER. This flag queues behind every earlier request put of the route, and each of
        those waited for the compute stream of its time (``_strm``), so the flag still takes its turn after them. That remainder is
        measured (``formhp_v100_host.CONSUMED_PROBE`` -> FEATURE-EFFECT pf1-v100-flag consumed_wait_ms), not assumed away.
        Every other case -- a 3080 / host-staged route, a partner that never took the inbox copy -- writes it exactly as before."""
        if (inbox_n0 >= 0 and self.stats.get("inbox_async", 0) != inbox_n0 and self._consumed_inbox_on()):
            st = getattr(self, "_inbox_stream", None)
            nb = getattr(self.transport, "flag_nonblocking", None)
            if st is not None and nb is not None and nb(peer):
                from flliper.srt.layers.moe import formhp_v100_host as _vh

                ev0 = _vh.CONSUMED_PROBE.begin(st)  # every 16th flag: a timing event before ...
                with self._on_stream(st):
                    self._write_flag(peer, offset, value)
                if ev0 is not None:  # ... and one on the route stream behind the flag: the flag's wait on the in-order route stream
                    fs = getattr(self.transport, "flag_stream", None)
                    _vh.CONSUMED_PROBE.end(ev0, fs(peer) if fs is not None else None)
                _vh.PF1_STATS["consumed_inbox"] += 1
                return
        self._write_flag(peer, offset, value)

    def _pull_use(self, round_no: int, layer: int, chunk_k: int) -> int:
        return (self._counter_base + self.geometry.pull_use(round_no, layer, chunk_k)) % SEQ_MODULUS

    def _seat_stream(self, seat: int, device: torch.device) -> Any:
        """formhp-pfbal-1026: one pull stream per seat (the 3080s' reads and consumed flags run concurrently, neither behind
        the other's); seat -1 = the single inbox stream of the serial path."""
        if seat < 0:
            st = getattr(self, "_inbox_stream", None)
            if st is None:
                st = self._inbox_stream = torch.cuda.Stream(device=device)
            return st
        ss = getattr(self, "_seat_streams", None)
        if ss is None:
            ss = self._seat_streams = {}
        st = ss.get(seat)
        if st is None:
            st = ss[seat] = torch.cuda.Stream(device=device)
        return st

    def _pull_issue(self, peer: int, base: int, count: int, pdt: torch.dtype, device: torch.device,
                    seat: int = -1) -> Tuple[torch.Tensor, Any, Any, torch.dtype]:
        """Queue the READ of [header | partial] out of ``peer``'s out-slot at ``base`` (``seat``'s stream); never waits.
        ``(buf, event, stream, payload dtype in buf)``; event / stream None off a card (the copy has happened).
        formhp-prefill2-1027 FORMHP-PFPULL: on a seat whose measured mode is ``sm`` the payload is read by a bf16 -> fp32
        conversion kernel straight from the 3080's window (many reads in flight) instead of one copy-engine memcpy."""
        g = self.geometry
        nbytes = HEADER_BYTES + count * g.hidden_size * pdt.itemsize
        if device.type == "cuda" and torch.cuda.is_available():
            st = self._seat_stream(seat, device)
            if self._pull_mode(seat, peer, base, count, pdt, device, st) == "sm":
                from flliper.srt.layers.moe import formhp_pfpull

                try:
                    with torch.cuda.stream(st):
                        ptr = self.transport.get_ptr(peer, base + HEADER_BYTES, count * g.hidden_size * pdt.itemsize)
                        buf = torch.empty(HEADER_BYTES + count * g.hidden_size * 4, dtype=torch.uint8, device=device)
                        self.transport.get(peer, base, buf[:HEADER_BYTES], st.cuda_stream)
                        out = buf[HEADER_BYTES:].view(torch.float32).view(count, g.hidden_size)
                        formhp_pfpull.sm_read(out, formhp_pfpull.peer_view(ptr, count, g.hidden_size, pdt, device))
                        ev = torch.cuda.Event()
                        ev.record(st)
                    self.stats["pulls_sm"] = self.stats.get("pulls_sm", 0) + 1
                    return buf, ev, st, torch.float32
                except Exception as exc:  # noqa: BLE001 -- named: the copy engine from here on
                    self._pull_chooser_obj().fall_back(seat, exc)
            with torch.cuda.stream(st):
                buf = torch.empty(nbytes, dtype=torch.uint8, device=device)
                self.transport.get(peer, base, buf, st.cuda_stream)
                ev = torch.cuda.Event()
                ev.record(st)
            return buf, ev, st, pdt
        buf = torch.empty(nbytes, dtype=torch.uint8)
        self.transport.get(peer, base, buf, None)
        return buf, None, None, pdt

    def _pull_chooser_obj(self) -> Any:
        ch = getattr(self, "_pull_chooser", None)
        if ch is None:
            from flliper.srt.layers.moe import formhp_pfpull

            ch = self._pull_chooser = formhp_pfpull.PullChooser()
        return ch

    def _pull_mode(self, seat: int, peer: int, base: int, count: int, pdt: torch.dtype, device: torch.device,
                   st: Any) -> str:
        """formhp-prefill2-1027 FORMHP-PFPULL: ``ce`` or ``sm`` for this seat -- decided ONCE, on its first pulled chunk, by
        reading that chunk's out-slot both ways (timed, compared; :func:`formhp_pfpull.selftest`)."""
        ch = self._pull_chooser_obj()
        got = ch.decided(seat)
        if got is not None:
            return got
        from flliper.srt.layers.moe import formhp_pfpull

        H = self.geometry.hidden_size
        nb = count * H * pdt.itemsize
        if ch.want == "ce" or pdt != torch.bfloat16 or not callable(getattr(self.transport, "get_ptr", None)):
            why = "env=0" if ch.want == "ce" else ("fp32 partials" if pdt != torch.bfloat16 else "no device pointer")
            return ch.decide(seat, peer, nb, 0.0, None, None, why)

        def read_ce():
            b = torch.empty(nb, dtype=torch.uint8, device=device)
            self.transport.get(peer, base + HEADER_BYTES, b, st.cuda_stream)
            return b.view(pdt).view(count, H)

        def read_sm():
            ptr = self.transport.get_ptr(peer, base + HEADER_BYTES, nb)
            o = torch.empty((count, H), dtype=torch.float32, device=device)
            formhp_pfpull.sm_read(o, formhp_pfpull.peer_view(ptr, count, H, pdt, device))
            return o

        try:
            ce_ms, sm_ms, equal, err = formhp_pfpull.selftest(read_ce, read_sm, st)
        except Exception as exc:  # noqa: BLE001 -- the copy engine, named
            return ch.decide(seat, peer, nb, 0.0, None, None, f"{type(exc).__name__}: {str(exc)[:160]}")
        return ch.decide(seat, peer, nb, ce_ms, sm_ms, equal, err)

    def _pull_finish(self, peer: int, buf: torch.Tensor, ev: Any, st: Any, count: int, pdt: torch.dtype,
                     device: torch.device, seq: int, chunk_k: int, rdt: Optional[torch.dtype] = None,
                     tickets: Optional[List[Any]] = None) -> torch.Tensor:
        """The read retired (``ev`` done or None): check the header, return the partial on ``device`` ordered for the current
        stream (``rdt``: the payload dtype the issue left in ``buf``; fp32 after an sm read, else ``pdt``).

        rsrest-1109: ``buf`` is held in :mod:`formhp_pendfree` (``tickets``: the caller releases them after its adds), NOT ``record_stream``'d -- under the pass pool's
        route torch 2.11 parks a record_stream'd free until the pass ends."""
        g = self.geometry
        if ev is not None:
            ev.synchronize()  # a no-op when the caller saw it retire
            words = None
            if self._pf_on():
                from flliper.srt.layers.moe import formhp_pfcpp

                words = formhp_pfcpp.read_words(buf, 0, HEADER_WORDS)
            if words is None:
                with torch.cuda.stream(st):
                    words = tuple(int(x) for x in buf[:HEADER_BYTES].view(torch.int32).cpu().tolist())
            cur = torch.cuda.current_stream(device)
            cur.wait_event(ev)
            hold_cur = cur
        else:
            hold_cur = None
            words = tuple(int(x) for x in buf[:HEADER_BYTES].view(torch.int32).tolist())
            if device.type != "cpu":
                buf = buf.to(device)
        h_seq, h_chunk, _h_n, h_rows = (int(w) % SEQ_MODULUS for w in words)
        if h_seq != seq % SEQ_MODULUS or h_chunk != chunk_k or h_rows != count:
            raise FormhpHeaderMismatch(
                f"pull from peer {peer}: header (seq {h_seq}, chunk {h_chunk}, rows {h_rows}), expected (seq {seq}, chunk "
                f"{chunk_k}, rows {count}) -- the arrival flag said delivered, the out-slot did not (rank {self.rank}).")
        self.stats["pulls"] += 1
        self.stats["pull_bytes"] += int(buf.numel())
        out = buf[HEADER_BYTES:].view(rdt if rdt is not None else pdt).view(count, g.hidden_size)
        if hold_cur is not None:
            _dc_hold_consumed([buf], hold_cur, tickets)
        return out

    def _pull_partial(self, peer: int, base: int, count: int, pdt: torch.dtype, device: torch.device,
                      seq: int, chunk_k: int, tickets: Optional[List[Any]] = None) -> torch.Tensor:
        """formhp-pfbal-1026 (R1): READ [header | partial] of one chunk out of ``peer``'s out-slot at ``base`` into this card
        (over BAR1 on a rank: the 5090's copy engine pulls across the switch), check the header, return the partial on
        ``device`` ordered for the current stream. The host waits only for THIS copy (the slot is handed back right after)."""
        buf, ev, st, rdt = self._pull_issue(peer, base, count, pdt, device)
        return self._pull_finish(peer, buf, ev, st, count, pdt, device, seq, chunk_k, rdt, tickets)

    def _ahead_applies(self, plan: FormhpChunkPlan) -> bool:
        """FORMHP-PULL-AHEAD covers exactly the chunks the arrival-order pulled collect serves."""
        return bool(self.pull_ahead_on and self.pull and self._mode == "put" and self.arrival_order and self.is_host
                    and plan.n_chunks > 0)

    def pull_ahead(self, round_no: int, layer: int, plan: FormhpChunkPlan, k_from: int = 0, k_to: Optional[int] = None,
                   device: Optional[torch.device] = None) -> int:
        """formhp-pfcollect-1027 FORMHP-PULL-AHEAD: queue the BAR1 read of every chunk in ``[k_from, k_to)`` of window
        (round, layer) whose arrival flag is in, per seat, on that seat's pull stream; never waits, returns how many reads it
        queued. The read is the one the collect would issue (``_pull_issue``, same out-slot, same dtype); the collect pops it
        and does everything after the issue itself -- the read's retire, the header check, the consumed flag (only after the
        read retired: the out-slot protocol is unchanged) and the adds in seat order (bit-identical sums).

        Cause (formb94 boot_..._5e3fb5873b_1027_092407.D.log, round 3005, 9408 rows, wall 1792 ms): FORMHP-PFPY host
        seat0=spin:12.9,pull:423.7 seat1=spin:83.3,pull:474.4 -- the 3080s' partials were in when the host came to collect,
        and the host thread then read them (5 GB a round over its one ingress) serially inside the collect while the card
        waited (PFBAL late_ms 467.8). Queued at the window start, before range A's hand-off and while the host spins on an
        earlier chunk, the read runs under the host's own MoE / range A's dense instead."""
        if not self._ahead_applies(plan):
            return 0
        g = self.geometry
        seq = seq_of(round_no, layer, g.layers_per_round)
        stale = [key for key in self._ahead if key[0] != seq]
        for key in stale:  # a window that never collected them (an aborted epoch): the reads are dropped, never consumed
            self._ahead.pop(key, None)
            self.stats["pull_ahead_stale"] = self.stats.get("pull_ahead_stale", 0) + 1
        n = plan.n_chunks
        hi = n if k_to is None else min(n, int(k_to))
        dev = device if device is not None else self.window.device
        pairs = [(s, p) for s, p in self._seat_pairs(True) if self._pulled(s)]  # formhp-v100-1106: prefill windows, pulled seats
        issued = 0
        for k in range(max(0, int(k_from)), hi):
            _start, count = self._slice_of(plan, k)
            if not g.is_prefill_window(count, n):
                continue
            slot = k % g.buffer_depth
            use = self._use(round_no, layer, k)
            ps = k % g.pull_depth
            pdt = g.partial_dtype(count, n)
            for seat, peer in pairs:
                key = (seq, k, seat)
                if key in self._ahead:
                    continue
                if not seq_not_older(self._read_u32(g.host_part_arrive_flag(seat, slot) + self._home(seat)), use):
                    continue
                t = time.perf_counter()
                buf, ev, st, rdt = self._pull_issue(peer, g.peer_out_slot(ps), count, pdt, dev, seat)
                self._ahead[key] = (buf, ev, st, rdt, t)
                issued += 1
        if issued:
            self.stats["pull_ahead"] = self.stats.get("pull_ahead", 0) + issued
        return issued

    def _collect_chunk_arrival(self, round_no: int, layer: int, chunk_k: int, plan: FormhpChunkPlan, total: torch.Tensor,
                               *, deadline_s: float) -> torch.Tensor:
        """formhp-pfbal-1026: a PULLED prefill chunk served in ARRIVAL order. Both 3080s' arrival flags are polled; whichever is
        in first is read at once on its own seat stream, and its out-slot goes back (consumed flag on that stream) as soon as
        ITS read retired -- one 3080 never waits for the other's pull. The adds into ``total`` stay in seat order on the
        compute stream (each behind its seat's read): the same operations in the same order as the serial path, bit for bit.
        Per seat the host-thread ms until its flag (spin) and its read (pull) go to FORMHP-PFPY with the reads' overlap."""
        g = self.geometry
        seq = seq_of(round_no, layer, g.layers_per_round)
        start, count = self._slice_of(plan, chunk_k)
        slot = chunk_k % g.buffer_depth
        use = self._use(round_no, layer, chunk_k)
        pdt = g.partial_dtype(count, plan.n_chunks)
        ps = chunk_k % g.pull_depth
        puse = self._pull_use(round_no, layer, chunk_k)
        pairs = self._seat_pairs(True)  # formhp-v100-1106: the prefill seats (geometry seat numbers); v2: every seat
        seats = [s for s, _p in pairs]
        peer_of = dict(pairs)
        push = frozenset(getattr(self, "_push_seats", ())) | frozenset(self._near)
        pf = self.pfpy
        _pc = time.perf_counter
        t0 = _pc()
        state = {seat: "wait" for seat in seats}
        inflight: Dict[int, Tuple[Any, ...]] = {}
        parts: Dict[int, torch.Tensor] = {}
        t_issue: Dict[int, float] = {}
        t_done: Dict[int, float] = {}
        # formhp-pfcollect-1027 FORMHP-PULL-AHEAD: a read queued before this collect is taken over as if issued here
        ahead_on = self._ahead_applies(plan)
        a_hit = a_ready = 0
        a_head_ms = 0.0
        if self._ahead:
            for seat in seats:
                got = self._ahead.pop((seq, chunk_k, seat), None)
                if got is None:
                    continue
                inflight[seat] = tuple(got[:4])
                t_issue[seat] = float(got[4])
                state[seat] = "pull"
                a_hit += 1
                a_head_ms += max(0.0, (t0 - t_issue[seat]) * 1000.0)
                ev_a = got[1]
                if ev_a is None or ev_a.query():
                    a_ready += 1
        live, idle = self.liveness, self.idle
        next_live = self.clock() + self.liveness_every_s
        next_idle = self.clock()
        next_ahead = self.clock()
        c0 = self.clock()
        tickets: List[Any] = []   # rsrest-1109: the pulled / inboxed partials' buffers, released after the adds below
        at_once: Optional[set] = None   # nemochonk-422b-1225: the seats whose flag was in at the first look (their arrival is not known, only that it was no later)
        try:   # rsrest-1109 (review H2): a raise (deadline, peer gone, header) before the adds: nothing is queued on the tickets' buffers -- release them now, not at the traceback's collection
            while any(v != "done" for v in state.values()):
                progressed = False
                for seat, peer in pairs:
                    if state[seat] == "wait" and seat in push and seq_not_older(self._read_u32(g.host_part_arrive_flag(seat, slot) + self._home(seat)), use):
                        t_issue[seat] = _pc()  # formhp-v100-1106 S5c: a PUSH seat -- its partial is already in the host window
                        parts[seat] = self._push_read(seat, peer, slot, use, seq, chunk_k, count, pdt, total.device, tickets)
                        t_done[seat] = _pc()
                        state[seat] = "done"
                        progressed = True
                        continue
                    # formhp-einecode LA12h (boot LA12B5g, Wand 4: ``FormhpTransportUnavailable: rank 0: the route to rank 4 cannot read its window``): a PUSH seat is never pulled. The first test
                    # above reads its arrival flag once; this one reads it AGAIN, and a partial that lands between the two reads sent the seat down the pull branch (a read of an out-slot
                    # the push peer never wrote -- and for a V100 member there is no read route at all).
                    if state[seat] == "wait" and seat not in push and seq_not_older(self._read_u32(g.host_part_arrive_flag(seat, slot) + self._home(seat)), use):
                        t_issue[seat] = _pc()
                        inflight[seat] = self._pull_issue(peer, g.peer_out_slot(ps), count, pdt, total.device, seat)
                        state[seat] = "pull"
                        progressed = True
                    if state[seat] == "pull":
                        buf, ev, st, rdt = inflight[seat]
                        if ev is None or ev.query():
                            parts[seat] = self._pull_finish(peer, buf, ev, st, count, pdt, total.device, seq, chunk_k, rdt, tickets)
                            with (torch.cuda.stream(st) if st is not None else contextlib.nullcontext()):
                                self._write_flag(peer, g.peer_out_consumed_flag(ps), puse)
                            t_done[seat] = _pc()
                            state[seat] = "done"
                            progressed = True
                if at_once is None:
                    at_once = {s for s, v in state.items() if v != "wait"}
                if progressed:
                    continue
                now = self.clock()
                if ahead_on and now >= next_ahead and "pull" not in state.values() and chunk_k + 1 < plan.n_chunks:
                    # FORMHP-PULL-AHEAD: no read of THIS chunk in flight (its flags are still out) -- the ingress is idle for it,
                    # so a later chunk a 3080 already delivered starts its read now (one 3080 can be a chunk ahead of the other)
                    next_ahead = now + IDLE_EVERY_S
                    self.pull_ahead(round_no, layer, plan, chunk_k + 1, device=total.device)
                if idle is not None and now >= next_idle:
                    next_idle = now + IDLE_EVERY_S
                    self._call_idle(idle)
                if live is not None and now >= next_live:
                    next_live = now + self.liveness_every_s
                    for seat, peer in pairs:
                        if state[seat] == "wait":
                            gone = live(peer)
                            if gone is not None:
                                self.stats["aborts"] += 1
                                raise FormhpPeerGone(peer, "arrival", gone, now - c0)
                if now - c0 >= deadline_s:
                    late = [peer_of[s] for s, v in state.items() if v != "done"]
                    self.stats["aborts"] += 1
                    self._deadline_dump(late[0], "arrival", f"seq {seq} chunk {chunk_k} (pulled)", now - c0)
                    raise FormhpPeerDeadline(late[0], "arrival", f"seq {seq} chunk {chunk_k} (pulled, arrival order; still "
                                             f"waiting: peers {late})", now - c0)
                time.sleep(0)
            self.stats["waits"] += len(pairs)
            self.stats["waited_s"] += self.clock() - c0
            t1 = _pc()
            # formhp-prefill4-1027 HOST-SIDE: host-thread ms this chunk waited for the LATER 3080's flag (the 3080s' round trip as
            # the host sees it) and read after it (the host's own ingress work) -- FORMHP-PFBAL books them on different cards
            # (formhp-pfcollect-1027: a read queued ahead was issued before t0 -- its flag was in before the host looked: wait 0)
            t_flag = max(t0, max(t_issue.values())) if t_issue else t0
            self.last_collect = ((t_flag - t0) * 1000.0, (t1 - t_flag) * 1000.0)
            self.last_arrivals = (t0, {s: (max(0.0, (t_issue[s] - t0) * 1000.0), s not in (at_once or ())) for s in t_issue})
            for seat in seats:  # seat order: the serial path's float order
                total[start : start + count] += parts[seat]
            parts.clear()
            inflight.clear()
        except BaseException:
            _release_all(tickets)
            raise
        _release_all(tickets)   # rsrest-1109: the adds are queued on the current stream -- the event goes after them, the blocks return to their pool when it passed
        t2 = _pc()
        if pf is not None:
            pf.add("coll_spin", (t1 - t0) * 1000.0)
            pf.add("coll_add", (t2 - t1) * 1000.0)
            seat_note = getattr(pf, "seat_note", None)
            if seat_note is not None:
                # formhp-pfcollect-1027: spin / pull are this collect's host-thread ms -- a read queued ahead counts only the
                # part still in flight when the collect began (its head start goes to seat -2: FORMHP-PULL-AHEAD)
                iv = [(max(t0, t_issue[s]), t_done[s]) for s in sorted(t_done)]
                ov = 0.0
                if len(iv) >= 2:
                    ov = max(0.0, min(e for _b, e in iv) - max(b for b, _e in iv))
                for s in sorted(t_done):
                    b = max(t0, t_issue[s])
                    seat_note(s, spin_ms=(b - t0) * 1000.0, pull_ms=max(0.0, t_done[s] - b) * 1000.0,
                              full_rows=0.0 if peer_of[s] in self._compact else float(count))   # formhp-cost-store-1107: a FULL seat's rows (the PFSEAT fit's regressor)
                seat_note(-1, overlap_ms=ov * 1000.0)
                if ahead_on:
                    seat_note(-2, hit=float(a_hit), ready=float(a_ready), head_ms=a_head_ms,
                              reads=float(len(t_done)))
        if a_hit:
            self.stats["pull_ahead_hit"] = self.stats.get("pull_ahead_hit", 0) + a_hit
            self.stats["pull_ahead_ready"] = self.stats.get("pull_ahead_ready", 0) + a_ready
        self.stats["arrival_collects"] = self.stats.get("arrival_collects", 0) + 1
        if len(t_issue) == 2 and min(t_issue, key=t_issue.get) != 0:
            self.stats["out_of_seat_order"] = self.stats.get("out_of_seat_order", 0) + 1
        return total

    def _pf_on(self) -> bool:
        v = getattr(self, "_pf_cpp_on", None)
        if v is None:
            from flliper.srt.layers.moe import formhp_pfcpp

            v = self._pf_cpp_on = formhp_pfcpp.enabled()
        return v

    def _glue_on(self) -> bool:
        """formhp-pfglue-1028 (``FLLIPER_FORMHP_PF_GLUE``, default on): a put carries its flag, a flag wait reads its header --
        one C++ call each instead of two. Read once per exchange."""
        v = getattr(self, "_pf_glue_on", None)
        if v is None:
            try:
                from flliper.srt.environ import envs

                v = bool(envs.FLLIPER_FORMHP_PF_GLUE.get())
            except Exception:  # noqa: BLE001 -- a stub env (tests): on
                v = True
            v = self._pf_glue_on = bool(v and self._pf_on())
        return v

    # -- packing --------------------------------------------------------------
    def _pack(self, seq: int, chunk_k: int, n_chunks: int, tensors: Sequence[torch.Tensor]) -> torch.Tensor:
        dev = tensors[0].device
        if dev.type == "cuda":
            # formhp-peersync-1026: the header was a pageable CPU tensor copied to the card per layer -- a blocking H2D
            # on the peer's per-layer path. A pinned ring makes it an async copy ordered on the current stream (64 slots:
            # far more than the puts in flight, each put is flag-acked before its slot comes round again).
            ring = getattr(self, "_hdr_ring", None)
            if ring is None or ring.device.type != "cpu":
                ring = torch.empty((64, HEADER_WORDS), dtype=torch.int32).pin_memory()
                self._hdr_ring, self._hdr_np, self._hdr_i = ring, ring.numpy(), -1
            self._hdr_i = (self._hdr_i + 1) % 64
            row = self._hdr_np[self._hdr_i]
            # uint32 words stored through an int32 view: the same 4 bytes (two's complement), no overflow
            for j, v in enumerate((seq, chunk_k, n_chunks, int(tensors[0].shape[0]))):
                v %= SEQ_MODULUS
                row[j] = v - SEQ_MODULUS if v >= SEQ_MODULUS // 2 else v
            hb = ring[self._hdr_i].to(dev, non_blocking=True).view(torch.uint8)
            parts = [hb]
            for t in tensors:
                parts.append(t.contiguous().view(torch.uint8).reshape(-1))
            return torch.cat(parts)
        header = torch.tensor([seq, chunk_k, n_chunks, tensors[0].shape[0]], dtype=torch.uint32)
        hb = header.view(torch.uint8)
        if hb.device != dev:
            # formhp-req1: on a rank the rows / ids / weights (host) and the partial (peer) are CUDA tensors; a CPU
            # header in the same torch.cat is a mixed-device cat -- the first put of the first request raised there.
            hb = hb.to(dev)
        parts = [hb]
        for t in tensors:
            parts.append(t.contiguous().view(torch.uint8).reshape(-1))
        return torch.cat(parts)

    def _unpack(self, base: int, rows: int) -> Tuple[torch.Tensor, ...]:
        n_hidden = rows * self.geometry.hidden_size * self.geometry.dtype_bytes
        n_ids = rows * self.geometry.top_k * IDS_BYTES_PER_ID
        n_w = rows * self.geometry.top_k * WEIGHT_BYTES_PER_WEIGHT
        # formhp-pfglue2-1028: the slot's three parts are back to back -- ONE copy out of the slot (was three clones), then views
        # into that copy (the slot is handed back right after, so the copy must own the bytes)
        body, self.rows_direct = None, False
        if self.rows_device is not None:      # ds41-1227: a member card reads a prompt's rows out of its registered window itself, no thread waits for them (HostStagedExchangeTransport.rows_onto)
            onto = getattr(self.transport, "rows_onto", None)
            body = None if onto is None else onto(base + HEADER_BYTES, n_hidden + n_ids + n_w, self.rows_device, self.geometry.req_chunk_bytes)
            self.rows_direct = body is not None
        if body is None:
            body = self.window[base + HEADER_BYTES : base + HEADER_BYTES + n_hidden + n_ids + n_w].clone()
        h = body[:n_hidden].view(self.dtype).view(rows, self.geometry.hidden_size)
        ids = body[n_hidden : n_hidden + n_ids].view(torch.int32).view(rows, self.geometry.top_k)
        w = body[n_hidden + n_ids :].view(torch.float32).view(rows, self.geometry.top_k)
        return h, ids, w

    def _request_read(self, slot: int, use: int) -> None:
        """The request slot goes back to the host (peer side, behind :meth:`_unpack`). ds41-1227: where the card reads it itself, behind ITS copy and not a moment before -- the host writes the next request into the
        slot as soon as it sees this word --; where this thread has copied it out, at once: the word stands behind no answer that is still on its way."""
        g = self.geometry
        off = g.host_req_consumed_flag(slot)
        if self.rows_direct:
            self.transport.rows_read(g.host_rank, off, use)
            return
        store = getattr(self.transport, "store_flag", None) if self.rows_device is not None else None
        if store is None or not store(g.host_rank, off, use):
            self._write_flag(g.host_rank, off, use)

    def rows_done(self) -> None:
        """Peer side, once a sub-chunk is queued to its end: nothing given to the card from here on reads its rows (:attr:`rows_direct`: their place is filled again behind this point)."""
        if self.rows_direct:
            self.transport.rows_done()
            self.rows_direct = False

    def rows_close(self) -> None:
        """Peer side, behind a pass's last sub-chunk: what the direct rows held on the card goes back."""
        f = getattr(self.transport, "rows_close", None) if self.rows_device is not None else None
        if f is not None:
            f()

    def _read_header(self, base: int) -> Tuple[int, int, int, int]:
        win, base = self._at(base)
        view = self._view_of(win)
        if view is not None:
            from flliper.srt.layers.moe import formhp_pfcpp

            got = formhp_pfcpp.read_words(view, base, HEADER_WORDS)
            if got is not None:
                return got
        if win.is_cuda and self._pf_on():
            # formhp-pfcpp-1026: a device window (a peer's BAR1 landing zone) is read off the compute stream (``.tolist()`` waited
            # for every kernel queued there); None = the Python read
            from flliper.srt.layers.moe import formhp_pfcpp

            got = formhp_pfcpp.read_words(win, base, HEADER_WORDS)
            if got is not None:
                if self.pfpy is not None:
                    self.pfpy.note_cpp("hdr")
                return got
        words = win[base : base + HEADER_BYTES].view(torch.uint32)
        return tuple(int(x) for x in words.tolist())

    def _check_header(self, base: int, *, seq: int, chunk_k: int, where: str, words=None) -> int:
        return self._check_header_full(base, seq=seq, chunk_k=chunk_k, where=where, words=words)[0]

    def _check_header_full(self, base: int, *, seq: int, chunk_k: int, where: str, words=None) -> Tuple[int, int]:
        """``(rows, n_chunks)`` of a checked header from ONE device read (formhp-peersync-1026: the peer read the
        header twice per layer, two D2H syncs, for rows and n_chunks). ``words`` = the header the flag wait already read
        (formhp-pfglue-1028), checked the same way."""
        h_seq, h_chunk, h_n, h_rows = words if words is not None else self._read_header(base)
        if h_seq != seq:
            raise FormhpHeaderMismatch(
                f"{where}: woke on a header with seq {h_seq}, expected {seq}. "
                f"A stale landing is not a delivery: the flag said arrived, "
                f"the bytes did not (rank {self.rank})."
            )
        if h_chunk != chunk_k:
            raise FormhpHeaderMismatch(
                f"{where}: header chunk {h_chunk}, expected {chunk_k} "
                f"(seq {seq}, rank {self.rank})."
            )
        if not 1 <= h_rows <= self.geometry.stride_rows:
            raise FormhpHeaderMismatch(
                f"{where}: header rows {h_rows} exceed the stride "
                f"{self.geometry.stride_rows} (seq {seq}, chunk {chunk_k})."
            )
        return h_rows, h_n

    # -- validation -------------------------------------------------------------
    def _check_request(self, h: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> int:
        g = self.geometry
        if h.dim() != 2 or h.shape[1] != g.hidden_size:
            raise FormhpShapeMismatch(
                f"h must be (rows, {g.hidden_size}), got {tuple(h.shape)}."
            )
        if h.dtype != self.dtype:
            raise FormhpShapeMismatch(f"h dtype {h.dtype} is not {self.dtype}.")
        if ids.dtype != torch.int32:
            raise FormhpShapeMismatch(
                f"ids must be int32 on the wire (the {IDS_BYTES_PER_ID}-byte "
                f"half of the 0.3 KiB payload), got {ids.dtype}. The router "
                "returns int64; cast it before the put, do not widen the "
                "window."
            )
        if weights.dtype != torch.float32:
            raise FormhpShapeMismatch(
                f"weights must be fp32 (renormalised router weights are summed "
                f"into fp32 partials), got {weights.dtype}."
            )
        if ids.shape != weights.shape or ids.shape[0] != h.shape[0] or ids.shape[1] != g.top_k:
            raise FormhpShapeMismatch(
                f"ids {tuple(ids.shape)} / weights {tuple(weights.shape)} do "
                f"not match h {tuple(h.shape)} at top_k={g.top_k}."
            )
        if h.shape[0] < 1:
            raise FormhpShapeMismatch("empty request: rows must be >= 1.")
        return h.shape[0]

    # -- host side ---------------------------------------------------------------
    def send_request(self, h: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor,
                     round_no: int, layer: int, *, deadline_s: float = PEER_DEADLINE_S) -> FormhpChunkPlan:
        """Put ``[h | ids | weights]`` to every peer; prefill chunks the rows.

        Decode (T <= max_decode_rows) yields exactly one chunk; anything
        larger goes through the prefill sub-chunk plan (spec 3.3), so the
        window never sees more than ``prefill_sub_chunk_rows`` rows at once.
        Returns the plan so the caller and the peers agree on chunk count.
        """
        rows = self._check_request(h, ids, weights)
        plan = plan_chunks(rows, self.geometry.prefill_sub_chunk_rows)
        self.check_window(rows, plan.n_chunks)
        if self._mode == "collective":
            # Degraded: one broadcast per chunk, not one put per peer.
            for k, (start, count) in enumerate(plan):
                self.place_request_chunk(self.geometry.peers[0], h[start : start + count],
                                         ids[start : start + count], weights[start : start + count],
                                         round_no, layer, k, plan.n_chunks, deadline_s=deadline_s)
            return plan
        for _seat, peer in self._seat_pairs(self.geometry.is_prefill_window(rows, plan.n_chunks)):
            for k, (start, count) in enumerate(plan):
                self.place_request_chunk(peer, h[start : start + count], ids[start : start + count],
                                         weights[start : start + count], round_no, layer, k,
                                         plan.n_chunks, deadline_s=deadline_s)
        return plan

    def check_window(self, rows: int, n_chunks: int, seat_prefill: bool = True) -> None:
        """formhp-pfrefuse-1110 S4 (the NET): the geometry's verdict on ONE window BEFORE anything is put. Since S2a a window on no decode
        rung goes in the prefill format on both sides, so what is left is a plan that cannot work (``n_chunks_budget``, ``seat_prefill_off``):
        name it and stop -- no sticky ABORT, no state touched, nothing sent. A refusal in normal operation is a DEFECT alarm, never a retry.
        Called by :meth:`send_request` and by the production host path (``FormhpHostRuntime`` before round start / range A's early puts),
        which has no ``send_request``. Raises :class:`FormhpWindowRefused`; one ERROR line ``FORMHP-WINDOW-REFUSED``."""
        bad = self.geometry.window_refusal(int(rows), int(n_chunks), seat_prefill)
        if bad is not None:
            import logging

            key, text = bad
            logging.getLogger(__name__).error(
                "FORMHP-WINDOW-REFUSED key=%s rows=%s n_chunks=%s: %s (a refusal in normal operation is a DEFECT alarm)",
                key, rows, n_chunks, text)
            raise FormhpWindowRefused(key, text, int(rows), int(n_chunks))

    def place_request_chunk(self, peer: int, h: torch.Tensor, ids: torch.Tensor,
                            weights: torch.Tensor, round_no: int, layer: int, chunk_k: int,
                            n_chunks: int, *, deadline_s: float = PEER_DEADLINE_S, credit_known: bool = False) -> None:
        """Put ONE request chunk to one peer, with credit wait.

        ``send_request`` loops this; serialized callers (the CPU model, the
        WP11 trace test) drive it chunk by chunk because the credit wait on
        chunk ``chunk_k`` only resolves while the peer consumes an earlier
        one -- which in production is true by concurrency and in one thread
        only true if the caller interleaves.
        """
        self._check_request(h, ids, weights)
        if h.shape[0] > self.geometry.stride_rows:
            raise FormhpShapeMismatch(
                f"chunk {chunk_k} has {h.shape[0]} rows, over the "
                f"{self.geometry.stride_rows}-row slot stride."
            )
        seq = seq_of(round_no, layer, self.geometry.layers_per_round)
        g = self.geometry
        slot = chunk_k % g.buffer_depth
        use = self._use(round_no, layer, chunk_k)
        pf = self.pfpy
        t0 = time.perf_counter() if pf is not None else 0.0
        if chunk_k >= g.buffer_depth and not credit_known:
            # formhp-xwincredit-1109: the consumed word below is ONE word per slot, written by every seat: it says "the fastest seat read chunk
            # k - depth". With the device collect the host gets here after QUEUEING the collect of k - depth, not after every seat's partial of
            # it -- so THIS seat's own read of it is ordered on the card first (the put stream waits for the seat's link; no-op when the chunk was
            # host-collected or its link already ran).
            # ds41-1227: and where that wait stands on the card it is the whole credit: this seat's answer to k - depth says more than the fastest seat's word, and the thread has other cards to feed. Beside a
            # ring of two slots (FLLIPER_FORMHP_PF_XCHG_DEPTH=2, 0.8 GiB of host RAM less) it stood here 335 to 480 ms of every pass of 5 985 rows (FORMHP-PFPY put_credit, start 33; 0.1 with four slots).
            if not self.dc_order_after_read(peer, round_no, layer, chunk_k - g.buffer_depth):
                # Credit: the peer must have consumed chunk_k - depth on this
                # slot -- whose use counter is use - 1 -- before this chunk may
                # overwrite it; the peer's consumed flag lives in OUR window.
                self._spin_flag(
                    g.host_req_consumed_flag(slot) + self._home(g.seat_of(peer)), use - 1, counterparty=peer, kind="credit",
                    expectation=f"consumed use >= {use - 1} on request slot {slot}",
                    deadline_s=deadline_s,
                )
        t1 = time.perf_counter() if pf is not None else 0.0
        _pf_line.side(layer, f"put{chunk_k}>{g.seat_of(peer)}")
        if self._mode == "put" and self._pf_on():
            # formhp-pfcpp-1026 etappe 4: header + rows + ids + weights straight from their tensors into the peer's slot, then the
            # fence + flag -- one C++ call each, the copies and their order of the Python _pack / put / set_flag (no cat, no header
            # tensor, no per-put Python on the transport). False = this route has no C++ put: the Python path below.
            put_parts = getattr(self.transport, "put_parts", None)
            # formhp-pfglue-1028: the arrival flag rides in the same C++ call (fence + flag behind the payload, set_flag's order)
            fused = self._glue_on() and bool(getattr(self.transport, "put_parts_flag", False))
            fkw = {"flag": (g.peer_req_arrive_flag(slot), use)} if fused else {}
            if self._compact and peer in self._compact and g.is_prefill_window(int(h.shape[0]), n_chunks):
                # formhp-pfcompact-1106: a compact seat gets only the rows whose top-k hit its experts (the C++ dense put is skipped)
                self._place_compact(peer, slot, use, seq, h, ids, weights, layer, chunk_k, n_chunks)
                if pf is not None:
                    pf.add("put_credit", (t1 - t0) * 1000.0)
                    pf.add("put_xfer", (time.perf_counter() - t1) * 1000.0)
                return
            if put_parts is not None and put_parts(peer, g.peer_req_slot(slot), (seq, chunk_k, n_chunks, int(h.shape[0])),
                                                   (h, ids, weights), **fkw):
                t3 = time.perf_counter() if pf is not None else 0.0
                if not fused:
                    self._write_flag(peer, g.peer_req_arrive_flag(slot), use)
                if pf is not None:
                    t4 = time.perf_counter()
                    pf.add("put_credit", (t1 - t0) * 1000.0)
                    pf.add("put_xfer", (t3 - t1) * 1000.0)
                    pf.add("put_flag", (t4 - t3) * 1000.0)
                    pf.note_cpp("put")
                return
        if (self._compact and peer in self._compact and self._mode == "put"
                and g.is_prefill_window(int(h.shape[0]), n_chunks)):
            self._place_compact(peer, slot, use, seq, h, ids, weights, layer, chunk_k, n_chunks)  # formhp-pfcompact-1106
            if pf is not None:
                pf.add("put_credit", (t1 - t0) * 1000.0)
                pf.add("put_xfer", (time.perf_counter() - t1) * 1000.0)
            return
        payload = self._pack(seq, chunk_k, n_chunks, (h, ids, weights))
        if self._mode == "collective":
            buf = torch.zeros(g.req_chunk_bytes, dtype=torch.uint8)
            buf[: payload.numel()] = payload
            self.transport.broadcast(buf, g.host_rank)
            return
        t2 = time.perf_counter() if pf is not None else 0.0
        self._put_payload(peer, payload, g.peer_req_slot(slot))
        t3 = time.perf_counter() if pf is not None else 0.0
        if self._mode == "put":
            self._write_flag(peer, g.peer_req_arrive_flag(slot), use)
        if pf is not None:
            t4 = time.perf_counter()
            pf.add("put_credit", (t1 - t0) * 1000.0)
            pf.add("put_pack", (t2 - t1) * 1000.0)
            pf.add("put_xfer", (t3 - t2) * 1000.0)
            pf.add("put_flag", (t4 - t3) * 1000.0)

    def collect_partials(self, round_no: int, layer: int, host_partial: torch.Tensor,
                         n_chunks: int, *, deadline_s: float = PEER_DEADLINE_S) -> torch.Tensor:
        """Sum host + every peer's partial in fixed seat order.

        The sum order is host first, then peers by ascending seat, chunk by
        chunk -- a pure function of the geometry, so the total is
        byte-identical regardless of which posted write landed first (the
        determinism rule inherited from Form A's reduce).
        """
        g = self.geometry
        if host_partial.dtype != torch.float32:
            raise FormhpShapeMismatch(
                f"host_partial must be fp32 -- tier partials are fp32 "
                f"(spec 3.1 s5/s6), got {host_partial.dtype}."
            )
        if host_partial.dim() != 2 or host_partial.shape[1] != g.hidden_size:
            raise FormhpShapeMismatch(
                f"host_partial must be (rows, {g.hidden_size}), got "
                f"{tuple(host_partial.shape)}."
            )
        rows = host_partial.shape[0]
        plan = plan_chunks(rows, g.prefill_sub_chunk_rows)
        if plan.n_chunks != n_chunks:
            raise FormhpShapeMismatch(
                f"caller says {n_chunks} chunks, the plan for {rows} rows at "
                f"{g.prefill_sub_chunk_rows}-row sub-chunks says {plan.n_chunks}."
            )
        seq = seq_of(round_no, layer, g.layers_per_round)
        if self._mode == "collective":
            return self._collect_collective(host_partial)
        total = host_partial.clone()
        for k in range(plan.n_chunks):
            self.collect_chunk(round_no, layer, k, plan, total, deadline_s=deadline_s)
        return total

    def _seat_order(self):
        """The peers in ascending rank order -- the fixed accumulation order of spec 3.1. Sorted once per membership change
        (formhp-lever5-1102); ``sorted()`` per collect call was GIL time on the hot prefill thread."""
        peers = tuple(self.geometry.peers)
        cached = getattr(self, "_seat_cached", None)
        if cached is not None and cached[0] == peers:
            return cached[1]
        order = sorted(peers)
        self._seat_cached = (peers, order)
        return order

    # -- formhp-v100-1106: the seats of a PREFILL window ------------------------------------------------------
    def set_prefill_peers(self, peers: Sequence[int]) -> None:
        """Only these peers take prefill windows (``PeerCard.prefill``; the x4 V100 takes none): ``send_request``, the collect and
        FORMHP-PULL-AHEAD of a prefill window iterate them only and never wait for another seat. Decode windows keep every seat.
        Seats stay the geometry's (the window layout does not change; an excluded seat's prefill slots stay unused). The host's
        own chunked prefill puts (``FormhpHostRuntime`` / the prefill pass) must iterate ``prefill_peers`` the same way."""
        ps = tuple(sorted(int(p) for p in peers))
        bad = [p for p in ps if p not in self.geometry.peers]
        if bad or not ps or len(set(ps)) != len(ps):
            raise FormhpShapeMismatch(f"prefill peers {tuple(peers)} must be a non-empty subset of the peers {self.geometry.peers}")
        self._prefill_peers = None if ps == tuple(self._seat_order()) else ps

    @property
    def prefill_peers(self) -> Tuple[int, ...]:
        p = getattr(self, "_prefill_peers", None)
        p = tuple(self._seat_order()) if p is None else p
        out = (*getattr(self, "_sitting_out", ()), *self.away_peers)
        return tuple(x for x in p if x not in out) if out else p    # q14: this round runs without them

    #: partner cards that are out of the group (formhp_card_out): no window of any kind goes to them, and nobody waits for them. The seats, and where everybody's bytes lie, stay the geometry's
    away_peers: Tuple[int, ...] = ()

    def set_away(self, peers: Sequence[int]) -> None:
        """Host, between two rounds: from the next one on it runs without ``peers``, and with every other one again."""
        ps = tuple(sorted(set(int(p) for p in peers)))
        if any(p not in self.geometry.peers for p in ps) or len(ps) >= len(self.geometry.peers):
            raise FormhpShapeMismatch(f"peers {ps} cannot be out of the group of {self.geometry.peers}: at least one partner stays")
        self.away_peers, self._sitting_out = ps, ()

    #: qwen-uebertrag-1223 (q14): the prefill peers the running prefill round does without (:meth:`sit_out`); () = none
    _sitting_out: Tuple[int, ...] = ()

    def sit_out(self, round_no: int, peers: Sequence[int] = ()) -> Tuple[int, ...]:
        """qwen-uebertrag-1223 (q14): prefill round ``round_no`` runs WITHOUT ``peers``: no row of it is theirs (``formhp_pf_relief.covers_pass``), so nobody asks them and nobody waits for
        them -- every put, collect and slot rule of the round walks the others (:attr:`prefill_peers`, :meth:`_seat_pairs`). Called at the start of EVERY prefill round, before its first
        request (() = everybody takes part). -> the peers that sit it out.

        WHY (device, 23.12.2026, boot 2639e5248a): the V100 behind the x2 link had 0 rows in 336 requests of a 14 336-row pass and cost it 0.57 of 2.3 s -- an empty request goes
        out per layer and sub-chunk, the card runs its expert pass over the padded width and the host waits for an empty answer, the last to arrive.

        Each of them gets ONE header: this round's first request slot with ``n_chunks = 0``, then its arrival flag. Its round count moves on with the host's: a table record stamped for a
        later round is acked with the right round, and its next request finds the card armed. It answers nothing -- the request-consumed word is one word for every seat."""
        self._sitting_out = ()
        ps = tuple(sorted(set(int(p) for p in peers)))
        if not ps or self._mode != "put":
            return ()
        every = self.prefill_peers
        if any(p not in every for p in ps) or len(ps) >= len(every):
            raise FormhpShapeMismatch(f"round {round_no}: peers {ps} cannot sit it out: the prefill peers are {every} and at least one of them computes")
        g = self.geometry
        seq = seq_of(round_no, 0, g.layers_per_round) % SEQ_MODULUS
        base = g.peer_req_slot(0)
        for p in ps:
            # the four header words go the way of the flags (ordered on the peer's route, no payload tensor, no wait for the compute stream), then the arrival flag behind them
            for i, word in enumerate((seq, 0, 0, 0)):
                self._write_flag(p, base + 4 * i, word)
            self._order_flag_after_current(p)
            self._write_flag(p, g.peer_req_arrive_flag(0), self._use(round_no, 0, 0))
        self.stats["sat_out"] = self.stats.get("sat_out", 0) + len(ps)
        self._sitting_out = ps
        return ps

    @staticmethod
    def sits_out_header(words: Sequence[int], seq: int) -> bool:
        """Peer side: are these the header words of a round this card sits out (``seq`` = the round's first window)?"""
        return int(words[0]) == int(seq) % SEQ_MODULUS and int(words[1]) == 0 and int(words[2]) == 0

    def set_push_peers(self, peers: Sequence[int]) -> None:
        """formhp-v100-1106 S5c: PULL PER SEAT. These peers PUSH their prefill partials into the host window (the V100 peer v1: its
        handshake says ``pull_partials`` false); every other seat keeps the pull path when the exchange pulls (the 3080s). No global
        switch: a host with no push peer collects exactly as before."""
        ps = tuple(sorted(int(p) for p in peers))
        bad = [p for p in ps if p not in self.geometry.peers]
        if bad or len(set(ps)) != len(ps):
            raise FormhpShapeMismatch(f"push peers {tuple(peers)} must be peers of {self.geometry.peers}")
        self._push_seats = frozenset(self.geometry.seat_of(p) for p in ps)

    @property
    def push_peers(self) -> Tuple[int, ...]:
        order = self._seat_order()
        return tuple(order[s] for s in sorted(getattr(self, "_push_seats", ())))

    def _pulled(self, seat: int) -> bool:
        """Is this seat's PREFILL partial pulled out of its own out-slot (else it was pushed into the host slot)?"""
        return bool(self.pull) and seat not in getattr(self, "_push_seats", ()) and seat not in self._near and self.geometry.seat_order[int(seat)] not in self.geometry.short_windows

    # -- formhp-pfcompact-1106 FORMHP-PFCOMPACT: per-seat row compaction of prefill windows ------------------------------------------
    def set_compact_peers(self, peers: Mapping[int, int], tier_source: Optional[Callable[[], Any]] = None) -> None:
        """``peers = {peer rank: its tier code}``: these seats get only the rows of a PREFILL chunk whose top-k hit an expert of their
        tier (``tier_source()`` = the tier map the host classifies prefill windows with; read at every put, so a swap applied at a
        round boundary is seen) and send back only those rows. Every other seat and every decode window stay dense. A compact
        seat must PUSH its partials (pull=0) -- a pulled out-slot has no compact form in v1. Empty = off (the exchange as before)."""
        from flliper.srt.layers.moe import formhp_prefill_compact as _pcm

        g = self.geometry
        ps = {int(p): int(t) for p, t in dict(peers).items()}
        bad = [p for p in ps if p not in g.peers]
        if bad:
            raise FormhpShapeMismatch(f"{_pcm.MARK}: compact peers {sorted(bad)} are not peers of {g.peers}")
        if ps and not self.is_host:
            raise FormhpShapeMismatch(f"{_pcm.MARK}: compact seats are set on the host exchange, rank {self.rank} is a peer")
        if ps and self._mode != "put":
            raise FormhpShapeMismatch(f"{_pcm.MARK}: compact seats need the directed put exchange, this one is {self._mode!r}")
        if ps and g.stride_rows > _pcm.MAX_DENSE_ROWS:
            raise FormhpShapeMismatch(f"{_pcm.MARK}: slot stride {g.stride_rows} rows exceeds the {_pcm.MAX_DENSE_ROWS} the compact "
                                      "header word carries")
        pulled = [p for p in ps if self._pulled(g.seat_of(p))]
        if pulled:
            raise FormhpShapeMismatch(f"{_pcm.MARK}: compact peers {sorted(pulled)} would PULL their prefill partials; a compact seat "
                                      "pushes (set_push_peers / PeerCard pull=0)")
        if ps and tier_source is None:
            raise FormhpShapeMismatch(f"{_pcm.MARK}: compact peers {sorted(ps)} need the host's prefill tier map (tier_source)")
        self._compact = ps
        self._compact_src = tier_source
        self._compact_puts.clear()
        self._compact_open.clear()
        self._compact_win.clear()
        self.compact_stats = _pcm.CompactStats(g.hidden_size, g.top_k) if ps else None

    @property
    def compact_peers(self) -> Tuple[int, ...]:
        return tuple(sorted(self._compact))

    def compact_tiers(self) -> Dict[int, int]:
        """formhp-pfrelief-1121: ``{peer rank: its tier code}`` of the compact seats in force (a copy)."""
        return dict(self._compact)

    def _compact_slot(self, peer: int, slot: int, device: torch.device) -> Optional[torch.Tensor]:
        """A device-addressable uint8 view of ``peer``'s request slot (its window through ``graph_window_ptr``: the V100's BAR1
        aperture / a pinned host window), None = no such pointer (a CPU tensor, a route without one: the host-read path)."""
        if device.type != "cuda":
            return None
        if peer not in self._compact_win:
            from flliper.srt.layers.moe import formhp_prefill_compact as _pcm

            win = None
            f = getattr(self.transport, "graph_window_ptr", None)
            if f is not None:
                try:
                    win = _pcm.device_window(int(f(peer)), self.geometry.required_peer_window_bytes, device)
                except Exception as exc:  # noqa: BLE001 -- named once, the host-read path serves the seat
                    _pcm.logger.warning("%s rank %d: no device pointer of compact seat rank %d's window (%s: %s): its compact "
                                        "puts read the hit count on the host (a sync per chunk)", _pcm.MARK, self.rank, peer,
                                        type(exc).__name__, exc)
            self._compact_win[peer] = win
        win = self._compact_win[peer]
        if win is None:
            return None
        off = self.geometry.peer_req_slot(slot)
        return win[off: off + self.geometry.req_chunk_bytes]

    def _compact_tier_row(self, layer: int, device: torch.device) -> torch.Tensor:
        """The layer's row of the map the host classifies a prefill window with, on ``device``."""
        from flliper.srt.layers.moe import formhp_prefill_compact as _pcm

        tmap = self._compact_src() if self._compact_src is not None else None
        if tmap is None:
            raise FormhpShapeMismatch(f"{_pcm.MARK}: a compact seat: the tier source returned no map")
        row = tmap.tier_of[int(layer)]
        return row if row.device == device else row.to(device)

    def compact_open(self, peer: int, round_no: int, layer: int, first_chunk: int, n_chunks: int, ids: torch.Tensor) -> bool:
        """qwen-uebertrag-1223 (FORMHP-SEATPUT): ``ids`` [R, K] int32 are a compact seat's own rows of the sub-chunks ``first_chunk`` .. of this window, none of them put yet. ONE kernel on the
        current stream (the seat's put stream, behind the rows' producer) finds which rows of each go and how many; from here ``_compact_puts`` / ``_compact_ndev`` name them for the collect, all
        with the event behind that kernel. False = every sub-chunk finds its own rows when it is put, as before (another seat, the switch, a refusal)."""
        code = self._compact.get(peer)
        if code is None or self._mode != "put" or int(ids.shape[0]) <= 0:
            return False
        from flliper.srt.layers.moe import formhp_seat_put as _sp

        g = self.geometry
        sub, rows = int(g.prefill_sub_chunk_rows), int(ids.shape[0])
        if not _sp.serves(ids) or not g.is_prefill_window(min(sub, rows), n_chunks):
            return False
        try:
            found = _sp.open_range(ids, self._compact_tier_row(layer, ids.device), code, sub)
        except FormhpShapeMismatch:
            raise
        except Exception as exc:  # noqa: BLE001 -- nothing ran: the old way finds them
            _sp.refuse(f"the rows of layer {layer} for rank {peer}", exc)
            return False
        ndev = getattr(self, "_compact_ndev", None)
        if ndev is None:
            ndev = self._compact_ndev = {}
        seq, seat = seq_of(round_no, layer, g.layers_per_round) % SEQ_MODULUS, g.seat_of(peer)
        for i in range(-(-rows // sub)):
            key = (seq, int(first_chunk) + i, seat)
            ridx, n, n_host = found.chunk(i, min(sub, rows - i * sub))
            self._compact_puts[key], ndev[key], self._compact_open[key] = (ridx, n_host), (n, found.ready), found.sink
        for d in (self._compact_puts, ndev, self._compact_open):
            while len(d) > 4096:           # an aborted window's entries never collected: dropped oldest first
                d.pop(next(iter(d)))
        return True

    def _place_found(self, peer: int, slot: int, use: int, seq: int, h: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, chunk_k: int, n_chunks: int) -> bool:
        """The put of a sub-chunk whose rows :meth:`compact_open` has found: one kernel into the seat's slot, then the flag. False = nothing ran, the sub-chunk goes the old way."""
        key = (seq % SEQ_MODULUS, int(chunk_k), self.geometry.seat_of(peer))
        sink = self._compact_open.pop(key, None)
        if sink is None:
            return False
        from flliper.srt.layers.moe import formhp_seat_put as _sp

        dst = self._compact_slot(peer, slot, h.device)
        ridx, n = self._compact_puts[key][0], self._compact_ndev[key][0]
        if dst is None or int(ridx.shape[0]) != int(h.shape[0]) or not _sp.on():      # a sub-chunk that lies across two ranges: only its first rows were looked at
            return False
        try:
            _sp.put(dst, (seq, chunk_k, n_chunks), h, ids, weights, ridx, n, sink)
        except Exception as exc:  # noqa: BLE001 -- nothing ran
            _sp.refuse(f"sub-chunk {chunk_k} for rank {peer}", exc)
            return False
        self._order_flag_after_current(peer)
        if self.compact_stats is not None:
            self.compact_stats.kernel_puts += 1
        self._write_flag(peer, self.geometry.peer_req_arrive_flag(slot), use)
        return True

    def _place_compact(self, peer: int, slot: int, use: int, seq: int, h: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor,
                       layer: int, chunk_k: int, n_chunks: int) -> None:
        """The compact put of one chunk to one seat (credit already held): hit rows -> ridx / n on the device, header + the n rows
        into its slot (one kernel through the device pointer, else packed after a host read of n), then the arrival flag."""
        from flliper.srt.layers.moe import formhp_prefill_compact as _pcm

        # (FORMHP-SEATPUT finds the rows by the tier table alone: a seat that also streams experts takes the way below, which asks for those rows too)
        if self._compact_open and getattr(self, "compact_cold_of", None) is None and self._place_found(peer, slot, use, seq, h, ids, weights, chunk_k, n_chunks):
            return
        g = self.geometry
        c = int(h.shape[0])
        hit = _pcm.rows_hit(self._compact_tier_row(layer, ids.device), ids, self._compact[peer])
        cold_of = getattr(self, "compact_cold_of", None)
        if cold_of is not None:
            # nemochonk-422b-1223: ... and the rows whose top-k hit an expert this seat STREAMS in this window (its owner row is stamped before the first put)
            mask = cold_of(g.seat_of(peer), int(layer), int(seq), ids.device)
            if mask is not None:
                hit = hit | _pcm.rows_hit(mask, ids, 1)
        ridx, n_dev = _pcm.compact_plan(hit)
        seat = g.seat_of(peer)
        st = self.compact_stats
        dst = self._compact_slot(peer, slot, h.device)
        used_kernel = False
        if dst is not None and not _pcm.kernel_off():
            ring = getattr(self, "_compact_pin", None)
            if ring is None:
                ring = self._compact_pin = torch.zeros(256, dtype=torch.int32).pin_memory()
                self._compact_pin_i = -1
            self._compact_pin_i = (self._compact_pin_i + 1) % ring.numel()
            n_rec = ring[self._compact_pin_i: self._compact_pin_i + 1]
            n_rec.copy_(n_dev, non_blocking=True)  # read at the collect: the flag below waits for this copy (stream order)
            try:
                _pcm.launch_compact_put(dst, (seq, chunk_k, n_chunks), h, ids, weights, ridx, n_dev)
                used_kernel = True
            except _pcm.CompactKernelFailed:
                # formhp-compactkernel-1110 (7xc4g 201757, scheduler dead: "TypeError: function takes exactly 49 arguments (30 given)" out of triton's launcher): the put
                # kernel failed to LAUNCH (nothing ran, the header / rows are not in the slot) -- this chunk goes the host-read way below (the named sync path: pack + put), the kernel
                # is re-created for the next one, and off for the process after COMPACT_KERNEL_MAX_FAILS (the sync path is the dense-equivalent reference, byte for byte)
                if st is not None:
                    st.kernel_fallbacks += 1
        if used_kernel:
            self._order_flag_after_current(peer)
            if st is not None:
                st.kernel_puts += 1
        else:
            n_rec = int(n_dev.item())  # a CPU tensor: no sync; a CUDA tensor without a device pointer: the named sync path
            if h.is_cuda and st is not None:
                st.sync_puts += 1
            payload = _pcm.pack_reference((seq, chunk_k, n_chunks, _pcm.encode_rows(c, n_rec)), h, ids, weights, ridx, n_rec)
            self._put_payload(peer, payload, g.peer_req_slot(slot))
        key = (seq % SEQ_MODULUS, int(chunk_k), seat)
        self._compact_puts[key] = (ridx, n_rec)
        while len(self._compact_puts) > 4096:  # an aborted window's entries never collected: dropped oldest first
            self._compact_puts.pop(next(iter(self._compact_puts)))
        # formhp-se5-1108 DEVCOLLECT: the hit count as the DEVICE scalar (the pinned ring above is overwritten 256 puts later -- before a round's
        # end -- and is not yet written when the device collect is queued); the device collect scatters with it on the card
        ndev = getattr(self, "_compact_ndev", None)
        if ndev is None:
            ndev = self._compact_ndev = {}
        # review se5-fix-1108: with the event of the stream that produced n_dev / ridx -- the compact seat's chain waits for THAT, not for the
        # compute stream's whole backlog at collect time (which couples every seat's credit to the 5090's own work of the chunk)
        ev = None
        if getattr(n_dev, "is_cuda", False):
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(n_dev.device))
        ndev[key] = (n_dev, ev)
        while len(ndev) > 4096:
            ndev.pop(next(iter(ndev)))
        self._write_flag(peer, g.peer_req_arrive_flag(slot), use)

    def _compact_read(self, seat: int, peer: int, base: int, seq: int, chunk_k: int, count: int, pdt: torch.dtype,
                      device: torch.device, words: Optional[Sequence[int]]) -> torch.Tensor:
        """A compact seat's arrived partial as its DENSE-EQUIVALENT ``(count, H)`` tensor on ``device``: header check (compact form,
        dense rows = the plan's, n = the host's own hit count), the n rows out of the slot, scattered by the put's ridx."""
        from flliper.srt.layers.moe import formhp_prefill_compact as _pcm

        g = self.geometry
        where = f"collect_chunk (compact seat {seat}, rank {peer})"
        w = words if words is not None else self._read_header(base)
        try:
            c, n, _hn = _pcm.check_words(w, seq=seq, chunk_k=chunk_k, dense_rows=count, where=where, stride=g.stride_rows)
        except _pcm.FormhpCompactError as exc:
            raise FormhpHeaderMismatch(str(exc)) from None
        ent = self._compact_puts.pop((seq % SEQ_MODULUS, int(chunk_k), seat), None)
        if ent is None:
            raise FormhpHeaderMismatch(f"{where}: a compact partial for seq {seq} chunk {chunk_k} without a compact put of it")
        ridx, n_rec = ent
        n_host = int(n_rec) if isinstance(n_rec, int) else int(n_rec[0])
        if n_host != n:
            raise FormhpHeaderMismatch(f"{where}: the seat answered {n} rows, the host sent {n_host} (seq {seq} chunk {chunk_k})")
        got = self._slot_bytes(base, n * g.hidden_size * pdt.itemsize)
        part = got.view(pdt).view(n, g.hidden_size)
        tks: List[Any] = []   # rsrest-1109: the inbox copy's ticket, released after the scatter that reads it
        if part.device != device:
            part = self._inbox_to_device(part, device, tks) if n else part.to(device)
        else:
            part = part.clone()
        st = self.compact_stats
        if st is not None:
            st.note(seat, c, n, pdt.itemsize)
        pf = self.pfpy
        if pf is not None and getattr(pf, "active", False):   # formhp-v100prefdec-1107: the compact seat's hit rows of this chunk window
            pf.seat_note(seat, hit_rows=float(n), dense_rows=float(c))
        if ridx.is_cuda:
            # ridx came from the put stream (it finished there before the arrival flag the peer answered); the scatter reads it on
            # the collect's stream -- its block must not return to the put stream's pool before that read (rsrest-1109 H4: held in pendfree, released after the scatter)
            _dc_hold_consumed([ridx], torch.cuda.current_stream(ridx.device), tks)
        dense = _pcm.scatter_dense(part, ridx, n, c)
        del part
        _release_all(tks)
        return dense

    # -- the compact form on the PEER side (the reference protocol; the V100 peer process mirrors it, .compact-work patch)
    def await_request_compact(self, round_no: int, layer: int, chunk_k: int, *, deadline_s: float = PEER_DEADLINE_S
                              ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, bool]:
        """``(h, ids, w, n_chunks, dense_rows, compact)`` of request chunk ``chunk_k``: a compact header gives the n hit rows (n may
        be 0) and the chunk's dense rows; a dense one (a decode window) the rows as ``await_request``."""
        from flliper.srt.layers.moe import formhp_prefill_compact as _pcm

        g = self.geometry
        if self._mode != "put":
            raise FormhpShapeMismatch(f"{_pcm.MARK}: the compact form needs the put exchange")
        seq = seq_of(round_no, layer, g.layers_per_round)
        slot = chunk_k % g.buffer_depth
        use = self._use(round_no, layer, chunk_k)
        base = g.peer_req_slot(slot)
        hdr = self._spin_flag(g.peer_req_arrive_flag(slot), use, counterparty=g.host_rank, kind="arrival",
                              expectation=f"use >= {use} on request slot {slot} (seq {seq} chunk {chunk_k})",
                              deadline_s=deadline_s, hdr_base=base if self._glue_on() else None)
        words = hdr if hdr is not None else self._read_header(base)
        if _pcm.decode_rows(words[3]) is None:
            rows, n_chunks = self._check_header_full(base, seq=seq, chunk_k=chunk_k, where="await_request_compact", words=words)
            h, ids, w = self._unpack(base, rows)
            self._write_flag(g.host_rank, g.host_req_consumed_flag(slot), use)
            return h, ids, w, n_chunks, rows, False
        try:
            c, n, n_chunks = _pcm.check_words(words, seq=seq, chunk_k=chunk_k, dense_rows=None, where="await_request_compact",
                                              stride=g.stride_rows)
        except _pcm.FormhpCompactError as exc:
            raise FormhpHeaderMismatch(str(exc)) from None
        h, ids, w = self._unpack(base, n)
        self._write_flag(g.host_rank, g.host_req_consumed_flag(slot), use)
        return h, ids, w, n_chunks, c, True

    def send_partial_compact(self, partial: torch.Tensor, round_no: int, layer: int, chunk_k: int, n_chunks: int, dense_rows: int,
                             *, deadline_s: float = PEER_DEADLINE_S) -> None:
        """Push the partial of the n compact rows (``partial`` (n, H) fp32, n may be 0) with the compact header (the chunk's dense
        rows decide the wire dtype, as on the host). Credit as ``send_partial``'s push path."""
        from flliper.srt.layers.moe import formhp_prefill_compact as _pcm

        g = self.geometry
        if partial.dtype != torch.float32 or partial.dim() != 2 or partial.shape[1] != g.hidden_size:
            raise FormhpShapeMismatch(f"{_pcm.MARK}: a compact partial is fp32 (n, {g.hidden_size}), got {partial.dtype} "
                                      f"{tuple(partial.shape)}")
        n = int(partial.shape[0])
        word = _pcm.encode_rows(int(dense_rows), n)
        seq = seq_of(round_no, layer, g.layers_per_round)
        slot = chunk_k % g.buffer_depth
        use = self._use(round_no, layer, chunk_k)
        if chunk_k >= g.buffer_depth:
            self._spin_flag(g.peer_part_consumed_flag(slot), use - 1, counterparty=g.host_rank, kind="credit",
                            expectation=f"consumed use >= {use - 1} on partial slot {slot}", deadline_s=deadline_s)
        elif self.xwin_credit:
            prev = self._last_part.get(slot)
            if prev is not None and prev[0] == round_no and prev[1] == layer - 1:
                self._spin_flag(g.peer_part_consumed_flag(slot), prev[2], counterparty=g.host_rank, kind="credit",
                                expectation=f"consumed use >= {prev[2]} on partial slot {slot} (previous window's chunk)",
                                deadline_s=deadline_s)
        pdt = g.partial_dtype(int(dense_rows), n_chunks)
        import struct

        hb = torch.frombuffer(bytearray(struct.pack("<4I", seq % SEQ_MODULUS, chunk_k, n_chunks, word)), dtype=torch.uint8)
        body = (partial if pdt == torch.float32 else partial.to(pdt)).contiguous().view(torch.uint8).reshape(-1)
        payload = torch.cat([hb.to(body.device), body])
        seat = g.seat_of(self.rank)
        self._last_part[slot] = (int(round_no), int(layer), int(use))
        self._put_payload(g.host_rank, payload, g.host_part_slot(seat, slot))
        self._write_flag(g.host_rank, g.host_part_arrive_flag(seat, slot), use)

    def _push_read(self, seat: int, peer: int, slot: int, use: int, seq: int, chunk_k: int, count: int, pdt: torch.dtype,
                   device: torch.device, tickets: Optional[List[Any]] = None) -> torch.Tensor:
        """formhp-v100-1106 S5c: a PUSHED partial of the arrival-order collect (its flag is in): header check, the inbox read onto the
        accumulator's card, the consumed flag back -- the serial collect's push branch; the result never aliases the slot."""
        g = self.geometry
        base = g.host_part_slot(seat, slot) + self._home(seat)
        inbox_n0 = self.stats.get("inbox_async", 0)  # formhp-pf1-1107 (N3): the same consumed-flag rule as the serial collect
        if peer in self._compact:  # formhp-pfcompact-1106: the arrival-order collect only serves prefill chunks
            part = self._compact_read(seat, peer, base, seq, chunk_k, count, pdt, device, None)
            self._write_consumed(peer, g.peer_part_consumed_flag(slot), use, inbox_n0)
            return part
        self._check_header(base, seq=seq, chunk_k=chunk_k, where="collect_chunk (push seat)")
        got = self._slot_bytes(base, count * g.hidden_size * pdt.itemsize)
        part = got.view(pdt).view(count, g.hidden_size)
        part = self._inbox_to_device(part, device, tickets) if part.device != device else part.clone()
        self._write_consumed(peer, g.peer_part_consumed_flag(slot), use, inbox_n0)
        return part

    def _seat_pairs(self, prefill: bool) -> List[Tuple[int, int]]:
        """(seat, peer) of a window in seat order: every peer, or for a prefill window the prefill peers (their GEOMETRY seats)."""
        order = self._seat_order()
        p, out, away = getattr(self, "_prefill_peers", None), getattr(self, "_sitting_out", ()), self.away_peers
        if away:
            return [(s, peer) for s, peer in enumerate(order) if peer not in away and (not prefill or (p is None or peer in p) and peer not in out)]
        if not prefill or (p is None and not out):
            return list(enumerate(order))
        return [(s, peer) for s, peer in enumerate(order) if (p is None or peer in p) and peer not in out]

    def collect_chunk(self, round_no: int, layer: int, chunk_k: int, plan: FormhpChunkPlan,
                      total: torch.Tensor, *, deadline_s: float = PEER_DEADLINE_S,
                      put_before_finalize: Optional[Callable[[], Any]] = None) -> torch.Tensor:
        """Take ONE chunk's partials from every peer into ``total`` (in
        place, fixed seat order) and release the credit. ``collect_partials``
        loops this; serialized callers drive it chunk by chunk for the same
        reason they drive ``place_request_chunk``.

        ``put_before_finalize`` (formhp-pfseatdecouple-1111, design (a)): called EXACTLY once, at the safe point -- on the device collect
        AFTER this chunk's per-seat links are queued (so a put of chunk_k+depth orders via dc_order_after_read behind every seat's read of
        chunk_k) and BEFORE the fixed-order sum is finalized; on the serial/ready/arrival collect AFTER the blocking collect (the old order,
        the collect itself is the per-seat read guarantee). None = the caller puts separately, unchanged."""
        deadline_s = _boot_floor_s(deadline_s)   # b16: the host's boot window floor (the first prefill of a boot whose peers rebuild)
        g = self.geometry
        seq = seq_of(round_no, layer, g.layers_per_round)
        start, count = self._slice_of(plan, chunk_k)
        slot = chunk_k % g.buffer_depth
        use = self._use(round_no, layer, chunk_k)
        self.last_collect = self.last_arrivals = None  # formhp-prefill4-1027: None = not measured (a decode window)
        # formhp-lever5-1102: everything fixed for THIS chunk is resolved once per call, not once per seat -- the serial host collect
        # runs 2 seats x 48 layers x chunks on the hot prefill thread, and every lookup holds the GIL there.
        # Bit-identical by construction: same slice, same dtype, same seat order, same adds, same flag writes.
        is_pf = g.is_prefill_window(count, plan.n_chunks)
        if (self.pull and self._mode == "put" and self.arrival_order and is_pf):
            _got = self._collect_chunk_arrival(round_no, layer, chunk_k, plan, total, deadline_s=deadline_s)
            if put_before_finalize is not None:
                put_before_finalize()   # arrival-order collect is blocking: the put follows it (the old order)
            return _got
        pf = self.pfpy
        _pc = time.perf_counter
        # formhp-pfbalpush-1028 HOST-SIDE on the serial collect: with to_host_path=push_bar1_write (self.pull False) every
        # prefill chunk comes through here, and last_collect stayed None -> FORMHP-PFBAL host_side ready:0/48 in every round, the
        # host's lateness booked as the 3080s' round trip (the formb83 feedback, module doc of formhp_pfbal). Measured per seat
        # with perf_counter only (hot host thread, no line per window): spin = waiting for that seat's flag, read = everything
        # after it (header, inbox, add, consumed flag). Seats are served in order, so the spins' sum is the time the host waited
        # for flags that were not in yet (0 = all partials in before the host looked, PFBAL's ready bound), the same quantity
        # the arrival-order collect books as "the later flag's wait".
        meas = pf is not None or is_pf
        pdt = g.partial_dtype(count, plan.n_chunks)
        dest = total[start : start + count]
        cons_off = g.peer_part_consumed_flag(slot)
        lc_spin = lc_read = 0.0
        seat_note = getattr(pf, "seat_note", None) if pf is not None else None   # once per call, not per seat / layer / chunk (lever5-1102)
        pairs = self._seat_pairs(is_pf)  # formhp-v100-1106: a prefill window waits for the prefill seats only
        if is_pf and self._mode == "put" and pairs and self._devcollect_ready(total, pairs) and self._dc_pass_route(round_no, plan.rows):
            # formhp-se5-1108 DEVCOLLECT: the chunk is collected by the card (per seat WAIT -> slot out -> CREDIT), the host queues on
            # formhp-dcgate-1109: ... when the pass is wide enough (``_dc_pass_route``: one way per pass); a narrower pass takes the ready-order host collect below
            got = self._collect_chunk_device(round_no, layer, chunk_k, plan, total, pairs, put_before_finalize=put_before_finalize)
            if got is not None:
                return got
            # review se5-fix-1108: refused BEFORE anything of the chunk was queued (named once) -- this chunk takes the host collect below
        if is_pf and self._mode == "put" and getattr(self, "collect_ready", False) and len(pairs) >= 2:
            # formhp-pfcollect-1107: the seats are served in the order their flags come in, each credit handed back at once (see _collect_chunk_ready)
            _got = self._collect_chunk_ready(round_no, layer, chunk_k, plan, total, pairs, deadline_s=deadline_s)
            if put_before_finalize is not None:
                put_before_finalize()   # ready-order collect is blocking: the put follows it (the old order)
            return _got
        if is_pf and pf is not None:
            _nc = getattr(pf, "note_collect", None)
            if _nc is not None:   # formhp-pfcollect-1107: the round's collect definition for the per-seat cost (PFPY info collect_order)
                _nc("serial")
        pcc = getattr(self, "pfcollect", None) if is_pf else None   # formhp-pfcollect-1107: the serial window is booked too (the A/B reference of FEATURE-EFFECT pf-collect-ready)
        track = is_pf and (pcc is not None or pf is not None)
        if track:
            w_seats, w_spin, w_arr, w_hold = [], [], [], []
            t_w0 = _pc()
        for seat, peer in pairs:
            base = g.host_part_slot(seat, slot) + self._home(seat)
            flag_off = g.host_part_arrive_flag(seat, slot) + self._home(seat)
            t0 = _pc() if meas else 0.0
            inbox_n0 = self.stats.get("inbox_async", 0)  # formhp-pf1-1107: did THIS seat's partial take the inbox copy (see _write_consumed)
            hdr = None
            if self._mode == "put":
                hdr = self._spin_flag(flag_off, use, counterparty=peer, kind="arrival",
                                      expectation=f"seq {seq} chunk {chunk_k} from peer seat {seat}", deadline_s=deadline_s,
                                      hdr_base=base if (self._glue_on() and not self._pulled(seat)) else None)
            else:
                self._spin(
                    lambda base=base, use=use, flag_off=flag_off, seq=seq, k=chunk_k: self._arrived(
                        base, use, seq, k, flag_off
                    ),
                    counterparty=peer, kind="arrival",
                    expectation=f"seq {seq} chunk {chunk_k} from peer seat {seat}",
                    deadline_s=deadline_s,
                )
            t1 = _pc() if meas else 0.0
            read_ms, t_cred = self._collect_seat_read(seat, peer, base, slot, use, seq, chunk_k, count, pdt, total, dest, cons_off,
                                                      is_pf, hdr, inbox_n0, (t1 - t0) * 1000.0, round_no, layer, pf, seat_note, meas)
            if meas:
                lc_spin += (t1 - t0) * 1000.0
                lc_read += read_ms
            if track:
                w_seats.append(seat)
                w_spin.append((t1 - t0) * 1000.0)
                w_arr.append((t1 - t_w0) * 1000.0)
                w_hold.append((t_cred - t1) * 1000.0)
        if track and w_seats:
            if pcc is not None:
                pcc.window("serial", w_seats, w_spin, w_arr, w_hold, w_seats[0], w_seats[-1])
            if pf is not None:
                _na = getattr(pf, "note_arrivals", None)
                if _na is not None:   # formhp-pfcollect-1107: a seat's flag is seen only when the loop reaches it: arr_ms is exact only after a blocking wait
                    _na(t_w0, w_seats, w_arr, [sp >= ARR_EXACT_MIN_MS for sp in w_spin], w_seats[-1])
        if meas:
            self.last_collect = (lc_spin, lc_read)
        if put_before_finalize is not None:
            put_before_finalize()   # serial collect blocked on every seat: the put follows it (the old order, the collect is the read guarantee)
        return total

    def _collect_seat_read(self, seat: int, peer: int, base: int, slot: int, use: int, seq: int, chunk_k: int, count: int,
                           pdt: torch.dtype, total: torch.Tensor, dest: torch.Tensor, cons_off: int, is_pf: bool, hdr: Any,
                           inbox_n0: int, spin_ms: float, round_no: int, layer: int, pf: Any, seat_note: Any,
                           meas: bool, arr: Optional[Dict[str, float]] = None) -> Tuple[float, float]:
        """Everything of ONE seat's partial AFTER its flag is in: read it (pulled out-slot / compact hit rows / the dense inbox slot), add it
        into ``dest`` and hand the slot back to the peer (the consumed flag). The body of the serial collect's seat loop, taken out unchanged
        (formhp-pfcollect-1107) so the serial order and the ready order serve a seat the same way. ``spin_ms`` = this seat's wait for its flag
        (booked into PFPY / the seat note); ``arr`` = ``{"arr_ms": ms from the collect's start until the host SAW this seat's flag (the cost seat's
        arrival, ``info["seat_ms"][seat]["arr_ms"]``), "arr_cens_ms": the same ms when the host was NOT blocked for the flag (it was already in:
        an upper bound, left-censored), else 0}``; None = not noted (the serial order: its seen-times are the chain, not arrivals). Returns ``(ms after the flag until the credit was written (0.0 when not measured), perf_counter
        at the credit)``."""
        g = self.geometry
        _pc = time.perf_counter
        t1 = _pc() if meas else 0.0
        if is_pf and self._pulled(seat):
            # formhp-pfbal-1026 (R1): the partial waits in the peer's own out-slot; pull it, hand the slot back
            ps = chunk_k % g.pull_depth
            st = getattr(self, "_inbox_stream", None) if total.device.type == "cuda" else None
            tks: List[Any] = []   # rsrest-1109: released once the add is queued
            part = self._pull_partial(peer, g.peer_out_slot(ps), count, pdt, total.device, seq, chunk_k, tks)
            t3 = _pc() if pf is not None else 0.0
            dest += part
            del part
            _release_all(tks)
            t4 = _pc() if pf is not None else 0.0
            # the slot back to the peer at once: on the inbox stream (its read retired), not behind the compute stream
            with (torch.cuda.stream(st) if st is not None else contextlib.nullcontext()):
                self._write_flag(peer, g.peer_out_consumed_flag(ps), self._pull_use(round_no, layer, chunk_k))
            t5 = _pc()
            if pf is not None:
                pf.add("coll_spin", spin_ms)
                pf.add("coll_inbox", (t3 - t1) * 1000.0)
                pf.add("coll_add", (t4 - t3) * 1000.0)
                pf.add("coll_flag", (t5 - t4) * 1000.0)
                # formhp-cost-store-1107: a FULL seat's own share of the chunk window (the same timestamps): spin for its flag, pull + add;
                # its dense rows are the PFSEAT fit's regressor (a full seat gets every row of every window)
                if seat_note is not None:
                    seat_note(seat, spin_ms=spin_ms, pull_ms=(t5 - t1) * 1000.0, full_rows=float(count),
                              **(arr or {}))
            return ((t5 - t1) * 1000.0 if meas else 0.0), t5
        if is_pf and peer in self._compact:
            # formhp-pfcompact-1106: a compact seat's partial carries only its hit rows -- scattered dense-equivalently, added
            # at the same place of the seat order (bit-identical to the dense add)
            part = self._compact_read(seat, peer, base, seq, chunk_k, count, pdt, total.device, hdr)
            dest += part
            self._write_consumed(peer, cons_off, use, inbox_n0)
            t5 = _pc()
            if pf is not None:
                pf.add("coll_spin", spin_ms)
                pf.add("coll_inbox", (t5 - t1) * 1000.0)
                # formhp-v100prefdec-1107: the compact seat's own share of the chunk (the SAME timestamps, no new clock): host-thread ms
                # waiting for its flag (spin) and reading + adding its hit rows (pull); its hit rows are noted by _compact_read
                if seat_note is not None:
                    seat_note(seat, spin_ms=spin_ms, pull_ms=(t5 - t1) * 1000.0, **(arr or {}))
            return ((t5 - t1) * 1000.0 if meas else 0.0), t5
        self._check_header(base, seq=seq, chunk_k=chunk_k, where="collect_chunk", words=hdr)
        got = self._slot_bytes(base, count * g.hidden_size * pdt.itemsize)
        part = got.view(pdt).view(count, g.hidden_size)
        tks = []   # rsrest-1109: the inbox copy's ticket (released after the add)
        t2 = _pc() if pf is not None else 0.0
        if part.device != total.device:
            # formhp-req1: the host's inbox is the host-staged shared window (pinned CPU memory: to_host has no
            # BAR1 route), the accumulator lives on the 5090. The slot is read completely before the consumed flag
            # below hands it back to the peer.
            part = self._inbox_to_device(part, total.device, tks)
        t3 = _pc() if pf is not None else 0.0
        dest += part
        t4 = _pc() if pf is not None else 0.0
        self._write_consumed(peer, cons_off, use, inbox_n0)
        del part
        _release_all(tks)   # rsrest-1109: the add is queued; the inbox copy's block goes back to its pool once the stream passed it (no record_stream)
        t5 = _pc()
        if pf is not None:
            pf.add("coll_spin", spin_ms)
            pf.add("coll_hdr", (t2 - t1) * 1000.0)
            pf.add("coll_inbox", (t3 - t2) * 1000.0)
            pf.add("coll_add", (t4 - t3) * 1000.0)
            pf.add("coll_flag", (t5 - t4) * 1000.0)
            if is_pf:   # formhp-cost-store-1107: a full seat's spin / pull / dense rows of this chunk window (see the pulled branch)
                if seat_note is not None:
                    seat_note(seat, spin_ms=spin_ms, pull_ms=(t5 - t1) * 1000.0, full_rows=float(count),
                              **(arr or {}))
        return ((t5 - t1) * 1000.0 if meas else 0.0), t5

    def _wait_any_flags(self, open_items: List[Tuple[int, int, int, Optional[int]]], use: int, *, kind: str, expectation: str,
                        deadline_s: float) -> List[Tuple[int, Optional[Tuple[int, int, int, int]]]]:
        """formhp-pfcollect-1107: wait for the FIRST of the open seats' arrival flags and return EVERY seat whose flag is in, as
        ``[(index into open_items, header words or None), ...]`` in the order of ``open_items`` (>= 1 entry). ``open_items`` =
        ``[(seat, peer, flag_off, hdr_base or None), ...]``; the flag is "not older than ``use``" (``seq_not_older``), the header is read
        once the flag is in (the writer put payload -> fence -> flag), exactly as ``_spin_flag`` does for one seat.

        The polls run in C++ (``formhp_pfcpp.wait_any_u32``: one call per slice of ``liveness_every_s``, GIL released; a HOST window); a device
        window, a clock injected by a test, a library without the symbol or the C++ path off = a Python scan of the same words
        (``time.sleep(0)`` between scans, like the arrival-order pulled collect). The semantics of ``_spin`` stay here: the idle callback
        every ``IDLE_EVERY_S``, the liveness of every open peer every ``liveness_every_s`` (a gone peer whose flag is not in raises
        ``FormhpPeerGone``), and the deadline (``FormhpPeerDeadline`` naming the first open peer)."""
        deadline_s = _boot_floor_s(deadline_s)   # b16: the host's boot window floor (0 on a peer)
        clock = self.clock
        t0 = clock()
        live, idle = self.liveness, self.idle
        next_live = t0 + self.liveness_every_s
        next_idle = t0
        slice_s = min(self.liveness_every_s, IDLE_EVERY_S) if idle is not None else self.liveness_every_s
        live_clock = clock is time.monotonic   # False = a test injected a clock: the Python scan is the designed path there
        cpp = bool(live_clock and self.window is not None and self._pf_on())
        hdr_ok = any(h is not None for (_s, _p, _f, h) in open_items)
        warned_py = False
        if self._near and any(f >= self.NEAR_BASE for (_s, _p, f, _h) in open_items):
            cpp, warned_py = False, True    # q16: the seats' flags lie in two windows, one of them this card's: the words are read one by one (as with every inbox in the card)
        scans = 0   # scans that found NO seat ready before the one that did: > 0 = the host was blocked waiting (the flag was seen at its arrival)
        while True:
            now = clock()
            ready: List[Tuple[int, Optional[Tuple[int, int, int, int]]]] = []
            _polls = 0
            if cpp:
                from flliper.srt.layers.moe import formhp_pfcpp

                budget = max(0.0, min(slice_s, deadline_s - (now - t0)))
                got = formhp_pfcpp.wait_any_u32(self.window, [(f, use, h) for (_s, _p, f, h) in open_items], budget, 4 if hdr_ok else 0)
                if got is None:
                    cpp = False  # the Python scan below takes over -- in a live boot that holds the GIL: named once per boot
                    self._warn_scan(formhp_pfcpp.LAST_WHY)
                    continue
                ready, _polls, stale = got
                if stale:
                    self.stats["stale"] += stale
                if ready and self.pfpy is not None:
                    self.pfpy.note_cpp("spin")   # the same names as the one-seat spin (the PFPY line's cpp= list stays as it was)
                    if hdr_ok:
                        self.pfpy.note_cpp("spinhdr")
            else:
                if live_clock and not warned_py:
                    warned_py = True
                    self._warn_scan(formhp_pfcpp_why())
                for i, (_s, _p, f, h) in enumerate(open_items):
                    word = self._read_u32(f)
                    if seq_not_older(word, use):
                        ready.append((i, self._read_header(h) if h is not None else None))
                    elif seq_is_stale(word, use):
                        self.stats["stale"] += 1
            if ready:
                self.last_wait_blocked = scans > 0 or (cpp and _polls > 1)
                self.stats["waits"] += len(ready)
                self.stats["waited_s"] += clock() - t0
                _k = "scan_cpp" if cpp else "scan_py"   # which scan served this wait (pfcollect= scan=cpp:N,py:M)
                self.stats[_k] = self.stats.get(_k, 0) + 1
                if cpp:
                    self.stats["pf_cpp_waits"] = self.stats.get("pf_cpp_waits", 0) + len(ready)
                return ready
            scans += 1
            now = clock()
            if idle is not None and now >= next_idle:
                next_idle = now + IDLE_EVERY_S
                self._call_idle(idle)
                now = clock()
            if live is not None and now >= next_live:
                next_live = now + self.liveness_every_s
                for (_s, peer, f, _h) in open_items:
                    gone = live(peer)
                    if gone is not None and not seq_not_older(self._read_u32(f), use):
                        self.stats["aborts"] += 1
                        raise FormhpPeerGone(peer, kind, gone, now - t0)
            if now - t0 >= deadline_s:
                peer0 = open_items[0][1]
                self.stats["aborts"] += 1
                for (_s, peer_i, _f, _h) in open_items:   # every silent peer is dumped, not only the first open one
                    self._deadline_dump(peer_i, kind, expectation, now - t0)
                raise FormhpPeerDeadline(peer0, kind, f"{expectation} (still waiting: peers {[p for _s, p, _f, _h in open_items]})", now - t0)
            if not cpp:
                time.sleep(0)

    def _warn_scan(self, why: str) -> None:
        """formhp-pfcollect-1107: the prefill collect's multi-flag wait runs in the PYTHON scan (per seat a ctypes read, Python glue, the GIL held):
        in a live boot that is a defect -- one WARN line per boot with the reason (the C++ ``wait_any`` not loaded / refused / no symbol)."""
        global _SCAN_WARNED
        if _SCAN_WARNED:
            return
        _SCAN_WARNED = True
        import logging

        logging.getLogger(__name__).warning(
            "FORMHP-PFCOLLECT WARN: the ready-order collect waits for the seats' flags in the PYTHON scan, not in C++ (reason: %s) -- the host's "
            "prefill thread holds the GIL while it spins; the C++ formhp_pf_wait_any_u32 is the designed path (scan=cpp:N,py:M in pfcollect=)",
            why or "unknown")

    def _collect_chunk_ready(self, round_no: int, layer: int, chunk_k: int, plan: FormhpChunkPlan, total: torch.Tensor,
                             pairs: List[Tuple[int, int]], *, deadline_s: float) -> torch.Tensor:
        """formhp-pfcollect-1107 (FORMHP-PFCOLLECT): a PUT-mode prefill chunk collected in READY order, every credit handed back at once.

        The serial collect waited for seat 0, then seat 1, ... although the later seats were long in (230v7e rank 0: coll_spin 612 / 64 / 286 /
        285 ms of a 15-16k pass = the SUM of the seats' spins; the 3080 peers stood ~900 ms a pass in send_credit until the host's loop reached
        their slot). Here the host waits for the FIRST open seat's flag (``_wait_any_flags``: one C++ call over all open seats), reads that
        seat, adds it and writes its consumed flag BEFORE it looks at the next seat (the credit of the seat served first is free before the
        next seat is read), then asks again for the seats still open. Per window the host's spin goes from the sum of the seats toward the
        latest arrival.

        Unchanged: each seat of ``pairs`` is read EXACTLY once (a seat leaves the open list the moment it is served), the rows and the
        contribution each adds into the accumulator, the credit value and slot the peer sees (``_collect_seat_read`` is the serial loop's
        body). Changed: the order of the additions over seats (arrival order -- the order of the adds is not a precision matter)."""
        g = self.geometry
        seq = seq_of(round_no, layer, g.layers_per_round)
        start, count = self._slice_of(plan, chunk_k)
        slot = chunk_k % g.buffer_depth
        use = self._use(round_no, layer, chunk_k)
        pf = self.pfpy
        _pc = time.perf_counter
        pdt = g.partial_dtype(count, plan.n_chunks)
        dest = total[start : start + count]
        cons_off = g.peer_part_consumed_flag(slot)
        seat_note = getattr(pf, "seat_note", None) if pf is not None else None
        if pf is not None:
            _nc = getattr(pf, "note_collect", None)
            if _nc is not None:   # formhp-pfcollect-1107: the round's collect definition for the per-seat cost (PFPY info collect_order)
                _nc("arrival")
        glue = self._glue_on()
        meta = {seat: (peer, g.host_part_slot(seat, slot) + self._home(seat), g.host_part_arrive_flag(seat, slot) + self._home(seat)) for seat, peer in pairs}
        open_seats = [seat for seat, _peer in pairs]
        n_seats = len(open_seats)
        spin_of: Dict[int, float] = {}
        arr_of: Dict[int, float] = {}
        hold_of: Dict[int, float] = {}
        exact_of: Dict[int, bool] = {}
        first_served = last_served = -1
        lc_spin = lc_read = 0.0
        sc0, sp0 = self.stats.get("scan_cpp", 0), self.stats.get("scan_py", 0)
        t_w0 = _pc()
        while open_seats:
            items = [(seat, meta[seat][0], meta[seat][2],
                      meta[seat][1] if (glue and not self._pulled(seat)) else None) for seat in open_seats]
            t_a = _pc()
            ready = self._wait_any_flags(items, use, kind="arrival",
                                         expectation=f"seq {seq} chunk {chunk_k} from peer seats {open_seats} (ready order)",
                                         deadline_s=deadline_s)
            t_seen = _pc()
            spin = (t_seen - t_a) * 1000.0   # the blocked ms ends on the seat served first of this batch; the others of it were in already
            served = []
            for j, (i, hdr) in enumerate(ready):
                seat = open_seats[i]
                peer, base, _flag = meta[seat]
                if first_served < 0:
                    first_served = seat
                last_served = seat
                sp = spin if j == 0 else 0.0
                inbox_n0 = self.stats.get("inbox_async", 0)  # formhp-pf1-1107: did THIS seat's partial take the inbox copy (see _write_consumed)
                exact = bool(j == 0 and self.last_wait_blocked)   # the wait found nothing first (blocked): the flag was seen at its arrival; else it was already in
                a_ms = (t_seen - t_w0) * 1000.0
                read_ms, t_cred = self._collect_seat_read(seat, peer, base, slot, use, seq, chunk_k, count, pdt, total, dest, cons_off,
                                                          True, hdr, inbox_n0, sp, round_no, layer, pf, seat_note, True,
                                                          {"arr_ms": a_ms, "arr_cens_ms": 0.0 if exact else a_ms})
                lc_spin += sp
                lc_read += read_ms
                spin_of[seat] = sp
                arr_of[seat] = a_ms
                exact_of[seat] = exact
                hold_of[seat] = (t_cred - t_seen) * 1000.0
                served.append(i)
            for i in sorted(served, reverse=True):
                del open_seats[i]
        self.last_collect = (lc_spin, lc_read)
        self.last_arrivals = (t_w0, {s: (arr_of[s], exact_of[s]) for s in arr_of})
        self.stats["ready_collects"] = self.stats.get("ready_collects", 0) + 1
        if first_served != pairs[0][0]:
            self.stats["out_of_seat_order"] = self.stats.get("out_of_seat_order", 0) + 1
        pcc = self.pfcollect
        if pcc is not None:
            order = [seat for seat, _p in pairs]
            pcc.window("ready", order, [spin_of[s] for s in order], [arr_of[s] for s in order], [hold_of[s] for s in order], first_served,
                       last_served, self.stats.get("scan_cpp", 0) - sc0, self.stats.get("scan_py", 0) - sp0)
        if pf is not None:
            _na = getattr(pf, "note_arrivals", None)
            if _na is not None:   # formhp-pfcollect-1107: absolute arrivals per seat and window for the planner's cost seat (PFPY info "arrivals")
                order = [seat for seat, _p in pairs]
                _na(t_w0, order, [arr_of[s] for s in order], [exact_of[s] for s in order], last_served)
        assert len(spin_of) == n_seats  # every seat served exactly once
        return total

    # ------------------------------------------------------------------------------------------------------------------------------
    # formhp-se5-1108 (S-E5 stage 3): DEVCOLLECT -- the device-ordered collect (FLLIPER_FORMHP_SE5_DEVCOLLECT, default on)
    # ------------------------------------------------------------------------------------------------------------------------------
    #: the deferred header checks of a round (pinned rows of 4 u32); more links than this in one round: the rest are counted unchecked
    DC_HDR_ROWS = 8192
    #: tests only: the device collect on a CPU accumulator (the CPU build of the stream ops; the chain runs on the calling thread)
    DC_ALLOW_CPU = False

    def _dc(self) -> Dict[str, Any]:
        st = getattr(self, "_dc_state", None)
        if st is None:
            st = self._dc_state = {"on": None, "why": "", "selftest": "", "chains": {}, "round": None, "links": [], "t0ev": None,
                                   "hdr": None, "hdr_n": 0, "hdr_unchecked": 0, "seat_ok": {}, "seat_why": {}, "rounds": 0,
                                   "chunks": 0, "fallback_chunks": 0, "issue_ms": 0.0, "pf_tickets": 0, "pf_polls": 0,
                                   "slots": {}, "slot_iota": {}, "slot_inv": {}, "slot_ev": {}, "slot_fail": {},
                                   # formhp-landbook-1111: the ledger post of the landing buffers in flight (counters + post; the round line reads it)
                                   "land": _LandBook(),
                                   "allow_cpu": bool(self.DC_ALLOW_CPU),
                                   # formhp-xwincredit-1109: (seat, slot) -> (round, layer, chunk, link) of the LAST device collect queued on that
                                   # request slot's seat; and the XWIN-CREDIT figures (cumulative, with the last booked snapshot)
                                   "slot_links": {}, "xwc": {}, "xwc_seen": {}}
        return st

    def _devcollect_ready(self, total: torch.Tensor, pairs: List[Tuple[int, int]]) -> bool:
        """Is this prefill chunk collected device-ordered? Decided once per exchange (switch, stream ops, self-test) and once per seat (a
        pulled seat, a route without a stream-writable consumed flag, an unpinned host window): every reason is named once."""
        st = self._dc()
        if st["on"] is None:
            st["on"], st["why"] = self._devcollect_decide(total)
            self._dc_line("ON" if st["on"] else "OFF", st["why"] or f"self-test {st['selftest']}")
        if not st["on"]:
            return False
        for seat, peer in pairs:
            ok = st["seat_ok"].get(seat)
            if ok is None:
                why = self._devcollect_seat_why(seat, peer)
                ok = st["seat_ok"][seat] = not why
                if why:
                    st["seat_why"][seat] = why
                    self._dc_line("SEAT-OFF", f"seat {seat} (rank {peer}): {why} -- the chunks with this seat keep the host collect")
            if not ok:
                st["fallback_chunks"] += 1
                return False
        return True

    def _dc_pass_route(self, round_no: int, rows: int) -> bool:
        """formhp-dcgate-1109: the way of THIS prefill pass (round): True = every chunk of every window of the pass is collected device-ordered,
        False = every one takes the ready-order host collect (7w5). Decided ONCE, at the pass's first collected chunk, by the pass's width
        ``rows >= FLLIPER_FORMHP_SE5_DEVCOLLECT_MIN_ROWS`` (measured break-even, devtools/dcgate_breakeven.py), and kept for the round: the slot credit
        (``dc_order_after_read`` / ``_pfo_slot_state``), the round's links and its end (``devcollect_round_end``) identify a window by (round, layer, chunk), so a
        pass that changed its way between two chunks would leave half a window queued on the seat chains and half collected at the host. Called only after
        ``_devcollect_ready`` (DEVCOLLECT could run at all): no refusal is counted here, a narrow pass is not a fallback. 0 / negative threshold = no gate."""
        st = self._dc()
        gate = st.get("gate")
        if gate is not None and gate[0] == round_no and gate[2] == int(rows):   # same round AND same width = the same pass (a stale memo of a reused number is re-decided)
            return gate[1]
        min_rows = _env_int("FLLIPER_FORMHP_SE5_DEVCOLLECT_MIN_ROWS", DC_MIN_ROWS_DEFAULT)
        return self._dc_pass_note(round_no, rows, int(rows) >= min_rows)

    def _dc_pass_note(self, round_no: int, rows: int, dev: bool) -> bool:
        """The way a pass took, kept for its round and booked for its effect line. A round that queues whole windows (FORMHP-COLLECT-WINDOW) notes itself: the width above is the
        break-even of an answer queued by Python (0.27 to 0.5 ms each), not of one C++ call a window."""
        st = self._dc()
        st["gate"] = (round_no, dev, int(rows))
        st["gate_take"] = (int(rows), dev)
        n = st.setdefault("gate_passes", {"device": 0, "host": 0})
        n["device" if dev else "host"] += 1
        return dev

    def dcgate_take_pass(self) -> Optional[Tuple[int, bool]]:
        """(rows, device) of the pass gated since the last call (None = no prefill pass was gated: decode, DEVCOLLECT not available, a seat off) -- the
        PREFILLCLOCK end books it (FEATURE-EFFECT se5-dcgate)."""
        st = getattr(self, "_dc_state", None)
        if not st:
            return None
        return st.pop("gate_take", None)

    def _dc_refuse(self, why: str) -> None:
        """Review se5-fix-1108: a chunk refused before any of it was queued -- it takes the host collect; each reason named once."""
        st = self._dc()
        st["fallback_chunks"] += 1
        named = st.setdefault("refused", set())
        if why not in named:
            named.add(why)
            self._dc_line("CHUNK-OFF", f"{why} -- this chunk (and every chunk with the same cause) takes the host collect")

    def _dc_line(self, what: str, why: str) -> None:
        import logging

        logging.getLogger(__name__).info(
            "FORMHP-SE5-DEVCOLLECT %s rank=%d: %s (formhp-se5-1108: a prefill chunk is collected by the card -- per seat its own stream: WAIT on "
            "the arrive flag -> the slot out -> CREDIT -> event, the adds on the compute stream; the host thread never spins on a peer; "
            "FLLIPER_FORMHP_SE5_DEVCOLLECT=0 = the ready-order host collect)", what, self.rank, why)

    def _devcollect_decide(self, total: torch.Tensor) -> Tuple[bool, str]:
        if not _env_on("FLLIPER_FORMHP_SE5_DEVCOLLECT", True):
            return False, "switch FLLIPER_FORMHP_SE5_DEVCOLLECT=0"
        if not self.is_host:
            return False, "not the host"
        st = self._dc()
        if total.device.type != "cuda":
            if st["allow_cpu"]:   # tests: the CPU build of the stream ops, the chain on the calling thread
                return True, ""
            return False, "the accumulator is not on a card"
        if not bool(getattr(self.window, "is_cuda", False)) and not self._near:
            # nemochonk-1219: the host's inbox is a HOST-STAGED window (pinned host memory, to_host_path=host_staged_d2h_h2d: no BAR1
            # push region). The card-side WAIT then is not ordered behind the payload's D2H + H2D -- a multi-chunk prefill window
            # woke on the previous layer's header (FormhpHeaderMismatch "woke on a header with seq 8344, expected 8345", Form B
            # 3 ranks, 19.12.2026). The ready-order host collect re-checks the header after the wake-up and is exact there.
            return False, ("the host's inbox is a host-staged window (to_host_path=host_staged_d2h_h2d): the card-side wait is not "
                           "ordered behind the staged payload")
        from flliper.srt.layers.moe import formhp_pfcpp as _pf

        if not _pf.se5_available("cuda"):
            return False, f"stream ops unavailable ({_pf._FAILED.get('cuda') or 'library not loaded / FLLIPER_FORMHP_SE5_STREAM_OPS=0'})"
        why = self._devcollect_selftest(total.device)
        return (False, f"self-test failed: {why}") if why else (True, "")

    def _devcollect_selftest(self, device: torch.device) -> str:
        """The stream ops once on THIS card, on a private stream (nothing of the round waits for it): a satisfied wait (auto + forced spin
        kernel) and a stream write into pinned words, then that stream alone is synchronized. '' = fine."""
        from flliper.srt.layers.moe import formhp_pfcpp as _pf

        try:
            s = torch.cuda.Stream(device=device)
            from flliper.srt.formhp_capture_gate import gated_pin   # capgate-1109: once per exchange but lazily on the first prefill chunk, not at boot

            w = gated_pin(torch.zeros, 4, dtype=torch.int32, what="devcollect.selftest")
            stt = gated_pin(torch.zeros, 1, dtype=torch.int32, what="devcollect.selftest")
            idx = device.index if device.index is not None else -1
            with torch.cuda.stream(s):
                a = _pf.stream_wait_u32(w.data_ptr(), 0, s.cuda_stream, device=False, cuda_device=idx, status_addr=stt.data_ptr())
                b = _pf.stream_wait_u32(w.data_ptr(), 0, s.cuda_stream, device=False, mode="kernel", cuda_device=idx, timeout_s=1.0,
                                        status_addr=stt.data_ptr())
                c = _pf.stream_write_u32(w[1:2].data_ptr(), 7, s.cuda_stream, device=False, cuda_device=idx)
                dw = torch.zeros(1, dtype=torch.int32, device=device)
                d = _pf.stream_wait_u32(dw.data_ptr(), 0, s.cuda_stream, device=True, flush=True, cuda_device=idx)
            s.synchronize()
        except Exception as exc:  # noqa: BLE001 -- named, the host collect runs
            return f"{type(exc).__name__}: {exc}"[:200]
        if a is None or b is None or c is None or d is None:
            return f"a stream op was refused (wait={a} kernel={b} write={c} devwait={d})"
        if int(stt[0]) != 0:
            return "the spin kernel timed out on a satisfied word"
        if int(w[1]) != 7:
            return "the stream write did not land"
        # can this card flush remote writes behind a wait on its OWN memory (a peer's BAR1 writes into the host window)? -- a seat that reaches the
        # host window only over BAR1 from another driver (a V100) needs it to see its payload before its flag
        self._dc()["flush"] = bool(d[1])
        # A1 (review se5-fix-1108): the card's GPUDirectRDMAWritesOrdering (attr 118; measured 22.10./07.11.: RTX 5090 OWNER, RTX 3080 NONE).
        # OWNER = CUDA documents that the owning card's own engines consume remote writes in order: after the stream wait saw the flag, the
        # copy behind it reads the payload the sender fenced before the flag (Fix A part 1, PF1) -- no receiver flush needed (formhp_rdma_vis
        # skips its flush on such a card for the same reason, skip_owner)
        self._dc()["ordering"] = self._dc_writes_ordering(device)
        o = self._dc()["ordering"]
        self._dc()["selftest"] = (f"wait={a[0]} kernel={b[0]} write={c} devwait={d[0]}{'+flush' if d[1] else '-noflush'} "
                                  f"writes_ordering={o if o is not None else '?'}")
        return ""

    @staticmethod
    def _dc_writes_ordering(device: torch.device) -> Optional[int]:
        """cudaDevAttrGPUDirectRDMAWritesOrdering of the card (0 NONE, 100 OWNER, 200 ALL_DEVICES) via formhp_rdma_vis, None = unknown."""
        try:
            from flliper.srt.layers.moe.formhp_rdma_vis import ATTR_WRITES_ORDERING, RdmaVis

            rv = RdmaVis(int(device.index if device.index is not None else torch.cuda.current_device()), "devcollect")
            v = rv._attr(ATTR_WRITES_ORDERING)
            return None if v is None else int(v)
        except Exception:  # noqa: BLE001 -- unknown: the flush capability alone decides
            return None

    @staticmethod
    def idle_span_of(g: Any) -> Tuple[int, int]:
        """``[a, b)`` of a partner's window behind its last request slot and in front of the control tail (q18). The request slots are what they are for any number of seats: ``buffer_depth`` of
        ``req_chunk_bytes`` each, a chunk of more rows than ``stride_rows`` is refused at the put."""
        a = -(-int(g.required_peer_window_bytes) // 4096) * 4096
        return a, max(a, int(max(g.required_host_window_bytes, g.required_peer_window_bytes)))

    def idle_own_window(self, any_device: bool = False) -> Optional[torch.Tensor]:
        """qwen-uebertrag-1223 (q18): the part of a PARTNER's own window nobody writes or reads (a uint8 view of this card's memory), or None.

        Every rank's window has the size of the largest, the host's (its partners' partial slots), with the control tail behind it at one offset for all. A partner only receives requests:
        ``[flags | requests) idle (control tail]`` -- with four partners 117 of a 3080's 160 MiB. In the pull transport its partials wait there for the host: then it is in use."""
        if self.is_host or self.pull or self.rank in self.geometry.short_windows or not (any_device or bool(getattr(self.window, "is_cuda", False))):
            return None
        a, b = self.idle_span_of(self.geometry)
        b = min(b, int(self.window.numel()))
        return self.window[a:b] if b - a >= 4096 else None

    def devcollect_outlook(self) -> str:
        """qwen-uebertrag-1223 (q16): one line for the boot -- will the card collect the prefill answers by itself, seat by seat, and if not, why. Until now the reason came with the first
        wide prompt, and a boot whose 3080s were read from (``pull``) never named it at all. The stream ops' self-test still belongs to the first wide pass."""
        why = ""
        if not _env_on("FLLIPER_FORMHP_SE5_DEVCOLLECT", True):
            why = "switch FLLIPER_FORMHP_SE5_DEVCOLLECT=0"
        elif self.pull and self.arrival_order and any(self._pulled(s) for s, _p in self._seat_pairs(True)):
            why = "a prefill answer is read from a partner's memory"
        elif not bool(getattr(self.window, "is_cuda", False)) and not self._near:
            why = "every answer goes through the staged window"
        ways = []
        for seat, _peer in self._seat_pairs(True):
            if self._pulled(seat):
                w = "read_by_the_host"
            elif seat in self._near or bool(getattr(self.window, "is_cuda", False)):
                w = "own_memory"
            else:
                w = "staged_fenced" if seat in self.fenced_seats else "staged_without_fence"
                why = why or ("" if seat in self.fenced_seats else f"seat {seat} answers through the staged window without a fence")
            ways.append(f"{seat}:{w}")
        return (f"FORMHP-SE5-DEVCOLLECT BOOT {'on' if not why else 'OFF'} rank={self.rank} seats={','.join(ways)} min_rows={_env_int('FLLIPER_FORMHP_SE5_DEVCOLLECT_MIN_ROWS', DC_MIN_ROWS_DEFAULT)} "
                f"why={why or '-'}" + (" -- the host thread waits for every partner in every prefill pass" if why else ""))

    #: qwen-uebertrag-1223 (q16): the seats behind the STAGED window whose own writer puts a system fence between a partial and its flag (the V100 members: the captured prefill
    #: pieces fence and read back, everything else of theirs waits for its copy before the flag, ``HostStagedExchangeTransport.fenced_flags``). Only such a seat may be collected by
    #: the card -- a copy engine's partial and a stream-written flag are not ordered in host memory (nemochonk-1219, :meth:`_devcollect_decide`)
    fenced_seats: frozenset = frozenset()

    def _devcollect_seat_why(self, seat: int, peer: int) -> str:
        if self._pulled(seat):
            return "a pulled seat (its partial waits in the peer's out-slot)"
        w = self._near.get(seat)
        if w is None:
            w = self.window
            if not w.is_cuda and self._near and seat not in self.fenced_seats:
                return "it answers through the staged window without a fence between its partial and its flag"
        if not (w.is_cuda or w.is_pinned() or self._dc()["allow_cpu"]):
            return "the host window is pageable host memory"
        g = self.geometry
        if g.host_part_arrive_flag(seat, 0) % 4 or g.peer_part_consumed_flag(0) % 4:
            return "an unaligned flag word"
        if self._dc_credit_word(peer, g.peer_part_consumed_flag(0)) is not None:
            return ""
        nb = getattr(self.transport, "flag_nonblocking", None)
        if nb is not None and nb(peer):
            st = self._dc()
            owner = st.get("ordering") is not None and int(st["ordering"]) >= 100
            if w.is_cuda and not st.get("flush", st["allow_cpu"]) and not owner:
                return ("a V100 seat writes into the host window over BAR1 and this card neither flushes remote writes behind a stream wait "
                        "(CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES = 0) nor consumes them in order (GPUDirectRDMAWritesOrdering "
                        f"{st.get('ordering')} < OWNER): its payload is not provably visible before its flag")
            return ""   # a V100 route: its own flag writer waits for the current stream (PeerBar1Mapping._strm)
        return "the route has no stream-writable consumed flag"

    def _dc_header_out(self, win: torch.Tensor, base: int, row: torch.Tensor, stream: Any) -> None:
        """The 4 header words of a slot into the round's pinned row, on the seat's chain stream (checked at the round's end). q16: a slot of the STAGED window is host memory, and CUDA runs
        a host-to-host copy synchronously with the calling thread, at once: before the partial is there. Those words take the way over the card: up with the chain, down again behind it."""
        src = win[base: base + HEADER_BYTES].view(torch.int32)
        if src.is_cuda or stream is None:
            row.copy_(src, non_blocking=True)
            return
        dev = stream.device
        st = self._dc()
        ring = st.get("hdr_dev")
        if ring is None:
            ring = st["hdr_dev"] = torch.zeros((1024, HEADER_WORDS), dtype=torch.int32, device=dev)
        i = st["hdr_dev_i"] = (int(st.get("hdr_dev_i", -1)) + 1) % int(ring.shape[0])
        ring[i].copy_(src, non_blocking=True)
        row.copy_(ring[i], non_blocking=True)

    def _dc_credit_word(self, peer: int, offset: int):
        fw = getattr(self.transport, "flag_word", None)
        if fw is None:
            return None
        got = fw(peer, offset)
        if got is None:
            return None
        from flliper.srt import formhp_devorder as _D

        return _D.RawWord(int(got[0]), bool(got[1]))

    def _dc_chain(self, seat: int, device: torch.device):
        st = self._dc()
        ch = st["chains"].get(seat)
        if ch is None:
            from flliper.srt import formhp_devorder as _D

            ch = st["chains"][seat] = _D.DevOrderChain(device=device if device.type == "cuda" else None, flush=True,
                                                       timeout_s=PEER_DEADLINE_S, name=f"devcollect-seat{seat}")
        return ch

    # -- oomfix-1109 stage 2: the seat's pre-booked landing slot (answer, (a)) ---------------------------------------
    def _dc_slot_make(self, seat: int, compact: bool, dev: torch.device, stream: Any, pdt: torch.dtype) -> bool:
        """The emergency landing of one seat, made ONCE (the seat's first prefill chunk, before its link) on the chain stream -- the general pool, not the pass
        pool's route -- and booked in the VRAM ledger: ``prefill_sub_chunk_rows x H`` of the partial's dtype, one buffer for a dense seat, two for a compact one
        (the compact landing needs the copy and the scattered result), plus the compact seat's iota / mask. It is the stage 2 of :func:`alloc_staged`: when the
        landing's own allocation lost, the part lands IN the slot without any allocation (:meth:`_dc_slot_land`). A slot that cannot be allocated is named
        and the seat has none for the rest of the ROUND (stage 2 then answers none); the next round tries once more (review oomfix-s2-1109: the first prefill
        chunk is the tightest moment -- one lost try there must not cost the seat its stage 2 for the whole boot; named at the 1st, 2nd, 4th, ... failure).
        A booking error is named and blocks nothing. True = the seat has a slot."""
        st = self._dc()
        if seat in st["slots"]:
            return True
        fail = st["slot_fail"].get(seat)
        if fail is not None and fail[0] == st["round"]:
            return False
        g = self.geometry
        sub, H = int(g.prefill_sub_chunk_rows), int(g.hidden_size)
        k = 2 if compact else 1
        try:
            import contextlib

            ctx = torch.cuda.stream(stream) if (stream is not None and dev.type == "cuda") else contextlib.nullcontext()
            with ctx:
                bufs = [torch.empty((sub, H), dtype=pdt, device=dev) for _ in range(k)]
                iota = torch.arange(sub, device=dev, dtype=torch.int32) if compact else None
                inv = torch.empty((sub, 1), dtype=torch.bool, device=dev) if compact else None
        except BaseException as exc:  # noqa: BLE001 -- only an OOM is named; the rest is a defect
            if not _oomr._is_oom(exc):
                raise
            nf = (fail[1] if fail is not None else 0) + 1
            st["slot_fail"][seat] = (st["round"], nf, str(exc)[:80])
            if nf & (nf - 1) == 0:   # 1st, 2nd, 4th, ... failure: named, never a line per round
                import logging

                logging.getLogger(__name__).warning(
                    "FORMHP-SE5-DEVCOLLECT landing slot seat %d: %d x %d x %d B x %d could not be allocated (%s, failure %d) -- the seat has no stage-2 landing "
                    "this round (tried again next round)", seat, sub, H, pdt.itemsize, k, type(exc).__name__, nf)
            return False
        if fail is not None:
            st["slot_fail"].pop(seat, None)
        st["slots"][seat], st["slot_iota"][seat], st["slot_inv"][seat] = bufs, iota, inv
        mib = float(sub * H * pdt.itemsize * k) / float(1 << 20)
        try:
            from flliper.srt import formhp_vram_ledger as _led

            led = _led.current()
            if led is not None:
                led.book(f"devcollect landing slot seat {seat}", mib, source="oomfix-1109")
        except Exception as exc:  # noqa: BLE001 -- the booking is accounting, never a reason to refuse the slot (named)
            import logging

            logging.getLogger(__name__).warning("FORMHP-SE5-DEVCOLLECT landing slot seat %d (%.1f MiB) could not be booked in the VRAM ledger (%s: %s)", seat, mib,
                                                type(exc).__name__, exc)
        import logging

        logging.getLogger(__name__).info("FORMHP-SE5-DEVCOLLECT landing slot seat %d made: %.1f MiB (%d buffer(s) of %d x %d %s), booked (stage 2 of FORMHP-OOM-RETRY)",
                                         seat, mib, k, sub, H, str(pdt).replace("torch.", ""))
        return True

    def _dc_slot_wait(self, st: Dict[str, Any], seat: int, stream: Any) -> None:
        """The chain stream waits (stream-ordered, no host wait) for the event the compute stream recorded after the adds that last read the seat's slot."""
        ev = st["slot_ev"].get(seat)
        if ev is not None and stream is not None:
            stream.wait_event(ev)

    def _dc_slot_mark(self, st: Dict[str, Any], seat: int, cur: Any) -> None:
        """After the adds of a chunk that read the seat's slot: a fresh event on the compute stream (the next landing in the slot waits for it)."""
        if cur is None:
            return
        ev = torch.cuda.Event()
        ev.record(cur)
        st["slot_ev"][seat] = ev

    def _dc_slot_land(self, seat: int, rows: torch.Tensor, count: int, pdt: torch.dtype, compact: bool, ridx: Optional[torch.Tensor],
                      n_dev: Optional[torch.Tensor], dev: torch.device, stream: Any) -> Optional[torch.Tensor]:
        """The part of one seat landed WITHOUT any allocation, in the seat's slot (stage 2 of the landing's :func:`alloc_staged`). Dense: ``slot0[:n] = rows``.
        Compact: ``a, b = slot0[:n], slot1[:n]; a = rows; a[idx >= n_dev] = 0; b = 0; b.index_copy_(0, ridx, a)`` -- ``masked_fill_`` gives what the normal
        ``torch.where`` gives, also for NaN / Inf in an invalid row. None = it cannot land exactly (no slot, another dtype, more rows than the slot, a compact seat whose
        ridx / n_dev are not on ``dev``): the stage then says so and the original OOM stands. The slot is only free after the adds that last read it:
        the chain stream waits for the compute stream's event first."""
        st = self._dc()
        bufs = st["slots"].get(seat)
        n = int(count)
        if not bufs or bufs[0].dtype != pdt or bufs[0].device != dev or n > bufs[0].shape[0] or n <= 0:   # review oomfix-s2-1109: a slot on another device never lands
            return None
        if compact:
            if len(bufs) < 2 or ridx is None or n_dev is None or ridx.device != dev or n_dev.device != dev:
                return None
            self._dc_slot_wait(st, seat, stream)
            a, b = bufs[0][:n], bufs[1][:n]
            inv = st["slot_inv"][seat][:n]
            a.copy_(rows, non_blocking=True)
            torch.ge(st["slot_iota"][seat][:n].view(n, 1), n_dev.view(1, 1), out=inv)
            a.masked_fill_(inv, 0)
            b.zero_()
            b.index_copy_(0, ridx, a)
            return b
        self._dc_slot_wait(st, seat, stream)
        a = bufs[0][:n]
        a.copy_(rows, non_blocking=True)
        return a

    def _dc_round(self, round_no: int, device: torch.device) -> None:
        st = self._dc()
        if st["round"] == round_no:
            return
        if st["links"]:
            self.devcollect_round_end()   # a round whose end was not booked (an aborted window): finished before the next one
        st["round"], st["links"], st["hdr_n"], st["hdr_unchecked"], st["issue_ms"] = round_no, [], 0, 0, 0.0
        st["pf_tickets"] = st["pf_polls"] = 0
        st["land"].refresh()   # formhp-landbook-1111: a new window re-posts what is STILL in flight (the old window's higher post stood until here)
        for ch in st["chains"].values():
            ch.begin()
        old_guard = st.pop("guard", None)
        if old_guard is not None:
            old_guard.stop()
        if device.type == "cuda":
            # review se5-fix-1108: the round's watchdog runs from its first link to its end (a host block anywhere on the card behind a dead
            # peer's wait is freed too, not only the round end's)
            from flliper.srt import formhp_devorder as _D

            st["guard"] = _D.DevOrderGuard(lambda: list(st["chains"].values()), live=self.liveness, deadline_s=silent_s(),
                                           name=f"devcollect-r{self.rank}", what=lambda: f"prompt pass, round {st['round']}").start()
            if st["hdr"] is None:
                from flliper.srt.formhp_capture_gate import gated_pin   # capgate-1109: once (the first round), reused after

                st["hdr"] = gated_pin(torch.zeros, (self.DC_HDR_ROWS, HEADER_WORDS), dtype=torch.int32, what="devcollect.hdr")
            ev = torch.cuda.Event(enable_timing=True)
            ev.record(torch.cuda.current_stream(device))
            st["t0ev"] = ev
        else:
            if st["hdr"] is None:
                st["hdr"] = torch.zeros((self.DC_HDR_ROWS, HEADER_WORDS), dtype=torch.int32)
            st["t0ev"] = None

    def _collect_chunk_device(self, round_no: int, layer: int, chunk_k: int, plan: FormhpChunkPlan, total: torch.Tensor,
                              pairs: List[Tuple[int, int]], *, put_before_finalize: Optional[Callable[[], Any]] = None) -> torch.Tensor:
        """formhp-se5-1108: ONE prefill chunk, device-ordered. Per seat, on its own stream: WAIT (the arrive flag not older than ``use``) ->
        the slot out into a device buffer (a compact seat: its hit rows scattered dense-equivalently with the DEVICE hit count) + the 4 header
        words into a pinned row (checked at the round's end) -> CREDIT (the consumed flag, ``use``) -> event. The compute stream waits for
        every seat's event and adds the buffers into ``total`` (serial adds: no two streams add into the same rows). The host returns at
        once; nothing here reads a flag. Every seat of ``pairs`` exactly once, the same rows and contributions as the host collect (the
        order of the adds over seats is not a precision matter -- the rule 1104)."""
        from flliper.srt import formhp_devorder as _D

        _pc = time.perf_counter
        t0 = _pc()
        _pbf_ms = 0.0   # formhp-pfseatdecouple-1111 A2: the put_before_finalize wall ms (0 when no callback ran)
        g = self.geometry
        st = self._dc()
        dev = total.device
        cuda = dev.type == "cuda"
        seq = seq_of(round_no, layer, g.layers_per_round)
        start, count = self._slice_of(plan, chunk_k)
        slot = chunk_k % g.buffer_depth
        use = self._use(round_no, layer, chunk_k)
        pdt = g.partial_dtype(count, plan.n_chunks)
        H = g.hidden_size
        cons_off = g.peer_part_consumed_flag(slot)
        # review se5-fix-1108: everything that can refuse is asked BEFORE the first link of the chunk is queued -- a refusal then is a named
        # fallback of this chunk to the host collect (None), never a half-queued chunk. The credit of each seat is fixed here: a raw stream
        # word, or the route's own writer ONLY where that writer waits for the current stream (a V100 route on the put ring); any other route
        # writer would put the credit out before the slot was read.
        if not _D.available("cuda" if cuda else "cpu"):
            self._dc_refuse("the stream ops are no longer available")
            return None
        nb = getattr(self.transport, "flag_nonblocking", None)
        credit_of: Dict[int, Any] = {}
        for seat, peer in pairs:
            w = self._dc_credit_word(peer, cons_off)
            if w is None and not (nb is not None and nb(peer)):
                self._dc_refuse(f"seat {seat} (rank {peer}): the consumed flag has no stream-ordered writer any more")
                return None
            credit_of[seat] = w
        self._dc_round(round_no, dev)
        dest = total[start: start + count]
        cur = torch.cuda.current_stream(dev) if cuda else None
        bufs: List[torch.Tensor] = []
        # pfchunk-1109: ONE pendfree ticket per chunk for everything the chunk's seats leave to the device (the landing buffers read by the adds on
        # cur AND the compact seats' ridx / n_dev read by the lands on the chain streams): 230v7xa measured +5.5 ms issue per 48-chunk pass for the
        # ticket per seat and buffer (an entry, a finalizer, an event and a full queue poll each). A slot part (oomfix-s2m) NEVER goes in: it stays.
        held: List[torch.Tensor] = []
        chain_streams: List[Any] = []
        slot_seats: List[int] = []
        queued = 0
        # formhp-landbook-1111 (v3): the chunk's landing bytes (one per dense seat, TWICE for a compact seat: the part AND the scattered whole) are booked at the
        # distributor ONCE, BEFORE the first landing allocates; the PendFree ticket of the chunk gives them back from the poll that drops its payload
        seat_bytes = {seat: count * H * pdt.itemsize * (2 if peer in self._compact else 1) for seat, peer in pairs}
        book = st["land"]
        need = sum(seat_bytes.values())
        book.chunk_begin(need)
        book_free = functools.partial(book.chunk_free, need)
        try:
            for seat, peer in pairs:
                base = g.host_part_slot(seat, slot) + self._home(seat)
                win, w_base = self._at(base)                                   # q16: this seat's inbox: the region in this card's memory, or the staged window
                ch = self._dc_chain(seat, dev)
                # review se5-fix-1108: a DENSE seat's land reads only the window (the peer's bytes) and writes a fresh buffer -- no dependency on the
                # compute stream (the old depends_on(compute) per chunk tied every seat's WAIT + CREDIT to the 5090's own backlog of the chunk and
                # to the other seats' previous chunk). A compact seat waits for the event of the put that produced its n_dev / ridx (below).
                out: List[Any] = []
                hrow = st["hdr_n"]
                if hrow < self.DC_HDR_ROWS:
                    st["hdr_n"] += 1
                else:
                    hrow = -1
                    st["hdr_unchecked"] += 1
                compact = peer in self._compact
                if seat not in st["slots"] and g.is_prefill_window(count, plan.n_chunks):   # a PREFILL window's chunk (the partial's dtype is the prefill's)
                    self._dc_slot_make(seat, compact, dev, ch.stream, pdt)
                key = (seq % SEQ_MODULUS, int(chunk_k), seat)
                ridx = n_dev = None
                ent = nd_ent = None
                if compact:
                    ent = self._compact_puts.pop(key, None)
                    nd_ent = getattr(self, "_compact_ndev", {}).pop(key, None)
                    if ent is None or nd_ent is None:
                        raise FormhpHeaderMismatch(f"collect_chunk (device, compact seat {seat}, rank {peer}): a compact partial for seq {seq} "
                                                   f"chunk {chunk_k} without a compact put of it")
                    ridx = ent[0]
                    n_dev, put_ev = nd_ent
                    if cuda:
                        if put_ev is not None:
                            ch.stream.wait_event(put_ev)
                        else:
                            ch.depends_on(cur)
                    held.extend((ridx, n_dev))   # pfchunk-1109: read by this seat's land (on the chain stream) only -- in the chunk's ticket below
                    if cuda:
                        chain_streams.append(ch.stream)

                def land(win=win, base=w_base, compact=compact, ridx=ridx, n_dev=n_dev, hrow=hrow, out=out, seat=seat, ch=ch):
                    _pf_line.side(layer, f"seen{chunk_k}<{seat}")
                    if hrow >= 0:
                        self._dc_header_out(win, base, st["hdr"][hrow], ch.stream)
                    rows = win[base + HEADER_BYTES: base + HEADER_BYTES + count * H * pdt.itemsize].view(pdt).view(count, H)

                    def whole():
                        # the WHOLE landing is the allocation of stage 1 (a compact seat's arange / where / zeros_like / ridx.to / n_dev.to allocate as well)
                        part = rows.to(dev, non_blocking=True) if rows.device != dev else rows.clone()
                        if compact:
                            valid = (torch.arange(count, device=dev, dtype=torch.int32) < n_dev.to(dev).view(1)).unsqueeze(1)
                            part = torch.where(valid, part, torch.zeros((), dtype=part.dtype, device=dev))
                            full = torch.zeros_like(part)
                            full.index_copy_(0, ridx.to(dev), part)
                            part = full
                        return part, False

                    def slot():
                        got = self._dc_slot_land(seat, rows, count, pdt, compact, ridx, n_dev, dev, ch.stream)
                        return None if got is None else (got, True)

                    # oomfix-1109 F4: the landing buffer is the allocation that killed 230v7x9 twice -- a failed allocation is retried in stages (interrupt the pass route
                    # from this chain stream, poll PendFree, empty_cache; then the seat's pre-booked landing slot, no allocation; then the original OOM) instead of ending the rank
                    # formhp-landbook-1111 (v3): the chunk's landing bytes are BOOKED once per chunk BEFORE the seat loop (chunk_begin) -- no booking per landing
                    out.append(_oomr.alloc_staged(whole, count * H * pdt.itemsize * (2 if compact else 1), "devcollect-land", dev, fallback_fn=slot))
                    _pf_line.side(layer, f"landed{chunk_k}<{seat}")

                w = credit_of[seat]
                # a route without a raw word (a V100 put ring) writes through _write_consumed with the CHAIN stream current: its route stream waits for it
                credit = (w, use) if w is not None else (lambda peer=peer: self._write_consumed(peer, cons_off, use, -1))
                ln = ch.link(_D.Word.of(win, g.host_part_arrive_flag(seat, slot)), use, land=land, credit=credit, peer=peer,
                             label=f"{layer}:{chunk_k}:{seat}")
                if ln is None and queued == 0:
                    # review se5-fix-1108: refused on the chunk's FIRST seat -- nothing of the chunk is queued: a named fallback, not a raise
                    if compact:
                        self._compact_puts[key] = ent
                        self._compact_ndev[key] = nd_ent
                    if hrow >= 0:
                        st["hdr_n"] -= 1
                    self._dc_refuse(f"the stream wait of seat {seat} was refused (layer {layer} chunk {chunk_k})")
                    book_free()   # formhp-landbook-1111: nothing of the chunk was queued -- the booking goes back
                    return None
                if ln is None:
                    raise FormhpTransportUnusable(f"FORMHP-SE5-DEVCOLLECT: the stream wait for seat {seat} was refused after {queued} seat(s) of "
                                                  f"layer {layer} chunk {chunk_k} were queued (the stream ops were available when the chunk "
                                                  f"began: a CUDA launch error) -- the chunk cannot fall back half queued")
                queued += 1
                st["slot_links"][(seat, slot)] = (round_no, layer, chunk_k, ln)   # formhp-xwincredit-1109: what a later put on this slot must order after
                st["links"].append((layer, chunk_k, seat, peer, ln, base, seq, count, compact, hrow, n_dev, pdt.itemsize))
                ch.handoff(cur)   # the compute stream adds this seat's buffer only after its link ran
                part, in_slot = out.pop()
                if in_slot:
                    slot_seats.append(seat)   # the slot stays: not held in pendfree; its event is re-recorded after the adds
                else:
                    held.append(part)   # oomfix-1109 F1: NOT part.record_stream(cur) -- held in the chunk's pendfree ticket (rows=0: see below)
                bufs.append(part)
            # formhp-pfseatdecouple-1111 (design (a)): every seat's link of THIS chunk is queued above (slot_links updated, handoff to cur done), so a
            # put of chunk_k+depth now orders via dc_order_after_read behind each seat's read of chunk_k -- no slot is overwritten before its seat read
            # it. Issue that put HERE, before the fixed-order sum is finalized below: a slow seat's partial (the V100) no longer holds the fast seats'
            # puts behind the collect's finalize. The sum order (the adds over seats) is unchanged. None = the caller puts separately (the old order).
            # INSIDE the try: a put that raises takes the same buffer cleanup as a mid-chunk abort (the except below), never a leak.
            if put_before_finalize is not None:
                _pbf_t0 = _pc()
                put_before_finalize()
                _pbf_ms = (_pc() - _pbf_t0) * 1000.0   # formhp-pfseatdecouple-1111 A2: the put's wall, taken back out of issue_ms below
        except BaseException:
            # pfchunk-1109: an exception / abort mid-chunk -- the chunk's buffers are still read by what is queued on cur AND on the chain streams of the
            # seats touched (a land queued, its handoff not yet): one ticket over all of them, released now (events recorded now: later than the old
            # per-buffer records, never earlier)
            tk_x = _dc_hold(held, ([cur] if cur is not None else []) + chain_streams, on_free=book_free) if held else None
            _pendfree.release(tk_x)
            if tk_x is None:
                book.defer_free(need)   # formhp-landbook-1111: no ticket owns the buffers (none made, or record_stream ran): torch parks their frees to the pass end -- the booking waits for the round's end
            raise
        # oomfix-1109 F1 + pfchunk-1109: ONE ticket for the chunk (every non-slot landing buffer; the compact seats' ridx / n_dev ride along: cur waited for
        # every seat's chain at its handoff, so an event of cur after the adds is behind the lands). review oomfix-1109: rows=0 (as pfhyb / v100_host) -- a
        # hold's rows only set PendFree.payload_b_per_row, the FEATURE-EFFECT pendfree physics of the PUT payload ((2*hidden+8*top_k) B/row)
        # formhp-landbook-1111 (v3): a slot part is pre-booked by its own entry and never in the ticket -- its bytes go back out of the chunk's booking now
        slot_b = sum(seat_bytes[sx] for sx in slot_seats)
        if slot_b:
            book.chunk_free(slot_b)
        free_cb = functools.partial(book.chunk_free, need - slot_b)
        tk = _dc_hold(held, cur, on_free=free_cb) if held else None   # all parts slots: nothing to hold
        if tk is None:
            book.defer_free(need - slot_b)   # no ticket (all slots / PENDFREE off / a capture / record_stream): torch parks the frees to the pass end -- the booking waits for the round's end
        held.clear()
        for part in bufs:
            dest.add_(part)
        bufs.clear()   # the ticket holds the last reference: the block goes back to its pool when cur passed the adds (poll), not at the pass's end
        ran = _pendfree.release(tk, poll="head")   # one event for the chunk, one head poll (not the whole queue)
        if tk is not None:
            st["pf_tickets"] += 1
            if ran == "head":
                st["pf_polls"] += 1   # review pfchunk-1109 H2: this release's own poll, not a delta of the global stats
        for seat in slot_seats:
            self._dc_slot_mark(st, seat, cur)   # oomfix-1109: the slot's last reader is queued on cur; the next landing in it waits for this event
        self.last_collect = None   # not measured on the host: the PFBAL price must not learn a 0 ms wait (it reads None as unmeasured)
        st["chunks"] += 1
        # formhp-pfseatdecouple-1111 A2: issue_ms is the collect's QUEUEING time; the put that ran inside (put_before_finalize) is not part of
        # it -- take its wall back out so SE5-DEVCOLLECT's dc_issue_ms stays the collect alone.
        ms = (_pc() - t0) * 1000.0 - _pbf_ms
        st["issue_ms"] += ms
        # review se5-fix-1108: NOT booked into pfpy here -- the worker books the whole collect_chunk call as coll_other (coll_other is not in
        # its _COLL_SUB), ex.pfpy is the worker's pf: booking it here too counted the issue time twice
        return total

    # -- nemochonk-1223 FORMHP-COLLECT-WINDOW: a prefill window's answers in calls for whole pieces of it (formhp_collect_window.py) -----------------------------------
    def _collect_window(self) -> Any:
        cw = self._cw
        if cw is None:
            from flliper.srt.layers.moe.formhp_collect_window import CollectWindow

            cw = self._cw = CollectWindow(self)
        return cw

    def collect_window_outlook(self, device: Optional[torch.device]) -> str:
        """One line for the boot: the library is loaded and does on this card what it must (its self-test), or why not. "" without a card (``None``: a CPU rank)."""
        return "" if device is None else self._collect_window().outlook(device)

    def collect_window_begin(self, round_no: int, plan: "FormhpChunkPlan", device: torch.device) -> bool:
        """Does prefill round ``round_no`` queue its answers with its requests? Asked before a request of the round goes out, answered once per round. True = the caller tells
        :meth:`collect_window_queue` behind every group of requests, orders a request into a used slot by :meth:`dc_order_after_read` and takes the answers in with
        :meth:`collect_window_add`; False = :meth:`collect_chunk`, chunk by chunk."""
        return self._collect_window().begin(round_no, plan, device)

    def collect_window_queue(self, round_no: int, layer: int, upto: int) -> None:
        """The requests of window (round, layer) up to chunk ``upto`` (excluded) are queued: queue what the card does with their answers."""
        self._cw.queue(layer, seq_of(round_no, layer, self.geometry.layers_per_round), self._use(round_no, layer, 0), upto)

    def collect_window_add(self, round_no: int, layer: int, total: torch.Tensor, chunk_k: int) -> None:
        """The answers of window (round, layer) up to chunk ``chunk_k`` (included) into ``total``, on the current stream."""
        self._cw.add(layer, seq_of(round_no, layer, self.geometry.layers_per_round), total, chunk_k)

    def collect_window_lead(self, round_no: int, layer: int, idle: Optional[Callable[[], Any]] = None) -> float:
        """Before the caller opens window (round, layer): wait until the partners answered the window before it (``idle`` = what else the thread may do meanwhile). Seconds waited; 0.0 for a
        round that collects chunk by chunk."""
        cw = self._cw
        if cw is None or not cw.on or cw.round != round_no:
            return 0.0
        s = cw.lead(layer, idle)
        self.stats["waited_s"] += s
        return s

    # -- nemochonk-1224 FORMHP-SEND-WINDOW (formhp_send_window): the requests of a range in one call --------------------------------------------
    def _send_window(self) -> Any:
        if self._sw is None:
            from flliper.srt.layers.moe.formhp_send_window import SendWindow

            self._sw = SendWindow(self)
        return self._sw

    def send_window_outlook(self, device: Optional[torch.device]) -> str:
        """The boot's line ("" off a card)."""
        return "" if device is None else self._send_window().outlook(device)

    def send_window_begin(self, round_no: int, plan: "FormhpChunkPlan", device: torch.device, streams: Dict[int, Any]) -> Optional[Any]:
        """Do the requests of prefill round ``round_no`` leave in calls for whole ranges? Asked with every window, answered once per round: the :class:`formhp_send_window.SendWindow` whose
        ``put`` takes every request the thread does not have to wait for, or None = :meth:`place_request_chunk`, one by one."""
        sw = self._send_window()
        return sw if sw.begin(round_no, plan, device, streams) else None

    def dc_link_of(self, peer: int, round_no: int, layer: int, j: int) -> Optional[Any]:
        """The event of ``peer``'s answer to chunk ``j`` of window (round, layer), for a caller that queues the wait itself; None = nobody queued that answer on the card, the host has it. Whether it
        has run already is not asked (:meth:`dc_order_after_read` does): a wait for an event that ran costs what the question does."""
        ent = self._dc()["slot_links"].get((self.geometry.seat_of(peer), int(j) % self.geometry.buffer_depth))
        self._xwc("checked")
        if ent is None or (ent[0], ent[1], ent[2]) != (round_no, layer, j) or ent[3].arrival is None:
            self._xwc("read_known")
            return None
        self._xwc("dev_ordered")
        if getattr(ent[3], "mode", "") != "window" and not self.partial_arrived(peer, round_no, layer, j):
            self._xwc("overwrites_prevented", 1, self.geometry.seat_of(peer))
        return ent[3].arrival

    # -- formhp-xwincredit-1109: the request-slot credit PER SEAT across what the card has only QUEUED ----------------------------------------
    # The old rule "chunk collected = its request slot is free" held while a collect BLOCKED until every seat's partial was in. Since DEVCOLLECT
    # (S-E5, 5b65b8be1) a collected chunk is only queued on the seat chains; the host puts on. The request-consumed word that guards a slot INSIDE
    # a window (``host_req_consumed_flag``, ONE word per slot -- formhp_lane.py:152 only shifts it by the lane base -- written by EVERY seat) says
    # "the FASTEST seat read it", never "the slowest did"; across the window boundary there was no credit at all for chunk < depth
    # (230v7x9, 09.11.: V100 rank 4 saw (seq+1, chunk 0) at round 50171 layer 15 chunk 4 -> the host overwrote the slot of the slowest
    # seat). A seat's partial of chunk j exists only after the seat READ request j (in order, so every earlier occupant too): the DEVCOLLECT link
    # of (seat, chunk j) waits for exactly that partial, and its arrival event is the evidence. The put stream of that seat waits for the event
    # ON THE CARD (no host spin, no poll, nothing per round beyond one dict store per link and one event wait per ordered put).
    XWC_KEYS = ("checked", "dev_ordered", "read_known", "host_checked", "overwrites_prevented")

    def _xwc(self, key: str, n: int = 1, seat: Optional[int] = None) -> None:
        x = self._dc()["xwc"]
        x[key] = x.get(key, 0) + n
        if seat is not None:
            h = x.setdefault("held", {})
            h[seat] = h.get(seat, 0) + n

    def xwc_note(self, key: str, n: int = 1) -> None:
        """A put that needed no device edge was released by the host-side evidence (``host_checked``: the seats' partials were in)."""
        self._xwc(key, n)

    def dc_slot_pending(self, peers: Sequence[int], round_no: int, layer: int, j: int) -> List[int]:
        """The ``peers`` whose DEVCOLLECT link of chunk ``j`` of window (round, layer) is queued and has not run yet on the card: they have not
        provably READ their request slot ``j % depth``. Empty = nothing to order (host-collected chunk, no link, or every link ran). Never blocks."""
        st = getattr(self, "_dc_state", None)
        if not st or not st["slot_links"]:
            return []
        g = self.geometry
        slot = int(j) % g.buffer_depth
        out: List[int] = []
        for p in peers:
            ent = st["slot_links"].get((g.seat_of(p), slot))
            if ent is None or (ent[0], ent[1], ent[2]) != (round_no, layer, j):
                continue
            ev = ent[3].arrival
            if ev is None or ev.query():
                continue
            out.append(p)
        return out

    def dc_window_pending(self, round_no: int, layer: int) -> bool:
        """Is any DEVCOLLECT link of window (round, layer) still to run on the card? (the window is collected on the host, not yet on the card)"""
        st = getattr(self, "_dc_state", None)
        if not st:
            return False
        for (_seat, _slot), (r, l, _k, ln) in st["slot_links"].items():
            if r == round_no and l == layer and ln.arrival is not None and not ln.arrival.query():
                return True
        return False

    def dc_order_after_read(self, peer: int, round_no: int, layer: int, j: int, *, stream: Any = None) -> bool:
        """The NEXT put on ``peer``'s request slot of chunk ``j`` (window (round, layer)) waits, on ``stream`` (None = the current one), for the
        card to have run the seat's DEVCOLLECT link of chunk ``j`` -- i.e. for the seat's partial of it, i.e. for its read. True = an edge was
        queued; False = nothing pending (the evidence is already in). ``overwrites_prevented`` counts the edges queued while the seat's
        arrival flag was not in at the host either: "slot unread when queued" -- in the blocking path the consumed-word spin may have delayed
        such a put anyway, so it is an upper bound of the overwrites the old rule allowed, not a count of proven ones."""
        st = getattr(self, "_dc_state", None)
        if not st or not st["slot_links"]:
            return False   # no device collect has run on this exchange: the host collect blocked on every seat, the old rule holds
        self._xwc("checked")
        if not self.dc_slot_pending((peer,), round_no, layer, j):
            self._xwc("read_known")
            return False
        g = self.geometry
        seat = g.seat_of(peer)
        ln = self._dc()["slot_links"][(seat, int(j) % g.buffer_depth)][3]
        ev = ln.arrival
        # a link of the window way: whether the seat's flag is in at the host as well is only counted, and asking costs a read of the card's memory per request
        unread = getattr(ln, "mode", "") != "window" and not self.partial_arrived(peer, round_no, layer, j)
        ev.wait(stream)
        self._xwc("dev_ordered")
        if unread:
            self._xwc("overwrites_prevented", 1, seat)
        return True

    def _dc_release_seat(self, peer: int) -> int:
        """formhp-xwincredit-1109 F-B: a DEAD seat's pending DEVCOLLECT waits are released NOW (the host writes the awaited words, as the round
        guard does at its next tick), so the card does not stay wedged behind them while the host raises FormhpPeerGone(<that rank>)."""
        st = getattr(self, "_dc_state", None)
        if not st or not st["chains"]:
            return 0
        try:
            ch = st["chains"].get(self.geometry.seat_of(peer))
            n = ch.release_pending(timeout_s=1.0) if ch is not None else 0
        except Exception:  # noqa: BLE001 -- the raise that follows is what matters; the round guard releases at its tick
            return 0
        if n:
            import logging

            logging.getLogger(__name__).warning("FORMHP-XWIN-CREDIT DEAD-SEAT rank=%d: %d pending DEVCOLLECT wait(s) of its chain released at once "
                                                "(FormhpPeerGone follows; formhp-xwincredit-1109 F-B)", peer, n)
        return n

    def _dc_release_all(self, why: str) -> int:
        """formhp-xwincredit-1109 A1 (review): before a FormhpPeerDeadline (a seat that is silent but alive on the detach board) leaves a spin, EVERY pending
        DEVCOLLECT wait of EVERY chain is released -- what ``devorder._Scan`` does at "silent" -- or the memop waits (no timeout) keep the compute stream
        and, with the credit edges, the put streams of the seats wedged behind them (230v7x9: pool_exit cudaDeviceSynchronize)."""
        st = getattr(self, "_dc_state", None)
        if not st or not st["chains"]:
            return 0
        n = 0
        try:
            for ch in list(st["chains"].values()):
                n += ch.release_pending(timeout_s=1.0)
        except Exception:  # noqa: BLE001 -- the deadline that follows is what matters; the round guard releases at its tick
            return n
        if n:
            import logging

            logging.getLogger(__name__).warning("FORMHP-XWIN-CREDIT DEADLINE-RELEASE: %d pending DEVCOLLECT wait(s) of %d chain(s) released before the "
                                                "deadline is raised (%s; formhp-xwincredit-1109 A1)", n, len(st["chains"]), why)
        return n

    def _seat_rank(self, seat: int) -> int:
        try:
            return int(self.geometry.seat_order[int(seat)])
        except Exception:  # noqa: BLE001
            return -1

    def _xwin_credit_line(self, round_no: Any) -> str:
        """The round's FORMHP-XWIN-CREDIT line (deltas since the last one; '' = nothing happened) and its FEATURE-EFFECT booking."""
        st = self._dc()
        x, seen = st["xwc"], st["xwc_seen"]
        d = {k: int(x.get(k, 0)) - int(seen.get(k, 0)) for k in self.XWC_KEYS}
        held = {s: n - int(seen.get("held", {}).get(s, 0)) for s, n in sorted(x.get("held", {}).items())}
        st["xwc_seen"] = {k: x.get(k, 0) for k in self.XWC_KEYS}
        st["xwc_seen"]["held"] = dict(x.get("held", {}))
        if not any(d.values()):
            return ""
        line = (f"FORMHP-XWIN-CREDIT rank={self.rank} round={round_no} checked={d['checked']} dev_ordered={d['dev_ordered']} "
                f"read_known={d['read_known']} host_checked={d['host_checked']} "
                f"held_by_seat={{{','.join(f'{s}/rank{self._seat_rank(s)}:{n}' for s, n in held.items() if n)}}} overwrites_prevented={d['overwrites_prevented']}")
        import logging

        logging.getLogger(__name__).info("%s (formhp-xwincredit-1109: a put on a request slot waits, on the card, for the seat's DEVCOLLECT link of the "
                                         "slot's last occupant = the seat's read of it; held_by_seat = seat/rank: puts held for that seat's unread slot; overwrites_prevented = edges "
                                         "queued while the seat's partial had not arrived at the host when the put was queued (slot unread at queue time -- the shared "
                                         "consumed word would not always have let such a put through, so this is an upper bound of the overwrites the old rule allowed))", line)
        try:
            from flliper.srt import formhp_xwin_credit_effect as _fx

            _fx.note_round(d, held)
        except Exception:  # noqa: BLE001 -- an instrument never breaks the round's end
            logging.getLogger(__name__).debug("xwin credit effect", exc_info=True)
        return line

    def devcollect_round_end(self) -> Optional[str]:
        """The round's end of the device collect: block on every seat's last event (a watchdog checks the peers' liveness and the deadline
        and releases the pending waits on a fault -> FormhpPeerGone / FormhpPeerDeadline), check the deferred headers, book the seats'
        arrivals ON THE CARD into pfcollect (mode=device) and return the round's FORMHP-SE5-DEVCOLLECT line (None = no device chunk)."""
        st = getattr(self, "_dc_state", None)
        if not st:
            return None
        if self._cw is not None and self._cw.on:
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                return None
            return self._cw.end()   # nemochonk-1223: the round queued whole windows
        if not st["links"]:
            g0 = st.pop("guard", None)   # a round whose chunks were all refused before queueing: its guard ends here
            if g0 is not None:
                g0.stop()
            fb = st["fallback_chunks"] - st.get("fb_seen", 0)
            st["fb_seen"] = st["fallback_chunks"]
            if not (st["on"] and fb > 0):
                return None
            # review se5-fix-1108: ON, but every chunk of this round took the host collect (SEAT-OFF / CHUNK-OFF) -- said per round, so a
            # boot A/B does not read a round without the line as "device collect ran"
            line = (f"FORMHP-SE5-DEVCOLLECT round=- chunks=0 links=0 modes=- issue_ms=0.0 end_wait_ms=0.0 hdr_unchecked=0 "
                    f"fallback_chunks={fb} fallback_total={st['fallback_chunks']} selftest={st['selftest'] or '-'}")
            import logging

            logging.getLogger(__name__).info("%s (every chunk of the round took the host collect; the reasons are the SEAT-OFF / CHUNK-OFF lines)",
                                             line)
            return line
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return None   # review se5-fix-1108: the hook runs every round now; never block / sync inside a decode graph capture
        from flliper.srt import formhp_devorder as _D

        _pc = time.perf_counter
        t0 = _pc()
        links = st["links"]
        st["links"] = []
        modes: Dict[str, int] = {}
        # review se5-fix-1108: ONE watch over all seat chains (they are coupled through the compute stream: chain by chain, a live seat
        # watched first blocked on what only the dead seat's release frees), with the fault the round guard found during the round
        guard = st.pop("guard", None)
        scan = guard.stop() if guard is not None else None
        chains = list(st["chains"].values())
        try:
            _D.watch_all(chains, live=self.liveness, deadline_s=silent_s(), scan=scan)
        except _D.DevOrderAbort as exc:
            self.stats["aborts"] += 1
            raise FormhpPeerGone(exc.peer if exc.peer is not None else -1, "arrival", exc.why, exc.waited_s) from None
        except _D.DevOrderTimeout as exc:
            self.stats["aborts"] += 1
            raise FormhpPeerDeadline(-1, "arrival", str(exc), PEER_DEADLINE_S) from None
        for ch in chains:
            for m, n in ch.modes.items():
                modes[m] = modes.get(m, 0) + n
            ch.modes = {}
        wait_ms = (_pc() - t0) * 1000.0
        t_card = _pc()                      # qwen-1226 (FORMHP-PASS-END): the last answer is in; from here on the card has the adds of this window left and nothing else
        # review pfchunk-1109 H1: the chunks' releases poll the queue head only -- one full poll per pass (inside it, not between RUNs) returns what
        # stands behind a pending head of another stream (O(Q) once; free when nothing is queued; never under a capture: returned above)
        _pendfree.poll_if_queued()
        # deferred header checks (the flag was in, the header was written before it: payload -> fence -> flag)
        from flliper.srt.layers.moe import formhp_prefill_compact as _pcm

        hdr = st["hdr"]
        ncomp = [ln[10] for ln in links if ln[8] and ln[9] >= 0]
        n_host = torch.cat([n.view(1).to("cpu") for n in ncomp]).tolist() if ncomp else []
        ci = 0
        # qwen-1226 (FORMHP-PASS-END): the headers of the whole answers in one look; where one is not right, all go through the loop, which says by name what is wrong
        ans = _pass_end.answers(links) if _pass_end.on() else None
        looked = ans is not None and _pass_end.heads_right(ans, hdr[: st["hdr_n"]].numpy(), self.geometry.stride_rows)
        for (layer, chunk_k, seat, peer, _ln, base, seq, count, compact, hrow, _nd, isz) in ([ln for ln in links if ln[8]] if looked else links):
            if hrow < 0:
                continue
            words = tuple(int(v) & 0xFFFFFFFF for v in hdr[hrow].tolist())
            where = f"collect_chunk (device, seat {seat}, rank {peer}, layer {layer})"
            if compact:
                try:
                    c, n, _hn = _pcm.check_words(words, seq=seq, chunk_k=chunk_k, dense_rows=count, where=where, stride=self.geometry.stride_rows)
                except _pcm.FormhpCompactError as exc:
                    raise FormhpHeaderMismatch(str(exc)) from None
                if int(n_host[ci]) != int(n):
                    raise FormhpHeaderMismatch(f"{where}: the seat answered {n} rows, the host sent {int(n_host[ci])} (seq {seq} chunk {chunk_k})")
                if self.compact_stats is not None:
                    self.compact_stats.note(seat, c, n, isz)
                ci += 1
            else:
                self._check_header(base, seq=seq, chunk_k=chunk_k, where=where, words=words)
        # the seats' arrivals on the card, per chunk relative to its first arrival (pfcollect mode=device: spin = 0, the host never waited)
        pcc = self.pfcollect
        t0ev = st["t0ev"]
        got = None
        if pcc is not None and t0ev is not None and ans is not None and all(ln.arrival is not None for ln in ans.link):
            got = _pass_end.arrivals(ans, [t0ev.elapsed_time(ln.arrival) for ln in ans.link])
            if got is not None:
                pcc.landed("device", got.pieces, got.spread_ms, got.last, got.first_not_seat0, seats=got.seats)
        if pcc is not None and t0ev is not None and got is None:
            per: Dict[Tuple[int, int], List[Tuple[int, float]]] = {}
            for (layer, chunk_k, seat, _p, ln, *_r) in links:
                if ln.arrival is not None:
                    per.setdefault((layer, chunk_k), []).append((seat, float(t0ev.elapsed_time(ln.arrival))))
            for _k, arr in per.items():
                a0 = min(a for _s, a in arr)
                order = [s for s, _a in arr]
                rel = [a - a0 for _s, a in arr]
                first = min(arr, key=lambda x: x[1])[0]
                last = max(arr, key=lambda x: x[1])[0]
                pcc.window("device", order, [0.0] * len(order), rel, [0.0] * len(order), first, last)
        st["rounds"] += 1
        fb = st["fallback_chunks"] - st.get("fb_seen", 0)   # review se5-fix-1108: this round's, not the process total
        st["fb_seen"] = st["fallback_chunks"]
        # oomfix-1109 F1: what the landing buffers still hold beyond their adds (the pendfree queue at the window entries of the pass), per row of the pass:
        # acceptance <= 0.04 MiB/row on a short-context pass of >= 2048 rows (before the fix: 0.918 -- every landing buffer parked until the pass's end)
        pf = getattr(_pendfree, "_PF", None)
        held_mib = (float(pf.pass_held_max()) / float(1 << 20)) if pf is not None else 0.0
        even = _pass_end.pass_rows(ans) if ans is not None else None
        if even is not None:
            pass_rows, n_chunks = even
        else:
            rows_of: Dict[int, Dict[int, int]] = {}
            for (lay, ck, *_r2) in links:
                rows_of.setdefault(lay, {})[ck] = _r2[5]   # links[i][7] = count
            pass_rows = max((sum(d.values()) for d in rows_of.values()), default=0)
            n_chunks = len({(a, b) for a, b, *_r in links})
        per_row = held_mib / pass_rows if pass_rows > 0 else 0.0
        # formhp-landbook-1111: the round's end is a safe point for the landing post -- the frees the poll returned lower it now, not at the next window
        lb = st["land"]
        lb.refresh()
        land_open_mib = lb.inflight_bytes / float(1 << 20)
        line = (f"FORMHP-SE5-DEVCOLLECT round={st['round']} chunks={n_chunks} links={len(links)} "
                f"modes={','.join(f'{k}:{v}' for k, v in sorted(modes.items()))} issue_ms={st['issue_ms']:.1f} end_wait_ms={wait_ms:.1f} "
                f"hdr_unchecked={st['hdr_unchecked']} fallback_chunks={fb} fallback_total={st['fallback_chunks']} selftest={st['selftest'] or '-'} "
                f"pendfree_held_max_mib={held_mib:.1f} per_row={per_row:.3f} pf_tickets={st['pf_tickets']} pf_polls={st['pf_polls']} "
                f"land_peak_mib={lb.peak_mib:.1f} land_open_mib={land_open_mib:.1f}")
        import logging

        logging.getLogger(__name__).info("%s (issue = host ms queueing the device collect; end_wait = the round's end blocked on the last "
                                         "seat events; the per-seat arrivals on the card are in pfcollect mode=device)", line)
        self._xwin_credit_line(st["round"])   # formhp-xwincredit-1109: what the slot credit did this round (own line; the DEVCOLLECT line stays as parsed)
        st["pass_end"] = (t_card, _pc(), wait_ms)
        return line

    def pass_end_said(self) -> str:
        """qwen-1226 (FORMHP-PASS-END): of the round that just ended, for FORMHP-PREFILLCLOCK: ``heads`` = what the host did with its answers behind the last one, ``wait`` = how long it had waited for that one
        (0.0: the card may have been through before), ``dry`` = since it was in, up to now: the card had this window's adds left and nothing else. "" = this round had no such end. Once a round."""
        st = getattr(self, "_dc_state", None)
        got = st.pop("pass_end", None) if st else None
        if got is None:
            return ""
        t_card, t_done, waited = got
        return f"heads:{(t_done - t_card) * 1000.0:.1f},wait:{waited:.1f},dry:{(time.perf_counter() - t_card) * 1000.0:.1f}"

    def _inbox_to_device(self, part: torch.Tensor, device: torch.device, tickets: Optional[List[Any]] = None) -> torch.Tensor:
        """A peer's partial from the host-staged inbox (pinned host memory) onto the accumulator's card.

        formhp-prefill2-1026: ``part.to(device)`` was a SYNCHRONOUS copy on the compute stream, i.e. it waited for EVERY
        kernel queued there first -- in a prefill window the whole cold-expert stream (H2D-bound, ~10 ms per layer
        measured on formb20) and the host tier -- before the peer's 21 MB even started, and the peer's slot stayed
        unconsumed that long. Now the copy runs on a dedicated inbox stream (allocated there, so no ordering against
        the compute stream's freed blocks is needed), the host waits only for THIS copy before the consumed flag, and
        the compute stream waits for it on the device before the accumulate. ``FLLIPER_FORMHP_INBOX_ASYNC=0`` = the
        old synchronous copy (A/B only).

        rsrest-1109: the device copy is held in :mod:`formhp_pendfree` (``tickets``: the caller releases them after the add that reads it), NOT ``record_stream``'d --
        under the pass pool's route torch 2.11 parks a record_stream'd free until the pass ends."""
        if device.type != "cuda" or not self._inbox_async() or not torch.cuda.is_available():
            return part.to(device)
        st = getattr(self, "_inbox_stream", None)
        if st is None:
            st = self._inbox_stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(st):
            dev = torch.empty(part.shape, dtype=part.dtype, device=device)
            dev.copy_(part, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(st)
        ev.synchronize()  # only this copy: the slot may be handed back to the peer right after
        cur = torch.cuda.current_stream(device)
        cur.wait_event(ev)
        _dc_hold_consumed([dev], cur, tickets)
        self.stats["inbox_async"] = self.stats.get("inbox_async", 0) + 1
        return dev

    def _inbox_async(self) -> bool:
        v = getattr(self, "_inbox_async_on", None)
        if v is None:
            try:
                from flliper.srt.environ import envs

                v = bool(envs.FLLIPER_FORMHP_INBOX_ASYNC.get())
            except Exception:  # noqa: BLE001 -- an unreadable knob keeps the new default
                v = True
            self._inbox_async_on = v
        return v

    @staticmethod
    def _slice_of(plan: FormhpChunkPlan, k: int) -> Tuple[int, int]:
        start = sum(plan.counts[:k])
        return start, plan.counts[k]

    def _arrived(self, base: int, use: int, seq: int, chunk_k: int, flag_off: int) -> bool:
        if self._mode == "put":
            # Out-of-band flag: the per-slot use counter, serial compare.
            return seq_not_older(self._read_u32(flag_off), use)
        # in_band_flag: the header words ARE the flag.
        h_seq, h_chunk, _, _ = self._read_header(base)
        return h_seq == seq and h_chunk == chunk_k

    def _collect_collective(self, host_partial: torch.Tensor) -> torch.Tensor:
        t = self.transport
        if hasattr(t, "reduce"):
            total = t.reduce(host_partial, self.geometry.host_rank)
            return total
        return t.all_reduce(host_partial)

    # -- peer side ---------------------------------------------------------------
    def await_request(self, round_no: int, layer: int, chunk_k: int,
                      *, deadline_s: float = PEER_DEADLINE_S) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Wait for request chunk ``chunk_k`` of (round, layer) and return
        ``(h, ids, weights, n_chunks)``. Stale flags are rejected, not read:
        a flag older than the expected use counter does not end the spin."""
        g = self.geometry
        seq = seq_of(round_no, layer, g.layers_per_round)
        slot = chunk_k % g.buffer_depth
        use = self._use(round_no, layer, chunk_k)
        hdr = None
        if self._mode == "collective":
            buf = torch.zeros(g.req_chunk_bytes, dtype=torch.uint8)
            self.transport.broadcast(buf, g.host_rank)
            self.window[g.peer_req_slot(0) : g.peer_req_slot(0) + g.req_chunk_bytes] = buf
            base = g.peer_req_slot(0)
        else:
            base = g.peer_req_slot(slot)
            pf = self.pfpy
            t0 = time.perf_counter() if pf is not None else 0.0
            if self._mode == "put":
                hdr = self._spin_flag(
                    g.peer_req_arrive_flag(slot), use, counterparty=g.host_rank, kind="arrival",
                    expectation=f"use >= {use} on request slot {slot} (seq {seq} chunk {chunk_k})",
                    deadline_s=deadline_s, hdr_base=base if self._glue_on() else None,
                )
            else:
                self._spin(
                    lambda: self._header_matches(base, seq, chunk_k),
                    counterparty=g.host_rank, kind="arrival",
                    expectation=f"in-band header seq {seq} chunk {chunk_k}",
                    deadline_s=deadline_s,
                )
            if pf is not None:
                pf.add("await_spin", (time.perf_counter() - t0) * 1000.0)
        pf = self.pfpy
        t1 = time.perf_counter() if pf is not None else 0.0
        self.request_dense_rows = None
        if layer == 0 and chunk_k == 0 and self._mode == "put":
            hdr = self._read_header(base) if hdr is None else hdr       # (read once: the checks below take the same words)
            if self.sits_out_header(hdr, seq):
                raise FormhpSitsOut(f"round {round_no}: the host runs it without rank {self.rank}")
        if self.request_compact and self._mode == "put":
            if hdr is None:   # LA12g A1 (review LA12B5f'): FLLIPER_FORMHP_PF_GLUE off -> the flag wait returned no header; read it ONCE here, the dense check below reuses the words
                hdr = self._read_header(base)
            got = self._take_compact_request(base, hdr, seq, chunk_k, use, slot)
            if got is not None:
                return got
        h_rows, h_n = self._check_header_full(base, seq=seq, chunk_k=chunk_k, where="await_request", words=hdr)
        t2 = time.perf_counter() if pf is not None else 0.0
        h, ids, w = self._unpack(base, h_rows)
        t3 = time.perf_counter() if pf is not None else 0.0
        if self._mode in ("put", "in_band_flag"):
            self._request_read(slot, use)
        if pf is not None:
            t4 = time.perf_counter()
            pf.add("await_hdr", (t2 - t1) * 1000.0)
            pf.add("unpack", (t3 - t2) * 1000.0)
            pf.add("await_flag", (t4 - t3) * 1000.0)
        return h, ids, w, h_n

    def _take_compact_request(self, base: int, words: Optional[Tuple[int, int, int, int]], seq: int, chunk_k: int, use: int, slot: int
                              ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]]:
        """formhp-einecode LA12f: a COMPACT request on the rank path (the flag is in, ``words`` = the header the flag wait read, None = read it here): ``(h, ids, w, n_chunks)`` of the
        n hit rows (n may be 0), the chunk's dense rows in ``request_dense_rows``, the consumed flag back as ``await_request`` does; None = the header is dense (the caller checks it as ever).
        Every violation of the compact form is a named FormhpHeaderMismatch (never a misread)."""
        from flliper.srt.layers.moe import formhp_prefill_compact as _pcm

        g = self.geometry
        if words is None:
            words = self._read_header(base)
        if _pcm.decode_rows(words[3]) is None:
            return None
        try:
            c, n, n_chunks = _pcm.check_words(words, seq=seq, chunk_k=chunk_k, dense_rows=None, where="await_request (compact)", stride=g.stride_rows)
        except _pcm.FormhpCompactError as exc:
            raise FormhpHeaderMismatch(str(exc)) from None
        h, ids, w = self._unpack(base, n)
        self._request_read(slot, use)
        self.request_dense_rows = int(c)
        return h, ids, w, n_chunks

    def _header_matches(self, base: int, seq: int, chunk_k: int) -> bool:
        h_seq, h_chunk, _, _ = self._read_header(base)
        return h_seq == seq and h_chunk == chunk_k

    def send_partial(self, partial: torch.Tensor, round_no: int, layer: int, chunk_k: int,
                     n_chunks: int, *, deadline_s: float = PEER_DEADLINE_S) -> None:
        """Put the fp32 partial rows into the host's inbox slot for THIS peer
        and flag them. Returns None: a peer has no use for the total."""
        g = self.geometry
        if partial.dtype != torch.float32:
            raise FormhpShapeMismatch(
                f"partial must be fp32 (spec 3.1: weighted per-row sums go "
                f"back in fp32), got {partial.dtype}."
            )
        if partial.dim() != 2 or partial.shape[1] != g.hidden_size:
            raise FormhpShapeMismatch(
                f"partial must be (rows, {g.hidden_size}), got {tuple(partial.shape)}."
            )
        seq = seq_of(round_no, layer, g.layers_per_round)
        if self._mode == "collective":
            t = self.transport
            if hasattr(t, "reduce"):
                t.reduce(partial, g.host_rank)
            else:
                t.all_reduce(partial)
            return
        slot = chunk_k % g.buffer_depth
        use = self._use(round_no, layer, chunk_k)
        pf = self.pfpy
        t0 = time.perf_counter() if pf is not None else 0.0
        if self.pull and g.is_prefill_window(int(partial.shape[0]), n_chunks):
            self._send_partial_pull(partial, round_no, layer, chunk_k, n_chunks, seq, slot, use, deadline_s, t0)
            return
        if chunk_k >= g.buffer_depth:
            self._spin_flag(
                g.peer_part_consumed_flag(slot), use - 1, counterparty=g.host_rank, kind="credit",
                expectation=f"consumed use >= {use - 1} on partial slot {slot}",
                deadline_s=deadline_s,
            )
        elif self.xwin_credit and self._mode == "put" and g.is_prefill_window(int(partial.shape[0]), n_chunks):
            # formhp-pfpipe-1027 XWIN-CREDIT: the slot's previous partial was this peer's chunk of the PREVIOUS window of the same
            # round -- the host may have put this request before it collected that one (the wavefront's early puts); wait for
            # its consumed flag. Only that case: an older write (another round, a decode window between) was consumed before
            # this window's requests could exist, and an old use would be ambiguous across the counter wrap.
            prev = self._last_part.get(slot)
            if prev is not None and prev[0] == round_no and prev[1] == layer - 1:
                self._spin_flag(
                    g.peer_part_consumed_flag(slot), prev[2], counterparty=g.host_rank, kind="credit",
                    expectation=f"consumed use >= {prev[2]} on partial slot {slot} (previous window's chunk)",
                    deadline_s=deadline_s,
                )
                self.stats["xwin_credit"] = self.stats.get("xwin_credit", 0) + 1
        t1 = time.perf_counter() if pf is not None else 0.0
        pdt = g.partial_dtype(int(partial.shape[0]), n_chunks)
        seat = g.seat_of(self.rank)
        if (self._mode == "put" and self._glue_on() and getattr(self.transport, "put_parts_flag", False)):
            # formhp-pfglue-1028: header + partial straight from the tensor into the host's inbox slot, fence + arrival flag
            # behind it -- ONE C++ call (was torch.cat of header + partial, a put and a flag put: three calls and a copy)
            body = (partial if pdt == torch.float32 else partial.to(pdt)).contiguous()
            t2 = time.perf_counter() if pf is not None else 0.0
            aside = self._aside(body, partial, n_chunks)
            with (torch.cuda.stream(aside) if aside is not None else contextlib.nullcontext()):
                began = self._aside_mark(aside)
                sent = self.transport.put_parts(g.host_rank, g.host_part_slot(seat, slot),
                                                (seq, chunk_k, n_chunks, int(partial.shape[0])), (body,),
                                                flag=(g.host_part_arrive_flag(seat, slot), use))
                if began is not None:
                    self.aside_spans.append((began, self._aside_mark(aside)))
            if aside is not None:
                _pendfree.release(_dc_hold([body], aside), poll="head")   # the copy reads it later than the card's own work goes on
                self.stats["sent_aside"] = self.stats.get("sent_aside", 0) + 1
            if sent:
                self._last_part[slot] = (int(round_no), int(layer), int(use))
                if pf is not None:
                    t3 = time.perf_counter()
                    pf.add("send_credit", (t1 - t0) * 1000.0)
                    pf.add("send_pack", (t2 - t1) * 1000.0)
                    pf.add("send_xfer", (t3 - t2) * 1000.0)
                    pf.note_cpp("send")
                return
        payload = self._pack(seq, chunk_k, n_chunks, (partial if pdt == torch.float32 else partial.to(pdt),))
        t2 = time.perf_counter() if pf is not None else 0.0
        self._last_part[slot] = (int(round_no), int(layer), int(use))
        self._put_payload(g.host_rank, payload, g.host_part_slot(seat, slot))
        t3 = time.perf_counter() if pf is not None else 0.0
        if self._mode == "put":
            self._write_flag(g.host_rank, g.host_part_arrive_flag(seat, slot), use)
        if pf is not None:
            t4 = time.perf_counter()
            pf.add("send_credit", (t1 - t0) * 1000.0)
            pf.add("send_pack", (t2 - t1) * 1000.0)
            pf.add("send_xfer", (t3 - t2) * 1000.0)
            pf.add("send_flag", (t4 - t3) * 1000.0)

    def _aside(self, body: torch.Tensor, partial: torch.Tensor, n_chunks: int) -> Any:
        """qwen-uebertrag-1223 (FORMHP-PFSEND-ASIDE): the stream a partner card's answer in a prompt's window leaves on. Behind the card's own work its 10 MB held the compute stream for ~0.65 ms a
        sub-chunk: 214 - 267 ms of a wide pass in which a 3080 multiplied nothing (run 9, 23.12.). A stream of its own waits for the answer and copies it while the next sub-chunk is computed;
        payload, fence and flag stay in their order on it. None = the compute stream, as before: a decode window, no card, the switch (FLLIPER_FORMHP_PFSEND_ASIDE=0, also in the switch file), or
        a ``body`` that is the caller's own buffer (the next sub-chunk may write it)."""
        if not body.is_cuda or not self.geometry.is_prefill_window(int(body.shape[0]), n_chunks) or body.data_ptr() == partial.data_ptr():
            return None
        try:
            from flliper.srt.environ import envs

            if not bool(envs.FLLIPER_FORMHP_PFSEND_ASIDE.get()):
                return None
        except Exception:  # noqa: BLE001 -- a bare unit context: the default
            pass
        from flliper.srt import formhp_devorder as _D

        st = _D.named_stream(body.device, "pfsend_aside")
        st.wait_stream(torch.cuda.current_stream(body.device))
        return st

    def _aside_mark(self, stream: Any) -> Any:
        """A point in time on the answers' own stream, for FORMHP-PEER-PFTIME (``aside_spans`` is its list while a pass is clocked); None = nobody reads it."""
        if stream is None or self.aside_spans is None:
            return None
        if len(self.aside_spans) >= 4096:         # a pass whose clock was never read
            self.aside_spans = None
            return None
        ev = torch.cuda.Event(enable_timing=True)
        ev.record(stream)
        return ev

    def _send_partial_pull(self, partial: torch.Tensor, round_no: int, layer: int, chunk_k: int, n_chunks: int, seq: int,
                           slot: int, use: int, deadline_s: float, t0: float) -> None:
        """formhp-pfbal-1026 (R1): the partial goes into THIS peer's own out-slot (a VRAM-local copy, no PCIe), then the arrival
        flag into the host's window behind it (the flag's stream waits for the copy). The host reads the slot over BAR1 and
        hands it back through ``peer_out_consumed_flag`` -- the credit of chunk ``chunk_k + pull_depth``."""
        g = self.geometry
        pf = self.pfpy
        P = g.pull_depth
        ps = chunk_k % P
        puse = self._pull_use(round_no, layer, chunk_k)
        if chunk_k >= P:
            self._spin_flag(
                g.peer_out_consumed_flag(ps), (puse - 1) % SEQ_MODULUS, counterparty=g.host_rank,
                kind="credit", expectation=f"pulled use >= {puse - 1} on out-slot {ps}", deadline_s=deadline_s,
            )
        t1 = time.perf_counter() if pf is not None else 0.0
        pdt = g.partial_dtype(int(partial.shape[0]), n_chunks)
        payload = self._pack(seq, chunk_k, n_chunks, (partial if pdt == torch.float32 else partial.to(pdt),))
        t2 = time.perf_counter() if pf is not None else 0.0
        off = g.peer_out_slot(ps)
        dst = self.window[off: off + payload.numel()]
        _fresh.answer(self.window[off + HEADER_BYTES: off + g.pull_slot_bytes])           # FORMHP-FRESH-FILL: nothing unless the switch is on
        dst.copy_(payload.to(dst.device, non_blocking=True) if payload.device != dst.device else payload, non_blocking=True)
        self._order_flag_after_current(g.host_rank)
        t3 = time.perf_counter() if pf is not None else 0.0
        seat = g.seat_of(self.rank)
        self._write_flag(g.host_rank, g.host_part_arrive_flag(seat, slot), use)
        if pf is not None:
            t4 = time.perf_counter()
            pf.add("send_credit", (t1 - t0) * 1000.0)
            pf.add("send_pack", (t2 - t1) * 1000.0)
            pf.add("send_xfer", (t3 - t2) * 1000.0)
            pf.add("send_flag", (t4 - t3) * 1000.0)

