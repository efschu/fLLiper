# SPDX-License-Identifier: Apache-2.0
"""formhp-pfcompact-1106 FORMHP-PFCOMPACT: per-seat ROW COMPACTION of a Form B prefill window.

Today the host puts the WHOLE prefill chunk ``[header | h bf16 rows x 2560 | ids rows x 10 | w rows x 10]`` into every prefill
seat's request slot (~10.6 MB per 2048-row chunk, ~50 MB per layer at 14k rows). A seat that holds the COLDEST experts of a layer
(the V100 at Gen3 x4, ~3.3 GB/s) needs only the few rows whose top-k hit one of ITS experts -- the rest of the chunk crosses its
link for nothing (~15 ms per layer). A compact seat gets only those rows, and its partial comes back with only those rows:

  request slot of a COMPACT seat (same slot, same offsets as a dense one -- the slot layout does not change, n <= c <= stride):
      [ seq | chunk | n_chunks | ROWS ]  [ h  n x H bf16 ]  [ ids  n x K i32 ]  [ w  n x K f32 ]
      ROWS = COMPACT_BIT | c << 16 | n      (c = the chunk's DENSE rows, n = its compact rows, 0 <= n <= c)
  the rows are the chunk's hit rows in ASCENDING row order (``ridx = argsort(~hit, stable)``, the first n entries).
  partial slot of a compact seat:  [ seq | chunk | n_chunks | ROWS ]  [ partial  n x H  in partial_dtype(c, n_chunks) ]

A dense header has ROWS = c with 1 <= c <= stride < 2**15, so bit 31 can never be set by a dense header: a peer that does not speak
the compact form refuses such a header by name (``rows`` out of range), it never misreads it.

Why the slot stays byte-identical in its layout: the compact payload is the dense payload of n rows; the dense rows c ride in the
header word, so both sides still derive ``partial_dtype(c, n_chunks)`` and the plan checks from the dense numbers. Geometry, window
sizes, offsets, the captured decode kernels: unchanged (N=2 and N=4 layouts are the same bytes). Decode windows stay dense.

No host sync on the CUDA path: ``hit`` (index_select + eq + any), ``ridx`` (one stable sort) and ``n`` (a device scalar) are device
work; :func:`launch_compact_put` is ONE Triton launch (grid = c programs, program p < n copies row ridx[p]; program 0 writes the
header with n read from device memory) that stores straight into the seat's window through its device pointer (the V100's BAR1
aperture registered as IO memory, ``PeerBar1Mapping.graph_window_ptr`` / a pinned host window): only the n hit rows cross the link.
Each program reads its last stored word back (``readback``, the FORMHP-PEER-ORDER rule for an UNPROBED edge: a read does not pass
the posted writes before it) -- at kernel end every byte has landed, the arrival flag behind it on the stream cannot overtake.

The host scatters a compact partial DENSE-EQUIVALENTLY: ``full = zeros(c, H, pdt); full[ridx[:n]] = part; total += full`` -- the
very operation of the dense collect (``total += part_dense``, the peer's dense partial is +0.0 on every row without a hit on its
experts), so the sum stays in the same seat order with the same values: bit-identical, signed zeros included.

The pattern is EP dispatch / combine (DeepEP ``intranode::dispatch`` / ``combine``, pplx-kernels ``AllToAll.dispatch/combine``,
vLLM ``FusedMoEPrepareAndFinalize``): send each expert owner only the tokens routed to it with a per-token source index, combine
by that index. Taken over: the token-major packed send buffer with a device-side count and the index-based combine. Not taken
over: their NVSHMEM / IBGDA transport and per-expert bucketing (Form B's seat is one process with its own grouped expert pass; the
transport is the existing BAR1 window + flag) -- see the report table.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-PFCOMPACT"
COMPACT_BIT = 1 << 31
DENSE_SHIFT = 16
N_MASK = (1 << DENSE_SHIFT) - 1
#: the dense rows ride in 15 bits of the header word (bit 31 = compact): the slot stride must stay below this
MAX_DENSE_ROWS = (1 << 15) - 1
#: ``FLLIPER_FORMHP_PF_COMPACT``: auto (default: every seat whose card says prefill_rows=compact, or -- when the card names none --
#: whose measured link is below SLOW_LINK_GBS) | off | a comma list of seat numbers (only those)
ENV = "FLLIPER_FORMHP_PF_COMPACT"
SLOW_LINK_GBS = 6.0
#: FORMHP-PFCOMPACT effect line at most every this many seconds (the feature logs its own effect)
LOG_EVERY_S = 30.0


class FormhpCompactError(RuntimeError):
    """A compact-row protocol violation, named."""


# ---------------------------------------------------------------------------------------------------------------------------------
# the header word
# ---------------------------------------------------------------------------------------------------------------------------------
def encode_rows(dense_rows: int, n: int) -> int:
    c, n = int(dense_rows), int(n)
    if not 1 <= c <= MAX_DENSE_ROWS:
        raise FormhpCompactError(f"{MARK}: dense rows {c} outside 1..{MAX_DENSE_ROWS}")
    if not 0 <= n <= c:
        raise FormhpCompactError(f"{MARK}: compact rows {n} outside 0..{c}")
    return COMPACT_BIT | (c << DENSE_SHIFT) | n


def decode_rows(word: int) -> Optional[Tuple[int, int]]:
    """``(dense rows c, compact rows n)`` of a compact ROWS word, None for a dense one."""
    w = int(word) % (1 << 32)
    if not w & COMPACT_BIT:
        return None
    return (w >> DENSE_SHIFT) & MAX_DENSE_ROWS, w & N_MASK


def check_words(words: Sequence[int], *, seq: int, chunk_k: int, dense_rows: Optional[int], where: str,
                stride: int) -> Tuple[int, int, int]:
    """``(c, n, n_chunks)`` of a compact header ``words = (seq, chunk, n_chunks, ROWS)``; every violation raises by name."""
    h_seq, h_chunk, h_n, h_rows = (int(x) % (1 << 32) for x in words)
    if h_seq != seq % (1 << 32):
        raise FormhpCompactError(f"{where}: woke on a header with seq {h_seq}, expected {seq % (1 << 32)} (a stale landing)")
    if h_chunk != chunk_k:
        raise FormhpCompactError(f"{where}: header chunk {h_chunk}, expected {chunk_k} (seq {seq})")
    dec = decode_rows(h_rows)
    if dec is None:
        raise FormhpCompactError(f"{where}: a DENSE header (rows {h_rows}) where the compact form was agreed (seq {seq}, chunk "
                                 f"{chunk_k}): host and seat disagree on prefill_rows")
    c, n = dec
    if not 1 <= c <= stride or n > c:
        raise FormhpCompactError(f"{where}: compact header dense rows {c} / rows {n} outside 1..{stride} / 0..{c} (seq {seq}, chunk "
                                 f"{chunk_k})")
    if dense_rows is not None and c != int(dense_rows):
        raise FormhpCompactError(f"{where}: compact header says {c} dense rows, the plan says {dense_rows} (seq {seq}, chunk {chunk_k})")
    return c, n, h_n


# ---------------------------------------------------------------------------------------------------------------------------------
# device arithmetic (no host sync)
# ---------------------------------------------------------------------------------------------------------------------------------
def rows_hit(tier_row: torch.Tensor, ids: torch.Tensor, code: int) -> torch.Tensor:
    """bool ``(rows,)``: the row has at least one top-k id whose expert sits on tier ``code`` in this layer (``tier_row`` = the
    layer's ``tier_of`` row, u8 [E]). Ids < 0 (masked verify rows) and ids >= E hit nothing (the classify names the latter)."""
    E = int(tier_row.numel())
    valid = (ids >= 0) & (ids < E)
    t = tier_row.index_select(0, ids.clamp(0, E - 1).reshape(-1).long()).view(ids.shape)
    return ((t == int(code)) & valid).any(dim=1)


def compact_plan(hit: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(ridx int64 (c,), n int32 (1,))``: ``ridx[:n]`` = the hit rows in ascending order (one stable sort, deterministic),
    the tail the other rows; ``n`` the hit count as a device scalar."""
    ridx = torch.argsort((~hit).to(torch.uint8), stable=True)
    n = hit.to(torch.int32).sum(dim=0, keepdim=True, dtype=torch.int32)
    return ridx, n


def pack_reference(words: Sequence[int], h: torch.Tensor, ids: torch.Tensor, w: torch.Tensor, ridx: torch.Tensor, n: int
                   ) -> torch.Tensor:
    """The compact request payload as bytes (the torch form; the kernel writes the same bytes): header + the first ``n`` rows of
    ``ridx`` from h / ids / w. ``words[3]`` must already be the compact ROWS word."""
    import struct

    hb = torch.frombuffer(bytearray(struct.pack("<4I", *[int(x) % (1 << 32) for x in words])), dtype=torch.uint8).to(h.device)
    sel = ridx[: int(n)]
    parts = [hb]
    for t in (h, ids, w):
        parts.append(t.index_select(0, sel).contiguous().view(torch.uint8).reshape(-1))
    return torch.cat(parts)


def scatter_dense(part: torch.Tensor, ridx: torch.Tensor, n: int, dense_rows: int) -> torch.Tensor:
    """The dense-equivalent partial ``(c, H)`` of a compact one ``(n, H)``: zeros, the n rows at ``ridx[:n]`` (unique indices:
    deterministic). ``total += scatter_dense(...)`` is the dense collect's ``total += part`` bit for bit."""
    full = torch.zeros((int(dense_rows), int(part.shape[1])), dtype=part.dtype, device=part.device)
    if int(n):
        full.index_copy_(0, ridx[: int(n)].to(part.device), part)
    return full


# ---------------------------------------------------------------------------------------------------------------------------------
# the put kernel (Triton; lazy so a CPU import needs no triton)
# ---------------------------------------------------------------------------------------------------------------------------------
_KERNEL = None
_KERNEL_LOCK = threading.Lock()

#: formhp-compactkernel-1110: launch failures (a TypeError out of triton's launcher, a driver error) before the kernel is switched off for the process
COMPACT_KERNEL_MAX_FAILS = 3
KERNEL_FAIL: Dict[str, int] = {"n": 0}


class CompactKernelFailed(FormhpCompactError):
    """The put kernel could not be LAUNCHED (nothing ran): the caller sends this chunk the host-read way."""


def kernel_off() -> bool:
    """True once the kernel failed to launch COMPACT_KERNEL_MAX_FAILS times in this process: every compact put then takes the sync path (named in the line)."""
    return int(KERNEL_FAIL["n"]) >= COMPACT_KERNEL_MAX_FAILS


def _kernel():
    global _KERNEL
    if _KERNEL is not None:
        return _KERNEL
    with _KERNEL_LOCK:   # two threads building the nested JIT function at once left two kernel objects (formhp-compactkernel-1110)
        if _KERNEL is not None:
            return _KERNEL
        return _build_kernel()


def _build_kernel():
    global _KERNEL
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=["c", "w0", "w1", "w2"])
    def _compact_put_kernel(
        dst16,  # i16 view of the request slot (from its first byte)
        dst32,  # i32 view of the same slot
        h16,  # i16 [c, H] (the bf16 rows' bits)
        ids32,  # i32 [c, K]
        w32,  # i32 [c, K] (the fp32 weights' bits)
        ridx,  # i64 [c]: compact position p -> source row
        n_ptr,  # i32 [1]: the compact rows n
        scratch,  # i32 [c]: read-back sink (keeps the read-back loads alive)
        c,
        w0,  # header words 0..2 (seq, chunk, n_chunks) as signed i32
        w1,
        w2,
        H: tl.constexpr,
        K: tl.constexpr,
        BH: tl.constexpr,
        BK: tl.constexpr,
        READBACK: tl.constexpr,
    ):
        p = tl.program_id(0)
        n = tl.load(n_ptr)
        if p == 0:
            # ROWS = COMPACT_BIT | c << 16 | n as a signed i32 (x >= 0 and x < 2**31, x + INT_MIN sets bit 31 without overflow)
            x = n + c * 65536
            tl.store(dst32 + 0, w0)
            tl.store(dst32 + 1, w1)
            tl.store(dst32 + 2, w2)
            tl.store(dst32 + 3, x + (-2147483648))
            if READBACK:
                tl.store(scratch + 0, tl.load(dst32 + 3, volatile=True))
        if p < n:
            src = tl.load(ridx + p)
            for j0 in tl.static_range(0, H, BH):
                j = j0 + tl.arange(0, BH)
                m = j < H
                v = tl.load(h16 + src * H + j, mask=m)
                tl.store(dst16 + 8 + p * H + j, v, mask=m)
            k = tl.arange(0, BK)
            mk = k < K
            ids_base = 4 + n * (H // 2)  # i32 index of the ids region: byte 16 + n * 2H
            w_base = ids_base + n * K
            tl.store(dst32 + ids_base + p * K + k, tl.load(ids32 + src * K + k, mask=mk), mask=mk)
            tl.store(dst32 + w_base + p * K + k, tl.load(w32 + src * K + k, mask=mk), mask=mk)
            if READBACK:
                tl.store(scratch + p, tl.load(dst32 + w_base + p * K, volatile=True))

    _KERNEL = _compact_put_kernel
    return _KERNEL


def _i32(v: int) -> int:
    v = int(v) % (1 << 32)
    return v - (1 << 32) if v >= (1 << 31) else v


def launch_compact_put(slot: torch.Tensor, words3: Sequence[int], h: torch.Tensor, ids: torch.Tensor, w: torch.Tensor,
                       ridx: torch.Tensor, n: torch.Tensor, *, readback: bool = True, hidden_block: int = 1024) -> None:
    """ONE launch on the current stream: header (seq, chunk, n_chunks, ROWS with n from ``n``) + the n compact rows into ``slot``
    (a uint8 tensor over the seat's request slot, device-addressable). ``h`` bf16 / ``ids`` int32 / ``w`` fp32, contiguous.
    A launch failure (triton's launcher, the driver) raises :class:`CompactKernelFailed`: nothing ran, the caller sends the chunk the host-read way."""
    c, H = int(h.shape[0]), int(h.shape[1])
    K = int(ids.shape[1])
    if H % 2:
        raise FormhpCompactError(f"{MARK}: hidden {H} must be even (the ids region starts at an i32 boundary)")
    need = 16 + c * (2 * H + 8 * K)
    if slot.numel() < need or slot.dtype != torch.uint8:
        raise FormhpCompactError(f"{MARK}: slot of {slot.numel()} B ({slot.dtype}) cannot hold {c} rows ({need} B)")
    s = slot[: need - need % 4] if need % 4 else slot[:need]
    scratch = torch.empty(max(1, c), dtype=torch.int32, device=h.device)
    try:
        import triton

        _kernel()[(c,)](
            s.view(torch.int16), s.view(torch.int32), h.contiguous().view(torch.int16), ids.contiguous(),
            w.contiguous().view(torch.int32), ridx, n, scratch, c, _i32(words3[0]), _i32(words3[1]), _i32(words3[2]),
            H=H, K=K, BH=min(int(hidden_block), triton.next_power_of_2(H)), BK=triton.next_power_of_2(K), READBACK=bool(readback))
    except FormhpCompactError:
        raise
    except Exception as exc:  # noqa: BLE001 -- a launch failure is the caller's fallback, never a dead scheduler
        _note_kernel_failure(exc)
        raise CompactKernelFailed(f"{MARK}: the put kernel could not be launched ({type(exc).__name__}: {exc})") from exc


def _note_kernel_failure(exc: BaseException) -> None:
    """formhp-compactkernel-1110 (7xc4g 201757, scheduler dead: ``TypeError: function takes exactly 49 arguments (30 given)`` -- triton's launcher bound to this kernel expected 49 arguments
    where its 12 runtime + 5 constexpr parameters are called with 30: a launcher of ANOTHER kernel (a stale / shared cache entry or a racing compile)). The kernel object is dropped (the next
    put builds a fresh JIT function with its own device cache), the failure is counted and NAMED with what is needed to find the cause: the kernel's parameter count, the triton
    version, the cache dir. Never raises."""
    global _KERNEL
    try:
        KERNEL_FAIL["n"] = int(KERNEL_FAIL["n"]) + 1
        n = int(KERNEL_FAIL["n"])
        k, _KERNEL = _KERNEL, None
        info = ""
        try:
            import triton

            info = (f"triton {triton.__version__}, TRITON_CACHE_DIR={os.environ.get('TRITON_CACHE_DIR', '<default ~/.triton/cache>')}, "
                    f"kernel params {len(getattr(k, 'arg_names', ()) or ())} (12 runtime + 5 constexpr expected)")
        except Exception:  # noqa: BLE001
            pass
        logger.warning("%s put kernel launch FAILED (%s: %s) [%s]: this chunk goes the host-read way, the kernel is re-created; failure %d of %d, %s (%s)",
                       MARK, type(exc).__name__, exc, info, n, COMPACT_KERNEL_MAX_FAILS,
                       "KERNEL OFF for this process: every compact put takes the sync path" if kernel_off() else "kernel stays on", "formhp-compactkernel-1110")
    except Exception:  # noqa: BLE001 -- an instrument
        pass


# ---------------------------------------------------------------------------------------------------------------------------------
# a device-addressable view of a peer window
# ---------------------------------------------------------------------------------------------------------------------------------
class _CAI:
    def __init__(self, ptr: int, n: int):
        self.__cuda_array_interface__ = {"shape": (int(n),), "typestr": "|u1", "data": (int(ptr), False), "version": 3,
                                         "strides": None}


def device_window(ptr: int, nbytes: int, device: torch.device) -> torch.Tensor:
    """A uint8 CUDA tensor over a window torch does not own (BAR1 aperture registered as IO memory / pinned host memory)."""
    return torch.as_tensor(_CAI(ptr, nbytes), device=device)


# ---------------------------------------------------------------------------------------------------------------------------------
# the policy: which seats are compact
# ---------------------------------------------------------------------------------------------------------------------------------
def _card_rows(card: Any) -> str:
    v = str(getattr(card, "prefill_rows", "") or "").strip().lower()
    if v and v not in ("compact", "full"):
        raise FormhpCompactError(f"{MARK}: card {getattr(card, 'name', '?')} prefill_rows={v!r} is not compact / full")
    return v


def compact_seats(cards: Sequence[Any], env: Optional[Mapping[str, str]] = None) -> Tuple[int, ...]:
    """The seats whose prefill rows go compact. ``FLLIPER_FORMHP_PF_COMPACT`` = ``auto`` (default, the feature on): a card's
    ``prefill_rows`` decides (compact / full); a card that names none is compact when its measured link is known and below
    ``SLOW_LINK_GBS`` (the V100 at Gen3 x4, 3.3 GB/s; the 3080s and the x16 V100 stay full). ``off``: none. ``2,3``: exactly these."""
    seats = _env_seats(env)
    if seats is None:
        return tuple(s for s, card in enumerate(cards) if _auto_compact(card))
    bad = [s for s in seats if not 0 <= s < len(cards)]
    if bad:
        raise FormhpCompactError(f"{MARK}: {ENV} names seats {bad}, there are {len(cards)} partner seats")
    return seats


def _env_seats(env: Optional[Mapping[str, str]]) -> Optional[Tuple[int, ...]]:
    """None = auto; () = off; else the listed seats."""
    e = os.environ if env is None else env
    v = str(e.get(ENV, "auto") or "auto").strip().lower()
    if v in ("off", "0", "false", "no", "none"):
        return ()
    if v in ("auto", "on", "1", "true", "yes"):
        return None
    try:
        return tuple(sorted({int(x) for x in v.split(",") if x.strip()}))
    except ValueError:
        raise FormhpCompactError(f"{MARK}: {ENV}={v!r} is neither auto / off nor a comma list of seats") from None


def _auto_compact(card: Any) -> bool:
    rows = _card_rows(card)
    return rows == "compact" or (not rows and 0.0 < float(getattr(card, "link_gbs", 0.0) or 0.0) < SLOW_LINK_GBS)


def seat_prefill_rows(seat: int, card: Any, env: Optional[Mapping[str, str]] = None) -> str:
    """``"compact"`` / ``"full"`` of ONE seat -- the value the host puts into an external partner's handshake (``prefill_rows``):
    the same rule as :func:`compact_seats`, and only for a seat that takes prefill rows (``PeerCard.prefill``)."""
    if not bool(getattr(card, "prefill", True)):
        return "full"
    seats = _env_seats(env)
    on = _auto_compact(card) if seats is None else int(seat) in seats
    return "compact" if on else "full"


#: ``FLLIPER_FORMHP_PEER_COMPACT`` (default ON, formhp-einecode LA12f): the PEER side of the compact form on the rank path -- a peer whose seat the host compacts
#: (:func:`seat_prefill_rows` == "compact") decodes the compact request header and answers with the compact partial. ``0`` = the peer refuses the header by name (as before).
PEER_ENV = "FLLIPER_FORMHP_PEER_COMPACT"


def peer_accepts_compact(seat: int, card: Any, env: Optional[Mapping[str, str]] = None) -> bool:
    """True when THIS peer (seat ``seat``, card ``card``) must speak the compact request/partial form: the host derives its compact seats from the same cards and
    ``FLLIPER_FORMHP_PF_COMPACT`` (``compact_seats`` / ``seat_prefill_rows``), so the peer asks the same question. Boot LA12B5d: the host compacted seat 3 (rank 4, the V100 at x4),
    the rank-path peer did not speak it and died on ROWS 0x8080002a (= COMPACT_BIT | 128 << 16 | 42)."""
    e = os.environ if env is None else env
    if str(e.get(PEER_ENV, "1") or "1").strip().lower() in ("0", "off", "false", "no"):
        return False
    return seat_prefill_rows(int(seat), card, env) == "compact"


def apply_compact_seats(ex: Any, cards: Sequence[Any], tier_source: Callable[[], Any],
                        env: Optional[Mapping[str, str]] = None) -> Tuple[int, ...]:
    """Register the compact seats on a HOST exchange (``FormhpExchangeV2.set_compact_peers``): a compact seat that takes prefill rows
    gets its rows compact; one that takes none (``PeerCard.prefill`` False) is named and stays inert. ``tier_source()`` must return
    the map the host classifies a PREFILL window with (``tier_map.prefill_view()``): the rows sent to a seat and the rows the host
    computes elsewhere then partition the routes exactly. Returns the compact seats in force."""
    from flliper.srt.formhp_placement import peer_tier

    seats = compact_seats(cards, env)
    order = tuple(sorted(ex.geometry.peers))
    pf = set(getattr(ex, "prefill_peers", order))
    live = [s for s in seats if order[s] in pf]
    inert = [s for s in seats if order[s] not in pf]
    if inert:
        logger.info("%s seats %s are compact but take no prefill rows (PeerCard.prefill=0): inert; prefill=1 lets them take "
                    "compact prefill rows", MARK, inert)
    if live:
        ex.set_compact_peers({order[s]: peer_tier(s) for s in live}, tier_source)
        try:  # qwen-uebertrag-1223 (FORMHP-SEATPUT): its kernels are compiled, compared and timed before the first prompt
            from flliper.srt.layers.moe import formhp_seat_put as _sp

            tiers = tier_source().tier_of
            _sp.boot(int(ex.geometry.hidden_size), int(ex.geometry.top_k), int(tiers.shape[1]), tiers.device, int(ex.geometry.prefill_sub_chunk_rows))
        except Exception as exc:  # noqa: BLE001 -- the old way serves
            logger.warning("FORMHP-SEATPUT OFF: the boot could not ask for it (%s: %s)", type(exc).__name__, exc)
        logger.info("%s on: seats %s (ranks %s) take only the rows whose top-k hit their experts in prefill windows; seats %s "
                    "stay full (%s=%s)", MARK, live, [order[s] for s in live],
                    [s for s in range(len(order)) if s not in live], ENV, (os.environ if env is None else env).get(ENV, "auto"))
    return tuple(live)


# ---------------------------------------------------------------------------------------------------------------------------------
# the effect line
# ---------------------------------------------------------------------------------------------------------------------------------
class CompactStats:
    """Per host exchange: chunks, rows sent / dense rows, request + partial bytes saved; FORMHP-PFCOMPACT every LOG_EVERY_S."""

    def __init__(self, hidden: int, top_k: int):
        self.H, self.K = int(hidden), int(top_k)
        self.by_seat: Dict[int, list] = {}
        self.t_log = time.monotonic()
        self.sync_puts = 0
        self.kernel_puts = 0
        self.kernel_fallbacks = 0   # formhp-compactkernel-1110: chunks whose kernel launch failed and went the sync way

    def note(self, seat: int, dense_rows: int, n: int, part_bytes: int) -> None:
        a = self.by_seat.setdefault(int(seat), [0, 0, 0, 0])
        a[0] += 1
        a[1] += int(n)
        a[2] += int(dense_rows)
        a[3] += (int(dense_rows) - int(n)) * (2 * self.H + 8 * self.K + self.H * int(part_bytes))
        now = time.monotonic()
        if now - self.t_log >= LOG_EVERY_S:
            self.t_log = now
            logger.info("%s %s", MARK, self.line())
            self._effect()

    def _effect(self) -> None:
        """formhp-v100prefdec-1107: the measured prefill hit share of every compact seat (rows sent / dense rows) as FEATURE-EFFECT class-balance
        keys ``compact_seat<k>_row_share`` -- next to the plan's modelled prefill_hit_share, so the balance's effect on the prefill is in the log."""
        try:
            from flliper.srt import feature_effect as _fe

            _fe.register("class-balance", "seat_excess_ms", 0.0, 0.0, lower_is_better=True,
                         cost="no round-path cost beyond the SEAT-HITS snapshot; the model and the pairing run on the side thread / the line builder",
                         physics_src="no_partner_seat_holds_the_layer_longer_than_the_host_own_expert_work")
            for s, (_ch, n, c, _saved) in sorted(self.by_seat.items()):
                if c:
                    _fe.observe("class-balance", n / c, key=f"compact_seat{s}_row_share")
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    def line(self) -> str:
        parts = []
        for s in sorted(self.by_seat):
            ch, n, c, saved = self.by_seat[s]
            parts.append(f"seat{s}=chunks:{ch},rows:{n}/{c},share:{(n / c) if c else 0.0:.4f},saved_mb:{saved / 1e6:.1f}")
        return " ".join(parts) + f" kernel_puts={self.kernel_puts} sync_puts={self.sync_puts} kernel_fallbacks={self.kernel_fallbacks}"
