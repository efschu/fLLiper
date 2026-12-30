# SPDX-License-Identifier: Apache-2.0
"""formhp-lane-profile-1110 (Ein Code, D): the LANE PROFILE of :class:`formhp_swap_cascade.SwapBar1Lanes` -- ONE lane class for every card.

History. ``formhp_v100_lane.V100SwapLane`` (formhp-v100-directlane-1107, F10) was a SUBCLASS of the 3080's slot-region lane that swapped its transport
and its UP verification. The rule 10.11.:
the lane class is the shared one, what differs is a PROFILE the card profile (``formhp_card_profile.CardProfile.lane_profile``) hands to it.

A profile is a STATELESS strategy object: ``profile.bind(lane, **state)`` runs once in ``SwapBar1Lanes.__init__`` (per-lane state lands on the lane under
the names the cascade and the tests always read: ``seat``, ``fx``, ``mapping``, ``up_zone``, ...), the ``_up_*`` verify hooks are asked of the profile, and a
profile that REPLACES lane methods (``METHODS``) has them installed on the lane instance as bound methods -- the base implementation stays reachable as
``SwapBar1Lanes.<name>(lane, ...)``.

  * READBACK (the 3080 / sm86 / sm120 seats, ``CardProfile.lane_profile == "readback"``): installs NOTHING and asks for nothing: the lane behaves exactly
    as before (put + fence + sampled BAR1 read-back DOWN, marked-row checksum + BAR1 re-read UP). A test pins it (no instance method shadows, the same
    host-wait count of a landing, the same classification).
  * RING_ZONE (the sm70 seats, ``"ringzone"``): the V100's peer BAR1 is a write-combining window the host never reads: DOWN = ONE posted write per chunk
    through the PF1 put ring (``PeerBar1Mapping.put_batch``: payload, read-back FENCE, every row's ``valid``, closing fence) with an END-TO-END checksum the
    receiver recomputes (``formhp_swap_rowck``, 2 launches per chunk); UP = the V100 pushes into a host-owned zone of the 5090 (payload, fence read, header),
    the host lands from that zone with the visibility step (``formhp_rdma_vis``: flush + ONE re-look before a mismatch refuses the lane), a format id stamp
    in the header and, for a raw format, a header-only receipt row (``up_source``). The visibility flush is on for this profile and off for READBACK.

The text of the former module follows (formhp-v100-directlane-1107).


The rule 07.11. -- the V100 x16 seat is the last seat of the round at bs >= 3 (68-82 %), the cascade could not relieve
it because V100 swaps travelled only as mailbox FLIPs (host RAM, 96 halves, then the lane was full). After this module a V100 seat has the
lanes the 3080 seats have: a half whose other end is the 5090 goes card to card over BAR1 (``bdown`` / ``bup`` of the cascade's ``_Job``),
the host-RAM mailbox stays only for the CPU tier and as the named fallback.

WHAT IS REUSED (14.10.: every format and every seat takes exactly the same ways):
* the lane object IS :class:`formhp_swap_cascade.SwapBar1Lanes` (the 3080's slot-region lane of formhp-p2p-1026: header ``(job, layer, expert,
  valid)`` + one Marlin payload per slot, ``put_runs`` DOWN, ``land_runs`` UP, the 5090 side's gathers / scatters, the checksum words of
  formhp-p2pcheck-1028) -- only its transport callables differ;
* the BAR1 mapping of the V100's VRAM is :meth:`formhp_v100_host.PeerBar1Mapping.map` (the PF1 / barlink path: ``resource1_wc`` mmap +
  ``cudaHostRegister(IoMemory)``), the same code that maps the V100's request window;
* the host-owned buffer the V100 pushes into is :class:`formhp_v100_host.HostBar1Window` (VMM buffer on the 5090 held as the V100's BDF), the
  window the V100 already pushes its partials through.

LAYOUT (what the V100 peer reads, ``formhp_v100_peer.py``): slot ``j`` at ``j * stride`` of the V100's staging region, ``stride = align(64 +
Marlin payload, 4096)``; header int32 ``(job, layer, expert, valid)`` at +0, two int64 checksum words at +16, an int32 flag at +32 (1 =
the words are set), the Marlin payload at +64. The weights travel exactly as the 3080s get them (Marlin form + the exact fp32 sidecar
pair); the V100 converts INSIDE its own VRAM (``V100Ingest.ingest_marlin_payload``: staging slot -> its sm70 arena slot, no host RAM, no
PCIe). Layout and placement differ from the 3080, the bytes do not (no requantisation).

DIRECTIONS and why (the commit message repeats it):
* DOWN host -> V100: the 5090's copy engine WRITES the rows into the V100's staging through the mapped BAR1 window (posted writes). Per CHUNK
  of consecutive slots (formhp-v100-lanebw-1107; was: per ROW) ONE copy of the whole chunk (rows with ``valid`` = 0), then the 4-byte read-back
  FENCE of the same window, then each row's ``valid`` word, then a closing fence, all on the route stream behind the chunk's producer
  (``PeerBar1Mapping.put_batch``, the PF1 C++ put ring). The fence is the PF1 / 3080-route fence -- no second construction (07.11.: the
  5090 has Relaxed Ordering on, payload before header over BAR1 is not guaranteed without it; the 5090 crash of 230v5k was a null
  pointer in the PLE gather, not this read). Boot 230v7b measured the per-row form at 0.50 ms of staging-thread CPU per half and 0.2-3 GB/s on a
  12 GB/s link: ~10 tiny torch kernels per row for the checksum, a ring call + a stream wait + a fence read per 2.64 MiB row, two host waits.
  Now: 2 checksum launches for the chunk (``formhp_swap_rowck``), 1 pinned H2D of the header words, ``len(rows) + 2`` ring calls, ONE wait.
* UP V100 -> host: the V100 PUSHES its outgoing experts into a zone of the host-owned 5090 buffer (the V100 writes the 5090's BAR1, the path
  that carries its partials: 13.1 GB/s byte-exact, T2 06.11.), payload, a 4-byte fence read of the same zone, then the header; the host lands
  from that zone (local VRAM) into its slots. The host never reads the V100's BAR1 for UP: no verify read-back, no UP fallback read
  (``SwapBar1Lanes._land_read`` is refused here).
* Beside the fence every row carries the checksum words of ``payload_checksum_row`` (computed on the 5090 for DOWN, on the V100 for UP) and
  the receiver recomputes them before it uses the bytes: a mismatch is a named refusal (NACK / FormhpControlError), never a landed byte.

EVENTS, no polls: the lane has no thread, timer or sleep. A copy is queued on the route stream behind the staging pack; the cascade's staging
unit waits for it with the same ``_sync`` the 3080 units use (a parked wait on the stream's blocking event); the LAND record goes out at the
job's boundary; the peer's ack IS the event the commit waits for. Nothing of it is in the round path (cascade staging thread / peer swap thread).

No switch: the mailbox-only seat is a removed path. ``FLLIPER_FORMHP_V100_LANE_SLOTS`` (default 16) is a
size, = slots per direction of one V100 seat; a seat whose lane cannot be built (named at the join) swaps through the host mailbox alone.
"""

from __future__ import annotations

import logging
import os
import time
import types
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from flliper.srt import formhp_v100_lane_effect as _fx
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.srt.layers.moe import formhp_swap_rowck as _ck
from flliper.srt.layers.moe import formhp_swap_codec as _pl   # formhp-einecode-s5a-1110: the payload format id lives with the codec
from flliper.srt.layers.moe.formhp_control import FormhpControlError
LaneRefusedError = sc.LaneRefusedError

logger = logging.getLogger(__name__)

MARK = "FORMHP-V100-LANE"
_HDR, _CK_OFF, _CK_FLAG = sc._HDR_BYTES, sc._CK_OFF, sc._CK_FLAG
DEFAULT_SLOTS = 16
#: the link rates of the seat classes: ONE definition, in formhp_v100_lane_effect
SOLL_GBPS = _fx.SOLL_GBPS
#: bytes of rows a DOWN unit gathers + checksums + copies as ONE sub-chunk. The next sub-chunk is gathered while the previous one is on the wire; the
#: first copy starts after one sub-chunk's prep (~3 rows, ~0.3 ms) instead of the whole job's. 8 MiB = 3 rows of 2.64 MiB: a copy of that size
#: takes 0.7 ms at 12 GB/s, longer than the next gather. A fixed size, not a switch -- the STEPS split (prep / gather / dev / wait) shows whether it
#: needs a change.
PIPE_BYTES = 8 << 20


def lane_slots() -> int:
    try:
        from flliper.srt.environ import envs

        v = int(envs.FLLIPER_FORMHP_V100_LANE_SLOTS.get())
    except Exception:  # noqa: BLE001
        try:
            v = int(os.environ.get("FLLIPER_FORMHP_V100_LANE_SLOTS", "") or DEFAULT_SLOTS)
        except ValueError:
            v = DEFAULT_SLOTS
    return max(1, v)


def lane_stride(payload_bytes: int) -> int:
    return sc.slot_stride(payload_bytes)   # THE formula of the slot stride (einecode S2, A1)


def lane_descriptor(codec: Any, slots: int, up: Mapping[str, Any], staging: Optional[Mapping[str, Any]] = None, *,
                    payload_bytes: Optional[int] = None, fmt: Optional[str] = None, up_mode: Optional[str] = None) -> Dict[str, Any]:
    """The handshake's ``swap.lane`` (formhp_v100_peer.validate_swap reads exactly this); ``staging`` = ``{"kind": "bar1"}`` (the V100 pins its
    VRAM in BAR1) or ``{"kind": "shm", "path": ...}`` (the CPU variant).

    formhp-v100-formats-1107: ONE descriptor for every format. ``payload_bytes`` = the bytes of one payload of THIS checkpoint's format
    (``formhp_arena_1cat_raw.payload_nbytes(sel, ckpt)`` / the host codec's ``nbytes`` for NVFP4 and GGUF, where they are the same number); None =
    ``codec.nbytes``. ``fmt`` names the format of a non-NVFP4 payload (the key ``format`` is absent for NVFP4: its descriptor, stride and slot
    bytes are exactly what they were)."""
    nb = int(codec.nbytes if payload_bytes is None else payload_bytes)
    out = {"slots": int(slots), "stride": lane_stride(nb), "payload_bytes": nb,
           "staging": dict(staging or {"kind": "bar1"}), "up": dict(up), "check": True}
    if fmt and fmt != "nvfp4":
        out["format"] = str(fmt)
    if up_mode:   # "ack": the V100 pushes a header-only UP row (the release), the host lands the expert from its own checkpoint source
        out["up_mode"] = str(up_mode)
    return out


def _runq_ns() -> int:
    """The calling thread's time spent RUNNABLE but not on a cpu (Linux ``/proc/thread-self/schedstat``, 2nd field), -1 where unreadable. wall - cpu of a
    lane unit is either this (the staging threads are pinned to 10 shared cpus at nice 5, beside the PLE pread workers) or a wait for the GPU / a lock."""
    try:
        with open("/proc/thread-self/schedstat", "rb") as f:
            return int(f.read().split()[1])
    except Exception:  # noqa: BLE001
        return -1


def _not_capturing(where: str) -> None:
    """Lane moves (payload build, ring calls, route-stream copies) run OUTSIDE a CUDA graph capture, on the cascade's staging thread: inside a
    capture any stream this code touches would be 'unjoined work' of the capturing stream (boot 07.11. "capturing stream has unjoined work"). The
    lane creates no stream of its own; this makes a call from inside a capture a named refusal instead of that crash."""
    try:
        capturing = bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001 -- no CUDA runtime (CPU variant / tests): nothing to capture
        capturing = False
    if capturing:
        raise LaneRefusedError(f"{MARK}: {where} called while a CUDA graph capture is running on this stream -- the lane never runs inside a capture "
                               "(planned job dropped, nothing was written)")


class _CAI:
    def __init__(self, ptr: int, n: int):
        self.__cuda_array_interface__ = {"shape": (n,), "typestr": "|u1", "data": (int(ptr), False), "version": 3, "strides": None}


def device_view(ptr: int, n: int, device_index: int) -> torch.Tensor:
    """A uint8 CUDA tensor over memory torch does not own (the host-owned UP zone's VMM buffer)."""
    return torch.as_tensor(_CAI(ptr, int(n)), device=torch.device("cuda", int(device_index)))


def host_card_bdf(index: int) -> str:
    """The PCI BDF of the host card ``index`` as the V100's driver names it (domain:bus:device.0)."""
    p = torch.cuda.get_device_properties(int(index))
    return f"{int(getattr(p, 'pci_domain_id', 0)):04x}:{int(p.pci_bus_id):02x}:{int(p.pci_device_id):02x}.0"


class ShmLaneMapping:
    """The CPU variant of the staging mapping (``kind shm``: a file both processes map; tests, the emulator): the same members
    the ring / zone lane asks of a ``PeerBar1Mapping`` -- ``size``, ``dev_ptr``, ``_check``, ``_cuda.memcpy_async``, ``_strm``, ``_keep``,
    ``sync`` -- with host memcpys."""

    class _Cuda:
        @staticmethod
        def memcpy_async(dst: int, src: int, n: int, stream: int) -> None:
            import ctypes

            ctypes.memmove(int(dst), int(src), int(n))

    def __init__(self, win: Any):
        import ctypes

        self.win = win
        self.size = int(win.size)
        self.dev_ptr = ctypes.addressof(ctypes.c_char.from_buffer(win.mm))
        self._cuda = self._Cuda()
        self._keep: List[Any] = []
        self._stream = None

    def _check(self, offset: int, nbytes: int) -> None:
        if offset < 0 or nbytes < 0 or offset + nbytes > self.size:
            raise FormhpControlError(f"{MARK}: {nbytes} B at {offset} overrun the {self.size}-byte staging")

    def _strm(self) -> int:
        return 0

    #: the order of the real route's ring calls, recorded (tests): 'payload', 'fence', 'flag' per flag, 'fence'
    log: List[str] = []

    def put_batch(self, offset: int, payload: Any, flags: Sequence[Tuple[int, int]] = (), span: Any = None, closing_fence: bool = True) -> bool:
        """``PeerBar1Mapping.put_batch`` with host memcpys: the chunk, the fence, every flag, the closing fence (see there)."""
        import ctypes
        import struct

        n = int(payload.numel()) * int(payload.element_size())
        self._check(int(offset), n)
        ctypes.memmove(int(self.dev_ptr) + int(offset), int(payload.data_ptr()), n)
        self.log.append("payload")
        for i, (fo, fv) in enumerate(flags):
            self._check(int(fo), 4)
            if i == 0:
                self.log.append("fence")
            ctypes.memmove(int(self.dev_ptr) + int(fo), struct.pack("<I", int(fv) % (1 << 32)), 4)
            self.log.append("flag")
        if closing_fence:
            self.log.append("fence")
        return True

    def sync(self) -> None:
        self._keep = []


def _make_vis(zone: torch.Tensor) -> Any:
    try:
        if not zone.is_cuda:
            return None
        from flliper.srt.layers.moe.formhp_rdma_vis import RdmaVis

        idx = zone.device.index if zone.device.index is not None else torch.cuda.current_device()
        v = RdmaVis(int(idx), label=f"5090/host cuda:{int(idx)} (UP zone receiver)")
        logger.info("%s", v.on_line())
        return v
    except Exception as exc:  # noqa: BLE001 -- the step is an addition: a card that cannot name its facts keeps the checksum + refusal
        logger.warning("%s: FORMHP-RDMA-VIS not built for the UP zone (%s: %s) -- UP rows are verified by checksum only", MARK, type(exc).__name__, exc)
        return None


def _run_events(dev: Any) -> Optional[Tuple[Any, Any]]:
    if isinstance(dev, torch.device) and dev.type == "cuda":
        try:
            return torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        except Exception:  # noqa: BLE001 -- an instrument
            return None
    return None


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the profiles
# ---------------------------------------------------------------------------------------------------------------------------------------------
class LaneProfile:
    """The default profile = the 3080's lane exactly as it was (see the module docstring): installs no method, adds no state, and answers the ``_up_*``
    verify hooks of :class:`SwapBar1Lanes` with the 3080's rules (marked rows only, any format id, checksum over the codec's payload)."""

    name = "readback"
    #: a row whose flag is not 1 is torn (True) / simply never compared (False: the 3080 marks every N-th row only)
    unmarked_up_row_is_bad = False
    METHODS: Tuple[str, ...] = ()

    def bind(self, lane: Any, **state: Any) -> None:
        if state:
            raise TypeError(f"{MARK}: the {self.name!r} lane profile takes no per-lane state (got {sorted(state)})")

    def up_nbytes(self, lane: Any) -> int:
        return int(lane.codec.nbytes)

    def up_want_ck(self, lane: Any) -> bool:
        return True

    def fid_ok(self, lane: Any, fid: int) -> bool:
        return True

    def fid_bad(self, lane: Any, k: int, fid: int) -> None:
        return None


#: the 3080 / sm86 / sm120 seats (CardProfile.lane_profile == "readback")
READBACK = LaneProfile()


class RingZoneProfile(LaneProfile):
    """The sm70 seats' lane (see the module docstring). ``bind`` takes ``mapping`` = the host's mapping of the V100's staging region (``PeerBar1Mapping`` over
    its ``resource1_wc``, or a test double) and ``up_zone`` = the uint8 view of the host-owned buffer the V100 pushes into. The functions below take the LANE
    as their first argument (they are installed on it as methods, ``METHODS``); the per-seat state lives on the lane."""

    name = "ringzone"
    unmarked_up_row_is_bad = True   # the V100 always marks its rows (review A9): an unmarked row is a torn / foreign one

    def bind(self, lane: Any, *, seat: int, tier: int, bdf: str, mapping: Any, up_zone: torch.Tensor, link_class: str = "x16",
             label: str = "v100lane", payload_bytes: Optional[int] = None, fmt: str = "nvfp4",
             payload_source: Optional[Callable[[int, int], torch.Tensor]] = None,
             up_source: Optional[Callable[[int, int], Tuple[Mapping[str, torch.Tensor], Tuple[float, float]]]] = None) -> None:
        codec, slots = lane.codec, int(lane.slots)
        lane.direct = False
        lane.v100 = True
        lane.label = label
        lane.seat, lane.tier, lane.bdf, lane.mapping, lane.link_class = int(seat), int(tier), str(bdf), mapping, str(link_class)
        #: formhp-v100-formats-1107: bytes of one payload (= ``payload_nbytes(sel, ckpt)``; the host codec's for NVFP4 / GGUF), the format, and --
        #: for a format whose payload is NOT the host arena's block (int4 / FP8 / MXFP4: the V100 takes the checkpoint's raw blocks) -- the
        #: sender ``payload_source(layer, expert) -> uint8 [payload_bytes]`` (``formhp_arena_1cat_raw.checkpoint_payload``)
        lane.fmt = str(fmt)
        lane.fmt_id = None if lane.fmt == "nvfp4" else _pl.format_id(lane.fmt)   # NVFP4 slots stay byte-identical (no id stamped, 0 = accepted)
        lane.nb = int(codec.nbytes if payload_bytes is None else payload_bytes)
        lane.stride = lane_stride(lane.nb)
        lane.payload_source = payload_source
        lane.raw = payload_source is not None
        #: formhp-v100-up-1107: UP of a raw-format seat WITHOUT a payload. The weights are read-only and the host has them (the checkpoint / the
        #: CPU store): ``up_source(layer, expert) -> (Marlin fields [1, ...], exact)`` = the host's own arena form of that expert
        #: (``formhp_swap_cascade.native_to_payload`` over a checkpoint read), the V100's PREPARE only RELEASES the slot -- its UP row is the
        #: header (job, layer, expert, valid) + the format id, valid LAST, as the receipt; the host lands from its source into its slot.
        lane.up_source = up_source
        lane.up_ack = up_source is not None
        lane.base = 0  # no bring-up check slots: slot j sits at j * stride of the V100's staging region
        lane.up_slots = 0 if (lane.raw and not lane.up_ack) else int(slots)  # every UP slot is pushed into the zone: the host never reads the V100 (admission caps bup at slots)
        if int(up_zone.numel()) < int(slots) * lane.stride:
            raise FormhpControlError(f"{MARK}: the UP zone of seat {seat} holds {int(up_zone.numel())} B, {slots} slots x {lane.stride} B needed")
        lane.up_zone = up_zone
        lane.attach_up(own=lambda: lane.up_zone, base=0)
        #: formhp-v100-visibility-1107: the VISIBILITY step of the 5090 as the receiver of the V100's UP pushes (the V100's fence read made them
        #: ARRIVE; cudaDeviceFlushGPUDirectRDMAWrites(ToOwner) before the zone is read, Fix A part 2). None for a CPU zone (tests).
        lane.vis = _make_vis(up_zone)
        #: the effect counters (FEATURE-EFFECT v100-lane): halves / bytes / seconds per direction, commits (jobs that moved a half over the
        #: lane), refusals by name
        lane.fx = {"down_halves": 0, "up_halves": 0, "down_bytes": 0, "up_bytes": 0, "down_s": 0.0, "up_s": 0.0,
                   "jobs": 0, "refused_checksum": 0, "refused_full": 0, "refused_disabled": 0}
        lane._keep = []
        for name in self.METHODS:
            setattr(lane, name, types.MethodType(getattr(RingZoneProfile, name), lane))
        lane._put, lane._get, lane._fence, lane._own = lane._lane_put, None, lane._lane_fence, None

    # -- the verify hooks the base lane asks (formhp_swap_cascade.SwapBar1Lanes._up_classify / warm) ----------------------------------------------
    def up_nbytes(self, lane: Any) -> int:
        return int(lane.nb)

    def up_want_ck(self, lane: Any) -> bool:
        return not lane.up_ack   # a receipt row carries no payload: nothing to checksum

    def fid_ok(self, lane: Any, fid: int) -> bool:
        return int(fid) in (0, int(lane.fmt_id or 0)) or (lane.fmt_id is None and int(fid) == _pl.FORMAT_IDS["nvfp4"])

    def fid_bad(self, lane: Any, k: int, fid: int) -> None:   # a payload stamped with another format: refused by name below (never landed into this arena)
        logger.error("%s UP seat %d slot %d is stamped format %r, this lane carries %r", MARK, lane.seat, k,
                     _pl.format_of_id(int(fid)) or int(fid), lane.fmt)



    def _vis_flush(lane, path: str) -> bool:
        v = getattr(lane, "vis", None)
        return bool(v is not None and v.flush(path))

    def _rereads_on(lane) -> bool:
        """The re-looks of formhp-v100-visibility-1107 are on (a vis exists and FLLIPER_FORMHP_RDMA_VIS is not 0)."""
        v = getattr(lane, "vis", None)
        return bool(v is not None and v.rereads_on)

    # -- layout: this seat's staging is DOWN only, the zone is UP only -----------------------------------------------------------
    def offset(lane, direction: int, k: int) -> int:
        if int(direction) != sc.DOWN:
            raise FormhpControlError(f"{MARK}: seat {lane.seat} has no UP slots in its staging (the V100 pushes UP into the host's zone)")
        if not 0 <= int(k) < lane.slots:
            raise FormhpControlError(f"{MARK}: staging slot {k} outside 0..{lane.slots - 1} (seat {lane.seat})")
        return int(k) * lane.stride

    def up_offset(lane, seat: int, k: int) -> int:
        if not 0 <= int(k) < lane.up_slots:
            raise FormhpControlError(f"{MARK}: UP zone slot {k} outside 0..{lane.up_slots - 1} (seat {lane.seat})")
        return int(k) * lane.stride

    # -- the transport: queued copies into the mapped window, never a read ------------------------------------------------------
    def _lane_put(lane, seat: int, off: int, src: torch.Tensor) -> None:
        """``src`` (a contiguous uint8 tensor of the 5090) -> staging ``[off, +n)`` on the route stream, behind the current stream (the plain
        copy of :class:`SwapBar1Lanes`' contract; :meth:`put_runs` writes through ``PeerBar1Mapping.put_batch``, with the fences)."""
        m = lane.mapping
        n = int(src.numel())
        m._check(int(off), n)
        m._cuda.memcpy_async(int(m.dev_ptr) + int(off), int(src.data_ptr()), n, m._strm())
        m._keep.append(src)
        lane._keep.append(src)

    def _refuse_put(lane, off: int) -> None:
        """The ring did not take a chunk: a refusal of the planned job (LaneRefusedError). Nothing of THIS sub-chunk is marked valid before its payload
        (its ``valid`` words are written only by ring calls behind the fence; review A6: no second path that sets ``valid``). Sub-chunks k < this one
        are ALREADY queued: their payload, fence and ``valid`` = 1 (header word ``job`` = the dropped job) will stand in the staging slots. That is
        harmless by protocol: the V100 takes a slot only for a LAND record of a job that names it (header job / layer / expert must match), the
        dropped job sends none, and the next job rewrites the slot header with valid 0 first (the chunk's payload call writes the whole row)."""
        m = lane.mapping
        lane.fx["refused_disabled"] += 1
        _fx.refused("off")
        # the held references go: the route stream still reading an earlier sub-chunk is covered by record_stream (put_batch), not by this list
        lane._keep = []
        if hasattr(m, "_keep"):
            m._keep = []
        rc = getattr(m, "_refusal_cause", None)
        cause = str(rc("cuda")) if callable(rc) else "the ring call was refused"
        if "not loaded" not in cause:
            # re-review R3: a real refusal (CUDA, pointer check, a capture running) switches the lane to the mailbox, so ready() is false and the
            # NEXT plans do not run into the same refusal job after job; only "library still building" is a wait, not a verdict
            lane._fall_back(f"the put ring refused a chunk of seat {lane.seat}: {cause}")
        raise LaneRefusedError(f"{MARK}: seat {lane.seat}: the put ring did not take the chunk at {off:#x} (see the FORMHP-PF1 / PFCPP warnings): the "
                               "planned job is dropped, nothing was marked valid")

    def ready(lane) -> bool:
        """The lane may be PLANNED: the fenced C++ put ring serves its mapping (the only write path with the fence before ``valid``; there is no unfenced
        fallback, review A6)."""
        r = getattr(lane.mapping, "_ring_ready", None)
        return True if r is None else bool(r())

    def _lane_fence(lane, seat: int) -> None:
        """The fences ride in the chunk's ring calls (``put_batch``); this waits for the queued copies on the route stream, the way the 3080 units
        wait for their puts (``put_runs`` itself joins through :meth:`_join_route`: one wait for the job)."""
        m = lane.mapping
        st = getattr(m, "route_stream", None)
        if st is not None and hasattr(st, "cuda_stream"):
            sc._bs.wait_stream(st, site="v100_lane")  # parked on a blocking event, the 3080 units' wait
            m._keep = []
        else:
            m.sync()
        lane._keep = []

    def _ck_take(lane) -> bool:
        return False  # the 3080's sampled read-back check reads the peer's BAR1 -- never here

    def selftest(lane, seats: Sequence[int], device: Any, n_slots: int = 3) -> str:
        return ""  # a write-only lane has nothing it may read back; the V100 verifies every row it takes (checksum), named at its LAND

    # -- DOWN: 5090 slots -> the V100's staging ------------------------------------------------------------------------------------

    def _meta(lane, ch: Sequence[Tuple[int, int, int, int]], job: int) -> torch.Tensor:
        """The first ``_HDR`` bytes of every row of a chunk as one host block: header words ``(job, layer, expert, 0)`` (``valid`` is written by the
        ring AFTER the fence), the checksum flag (+32 = 1: the words are set; the words themselves come from the kernel) and, for a non-NVFP4
        format, its id (+40)."""
        import numpy as np

        a = np.zeros((len(ch), _HDR // 4), dtype=np.uint32)
        a[:, 0] = int(job) % (1 << 32)
        a[:, 1] = [int(it[1]) % (1 << 32) for it in ch]
        a[:, 2] = [int(it[2]) % (1 << 32) for it in ch]
        a[:, _CK_FLAG // 4] = 1
        if lane.fmt_id is not None:   # the format id in the free header bytes: the receiver names a payload of another format
            a[:, _pl.FORMAT_ID_OFFSET // 4] = int(lane.fmt_id) % (1 << 32)
        return torch.from_numpy(a).view(torch.uint8)

    def _join_route(lane, dev: Any) -> None:
        """Wait for the chunk's copies: the lane stream waits for the route stream on the GPU, ONE host wait (a parked blocking event) -- was a wait
        on the route stream and a second on the lane stream."""
        m = lane.mapping
        st = getattr(m, "route_stream", None)
        if st is not None and hasattr(st, "cuda_stream") and isinstance(dev, torch.device) and dev.type == "cuda":
            torch.cuda.current_stream(dev).wait_stream(st)
            sc._sync(dev)
            m._keep = []
        else:
            m.sync()
            sc._sync(dev)
        lane._keep = []

    @torch.no_grad()
    def put_runs(lane, seat: int, job: int, items: Sequence[Tuple[int, int, int, int]], blocks: Mapping[int, Any],
                 rec: Optional[Callable[..., None]] = None) -> int:
        """``items`` = ``(k, layer, expert, addr)`` (k consecutive): per staging chunk ONE gather into slot-shaped rows, ONE host block of header
        words (one pinned H2D), the checksum words of ALL rows in 2 launches (:mod:`formhp_swap_rowck`), then ``PeerBar1Mapping.put_batch``: the
        chunk as ONE posted write, the read-back fence, every row's ``valid`` word, a closing fence -- on the route stream behind the chunk's
        producer, one host wait for the job. -> bytes written.

        ``rec(suffix, nbytes, seconds, link_gbps=None)`` (the cascade's STEPS): ``prep`` = host seconds to queue the gather / checksum / copies,
        ``gather`` = the lane stream's device span of the gather + checksum, ``dev`` = the route stream's device span of the copies (bytes, rate
        against the seat's link; with sub-chunks it runs from the first copy's start to the last copy's end, so it INCLUDES the time the route stream
        waited for the gather of sub-chunk k+1 -- a dev rate below the link with a large ``gather`` is the pipeline's producer, not the wire), ``wait`` = host seconds parked at the end, ``runq`` = seconds this thread was runnable but waited for a cpu (schedstat). wall - prep - wait is
        what the host did not see."""
        items = sorted(items)
        n = len(items)
        if n <= 0:
            return 0
        if [it[0] for it in items] != list(range(items[0][0], items[0][0] + n)):
            raise FormhpControlError(f"{MARK}: DOWN staging slots of seat {seat} are not consecutive: {[it[0] for it in items]}")
        if getattr(lane, "disabled", ""):
            lane.fx["refused_disabled"] += n
            _fx.refused("off", n)
            raise LaneRefusedError(f"{MARK}: seat {seat} lane is off ({lane.disabled}): the planned job is dropped, the next plans take the mailbox")
        if not lane.ready():
            lane.fx["refused_disabled"] += n
            _fx.refused("off", n)
            raise LaneRefusedError(f"{MARK}: seat {seat}: the fenced put ring is not ready: the planned job is dropped (no unfenced valid flag)")
        _not_capturing("put_runs")
        dev = lane._dev_of(blocks, items)
        step = n
        room = sc.staging_room_bytes(dev)
        if room is not None:
            step = max(1, min(n, room // lane.stride))
            sc._note_stage_bytes(step * lane.stride)
        t0 = time.perf_counter()
        q0 = _runq_ns()
        gather_ev = _run_events(dev)
        copy_ev = _run_events(dev)
        if gather_ev is not None:
            gather_ev[0].record()
        moved = 0
        step = max(1, min(step, PIPE_BYTES // lane.stride))   # sub-chunks: the copy of one runs while the next is gathered + checksummed
        chunks = [items[c0:c0 + step] for c0 in range(0, n, step)]
        for ci, ch in enumerate(chunks):
            m = len(ch)
            stage = torch.zeros((m, lane.stride), dtype=torch.uint8, device=dev)
            if lane.raw:   # the checkpoint's raw blocks as the format's payload (int4 / FP8 / MXFP4): a copy, no arithmetic
                for j, it in enumerate(ch):
                    pay = lane.payload_source(int(it[1]), int(it[2]))
                    if int(pay.numel()) < lane.nb:
                        raise FormhpControlError(f"{MARK}: payload of layer {it[1]} expert {it[2]} is {int(pay.numel())} B, the lane's payload is {lane.nb} B")
                    stage[j, _HDR:_HDR + lane.nb].copy_(pay.reshape(-1)[:lane.nb].view(torch.uint8))
            else:
                sc.pack_rows_multi(lane.codec, [(blocks[it[1]], it[3], j) for j, it in enumerate(ch)], stage)
            stage[:, :_HDR].copy_(sc._bs.h2d_small(lane._meta(ch, job), dev))   # header words (valid 0), checksum flag, format id; no host sync
            ck = _ck.rows_checksum(stage, _HDR, lane.nb)   # the end-to-end checksum of every row (the receiver recomputes it): 2 launches
            stage[:, _CK_OFF:_CK_OFF + 16].copy_(ck.contiguous().view(torch.uint8).reshape(m, 16))
            off = lane.offset(sc.DOWN, int(ch[0][0]))
            flags = [(lane.offset(sc.DOWN, it[0]) + 12, 1) for it in ch]   # the chunk, then the fence, then each row's valid word, on the route stream
            span = None
            if copy_ev is not None and (ci == 0 or ci == len(chunks) - 1):   # the copies' device span: first chunk's start .. last chunk's end
                span = (copy_ev[0] if ci == 0 else None, copy_ev[1] if ci == len(chunks) - 1 else None)
            if not lane._put_chunk(off, stage.reshape(-1), flags, span, closing_fence=(ci == len(chunks) - 1)):
                lane._refuse_put(off)
            moved += m * lane.stride
        if gather_ev is not None:
            gather_ev[1].record()   # the lane stream's queue end: the gathers + checksums of every sub-chunk (the copies overlap them)
        t1 = time.perf_counter()
        lane._join_route(dev)
        t2 = time.perf_counter()
        q1 = _runq_ns()
        dt = t2 - t0
        lane.xfer["down"] += n
        lane.xfer["down_bytes"] += moved
        lane.fx["down_halves"] += n
        lane.fx["down_bytes"] += moved
        lane.fx["down_s"] += dt
        _fx.note_down(lane.seat, lane.link_class, n, moved, dt)
        if rec is not None:
            try:
                rec("prep", 0, t1 - t0)
                rec("wait", 0, t2 - t1)
                if q0 >= 0 and q1 >= q0:
                    rec("runq", 0, (q1 - q0) / 1e9)   # runnable, not on a cpu: the pinned shared cpus
                if gather_ev is not None:
                    rec("gather", 0, gather_ev[0].elapsed_time(gather_ev[1]) / 1e3)
                if copy_ev is not None:
                    rec("dev", moved, copy_ev[0].elapsed_time(copy_ev[1]) / 1e3, SOLL_GBPS.get(lane.link_class))
            except Exception as exc:  # noqa: BLE001 -- an instrument never fails the unit
                logger.debug("%s lane step recorder raised %s", MARK, exc)
        return moved

    def _put_chunk(lane, off: int, payload: torch.Tensor, flags: Sequence[Tuple[int, int]], span: Optional[Tuple[Any, Any]],
                   closing_fence: bool = True) -> bool:
        m = lane.mapping
        kw: Dict[str, Any] = {}
        if span is not None:
            kw["span"] = span
        if not closing_fence:
            kw["closing_fence"] = False
        ok = m.put_batch(off, payload, flags, **kw)
        if ok:
            lane._keep.append(payload)
        return bool(ok)

    def _dev_of(lane, blocks: Mapping[int, Any], items: Sequence[Tuple[int, int, int, int]]) -> torch.device:
        blk = blocks.get(items[0][1]) if blocks else None
        w = getattr(blk, "w13", None)
        if w is None:
            w = getattr(blk, "w2", None)
        if w is not None:
            return w.device
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return torch.device("cpu")

    # -- UP: the host lands from the zone the V100 pushed into (local VRAM) -----------------------------------------------------------
    # formhp-upck-1110: the classification of the rows (flag, format id, recomputed checksum words) and the ONE D2H per landing are
    # SwapBar1Lanes' (``_up_classify`` / ``_up_snapshot_take``), the same code that lands the 3080's UP rows; this lane states only its profile.

    @torch.no_grad()
    def _verify_up(lane, seat: int, job: int, rows: torch.Tensor, idx: Sequence[Tuple[int, int]]) -> None:
        """Every row the V100 marked (flag 1) is recomputed and compared; there is NO re-read of the V100 (the zone is the only copy the host
        looks at). formhp-v100-visibility-1107: a first mismatch is looked at ONCE more behind the visibility step (the flush -- the event, no
        timer) before it is a refusal: bytes that had arrived but were not yet visible are the case the checksum alone turned into a lane that
        was off for good. A mismatch that stays refuses the landing by name and switches the lane off for new plans (the mailbox keeps the seat)."""
        if not idx:
            return
        bad = [k for _j, k in lane._up_classify(rows, idx, job)]
        if bad and lane._rereads_on():
            lane._vis_flush("lane-up-reread")
            sel = [(j, k) for j, k in idx if int(k) in set(bad)]
            bad = [k for _j, k in lane._up_classify(rows, sel, job, count=False, fresh=True)]
            # the evidence line is written HERE, before the refusal below is raised
            lane.vis.note_reread("lane-up", not bad, ctx=f"seat {lane.seat} job {job}", on_ok="lane stays ON", on_bad="FALLBACK")
        if bad:
            lane.check["mismatch"] += len(bad)
            lane.fx["refused_checksum"] += len(bad)
            _fx.refused("checksum", len(bad))
            why = f"UP seat {lane.seat} job {job} slots {bad}: the V100's checksum != the 5090's"
            lane._fall_back(why)
            raise LaneRefusedError(f"{MARK} CHECKSUM MISMATCH {why} -- not landed (the V100 lane is off for new plans, the seat uses the "
                                   "host mailbox)")

    @torch.no_grad()
    def _verify_ack(lane, seat: int, job: int, rows: torch.Tensor, idx: Sequence[Tuple[int, int]]) -> None:
        """An ack row carries no payload: only the format id (+40) is checked -- another format's stamp refuses the landing by name, the lane goes
        to the mailbox for new plans (like a checksum mismatch)."""
        if not idx:
            return

        def _bad(sel: Sequence[Tuple[int, int]], fresh: bool = False) -> List[int]:
            snap = lane._up_snapshot_take(rows, job, fresh=fresh)   # formhp-upck-1110: the header check's D2H already holds the format ids
            fids = np.ascontiguousarray(snap[:, sc._UP_FID_OFF:sc._UP_FID_OFF + 4]).view("int32").reshape(-1)
            return [int(k) for j, k in sel if int(fids[j]) not in (0, int(lane.fmt_id or 0))]

        bad = _bad(idx)
        if bad and lane._rereads_on():   # merge M3 (formhp-v100-visibility-1107): ONE look again behind the flush before a stamp refuses the lane for good
            lane._vis_flush("lane-up-ack-reread")
            bad = _bad([(j, k) for j, k in idx if int(k) in set(bad)], fresh=True)
            lane.vis.note_reread("lane-up-ack", not bad, ctx=f"seat {lane.seat} job {job}", on_ok="lane stays ON", on_bad="FALLBACK")  # before the raise
        if bad:
            lane.fx["refused_checksum"] += len(bad)
            _fx.refused("checksum", len(bad))
            why = f"UP seat {lane.seat} job {job} slots {bad}: stamped with another format than {lane.fmt!r}"
            lane._fall_back(why)
            raise LaneRefusedError(f"{MARK} FORMAT MISMATCH {why} -- not landed (the V100 lane is off for new plans, the seat uses the host mailbox)")

    @torch.no_grad()
    def _land_ack(lane, seat: int, job: int, runs: Sequence[Tuple[Sequence[int], int, Sequence[int], Any, Sequence[int]]]) -> int:
        """formhp-v100-up-1107: UP of a raw format = the receipt in the zone (header, format id) + the expert read from the HOST's own source into
        the destination slot (``up_source`` = the checkpoint through the format's own Marlin repack, the same bytes a LAND from the checkpoint
        writes). No payload came over the V100 link; nothing of the V100's memory is read."""
        _not_capturing("land_runs")
        flat: List[Tuple[int, int, int, Any, int]] = []
        for ks, layer, experts, block, addrs in runs:
            if not (len(ks) == len(experts) == len(addrs)):
                raise FormhpControlError(f"{MARK}: UP landing of seat {seat}: {len(ks)} slots, {len(experts)} experts, {len(addrs)} addresses")
            for k, e, a in zip(ks, experts, addrs):
                flat.append((int(k), int(layer), int(e), block, int(a)))
        n = len(flat)
        if n <= 0:
            return 0
        flat.sort(key=lambda t: t[0])
        if flat[-1][0] >= lane.up_slots:
            raise FormhpControlError(f"{MARK}: UP slot {flat[-1][0]} of seat {seat} is beyond the zone ({lane.up_slots} slots)")
        lane._vis_flush("lane-up-ack")   # merge M3: _land_ack returns before land_runs' flush -- the receipt rows are read behind it too
        k_lo, k_hi = flat[0][0], flat[-1][0]
        b = lane.up_offset(seat, k_lo)
        lane.up_offset(seat, k_hi)
        m = k_hi - k_lo + 1
        rows = lane.up_zone[b:b + m * lane.stride].view(m, lane.stride)
        lane._check_up_headers(seat, job, rows, [(k - k_lo, k, l, e) for k, l, e, _b, _a in flat])
        lane._verify_ack(seat, job, rows, [(k - k_lo, k) for k, _l, _e, _b, _a in flat])
        for _k, layer, e, blk, addr in flat:
            fields, exact = lane.up_source(layer, e)
            sc.block_write(blk, addr, fields, exact)
        lane.xfer["up_local"] = lane.xfer.get("up_local", 0) + n
        return n * _HDR

    @torch.no_grad()
    def _land_read(lane, seat: int, job: int, flat: Sequence[Tuple[int, int, int, Any, int]]) -> int:
        raise FormhpControlError(f"{MARK}: UP slot {[t[0] for t in flat][:4]} of seat {seat} is beyond the zone ({lane.up_slots} slots) -- the host "
                                 "never reads the V100's BAR1")

    @torch.no_grad()
    def land_runs(lane, seat: int, job: int, runs: Sequence[Tuple[Sequence[int], int, Sequence[int], Any, Sequence[int]]]) -> int:
        if lane.raw and not lane.up_ack:
            raise LaneRefusedError(f"{MARK}: seat {seat}: UP of {lane.fmt} experts is not served by the lane (the host has no arena form of {lane.fmt} "
                                   "to land into -- marlin_refusal -- so there is nothing to land; DOWN only): the planned job is dropped")
        if lane.up_ack:
            return lane._land_ack(seat, job, runs)
        t0 = time.perf_counter()
        lane._vis_flush("lane-up-land")  # formhp-v100-visibility-1107: the V100's rows ARRIVED (its fence read); visible before the zone is read
        moved = sc.SwapBar1Lanes.land_runs(lane, seat, job, runs)
        n = sum(len(r[0]) for r in runs)
        v = getattr(lane, "vis", None)
        if v is not None and v.n["flush"] and v.n["flush"] % 64 == 0:  # FEATURE-EFFECT: the first flush and every re-read log themselves (RdmaVis)
            logger.info("%s", v.effect_line())
        if n:
            lane.fx["up_halves"] += n
            lane.fx["up_bytes"] += int(moved)
            _fx.note_up(lane.seat, lane.link_class, n, int(moved), 0.0)  # halves / bytes only: the local scatter is not the V100 link (rate: note_up_wire)
        return moved

    def _check_up_headers(lane, seat: int, job: int, rows: torch.Tensor, want: Sequence[Tuple[int, int, int, int]]) -> None:
        try:
            try:
                sc.SwapBar1Lanes._check_up_headers(lane, seat, job, rows, want)
            except FormhpControlError:
                if not lane._rereads_on():
                    raise
                # formhp-v100-visibility-1107: ONE look again behind the flush before a header is called torn (its valid word is the LAST write of the push)
                lane._vis_flush("lane-up-hdr-reread")
                try:
                    sc.SwapBar1Lanes._check_up_headers(lane, seat, job, rows, want)
                except FormhpControlError:
                    lane.vis.note_reread("lane-up-hdr", False, ctx=f"seat {lane.seat} job {job}", on_bad="FALLBACK")  # logged before the raise
                    raise
                lane.vis.note_reread("lane-up-hdr", True, ctx=f"seat {lane.seat} job {job}", on_ok="lane stays ON")
        except LaneRefusedError:
            raise
        except FormhpControlError as exc:  # a torn / foreign header: a refusal of the job (review A3/A5), never a disabled cascade
            lane.fx["refused_checksum"] += 1
            _fx.refused("checksum")
            lane._fall_back(f"UP seat {lane.seat} job {job}: {exc}")
            raise LaneRefusedError(f"{MARK} UP zone of seat {lane.seat}: {exc} -- the V100 lane is off for new plans") from exc

    @torch.no_grad()
    def check_zone(lane, seat: int, job: int, ks: Sequence[int], layer: int, experts: Sequence[int]) -> None:
        """The pushed rows of ``ks`` (header (job, layer, expert, valid) and checksum words) checked in the host-owned zone WITHOUT landing them: the
        staging of a pair job calls it before any COMMIT part, so a torn row drops the job instead of tearing a commit (review A3)."""
        ks = [int(k) for k in ks]
        if not ks:
            return
        if lane.raw and not lane.up_ack:   # merge M2: the raw refusal first, no flush for a job that is refused anyway
            raise LaneRefusedError(f"{MARK}: seat {seat}: UP of {lane.fmt} experts is not served by the lane (DOWN only)")
        lane._vis_flush("lane-up-check")  # formhp-v100-visibility-1107: behind the V100's ack of the PREPARE, before the zone's headers are read
        k_lo, k_hi = min(ks), max(ks)
        b = lane.up_offset(seat, k_lo)
        lane.up_offset(seat, k_hi)
        m = k_hi - k_lo + 1
        rows = lane.up_zone[b:b + m * lane.stride].view(m, lane.stride)
        lane._check_up_headers(seat, job, rows, [(k - k_lo, k, layer, e) for k, e in zip(ks, experts)])
        if lane.up_ack:
            lane._verify_ack(seat, job, rows, [(k - k_lo, k) for k in ks])
        else:
            lane._verify_up(seat, job, rows, [(k - k_lo, k) for k in ks])

    def note_up_wire(lane, n: int, seconds: float) -> None:
        """The V100 -> host direction measured at its link: ``n`` halves of this job over PREPARE sent -> acked (the V100's export + push into the
        zone; the ack is the peer's event) -- the rate FEATURE-EFFECT v100-lane judges, not the local scatter (review A9)."""
        nbytes = int(n) * lane.stride
        lane.fx["up_s"] += float(seconds)
        _fx.note_up_wire(lane.seat, lane.link_class, int(n), nbytes, float(seconds))

    def _fall_back(lane, why: str) -> None:
        if not lane.disabled:
            lane.disabled = why
            logger.error("%s FALLBACK seat %d: %s -- the V100 seat's host <-> V100 halves go through the host mailbox from the next plan on",
                         MARK, lane.seat, why)
            v = getattr(lane, "vis", None)
            if v is not None:  # formhp-v100-visibility-1107 FEATURE-EFFECT at the event that ends the lane
                logger.info("%s", v.effect_line())

    # -- the peer-side members of SwapBar1Lanes are not used here ----------------------------------------------------------------
    def rows(lane, seat: int, direction: int, k0: int, n: int) -> torch.Tensor:
        raise FormhpControlError(f"{MARK}: the V100's staging is read by the V100 peer process, not by the host")

    def label_str(lane) -> str:
        return (f"{lane.label}(seat={lane.seat} tier={lane.tier} {lane.bdf} slots={lane.slots} down={int(lane.fx['down_halves'])} "
                f"up={int(lane.fx['up_halves'])}{' OFF:' + lane.disabled if lane.disabled else ''})")

    # -- the lane's own numbers ---------------------------------------------------------------------------------------------------
    def gbps(lane, direction: str) -> float:
        b, s = (lane.fx["down_bytes"], lane.fx["down_s"]) if direction == "down" else (lane.fx["up_bytes"], lane.fx["up_s"])
        return (b / s / 1e9) if s > 0 else 0.0

    def on_line(lane) -> str:
        """FORMHP-V100-LANE ON, one per seat (Architekt-Regeln 3b): lane, direction, bytes/s."""
        return (f"{MARK} ON seat {lane.seat} tier {lane.tier} {lane.bdf} ({lane.link_class}): DOWN host -> V100 = copy-engine posted writes into "
                f"the V100's BAR1 staging ({lane.slots} slots x {lane.stride / 2**20:.2f} MiB, per chunk ONE copy -> 4-byte fence read -> each row's valid "
                f"-> fence on one stream = the PF1 put ring, plus an end-to-end checksum in 2 launches); UP V100 -> host = the V100 pushes into the "
                f"host-owned 5090 zone ({lane.up_slots} slots; payload -> fence read -> header) and the host lands locally; physics Soll >= "
                f"{SOLL_GBPS.get(lane.link_class, 3.7):.1f} GB/s per direction (= the link of the seat class); measured by FEATURE-EFFECT v100-lane "
                "(halves over the lane, MB/s, commits, named refusals) and, per job, FORMHP-SWAP-STEPS down_v100lane_seat*_{prep,gather,dev,wait} + link=")


#: the lane methods the ring / zone profile REPLACES (installed on the lane instance by ``RingZoneProfile.bind``)
RingZoneProfile.METHODS = tuple(
    n for n, v in vars(RingZoneProfile).items()
    if callable(v) and not isinstance(v, (staticmethod, classmethod)) and not n.startswith("__")
    and n not in ("bind", "up_nbytes", "up_want_ck", "fid_ok", "fid_bad"))

#: the sm70 seats (CardProfile.lane_profile == "ringzone")
RING_ZONE = RingZoneProfile()

PROFILES: Dict[str, LaneProfile] = {READBACK.name: READBACK, RING_ZONE.name: RING_ZONE}


def by_name(name: str) -> LaneProfile:
    try:
        return PROFILES[str(name)]
    except KeyError:
        raise ValueError(f"{MARK}: unknown lane profile {name!r} (known: {', '.join(PROFILES)})") from None


def ring_lane(codec: sc.MarlinPayloadCodec, slots: int, *, seat: int, tier: int, bdf: str, mapping: Any, up_zone: torch.Tensor,
              link_class: str = "x16", label: str = "v100lane", payload_bytes: Optional[int] = None, fmt: str = "nvfp4",
              payload_source: Optional[Callable[[int, int], torch.Tensor]] = None,
              up_source: Optional[Callable[[int, int], Tuple[Mapping[str, torch.Tensor], Tuple[float, float]]]] = None,
              profile: Optional[LaneProfile] = None) -> "sc.SwapBar1Lanes":
    """One seat's lane over a write-only peer window: THE shared lane class with the profile the seat's card names (``CardProfile.make_lane_profile``;
    default the ring / zone profile)."""
    return sc.SwapBar1Lanes(codec, slots, world=0, profile=profile or RING_ZONE, seat=seat, tier=tier, bdf=bdf, mapping=mapping, up_zone=up_zone,
                            link_class=link_class, label=label, payload_bytes=payload_bytes, fmt=fmt, payload_source=payload_source,
                            up_source=up_source)


def lane_for(mailbox: Any, seat: int) -> Optional["sc.SwapBar1Lanes"]:
    """The V100 lane of ``seat`` when it serves NEW plans (``None``: no lane, or it fell back to the mailbox)."""
    d = getattr(mailbox, "vlanes", None)
    ln = d.get(int(seat)) if d else None
    return None if ln is None or getattr(ln, "disabled", "") else ln
