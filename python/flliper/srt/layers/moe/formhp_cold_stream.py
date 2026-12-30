# SPDX-License-Identifier: Apache-2.0
"""Form B prefill: the cold (CPU-tier) experts stream to the host card instead of running on the CPU (formhp-prefill-1026).

Finding (formb18, boot ..._968218b548_1026_100822): a 4096-token prefill chunk took 14-17 s (~250-290 tok/s). Every prefill
window (T > the door's 8 rows) sent its ~90-108 cold experts per layer to ``ColdWavePrefill`` over the AVX2 CPU engine,
SYNCHRONOUSLY and BEFORE the host tier and the peer puts: ~9000 row x expert products per layer at 23.5 us each (CPU-only
bench, compute bound from 8 rows on) = ~210 ms per layer = ~10 s per chunk, with the 5090 and both 3080s idle. The same
window, ~1 s long, also tripped the door poller's 1 s in-round REQ deadline and killed the rank.

What this module adopts is Basalt's prefill LAYOUT (jesdga95/basalt, MIT; reference ``src/prefill/prefill.cpp`` 60-120:
``STAGE`` 32-slot host->device ring, ``stream_all_min`` 6144, ``ring_slots``) on OUR kernels, not Basalt's code:

* the bytes come straight out of the CPU tier's own arena (one mmap per layer, ``formhp_cpu_tier.CpuTier.place``),
  registered with ``cudaHostRegister`` once at construction, so the copy engine DMAs them without a CPU copy (Basalt's
  arena pins its experts the same way; an unregistered arena still works, the driver stages it, slower);
* a prefill window's cold experts go through a ring of ``wave`` slots on the host card, double buffered: the copy of wave
  i+1 runs on a side stream while wave i is converted and computed (Basalt: "a slot is copied into again only once the
  group that read it has run");
* chunks below ``stream_all_min`` stage only the ROUTED cold experts (one device->host read of the unique rows); from
  ``stream_all_min`` on every cold expert of the layer streams in fixed order without that read (Basalt: "nearly every
  expert is routed at such a chunk");
* conversion ggml -> Marlin on the card (``nvfp4_expert_layout_kernels.ggml_gate_up_to_marlin_gpu``, the WP15 B2 Triton
  kernels, bit-exact vs the torch reference) and the host tier's Marlin W4A16 call (``marlin_masked_moe``, ``filtered``),
  so a cold expert computes exactly as it would after a swap onto the host card;
* the CPU door computes nothing in prefill (it still receives its empty request: the door is dense).

``FormhpHostRuntime`` calls :meth:`GpuStreamColdWave.__call__` for prefill windows AFTER the peers got their requests
(the peers compute meanwhile) and falls back to the CPU cold wave for that window, by name, if the stream raises.

:class:`PrefillClock` is the prefill instrument (``FORMHP-PREFILLCLOCK``, one line per prefill round): the decode
``FORMHP-HOSTCLOCK`` counts prefill windows but times none of their stages.
"""

from __future__ import annotations

import collections
import contextlib
import ctypes
import dataclasses
import logging
import math
import os
import sys
import threading
import time
import weakref
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from flliper.srt import formhp_fresh_fill as _fresh
from flliper.srt import formhp_f2gil as _f2gil  # formhp-f2gil-1109: GIL share of the gaps between the MoE windows (measurement only)
from flliper.srt import formhp_gilclock as _gilclock  # formhp-f2gil-1109: acc_ns (the clock itself is formhp-pfgil-1028)
from flliper.srt import formhp_pass_tally as _tally  # FORMHP-PASS-TALLY: who computed which expert
from flliper.srt import formhp_pf_line as _pfline  # qwen-1223: the named steps of a marked wide pass (FORMHP-PFLINE)
from flliper.srt import formhp_pfgap_where as _pfgap_where
from flliper.srt.layers.moe import formhp_copy_gate as _copy_gate  # nemochonk-422b-1225: a wave of experts in pieces
from flliper.srt.layers.moe import formhp_landed as _landed  # ds41-1228: experts no process registered
from flliper.srt.layers.moe.formhp_routed_ring import RoutedRing  # ds41-1228: the buffers of a routed pass
from flliper.srt.layers.moe.formhp_routed_ring import note_buffers as note_routed_buffers
from flliper.srt.layers.moe.formhp_routed_ring import on as routed_ring_kept
from flliper.srt.layers.moe import formhp_row_gen as _rowgen  # formhp-rmcp3-1104: the CPU row generation (the convert cache's key)
from flliper.srt.layers.moe import formhp_pflevel as _pfl
from flliper.srt.layers.moe import formhp_tier_calls as _tc  # ds41-1227: a window's rows in one call of the expert kernel

logger = logging.getLogger(__name__)

#: Basalt ``g_stream_all_min``: from this chunk size on every cold expert of the layer streams, routed or not
DEFAULT_STREAM_ALL_MIN = 6144
#: Basalt ``STAGE``: slots of one ring half (one wave)
DEFAULT_WAVE = 32
#: MiB of one form block of a stream-all layer on the card (Basalt: a fixed staging, whatever the prompt touches)
FORM_PIECE_MIB = 512.0


def ca_pair_rows(need: int, cold_experts: Optional[int] = None) -> int:
    """nemochonk-1219 (e15): the rows of ONE copy-ahead slot pair -- THE size, read by the allocation
    (``GpuStreamColdWave._ca_take_slot``) and by the boot plan's 'copy-ahead slots' post
    (``formhp_vram_ledger.copy_ahead_slots_book_mib``), so the two cannot disagree. A pair holds the estimated cold experts of ONE
    layer: never more than that layer has. ``need`` = rows asked for now, ``cold_experts`` = the most CPU-tier experts a layer
    holds (None = unknown: one wave, the size of before).

        max(need, min(DEFAULT_WAVE, cold_experts)), rounded up to 8

    It was ``max(need, 32)`` whatever lay cold: 3 pairs x 32 rows x 3.19 MiB = 306 MiB on Mistral Large 5 from the first fill, for 2
    cold experts a layer (8 rows a pair = 77 MiB). The Qwen operation (110 cold experts a layer) keeps its 32 rows = 253 MiB."""
    wave = int(DEFAULT_WAVE) if cold_experts is None else min(int(DEFAULT_WAVE), max(0, int(cold_experts)))
    cap = max(int(need), wave)
    return -(-cap // 8) * 8


#: the slot pairs a cold wave keeps (``GpuStreamColdWave._CA_SLOTS`` is this number: the fill, the reader and one in between)
CA_SLOT_PAIRS = 3


def ca_row_bytes(layer: Optional[int] = None) -> int:
    """nemochonk-1219 (e20): the bytes ONE row of a copy-ahead slot pair takes -- the ``gu`` row + the ``down`` row of ONE cold expert
    in the form the CPU tier holds it, i.e. the boot format's ``cpu_layer_bytes`` at the boot geometry (the size the host RAM
    ledger books a cold expert at: ``formhp_construct._ledger_bytes_of`` 'cold'). NOT ``formhp_plan.expert_layer_bytes`` (the card
    slot's price): the CPU rows of a grouped format are blocks of 16 code bytes + a 2-byte scale per 32 values, the card slot holds
    the scale in 1 byte -- Mistral Large 5: 3 538 944 B a row against 3 342 336 B a slot (+196 608 B = one byte per group).
    Device 20.12.2026: "FORMHP-COPYAHEAD SLOTS ON: 3 persistent pairs of 8 rows (81 MiB held ...)" beside the plan's "copy-ahead
    slots 77" -- 4 MiB allocated and not booked (18 MiB at 32 rows: 324 against 306)."""
    from flliper.srt import formhp_expert_format as _ef
    from flliper.srt import formhp_model_geometry as _fmg

    g = _fmg.boot_geometry()
    h = int(getattr(g, "hidden", 0) or 0) or 2560
    i = int(getattr(g, "moe_intermediate", 0) or 0) or 640
    return int(_ef.current().cpu_layer_bytes(h, i, layer))


def ca_pairs_bytes(cold_experts: Optional[int] = None, need: int = 0, pairs: Optional[int] = None) -> int:
    """nemochonk-1219 (e20): the bytes ALL copy-ahead slot pairs of a cold wave hold while a prefill round runs -- THE size for the
    boot plan's 'copy-ahead slots' post: ``pairs`` (None = :data:`CA_SLOT_PAIRS`) x :func:`ca_pair_rows` (``need``, ``cold_experts``)
    x :func:`ca_row_bytes`. Rows AND bytes a row from the one place the allocation reads (``GpuStreamColdWave._ca_take_slot``), so
    what is booked is what is allocated (an allocation that is not booked is the defect)."""
    n = int(CA_SLOT_PAIRS) if pairs is None else max(0, int(pairs))
    return n * int(ca_pair_rows(int(need), cold_experts)) * int(ca_row_bytes())
#: formhp-pfbw-1026: Basalt ``kPrefillRing`` / ``kPrefillRingDeep`` / ``kDeepRingTokens`` (src/prefill/prefill.cpp 83-88, MIT): the
#: stream-all ring's slots (one expert each) -- the copy engine runs this far ahead ACROSS layers, through the attention halves
DEFAULT_RING_SLOTS = 256
DEFAULT_RING_SLOTS_DEEP = 384
DEFAULT_DEEP_RING_TOKENS = 16384
#: formhp-coldh2d-1031: experts per buffer of a side call (a second call on a layer of the running ring round), double buffered:
#: 2 x 16 x 2.76 MB ~ 88 MB transient at most (the rescue of formb214 averaged ~19 experts a layer)
DEFAULT_SIDE_WAVE = 16
#: ``cudaHostRegisterPortable``
_HOST_REGISTER_PORTABLE = 1

__all__ = ["GpuStreamColdWave", "PinReport", "pin_cold_arenas", "PrefillClock", "reference_ggml_gate_up_to_marlin",
           "prefill_clock_from_env", "cold_stream_from_env", "DEFAULT_STREAM_ALL_MIN", "DEFAULT_WAVE", "bandwidth_line",
           "uplink_gbps", "UPLINK_GBPS_DEFAULT", "ring_groups_for"]


# ---------------------------------------------------------------------------------------------------------------------
# pinning the cold arenas
# ---------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class PinReport:
    arenas: int = 0          # distinct arena mappings found
    pinned: int = 0          # of them registered
    pinned_bytes: int = 0
    unmapped_experts: int = 0  # experts outside an arena mapping (hugepages off): copied pageable (driver-staged)
    failed: int = 0
    ms: float = 0.0
    error: str = ""
    pieces: int = 0          # nemochonk-422b-1224: registrations of an arena the driver did not take whole, and how many it was cut into
    pieces_of: int = 0
    keep: List[Any] = dataclasses.field(default_factory=list, repr=False)

    def line(self) -> str:
        return (f"arenas={self.pinned}/{self.arenas} pinned_gib={self.pinned_bytes / 2**30:.2f} ms={self.ms:.0f} "
                f"unmapped_experts={self.unmapped_experts} failed={self.failed}" + (f" pieces={self.pieces}/{self.pieces_of}" if self.pieces_of else "")
                + (f" error={self.error}" if self.error else ""))


def _foreach_on() -> bool:
    """formhp-pfcold-1028: FLLIPER_FORMHP_PEER_COLD_FOREACH -- cold rows host -> card as ONE _foreach_copy_ per wave/layer."""
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_FORMHP_PEER_COLD_FOREACH.get())


#: nemochonk-422b-1224: bytes of one registration when the driver does not take an arena whole (0 = whole or not at all, as before)
PIN_PIECE_ENV, PIN_PIECE_MIB = "FLLIPER_FORMHP_COLD_PIN_PIECE_MIB", 2048
_PAGE = 4096


def _pin_piece_bytes() -> int:
    try:
        return max(0, int(os.environ.get(PIN_PIECE_ENV, "") or PIN_PIECE_MIB)) << 20
    except ValueError:
        return PIN_PIECE_MIB << 20


def _pin_pieces_on() -> bool:
    return _pin_piece_bytes() > 0


def pin_cuts(blobs: Sequence[Tuple[int, int]], addr: int, size: int, piece: int, page: int = _PAGE) -> List[Tuple[int, int]]:
    """[(address, bytes)] of the pieces of ``[addr, addr + size)``: about ``piece`` bytes each, cut only on a page boundary where a blob begins and none lies across -- a copy
    reads one blob, and a range over two registrations is no pinned range to the driver. ``blobs`` = (address, bytes) of every matrix in the arena."""
    end, cuts, last, reach = int(addr) + int(size), [int(addr)], int(addr), int(addr)
    for p, n in sorted((int(p), int(n)) for p, n in blobs if int(addr) <= int(p) < int(addr) + int(size)):
        if p % page == 0 and p >= reach and p - last >= int(piece):
            cuts.append(p)
            last = p
        reach = max(reach, p + n)
    return [(a, b - a) for a, b in zip(cuts, cuts[1:] + [end])]


#: nemochonk-422b-1225: what the driver did not take is kept in RAM all the same; 0 = the host may page it out, as before
LOCK_REST_ENV = "FLLIPER_FORMHP_COLD_LOCK_REST"


def lock_rest(cuts: Sequence[Tuple[int, int]], mlock: Optional[Callable[[int, int], int]] = None) -> int:
    """``mlock`` the pieces of the arena that are not registered. Registered pages cannot be paged out, these could: 3.5 of 79.9 GiB of the 422B's experts, on a host whose RAM is full; an expert
    read back from the swap holds the round for as long as the disk takes. -> bytes locked; a refusal is named, never raised."""
    if str(os.environ.get(LOCK_REST_ENV, "1") or "1").strip().lower() in ("0", "false", "off", "no"):
        return 0
    if mlock is None:
        import ctypes

        lib = ctypes.CDLL(None, use_errno=True)

        def mlock(a: int, b: int) -> int:
            return 0 if lib.mlock(ctypes.c_void_p(a), ctypes.c_size_t(b)) == 0 else (ctypes.get_errno() or -1)
    got, bad = 0, 0
    for a, b in cuts:
        rc = int(mlock(int(a), int(b)))
        got, bad = got + (int(b) if rc == 0 else 0), bad or rc
    logger.info("FORMHP-COLDSTREAM LOCK REST: %.2f of %.2f GiB the driver did not register are locked in RAM%s (%s=0 = they may be paged out)", got / 2**30, sum(int(b) for _a, b in cuts) / 2**30,
                "" if not bad else f", errno {bad}", LOCK_REST_ENV)
    return got


#: nemochonk-422b-1225: what the arena leaves the driver to pin for everybody else (K/V staging, the disk's buffers, torch's pinned pool), and from which share of the host's RAM on an arena is taken to
#: reach that limit. The driver pins only so much for a process: 76.6 GiB of arena went in ONE call, and the first 10 MiB behind it were refused -- "append failed (CUDA error 2)", no start.
SPARE_PIN_BYTES, LARGE_ARENA = 1 << 30, 0.5


def _large_arena(size: int) -> bool:
    try:
        return int(size) > LARGE_ARENA * os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError):
        return False


def _pin_pieces(cpu_arenas: Mapping[int, Sequence[Any]], mm: Any, addr: int, size: int, register: Callable[[int, int], int], unregister: Optional[Callable[[int], int]] = None) -> Tuple[int, int, int]:
    """The arena piece by piece: (bytes registered, pieces registered, pieces). Device nacht24 .. nacht34: the 5090's rank asked for 86.8 GB in one call and got error 2 (memory), the
    arena stayed pageable: 8 - 10 GB/s out of RAM instead of 16 (27 at best), and 9 ms of the scheduler thread for every expert that goes to the 5090 instead of 1.7. The first
    piece the driver refuses ends it: what is registered stays, the rest is copied as before."""
    blobs = []
    for experts in cpu_arenas.values():
        for e in experts:
            if getattr(e, "_arena", None) is mm:
                for t in (getattr(e, "gu", None), getattr(e, "down", None)):
                    if t is not None:
                        blobs.append((int(t.data_ptr()), int(t.numel() * t.element_size())))
    cuts, got, n = pin_cuts(blobs, addr, size, _pin_piece_bytes()), 0, 0
    if len(cuts) < 2:
        return 0, 0, len(cuts)
    for a, b in cuts:
        if int(register(a, b)) != 0:
            break
        got, n = got + b, n + 1
    if unregister is not None and n > 0 and (n < len(cuts) or _large_arena(size)):
        # the last pieces go back until SPARE_PIN_BYTES are free below what the driver took (a refused piece says nothing about how much was left)
        from flliper.srt.formhp_registered import leave

        free, need = 0, leave(SPARE_PIN_BYTES)                       # (and what still grows: the K/V and the states in host RAM)
        while n > 1 and free < need:
            if int(unregister(cuts[n - 1][0])) != 0:
                break
            n, got, free = n - 1, got - cuts[n - 1][1], free + cuts[n - 1][1]
        logger.info("FORMHP-COLDSTREAM PIN SPARE: %.2f GiB of the arena given back, the driver keeps room to pin other things", free / 2**30)
    if n < len(cuts):
        lock_rest(cuts[n:])
    logger.info("FORMHP-COLDSTREAM PIN PIECES: the arena of %.2f GiB is registered in pieces: %d of %d, %.2f GiB (%s = MiB of a piece, 0 = whole or not at all)", size / 2**30, n, len(cuts),
                got / 2**30, PIN_PIECE_ENV)
    return got, n, len(cuts)


def pin_cold_arenas(cpu_arenas: Mapping[int, Sequence[Any]], register: Optional[Callable[[int, int], int]] = None) -> PinReport:
    """``cudaHostRegister`` every distinct arena mapping (``ExpertGGML._arena``) of the CPU tier, once. ``register(addr, size)``
    returns a cudaError code (0 = ok); injectable for CPU tests. A failure is counted and named, never raised: the copy then
    reads pageable memory (the driver stages it)."""
    rep = PinReport()
    seen: Dict[int, Any] = {}
    for experts in cpu_arenas.values():
        for e in experts:
            mm = getattr(e, "_arena", None)
            if mm is None:
                rep.unmapped_experts += 1
                continue
            seen.setdefault(id(mm), mm)
    rep.arenas = len(seen)
    if not seen:
        return rep
    unregister, given = None, register
    if register is None:
        cudart = torch.cuda.cudart()

        def unregister(addr: int) -> int:
            err = cudart.cudaHostUnregister(addr)
            return int(getattr(err, "value", err))

        def register(addr: int, size: int) -> int:
            from flliper.srt.layers.moe.formhp_transport import is_registered_range

            if is_registered_range(addr, size):
                return 0   # formhp-peerzc-1031: the zero-copy assist's format path registered this very mapping (Portable | Mapped) first
            err = cudart.cudaHostRegister(addr, size, _HOST_REGISTER_PORTABLE | 2)      # (2 = mapped: kernels read the rows in place, formhp_ram_share.OwnShare)
            code = int(getattr(err, "value", err))
            if code:  # formhp-va208-1026: tolerated (pageable copies) -> named + cleared, never inherited by torch
                from flliper.srt.formhp_registered import refused
                from flliper.srt.utils.cuda_tolerated import tolerate

                refused("a cold arena", size, code, tolerate(f"cudaHostRegister(cold arena {addr:#x}, {size} B)", code,
                                                             consequence="this arena stays pageable (the driver stages its copies)", log=None))
            return code

    t0 = time.perf_counter()
    from flliper.srt.layers.moe import formhp_peer_cold as _fpc

    share = _fpc.SHARE.get("share")
    for mm in seen.values():
        if share is not None and getattr(share, "keep", None) is mm:
            # ds41-1227: once a process, whoever asks first (FORMHP-RAM-SHARE's own share reads the rows in place)
            got = sum(n for _o, n in _fpc.register_share(share, None if given is None else (lambda p, n: int(given(p, n)) == 0)))
            if got <= 0:
                rep.failed, rep.error = rep.failed + 1, rep.error or "the driver refused the shared rows"
                continue
            rep.pinned, rep.pinned_bytes = rep.pinned + 1, rep.pinned_bytes + got
            if len(share.spans) > 1 or got < share.size:
                rep.pieces, rep.pieces_of = rep.pieces + len(share.spans), rep.pieces_of + share.spans_of
            continue
        try:
            buf = ctypes.c_char.from_buffer(mm)  # the export also keeps the mapping from being closed while registered
            addr, size = ctypes.addressof(buf), len(mm)
            code = -1 if unregister is not None and _pin_pieces_on() and _large_arena(size) else int(register(addr, size))      # (-1: in pieces at once, never to the driver's limit)
        except Exception as exc:  # noqa: BLE001 -- named, never raised
            rep.failed += 1
            rep.error = rep.error or f"{type(exc).__name__}: {exc}"[:200]
            continue
        if code != 0:
            got = _pin_pieces(cpu_arenas, mm, addr, size, register, unregister) if _pin_pieces_on() else (0, 0, 0)
            if got[0] <= 0:
                rep.failed += 1
                rep.error = rep.error or f"cudaHostRegister error {code}"
                continue
            rep.pieces, rep.pieces_of, rep.pinned = rep.pieces + got[1], rep.pieces_of + got[2], rep.pinned + 1
            rep.pinned_bytes += got[0]
            rep.keep.append(buf)
            continue
        rep.pinned += 1
        rep.pinned_bytes += size
        rep.keep.append(buf)
    rep.ms = (time.perf_counter() - t0) * 1000.0
    return rep


# ---------------------------------------------------------------------------------------------------------------------
# reference conversion (CPU tests): the established chain ggml -> native -> Marlin of nvfp4_expert_layouts
# ---------------------------------------------------------------------------------------------------------------------
def reference_ggml_gate_up_to_marlin(w13_gate_up: torch.Tensor, w2: torch.Tensor, gs13: torch.Tensor, gs2: torch.Tensor):
    """Torch reference of ``ggml_gate_up_to_marlin_gpu``: per expert ``ggml_to_native`` ([gate, up] rows, row-major scales)
    -> ``NativeExpertBlock`` ([up, gate], swizzled) -> ``native_to_marlin``."""
    from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl

    w13n, s13n, w2n, s2n = [], [], [], []
    for e in range(int(w13_gate_up.shape[0])):
        w, s = nl.ggml_to_native(w13_gate_up[e].cpu())
        w13n.append(w)
        s13n.append(s)
        w, s = nl.ggml_to_native(w2[e].cpu())
        w2n.append(w)
        s2n.append(s)
    nb = nl.native_block_from_checkpoint(torch.stack(w13n), torch.stack(w2n), torch.stack(s13n), torch.stack(s2n),
                                         gs13.cpu(), gs2.cpu())
    return nl.native_to_marlin(nb)


def _default_convert():
    """formhp-expfmt-1030: the boot's expert format's ggml -> Marlin converter on the card (NVFP4: the WP15 B2 Triton kernels
    ``ggml_gate_up_to_marlin_gpu``; INT4 g128: ``int4_expert_layouts.ggml_i4_gate_up_to_marlin``, one torch gather per tensor)."""
    from flliper.srt import formhp_expert_format as _ef

    _ef.current().stage_kernel("cold")  # FormatStageRefused: no cold-ring converter for this format -> the stream is not built
    return _ef.current().cold_convert()


def _slot_buf(role: str, n: int, row_shape, device):
    """formhp-ggufpad-1031: ``n`` ring / side slots of field ``role`` laid out by the boot's format (``ExpertFormat.slot_buffer``: GGUF
    zeroed guard rows behind a slot whose K the llama.cpp MMQ step reads past; every other format ``torch.empty`` as before)."""
    from flliper.srt import formhp_expert_format as _ef

    return _ef.current().slot_buffer(role, int(n), tuple(row_shape), device)


def _fp4_codes() -> bool:
    from flliper.srt import formhp_expert_format as _ef

    return bool(_ef.current().fp4_tensor_cores)


def _tier_sums(block, h, slots, w):
    from flliper.srt.layers.moe.formhp_marlin_grouped import marlin_masked_moe

    return marlin_masked_moe(h, block, slots.to(torch.int32).contiguous(), w.to(torch.float32).contiguous())


def _default_tier_fn(block, h, slots, w):
    return _tier_sums(block, h, slots, w).to(torch.float32)


def _may_add(said: Optional[bool]) -> bool:
    """:attr:`GpuStreamColdWave.adds_direct`, or what the switch says now."""
    from flliper.srt.expfmt.kernel_impl import gguf_tiles

    return gguf_tiles.add_on() if said is None else bool(said)


# ---------------------------------------------------------------------------------------------------------------------
# timing spans: CUDA events on a card (read once, at the window end), perf_counter on the CPU
# ---------------------------------------------------------------------------------------------------------------------
class _Spans:
    def __init__(self, cuda: bool, enabled: bool = True):
        self.cuda = cuda
        self.enabled = enabled
        self.pending: List[Tuple[str, Any, Any]] = []
        self.host: Dict[str, float] = {}

    def mark(self, stream: Any = None) -> Any:
        if not self.enabled:
            return None
        if not self.cuda:
            return time.perf_counter()
        ev = torch.cuda.Event(enable_timing=True)
        ev.record(stream) if stream is not None else ev.record()
        return ev

    #: unread CUDA event pairs kept at most (nobody reading them -- instrument off -- must not grow a list per window)
    MAX_PENDING = 8192

    def add(self, kind: str, a: Any, b: Any) -> None:
        if a is None or b is None:
            return
        if self.cuda:
            if len(self.pending) >= self.MAX_PENDING:
                self.pending.clear()
            self.pending.append((kind, a, b))
        else:
            self.host[kind] = self.host.get(kind, 0.0) + (b - a) * 1000.0

    def resolve(self) -> Dict[str, float]:
        out = dict(self.host)
        if self.pending:
            self.pending[-1][2].synchronize()
            for kind, a, b in self.pending:
                b.synchronize()
                out[kind] = out.get(kind, 0.0) + float(a.elapsed_time(b))
        self.pending.clear()
        self.host.clear()
        return out


# ---------------------------------------------------------------------------------------------------------------------
# when a prefill window streams EVERY live cold row (prefetched one layer ahead) instead of its routed rows
# ---------------------------------------------------------------------------------------------------------------------
class StreamAllPolicy:
    """formhp-prefill3-1026: the stream-all threshold is MEASURED, not the fixed 6144.

    formb33 (boot ..._02c97493d6_1026_153918): 1088-2240-token chunks ran routed-only (below 6144): one device->host read per
    layer for the routed rows, and every card's upload of layer l's cold rows waited for layer l's router -- ~340 ms of upload
    per chunk on each card NOT overlapped (peers waiting 420-530 ms of a 860-1090 ms chunk), 879-1764 tok/s. A stream-all window
    needs no read and its upload of layer l + 1 runs under layer l (host ring prefetch + the peers' pre-assigned share), at the
    price of the live rows that are not routed. The routed FRACTION of the live cold rows grows with the chunk (formb33: ~60 %
    at 1152 rows): streaming all costs at most 1 / frac x the routed bytes, all of them overlapped.

    The model: a live cold expert is routed in a ``T``-row window with probability ``f(T) = 1 - (1 - q)^T``; ``q`` is fitted per
    routed round (sum routed / sum live over its windows) as an exponential average. A window streams all from the ``T`` where
    ``f(T) >= frac`` (``FLLIPER_FORMHP_COLD_STREAM_ALL_FRAC``, default 0.5: at most twice the routed bytes), bounded by
    ``floor`` and by the configured ``FLLIPER_FORMHP_COLD_STREAM_ALL_MIN`` (the cap, and the start value until a round was
    measured). The threshold changes only at a round end and is written to every ``targets`` object's ``stream_all_min`` (the
    host's cold stream and the three-card split), so a round never mixes rules. One line per change.

    START (formb40/41 fix): the threshold used to start at the cap (6144) until a routed round was measured -- so the boot's
    first, largest chunk (4928 rows) ran routed, every later chunk of those boots was below the fitted threshold, and the peers'
    prefetch of layer + 1 never had a stream-all window (``prefetch_hits=0`` on metal). ``q`` is now SEEDED with the measured
    rate of formb40/41 (``SEED_Q``: 0.000368 at 4928 rows, 0.000443 at 1698 -> 0.0004 -> threshold 1792); the first routed
    round's measurement REPLACES the seed (then the exponential average), exactly like the START_* rates of the split."""

    EWMA = 0.3
    #: measured q of formb40/41 (FORMHP-COLDSTREAM stream-all threshold lines): the seed until this boot measured a routed round
    SEED_Q = 0.0004

    #: formhp-streamprice-1103 (Paket 2a): the measured PASS PRICE of the two modes decides where the model's threshold and the measurement disagree.
    #: Evidence 230au: 448-640 rows routed 824 ms (n=94, prefix 160k) against stream-all 1285 ms (n=144, prefix 232k) -- the band's passes were
    #: 300-450 ms dearer in stream-all, because the fixed FRAC 0.5 reads "half the live rows routed" as "stream", and streaming everything moves
    #: up to twice the routed bytes. Price = ms per row of a plain pass of a (log2 width bucket, prefix class, mode) cell; the verdict of a bucket
    #: needs BOTH modes measured (``PRICE_MIN_N`` passes each) in the same prefix class, else the model (FRAC) keeps deciding.
    PRICE_KEEP = 8
    PRICE_MIN_N = 2
    #: a mode must be this much cheaper per row (ratio of the two medians) to win; inside the band the model decides
    PRICE_MARGIN = 0.03
    #: passes of one cell compare at the same width: only rows within these factors of the cell's median width count
    PRICE_WIDTH_LO = 0.8
    PRICE_WIDTH_HI = 1.25
    #: prefix classes (cells of the staged prefix at the pass: < 150k / 150-300k / > 300k)
    PREFIX_EDGES = (150_000, 300_000)
    #: EXPLORATION (bounded; review W2): the mode not running a bucket is run at most ``EXPLORE_PER_BUCKET`` passes in a bucket that has NO pass of it,
    #: only for widths in [EXPLORE_MIN_ROWS, EXPLORE_MAX_ROWS) -- below 256 rows (K3: a short turn at a long prefix pays +500...800 ms in stream-all) and
    #: from 1300 rows (K4: a routed pass there costs about +0.5 s) it never runs -- and only while the known cost stays within ``EXPLORE_COST_FRAC`` of
    #: the prefill wall seen (floor ``EXPLORE_WALL_FLOOR_MS``: the first minutes may spend a few seconds)
    EXPLORE_PER_BUCKET = 2
    EXPLORE_MIN_ROWS = 256
    EXPLORE_MAX_ROWS = 1300
    EXPLORE_COST_FRAC = 0.02
    EXPLORE_WALL_FLOOR_MS = 120_000.0
    EXPLORE_TOTAL = 12

    def __init__(self, cap: int, *, frac: float = 0.5, floor: int = 256, grid: int = 64,
                 emit: Optional[Callable[[str], None]] = None, q_seed: Optional[float] = None, priced: bool = True, explore: bool = True):
        self.cap = max(1, int(cap))
        self.frac = min(0.99, max(0.01, float(frac)))
        self.floor = max(1, min(int(floor), self.cap))
        self.grid = max(1, int(grid))
        self.q: Optional[float] = None
        self.q_seed = self.SEED_Q if q_seed is None else float(q_seed)
        self.measured = False
        self.targets: List[Any] = []
        self.emit = emit if emit is not None else logger.info
        self._round: List[Tuple[int, int, int]] = []
        self.rounds = 0
        self.f_bucket: Dict[int, float] = {}
        self._seen: set = set()
        self.priced = bool(priced)
        self.explore_on = bool(explore) and self.priced
        #: (bucket, prefix class, mode) -> [(rows, wall ms)] of the last PRICE_KEEP plain passes
        self.price: Dict[Tuple[int, int, str], List[Tuple[int, float]]] = {}
        self.explored: Dict[int, int] = {}            # bucket -> exploration passes run
        self.explore_passes = 0
        self.explore_extra_ms = 0.0                   # known cost: pass wall minus the native mode's median wall at that width
        self.explore_cost_unknown = 0                 # exploration passes whose native price was not known (cost not countable)
        self.wall_seen_ms = 0.0
        self.passes_seen = 0
        self.blocked: Dict[str, int] = {}             # why an exploration did not run -> count
        self._blocked_said: Dict[str, int] = {}
        self._cur: Optional[Dict[str, Any]] = None    # the round in flight: mode, T, prefix class, forced
        self._verdict_said: Dict[int, str] = {}
        self._against_said: set = set()               # (bucket, prefix class, mode) of the passes that ran against the threshold: one line each
        self.price_changes = 0
        self._cv: Dict[Tuple[int, int], Optional[Tuple[str, float, int]]] = {}   # cell verdict cache
        self._bv: Dict[int, Optional[Tuple[str, float, int]]] = {}               # bucket verdict cache
        self.explore_refunded = 0
        self.class_overrides = 0
        self.not_plain = 0
        #: ds41-1227 (formhp_stream_learn): the measured windows (a model whose pass costs its distinct experts; None = the price of whole passes), whether a streamed piece of so many rows runs in ranges,
        #: this build's entry in the file
        self.windows: Any = None
        self._since: Dict[Tuple[str, int], int] = {}      # (the way that lost, half an octave) -> passes there since it was looked at again (:meth:`_look_again`)
        self.looks_again = 0
        self.waves: Optional[Callable[[int], bool]] = None
        self.shelf: Any = None
        self.kept = False       # passes of an earlier start are in the price table
        self._here: set = set() # (bucket, prefix class, mode) a pass of THIS start has measured
        self.threshold = self._threshold_curve() if self.q_seed > 0 else self.cap

    def _threshold_of(self, q: float) -> int:
        if q <= 0:
            return self.cap
        want = int(math.ceil(math.log(1.0 - self.frac) / math.log(1.0 - min(q, 0.999999))))
        want = -(-want // self.grid) * self.grid
        return min(self.cap, max(self.floor, want))

    def add_target(self, t: Any) -> None:
        """Register an object whose ``stream_all_min`` follows the threshold (set to the current one at once)."""
        self.targets.append(t)
        t.stream_all_min = self.threshold

    def observe(self, T: int, routed: int, live: int, layer: Optional[int] = None) -> None:
        """One routed window. With ``layer``: the FIRST observation of a layer in a round counts (the CPU split observes all
        cold rows before the streamed paths see only their heavy part)."""
        if T <= 0 or live <= 0:
            return
        if layer is not None:
            if layer in self._seen:
                return
            self._seen.add(layer)
        self._round.append((int(T), int(routed), int(live)))

    # formb43: one 57-row round (f = 0.16) gave q = 0.003 and dropped the threshold 1792 -> 256 -- a single q cannot
    # describe a skewed heat (f(57) = 0.16, f(1698) = 0.65, f(4928) = 0.84 imply q = 0.0030 / 0.00062 / 0.00037). The fraction is
    # therefore kept PER log2 BUCKET of T (exponential average per bucket); f(T) interpolates linearly in log2 T between measured
    # buckets, falls back to the seed curve 1 - (1 - q_seed)^T for buckets never measured, and is made non-decreasing. A tiny
    # round now moves only its own bucket.
    @staticmethod
    def _bucket(T: int) -> int:
        return int(round(math.log2(max(1, int(T)))))

    def _f_table(self) -> Tuple[List[float], List[float]]:
        """(xs, ys) of the non-decreasing f(log2 T) interpolation points -- built once per state of ``f_bucket`` (Paket 2a, review: ``f_of`` rebuilt
        it on every call, ~93 calls per ``_threshold_curve``)."""
        key = (tuple(self.f_bucket.items()), self.q_seed, self.cap)
        tab = self.__dict__.get("_ftab")
        if tab is not None and tab[0] == key:
            return tab[1], tab[2]
        pts: Dict[int, float] = dict(self.f_bucket)
        meas = sorted(self.f_bucket)
        for b in range(0, self._bucket(self.cap) + 2):
            if b in pts:
                continue
            if self.q_seed > 0:  # an unmeasured bucket: the seed curve (a tiny round must not speak for big chunks)
                pts[b] = 1.0 - (1.0 - self.q_seed) ** (2.0 ** b)
            elif meas:  # no seed: the single-q curve anchored at the nearest measured bucket
                m = min(meas, key=lambda x: abs(x - b))
                fm = min(0.999999, self.f_bucket[m])
                q = 1.0 - (1.0 - fm) ** (1.0 / (2.0 ** m))
                pts[b] = 1.0 - (1.0 - q) ** (2.0 ** b)
        xs = sorted(pts)
        ys, run = [], 0.0
        for x in xs:  # non-decreasing in T
            run = max(run, pts[x])
            ys.append(run)
        xs_f = [float(x) for x in xs]
        self.__dict__["_ftab"] = (key, xs_f, ys)
        return xs_f, ys

    def f_of(self, T: int) -> float:
        xs, ys = self._f_table()
        if not xs:
            return 0.0
        lt = math.log2(max(1, int(T)))
        if lt <= xs[0]:
            return ys[0]
        if lt >= xs[-1]:
            return ys[-1]
        for i in range(1, len(xs)):
            if lt <= xs[i]:
                t = (lt - xs[i - 1]) / float(xs[i] - xs[i - 1])
                return ys[i - 1] + t * (ys[i] - ys[i - 1])
        return ys[-1]

    def _model_streams(self, T: int) -> bool:
        return self.f_of(T) >= self.frac

    # ---- Paket 2a: the pass price -------------------------------------------------------------------------------------
    @classmethod
    def pbucket(cls, T: int) -> int:
        """The PRICE bucket of a width: the log2 bucket (as the model's), cut at EXPLORE_MAX_ROWS (1300, the K4 border): 2 x log2 bucket + (T >= 1300).
        A verdict measured below 1300 rows never decides a width from 1300 on (review M5: 2^10 = 724..1447 ran across the border)."""
        return 2 * int(round(math.log2(max(1, int(T))))) + (1 if int(T) >= cls.EXPLORE_MAX_ROWS else 0)

    @staticmethod
    def pb_txt(pb: int) -> str:
        return f"2^{pb // 2}{'(>=1300)' if pb % 2 else ''}"

    @classmethod
    def prefix_class(cls, prefix: Optional[int]) -> int:
        p = int(prefix or 0)
        return sum(1 for e in cls.PREFIX_EDGES if p >= e)

    def _cell_price(self, key: Tuple[int, int, str], ref_rows: float) -> Optional[Tuple[float, int]]:
        """(median ms per row, n) of the cell's passes whose rows lie within PRICE_WIDTH_LO..HI of ``ref_rows``; None = fewer than PRICE_MIN_N."""
        vals = sorted(w / float(r) for r, w in self.price.get(key, ()) if r > 0 and self.PRICE_WIDTH_LO * ref_rows <= r <= self.PRICE_WIDTH_HI * ref_rows)
        if len(vals) < self.PRICE_MIN_N:
            return None
        n = len(vals)
        return (vals[n // 2] if n % 2 else 0.5 * (vals[n // 2 - 1] + vals[n // 2])), n

    def _ref_rows(self, pb: int, c: int) -> float:
        rows = sorted(r for m in ("routed", "stream_all") for r, _w in self.price.get((pb, c, m), ()))
        return float(rows[len(rows) // 2]) if rows else 0.0

    def cell_verdict(self, pb: int, c: int) -> Optional[Tuple[str, float, int]]:
        """(winning mode, stream_all / routed price ratio, n) of ONE (price bucket, prefix class) cell: both modes need PRICE_MIN_N comparable
        passes there and must differ by more than PRICE_MARGIN, else None (the model decides). Cached per cell, dropped when the cell gets a pass."""
        key = (pb, c)
        if key in self._cv:
            return self._cv[key]
        out = None
        ref = self._ref_rows(pb, c)
        if ref > 0:
            ps, pr = self._cell_price((pb, c, "stream_all"), ref), self._cell_price((pb, c, "routed"), ref)
            if ps is not None and pr is not None and pr[0] > 0 and ps[0] > 0:
                ratio = ps[0] / pr[0]
                n = min(ps[1], pr[1])
                if ratio < 1.0 - self.PRICE_MARGIN:
                    out = ("stream_all", ratio, n)
                elif ratio > 1.0 + self.PRICE_MARGIN:
                    out = ("routed", ratio, n)
        self._cv[key] = out
        return out

    def bucket_verdict(self, pb: int) -> Optional[Tuple[str, float, int]]:
        """The verdict of a price bucket over ALL prefix classes -- what the single threshold (planner, peers' split, wavefront) can use: the classes
        that decided must AGREE (review M5: one class must not decide another). None = no class decided, or they disagree (the model decides; the pass's
        own class still decides its own round in :meth:`begin_round`). Returns (mode, geometric-mean ratio, classes)."""
        if pb in self._bv:
            return self._bv[pb]
        votes = [(c, v) for c in range(len(self.PREFIX_EDGES) + 1) for v in (self.cell_verdict(pb, c),) if v is not None]
        out = None
        if votes and len({v[0] for _c, v in votes}) == 1:
            w = sum(v[2] for _c, v in votes)
            out = (votes[0][1][0], math.exp(sum(v[2] * math.log(v[1]) for _c, v in votes) / w), len(votes))
        self._bv[pb] = out
        return out

    def _invalidate(self, pb: int) -> None:
        for c in range(len(self.PREFIX_EDGES) + 1):
            self._cv.pop((pb, c), None)
        self._bv.pop(pb, None)

    def _window_says(self, T: int, c: int = 0) -> Optional[Tuple[str, float]]:
        """The cheaper way of a ``T``-row window by the measured windows (formhp_stream_learn); None = they cannot say."""
        w = self.windows
        return None if w is None or not w.both() else w.cheaper(T, c, bool(self.waves(T)) if self.waves is not None else False)

    def _look_again(self, T: int, c: int, says: Tuple[str, float]) -> Optional[str]:
        """The way that lost for a pass of ``T`` rows, when this one goes it once more (formhp_stream_learn, THE WAY THAT LOST). None = the cheaper way, as ever."""
        from flliper.srt.layers.moe import formhp_stream_learn as _sl

        w, lost = self.windows, "routed" if says[0] == "stream_all" else "stream_all"
        every, at_once, there = w.look_every(T, c, bool(self.waves(T)) if self.waves is not None else False, says)
        if every is None or (lost == "routed" and T >= self.cap):
            return None
        key = (lost, w.cell(T) // (_sl.CELLS // 2))
        self._since[key] = self._since.get(key, every if at_once else 0) + 1
        if self._since[key] <= every:
            return None
        self._since[key] = 0
        self.looks_again += 1
        self.emit(f"FORMHP-COLDSTREAM looks again: a pass of {T} rows goes {lost} once, by the windows it takes {1.0 / says[1] if says[0] == 'stream_all' else says[1]:.2f} times as long as {says[0]} "
                  f"({f'{there} kept passes of it' if there else 'none of it was measured'} within half an octave; one pass in {every} of about this width, n={self.looks_again})")
        return lost

    def _streams(self, T: int) -> bool:
        """Whether a ``T``-row window streams all: the measured price of its bucket when it decided, else the model (FRAC)."""
        if self.windows is not None:
            v = self._window_says(T)
            return self._model_streams(T) if v is None else v[0] == "stream_all"
        if self.priced:
            v = self.bucket_verdict(self.pbucket(T))
            if v is not None:
                return v[0] == "stream_all"
        return self._model_streams(T)

    def _threshold_curve(self) -> int:
        if not (self.windows.both() if self.windows is not None else
                self.priced and bool(self.price) and any(self.bucket_verdict(pb) is not None for pb in {k[0] for k in self.price})):
            T = self.floor
            while T <= self.cap:
                if self.f_of(T) >= self.frac:
                    return T
                T += self.grid
            return self.cap
        # priced: ONE threshold stays the mechanism (the planner, the peers' split and the wavefront read it): the lowest grid width from which EVERY
        # width above streams all (a bucket the price says routed is not crossed from below)
        top = self.floor + ((self.cap - self.floor) // self.grid) * self.grid
        best = self.cap
        T = top
        while T >= self.floor:
            if not self._streams(T):
                break
            best = T
            T -= self.grid
        return best

    def mode_of(self, T: int) -> str:
        """The mode the THRESHOLD IN FORCE gives a ``T``-row window (what the planner and every consumer outside a round read)."""
        return "stream_all" if int(T) >= self.threshold else "routed"

    def _tried(self, pb: int, other: str) -> bool:
        """ds41-1227: an earlier start's passes tell enough about the way ``other`` in this width -- it was measured here (behind any prefix: a longer one makes both ways dearer by the same), or it lost where it had
        the better cards, streaming in a wider one, routing in a narrower one."""
        for (b, c, m), v in self.price.items():
            if b == pb and m == other and len(v) >= self.PRICE_MIN_N:
                return True
            if b >= pb if other == "stream_all" else b <= pb:
                won = self.cell_verdict(b, c)
                if won is not None and won[0] != other:
                    return True
        return False

    def _once_more(self, pb: int, c: int, other: str) -> bool:
        """What this cell knows of the way ``other`` is an earlier start's alone. Nobody goes the way that lost, so nobody would ever put its figures right: two disturbed passes kept a width on the slower way for good. One
        pass a start looks (within the budgets of an exploration)."""
        return self.kept and bool(self.price.get((pb, c, other))) and (pb, c, other) not in self._here

    def _put_right(self, pb: int, c: int, mode: str, a_row: float) -> None:
        """A look at the way that lost took ``a_row`` ms a row: what earlier starts kept of it there is no dearer (a pass is disturbed to the slower side only), nor behind a shorter prefix."""
        for (b, k, m), v in self.price.items():
            if b == pb and m == mode and k <= c:
                v[:] = [(r, min(w, round(a_row * r, 1))) for r, w in v]

    def _block(self, why: str, T: int, prefix: Optional[int], pb: int) -> None:
        n = self.blocked[why] = self.blocked.get(why, 0) + 1
        if n == 1 or n % 256 == 0:
            self.emit(f"FORMHP-COLDSTREAM price explore blocked reason={why} count={n} T={T} bucket={self.pb_txt(pb)} prefix={prefix} "
                      f"band=[{max(self.EXPLORE_MIN_ROWS, _graph_max_rows() + 1)},{self.EXPLORE_MAX_ROWS}) (graph rounds up to {_graph_max_rows()} rows) "
                      f"explored_in_bucket={self.explored.get(pb, 0)}/{self.EXPLORE_PER_BUCKET} "
                      f"explore_passes={self.explore_passes}/{self.EXPLORE_TOTAL} refunded={self.explore_refunded} extra_ms={self.explore_extra_ms:.0f} "
                      f"wall_seen_ms={self.wall_seen_ms:.0f} cost_frac={self.EXPLORE_COST_FRAC} threshold={self.threshold}")

    def _refund(self, cur: Mapping[str, Any], why: str) -> None:
        """An exploration pass that was not booked (not plain, a failed round, no end of round) gives its budget back -- a pass that measured nothing
        must not use up the bucket's two (review B1)."""
        pb = cur["bucket"]
        self.explored[pb] = max(0, self.explored.get(pb, 0) - 1)
        self.explore_passes = max(0, self.explore_passes - 1)
        self.explore_refunded += 1
        self._block("refund:" + why, int(cur["T"]), None, pb)

    def _restore_targets(self) -> None:
        for t in self.targets:
            t.stream_all_min = self.threshold

    def begin_round(self, T: int, prefix: Optional[int] = None) -> str:
        """The first window of a prefill round of ``T`` rows (a staged prefix of ``prefix`` cells, None = unknown): decides the mode this round RUNS
        in and writes it to every target. The mode is, in this order: (1) the verdict of the pass's OWN (price bucket, prefix class) cell, (2) the
        threshold in force; an exploration pass (bounded) runs the OTHER mode instead. A mode that differs from the threshold's is written as
        ``stream_all_min = T`` / ``T + 1`` for this round only (restored at its end, :meth:`_restore_targets`). Returns the mode. Never raises."""
        T = int(T)
        prev = self._cur
        if prev is not None and prev.get("explore"):
            self._refund(prev, "no_end_of_round")      # the earlier round never reached its pass note
        thr_mode = self.mode_of(T)
        mode, forced, explore, look = thr_mode, False, False, ""
        pb = self.pbucket(T)
        c = self.prefix_class(prefix)
        try:
            if self.windows is not None:            # ds41-1227: the prompts' own windows say it, no request is tried out on
                wv = self._window_says(T, c)
                again = None if wv is None else self._look_again(T, c, wv)
                if again is not None:
                    mode = look = again
                elif wv is not None and wv[0] != thr_mode:
                    mode, forced = wv[0], True
                    self.class_overrides += 1
            elif self.priced:
                cv = self.cell_verdict(pb, c)
                if cv is not None and cv[0] != thr_mode:
                    mode, forced = cv[0], True
                    self.class_overrides += 1
                other = "routed" if mode == "stream_all" else "stream_all"
                lo = max(self.EXPLORE_MIN_ROWS, _graph_max_rows() + 1)
                why, more = None, self._once_more(pb, c, other)
                if not self.explore_on:
                    why = "switch_off"
                elif prefix is None:
                    why = "prefix_unknown"
                elif "flliper.srt.formhp_pdconc" not in sys.modules:
                    why = "no_round_state"           # without pdconc no round can be classified plain: nothing would be priced (review B3)
                elif T <= _graph_max_rows():
                    why = "graph_round"              # a graph-replay round is no plain pass: it cannot be priced
                elif not (lo <= T < self.EXPLORE_MAX_ROWS):
                    why = "rows_out_of_band"
                elif not more and len(self.price.get((pb, c, other), ())) >= self.PRICE_MIN_N:
                    why = "bucket_has_data"
                elif not more and self.kept and self._tried(pb, other):
                    why = "tried_before"
                elif self.explored.get(pb, 0) >= self.EXPLORE_PER_BUCKET:
                    why = "bucket_budget"
                elif self.explore_passes >= self.EXPLORE_TOTAL:
                    why = "boot_budget"
                elif self.explore_refunded >= self.EXPLORE_TOTAL:
                    why = "refund_budget"           # review N1: a pass that is never booked must not be forced again without end (+0.3...0.8 s each)
                elif self.explore_extra_ms > self.EXPLORE_COST_FRAC * max(self.wall_seen_ms, self.EXPLORE_WALL_FLOOR_MS):
                    why = "cost_budget"
                if why is None:
                    mode, forced, explore, look = other, True, True, "once more" if more else ""
                    self.explored[pb] = self.explored.get(pb, 0) + 1
                    self.explore_passes += 1
                elif why in ("bucket_budget", "boot_budget", "refund_budget", "cost_budget", "prefix_unknown", "switch_off", "graph_round", "no_round_state"):
                    self._block(why, T, prefix, pb)
        except Exception as exc:  # noqa: BLE001 -- the threshold decides
            mode, forced, explore, look = thr_mode, False, False, ""
            self._block(f"error:{type(exc).__name__}", T, prefix, pb)
        if mode == "stream_all" and BOOKED["from"] is not None and T < int(BOOKED["from"]):
            if explore:
                self.explored[pb], self.explore_passes = self.explored[pb] - 1, self.explore_passes - 1
            mode, explore, look = "routed", False, ""
            self._block("not_booked", T, prefix, pb)
        forced = mode != thr_mode
        want = self.threshold
        if forced:
            want = T if mode == "stream_all" else T + 1
        for t in self.targets:
            t.stream_all_min = want
        self._cur = {"mode": mode, "T": T, "bucket": pb, "cls": c, "forced": forced, "explore": explore, "look": look}
        ROUND["mode"], ROUND["T"] = mode, T
        if forced and not explore and not look and (pb, c, mode) not in self._against_said:
            self._against_said.add((pb, c, mode))
            self.emit(f"FORMHP-COLDSTREAM price against the threshold: T={T} bucket={self.pb_txt(pb)} prefix={prefix} class={c} runs {mode}, the threshold {self.threshold} says {thr_mode} (the measured passes of its own "
                      "prefix class; said once a width and class)")
        if explore:
            self.emit(f"FORMHP-COLDSTREAM price explore pass={self.explore_passes} T={T} bucket={self.pb_txt(pb)} prefix={prefix} class={c}: runs {mode} "
                      f"(threshold {self.threshold} would run {thr_mode}; this cell has {'an earlier start' + chr(39) + 's passes alone, one looks again' if look else f'no {mode} pass'}; bucket {self.explored.get(pb, 0)}/"
                      f"{self.EXPLORE_PER_BUCKET}, boot {self.explore_passes}/{self.EXPLORE_TOTAL})")
        return mode

    def stay_streamed(self, T: int) -> None:
        """ds41-1227: the pass of ``T`` rows that runs was dealt to the cards as a streamed one and ends as one (``FormhpHostRuntime._keep_dealt``); the threshold is back behind it."""
        cur = self._cur
        if cur is not None and cur["T"] == int(T):
            cur.update(mode="stream_all", forced=True)
            ROUND["mode"] = "stream_all"
        for t in self.targets:
            t.stream_all_min = min(int(t.stream_all_min), int(T))

    def leave_out(self, T: int, why: str = "partner_cards") -> None:
        """The pass of ``T`` rows that just began takes neither way: other cards compute its experts of host RAM. What it takes is no price of a mode (an exploration pass gives its budget back)."""
        cur = self._cur
        if cur is not None and cur["T"] == int(T):
            cur["apart"] = str(why)

    def note_pass(self, T: int, wall_ms: float, plain: bool = True, prefix: Optional[int] = None) -> None:
        """The measured wall of the round ``begin_round`` started (FORMHP-PREFILLCLOCK's wall, from ``PrefillClock.end_window``, with whether the round
        counts for the PRICE: the same criterion as the deadline's curve, ``formhp_pdconc._line_takes(why) and not side`` -- swap / fill rounds count,
        graph / layerpf / room and side-lane rounds do not; an unknown round state does not either; ``prefix`` = the round's measured staged prefix
        attn_prefix - tokens, None = not staged). Feeds the price table; recomputes the threshold when a cell's verdict moved."""
        cur, self._cur = self._cur, None
        if cur is not None and cur["forced"]:
            self._restore_targets()      # review M1: an overridden round never leaves its mode on the targets, whatever happens next
        if cur is None or int(T) != cur["T"] or not wall_ms > 0.0 or not self.priced:
            if cur is not None and cur.get("explore"):
                self._refund(cur, "mismatch")
            return
        self.wall_seen_ms += float(wall_ms)
        self.passes_seen += 1
        if self.windows is not None:
            self._apart, self._look = bool(cur.get("apart")), str(cur.get("look") or "")
            return
        if cur.get("apart"):
            if cur.get("explore"):
                self._refund(cur, cur["apart"])
            return
        mode, pb, c = cur["mode"], cur["bucket"], cur["cls"]
        if prefix is not None:  # the measured prefix of this very round (attn_prefix - tokens) replaces the scheduler's forecast class
            c = cur["cls"] = self.prefix_class(prefix)
        if not plain:
            self.not_plain += 1
            self._block("not_plain", int(T), prefix, pb)
            if cur.get("explore"):
                self._refund(cur, "not_plain")
            return
        native = None
        if cur["explore"]:
            nat = "routed" if mode == "stream_all" else "stream_all"
            cp = self._cell_price((pb, c, nat), float(T))
            native = None if cp is None else cp[0] * float(T)
        if cur["explore"] and cur["look"]:
            self._put_right(pb, c, mode, float(wall_ms) / float(T))
        self._here.add((pb, c, mode))
        ring = self.price.setdefault((pb, c, mode), [])
        ring.append((int(T), float(wall_ms)))
        del ring[:-self.PRICE_KEEP]
        if cur["explore"]:
            if native is None:
                self.explore_cost_unknown += 1
            else:
                self.explore_extra_ms += max(0.0, float(wall_ms) - native)
        self._keep()
        self._effect(cur, float(wall_ms))
        old = self._cv.get((pb, c), "unset")
        old_bucket = self._bv.get(pb, "unset")
        self._invalidate(pb)
        v = self.cell_verdict(pb, c)
        old_w = None if old in ("unset", None) else old[0]
        new_w = None if v is None else v[0]
        if old_w != new_w:
            vtxt = "-" if v is None else f"{v[0]}(ratio {v[1]:.2f}, n={v[2]})"
            self.emit(f"FORMHP-COLDSTREAM price bucket={self.pb_txt(pb)} class={c}: verdict {vtxt}; cells "
                      + ",".join(f"{self._cell_txt(k)}" for k in sorted(self.price) if k[0] == pb)
                      + f"; model f(T)={self.f_of(max(1, int(T))):.2f} frac={self.frac:.2f}; threshold {self.threshold}")
        ob = None if old_bucket in ("unset", None) else old_bucket[0]
        nb = self.bucket_verdict(pb)
        if ob != (None if nb is None else nb[0]):    # only a moved bucket verdict can move the threshold (the model changes at end_round)
            want = self._threshold_curve()
            if want != self.threshold:
                old_t, self.threshold = self.threshold, want
                self.price_changes += 1
                self._restore_targets()  # a round never mixes rules: written at a round boundary (here: after the round's last window)
                self.emit(f"FORMHP-COLDSTREAM stream-all threshold {old_t} -> {want} rows (measured pass price: bucket {self.pb_txt(pb)} "
                          f"{'-' if nb is None else f'{nb[0]}(ratio {nb[1]:.2f}, {nb[2]} class(es))'}; model f(T) >= {self.frac:.2f} where no bucket is "
                          f"measured in both modes; cap {self.cap}, floor {self.floor}): a window of >= {want} rows streams every live cold row")

    # ---- ds41-1227: what the windows say, and what outlives the start (formhp_stream_learn) --------------------------------------
    _apart = _stale = False
    _look = ""                  # the way that lost, if the pass that just ended was to look at it

    def note_windows(self, wins: Sequence[Tuple[int, Optional[str], Optional[float]]], prefix: Optional[int] = None, dense: Sequence[Tuple[int, float]] = ()) -> int:
        """The windows of the round that just ended, in their order (``PrefillClock.windows_ms``), and what lay between them (``dense_ms``). -> how many windows said something."""
        apart, look, self._apart, self._look = self._apart, self._look, False, ""
        if self.windows is not None and dense:
            from flliper.srt.layers.moe import formhp_stream_learn as _sl
            from flliper.srt.layers.quantization import exl3 as _x3

            if self.windows.note_dense(self.prefix_class(prefix), dense, _x3.unpack_min_rows()):
                _sl.settle_unpack(self.windows, self.emit)
                self._keep()
        if self.windows is None or apart:
            return 0
        n = self.windows.walk(self.prefix_class(prefix), wins, look)
        if n or self._stale:
            self._stale = False
            self._move("the measured windows: " + self.windows.say())
        if n:
            self._keep()
        return n

    def _move(self, why: str) -> None:
        want = self._threshold_curve()
        if want != self.threshold:
            old, self.threshold = self.threshold, want
            self.price_changes += 1
            self._restore_targets()      # (a round never mixes rules: written at a round boundary)
            self.emit(f"FORMHP-COLDSTREAM stream-all threshold {old} -> {want} rows ({why}; ms a window by its rows; f(T) >= {self.frac:.2f} where they cannot say; cap {self.cap}, floor {self.floor}): "
                      f"a window of >= {want} rows streams every live cold row")

    def learned(self) -> Dict[str, Any]:
        """What the next start of this build begins with."""
        if self.windows is not None:
            return {"windows": self.windows.rows(), "share": {str(b): round(f, 4) for b, f in sorted(self.f_bucket.items())}}
        return {"passes": [[pb, c, m, r, round(w, 1)] for (pb, c, m), v in sorted(self.price.items()) for r, w in v]}

    def _keep(self) -> None:
        if self.shelf is not None:
            self.shelf.put(self.learned())

    def learn(self, windows: Any, waves: Optional[Callable[[int], bool]], shelf: Any) -> str:
        """At the start: choose by ``windows`` (None = by the price of passes, as before) and begin with what the ``shelf`` holds. -> what it held."""
        from flliper.srt.layers.moe import formhp_stream_learn as _sl

        self.windows, self.waves, self.shelf = windows, waves, shelf
        got = (shelf.read() if shelf is not None else None) or {}
        if windows is not None:
            n = windows.read(got.get("windows"))
            _sl.settle_unpack(windows, self.emit)
            self.f_bucket.update(_sl.shares(got.get("share")))
            said = f"{n} measured windows of earlier starts ({windows.say()})"
        else:
            old = _sl.passes(got.get("passes"))
            n = sum(len(v) for v in old.values())
            self.price.update({k: v[-self.PRICE_KEEP:] for k, v in old.items()})
            self._cv.clear()
            self._bv.clear()
            self.kept = n > 0
            said = f"{n} measured passes of earlier starts"
        if n or self.f_bucket:
            self.threshold = self._threshold_curve()
            self._restore_targets()
        return f"{said if n else 'nothing learned yet'}, threshold {self.threshold}"

    def _cell_txt(self, k: Tuple[int, int, str]) -> str:
        cp = self._cell_price(k, self._ref_rows(k[0], k[1]))
        return f"c{k[1]}/{k[2]}:" + ("n<%d" % self.PRICE_MIN_N if cp is None else f"{cp[0]:.3f}ms/row(n={cp[1]})")

    def _effect(self, cur: Mapping[str, Any], wall_ms: float) -> None:
        """FEATURE-EFFECT stream-all-price (feature_effect_lines.stream_all_price): this pass's price against the OTHER mode's measured price."""
        try:
            from flliper.srt import feature_effect_lines as _fel

            pb, c, mode, T = cur["bucket"], cur["cls"], cur["mode"], cur["T"]
            other = "routed" if mode == "stream_all" else "stream_all"
            cp = self._cell_price((pb, c, other), float(T))
            ratio = (wall_ms / float(T)) / cp[0] if cp is not None else -1.0
            _fel.stream_all_price(T, mode, bool(cur.get("explore")), ratio, self.explore_passes, self.explore_extra_ms, self.explore_cost_unknown,
                                  self.wall_seen_ms, self.threshold, in_band=self.EXPLORE_MIN_ROWS <= T < self.EXPLORE_MAX_ROWS)
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    def on_line(self) -> str:
        return (f"FORMHP-COLDSTREAM price ON: priced={'on' if self.priced else 'off'} explore={'on' if self.explore_on else 'off'} start={self.threshold} "
                f"cap={self.cap} floor={self.floor} frac={self.frac:.2f} keep={self.PRICE_KEEP} min_n={self.PRICE_MIN_N} margin={self.PRICE_MARGIN:.2f} "
                f"width_window=x{self.PRICE_WIDTH_LO:g}..x{self.PRICE_WIDTH_HI:g} prefix_classes=<{self.PREFIX_EDGES[0] // 1000}k/{self.PREFIX_EDGES[0] // 1000}-"
                f"{self.PREFIX_EDGES[1] // 1000}k/>{self.PREFIX_EDGES[1] // 1000}k price_round_counts=swap/fill+plain (graph/layerpf/room/side excluded, as the "
                f"deadline's curve) explore_band=[max({self.EXPLORE_MIN_ROWS}, largest graph bucket {_graph_max_rows()} + 1),{self.EXPLORE_MAX_ROWS}) "
                f"per_bucket={self.EXPLORE_PER_BUCKET} boot_total={self.EXPLORE_TOTAL} cost<={self.EXPLORE_COST_FRAC:.0%} of prefill wall "
                f"(floor {self.EXPLORE_WALL_FLOOR_MS / 1000:.0f} s; an unbooked exploration pass is refunded) verdict=per prefix class for the pass's own round, "
                f"all-class agreement for the threshold; no seeds -- the model (FRAC) decides every cell not measured in both modes "
                f"(FLLIPER_FORMHP_COLD_STREAM_ALL_PRICED=0 / ..._EXPLORE=0)")

    def end_round(self) -> int:
        cur = self._cur
        if cur is not None and cur.get("forced"):
            self._restore_targets()   # review M1: the round's windows are done -- the targets read the threshold again (CHUNK-FIT reads them between rounds)
        obs, self._round = self._round, []
        self._seen = set()
        if not obs:
            return self.threshold
        T = max(t for t, _r, _l in obs)
        routed, live = sum(r for _t, r, _l in obs), sum(l for _t, _r, l in obs)
        f = min(0.999999, max(0.0, routed / float(live)))
        b = self._bucket(T)
        # per bucket: the first measurement replaces the seed, then the exponential average
        self.f_bucket[b] = f if b not in self.f_bucket else (1 - self.EWMA) * self.f_bucket[b] + self.EWMA * f
        self.q = 1.0 - (1.0 - f) ** (1.0 / T) if f > 0 else 0.0  # the last round's single-q reading (log only)
        self.measured = True
        self.rounds += 1
        if self.windows is not None:
            self._stale = True      # (the round's windows are read a moment later, behind its sync: :meth:`note_windows` moves the threshold once for both)
            return self.threshold
        want = self._threshold_curve()
        if want != self.threshold:
            old, self.threshold = self.threshold, want
            for t in self.targets:
                t.stream_all_min = want
            self.emit(f"FORMHP-COLDSTREAM stream-all threshold {old} -> {want} rows (routed fraction of the live cold rows "
                      f"{f:.2f} at T={T} (bucket 2^{b}); measured buckets "
                      + ",".join(f"2^{k}:{v:.2f}" for k, v in sorted(self.f_bucket.items()))
                      + f"; stream all from f(T) >= {self.frac:.2f}, cap {self.cap}, floor {self.floor}): a window of >= {want} "
                      f"rows streams every live cold row, prefetched one layer ahead on all three cards, no device read")
        return self.threshold


def _graph_max_rows() -> int:
    """The widest prefill-graph bucket (rounds up to it replay a graph and are never plain passes: formhp_pfgraph.configured_buckets); 0 = graphs off."""
    try:
        from flliper.srt import formhp_pfgraph as _pg

        return int(max(_pg.configured_buckets())) if _pg.pfgraph_enabled() else 0
    except Exception:  # noqa: BLE001
        return 0


#: Paket 2a: the policy of this process (the host's cold stream) and the round it started -- read by ``mode_for_rows`` (the decode deadline's
#: pass curve per mode), ``round_mode_for`` (PFBAL's label, the curve's rounds) and ``policy_note_pass`` (PREFILLCLOCK -> the price table)
ACTIVE_POLICY: List[Optional["StreamAllPolicy"]] = [None]
#: ds41-1229: from how many rows on the pass that comes is BOOKED as one that streams every cold expert (formhp_chunk_fit.ChunkFit._book_way). A narrower one streams what its rows ask for, whatever the windows or a threshold that
#: has moved since say: 2 000 rows take 1 180 MiB the one way and up to 2 064 the other. The next one is booked by what has been learned. None = nobody prices the way
BOOKED: Dict[str, Optional[int]] = {"from": None}
ROUND: Dict[str, Any] = {"mode": None, "T": 0}


def mode_for_rows(rows: float) -> Optional[str]:
    """The mode a pass of ``rows`` rows runs in under the threshold in force; without a policy the fixed stream-all minimum (env); None = unknown."""
    pol = ACTIVE_POLICY[0]
    if pol is not None:
        return pol.mode_of(int(rows))
    try:
        from flliper.srt.environ import envs

        return "stream_all" if int(rows) >= int(envs.FLLIPER_FORMHP_COLD_STREAM_ALL_MIN.get()) else "routed"
    except Exception:  # noqa: BLE001
        return None


def round_mode_for(tokens: int) -> Optional[str]:
    """The mode the round of ``tokens`` rows that began last RAN in (set by ``StreamAllPolicy.begin_round`` at its first window); None = unknown."""
    return ROUND["mode"] if int(ROUND["T"]) == int(tokens) else None


def take_round_mode(tokens: Optional[int] = None) -> Optional[str]:
    return ROUND["mode"] if tokens is None or int(ROUND["T"]) == int(tokens) else None


def policy_begin_round(tokens: int, prefix: Optional[int] = None) -> Optional[str]:
    pol = ACTIVE_POLICY[0]
    return None if pol is None else pol.begin_round(int(tokens), prefix)


def policy_note_pass(tokens: int, wall_ms: float, plain: bool = True, prefix: Optional[int] = None) -> None:
    pol = ACTIVE_POLICY[0]
    if pol is not None:
        pol.note_pass(int(tokens), float(wall_ms), plain, prefix)


def policy_note_windows(clk: "PrefillClock", prefix: Optional[int] = None) -> None:
    pol = ACTIVE_POLICY[0]
    if pol is not None and getattr(pol, "windows", None) is not None:
        pol.note_windows(clk.windows_ms(), prefix, clk.dense_ms())


def stream_all_policy_from_env(cap: int) -> Optional[StreamAllPolicy]:
    from flliper.srt.environ import envs

    if not bool(envs.FLLIPER_FORMHP_COLD_STREAM_ALL_AUTO.get()):
        return None
    pol = StreamAllPolicy(cap, frac=float(envs.FLLIPER_FORMHP_COLD_STREAM_ALL_FRAC.get()),
                          q_seed=float(envs.FLLIPER_FORMHP_COLD_STREAM_ALL_Q_SEED.get()),
                          priced=bool(envs.FLLIPER_FORMHP_COLD_STREAM_ALL_PRICED.get()),
                          explore=bool(envs.FLLIPER_FORMHP_COLD_STREAM_ALL_EXPLORE.get()))
    ACTIVE_POLICY[0] = pol
    return pol


# ---------------------------------------------------------------------------------------------------------------------
# formhp-pfbw-1026: the stream-all ring's depth
# ---------------------------------------------------------------------------------------------------------------------
#: rows per ring group: the ring grows with the chunk (Basalt prefill.cpp 69-72: the slots copied ahead are "about as many as the
#: link moves while a layer's attention half runs, which grows with the chunk", ahead_slots(T) = min(64, T / 32)) -- a 2304-row
#: chunk's layer is ~25 ms (formb45), a 9920-row chunk's ~54 ms (formb46); full depth from 4096 rows on
RING_ROWS_PER_GROUP = 512


def ring_groups_for(T: int, wave: int, ring_slots: int, ring_slots_deep: Optional[int] = None,
                    deep_ring_tokens: int = DEFAULT_DEEP_RING_TOKENS, rows_per_group: int = RING_ROWS_PER_GROUP) -> int:
    """Groups of ``wave`` slots the stream-all ring of a ``T``-row window holds: Basalt's ring_slots(T) (prefill.cpp 106-110:
    ``kPrefillRing``, ``kPrefillRingDeep`` from ``kDeepRingTokens``) in groups, at least 2 (the formhp-prefill2 ring), growing with
    the chunk at one group per :data:`RING_ROWS_PER_GROUP` rows. The plan books the same number (``formhp_plan.cold_ring_extra_mib``)."""
    w = max(1, int(wave))
    slots = int(ring_slots_deep or ring_slots) if int(T) >= int(deep_ring_tokens) else int(ring_slots)
    top = max(2, slots // w)
    return max(2, min(top, int(T) // max(1, int(rows_per_group))))


def ring_slots_now(wave: int) -> Tuple[int, int]:
    """v100-1225: ``(FLLIPER_FORMHP_COLD_STREAM_RING, _DEEP)`` as they stand now (both also in the switch file, read at every layer of a pass that streams): the slots of the server's own ring, the second for
    windows from ``deep_ring_tokens`` rows on. 0 = two waves, for the second: as the first.

    WHY LIVE. How far the copies may run ahead of the layers is this number and :func:`inflight_now`, and what they are worth is seen on the card alone: a pass of the 422B with 4 500 rows takes 2.3 s, its
    copies 1.7 s of them, and for 0.3 to 0.4 s the card stands before one that has not come. A wave of slots more is 250 MiB there. The plan and the price of a pass read the same two numbers; the ring itself
    is made anew where its size changes."""
    from flliper.srt.environ import envs

    ring = max(0, int(envs.FLLIPER_FORMHP_COLD_STREAM_RING.get())) or 2 * int(wave)
    return ring, max(0, int(envs.FLLIPER_FORMHP_COLD_STREAM_RING_DEEP.get())) or ring


def inflight_now() -> int:
    """v100-1225: ``FLLIPER_FORMHP_COLD_STREAM_INFLIGHT`` as it stands now (also in the switch file, read whenever copies are queued ahead): experts that may be on their way ahead of the layers while partner
    cards' sums still have to come in, in whole waves; 0 = as many as the ring takes.

    The bound is Basalt's (kPeerInFlight): a sum that comes over the same link stands behind every expert queued before it. FORMHP-COPY-GATE lets it in behind one piece, 0.7 ms, so the bound no longer has to.
    What it costs: the next wave is only queued when the last one is through AND the host looks, which it does while it waits for the partner cards, not while it launches the layer. About 300 looks a pass of
    the 422B find the one wave still on its way, and the engine stands between two of them."""
    from flliper.srt.environ import envs

    return max(0, int(envs.FLLIPER_FORMHP_COLD_STREAM_INFLIGHT.get()))


def _inflight_cap(cs: Any) -> int:
    return inflight_now() if getattr(cs, "ring_live", False) else int(cs.inflight_cap_experts)


_MIB = 1 << 20


def _ring_size_bytes(g: int, W: int, w13_shape: Tuple[int, ...], w2_shape: Tuple[int, ...]) -> int:
    """The ring's footprint estimate (formhp-vramnext-1111): ``g`` groups x ``W`` slots x (w13 + w2 bytes per slot), uint8 fields; grouped and
    ungrouped hold the same total bytes."""

    def _prod(shape: Tuple[int, ...]) -> int:
        n = 1
        for d in shape:
            n *= int(d)
        return n

    return int(g) * int(W) * (_prod(w13_shape) + _prod(w2_shape))


def _ring_room_bytes(device: Any, cuda: bool) -> Optional[int]:
    """Bytes a ring may still take at RUNTIME (formhp-vramnext-1111, VRAM rules 24.10./10.11.: every runtime allocation posts to the hard line):
    driver-free bytes (``mem_get_info``) plus the GENERAL allocator cache (``formhp_chunk_fit.general_cache_bytes`` -- the same figure CHUNK-FIT's
    decide counts: graph-private shares and the kept pass pools are NOT the ring's to take), less the HARD line: near-OOM 400 + user reserve + the
    OOM step. Three readings, told apart on purpose (review A 1.2): a real number (also 0 = the card sits AT the hard line) sizes the ring;
    ``None`` means NOT READABLE -- then the caller keeps its requested size and rides the caught-OOM retry alone, named once. Never raises."""
    try:
        free, _total = torch.cuda.mem_get_info(device)
        from flliper.srt import formhp_chunk_fit as _cf

        _g = int(_cf.general_cache_bytes(torch, device))
        cache = _g - int(_cf.pool_book_bytes(torch, _g, device))   # general cache minus the pools' booked share (same rule as ChunkFit.decide)
        hard = int(_cf.NEAR_OOM_MIB) * _MIB + int(_cf.user_reserve_bytes()) + int(_cf.lend_keep_oom_step_mib()) * _MIB
    except Exception:  # noqa: BLE001 -- no reading (no CUDA at all is the common case): sizing on the caught OOM alone
        return None
    return max(0, int(free) + int(cache) - hard)


# ---------------------------------------------------------------------------------------------------------------------
# the executor
# ---------------------------------------------------------------------------------------------------------------------
class ColdCopyError(RuntimeError):
    """formb222 (GGUF 8c7379a811 round 1 layer 0 rows 3883, the first chunk after a chunk-room lend): a wave's H2D copy
    failed (``CUDA error: invalid argument`` from torch._foreach_copy_). The message names the failing (row, field) pair: source /
    destination device, address, bytes, the row's RESERVE flags and the driver's pointer attributes -- the CUDA error is cleared."""


def _ptr_attr(ptr: int) -> str:
    """The driver's pointer attributes of ``ptr`` as text: ``type{t}/dev{d}`` (driver memory types: 1 host = page-locked /
    registered, 2 device, 4 unified), ``rc{n}`` when the driver does not know the address (1 = CUDA_ERROR_INVALID_VALUE: pageable,
    unregistered host memory). '-' when the query itself is unavailable. Never raises.

    formhp-coldcpu-1031 (formb224, rev 731b4484e4: "FORMHP-COLDSTREAM FALLBACK cpu ... attr src=type1/dev0 dst=type2/dev0",
    one second later "Fatal Python error: Segmentation fault" on TP0 inside logging.formatTime -> PyLong_AsLongLong on a fresh
    float): this was a ctypes mirror of ``struct cudaPointerAttributes`` (24 B) handed to ``cudaPointerGetAttributes`` of every
    loaded libcudart. The boot runs CUDA 13 (cu130), whose struct is 88 B (``long reserved[8]`` after hostPointer, CUDART_VERSION
    13000 driver_types.h) -- every call wrote 64 B past the ctypes buffer, a pymalloc block of the 32-byte class the float objects
    live in. The diagnosis of the FIRST failing pair made two such calls and corrupted the heap the CPU fall-back then ran on.
    Now the driver API (``cuPointerGetAttribute``, scalar outputs: no struct whose size changes between CUDA versions) through
    the line's existing helper ``weight_exchange_bounce.ptr_attrs`` (the same defect class, xsn69, already moved there)."""
    try:
        from flliper.srt.pdflip.weight_exchange_bounce import ptr_attrs

        rc, typ, dev = ptr_attrs(int(ptr))
    except Exception:  # noqa: BLE001 -- a diagnosis never raises
        return "-"
    if rc < 0:
        return "-"
    return f"rc{rc}" if rc else f"type{typ}/dev{dev}"


def copy_diagnosis(experts: Sequence[Any], wave: Sequence[int], buf: Tuple[torch.Tensor, torch.Tensor], exc: BaseException,
                   cuda: bool = True) -> str:
    """formb222: which (row, field) pair of a failed wave copy is bad. Clears the CUDA error slot (every loaded libcudart), checks
    every pair's sizes, then copies the pairs ONE BY ONE synchronously (on the current stream) until one fails -- only on this
    error path. Returns the text for :class:`ColdCopyError`."""
    codes: List[int] = []
    try:
        from flliper.srt.utils.cuda_tolerated import clear_last_error

        codes = clear_last_error()
    except Exception:  # noqa: BLE001
        pass
    w13b, w2b = buf
    bad: List[str] = []
    first_fail = ""
    for j, r in enumerate(wave):
        e = experts[r]
        for fld, dst in (("gu", w13b[j]), ("down", w2b[j])):
            src = getattr(e, fld, None)
            info = (f"row {r} {fld}: src {getattr(src, 'device', '?')} 0x{int(src.data_ptr()) if src is not None else 0:x} "
                    f"{int(src.numel()) * int(src.element_size()) if src is not None else -1} B dst "
                    f"0x{int(dst.data_ptr()):x} {int(dst.numel()) * int(dst.element_size())} B reserve={int(bool(getattr(e, '_reserve', False)))}"
                    f" filled={int(bool(getattr(e, '_filled', True)))} pinned={int(bool(getattr(e, '_row_pinned', False)))}")
            if src is None or int(src.numel()) * int(src.element_size()) != int(dst.numel()) * int(dst.element_size()):
                bad.append("SIZE " + info)
                continue
            if first_fail or not cuda:
                continue
            try:
                dst.copy_(src, non_blocking=False)
            except Exception as one:  # noqa: BLE001
                try:
                    from flliper.srt.utils.cuda_tolerated import clear_last_error

                    clear_last_error()
                except Exception:  # noqa: BLE001
                    pass
                first_fail = (f"FIRST FAILING {info} attr src={_ptr_attr(int(src.data_ptr()))} dst={_ptr_attr(int(dst.data_ptr()))}: "
                              f"{type(one).__name__}: {str(one).strip().splitlines()[0][:160] if str(one).strip() else ''}")
    head = f"{type(exc).__name__}: {str(exc).strip().splitlines()[0][:200] if str(exc).strip() else ''}"
    return (f"cold wave copy failed ({head}); cleared CUDA codes {codes}; rows {list(wave)[:8]}{'...' if len(wave) > 8 else ''}; "
            + (first_fail or "no single pair fails synchronously (a transient / asynchronous error)")
            + (f"; {len(bad)} size mismatch(es): " + " | ".join(bad[:3]) if bad else ""))


def _plan_handoff_mark(cuda: bool, device: Any) -> Optional[Tuple[Any, Any]]:
    """formhp-creditwait-1109: the PRODUCER position of a plan-ahead (``_note_ahead_plan``): (stream, event recorded now on it).

    The walk that plans ahead runs on whatever stream is current -- from a put's credit spin (``ex.idle`` -> ``pump``) that is a
    PUT stream: ``_plan``'s pinned H2D and casts are queued there and its tensors are allocated from THAT stream's pool. The
    consume (``__call__``) runs on the compute stream. None off a card."""
    if not cuda:
        return None
    st = torch.cuda.current_stream(device)
    ev = torch.cuda.Event()
    ev.record(st)
    return st, ev


def _plan_handoff_take(mark: Optional[Tuple[Any, Any]], tensors: Sequence[torch.Tensor], cuda: bool, device: Any) -> None:
    """formhp-creditwait-1109: the CONSUMER side of a plan-ahead hand-off, before the clone reads the plan:

    (1) the current stream waits for the producer's event (the plan's H2D + casts are in before the clone reads them);
    (2) every plan tensor is marked as used by the current stream (``record_stream``): when the cache drops them right after
        the clone is queued, the caching allocator keeps their blocks out of the producer stream's pool until THIS stream's
        clone ran. Without (2) the put stream (far ahead of the lagging compute stream in a prefill window) re-allocated the
        block and wrote into it before the clone read it -- garbage positions, ``safe // W`` outside the wave table, device
        assert in ``base.index_select`` (230v7x5 gpucore.837 index_size 1, 230v6b gpucore.823 index_size 3).
    Same producer stream: nothing to do (stream order; the blocks stay in this stream's own pool).
    A plan without a producer mark on a card is a defect (raised by name), never an unordered read."""
    if not cuda:
        return
    if mark is None:
        raise RuntimeError("FORMHP-COLDSTREAM plan-ahead without its producer mark: the clone would read it unordered")
    cur = torch.cuda.current_stream(device)
    if mark[0] == cur:
        return  # made on this very stream (the walk of the call itself / the window end): queue order is the order, same pool
    cur.wait_event(mark[1])
    for t in tensors:
        if t is not None:
            t.record_stream(cur)


def cold_views_on() -> bool:
    """v100-1225 ``FLLIPER_FORMHP_COLD_VIEWS`` (default 1, also in the switch file, read at every layer): the streamed experts of a format whose staged rows are arena rows (EXL3: its cold converter offers
    ``views``) are computed where they landed. 0 = their fields are copied out of the ring first.

    WHY. The copy was there so that the next wave could be written into a ring group while the last one was still being computed. A layer that fits the ring runs as ONE call over it, and its converter gets
    the whole ring: 96 slots of 7.9 MiB, copied once a layer whatever the layer uses of them. So a pass of the 422B held 760 MiB twice at its peak -- 1520 of the 1550 MiB of it that do not grow with its
    rows (127 passes of one evening). Nothing needs the copy: the groups of such a layer are given back behind the call, and a wave's group is now given back behind its own: the next copy into it waits on
    the card as before, for the computing instead of the copying. With three groups no copy has to wait for that as long as a wave is computed in twice the time it takes to land."""
    return str(os.environ.get("FLLIPER_FORMHP_COLD_VIEWS", "1") or "1").strip().lower() not in ("0", "off", "false", "no")


def _plan_first_on() -> bool:
    """qwen-1223 ``FLLIPER_FORMHP_COLD_PLAN_FIRST`` (default 1; the switch file changes it while the server runs): the table of a layer planned ahead goes to the card on the COPY stream, in front of the
    layer's experts. 0 = on the compute stream behind them, as before.

    Start 14 (b85770f34f, 23.12.2026), eight passes marked step by step (FORMHP-PFLINE), six of them with streamed experts: 1.4 to 4.4 ms a layer that had some, 60 to 175 ms a pass, between the last
    computed one and the end of the copies queued ahead -- as long as those copies take --, on the compute stream, where nothing but this table (4 KB from host RAM and three casts) was queued. (A probe
    of one small copy beside large ones on the bare card, 23.12., had shown no wait: two streams there, forty here.)"""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_COLD_PLAN_FIRST.get())
    except Exception:  # noqa: BLE001 -- env layer not up
        return True


def _plan_ahead_on() -> bool:
    """formhp-coldplan-1102 (LEVER 3): FLLIPER_FORMHP_COLD_PLAN_AHEAD (default on, rule 14.10.) -- the prefetch walk plans the layers
    it queued; 0 = every layer plans inline at its call (the plan is bit-identical either way)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_COLD_PLAN_AHEAD.get())
    except Exception:  # noqa: BLE001
        return True


def _mcp_verdict(f: Any, win_s: float):
    """FEATURE-EFFECT ``cold_convert_cache``: NO_EFFECT when the pool hardly ever hits (reuse distance beyond ~30-60 entries: wide passes
    stream thousands of (layer, row) pairs), never HARM (a miss costs only the clone / staging copy, the bytes are exact)."""
    from flliper.srt import feature_effect as fe

    c = f.counters
    h, m, ng = int(c.get("hits", 0)), int(c.get("miss", 0)), int(c.get("nogen", 0))
    tot = h + m + ng
    rate = h / tot if tot else 0.0
    arm = f.samples.get("armed", [])
    srate = f.samples.get("shadow_rate", [])
    state = "armed" if arm and arm[-1] >= 0.5 else "shadow"
    extra = "state=%s shadow_rate=%.3f hits=%d miss=%d nogen=%d hit_rate=%.3f nogen_share=%.3f" % (
        state, srate[-1] if srate else 0.0, h, m, ng, rate, ng / tot if tot else 0.0)
    if tot == 0:
        return "OK", "no wave in the window (%.0f s)" % win_s, extra
    if state == "shadow" and srate:
        return "NO_EFFECT", ("shadow: the pool is NOT held and nothing is cloned (shadow hit rate %.3f under %.2f over the last window) -- "
                             "the plain convert runs unchanged; costs only the key bookkeeping" % (srate[-1], GpuStreamColdWave._MCP_ARM_RATE)), extra
    if ng and ng / tot > 0.5:
        return "NO_EFFECT", "%.0f %% of the rows had no usable generation (peer view / boot row never stamped / busy) -- the cache is not reached" % (
            100.0 * ng / tot), extra
    if rate < 0.05:
        return "NO_EFFECT", "hit rate %.3f under 0.05 (%.0f s): the reuse distance is beyond the pool -- pure extra work (clone + staging copy)" % (
            rate, win_s), extra
    return "OK", "hit rate %.3f over %d rows" % (rate, tot), extra


def _mcp_trim_on() -> bool:
    """formhp-pfroom-1113 ``FLLIPER_FORMHP_COLD_MCP_TRIM`` (default ON; 0 = the pool is dropped only by the next convert wave, as before)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_COLD_MCP_TRIM.get())
    except Exception:  # noqa: BLE001 -- env layer not up: the variable itself
        import os

        raw = str(os.environ.get("FLLIPER_FORMHP_COLD_MCP_TRIM", "") or "").strip().lower()
        return True if not raw else raw not in ("0", "false", "off", "no")


#: formhp-pfroom-1113: every live cold stream (weak: a stream that dies leaves the set by itself), for :func:`mcp_trim_for_chunk`
_MCP_STREAMS: "weakref.WeakSet[Any]" = weakref.WeakSet()


def mcp_trim_for_chunk(why: str = "chunk-fit") -> float:
    """formhp-pfroom-1113 (BASIS-3 6429a75613 OVERBOOKED open scopes 'cold MCP convert pool': 94 -- then 'FORMHP-COLD-MCP RELEASED 94.9 MiB (budget 0:
    the card has no room for a pool)': the pool was dropped by the NEXT convert wave, after CHUNK-FIT had priced the chunk with those bytes booked, 248 MiB in the
    inventory): re-read the budget of every cold stream NOW and drop a pool the card no longer has the room for (the same rule ``_convert_cached_locked`` applies lazily at its
    next wave). Returns the MiB released (0 = nothing held / the budget still pays it). Never raises."""
    freed = 0.0
    for st in list(_MCP_STREAMS):
        try:
            freed += float(st._mcp_trim_for_chunk(why))
        except Exception:  # noqa: BLE001 -- an instrument-grade trim: the lazy release stays the fallback
            pass
    return freed


#: formhp-buffer-swap-1119 S6a: the form source every cold stream of this process uses (set by formhp_construct._attach_bufswap): ``store`` the shared
#: Marlin ring, ``codec_fn(layer)``, ``row_expert_fn(layer) -> int array`` (CPU row -> expert id, -1 = none)
FORM_SOURCE: Dict[str, Any] = {}


def form_stream_on() -> bool:
    """formhp-buffer-swap-1119 S6a ``FLLIPER_FORMHP_COLD_FORM_STREAM`` (default ON): a prefill layer's cold experts stream as Marlin form records (no convert)."""
    import os as _os

    return str(_os.environ.get("FLLIPER_FORMHP_COLD_FORM_STREAM", "1") or "1").strip().lower() not in ("0", "false", "off", "no", "")


def form_split_on() -> bool:
    """formhp-coldsplit-1128 (306) ``FLLIPER_FORMHP_COLD_FORM_SPLIT`` (default ON): a prefill layer whose cold experts lie only PARTLY in the form ring takes
    those from their Marlin records and streams only the others from their ggml CPU rows; ``0`` = the layer goes the ggml path whole, as before (306)."""
    import os as _os

    return str(_os.environ.get("FLLIPER_FORMHP_COLD_FORM_SPLIT", "1") or "1").strip().lower() not in ("0", "false", "off", "no", "")


def form_ring_only_on() -> bool:
    """formhp-coldring-1121 ``FLLIPER_FORMHP_COLD_FORM_RING_ONLY`` (default ON): the form stream of a prefill layer takes its Marlin records only when ALL of them
    are in the ring already; a layer with a record that is not takes the ggml path from the lend band's CPU rows (pinned, converted on the card) instead of reading
    the record from NVMe on the forward thread. ``0`` = the blocking read of 19.11."""
    import os as _os

    return str(_os.environ.get("FLLIPER_FORMHP_COLD_FORM_RING_ONLY", "1") or "1").strip().lower() not in ("0", "false", "off", "no", "")


class ColdBlock:
    """qwen-1223 (FORMHP-COLD-BESIDE): a layer's streamed experts as ONE block on the card, handed to the card's own tier call instead of being computed here. ``block`` in the arena's format, there for
    every kernel queued on this stream from now on (the wait for its copies stands in front of it); ``slots`` int32 [T, k] = a lookup's place in it, -1 = none; ``n`` its experts. :meth:`done` behind
    the last call that reads it: the ring's groups go back, the next layers' copies are queued."""

    __slots__ = ("block", "slots", "n", "_then")

    def __init__(self, block: Any, slots: torch.Tensor, n: int, then: Callable[[], None]):
        self.block, self.slots, self.n, self._then = block, slots, int(n), then

    def done(self) -> None:
        then, self._then, self.block = self._then, None, None
        if then is not None:
            then()



def _format_form_block(stacked: Dict[str, torch.Tensor], layer: Optional[int] = None) -> Any:
    """formhp-exl3-1121: the boot format's own arena block over stacked payload fields ``{field: [n, ...]}`` (no copy), or None when the
    format has none (its payload is the Marlin block's: the caller builds that). The records come into the fields behind this: what they are of is asked of ``layer`` where a format has that written in one of
    them (GGUF's types)."""
    try:
        from flliper.srt import formhp_expert_format as _ef

        fmt = _ef.current()
        ops = getattr(fmt, "ops", None)
        keys_fn = getattr(ops, "device_payload_keys", None)
        blk_fn = getattr(ops, "device_block_from_fields", None)
        if keys_fn is None or blk_fn is None:
            return None
        of = getattr(ops, "layer_payload_key", None) if layer is not None else None
        return blk_fn(stacked, of(int(layer)) if of is not None else keys_fn({f: [t[0]] for f, t in stacked.items()})[0])
    except Exception:  # noqa: BLE001 -- not this format's fields: the Marlin block
        return None


class GpuStreamColdWave:
    """``(layer, h [T,H] bf16 on the card, cpu_slots int32 [T,k] (CPU row or -1), weights fp32 [T,k]) -> fp32 [T,H]`` on the
    card: the cold experts' share of a prefill window. ``cpu_arenas`` = the CPU tier's placed experts (``layer -> [ExpertGGML]``
    indexed by CPU row; read at call time, so in-place swap writes are seen exactly as by the CPU engine)."""

    name = "gpu-stream"
    runs_on_cpu = False
    runs_on_gpu = True

    #: FORMHP-COPY-GATE: a card's own comes with ``__init__``; an object made without it has this one, which takes nothing
    gate = _copy_gate.Gate("cpu")
    #: FORMHP-LANDED: .. and no landing place
    landed: Any = None
    #: may GGUF experts be added where the window's sums stand in this pass (``gguf_tiles.add_on``)? None = nobody has said that a pass begins: asked at every call
    adds_direct: Optional[bool] = None

    def pass_begins(self) -> None:
        """In front of a pass's first window (``formhp_worker_forward``): a switch that is turned while the server runs holds for whole passes, never from the middle of one on."""
        from flliper.srt.expfmt.kernel_impl import gguf_tiles

        self.adds_direct = gguf_tiles.add_on()

    #: the ring's slots and the bound on copies ahead are the environment's of now (:func:`ring_slots_now`, :func:`inflight_now`: the server's stream, :func:`cold_stream_from_env`); False = the numbers it has
    ring_live = False

    def __init__(self, cpu_arenas: Mapping[int, Sequence[Any]], *, device: Any, wave: int = DEFAULT_WAVE,
                 stream_all_min: int = DEFAULT_STREAM_ALL_MIN, sub_chunk_rows: int = 2048,
                 convert: Optional[Callable] = None, tier_fn: Optional[Callable] = None,
                 pin: bool = True, register: Optional[Callable[[int, int], int]] = None, copy_stream: bool = True,
                 prefetch: bool = True, ring_slots: Optional[int] = None, ring_slots_deep: Optional[int] = None,
                 deep_ring_tokens: int = DEFAULT_DEEP_RING_TOKENS, side_call: bool = True,
                 side_wave: int = DEFAULT_SIDE_WAVE, grouped: bool = True):
        if wave <= 0:
            raise ValueError(f"wave must be > 0, got {wave}")
        self.arenas = cpu_arenas
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
        self.wave = int(wave)
        self.stream_all_min = int(stream_all_min)
        self.sub_chunk_rows = max(1, int(sub_chunk_rows))
        self.convert = convert if convert is not None else _default_convert()
        self.tier_fn = tier_fn if tier_fn is not None else _default_tier_fn
        self.pin = pin_cold_arenas(cpu_arenas, register) if (pin and (self.cuda or register is not None)) else PinReport()
        self._copy_stream = torch.cuda.Stream(device=self.device) if (self.cuda and copy_stream) else None
        if self._copy_stream is not None:  # formhp-roomchg-1105 STREAMS-BUSY (instrument only)
            from flliper.srt import formhp_stream_names as _fsn

            _fsn.note("cold_copy", self._copy_stream)
        self.spans = _Spans(self.cuda)
        self.landed: Any = None                    # FORMHP-LANDED (formhp_landed.Landed): rows no process registered, by way of page-locked memory
        self.routed = RoutedRing(self)             # FORMHP-ROUTED-RING: the buffers of a routed pass, from its first window to its last
        self.gate = _copy_gate.Gate(self.device)   # FORMHP-COPY-GATE: a wave in pieces, so that a small copy of another stream goes in between
        self.stats = {"calls": 0, "waves": 0, "experts": 0, "bytes": 0, "stream_all": 0, "gs_mismatch": 0}
        _MCP_STREAMS.add(self)   # formhp-pfroom-1113: CHUNK-FIT trims the convert pool of every cold stream before it prices a chunk (mcp_trim_for_chunk)
        self._gs_checked: set = set()
        # formhp-prefill2-1026: cross-layer prefetch of a stream-all chunk (Basalt: "the copy engine keeps working through the
        # attention halves"). The two ring halves persist for the round; at the end of layer L's call the first waves of
        # layer L+1 (every cold expert, fixed order: no routing needed) are queued on the copy stream behind the converts that
        # last read their half, so they land while L's tail, the peers' wait and L+1's dense layers run. end_round() drops it.
        self.prefetch = bool(prefetch)
        self._ring: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None
        self._ring_key: Optional[Tuple[Any, ...]] = None
        self._ring_consumed: List[Any] = [None, None]
        self._next_half = 0  # the next ring group to fill (round robin = the least recently used group)
        self._ahead: Dict[int, List[Tuple[Tuple[int, ...], int, Any]]] = {}
        #: formhp-coldplan-1102 (LEVER 3, review 49): the NEXT window's host plan, built while THIS window's copies run
        #: (the prefetch phase fills the copy engine anyway); layer -> (rows-tuple, snapshot, (pos_lut, sg, sd)). The snapshot
        #: holds len(experts) + every streamed row's (sg, sd) -- what _plan reads; rows AND snapshot must match at consume,
        #: else the plan is rebuilt inline (plans_stale). Bit-identical either way: the plan is a pure function of what the
        #: snapshot covers.
        #: formhp-creditwait-1109: the 4th field is the plan's producer mark (stream, event) -- see _plan_handoff_take.
        self._ahead_plan: Dict[int, Tuple[Tuple[int, ...], Tuple[int, Tuple[Any, ...]], Tuple[Any, Any, Any], Any]] = {}
        self.stats["prefetched_waves"] = 0
        self.stats["prefetch_hits"] = 0
        # formhp-pfbw-1026: the stream-all ring spans LAYERS (Basalt prefill.cpp 1655-1657 / 1720-1747: every non-resident
        # expert of every layer in fixed order through a ``ring``-slot ring on its own copy stream; a slot is refilled once
        # the entry ``ring`` before it was consumed). Here the slots come in groups of ``wave`` (one convert + Marlin call per
        # group); ``ring_slots // wave`` groups (at least 2), deep from ``deep_ring_tokens`` rows on. None = 2 groups (the
        # formhp-prefill2 ring: two waves, one layer ahead). The prefetch cursor walks layer + 1, layer + 2, ... until every
        # group holds a copy not yet consumed.
        self.ring_slots = int(ring_slots) if ring_slots else 2 * self.wave
        self.ring_slots_deep = int(ring_slots_deep) if ring_slots_deep else self.ring_slots
        self.deep_ring_tokens = int(deep_ring_tokens)
        self.ring_rows_per_group = RING_ROWS_PER_GROUP
        self._ring_short = False  # the deep ring did not fit this round (the two-wave ring runs; reset at the round end)
        self._pf_cursor: Optional[Tuple[int, int]] = None  # (layer, wave index) the prefetch issues next
        self.stats["prefetch_dropped"] = 0
        # formhp-peercold-1026: ``next_rows(layer, T)`` -> the rows THIS card will stream for that layer (its share of a window split
        # over the three cards, ``formhp_peer_cold.HostPeerCold.predict``); the prefetch queues only those. None = every cold row.
        self.next_rows: Optional[Callable[[int, int], Optional[Sequence[int]]]] = None
        # formhp-prefill3-1026: ``live_rows(layer)`` -> the CPU rows that hold a CPU-tier expert NOW (the tier map's host mirror,
        # ``ExpertTierMap.live_cpu_rows``). A stream-all window streams only those: the arena also holds a standby row of every
        # host expert (FORMHP-KVELASTIC), which carries no lookup while its expert is resident on the host (formb31: 4197 of 11066
        # streamed rows, 37 % of the H2D bytes). None = every row of the arena (the old behaviour, tests).
        self.live_rows: Optional[Callable[[int], Sequence[int]]] = None
        #: formhp-prefill3-1026: the measured stream-all threshold (``StreamAllPolicy``; None = the fixed ``stream_all_min``)
        self.policy: Optional[StreamAllPolicy] = None
        self.stats["rows_skipped"] = 0
        self._round_skipped = 0
        self._last_T = 0
        #: formhp-pffp4-1026: the host card's fused FP4 wave (``formhp_pffp4.FusedColdWave``, set by ``attach_pffp4`` after its
        #: self-test); None = every wave converts ggml -> Marlin and runs Marlin W4A16 (the peers, sm_86, always)
        self.fused: Optional[Any] = None
        #: formhp-pfbal-1026 (R3, Basalt prefill.cpp :756-760 / :1728-1733 kPeerInFlight = 16, MIT): while the 3080s' partials
        #: still have to come in over this card's link, at most this many EXPERTS of prefetch are queued on the copy engine
        #: (rounded up to whole waves, at least one) -- copies on one link are served in the order they were queued, and the
        #: partials' reads would otherwise wait behind up to a whole deep ring (384 x 2.76 MB ~ 1 GB, ~40 ms). The host refills
        #: the ring from its collect spin (``pump(capped=True)``) and deep once the window's partials are in
        #: (``pump(capped=False)``). 0 = no cap (the pfbw ring: prefetch to the ring's depth at the layer end).
        self.inflight_cap_experts = 0
        self._pump_layer: Optional[int] = None
        self.stats["prefetch_capped"] = 0
        self.stats["pumped_waves"] = 0
        #: formhp-coldh2d-1031: a second call on a layer of the running ring round (the PFHYB miss rescue, its fall-back, a failed
        #: peer's share) is a SIDE CALL -- own buffers of at most ``side_wave`` experts on its own copy stream; the ring, its
        #: groups, the cross-layer prefetch and ``_last_T`` stay untouched. False = the old path (A/B only).
        self.side_call = bool(side_call)
        self.side_wave = max(1, int(side_wave))
        self._side_stream: Optional[Any] = None
        #: the layer of the last MAIN ring call of the running ring round (None after end_round): a rescue / fall-back / failed peer
        #: share always comes inside that layer's window, a new round's first call (layer 0 after L - 1) never matches it
        self._main_layer: Optional[int] = None
        self.stats["side_calls"] = 0
        self.stats["side_waves"] = 0
        self.stats["side_oom"] = 0
        #: formhp-coldh2d-1031 GROUPED LAYER: a format whose cold
        #: converter is the identity (ring rows ARE arena rows, ``convert.grouped``: GGUF) computes ALL of a stream-all layer's
        #: cold experts in ONE call of its own arena kernel over the whole ring (one tensor, global slot ids) instead of one call
        #: per wave. formhp-coldgroup-nvfp4-1104 (package G): the Marlin format of the production boot (NVFP4) joined through
        #: ``convert.grouped`` + ``convert.grouped_scales`` (one convert over the used slices + one tier call per sub-chunk);
        #: a Marlin format WITHOUT those flags keeps the per-wave path byte-equal.
        self.grouped = bool(grouped) and bool(getattr(self.convert, "grouped", False))
        #: formhp-coldgroup-nvfp4-1104 (package G): the grouped converter of a Marlin
        #: format (NVFP4) consumes the rows' GLOBAL SCALES: the grouped call gathers the USED ring slices + their scales into one
        #: batch, converts it once and calls the tier with packed slot ids. Identity formats (GGUF) keep the whole-ring convert.
        self.grouped_scales = self.grouped and bool(getattr(self.convert, "grouped_scales", False))
        self._ring_big: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self.stats["grouped_calls"] = 0
        self.stats["grouped_fallback"] = 0
        #: formhp-copyahead2-1104 (P3 step 2, layers/moe/formhp_copy_ahead.py): the heavy cold experts of layer + 1, estimated and
        #: copied INTO this pool at the end of layer's window (CopyAheadEstimate.end_window -> copy_ahead_fill), so layer + 1's
        #: window finds them on the card while the dense half and its peer collects still run -- each routed window's first-wave
        #: copy is otherwise fully exposed at its start (FORMHP-PREFILLBW wait_copy_ms). At most half a wave of slots per layer
        #: (ahead_n caps it); end_round drops the pool. layer -> (arena rows in fill order, gu rows, down rows)
        self._ca_pool: Dict[int, Tuple[List[int], torch.Tensor, torch.Tensor, int, Tuple[Any, ...]]] = {}
        #: §93 (230ej death, the kept pass pool's 2507 MiB "p"): the pool tensors were allocated per layer on the compute stream (inside the pass's route) and freed with
        #: record_stream(copy stream) -- 27 pairs of 56 + 28 MiB pending-free at the OOM (the host runs ~27 layers ahead of the copy stream), 1 % of the copied rows used. Now ``_CA_SLOTS``
        #: persistent slot pairs (allocated outside the route, round-robin, reused in copy-stream order, released at the round's end), an entry carries the slot's generation
        self._ca_slots: Optional[Dict[str, Any]] = None
        self._ca_gen: Dict[int, Tuple[int, int]] = {}
        #: formhp-copyahead2-1104 (review F1b): the stale-guard source -- wired by formhp_construct to ``lambda: tier_map.version``
        #: (the tier map bumps it on swap commits / KV-elastic copy-down / KV-AHEAD rehanging rows); None = snapshot-only guard
        self.ca_tier_version: Optional[Callable[[], int]] = None
        self.stats["ca_pool_rows"] = 0
        self.stats["ca_pool_bytes"] = 0
        self.stats["ca_pool_hits"] = 0     # fresh rows TAKEN from the pool (an entry consumed, every row of it) — NOT a hit counter (F4')
        self.stats["ca_pool_stale"] = 0
        self.stats["ca_pool_used"] = 0     # P-f2 F4' (re-review): rows of the entry THIS call actually streams (the honest rate numerator)

    # -- helpers -------------------------------------------------------------------------------------------------
    def all_rows(self, layer: int, n_rows: int, count: bool = True) -> List[int]:
        """The rows a stream-all window of ``layer`` streams: the live CPU rows (``live_rows``), else every arena row."""
        if self.live_rows is None:
            return list(range(n_rows))
        rows = [int(r) for r in self.live_rows(layer) if 0 <= int(r) < n_rows]
        if count:
            self.stats["rows_skipped"] += n_rows - len(rows)
            self._round_skipped += n_rows - len(rows)
            # review s40 (proposal 1): the gather reads exactly the live rows of ONE layer -- the high-water of those counts bounds the slots a grouped batch can
            # really use (the plan's cold-group term takes min(ring cap, this x GROUP_MARGIN))
            if len(rows) > int(getattr(self, "live_rows_hw", 0)):
                self.live_rows_hw = len(rows)
        return rows

    def take_skipped(self) -> int:
        """Idle rows not streamed since the last call (the round's ``cold_rows_idle_skipped``)."""
        n, self._round_skipped = self._round_skipped, 0
        return n

    # -- formhp-copyahead2-1104 (P3 step 2): the estimated layer + 1 copied into the pool ------------------------------
    def _ca_book(self) -> None:
        """The pool's held MiB under its own ledger scope (the total of the living entries; hold replaces the name each time)."""
        try:
            from flliper.srt import formhp_vram_ledger as _fvl

            sl = self._ca_slots
            if sl is not None:   # §93: the persistent slots are the held bytes (an entry is a view of one)
                mib = sum(float(g.numel() * g.element_size() + d.numel() * d.element_size()) for g, d in sl["bufs"])
            else:
                mib = sum(float(g.numel() * g.element_size() + d.numel() * d.element_size()) for _r, g, d, _v, _s in self._ca_pool.values())
            if _fvl.has_entry(_fvl.CA_SLOTS_ITEM):   # §97: the plan books the slot pairs (copy-ahead slots): a second hold of the same bytes would count them twice
                return
            _fvl.hold("ca pool", mib / 2**20)
        except Exception:  # noqa: BLE001 -- an instrument; the booking line never breaks a window
            pass

    #: §93 persistent copy-ahead slot pairs: enough that a fill never overwrites the pair the next layer is about to take (one pair is taken per layer, the fill for layer + 1 runs at
    #: the end of layer's window), one more for the pair a late take still holds
    _CA_SLOTS = CA_SLOT_PAIRS

    @staticmethod
    def _ca_outside_route() -> Any:
        """The context the slot pairs are allocated AND released in: the pass's route suspended (``formhp_pfpool._outside_route``), else a no-op context."""
        try:
            from flliper.srt import formhp_pfpool as _pp

            return _pp._outside_route()
        except Exception:  # noqa: BLE001 -- the allocation / release in place (the route, if any)
            return contextlib.nullcontext(False)

    def _ca_cold_max(self) -> Optional[int]:
        """nemochonk-1219 (e15): the most CPU-tier experts ONE layer holds now (the live rows of the tier map's mirror; without it
        the arena rows), None when unreadable -- :func:`ca_pair_rows`' ``cold_experts``. Read only when a pair is (re)allocated."""
        try:
            if self.live_rows is not None:
                return max((len(self.live_rows(int(l))) for l in self.arenas), default=0)
            return max((len(v) for v in self.arenas.values()), default=0)
        except Exception:  # noqa: BLE001 -- unreadable: one wave, as before
            return None

    def _ca_take_slot(self, n: int, e0: Any) -> Tuple[int, torch.Tensor, torch.Tensor, int]:
        """The next slot pair, its first ``n`` rows: ``(slot, gu rows, down rows, generation)``. The pairs are allocated once per round (a larger ``n`` or another expert form
        re-allocates), OUTSIDE the pass's route (``formhp_pfpool._outside_route``: the general pool, a failed cudaMalloc there flushes the cache) and re-used round-robin in COPY-STREAM
        order: the fill and the only reader (``_copy_wave``'s device-to-device row copies) run on the copy stream, so a later fill is ordered behind the earlier read -- no per-layer
        alloc / free, no record_stream, no pending-free blocks."""
        key = (tuple(e0.gu.shape), tuple(e0.down.shape), e0.gu.dtype, e0.down.dtype)
        sl = self._ca_slots
        if sl is None or sl["key"] != key or sl["cap"] < n:
            self.ca_release_slots("capacity" if sl is not None else "first fill")
            sl = None   # rsrest-1109: the old pairs' last reference went in ca_release_slots, inside the suspended route -- not at the rebind below
            cap = ca_pair_rows(int(n), self._ca_cold_max())   # nemochonk-1219 (e15): by need (was max(n, 32) whatever lay cold)
            ctx = self._ca_outside_route()
            with ctx:
                bufs = [(torch.empty((cap, *key[0]), dtype=key[2], device=self.device), torch.empty((cap, *key[1]), dtype=key[3], device=self.device))
                        for _ in range(self._CA_SLOTS)]
            self._ca_slots = sl = {"key": key, "cap": cap, "bufs": bufs, "gen": [0] * len(bufs), "i": -1}
            self.stats["ca_slot_allocs"] = self.stats.get("ca_slot_allocs", 0) + 1
            try:   # (e20) allocated against THE size the plan books (ca_pairs_bytes): more than that is an unbooked allocation -- named, every time
                _got = sum(g.numel() * g.element_size() + d.numel() * d.element_size() for g, d in bufs)
                _book = len(bufs) * int(cap) * int(ca_row_bytes())
                if _got > _book:
                    self.stats["ca_slot_overbook"] = self.stats.get("ca_slot_overbook", 0) + 1
                    logger.warning("FORMHP-COPYAHEAD SLOTS UNBOOKED: %d pairs of %d rows take %d B, the size function books %d B (%d B a row "
                                   "against ca_row_bytes %d) -- %d B allocated and not booked; the expert form of these rows is not the CPU "
                                   "tier's (gu %s %s, down %s %s)", len(bufs), cap, _got, _book, _got // max(1, len(bufs) * int(cap)),
                                   int(ca_row_bytes()), _got - _book, key[0], key[2], key[1], key[3])
            except Exception as exc:  # noqa: BLE001 -- no boot format / geometry (a stand-in): named once, the pairs are there
                if not self.stats.get("ca_slot_size_unread"):
                    self.stats["ca_slot_size_unread"] = 1
                    logger.warning("FORMHP-COPYAHEAD SLOTS size not checked against its booking: %s: %s", type(exc).__name__, exc)
            if self.stats["ca_slot_allocs"] == 1:
                logger.info("FORMHP-COPYAHEAD SLOTS ON: %d persistent pairs of %d rows (%.0f MiB held while a round runs; was one pair allocated and freed per layer in the pass's route: "
                            "27 pending-free pairs = 2268 MiB in the kept pool at the 230ej OOM); effect: FORMHP-POOLS kept row 'p' (pending), FEATURE-EFFECT pf-copyahead ca_pool_* and the "
                            "FORMHP-COPYAHEAD SLOTS line below (§93)", len(bufs), cap, sum(g.numel() * g.element_size() + d.numel() * d.element_size() for g, d in bufs) / 2**20)
        sl["i"] = (sl["i"] + 1) % len(sl["bufs"])
        i = sl["i"]
        sl["gen"][i] += 1
        gu, dn = sl["bufs"][i]
        self.stats["ca_slot_reuse"] = self.stats.get("ca_slot_reuse", 0) + 1
        return i, gu[:n], dn[:n], sl["gen"][i]

    def ca_release_slots(self, why: str = "round end") -> None:
        """§93: the persistent copy-ahead pairs go back (a round's end, or a re-allocation): the copy stream is the only other user, so the buffers are marked used on it once
        before the references drop. Entries made from them are stale from now on (the generation guard of ``_ca_take``)."""
        sl, self._ca_slots = self._ca_slots, None
        if sl is None:
            return
        _t = time.monotonic()
        if _t - float(getattr(self, "_ca_said_t", -1e18)) >= 20.0:
            self._ca_said_t = _t
            logger.info("FORMHP-COPYAHEAD SLOTS released (%s): allocs=%d reuse=%d stale=%d pool_rows=%d pool_used=%d entries filled=%d taken=%d expired=%d (a refilled slot makes an older entry stale, never read; §93)", why,
                        int(self.stats.get("ca_slot_allocs", 0)), int(self.stats.get("ca_slot_reuse", 0)), int(self.stats.get("ca_slot_stale", 0)),
                        int(self.stats.get("ca_pool_rows", 0)), int(self.stats.get("ca_pool_used", 0)), int(self.stats.get("ca_filled", 0)),
                        int(self.stats.get("ca_taken", 0)), int(self.stats.get("ca_expired", 0)))
        self.stats["ca_expired"] = self.stats.get("ca_expired", 0) + len(self._ca_pool)
        self._ca_pool.clear()
        self._ca_gen.clear()
        cs = self._copy_stream
        # rsrest-1109: the record_stream AND the drop of the last reference run with the pass's route SUSPENDED (the pair the allocation
        # in _ca_take_slot uses). Under a STANDING route torch 2.11 parks a record_stream'd free in deferred_blocks until the pass ends. In the suspended window free() only
        # inserts its events (CUDACachingAllocator.cpp v2.11 free ~2003-2019): the block is NOT parked, but it comes back only through process_events, which runs in the next
        # malloc with an empty captures_underway -- here the re-allocation in _ca_take_slot itself (a failed cudaMalloc there syncs and frees the events), else the pass's end.
        # So the old 253 MiB are reusable by the very allocation that follows, never freed before the copy stream's last read (review rsrest-1109 A2).
        # Residue (review H5): _ca_take hands out VIEWS of the slots (``picked``, __call__); if a capacity re-allocation runs while a ``picked`` still lives, its last reference
        # drops later, under the route, and that pair stays parked until the pass's end (at most one pair; correctness is untouched).
        with self._ca_outside_route():
            if cs is not None and self.cuda:
                for g, d in sl["bufs"]:
                    g.record_stream(cs)
                    d.record_stream(cs)
            sl["bufs"] = None
            g = d = None
            del sl
        self._ca_book()

    def copy_ahead_fill(self, layer: int, rows: Sequence[int]) -> int:
        """Copy the estimated heavy cold experts of ``layer`` (arena rows, fill order) host -> card into one pool tensor pair.
        The pair is ALLOCATED on the compute stream, so the copy stream first waits for it (the ``_ring_for`` pattern:
        ``cs.wait_stream(current)``), and both tensors ``record_stream(cs)`` so the caching allocator never recycles them under
        a pending copy. Entries carry the tier-map version + the plan snapshot they were filled under (:meth:`_ca_take` refuses
        a mismatch: old bytes must not meet fresh scales). Held MiB are booked under the ledger scope "ca pool". Returns the
        rows copied (0: nothing taken). Bit-identical either way: the same bytes cross at a different time."""
        experts = self.arenas.get(int(layer)) or []
        if not experts:
            return 0
        rows = [int(r) for r in rows if 0 <= int(r) < len(experts)]
        ver = self.table_version()
        if not rows or ver is None:                          # (no version: nobody could tell later whose bytes they are, they cross inline)
            return 0
        e0 = experts[rows[0]]
        try:
            slot_i, gu, dn, gen = self._ca_take_slot(len(rows), e0)
        except torch.OutOfMemoryError as exc:
            self.stats["side_oom"] = self.stats.get("side_oom", 0) + 1  # same named fall-back: inline copies cover the miss
            try:  # §93: a caught OOM is no OOM step (formhp_vram_ledger.oom_caught) -- 230ej: three of these (44 / 50 / 58 MiB = the copy-ahead pairs) raised the OOM-RESERVE 1920 -> 2048
                from flliper.srt import formhp_vram_ledger as _fvl

                _fvl.oom_caught("FORMHP-COPYAHEAD fill (copied inline)", exc)
            except Exception:  # noqa: BLE001 -- an instrument
                pass
            return 0
        cs = self._copy_stream
        snap = self._plan_snapshot(experts, rows)
        with (torch.cuda.stream(cs) if cs is not None else contextlib.nullcontext()):
            if cs is not None:  # the tensors were created on the compute stream (the _ring_for ordering pattern)
                cs.wait_stream(torch.cuda.current_stream(self.device))
            _fresh.slot(gu, dn)
            torch._foreach_copy_(list(gu.unbind(0)) + list(dn.unbind(0)),
                                 [experts[r].gu for r in rows] + [experts[r].down for r in rows], non_blocking=True)
        self._ca_pool[int(layer)] = (rows, gu, dn, ver, snap)
        self._ca_gen[int(layer)] = (slot_i, gen)
        self.stats["ca_filled"] = self.stats.get("ca_filled", 0) + 1
        for k in [l for l in self._ca_pool if l < int(layer)]:  # older layers of the running round go; a new round's first fill
            del self._ca_pool[k]                                 # drops everything outside its own rise (guarded on take too)
            self._ca_gen.pop(k, None)
            self.stats["ca_expired"] = self.stats.get("ca_expired", 0) + 1       # §94: an entry nobody took
        self.stats["ca_pool_rows"] += len(rows)
        self.stats["ca_pool_bytes"] += int(gu.numel() * gu.element_size() + dn.numel() * dn.element_size())
        self._ca_book()
        return len(rows)

    def table_version(self) -> Optional[int]:
        """The version of the expert table now; it moves before a row of host RAM is read as another expert's. None = nobody can tell, and then no bytes that were copied ahead are taken for an expert's: their scales are
        no answer, every EXL3 expert has the same ones."""
        why = "it has none"
        try:
            if self.ca_tier_version is not None:
                return int(self.ca_tier_version())
        except Exception as exc:  # noqa: BLE001 -- said below
            why = f"{type(exc).__name__}: {exc}"
        if not self.stats.get("table_unread"):
            logger.warning("FORMHP-COLDSTREAM the version of the expert table cannot be read (%s): nothing is copied ahead, every expert is loaded when it is asked for", why)
        self.stats["table_unread"] = self.stats.get("table_unread", 0) + 1
        return None

    def ca_rows_here(self, layer: int) -> List[int]:
        """nemochonk-422b-1225 (FORMHP-PFLEVEL): the CPU rows of ``layer`` whose bytes were copied ahead and are still good (:meth:`_ca_take`'s own guards, nothing taken): the
        window's split leaves them to this card -- it gave 54 % of them to another card or the CPU (``use_ewma`` 0.46, 422B)."""
        mine = self.routed.here(layer)           # (ds41-1228, FORMHP-HEAT-AHEAD: .. or sent for by the heat)
        if mine:
            return mine
        ent, sg, sl = self._ca_pool.get(int(layer)), self._ca_gen.get(int(layer)), self._ca_slots
        if ent is None or (sg is not None and (sl is None or sl["gen"][sg[0]] != sg[1])):
            return []
        rows, _gu, _dn, ver, snap = ent
        experts = self.arenas.get(int(layer)) or []
        if not experts or snap != self._plan_snapshot(experts, rows) or self.table_version() != ver:
            return []
        return [int(r) for r in rows]

    def _ca_take(self, layer: int) -> Optional[Tuple[List[int], torch.Tensor, torch.Tensor]]:
        """This layer's pool, taken once (the first main call of the layer consumes it; a later second call runs inline).
        The stale guard (review 1104 F1b): swap commits, KV-elastic copy-down and KV-AHEAD rehang arena rows WITHIN a round --
        old pool bytes would meet fresh scales (Fehltoken class). Tier-map version AND plan snapshot must still match, else
        the entry is dropped and every row crosses inline."""
        ent = self._ca_pool.pop(int(layer), None)
        sg = self._ca_gen.pop(int(layer), None)
        if ent is None:
            return None
        self.stats["ca_taken"] = self.stats.get("ca_taken", 0) + 1
        sl = self._ca_slots
        if sg is not None and (sl is None or sl["gen"][sg[0]] != sg[1]):
            # §93: the slot was refilled (or released) after this entry was made -- its bytes are another layer's: never read (the rows cross inline)
            self.stats["ca_slot_stale"] = self.stats.get("ca_slot_stale", 0) + 1
            self._ca_book()
            return None
        rows, gu, dn, ver, snap = ent
        experts = self.arenas.get(int(layer)) or []
        stale = bool(experts) and (snap != self._plan_snapshot(experts, rows) or self.table_version() != ver)
        if stale or not experts:
            self.stats["ca_pool_stale"] = self.stats.get("ca_pool_stale", 0) + 1
            self._ca_book()
            return None
        self.stats["ca_pool_hits"] = self.stats.get("ca_pool_hits", 0) + len(rows)
        self._ca_book()
        return rows, gu, dn

    def _ca_picked(self, layer: int) -> Optional[Tuple[List[int], torch.Tensor, torch.Tensor]]:
        """This layer's estimated pool for the call that begins now (:meth:`_ca_take`), None = there is none."""
        return self._ca_take(int(layer)) if self._ca_pool else None

    def _rows(self, slots: torch.Tensor, n_rows: int, T: int, layer: int = -1) -> List[int]:
        if T >= self.stream_all_min:
            self.stats["stream_all"] += 1
            return self.all_rows(layer, n_rows) if layer >= 0 else list(range(n_rows))
        live = slots[slots >= 0]
        if live.numel() == 0:
            rows = []
        else:
            rows = [int(r) for r in torch.unique(live).tolist()]  # the one device->host read of a routed-only chunk
        if self.policy is not None and layer >= 0:
            self.policy.observe(T, len(rows), len(self.all_rows(layer, n_rows, count=False)), layer=layer)
        return rows

    def _stream_ctx(self):
        if self._copy_stream is None:
            return contextlib.nullcontext()
        return torch.cuda.stream(self._copy_stream)

    def _to_device(self, t: torch.Tensor) -> torch.Tensor:
        """Host tensor -> card without a host/device sync (pinned + non_blocking; the caching host allocator keeps the
        pinned block until the copy ran). A plain pageable copy would wait for ALL queued GPU work."""
        if not self.cuda:
            return t.to(self.device)
        from flliper.srt.formhp_pin_fallback import to_card

        return to_card(t, self.device, "cold_stream.to_device")

    def _side_copy_stream(self) -> Any:
        """formhp-coldh2d-1031: the side calls' own copy stream (lazy, one per card): their few copies never queue behind the
        ring's cross-layer prefetch (the copy engines run both; the link is shared)."""
        if self._side_stream is None:
            self._side_stream = torch.cuda.Stream(device=self.device)
        return self._side_stream

    def _side_buffers(self, rows: Sequence[int], w13_shape: Tuple[int, ...],
                      w2_shape: Tuple[int, ...]) -> Optional[List[Tuple[torch.Tensor, torch.Tensor]]]:
        """formhp-coldh2d-1031: a side call's per-call buffers -- at most ``side_wave`` experts each, double buffered when the call
        has more rows. None = they did not fit (counted, the caught OOM booked; the call takes the old ring path, never a dead
        window -- VRAM rule 24.10.: only a real OOM is hard)."""
        W = min(self.side_wave, len(rows))
        nbuf = 2 if len(rows) > W else 1
        try:
            return [(torch.empty((W, *w13_shape), dtype=torch.uint8, device=self.device),
                     _slot_buf("w2", W, w2_shape, self.device)) for _ in range(nbuf)]
        except torch.OutOfMemoryError:
            self.stats["side_oom"] += 1
            try:  # a caught OOM is no OOM step (formhp_vram_ledger.oom_caught)
                from flliper.srt import formhp_vram_ledger as _fvl

                _fvl.oom_caught("FORMHP-COLDSTREAM side buffers", None)
            except Exception:  # noqa: BLE001 -- an instrument
                pass
            if self.stats["side_oom"] == 1 or self.stats["side_oom"] % 256 == 0:
                logger.warning("FORMHP-COLDSTREAM SIDE OOM: %d x %d experts did not fit; this side call runs through the ring "
                               "(count=%d)", nbuf, W, self.stats["side_oom"])
            return None

    def _plan(self, layer: int, experts: Sequence[Any], rows: Sequence[int],
              scales: Optional[Sequence[Sequence[float]]] = None, lone: Sequence[int] = ()) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """ONE host->device transfer per call: ``pos_lut`` int64 [n_rows + 1] (CPU row + 1 -> position in ``rows``, -1 =
        not streamed) and the global scales (gate's for w13, down's for w2) of every streamed expert in ``rows`` order.
        ``scales`` (formhp-pfcold-1028): the caller's (sg, sd) per row, already written to the experts with su = sg -- no
        per-row loop here (and no gate/up mismatch to count).
        nemochonk-422b-1225: the bytes go over as they are and the card reads them in place -- no cast, no kernel. Made on the copy stream (:func:`_plan_first_on`) the three casts of before stood behind
        whatever the card was computing, and the layer's experts behind them. ``lone`` (ds41-1228): ``rows`` that have their place and are not computed here."""
        n_rows = len(experts)
        pos = torch.full((n_rows + 1,), -1, dtype=torch.int64)
        pos[torch.tensor(rows, dtype=torch.int64) + 1] = torch.arange(len(rows), dtype=torch.int64)
        if len(lone):
            pos[torch.tensor(lone, dtype=torch.int64) + 1] = -1
        if scales is not None:
            return self._plan_tables(pos, torch.tensor(scales, dtype=torch.float32).reshape(len(rows), 2).t())
        sg, sd = [], []
        for r in rows:
            e = experts[r]
            sg.append(float(e.sg))
            sd.append(float(e.sd))
            key = (layer, r)
            if key not in self._gs_checked:
                self._gs_checked.add(key)
                if float(e.sg) != float(e.su):
                    # Marlin carries ONE w13 global scale; the GPU tiers (and a swap onto them) use gate's, like this
                    self.stats["gs_mismatch"] += 1
        return self._plan_tables(pos, torch.tensor([sg, sd], dtype=torch.float32))

    def _plan_tables(self, pos: torch.Tensor, scales: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``pos`` int64 [n] and ``scales`` float32 [2, m] -> the same three tables on the card, parts of ONE block that came over in one transfer."""
        blob = self._to_device(torch.cat((pos.view(torch.uint8), scales.reshape(-1).view(torch.uint8))))
        a, m = 8 * int(pos.shape[0]), 4 * int(scales.shape[1])
        return blob[:a].view(torch.int64), blob[a : a + m].view(torch.float32), blob[a + m :].view(torch.float32)

    # -- formhp-rmcp3-1104 (P-e, H2 v3): the convert cache of this cold stream ---------------------------------------
    # The ggml -> Marlin convert of a CPU row is a pure function of the row's bytes and its two global scales. The cache keeps the
    # converted ONE-expert block per (layer, CPU row, ROW GENERATION, sg, sd). The generation (formhp_row_gen) is an integer every
    # CPU-row write path stamps (HostSwapStore._row_written / _row_seq_move busy, the foreign-store fallbacks, the reserve release,
    # Nvfp4ArenaStore.write): equal generation of the same row means no write window opened and no complete write landed since --
    # no byte probe, no clock. It is read at COPY time (_mcp_note_copy, before the H2D is queued) and compared at CONVERT time: a
    # row that moved in between is not cached, because the DMA may have read either generation. A row WITHOUT a usable generation
    # (a peer's view of the shared file, a foreign store, a busy row) takes the plain convert, never the cache.
    _MCP_HOLD = "cold MCP convert pool"
    _MCP_BUDGET_TTL_S = 1.0
    _MCP_BACKOFF_S = 10.0
    #: one lock for the pool and the copy records (the host's scheduler thread is the only caller today -- review (b) left it open --
    #: and an uncontended acquire is ~0.1 us): the staging block is a single buffer, two interleaved waves would corrupt it
    _MCP_LOCK = threading.RLock()

    def _in_place(self) -> Optional[Callable]:
        """The converter that leaves the staged rows where they are (:func:`cold_views_on`), or None = this format's rows are converted, or copied out."""
        conv = getattr(self.convert, "views", None)
        return conv if callable(conv) and cold_views_on() else None

    def _convert_raw(self, layer: int, a13: torch.Tensor, a2: torch.Tensor, asg: torch.Tensor, asd: torch.Tensor):
        if getattr(self.convert, "wants_layer", False):  # formhp-expfmt-gguf-1030: per-layer ggml types (GGUF)
            return self.convert(a13, a2, asg, asd, layer=layer)
        return self.convert(a13, a2, asg, asd)

    def _mcp_held_bytes(self) -> int:
        return int(getattr(self, "_mcp_bytes", 0)) + int(getattr(self, "_mcp_scr_bytes", 0))

    def _mcp_budget_mib(self, now: Optional[float] = None) -> int:
        """The pool size measured AGAINST THIS CARD'S FREE BYTES (read at most every ``_MCP_BUDGET_TTL_S``: a CUDA query is no
        per-wave cost): ``min(env ceiling, free + what the pool itself holds - the ledger's keep line)``. The pool's own bytes are
        added back -- they sit in ``free`` as taken, so without it the budget would shrink by the pool it measures. 0 = off."""
        t = time.monotonic() if now is None else float(now)
        memo = getattr(self, "_mcp_budget_memo", None)
        if memo is not None and t - memo[0] < self._MCP_BUDGET_TTL_S:
            return memo[1]
        try:
            from flliper.srt.environ import envs

            cap = int(envs.FLLIPER_FORMHP_COLD_MCP_MIB.get())
        except Exception:  # noqa: BLE001 -- an instrument never breaks the window
            cap = 256
        val = cap
        if cap > 0 and getattr(self, "cuda", False):
            try:
                free_b, _tot = torch.cuda.mem_get_info(self.device)
                free_mib = int(free_b) // 2 ** 20 + self._mcp_held_bytes() // 2 ** 20
                try:
                    from flliper.srt import formhp_vram_ledger as _fvl

                    keep = int(_fvl.runtime_line_mib(1024))
                except Exception:  # noqa: BLE001
                    keep = 1024
                val = max(0, min(cap, free_mib - keep))
            except Exception:  # noqa: BLE001 -- no info readable: the ceiling stands
                val = cap
        self._mcp_budget_memo = (t, max(0, int(val)))
        return self._mcp_budget_memo[1]

    def _mcp_book(self) -> None:
        """The held MiB (cached entries + staging block) in the VRAM ledger under its own name (0 drops the hold). qwen-1224: the book is asked first -- a hold that stands there with exactly this figure would only be
        written over by itself, and deciding it anew reads the driver and the allocator's table (0.6 ms a wave: 59 of the 300 ms of a pass of 200 rows, 86 ms in a wide one)."""
        try:
            from flliper.srt import formhp_vram_ledger as _fvl

            mib = float(self._mcp_held_bytes()) / 2 ** 20
            if not _fvl.stands(self._MCP_HOLD, mib):
                _fvl.hold(self._MCP_HOLD, mib)
        except Exception:  # noqa: BLE001
            pass

    def _mcp_release(self, why: str) -> None:
        """Drop the whole pool (cached entries AND the staging block) and reset the ledger hold to 0. Called when the budget is 0
        (a card that got tight: up to 256 MiB must not stay booked on it) and when the pool cannot hold two waves."""
        held = self._mcp_held_bytes()
        if getattr(self, "_mcp", None) is None and not held:
            return
        self._mcp = None
        self._mcp_bytes = 0
        self._mcp_scr = None
        self._mcp_sig = None
        self._mcp_scr_bytes = 0
        self._mcp_book()
        self.stats["mcp_released"] = self.stats.get("mcp_released", 0) + 1
        logger.info("FORMHP-COLD-MCP RELEASED %.1f MiB on %s (%s); the ledger hold %r is 0; waves convert plainly until the "
                    "budget allows a pool again", held / 2 ** 20, getattr(self, "device", "-"), why, self._MCP_HOLD)

    def _mcp_trim_for_chunk(self, why: str) -> float:
        """formhp-pfroom-1113: the pool is held only while the card's budget (``_mcp_budget_mib``: min(env ceiling, free + held - the ledger's keep line)) pays what it holds. Read
        FRESH (the 1 s memo cleared): a pool larger than the budget is dropped before the chunk is priced, not at the next wave. -> MiB released."""
        held = self._mcp_held_bytes()
        if held <= 0 or not _mcp_trim_on():
            return 0.0
        with self._MCP_LOCK:
            self._mcp_budget_memo = None   # a CUDA free read now, not the one of up to _MCP_BUDGET_TTL_S ago
            budget = self._mcp_budget_mib()
            held = self._mcp_held_bytes()
            if held <= 0 or held <= budget * 2 ** 20:
                return 0.0
            self._mcp_release("%s: budget %d MiB is below the %.1f MiB held (released before the chunk is priced; formhp-pfroom-1113)" % (why, budget, held / 2 ** 20))
            return held / 2 ** 20

    def _mcp_note_copy(self, token: Any, experts: Sequence[Any], wave: Sequence[int], unknown: bool = False) -> None:
        """Called by :meth:`_copy_wave` BEFORE the wave's H2D is queued: the generations of the wave's rows at that moment, keyed by
        the ring half that receives them. ``unknown`` (rows moved device -> device out of the estimate pool: bytes of an earlier
        copy) records None = not provable. Off (env 0) costs one dict lookup."""
        memo = getattr(self, "_mcp_budget_memo", None)
        if memo is not None and memo[1] <= 0 and time.monotonic() - memo[0] < self._MCP_BUDGET_TTL_S:
            return
        gens = None
        if not unknown:
            g = _rowgen.gen
            gens = tuple(g(experts[int(r)]) for r in wave)
        with self._MCP_LOCK:
            d = getattr(self, "_mcp_cg", None)
            if d is None:
                d = self._mcp_cg = {}
            if len(d) > 64:  # per-call buffers of the non-ring path die with their call: forget the old tokens
                d.clear()
            d[token] = (id(experts), tuple(int(r) for r in wave), gens)

    def _mcp_keys(self, layer: int, experts: Sequence[Any], wave: Sequence[int], token: Any):
        """(layer, CPU row, row generation at COPY time, sg, sd) per wave row; None = not provable (no copy record, another wave in
        the half, a row without a usable generation, a row that moved between the copy and now)."""
        with self._MCP_LOCK:
            rec = getattr(self, "_mcp_cg", {}).get(token) if token is not None else None
        if rec is None or rec[0] != id(experts) or rec[1] != tuple(int(r) for r in wave) or rec[2] is None:
            return None
        g = _rowgen.gen
        keys = []
        for r, g0 in zip(wave, rec[2]):
            e = experts[int(r)]
            if g0 <= 0 or g(e) != g0:
                return None
            keys.append((int(layer), int(r), g0, float(e.sg), float(e.sd)))
        return keys

    def _mcp_scratch(self, ent: Any, n: int):
        """The persistent staging block: one buffer per field the format carries, rows >= n (every wave fills ``[:n]`` and
        hands out a VIEW block of exactly n rows -- the shapes the plain convert produced today). Grows / re-signs and re-books
        when the format's field set or a bigger wave needs it; the OLD content never matters (the next fill overwrites)."""
        names = tuple(ent.fields()) + tuple(f for f in ("gs13_f32", "gs2_f32") if getattr(ent, f, None) is not None)
        sig = (names, tuple(tuple(getattr(ent, f).shape[1:]) for f in names))
        scr = getattr(self, "_mcp_scr", None)
        if scr is None or self._mcp_sig != sig or int(scr[0].w13.shape[0]) < n:
            from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl

            kw, tot = {}, 0
            for f in names:
                t = getattr(ent, f)
                bt = torch.empty((n, *tuple(t.shape[1:])), dtype=t.dtype, device=t.device)
                kw[f] = bt
                tot += int(bt.numel()) * int(bt.element_size())
            scr = (nl.MarlinExpertBlock(**kw, fmt=getattr(ent, "fmt", None)), names)
            self._mcp_scr, self._mcp_sig, self._mcp_scr_bytes = scr, sig, tot
            self._mcp_book()
        return scr

    # -- the shadow LRU (review 05.11. H2 v4 FIX): the cache costs n x F clone() launches + the staging copy per wave; at hit rate 0 (a wide pass:
    # thousands of (layer, row) pairs against ~59 entries) that is pure extra work on the scheduler thread. A KEY-ONLY LRU of the pool's size
    # measures how often the cache WOULD hit; clones, pool and staging exist only while that rate over a sliding window is >= ARM_RATE.
    _MCP_ARM_RATE = 0.05      #: armed at / above this windowed shadow rate, the pool is released below it
    _MCP_WIN_WAVES = 256      #: the sliding window (waves with provable rows)
    _MCP_MIN_ROWS = 512       #: rows in the window before the first decision (no verdict on noise)
    _MCP_DWELL_WAVES = 64     #: waves a state is kept before it may flip back (no flapping at the threshold)
    _MCP_SHADOW_EVERY = None  #: shadow sampling 1-in-N rows while not armed (None = FLLIPER_FORMHP_COLD_MCP_SHADOW_EVERY, default 4)

    def _mcp_shadow_every(self) -> int:
        """1-in-N row sampling of the shadow while the cache is not armed (read once per process: the env is a boot setting)."""
        e = self._MCP_SHADOW_EVERY
        if e is None:
            try:
                from flliper.srt.environ import envs

                e = int(envs.FLLIPER_FORMHP_COLD_MCP_SHADOW_EVERY.get())
            except Exception:  # noqa: BLE001
                e = 4
        return max(1, int(e))

    def _mcp_shadow_step(self, keys: Sequence[Any], n: int, rb: int, limit: int) -> bool:
        """One wave of the shadow: probe / insert every key into the key-only LRU (capacity = the entries the pool could hold beside one
        staging block of ``n`` rows), add (hits, rows) to the sliding window, decide armed / shadow. -> armed. Costs ~1 us per row, no
        device call, no allocation of tensors."""
        sh = getattr(self, "_mcp_sh", None)
        if sh is None:
            sh = self._mcp_sh = {"lru": {}, "win": collections.deque(), "hits": 0, "rows": 0, "armed": False, "since": 0, "waves": 0,
                                 "seen": 0, "fed": 0, "every": self._mcp_shadow_every()}
        every = 1 if sh["armed"] else sh["every"]
        cap = max(1, ((limit - n * rb) // max(1, rb)) // every)   # sampled keys are 1/every of the stream: the pool's reach shrinks alike
        lru = sh["lru"]
        hits = fed = 0
        for k in keys:
            if every > 1 and ((k[0] * 73856093) ^ (k[1] * 19349663)) % every:
                continue   # not in the sampled class of (layer, row): same rows are always in or always out, whatever the wave
            fed += 1
            if k in lru:
                hits += 1
                lru[k] = lru.pop(k)
            else:
                lru[k] = True
        while len(lru) > cap:
            del lru[next(iter(lru))]
        sh["seen"] += n
        sh["fed"] += fed
        win = sh["win"]
        win.append((hits, fed))
        sh["hits"] += hits
        sh["rows"] += fed
        if len(win) > self._MCP_WIN_WAVES:
            h0, r0 = win.popleft()
            sh["hits"] -= h0
            sh["rows"] -= r0
        sh["waves"] += 1
        rate = sh["hits"] / sh["rows"] if sh["rows"] else 0.0
        sh["rate"] = rate
        if sh["rows"] * every >= self._MCP_MIN_ROWS and sh["waves"] - sh["since"] >= self._MCP_DWELL_WAVES:
            want = rate >= self._MCP_ARM_RATE
            if want != sh["armed"]:
                sh["armed"], sh["since"] = want, sh["waves"]
                logger.info("FORMHP-COLD-MCP %s on %s: shadow hit rate %.3f over %d rows / %d waves (threshold %.2f; capacity %d entries)",
                            "ARMED" if want else "SHADOW (pool released)", getattr(self, "device", "-"), rate, sh["rows"], len(win),
                            self._MCP_ARM_RATE, cap)
        elif self._MCP_MIN_ROWS <= 0 and self._MCP_ARM_RATE <= 0.0:
            sh["armed"] = True   # tests / an explicit "always armed" setting
        return bool(sh["armed"])

    #: the fields of a MarlinExpertBlock that carry a leading expert dimension (``select`` picks exactly these)
    _MCP_FIELDS = ("w13", "w2", "s13", "s2", "gs13", "gs2", "gs13_f32", "gs2_f32", "z13", "z2", "g13idx", "g2idx", "sort13", "sort2")
    _MCP_HOLD_T = "cold MCP convert transient"

    @staticmethod
    def _mcp_index(miss: Sequence[int], device: Any) -> torch.Tensor:
        """The miss rows as an index tensor WITHOUT a blocking host-to-device copy: ``torch.as_tensor(list, device=cuda)`` is a pageable
        copy with ``cudaStreamSynchronize`` of the compute stream on the scheduler thread (review 05.11. MUST K). Built on the host,
        pinned, copied ``non_blocking=True`` (stream-ordered before the ``index_select`` that reads it)."""
        t = torch.tensor(list(miss), dtype=torch.long)
        if getattr(device, "type", "cpu") == "cuda":
            from flliper.srt.formhp_pin_fallback import to_card

            t = to_card(t, device, "cold_stream.index")
        return t

    @staticmethod
    def _mcp_family(mb: Any) -> bool:
        """True = ``mb`` is a block the pool can hold: a ``MarlinExpertBlock`` (its entries and the staging block are built as one). A format's
        own arena block (GGUF, EXL3) is outside the family and takes the plain path -- formhp-exl3-1121: the old test was duck-typed
        (``fields`` / ``nbytes`` present), which an EXL3 arena block passes without being a Marlin block; its convert is the identity
        anyway (the rows ARE the arena's bytes), so there is no conversion a pool could save."""
        from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl

        return isinstance(mb, nl.MarlinExpertBlock)

    def _mcp_entry(self, mb: Any, lj: int) -> Any:
        """Row ``lj`` of a converted block as ONE-expert block with its OWN storage (``clone()`` of a slice: a device-to-device copy, no
        index tensor, no sync; ``select`` built a list -> cuda index per call, and a view would pin the whole wave block in the LRU)."""
        from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl

        kw = {}
        for f in self._MCP_FIELDS:
            t = getattr(mb, f, None)
            kw[f] = None if t is None else t[lj : lj + 1].clone()
        return nl.MarlinExpertBlock(**kw, fmt=getattr(mb, "fmt", None))

    def _mcp_effect(self, hits: int, miss: int, nogen: int) -> None:
        """FEATURE-EFFECT ``cold_convert_cache`` (review 05.11. S-a): the hit RATE hits / (hits + miss + nogen) per wave and in total. A
        256 MiB pool at W = 32 holds ~30-60 entries; a wide pass streams thousands of (layer, row) pairs, so the expected rate there is ~0
        and the path is pure extra work -- the line must say it (NO_EFFECT), not hide it."""
        try:
            from flliper.srt import feature_effect as fe

            if "cold_convert_cache" not in fe._FEATURES:
                fe.register("cold_convert_cache", "hit_rate", 0.2, 1.0, cost="one observe per wave", lower_is_better=False,
                            physics_src="a hit saves the ggml->Marlin convert of a row; pool 256 MiB ~ 30-60 entries beside the staging block",
                            verdict_fn=_mcp_verdict)
            tot = int(hits) + int(miss) + int(nogen)
            if tot > 0:
                fe.observe("cold_convert_cache", float(hits) / tot)
            sh = getattr(self, "_mcp_sh", None)
            if sh is not None:   # the state and the shadow rate (what the cache WOULD hit), last observation wins
                fe.observe("cold_convert_cache", float(sh.get("rate", 0.0)), key="shadow_rate")
                fe.observe("cold_convert_cache", 1.0 if sh.get("armed") else 0.0, key="armed")
            for k, v in (("hits", hits), ("miss", miss), ("nogen", nogen)):
                if v:
                    fe.count("cold_convert_cache", k, int(v))
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    def _convert_cached(self, layer: int, experts: Sequence[Any], wave: Sequence[int], a13: torch.Tensor, a2: torch.Tensor,
                        asg: torch.Tensor, asd: torch.Tensor, token: Any = None):
        with self._MCP_LOCK:
            return self._convert_cached_locked(layer, experts, wave, a13, a2, asg, asd, token)

    def _convert_cached_locked(self, layer: int, experts: Sequence[Any], wave: Sequence[int], a13: torch.Tensor, a2: torch.Tensor,
                               asg: torch.Tensor, asd: torch.Tensor, token: Any):
        """The wave's ggml -> Marlin convert with the pool above. Anything not provable takes the plain batch path (counted): no usable
        generation, a converter outside the MarlinExpertBlock family, a pool that cannot hold two waves under the measured budget (backed
        off for ``_MCP_BACKOFF_S``).
        * FULL MISS (cold cache, the usual wide pass): the plain batch convert of the whole wave -- no index tensor, no ``select`` -- its block
          is returned as is; the cache keeps a ``clone()`` of every row.
        * HITS in the wave: the miss rows convert on their own (index built pinned, ``non_blocking``), hits come out of the cache, all rows are
          copied into the staging block (one ``_foreach_copy_`` per field) and the wave gets a view block.
        No host-blocking device call in either path (the scheduler thread keeps its run-ahead); bit-identical to the plain path (every field is
        row-batched by the converters, pinned per format in test_formhp_rmcp_1104)."""
        now = time.monotonic()
        budget = self._mcp_budget_mib(now)
        if budget <= 0:
            self._mcp_release("budget 0: the card has no room for a pool")
            return self._convert_raw(layer, a13, a2, asg, asd)
        if now < getattr(self, "_mcp_off_until", 0.0) or getattr(self, "_mcp_plain_family", False):
            return self._convert_raw(layer, a13, a2, asg, asd)
        n = len(wave)
        keys = self._mcp_keys(layer, experts, wave, token)
        if keys is None:
            self.stats["mcp_nogen"] = self.stats.get("mcp_nogen", 0) + n
            self._mcp_effect(0, 0, n)
            return self._convert_raw(layer, a13, a2, asg, asd)
        row_raw = (int(a13.numel()) * int(a13.element_size()) + int(a2.numel()) * int(a2.element_size())) // max(1, n)
        armed = self._mcp_shadow_step(keys, n, int(getattr(self, "_mcp_row_b", 0)) or row_raw, budget * 2 ** 20)
        if not armed:
            # SHADOW: nothing is held and nothing is cloned -- the plain batch convert, exactly as without the cache; the pool of an earlier
            # armed stretch is freed (ledger hold 0)
            self._mcp_release("shadow hit rate under %.2f: the cache would not pay" % self._MCP_ARM_RATE)
            mb = self._convert_raw(layer, a13, a2, asg, asd)
            if not self._mcp_family(mb):
                self._mcp_plain_family = True
                self.stats["mcp_plain"] = self.stats.get("mcp_plain", 0) + 1
            else:
                self._mcp_row_b = int(mb.nbytes()) // max(1, n)
            self.stats["mcp_shadow_waves"] = self.stats.get("mcp_shadow_waves", 0) + 1
            self._mcp_effect(0, n, 0)
            return mb
        cache = getattr(self, "_mcp", None)
        if cache is None:
            cache = self._mcp = {}
            self._mcp_bytes = 0
            self._mcp_scr = None
            self._mcp_sig = None
            self._mcp_scr_bytes = 0
            logger.info("FORMHP-COLD-MCP ON: pool ceiling-vs-free %d MiB on %s, keyed by (layer, row, ROW GENERATION, scales), held "
                        "under %r; FEATURE-EFFECT cold_convert_cache = hit rate, cold_convert_ms per round against the previous boot",
                        budget, getattr(self, "device", "-"), self._MCP_HOLD)
        limit = budget * 2 ** 20
        ents = [cache.get(k) for k in keys]
        miss = [j for j, e in enumerate(ents) if e is None]
        n_hit = n - len(miss)
        row_b = int(getattr(self, "_mcp_row_b", 0))
        if row_b and 2 * n * row_b > limit:   # known row size: the pool cannot hold two waves -> plain, before converting anything twice
            return self._mcp_toosmall(layer, a13, a2, asg, asd, budget, n, row_b, now, None)
        self.stats["mcp_hits"] = self.stats.get("mcp_hits", 0) + n_hit
        self.stats["mcp_miss"] = self.stats.get("mcp_miss", 0) + len(miss)
        self._mcp_effect(n_hit, len(miss), 0)
        full = None   # the plain block of a full-miss wave (returned as is)
        if len(miss) == n:
            mb = self._convert_raw(layer, a13, a2, asg, asd)
            if not self._mcp_family(mb):  # outside the block family: never cached
                self._mcp_plain_family = True
                self.stats["mcp_plain"] = self.stats.get("mcp_plain", 0) + 1
                return mb
            self._mcp_row_b = row_b = int(mb.nbytes()) // max(1, n)
            if 2 * n * row_b > limit:
                return self._mcp_toosmall(layer, a13, a2, asg, asd, budget, n, row_b, now, mb)
            for j, k in enumerate(keys):
                ents[j] = self._mcp_entry(mb, j)
            full = mb
        elif miss:
            # transient of this path (miss rows raw on the card + their converted block): booked while it lives, counted in the check
            self._mcp_book_transient(len(miss) * (row_raw + (row_b or row_raw)))
            try:
                idx = self._mcp_index(miss, a13.device)
                mbm = self._convert_raw(layer, a13.index_select(0, idx), a2.index_select(0, idx),
                                        asg.index_select(0, idx), asd.index_select(0, idx))
                if not self._mcp_family(mbm):
                    self._mcp_plain_family = True
                    self.stats["mcp_plain"] = self.stats.get("mcp_plain", 0) + 1
                    return self._convert_raw(layer, a13, a2, asg, asd)
                self._mcp_row_b = row_b = int(mbm.nbytes()) // max(1, len(miss))
                for lj, j in enumerate(miss):
                    ents[j] = self._mcp_entry(mbm, lj)
                del mbm
            finally:
                self._mcp_book_transient(0)
            if 2 * n * row_b > limit:
                return self._mcp_toosmall(layer, a13, a2, asg, asd, budget, n, row_b, now, None)
        missing = set(miss)
        for j, k in enumerate(keys):
            if j in missing:
                cache[k] = ents[j]
                self._mcp_bytes += int(ents[j].nbytes())
            else:
                cache[k] = cache.pop(k)  # a hit is the most recently used
        used = set(keys)
        scr_need = max(int(getattr(self, "_mcp_scr_bytes", 0)), n * row_b)
        while self._mcp_bytes + scr_need > limit and len(cache) > len(used):
            oldest = next(iter(cache))
            if oldest in used:
                cache[oldest] = cache.pop(oldest)  # keep this wave's rows; the next-oldest goes
                continue
            self._mcp_bytes -= int(cache.pop(oldest).nbytes())
        self.stats["mcp_calls"] = self.stats.get("mcp_calls", 0) + 1
        if self.stats["mcp_calls"] % 128 == 0:
            tot = max(1, self.stats.get("mcp_hits", 0) + self.stats.get("mcp_miss", 0) + self.stats.get("mcp_nogen", 0))
            logger.info("FORMHP-COLD-MCP n=%d hits=%d miss=%d nogen=%d hit_rate=%.3f entries=%d pool=%d/%d MiB (FEATURE-EFFECT "
                        "cold_convert_cache; cold_convert_ms against the previous boot)", self.stats["mcp_calls"],
                        self.stats.get("mcp_hits", 0), self.stats.get("mcp_miss", 0), self.stats.get("mcp_nogen", 0),
                        self.stats.get("mcp_hits", 0) / tot, len(cache), self._mcp_held_bytes() // 2 ** 20, budget)
        if full is not None:
            self._mcp_book()
            return full
        scr, names = self._mcp_scratch(ents[0], n)
        self._mcp_book()
        views = {f: getattr(scr, f)[:n] for f in names}
        # nemochonk-1219 (e8): through the ONE copy of expert fields (formhp_swap_codec.copy_pairs). Device 19.12.2026, Mistral
        # Large 5 (MXFP4): this line was ``torch._foreach_copy_`` -- 'FORMHP-COLDSTREAM FALLBACK cpu round=175 layer=5 rows=1309 ...
        # NotImplementedError: "foreach_tensor_copy" not implemented for 'Float8_e8m0fnu''. Card -> card, the scale fields s13 / s2 of
        # the cached rows: torch's CUDA foreach kernel does not carry that 1-byte dtype, so every wave WITH cache hits threw and its
        # cold experts ran on the CPU engine (the first boot in which the cache armed: 'FORMHP-COLD-MCP ON').
        from flliper.srt.layers.moe.formhp_swap_codec import copy_pairs as _copy_pairs

        for f in names:
            _copy_pairs([views[f][j : j + 1] for j in range(n)], [getattr(e, f) for e in ents])
        from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl

        return nl.MarlinExpertBlock(**views, fmt=getattr(scr, "fmt", None))

    def _mcp_toosmall(self, layer: int, a13: torch.Tensor, a2: torch.Tensor, asg: torch.Tensor, asd: torch.Tensor, budget: int, n: int,
                      row_b: int, now: float, mb: Any):
        """The pool cannot hold this wave twice under the measured budget: release it, back off, plain (``mb`` = the block already
        converted by a full miss is returned as is -- nothing converts twice)."""
        self._mcp_off_until = now + self._MCP_BACKOFF_S
        self._mcp_release("budget %d MiB is below two waves (%d rows x %.2f MiB)" % (budget, n, row_b / 2 ** 20))
        self.stats["mcp_toosmall"] = self.stats.get("mcp_toosmall", 0) + 1
        return mb if mb is not None else self._convert_raw(layer, a13, a2, asg, asd)

    def _mcp_book_transient(self, nbytes: int) -> None:
        """The miss path's transient (miss rows raw + converted, beside the pool) in the VRAM ledger while it lives (0 drops it)."""
        try:
            from flliper.srt import formhp_vram_ledger as _fvl

            _fvl.hold(self._MCP_HOLD_T, float(nbytes) / 2 ** 20)
        except Exception:  # noqa: BLE001
            pass

    # -- the call ------------------------------------------------------------------------------------------------
    def __call__(self, layer: int, h: torch.Tensor, slots: torch.Tensor, weights: torch.Tensor,
                 rows: Optional[Sequence[int]] = None, as_block: bool = False) -> Any:
        """``rows`` (formhp-peercold-1026): the CPU rows THIS card streams (the host's share of a window split over the three
        cards, ``formhp_peer_cold``); a lookup of any other row is not computed here. None = every routed row (or all of them
        from ``stream_all_min`` on). ``as_block`` (qwen-1223, FORMHP-COLD-BESIDE): a layer whose experts come as one block is not computed here but handed over (:class:`ColdBlock`);
        every other one is, and its partial returned as ever."""
        experts = self.arenas[layer]
        T, H = int(h.shape[0]), int(h.shape[1])
        out = None if as_block else torch.zeros((T, H), dtype=torch.float32, device=h.device)
        _pfline.step("zero")
        self.stats["calls"] += 1
        if T == 0 or not experts:
            return out if out is not None else torch.zeros((T, H), dtype=torch.float32, device=h.device)
        # formhp-coldh2d-1031: a second call on a layer of the running ring round is a SIDE CALL (its own buffers + copy stream);
        # it must not move ``_last_T`` either (a failed peer's share comes with T - s0 rows: the next layers' prefetch predicted
        # the split of the wrong T)
        side = self.side_call and self._main_layer == int(layer)      # (.. or of a layer in which this card streams nothing of its own, :meth:`no_share`)
        rows = self._rows(slots, len(experts), T, layer) if rows is None else [int(r) for r in rows]
        if not side:
            self._last_T = T
        if not rows:
            return out if out is not None else torch.zeros((T, H), dtype=torch.float32, device=h.device)
        e0 = experts[rows[0]]
        w13_shape, w2_shape = tuple(e0.gu.shape), tuple(e0.down.shape)
        stream_all = T >= self.stream_all_min
        ccs = self._copy_stream  # the copy stream of THIS call (a side call: its own)
        win = None  # the window of a routed pass that keeps its buffers
        side_bufs = self._side_buffers(rows, w13_shape, w2_shape) if side else None
        if side_bufs is None:
            side = False  # no side call (or its buffers did not fit: the old path, counted)
        use_ring = self.prefetch and stream_all and not side
        if side:
            bufs = side_bufs
            nbuf = len(bufs)
            W = int(bufs[0][0].shape[0])
            consumed = [None] * nbuf
            self.stats["side_calls"] += 1
            if self.cuda:
                ccs = self._side_copy_stream()
        elif use_ring:
            W = self.wave
            if self._ring is not None and self._main_layer is not None and int(layer) < self._main_layer:
                # formb222: a new round began without end_round (a round's last window not streamed): the old ring, its prefetches
                # and their events never serve the new round -- dropped, allocated afresh in this round's pass
                self.stats["round_resets"] = self.stats.get("round_resets", 0) + 1
                self.end_round()
            bufs = self._ring_for(W, w13_shape, w2_shape, self.ring_groups(T))
            W = int(bufs[0][0].shape[0])   # formhp-vramnext-1111: the width the ring really has after a sizing step (the side branch reads it the same way)
            consumed = self._ring_consumed
            nbuf = len(bufs)
            self._main_layer = int(layer)
        else:
            self.drop_wide_ring()
            win = self.routed.take(int(layer), rows, int(T))
            _routed_note(int(T), len(rows) if win is None else win.loads)  # formhp-smallbook-1108: what a routed call really stages (CHUNK-FIT books it per width)
            if win is not None:              # ds41-1228 (FORMHP-ROUTED-RING): the pass's own buffers, the window's first waves on their way already
                rows, bufs, W, consumed = win.rows, self.routed.bufs, self.routed.size, self.routed.consumed
                nbuf = len(bufs)
            else:
                W = min(_pfl.wave_slots(self.wave), len(rows))   # nemochonk-422b-1225 (FORMHP-PFLEVEL): the first of them are computed while the next are on the link
                W = self.routed.call_wave(W, (w13_shape, w2_shape))      # (FORMHP-SHORT-STAGE: no more than a short pass may take beside its price)
                bufs, W, nbuf = self._routed_bufs(len(rows), int(T), W, w13_shape, w2_shape)
                note_routed_buffers(bufs)
                consumed = [None] * nbuf
        k = int(slots.shape[1])
        _pc = time.perf_counter
        _t = _pc()
        pos_lut, sg_all, sd_all = self._take_plan(layer, experts, rows, use_ring) if win is None or not win.lone else self._plan(layer, experts, rows, lone=win.lone)
        self._iss_add("plan", _t)
        # position of every lookup's expert in ``rows`` (-1 = not a cold lookup / not streamed): one gather per call
        pos = pos_lut.index_select(0, (slots.to(torch.int64) + 1).reshape(-1)).view(T, k)
        _pfline.step("plan")
        cur = torch.cuda.current_stream(self.device) if self.cuda else None
        if ccs is not None and win is None:
            ccs.wait_stream(cur)  # the ring (or side) buffers were allocated on the compute stream
        sp = self.spans
        ahead = self._ahead.pop(layer, []) if use_ring else []
        #: formhp-copyahead2-1104: this layer's estimated pool (filled at the end of the window before), taken once; None = inline
        picked = win.picked if win is not None else self._ca_picked(int(layer)) if not side else None
        if picked is not None:  # P-f2 F4' (re-review 05.11.): USED = the rows of the entry THIS call streams. ca_pool_hits counts
            # every taken row (a fresh entry is consumed whole), _picked_srcs reads only the rows inside the wave -- the rest of
            # the entry crossed the link for nothing. The honest pool rate is ca_pool_used / rows pooled (formhp_copy_ahead).
            _need = {int(r) for r in rows}
            self.stats["ca_pool_used"] = self.stats.get("ca_pool_used", 0) + len(set(int(r) for r in picked[0]) & _need)
        _t = _pc()
        fz = self._fused_begin(layer, h, experts, rows, sg_all, sd_all)
        self._iss_add("fused_begin", _t)
        if use_ring and not ahead:
            self._land_ahead(experts, rows)      # (the pass's first layer: nothing of it was brought ahead)
        try:
            one_block = use_ring and self.grouped and fz is None
            if as_block and one_block:
                got = self._grouped_layer(layer, experts, rows, W, bufs, consumed, ahead, pos, h, weights, None, cur, ccs, sg_all, sd_all, picked, as_block=True)
                if isinstance(got, ColdBlock):
                    self.stats["beside"] = self.stats.get("beside", 0) + 1
                    given = got._then

                    def then() -> None:
                        given()
                        self._pump_layer = layer
                        t = _pc()
                        self._prefetch_ahead(layer, W, bufs, consumed, capped=self.inflight_cap_experts > 0)
                        self._iss_add("prefetch", t)

                    got._then = then
                    return got
                one_block = got is None        # None: nothing was tried (its records come from the form ring); False: it does not fit the ring, its waves one by one
            if out is None:
                out = torch.zeros((T, H), dtype=torch.float32, device=h.device)
            done = (one_block
                    and self._grouped_layer(layer, experts, rows, W, bufs, consumed, ahead, pos, h, weights, out, cur, ccs,
                                            sg_all, sd_all, picked))
            if isinstance(done, tuple):
                # formhp-coldsplit-1128 (306): the ring-held experts of the layer are computed (into ``out``); the wave path below runs the REST only
                _tag, rows, pos, sg_all, sd_all = done
                if _tag == "rest":      # (cut anew: no wave brought ahead is one of these; "kept" = the layer's own waves, without those experts' lookups)
                    ahead = []
                done = False
            for w_idx, (wi, n) in enumerate(() if done else win.cuts if win is not None else [(i, min(W, len(rows) - i)) for i in range(0, len(rows), W)]):
                wave = rows[wi : wi + n]
                hit = w_idx < len(ahead) and ahead[w_idx][0] == tuple(wave)
                if hit:
                    b, copied = ahead[w_idx][1], ahead[w_idx][2]
                    self.stats["prefetch_hits"] += 1
                elif win is not None:
                    sent = w_idx in win.sent
                    b, copied = self.routed.wave(win, w_idx)
                    self.stats["prefetch_hits"] += int(sent)
                    self._iss_n["miss_waves"] += int(not sent)
                else:
                    if use_ring:
                        # an on-demand copy takes the least recently used group: a group a LATER layer's prefetch still
                        # holds must not be overwritten -- drop those prefetches (copied again in order), named in stats
                        self._drop_ahead_after(layer)
                        b = self._next_half
                        self._next_half = (self._next_half + 1) % nbuf
                    else:
                        b = w_idx % nbuf
                    _t = _pc()
                    copied = self._copy_wave(experts, wave, bufs[b], consumed[b], stream=ccs, picked=picked)
                    self._iss_add("side" if side else "copy", _t)
                    if side:
                        self.stats["side_waves"] += 1
                    else:
                        self._iss_n["miss_waves"] += 1
                _tw = _pc()
                w13b, w2b = bufs[b]
                if ccs is not None:
                    # formhp-pfbw-1026: the compute stream's stall on this wave's copy (events with only the wait between)
                    tw = sp.mark()
                    cur.wait_event(copied)
                    sp.add("cold_wait", tw, sp.mark())
                _tq = _pc()
                self._iss_put("wave.wait", (_tq - _tw) * 1e3)  # §49b: the per-wave path's split (230dy: grouped_calls=0, wave_split was "-")
                # ---- convert ggml -> Marlin on the card -------------------------------------------------------------
                t2 = sp.mark()
                if fz is not None and self._fused_wave(fz, out, h, pos, weights, w13b, w2b, wi, n, sg_all, sd_all):
                    # formhp-pffp4-1026: computed straight from the ring half on the FP4 tensor cores, no convert; the half is
                    # free once THIS ran (it read the half), so the consumed event follows the compute
                    t4 = sp.mark()
                    sp.add("cold_compute", t2, t4)
                    if self.cuda:
                        ev = torch.cuda.Event()
                        ev.record(cur)
                        consumed[b] = ev
                    _tb = _pc()
                    self._iss_put("wave.fused", (_tb - _tq) * 1e3)
                else:
                    inplace = self._in_place()
                    mb = (inplace(w13b[:n], w2b[:n], layer=layer) if inplace is not None else
                          self._convert_cached(layer, experts, wave, w13b[:n], w2b[:n], sg_all[wi : wi + n], sd_all[wi : wi + n],
                                               token=id(w13b)))
                    t3 = sp.mark()
                    sp.add("cold_convert", t2, t3)
                    if self.cuda and inplace is None:
                        ev = torch.cuda.Event()
                        ev.record(cur)
                        consumed[b] = ev
                    _tc = _pc()
                    self._iss_put("wave.convert", (_tc - _tq) * 1e3)
                    # ---- the wave's lookups -> wave-local slots, the Marlin call per sub-chunk --------------------
                    inw = (pos >= wi) & (pos < wi + n)
                    local = torch.where(inw, pos - wi, torch.full_like(pos, -1)).to(torch.int32)
                    _ts = _pc()
                    self._iss_put("wave.slot", (_ts - _tc) * 1e3)
                    self._tier_calls(mb, h, local, weights, out)
                    t4 = sp.mark()
                    sp.add("cold_compute", t3, t4)
                    del mb
                    if self.cuda and inplace is not None:    # the group was read by the calls themselves: the next copy into it waits for them
                        ev = torch.cuda.Event()
                        ev.record(cur)
                        consumed[b] = ev
                    _tb = _pc()
                    self._iss_put("wave.tier", (_tb - _ts) * 1e3)
                self.stats["waves"] += 1
                self.stats["experts"] += n
                self.stats["bytes"] += n * (w13b[0].numel() + w2b[0].numel())
                self._iss_put("wave.book", (_pc() - _tb) * 1e3)
                self._iss_add("wave", _tw)
            if use_ring:
                self._pump_layer = layer
                _t = _pc()
                self._prefetch_ahead(layer, W, bufs, consumed, capped=_inflight_cap(self) > 0)
                self._iss_add("prefetch", _t)
                _pfline.step("ahead")
        finally:
            if fz is not None:
                fz.end_call()
            if ccs is not None and not use_ring and win is None:
                cur.wait_stream(ccs)  # no per-call (or side) buffer is freed while its copy may still run
        return out

    def no_share(self, layer: int, T: int) -> None:
        """The window of ``layer`` with all ``T`` rows of the pass, in which this card streams nothing: its main call does not come. What still comes for the layer has the rows of a part of the window (experts fetched after
        all for one range of it, a failed partner's share) and is a side call like any other. Taken for the main call it moved ``_last_T``, and the split of the next layers was made for the part's rows: an expert the
        pass had left to the processor there was computed by nobody (a prompt of 4 882 rows, two rows wrong in two layers)."""
        if not self.side_call or not self.prefetch or int(T) < self.stream_all_min:
            return
        if self._ring is not None and self._main_layer is not None and int(layer) < self._main_layer:
            self.stats["round_resets"] = self.stats.get("round_resets", 0) + 1      # (a new round began without end_round, as in a main call)
            self.end_round()
        self._main_layer, self._last_T = int(layer), int(T)
        if self._ring is not None:
            self._pump_layer = int(layer)

    # -- formhp-pffp4-1026: the host card's fused FP4 waves --------------------------------------------------------
    def _fused_begin(self, layer: int, h: torch.Tensor, experts: Sequence[Any], rows: Sequence[int], sg_all: torch.Tensor,
                     sd_all: torch.Tensor) -> Any:
        """The fused path of this call (``self.fused``, attached on the host card after its self-test): the window's token
        planes and the streamed experts' tails, once per call. None = convert + Marlin. A refusal here is the fused path's
        named fall-back (``FORMHP-PFFP4 FALLBACK``), never this call's failure."""
        fz = self.fused
        if fz is not None and not _fp4_codes():
            fz = None  # formhp-expfmt-1030: the FP4 tensor-core wave reads E2M1 codes -- another expert format converts + Marlin
        if fz is None or not getattr(fz, "ready", False):
            return None
        try:
            fz.begin_call(layer, h, experts, rows, sg_all, sd_all)
        except Exception as exc:  # noqa: BLE001 -- named fall-back to convert + Marlin
            fz.fallback(f"begin_call at layer {layer}: {type(exc).__name__}: {str(exc)[:200]}")
            return None
        return fz

    def _fused_wave(self, fz: Any, out: torch.Tensor, h: torch.Tensor, pos: torch.Tensor, weights: torch.Tensor,
                    w13b: torch.Tensor, w2b: torch.Tensor, wi: int, n: int, sg_all: torch.Tensor, sd_all: torch.Tensor) -> bool:
        """One wave (ring-half positions ``wi .. wi + n``) through the fused path; False = refused, the caller converts."""
        inw = (pos >= wi) & (pos < wi + n)
        local = torch.where(inw, pos - wi, torch.full_like(pos, -1)).to(torch.int32)
        return bool(fz.wave_from_ring(out, h, local, weights, w13b, w2b, wi, n, convert=self.convert, tier_fn=self.tier_fn,
                                      sg=sg_all[wi : wi + n], sd=sd_all[wi : wi + n], sub_chunk_rows=self.sub_chunk_rows))

    @staticmethod
    def _picked_srcs(picked: Optional[Tuple[List[int], torch.Tensor, torch.Tensor]], experts: Sequence[Any],
                     wave: Sequence[int]) -> Tuple[List[Any], List[Any]]:
        """Sources of one wave (formhp-copyahead2-1104): pool rows where the estimate already brought the expert to the card,
        arena rows otherwise -- the same bytes either way, only the moment on the link differs."""
        if picked is None:
            return ([experts[r].gu for r in wave], [experts[r].down for r in wave])
        pl, pgu, pdn = picked
        slot = {int(r): j for j, r in enumerate(pl)}
        return ([pgu[slot[r]] if r in slot else experts[r].gu for r in wave],
                [pdn[slot[r]] if r in slot else experts[r].down for r in wave])

    def _copy_wave(self, experts: Sequence[Any], wave: Sequence[int], buf: Tuple[torch.Tensor, torch.Tensor],
                   consumed: Any, stream: Any = None, picked: Optional[Tuple[List[int], torch.Tensor, torch.Tensor]] = None) -> Any:
        """Queue the H2D copies of one wave into a ring half (copy stream, behind the convert that last read the half);
        returns the ordering event (None off a card). ``stream`` (formhp-coldh2d-1031): a side call's own copy stream; None = the
        ring's copy stream. ``picked`` (formhp-copyahead2-1104): this layer's estimate pool -- a wave row the pool already holds
        crosses host -> card a second time NEVER, it moves device -> device inside the wave copy."""
        sp = self.spans
        cs = self._copy_stream if stream is None else stream
        w13b, w2b = buf
        copied, places = None, []
        self._mcp_note_copy(id(w13b), experts, wave, unknown=picked is not None)  # formhp-rmcp3-1104: row generations BEFORE the H2D is queued
        with (torch.cuda.stream(cs) if cs is not None else contextlib.nullcontext()):
            if cs is not None and consumed is not None:
                cs.wait_event(consumed)
            _fresh.slot(w13b, w2b)                   # FORMHP-FRESH-FILL: nothing unless the switch is on
            t0 = sp.mark(cs)
            _pfline.side(-1, f"load:{len(wave)}")    # ds41-1228: when this card's experts are on the link (a pass that is written down; the partners' file has theirs, "load")
            try:
                gu_src, dn_src = self._picked_srcs(picked, experts, wave)
                if self.landed is None and self.cuda and _landed.on():
                    self.landed = _landed.mine()
                if self.landed is not None:
                    places = self.landed.sources(gu_src, dn_src, lambda j: self._whose(experts[wave[j]]))
                if any(buf is g for g in self.__dict__.get("_ring") or ()) and self.gate.wave(w13b, w2b, gu_src, dn_src, cs):
                    pass  # FORMHP-COPY-GATE: a wave into the ring went out in pieces (a side call's experts are awaited themselves: in one go)
                elif _foreach_on():
                    # formhp-pfcold-1028: the wave's 2n row copies as ONE _foreach_copy_ (host card: on the prefill's critical path)
                    n = len(wave)
                    torch._foreach_copy_(list(w13b[:n].unbind(0)) + list(w2b[:n].unbind(0)), gu_src + dn_src, non_blocking=True)
                else:
                    for j in range(len(wave)):
                        w13b[j].copy_(gu_src[j], non_blocking=True)
                        w2b[j].copy_(dn_src[j], non_blocking=True)
            except Exception as exc:  # noqa: BLE001 -- formb222: named, the CUDA error slot cleared, never inherited by torch
                if places:
                    self.landed.gone(places, self._behind(cs))   # what the call did queue may still read them
                raise ColdCopyError(copy_diagnosis(experts, wave, buf, exc, cuda=self.cuda)) from exc
            t1 = sp.mark(cs)
            _pfline.side(-1, f"loaded:{len(wave)}")
            if cs is not None:  # the ordering event, independent of the (optional) timing events
                copied = torch.cuda.Event()
                copied.record(cs)
        if places:
            self.landed.gone(places, copied)
        sp.add("cold_h2d", t0, t1)
        return copied

    @staticmethod
    def _behind(stream: Any) -> Any:
        """An event behind all that is queued on ``stream``; None = there is no stream, or the card takes nothing any more."""
        if stream is None:
            return None
        try:
            ev = torch.cuda.Event()
            ev.record(stream)
            return ev
        except Exception:  # noqa: BLE001
            return None

    def _whose(self, e: Any) -> Any:
        """Whose bytes a row of host RAM holds, so that the same answer later means the same bytes: its generation, which this process's writers move (``formhp_row_gen``), and the version of the tier map, without which no
        other expert is ever read from it, whoever wrote it. None = it is being written, or nobody can tell."""
        g, v = _rowgen.gen(e), self.table_version()
        return None if g < 0 or v is None else (g, v)

    def _land_ahead(self, experts: Sequence[Any], rows: Sequence[int]) -> None:
        """ds41-1228 (FORMHP-LANDED): of a layer whose first wave goes out now, the rows no process registered set out for the landing place; their wave is its last."""
        if not _landed.early_on() or (self.landed is None and not self.cuda):
            return
        if self.landed is None:
            self.landed = _landed.mine()
        try:
            self.landed.prepare([experts[r].gu for r in rows], [experts[r].down for r in rows], lambda j: self._whose(experts[rows[j]]))
        except Exception:  # noqa: BLE001 -- they set out with their wave
            logger.debug("FORMHP-LANDED: nothing set out ahead", exc_info=True)

    def ring_groups(self, T: int) -> int:
        """Ring groups (of ``wave`` slots) for a stream-all window of ``T`` rows (:func:`ring_groups_for`)."""
        slots, deep = ring_slots_now(self.wave) if self.ring_live else (self.ring_slots, self.ring_slots_deep)
        return ring_groups_for(T, self.wave, slots, deep, self.deep_ring_tokens, self.ring_rows_per_group)

    def _routed_bufs(self, n_rows: int, T: int, W: int, w13_shape: Tuple[int, ...], w2_shape: Tuple[int, ...]):
        """A routed call's slot buffers -> ``(bufs, W, nbuf)``: ``nbuf`` (1, or 2 when the rows need more than one wave) buffers of ``W`` slots.
        formhp-smallbook-1108: CHUNK-FIT books them at the MEASURED cold rows of this width (ROUTED_MEASURED), not the 2 x wave geometry -- a
        call above every measured one takes a narrower wave instead of dying (the ring's ring_short pattern; VRAM rule 24.10.: soft line, a
        real OOM is the only hard one). Named and counted."""
        while True:
            nbuf = 2 if n_rows > W else 1
            try:
                bufs = [(torch.empty((W, *w13_shape), dtype=torch.uint8, device=self.device),
                         _slot_buf("w2", W, w2_shape, self.device)) for _ in range(nbuf)]
                return bufs, W, nbuf
            except torch.OutOfMemoryError:
                if W <= 1:
                    raise
                W = max(1, W // 4)
                self.stats["routed_oom"] = self.stats.get("routed_oom", 0) + 1
                try:
                    from flliper.srt import formhp_vram_ledger as _fvl

                    _fvl.oom_caught("FORMHP-COLDSTREAM routed short", None)
                except Exception:  # noqa: BLE001 -- an instrument
                    pass
                if self.stats["routed_oom"] == 1 or self.stats["routed_oom"] % 256 == 0:
                    logger.warning("FORMHP-COLDSTREAM ROUTED SHORT: %d cold rows at T=%d did not fit the routed buffers; this call runs "
                                   "waves of %d (count=%d; CHUNK-FIT books the measured rows per width, formhp-smallbook-1108)",
                                   n_rows, int(T), W, self.stats["routed_oom"])

    def _ring_for(self, W: int, w13_shape: Tuple[int, ...], w2_shape: Tuple[int, ...], groups: int = 2):
        key = (W, w13_shape, w2_shape, int(groups))
        if self._ring is None or self._ring_key[:3] != key[:3] or (self._ring_key[3] != key[3] and not self._ring_short):
            self.end_round()
            # formhp-vramnext-1111 (image 7 died on the 5090: FALLBACK cpu rows=15794, then torch "Tried to allocate
            # 226.00 MiB ... 73.06 MiB is free"): EVERY ring allocation -- the full ring AND the short one -- first checks the room
            # (driver-free + this stream's allocator cache less the hard line: near-OOM + user reserve + OOM step) and shrinks to it:
            # groups down to 2 first, then the wave width halved to 1. Every allocation itself is caught (formhp-pfbw-1026: the card
            # lacks the deep ring now: the two-wave ring, named and counted -- never a dead window; VRAM rule 24.10.: soft line, only
            # a real OOM is hard); no uncaught OutOfMemoryError leaves this method -- when even the minimum does not fit, the named
            # fall-back of ``formhp_worker_forward._stream_cold`` (CPU cold wave) takes the window.
            g, w = max(2, int(groups)), max(1, int(W))
            sized = 0
            room = _ring_room_bytes(self.device, self.cuda)   # None = NOT readable: keep the requested size, ride the caught-OOM retry alone (named once)
            if room is None:
                if not self.stats.get("ring_room_unreadable"):
                    self.stats["ring_room_unreadable"] = 1
                    logger.info("FORMHP-COLDSTREAM ring room unreadable: sizing on the caught OOM alone")
            else:
                while True:
                    need_b = _ring_size_bytes(g, w, w13_shape, w2_shape)
                    if need_b <= room:
                        break
                    if g > 2:
                        g = max(2, g // 2)
                    elif w > 1:
                        w = max(1, w // 2)
                    else:
                        break
                    sized += 1
                if _ring_size_bytes(g, w, w13_shape, w2_shape) > room:   # room 0 / even the minimum misses: NO ring, straight to the named fall-back
                    raise RuntimeError(f"cold ring does not fit the room ({room // _MIB} MiB): this window runs the CPU cold wave")
            try:
                self._ring = self._alloc_ring(g, w, w13_shape, w2_shape)
                self._ring_short = sized > 0
            except torch.OutOfMemoryError as _oom:
                self.stats["ring_short"] = self.stats.get("ring_short", 0) + 1
                try:  # review Q1 MUSS 3: a caught OOM is no OOM step (formhp_vram_ledger.oom_caught)
                    from flliper.srt import formhp_vram_ledger as _fvl

                    _fvl.oom_caught("FORMHP-COLDSTREAM ring short", _oom)
                except Exception:  # noqa: BLE001 -- an instrument
                    pass
                if self.stats["ring_short"] == 1 or self.stats["ring_short"] % 256 == 0:
                    logger.warning("FORMHP-COLDSTREAM RING SHORT: %d groups of %d slots did not fit; this round runs the "
                                   "two-wave ring (count=%d)", g, w, self.stats["ring_short"])
                while self._ring is None:
                    if g > 2:
                        g = max(2, g // 2)
                    elif w > 1:
                        w = max(1, w // 2)
                    else:
                        break
                    sized += 1
                    try:
                        self._ring = self._alloc_ring(g, w, w13_shape, w2_shape)
                    except torch.OutOfMemoryError as _oom2:
                        try:
                            from flliper.srt import formhp_vram_ledger as _fvl2

                            _fvl2.oom_caught("FORMHP-COLDSTREAM ring short", _oom2)
                        except Exception:  # noqa: BLE001 -- an instrument
                            pass
                        continue
                    self._ring_short = True
            if sized:
                self.stats["ring_sized"] = self.stats.get("ring_sized", 0) + sized
                _rm = _ring_room_bytes(self.device, self.cuda)
                if self.stats["ring_sized"] == sized or self.stats["ring_sized"] % 256 == 0:
                    logger.info("FORMHP-COLDSTREAM RING SIZED to the room: g=%d W=%d bytes=%d MiB free=%s MiB (count=%d)",
                                g, w, _ring_size_bytes(g, w, w13_shape, w2_shape) // _MIB,
                                "-" if _rm is None else _rm // _MIB, self.stats["ring_sized"])
            if self._ring is None:
                _rr = _ring_room_bytes(self.device, self.cuda)   # None-safe in the message too ("-" instead of a TypeError inside the except path)
                raise RuntimeError(f"cold ring (g={g} W={w} {_ring_size_bytes(g, w, w13_shape, w2_shape) // _MIB} MiB) does not fit "
                                   f"the room ({'-' if _rr is None else _rr // _MIB} MiB): this window runs the CPU cold wave")
            self._ring_key = (W, w13_shape, w2_shape, g)
            self._ring_consumed = [None] * g
            self._next_half = 0
            if self._copy_stream is not None:
                self._copy_stream.wait_stream(torch.cuda.current_stream(self.device))
        return self._ring

    def _alloc_ring(self, g: int, W: int, w13_shape: Tuple[int, ...], w2_shape: Tuple[int, ...]):
        """The ring's ``g`` groups of ``W`` slots. A grouped format (formhp-coldh2d-1031): ONE tensor per field, the groups are
        views of it (``_ring_big``: the grouped layer call reads every slot through global ids); else one tensor per group, as
        before (Marlin formats: unchanged allocations)."""
        if self.grouped:
            big13 = torch.empty((g * W, *w13_shape), dtype=torch.uint8, device=self.device)
            big2 = _slot_buf("w2", g * W, w2_shape, self.device)
            self._ring_big = (big13, big2)
            return [(big13[i * W:(i + 1) * W], big2[i * W:(i + 1) * W]) for i in range(g)]
        self._ring_big = None
        return [(torch.empty((W, *w13_shape), dtype=torch.uint8, device=self.device),
                 _slot_buf("w2", W, w2_shape, self.device)) for _ in range(g)]

    def _form_grouped(self, layer: int, waves: Sequence[Tuple[int, ...]], W: int, cur: Any) -> Any:
        """formhp-buffer-swap-1119 S6a: the packed Marlin block of the layer's cold experts from their form records, or None (no record for one of them / a
        layout mismatch: the ggml path below). ``row_expert_fn(layer)`` maps a CPU row to its expert id (the cascade's live tables)."""
        from flliper.srt.layers.moe import formhp_swap_cascade as SC
        from flliper.srt.layers.quantization.nvfp4_expert_layouts import MarlinExpertBlock

        store = getattr(self, "form_store", None) or FORM_SOURCE.get("store")
        codec_fn = getattr(self, "form_codec_fn", None) or FORM_SOURCE.get("codec_fn")
        rex = getattr(self, "row_expert_fn", None) or FORM_SOURCE.get("row_expert_fn")
        if store is None:
            return None
        if codec_fn is None or rex is None:
            return None
        ids = rex(int(layer))
        keys: List[Tuple[int, int]] = []
        addrs: List[int] = []
        for j, wv in enumerate(waves):
            for i, r in enumerate(wv):
                e = int(ids[int(r)]) if 0 <= int(r) < len(ids) else -1
                if e < 0:
                    self.stats["form_norow"] = self.stats.get("form_norow", 0) + 1
                    return None
                keys.append((int(layer), e))
                addrs.append(j * W + i)
        codec = codec_fn(int(layer))
        n = len(waves) * W
        try:
            # the exact fp32 global scales as the sidecar, like the converter's block (ggml_gate_up_to_marlin_gpu: gs13_f32 / gs2_f32) -- filled from each
            # record's exact pair by land_records; a record without a finite pair sends the layer down the ggml path (no precision change, rule 04.11)
            side = {} if "gs13" not in codec.fields else {"gs13_f32": torch.zeros(n, dtype=torch.float32, device=self.device),
                                                         "gs2_f32": torch.zeros(n, dtype=torch.float32, device=self.device)}
            from flliper.srt import formhp_expert_format as _ef

            # nemochonk-1220 (v15, device 20.12.2026 TP1: "ExpertFormatError: Marlin block with scales float8_e8m0fnu and global scale absent: no expert format ... has this arena"): a block filled from the boot's form records carries the boot's format by name, as every other builder -- the Marlin call asks format_of_arena first, and a non-built-in format (grouped MXFP4: e8m0, no global scale) is never guessed from its fields
            st = {f: torch.empty((n,) + tuple(codec.shapes[f][0]), dtype=codec.shapes[f][1], device=self.device) for f in codec.fields}
            # formhp-exl3-1121: a format whose arena is not the Marlin block names its own block over the stacked payload fields (EXL3: the six row
            # fields) -- the records land in it byte for byte, the tier call reads it as it reads a card's arena
            blk = _format_form_block(st, layer) if "w13" in st and "s13" not in st else None
            if blk is None:
                blk = MarlinExpertBlock(**st, **side, fmt=_ef.current().name)
        except Exception:  # noqa: BLE001 -- a codec this block family does not take: the ggml path
            self.stats["form_layout"] = self.stats.get("form_layout", 0) + 1
            return None
        pd = SC.record_land_plan(blk, codec)
        if pd is None:
            self.stats["form_layout"] = self.stats.get("form_layout", 0) + 1
            return None
        if form_ring_only_on() and callable(getattr(store, "in_ring", None)) and not store.in_ring(keys):
            # formhp-coldring-1121 (night order, step 3 "Leihband-Doppelkopie"): a record that is not in the ring is NOT read here. Measured P2B100
            # (10 GiB ring = 3877 records, a lend of 4032 experts): cold_total=3893 against 3877 slots -- a cyclic access just above the capacity missed
            # the ring at every record, ``get_many`` read each one from NVMe on this thread: issue_ms 6.0 s of 8.2 s per 16k chunk, 1.9k instead of 4k tok/s.
            # The same experts sit in the lend band's CPU rows (FORMHP-ROOM-RAM-COPY, pinned), which the routed short chunks stream and convert on the card
            # already (0.025 ms per expert) -- the layer takes that path; the ring fills by its own users (the lend's prefetch, the hand-back, the exchange).
            self.stats["form_notinring"] = self.stats.get("form_notinring", 0) + 1
            return None
        recs = store.get_many(keys)
        exact_ok = True
        if "gs13" in codec.fields and all(r is not None for r in recs):
            eo = int(codec.exact_off)
            exact_ok = all(bool(torch.isfinite(r[eo:eo + 8].view(torch.float32)).all()) for r in recs)
        if any(r is None for r in recs) or not exact_ok:
            for k, r in zip(keys, recs):
                if r is not None:
                    store.release_now(*k)
            self.stats["form_miss" if exact_ok else "form_noexact"] = self.stats.get("form_miss" if exact_ok else "form_noexact", 0) + 1
            return None
        ev = None
        try:
            nbytes = SC.land_records(blk, pd[0], recs, addrs, codec)
        finally:
            if self.cuda:
                ev = torch.cuda.Event()
                ev.record(torch.cuda.current_stream(self.device))
            for k in keys:
                if ev is not None:
                    store.release_after(k[0], k[1], ev)
                else:
                    store.release_now(*k)
        self.stats["form_layers"] = self.stats.get("form_layers", 0) + 1
        self.stats["form_experts"] = self.stats.get("form_experts", 0) + len(keys)
        self.stats["form_bytes"] = self.stats.get("form_bytes", 0) + int(nbytes)
        return blk

    def _form_piece_waves(self, layer: int, W: int) -> int:
        """nemochonk-422b-1222: waves of ONE form block: at most ``FORM_PIECE_MIB`` on the card (never below one wave). The layer's cold experts as one
        block were 1 008-1 260 MiB at 8.3 MB an expert, sized by the CONTENT of the prompt (nacht7: OOM on random warm-up tokens)."""
        codec_fn = getattr(self, "form_codec_fn", None) or FORM_SOURCE.get("codec_fn")
        try:
            codec = codec_fn(int(layer))
            if "s13" in codec.fields:
                return 1 << 30                         # a Marlin block (2.8 / 3.2 MB an expert: the Qwen, the 95B): the layer at once, as it always ran
            b = 0
            for f in codec.fields:
                k = 1
                for d in tuple(codec.shapes[f][0]):
                    k *= int(d)
                b += k * torch.empty((), dtype=codec.shapes[f][1]).element_size()
            return max(1, int(FORM_PIECE_MIB * 2 ** 20) // max(1, b * int(W)))
        except Exception:  # noqa: BLE001 -- no codec to size by: the layer as one block, as before
            return 1 << 30

    def _form_pieces(self, layer: int, rows: Sequence[int], W: int, pos: torch.Tensor, h: torch.Tensor, weights: torch.Tensor, out: torch.Tensor,
                     cur: Any) -> int:
        """The rows from their form records, piece after piece (each block is freed before the next is taken: same stream, the same bytes again), added
        into ``out``. -> how many of ``rows`` (from the front) are computed; fewer than all = a record was refused, nothing of the later ones is in ``out``."""
        step = min(len(rows), self._form_piece_waves(layer, W) * int(W))
        done = 0
        while done < len(rows):
            part = rows[done:done + step]
            pos_p = pos if len(part) == len(rows) else torch.where((pos >= done) & (pos < done + len(part)), pos - done, torch.full_like(pos, -1))
            if not self._form_run(layer, [tuple(part[wi:wi + W]) for wi in range(0, len(part), W)], W, pos_p, h, weights, out, cur):
                break
            done += len(part)
            self.stats["form_pieces"] = self.stats.get("form_pieces", 0) + 1
        return done

    def _form_ring_part(self, layer: int, rows: Sequence[int], W: int, pos: torch.Tensor, h: torch.Tensor, weights: torch.Tensor, out: torch.Tensor,
                        cur: Any, sg_all: Optional[torch.Tensor], sd_all: Optional[torch.Tensor]) -> Optional[Tuple[List[int], torch.Tensor, Any, Any]]:
        """formhp-coldsplit-1128 (306). Step 1 of the ONE store:
        the cold stream decides PER EXPERT, not per layer. Until now ONE record outside the ring sent the whole layer down the ggml path
        (formhp-coldring-1121) -- so every expert the room displaces needed its ggml CPU row although its Marlin record lay in the ring too: counted on
        ``pf2b-snap-977-ep12.npz``, 2586 experts of the 5090's 26 layers on the CPU tier, ALL of them stream candidates in the ring = 6.7 GiB twice in
        host RAM. Here the rows whose record is in the ring NOW are computed from their records (``_form_grouped`` + ``_form_compute``, added into
        ``out``); the others come back as (rows, pos, sg, sd) of the REST for the ggml path -- positions renumbered to the rest's own order, scales
        gathered. None = nothing was computed (switch off, no store, all or none in the ring, a record refused): the layer goes on exactly as before."""
        if not form_split_on() or len(rows) < 2:
            return None
        store = getattr(self, "form_store", None) or FORM_SOURCE.get("store")
        rex = getattr(self, "row_expert_fn", None) or FORM_SOURCE.get("row_expert_fn")
        look = getattr(store, "in_ring", None) if store is not None else None
        if rex is None or not callable(look):
            return None
        try:
            ids = rex(int(layer))
            ia: List[int] = []
            ib: List[int] = []
            for i, r in enumerate(rows):
                e = int(ids[int(r)]) if 0 <= int(r) < len(ids) else -1
                (ia if e >= 0 and look([(int(layer), e)]) else ib).append(i)
        except Exception:  # noqa: BLE001 -- no look: the layer as before
            return None
        if not ia or not ib:
            return None
        return self._form_rest(layer, rows, ia, ib, W, pos, h, weights, out, cur, sg_all, sd_all)

    def _form_rest(self, layer: int, rows: Sequence[int], ia: List[int], ib: List[int], W: int, pos: torch.Tensor, h: torch.Tensor,
                   weights: torch.Tensor, out: torch.Tensor, cur: Any, sg_all: Optional[torch.Tensor], sd_all: Optional[torch.Tensor],
                   ran: bool = False) -> Optional[Tuple[List[int], torch.Tensor, Any, Any]]:
        """The rows ``ia`` from their records (``ran``: they are in ``out`` already), the rest ``ib`` renumbered for the ggml path."""
        n = len(rows)
        lut = torch.full((2 * (n + 1),), -1, dtype=torch.int64)
        lut[torch.tensor(ia, dtype=torch.int64) + 1] = torch.arange(len(ia), dtype=torch.int64)
        lut[torch.tensor(ib, dtype=torch.int64) + (n + 2)] = torch.arange(len(ib), dtype=torch.int64)
        lut_d = self._to_device(lut)
        flat = (pos.to(torch.int64) + 1).reshape(-1)
        pos_a = lut_d[: n + 1].index_select(0, flat).view_as(pos)
        pos_b = lut_d[n + 1:].index_select(0, flat).view_as(pos)
        if not ran:
            got = self._form_pieces(layer, [int(rows[i]) for i in ia], W, pos_a, h, weights, out, cur)
            if got == 0:
                return None  # a record left the ring / was refused meanwhile: nothing computed, the whole layer goes the ggml path
            if got < len(ia):
                return self._form_rest(layer, rows, ia[:got], sorted(ib + ia[got:]), W, pos, h, weights, out, cur, sg_all, sd_all, ran=True)
        sel = self._to_device(torch.tensor(ib, dtype=torch.int64)) if (sg_all is not None or sd_all is not None) else None
        sg_b = sg_all.index_select(0, sel) if sg_all is not None else None
        sd_b = sd_all.index_select(0, sel) if sd_all is not None else None
        st = self.stats
        st["form_split"] = st.get("form_split", 0) + 1
        st["form_split_ring"] = st.get("form_split_ring", 0) + len(ia)
        st["form_split_rest"] = st.get("form_split_rest", 0) + len(ib)
        if st["form_split"] == 1 or st["form_split"] % 4096 == 0:
            logger.info("FORMHP-COLDSTREAM FORM-SPLIT layer=%d: %d cold expert(s) from their Marlin records in the ring, %d from their ggml CPU rows "
                        "(totals: layers=%d ring=%d rest=%d; FLLIPER_FORMHP_COLD_FORM_SPLIT=0 = the layer whole on the ggml path; "
                        "formhp-coldsplit-1128)", int(layer), len(ia), len(ib), st["form_split"], st["form_split_ring"], st["form_split_rest"])
        return [int(rows[i]) for i in ib], pos_b, sg_b, sd_b

    def _form_run(self, layer: int, waves: Sequence[Tuple[int, ...]], W: int, pos: torch.Tensor, h: torch.Tensor, weights: torch.Tensor, out: torch.Tensor, cur: Any) -> bool:
        """A layer's cold experts from their form records: landed, computed into ``out``, counted. False = a record is not there (nothing was computed)."""
        t0 = self.spans.mark()
        mb = self._form_grouped(layer, waves, W, cur)
        if mb is None:
            return False
        t1 = self.spans.mark()
        self._form_compute(mb, waves, W, pos, h, weights, out)
        self._form_book(mb, sum(len(wv) for wv in waves), t0, t1)
        return True

    def _form_as_block(self, layer: int, waves: Sequence[Tuple[int, ...]], W: int, pos: torch.Tensor, cur: Any) -> Optional[ColdBlock]:
        """:meth:`_form_run` up to the slot ids (FORMHP-COLD-BESIDE). None = a record is not in the ring: nothing was done."""
        t0 = self.spans.mark()
        mb = self._form_grouped(layer, waves, W, cur)
        if mb is None:
            return None
        t1, n = self.spans.mark(), sum(len(wv) for wv in waves)
        slot = pos.to(torch.int32)
        self._form_book(mb, n, t0, t1)
        return ColdBlock(mb, slot, n, lambda: None)

    def _form_book(self, mb: Any, n: int, t0: Any, t1: Any) -> None:
        """qwen-uebertrag-1223: this way stood in no clock -- run 9 (f595a521af, 23.12.) said cold_experts=0 and cold_compute_ms=0.0 of passes in which the 5090 streamed and computed 1 605. The
        copies run on the COMPUTE stream (land_records: the current one), so their time is a copy's and the compute's wait for it alike."""
        sp, t2 = self.spans, self.spans.mark()
        sp.add("cold_h2d", t0, t1)
        sp.add("cold_wait", t0, t1)
        sp.add("cold_compute", t1, t2)
        self.stats["experts"] += int(n)
        self.stats["bytes"] += int(n) * sum(int(getattr(mb, f)[0].numel()) * int(getattr(mb, f).element_size()) for f in mb.fields())

    def _form_compute(self, mb: Any, waves: Sequence[Tuple[int, ...]], W: int, pos: torch.Tensor, h: torch.Tensor, weights: torch.Tensor,
                      out: torch.Tensor) -> None:
        """formhp-buffer-swap-1119 S6a: the tier call over the packed form block (PACKED slot ids: wave j = rows j*W .., as the grouped NVFP4 path)."""
        self._tier_calls(mb, h, pos.to(torch.int32), weights, out)          # wave j = rows j * W ..: a lookup's place in the packed block is its position

    def _tier_calls(self, mb: Any, h: torch.Tensor, slot: torch.Tensor, weights: torch.Tensor, out: torch.Tensor) -> None:
        """The window's lookups of the experts in ``mb``, added into ``out``: all rows in one call where the kernel takes them (ds41-1227, formhp_tier_calls), else a call a sub-chunk."""
        ours = _tally.plain(self.tier_fn) is _default_tier_fn               # (a counted pass has put a look around it: FORMHP-PASS-TALLY, in every prompt)
        if ours and _may_add(getattr(self, "adds_direct", None)) and _tc.straight(mb, h, slot, weights, out):
            _tally.past(self.tier_fn, h, slot, weights)
            self._iss_n["tier_calls"] = self._iss_n.get("tier_calls", 0) + 1
            return
        calls = _tc.pieces(int(h.shape[0]), self.sub_chunk_rows)
        for s0, c in calls:
            mine = (mb, h[s0:s0 + c], slot[s0:s0 + c], weights[s0:s0 + c])
            if _tc.adds_there(mb, out, c, self.sub_chunk_rows):
                with _tc.into(out[s0:s0 + c], add=True):
                    (_tier_sums if ours else self.tier_fn)(*mine)
                if ours:
                    _tally.past(self.tier_fn, *mine[1:])
            else:
                out[s0:s0 + c] += self.tier_fn(*mine)
        self._iss_n["tier_calls"] = self._iss_n.get("tier_calls", 0) + len(calls)

    def _grouped_layer(self, layer: int, experts: Sequence[Any], rows: Sequence[int], W: int, bufs, consumed, ahead,
                       pos: torch.Tensor, h: torch.Tensor, weights: torch.Tensor, out: torch.Tensor, cur: Any, ccs: Any,
                       sg_all: Optional[torch.Tensor] = None, sd_all: Optional[torch.Tensor] = None,
                       picked: Optional[Tuple] = None, _form: bool = True, as_block: bool = False) -> Any:
        """formhp-coldh2d-1031 GROUPED LAYER: every wave of this stream-all layer into its own ring group (prefetch hits keep
        theirs; a miss takes a group this layer does not hold -- later layers' prefetches are dropped first, as on the wave path),
        then ONE convert and ONE call of the format's arena kernel per sub-chunk. An identity format (GGUF: ring rows ARE arena
        rows) converts the whole ring (no bytes move) and calls with GLOBAL slot ids (group x W + position in the wave).
        A scale-consuming format (NVFP4, ``grouped_scales``, formhp-coldgroup-nvfp4-1104 P-g) gathers the USED ring slices and
        their row scales into one contiguous batch (a D2D cat in card HBM, not the uplink), converts THAT once and calls with
        PACKED slot ids (wave j = rows j*W .. of the batch): the wave path's per-wave convert + per-wave per-sub-chunk tier
        calls become one convert and per-sub-chunk ONE tier call over all the layer's cold experts. The experts compute with
        the same kernels, bytes and weights as on the wave path; only the launches are bundled (sum order per token follows
        the slot order of the one call -- rule 04.11: a computation order, not a precision change).
        ``picked`` (formhp-copyahead2-1104): the layer's copy-ahead pool, crossed instead of re-copied on the wave copies.
        False = the layer does not fit the ring (more waves than groups, or not enough free
        groups for its misses): the caller runs the per-wave path, nothing issued here.
        ``as_block`` (qwen-1223, FORMHP-COLD-BESIDE): the same up to the slot ids, then a :class:`ColdBlock` instead of the tier calls; None = not this way (a layer whose records lie in the form ring in part:
        the caller asks again without it)."""
        big = self._ring_big
        nb = len(bufs)
        n_w = -(-len(rows) // W)
        waves_f = [tuple(rows[wi:wi + W]) for wi in range(0, len(rows), W)]
        if _form and form_stream_on() and (getattr(self, "form_store", None) is not None or FORM_SOURCE.get("store") is not None):
            if as_block:
                return self._form_as_block(layer, waves_f, W, pos, cur)
            # formhp-buffer-swap-1119 S6a: the layer's cold experts as ONE Marlin
            # block straight from their FORM records (the shared Marlin ring: pinned host RAM -> the block, one H2D per field and expert) -- no ggml ring copy,
            # no ggml -> Marlin convert on the card. Packed like the grouped batch (wave j = rows j*W ..), so the slot ids and the tier call are the same.
            got = self._form_pieces(layer, rows, W, pos, h, weights, out, cur)
            if got >= len(rows):
                return True
            # formhp-coldsplit-1128 (306): not ALL of the layer's records are in the ring -- the ones that are go the form way, the rest the ggml way
            # (grouped here when it fits; else the caller's wave path gets ("rest", rows, pos, sg, sd) and runs it over the rest only)
            part = (self._form_ring_part(layer, rows, W, pos, h, weights, out, cur, sg_all, sd_all) if got == 0 else
                    self._form_rest(layer, rows, list(range(got)), list(range(got, len(rows))), W, pos, h, weights, out, cur, sg_all, sd_all, ran=True))
            if part is not None:
                rows_b, pos_b, sg_b, sd_b = part
                if any(j < len(ahead) and ahead[j][0] == wv for j, wv in enumerate(waves_f)):
                    # ds41-1227: the layer's waves are on the card or on their way, cut from ITS rows. The rest without the ring's experts, cut anew, matched none of them: one expert in the ring, and all
                    # the others came over the link a second time while the card stood (the 422B, 28.12.: 35 to 59 ms in 7 of 35 layers of a pass). The layer keeps its waves, and the lookups served
                    # from the records leave them.
                    pos_k = torch.where(pos_b >= 0, pos, torch.full_like(pos, -1))
                    if self._grouped_layer(layer, experts, rows, W, bufs, consumed, ahead, pos_k, h, weights, out, cur, ccs, sg_all, sd_all, picked, _form=False) is True:
                        return True
                    return ("kept", rows, pos_k, sg_all, sd_all)
                if self._grouped_layer(layer, experts, rows_b, W, bufs, consumed, [], pos_b, h, weights, out, cur, ccs, sg_b, sd_b, picked,
                                       _form=False) is True:
                    return True
                return ("rest", rows_b, pos_b, sg_b, sd_b)
        if big is None or n_w > nb:
            self.stats["grouped_fallback"] += 1
            return False
        waves = waves_f
        hit = [j < len(ahead) and ahead[j][0] == waves[j] for j in range(n_w)]
        held = {ahead[j][1] for j in range(n_w) if hit[j]}
        n_miss = n_w - sum(hit)
        if n_miss:
            self._drop_ahead_after(layer)  # their groups go back (copied again in order), counted, as on the wave path
            free = [(self._next_half + i) % nb for i in range(nb)]
            free = [g for g in free if g not in held]
            if len(free) < n_miss:
                self.stats["grouped_fallback"] += 1
                return False
        sp = self.spans
        _pc = time.perf_counter
        groups: List[int] = []
        evs: List[Any] = []
        fi = 0
        for j in range(n_w):
            if hit[j]:
                b, copied = ahead[j][1], ahead[j][2]
                self.stats["prefetch_hits"] += 1
            else:
                b = free[fi]
                fi += 1
                self._next_half = (b + 1) % nb
                _t = _pc()
                copied = self._copy_wave(experts, waves[j], bufs[b], consumed[b], stream=ccs, picked=picked)
                self._iss_add("copy", _t)
                self._iss_n["miss_waves"] += 1
            groups.append(b)
            evs.append(copied)
        if ccs is not None:
            tw = sp.mark()
            for ev in evs:
                cur.wait_event(ev)
            sp.add("cold_wait", tw, sp.mark())
        _pfline.step("wait")
        _tw = _pc()
        t2 = sp.mark()
        if self.grouped_scales:
            # P-g: gather the USED ring slices + their row scales into one batch (D2D in card HBM), convert THAT once.
            # Converting the whole ring would multiply the convert card time by (all groups / used groups); gathering keeps
            # exactly the bytes the wave path converts, in wave order.
            try:
                w13u = torch.cat([big[0][g * W: g * W + len(wv)] for g, wv in zip(groups, waves)])
                w2u = torch.cat([big[1][g * W: g * W + len(wv)] for g, wv in zip(groups, waves)])
                gs13 = torch.cat([sg_all[j * W: j * W + len(wv)] for j, wv in enumerate(waves)])
                gs2 = torch.cat([sd_all[j * W: j * W + len(wv)] for j, wv in enumerate(waves)])
                _tg = _pc()
                self._iss_put("wave.gather", (_tg - _tw) * 1e3)  # §49: the wave section's host time split (FORMHP-COLDISSUE wave_split)
                mb = self.convert(w13u, w2u, gs13, gs2)
                _tc = _pc()
                self._iss_put("wave.convert", (_tc - _tg) * 1e3)
                _group_batch_note(self, int(h.shape[0]), (w13u, w2u, gs13, gs2, mb))  # §40: the batch's bytes vs its price
                self._iss_put("wave.note", (_pc() - _tc) * 1e3)
            except torch.OutOfMemoryError as _oom:
                # the batch did not fit (the ring's copies are already queued: the wave path re-copies them, correct, named):
                # this layer runs the per-wave path -- a caught OOM is no OOM step (formhp_vram_ledger.oom_caught)
                try:  # review s40 H1: the comment promised it, the call was missing -- the raised RESERVE step never went back (card0 640->768->1024)
                    from flliper.srt import formhp_vram_ledger as _fvl

                    _fvl.oom_caught("FORMHP-COLDSTREAM grouped batch", _oom)
                except Exception:  # noqa: BLE001 -- an instrument
                    pass
                self.stats["grouped_oom"] = self.stats.get("grouped_oom", 0) + 1
                if self.stats["grouped_oom"] == 1 or self.stats["grouped_oom"] % 256 == 0:
                    logger.warning("FORMHP-COLDSTREAM GROUPED OOM: the layer batch (n_w %d x W %d) did not fit; this layer runs "
                                   "the wave path (count=%d)", n_w, W, self.stats["grouped_oom"])
                self.stats["grouped_fallback"] += 1
                return False
        elif self._in_place() is not None:
            mb = self._in_place()(big[0], big[1], layer=layer)      # v100-1225: no second ring (every group is given back behind the call below)
        elif getattr(self.convert, "wants_layer", False):
            mb = self.convert(big[0], big[1], None, None, layer=layer)
        else:
            mb = self.convert(big[0], big[1], None, None)
        t3 = sp.mark()
        sp.add("cold_convert", t2, t3)
        _pfline.step("conv")
        _ts0 = _pc()
        if self.grouped_scales:
            slot = pos.to(torch.int32)      # the packed batch is the rows in their order (every wave but the last is whole): a lookup's place in it IS its position in ``rows``
        else:
            base = self._to_device(torch.tensor([g * W for g in groups], dtype=torch.int64))
            safe = pos.clamp(min=0)
            slot = torch.where(pos >= 0, base.index_select(0, (safe // W).reshape(-1)).view_as(pos) + safe % W,
                               torch.full_like(pos, -1)).to(torch.int32)
        _pfline.step("slot")
        _ts1 = _pc()
        self._iss_put("wave.slot", (_ts1 - _ts0) * 1e3)

        def read() -> None:
            """The ring's groups are free behind everything queued so far."""
            if self.cuda:
                ev = torch.cuda.Event()
                ev.record(cur)
                for b in groups:
                    consumed[b] = ev

        def book(since: float) -> None:
            for j, wv in enumerate(waves):
                self.stats["waves"] += 1
                self.stats["experts"] += len(wv)
                self.stats["bytes"] += len(wv) * (bufs[groups[j]][0][0].numel() + bufs[groups[j]][1][0].numel())
            self.stats["grouped_calls"] += 1
            self._iss_put("wave.book", (_pc() - since) * 1e3)
            self._iss_add("wave", _tw)

        if as_block:
            if self.grouped_scales:
                read()  # the converted block is memory of its own: the ring was last read by the gather in front of the convert
            book(_ts1)
            return ColdBlock(mb, slot, len(rows), (lambda: None) if self.grouped_scales else read)
        self._tier_calls(mb, h, slot, weights, out)
        _tt1 = _pc()
        self._iss_put("wave.tier", (_tt1 - _ts1) * 1e3)
        t4 = sp.mark()
        sp.add("cold_compute", t3, t4)
        _pfline.step("comp")
        del mb
        read()  # every group of the layer was read by the one call
        book(_tt1)
        return True

    def _drop_ahead_after(self, layer: int) -> None:
        """Forget every prefetch of a layer after ``layer`` (their groups are about to be reused); the cursor restarts there."""
        later = sorted(l for l in self._ahead if l > layer)
        if not later:
            return
        for l in later:
            self.stats["prefetch_dropped"] += len(self._ahead.pop(l))
            self._ahead_plan.pop(l, None)
        self._pf_cursor = (later[0], 0)

    def _iss_put(self, key: str, ms: float) -> None:
        """§49: one sub-section's host ms of the wave section (gather / convert / note / slot / tier / book of a grouped layer)."""
        d = self.__dict__.setdefault("_iss", {})
        d[key] = d.get(key, 0.0) + float(ms)

    def _iss_add(self, key: str, t0: float) -> None:
        """formhp-prefill4-1027 FORMHP-COLDISSUE: host-thread ms of one section of the host's own cold stream."""
        iss = self.__dict__.setdefault("_iss", {})
        iss[key] = iss.get(key, 0.0) + (time.perf_counter() - t0) * 1000.0

    @property
    def _iss_n(self) -> Dict[str, int]:
        d = self.__dict__.get("_iss_cnt")
        if d is None:
            d = self.__dict__["_iss_cnt"] = {"miss_waves": 0}
        return d

    def issue_line(self, rank: int = 0) -> str:
        """formhp-prefill4-1027 FORMHP-COLDISSUE (formb84 round 3155: the host thread spent cold_ms=339.8 on 3440 experts,
        f8e2 round 222 184.4 on 7650 -- 4x per expert, no instrument said where): one line per prefill round, the host-thread ms
        of its cold stream by section and the round's stream counters; resets both."""
        iss = self.__dict__.pop("_iss", {})
        n = dict(self._iss_n)
        self.__dict__["_iss_cnt"] = {"miss_waves": 0}
        prev = self.__dict__.get("_iss_stats0", {})
        keys = ("calls", "waves", "experts", "prefetch_hits", "prefetch_dropped", "prefetched_waves", "pumped_waves",
                "prefetch_capped", "ring_short", "side_calls", "side_waves", "side_oom", "grouped_calls", "grouped_fallback",
                "plans_ahead", "plans_cached", "plans_stale", "beside")
        cur = {k: int(self.stats.get(k, 0)) for k in keys}
        self.__dict__["_iss_stats0"] = cur
        d = {k: cur[k] - int(prev.get(k, 0)) for k in keys}
        split = {k[5:]: v for k, v in iss.items() if k.startswith("wave.")}  # §49: sub-sections of "wave", not added to the total
        iss = {k: v for k, v in iss.items() if not k.startswith("wave.")}
        tot = sum(iss.values())
        ex = max(1, d["experts"])
        if int(rank) == 0:
            try:  # formhp-coldplan-1102: FEATURE-EFFECT cold-plan-ahead (plan ms on the call path of a stream-all round)
                from flliper.srt import formhp_coldplan_effect as _cpfx

                _cpfx.note_round(float(iss.get("plan", 0.0)), int(d["prefetched_waves"]), int(d["plans_ahead"]),
                                 int(d["plans_cached"]), int(d["plans_stale"]))
            except Exception:  # noqa: BLE001 -- an instrument
                pass
            if self.grouped_scales and d["experts"] > 0:  # formhp-coldgroup-nvfp4-1104 (package G) FEATURE-EFFECT coldgroup-nvfp4
                try:  # host us per cold expert of the wave emission (was 120-200 us/expert)
                    from flliper.srt import feature_effect as _fe

                    _fe.register("coldgroup-nvfp4", "host_us_per_cold_expert", 30.0, 30.0, lower_is_better=True,
                                 cost="one gather+convert per layer, one tier call per sub-chunk (was one per wave)",
                                 physics_src="(1 convert + ceil(T/sub_chunk) tier calls) x ~30 us / experts")
                    _fe.observe("coldgroup-nvfp4", float(iss.get("wave", 0.0)) * 1000.0 / float(d["experts"]))
                    _fe.count("coldgroup-nvfp4", "grouped_calls", float(d["grouped_calls"]))
                    _fe.count("coldgroup-nvfp4", "grouped_fallback", float(d["grouped_fallback"]))
                except Exception:  # noqa: BLE001 -- an instrument
                    pass
        return (f"FORMHP-COLDISSUE rank={rank} host_ms={tot:.1f} per_expert_ms={tot / ex:.4f} "
                + " ".join(f"{k}_ms={iss.get(k, 0.0):.1f}" for k in ("plan", "fused_begin", "copy", "side", "wave", "prefetch",
                                                                       "predict"))
                + " " + " ".join(f"{k}={v}" for k, v in d.items()) + f" miss_waves={n['miss_waves']} tier_calls={n.get('tier_calls', 0)} "
                # formhp-coldring-1121: the form stream's own counters, cumulative since the boot (they were never logged): layers / experts served from the
                # Marlin ring, layers that left for the ggml path because a record was not in the ring (notinring) or a read failed (miss)
                + "form_cum=" + ",".join(f"{k}:{int(self.stats.get('form_' + k, 0))}" for k in ("layers", "experts", "notinring", "miss", "noexact")) + " "
                + "".join(f"{g} " for g in (self.gate.take(),) if g)      # FORMHP-COPY-GATE: way, waves, pieces, a piece's size and the link's rate they are cut by
                + "wave_split=" + (",".join(f"{k}:{split.get(k, 0.0):.1f}" for k in ("wait", "gather", "convert", "fused", "note", "slot", "tier", "book"))
                                   if split else "-") + " "
                f"(host-thread perf_counter ms of the host's own cold stream in this round: plan = row tables, fused_begin = the "
                f"fused path's token planes, copy = on-demand wave copies (a prefetch miss), side = a side call's copies (a second call on "
                f"a layer of the ring round: own buffers + copy stream, the ring untouched), wave = convert/compute launches, "
                f"prefetch = the cross-layer prefetch incl. predict = the split of a later layer solved for it; §49 wave_split = the wave ms by part "
                f"(grouped layers and, §49b, the per-wave path): wait = the compute stream's wait on the wave's copy event, gather = the used slices' cats, fused = the FP4 fused wave, convert = the format converter's launches, note = the §40 batch note, slot = "
                f"the slot table, tier = the tier calls (tier_calls of them: one a layer for all its rows, or one a sub-chunk, FORMHP-TIER-CALLS), book = event + counters; beside = layers whose block the card's own tier call computed: FORMHP-COLD-BESIDE)")

    def _layer_rows(self, layer: int, n_rows: int) -> List[int]:
        _t = time.perf_counter()
        mine = self.next_rows(layer, self._last_T) if self.next_rows is not None else None  # formhp-peercold-1026: this card's share
        self._iss_add("predict", _t)
        # the prefetch queues the rows the layer's own call will stream (counted there, not here)
        return self.all_rows(layer, n_rows, count=False) if mine is None else [int(r) for r in mine]

    def _inflight_waves(self) -> int:
        """Prefetched waves whose copy has not retired yet (one event query each, never a wait)."""
        n = 0
        for v in self._ahead.values():
            for _w, _b, ev in v:
                if ev is not None and not ev.query():
                    n += 1
        return n

    def pump(self, capped: bool = True) -> int:
        """formhp-pfbal-1026 (R3): continue the cross-layer prefetch of the running round from the host thread (its collect spin,
        the window's end). ``capped`` keeps at most ``inflight_cap_experts`` queued. Returns the waves queued now; 0 off a
        stream-all round."""
        if self._ring is None or self._pump_layer is None or not self.prefetch:
            return 0
        before = self.stats["prefetched_waves"]
        # formhp-vramnext-1111 (1.1): the wave slicing must run on the ring's REAL width -- after a sizing step the requested W in the key can
        # exceed the slots the ring actually holds, and the wave slice would index past the group (IndexError OUTSIDE the try, killing the pass).
        w_eff = int(self._ring[0][0].shape[0]) if self._ring else int(self._ring_key[0])
        self._prefetch_ahead(self._pump_layer, w_eff, self._ring, self._ring_consumed,
                             capped=capped and _inflight_cap(self) > 0)
        n = self.stats["prefetched_waves"] - before
        self.stats["pumped_waves"] += n
        return n

    def _prefetch_ahead(self, layer: int, W: int, bufs, consumed, capped: bool = False) -> None:
        """After layer ``layer``'s waves: queue the next waves in FIXED order -- layer + 1, layer + 2, ... (stream-all: every
        live cold row of each, row order) -- until every ring group holds a copy not yet consumed. Each copy waits (on the
        copy stream) for the convert that last read its group, never for the host. formhp-prefill2 queued two waves of
        layer + 1 only; a layer's share is ~77-165 experts (formb45/46), so the copy engine idled through the attention."""
        try:  # formhp-k5-sideslice-1102 (review 53): no new copy while the side chunk is parked / about to park for a decode round
            import sys as _sys

            _pdc = _sys.modules.get("flliper.srt.formhp_pdconc")
            if _pdc is not None and _pdc._SLICE.holds_prefetch():
                self.stats["prefetch_parked"] = self.stats.get("prefetch_parked", 0) + 1
                return
        except Exception:  # noqa: BLE001 -- the gate never stops the prefetch
            pass
        G = len(bufs)
        cur = self._pf_cursor
        if cur is None or cur[0] <= layer:
            cur = (layer + 1, 0)
        inflight = sum(len(v) for v in self._ahead.values())
        get = self.arenas.get if hasattr(self.arenas, "get") else None
        cap_waves = max(1, -(-_inflight_cap(self) // max(1, int(W)))) if capped else 0
        queued = self._inflight_waves() if capped else 0
        seen: Dict[int, Tuple[Any, List[int]]] = {}
        first = _plan_ahead_on() and _plan_first_on()
        while inflight < G and get is not None:
            if capped and queued >= cap_waves:
                self.stats["prefetch_capped"] += 1
                break
            l, wi = cur
            nxt = get(l)
            if not nxt:
                break
            if tuple(nxt[0].gu.shape) != self._ring_key[1] or tuple(nxt[0].down.shape) != self._ring_key[2]:
                break
            rows = self._layer_rows(l, len(nxt))
            if l not in seen:
                seen[l] = (nxt, rows)
                if first and len(seen) <= G + 1:
                    self._note_ahead_plan(l, nxt, rows, first=True)      # in front of the layer's copies
            if wi * W >= len(rows):
                cur = (l + 1, 0)
                continue
            if wi == 0:
                self._land_ahead(nxt, rows)
            wave = rows[wi * W : (wi + 1) * W]
            b = self._next_half
            self._next_half = (self._next_half + 1) % G
            self._ahead.setdefault(l, []).append((tuple(wave), b, self._copy_wave(nxt, wave, bufs[b], consumed[b])))
            self.stats["prefetched_waves"] += 1
            inflight += 1
            queued += 1
            cur = (l, wi + 1)
        # LEVER 3 (formhp-coldplan-1102): every layer this walk touched gets its host plan built now -- during the copies of the
        # running window, which is what the walk just fed -- so the layer's own call finds it cached and only reads the pos_lut
        if _plan_ahead_on() and not first:
            for l, (nxt, rows) in sorted(seen.items())[: G + 1]:
                self._note_ahead_plan(l, nxt, rows)
        self._pf_cursor = cur

    @staticmethod
    def _plan_snapshot(experts: Sequence[Any], rows: Sequence[int]) -> Tuple[int, Tuple[Any, ...]]:
        """Everything :meth:`_plan` reads besides the rows themselves (review 49): the arena size and every streamed row's
        global scales. A swap commit or KV-elastic copy-down changes one of them without touching the rows tuple."""
        return len(experts), tuple((float(experts[r].sg), float(experts[r].sd)) for r in rows)

    def _take_plan(self, layer: int, experts: Sequence[Any], rows: Sequence[int], use_ring: bool) -> Tuple[Any, Any, Any]:
        """The call's plan (pos_lut, sg, sd): the plan-ahead of this layer when its rows and snapshot still match, else built inline."""
        cached = self._ahead_plan.pop(int(layer), None) if (use_ring and _plan_ahead_on()) else None
        if cached is not None and cached[0] == tuple(int(r) for r in rows) and cached[1] == self._plan_snapshot(experts, rows):
            self.stats["plans_cached"] = self.stats.get("plans_cached", 0) + 1
            # clone per consume: convert / tier run over the scale slices and may fold them in place -- the inline path
            # builds fresh tensors every call, the cached one must hand out an untouched copy to stay bit-equal
            pos_lut, sg_all, sd_all = cached[2]
            # formhp-creditwait-1109: the plan was made on the stream current at the walk (a put's credit spin: a PUT stream) --
            # this stream waits for it and keeps its blocks from that stream's pool until the clone below has read them
            _plan_handoff_take(cached[3] if len(cached) > 3 else None, (pos_lut, sg_all, sd_all), self.cuda, self.device)
            return pos_lut.clone(), sg_all.clone(), sd_all.clone()
        if cached is not None:
            self.stats["plans_stale"] = self.stats.get("plans_stale", 0) + 1
        return self._plan(layer, experts, rows)

    def _note_ahead_plan(self, layer: int, experts: Sequence[Any], rows: List[int], first: bool = False) -> None:
        """formhp-coldplan-1102 (review 49): plan one finished-ahead layer now instead of at its call; the consume compares the
        rows tuple AND the snapshot (arena size + scales), so a row whose expert or scales changed in between replans inline.
        Counted under ``prefetch`` by the caller's section timer. ``first`` (:func:`_plan_first_on`): on the copy stream, before the layer's copies are queued; a layer the walk meets again keeps the plan
        it has as long as rows and snapshot are the same."""
        try:
            key, snap = tuple(int(r) for r in rows), self._plan_snapshot(experts, rows)
            if first:
                have = self._ahead_plan.get(int(layer))
                if have is not None and have[0] == key and have[1] == snap:
                    return
            with (self._stream_ctx() if first else contextlib.nullcontext()):
                plan = self._plan(int(layer), experts, rows)
                self._ahead_plan[int(layer)] = (key, snap, plan, _plan_handoff_mark(self.cuda, self.device))
            self.stats["plans_ahead"] = self.stats.get("plans_ahead", 0) + 1
        except Exception:  # noqa: BLE001 -- a cache miss only: the call plans inline as before
            pass

    def _prefetch_next(self, layer: int, W: int, bufs, consumed) -> None:
        """Compatibility name (formhp-prefill2): the cross-layer prefetch."""
        self._prefetch_ahead(layer, W, bufs, consumed)

    def end_round(self) -> None:
        """The round is over (or something failed in it): neither ring stays."""
        self.routed.drop()
        self.drop_wide_ring()

    def held_bytes(self) -> int:
        """What the two rings hold on the card now."""
        return sum(int(t.numel()) * int(t.element_size()) for b in self._ring or () for t in b) + self.routed.held_bytes()

    def drop_wide_ring(self) -> None:
        """Drop the persistent ring and any queued prefetch (round end, or a call that does not stream all): the compute
        stream first waits for the copy stream, so no half is freed under a running copy."""
        self._main_layer = None
        self._ahead_plan.clear()
        # formhp-copyahead2-1104 (review F1a): the pool SURVIVES end_round -- routed rounds call end_round inside every
        # __call__, a clear here would drop the entry before its window takes it. Old entries are bounded: the fill prunes,
        # every entry is popped at its first take, and the version/snapshot guard refuses rehanged rows (F1b).
        if self._ring is None and not self._ahead:
            return
        if self._copy_stream is not None:
            torch.cuda.current_stream(self.device).wait_stream(self._copy_stream)
        self._ring = None
        self._ring_big = None
        self._ring_key = None
        self._ring_consumed = [None, None]
        self._next_half = 0
        self._ahead.clear()
        self._pf_cursor = None
        self._ring_short = False
        self._pump_layer = None

    def take_times(self) -> Dict[str, float]:
        """Stage ms since the last call (CUDA events resolved now: call at a window end). formhp-pffp4-1026: also the fused
        path's round line (``FORMHP-PFFP4 round=...``)."""
        fz = self.fused
        if fz is not None:
            try:
                fz.take_round()
            except Exception as exc:  # noqa: BLE001 -- the instrument never breaks the round
                logger.warning("FORMHP-PFFP4 round line failed: %s: %s", type(exc).__name__, str(exc)[:200])
        try:  # formhp-prefill4-1027 FORMHP-COLDISSUE
            logger.info(self.issue_line())
        except Exception as exc:  # noqa: BLE001 -- the instrument never breaks the round
            logger.warning("FORMHP-COLDISSUE line failed: %s: %s", type(exc).__name__, str(exc)[:200])
        ms = self.spans.resolve()
        had, self._gate_bytes = self.__dict__.get("_gate_bytes", 0), int(self.stats.get("bytes", 0))
        self.gate.note_round(self._gate_bytes - had, float(ms.get("cold_h2d", 0.0)))
        return ms

    def describe(self) -> str:
        return (f"wave={self.wave} stream_all_min={self.stream_all_min} copy_stream={int(self._copy_stream is not None)} "
                f"prefetch={int(self.prefetch)} ring_slots={self.ring_slots} ring_slots_deep={self.ring_slots_deep}@{self.deep_ring_tokens} "
                f"side_call={int(self.side_call)}@{self.side_wave} grouped={int(self.grouped)} grouped_scales={int(self.grouped_scales)} views={int(self._in_place() is not None)} "
                f"layers={len(self.arenas)} cold_experts={sum(len(v) for v in self.arenas.values())} pin: {self.pin.line()}")


def cold_stream_from_env(cpu_arenas: Mapping[int, Sequence[Any]], *, device: Any, sub_chunk_rows: int = 2048,
                         **kw: Any) -> Optional[GpuStreamColdWave]:
    """The production construction (``FLLIPER_FORMHP_COLD_STREAM`` on by default); None when switched off."""
    from flliper.srt.environ import envs

    if not bool(envs.FLLIPER_FORMHP_COLD_STREAM.get()):
        return None
    cs = GpuStreamColdWave(
        cpu_arenas, device=device, wave=max(1, int(envs.FLLIPER_FORMHP_COLD_STREAM_WAVE.get())),
        stream_all_min=int(envs.FLLIPER_FORMHP_COLD_STREAM_ALL_MIN.get()), sub_chunk_rows=sub_chunk_rows,
        pin=bool(envs.FLLIPER_FORMHP_COLD_STREAM_PIN.get()),
        prefetch=bool(envs.FLLIPER_FORMHP_COLD_STREAM_PREFETCH.get()),
        ring_slots=max(0, int(envs.FLLIPER_FORMHP_COLD_STREAM_RING.get())) or None,
        ring_slots_deep=max(0, int(envs.FLLIPER_FORMHP_COLD_STREAM_RING_DEEP.get())) or None,
        side_call=bool(envs.FLLIPER_FORMHP_COLD_SIDE_CALL.get()),
        side_wave=max(1, int(envs.FLLIPER_FORMHP_COLD_SIDE_WAVE.get())),
        grouped=bool(envs.FLLIPER_FORMHP_COLD_GROUPED.get()), **kw)
    cs.ring_live = True
    try:  # formhp-pfbal-1026 (R3)
        cs.inflight_cap_experts = max(0, int(envs.FLLIPER_FORMHP_COLD_STREAM_INFLIGHT.get()))
    except Exception:  # noqa: BLE001 -- the knob missing: the default
        cs.inflight_cap_experts = 16
    return cs


# ---------------------------------------------------------------------------------------------------------------------
# formhp-pfbw-1026: the link line (FORMHP-PREFILLBW)
# ---------------------------------------------------------------------------------------------------------------------
#: The H2D ceiling ALL THREE cards share (sysfs, 26.10.): the 5090 (Gen5-capable, runs 16 GT/s x16 under the Gen4 switch) and
#: both 3080 (behind ONE port of the switch) hang under ONE Broadcom PEX880xx Gen4 switch whose upstream port
#: is at one root port of the CPU, 16 GT/s x16. 31.5 GB/s raw x 0.80 = 25.2 GB/s (the link model
#:  Nachtrag 4; the host card alone measured 23.3 GB/s on formb20, 23-24.8 on formb46).
UPLINK_GBPS_DEFAULT = 25.2


def uplink_gbps() -> float:
    """``FLLIPER_FORMHP_UPLINK_GBPS`` (> 0), else :data:`UPLINK_GBPS_DEFAULT`."""
    try:
        from flliper.srt.environ import envs

        v = float(envs.FLLIPER_FORMHP_UPLINK_GBPS.get())
        return v if v > 0 else UPLINK_GBPS_DEFAULT
    except Exception:  # noqa: BLE001 -- no env registry (unit context): the default
        return UPLINK_GBPS_DEFAULT


def bandwidth_line(*, rank: int, card: str, tokens: int, wall_ms: float, copy_bytes: int, copy_ms: float, convert_ms: float,
                   compute_ms: float, wait_copy_ms: float, resident_ms: float, idle_ms: float, extra: str = "") -> str:
    """One ``FORMHP-PREFILLBW`` line per prefill round per card: its cold bytes and link rate (bytes / copy-busy ms: CUDA events
    on the copy stream) and the share of the round's wall each part took. ``copy`` runs on the copy stream (overlaps the rest);
    ``wait_copy`` = the compute stream stalled on a copy (the copy was late, i.e. the link bound that moment); ``convert`` /
    ``compute`` = the cold experts on the SMs; ``resident`` = the card's resident experts (host: host tier); ``idle`` = the host
    thread waiting for the peers (host: collect) / the peer waiting for requests (peer: wait). Shares are of ``wall``."""
    w = float(wall_ms) if wall_ms > 0 else 0.0

    def pct(x: float) -> float:
        return 100.0 * float(x) / w if w > 0 else 0.0

    gbps = (int(copy_bytes) / 1e9) / (float(copy_ms) / 1000.0) if copy_ms > 0 else 0.0
    return (f"FORMHP-PREFILLBW rank={rank} card={card} tokens={int(tokens)} wall_ms={w:.1f} copy_gib={int(copy_bytes) / 2**30:.2f} "
            f"copy_ms={float(copy_ms):.1f} gbps={gbps:.1f} copy_pct={pct(copy_ms):.0f} convert_ms={float(convert_ms):.1f} "
            f"convert_pct={pct(convert_ms):.0f} wait_copy_ms={float(wait_copy_ms):.1f} wait_copy_pct={pct(wait_copy_ms):.0f} "
            f"compute_ms={float(compute_ms):.1f} compute_pct={pct(compute_ms):.0f} resident_ms={float(resident_ms):.1f} "
            f"resident_pct={pct(resident_ms):.0f} idle_ms={float(idle_ms):.1f} idle_pct={pct(idle_ms):.0f}"
            + (f" {extra}" if extra else "")
            + " (gbps = this card's cold bytes / its copy-busy ms; all three cards share ONE Gen4 x16 uplink, uplink_pct = all "
              "cards' cold bytes / wall / uplink_gbps; wait_copy = compute stalled on a late copy; idle = host collect / peer "
              "request wait; host_late/peer_late = windows whose own host MoE work was still running / already done when the "
              "peers' partials were in)")


# ---------------------------------------------------------------------------------------------------------------------
# the prefill instrument
# ---------------------------------------------------------------------------------------------------------------------
class PrefillClock:
    """One ``FORMHP-PREFILLCLOCK`` line per prefill round (= one chunk through the 48 MoE windows). Host-side stages are
    perf_counter ms on the host thread (classify incl. its sync, put, peer collect = spin on the peers' partials, door);
    ``host_tier`` and the cold stream's h2d / convert / compute are CUDA-event ms on the card (h2d on the copy stream, it
    overlaps the compute). ``wall`` = layer 0 window start -> the last window's end after one sync, so it includes the dense
    layers between the windows; ``other = wall - sum(host-side stages) - host_tier - cold_convert - cold_compute`` is that
    dense part (approximate: GPU work is asynchronous to the host stamps)."""

    STAGES = ("classify", "door_submit", "put", "host_tier", "collect", "door_collect", "cold_h2d", "cold_convert",
              "cold_compute", "cold_cpu")

    def __init__(self, rank: int = 0, emit: Optional[Callable[[str], None]] = None):
        self.rank = rank
        self.emit = emit if emit is not None else logger.info
        self.active = False
        self.cuda = False
        self.windows = 0
        self.last_line = ""
        #: formhp-peercold-1026: per-card split of the round's cold experts (``cold_split=host:N,peer1:N,peer2:N``), set by the host
        self.extra = ""
        #: formhp-pfbw-1026: bytes the two 3080s streamed this round (the host's split x expert bytes), set by the host before
        #: ``end_window``; feeds the FORMHP-PREFILLBW line's all-cards uplink load
        self.peer_bytes = 0
        self.last_bw_line = ""
        #: the FORMHP-PREFILLBW line's own sink (the log; tests inject one) -- separate from ``emit``, so a caller counting the
        #: PREFILLCLOCK lines of ``emit`` sees exactly those
        self.emit_bw: Callable[[str], None] = logger.info
        self._reset()

    def _reset(self) -> None:
        self.ms: Dict[str, float] = {s: 0.0 for s in self.STAGES}
        self.cold_experts = 0
        self.cold_bytes = 0
        self.cold_path = "-"
        self.tokens = 0
        self.round_no = -1
        self.t0 = 0.0
        self.spans: Optional[_Spans] = None
        self._wins: List[Tuple[float, Any, float, Any]] = []  # per MoE window: (host start, card start, host end, card end)
        self._open: Optional[Tuple[float, Any]] = None
        #: ds41-1227 (formhp_stream_learn): per window (its rows, how its cold experts came: "routed", "stream_all", "wave"; None = no way to learn from)
        self._ways: List[Tuple[int, Optional[str]]] = []
        self._way: Tuple[int, Optional[str]] = (0, None)
        #: formhp-f2gil-1109 MP-A: the gil clock's growth over the gaps between the MoE windows (ns) and its stamp at the last window end
        #: (None = no window ended yet); ``_f2`` = the switch of this round (read once at ``begin_window``, never per window edge)
        self.between_gil_ns = 0
        self._gil_e: Optional[int] = None
        self._f2 = False
        #: formhp-pfbw-1026: host-thread ms NOT in STAGES (the line's ``other`` formula is unchanged): the cold stream's issue
        #: (its Python + launches) and the split's assignment
        self.host_ms: Dict[str, float] = {"issue": 0.0, "assign": 0.0}
        #: formhp-pfbw-1026: per window, which branch was late when the peers' partials were all in: the host card's own MoE
        #: work still running (host_late) or already done (peer_late = the host waited for the 3080s)
        self.branch = {"host_late": 0, "peer_late": 0}

    def begin_window(self, round_no: int, tokens: int, h: Optional[torch.Tensor] = None) -> None:
        since = (time.perf_counter() - self._last_end) * 1000.0 if getattr(self, "_last_end", None) else -1.0
        _pfgap_where.piece_begins(tokens)       # nemochonk-1223 FORMHP-PFGAP-WHERE
        self._reset()
        self.since_prev_ms = since
        _again = sys.modules.get("flliper.srt.formhp_same_again")
        if _again is not None:
            _again.note_pause(since)                # FORMHP-SAME-AGAIN: one line a prompt
        self.active = True
        self.round_no = int(round_no)
        self.tokens = int(tokens)
        self.cuda = bool(h is not None and h.is_cuda)
        self.spans = _Spans(self.cuda)
        if self.cuda:
            try:  # formhp-outtorch-1103: FORMHP-OUTSIDE-TORCH before the first rounds (decision-free, no sync; the module takes rank 0 only)
                from flliper.srt import formhp_outside_torch as _ot

                _ot.begin(self.round_no, rank=self.rank)
            except Exception:  # noqa: BLE001 -- an instrument never breaks the window
                pass
        try:  # formhp-k4-latch-1102: the deadline's serial line latches swap / fill / room at the round's start
            import sys as _sys

            _pdc = _sys.modules.get("flliper.srt.formhp_pdconc")
            if _pdc is not None:
                _pdc.note_round_begin()
        except Exception:  # noqa: BLE001 -- an instrument never breaks the window
            pass
        self._f2 = _f2gil.on()  # formhp-f2gil-1109 MP-A: the round's switch (a cached read); no /proc thread scan here (FORMHP-PFPY has one, join over round=)
        self.t0 = time.perf_counter()  # formhp-h4-order-1109: the wall starts at the END of begin_window -- the latch / outside-torch / span set-up above are not in it

    def window_start(self) -> None:
        """formhp-prefill2-1026: the start of one MoE window (host stamp + card event) -- with ``window_end`` it splits the
        round's ``other`` into the time OUTSIDE the windows (dense layers: host Python vs the card's timeline) and inside."""
        if self.active:
            ev = None
            if self.cuda:
                ev = torch.cuda.Event(enable_timing=True)
                ev.record()
            self._open = (time.perf_counter(), ev)
            if self._f2 and self._gil_e is not None:  # formhp-f2gil-1109 MP-A: the gil clock's growth since the last window's end (two integer reads)
                self.between_gil_ns += max(0, _gilclock.acc_ns() - self._gil_e)

    def window_end(self) -> None:
        if self.active and self._open is not None:
            ev = None
            if self.cuda:
                ev = torch.cuda.Event(enable_timing=True)
                ev.record()
            self._wins.append((self._open[0], self._open[1], time.perf_counter(), ev))
            self._ways.append(self._way)
            self._open, self._way = None, (0, None)
            if self._f2:  # formhp-f2gil-1109 MP-A: the stamp that closes this window (one integer read, one store)
                self._gil_e = _gilclock.acc_ns()

    def window_way(self, rows: int, kind: Optional[str]) -> None:
        """ds41-1227: how the open window of ``rows`` rows gets its cold experts."""
        if self.active and self._open is not None:
            self._way = (int(rows), kind)

    def windows_ms(self) -> List[Tuple[int, Optional[str], Optional[float]]]:
        """(rows, how it got its cold experts, ms on the card until the next window began; None = the last one) of every window, in their order; behind the round's sync."""
        w = self._wins
        return [(rows, kind, None if i + 1 >= len(w) else float(w[i][1].elapsed_time(w[i + 1][1])) if w[i][1] is not None and w[i + 1][1] is not None else (w[i + 1][0] - w[i][0]) * 1000.0)
                for i, (rows, kind) in enumerate(self._ways[: len(w)])]

    def dense_ms(self) -> List[Tuple[int, float]]:
        """(rows, ms on the card between the window before and this one: the layer's dense part) of the windows of the second half -- the layers whose rows shrink in a prompt's last piece; none of a piece that ran in
        ranges, whose layers lie inside the windows."""
        w, n = self._wins, len(self._ways)
        if any(kind == "wave" for _r, kind in self._ways):
            first = next((i for i in range(n - 1, -1, -1) if self._ways[i][1] == "wave"), -1) + 2      # (behind the last window of the ranges)
        else:
            first = 1
        return [(self._ways[i][0], float(w[i - 1][3].elapsed_time(w[i][1])) if w[i - 1][3] is not None and w[i][1] is not None else (w[i][0] - w[i - 1][2]) * 1000.0)
                for i in range(max(first, n // 2), min(n, len(w)))]

    def _split(self) -> Dict[str, float]:
        """between_host = host ms from one window's end to the next one's start (the dense layers' Python, incl. any sync in
        them); dense_card = the card's timeline over the same gaps (its dense kernels, or idle when the host was late);
        moe_card / moe_host = the same inside the windows. Card values need the events (resolved after the round's sync)."""
        out = {"between_host": 0.0, "dense_card": 0.0, "moe_host": 0.0, "moe_card": 0.0}
        w = self._wins
        for i, (ha, ea, hb, eb) in enumerate(w):
            out["moe_host"] += (hb - ha) * 1000.0
            if ea is not None and eb is not None:
                out["moe_card"] += float(ea.elapsed_time(eb))
            if i:
                out["between_host"] += (ha - w[i - 1][2]) * 1000.0
                pe = w[i - 1][3]
                if pe is not None and ea is not None:
                    out["dense_card"] += float(pe.elapsed_time(ea))
        return out

    def other_split(self, wall: float, split: Optional[Dict[str, float]] = None) -> Dict[str, float]:
        """formhp-agentpass-1106 (item 11b; 230dy: ``other`` 222 ms of a 603-ms small pass, every post unnamed): ``other`` = wall - host_side - host_tier -
        cold_convert - cold_compute in NAMED, disjoint parts that add up to it (signed, before the line's clamp at 0):
        ``pre`` = round start -> the first MoE window (embedding, the layers before it, the staging after ``begin_window``);
        ``between_card`` / ``between_wait`` = the host's gaps between windows (the dense layers) split into the card's own timeline over them
        (kernels) and the rest (the card idle while the host Python / a sync was late); ``post`` = the last window's end -> the round's wall
        (the layers after it, the head, the final sync); ``inwin`` = the windows' host time not covered by the named stages (the cold stream's
        issue / assign launches live here, shown separately as ``issue`` / ``assign``; negative = the card's event stages overlapped the host's)."""
        split = split if split is not None else self._split()
        w = self._wins
        out = {"pre": float(wall), "between_card": 0.0, "between_wait": 0.0, "post": 0.0, "inwin": 0.0,
               "issue": float(self.host_ms.get("issue", 0.0)), "assign": float(self.host_ms.get("assign", 0.0))}
        if not w:
            return out
        t_end = self.t0 + float(wall) / 1000.0
        out["pre"] = (w[0][0] - self.t0) * 1000.0
        out["post"] = (t_end - w[-1][2]) * 1000.0
        dense = float(split.get("dense_card", 0.0))
        out["between_card"] = dense
        out["between_wait"] = float(split.get("between_host", 0.0)) - dense
        host_side = sum(self.ms[s] for s in ("classify", "door_submit", "put", "collect", "door_collect", "cold_cpu"))
        out["inwin"] = float(split.get("moe_host", 0.0)) - host_side - self.ms["host_tier"] - self.ms["cold_convert"] - self.ms["cold_compute"]
        return out

    def add(self, stage: str, ms: float) -> None:
        if self.active:
            self.ms[stage] = self.ms.get(stage, 0.0) + float(ms)

    def mark(self) -> Any:
        return self.spans.mark() if (self.active and self.spans is not None) else None

    def add_span(self, stage: str, a: Any, b: Any) -> None:
        if self.active and self.spans is not None and a is not None and b is not None:
            self.spans.add(stage, a, b)

    def add_host(self, what: str, ms: float) -> None:
        """formhp-pfbw-1026: host-thread ms outside STAGES (``issue`` / ``assign``)."""
        if self.active:
            self.host_ms[what] = self.host_ms.get(what, 0.0) + float(ms)

    def note_branch(self, host_done: Optional[bool]) -> None:
        """formhp-pfbw-1026: at the window's last collect, was the host card's own MoE work already done (None = unknown)?"""
        if self.active and host_done is not None:
            self.branch["peer_late" if host_done else "host_late"] += 1

    def note_cold(self, path: str, experts: int = 0, nbytes: int = 0) -> None:
        if self.active:
            self.cold_path = path if self.cold_path in ("-", path) else "mixed"
            self.cold_experts += int(experts)
            self.cold_bytes += int(nbytes)

    def end_window(self, cold_times: Optional[Mapping[str, float]] = None, ended: Optional[float] = None) -> str:
        """``ended`` = when the round was over on the host's thread (time.perf_counter), if that was not now: the card is through with it then, and has something else in hand that nobody waits for here."""
        if not self.active:
            return ""
        for k, v in (self.spans.resolve() if self.spans is not None else {}).items():
            self.ms[k] = self.ms.get(k, 0.0) + v
        for k, v in (cold_times or {}).items():
            self.ms[k] = self.ms.get(k, 0.0) + float(v)
        if self.cuda and ended is None:
            # formhp-pdconc1b-ts-1029: the round's events are on the CURRENT stream (window_start / window_end record there):
            # wait for that stream only, not for a decode replaying on another thread's stream (switch off: the device sync)
            from flliper.srt.formhp_pdconc_tsafe import stream_sync

            stream_sync()
        wall = ((time.perf_counter() if ended is None else ended) - self.t0) * 1000.0
        if self.cuda:
            # formhp-outtorch-1103 v5 (review A4): FORMHP-OUTSIDE-TORCH after the round (the stream is synced above), read AFTER the
            # wall -- its cudaMemGetInfo + log line stayed inside the note_prefill_round wall of rounds 0-2 (the room balance's fixed ms)
            try:
                from flliper.srt import formhp_outside_torch as _ot

                _ot.end(self.round_no, self.tokens, rank=self.rank)
            except Exception:  # noqa: BLE001 -- an instrument never breaks the window
                pass
        try:  # formhp-roomflap-1028: the chunk room's measured balance reads the per-chunk fixed cost from these rounds
            from flliper.srt import formhp_chunk_fit as _CF

            _CF.note_prefill_round(self.tokens, wall)
        except Exception:  # noqa: BLE001 -- an instrument never breaks the window
            pass
        try:  # formhp-pf2b-pf5a-1113: today's own rounds are the baseline of a PF2b stage episode's measured gain (formhp_pf2b_gain; a stage pass's own window is dropped there)
            from flliper.srt import formhp_pf2b_gain as _pf5a

            _pf5a.note_round(self.tokens, wall)
        except Exception:  # noqa: BLE001 -- an instrument never breaks the window
            pass
        try:  # formhp-k4-deadline-1102: the decode deadline's serial prefill line (side-lane chunks kept apart)
            import sys as _sys

            _pdc = _sys.modules.get("flliper.srt.formhp_pdconc")  # a classic boot never imported it
            if _pdc is not None:
                _pdc.note_prefill_round(self.tokens, wall)
        except Exception:  # noqa: BLE001 -- an instrument never breaks the window
            pass
        try:  # formhp-streamprice-1103 (Paket 2a): the round's wall into the stream-all policy's price table (plain rounds only; None = no policy)
            import sys as _sys2

            _pdc2 = _sys2.modules.get("flliper.srt.formhp_pdconc")
            _lr = getattr(_pdc2, "LAST_ROUND", None) if _pdc2 is not None else None
            ok = bool(_lr and int(_lr.get("tokens", -1)) == int(self.tokens))
            # the round counts for the PRICE when the deadline's curve takes it too (review B1: swap / fill rounds count, graph / layerpf / room and side
            # rounds do not -- in 230au NO round of 1258 was plain) and only when the round state is KNOWN (review B3: an unknown state is not plain)
            plain = ok and bool(_lr.get("price"))
            # the pass's REAL prefix is attn_prefix - tokens of this very round (not the 'Prefill batch' line, which stands after the
            # pass and reports #cached-token 0 for follow-up chunks); formhp_pdconc.LAST_ROUND.depth = the round's staged n_max (= prefix + chunk)
            prefix = max(0, int(_lr.get("depth", 0)) - int(self.tokens)) if (ok and int(_lr.get("depth", 0)) > 0) else None
            policy_note_pass(self.tokens, wall, plain, prefix)
            if not (ok and _lr.get("side")):         # ds41-1227: a round beside a decode shares the card
                policy_note_windows(self, prefix)
        except Exception:  # noqa: BLE001 -- an instrument never breaks the window
            pass
        split = self._split()
        host_side = sum(self.ms[s] for s in ("classify", "door_submit", "put", "collect", "door_collect", "cold_cpu"))
        other = max(0.0, wall - host_side - self.ms["host_tier"] - self.ms["cold_convert"] - self.ms["cold_compute"])
        osp = self.other_split(wall, split)
        f2txt = ""
        if self._f2:  # formhp-f2gil-1109 MP-A: the fields (string work after the wall, as the line itself)
            try:
                f2txt = " " + _f2gil.between_text(self.between_gil_ns, float(osp["between_wait"]))
            except Exception:  # noqa: BLE001 -- an instrument never breaks the window
                f2txt = ""
        tok_s = self.tokens / (wall / 1000.0) if wall > 0 else 0.0
        gbps = (self.cold_bytes / 1e9) / (self.ms["cold_h2d"] / 1000.0) if self.ms["cold_h2d"] > 0 else 0.0
        self.windows += 1
        stages = " ".join(f"{s}_ms={self.ms[s]:.1f}" for s in self.STAGES)
        line = (f"FORMHP-PREFILLCLOCK rank={self.rank} round={self.round_no} tokens={self.tokens} wall_ms={wall:.1f} "
                f"tok_s={tok_s:.0f} {stages} other_ms={other:.1f} other_pre_ms={osp['pre']:.1f} other_between_card_ms={osp['between_card']:.1f} "
                f"other_between_wait_ms={osp['between_wait']:.1f} other_inwin_ms={osp['inwin']:.1f} other_post_ms={osp['post']:.1f} "
                f"issue_ms={osp['issue']:.1f} assign_ms={osp['assign']:.1f} cold_path={self.cold_path} cold_experts={self.cold_experts} "
                f"cold_mib={self.cold_bytes / 2**20:.0f} h2d_gbps={gbps:.1f} "
                f"between_host_ms={split['between_host']:.1f} dense_card_ms={split['dense_card']:.1f} "
                f"moe_host_ms={split['moe_host']:.1f} moe_card_ms={split['moe_card']:.1f} windows={len(self._wins)}{f2txt} "
                f"since_prev_ms={self.since_prev_ms:.1f}{(' ' + self.extra) if self.extra else ''} n={self.windows} (one prefill round = one chunk through "
                f"every MoE window; host_tier/cold_* = CUDA-event ms on the card, cold_h2d on the copy stream overlapping compute; "
                f"classify/put/collect/door = host ms; other = wall minus those = dense layers, approximate; between_host = host "
                f"ms outside the windows (dense Python + its syncs), dense_card = the card's timeline over the same gaps (kernels, "
                f"or idle while the host was late): between_host >> dense_card = host-bound dense; since_prev = previous chunk's "
                f"end -> this chunk's first window (scheduler, sampling, state work, the layers before the first window))")
        self.last_line = line
        self.extra = ""
        self.active = False
        self._last_end = time.perf_counter() if ended is None else ended
        _pfgap_where.piece_done(self.tokens)    # nemochonk-1223 FORMHP-PFGAP-WHERE
        self.emit(line)
        if self.rank == 0 and self._f2:
            _f2gil.say_on()
            _f2gil.observe_between(self.between_gil_ns, float(osp["between_wait"]))  # formhp-f2gil-1109: the window sums of FEATURE-EFFECT f2-gil-l3wb
        if self.rank == 0:
            try:  # formhp-pf2-1107: the measured streamed bytes of a pipelined pass (FEATURE-EFFECT pf2-prefill, FORMHP-PF2 pass line)
                from flliper.srt import formhp_pf2_effect as _pf2fx

                _pf2fx.note_streamed(tokens=int(self.tokens), cold_bytes=int(self.cold_bytes), cold_experts=int(self.cold_experts))
            except Exception:  # noqa: BLE001 -- an instrument never breaks the window
                pass
            from flliper.srt import formhp_chunk_need as _cneed

            _cneed.note_cold(int(self.tokens), int(self.cold_experts))   # qwen-uebertrag-1223 FORMHP-CHUNK-NEED: what this pass took is remembered with these
            try:  # formhp-pf2b-runner-1108 S1a: the 5090's expert work per row (owner share) into the stage planner's live rate (a few float ops)
                from flliper.srt import formhp_pf2b_stages as _pf2bs

                _pf2bs.note_round(int(self.tokens), float(self.ms.get("host_tier", 0.0)), float(self.ms.get("cold_compute", 0.0)),
                                  float(self.ms.get("cold_convert", 0.0)))
            except Exception:  # noqa: BLE001 -- an instrument never breaks the window
                pass
        # formhp-pfbw-1026: the link line of the round (this card's rate, all cards' load on the shared uplink, copy/convert/wait)
        try:
            all_bytes = self.cold_bytes + int(self.peer_bytes)
            cap = uplink_gbps()
            all_gbps = (all_bytes / 1e9) / (wall / 1000.0) if wall > 0 else 0.0
            extra = (f"peers_gib={int(self.peer_bytes) / 2**30:.2f} all_gib={all_bytes / 2**30:.2f} all_gbps_wall={all_gbps:.1f} "
                     f"uplink_gbps={cap:.1f} uplink_pct={100.0 * all_gbps / cap if cap > 0 else 0.0:.0f} "
                     f"host_late={self.branch['host_late']} peer_late={self.branch['peer_late']} "
                     f"issue_ms={self.host_ms.get('issue', 0.0):.1f} assign_ms={self.host_ms.get('assign', 0.0):.1f} "
                     f"classify_ms={self.ms.get('classify', 0.0):.1f}")
            self.last_bw_line = bandwidth_line(
                rank=self.rank, card="host", tokens=self.tokens, wall_ms=wall, copy_bytes=self.cold_bytes,
                copy_ms=self.ms.get("cold_h2d", 0.0), convert_ms=self.ms.get("cold_convert", 0.0),
                compute_ms=self.ms.get("cold_compute", 0.0), wait_copy_ms=self.ms.get("cold_wait", 0.0),
                resident_ms=self.ms.get("host_tier", 0.0), idle_ms=self.ms.get("collect", 0.0), extra=extra)
            self.emit_bw(self.last_bw_line)
        except Exception:  # noqa: BLE001 -- an instrument never breaks the window
            logger.exception("FORMHP-PREFILLBW: the host line could not be built")
        self.peer_bytes = 0
        return line


def prefill_clock_from_env(rank: int = 0) -> Optional[PrefillClock]:
    from flliper.srt.environ import envs

    return PrefillClock(rank=rank) if bool(envs.FLLIPER_FORMHP_PREFILLCLOCK.get()) else None


# -- §40: the grouped cold layer's batch, measured against the chunk price's fixed cold-group term (the pass's "prefill chunk" hold books it:
#    no scope of its own, which would count it twice) --------------------------------------------------------------------------------------
GROUP_LINE_EVERY = 512


def _tensor_bytes(x: Any) -> int:
    if isinstance(x, torch.Tensor):
        return int(x.numel()) * int(x.element_size())
    if isinstance(x, (list, tuple)):
        return sum(_tensor_bytes(v) for v in x)
    if isinstance(x, dict):
        return sum(_tensor_bytes(v) for v in x.values())
    return 0


#: §47: the grouped layers' measured batch bytes per window-width bucket (``(T - 1).bit_length()``): [layers seen, max bytes] -- the chunk
#: price's cold-group term takes the measurement once a bucket has seen GROUP_MIN_LAYERS grouped layers (230dt: peak 266-279 MiB against
#: the geometry bound 675 MiB, 2.4x over-booked: narrower prefill chunks than the card needed)
GROUP_MEASURED: Dict[int, List[int]] = {}
GROUP_MIN_LAYERS = 96
GROUP_MARGIN = 1.25


_GROUP_LOCK = threading.Lock()


def _group_bucket(T: int, cs: Any = None) -> int:
    """§47 bucket of a window width. Review s40 M2 / s47-s49 M3: with the cold stream, the bucket is the RING's group count -- the physical driver of the
    gather's slot cap (``ring_groups(T) x wave``, 2 .. 12 steps) -- not ``(T - 1).bit_length()``, inside which buckets 11 / 12 (T 1025 .. 4096) doubled the cap
    (factor 2 > the 1.25 margin). Without a cold stream (unit contexts) the old power-of-two bucket."""
    if cs is not None:
        try:
            return int(cs.ring_groups(int(T)))
        except Exception:  # noqa: BLE001 -- the power-of-two bucket
            pass
    return max(0, int(T) - 1).bit_length()


def group_measured_bytes(T: int, cs: Any = None) -> Optional[int]:
    """§47: the largest grouped batch measured for windows up to ``T``'s bucket (monotone in T) once ``T``'s own bucket has seen
    GROUP_MIN_LAYERS grouped layers; None before (the price keeps the geometry bound). Review s47-s49 M4: read from a snapshot under the module lock
    (a concurrent writer used to raise "dictionary changed size during iteration" into a caller's blanket ``except -> price 0``)."""
    b = _group_bucket(T, cs)
    with _GROUP_LOCK:
        snap = [(int(k), int(v[0]), int(v[1])) for k, v in list(GROUP_MEASURED.items())]
    own = next(((n, mx) for k, n, mx in snap if k == b), None)
    if own is None or own[0] < GROUP_MIN_LAYERS:
        return None
    return max(mx for k, _n, mx in snap if k <= b)


#: formhp-smallbook-1108 ROUTED BUFFERS MEASURED: per window-width bucket ``(T - 1).bit_length()`` of the ROUTED calls (below the stream-all
#: threshold): [calls seen, the last ROUTED_WINDOW calls' cold rows, their p99 (None until ROUTED_MIN_CALLS calls)]. 230v7n: the <= 64-token passes
#: staged 6.8 cold experts per PASS on average (max 352 over 48 layers, 1072 passes) while CHUNK-FIT booked the 2 x wave stream-all ring (168 MiB);
#: the routed call allocates min(wave, rows) x (1 or 2) slots.
#: Review eab5ff6e0 B2: the booking reads the p99 of a SLIDING window (a storm pass ages out), not the boot's maximum for every wider bucket;
#: B1: a bucket without its own measurement inherits from the widest measured lower bucket, scaled linearly with T (cold rows of a call grow at
#: most linearly with the rows and saturate) -- otherwise a width is booked at the geometry, never runs and is never measured (self-lock).
ROUTED_MEASURED: Dict[int, List[Any]] = {}
ROUTED_MIN_CALLS = 480   # 10 passes x 48 layers
ROUTED_WINDOW = 480
ROUTED_Q = 0.99
ROUTED_RECALC = 48       # the p99 is re-read once per 48 calls (one pass), not per call
ROUTED_MARGIN = 1.25
ROUTED_VER = [0]
#: M1: calls whose cold rows exceeded the booked rows (the soft overrun: up to geometry - booking for one call, inside the plan line)
ROUTED_OVER: Dict[str, int] = {"n": 0, "max_over": 0}


def _bucket(T: int) -> int:
    return max(0, int(T) - 1).bit_length()


def _p_quant(rows: Any) -> int:
    srt = sorted(int(r) for r in rows)
    return int(srt[min(len(srt) - 1, int(ROUTED_Q * len(srt)))])


def _routed_rows_locked(T: int) -> Optional[Tuple[float, str]]:
    """``(estimated cold rows of one routed call at width T, source)`` from the measurement (caller holds _GROUP_LOCK); None = nothing measured
    at or below T's bucket."""
    b = _bucket(T)
    own = ROUTED_MEASURED.get(b)
    if own is not None and own[2] is not None:
        return float(own[2]), f"p99 {own[2]} of last {len(own[1])}/{own[0]} calls"
    lower = [k for k, v in ROUTED_MEASURED.items() if k < b and v[2] is not None]
    if not lower:
        return None
    k = max(lower)
    pk = int(ROUTED_MEASURED[k][2])
    edge = 1 << k
    return float(pk) * float(T) / float(edge), f"inherited p99 {pk} at <= {edge} rows x {int(T)}/{edge}"


def routed_booked_rows(T: int) -> Optional[Tuple[int, str]]:
    """``(cold rows CHUNK-FIT books for one routed call at width T, source)`` = ceil(estimate x ROUTED_MARGIN); None = not measured (the price keeps
    the geometry)."""
    with _GROUP_LOCK:
        got = _routed_rows_locked(int(T))
    if got is None:
        return None
    r, src = got
    return int(-(-r * ROUTED_MARGIN // 1)), src


def _routed_note(T: int, rows: int) -> None:
    """One routed call's cold rows into its width bucket (prefill path: a dict lookup and an append per call, a sort of ROUTED_WINDOW ints once per
    ROUTED_RECALC calls); M1: a call above the booking is counted and named. Never raises."""
    try:
        b = _bucket(T)
        with _GROUP_LOCK:
            got = _routed_rows_locked(int(T))
            booked = None if got is None else int(-(-got[0] * ROUTED_MARGIN // 1))
            m = ROUTED_MEASURED.get(b)
            if m is None:
                m = ROUTED_MEASURED[b] = [0, collections.deque(maxlen=ROUTED_WINDOW), None]
            m[0] += 1
            m[1].append(int(rows))
            if m[0] >= ROUTED_MIN_CALLS and (m[2] is None or m[0] % ROUTED_RECALC == 0):
                q = _p_quant(m[1])
                if q != m[2]:
                    m[2] = q
                    ROUTED_VER[0] += 1  # the chunk price's memo key moves only when the booking can change
        if booked is not None and int(rows) > booked:
            ROUTED_OVER["n"] += 1
            over = int(rows) - booked
            ROUTED_OVER["max_over"] = max(int(ROUTED_OVER["max_over"]), over)
            if ROUTED_OVER["n"] == 1 or ROUTED_OVER["n"] % 256 == 0:
                logger.warning("FORMHP-COLDSTREAM ROUTED OVER-BOOK: a routed call at T=%d staged %d cold rows, booked %d (count=%d, max over %d rows; "
                               "soft: the call allocates up to the geometry for itself, inside the plan line -- a real OOM narrows the wave, "
                               "formhp-smallbook-1108)", int(T), int(rows), booked, ROUTED_OVER["n"], ROUTED_OVER["max_over"])
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def routed_measured_rows(T: int) -> Optional[Tuple[int, int]]:
    """Back-compat view: ``(estimated rows of one call at T rounded up, calls in T's bucket)`` or None (see ``routed_booked_rows``)."""
    with _GROUP_LOCK:
        got = _routed_rows_locked(int(T))
        own = ROUTED_MEASURED.get(_bucket(T))
    if got is None:
        return None
    return int(-(-got[0] // 1)), int(own[0]) if own is not None else 0


def _group_batch_note(cs: Any, T: int, parts: Any) -> None:
    """§40 effect: the gathered + converted batch's real bytes against ``formhp_plan.cold_group_batch_bytes(T)`` (the fixed term the chunk
    price books); one FORMHP-COLDSTREAM GROUP-BATCH line every GROUP_LINE_EVERY grouped layers (and the first). Never raises."""
    try:
        b = _tensor_bytes(parts)
        from flliper.srt import formhp_plan as _P

        # review s47-s49 H1: the price this layer was booked at is read BEFORE its own measurement enters the bucket -- afterwards the bucket max is >= b and
        # ``over_price`` was identically 0 (the detector of an under-booking was off)
        priced = int(_P.cold_group_batch_bytes(int(T)))
        with _GROUP_LOCK:
            m = GROUP_MEASURED.setdefault(_group_bucket(int(T), cs), [0, 0])  # §47: the measurement the price learns from
            m[0] += 1
            m[1] = max(int(m[1]), int(b))
        st = cs.__dict__.setdefault("_gb", {"n": 0, "peak": 0, "peak_T": 0, "over": 0})
        st["n"] += 1
        if b > priced > 0:
            st["over"] += 1
        if b > st["peak"]:
            st["peak"], st["peak_T"] = b, int(T)
        if st["n"] == 1 or st["n"] % GROUP_LINE_EVERY == 0:
            pk = int(_P.cold_group_batch_bytes(int(st["peak_T"])))
            ms = group_measured_bytes(int(st["peak_T"]), cs)
            logger.info("FORMHP-COLDSTREAM GROUP-BATCH layers=%d peak_mib=%.0f at T=%d priced_mib=%.0f price_src=%s over_price=%d (§40: the grouped "
                        "layer's gathered + converted batch, the chunk price's fixed cold-group term books it; over_price = layers above their price; "
                        "§47 price_src: geometry = the ring / lookup bound, measured = the bucket's largest batch x %.2f)", st["n"], st["peak"] / 2**20,
                        st["peak_T"], pk / 2**20, "measured" if ms else "geometry", st["over"], GROUP_MARGIN)
            st["peak"] = st["peak_T"] = st["over"] = 0
    except Exception:  # noqa: BLE001 -- an instrument
        pass
