# SPDX-License-Identifier: Apache-2.0
"""Transports for the Form B exchange (WP4 ``FormhpExchangeV2``) -- WP11b.

``FormhpExchangeV2`` is written against a duck-typed transport (see its module
docstring): ``put(dst, source_ptr, nbytes, offset)``, ``set_flag(dst, offset,
value)``, ``read_flag(offset)`` and optionally ``stage(tensor)`` /
``local_window(nbytes)``. Three providers live here:

``InProcessFabric`` / ``FabricTransport``
    Every rank's window is a CPU tensor in THIS process; a put is a slice copy.
    It is what the CPU construction test, the single-process dry construction
    (``formhp_construct.construct_in_process``) and the WP11 trace tests run
    on. It speaks exactly the ``put`` + out-of-band-flag mode of the real link.

``Bar1ExchangeTransport``
    The real link: a barlink ``Bar1Transport`` (``put(dst, source_ptr,
    nbytes, offset, stream)`` is a posted write into the destination card's BAR
    window, ``distributed/device_communicators/barlink_bar1.py:3564``). The
    exchange's landing zone is the card's BAR-mapped window (``local_window``),
    flags are 4-byte puts on the SAME stream as the payload put (ordered), and
    a flag read is a read of the local window. NOT verified on metal: it is
    written against the documented ``put`` contract and a ``Bar1Like``
    protocol so a fake can stand in; the GPU window (``formb-gpu-window``) is
    where it gets its first real bytes.

``HostStagedExchangeTransport`` (WP11c)
    The fallback that needs no BAR1: every rank's window is a slice of ONE
    shared-memory file (tmpfs, one stride per rank), pinned with
    cudaHostRegister; a put is an async copy on a dedicated stream into the
    destination's slice (a plain memcpy for a CPU payload), the flag follows
    on the same stream (ordered). It is used automatically when barlink is
    unavailable or fails its self-check (``select_exchange_link``).

``RoutedExchangeTransport`` / ``select_exchange_link``
    The exchange is ASYMMETRIC on this rig (measured 25.10.): host -> peer can ride the 3080's BAR1 landing zone
    (``barlink_user_region.open_directed_region``, only the host -> peer edges), peer -> host cannot (the 5090 has no
    static BAR1 window) and stays host-staged. ``select_exchange_link`` builds the host-staged windows first, tries
    to upgrade host -> peer, decides per direction by group vote, logs one ``FORMHP-TRANSPORT`` line, and never
    refuses because barlink is missing or fails.

``make_exchange_transport``
    One resolver, one named refusal per unavailable kind. ``cuda_p2p`` is
    refused by name: the 25.10. GPU window measured ``cudaDeviceCanAccessPeer``
    False for all six card pairs and host-staged ``copy_`` (~260 us per 2.64
    MiB), and cross-process it would need CUDA IPC handles of the peers'
    windows. The real link is barlink BAR1 ``put``.
"""

from __future__ import annotations

import ctypes
import logging
import os
import threading
import time
import uuid
import warnings
import weakref
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Protocol, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

__all__ = [
    "FormhpTransportUnavailable",
    "InProcessFabric",
    "FabricTransport",
    "Bar1Like",
    "Bar1ExchangeTransport",
    "make_exchange_transport",
    "TRANSPORT_KINDS",
    "WindowLayout",
    "window_layout",
    "check_pattern",
    "Rendezvous",
    "GroupRendezvous",
    "FormhpBootGatherTimeout",
    "bounded_gather_object",
    "ThreadRendezvous",
    "SharedWindows",
    "open_shared_windows",
    "HostStagedExchangeTransport",
    "RoutedExchangeTransport",
    "TO_HOST_BAR1_BLOCKER",
    "ExchangeLink",
    "select_exchange_link",
    "requested_transport_mode",
    "TRANSPORT_MODES",
    "ENV_TRANSPORT",
    "ENV_SHM_DIR",
    "ENV_BAR1_FENCE",
]

from flliper.srt.layers.moe.formhp_exchange import SEQ_MODULUS  # noqa: E402,F401 -- the exchange's sequence modulus: one definition (einecode S2 C2)
TRANSPORT_KINDS = ("fabric", "bar1", "host_staged", "cuda_p2p")
TRANSPORT_MODES = ("auto", "bar1", "host_staged")
ENV_TRANSPORT = "FLLIPER_FORMHP_TRANSPORT"      # auto (default) | bar1 | host_staged
ENV_SHM_DIR = "FLLIPER_FORMHP_SHM_DIR"          # where the host-staged windows file lives (default /dev/shm)
ENV_BAR1_FENCE = "FLLIPER_FORMHP_BAR1_FENCE"    # 1 (default): read-back fence between a payload put and its flag put
CHECK_SLOT_BYTES = 64 * 1024                    # per-source slot of the bring-up byte check (both transports)
HOST_STAGED_ALIGN = 2 * 1024 * 1024             # stride alignment of the shared file (huge-page friendly)
FENCE_RING = 256


class FormhpTransportUnavailable(RuntimeError):
    """The requested exchange transport cannot be built here -- by name."""


# ---------------------------------------------------------------------------
# In-process fabric (CPU)
# ---------------------------------------------------------------------------
class InProcessFabric:
    """The wires between the in-process ranks: each rank registers its landing
    window; ``puts`` records ``(src, dst, offset, nbytes)`` for tests."""

    def __init__(self) -> None:
        self.windows: Dict[int, torch.Tensor] = {}
        self.puts: list = []
        self._lock = threading.Lock()

    def register(self, rank: int, window: torch.Tensor) -> None:
        self.windows[rank] = window


class SendRoute(NamedTuple):
    """nemochonk-1224 (FORMHP-SEND-WINDOW): what a caller has to know that queues whole requests to a rank itself -- payload, fence and flag on one stream, by copies or kernels of this card."""
    base: int               # the rank's window as this process's card (without one: this process) addresses it
    stream: Any             # the stream everything to this rank leaves on, None = the caller's own
    fence: bool             # a word of the window has to be read back between a payload and its flag
    sent: Any = None        # called with the number of requests queued (None = the route keeps no books)
    host_word: bool = False  # the arrive words are registered host memory: the stream writes them, as :meth:`HostStagedExchangeTransport.set_flag` has it


class FabricTransport:
    """``exchange_mode`` "put": posted put + out-of-band 4-byte flag write.

    Hands out its own window through ``local_window`` and registers it on the
    fabric, so building a ``FormhpExchangeV2`` over it is the whole wiring."""

    ordered_puts = True

    def __init__(self, fabric: InProcessFabric, rank: int):
        self.fabric = fabric
        self.rank = rank
        self._pending: Optional[torch.Tensor] = None

    def local_window(self, nbytes: int) -> torch.Tensor:
        w = torch.zeros(nbytes, dtype=torch.uint8)
        self.fabric.register(self.rank, w)
        return w

    def stage(self, tensor: torch.Tensor) -> None:
        self._pending = tensor

    def put(self, dst: int, source_ptr: int, nbytes: int, offset: int = 0) -> None:
        payload = self._pending
        if payload is None or source_ptr != payload.data_ptr() or nbytes != payload.numel():
            raise RuntimeError("FabricTransport.put: the pointer is not the staged payload (call stage first)")
        window = self.fabric.windows[dst]
        window[offset: offset + nbytes] = payload
        with self.fabric._lock:
            self.fabric.puts.append((self.rank, dst, offset, nbytes))

    def set_flag(self, dst: int, offset: int, value: int) -> None:
        self.fabric.windows[dst][offset: offset + 4].view(torch.uint32).fill_(value % SEQ_MODULUS)

    def flag_word(self, dst: int, offset: int) -> Optional[Tuple[int, bool]]:
        """formhp-se5-1108: the flag in ``dst``'s in-process window (host memory) for the device collect's CPU path (tests)."""
        w = self.fabric.windows.get(dst)
        if w is None or int(offset) % 4:
            return None
        return int(w.data_ptr()) + int(offset), False

    def send_route(self, dst: int) -> Optional[SendRoute]:
        w = self.fabric.windows.get(dst)
        return None if w is None else SendRoute(int(w.data_ptr()), None, False)

    def get(self, src: int, offset: int, out: torch.Tensor, stream: Optional[int] = None) -> None:
        """formhp-pfbal-1026 (R1): read ``out.nbytes`` from rank ``src``'s window at ``offset`` (the pull of a peer partial)."""
        flat = out.view(torch.uint8).reshape(-1)
        flat.copy_(self.fabric.windows[src][offset: offset + flat.numel()])

    def read_flag(self, offset: int) -> int:
        return int(self.fabric.windows[self.rank][offset: offset + 4].view(torch.uint32).item())


# ---------------------------------------------------------------------------
# barlink BAR1 (the real link)
# ---------------------------------------------------------------------------
class Bar1Like(Protocol):
    """What the adapter needs of ``Bar1Transport`` (barlink_bar1.py)."""

    def put(self, dst: int, source_ptr: int, nbytes: int, offset: int = 0, stream: Optional[int] = None) -> None: ...


def flag_word_on() -> bool:
    """qwen-1224 (FORMHP-FLAG-WORD, ``FLLIPER_FORMHP_FLAG_WORD``): a flag that has no payload in front of it is written by the stream itself (``cuStreamWriteValue32``, formhp_pfcpp.stream_write_u32), not copied.

    WHY. "Your rows are read" is such a flag: 4 bytes a sub-chunk, on the partner card's compute stream. As a copy it takes its turn at the engine that carries everything out of the card, and there the
    answer to the sub-chunk before is on its way: 10 MB, 0.42 ms at the least. The stream on which the next sub-chunk is computed stood behind it. Eleven marked passes of 16 384 rows on the Qwen:
    0.51 ms between two sub-chunks of a 3080 although the next rows had been there for milliseconds, and the next one began 0.02 ms around the end of that copy; 170 to 200 ms a pass in which the card
    computed nothing, in the layers where the 5090 waits for it. FORMHP-PFSEND-ASIDE had given the answer a stream of its own for just this.

    WHY IT IS NOT TOO EARLY. Behind this flag the 5090 may write the next rows over the ones that were read. It stands on the stream that copied them out of the window, behind that copy. CUDA streams are
    in-order streams, "an operation in a stream cannot leap-frog other operations" and a copy "will always complete before the next operation" (CUDA programming guide 2.5.5); in front of the write itself
    ``cuStreamWriteValue32`` "will provide a memory fence ... similar semantics to __threadfence_system() but is scoped to the stream" (cuda.h, CUstreamWriteValue_flags; the default flag 0 is the one used).
    The address is that of memory registered with the driver (the 5090's window, IO memory), "obtained with cuMemHostGetDevicePointer()", which the call allows; managed memory it does not."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_FLAG_WORD.get())
    except Exception:  # noqa: BLE001 -- a bare unit context: the default
        return True


def _own_bar1_file(device: Any) -> str:
    """The BAR1 of this process's own card as a file (the one the others map to write into it)."""
    from flliper.srt.distributed.device_communicators.barlink_matrix import bdf_of_card

    return f"/sys/bus/pci/devices/{bdf_of_card(torch.device(device))}/resource1_wc"


class Bar1ExchangeTransport:
    """Exchange transport over a barlink BAR1 ``put``.

    ``recv_window(nbytes)`` returns the local uint8 tensor that IS this card's
    BAR-mapped landing window (what the peers' puts land in; the barlink setup
    owns the mapping). Everything the exchange writes remotely goes through
    ``put`` on ONE stream, so a flag put cannot overtake its payload put (posted
    writes are ordered per direction; ``ordered_puts``). ``read_flag`` reads the
    local window -- on a CUDA window that is a small D2H read, acceptable for the
    protocol-level exchange (the spin kernels of WP15 replace the Python spin).
    """

    ordered_puts = True

    def __init__(self, bar1: Bar1Like, rank: int, recv_window: Callable[[int], torch.Tensor],
                 device: Optional[torch.device] = None, stream: Optional[int] = None,
                 put_fn: Optional[Callable[..., None]] = None,
                 fence_fn: Optional[Callable[[int, Optional[int]], None]] = None):
        self.bar1 = bar1
        self.rank = rank
        self._recv_window = recv_window
        self.device = device
        self.stream = stream
        # WP11c: the user-region put (``bar1.put_user`` bound to the region) replaces the payload-region ``put``,
        # which would land in the collectives' slots. ``fence_fn(dst, stream)`` is the read-back fence.
        self._put = put_fn if put_fn is not None else bar1.put
        self._fence = fence_fn
        self._fence_dirty: Dict[int, bool] = {}
        self._window: Optional[torch.Tensor] = None
        self._pending: Optional[torch.Tensor] = None
        self._flag_words: Dict[int, torch.Tensor] = {}
        #: FORMHP-FLAG-VIEW: (offset, bytes) of THIS rank's window in its own card's BAR1, as the rank that writes into it has mapped it (:func:`select_exchange_link`); None = nobody said
        self.own_at: Optional[Tuple[int, int]] = None
        self._view: Any = None

    def host_view(self, nbytes: int) -> Optional[torch.Tensor]:
        """FORMHP-FLAG-VIEW: the first ``nbytes`` of this rank's own window as its PROCESSOR reads them, a CPU uint8 tensor over the card's BAR1 (read only) -- the words the others write and
        this rank's thread waits for, without the card's copy engine (formhp_v100_peer.OwnWindow has the same view of a V100's window). None = nobody said where the window lies. Raises where it
        cannot be mapped. The bytes are not cached: a look is one read over the bus, so it is for words, never for rows."""
        if self.own_at is None or self.device is None:
            return None
        offset, length = self.own_at
        if int(nbytes) > int(length):
            raise FormhpTransportUnavailable(f"{int(nbytes)} bytes of the window asked, {int(length)} lie in one piece in the card's BAR1")
        import mmap

        import numpy as np

        lead = int(offset) % mmap.PAGESIZE
        fd = os.open(_own_bar1_file(self.device), os.O_RDONLY | os.O_SYNC)
        try:
            mm = mmap.mmap(fd, int(nbytes) + lead, mmap.MAP_SHARED, mmap.PROT_READ, offset=int(offset) - lead)
        finally:
            os.close(fd)
        view = np.frombuffer(mm, dtype=np.uint8, count=int(nbytes), offset=lead)
        self._view = (mm, view)                                     # the mapping lives as long as the transport
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                        # "not writable": it must not be written
            return torch.from_numpy(view)

    @classmethod
    def from_region(cls, region: Any, rank: int, *, device: Optional[torch.device] = None,
                    stream: Optional[int] = None, fence: bool = True) -> "Bar1ExchangeTransport":
        """The real wiring: a ``barlink_user_region.DirectedRegion`` (``put`` / ``fence`` / ``tensor``). A rank that
        owns no landing region (the host: its inbox is host memory) never calls ``local_window`` on this object."""
        return cls(region, rank, lambda n: region.tensor[:n], device=device, stream=stream, put_fn=region.put,
                   fence_fn=region.fence if fence else None)

    def local_window(self, nbytes: int) -> torch.Tensor:
        w = self._recv_window(nbytes)
        if w.dtype != torch.uint8 or w.numel() < nbytes:
            raise FormhpTransportUnavailable(
                f"the BAR1 receive window is {w.dtype} x {w.numel()} but the exchange needs uint8 x {nbytes}: "
                "raise --barlink-bar1-window-mib (risk R8: the 3080 window is 256 MiB)"
            )
        self._window = w
        return w

    def stage(self, tensor: torch.Tensor) -> None:
        self._pending = tensor

    def _dev_src(self, t: torch.Tensor) -> torch.Tensor:
        if self.device is not None and t.device != self.device:
            t = t.to(self.device, non_blocking=True)
        return t.contiguous()

    def put(self, dst: int, source_ptr: int, nbytes: int, offset: int = 0) -> None:
        payload = self._pending
        if payload is None or payload.numel() != nbytes:
            raise RuntimeError("Bar1ExchangeTransport.put: stage the payload first")
        src = self._dev_src(payload)
        self._keep = src  # the posted write reads it asynchronously: keep it alive until the next put
        self._put(dst, src.data_ptr(), nbytes, offset, self.stream)
        self._fence_dirty[dst] = True

    # -- formhp-pfcpp-1026 etappe 4: the request put and the flag in C++ (formhp_pfcpp.put), same copies, same order, same stream --
    def _pf_target(self, dst: int):
        """``(kind, region mapping, stream, device index)`` when the C++ put can serve ``dst``, else None (the Python path)."""
        from flliper.srt.layers.moe import formhp_pfcpp

        if not formhp_pfcpp.enabled():
            return None
        region = self.bar1
        if getattr(region, "closed", False):
            return None
        # formhp-pfglue2-1028: the destination's static part (kind, mapping, device) once per peer; only the stream is per call
        cache = getattr(self, "_pf_dst", None)
        if cache is None:
            cache = self._pf_dst = {}
        st = cache.get(dst)
        peers_map = getattr(region, "peers", None)
        if st is not None and st[4] is not peers_map:
            st = None  # the region re-bound its peers (close / re-open): resolve again
        if st is None:
            dev = torch.device(self.device) if self.device is not None else None
            sim = bool(getattr(self, "pf_sim", False))  # tests: a fake region over host memory, the CPU build
            if not sim and (dev is None or dev.type != "cuda"):
                return None
            z = getattr(region, "peers", {}).get(dst)
            if z is None or getattr(region, "fence_word", None) is None:
                return None
            st = cache[dst] = (("cpu", z, None, -1, peers_map) if sim
                               else ("cuda", z, dev, dev.index if dev.index is not None else -1, peers_map))
        kind, z, dev, idx, _pm = st
        if kind == "cpu":
            return "cpu", region, z, None, -1
        stream = self.stream if self.stream is not None else torch.cuda.current_stream(dev).cuda_stream
        return "cuda", region, z, stream, idx

    #: formhp-pfglue-1028: put_parts takes ``flag=(offset, value)`` -- the arrival flag in the same C++ call
    put_parts_flag = True

    def put_parts(self, dst: int, offset: int, header: Tuple[int, ...], parts: Sequence[torch.Tensor],
                  flag: Optional[Tuple[int, int]] = None) -> bool:
        """The payload ``[header u32 x4 | parts...]`` into ``dst``'s region at ``offset`` -- the copies of the Python ``_pack`` + ``put``
        without the concatenation (each part straight from its tensor). False = not served here (the caller packs + puts).
        formhp-pfglue-1028: ``flag=(offset, value)`` appends the read-back fence and the flag to the SAME call -- exactly what
        :meth:`set_flag` issues after a payload put (fence because the payload made the region dirty, then the flag), one ctypes
        round trip (and one GIL re-entry) instead of two."""
        tgt = self._pf_target(dst)
        if tgt is None:
            return False
        kind, region, z, stream, idx = tgt
        dev = torch.device(self.device) if self.device is not None else None
        if any((not t.is_contiguous()) or (kind == "cuda" and t.device != dev) for t in parts):
            return False
        nbytes = 16 + sum(int(t.numel()) * int(t.element_size()) for t in parts)
        sizes = getattr(region, "sizes", None)
        if sizes is not None and (offset < 0 or offset + nbytes > int(sizes[dst])):
            return False  # the Python put names the overrun
        from flliper.srt.layers.moe import formhp_pfcpp

        fkw = {}
        if flag is not None:
            fence = self._fence is not None
            fkw = dict(fence_src=int(z.dev_ptr) if fence else 0, fence_dst=int(region.fence_word.data_ptr()) if fence else 0,
                       flag_dst=int(z.dev_ptr) + int(flag[0]), flag_value=int(flag[1]))
        ok = formhp_pfcpp.put(kind, dst=int(z.dev_ptr) + int(offset), header=header,
                              parts=[(int(t.data_ptr()), int(t.numel()) * int(t.element_size())) for t in parts],
                              stream=stream, cuda_device=idx, **fkw)
        if ok:
            self._keep = tuple(parts)  # the posted write reads them asynchronously: alive until the next put
            self._fence_dirty[dst] = flag is None  # a fused flag was fenced behind its payload
        return ok

    def flag_word(self, dst: int, offset: int) -> Optional[Tuple[int, bool]]:
        """formhp-se5-1108: the peer's flag as a device pointer of this card (the same ``z.dev_ptr + offset`` the C++ put writes), or None."""
        tgt = self._pf_target(dst)
        if tgt is None or tgt[0] != "cuda":
            return None
        z = tgt[2]
        dp = int(getattr(z, "dev_ptr", 0) or 0)
        return (dp + int(offset), True) if dp and int(offset) % 4 == 0 else None

    def send_route(self, dst: int) -> Optional[SendRoute]:
        """The very addresses, stream and fence of :meth:`put_parts` with a flag. None = this route has no C++ put here."""
        tgt = self._pf_target(dst)
        dp = int(getattr(tgt[2], "dev_ptr", 0) or 0) if tgt is not None and tgt[0] == "cuda" else 0
        return SendRoute(dp, self.stream, self._fence is not None) if dp else None      # (_fence_dirty stays what it is: a fence somebody else still owes)

    def set_flag(self, dst: int, offset: int, value: int) -> None:
        tgt = self._pf_target(dst)
        if tgt is not None:
            kind, region, z, stream, idx = tgt
            fence = self._fence is not None and bool(self._fence_dirty.get(dst))
            from flliper.srt.layers.moe import formhp_pfcpp

            if not fence and flag_word_on() and formhp_pfcpp.stream_write_u32(int(z.dev_ptr) + int(offset), value, stream, device=kind == "cuda", kind=kind, cuda_device=idx) is not None:
                return      # (no payload of this card in front of it that a flag could overtake)
            if formhp_pfcpp.put(kind, dst=0, fence_src=int(z.dev_ptr) if fence else 0,
                                fence_dst=int(region.fence_word.data_ptr()) if fence else 0,
                                flag_dst=int(z.dev_ptr) + int(offset), flag_value=value, stream=stream, cuda_device=idx):
                if fence:
                    self._fence_dirty[dst] = False
                return
        if self._fence is not None and self._fence_dirty.get(dst):
            self._fence(dst, self.stream)       # non-posted read behind the payload put, ahead of the flag put
            self._fence_dirty[dst] = False
        self._flag_i = (getattr(self, "_flag_i", -1) + 1) % 64     # ring of 64 live words (was len()%64: stuck at slot 0)
        v = value % SEQ_MODULUS
        if self.device is not None and torch.device(self.device).type == "cuda":
            # formhp-peersync-1026: a device ring written by fill_ (one tiny kernel, no host sync) instead of a pageable CPU
            # tensor copied to the card per flag -- that H2D blocked the peer's per-layer path twice per layer.
            ring = getattr(self, "_flag_ring", None)
            if ring is None:
                ring = self._flag_ring = torch.zeros((64, 1), dtype=torch.int32, device=self.device)
            w = ring[self._flag_i]
            w.fill_(v - SEQ_MODULUS if v >= SEQ_MODULUS // 2 else v)
            word = w.view(torch.uint8)
        else:
            word = self._dev_src(torch.tensor([v], dtype=torch.uint32).view(torch.uint8))
            self._flag_words[self._flag_i] = word
        self._put(dst, word.data_ptr(), 4, offset, self.stream)

    def read_flag(self, offset: int) -> int:
        if self._window is None:
            raise RuntimeError("read_flag before local_window")
        return int(self._window[offset: offset + 4].view(torch.uint32).item())

    def get(self, src: int, offset: int, out: torch.Tensor, stream: Optional[int] = None) -> None:
        """formhp-pfbal-1026 (R1): READ ``out.nbytes`` from rank ``src``'s landing region at ``offset`` through this rank's
        aperture mapping into ``out`` (on this card), on ``stream`` (default: the current one). The host pulls a 3080's
        partial this way: the copy crosses the switch 3080 -> 5090 and never the host uplink."""
        g = getattr(self.bar1, "get", None)
        if g is None:
            raise FormhpTransportUnavailable("the BAR1 region has no read path (get): to_host stays host_staged")
        n = int(out.numel()) * int(out.element_size())
        if stream is None and out.is_cuda:
            stream = torch.cuda.current_stream(out.device).cuda_stream
        g(src, offset, out.data_ptr(), n, stream)

    def get_ptr(self, src: int, offset: int, nbytes: int) -> int:
        """formhp-prefill2-1027 FORMHP-PFPULL: the device pointer of ``nbytes`` at ``offset`` of rank ``src``'s window as THIS
        card addresses it (the BAR1 aperture registered as IO memory) -- for a kernel that LOADS the peer's bytes directly."""
        f = getattr(self.bar1, "peer_ptr", None)
        if f is None:
            raise FormhpTransportUnavailable("the BAR1 region has no device pointer read path (peer_ptr)")
        return int(f(src, offset, nbytes))

    def graph_window_ptr(self, dst: int) -> int:
        """formhp-v-1025: the device-visible base of ``dst``'s window in THIS process (the BAR1 mapping the region's ``put``
        copies into), for the captured exchange kernels that store into it directly."""
        peers = getattr(self.bar1, "peers", None)
        z = peers.get(dst) if isinstance(peers, dict) else None
        if z is None or not hasattr(z, "dev_ptr"):
            raise FormhpTransportUnavailable(
                f"Bar1ExchangeTransport has no mapped window of rank {dst} (region peers: "
                f"{sorted(peers) if isinstance(peers, dict) else 'none'}): the captured put kernel cannot write it")
        return int(z.dev_ptr)


# ---------------------------------------------------------------------------
# Window layout math (pure) and the bring-up byte check pattern
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class WindowLayout:
    """One landing window per rank inside the shared host file: ``world`` strides, each ``stride`` bytes
    (``window_bytes`` rounded up to ``align``), rank r at ``r * stride``."""

    world: int
    window_bytes: int
    stride: int
    total: int

    def offset(self, rank: int) -> int:
        if not 0 <= rank < self.world:
            raise FormhpTransportUnavailable(f"rank {rank} is outside the {self.world}-rank window layout")
        return rank * self.stride

    def span(self, rank: int, offset: int, nbytes: int) -> Tuple[int, int]:
        """Absolute ``(start, end)`` of ``[offset, offset + nbytes)`` inside rank's window; refuses an overrun
        (a put that crosses into the next rank's window would corrupt it silently)."""
        if offset < 0 or nbytes < 0 or offset + nbytes > self.window_bytes:
            raise FormhpTransportUnavailable(
                f"put of {nbytes} bytes at offset {offset} overruns the {self.window_bytes}-byte window of rank {rank}")
        base = self.offset(rank)
        return base + offset, base + offset + nbytes


def window_layout(window_bytes: int, world: int, align: int = HOST_STAGED_ALIGN) -> WindowLayout:
    if world < 2:
        raise FormhpTransportUnavailable(f"an exchange needs at least two ranks, got {world}")
    if align <= 0 or align & (align - 1):
        raise FormhpTransportUnavailable(f"window alignment {align} is not a power of two")
    if window_bytes < world * CHECK_SLOT_BYTES:
        raise FormhpTransportUnavailable(
            f"window of {window_bytes} bytes is below the bring-up check area ({world} x {CHECK_SLOT_BYTES})")
    stride = (int(window_bytes) + align - 1) // align * align
    return WindowLayout(world=int(world), window_bytes=int(window_bytes), stride=stride, total=stride * int(world))


def check_pattern(src: int, dst: int, nbytes: int = CHECK_SLOT_BYTES) -> torch.Tensor:
    """Deterministic bring-up pattern rank ``src`` writes into rank ``dst``'s window (same function as the
    barlink user region's check: ``barlink_bar1.user_region_check_pattern``). Differs per directed pair."""
    i = torch.arange(nbytes, dtype=torch.int64)
    return ((i * 31 + src * 7 + dst * 13 + 1) % 251).to(torch.uint8)


# ---------------------------------------------------------------------------
# Rendezvous: the little the selection needs of a process group
# ---------------------------------------------------------------------------
class Rendezvous(Protocol):
    rank: int
    world: int

    def gather(self, obj: Any) -> List[Any]: ...

    def barrier(self) -> None: ...


#: formhp-legacy-1026: the deadline of ONE Form B boot-time gather (plan totals, transport vote, swap mailbox, construct
#: agreement, detach agreement). These were plain ``all_gather_object`` calls on the gloo group: unbounded, so a rank
#: parked elsewhere turned the boot into a SILENT wedge (formb13: the host sat in a paired gloo reduce for 7 minutes and
#: logged nothing). Generous on purpose: a peer that finished its eager build waits here while the host captures its
#: graphs and builds HiCache (20 minutes on an empty kernel cache, more on a slower processor); the point is a NAMED end, not a
#: tight one. No longer than the gloo group's own two hours (distributed/parallel_state.GroupCoordinator).
FORMHP_BOOT_GATHER_DEADLINE_S = 7200.0
_GATHER_POLL_S = 0.005


class FormhpBootGatherTimeout(RuntimeError):
    """A Form B boot-time gather did not complete within its deadline (a rank is parked in another collective)."""


def _wait_work(work: Any, label: str, deadline_s: float, *, clock=None, sleep=None) -> None:
    import time as _time

    clock = clock or _time.monotonic
    sleep = sleep or _time.sleep
    if work is None:
        return
    t0 = clock()
    nap = _GATHER_POLL_S
    while not work.is_completed():
        waited = clock() - t0
        if waited >= deadline_s:
            raise FormhpBootGatherTimeout(
                f"FORMHP-BOOT-GATHER '{label}' made no progress for {waited:.0f}s (deadline {deadline_s:.0f}s): another "
                "rank is parked in a different collective (an unpaired boot collective -- compare the last line of every "
                "rank) or is dead")
        sleep(nap)
        nap = min(nap * 2, 0.25)
    work.wait()


def bounded_gather_object(group: Any, obj: Any, label: str, *, deadline_s: Optional[float] = None) -> List[Any]:
    """``group.all_gather_object(obj)`` with a deadline (formhp-legacy-1026). Same result list, same rank order.

    Two async ``all_gather`` on the coordinator's gloo ``cpu_group`` (the pickled sizes, then the padded payloads),
    each polled against ``deadline_s``; a world of one (or no initialised process group / no cpu group) takes the
    coordinator's own path, which is collective-free there."""
    import pickle

    import torch.distributed as dist

    world = int(getattr(group, "world_size", 1) or 1)
    cpu = getattr(group, "cpu_group", None)
    if world <= 1 or cpu is None or not (dist.is_available() and dist.is_initialized()):
        return list(group.all_gather_object(obj))
    limit = float(FORMHP_BOOT_GATHER_DEADLINE_S if deadline_s is None else deadline_s)
    payload = pickle.dumps(obj)
    n = torch.tensor([len(payload)], dtype=torch.int64)
    sizes = [torch.zeros(1, dtype=torch.int64) for _ in range(world)]
    _wait_work(dist.all_gather(sizes, n, group=cpu, async_op=True), f"{label} (sizes)", limit)
    lens = [int(t.item()) for t in sizes]
    width = max(lens)
    buf = torch.zeros(width, dtype=torch.uint8)
    buf[: len(payload)] = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
    outs = [torch.empty(width, dtype=torch.uint8) for _ in range(world)]
    _wait_work(dist.all_gather(outs, buf, group=cpu, async_op=True), f"{label} (payload)", limit)
    return [pickle.loads(outs[i][: lens[i]].numpy().tobytes()) for i in range(world)]


class GroupRendezvous:
    """Production adapter over the TP ``GroupCoordinator`` (``rank_in_group``, ``world_size``,
    ``all_gather_object``): the same boot-time collective the plan and the boot agreement already use, BOUNDED
    (``bounded_gather_object``, formhp-legacy-1026) so an unpaired boot collective ends by name, not in silence."""

    def __init__(self, group: Any, label: str = "formhp rendezvous"):
        self.group = group
        self.rank = int(group.rank_in_group)
        self.world = int(group.world_size)
        self.label = str(label)

    def gather(self, obj: Any) -> List[Any]:
        return bounded_gather_object(self.group, obj, self.label)

    def barrier(self) -> None:
        self.gather(None)


class ThreadRendezvous:
    """N ranks as N threads of one process (CPU tests). ``ThreadRendezvous.make(n)`` -> n views."""

    class _Shared:
        def __init__(self, world: int):
            self.world = world
            self.bar = threading.Barrier(world, timeout=60.0)
            self.slots: List[Any] = [None] * world

    def __init__(self, shared: "ThreadRendezvous._Shared", rank: int):
        self._s = shared
        self.rank = rank
        self.world = shared.world

    @classmethod
    def make(cls, world: int) -> List["ThreadRendezvous"]:
        sh = cls._Shared(world)
        return [cls(sh, r) for r in range(world)]

    def gather(self, obj: Any) -> List[Any]:
        self._s.slots[self.rank] = obj
        self._s.bar.wait()
        out = list(self._s.slots)
        self._s.bar.wait()
        return out

    def barrier(self) -> None:
        self._s.bar.wait()


# ---------------------------------------------------------------------------
# Host-staged windows: one shared tmpfs file, pinned
# ---------------------------------------------------------------------------
_CUDART: Any = False  # False = not tried, None = unavailable


def _cudart() -> Any:
    global _CUDART
    if _CUDART is False:
        _CUDART = None
        for name in ("libcudart.so", "libcudart.so.12", "libcudart.so.13"):
            try:
                _CUDART = ctypes.CDLL(name)
                break
            except OSError:
                continue
    return _CUDART


def _memcpy_async(dst_ptr: int, src_ptr: int, nbytes: int, stream_handle: int) -> bool:
    """cudaMemcpyAsync (kind Default) through libcudart; False when it is unavailable or failed (the caller then
    falls back to the synchronous torch copy)."""
    rt = _cudart()
    if rt is None:
        return False
    rc = rt.cudaMemcpyAsync(ctypes.c_void_p(dst_ptr), ctypes.c_void_p(src_ptr), ctypes.c_size_t(nbytes),
                            ctypes.c_int(4), ctypes.c_void_p(stream_handle))
    return rc == 0


# ---------------------------------------------------------------------------
# cudaHostRegister, idempotent and error-clean (formhp-v2-1026)
# ---------------------------------------------------------------------------
CUDA_ERR_HOST_MEMORY_ALREADY_REGISTERED = 712
#: cudaHostRegisterPortable (1) | cudaHostRegisterMapped (2): the captured kernels dereference the registered range from the device (UVA: the
#: host address IS the device address of a mapped registration; stated, not assumed to be implied)
HOST_REGISTER_FLAGS = 3
_REGISTERED: Dict[int, int] = {}  # data_ptr -> nbytes of the ranges THIS process registered and has not unregistered
_REGISTER_LOCK = threading.Lock()


def _drain_cuda_last_error() -> None:
    """A failed ``cudaHostRegister`` leaves its code as the thread's *last error*; torch's next kernel launch check (``cudaGetLastError``)
    then raises it from an unrelated call (GPU smoke 26.10.: ``torch.zeros`` died with 'part or all of the requested memory range is
    already mapped', 712, one line after a register that had merely reported a non-zero code). Consume it here, through whichever libcudart
    torch itself uses: ``cudaGetLastError`` when torch's binding has it, else one tiny launch whose check reads and clears it."""
    # formhp-va208-1026: every loaded libcudart (torch's binding has no cudaGetLastError, and a ctypes caller may have
    # reached another instance than torch's -- formb65); the old one-launch fallback only if no runtime is visible
    try:
        from flliper.srt.utils.cuda_tolerated import clear_last_error, loaded_runtimes

        rts = loaded_runtimes()
        if rts:
            clear_last_error(rts)
            return
    except Exception:  # noqa: BLE001
        pass
    try:
        torch.zeros(1, device="cuda")
    except Exception:  # noqa: BLE001 -- this IS the pending error being consumed
        pass


def is_registered_range(ptr: int, nbytes: int) -> bool:
    """formhp-peerzc-1031: whether THIS process registered exactly ``[ptr, ptr + nbytes)`` through :func:`register_host_range` (and has not
    unregistered it). A second registration of the same range (the cold stream's pin after the zero-copy assist's) is then a no-op, never
    a tolerated 712."""
    with _REGISTER_LOCK:
        return _REGISTERED.get(int(ptr)) == int(nbytes)


def register_host_range(ptr: int, nbytes: int, *, cudart: Any = None, drain: Optional[Callable[[], None]] = None) -> bool:
    """Page-lock ``[ptr, ptr + nbytes)`` (``cudaHostRegister``, Portable). IDEMPOTENT and error-clean; True = the range is pinned.

    * the same range already registered by this process -> True, no second call (one world per process in production; a test / smoke
      that builds several worlds reuses the registration);
    * ``cudaErrorHostMemoryAlreadyRegistered`` (a stale registration of a mapping that was freed without ``cudaHostUnregister`` and whose
      virtual address was handed out again) -> unregister the old range and register once more; if that fails the range stays unpinned;
    * any other non-zero code -> False (unpinned still works, synchronous copies);
    * after a failure the CUDA last-error is consumed (:func:`_drain_cuda_last_error`), so it cannot surface in a later torch call."""
    drain = drain or _drain_cuda_last_error
    ptr, nbytes = int(ptr), int(nbytes)
    with _REGISTER_LOCK:
        if _REGISTERED.get(ptr) == nbytes:
            return True
        try:
            rt = cudart if cudart is not None else torch.cuda.cudart()
            rc = _code(rt.cudaHostRegister(ptr, nbytes, HOST_REGISTER_FLAGS))
            if rc == CUDA_ERR_HOST_MEMORY_ALREADY_REGISTERED:
                drain()
                if _code(rt.cudaHostUnregister(ptr)) == 0:
                    rc = _code(rt.cudaHostRegister(ptr, nbytes, HOST_REGISTER_FLAGS))
        except Exception:  # noqa: BLE001 -- unpinned still works
            rc = -1
        if rc == 0:
            _REGISTERED[ptr] = nbytes
            return True
        # formhp-va208-1026: a tolerated failure is NAMED (and cleared by drain), not only reported as pinned=False; p2p-rest-1228: as an error, with what this card has registered
        from flliper.srt.formhp_registered import refused

        refused(ptr, nbytes, rc, f"CUDA-ERR-TOLERATED cudaHostRegister({ptr:#x}, {nbytes} B) -> {rc}; the range stays unpinned (pageable copies)")
        drain()
        return False


def unregister_host_range(ptr: int, *, cudart: Any = None) -> None:
    """Undo :func:`register_host_range` (a no-op for a range this process did not register); teardown never raises."""
    ptr = int(ptr)
    with _REGISTER_LOCK:
        if ptr not in _REGISTERED:
            return
        del _REGISTERED[ptr]
        try:
            rc = _code((cudart if cudart is not None else torch.cuda.cudart()).cudaHostUnregister(ptr))
        except Exception:  # noqa: BLE001 -- no runtime any more (teardown)
            return
        if rc:
            # formhp-va208-1026: named and cleared, never left for torch's next launch check
            logger.warning("CUDA-ERR-TOLERATED cudaHostUnregister(%#x) -> %d; the caller must keep the mapping", ptr, rc)
            _drain_cuda_last_error()


def _code(rc: Any) -> int:
    return int(getattr(rc, "value", rc))


class SharedWindows:
    """The mapped file: ``tensor`` is the whole file as uint8 (``torch.from_file(shared=True)`` = MAP_SHARED, so
    every process that maps the same path sees the same bytes); ``pinned`` says whether cudaHostRegister took it."""

    def __init__(self, layout: WindowLayout, tensor: torch.Tensor, pinned: bool, path: str):
        self.layout, self.tensor, self.pinned, self.path = layout, tensor, pinned, path
        # formhp-208fix-1027: the window file is MAP_SHARED (torch.from_file) and cudaHostRegister'ed. If this object is ever
        # dropped without close(), torch's storage munmaps the range while the CUDA driver still holds it registered (UVA);
        # the kernel then hands that VA to the driver's next reservation and a fresh cudaMalloc / cuMemMap answers 208
        # 'resource already mapped' (formb64..99: both 3080s in the first allocation after the Form B construction). The
        # finalizer unregisters FIRST and only then lets go of the tensor (it holds it), and names the orphan by ERROR.
        self._fin = None
        if pinned:
            self._fin = weakref.finalize(self, _release_orphaned_windows, tensor, int(layout.total), path)
            self._fin.atexit = False  # process exit: the driver goes with the mappings, nothing to name

    def view(self, rank: int, offset: int = 0, nbytes: Optional[int] = None) -> torch.Tensor:
        n = self.layout.window_bytes - offset if nbytes is None else nbytes
        a, b = self.layout.span(rank, offset, n)
        return self.tensor[a:b]

    def close(self) -> None:
        fin, self._fin = getattr(self, "_fin", None), None
        if fin is not None:
            fin.detach()
        if self.pinned:
            unregister_host_range(self.tensor.data_ptr())  # teardown must not mask anything: never raises
            self.pinned = False


#: formhp-208fix-1027: the log mark of a pinned host window that lost its last owner without close()
PIN_ORPHAN_MARK = "FORMHP-PIN-ORPHAN"


def _release_orphaned_windows(tensor: torch.Tensor, nbytes: int, path: str) -> None:
    """``SharedWindows`` finalizer: unregister the window range BEFORE its mapping can be released (the finalizer holds the
    tensor, so the munmap happens only after this returns). Never raises (it runs inside a GC callback)."""
    try:
        ptr = int(tensor.data_ptr())
        logger.error("%s shared window %s [%#x, +%d B) lost its last owner while cudaHostRegister'ed: unregistered before its "
                     "mapping goes (a munmap under a live registration leaves a stale UVA range -> 208 'resource already "
                     "mapped' in the next fresh allocation); the owner must keep it or close() it", PIN_ORPHAN_MARK,
                     os.path.basename(path) or "?", ptr, int(nbytes))
        unregister_host_range(ptr)
    except Exception:  # noqa: BLE001 -- a finalizer
        pass


def _envs() -> Any:
    from flliper.srt.environ import envs

    return envs


def _shm_dir() -> str:
    d = str(_envs().FLLIPER_FORMHP_SHM_DIR.get()).strip()
    return d or "/dev/shm"


def open_shared_windows(rv: Rendezvous, window_bytes: int, *, directory: Optional[str] = None, pin: bool = True,
                        use_cuda: Optional[bool] = None) -> Tuple[Optional[SharedWindows], str]:
    """Collective. Rank 0 creates the file, every rank maps it, the group votes on the mapping, then the
    transport's own byte check (every directed pair writes a pattern through the real ``put`` path, the peer
    verifies it) and the file is unlinked (the mappings stay; nothing is left in tmpfs if a rank dies later).
    Returns ``(windows, "")`` on every rank or ``(None, reason)`` on every rank -- the verdict is uniform."""
    layout = window_layout(window_bytes, rv.world)
    d = directory or _shm_dir()
    local_err = ""
    path = ""
    if rv.rank == 0:
        try:
            path = os.path.join(d, f"formhp-xchg-{os.getpid()}-{uuid.uuid4().hex[:8]}")
            with open(path, "wb") as f:
                f.truncate(layout.total)
        except OSError as e:
            local_err, path = f"cannot create the shared window file in {d!r}: {e}", ""
    got = rv.gather((path, local_err))
    path, err0 = got[0]
    if err0 or not path:
        return None, err0 or "rank 0 reported no window file"
    tensor: Optional[torch.Tensor] = None
    try:
        tensor = torch.from_file(path, shared=True, size=layout.total, dtype=torch.uint8)
    except Exception as e:  # noqa: BLE001
        local_err = f"cannot map {path}: {type(e).__name__}: {e}"
    votes = rv.gather(local_err)
    if any(votes):
        _unlink_quiet(path, rv.rank)
        return None, "; ".join(f"rank {r}: {v}" for r, v in enumerate(votes) if v)
    assert tensor is not None
    cuda = torch.cuda.is_available() if use_cuda is None else use_cuda
    pinned = False
    if pin and cuda:
        pinned = register_host_range(tensor.data_ptr(), layout.total)  # idempotent, error-clean (formhp-v2-1026)
    sw = SharedWindows(layout, tensor, pinned, path)
    # byte check through the real put path (CPU payload) and, with CUDA, through the async path too
    err = ""
    try:
        err = _selfcheck_shared(rv, sw, cuda)
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
    votes = rv.gather(err)
    rv.barrier()
    _unlink_quiet(path, rv.rank)
    if any(votes):
        sw.close()
        return None, "byte check failed: " + "; ".join(f"rank {r}: {v}" for r, v in enumerate(votes) if v)
    return sw, ""


def _unlink_quiet(path: str, rank: int) -> None:
    if rank == 0:
        try:
            os.unlink(path)
        except OSError:
            pass


def _selfcheck_shared(rv: Rendezvous, sw: SharedWindows, cuda: bool) -> str:
    tp = HostStagedExchangeTransport(sw, rv.rank, device=torch.device("cuda") if cuda else None)
    own = tp.local_window(sw.layout.window_bytes)
    n = CHECK_SLOT_BYTES
    two = cuda and sw.layout.window_bytes >= 2 * rv.world * n   # second slot set through the async stream path
    for peer in range(rv.world):
        if peer == rv.rank:
            continue
        pat = check_pattern(rv.rank, peer, n)
        tp.stage(pat)
        tp.put(peer, pat.data_ptr(), n, rv.rank * n)
        if two:
            dev = pat.to("cuda")
            tp.stage(dev)
            tp.put(peer, dev.data_ptr(), n, (rv.world + rv.rank) * n)
    tp.sync()
    rv.barrier()
    bad = ""
    for src in range(rv.world):
        if src == rv.rank:
            continue
        want = check_pattern(src, rv.rank, n)
        for off in [src * n] + ([(rv.world + src) * n] if two else []):
            if not torch.equal(own[off:off + n], want):
                bad = f"rank {src} -> rank {rv.rank} at {off}: pattern differs"
    rv.barrier()
    own[: (2 * rv.world if two else rv.world) * n].zero_()  # back to the zero state the exchange starts from
    tp.sync()
    return bad


def staged_keep_on() -> bool:
    """v100-1225 ``FLLIPER_FORMHP_STAGED_KEEP`` (default 1, also in the switch file, read at every put): a card payload on its way into the host window is this transport's until its copy has run, and
    then it is free. 0 = it is marked as used by the copy stream as well (``record_stream``), and up to :attr:`HostStagedExchangeTransport.REAP_AT` copied payloads wait for the next look.

    WHY. The transport keeps the payload and an event behind its copy (``_inflight``), so nobody can have the block before the copy has read it. The mark on top of that bought nothing and cost the block:
    torch < 2.13 parks the free of a block with a stream use for as long as a pool routes the allocations (formhp_pendfree), and a prompt pass runs under such a route from its first window to its
    last. A card that is sent whole rows this way (V100a: rows, ids and weights in one packed payload a chunk) had every window's payload stay until the pass was over: 35 windows x rows x 3152 B at the
    last window of the 422B are the pending bytes FORMHP-PF-LAYERMEM read there (221 passes of 2000 to 5763 rows: 214 within 6 MiB of it, the others within 12) -- 95 KiB of the 280 a row had in use at
    the peak of a pass."""
    return str(os.environ.get("FLLIPER_FORMHP_STAGED_KEEP", "1") or "1").strip().lower() not in ("0", "off", "false", "no")


#: ds41-1227, both default 1, also in the switch file, read at every use; 0 = as before. A V100 member of DeepSeek-V4.1 took 22 to 38 ms a sub-chunk of a prompt (start 39) of which its card computed 7 to 12: for 8 to
#: 15 its thread stood until the card had computed and copied the answer (:attr:`HostStagedExchangeTransport.fenced_flags`), for 8 to 14 the request's rows went from the window into fresh memory and from there, by
#: the driver's own buffer, to the card -- one after the other, although the next sub-chunk lay there already.
#: CALLBACK = the word behind an answer is stored by a host function of the driver (:meth:`HostStagedExchangeTransport._word_behind`), ROWS = the card reads a request out of the registered window itself (:class:`_Rows`)
CALLBACK_ENV, ROWS_ENV = "FLLIPER_FORMHP_STAGED_FLAG_CALLBACK", "FLLIPER_FORMHP_STAGED_ROWS_DIRECT"
#: a prompt's rows and answers (a sub-chunk is some 20 MB); what is smaller goes the way of before
BULK_BYTES = 1 << 20
#: :meth:`HostStagedExchangeTransport._proved`
PROOF_ROUNDS, PROOF_BYTES = 24, 4 << 20


def _on(name: str) -> bool:
    return str(os.environ.get(name, "1") or "1").strip().lower() not in ("0", "off", "false", "no")


class _Rows:
    """Where the requests of a prompt land in a member card's own memory: two places in turn, filled out of its registered window by copies on a stream of their own, so that the next sub-chunk's rows come
    over while the card computes the last one's. The caller's stream stands behind the copy; a place is written again behind the last thing that stream was given to do with the rows in it."""

    def __init__(self, device: torch.device, room: int, stream: Any):
        self.device, self.stream, self.at, self.last, self.open, self.copied = device, stream, 0, 0, False, None
        self.places = [torch.empty(int(room), dtype=torch.uint8, device=device) for _ in range(2)]
        self.used: List[Any] = [None, None]
        self.stream.wait_stream(torch.cuda.current_stream(device))      # (the places may be blocks that stream still has to do with)

    def take(self, src_ptr: int, nbytes: int) -> Optional[torch.Tensor]:
        """uint8 [nbytes] on the card; None = the driver refused the copy, nothing happened."""
        self.done()                                                      # (a sub-chunk that ended in an exception: behind all it had queued)
        i = self.at
        if self.used[i] is not None:
            self.stream.wait_event(self.used[i])
        if not _memcpy_async(self.places[i].data_ptr(), src_ptr, nbytes, self.stream.cuda_stream):
            return None
        self.copied = self.stream.record_event()
        torch.cuda.current_stream(self.device).wait_event(self.copied)
        self.at, self.last, self.open = 1 - i, i, True
        return self.places[i][:nbytes]

    def done(self) -> None:
        """The caller's stream has been given everything that reads the rows handed out last."""
        if self.open:
            self.used[self.last], self.open = torch.cuda.current_stream(self.device).record_event(), False


class HostStagedExchangeTransport:
    """Exchange transport over shared pinned host memory (no BAR1, no CUDA peer access).

    ``put``: CPU payload -> plain copy into the destination's slice; CUDA payload -> ``cudaMemcpyAsync`` D2H on this
    transport's own stream (waits for the producing stream first), the payload tensor kept alive until its event
    retired. ``set_flag``: when the stream still has work in flight the flag is enqueued on the SAME stream behind
    the payload (one DMA direction, ordered), otherwise it is a direct 4-byte store (x86 TSO keeps it behind the
    payload's stores; the readers also re-check the header after a wake-up). ``read_flag`` reads the own slice
    (CPU memory, no cache problem). ``ordered_puts`` is True for both paths."""

    ordered_puts = True

    def __init__(self, windows: SharedWindows, rank: int, *, device: Optional[torch.device] = None, fenced_flags: bool = False):
        self.windows = windows
        self.rank = rank
        self.device = device
        #: qwen-uebertrag-1223 (q16): a flag never goes out while a copy of this rank is still under way -- the thread waits for the copy, then stores the flag itself. For a V100 member whose
        #: host card WAITS for that flag with a stream op: behind a copy engine's payload a stream-written flag is not ordered in host memory (19.12.2026: the card read the header of the
        #: previous layer). The member's captured graphs fence by themselves and never come through here
        self.fenced_flags = bool(fenced_flags)
        self.stream: Optional["torch.cuda.Stream"] = None
        if device is not None and torch.cuda.is_available():
            self.stream = torch.cuda.Stream(device=device)
        self._pending: Optional[torch.Tensor] = None
        self._window: Optional[torch.Tensor] = None
        self._inflight: List[Tuple[Any, Any]] = []          # (payload keepalive, cuda event)
        self._flag_src = torch.zeros(4 * FENCE_RING, dtype=torch.uint8)
        if self.stream is not None:
            try:
                self._flag_src = self._flag_src.pin_memory()
            except Exception:  # noqa: BLE001
                pass
        self._flag_events: List[Any] = [None] * FENCE_RING
        self._flag_i = 0
        #: nemochonk-1220 (k39): the NEWEST event recorded on ``self.stream`` -- every tracked event (payload copies, flags, the caller-order marker)
        #: is recorded on that one stream, so it retires last: done = everything before it done. ``_busy`` asks it alone.
        self._last_ev: Any = None
        self._bulk = False                                  # ds41-1227: the payload put last is a prompt's (:data:`BULK_BYTES`)
        self._proof: Optional[bool] = None                  # :meth:`_proved`
        self._rows: Optional[_Rows] = None                  # while a prompt's pass runs (:meth:`rows_close`)
        self._rows_stream: Any = None
        self.stats = {"puts": 0, "async_puts": 0, "sync_fallbacks": 0, "stream_flags": 0, "direct_flags": 0, "busy_queries": 0}

    # -- window ---------------------------------------------------------------
    def local_window(self, nbytes: int) -> torch.Tensor:
        lay = self.windows.layout
        if nbytes > lay.window_bytes:
            raise FormhpTransportUnavailable(
                f"the exchange needs a {nbytes}-byte window but the host-staged windows were sized for {lay.window_bytes}")
        self._window = self.windows.view(self.rank, 0, nbytes)
        return self._window

    def stage(self, tensor: torch.Tensor) -> None:
        self._pending = tensor

    def order_after_current(self) -> None:
        """formhp-pfbal-1026 (R1): the next flag must not overtake the work queued on the caller's stream (a peer's partial copied
        into its own out-slot). This stream waits for the caller's, and an event of the caller's stream counts as in flight, so
        ``set_flag`` takes the stream path while that work runs (once it retired a direct store is behind it anyway)."""
        if self.stream is None or not torch.cuda.is_available():
            return
        cur = torch.cuda.current_stream(self.stream.device)
        self.stream.wait_stream(cur)
        # k39: the marker on THIS stream behind the wait (it retires only after the caller's work it waits for): one stream holds every event
        ev = torch.cuda.Event()
        ev.record(self.stream)
        self._inflight.append((None, ev))
        self._last_ev = ev

    # -- stream bookkeeping ------------------------------------------------------
    #: k39: payload keep-alives a busy stream may hold before the oldest retired ones are dropped (in record order, front first)
    REAP_AT = 64

    def _reap(self) -> None:
        """Drop the retired payload keep-alives from the front (one stream: they retire in record order)."""
        n = 0
        while n < len(self._inflight) and self._inflight[n][1].query():
            n += 1
        if n:
            del self._inflight[:n]

    def _busy(self) -> bool:
        """Is work of this transport still on its stream (a payload copy, a flag, the caller's work a marker waits for)? nemochonk-1220 (k39):
        ONE question -- the newest event; it retires last on the one stream. Before: ``_reap`` asked every in-flight event and ``any(...)`` asked
        the whole flag ring (256) until it met a busy one -- profile 20.12. (prefill, 3 chunks of a 19.8k request): 43 008 cudaEventQuery
        under set_flag -> _busy, ~256 a flag, 46 ms on the forward thread."""
        if self.stream is None:
            return False
        ev = self._last_ev
        if ev is None:
            return False
        self.stats["busy_queries"] += 1
        if ev.query():
            self._inflight.clear()                       # the newest retired: so did every payload before it
            self._last_ev = None
            return False
        if len(self._inflight) > self.REAP_AT:
            self._reap()
        return True

    def sync(self) -> None:
        if self.stream is not None:
            self.stream.synchronize()
            self._inflight.clear()
            self._last_ev = None

    # -- data path -----------------------------------------------------------------
    def put(self, dst: int, source_ptr: int, nbytes: int, offset: int = 0) -> None:
        payload = self._pending
        if payload is None or payload.numel() * payload.element_size() != nbytes or source_ptr != payload.data_ptr():
            raise RuntimeError("HostStagedExchangeTransport.put: the pointer is not the staged payload (call stage first)")
        a, b = self.windows.layout.span(dst, offset, nbytes)
        dst_view = self.windows.tensor[a:b]
        self.stats["puts"] += 1
        flat = payload.reshape(-1).view(torch.uint8)
        if flat.device.type == "cuda" and self.stream is not None:
            cur = torch.cuda.current_stream(flat.device)
            self.stream.wait_stream(cur)
            ok = self.windows.pinned and _memcpy_async(dst_view.data_ptr(), flat.data_ptr(), nbytes, self.stream.cuda_stream)
            if ok:
                ev = torch.cuda.Event()
                ev.record(self.stream)
                if staged_keep_on():
                    self._reap()                              # what the stream has passed goes back to its pool now: one question while it lags, one a payload when it does not
                else:
                    flat.record_stream(self.stream)
                self._inflight.append((flat, ev))
                self._last_ev = ev
                self._bulk = nbytes >= BULK_BYTES
                self.stats["async_puts"] += 1
                return
            with torch.cuda.stream(self.stream):          # unpinned / no libcudart: synchronous torch copy
                dst_view.copy_(flat)
            self.stream.synchronize()
            self.stats["sync_fallbacks"] += 1
            return
        if self._busy():
            self.stream.synchronize()                    # keep CPU stores behind earlier async payloads
        dst_view.copy_(flat.cpu() if flat.device.type != "cpu" else flat)

    def flag_word(self, dst: int, offset: int) -> Optional[Tuple[int, bool]]:
        """formhp-se5-1108: the flag in the pinned shared window (host memory, registered: a stream op reaches it through its device view),
        or None when the window is not pinned."""
        if not getattr(self.windows, "pinned", False) or int(offset) % 4:
            return None
        a, _b = self.windows.layout.span(dst, offset, 4)
        return int(self.windows.tensor.data_ptr()) + int(a), False

    def set_flag(self, dst: int, offset: int, value: int) -> None:
        a, _b = self.windows.layout.span(dst, offset, 4)
        v = int(value) % SEQ_MODULUS
        if self.fenced_flags and self._busy():
            if self._bulk and self._word_behind(a, v, self.stream):
                self._last_ev = self.stream.record_event()
                return
            self.sync()
            self.stats["fenced_flags"] = self.stats.get("fenced_flags", 0) + 1
        if self.stream is not None and self._busy():
            i = self._flag_i
            self._flag_i = (i + 1) % FENCE_RING
            ev = self._flag_events[i]
            if ev is not None:
                ev.synchronize()                         # the slot's previous copy must have read its word
            if self.windows.pinned:
                # formhp-pfcpp-1026 etappe 4: the pinned word -> host window copy below is HOST->HOST, which CUDA runs fully synchronous
                # to the host: this thread waited for the whole stream (the partial's D2H behind the compute) on every flag. The C++
                # stream write keeps the order (after the payload, same stream) without blocking; tracked in the same event ring.
                from flliper.srt.layers.moe import formhp_pfcpp

                dev = self.stream.device if hasattr(self.stream, "device") else None
                mode = formhp_pfcpp.stream_flag(self.windows.tensor.data_ptr() + a, v, self.stream.cuda_stream,
                                                dev.index if (dev is not None and dev.index is not None) else -1)
                if mode is not None:
                    ev = torch.cuda.Event()
                    ev.record(self.stream)
                    self._flag_events[i] = ev
                    self._last_ev = ev
                    self.stats["stream_flags"] += 1
                    self.stats["cpp_flags"] = self.stats.get("cpp_flags", 0) + 1
                    return
            self._flag_src[4 * i: 4 * i + 4].view(torch.uint32).fill_(v)
            src_ptr = self._flag_src.data_ptr() + 4 * i
            if _memcpy_async(self.windows.tensor.data_ptr() + a, src_ptr, 4, self.stream.cuda_stream):
                ev = torch.cuda.Event()
                ev.record(self.stream)
                self._flag_events[i] = ev
                self._last_ev = ev
                self.stats["stream_flags"] += 1
                return
            self.stream.synchronize()
            self._last_ev = None
        self.windows.tensor[a:a + 4].view(torch.uint32).fill_(v)
        self.stats["direct_flags"] += 1

    # -- ds41-1227: the thread of a member card goes on (CALLBACK_ENV, ROWS_ENV) -------------------------------------
    def _word_behind(self, a: int, v: int, stream: Any) -> bool:
        """The word at byte ``a`` of the windows is stored by the processor once ``stream`` has run what it was given so far: a host function of the driver, one store. A word the stream itself writes is on its
        way beside the payload and may land before it (:attr:`fenced_flags`: 19.12.2026, the host card read the header of the previous layer); this one is stored when the copies in front of it are over, as
        this thread would after its wait for them, and this thread goes on. False = not taken: it waits, as before."""
        if stream is None or not _on(CALLBACK_ENV) or not self.windows.pinned or not self._proved():
            return False
        if self._call_back(int(self.windows.tensor.data_ptr()) + int(a), v, stream) != "hostfunc":
            return False
        self.stats["behind_flags"] = self.stats.get("behind_flags", 0) + 1
        return True

    @staticmethod
    def _call_back(ptr: int, v: int, stream: Any) -> Optional[str]:
        from flliper.srt.layers.moe import formhp_pfcpp

        dev = getattr(stream, "device", None)
        return formhp_pfcpp.stream_flag(ptr, v, stream.cuda_stream, dev.index if (dev is not None and dev.index is not None) else -1, how="hostfunc")

    def _proved(self) -> bool:
        """Once a process, on this very card, in front of the first word that goes this way: payloads with a pattern of their own leave the card one after the other, a word behind each; this thread looks at the word
        alone and compares the payload the moment it changes. One old byte, an error, no word within a second: the thread waits for its copies as before, by name."""
        if self._proof is None:
            t0, why = time.perf_counter(), ""
            try:
                why = self._prove()
            except Exception as exc:  # noqa: BLE001 -- named below; the way of before
                why = f"{type(exc).__name__}: {str(exc)[:200]}"
            self._proof = not why
            if why:
                logger.warning("FORMHP-STAGED-WORD off on rank %d: %s -- this thread waits for its card behind every answer, as before", self.rank, why)
            else:
                logger.info("FORMHP-STAGED-WORD on, rank %d: the word behind a prompt's answer is stored by the driver's callback, the thread goes on (%d payloads of %d MiB were whole the moment their word "
                            "changed, %.0f ms; %s=0 = it waits); a request's rows are read by the card itself: %s (%s)", self.rank, PROOF_ROUNDS, PROOF_BYTES >> 20, (time.perf_counter() - t0) * 1e3,
                            CALLBACK_ENV, "on" if _on(ROWS_ENV) else "off", ROWS_ENV)
        return self._proof

    def _prove(self) -> str:
        """:meth:`_proved`'s rounds -> "" or why not."""
        import numpy as np

        n, st = PROOF_BYTES, self.stream
        host = torch.zeros(n + 64, dtype=torch.uint8).pin_memory()
        seen, word = host.numpy(), host.numpy()[n: n + 4].view(np.uint32)
        dev = torch.empty(n, dtype=torch.uint8, device=st.device)
        try:
            for r in range(1, PROOF_ROUNDS + 1):
                dev.fill_(r)
                st.wait_stream(torch.cuda.current_stream(st.device))
                if not _memcpy_async(host.data_ptr(), dev.data_ptr(), n, st.cuda_stream):
                    return "the driver refused a copy"
                if self._call_back(host.data_ptr() + n, r, st) != "hostfunc":
                    return "the driver took no callback"
                end = time.perf_counter() + 1.0
                while int(word[0]) != r:
                    if time.perf_counter() > end:
                        return "no word within a second"
                if int(seen[n - 1]) != r or not bool((seen[:n:509] == r).all()):
                    return f"round {r}: the word was there before its payload"
        finally:
            st.synchronize()                                             # nothing of it is on its way when the two buffers go
        return ""

    def store_flag(self, dst: int, offset: int, value: int) -> bool:
        """A word that speaks of this thread alone (it has read a request out of its window): it stands behind no copy, whatever is on its way. False = not this rank's way, the caller takes :meth:`set_flag`."""
        if not self.fenced_flags or not _on(CALLBACK_ENV):
            return False
        a, _b = self.windows.layout.span(dst, offset, 4)
        self._store(a, int(value) % SEQ_MODULUS)
        return True

    def _store(self, a: int, v: int) -> None:
        self.windows.tensor[a:a + 4].view(torch.uint32).fill_(v)
        self.stats["direct_flags"] += 1

    def rows_onto(self, offset: int, nbytes: int, device: Any, room: int) -> Optional[torch.Tensor]:
        """uint8 [nbytes] on this rank's card: what stands at ``offset`` of its own window, on its way there (:class:`_Rows`; the caller's stream waits, no thread does). None = not taken, the caller copies."""
        if nbytes < BULK_BYTES or not self.fenced_flags or self.stream is None or not self.windows.pinned or not _on(ROWS_ENV) or not _on(CALLBACK_ENV) or not self._proved():
            return None
        a, _b = self.windows.layout.span(self.rank, offset, nbytes)
        try:
            if self._rows is None:
                if self._rows_stream is None:
                    from flliper.srt.formhp_devorder import own_stream

                    self._rows_stream = own_stream(torch.device(device))
                self._rows = _Rows(torch.device(device), max(int(room), int(nbytes)), self._rows_stream)
            got = self._rows.take(int(self.windows.tensor.data_ptr()) + int(a), int(nbytes)) if nbytes <= self._rows.places[0].numel() else None
        except torch.OutOfMemoryError as exc:
            logger.warning("FORMHP-STAGED-WORD rank %d: no room for two requests' rows on the card (%s), they come through the thread, as before", self.rank, str(exc)[:160])
            os.environ[ROWS_ENV] = "0"
            return None
        if got is not None:
            self.stats["rows_direct"] = self.stats.get("rows_direct", 0) + 1
        return got

    def rows_read(self, dst: int, offset: int, value: int) -> None:
        """"Your slot is free" for the rows :meth:`rows_onto` handed out last: stored once the card's copy out of the slot is over, never before."""
        a, _b = self.windows.layout.span(dst, offset, 4)
        v = int(value) % SEQ_MODULUS
        if not self._word_behind(a, v, self._rows.stream):
            self._rows.copied.synchronize()
            self._store(a, v)

    def rows_done(self) -> None:
        """The caller's stream has been given everything that reads those rows: their place may be filled again behind it."""
        if self._rows is not None:
            self._rows.done()

    def rows_close(self) -> None:
        """The pass is over: the two places (some 21 MB each) go back to the card's allocator, a decode has other use for them."""
        self._rows = None

    def read_flag(self, offset: int) -> int:
        if self._window is None:
            raise RuntimeError("read_flag before local_window")
        return int(self._window[offset: offset + 4].view(torch.uint32).item())

    def graph_window_ptr(self, dst: int) -> int:
        """formhp-v-1025: the device-visible (UVA, cudaHostRegister'ed) address of ``dst``'s slice of the shared window file."""
        if not self.windows.pinned:
            raise FormhpTransportUnavailable(
                "the host-staged windows are not pinned (cudaHostRegister failed): a captured kernel cannot address them")
        a, _b = self.windows.layout.span(dst, 0, 1)
        return int(self.windows.tensor.data_ptr()) + a

    def send_route(self, dst: int) -> Optional[SendRoute]:
        """FORMHP-SEND-WINDOW: the window of :meth:`graph_window_ptr`, the stream and the way of :meth:`set_flag`'s words. None = the window is not pinned."""
        if self.stream is not None and not self.windows.pinned:
            return None
        return SendRoute(int(self.windows.tensor.data_ptr()) + self.windows.layout.offset(dst), self.stream, False, self._requests_out, True)

    def _requests_out(self, _n: int) -> None:
        """The next flag or table record finds this stream at work (:meth:`_busy`) and stands behind the requests, as behind :meth:`order_after_current`."""
        self._last_ev = self.stream.record_event() if self.stream is not None else None


# ---------------------------------------------------------------------------
# Per-direction routing
# ---------------------------------------------------------------------------
class SplitHostRoute:
    """qwen-uebertrag-1223 (q16): a BAR1 partner's way to a host whose inbox lies in TWO places. What the partner answers -- the partial flags, the request-consumed words, its own partial
    slots: every offset below ``limit`` -- it writes straight into the region in the host card's memory (``near``: posted writes over BAR1, a read-back fence in front of each flag, exactly
    the push of a world without members). Everything behind it (the control tail: the acks of table records) keeps the host-staged window (``far``), where the host reads it today."""

    #: what the exchange's kernels ask of a route's kind (:meth:`RoutedExchangeTransport.route_names`)
    route_name = "bar1"
    ordered_puts = True
    put_parts_flag = True

    def __init__(self, near: Any, far: Any, limit: int):
        self.near, self.far, self.limit = near, far, int(limit)

    def _at(self, offset: int, nbytes: int = 1) -> Any:
        o, n = int(offset), max(1, int(nbytes))
        if o < self.limit < o + n:
            raise FormhpTransportUnavailable(f"a write of {n} bytes at {o} crosses the end {self.limit} of the region in the host card's memory")
        return self.near if o < self.limit else self.far

    def stage(self, tensor: torch.Tensor) -> None:
        self.near.stage(tensor)
        self.far.stage(tensor)

    def put(self, dst: int, source_ptr: int, nbytes: int, offset: int = 0) -> None:
        self._at(offset, nbytes).put(dst, source_ptr, nbytes, offset)

    def set_flag(self, dst: int, offset: int, value: int) -> None:
        self._at(offset, 4).set_flag(dst, offset, value)

    def put_parts(self, dst: int, offset: int, header: Tuple[int, ...], parts: Sequence[torch.Tensor], flag: Optional[Tuple[int, int]] = None) -> bool:
        t = self._at(offset, 16 + sum(int(x.numel()) * int(x.element_size()) for x in parts))
        f = getattr(t, "put_parts", None)
        if f is None or (flag is not None and (self._at(flag[0], 4) is not t or not getattr(t, "put_parts_flag", False))):
            return False                                     # the caller packs, puts and flags separately
        return bool(f(dst, offset, header, parts)) if flag is None else bool(f(dst, offset, header, parts, flag=flag))

    def flag_word(self, dst: int, offset: int) -> Optional[Tuple[int, bool]]:
        f = getattr(self._at(offset, 4), "flag_word", None)
        return f(dst, offset) if f is not None else None

    def order_after_current(self) -> None:
        for t in (self.near, self.far):
            f = getattr(t, "order_after_current", None)
            if f is not None:
                f()

    def graph_window_ptr(self, dst: int) -> int:
        """The base the captured kernels of this partner add their offsets to: all of them lie below ``limit``."""
        return self.near.graph_window_ptr(dst)

    @property
    def stream(self) -> Any:
        """The stream of the host-staged half: the control acks go there (``formhp_ack_bell`` asks whether they are out)."""
        return getattr(self.far, "stream", None)


class RoutedExchangeTransport:
    """One transport per RANK with a route per DESTINATION: the exchange is asymmetric on this rig. Measured
    25.10.2026 (formb-gpu-window-1025.md "Nach Reboot 2"): host -> peer through the 3080's static BAR1 window works
    (20 KiB half round trip 3.2 us, 2.64 MiB ~21 GB/s), peer -> host through the 5090's BAR1 does NOT (no static
    window there, PAT WC conflict in its first 32 MiB). So ``routes[dst]`` is the sub-transport that puts INTO
    ``dst``'s window (``bar1`` for host -> peer, ``host_staged`` for peer -> host and as the fallback of both) and
    ``own`` is the sub-transport that owns THIS rank's window (the BAR1 region in the 3080's VRAM when the host's
    puts arrive over BAR1, the shared pinned host window otherwise). Payload and flag of one destination always take
    the same route (ordered)."""

    ordered_puts = True

    def __init__(self, rank: int, own: Any, routes: Dict[int, Any], pull_partials: bool = False, keep: Sequence[Any] = (),
                 inboxes: Optional[Dict[int, Any]] = None, fenced: Sequence[int] = ()):
        self.rank, self.own, self.routes = rank, own, dict(routes)
        #: q16 (the host's side): the ranks that answer through ``own`` and never let a flag out before its partial is there (:attr:`HostStagedExchangeTransport.fenced_flags`)
        self.fenced = tuple(int(r) for r in fenced)
        #: qwen-uebertrag-1223 (q16): the host's side of :class:`SplitHostRoute` -- partner rank -> the transport over the region of THIS card its answers land in; a partner that is not here
        #: writes into ``own`` (the host-staged window)
        self.inboxes = dict(inboxes or {})
        #: formhp-208fix-1027: objects this transport OWNS for its lifetime without routing through them -- in push mode the
        #: host-staged windows (registered host memory) that no route uses any more but that must never be munmapped while
        #: cudaHostRegister'ed (formb64..99: the orphaned window file gave the 3080s 208 in the next fresh allocation)
        self.keep = tuple(keep)
        self._subs = [own] + [t for t in self.routes.values() if t is not own]
        #: formhp-pfbal-1026 (R1): a prefill partial stays in the 3080's own region and the host READS it over BAR1 (the
        #: group agreed at selection, ``ExchangeLink.pull``); False = the peer puts it into the host-staged inbox
        self.pull_partials = bool(pull_partials)

    def get(self, src: int, offset: int, out: torch.Tensor, stream: Optional[int] = None) -> None:
        """formhp-pfbal-1026 (R1): read from rank ``src``'s window over the route that reaches it."""
        r = self._route(src)
        g = getattr(r, "get", None)
        if g is None:
            raise FormhpTransportUnavailable(f"rank {self.rank}: the route to rank {src} cannot read its window")
        g(src, offset, out, stream)

    def get_ptr(self, src: int, offset: int, nbytes: int) -> int:
        """formhp-prefill2-1027 FORMHP-PFPULL: the device pointer of rank ``src``'s window bytes over the route that reaches it."""
        f = getattr(self._route(src), "get_ptr", None)
        if f is None:
            raise FormhpTransportUnavailable(f"rank {self.rank}: the route to rank {src} has no device pointer read path")
        return int(f(src, offset, nbytes))

    def order_after_current(self, dst: int) -> None:
        """formhp-pfbal-1026 (R1): the route to ``dst`` orders its next flag behind the caller's queued work."""
        f = getattr(self._route(dst), "order_after_current", None)
        if f is not None:
            f()

    def local_window(self, nbytes: int) -> torch.Tensor:
        return self.own.local_window(nbytes)

    def host_view(self, nbytes: int) -> Optional[torch.Tensor]:
        """FORMHP-FLAG-VIEW: :meth:`Bar1ExchangeTransport.host_view` of the window this rank owns; None = it has none (a host-staged window is the processor's already)."""
        f = getattr(self.own, "host_view", None)
        return f(nbytes) if f is not None else None

    def inbox_window(self, src: int, nbytes: int) -> Optional[torch.Tensor]:
        """q16: the first ``nbytes`` of the region in this card's memory rank ``src`` answers into, None = it answers into :meth:`local_window`."""
        t = self.inboxes.get(int(src))
        return None if t is None else t.local_window(int(nbytes))

    def stage(self, tensor: torch.Tensor) -> None:
        for t in self._subs:
            t.stage(tensor)

    def _route(self, dst: int) -> Any:
        try:
            return self.routes[dst]
        except KeyError:
            raise FormhpTransportUnavailable(
                f"rank {self.rank} has no route to rank {dst} (routes: {sorted(self.routes)}); Form B only puts "
                "host -> peer and peer -> host") from None

    def put(self, dst: int, source_ptr: int, nbytes: int, offset: int = 0) -> None:
        self._route(dst).put(dst, source_ptr, nbytes, offset)

    def set_flag(self, dst: int, offset: int, value: int) -> None:
        self._route(dst).set_flag(dst, offset, value)

    def store_flag(self, dst: int, offset: int, value: int) -> bool:
        """ds41-1227: :meth:`HostStagedExchangeTransport.store_flag` of the route to ``dst``; False = it has none."""
        f = getattr(self._route(dst), "store_flag", None)
        return f is not None and bool(f(dst, offset, value))

    def rows_onto(self, offset: int, nbytes: int, device: Any, room: int) -> Optional[torch.Tensor]:
        """ds41-1227: :meth:`HostStagedExchangeTransport.rows_onto` of the window this rank owns; None = a window in the card's own memory, or not taken."""
        f = getattr(self.own, "rows_onto", None)
        return None if f is None else f(offset, nbytes, device, room)

    def rows_read(self, dst: int, offset: int, value: int) -> None:
        self.own.rows_read(dst, offset, value)

    def rows_done(self) -> None:
        f = getattr(self.own, "rows_done", None)
        if f is not None:
            f()

    def rows_close(self) -> None:
        f = getattr(self.own, "rows_close", None)
        if f is not None:
            f()

    def flag_word(self, dst: int, offset: int) -> Optional[Tuple[int, bool]]:
        """formhp-se5-1108: ``(address, is_device)`` of the u32 flag at ``offset`` of ``dst``'s window as THIS process's device can write it
        with a stream op (formhp_pfcpp.stream_write_u32), or None (the route has no such word: the device-ordered collect keeps that seat on
        the host path / the route's own writer)."""
        fw = getattr(self.routes.get(dst), "flag_word", None)
        return fw(dst, offset) if fw is not None else None

    def flag_copy_address(self, dst: int, offset: int) -> Optional[int]:
        """nemochonk-1223: where a 4-byte copy of THIS process's card writes the u32 flag at ``offset`` of ``dst``'s window, for a route whose word takes no stream write (:meth:`flag_word`
        None); None = the route names no such address."""
        f = getattr(self.routes.get(dst), "flag_copy_address", None)
        return f(dst, offset) if f is not None else None

    def send_route(self, dst: int) -> Optional[SendRoute]:
        """nemochonk-1224: the destination's :class:`SendRoute`, None = its route names none (its requests leave one by one, as before)."""
        f = getattr(self.routes.get(dst), "send_route", None)
        return f(dst) if f is not None else None

    def flag_nonblocking(self, dst: int) -> bool:
        """formhp-pf1-1107: does a flag to ``dst`` never block the issuing thread (a V100 route on the C++ put ring)? The exchange then
        writes the consumed flag on the inbox stream. Anything else (3080 / host-staged / shm routes): False -- unchanged."""
        r = self.routes.get(dst)
        return bool(getattr(r, "flag_nonblocking", False)) if r is not None else False

    def flag_stream(self, dst: int) -> Any:
        """formhp-pf1-1107: the route stream of a non-blocking flag route (the consumed-wait probe's end event), None for any other."""
        r = self.routes.get(dst)
        return getattr(r, "route_stream", None) if r is not None else None

    put_parts_flag = True  # formhp-pfglue-1028: passed through; a route without the fused flag declines (False)

    def put_parts(self, dst: int, offset: int, header: Tuple[int, ...], parts: Sequence[torch.Tensor],
                  flag: Optional[Tuple[int, int]] = None) -> bool:
        """formhp-pfcpp-1026: the destination route's C++ put of an unpacked payload (False = that route has none)."""
        r = self._route(dst)
        f = getattr(r, "put_parts", None)
        if f is None:
            return False
        if flag is None:
            return bool(f(dst, offset, header, parts))
        if not getattr(r, "put_parts_flag", False):
            return False  # the caller packs, puts and flags separately
        return bool(f(dst, offset, header, parts, flag=flag))

    def read_flag(self, offset: int) -> int:
        return self.own.read_flag(offset)

    def graph_window_ptr(self, dst: int) -> int:
        """formhp-v-1025: the destination route's device-visible window base (BAR1 mapping or pinned host slice)."""
        return self._route(dst).graph_window_ptr(dst)

    def route_names(self) -> Dict[int, str]:
        return {d: ("bar1" if isinstance(t, Bar1ExchangeTransport) else getattr(t, "route_name", "host_staged")) for d, t in self.routes.items()}


# ---------------------------------------------------------------------------
# The choice
# ---------------------------------------------------------------------------
#: Why ``to_host`` is host-staged and stays so: the measured blocker (kept as data so the table, not a scattered
#: ``if``, decides, and so the day a static window exists on the host card the only change is this entry).
TO_HOST_BAR1_BLOCKER = ("the host card has no static BAR1 window (formb-gpu-window-1025.md 'Nach Reboot 2': peer -> "
                        "5090 BAR1 write does not work, PAT WC conflict in its first 32 MiB of BAR1)")
#: formhp-push-1026: that blocker came from the iobar_pingpong probe (a STATIC window, no dma-buf importer). barlink's dynamic
#: dma-buf path writes 3080 -> 5090 (nvidia-smallbar-p2p/BYTE_BELEG_DMABUF.md: 5090 <- 3080 bad_bytes = 0; pdflip lane p1
#: 3080 -> 5090 16.2-18.9 GB/s p50 on 23.10.; audit
#: section 2). So the BYTE CHECK of a host-owned directed region decides now; the blocker text is only the fallback's name.
TO_HOST_PATHS = ("push_bar1_write", "pull_bar1_read", "host_staged_d2h_h2d")


def requested_transport_mode(value: Optional[str] = None) -> str:
    v = str(value if value is not None else _envs().FLLIPER_FORMHP_TRANSPORT.get()).strip().lower() or "auto"
    if v not in TRANSPORT_MODES:
        raise FormhpTransportUnavailable(f"{ENV_TRANSPORT}={v!r} is not one of {TRANSPORT_MODES}")
    return v


@dataclass
class ExchangeLink:
    """The group's agreed exchange link. ``make(rank)`` gives the rank's transport (what
    ``construct_rank(make_transport=...)`` takes); ``line`` is the FORMHP-TRANSPORT text."""

    to_peers: str                           # "bar1" | "host_staged": how the host's puts reach the peers
    to_host: str                            # "host_staged" (bar1 only once the host card has a static window)
    requested: str
    reasons: List[str]                      # why a better route was skipped (empty = first choice everywhere)
    window_bytes: int
    layout: WindowLayout
    make: Callable[[int], Any]
    pinned: bool = False
    closers: Sequence[Callable[[], None]] = ()
    #: formhp-pfbal-1026 (R1): to_host == "bar1" means the 5090 READS the peers' prefill partials out of their regions
    pull: bool = False
    #: formhp-push-1026 (H1): to_host == "bar1" via POSTED WRITES -- the host's inbox is a region in the 5090's VRAM that the
    #: 3080s write into (payload, fence, header + flag); the 5090 spins on its own VRAM, nothing is read over PCIe
    push: bool = False
    #: formhp-push-1026 (formb64 fix): the ONE host-owned region every 3080 maps -- [0, window_bytes) the exchange inbox,
    #: [up_extra_offset, +up_extra_bytes) a tail the caller asked for (the swap UP landing zone). One dma-buf import, one BAR1
    #: mmap and one cudaHostRegister(IoMemory) per 3080 for the 5090, not one per use.
    up_region: Any = None
    up_extra_offset: int = 0
    #: formhp-einecode LA10 (plan E12, first form): the V100 WORLD MEMBERS' ranks. They take no BAR1-over-dma-buf route (driver 580 cannot export / import one): their inbox and
    #: their route to the host are the host-staged windows, and while any member exists the host's inbox stays a staged window too (no push region: a member cannot write the 5090's)
    members: Tuple[int, ...] = ()
    #: qwen-uebertrag-1223 (q16): the partners that write their answers straight into the host card although others (``members``) cannot: decided per partner by the byte check of the region
    direct: Tuple[int, ...] = ()
    #: ... one ``(rank, way, why)`` per partner, for the boot's lines
    partner_ways: Tuple[Tuple[int, str, str], ...] = ()
    #: v100-direkt-1228: one ``(rank, why its requests go through the RAM, why its answers do, GB/s there, GB/s back)`` per member, "" = card to card; () = the windows were not asked for
    member_ways: Tuple[Tuple[int, str, str, float, float], ...] = ()

    @property
    def to_host_path(self) -> str:
        if self.direct:
            return "push_bar1_write:" + "+".join(str(r) for r in self.direct)
        return "push_bar1_write" if self.push else ("pull_bar1_read" if self.pull else "host_staged_d2h_h2d")

    def partner_lines(self) -> List[Tuple[bool, str]]:
        """q16: ``(loud, text)`` per partner -- which way its answers take and why; loud = a BAR1 partner that does not write directly."""
        out = []
        for rank, way, why in self.partner_ways:
            loud = way != "push_bar1_write" and (rank not in self.members or bool(self.member_ways))
            out.append((loud, f"FORMHP-TRANSPORT PARTNER rank={rank} answers={way} why={why}"
                              + (" -- its prefill answers take a detour: the host thread collects them, the 5090 waits for it" if loud else "")))
        for rank, no_in, _no_up, there, back in self.member_ways:
            out.append((bool(no_in), f"FORMHP-V100-WINDOWS rank={rank} requests=" + ("host_staged why=" + no_in + " -- the host card's rows for this V100 go through the RAM" if no_in else
                        f"bar1 into its own memory, every byte of the window proved, {there:.1f} GB/s") + (f"; answers {back:.1f} GB/s" if back else "")))
        return out

    @property
    def name(self) -> str:
        return f"{self.to_peers}+{self.to_host}" if self.to_peers != self.to_host else self.to_peers

    @property
    def line(self) -> str:
        why = " | ".join(self.reasons) if self.reasons else "-"
        both = {m: (not no_in, not no_up) for m, no_in, no_up, _t, _b in self.member_ways}
        kind = {(True, True): "bar1", (True, False): "bar1+answers_host_staged", (False, True): "host_staged+answers_bar1"}
        mem = (" members=" + ",".join(f"{m}:{kind.get(both.get(m, (False, False)), 'host_staged')}" for m in self.members)) if self.members else ""   # LA10: absent without world members (the line as before)
        return (f"FORMHP-TRANSPORT chosen={self.name} to_peers={self.to_peers} to_host={self.to_host} "
                f"requested={self.requested} window_bytes={self.window_bytes} ranks={self.layout.world} "
                f"stride={self.layout.stride} pinned={int(self.pinned)} selfcheck=ok "
                f"to_host_path={self.to_host_path}{mem} skipped={why}")

    def close(self) -> None:
        for c in self.closers:
            try:
                c()
            except Exception:  # noqa: BLE001
                pass


#: alignment of the tail of the host-owned region (the VMM granularity of the cards)
UP_TAIL_ALIGN = 2 << 20


def up_extra_offset_of(window_bytes: int) -> int:
    """Where the caller's tail starts in the host-owned region: behind the exchange window, 2 MiB aligned."""
    return -(-int(window_bytes) // UP_TAIL_ALIGN) * UP_TAIL_ALIGN


def _to_host_push_enabled() -> bool:
    try:
        return bool(_envs().FLLIPER_FORMHP_TO_HOST_PUSH.get())
    except Exception:  # noqa: BLE001 -- the knob missing (a stub env): the default
        return True


def _to_host_push_mixed_enabled() -> bool:
    """qwen-uebertrag-1223 (q16) ``FLLIPER_FORMHP_TO_HOST_PUSH_MIXED`` (default ON): in a world with V100 members the BAR1 partners write their answers straight into the host card all the
    same; 0 = one member sends everybody's answers the other way, as before."""
    if not _to_host_push_enabled():
        return False
    try:
        return bool(_envs().FLLIPER_FORMHP_TO_HOST_PUSH_MIXED.get())
    except Exception:  # noqa: BLE001 -- the knob missing (a stub env): the default
        return True


def _to_host_pull_enabled() -> bool:
    try:
        return bool(_envs().FLLIPER_FORMHP_TO_HOST_PULL.get())
    except Exception:  # noqa: BLE001 -- the knob missing (a stub env): the default
        return True


def _pull_check(rv: Rendezvous, region: Any, host_rank: int, peers: Sequence[int], device: Any) -> Tuple[bool, str]:
    """COLLECTIVE (formhp-pfbal-1026, R1): every peer writes ``check_pattern(peer, host)`` into the first
    ``CHECK_SLOT_BYTES`` of its OWN region (VRAM-local), the host reads each back through its aperture (``region.get``)
    and compares every byte; one group vote, then the peers zero the slot again (before any exchange object exists).
    ``(ok, reason)`` -- the same on every rank."""
    n = CHECK_SLOT_BYTES
    why = ""
    cuda = device is not None and torch.device(device).type == "cuda"
    try:
        if rv.rank in peers:
            own = getattr(region, "tensor", None)
            if own is None or own.numel() < n:
                why = "the peer owns no region to pull from"
            else:
                own[:n].copy_(check_pattern(rv.rank, host_rank, n).to(own.device))
                if cuda:
                    torch.cuda.synchronize(device)
    except Exception as e:  # noqa: BLE001 -- reported through the vote
        why = f"pattern write: {type(e).__name__}: {e}"
    first = rv.gather(why)
    if any(first):
        return False, "; ".join(f"rank {r}: {v}" for r, v in enumerate(first) if v)
    try:
        if rv.rank == host_rank:
            if getattr(region, "get", None) is None:
                why = "the BAR1 region has no read path"
            else:
                for p in peers:
                    out = torch.empty(n, dtype=torch.uint8, device=device if cuda else "cpu")
                    region.get(p, 0, out.data_ptr(), n, None)
                    if cuda:
                        torch.cuda.synchronize(device)
                    got, want = out.cpu(), check_pattern(p, host_rank, n)
                    if not torch.equal(got, want):
                        why = f"read rank {p} -> rank {host_rank}: {int((got != want).sum())} of {n} bytes differ"
                        break
    except Exception as e:  # noqa: BLE001
        why = f"read: {type(e).__name__}: {e}"
    votes = rv.gather(why)
    try:
        if rv.rank in peers and getattr(region, "tensor", None) is not None:
            region.tensor[:n].zero_()
            if cuda:
                torch.cuda.synchronize(device)
    except Exception:  # noqa: BLE001 -- the exchange overwrites the slot anyway (flags are compared serially)
        pass
    if any(votes):
        return False, "; ".join(f"rank {r}: {v}" for r, v in enumerate(votes) if v)
    return True, ""


def select_exchange_link(rv: Rendezvous, window_bytes: int, *, group: Any = None, device: Optional[torch.device] = None,
                         host_rank: int = 0, peers: Sequence[int] = (1, 2), mode: Optional[str] = None,
                         directory: Optional[str] = None, bar1_opener: Optional[Callable[..., Any]] = None,
                         bar1_up_opener: Optional[Callable[..., Any]] = None, up_extra_bytes: int = 0,
                         members: Sequence[int] = (), near_bytes: int = 0, member_windows: bool = False, member_bytes: int = 0,
                         own_bytes: Optional[Dict[int, int]] = None,
                         member_drivers: Optional[Tuple[Callable[[], Any], Callable[[], Any], Callable[[], Any]]] = None,
                         log: Callable[[str], None] = logger.info) -> ExchangeLink:
    """COLLECTIVE, same call on every rank. The host-staged shared windows are built first (the host's inbox is
    always there, and they are the fallback of every other direction), then ``host -> peers`` is upgraded to the
    barlink BAR1 landing zones when ``mode`` is ``auto``/``bar1`` and the directed region (host -> each peer, nothing
    else: ``barlink_user_region.open_directed_region``) opens and passes its byte check on every rank. Every step
    ends in a group vote, so every rank takes the same branch; a missing or failing barlink is a logged reason,
    never a refusal. The only refusal left is the host-staged windows failing (named). Logs exactly one
    ``FORMHP-TRANSPORT`` line (rank 0). ``group`` supplies ``cpu_group`` (the real gloo group of the GroupCoordinator,
    ``GroupCoordinator.cpu_group``); the BAR1 transport of the TP group is NOT needed (and on this rig could not come
    up: it binds the full mesh). ``bar1_opener`` is the injection point of tests.

    ``members`` (formhp-einecode LA10, plan E12 first form): the ranks of V100 WORLD MEMBERS. They join every collective below (one sequence on every rank) but own no BAR1 region
    (``sizes`` 0, not in ``peers``): their inbox and their route to the host are the host-staged windows, the host reaches them through the same windows, and while a member exists the
    peer -> host PUSH region is not opened (the host's inbox stays a staged window: a member cannot write the 5090's region). ``peers`` = the BAR1 peers only (the caller passes
    ``formhp_topology.bar1_peer_ranks``).

    ``member_windows`` (v100-direkt-1228): the members compute card to card as the BAR1 peers do. A member's inbox is a window in its own memory the host card writes into
    (``formhp_member_windows``), and it answers into the host card's region, for which ``near_bytes`` covers its seat too. Each direction of each member is proved with real bytes and timed;
    one that fails goes through the staged window, alone and loudly. ``member_bytes`` = the size of such a window (0 = ``window_bytes``), ``member_drivers`` = (a member's, the host's, who copies) for tests.

    ``own_bytes`` = {BAR1 peer: the size of its window} where it is shorter than ``window_bytes`` (``FormhpExchangeGeometry.short_windows``). Such a one has no place for answers that wait to be read: without the push
    they go through the staged window.

    ``near_bytes`` (qwen-uebertrag-1223, q16; only read with ``members``): so many bytes at the start of the host's window hold everything a BAR1 partner answers -- the flag block and the
    partial slots of the BAR1 partners' seats. With it the way of the answers is decided PER PARTNER: a region of that size in the HOST CARD's memory is opened for the BAR1 partners (byte
    check like the push of a world without members; if it fails for all together, one region each), those it carries write straight into it (:class:`SplitHostRoute`), the others keep the
    pull / the staged window, the members the staged window. Before, ONE member sent everybody's answers the other way: the 3080s' prefill graphs and the card-side collect were off for
    the whole boot and the 5090 stood 977 of 2 390 ms a prefill pass (Qwen 2639e5248a, 23.12.2026; the same model code without members: 0)."""
    mode = requested_transport_mode(mode)
    members = tuple(sorted(int(m) for m in members))
    if set(members) & set(int(p) for p in peers):
        raise FormhpTransportUnavailable(f"members {members} and BAR1 peers {tuple(peers)} overlap: a rank is one or the other")
    if int(host_rank) in members:
        raise FormhpTransportUnavailable(f"the host (rank {host_rank}) is no world member")
    window_bytes = max(int(window_bytes), rv.world * CHECK_SLOT_BYTES)   # room for the bring-up byte check
    layout = window_layout(window_bytes, rv.world)
    reasons: List[str] = []
    sw, err = open_shared_windows(rv, window_bytes, directory=directory,
                                  use_cuda=device is not None and torch.device(device).type == "cuda")
    if sw is None:
        raise FormhpTransportUnavailable("the host-staged exchange windows cannot be built (this is the transport of "
                                         f"last resort, and the host's inbox): {err}")
    region = None
    if mode == "host_staged":
        reasons.append(f"{ENV_TRANSPORT}=host_staged")
    else:
        opener = bar1_opener
        if opener is None:
            def opener(cpu_group, dev, sizes, edges, report):
                from flliper.srt.distributed.device_communicators.barlink_user_region import open_directed_region

                return open_directed_region(cpu_group, dev, sizes, edges, name="formhp-exchange",
                                            group=getattr(group, "unique_name", ""), report=report)
        sizes = [max(int((own_bytes or {}).get(r, window_bytes)), rv.world * CHECK_SLOT_BYTES) if r in peers else 0 for r in range(rv.world)]
        edges = [(host_rank, p) for p in peers]
        cpu_group = getattr(group, "cpu_group", None)
        why = ""
        if device is None:
            why = "no CUDA device in this process"
        elif cpu_group is None and bar1_opener is None:
            why = "no gloo cpu_group on the TP group"
        votes = rv.gather(why)
        if any(votes):
            reasons.append("barlink host->peer: " + "; ".join(f"rank {r}: {v}" for r, v in enumerate(votes) if v))
        else:
            rep: Dict[str, Any] = {}
            try:
                region = opener(cpu_group, device, sizes, edges, rep)
            except Exception as e:  # noqa: BLE001 -- a local failure inside the collective: report, fall back
                rep["stage"], rep["reason"] = "exception", f"{type(e).__name__}: {e}"
            if region is None:
                reasons.append(f"barlink host->peer region: {rep.get('stage', '?')}: {rep.get('reason', 'no reason reported')}")
    # FORMHP-FLAG-VIEW: the host card has mapped every partner's window and knows where it lies in the partner's BAR1. Told once, to all (the same call on every rank)
    window_at: Dict[int, Tuple[int, int]] = {}
    if region is not None:
        known = {int(p): (int(z.bar1_offset), int(z.length)) for p, z in dict(getattr(region, "peers", None) or {}).items() if int(getattr(z, "length", 0) or 0) > 0}
        window_at = dict(rv.gather(known if rv.rank == host_rank else {})[host_rank] or {})
    # formhp-push-1026 (H1): peer -> host by POSTED WRITES into a region OWNED by the 5090 (edges peer -> host). The directed
    # region's own bring-up writes a pattern from every 3080 into it and checks every byte on the 5090 (group vote) -- that
    # check, not a probe of a static window, decides. Fallbacks by name: the R1 read (pull), then host-staged.
    up_opener = bar1_up_opener
    if up_opener is None and bar1_opener is None:
        def up_opener(cpu_group, dev, sizes, edges, report, name="formhp-exchange-up"):
            from flliper.srt.distributed.device_communicators.barlink_user_region import open_directed_region

            return open_directed_region(cpu_group, dev, sizes, edges, name=name,
                                        group=getattr(group, "unique_name", ""), report=report)

    def open_up(srcs: Sequence[int], total: int, **kw: Any) -> Tuple[Any, str]:
        """COLLECTIVE: one region of ``total`` bytes in the host card's memory that ``srcs`` write into -> ``(region, "")`` or ``(None, why)``, the same on every rank."""
        if up_opener is None:
            return None, f"no peer -> host region opener (injected link without one; untested: {TO_HOST_BAR1_BLOCKER})"
        rep_up: Dict[str, Any] = {}
        up = None
        try:
            up = up_opener(getattr(group, "cpu_group", None), device,
                           [int(total) if r == host_rank else 0 for r in range(rv.world)],
                           [(p, host_rank) for p in srcs], rep_up, **kw)
        except Exception as e:  # noqa: BLE001 -- a local failure inside the collective: report, fall back
            rep_up["stage"], rep_up["reason"] = "exception", f"{type(e).__name__}: {e}"
        if up is None:
            return None, (f"peer -> host region: {rep_up.get('stage', '?')}: {rep_up.get('reason', 'no reason reported')}"
                          f" (the old blocker: {TO_HOST_BAR1_BLOCKER})")
        # formhp-push-1026 (formb64/65): a pending CUDA error after the peer -> host region opened on ANY rank -> the push is
        # dropped by group vote, the region closed, the pull / host-staged fallback taken BY NAME (never a death in a later alloc)
        pend = ""
        try:
            from flliper.srt.distributed.device_communicators import barlink_user_region as _ur

            pend = _ur.checkpoint("select_exchange_link: after 'formhp-exchange-up' open", device=device)
            # formhp-push-1026 (formb67): a 3080 that just mapped the 5090's BAR1 reserves + maps fresh VA the way the
            # allocator does (64 MiB + 1 GiB) and allocates once through torch -- a collision / a 208 drops the push by vote
            if not pend and getattr(up, "cuda", None) is not None and getattr(up, "peers", None):
                shadow = _ur.shadow_reserve(up)
                probe_err, probe_info = _ur.va_probe(up)
                logger.info("FORMHP-PUSH-VA rank %d shadow: %s | probe: %s verdict=%s", rv.rank, shadow, probe_info,
                            probe_err or "clean")
                pend = probe_err
        except Exception as e:  # noqa: BLE001
            pend = f"checkpoint / VA probe raised {type(e).__name__}: {e}"
        votes = rv.gather(pend)
        if any(votes):
            try:
                up.close()
            except Exception:  # noqa: BLE001
                pass
            return None, "pending CUDA error / VA probe failure after the peer -> host region opened: " + "; ".join(
                f"rank {r}: {v}" for r, v in enumerate(votes) if v)
        return up, ""

    from flliper.srt.layers.moe import formhp_member_windows as _mw

    asked = bool(members) and bool(member_windows) and region is not None
    whys_in: Dict[int, str] = {}        # member -> why its requests do not go straight into its card
    whys_up: Dict[int, str] = {}        # ... and its answers into the host card
    gbps: Dict[Tuple[int, int], float] = {}
    windows = _mw.Opened(None, {}, {})
    if asked:
        pin, reach, copies = member_drivers or (None, None, None)
        member_bytes = max(int(member_bytes) or window_bytes, 4096)
        windows = _mw.open_windows(rv, device, host_rank=host_rank, members=members, window_bytes=member_bytes, pin=pin, reach=reach, cuda=copies)
        whys_in.update(windows.why)
        for m in [m for m in members if m in windows.at]:
            bad, gbps[host_rank, m] = _mw.prove(rv, device, lambda: Bar1ExchangeTransport.from_region(windows.region, rv.rank, device=device, fence=True), src=host_rank, dst=m, nbytes=member_bytes,
                                                own=lambda: windows.region.tensor)
            if bad:
                whys_in[m] = bad
        window_at.update({m: at for m, at in windows.at.items() if m not in whys_in})
    inside = tuple(m for m in members if asked and m not in whys_in)          # the members whose inbox lies in their own card
    up_region, push_why = None, ""
    ups: Dict[int, Any] = {}            # q16: partner -> the region of the host card it answers into, in a world with members
    up_whys: Dict[int, str] = {}
    if region is None:
        push_why = "no host -> peer BAR1 region (the same aperture machinery)"
    elif members:
        push_why = f"world members {list(members)} write the host's inbox through the host-staged window (a member cannot write a region in the 5090's VRAM)"
        if int(near_bytes) > 0 and _to_host_push_mixed_enabled():
            near_total = max(int(near_bytes), rv.world * CHECK_SLOT_BYTES)
            why_all = ""
            if asked:                   # all of them into ONE region, the size the plan has booked: whoever cannot is left out, and it is opened for the others
                every = tuple(sorted({*(int(p) for p in peers), *members}))
                for sources in dict.fromkeys((every, *(tuple(x for x in every if x != out) for out in (*members, *(int(p) for p in peers))), tuple(int(p) for p in peers))):
                    up, why_one = open_up(sources, near_total) if sources else (None, "")
                    why_all = why_all or why_one
                    if up is not None:
                        ups = {p: up for p in sources}
                        break
                up_whys.update({int(p): why_all for p in peers if int(p) not in ups})
                whys_up.update({m: why_all for m in members if m not in ups})
                for m in [m for m in members if m in ups]:
                    bad, gbps[m, host_rank] = _mw.prove(rv, device, lambda: Bar1ExchangeTransport.from_region(ups[m], rv.rank, device=device, fence=True), src=m, dst=host_rank, nbytes=near_total,
                                                        own=lambda: ups[m].tensor)
                    if bad:
                        whys_up[m] = bad
                        ups.pop(m)
            else:
                up, why_all = open_up(peers, near_total)
                if up is not None:
                    ups = {int(p): up for p in peers}
            if ups or asked:
                pass
            elif len(peers) > 1:        # one of them cannot: ask each alone, so the others do not pay for it
                for p in peers:
                    one, why_one = open_up((p,), near_total, **({} if bar1_up_opener is not None else {"name": f"formhp-exchange-up-{int(p)}"}))
                    if one is not None:
                        ups[int(p)] = one
                    else:
                        up_whys[int(p)] = why_one
            else:
                up_whys[int(peers[0])] = why_all
        elif int(near_bytes) > 0:
            up_whys = {int(p): "FLLIPER_FORMHP_TO_HOST_PUSH / _MIXED = 0" for p in peers}
            whys_up = {m: up_whys[int(peers[0])] for m in members} if asked and peers else {}
    elif not _to_host_push_enabled():
        push_why = "FLLIPER_FORMHP_TO_HOST_PUSH=0"
    else:
        up_total = up_extra_offset_of(window_bytes) + max(0, int(up_extra_bytes)) if up_extra_bytes else window_bytes
        up_region, push_why = open_up(peers, up_total)
    push = up_region is not None
    # formhp-pfbal-1026 (R1): peer -> host by a READ when the push region did not open. The 5090 reads a 3080's region through
    # the aperture it already maps for its puts. A prefill partial then stays in the 3080's own VRAM and the 5090 pulls it
    # across the switch -- not D2H + H2D over the one host uplink behind the cold stream.
    # Byte-checked here (each 3080 writes a pattern into its own region, the host reads it back), group vote, named fallback.
    rest = tuple(p for p in peers if int(p) not in ups)
    pull, pull_why = False, ""
    if push or (ups and not rest):
        pull_why = "push_bar1_write took over"
    elif region is None:
        pull_why = "no host -> peer BAR1 region to read through"
    elif not _to_host_pull_enabled():
        pull_why = "FLLIPER_FORMHP_TO_HOST_PULL=0"
    elif any(int((own_bytes or {}).get(p, window_bytes)) < window_bytes for p in rest):
        pull_why = "a partner's window ends behind its requests (FLLIPER_FORMHP_SHORT_WINDOWS): no place for answers that wait to be read"
    else:
        pull, pull_why = _pull_check(rv, region, host_rank, rest, device)
    if mode != "host_staged" and not push and (rest or not members):
        reasons.append(f"to_host push: {push_why}")
        if not pull:
            reasons.append(f"to_host stays host_staged; pull: {pull_why}")
    ways: List[Tuple[int, str, str]] = []
    for p in sorted(set(int(x) for x in peers) | set(members)) if (members and int(near_bytes) > 0) else ():
        if p in members and p not in ups:
            ways.append((p, "host_staged", whys_up.get(p, "its driver maps no region of the host card") if asked else "a world member: its driver maps no region of the host card"))
        elif p in ups:
            ways.append((p, "push_bar1_write", f"it writes into {int(near_bytes) / (1 << 20):.0f} MiB of the host card's memory, byte check passed"))
        else:
            ways.append((p, "pull_bar1_read" if pull else "host_staged", up_whys.get(p) or push_why))

    def make(rank: int) -> RoutedExchangeTransport:
        staged = HostStagedExchangeTransport(sw, rank, device=device, fenced_flags=bool(ups) and rank in members and rank not in ups)
        if region is None:
            return RoutedExchangeTransport(rank, staged, {d: staged for d in range(rv.world) if d != rank})
        fence = bool(_envs().FLLIPER_FORMHP_BAR1_FENCE.get())
        if rank in members:   # LA10: a world member rides the staged window (inbox in the shared file, puts into the host's inbox file slot) in every direction that has no way card to card
            own: Any = staged
            if rank in inside:
                own = Bar1ExchangeTransport.from_region(windows.region, rank, device=device, fence=True)
                own.own_at = window_at.get(int(rank))
            routes: Dict[int, Any] = {d: staged for d in range(rv.world) if d != rank}
            if rank in ups:
                routes[host_rank] = SplitHostRoute(Bar1ExchangeTransport.from_region(ups[rank], rank, device=device, fence=True), staged, int(near_bytes))
            return RoutedExchangeTransport(rank, own, routes, keep=(staged, sw) if own is not staged or rank in ups else ())
        bar1 = Bar1ExchangeTransport.from_region(region, rank, device=device, fence=fence)
        bar1.own_at = window_at.get(int(rank))
        if push:
            # formhp-push-1026 (H1): the host's inbox is its own VRAM region, written by the 3080s (posted writes, a fence in
            # front of every flag: relaxed ordering is on, Bar1ExchangeTransport.set_flag); the host puts to the peers as before
            up = Bar1ExchangeTransport.from_region(up_region, rank, device=device, fence=True)
            # formhp-208fix-1027: no route takes ``staged`` here, so the transport KEEPS it (and with it the registered window
            # file ``sw``): before, the only owner was this closure's ExchangeLink, a local of the construction -- dropped on
            # its return, munmapped under a live cudaHostRegister, 208 in the 3080s' next allocation (formb64..99)
            if rank == host_rank:
                return RoutedExchangeTransport(rank, up, {p: bar1 for p in peers}, pull_partials=False, keep=(staged, sw))
            return RoutedExchangeTransport(rank, bar1, {host_rank: up}, pull_partials=False, keep=(staged, sw))
        if rank == host_rank:   # inbox in host memory; puts to the peers over BAR1 (and, R1, the reads of their partials); LA10: a member's puts ride its staged inbox
            by_region = {id(r): Bar1ExchangeTransport.from_region(r, rank, device=device, fence=True) for r in ups.values()}     # q16: ... and, per partner, the region of this card
            to_members = {m: staged for m in members}
            if inside:
                to_members.update(dict.fromkeys(inside, Bar1ExchangeTransport.from_region(windows.region, rank, device=device, fence=True)))
            return RoutedExchangeTransport(rank, staged, {**to_members, **{p: bar1 for p in peers}}, pull_partials=pull,
                                           inboxes={p: by_region[id(r)] for p, r in ups.items()}, fenced=tuple(m for m in members if m not in ups) if ups else ())
        if rank in ups:         # q16: its answers go straight into the host card, the control tail stays in the staged window
            up = Bar1ExchangeTransport.from_region(ups[rank], rank, device=device, fence=True)
            return RoutedExchangeTransport(rank, bar1, {host_rank: SplitHostRoute(up, staged, int(near_bytes))}, pull_partials=False, keep=(staged, sw))
        # peer: inbox in its own VRAM region; its prefill partials stay there when the host pulls (R1)
        return RoutedExchangeTransport(rank, bar1, {host_rank: staged}, pull_partials=pull)

    link = ExchangeLink(
        "bar1" if region is not None else "host_staged", "bar1" if (pull or push or ups) else "host_staged", mode, reasons,
        window_bytes, layout, make=make, pinned=sw.pinned,
        closers=tuple([sw.close] + ([region.close] if region is not None else [])
                      + ([up_region.close] if up_region is not None else [])
                      + [r.close for r in {id(x): x for x in ups.values()}.values()]
                      + ([windows.region.close] if windows.region is not None else [])),
        pull=pull, push=push, up_region=up_region,
        up_extra_offset=up_extra_offset_of(window_bytes) if (up_region is not None and up_extra_bytes) else 0,
        members=members, direct=tuple(sorted(ups)), partner_ways=tuple(ways),
        member_ways=tuple((m, whys_in.get(m, ""), "" if m in ups else whys_up.get(m, "no region of the host card was asked for (near_bytes = 0)"), gbps.get((host_rank, m), 0.0), gbps.get((m, host_rank), 0.0))
                          for m in members) if asked else (),
    )
    for m, no_in, no_up, there, back in link.member_ways:
        if rv.rank == host_rank:                                              # (each direction by the rank that has timed it)
            _mw.tell(host_rank, m, "ram" if no_in else "barlink", there, no_in)
        elif rv.rank == m:
            _mw.tell(m, host_rank, "ram" if no_up else "barlink", back, no_up)
    if rv.rank == 0:
        log(link.line)
        for loud, text in link.partner_lines():
            (logger.warning if loud else log)(text)
    return link


def make_exchange_transport(kind: str, rank: int, **kw: Any):
    """Resolve a transport by name. ``fabric`` needs ``fabric=InProcessFabric``;
    ``bar1`` needs ``bar1=`` (a ``Bar1Transport``) and ``recv_window=``."""
    if kind not in TRANSPORT_KINDS:
        raise FormhpTransportUnavailable(f"unknown exchange transport {kind!r}; known: {TRANSPORT_KINDS}")
    if kind == "fabric":
        fabric = kw.get("fabric")
        if fabric is None:
            raise FormhpTransportUnavailable("transport 'fabric' needs fabric=InProcessFabric(...)")
        return FabricTransport(fabric, rank)
    if kind == "host_staged":
        sw = kw.get("windows")
        if sw is None:
            raise FormhpTransportUnavailable("transport 'host_staged' needs windows=SharedWindows(...) "
                                             "(open_shared_windows / select_exchange_link build them)")
        return HostStagedExchangeTransport(sw, rank, device=kw.get("device"))
    if kind == "bar1":
        bar1, recv = kw.get("bar1"), kw.get("recv_window")
        if bar1 is None or recv is None:
            raise FormhpTransportUnavailable(
                "transport 'bar1' needs bar1=<barlink Bar1Transport> and recv_window=<callable returning the "
                "BAR-mapped local window as uint8 tensor>; the barlink transport is set up by the TP group "
                "(--transport bar1) and is only available inside a rank process"
            )
        return Bar1ExchangeTransport(bar1, rank, recv, device=kw.get("device"), stream=kw.get("stream"))
    raise FormhpTransportUnavailable(
        "transport 'cuda_p2p' is refused: the GPU window of 25.10.2026 (formb-gpu-window-1025.md item 5) measured "
        "cudaDeviceCanAccessPeer = False for all six card pairs (GeForce, driver NS/CNS) and torch copy_ between cards "
        "falls back to host staging (~260 us per 2.64 MiB); cross-process it would also need CUDA IPC handles of the "
        "peers' windows. Use 'bar1' (design 3.1: barlink BAR1 put; not measured in that window)."
    )
