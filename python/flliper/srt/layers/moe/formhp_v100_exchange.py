# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode R2 / R2b (decision 12.11., Ein Code): the V100 peer's exchange IS the object the NORMAL peer code reads -- a real ``FormhpExchangeV2``
over a real ``Bar1ExchangeTransport``, with a thin ``Bar1Like`` shim standing for the barlink region.

``formhp_peer_graph.peer_endpoint(exchange, d_state_ptr, ...)`` builds the ``FormhpPeerEndpoint`` of a peer from an exchange object (the geometry, the peer's own
window tensor, the host's device-visible window pointer ``transport.graph_window_ptr(host_rank)``, the counter base); ``PeerControl`` (formhp_control) reads the
control inbox through the same object. R2 gave the V100 an adapter with just those attributes; R2b replaces the adapter by the REAL classes:

  * transport = ``formhp_transport.Bar1ExchangeTransport`` (the 3080's push transport) over :class:`V100Bar1Shim`, which satisfies ``Bar1Like`` (``put``) and the two
    attributes the transport reads of a region (``peers[dst].dev_ptr`` for ``graph_window_ptr``; NO ``fence_word`` -> the C++ put path of the transport stays off,
    the Python ``put`` serves). The shim writes the HOST's window through the card's mapping of it (``HostRegion.t``): a V100 seat puts to the host only.
  * exchange = ``formhp_exchange.FormhpExchangeV2`` (rank = the seat's rank, window = the seat's own pinned window tensor, ``counter_start`` = the boot's counter base).

The constructor of ``FormhpExchangeV2`` fills the flag words of the window with the counter base (the peers' steady-state init). The V100 seat's own ``_init_window``
wrote the very same words before: the second fill is IDEMPOTENT and runs before the handshake reply (no request can be in flight); the factory synchronises the
card's stream after it, so no fill is still queued when the seat answers.

A LEAF module (torch + the two exchange modules, no CUDA driver binding of its own): safe in the V100 lean hull; the device-pointer view is INJECTED
(``view_fn``), so this file does not import ``formhp_v100_peer``.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import torch

MARK = "FORMHP-V100-EXCHANGE"


class V100TransportError(RuntimeError):
    """The shim was asked for a window it does not have (named, never a guessed pointer)."""


class _Zone:
    """What ``Bar1ExchangeTransport.graph_window_ptr`` reads of a mapped peer zone: ``dev_ptr``."""

    def __init__(self, dev_ptr: int):
        self.dev_ptr = int(dev_ptr)


class V100Bar1Shim:
    """``Bar1Like`` over the V100's mapping of the host's window (``HostRegion``): ``peers`` holds ONE zone (the host's), ``put`` copies card memory into it.

    ``host_t`` = the uint8 CUDA tensor over the host window (``HostRegion.t``); ``view_fn(ptr, nbytes)`` = a uint8 tensor over card memory at ``ptr`` (the source of a put:
    the exchange's staged payload). A destination other than the host is a NAMED refusal."""

    def __init__(self, host_rank: int, host_dptr: int, host_t: Any, view_fn: Callable[[int, int], Any]):
        self.host_rank = int(host_rank)
        self.host_t = host_t
        self._view = view_fn
        self.closed = False
        self.peers = {self.host_rank: _Zone(host_dptr)} if host_dptr else {}

    def put(self, dst: int, source_ptr: int, nbytes: int, offset: int = 0, stream: Optional[int] = None) -> None:
        if int(dst) != self.host_rank:
            raise V100TransportError(f"{MARK}: a V100 seat writes the host's window (rank {self.host_rank}) only; no window of rank {int(dst)}")
        if self.host_t is None or self.closed:
            raise V100TransportError(f"{MARK}: the host window is not mapped into this card")
        if offset < 0 or offset + nbytes > int(self.host_t.numel()):
            raise V100TransportError(f"{MARK}: put of {nbytes} B at {offset} overruns the host window ({int(self.host_t.numel())} B)")
        src = self._view(int(source_ptr), int(nbytes))
        dst_t = self.host_t[offset: offset + nbytes]
        if stream is not None and self.host_t.is_cuda:
            with torch.cuda.stream(torch.cuda.ExternalStream(int(stream), device=self.host_t.device)):
                dst_t.copy_(src, non_blocking=True)
        else:
            dst_t.copy_(src, non_blocking=True)


def make_v100_exchange(geometry: Any, rank: int, window: Any, host_dptr: int, host_t: Any, counter_base: int, view_fn: Callable[[int, int], Any],
                       device: Any = None):
    """The seat's exchange: ``FormhpExchangeV2`` over ``Bar1ExchangeTransport`` over :class:`V100Bar1Shim`. ``window`` = the seat's own window as a uint8 tensor."""
    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeV2
    from flliper.srt.layers.moe.formhp_transport import Bar1ExchangeTransport

    shim = V100Bar1Shim(geometry.host_rank, host_dptr, host_t, view_fn)
    transport = Bar1ExchangeTransport(shim, int(rank), lambda nbytes: window, device=device, put_fn=shim.put)
    ex = FormhpExchangeV2(transport, geometry, int(rank), counter_start=int(counter_base))
    if getattr(ex.window, "is_cuda", False):
        torch.cuda.current_stream(ex.window.device).synchronize()      # the idempotent flag fill is done before the seat answers the handshake
    return ex


# ---------------------------------------------------------------------------------------------------------------------------------------------
# formhp-einecode R3c: the exchange SURFACE PeerControl needs, over the V100 seat's CPU mapping of its own window
# ---------------------------------------------------------------------------------------------------------------------------------------------
class _CpuWindow:
    """The seat's own window as ``PeerControl`` reads it: ``window[a:b]`` -> a CPU uint8 tensor of the bytes, read through the seat's CPU MAPPING of the window (``PeerWindow.read``), never
    through the device tensor: a device read against an armed idle wait would wait for the round that holds the card. The only write is the idempotent inbox-flag fill of
    ``PeerControl.__init__`` (the counter base ``_init_window`` wrote already): it is checked, not made."""

    def __init__(self, win: Any, size: int, init_fn: Callable[[int, int], None]):
        self._win, self._size, self._init = win, int(size), init_fn

    def __getitem__(self, sl: slice) -> Any:
        a = 0 if sl.start is None else int(sl.start)
        b = self._size if sl.stop is None else int(sl.stop)
        if a < 0 or b > self._size or a > b:
            raise V100TransportError(f"{MARK}: read [{a}:{b}] outside the {self._size} B window")
        return torch.frombuffer(bytearray(self._win.read(a, b - a)), dtype=torch.uint8).clone()

    def __setitem__(self, sl: slice, value: Any) -> None:
        a = int(sl.start)
        raw = value.view(torch.uint8).numpy().tobytes() if hasattr(value, "view") else bytes(value)
        if len(raw) != 4:
            raise V100TransportError(f"{MARK}: the control window takes no write of {len(raw)} B here (only the inbox flag's counter base, 4 B)")
        self._init(a, int.from_bytes(raw, "little"))


class V100ControlExchange:
    """What ``formhp_control.PeerControl`` asks of its ``exchange`` -- ``is_host`` / ``geometry`` / ``rank`` / ``_counter_base`` / ``window`` / ``_read_u32`` / ``_try_read_u32`` /
    ``_put_payload`` / ``_write_flag`` / ``ring_after_ack`` -- over the V100 seat. READS go through the CPU mapping (``win.read_u32`` / ``win.read``); the ANSWER (fingerprint first, the sequence
    flag last, then the host's bell) goes through the seat's OWN staging (``put_fn`` / ``flag_fn`` / ``ring_fn``: pinned host + device buffers allocated before serving, the ack stream,
    the board's bell page) -- not through ``PeerControl``'s device tensors. A LEAF: no CUDA driver binding here; the callables are injected."""

    is_host = False

    def __init__(self, geometry: Any, rank: int, counter_base: int, win: Any, *, put_fn: Callable[[int, bytes], None], flag_fn: Callable[[int, int], None],
                 ring_fn: Callable[[str], None], init_fn: Callable[[int, int], None]):
        self.geometry, self.rank, self._counter_base = geometry, int(rank), int(counter_base)
        self._win, self._put, self._flag, self._ring = win, put_fn, flag_fn, ring_fn
        self.window = _CpuWindow(win, int(geometry.window_bytes), init_fn)

    def _read_u32(self, off: int) -> int:
        return int(self._win.read_u32(int(off)))

    def _try_read_u32(self, off: int, budget_s: float = 0.0) -> Optional[int]:
        """A CPU-mapping read does not wait on the device: it always lands at once (the bounded read exists for a device window)."""
        return int(self._win.read_u32(int(off)))

    def _put_payload(self, dst: int, payload: Any, offset: int) -> None:
        if int(dst) != int(self.geometry.host_rank):
            raise V100TransportError(f"{MARK}: a V100 seat answers the host (rank {int(self.geometry.host_rank)}) only; no window of rank {int(dst)}")
        data = payload.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes() if hasattr(payload, "detach") else bytes(payload)
        self._put(int(offset), data)

    def _write_flag(self, dst: int, offset: int, value: int) -> None:
        if int(dst) != int(self.geometry.host_rank):
            raise V100TransportError(f"{MARK}: a V100 seat answers the host (rank {int(self.geometry.host_rank)}) only; no window of rank {int(dst)}")
        self._flag(int(offset), int(value))

    def ring_after_ack(self, kind: str) -> None:
        self._ring(kind)
