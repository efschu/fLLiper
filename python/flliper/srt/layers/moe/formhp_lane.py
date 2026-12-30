# SPDX-License-Identifier: Apache-2.0
"""Form B (FormHP) stage 1b-L: a SECOND window lane for decode (formhp-pdconc1b-lane-1029).

WHY
---
Until now host and peers had exactly ONE window channel: one ``_Cursor`` and one round counter per side, one request /
partial / flag set (``seq = round * 48 + layer``), one peer serve thread. A decode graph replay could only start at a round
boundary, and a prefill chunk IS a round of 48 windows -- so a decode round could never run while a prefill chunk was open
(Basalt ``generate.cpp:9535-9666``: prefill on its own thread,
the decode windows keep running). This module adds the second channel:

  * Lane P = the existing exchange (prefill; sub-chunked, double-buffered, pull area, control tail).
  * Lane D = a second ``FormhpExchangeV2`` for decode windows: rows <= ``max_decode_rows``, ``buffer_depth`` 1, no pull,
    its own flags and slots BEHIND the control tail of the same window (host and peer windows grow by ~1 MiB).

DESIGN DECISION (improves the order's proposal "offset wrapper around the transport")
-------------------------------------------------------------------------------------
Lane D's offsets are shifted in the GEOMETRY (:class:`FormhpLaneGeometry`, every slot / flag offset ``+ lane_base``), not in
the transport: its exchange keeps the WHOLE window as its ``window`` and ``graph_window_ptr(dst)`` stays the window base.
Reason: the captured kernels take ``window base + geometry offset`` (``formhp_graph_ops.xchg_endpoint``,
``formhp_peer_graph.peer_endpoint``), and the peer's pre-armed decode graph checks the CONTROL inbox flag at
``own_win + arm[0]`` with ``arm[0] >= 0`` (``formhp_xchg_kernels.cu`` "arm[0] = the control inbox flag offset in the own
window (-1 = no control)"). A lane window that started at ``lane_base`` would put the control tail at a NEGATIVE offset and
silently switch that check off. With shifted geometry offsets no kernel changes and the control offsets stay valid.

The transport of lane D is a SEPARATE instance (``make_transport(rank)`` once more; ``Bar1ExchangeTransport`` keeps
``_pending`` / ``_keep`` / ``_fence_dirty`` / its flag ring per instance, ``HostStagedExchangeTransport`` its stream and
in-flight list -- two threads on one instance would race and free a payload a posted write still reads). :class:`LaneTransport`
wraps it only to hand out the SAME window memory (the in-process fabric would otherwise register a fresh window).

RULES (the protocol of two lanes)
---------------------------------
R-L1 One round never mixes lanes: the host decides the lane at layer 0 (explicit context :func:`use_lane`, else rows <= lane
     D's ``max_decode_rows`` -> D, else P) and every window of that round goes over that lane. Each lane has its own cursor
     and round counter on both sides; the peers serve lane D on their main thread (C++ engine / peer graph) and lane P on a
     second thread with its own CUDA stream (eager).
R-L2 Tier-map records (control tail, ONE channel, on lane P's window) are published only while NO lane of the host has a
     round open (``FormhpHostRuntime.next_layer`` aggregates every lane; ``HostControl.gate`` refuses by name). A record
     published from one lane's thread orders the next round of the OTHER lane behind it (CUDA event, device-side wait).
R-L3 A peer applies a record at the round boundary of whichever lane gets there first, but only while every OTHER lane of
     that peer is closed (a lane never starts a round while a COMMIT / LAND is pending; it waits until the other lane's round
     ended -- a pending PREPARE changes nothing a round reads and does not hold a round start, formhp-pdconc1b-fixlane-1030,
     ``formhp_control.kind_holds_rounds``). The pre-armed C++ decode call counts as open; it releases early on a pending
     COMMIT / LAND (formhp-ackrel-1028, same rule) and the armed kernel itself declines on a pending COMMIT / LAND, so an
     armed-but-unstarted graph never runs on a stale map.
R-L4 The CPU door counts only lane-D rounds: lane P never submits (no ``submit_empty``); the door's dense ``seq = last + 1``
     (``formhp_door_poller.cpp:427``) then runs over the D cursor alone, which is dense by construction.
R-L5 The swap cascade's commit fences on the last lane-P round's event too (``fence_p``); its tick and the lane round starts
     are serialized by ``HostLanes.lock``; KV-elastic's map edits run in :func:`edit_section`.

Switch: ``FLLIPER_FORMHP_PDCONC_LANE`` (environ.py, default ON). A lane that cannot be built is a NAMED fallback to one lane
(today's path) by group vote at construction (``FORMHP-PDCONC-LANE FALLBACK``), never a dead boot. ``ready()`` answers the
scheduler: lane D built, decode graph against lane D, peers agreed.

Fremdprojekte: Basalt @ b9f9b125 (MIT) is the model (prefill on its own stream beside the decode windows); nothing is copied
from it here -- the lane is our exchange protocol's own extension.
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import functools
import logging
import os
import threading
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import torch

try:   # review-relocev-s0s3-1109 B4 (std-lib-only module; resolved once, never per round)
    from flliper.srt.layers.moe.formhp_cascade_wake import lane_end as _CW_LANE_END
except Exception:  # noqa: BLE001
    _CW_LANE_END = None

from flliper.srt.layers.moe.formhp_exchange import (
    FormhpExchangeGeometry,
    FormhpExchangeV2,
    FormhpShapeMismatch,
    FormhpTransportUnusable,
)

logger = logging.getLogger(__name__)


class FormhpLaneFatal(RuntimeError):
    """formhp-pdconc1b-fixlane-1030 (Q1 S7): a lane-P round broke mid-way (``abort`` with lane P's cursor broken or mid-round):
    the peers wait inside that round and the host's boundary view stays "mid round" for good -- swap cascade, KV grow and
    hand-back would stand while decode ran on. The next round start of ANY lane raises this instead: a named end, not a half
    freeze."""

__all__ = [
    "ENV", "MARK", "LANE_P", "LANE_D", "LANE_ALIGN", "enabled", "FormhpLaneGeometry", "lane_base_of", "lane_geometry",
    "geometry_with_lane", "lane_extra_bytes", "check_lane_layout", "LaneTransport", "make_lane_exchange", "clone_exchange",
    "declaration", "use_lane", "forced_lane", "HostLanes", "PeerLanes", "ready", "install_host", "host_lanes", "clear",
    "fence_p", "edit_section", "decode_runtime", "prefill_runtime", "booked_bytes", "vote", "byte_check", "host_exchanges",
    "abort", "FormhpLaneFatal",
]

ENV = "FLLIPER_FORMHP_PDCONC_LANE"
MARK = "FORMHP-PDCONC-LANE"
LANE_P, LANE_D = "P", "D"
#: lane D starts on this boundary behind the control tail (page-aligned: its own cache lines, its own BAR pages)
LANE_ALIGN = 4096
#: a peer's lane-P thread polls for the next prefill round this often while idle (see PeerLanes)
P_IDLE_POLL_S = 1e-3


#: the master switch of PD-concurrency (``formhp_pdconc.on``, design section 6: 0 = the whole line off, lane included)
PDCONC_ENV = "FLLIPER_FORMHP_PDCONC"


def _raw_on(name: str) -> bool:
    v = os.environ.get(name)
    return True if v is None or not str(v).strip() else str(v).strip().lower() not in ("0", "false", "no", "off", "n")


def enabled() -> bool:
    """``FLLIPER_FORMHP_PDCONC_LANE`` (environ.py, default ON; 0/false/no/off = one lane, today's path) AND the master switch
    ``FLLIPER_FORMHP_PDCONC`` (default ON). formhp-pdconc1b-fixlane-1030 (Q1 S2): PDCONC=0 is the emergency off of the whole
    line again -- no lane, geometry / declaration / plan of before. Only the ENV of the master switch counts, not
    ``formhp_pdconc.on()`` 's runtime state (a failed self-test of one process): the geometry is sized from this answer on every
    rank and must agree across processes."""
    from flliper.srt import formhp_prefill_first as _pf

    if not _pf.pdconc_env_on():  # formhp-prefill-first-1104: also off under prefill-first (the code default), raw env, every rank alike
        return False
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_PDCONC_LANE.get())
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test): the raw env, default on
        return _raw_on(ENV)


def _align(n: int, a: int = LANE_ALIGN) -> int:
    return -(-int(n) // a) * a


# ---------------------------------------------------------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class FormhpLaneGeometry(FormhpExchangeGeometry):
    """Lane D's geometry: the slot / flag arithmetic of :class:`FormhpExchangeGeometry` with every window offset shifted by
    ``lane_base`` (see the module docstring for why the shift lives here and not in the transport). No pull area."""

    lane_base: int = 0

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.lane_base < 0 or self.lane_base % 16:
            raise FormhpShapeMismatch(f"lane_base {self.lane_base} must be >= 0 and 16-byte aligned (16 B slot stores).")

    # window-relative offsets, shifted
    def host_req_consumed_flag(self, slot: int) -> int:
        return self.lane_base + super().host_req_consumed_flag(slot)

    def host_part_arrive_flag(self, seat: int, slot: int) -> int:
        return self.lane_base + super().host_part_arrive_flag(seat, slot)

    def host_part_slot(self, seat: int, slot: int) -> int:
        return self.lane_base + super().host_part_slot(seat, slot)

    def peer_req_arrive_flag(self, slot: int) -> int:
        return self.lane_base + super().peer_req_arrive_flag(slot)

    def peer_part_consumed_flag(self, slot: int) -> int:
        return self.lane_base + super().peer_part_consumed_flag(slot)

    def peer_req_slot(self, slot: int) -> int:
        return self.lane_base + super().peer_req_slot(slot)

    def peer_out_consumed_flag(self, slot: int) -> int:
        raise FormhpTransportUnusable(f"{MARK}: lane D has no pull area (decode partials are pushed)")

    def peer_out_slot(self, slot: int) -> int:
        raise FormhpTransportUnusable(f"{MARK}: lane D has no pull area (decode partials are pushed)")

    @property
    def pull_depth(self) -> int:
        return 0

    @property
    def required_host_window_bytes(self) -> int:
        return self.lane_base + super().required_host_window_bytes

    @property
    def required_peer_window_bytes(self) -> int:
        return self.lane_base + super().required_peer_window_bytes

    @property
    def lane_end(self) -> int:
        """The first byte behind lane D on either side (host partial inbox / peer request inbox)."""
        return max(self.required_host_window_bytes, self.required_peer_window_bytes)


def lane_base_of(geom_p: FormhpExchangeGeometry, max_cells: Optional[int] = None) -> int:
    """Where lane D starts: page-aligned behind the control tail of lane P's window (``ControlLayout.of``)."""
    from flliper.srt.layers.moe.formhp_control import DEFAULT_MAX_CELLS, ControlLayout

    lay = ControlLayout.of(geom_p, int(max_cells) if max_cells is not None else DEFAULT_MAX_CELLS)
    return _align(lay.end)


def prefill_peers_of(geom: FormhpExchangeGeometry, cards: Sequence[Any]) -> Tuple[int, ...]:
    """formhp-v100-1106: the peers of lane P -- the seats whose card takes prefill rows
    (``formhp_topology.PeerCard.prefill``; the x4 V100 takes none), as ranks in seat order. Cards for fewer / more seats than the
    geometry refuse by name; no prefill seat at all refuses (a prefill window needs a partner or none of the experts it holds)."""
    from flliper.srt import formhp_topology as _topo

    order = tuple(sorted(geom.peers))
    if len(cards) != len(order):
        raise FormhpShapeMismatch(f"{MARK}: {len(cards)} partner cards for the {len(order)} seats {order}")
    seats = _topo.prefill_seats(cards)
    if not seats:
        raise FormhpShapeMismatch(f"{MARK}: no partner card takes prefill rows ({_topo.cards_line(cards)})")
    return tuple(order[s] for s in seats)


def apply_prefill_seats(ex: Any, cards: Sequence[Any]) -> Tuple[int, ...]:
    """Lane P's seat selection on an exchange (``FormhpExchangeV2.set_prefill_peers``): its prefill windows put to and collect from
    the prefill seats only; decode windows (and lane D) keep every seat. Every card prefill: nothing changes (the v2 exchange)."""
    peers = prefill_peers_of(ex.geometry, cards)
    ex.set_prefill_peers(peers)
    return peers


def lane_geometry(geom_p: FormhpExchangeGeometry, max_cells: Optional[int] = None,
                  rows: Optional[int] = None) -> FormhpLaneGeometry:
    """Lane D for lane P's geometry: same hidden / top_k / dtype / layers / partial precisions, ``rows`` (default lane P's
    ``max_decode_rows``) as both its decode rows and its sub-chunk rows, ``buffer_depth`` 1, ``window_bytes`` large enough for
    both lanes (``geometry_with_lane`` grows lane P's to the same value)."""
    if isinstance(geom_p, FormhpLaneGeometry):
        raise FormhpShapeMismatch(f"{MARK}: lane_geometry takes lane P's geometry, not a lane geometry")
    r = int(rows) if rows is not None else int(geom_p.max_decode_rows)
    if r < 1:
        raise FormhpShapeMismatch(f"{MARK}: lane D rows must be >= 1, got {r}")
    base = lane_base_of(geom_p, max_cells)
    kw = dict(host_rank=geom_p.host_rank, peers=tuple(geom_p.peers), hidden_size=geom_p.hidden_size, top_k=geom_p.top_k,
              dtype_bytes=geom_p.dtype_bytes, max_decode_rows=r, prefill_sub_chunk_rows=r, buffer_depth=1,
              layers_per_round=geom_p.layers_per_round, max_uses_per_window=geom_p.max_uses_per_window,
              prefill_partial_bytes=geom_p.prefill_partial_bytes, decode_partial_bytes=geom_p.decode_partial_bytes,
              lane_base=base)
    probe = FormhpLaneGeometry(window_bytes=max(1, int(geom_p.window_bytes)), **kw)
    return FormhpLaneGeometry(window_bytes=max(int(geom_p.window_bytes), probe.lane_end), **kw)


def geometry_with_lane(geom_p: FormhpExchangeGeometry, max_cells: Optional[int] = None,
                       rows: Optional[int] = None) -> FormhpExchangeGeometry:
    """Lane P's geometry with ``window_bytes`` grown to hold lane D behind the control tail (P's slots, its pull area and the
    control tail do not move: their offsets do not depend on ``window_bytes``). Host and peer windows are sized from this one
    number (``select_exchange_link(window_bytes)``), so both sides grow."""
    return dataclasses.replace(geom_p, window_bytes=lane_geometry(geom_p, max_cells, rows).window_bytes)


def lane_extra_bytes(geom_p: FormhpExchangeGeometry, max_cells: Optional[int] = None, rows: Optional[int] = None) -> int:
    """By how many bytes lane D grows the window (what the plan books, ``booked_bytes``)."""
    return max(0, lane_geometry(geom_p, max_cells, rows).window_bytes - int(geom_p.window_bytes))


def booked_bytes(hidden: int = 2560, top_k: int = 10, rows: int = 64) -> int:
    """The plan's booking of lane D per window (host region and each peer region): page pad + the larger side at the largest
    door slot (``formhp_rows.DOOR_ADAPTER_MAX_ROWS`` = 64 rows) -- an upper bound of :func:`lane_extra_bytes` on the NF model.
    0 while the switch is off. Pure arithmetic (the plan is solved before any exchange exists)."""
    if not enabled():
        return 0
    from flliper.srt.formhp_plan import pdconc_lane_bytes

    return pdconc_lane_bytes(hidden=hidden, top_k=top_k, rows=rows)


def check_lane_layout(geom_p: FormhpExchangeGeometry, geom_d: FormhpLaneGeometry,
                      max_cells: Optional[int] = None) -> Optional[str]:
    """The construction self-test of the layout (pure): None = lane D lies behind lane P's slots, pull area and control tail and
    inside the window; else the named reason."""
    from flliper.srt.layers.moe.formhp_control import DEFAULT_MAX_CELLS, ControlLayout

    lay = ControlLayout.of(geom_p, int(max_cells) if max_cells is not None else DEFAULT_MAX_CELLS)
    p_end = max(geom_p.required_host_window_bytes, geom_p.required_peer_window_bytes, lay.end)
    if geom_p.pull_depth:
        p_end = max(p_end, geom_p.peer_out_slot(geom_p.pull_depth - 1) + geom_p.pull_slot_bytes)
    if geom_d.lane_base < p_end:
        return f"lane D starts at {geom_d.lane_base} B, inside lane P's region (ends at {p_end} B)"
    if geom_d.lane_end > int(geom_p.window_bytes):
        return (f"lane D ends at {geom_d.lane_end} B but lane P's window is {geom_p.window_bytes} B (the geometry was not sized "
                "with geometry_with_lane)")
    if geom_d.window_bytes > int(geom_p.window_bytes):
        return f"lane D's window_bytes {geom_d.window_bytes} exceed lane P's {geom_p.window_bytes}"
    if geom_d.host_part_slot(0, 0) % 16 or geom_d.peer_req_slot(0) % 16:
        return f"lane D's payload slots are not 16-byte aligned ({geom_d.host_part_slot(0, 0)}, {geom_d.peer_req_slot(0)})"
    for name in ("hidden_size", "top_k", "dtype_bytes", "layers_per_round", "max_uses_per_window", "host_rank"):
        if getattr(geom_d, name) != getattr(geom_p, name):
            return f"lane D's {name} {getattr(geom_d, name)} != lane P's {getattr(geom_p, name)}"
    if tuple(geom_d.peers) != tuple(geom_p.peers):
        return f"lane D's peers {geom_d.peers} != lane P's {geom_p.peers}"
    return None


# ---------------------------------------------------------------------------------------------------------------------------
# transport + exchange
# ---------------------------------------------------------------------------------------------------------------------------
class LaneTransport:
    """A separate transport instance that lands in lane P's window memory. Everything is delegated to ``inner`` (put, set_flag,
    put_parts, get, read_flag, graph_window_ptr, route_names, ...); only ``local_window`` is answered here: it returns the SAME
    window tensor lane P uses (checked by pointer), so lane D's offsets (absolute, :class:`FormhpLaneGeometry`) address the
    right bytes on every transport kind -- the in-process fabric (whose ``local_window`` would register a fresh window), the
    BAR1 region (``region.tensor[:n]``), the host-staged shared file (``windows.view(rank)``) and the routed transport."""

    def __init__(self, inner: Any, window: torch.Tensor):
        if inner is None:
            raise FormhpTransportUnusable(f"{MARK}: no transport instance for the lane (make_transport returned None)")
        self.inner = inner
        self._lane_window = window

    def local_window(self, nbytes: int) -> torch.Tensor:
        w = self._lane_window
        if w.numel() < int(nbytes):
            raise FormhpTransportUnusable(f"{MARK}: lane P's window is {w.numel()} B, the lane needs {nbytes} B")
        from flliper.srt.layers.moe.formhp_transport import FabricTransport

        lw = getattr(self.inner, "local_window", None)
        if callable(lw) and not isinstance(self.inner, FabricTransport):
            got = lw(int(w.numel()))  # binds the instance's own read path (read_flag) to the window
            if int(got.data_ptr()) != int(w.data_ptr()):
                raise FormhpTransportUnusable(
                    f"{MARK}: {type(self.inner).__name__}.local_window gave a different window ({hex(int(got.data_ptr()))}) "
                    f"than lane P's ({hex(int(w.data_ptr()))}): the lane would write foreign memory")
        return w

    def read_flag(self, offset: int) -> int:
        f = getattr(self.inner, "read_flag", None)
        if f is not None:
            try:
                return int(f(offset))
            except RuntimeError:
                pass  # "read_flag before local_window": the fabric-style transports read their registered window
        return int(self._lane_window[offset: offset + 4].view(torch.uint32).item())

    def __getattr__(self, name: str) -> Any:
        if name in ("inner", "_lane_window"):
            raise AttributeError(name)
        return getattr(self.inner, name)


def clone_exchange(ex: FormhpExchangeV2, make_transport: Callable[[int], Any], geometry: Optional[FormhpExchangeGeometry] = None
                   ) -> FormhpExchangeV2:
    """A second exchange over ``ex``'s window with its OWN transport instance (``geometry`` default: ``ex``'s). Used for lane D
    (lane geometry) and for the control channel (same geometry as lane P: the control tail's records / acks then never share a
    transport instance with a lane's puts)."""
    g = geometry if geometry is not None else ex.geometry
    t = LaneTransport(make_transport(ex.rank), ex.window)
    out = FormhpExchangeV2(t, g, ex.rank, dtype=ex.dtype, counter_start=0, clock=ex.clock)
    if int(out.window.data_ptr()) != int(ex.window.data_ptr()):
        raise FormhpTransportUnusable(f"{MARK}: the clone's window is not lane P's window")
    if out.exchange_mode != ex.exchange_mode:
        raise FormhpTransportUnusable(f"{MARK}: the clone's mode {out.exchange_mode!r} differs from lane P's {ex.exchange_mode!r}")
    out.liveness = ex.liveness
    out.liveness_every_s = ex.liveness_every_s
    return out


def make_lane_exchange(ex_p: FormhpExchangeV2, make_transport: Callable[[int], Any], *, max_cells: Optional[int] = None,
                       rows: Optional[int] = None) -> FormhpExchangeV2:
    """Lane D's exchange next to lane P's ``ex_p``: lane geometry, its own transport instance, its own flags (zeroed here, on this
    rank's own window, before the boot agreement -- no remote write can arrive earlier). Refuses by name when lane P's window
    was not sized for it or the layout overlaps."""
    geom_d = lane_geometry(ex_p.geometry, max_cells, rows)
    why = check_lane_layout(ex_p.geometry, geom_d, max_cells)
    if why is not None:
        raise FormhpShapeMismatch(f"{MARK}: {why}")
    if ex_p.exchange_mode != "put":
        raise FormhpTransportUnusable(f"{MARK}: lane D needs the put + flag mode, lane P runs {ex_p.exchange_mode!r}")
    ex_d = clone_exchange(ex_p, make_transport, geom_d)
    _zero_lane_flags(ex_d)
    return ex_d


def _zero_lane_flags(ex_d: FormhpExchangeV2) -> None:
    g: FormhpLaneGeometry = ex_d.geometry  # type: ignore[assignment]
    n = g.host_flag_bytes if ex_d.is_host else g.peer_flag_bytes
    a = g.lane_base
    w = ex_d.window
    w[a: a + n].zero_()
    if getattr(w, "is_cuda", False):
        torch.cuda.current_stream(w.device).synchronize()


def declaration(geom_d: Optional[FormhpLaneGeometry]) -> Dict[str, Any]:
    """What every rank declares about lane D (``formhp_declaration`` key ``pdconc_lane``): equal on every rank or the boot refuses."""
    if geom_d is None:
        return {"on": False}
    return {"on": True, "lane_base": int(geom_d.lane_base), "rows": int(geom_d.max_decode_rows),
            "buffer_depth": int(geom_d.buffer_depth), "window_bytes": int(geom_d.window_bytes)}


def vote(gather: Optional[Callable[[Any], Any]], why: Optional[str]) -> Optional[str]:
    """One boot-time group vote on the lane (the construction's ``gather`` = all_gather_object): None = every rank builds it, else
    the joined reasons (every rank then stays on one lane). ``gather`` None (a single-rank test) = the local verdict."""
    if gather is None:
        return why
    votes = list(gather({"pdconc_lane_vote": why or ""}))
    bad = [f"rank {r}: {v.get('pdconc_lane_vote')}" for r, v in enumerate(votes)
           if isinstance(v, dict) and v.get("pdconc_lane_vote")]
    return "; ".join(bad) if bad else None


#: bytes of the boot byte check per direction and edge (lane D's slot 0 payload area)
CHECK_BYTES = 64


def byte_check(ex_d: FormhpExchangeV2, gather: Optional[Callable[[Any], Any]]) -> Optional[str]:
    """COLLECTIVE boot self-test of lane D on the REAL transport (after every rank built its lane: the caller's vote is the
    barrier): the host puts ``check_pattern(host, peer)`` into each peer's lane-D request slot, each peer puts
    ``check_pattern(peer, host)`` into its lane-D partial slot of the host window -- the far end of the grown window, through the
    lane's own transport instance -- then every rank compares the bytes that landed in its own window, zeroes them and votes.
    None = every byte arrived on every rank; else the joined reasons (the same on every rank). ``gather`` None = local only."""
    from flliper.srt.layers.moe.formhp_transport import check_pattern

    g: FormhpLaneGeometry = ex_d.geometry  # type: ignore[assignment]
    rank, host, peers = ex_d.rank, g.host_rank, sorted(g.peers)
    win = ex_d.window
    dev = win.device if getattr(win, "is_cuda", False) else None
    inner_dev = getattr(getattr(ex_d.transport, "inner", None), "device", None)
    why = ""
    try:
        if rank == host:
            for p in peers:
                ex_d._put_payload(p, check_pattern(host, p, CHECK_BYTES).to(dev or "cpu"), g.peer_req_slot(0))
        else:
            seat = g.seat_of(rank)
            ex_d._put_payload(host, check_pattern(rank, host, CHECK_BYTES).to(dev or "cpu"), g.host_part_slot(seat, 0))
        if torch.cuda.is_available() and (dev is not None or inner_dev is not None or torch.cuda.is_initialized()):
            torch.cuda.synchronize()  # every stream of this card: the BAR1 posted writes, a host-staged route's own D2H stream
        sync = getattr(getattr(ex_d.transport, "inner", None), "sync", None)
        if callable(sync):
            sync()
    except Exception as exc:  # noqa: BLE001 -- reported through the vote
        why = f"put: {type(exc).__name__}: {exc}"
    first = list(gather({"pdconc_lane_put": why})) if gather is not None else [{"pdconc_lane_put": why}]
    bad = [f"rank {r}: {v.get('pdconc_lane_put')}" for r, v in enumerate(first) if isinstance(v, dict) and v.get("pdconc_lane_put")]
    if bad:
        return "lane byte check " + "; ".join(bad)
    try:
        if rank == host:
            spans = [(g.host_part_slot(g.seat_of(p), 0), check_pattern(p, host, CHECK_BYTES)) for p in peers]
        else:
            spans = [(g.peer_req_slot(0), check_pattern(host, rank, CHECK_BYTES))]
        for off, want in spans:
            got = win[off: off + CHECK_BYTES].detach().cpu()
            if not torch.equal(got, want):
                why = f"{int((got != want).sum())} of {CHECK_BYTES} bytes differ at window offset {off}"
                break
        for off, _want in spans:
            win[off: off + CHECK_BYTES].zero_()
        if dev is not None:
            torch.cuda.synchronize()
    except Exception as exc:  # noqa: BLE001
        why = f"compare: {type(exc).__name__}: {exc}"
    res = vote(gather, why or None)
    return None if res is None else "lane byte check " + res


# ---------------------------------------------------------------------------------------------------------------------------
# lane choice
# ---------------------------------------------------------------------------------------------------------------------------
_FORCED: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("formhp_lane_forced", default=None)


@contextlib.contextmanager
def use_lane(lane: str):
    """Run the windows of this context on ``lane`` (the prefill thread of stage 1b sets ``LANE_P``; a ContextVar, so a new
    thread starts without it -- set it inside the thread)."""
    if lane not in (LANE_P, LANE_D):
        raise ValueError(f"{MARK}: unknown lane {lane!r}")
    tok = _FORCED.set(lane)
    try:
        yield
    finally:
        _FORCED.reset(tok)


def forced_lane() -> Optional[str]:
    return _FORCED.get()


def _rt_device(rt: Any) -> Optional[torch.device]:
    """formhp-pdconc1b-fixlane-1030 (Q1 S5): the device a lane runtime's rounds run on -- the device its tier map lives on (the map
    a round reads; host and peer runtime), else the peer runtime's ``device``, else the window's. NOT the window alone: a
    host-staged / routed transport has a CPU window while the rounds (and the tier-map reads R-L2 / R-L3 / R-L5 order) run on a
    CUDA stream."""
    for get in (lambda: rt.tier_map.tier_of.device, lambda: rt.device, lambda: rt.exchange.window.device):
        try:
            d = get()
        except Exception:  # noqa: BLE001 -- that attribute does not exist on this runtime
            continue
        if d is not None:
            return torch.device(d)
    return None


def _cuda_event_here(dev: Optional[Any] = None) -> Optional[Any]:
    """An event on this thread's current stream of ``dev`` (a device, or a tensor whose device counts) -- only when ``dev`` is a
    CUDA device (a CPU runtime has no stream to order; no CUDA context is ever created for it)."""
    if dev is None:
        return None
    if isinstance(dev, torch.Tensor):
        dev = dev.device
    try:
        dev = torch.device(dev)
    except Exception:  # noqa: BLE001
        return None
    if dev.type != "cuda":
        return None
    try:
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream(dev))
        return ev
    except Exception:  # noqa: BLE001 -- no current CUDA context on this thread: nothing to order
        return None


def _wait_event(ev: Optional[Any]) -> None:
    if ev is None:
        return
    try:
        torch.cuda.current_stream().wait_event(ev)
    except Exception:  # noqa: BLE001
        ev.synchronize()


def _event_done(ev: Any) -> bool:
    """True when ``ev`` 's work is complete (a wait on it would be a no-op); False when unknown / pending. Never blocks."""
    q = getattr(ev, "query", None)
    if q is None:
        return False
    try:
        return bool(q())
    except Exception:  # noqa: BLE001
        return False


def _stream_key() -> Any:
    """This thread's current CUDA stream (the identity a once-per-stream event wait is keyed by); None when unknown."""
    try:
        return int(torch.cuda.current_stream().cuda_stream)
    except Exception:  # noqa: BLE001
        return None


class _OnceEvent:
    """formhp-pdconc1b-fixlane-1030 (Q1 S8.1): an ordering event that every STREAM waits on once, not every round. A stream that
    waited on it is ordered behind it for good; a completed event (``query()``) is dropped -- before, ``ctrl_event`` /
    ``apply_event`` were never reset and every round (host) / begin (peer) issued a ``cudaStreamWaitEvent`` on a long-done event.
    Not thread-safe by itself: the owner holds its lock around :meth:`set` / :meth:`wait`."""

    __slots__ = ("ev", "waited")

    def __init__(self) -> None:
        self.ev: Optional[Any] = None
        self.waited: set = set()

    def set(self, ev: Optional[Any]) -> None:
        """A new event, recorded on THIS thread's current stream (which is therefore ordered behind it already)."""
        self.ev = ev
        self.waited = set()
        key = _stream_key() if ev is not None else None
        if key is not None:
            self.waited.add(key)

    def wait(self) -> bool:
        """Order this thread's current stream behind the event (once per stream). True = a device wait was issued."""
        ev = self.ev
        if ev is None:
            return False
        if _event_done(ev):
            self.ev = None
            self.waited = set()
            return False
        key = _stream_key()
        if key is not None and key in self.waited:
            return False
        _wait_event(ev)
        if key is not None:
            self.waited.add(key)
        return True


# ---------------------------------------------------------------------------------------------------------------------------
# host side
# ---------------------------------------------------------------------------------------------------------------------------
class HostLanes:
    """The host's two lane runtimes (``FormhpHostRuntime`` each with its own exchange and cursor) and the rules between them.

    ``runtime_for(rows)`` picks the lane of a round (R-L1); ``mid_round_layer()`` is what ``FormhpHostRuntime.next_layer``
    answers with lanes (R-L2: 0 only when no lane has a round open); ``begin`` / ``end`` bracket a lane's round (called by the
    runtimes); ``lock`` serializes the swap tick + round start of the lanes and the KV-elastic map edits (R-L5)."""

    def __init__(self, rt_p: Any, rt_d: Any, *, control_exchange: Optional[FormhpExchangeV2] = None):
        self.rt: Dict[str, Any] = {LANE_P: rt_p, LANE_D: rt_d}
        self.lock = threading.RLock()
        self._open: Dict[str, bool] = {LANE_P: False, LANE_D: False}
        self.p_end_event: Optional[Any] = None
        self._ctrl = _OnceEvent()
        self.fatal: Optional[str] = None
        self.control_exchange = control_exchange
        self.agreed = False
        self.graph_on_d = False
        self.why_not_ready: Optional[str] = "construction not finished"
        self.stats = {"rounds_P": 0, "rounds_D": 0, "ctrl_orders": 0, "fence_p": 0, "publish_refused": 0, "ready_refused": 0}
        for lane, rt in self.rt.items():
            rt.lanes = self
            rt.lane = lane
        rt_p.lane_no_door = True  # R-L4

    @property
    def max_d_rows(self) -> int:
        return int(self.rt[LANE_D].exchange.geometry.max_decode_rows)

    def lane_for(self, rows: int) -> str:
        f = _FORCED.get()
        if f is not None:
            return f
        return LANE_D if 0 < int(rows) <= self.max_d_rows else LANE_P

    def runtime_for(self, rows: int) -> Any:
        return self.rt[self.lane_for(rows)]

    def is_open(self, lane: str) -> bool:
        return bool(self._open[lane])

    def any_open(self) -> bool:
        return any(self._open.values())

    def mid_round_layer(self) -> int:
        for lane in (LANE_P, LANE_D):
            nl = int(self.rt[lane]._cursor.next_layer)
            if nl:
                return nl
        return 1 if self.any_open() else 0

    def publish_block(self, count: str = "publish_refused") -> Optional[str]:
        """``HostControl.gate``: why a record may not go out NOW (R-L2), or None. ``count`` (formhp-r4div-1103): the counter a refusal
        bumps -- ``publish_refused`` for send / preflight (a record really refused), ``ready_refused`` for the KV-elastic ``ready()``
        query (asked on every tick before an edit; it used to inflate ``publish_refused``)."""
        if self.fatal is not None:
            self.stats[count] = self.stats.get(count, 0) + 1
            return f"lanes fatal: {self.fatal}"
        open_ = [lane for lane in (LANE_P, LANE_D) if self._open[lane]]
        if open_:
            self.stats[count] = self.stats.get(count, 0) + 1
            return f"lane {'/'.join(open_)} has a round open"
        return None

    @property
    def ctrl_event(self) -> Optional[Any]:
        """The event behind the last control record's puts (None = none, or complete)."""
        return self._ctrl.ev

    def begin(self, lane: str) -> None:
        with self.lock:
            if self.fatal is not None:
                raise FormhpLaneFatal(f"{MARK}: {self.fatal}")
            self._open[lane] = True
            # R-L2: the record went out on another lane's stream: this round's requests after it (once per stream, S8.1)
            if self._ctrl.wait():
                self.stats["ctrl_orders"] += 1

    def end(self, lane: str) -> None:
        ev = _cuda_event_here(_rt_device(self.rt[lane])) if lane == LANE_P else None
        with self.lock:
            self._open[lane] = False
            self.stats[f"rounds_{lane}"] += 1
            if lane == LANE_P:
                self.p_end_event = ev
        if _CW_LANE_END is not None:   # review-relocev-s0s3-1109 B4: the event that ends a safe-point step's wait for the open lane (no deadline); one flag read, no import in the round path
            _CW_LANE_END()

    def note_control_sent(self) -> None:
        """``HostControl.after_send``: an event behind the record's puts on this thread's stream (R-L2)."""
        ev = _cuda_event_here(_rt_device(self.rt[LANE_P]))
        with self.lock:
            self._ctrl.set(ev)

    def fence_p(self) -> bool:
        """R-L5: the last lane-P round's device work is complete (host wait on its event). True when there was one."""
        ev = self.p_end_event
        if ev is None:
            return False
        ev.synchronize()
        self.stats["fence_p"] += 1
        return True

    def locked(self, fn: Optional[Callable[..., Any]]) -> Optional[Callable[..., Any]]:
        """``fn`` under :attr:`lock` (the control verify / heat observer shared by both lanes)."""
        if fn is None:
            return None

        @functools.wraps(fn)
        def run(*a: Any, **k: Any) -> Any:
            with self.lock:
                return fn(*a, **k)

        return run

    def share_hooks(self) -> None:
        """Copy lane P's runtime hooks (swap tick, ack verify, heat observer, swap bytes) to lane D's runtime, the shared ones under
        the lock. Called once after the cascade / lockstep wiring."""
        p, d = self.rt[LANE_P], self.rt[LANE_D]
        for name in ("round_start", "round_start_deferred", "round_grant", "swap_bytes_source"):
            setattr(d, name, getattr(p, name, None))
        ver = getattr(p, "after_layer0", None)
        if ver is not None and not getattr(ver, "_formhp_lane_locked", False):
            ver = self.locked(ver)
            ver._formhp_lane_locked = True  # type: ignore[attr-defined]
        p.after_layer0 = d.after_layer0 = ver
        obs = getattr(p, "observe", None)
        if obs is not None and not isinstance(obs, _LockedObserver):
            obs = _LockedObserver(obs, self.lock)
        p.observe = d.observe = obs

    def line(self) -> str:
        g = self.rt[LANE_D].exchange.geometry
        return (f"{MARK} host lanes P+D: lane D base={g.lane_base} rows={g.max_decode_rows} depth={g.buffer_depth} "
                f"window_bytes={g.window_bytes} graph_on_d={int(self.graph_on_d)} agreed={int(self.agreed)}")


class _LockedObserver:
    """The heat observer of both lanes under the lanes' lock (its ``counts`` / ``counts_all`` too)."""

    def __init__(self, inner: Any, lock: Any):
        self._inner = inner
        self._lock = lock
        self._wrapped: Dict[str, Any] = {}

    def __call__(self, *a: Any, **k: Any) -> Any:
        with self._lock:
            return self._inner(*a, **k)

    def __getattr__(self, name: str) -> Any:
        """A callable attribute of the observer under the lock -- wrapped ONCE per name and kept (formhp-pdconc1b-fixlane-1030,
        Q1 S8.2: before, every access built a new closure). A non-callable attribute is read live (``counts`` may be rebound).
        A bound method is re-wrapped only when the observer rebinds that attribute to another function."""
        if name in ("_inner", "_lock", "_wrapped"):
            raise AttributeError(name)  # not set yet (copy / unpickle): never recurse
        v = getattr(self._inner, name)
        if not callable(v):
            return v
        hit = self._wrapped.get(name)
        key = (getattr(v, "__func__", v), getattr(v, "__self__", None))
        if hit is not None and hit[0] == key:
            return hit[1]

        @functools.wraps(v)
        def run(*a: Any, **k: Any) -> Any:
            with self._lock:
                return v(*a, **k)

        self._wrapped[name] = (key, run)
        return run


# ---------------------------------------------------------------------------------------------------------------------------
# peer side
# ---------------------------------------------------------------------------------------------------------------------------
class PeerLanes:
    """A peer's two lane runtimes (``FormhpPeerRuntime`` each): lane D on the main thread (graph / C++ engine), lane P on
    :meth:`start_p` 's thread with its own CUDA stream. Applies control records by R-L3."""

    def __init__(self, rt_d: Any, rt_p: Any, *, wait_s: float = 2e-4):
        self.rt: Dict[str, Any] = {LANE_D: rt_d, LANE_P: rt_p}
        self.cond = threading.Condition(threading.RLock())
        self._open: Dict[str, bool] = {LANE_D: False, LANE_P: False}
        self._apply = _OnceEvent()
        self.end_event: Dict[str, Optional[Any]] = {LANE_D: None, LANE_P: None}
        self.wait_s = float(wait_s)
        self.p_thread: Optional[threading.Thread] = None
        self.p_error: Optional[BaseException] = None
        #: formhp-idleloop-1112: lane P's failure is an EVENT for lane D (key -> callable): the peer graph's period-free wait releases its idle armed round, the blocked classic
        #: wait wakes, and ``stop()`` (which carries ``p_error``) ends the serve loop -- before, only a 2 ms tick looked at ``p_error``
        self.p_error_hooks: Dict[Any, Callable[[], None]] = {}
        #: formhp-idleloop-1112 (review B): the same for ``stop_p`` -- lane D's end must reach lane P's period-free wait (``p_stop`` is a plain Event nobody waits on)
        self.p_stop_hooks: Dict[Any, Callable[[], None]] = {}
        self.p_stop = threading.Event()
        self.stats = {"applied_D": 0, "applied_P": 0, "deferred": 0, "begin_waits": 0, "rounds_D": 0, "rounds_P": 0,
                      "passed_pending": 0, "applied_beside_open": 0}
        for lane, rt in self.rt.items():
            rt.lanes = self
            rt.lane = lane
            # formhp-relocev-1109 S1b: the control's early ack (its waiter thread, at the end of an asynchronous LAND / PREPARE / STAGE) takes THIS condition's lock:
            # one acker per record, serialised with R-L3's applies and ``_apply_beside_open``
            _bind = getattr(getattr(rt, "control", None), "bind_ack_lock", None)
            if callable(_bind):
                _bind(self.cond)
        # the lane-P thread's idle poll (between prefill rounds, i.e. during pure decode) shares the GIL with lane D's Python: 1 ms
        # instead of 0.2 ms (a prefill round takes seconds; its start is late by <= 1 ms)
        if hasattr(rt_p, "idle_poll_s"):
            rt_p.idle_poll_s = max(float(rt_p.idle_poll_s), P_IDLE_POLL_S)

    @staticmethod
    def _other(lane: str) -> str:
        return LANE_P if lane == LANE_D else LANE_D

    def is_open(self, lane: str) -> bool:
        return bool(self._open[lane])

    def apply_control(self, rt: Any) -> int:
        """R-L3: apply pending records from ``rt`` 's lane thread while the other lane is closed; 0 = nothing / deferred."""
        ctl = getattr(rt, "control", None)
        if ctl is None:
            return 0
        with self.cond:
            other = self._other(rt.lane)
            if self._open[other]:
                return self._apply_beside_open(ctl)
            fin_due = getattr(ctl, "_inflight", None) is not None
            if not ctl.pending() and not fin_due:
                return 0  # Q1 pdconc1b R2-2: no record, no finished copy -> no wait on the other lane's (stale) end event
            _wait_event(self.end_event[other])  # the other lane's last round read the map on its stream
            n = int(ctl.apply_pending())
            if n:
                self.stats[f"applied_{rt.lane}"] += n
                self._apply.set(_cuda_event_here(_rt_device(rt)))
                self.cond.notify_all()
            return n

    def _apply_beside_open(self, ctl: Any) -> int:
        """Q1 pdconc1b R2-1 (30.10.): with the OTHER lane open, apply what changes no map -- the ack of an asynchronous copy that
        finished (``_finish_inflight``: digest + ack, the map untouched) and a pending record that does not hold rounds (a PREPARE,
        ``kind_holds_rounds``: its copy-out only READS expert slots into the mailbox / BAR1 UP slots, the same argument as
        :meth:`begin`). Only a COMMIT / LAND waits for a boundary with the other lane closed (R-L3). Before, every record waited:
        the PREPARE of a P chunk's round start was applied only after the first D round of the next decode turn, so the cascade
        made at most one step per chunk + turn and the chunk room's await_prepare_ack refused 'not acked' (formb82/168 class).
        A control without ``pending_holds_rounds`` / ``_finish_inflight`` (foreign / test) keeps the conservative rule. Caller
        holds ``cond``."""
        holds = getattr(ctl, "pending_holds_rounds", None)
        fin = getattr(ctl, "_finish_inflight", None)
        one = getattr(ctl, "_apply_one", None)
        if holds is None or fin is None or one is None:
            if ctl.pending():
                self.stats["deferred"] += 1
            return 0
        n = int(fin())
        if ctl.pending() and not holds():
            n += int(one())
        if n:
            self.stats["applied_beside_open"] += n
            self.cond.notify_all()
        if ctl.pending():
            self.stats["deferred"] += 1
        return n

    def begin(self, rt: Any, stop: Optional[Callable[[], bool]] = None) -> bool:
        """``rt`` 's lane starts a round: never while a map-relevant record is pending (it waits for the other lane's round to
        end, then applies). False = ``stop()`` turned true while waiting.

        formhp-pdconc1b-fixlane-1030 (Q1 MUSS 1): only a record that holds rounds (``formhp_control.kind_holds_rounds``: COMMIT /
        LAND -- the same rule as ``PeerControl.ack_due``, which also releases the pre-armed lane-D round on it) makes the lane
        wait for the other lane. A pending PREPARE changes nothing a round reads (see ``kind_holds_rounds``): with the other lane
        open the round starts at once and the PREPARE stays pending until a boundary with the other lane closed applies it
        (R-L3 for the apply is unchanged). Before, a PREPARE behind a pre-armed lane-D round (which never releases on a
        PREPARE) held every lane-P round up to ``idle_release_s`` (0.5 s), with PREARM_IDLE_S=0 up to the deadline. A control
        without ``pending_holds_rounds`` (a foreign / test control) keeps the conservative rule: every pending record holds."""
        ctl = getattr(rt, "control", None)
        holds = getattr(ctl, "pending_holds_rounds", None)
        waited = False
        with self.cond:
            while ctl is not None and ctl.pending():
                if not self._open[self._other(rt.lane)]:
                    self.apply_control(rt)
                    continue
                if holds is not None and not holds():
                    self.stats["passed_pending"] += 1
                    break
                waited = True
                if stop is not None and stop():
                    return False
                self.cond.wait(self.wait_s)
            self._open[rt.lane] = True
            self._apply.wait()  # the record was applied on the other lane's stream: this round after it (once per stream, S8.1)
        if waited:
            self.stats["begin_waits"] += 1
        return True

    @property
    def apply_event(self) -> Optional[Any]:
        """The event behind the last applied record (None = none, or complete)."""
        return self._apply.ev

    def boundary_tick(self, rt: Any, fn: Callable[[], Any]) -> bool:
        """formhp-pdconc1b-fixlane-1030 (Q1 S9): run ``fn`` (the cold ring's ``idle_tick``: give-back -> lease apply ->
        ``empty_cache``, lease / stat dicts without a lock) at ``rt`` 's round boundary only while the OTHER lane is closed too,
        under :attr:`cond` -- no lane opens a round while it runs (``begin`` takes the same condition). Like R-L3 for records:
        whichever lane reaches its boundary with the other one closed runs it. False = deferred (the other lane is open)."""
        with self.cond:
            if self._open[self._other(rt.lane)]:
                self.stats["tick_deferred"] = self.stats.get("tick_deferred", 0) + 1
                return False
            fn()
            return True

    def end(self, rt: Any) -> None:
        ev = _cuda_event_here(_rt_device(rt))
        with self.cond:
            if self._open[rt.lane]:
                self.stats[f"rounds_{rt.lane}"] += 1
            self._open[rt.lane] = False
            self.end_event[rt.lane] = ev
            self.cond.notify_all()

    # -- the lane-P thread -------------------------------------------------------------------------------------------------
    def start_p(self, should_stop: Callable[[], bool], device: Any = None) -> threading.Thread:
        """Serve lane P on its own thread (own CUDA stream on a CUDA peer) until ``should_stop()`` or :attr:`p_stop`."""
        rt_p = self.rt[LANE_P]
        rt_d = self.rt[LANE_D]
        rt_p.exchange.liveness = rt_d.exchange.liveness  # the detach board's verdict on the host, for both lanes
        stop = lambda: self.p_stop.is_set() or should_stop()  # noqa: E731

        def run() -> None:
            try:
                ctx = contextlib.nullcontext()
                dev = device
                if dev is None and getattr(rt_p, "device", None) is not None and torch.device(rt_p.device).type == "cuda":
                    dev = rt_p.device
                if dev is not None and torch.device(dev).type == "cuda":
                    torch.cuda.set_device(torch.device(dev))
                    ctx = torch.cuda.stream(torch.cuda.Stream(device=torch.device(dev)))
                with ctx, use_lane(LANE_P):
                    rt_p.serve_forever(stop)
            except BaseException as exc:  # noqa: BLE001 -- handed to the main thread, which names it
                self.p_error = exc
                logger.error("%s peer rank %s lane P thread FAILED: %s: %s", MARK, getattr(rt_p.exchange, "rank", "?"),
                             type(exc).__name__, exc)
                self._fire_p_error()

        t = threading.Thread(target=run, name="formhp-lane-p", daemon=True)
        t.start()
        self.p_thread = t
        logger.info("%s peer rank %s: lane P served on its own thread (lane D stays on the main thread)", MARK,
                    getattr(rt_p.exchange, "rank", "?"))
        return t

    def _fire_p_stop(self) -> None:
        """Lane D ends (its own exception, a normal stop): lane P's armed idle round -- waiting without a period -- is released by the same hooks a lane P failure uses, and a lane P
        loop BLOCKED in its idle wait is poked so ``stop()`` (which carries ``p_stop``) is evaluated. Never raises."""
        self.p_stop_hooks_fired = getattr(self, "p_stop_hooks_fired", 0) + 1
        try:   # poke FIRST (stop_pending is the state a round that arms next reads), then the hooks (review B')
            from flliper.srt import formhp_peerwake as _peerwake0

            pw0 = _peerwake0.peer_wake()
            if pw0 is not None:
                pw0.poke(stop=True)
        except Exception:  # noqa: BLE001
            pass
        for fn in list(self.p_stop_hooks.values()):
            try:
                fn()
            except Exception as exc:  # noqa: BLE001
                logger.warning("%s lane P stop hook failed: %s: %s", MARK, type(exc).__name__, exc)

    def _fire_p_error(self) -> None:
        """Lane P failed (its thread, after ``p_error`` is set): wake lane D wherever it waits. Never raises."""
        for fn in list(self.p_error_hooks.values()):
            try:
                fn()
            except Exception as exc:  # noqa: BLE001 -- the failure itself is already named
                logger.warning("%s lane P failure hook failed: %s: %s", MARK, type(exc).__name__, exc)
        try:
            from flliper.srt import formhp_peerwake as _peerwake

            pw = _peerwake.peer_wake()
            if pw is not None:
                pw.poke(stop=True)   # a lane D loop BLOCKED in its idle wait evaluates stop() (which carries p_error) now
        except Exception:  # noqa: BLE001
            pass

    def stop_p(self, timeout_s: float = 10.0) -> None:
        self.p_stop.set()
        self._fire_p_stop()   # formhp-idleloop-1112 (review B): ``p_stop`` is not an event for lane P's period-free wait -- wake it, or the join below runs out its timeout
        t = self.p_thread
        if t is not None:
            t.join(timeout_s)


# ---------------------------------------------------------------------------------------------------------------------------
# process state + the questions other modules ask
# ---------------------------------------------------------------------------------------------------------------------------
_HOST: Optional[HostLanes] = None
_FALLBACK: Optional[str] = None


def install_host(lanes: Optional[HostLanes], fallback: Optional[str] = None) -> None:
    global _HOST, _FALLBACK
    _HOST = lanes
    _FALLBACK = fallback


def host_lanes() -> Optional[HostLanes]:
    return _HOST


def clear() -> None:
    install_host(None, None)


def ready() -> Tuple[bool, str]:
    """The scheduler's question (stage 1b): may a prefill chunk run on lane P WHILE decode rounds run on lane D?
    True only when lane D is built on the host, the decode graph was attached to lane D (or the graph is off and the eager
    decode window runs on lane D), the peers agreed on the lane at boot and the construction self-test passed."""
    if not enabled():
        from flliper.srt import formhp_prefill_first as _pf

        return False, (_pf.pdconc_off_why() or f"{ENV}=0")
    lanes = _HOST
    if lanes is None:
        return False, _FALLBACK or "no host lanes in this process (not the Form B host, or not constructed yet)"
    if lanes.why_not_ready is not None:
        return False, lanes.why_not_ready
    return True, lanes.line()


def abort(why: str, rows: Optional[int] = None, device: Any = None) -> None:
    """Stage 1b-S's ``lane_abort(why)`` (formhp_pdconc._lane_abort): a side read on lane P failed. The lane is no longer offered
    to the scheduler (``ready()`` -> False, named). Lane P at its boundary: closed, lane D keeps decoding. A lane-P round that
    broke mid-way (cursor broken or mid-round, formhp-pdconc1b-fixlane-1030 Q1 S7): :attr:`HostLanes.fatal` -- the next round
    start of any lane raises :class:`FormhpLaneFatal` (a named end instead of a half-frozen boot). Idempotent; never raises."""
    lanes = _HOST
    try:
        if lanes is not None:
            lanes.why_not_ready = f"aborted: {why}"
            lanes.stats["aborts"] = lanes.stats.get("aborts", 0) + 1
            cur = lanes.rt[LANE_P]._cursor
            p_broken = getattr(cur, "broken", None)
            p_mid = int(getattr(cur, "next_layer", 0) or 0)
            if p_broken is None and p_mid and rows:
                # Q1 pdconc1b R2-3 (30.10.): the round is only mid-way (the window protocol intact) and the chunk's rows are known --
                # run its remaining windows with zero rows (formhp_pfgraph.finish_open_round, the replay-abort path) so the peers
                # reach the round end with the host, then close lane P: stage 1 goes on, no named end of the boot (design 12:
                # "a crash is never the fallback")
                try:
                    from flliper.srt import formhp_pfgraph as _pfg

                    done = _pfg.finish_open_round(int(rows), device, f"side read abort: {why}")
                except Exception as exc:  # noqa: BLE001 -- the dummy windows failed: the named end below
                    done = f"round completion failed: {type(exc).__name__}: {exc}"
                p_broken = getattr(cur, "broken", None)
                p_mid = int(getattr(cur, "next_layer", 0) or 0)
                if p_broken is None and not p_mid:
                    if lanes.is_open(LANE_P):
                        lanes.end(LANE_P)
                    lanes.stats["aborts_closed_mid_round"] = lanes.stats.get("aborts_closed_mid_round", 0) + 1
                    logger.error("%s ABORT: %s -- lane P round completed with dummy windows (%s) and closed; ready()=False, "
                                 "long reads on stage 1, lane D decodes on", MARK, why, done)
                    return
            if p_broken is not None or p_mid:
                # formhp-pdconc1b-fixlane-1030 (Q1 S7): the lane-P round cannot be completed (a broken cursor: the epoch is undefined;
                # mid-round: the peers wait for window p_mid, whose rows this function does not know) -- end named at the next round
                # start instead of a half freeze (boundary view "mid round" for good: cascade / KV grow / hand-back stand)
                lanes.fatal = (f"lane P round {getattr(cur, 'round', '?')} broke at layer {p_mid} "
                               f"({'cursor broken: ' + type(p_broken).__name__ if p_broken is not None else 'mid-round'}) after "
                               f"abort: {why} -- the peers wait inside that round; the boot ends here by name")
                logger.error("%s ABORT: %s -- lane P %s at layer %d: FATAL at the next round start of any lane (named end, "
                             "no half freeze)", MARK, why, "cursor broken" if p_broken is not None else "mid-round", p_mid)
            else:
                if lanes.is_open(LANE_P):
                    lanes.end(LANE_P)  # opened, no window went out: the peers never saw the round -- close it cleanly
                logger.error("%s ABORT: %s -- ready()=False from now on; lane P closed at its boundary, lane D decodes on",
                             MARK, why)
        else:
            logger.warning("%s ABORT without host lanes: %s", MARK, why)
    except Exception:  # noqa: BLE001 -- an abort path never raises
        pass


def fence_p() -> bool:
    """R-L5 for the swap cascade's commit: host wait on the last lane-P round's event (no-op without lanes)."""
    lanes = _HOST
    return lanes.fence_p() if lanes is not None else False


def edit_section(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Decorator (R-L5): the KV-elastic map edit runs under the host lanes' lock, so no lane can START a round between its
    "no round in flight" check and its publish. One global read when there are no lanes."""

    @functools.wraps(fn)
    def run(*a: Any, **k: Any) -> Any:
        lanes = _HOST
        if lanes is None:
            return fn(*a, **k)
        with lanes.lock:
            return fn(*a, **k)

    return run


def decode_runtime(rt: Any) -> Any:
    """The runtime decode windows run on: lane D's when ``rt`` has lanes, else ``rt`` itself."""
    lanes = getattr(rt, "lanes", None)
    return lanes.rt[LANE_D] if lanes is not None else rt


def prefill_runtime(rt: Any) -> Any:
    """The runtime prefill windows run on: lane P's when ``rt`` has lanes, else ``rt`` itself."""
    lanes = getattr(rt, "lanes", None)
    return lanes.rt[LANE_P] if lanes is not None else rt


def host_exchanges(rt: Any) -> Tuple[FormhpExchangeV2, ...]:
    """Every exchange of the host runtime ``rt`` (lane P, lane D, control) -- e.g. for the detach board's liveness."""
    lanes = getattr(rt, "lanes", None)
    if lanes is None:
        return (rt.exchange,)
    out = [lanes.rt[LANE_P].exchange, lanes.rt[LANE_D].exchange]
    if lanes.control_exchange is not None:
        out.append(lanes.control_exchange)
    return tuple(out)
