# SPDX-License-Identifier: Apache-2.0
"""Wiring of the captured Form B host window into a rank (formhp-v-1025): the GPU-visible door and the graph runtime.

``formhp_construct.construct_rank`` (role host, CUDA, ``FLLIPER_FORMHP_GRAPH`` on -- the default) calls these instead of building the
Python-mailbox ``CpuService``:

* :func:`build_graph_door` -- the C++ ``DoorRuntime`` (``formhp_door_runtime``: mapped pinned mailbox, poller thread, AVX2 CPU tier adapter).
  The CPU experts are placed ONCE into the runtime's own CPU tier pool (the cold-wave ``Avx2CpuEngine`` shares that pool: one copy of the
  ~19 GB cold arena, not two) and registered per (layer, cpu_row) in the adapter, which is what the poller serves a request from.
* :class:`GraphDoorTier` -- the host runtime's ``cpu_tier`` in this mode. Decode-sized windows never reach it (they are the graph program: the
  door KERNELS store / wait); its ``max_rows`` makes the eager window route prefill-size windows to the cold-wave path, and it keeps the
  door DENSE: the C++ poller serves seq = last + 1 exactly (a gap is a "lost request" PROTOCOL abort), so a prefill window sends an EMPTY
  request (trailer n_rows = 0, stamp = seq, REQ = seq) and waits its DONE, from Python, ~50 us per layer, eager only.
* :func:`attach_graph_runtime` -- ``GraphState`` + ``CudaGraphBackend`` + ``FormhpGraphRuntime`` on the host runtime (``rt.graph``).

Fremdprojekte: the poller / door protocol is Basalt's (MIT) through formhp-d/h/o; nothing new is adopted here.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

import torch

from flliper.srt import formhp_worker_forward as fw
from flliper.srt.formhp_graph_window import FormhpGraphRuntime, GraphState
from flliper.srt.layers.moe import formhp_door as D

logger = logging.getLogger("flliper.formhp.graph")

__all__ = ["GraphDoorTier", "GraphDoorService", "build_graph_door", "attach_graph_runtime", "preflight_graph_kernels",
           "host_with_graph_or_eager", "FALLBACK_TAG"]

#: the log marker of every eager fallback of the captured host window (construction here, capture in ``formhp_graph_capture_fallback``)
FALLBACK_TAG = "FORMHP-GRAPH FALLBACK eager"


class GraphDoorTier(fw.CpuTier):
    """The host runtime's ``cpu_tier`` when the door is the GPU-visible C++ one. See the module docstring."""

    dense = True

    def __init__(self, door: Any, *, max_rows: int, layers_per_round: int, deadline_ns: int = 2_000_000_000,
                 clock_ns: Callable[[], int] = time.monotonic_ns, relax: Callable[[], None] = lambda: time.sleep(0)):
        from flliper.srt.layers.moe import formhp_door_runtime as R

        self._R = R
        self.door = door
        from flliper.srt.formhp_rows import few_rows

        self.max_rows = few_rows(int(max_rows))                  # (the door has room for ``max_rows``: what is recorded may have as many)
        self.layers_per_round = int(layers_per_round)
        self.deadline_ns = int(deadline_ns)
        self.clock_ns = clock_ns
        self.relax = relax
        self.late_waits = 0

    def submit(self, round_no, layer, h, slots, weights):
        raise fw.FormhpForwardError(
            "a decode-sized window reached the Python door while the captured door is installed: those windows are the graph program "
            "(door store / wait kernels); FormhpGraphRuntime.moe_forward must have routed it"
        )

    def submit_empty(self, round_no: int, layer: int):
        R, door = self._R, self.door
        seq = D.door_seq(round_no, layer, self.layers_per_round)
        lay = door.layout
        base = door.base + lay.req_slot_off(seq)
        R.store_u64(base + lay.req_trailer_off, 0)  # n_rows
        R.store_u64(base + lay.req_trailer_off + D.WORD_BYTES, seq)  # stamp
        R.store_u64(door.base + D.OFF_REQ, seq)  # release order: trailer before the flag (x86 TSO; the poller acquires)
        return fw._DoorTicket(seq=seq, rows=0, layer=layer)

    def collect(self, ticket):
        if ticket is None:
            return None
        R, door = self._R, self.door
        beat = R.load_u64(door.base + D.OFF_BEAT)
        while True:
            code, _v = D.spin_wait(
                lambda: R.load_u64(door.base + D.OFF_DONE), ticket.seq, lambda: door.block.mirror(D.C["FORMHP_PARTICIPANT_HOST"]),
                self.deadline_ns, self.clock_ns, relax=self.relax,
            )
            if code != D.WAIT_TIMEOUT:
                break
            # formhp-prefill-1026: a SLOW poller is not a dead one (never a stop for slowness). Its heartbeat word
            # advances while it lives (spinning or napping); only a beat that stood still for a whole deadline raises below.
            now_beat = R.load_u64(door.base + D.OFF_BEAT)
            if now_beat == beat:
                break
            beat = now_beat
            self.late_waits += 1
            if self.late_waits == 1 or self.late_waits % 64 == 0:
                logger.warning("FORMHP-DOOR-LATE empty prefill request seq %d (layer %d) not answered within %d ns, poller alive "
                               "(beat %d); waiting on (late_waits=%d)", ticket.seq, ticket.layer, self.deadline_ns, now_beat,
                               self.late_waits)
        if code == D.WAIT_ABORTED:
            reason, who, seq = D.decode_abort_word(door.block.mirror(D.C["FORMHP_PARTICIPANT_HOST"]))
            raise fw.FormhpCpuTierAborted(
                f"CPU door aborted while a prefill window waited for seq {ticket.seq}: "
                f"{D.ABORT_REASON_NAMES.get(reason, reason)} raised by participant {who} at seq {seq}."
            )
        if code == D.WAIT_TIMEOUT:
            raise fw.FormhpCpuTierDeadline(
                f"CPU poller did not answer the empty door request of seq {ticket.seq} (layer {ticket.layer}) within {self.deadline_ns} ns "
                "and its heartbeat stood still for that whole time: a dead or descheduled poller thread, not a slow one."
            )
        base = door.base + door.layout.resp_slot_off(ticket.seq) + door.layout.resp_trailer_off
        n, stamp = R.load_u64(base), R.load_u64(base + D.WORD_BYTES)
        if stamp != ticket.seq or n != 0:
            raise fw.FormhpCpuTierAborted(
                f"door response stamp {stamp} / rows {n} contradict the empty request (seq {ticket.seq}): PROTOCOL."
            )
        return None


@dataclass
class GraphDoorService:
    """What ``construct_host`` sees as ``cpu_service`` (``.tier``, ``.stop()``) plus the pieces the graph runtime needs."""

    runtime: Any  # DoorRuntime
    engine: Any  # Avx2CpuEngine sharing the runtime's CPU pool (cold waves)
    tier: GraphDoorTier

    def start(self) -> "GraphDoorService":
        return self  # the poller was started by build_graph_door (RankParts.start() is a no-op for it)

    def stop(self) -> None:
        try:
            self.runtime.stop()
        finally:
            close = getattr(self.runtime, "close", None)
            if close is not None:
                close()


#: formhp-prefill-1026: the in-round REQ deadline of the production door when nobody pinned one (~146 years = none). The poller
#: is a thread of the host process: a dead host takes it along, so the deadline could only ever catch a SLOW window -- and a slow
#: window must never stop the server (formb18 died because one prefill layer took > 1 s). A hung host is still seen
#: by the poller's own heartbeat / hiccup counters and the host's exchange deadlines.
DEADLINE_REQ_NONE_NS = 1 << 62


def production_deadline_req_ns(configured_ns: int, *, explicit: bool = False, env_value: Optional[int] = None) -> int:
    """The door's in-round REQ deadline: an explicit argument or ``FLLIPER_FORMHP_DOOR_DEADLINE_REQ_NS`` wins; otherwise none
    (:data:`DEADLINE_REQ_NONE_NS`) instead of the 1 s protocol constant."""
    if explicit:
        return int(configured_ns)
    if env_value is None:
        from flliper.srt.environ import envs

        env_value = int(envs.FLLIPER_FORMHP_DOOR_DEADLINE_REQ_NS.get() or 0)
    if env_value:
        return int(env_value)
    return DEADLINE_REQ_NONE_NS


def build_graph_door(cpu_arenas: Mapping[int, list], *, hidden: int, topk: int, layers: int, door_rows: int,
                     runtime_factory: Optional[Callable[..., Any]] = None, engine_factory: Optional[Callable[..., Any]] = None,
                     start: bool = True, warm: Optional[Mapping[str, Any]] = None, min_rows: int = 1,
                     **cfg_over: Any) -> GraphDoorService:
    """Build + start the C++ door for the host. ``runtime_factory(cfg, n_layers, n_experts)`` / ``engine_factory(cpu_arenas, pool=...)`` are
    injectable (a CPU test substitutes fakes: the real adapter needs ggml-layout experts and the AVX2 kernel).
    ``warm`` (formhp-cpuwarm-1026): ``{"routers": [per-layer router weight [E, H]], "row_of": [L, E] int32 CPU row table}`` --
    installs the CPU tier's next-layer warm-up (Basalt CpuWarm) before the poller starts; None / a failure = off by name."""
    from flliper.srt.layers.moe import formhp_door_runtime as R

    n_experts = max((len(v) for v in cpu_arenas.values()), default=0)
    # formhp-v100-1106 S5c (released by the neighbour seat): an EMPTY CPU tier (every expert in VRAM) is valid -- the door stays
    # WIRED (poller running, row table of ``min_rows`` rows per layer, rows registered at runtime: a room lease that demotes a host
    # expert into a CPU row registers it there), never a dead boot and never the eager Python window. ``min_rows`` = the rows a
    # runtime registration may use (construct: the model's experts per layer).
    if isinstance(door_rows, bool) or not isinstance(door_rows, int):
        # 07.11. (230v5j): a non-int here (a row map) died deep in DoorRuntime.__init__ as a bare TypeError -- named at the entry
        raise TypeError(f"build_graph_door: door_rows must be the door's decode rows (int), got {type(door_rows).__name__}")
    empty = n_experts == 0
    n_experts = max(n_experts, int(min_rows), 1)
    cfg = R.DoorConfig.from_env(layout=D.MailboxLayout(max_rows=door_rows, hidden=hidden, topk=topk), layers_per_round=layers, **cfg_over)
    cfg.deadline_req_ns = production_deadline_req_ns(cfg.deadline_req_ns, explicit="deadline_req_ns" in cfg_over)
    factory = runtime_factory or R.DoorRuntime.create
    rt = factory(cfg, n_layers=layers, n_experts=n_experts)
    try:
        if len(rt.tiers) != 1:
            raise fw.FormhpForwardError(f"the captured window drives ONE door; topology {cfg.topology!r} built {len(rt.tiers)}")
        door_tier = rt.tiers[0]
        if engine_factory is None:
            from flliper.srt.formhp_construct import Avx2CpuEngine

            engine_factory = Avx2CpuEngine
        engine = engine_factory(cpu_arenas, pool=door_tier.tier)  # places every layer's experts into the door's pool ONCE
        registered = 0
        from flliper.srt.formhp_kv_elastic import door_visible

        for layer, placed in engine.arenas.items():
            # formb70 hardening: an unwritten FORMHP-KVELASTIC RESERVE row is not registered (gu == nullptr in the adapter:
            # the door refuses it by name, the warm-up skips it); HostSwapStore.write registers it with its bytes
            vis = {row: e for row, e in enumerate(placed) if door_visible(e)}
            door_tier.register_layer(layer, vis)
            registered += len(vis)
        if warm is not None and hasattr(door_tier, "warm_install"):
            try:
                pcfg = getattr(getattr(rt, "cfg", None), "poller_cpus", None)
                kw = {}
                if registered == 0:
                    # formhp-v100-standby-1106: no registered expert (empty CPU tier) -- the arenas' row geometry sizes the auto
                    # selection (the call of every boot with a CPU rest stays as it was)
                    e0 = next((v[0] for v in cpu_arenas.values() if len(v)), None)
                    if e0 is not None:
                        kw["expert_bytes_hint"] = int(e0.gu.numel() + e0.down.numel())
                door_tier.warm_install(warm["routers"], warm["row_of"], topk=topk, exclude_cpus=list(pcfg or ()), **kw)
            except Exception as exc:  # noqa: BLE001 -- an optimisation never fails the door
                logger.warning("FORMHP-CPU-WARM fallback=off reason=%s: %s (install raised)", type(exc).__name__, exc)
        if start:
            rt.start()
        logger.info("FORMHP-GRAPH door: %d CPU experts registered in the C++ adapter (%d layers), poller started=%s, rows per door slot %d",
                    registered, len(engine.arenas), start, door_rows)
        if empty or registered == 0:
            logger.info("FORMHP-GRAPH door: cpu_tier=empty door=wired (row table %d rows per layer, runtime registration open; "
                        "a room lease demoting a host expert registers its CPU row here)", n_experts)
    except BaseException:
        close = getattr(rt, "close", None)
        if close is not None:
            close()
        raise
    tier = GraphDoorTier(rt.doors[0], max_rows=door_rows, layers_per_round=layers)
    return GraphDoorService(rt, engine, tier)


def attach_graph_runtime(rt: fw.FormhpHostRuntime, service: GraphDoorService, *, device: Any, backend_factory: Optional[Callable[..., Any]] = None,
                         deadline_ns: Optional[int] = None) -> FormhpGraphRuntime:
    """``rt.graph``: the device state, the CUDA backend over the door's layer-0 endpoint spec and the exchange, the runtime object."""
    from flliper.srt.layers.moe import formhp_graph_ops as ops

    state = GraphState(device)
    door = service.runtime.doors[0]
    dl = int(deadline_ns) if deadline_ns is not None else D.C["FORMHP_DOOR_DEADLINE_DONE_NS"]
    spec = door.layer(0).endpoint_spec(deadline_ns=dl)
    make = backend_factory or ops.CudaGraphBackend
    clock = None
    if backend_factory is None:  # formhp-window-1026: the kernels' trace tables (FORMHP-GRAPHCLOCK), default on
        from flliper.srt.formhp_graphclock import door_stats_reader, graphclock_from_env

        try:
            clock = graphclock_from_env(rt.exchange.geometry.layers_per_round, device, rank=rt.exchange.rank,
                                        door_stats=door_stats_reader(service.runtime),
                                        seats=len(getattr(rt.exchange.geometry, "peers", None) or ()) or 2)  # formhp-roundclock-1107
        except Exception:  # noqa: BLE001 -- an instrument never breaks construction
            logger.exception("FORMHP-GRAPHCLOCK: could not allocate the trace tables; the captured window runs without them")
            clock = None
    if clock is not None:
        _seat_kw = {"seat_trace": clock.seat_ptr} if getattr(clock, "seat_ptr", 0) else {}  # formhp-roundclock-1107: N > 2 only
        backend = make(rt.exchange, spec, state.ptr, deadline_ns=dl, xchg_trace=clock.xchg_ptr, door_trace=clock.door_ptr, **_seat_kw)
    else:
        backend = make(rt.exchange, spec, state.ptr, deadline_ns=dl)
    backend.door_tiers = tuple(getattr(service.runtime, "tiers", None) or ()) or None      # (which rows the processor reads: before the window binds its puts)
    graph = FormhpGraphRuntime(rt, backend, state=state)
    graph.clock = clock
    if clock is not None and hasattr(clock, "ways_off"):  # v100-1224 (FORMHP-WAYS): the clock's line names the parts the switch file has turned off
        clock.ways_off = lambda: backend.ways.off() if getattr(backend, "ways", None) is not None else []
    if clock is not None and callable(getattr(backend, "seat_there", None)):  # v100-1225 (FORMHP-SEEN-THERE)
        clock.seat_there = bool(backend.seat_there())
    if clock is not None and hasattr(clock, "tail_quick_fn"):  # v100-1224 (FORMHP-TAIL-QUICK): the cost table's samples go on being judged as they were
        clock.tail_quick_fn = lambda: bool(getattr(graph.backend, "tail_quick", False))
    if clock is not None:
        # formhp-devdraft-c-1028: the clock segments a fused put+door launch (FORMHP-PUTDOOR, armed by bind_window) as one launch
        clock.put_door_fused_fn = lambda: bool(getattr(graph.backend, "put_door", False))
    if backend_factory is None:  # formhp-zc-1027: the 5090's zero-copy share of the CPU tier (default on, boot self-test, named fall-back)
        try:
            from flliper.srt.layers.moe import formhp_zc

            from flliper.srt.layers.moe import formhp_ram_share

            g = rt.exchange.geometry
            graph.window.zc = formhp_ram_share.attach_host(graph, device=device, geometry=g, experts=rt.tier_map.num_experts, tier_of=rt.tier_map.tier_of)
            if graph.window.zc is None:
                graph.window.zc = formhp_zc.attach_host_zc(service.engine.arenas, device=device, layers=g.layers_per_round,
                                                           hidden=g.hidden_size, top_k=g.top_k, max_rows=graph.max_rows,
                                                           door_runtime=service.runtime)
        except Exception as exc:  # noqa: BLE001 -- the door keeps every CPU lookup
            logger.warning("FORMHP-ZC off: attach failed: %s: %s", type(exc).__name__, str(exc)[:300])
            graph.window.zc = None
    return graph


def preflight_graph_kernels(loader: Optional[Callable[[], Any]] = None) -> Any:
    """Build (nvcc, once per source hash) + load + ABI-check ``libformhp_graph_kernels.so`` BEFORE the door is built: a missing nvcc /
    a drifted ABI is found while the construction can still choose the eager host (cheap), not after 19 GB of experts were placed."""
    if loader is None:
        from flliper.srt.layers.moe import formhp_graph_ops as ops

        loader = ops.graph_lib
    return loader()


def host_with_graph_or_eager(*, build_service: Callable[[], GraphDoorService], make_host: Callable[[Any, Any], Any],
                             make_eager_engine: Callable[[], Any], attach: Callable[[Any, GraphDoorService], FormhpGraphRuntime],
                             preflight: Callable[[], Any] = preflight_graph_kernels) -> Tuple[Any, Optional[FormhpGraphRuntime], Optional[str]]:
    """The host side of ``construct_rank`` with the captured window and a NAMED fall-back (formhp-v2-1026): a failure of any graph-only
    stage -- ``kernels`` (build / load / ABI of the CUDA library), ``door`` (the C++ door + the single CPU expert pool), ``attach`` (the
    CUDA backend over the door's endpoint) -- logs one ``FORMHP-GRAPH FALLBACK eager`` line with stage and cause and builds the host
    the eager way (Python mailbox door, ``make_eager_engine()`` pool), so a missing nvcc / BAR1 pointer / ABI drift is a slower boot
    path, never a dead boot. Rank-local: the peers' wire format is the same (the eager window sends the same records), their rows rule
    accepts ``rows >= tokens`` only when ``FLLIPER_FORMHP_GRAPH`` is on, which the eager host's exact rows satisfy as well.

    -> ``(host_parts, graph_runtime_or_None, fallback_reason_or_None)``. ``make_host(engine, service)`` builds the host parts with
    ``service`` (graph door service or None) / ``engine`` (its cold-wave engine)."""
    stage, service, host = "kernels", None, None
    try:
        preflight()
        stage = "door"
        service = build_service()
        stage = "host"
        host = make_host(service.engine, service)
        stage = "attach"
        graph = attach(host, service)
        return host, graph, None
    except Exception as exc:  # noqa: BLE001 -- a named fall-back, whatever failed
        reason = f"stage {stage}: {type(exc).__name__}: {str(exc).strip().splitlines()[0][:300] if str(exc).strip() else ''}"
        logger.error(
            "%s (construction): the captured host window could not be built (%s); the host runs the eager Python flag/door window "
            "instead (FLLIPER_FORMHP_GRAPH=0 would pin this). Peers are unaffected.", FALLBACK_TAG, reason)
        try:  # stop what the graph attempt started (poller thread, door mapping): the host's close() stops its service
            if host is not None:
                host.close()
            elif service is not None:
                service.stop()
        except Exception:  # noqa: BLE001
            logger.exception("%s: closing the graph-door attempt raised", FALLBACK_TAG)
        return make_host(make_eager_engine(), None), None, reason
