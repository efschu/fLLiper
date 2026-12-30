# SPDX-License-Identifier: Apache-2.0
"""formhp-v100-1106 (S5b, part E): the HOST side of an external V100 partner joining Form B.

The V100 peers run outside the NF container and outside the TP group (driver 580 under ``nvv``, no NCCL, no scheduler):
``layers/moe/formhp_v100_peer.py`` (the peer; its ``validate_handshake`` is the authority for the schema, this module writes
exactly what it checks). The join, host side:

1. the detach board holds a slot per external rank (``formhp_detach.open_board(external=...)``) and stays linked until they
   joined; the host windows exist (``host_window_*``);
2. :func:`build_handshake` + :func:`write_handshake`: ``<shm>/formhp-v100-handshake-r<rank>.json`` (atomic tmp + rename);
3. :func:`wait_reply` for state ``pinned``; then the host maps the peer's window (BAR1: the V100's ``resource1_wc`` slice,
   ``cudaHostRegister(IoMemory)`` -- :class:`PeerBar1Mapping`; shm: the file) and checks the PROBE (16 random bytes the peer wrote
   behind its control tail) through that very mapping -- :func:`check_probe`, a mismatch is a hard, named refusal;
   :func:`check_reply` compares the peer's layout / tier-map fingerprints with the handshake's;
4. :func:`wait_reply` for ``serving`` (the board slot shows SERVING too); only then does a request go to that seat.

When (formhp-v100-1106, :class:`ExternalJoin`): the board opens in the construction (``formhp_detach.open_early_board``), steps 2-4
run before the host's ``attach_graph_runtime`` (``formhp_construct.construct_rank``), the board check + unlink in the detach
(:meth:`ExternalJoin.complete`).

Host duties for a V100 seat: pull OFF (the seat pushes its partials; ``flags.pull_partials`` false),
no cold / zero-copy CPU-tier share, the board unlinked only after the V100 slots registered, no pid check for a slot with pid 0
(another pid namespace), ``FLLIPER_FORMHP_SHM_DIR`` a HOST bind mount (not the container's private /dev/shm), no lane D work
(the V100 peer v1 serves no lane D; ``PeerCard.lane_d`` False -> the host runs one lane).

The host window for a V100 (``host_window_bar1``): a VMM buffer on the 5090 like ``barlink_bar1._Cuda.vmm_alloc`` (PINNED,
POSIX_FD, no gpuDirectRDMACapable), dma-buf export, ``dmabuf_holder`` hold AS the V100's BDF (it programs the BAR1 pages the
V100 writes through), ``bar1_offset`` = first sg entry - the 5090's BAR1 start; one contiguous run from the buffer's first byte
or a named refusal (``bar1_contiguous_prefix``). Pattern: v100prep/t2_dst.py (dry-checked on the V100). The CUDA parts are
GPU-only; the CPU tests drive the shm variant of both windows and the whole handshake with the real classes.
"""

from __future__ import annotations

import base64
import ctypes
import dataclasses
import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from flliper.srt.formhp_detach import STATE_ERROR, STATE_EXITED, STATE_NAME, STATE_SERVING
from flliper.srt.layers.moe import formhp_v100_forms as _forms_mod
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry
from flliper.srt import formhp_rows as _rows_mod

logger = logging.getLogger(__name__)

MARK = "FORMHP-V100-JOIN"
HANDSHAKE_SCHEMA = "flliper.formhp.v100_peer.handshake"
REPLY_SCHEMA = "flliper.formhp.v100_peer.reply"
SCHEMA_VERSION = 1
#: pf2bfix-1110 (A): the handshake key of the PF2b offer, host -> peer (the peer imports THIS constant and reads it first; it also accepts the legacy
#: ``pf2b_stage`` for the transition). The peer -> host reply flag ``pf2b_stage`` = 1 is another thing.
PF2B_OFFER_KEY = "pf2b_offer"

#: the V100 kernels' limits (formhp_v100_peer.validate_handshake): experts per layer, decode rows of a captured bucket.
#: formhp-v100-generic-1106: MAX_EXPERTS_PER_LAYER is only the v1 kernel's value (NVFP4 fast form, Qwen3.8-Flash-Next); the limit of a
#: boot comes from :func:`kernel_selection` / :func:`max_experts_per_layer` (formhp_v100_forms: the kernel form of the checkpoint)
MAX_EXPERTS_PER_LAYER = 128
#: formhp-v100eager-1109 (b1) / formhp-v100bs32-1109: the PHYSICAL cap of one captured bucket = ``formhp_rows.DOOR_ADAPTER_MAX_ROWS`` (256 = 32 seats x block 8): the V100
#: kernels' ``DECODE_WORK_MAX_TOKENS`` (formhp_v100_experts*), the peer's ``MAX_DECODE_BUCKET`` and the route's lane cap are DERIVED from the same constant (ONE source, a
#: test pins it). It is only a cap: the buckets of a boot follow the real widest verify window, ``max_running_requests x tokens_per_bs`` (formhp_rows.decode_rows), up to it.
MAX_DECODE_BUCKET = _rows_mod.DOOR_ADAPTER_MAX_ROWS
# the fast form's DecodeWork bytes per row (64328 B) come from formhp_v100_forms.decode_work_bytes (the experts' allocation formula; einecode S2) -- no constant here
PROBE_BYTES = 16
#: the handshake's geometry fields: the fields of THE reference class (einecode S2: no second enumeration; the peer's ``Geometry`` is a subclass of it)
GEOMETRY_FIELDS = tuple(f.name for f in dataclasses.fields(FormhpExchangeGeometry) if f.name not in ("decode_buckets", "short_windows", "short_bytes"))   # formhp-pfrefuse-v100-1110: the boot-agreed ladder rides the handshake's top-level "decode_buckets" key, it is NOT a field of the "geometry" section
#: the peer's reply states: "pinned" (the window is pinned, before serving) and the board's own words for serving / error / exited (``formhp_detach.STATE_NAME``)
REPLY_STATES = ("pinned", STATE_NAME[STATE_SERVING], STATE_NAME[STATE_ERROR], STATE_NAME[STATE_EXITED])


class V100JoinError(RuntimeError):
    """The join of an external V100 partner cannot proceed -- by name (rank, what, the numbers)."""


def forms():
    from flliper.srt.layers.moe import formhp_v100_forms

    return formhp_v100_forms


def kernel_selection(model_dir: str, *, env: Optional[Mapping[str, str]] = None) -> Any:
    """formhp-v100-generic-1106: the V100 kernel of the boot's checkpoint (format, form fast | grouped, activation precision, per-layer
    limit) -- the SAME function the peer runs on its copy of the checkpoint. Refuses by name (V100JoinError) a checkpoint without a
    readable config.json or a format whose V100 provider is not built."""
    F = forms()
    if not forms().readable(model_dir):
        raise V100JoinError(f"{MARK}: model dir {model_dir!r} has no readable config.json / .gguf file: the V100 kernel cannot be selected")
    try:
        return F.select_for_checkpoint(model_dir, env=env)
    except F.V100FormRefused as exc:
        raise V100JoinError(f"{MARK}: {exc}") from exc


def max_experts_per_layer(model_dir: str = "", *, env: Optional[Mapping[str, str]] = None) -> int:
    """The plan's per-layer cap of a V100 seat: the kernel form's limit (fast 128, grouped = the model's experts); without a readable
    model dir (tests, the v1 plan) the v1 kernel's MAX_EXPERTS_PER_LAYER. A format without a built V100 provider: V100JoinError by name."""
    if not forms().readable(model_dir):
        return MAX_EXPERTS_PER_LAYER  # the join's rule: no readable checkpoint -> v1 kernel (the peer checks its own checkpoint)
    return int(kernel_selection(model_dir, env=env).max_experts_per_layer)


def fp_tier_host() -> int:
    from flliper.srt.formhp_placement import TIER_HOST

    return TIER_HOST


def handshake_path(shm_dir: str, rank: int) -> str:
    return os.path.join(shm_dir, f"formhp-v100-handshake-r{int(rank)}.json")


def reply_path(shm_dir: str, rank: int) -> str:
    return os.path.join(shm_dir, f"formhp-v100-reply-r{int(rank)}.json")


def write_json_atomic(path: str, obj: Mapping[str, Any]) -> None:
    """tmp + fsync + rename (the peer reads either the old file or the whole new one)."""
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def layout_fingerprint(hs: Mapping[str, Any]) -> str:
    """sha256-16 over geometry + maps + control + flags (the peer computes the same over the handshake it read)."""
    keep = {k: hs[k] for k in ("geometry", "host_window_map", "peer_window_map", "control", "flags")}
    return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:16]


def _dtype_name(nbytes: int) -> str:
    return {2: "bf16", 4: "fp32"}[int(nbytes)]


def geometry_dict(geometry: Any) -> Dict[str, Any]:
    return {f: (list(int(p) for p in geometry.peers) if f == "peers" else int(getattr(geometry, f))) for f in GEOMETRY_FIELDS}


def control_dict(geometry: Any, max_cells: int, seat: int) -> Dict[str, int]:
    from flliper.srt.layers.moe.formhp_control import ControlLayout

    lay = ControlLayout.of(geometry, int(max_cells))
    return {"base": int(lay.base), "max_cells": int(lay.max_cells), "n_peers": int(lay.n_peers), "inbox_flag": int(lay.inbox_flag),
            "inbox_header": int(lay.inbox_header), "inbox_cells": int(lay.inbox_cells), "ack_flag": int(lay.ack_flag(seat)),
            "ack_fp": int(lay.ack_fp(seat)), "end": int(lay.end)}


def tier_map_dict(tier_of: np.ndarray, slot_of: np.ndarray, cpu_row: np.ndarray) -> Dict[str, Any]:
    """The three tables little-endian base64 + ``formhp_control.tier_map_digest`` (sha256 over (str(shape), raw bytes), 8 bytes)."""
    t = np.ascontiguousarray(tier_of, dtype=np.uint8)
    s = np.ascontiguousarray(slot_of, dtype="<i2")
    c = np.ascontiguousarray(cpu_row, dtype="<i4")
    h = hashlib.sha256()
    for a in (t, s, c):
        h.update(str(tuple(a.shape)).encode())
        h.update(a.tobytes())
    return {"shape": [int(x) for x in t.shape], "tier_of": base64.b64encode(t.tobytes()).decode(),
            "slot_of": base64.b64encode(s.tobytes()).decode(), "cpu_row": base64.b64encode(c.tobytes()).decode(),
            "fingerprint": h.digest()[:8].hex()}


def _tables_of(tier_map: Any):
    """(tier_of u8, slot_of i16, cpu_row i32) numpy of an ExpertTierMap (its host copy when it has one) or PlacementTables."""
    host = getattr(tier_map, "host_tables", None)
    tabs = host() if callable(host) else (tier_map.tier_of, tier_map.slot_of, tier_map.cpu_row)
    out = []
    for t in tabs:
        out.append(t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t))
    return out[0].astype(np.uint8), out[1].astype(np.int16), out[2].astype(np.int32)


#: formhp-v100eager-1109 (b1): the named bound of one seat's decode buckets at 64 rows, MiB: the ONE DecodeWork (3.9 MiB = 64 rows x 62.8 KiB, exact) + the graph
#: pool of the captured buckets (``GRAPH_POOL_EST_MAX_MIB`` below; the peer MEASURES it after the capture). Before: 72 MiB of per-count DecodeWork instances at
#: 48 rows, 128 MiB at 64.
#: formhp-v100vramconst-1110: the first estimate of the pool (20 MiB, the upper end of the 5-20 design guess) was too small: boot 7xc3 (10.11.2026, peer logs
#: host v100-peer-r3.log line 265705 / v100-peer-r4.log line 268265, 02:00 local) measured "V100-GRAPH-POOL ... 64 buckets cost 70.0 MiB" (rank 3) and
#: "76.0 MiB" (rank 4). Bound = 3.9 + 80 -> 84 MiB.
#: formhp-v100vramconst2-1110: both numbers are now USED by the planning, not only named: ``GRAPH_POOL_EST_MAX_MIB`` IS ``formhp_v100_forms.DECODE_GRAPH_POOL_MIB_AT_64``
#: (imported: the stdlib-only forms module is the one definition both this module and the V100 experts see; einecode S2) -- the peer's
#: ``vram_plan`` plans the decode pool as buckets x 80 / 64 MiB (init fit check and ``formhp_v100_room.vram_fit``), and the JOIN line below prints the seat's
#: planned pool computed from this constant (:func:`decode_graph_pool_est_mib`). What is booked in the household stays the MEASURED value (reply vram.graph_mib).
DECODE_SEAT_BUDGET_MIB_AT_64 = 84.0
#: the decode graph pools' estimate (MiB) at 64 buckets besides the DecodeWork: the maximum of the 7xc3 measurements (76.0) rounded up
GRAPH_POOL_EST_MAX_MIB = _forms_mod.DECODE_GRAPH_POOL_MIB_AT_64
# formhp-v100bs32-1109 -- WHY the V100 has NO separate "big bucket" pool tag like the host's ``seat_graphs_big`` (formhp_seats.BigPool): the host's big pool is a saver
# (VMM) pool the Hauptverteiler can UNMAP while few seats run, and its graphs are captured once with the pages mapped. A V100 round graph's pool is plain torch memory
# (cudaMalloc'd through the caching allocator): it cannot be unmapped without dropping the graphs, and re-capturing in SERVING breaks the rule (V100 always under a
# graph, nothing captured in serving without a quiet window). It is also small: every static buffer of the rounds lives in the ONE DecodeWork (booked in the expert plan,
# 15.7 MiB at 256 rows) and the 7 rungs above 64 rows are 7 of 71 graphs. So ALL buckets are captured at the BOOT (``V100Peer._capture``), their pool is MEASURED there and
# booked for good as the household's graph owner (``register_v100(graph_mib=...)``) -- the cost of a seat count is paid whether or not that many seats run (fast form <= 35.7 MiB, the other forms ~50 MiB, of
# 16 GiB at 256 rows, :func:`decode_seat_budget_mib`).


def decode_graph_pool_est_mib(n_buckets: int) -> float:
    """formhp-v100vramconst2-1110: MiB the V100 plan estimates for the pool of ``n_buckets`` captured decode buckets (linear, 80 / 64 MiB each; the experts
    module's ``decode_pool_est_bytes`` is the same number in bytes)."""
    return int(n_buckets) * GRAPH_POOL_EST_MAX_MIB / 64.0


def decode_work_mib(ladder: Iterable[int]) -> float:
    """formhp-v100eager-1109 (b1): MiB of the ONE shared DecodeWork (fast form) of a seat whose top rung is ``max(ladder)`` -- the peer's ``vram_plan`` decode
    term. The graphs' own pool is measured by the peer (reply ``vram.graph_mib``) and named when the seat is registered."""
    rungs = [int(x) for x in ladder]
    if not rungs:
        return 0.0
    return forms().decode_work_bytes(max(max(rungs), 16)) / float(1 << 20)   # THE formula of the allocation (64328 B per row, linear in T; einecode S2: no copy)


def decode_seat_budget_mib(top_rows: int, form: str = "fast", ladder: Optional[Iterable[int]] = None, *, hidden: int = 2560, top_k: int = 10, inter: int = 640) -> float:
    """formhp-v100bs32-1109: the named bound of one seat's decode buckets whose top rung is ``top_rows``, PER KERNEL FORM (review: the 35.7 MiB was right for the fast form only).
    * ``fast`` (NVFP4 fast ops): ONE DecodeWork of the top rung (62.8 KiB per row) + the graph pools' estimate of the captured buckets (formhp-v100vramconst2-1110:
      :func:`decode_graph_pool_est_mib`, 80 / 64 MiB per bucket -- the number of buckets is ``len(ladder)``, default 1..min(top, MAX_DECODE_BUCKET)). 64 rows (64 buckets): 83.9 MiB;
      256 rows with the 71-rung ladder of 32 seats: 15.7 + 88.75 = 104.5 MiB (the 7xc3 measurement 70 / 76 MiB at 64 buckets is the anchor; the pre-7xc3 guess was a flat 20 MiB: 35.7)
    * every other form (grouped / int4 / tm / gguf): ONE ``out`` [T, hidden] fp32 instance PER RUNG of ``ladder`` (the work object of those forms; their rungs are not prefix
      views) -- sum(T) x hidden x 4 B, 31.4 MiB at 71 rungs up to 256 -- PLUS the chain buffers the captured pass allocates in the graph pool at the top rung (lane rows R = T x top_k:
      gu [R, 2 x inter] and y [R, hidden] fp16), 18.8 MiB at 256 rows top-10 (inter 640), ~50 MiB together -- an ESTIMATE, the peer's measured ``graph_mib`` is the booking; the 20 MiB pool estimate of the fast form
      does NOT cover these forms."""
    top = int(top_rows)
    if form == "fast":
        n_buckets = len(list(ladder)) if ladder is not None else min(top, MAX_DECODE_BUCKET)
        return decode_work_mib([top]) + decode_graph_pool_est_mib(n_buckets)
    rungs = [int(x) for x in (ladder if ladder is not None else range(1, top + 1))]
    outs = sum(rungs) * int(hidden) * 4 / float(1 << 20)
    chain = top * int(top_k) * (2 * int(inter) + int(hidden)) * 2 / float(1 << 20)
    return outs + chain


def decode_buckets_for(max_decode_rows: int, buckets: Optional[Iterable[int]] = None) -> List[int]:
    """The decode row counts the host replays, each in 1..min(max_decode_rows, MAX_DECODE_BUCKET); default the ladder of ``formhp_rows.decode_ladder`` for that top."""
    hi = min(int(max_decode_rows), MAX_DECODE_BUCKET)
    if buckets is None:
        if hi < 1:
            raise V100JoinError(f"{MARK}: max_decode_rows {max_decode_rows} leaves no decode bucket")
        from flliper.srt import formhp_rows as _fr

        # no launch (no server args): every count up to the geometry's rows and its top -- the SAME function as the launch ladder
        src = _fr.decode_ladder(1, 1, rows=hi, bs_sizes=(), cap=MAX_DECODE_BUCKET)
    else:
        src = buckets
    out = sorted({int(r) for r in src if 1 <= int(r) <= hi})
    if not out:
        raise V100JoinError(f"{MARK}: no decode bucket in 1..{hi} (asked {list(buckets or [])})")
    return out


def boot_max_cells(server_args: Any = None) -> int:
    """The control tail's cell count the host BOOTS with -- the same source as its exchange (``formhp_construct.exchange_kw_for``:
    ``EXCHANGE_KW`` max_cells = ``formhp_control.DEFAULT_MAX_CELLS``, raised to ``formhp_kv_elastic.MAX_CELLS`` when the KV elastic
    is armed). ``server_args`` None: ``EXCHANGE_KW`` as is."""
    from flliper.srt import formhp_construct as fc

    kw = fc.exchange_kw_for(server_args) if server_args is not None else dict(fc.EXCHANGE_KW)
    return int(kw["max_cells"])


def build_handshake(*, geometry: Any, rank: int, boot_id: str, tier_map: Any, prefill: bool, max_cells: int,
                    counter_base: int, host_window: Mapping[str, Any], peer_window: Mapping[str, Any], board_path: str,
                    board_world: int, model_dir: str, deadline_s: float, host_timeout_s: float,
                    decode_buckets: Optional[Iterable[int]] = None, prefill_tiers: Sequence[int] = (),
                    prefill_experts: Optional[Mapping[int, Sequence[int]]] = None,
                    swap: Optional[Mapping[str, Any]] = None, prefill_rows: str = "full", kernel: Any = None,
                    pf2b_offer: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The handshake of external partner ``rank`` (schema ``flliper.formhp.v100_peer.handshake`` v1) from the REAL classes: the
    exchange geometry (seat, window maps), ``ControlLayout`` (this seat's acks), the tier map (this seat's experts, the tables,
    their digest). Refuses by name what the V100 peer would refuse (more than 128 experts on a layer, a pulled seat, a host
    window smaller than the control tail, the geometry the V100 kernels do not carry). ``max_cells``: the value the host's exchange
    was built with (:func:`boot_max_cells`) -- the geometry's window must hold that control tail, else a named refusal.
    ``kernel``: formhp_v100_forms.Selection of the checkpoint (:func:`kernel_selection`); None = the v1 kernel (NVFP4 fast form,
    512 experts, 128 per layer) -- the handshake then carries no 'kernel' section (v1, byte for byte)."""
    from flliper.srt.formhp_placement import peer_tier

    F = forms()
    g = geometry
    if int(rank) not in tuple(g.peers) or int(rank) == int(g.host_rank):
        raise V100JoinError(f"{MARK}: rank {rank} is not a peer of {tuple(g.peers)}")
    if int(g.dtype_bytes) != 2 or int(g.hidden_size) % 8 or int(g.top_k) < 1:
        raise V100JoinError(f"{MARK}: geometry hidden {g.hidden_size} top_k {g.top_k} dtype_bytes {g.dtype_bytes} -- the wire carries "
                            "bf16 rows of a hidden size divisible by 8")
    kern = dict(F.V1_KERNEL) if kernel is None else kernel.handshake()
    if kernel is not None:
        kg = kernel.geometry
        if (int(kg.hidden), int(kg.top_k)) != (int(g.hidden_size), int(g.top_k)) or int(kg.n_layers) < int(g.layers_per_round):
            raise V100JoinError(f"{MARK}: rank {rank}: the checkpoint's geometry (hidden {kg.hidden}, top_k {kg.top_k}, layers "
                                f"{kg.n_layers}) is not the exchange's (hidden {g.hidden_size}, top_k {g.top_k}, layers {g.layers_per_round})")
    max_pl, n_exp = int(kern["max_experts_per_layer"]), int(kern["n_experts"])
    seat = int(g.seat_of(int(rank)))
    tier = int(peer_tier(seat))
    tier_of, slot_of, cpu_row = _tables_of(tier_map)
    if tuple(tier_of.shape) != (int(g.layers_per_round), n_exp):
        raise V100JoinError(f"{MARK}: tier map {tuple(tier_of.shape)}, the V100 kernel takes ({g.layers_per_round}, {n_exp}) ({kern})")
    pf = tuple(int(t) for t in prefill_tiers)
    if pf and not prefill:
        raise V100JoinError(f"{MARK}: rank {rank}: prefill_tiers {pf} on a seat without prefill rows")
    if any(t in (fp_tier_host(), 3, tier) for t in pf):
        raise V100JoinError(f"{MARK}: rank {rank}: prefill_tiers {pf} must be other partners' tiers")
    experts: Dict[str, List[int]] = {}
    for L in range(int(g.layers_per_round)):
        # S5d PREFILL MIRROR: the holder loads its own tier + the mirrored experts (it computes them in prefill windows only); S5e:
        # ``prefill_experts`` = the mirrored SUBSET per layer (the plan's room), None = every expert of the prefill tiers
        own = [int(e) for e in np.flatnonzero(tier_of[L] == tier).tolist()]
        if prefill_experts is not None:
            extra = [int(e) for e in prefill_experts.get(L, ()) if int(tier_of[L, int(e)]) in pf]
        else:
            extra = [int(e) for e in np.flatnonzero(np.isin(tier_of[L], pf)).tolist()] if pf else []
        # formhp-einecode-s5a-1110 (E, PeerSwapData step 1b): the arena row of an own-tier expert IS the host's slot (``slot_of``): the list is POSITIONAL (index = local
        # row), so the shared PeerSwapData lands into / exports out of the slot the HOST names, and the card never picks a row itself. The mirrored experts follow
        # (ascending id, rows behind the own ones). A tier whose slots are not 0..n-1 (a map after swaps) is compacted in slot order: the rows then differ from the
        # host's slots, and the card's arena hook refuses such a slot BY NAME (OneCatArenaIO._need_held), never silently.
        own_by_slot = sorted(own, key=lambda e: (int(slot_of[L, e]), e))
        ids = own_by_slot + sorted(set(extra) - set(own))
        if len(ids) > max_pl:
            raise V100JoinError(f"{MARK}: rank {rank} (seat {seat}, tier {tier}{' + prefill ' + str(list(pf)) if pf else ''}) holds "
                                f"{len(ids)} experts on layer {L}; the V100 kernel ({kern['format']} {kern['form']}) loads at most "
                                f"{max_pl} per layer")
        experts[str(L)] = ids
    control = control_dict(g, max_cells, seat)
    if int(g.window_bytes) < control["end"]:
        raise V100JoinError(f"{MARK}: max_cells {max_cells}: the control tail ends at {control['end']} B, the geometry's window is "
                            f"{g.window_bytes} B -- not the max_cells the exchange was built with")
    hw = dict(host_window)
    if hw.get("kind") not in ("bar1", "shm"):
        raise V100JoinError(f"{MARK}: host_window kind {hw.get('kind')!r}, expected 'bar1' or 'shm'")
    if int(hw.get("size", 0)) < control["end"]:
        raise V100JoinError(f"{MARK}: host window {hw.get('size')} B < control end {control['end']} B")
    if hw["kind"] == "bar1" and int(hw.get("bar1_offset", -1)) % 4096:
        raise V100JoinError(f"{MARK}: host window bar1_offset {hw.get('bar1_offset')} not page aligned")
    pw = dict(peer_window)
    if pw.get("kind") not in ("bar1", "shm") or (pw.get("kind") == "shm" and not isinstance(pw.get("path"), str)):
        raise V100JoinError(f"{MARK}: peer_window {pw!r}: kind 'bar1' or 'shm' with a path")
    if int(board_world) <= int(rank):
        raise V100JoinError(f"{MARK}: board world {board_world} has no slot for rank {rank}")
    hs: Dict[str, Any] = {
        "schema": HANDSHAKE_SCHEMA, "version": SCHEMA_VERSION, "boot_id": str(boot_id), "rank": int(rank), "seat": seat, "tier": tier,
        "prefill": bool(prefill), "geometry": geometry_dict(g), "host_window_map": g.host_window_map(),
        "peer_window_map": g.peer_window_map(), "control": control,
        "flags": {"counter_base": int(counter_base) % (1 << 32), "max_uses_per_window": int(g.max_uses_per_window),
                  "buffer_depth": int(g.buffer_depth), "part_chunk_bytes": int(g.part_chunk_bytes),
                  "partial_dtype": {"decode": _dtype_name(g.decode_partial_bytes), "prefill": _dtype_name(g.prefill_partial_bytes)},
                  "pull_partials": False},
        # formhp-pfrefuse-v100-1110: ONE ladder for the handshake -- the geometry's OWN boot-agreed ladder wins when it carries one (FormhpExchangeGeometry.decode_buckets, S2a);
        # the launch ladder (the ``decode_buckets`` argument, ``ladder_for_launch``) stays the fallback for geometries that carry none
        "decode_buckets": decode_buckets_for(g.max_decode_rows, tuple(getattr(g, "decode_buckets", ()) or ()) or decode_buckets or None),
        "experts": experts, "tier_map": tier_map_dict(tier_of, slot_of, cpu_row),
        "host_window": hw, "peer_window": pw, "board": {"path": str(board_path), "world": int(board_world)},
        "model_dir": str(model_dir), "deadline_s": float(deadline_s), "host_timeout_s": float(host_timeout_s),
    }
    # v100-prefill-graph-1109: the widths of the peer's prefill graph pieces (formhp_rows.prefill_ladder -- ONE source; the peer restates it and validates
    # this list). ADDITIVE key: a geometry with no rung between max_decode_rows and the sub-chunk sends none (the peer then names "no prefill ladder").
    try:
        from flliper.srt.formhp_rows import prefill_ladder

        hs["prefill_buckets"] = list(prefill_ladder(g.max_decode_rows, g.prefill_sub_chunk_rows))
    except ValueError:
        pass
    if pf:
        hs["prefill_tiers"] = list(pf)
    if prefill_rows not in ("full", "compact"):
        raise V100JoinError(f"{MARK}: prefill_rows {prefill_rows!r} is not full / compact")
    if prefill_rows == "compact":
        if not prefill or pf:
            raise V100JoinError(f"{MARK}: rank {rank}: prefill_rows=compact needs a prefill seat without a mirror (prefill_tiers)")
        hs["prefill_rows"] = "compact"  # formhp-pfcompact-1106: absent = full (the v1 handshake, byte for byte)
    if swap:
        hs["swap"] = dict(swap)  # formhp-v100-1106 S7: this seat takes swaps (formhp_v100_peer.validate_swap checks it)
    if kern != F.V1_KERNEL:
        hs["kernel"] = kern  # formhp-v100-generic-1106: absent = the v1 kernel (the v1 handshake, byte for byte)
    if pf2b_offer:
        # R3-2: the static PF2b offer (window_bytes, layer_kinds, dflash_layers, rope_theta); the
        # regions / credit_regions are per episode and come in every ARM (the ARM's region / part cells). Absent = no PF2b offer.
        hs[PF2B_OFFER_KEY] = dict(pf2b_offer)   # pf2bfix-1110 (A): ONE key, the one the peer reads first (formhp_v100_peer.PF2B_OFFER_KEY)
    return hs


#: formhp-v100-room-1106: the boot's reserve (``formhp_v100_room.boot_reserve``, the host's free homes of the tier) is passed per seat;
#: this default is only the value without one (a join outside the cascade wiring).
#: formhp-v100-1106 S7: free local slots per layer a swapping V100 keeps beyond its experts. A partner's arena is built full (its
#: boot occupancy is its capacity), so the host's spares of its tier come from the ring only: the coldest experts leave first and the
#: V100 frees their local slots at that COMMIT, before any LAND names them -- 0 extra slots suffice (no VRAM beyond the budget).
#: FLLIPER_FORMHP_V100_SPARE_SLOTS > 0 adds slack (113 MiB per slot and layer-set on a V100 over 48 layers).
V100_SPARE_SLOTS_DEFAULT = 0


def swap_section(mailbox: Any, seat: int, *, spare_per_layer: Optional[int] = None,
                 lane: Optional[Mapping[str, Any]] = None, payload_bytes: Optional[int] = None, mb_mode: Optional[str] = None) -> Dict[str, Any]:
    """The handshake's 'swap' section of partner ``seat`` from the host's ``SwapMailbox`` (kept file, ``open_swap_mailbox(keep_file=
    True)``): path, size, seats, slots, stride, payload bytes, spare. Refuses by name a mailbox without a file or without this seat.

    formhp-v100-up-1107: the mailbox is ALWAYS the host codec's slot. For int4 / FP8 / MXFP4 (the V100 takes the checkpoint's raw blocks: ``lane``
    names the format and carries ITS payload size) the mailbox halves move no bytes: LAND = the V100 reads its own checkpoint, PREPARE = header only
    and the host fills the UP slot's payload from its own source (:func:`install_up_fill`). ``payload_bytes`` is kept for callers, unused."""
    path = str(getattr(mailbox, "path", "") or "")
    if not path:
        raise V100JoinError(f"{MARK}: swap mailbox without a file path (open_swap_mailbox keep_file=False?): seat {seat} cannot map it")
    n_seats = int(getattr(mailbox, "n_seats", 2))
    if not 0 <= int(seat) < n_seats:
        raise V100JoinError(f"{MARK}: swap mailbox has {n_seats} seats, the V100 sits at seat {seat}")
    codec = mailbox.codec
    if spare_per_layer is None:
        spare_per_layer = int(os.environ.get("FLLIPER_FORMHP_V100_SPARE_SLOTS", str(V100_SPARE_SLOTS_DEFAULT)) or V100_SPARE_SLOTS_DEFAULT)
    out = {"kind": "shm", "path": path, "size": int(mailbox.tensor.numel()), "n_seats": n_seats, "seat": int(seat),
           "slots": int(mailbox.slots), "stride": int(mailbox.stride), "payload_bytes": int(codec.nbytes),
           "spare_per_layer": max(0, int(spare_per_layer))}
    if lane:  # formhp-v100-directlane-1107: the direct lane beside the mailbox (CPU-tier moves and the named fallback keep the mailbox)
        out["lane"] = dict(lane)
    if mb_mode:   # formhp-v100-up-1107: "ckpt" = the mailbox halves are header-only; set ONLY when the host really fills the UP payloads itself
        out["mb_mode"] = str(mb_mode)
    return out


def raw_up_blocker(sel_format: Optional[str] = None) -> Optional[str]:
    """formhp-v100-up-1107: why the HOST cannot land the experts a raw-format V100 (int4 / FP8 / MXFP4) releases -- None = it can. The host needs
    its OWN arena form of the format: the boot's expert format must be a Marlin one ('grouped' = any group descriptor, 'int4g128') and, for
    'grouped', ``marlin_grouped.marlin_refusal(descriptor)`` must name no refusal. ``sel_format`` None = ask the boot's format (the planner side:
    :func:`formhp_construct.swap_static_seats`, before any V100 handshake); a non-raw format (nvfp4, gguf) is never blocked."""
    from flliper.srt import formhp_expert_format as ef

    fmt = ef.current()
    if sel_format is not None and sel_format not in ("int4", "fp8", "mxfp4"):
        return None
    if sel_format is None and fmt.name not in ("grouped", "int4g128"):
        return None   # nvfp4 / gguf / ...: the V100 payload is the host's own (not a raw-format seat)
    d = getattr(fmt, "descriptor", None)
    if fmt.name not in ("grouped", "int4g128") or d is None:
        return f"the boot's expert format is {fmt.name!r} (grouped / int4g128 expected for a {sel_format} checkpoint)"
    if fmt.name == "grouped":
        from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg

        why = mg.marlin_refusal(d)
        if why is not None:
            return f"the host has no Marlin arena instance for {d.key}: {why}"
    return None


def format_up_source(sel: Any, model_dir: str, param_dtype: Any = None) -> Optional[Callable[[int, int], Any]]:
    """formhp-v100-up-1107: ``up_source(layer, expert) -> (Marlin fields [1, ...], exact)`` for int4 / FP8 / MXFP4 = the host's OWN arena form of an
    expert, built from the checkpoint (``CheckpointExpertSource`` -> ``formhp_swap_cascade.native_to_payload``: the format's Marlin repack, the same
    bytes a LAND from the checkpoint writes). The weights are read-only and on the host: a V100 -> host move needs no payload from the V100.
    None = the host cannot land them (:func:`raw_up_blocker`, named in the log): the seat is then STATIC (``formhp_construct.swap_static_seats`` asks
    the same predicate at the plan, so the cascade never plans a move for it)."""
    if sel is None or sel.format not in ("int4", "fp8", "mxfp4"):
        return None
    import torch

    from flliper.srt import formhp_construct as fc
    from flliper.srt.layers.moe import formhp_swap_cascade as scd

    why = raw_up_blocker(sel.format)
    if why is not None:
        logger.warning("%s: UP of %s experts is not served (%s): this seat serves static", MARK, sel.format, why)
        return None
    src = fc.CheckpointExpertSource(model_dir)
    dt = param_dtype or torch.bfloat16

    def source(layer: int, expert: int):
        return scd.native_to_payload(src.native_expert(int(layer), int(expert)), dt)

    return source


def install_up_fill(mailbox: Any, seat: int, up_source: Callable[[int, int], Any]) -> None:
    """formhp-v100-up-1107: register the host's own source for a header-only mailbox PREPARE (V100 -> CPU tier / host tier halves of an int4 / FP8 /
    MXFP4 seat). ``SwapMailbox.rows`` / ``get`` (:meth:`SwapMailbox.fill_up`) write the slot's payload from it when the cascade reads an UP slot the
    peer marked valid. ``up_source`` = the checkpoint through the format's Marlin repack (:func:`format_up_source`)."""
    mailbox.up_sources[int(seat)] = up_source


def format_payload(sel: Any, model_dir: str, mailbox_nbytes: int) -> Tuple[Optional[int], Optional[Callable[[int, int], Any]]]:
    """formhp-v100-formats-1107: (payload_bytes, payload_source) of this checkpoint's swap payload -- THE one place the lane / handshake take the
    payload size from (``formhp_arena_1cat_raw.payload_nbytes``). NVFP4: (None, None) = the host codec, unchanged. GGUF: the same number as the host
    codec (checked here: a difference is named, not guessed) and the host codec packs it. int4 / FP8 / MXFP4: the checkpoint's raw blocks, built
    per expert by ``checkpoint_payload``."""
    if sel is None or sel.format == "nvfp4":
        return None, None
    from flliper.srt.layers.moe import formhp_arena_1cat_raw as raw

    nb = int(raw.payload_nbytes(sel, model_dir))
    if sel.format == "gguf":
        if nb != int(mailbox_nbytes):
            raise V100JoinError(f"{MARK}: GGUF payload layout of this checkpoint is {nb} B, the host swap codec's slot is {int(mailbox_nbytes)} B: "
                                "the two layouts must be the same table (formhp_v100_gguf.payload_table vs the host's GgufArenaBlock fields)")
        return nb, None
    codec = raw.make_codec(sel, model_dir)

    def source(layer: int, expert: int):
        return raw.checkpoint_payload(sel, model_dir, int(layer), int(expert), codec=codec)

    return nb, source


def write_handshake(shm_dir: str, hs: Mapping[str, Any]) -> str:
    p = handshake_path(shm_dir, int(hs["rank"]))
    write_json_atomic(p, hs)
    # formhp-v100eager-1109 (a): the decode buckets the peer will capture, on the JOIN line (before: only visible in the peer's own log); (b1): with the
    # DecodeWork the ladder books (ONE shared instance of the top rung). The graphs' pool is measured by the peer after its capture and named when the
    # seat is registered (register_v100_households: reply vram.graph_mib).
    _b = [int(x) for x in (hs.get("decode_buckets") or [])]
    logger.info("%s rank %d seat %d tier %d: handshake %s (layout %s, tier map %s, %d experts) decode_buckets=%s (%d graphs, rows %s..%s; booked "
                "DecodeWork %.1f MiB per seat = one shared instance of the top rung, fast-form formula; the graph pools are measured after the capture "
                "and booked when the seat is registered; planned decode pool %.1f MiB = %d buckets x %.2f MiB; named seat bound %.1f MiB, decode_seat_budget_mib) "
                "prefill_buckets=%s", MARK,
                hs["rank"], hs["seat"], hs["tier"], p, layout_fingerprint(hs), hs["tier_map"]["fingerprint"],
                sum(len(v) for v in hs["experts"].values()), _b, len(_b), _b[0] if _b else "-", _b[-1] if _b else "-", decode_work_mib(_b),
                decode_graph_pool_est_mib(len(_b)), len(_b), decode_graph_pool_est_mib(1), decode_seat_budget_mib(_b[-1], ladder=_b) if _b else 0.0, hs.get("prefill_buckets"))
    return p


def map_path(p: str, shm_dir: str, env: Optional[Mapping[str, str]] = None) -> str:
    """The peer's view of a path in the host's (FLLIPER_V100_PATH_MAP "from=to[,from=to]" rewrites prefixes; relative = shm dir)."""
    e = os.environ if env is None else env
    for pair in filter(None, str(e.get("FLLIPER_V100_PATH_MAP", "")).split(",")):
        a, _, b = pair.partition("=")
        if a and p.startswith(a):
            p = b + p[len(a):]
    return p if os.path.isabs(p) else os.path.join(shm_dir, p)


def read_reply(shm_dir: str, rank: int, boot_id: str) -> Optional[Dict[str, Any]]:
    """The peer's reply of THIS boot, or None (no file yet, a torn read, a stale boot_id). A foreign schema refuses by name."""
    try:
        with open(reply_path(shm_dir, rank)) as f:
            r = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    if r.get("schema") != REPLY_SCHEMA or r.get("version") != SCHEMA_VERSION:
        raise V100JoinError(f"{MARK}: rank {rank} reply schema {r.get('schema')!r} v{r.get('version')!r}, expected {REPLY_SCHEMA} "
                            f"v{SCHEMA_VERSION}")
    if r.get("boot_id") is not None and r.get("boot_id") != boot_id:
        return None  # a reply of an earlier boot
    if int(r.get("rank", -1)) != int(rank):
        raise V100JoinError(f"{MARK}: reply file of rank {rank} carries rank {r.get('rank')}")
    if r.get("state") not in REPLY_STATES:
        raise V100JoinError(f"{MARK}: rank {rank} reply state {r.get('state')!r} not one of {REPLY_STATES}")
    return r


#: formhp-v100-t2events-1107: the emergency brake of the reply / board waits -- an event wait returns after at most this long and looks again. NOT
#: the way a reply is found (that is the inotify event of the shm directory); it covers a peer that died without writing and a directory without
#: inotify. Every time the brake, not an event, found the wanted state it is named (``FORMHP-V100-JOIN EVENT-DEADLINE``) and counted.
FS_DEADLINE_S = 2.0


def _event_ms_since_reply(r: Mapping[str, Any]) -> Optional[float]:
    """ms from the moment the peer wrote its reply (its ``t_ns``, wall clock: one kernel for the host and the container) to now; None when the
    stamp is not a plausible one (a hand-written reply in a test, a clock step)."""
    try:
        ms = (time.time_ns() - int(r.get("t_ns", 0))) / 1e6
    except (TypeError, ValueError):
        return None
    return ms if 0.0 <= ms < 600_000.0 else None


def wait_reply(shm_dir: str, rank: int, boot_id: str, want: Sequence[str], timeout_s: float, *,
               clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep,
               poll_s: float = 0.05, watch: Any = None) -> Dict[str, Any]:
    """Wait for a reply of this boot in one of the states ``want``; ``error`` / ``exited`` (when not wanted) and the timeout refuse
    by name. ``serving`` also satisfies a wait for ``pinned`` (the peer passed it).

    formhp-v100-t2events-1107 (Takt-Audit point 6): the wait is an inotify EVENT of the shm directory (the peer writes its reply
    by tmp + ``os.replace``), not a ``sleep(poll_s)`` loop. The watch is armed BEFORE the first read (an event between the read and the wait stays
    queued). ``watch`` = an armed :class:`formhp_fs_event.DirWatch` of the caller (one per join); None = one for this call. An injected ``sleep``
    (the tests' virtual clock) keeps the interval form on that clock; so does a directory inotify cannot watch (named once, ``FS_DEADLINE_S`` is
    then the interval)."""
    from flliper.srt.layers.moe import formhp_fs_event as _fs

    own = None
    if watch is None and sleep is time.sleep:
        own = watch = _fs.DirWatch(shm_dir)
        if not watch.usable:
            logger.warning("%s rank %d: no inotify on %s (%s) -- the reply wait falls back to a %.0f ms interval (named once per wait)", MARK,
                           rank, shm_dir, watch.why, poll_s * 1e3)
            watch.close()
            own = watch = None
    t_end = clock() + max(0.0, float(timeout_s))
    order = {"pinned": 0, "serving": 1}
    last = None
    brake = False   # the previous wait ended on the deadline, not on an event
    try:
        while True:
            r = read_reply(shm_dir, rank, boot_id)
            if r is not None:
                last = r
                st = r["state"]
                if st in want or (st in order and any(w in order and order[st] >= order[w] for w in want)):
                    ms = _event_ms_since_reply(r)
                    if brake and watch is not None and watch.wait(0.0):
                        brake = False   # an event was queued meanwhile: the file event found it, not the deadline
                    try:
                        from flliper.srt import formhp_v100_events_effect as _ev

                        if brake:
                            _ev.deadline("host-reply")
                            logger.warning("%s EVENT-DEADLINE rank %d: the reply (state %s) was found by the %.1f s deadline, not by a file event -- "
                                           "the emergency brake took over", MARK, rank, st, FS_DEADLINE_S)
                        elif ms is not None:
                            _ev.note("host-reply", ms)
                    except Exception:  # noqa: BLE001 -- an instrument
                        pass
                    return r
                if st in ("error", "exited"):
                    raise V100JoinError(f"{MARK}: rank {rank} (seat {r.get('seat')}) reported {st}: {r.get('error') or 'no reason'}")
            left = t_end - clock()
            if left <= 0.0:
                raise V100JoinError(f"{MARK}: rank {rank}: no reply in state {list(want)} after {timeout_s:.0f} s "
                                    f"(last: {None if last is None else last.get('state')}) -- {reply_path(shm_dir, rank)}")
            if watch is not None:
                brake = not watch.wait(min(left, FS_DEADLINE_S))
            else:
                sleep(poll_s)
    finally:
        if own is not None:
            own.close()


def check_reply(hs: Mapping[str, Any], reply: Mapping[str, Any]) -> None:
    """The peer read the handshake the host wrote: seat / tier / layout fingerprint / tier-map digest equal, else a named refusal."""
    rank = hs["rank"]
    for k in ("seat", "tier"):
        if int(reply.get(k, -1)) != int(hs[k]):
            raise V100JoinError(f"{MARK}: rank {rank} reply {k}={reply.get(k)}, the handshake says {hs[k]}")
    fp = reply.get("fingerprint") or {}
    want = layout_fingerprint(hs)
    if fp.get("layout") != want:
        raise V100JoinError(f"{MARK}: rank {rank} layout fingerprint {fp.get('layout')!r}, the host's handshake digests to {want}")
    if fp.get("tier_map") != hs["tier_map"]["fingerprint"]:
        raise V100JoinError(f"{MARK}: rank {rank} tier map {fp.get('tier_map')!r}, the host's is {hs['tier_map']['fingerprint']}")
    want_k = hs.get("kernel") or dict(forms().V1_KERNEL)
    if "kernel" in reply and reply.get("kernel") != want_k:  # formhp-v100-generic-1106 (a v1 peer sends none)
        raise V100JoinError(f"{MARK}: rank {rank} computes with kernel {reply.get('kernel')}, the host planned {want_k}")


def check_probe(reply: Mapping[str, Any], read: Callable[[int, int], bytes]) -> None:
    """Read the peer's 16 probe bytes back THROUGH the host's mapping of its window (``read(offset, n)``): equal, or a hard named
    refusal -- a mapping that lands somewhere else must never carry a request."""
    pr = reply.get("probe") or {}
    off, hx = pr.get("offset"), pr.get("hex")
    if not isinstance(off, int) or not isinstance(hx, str) or len(hx) != 2 * PROBE_BYTES:
        raise V100JoinError(f"{MARK}: rank {reply.get('rank')} reply carries no probe ({pr!r})")
    got = bytes(read(int(off), PROBE_BYTES))
    if got.hex() != hx:
        raise V100JoinError(f"{MARK}: rank {reply.get('rank')} probe at window offset {off}: read {got.hex()}, the peer wrote {hx} -- "
                            "the host's mapping of the V100 window does not land in it")


# ---------------------------------------------------------------------------------------------------------------- windows (shm)
@dataclass
class ShmWindow:
    """A window as a file in the shm dir (the CPU test variant of both sides, and a host-staged fallback)."""

    path: str
    size: int
    mm: Any = None

    @classmethod
    def create(cls, path: str, size: int) -> "ShmWindow":
        import mmap

        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            os.ftruncate(fd, int(size))
            mm = mmap.mmap(fd, int(size), mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        finally:
            os.close(fd)
        return cls(path, int(size), mm)

    @classmethod
    def open(cls, path: str) -> "ShmWindow":
        import mmap

        fd = os.open(path, os.O_RDWR)
        try:
            n = os.fstat(fd).st_size
            mm = mmap.mmap(fd, n, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        finally:
            os.close(fd)
        return cls(path, n, mm)

    def read(self, off: int, n: int) -> bytes:
        return bytes(self.mm[int(off): int(off) + int(n)])

    def write(self, off: int, data: bytes) -> None:
        self.mm[int(off): int(off) + len(data)] = data

    def descriptor(self, shm_dir: str) -> Dict[str, Any]:
        rel = os.path.relpath(self.path, shm_dir) if self.path.startswith(os.path.abspath(shm_dir)) else self.path
        return {"kind": "shm", "path": rel, "size": int(self.size)}

    def close(self) -> None:
        if self.mm is not None:
            self.mm.close()
            self.mm = None


# ---------------------------------------------------------------------------------------------------------------- windows (BAR1, GPU)
@dataclass
class HostBar1Window:
    """The host window of ONE V100 seat in the 5090's VRAM, written by the V100 through the 5090's BAR1 (GPU only, untested on CPU).
    ``descriptor()`` = the handshake's ``host_window``."""

    host_bdf: str
    v100_bdf: str
    size: int
    dptr: int = 0
    handle: int = 0
    bar1_offset: int = 0
    _cuda: Any = None
    _holder: Any = None
    _hold: int = 0
    _keep_fds: List[int] = field(default_factory=list)
    _retained: Optional[int] = None  # the CUdevice whose primary context create() retained (None = a context was already current)

    @classmethod
    def create(cls, host_ordinal: int, host_bdf: str, v100_bdf: str, size: int) -> "HostBar1Window":
        from flliper.srt.distributed.device_communicators import barlink_bar1 as bb

        cu = bb._Cuda()
        retained = ensure_cuda_context(cu, int(host_ordinal))  # formhp-v100-1106: memset / dma-buf need a current context
        dptr, handle, n = cu.vmm_alloc(int(host_ordinal), int(size))  # PINNED, POSIX_FD, no gpuDirectRDMACapable (_prop)
        cu.memset_d8(dptr, 0, n)
        fd, keep, _how = cu.dmabuf_fd(dptr, handle, n, int(host_ordinal))
        holder = bb.Holder()
        hold, sg, _total = holder.hold(fd, v100_bdf)  # attach AS the V100: the BAR1 pages it will write through
        win = bb.bar1_window(host_bdf)
        start, length, _n = bb.bar1_contiguous_prefix(sg, win)
        if length < n:
            holder.release(hold)
            raise V100JoinError(f"{MARK}: host window for {v100_bdf}: only {length} B of {n} B mapped contiguously in {host_bdf}'s BAR1 "
                                f"from the buffer's first byte (sg start {start:#x})")
        off = int(start) - int(win.base)
        if off % 4096:
            holder.release(hold)
            raise V100JoinError(f"{MARK}: host window BAR1 offset {off:#x} not page aligned")
        return cls(host_bdf, v100_bdf, n, dptr, handle, off, cu, holder, hold, [fd, *keep], retained)

    def descriptor(self) -> Dict[str, Any]:
        return {"kind": "bar1", "bdf": self.host_bdf, "bar1_offset": int(self.bar1_offset), "size": int(self.size)}

    def close(self) -> None:
        if self._holder is not None and self._hold:
            self._holder.release(self._hold)
            self._hold = 0
        for f in self._keep_fds:
            try:
                os.close(f)
            except OSError:
                pass
        self._keep_fds = []
        if self._cuda is not None and self.dptr:
            self._cuda.vmm_free(self.dptr, self.handle, self.size)
            self.dptr = 0
        if self._cuda is not None and self._retained is not None:
            try:
                self._cuda.drv.cuDevicePrimaryCtxRelease_v2(ctypes.c_int(int(self._retained)))
            except Exception:  # noqa: BLE001 -- teardown never masks the real error
                pass
            self._retained = None


def ensure_cuda_context(cu: Any, ordinal: int) -> Optional[int]:
    """formhp-v100-1106: a current CUDA context for the driver-API calls of the window (cuMemsetD8_v2 answers 201 without one). A context
    that is already current (torch's) stays as it is -> None; else the PRIMARY context of ``ordinal`` is retained and made current -> the
    CUdevice to release at close (cuDevicePrimaryCtxRelease_v2). ``cu`` = barlink_bar1._Cuda (``drv`` = libcuda; ``_d`` checks rc)."""
    drv = cu.drv
    cu._d("cuInit", ctypes.c_uint(0))
    cur = ctypes.c_void_p(0)
    cu._d("cuCtxGetCurrent", ctypes.byref(cur))
    if cur.value:
        return None
    dev = ctypes.c_int(0)
    cu._d("cuDeviceGet", ctypes.byref(dev), ctypes.c_int(int(ordinal)))
    ctx = ctypes.c_void_p(0)
    cu._d("cuDevicePrimaryCtxRetain", ctypes.byref(ctx), dev)
    try:
        cu._d("cuCtxSetCurrent", ctx)
    except Exception:
        drv.cuDevicePrimaryCtxRelease_v2(dev)
        raise
    return int(dev.value)


#: formhp-pf1-1107 (PF1): what the V100 routes did, for the FORMHP-PF1 ON line and the FEATURE-EFFECT pf1-v100-flag. ``routes`` = mapped V100
#: windows with the ring on; ``ring_*`` = C++ put-ring calls (payload+flag / flag only); ``fallback_*`` = the old per-put Python copies
#: (host-synchronous: each one is a defect on a prefill pass, named once); ``consumed_inbox`` = consumed flags written on the inbox stream
PF1_STATS: Dict[str, int] = {"routes": 0, "ring_puts": 0, "ring_flags": 0, "fallback_puts": 0, "fallback_flags": 0,
                             "fences": 0, "consumed_inbox": 0, "bad_ptr": 0, "traced": 0}
#: formhp-v100-directlane-1107: the same counters for the swap LANE's staging mapping (``PeerBar1Mapping.map(quiet=True)``) -- its ring calls and fences
#: are not the request route's: FEATURE-EFFECT pf1-v100-flag must not count them (the lane has FEATURE-EFFECT v100-lane)
LANE_PF_STATS: Dict[str, int] = dict(PF1_STATS)
PF1_MARK = "FORMHP-PF1"
#: the Soll of FEATURE-EFFECT pf1-v100-flag (formhp_pf1_effect reads them): put_flag + put_xfer host ms and coll_flag host ms per >= 8k
#: pass of rank 0 (plan PF1 abnahme: put_flag <= 20, coll_flag <= 30; put_xfer = 1152 ring calls x <= 30 us + margin), prefill tok/s
PF1_PUT_MS_MAX = 60.0
PF1_COLL_FLAG_MS_MAX = 30.0
PF1_TOK_S_SOLL = 6648.0
_PF1_NAMED: set = set()


def _pf1_env(name: str, default: bool) -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(getattr(envs, name).get())
    except Exception:  # noqa: BLE001 -- a stub env (tests): the default
        return default


#: first-use trace (boot 2e8632409d: the 5090 died in the first prefill window that used the ring on a V100 route -- Xid 13 / Xid 31 @ 0x0,
#: ENGINE GRAPHICS; the core dump named _gather_ple_embedding_gated_kernel, not this path -- the trace stays as the proof for later). The first
#: ``TRACE_FIRST`` ring calls of the process run in SINGLE STEPS (payload, fence, flag -- the same copies in the same stream order), each
#: logged BEFORE (pointers) and AFTER (stream synchronized, so a fault surfaces in that step); the last "BEGIN" line without its "OK" in a
#: dead boot's log names the operation.
TRACE_FIRST = 4


def _capturing() -> bool:
    """A CUDA stream capture is running on the current stream: the ring (events, host-pinned staging, copies) is never issued then."""
    try:
        import torch

        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return False


class PF1CaptureError(V100JoinError):
    """The V100 window's route was used while a CUDA stream capture is running on the current stream. A capture is never branched (``_strm``'s
    ``wait_stream`` would fork the capture into the route stream and leave it unjoined) and never given the old pageable copy; the caller is
    wrong, so it is named (decode graphs write the window with kernels through ``graph_window_ptr``, they do not use the route)."""


def _no_capture(op: str) -> None:
    if _capturing():
        raise PF1CaptureError(f"PF1 V100 window used inside a CUDA graph capture: {op}")


def pf1_check_ptrs(kind: str, stream: int, *, window: Tuple[int, int], dst: int = 0, header: bool = False, parts: Sequence[Tuple[int, int]] = (),
                   flag_dst: int = 0, fence_src: int = 0, fence_dst: int = 0) -> Optional[str]:
    """The pointers of ONE ring call, checked before it starts (pure). None = fine, else the named defect. Nothing but a valid pointer ever
    reaches the driver: a zero / out-of-window destination, a zero source of a non-empty part, a half-given fence, a zero stream handle
    on a CUDA ring (the legacy NULL stream) -- each would be a copy to or from address 0."""
    lo, hi = int(window[0]), int(window[1])
    if lo <= 0:
        return "the window's device pointer is 0 (never mapped into this process)"
    if kind == "cuda" and not stream:
        return "stream handle 0 (the legacy NULL stream)"
    nb = 16 if header else 0
    if header or parts:
        if not dst:
            return "payload destination 0"
        for i, (ptr, n) in enumerate(parts):
            if int(n) > 0 and not ptr:
                return f"part {i} ({int(n)} B) has source pointer 0"
            nb += int(n)
        if not (lo <= int(dst) and int(dst) + nb <= hi):
            return f"payload [{int(dst):#x}, +{nb}) outside the V100 window [{lo:#x}, {hi:#x})"
    if flag_dst:
        if not (lo <= int(flag_dst) and int(flag_dst) + 4 <= hi):
            return f"flag destination {int(flag_dst):#x} outside the V100 window [{lo:#x}, {hi:#x})"
    if bool(fence_src) != bool(fence_dst):
        return f"fence half-given (src {int(fence_src):#x}, dst {int(fence_dst):#x})"
    if fence_src and not (lo <= int(fence_src) and int(fence_src) + 4 <= hi):
        return f"fence source {int(fence_src):#x} outside the V100 window [{lo:#x}, {hi:#x})"
    return None


def _pf1_named(key: str, text: str) -> None:
    if key not in _PF1_NAMED:
        _PF1_NAMED.add(key)
        logger.warning("%s %s", PF1_MARK, text)


#: formhp-oom7w-1108: how the ring's sources were protected for the route stream -- ``pendfree`` = an event-ordered hold (formhp_pendfree),
#: ``record_stream`` = the allocator's stream use (pendfree switched off / a capture running: its own fallback, FLLIPER_FORMHP_PENDFREE)
ROUTE_PROTECT: Dict[str, int] = {"pendfree": 0, "record_stream": 0}
_ROUTE_PROTECT_SAID = [False]


def _route_protect(tensors: Sequence[Any], st: Any) -> None:
    """formhp-oom7w-1108: keep the blocks of ``tensors`` from reuse until the route stream ``st`` passed the ring copies just queued on it.

    Cause (230v7w, 5090 OOM; the same signature on passes with a short context in every boot since 1107_164333 = the first boot
    with aede05df3, none in the V100 boots before it): ``record_stream(route stream)`` put a stream use on the window's request payload (h_wire / ids32 / w32
    and range A's early copy -- blocks of the pass stream, inside the kept pass pool). torch < 2.13 parks every free of such a block for the
    whole pass while the pass pool routes (``captures_underway``; formhp_pendfree's module note); only a malloc in a moment WITHOUT a route
    runs ``process_events`` -- in practice the QSA prefill logits allocated outside the route (formhp_pfpool §92, qsa/mqa.py), which happens
    only from CLASS_MIN_BYTES (10 MiB = rows x compressed keys x 4 B) on: a pass with a short context never leaves the route. So such passes kept every layer's payload as "pending free": 43 x (20 + 10 MiB + ids/weights) = 1337 MiB
    in the kept pool at the OOM (snapshot formhp-oom-pools-827-1.pickle; FORMHP-PF-LAYERMEM pending_last=pending_max=1463 MiB at
    4096 rows), no price had them, the pool outgrew the free bytes.

    Now the protection of formhp-pendfree-1104: the references are held (no stream use) and released at once -- ``formhp_pfcpp.put`` queued
    payload, fence and flag on ``st`` inside the call that just returned, so the release event recorded on ``st`` lies behind the copies;
    the reference drops at the next pendfree poll (every prefill window entry, every other window, every release) once ``st`` passed it, and
    the block goes straight back to its pool. Later than the old free, never earlier: exactly what record_stream promised. pendfree switched
    off or a capture running: record_stream as before (counted). Never raises."""
    ts = [t for t in tensors if t is not None]
    if not ts or st is None:
        return
    tk = None
    try:
        from flliper.srt import formhp_pendfree as _pendfree

        tk = _pendfree.hold(ts, (st,), rows=0)
        if tk is not None:
            _pendfree.release(tk)
            ROUTE_PROTECT["pendfree"] += 1
            if not _ROUTE_PROTECT_SAID[0]:
                _ROUTE_PROTECT_SAID[0] = True
                logger.info("%s ROUTE-PENDFREE on: the V100 ring's sources are held until the route stream passed them (formhp_pendfree, one "
                            "event per put on the route stream), not record_stream'd -- torch < 2.13 parks those frees for the whole pass while "
                            "the kept pass pool routes (230v7w 22:28:19Z OOM: 1337 MiB pending in the kept pool). Effect: FEATURE-EFFECT "
                            "pendfree / FORMHP-PF-LAYERMEM pending_max per row, FORMHP-POOLS kept row 'p'; FLLIPER_FORMHP_PENDFREE=0 = "
                            "record_stream (formhp-oom7w-1108)", PF1_MARK)
            return
    except Exception:  # noqa: BLE001 -- the allocator's stream use below is always correct
        tk = None
    ROUTE_PROTECT["record_stream"] += 1
    for t in ts:
        try:
            t.record_stream(st)
        except Exception as _gone:  # noqa: BLE001 -- a CPU tensor of a test
            from flliper.srt.formhp_swallowed import note_poison

            note_poison("formhp_v100_host._route_protect", _gone)


class ConsumedWaitProbe:
    """formhp-pf1-1107 (review M3): how long a consumed flag written on the inbox stream really waits. Every ``EVERY``-th flag gets a timing
    event on the inbox stream BEFORE its ring call and one on the route stream AFTER it; the pair is read later (never waited for) ->
    ms from issue to the flag's turn on the route stream's in-order queue. The route stream is IN ORDER: a consumed flag queues behind
    every earlier request put of the route, and each of those waited (``wait_stream``) for the compute stream of its time -- moving the
    flag to the inbox stream removes only the flag's OWN wait for the compute backlog, not the route's FIFO. This is that remainder,
    in FEATURE-EFFECT ``pf1-v100-flag`` (consumed_wait_ms)."""

    EVERY = 16
    MAX_PENDING = 32

    def __init__(self, event_factory: Optional[Callable[[], Any]] = None):
        self._factory = event_factory
        self.n = 0
        self.pending: List[Tuple[Any, Any]] = []
        self.done: List[float] = []

    def _ev(self) -> Any:
        if self._factory is not None:
            return self._factory()
        import torch

        return torch.cuda.Event(enable_timing=True)

    def begin(self, inbox_stream: Any) -> Any:
        self.n += 1
        if self.n % self.EVERY:
            return None
        try:
            ev = self._ev()
            ev.record(inbox_stream)
            return ev
        except Exception:  # noqa: BLE001 -- an instrument
            return None

    def end(self, ev0: Any, route_stream: Any) -> None:
        if ev0 is None or route_stream is None:
            return
        try:
            ev1 = self._ev()
            ev1.record(route_stream)
            if len(self.pending) >= self.MAX_PENDING:
                self.pending.pop(0)
            self.pending.append((ev0, ev1))
            self.harvest()
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    def harvest(self) -> None:
        keep = []
        for a, b in self.pending:
            try:
                if b.query():
                    self.done.append(float(a.elapsed_time(b)))
                    continue
            except Exception:  # noqa: BLE001
                continue
            keep.append((a, b))
        self.pending = keep

    def take(self) -> List[float]:
        self.harvest()
        out, self.done = self.done, []
        return out


CONSUMED_PROBE = ConsumedWaitProbe()


@dataclass
class PeerBar1Mapping:
    """The host's mapping of a V100 seat's window AND its route in the host's exchange transport (S5d, the BAR1 production path):
    the slice ``[bar1_offset, +size)`` of the V100's ``resource1_wc``, ``cudaHostRegister(IoMemory)`` on the host card (barlink_bar1
    step 6), its device pointer (``cudaHostGetDevicePointer``) for the captured decode kernels (``graph_window_ptr``) and for the
    route's own copies: ``put`` = an async copy of the staged payload into ``dev_ptr + offset`` on the route's stream (after the
    producing stream), ``set_flag`` = a 4-byte copy from a pinned staging word on the SAME stream behind the payload (posted writes are
    ordered per direction: the flag never overtakes its payload -- the fence), ``get`` / ``read`` = reads back through the mapping.
    ``cuda`` is injectable (``barlink_bar1._Cuda`` on the rig; a CPU mock in the tests).

    formhp-pf1-1107 (PF1): ``set_flag`` and ``put_parts`` (payload + fence + flag in one call) run through the C++ put ring
    (``formhp_pfcpp.put`` -> ``formhp_pf_put``, the 3080 route's path): every copy is queued on the route stream and the issuing thread
    returns at once. The old ``set_flag`` copied a PAGEABLE ctypes word into the window, which the driver runs host-synchronous (the
    host waited for the whole compute stream behind ``_strm()`` -- 0.9-3.2 ms per put, 1.35 s of a 11k pass).
    MEMORY ORDER (data before flag): payload copies, the read-back fence and the flag copy are issued on ONE stream (the route's) in this
    order and execute in that order, but stream order alone does not order the PCIe writes: the 5090 has Relaxed Ordering enabled (lspci
    15:00.0 DevCtl RlxdOrd+), so posted writes may overtake each other. The OLD code was not ordered by the stream either -- its flag was a
    host-synchronous host-to-host copy issued long after the payload (a time gap). The asynchronous path closes the gap with the 3080
    route's mechanism: between payload and flag a 4-byte NON-posted read of the window (``fence_src`` = window base), which cannot pass
    the posted payload writes ahead of it (``FLLIPER_FORMHP_PF1_FENCE``, default ON; 0 = A/B only). The flag word is staged in local device
    memory (ring slot) and takes the same copy-engine -> PCIe path as the payload. The source tensors are protected from reuse by
    ``record_stream`` on the route stream; the ring slot of a flag word is recycled only after its event (256 puts later). Every ring call
    is checked first (``pf1_check_ptrs``: no zero / out-of-window pointer reaches the driver), never issued inside a stream capture, and
    the first ``TRACE_FIRST`` run in logged single steps (FORMHP-PF1 TRACE). Boot 2e8632409d lost the 5090 (Xid 13 / Xid 31 at address 0,
    ENGINE GRAPHICS) in ``_gather_ple_embedding_gated_kernel`` (GPU core gpucore.789), NOT in this path.
    cuStreamWriteValue32 onto the IoMemory window was not taken: not provable without a GPU (stream memops on cudaHostRegisterIoMemory
    memory of a card under a second driver are undocumented) -- the ring is what the 3080 route already runs."""

    bdf: str
    bar1_offset: int
    size: int
    host_addr: int = 0
    dev_ptr: int = 0
    _map: Any = None
    _cuda: Any = None
    _stream: Any = None
    _pending: Any = None
    _keep: List[Any] = field(default_factory=list)
    _flag_words: Any = None
    _flag_i: int = 0
    #: formhp-pf1-1107: the ring switches (``FLLIPER_FORMHP_PF1_RING`` / ``_FENCE``), the dirty bit (a payload / kernel put is
    #: in front of the next flag -> fence it), the fence word (local, 4 B) and ``pf_sim`` (tests: host memory as the window, CPU build)
    ring_on: bool = True
    fence_on: bool = True  # default ON: the 5090 has RlxdOrd+ (see FLLIPER_FORMHP_PF1_FENCE in environ.py)
    pf_sim: bool = False
    #: the dirty bit belongs to the ROUTE STREAM's order (payload / kernel put queued on it, flag not yet fenced). Every flag of this
    #: route -- request arrival, consumed -- is written on that stream, so a fenced flag clears it. A future route that writes consumed
    #: flags on a stream OF ITS OWN must not clear it: its fence would not order the payload still queued on this stream.
    _dirty: bool = False
    _fence_word: Any = None
    #: formhp-v100-directlane-1107: this mapping is a swap lane's (its counters go to LANE_PF_STATS, not to the request route's PF1_STATS)
    lane_stats: bool = False

    @property
    def _pfs(self) -> Dict[str, int]:
        return LANE_PF_STATS if self.lane_stats else PF1_STATS

    FLAG_RING = 256

    @classmethod
    def map(cls, reply_window: Mapping[str, Any], *, cuda: Any = None, mapper: Optional[Callable[[str, int, int], Any]] = None,
            stream: Any = None, pf_sim: bool = False, quiet: bool = False) -> "PeerBar1Mapping":
        """``mapper(resource path, length, page-aligned offset) -> object with .address / .close()`` (default
        ``barlink_iomap.map_io_guarded`` over ``/sys/bus/pci/devices/<bdf>/resource1_wc``).

        formhp-v100-directlane-1107: ``quiet`` = a second window of the same V100 (the swap lane's staging region): the PF1 ON line and the
        PF1 route count belong to the request window only."""
        import mmap as _mm

        bdf, off, n = str(reply_window["bdf"]), int(reply_window["bar1_offset"]), int(reply_window["size"])
        if int(reply_window.get("runs", 1)) != 1:
            raise V100JoinError(f"{MARK}: V100 {bdf} window in {reply_window.get('runs')} BAR1 runs; the host maps one")
        page = _mm.PAGESIZE
        m_off = (off // page) * page
        lead = off - m_off
        res = f"/sys/bus/pci/devices/{bdf}/resource1_wc"
        if mapper is None:
            from flliper.srt.distributed.device_communicators.barlink_iomap import map_io_guarded

            def mapper(path: str, length: int, offset: int):
                try:
                    fd = os.open(path, os.O_RDWR | os.O_SYNC)
                except OSError as exc:
                    raise V100JoinError(f"{MARK}: {path} could not be opened ({exc})") from exc
                try:
                    return map_io_guarded(fd, length, offset)
                finally:
                    os.close(fd)
        m = mapper(res, n + lead, m_off)
        if cuda is None:
            from flliper.srt.distributed.device_communicators import barlink_bar1 as bb

            cuda = bb._Cuda()
        base = int(m.address)
        try:
            cuda.register_io(base, n + lead)
        except Exception as exc:  # noqa: BLE001 -- named
            m.close()
            raise V100JoinError(f"{MARK}: cudaHostRegister(IoMemory) of {res} [{off:#x}, +{n}) failed: {exc}") from exc
        dptr = int(cuda.dev_ptr(base))
        if not dptr:
            m.close()
            raise V100JoinError(f"{MARK}: cudaHostGetDevicePointer of {res} [{off:#x}, +{n}) gave 0")
        out = cls(bdf, off, n, base + lead, dptr + lead, m, cuda, stream)
        out.lane_stats = bool(quiet)
        import ctypes

        out._flag_words = (ctypes.c_uint32 * cls.FLAG_RING)()  # the staging words of the flags (host memory, a ring)
        out.pf_sim = bool(pf_sim)  # tests: host memory as the window, the CPU build of the ring
        out.ring_on = _pf1_env("FLLIPER_FORMHP_PF1_RING", True)
        out.fence_on = _pf1_env("FLLIPER_FORMHP_PF1_FENCE", True)
        if quiet:
            return out
        PF1_STATS["routes"] += 1  # a V100 route exists: the FEATURE-EFFECT judges the pass whatever the ring does
        eff, why = out._ring_state(create=False)
        logger.info("%s %s V100 %s window [%#x, +%d): flag and put_parts via the C++ put ring=%s%s [switch FLLIPER_FORMHP_PF1_RING], read-back fence=%d "
                    "(FLLIPER_FORMHP_PF1_FENCE), consumed flag on the inbox stream=%d (FLLIPER_FORMHP_PF1_CONSUMED_INBOX); "
                    "%s; the benefit is FEATURE-EFFECT pf1-v100-flag: put_flag+put_xfer <= %.0f ms and coll_flag <= %.0f ms per >= 8k pass, "
                    "prefill >= %.0f tok/s",
                    PF1_MARK, "ON" if eff else "OFF", bdf, off, n, "1" if eff else "0", f" ({why})" if why else "", int(out.fence_on),
                    int(_pf1_env("FLLIPER_FORMHP_PF1_CONSUMED_INBOX", True)),
                    ("no host-synchronous copy per put (was a pageable cudaMemcpyAsync behind the compute stream)" if eff else
                     "EVERY flag and put runs the old host-synchronous pageable copy (1152 puts x 0.9-3.2 ms per 11k pass)"),
                    PF1_PUT_MS_MAX, PF1_COLL_FLAG_MS_MAX, PF1_TOK_S_SOLL)
        return out

    # -- the exchange transport ops of a route -------------------------------------------------------------------------------------
    def _check(self, offset: int, nbytes: int) -> None:
        if offset < 0 or nbytes < 0 or offset + nbytes > self.size:
            raise V100JoinError(f"{MARK}: {nbytes} B at {offset} overrun the {self.size}-byte window of V100 {self.bdf}")

    def _stream_obj(self) -> Any:
        """The route's torch stream (created on first use); None = no CUDA (a mock / CPU test)."""
        st = self._stream
        if st is None:
            try:
                import torch

                if torch.cuda.is_available():
                    self._stream = st = torch.cuda.Stream()
            except Exception:  # noqa: BLE001
                st = None
        return st

    def _strm(self) -> int:
        _no_capture("_strm")  # a wait_stream here would fork the capture into the route stream (unjoined)
        st = self._stream_obj()
        if st is not None:
            try:
                import torch

                st.wait_stream(torch.cuda.current_stream(st.device))  # behind the producer of the payload
            except Exception:  # noqa: BLE001 -- a mock stream
                pass
        return int(getattr(st, "cuda_stream", 0) or 0)

    # -- formhp-pf1-1107: the C++ put ring -----------------------------------------------------------------------------------------
    def _ring_state(self, create: bool = True) -> Tuple[bool, str]:
        """``(the ring can serve this route, why not)``: switch on, formhp_pfcpp on, a CUDA stream -- or the test build. ``create=False``
        (the ON line at map time) only asks torch whether CUDA exists instead of creating the route stream on whatever device is current."""
        if not self.ring_on:
            return False, "FLLIPER_FORMHP_PF1_RING=0"
        from flliper.srt.layers.moe import formhp_pfcpp

        if not formhp_pfcpp.enabled():
            return False, "FLLIPER_FORMHP_PF_CPP=0: the C++ put path is off everywhere"
        if _capturing():
            return False, "a CUDA stream capture is running on this stream (the ring is never issued inside a capture)"
        if self.pf_sim:
            return True, ""
        if create:
            ok = self._stream_obj() is not None
        else:
            try:
                import torch

                ok = self._stream is not None or bool(torch.cuda.is_available())
            except Exception:  # noqa: BLE001
                ok = False
        return (True, "") if ok else (False, "no CUDA stream (torch.cuda unavailable)")

    def _ring_ready(self) -> bool:
        return self._ring_state()[0]

    @property
    def route_stream(self) -> Any:
        """The route's torch stream (None before its first use / without CUDA): where the consumed-wait probe records its end event."""
        return self._stream

    @property
    def flag_nonblocking(self) -> bool:
        """What the exchange asks before it moves the consumed flag onto the inbox stream: a flag to this route never blocks the host."""
        return self._ring_ready()

    def flag_copy_address(self, dst: int, offset: int) -> Optional[int]:
        """nemochonk-1223 (FORMHP-COLLECT-WINDOW): where a 4-byte copy on any stream of this card writes the flag word at ``offset`` -- the way :meth:`set_flag` goes (host word -> word on the
        card -> window), for a word that orders nothing on the route's stream (a consumed word: the slot it frees was read before it on the caller's stream). None = the ring does not serve
        this route."""
        if not self._ring_ready() or self.pf_sim or not self.dev_ptr or int(offset) % 4 or offset < 0 or offset + 4 > self.size:
            return None
        return int(self.dev_ptr) + int(offset)

    def send_route(self, dst: int) -> Any:
        """nemochonk-1224 (FORMHP-SEND-WINDOW): the addresses, the stream and the fence of :meth:`put_parts` with a flag, for a caller that queues whole requests itself -- on THIS route's
        stream: table records and flags go out on it too, and a request stands behind those that were queued before it. None = the ring does not serve this route."""
        if not self._ring_ready() or self.pf_sim or not self.dev_ptr:
            return None
        from flliper.srt.layers.moe.formhp_transport import SendRoute

        def sent(n: int) -> None:                # (_dirty stays what it is: a fence somebody else still owes)
            self._pfs["ring_puts"] += n
            self._pfs["fences"] += n if self.fence_on else 0

        return SendRoute(int(self.dev_ptr), self._stream_obj(), bool(self.fence_on), sent)

    def _ring_target(self):
        """``(kind, cuda stream handle, device index)`` for one ring call (waits the route stream behind the current stream first), or
        None = the old Python copies."""
        if not self._ring_ready():
            return None
        if self.pf_sim:
            return "cpu", 0, -1
        st = self._stream_obj()
        dev = getattr(getattr(st, "device", None), "index", None)
        return "cuda", self._strm(), (-1 if dev is None else int(dev))

    def _fence_ptr(self, kind: str, idx: int) -> int:
        w = self._fence_word
        if w is None:
            import torch

            w = self._fence_word = torch.zeros(1, dtype=torch.int32, device=("cpu" if kind == "cpu" else (f"cuda:{idx}" if idx >= 0 else "cuda")))
        return int(w.data_ptr())

    def _ring_put(self, kind: str, stream: int, idx: int, *, dst: int = 0, header=None, parts=(), flag: Optional[Tuple[int, int]] = None,
                  fence: bool = False, fence_only: bool = False) -> bool:
        """One logical put on the ring: validated first (``pf1_check_ptrs``: False + a named line instead of a bad pointer reaching the
        driver), the first ``TRACE_FIRST`` of the process in single steps (see there). ``fence_only`` (formhp-v100-lanebw-1107): the read-back
        fence without a flag in the same call (the C++ put runs payload, fence and flag independently); ``fence`` alone still needs a flag."""
        from flliper.srt.layers.moe import formhp_pfcpp

        kw: Dict[str, int] = {}
        if flag is not None:
            kw = dict(flag_dst=self.dev_ptr + int(flag[0]), flag_value=int(flag[1]))
        if flag is not None or fence_only:
            if fence:
                # WHY the fence reads FROM THE V100 WINDOW: a non-posted read orders only the posted writes to the SAME target; a read of the
                # 5090's own memory would order nothing. The 3080 route does the same (fence_src = dev_ptr). Only 4 bytes of the window's
                # first word are read, no payload; reads through this IoMemory mapping are proven (S5 read-back measurement over the V100
                # window c1fb422f5 / 06070eb60, decode read-back at UNPROBED). The source is exactly the window start and is checked to lie
                # inside the registered range by pf1_check_ptrs below, like every pointer of the call.
                kw.update(fence_src=self.dev_ptr, fence_dst=self._fence_ptr(kind, idx))
        spans = [(int(p), int(n)) for p, n in parts]
        bad = pf1_check_ptrs(kind, stream, window=(self.dev_ptr, self.dev_ptr + self.size), dst=dst, header=header is not None, parts=spans,
                             flag_dst=kw.get("flag_dst", 0), fence_src=kw.get("fence_src", 0), fence_dst=kw.get("fence_dst", 0))
        if bad is not None:
            self._pfs["bad_ptr"] += 1
            _pf1_named("bad_ptr:" + bad, f"V100 {self.bdf}: ring call REFUSED before the driver saw it ({bad}); the old copies run")
            return False
        if self._pfs["traced"] < TRACE_FIRST:
            self._pfs["traced"] += 1
            return self._ring_put_traced(kind, stream, idx, dst, header, parts, kw)
        return formhp_pfcpp.put(kind, dst=dst, header=header, parts=parts, stream=(stream or None), cuda_device=idx, **kw)

    def _ring_put_traced(self, kind: str, stream: int, idx: int, dst: int, header, parts, kw: Dict[str, int]) -> bool:
        """The first ring calls in single steps, synchronized and logged (the same copies in the same stream order as one call)."""
        from flliper.srt.layers.moe import formhp_pfcpp

        steps = []
        if header is not None or parts:
            steps.append(("payload", dict(dst=dst, header=header, parts=parts)))
        if kw.get("fence_src"):
            steps.append(("fence", dict(fence_src=kw["fence_src"], fence_dst=kw["fence_dst"])))
        if kw.get("flag_dst"):
            steps.append(("flag", dict(flag_dst=kw["flag_dst"], flag_value=kw["flag_value"])))
        n = self._pfs["traced"]
        for name, skw in steps:
            logger.info("%s TRACE %d/%d BEGIN %s V100 %s stream=%#x dev=%d %s (the last BEGIN without its OK names the operation a dead "
                        "boot died in)", PF1_MARK, n, TRACE_FIRST, name, self.bdf, int(stream), idx,
                        " ".join(f"{k}={(f'{v:#x}' if isinstance(v, int) and k != 'flag_value' else v)}" for k, v in skw.items() if k != "parts")
                        + (f" parts={[(f'{int(p):#x}', int(b)) for p, b in skw.get('parts', ())]}" if skw.get("parts") else ""))
            for h in logging.getLogger().handlers:
                try:
                    h.flush()
                except Exception:  # noqa: BLE001
                    pass
            if not formhp_pfcpp.put(kind, stream=(stream or None), cuda_device=idx, **dict({"dst": 0}, **skw)):
                return False
            st = self._stream
            if st is not None and hasattr(st, "synchronize"):
                st.synchronize()  # a fault of THIS step surfaces here
            logger.info("%s TRACE %d/%d OK %s", PF1_MARK, n, TRACE_FIRST, name)
        return True

    def _refusal_cause(self, kind: str) -> str:
        """Why ``formhp_pfcpp.put`` returned False (review N1): the library is not loaded (still building in the background, or its build /
        load failed) is something else than a CUDA error of the call."""
        try:
            from flliper.srt.layers.moe import formhp_pfcpp

            if formhp_pfcpp.lib(kind) is None:
                return (f"the {kind} build of libformhp_pf is not loaded: it builds in the background at boot (the flags fall back until "
                        "it is in) or its build / load failed -- see the FORMHP-PFCPP lines")
        except Exception:  # noqa: BLE001
            pass
        return "the ring call was refused by CUDA -- see the FORMHP-PFCPP FALLBACK python line"

    #: formhp-pf1-1107: the arrival flag rides in the same ring call (``put_parts(..., flag=(offset, value))``), as on the 3080 route
    put_parts_flag = True

    def put_parts(self, dst: int, offset: int, header: Tuple[int, ...], parts: Sequence[Any],
                  flag: Optional[Tuple[int, int]] = None) -> bool:
        """The payload ``[header u32 x4 | parts...]`` into the window at ``offset`` straight from the tensors, then (``flag``) the read-back
        fence and the flag -- ONE ring call on the route stream, no host wait. False = not served here (the caller packs + puts)."""
        if not self._ring_ready():
            return False
        if any((not t.is_contiguous()) or (not self.pf_sim and not t.is_cuda) for t in parts):
            return False
        nbytes = 16 + sum(int(t.numel()) * int(t.element_size()) for t in parts)
        if offset < 0 or offset + nbytes > self.size or (flag is not None and (flag[0] < 0 or flag[0] + 4 > self.size)):
            return False  # the Python put names the overrun
        kind, stream, idx = self._ring_target()
        ok = self._ring_put(kind, stream, idx, dst=self.dev_ptr + int(offset), header=header,
                            parts=[(int(t.data_ptr()), int(t.numel()) * int(t.element_size())) for t in parts], flag=flag,
                            fence=self.fence_on)
        if not ok:
            self._pfs["fallback_puts"] += 1
            cause = self._refusal_cause(kind)
            _pf1_named("put_parts:" + cause, f"V100 {self.bdf}: the C++ put ring did not take a request put -- the old host-synchronous "
                                              f"copies run ({cause})")
            return False
        st = self._stream
        # N2 -- who reads the parts, and why that is safe. The parts (h_wire / ids32 / w32) are read by the ROUTE stream, later than this
        # call returns. (1) Protocol: a partial exists only after the seat READ this request out of its window -- the window was filled, i.e.
        # the route stream's copies of the parts were done. So no part is needed by the route stream once the seat's partial of it is in.
        # formhp-xwincredit-1109: the old premise here, "the host collects every peer's partial of a layer before it starts the next layer",
        # has not held since the wavefront (early puts of the next window, 27.10.) and the device collect (S-E5, 08.11.: a collect is only
        # QUEUED when the host puts on) -- it let the host put chunk 0 of layer 16 over chunk 4 of layer 15 of the slowest seat (this V100,
        # 230v7x9, 09.11.). What holds now: a put on a request slot is ordered, on the card, behind the seat's own DEVCOLLECT link of the
        # slot's previous occupant (FormhpExchangeV2.dc_order_after_read; the route stream waits for the current stream, _ring_target), i.e.
        # behind that seat's partial = its read; the parts are not needed after it. (2) The Python objects need not
        # live that long: the caller drops h/ids/weights when its window ends and the caching allocator would hand the blocks to the
        # compute stream while the route stream may still read them. The reuse waits until the route stream passed them (argument 1
        # bounds how long that is) -- formhp-oom7w-1108: by a pendfree hold on the route stream, no longer by record_stream (_route_protect).
        if st is not None:  # the route stream still reads the tensors: the allocator may not hand their blocks to the compute stream yet
            _route_protect(parts, st)
        self._pfs["ring_puts"] += 1
        if flag is not None and self.fence_on:
            self._pfs["fences"] += 1
        self._dirty = flag is None  # a fused flag was fenced behind its payload
        return True

    def put_batch(self, offset: int, payload: Any, flags: Sequence[Tuple[int, int]] = (), span: Any = None, closing_fence: bool = True) -> bool:
        """formhp-v100-lanebw-1107: ONE contiguous payload (``payload``: every row of a staging chunk, header words with ``valid`` 0 included) into the
        window at ``offset``, then the read-back fence and the ``flags`` (``(offset, value)`` words, e.g. each row's ``valid``) and a last fence
        behind them -- all on the route stream with ONE wait behind the producer, no host wait, ``len(flags) + 2`` ring calls for the whole chunk.
        Boot 230v7b: the lane put each ROW through ``put_parts`` (a ring call, a fence read and an ``_strm`` wait per 2.64 MiB row, 16 per job) and
        ran at 0.2-3 GB/s on a 12 GB/s link; the 3080 lane writes the chunk in one posted write (formb55). The order a receiver may rely on: every
        payload byte is behind the first fence when the first flag is written (flag NEVER before its payload), and every flag is behind the last
        fence when the stream is done (the host's LAND record goes out after that wait). False = not served here (nothing was queued; the
        caller names it); a ring call that fails after the first is a False too, the job is dropped and no flag past the failure was written
        before the fence in front of it. ``span`` = ``(start, end)`` timing events (either may be None) recorded on the route stream: ``start`` after
        the wait behind the producer and before the payload copy, ``end`` behind the last ring call -- the device span of the COPIES, without the
        gather in front of them (FORMHP-SWAP-STEPS ``<step>_dev``). ``closing_fence`` False: the later call of the same job that carries the flags
        fences behind this payload too (same stream, the read orders every earlier posted write of the window) -- the sub-chunks of one job."""
        if not self._ring_ready():
            return False
        if (not payload.is_contiguous()) or (not self.pf_sim and not payload.is_cuda):
            return False
        nbytes = int(payload.numel()) * int(payload.element_size())
        flags = [(int(o), int(v)) for o, v in flags]
        if offset < 0 or nbytes <= 0 or offset + nbytes > self.size or any(o < 0 or o + 4 > self.size for o, _v in flags):
            return False
        tgt = self._ring_target()   # ONE wait of the route stream behind the producer of the payload
        if tgt is None:
            return False
        kind, stream, idx = tgt
        fence = bool(self.fence_on)
        st = self._stream
        if span is not None and span[0] is not None and st is not None:
            span[0].record(st)
        ok = self._ring_put(kind, stream, idx, dst=self.dev_ptr + int(offset), parts=[(int(payload.data_ptr()), nbytes)])
        for i, (fo, fv) in enumerate(flags):
            if not ok:
                break
            ok = self._ring_put(kind, stream, idx, flag=(fo, fv), fence=fence and i == 0)   # fence, then the first flag; the others follow in order
        if ok and fence and closing_fence:
            ok = self._ring_put(kind, stream, idx, fence_only=True, fence=True)   # all flags are behind this read when the stream is done
        if not ok:
            self._pfs["fallback_puts"] += 1
            cause = self._refusal_cause(kind)
            _pf1_named("put_batch:" + cause, f"V100 {self.bdf}: the C++ put ring did not take a lane batch ({cause})")
            return False
        if span is not None and span[1] is not None and st is not None:
            span[1].record(st)
        if st is not None:  # the route stream still reads the payload: the allocator may not hand its block to the lane stream yet
            _route_protect((payload,), st)  # formhp-oom7w-1108: pendfree on the route stream, not record_stream
        self._pfs["ring_puts"] += 1
        self._pfs["ring_flags"] += len(flags)
        if fence:
            self._pfs["fences"] += (1 if flags else 0) + (1 if closing_fence else 0)
        self._dirty = not closing_fence   # payload without its closing fence / flags: the next fence in this window is owed
        return True

    def stage(self, tensor) -> None:
        self._pending = tensor

    def put(self, dst: int, source_ptr: int, nbytes: int, offset: int = 0, stream: Optional[int] = None) -> None:
        p = self._pending
        if p is None or source_ptr != p.data_ptr() or nbytes != p.numel() * p.element_size():
            raise V100JoinError(f"{MARK}: put to V100 {self.bdf}: the pointer is not the staged payload")
        self._check(offset, nbytes)
        self._cuda.memcpy_async(self.dev_ptr + int(offset), int(source_ptr), int(nbytes), self._strm())
        self._keep.append(p)  # alive until the stream passed it (sync points below drop the list)
        self._dirty = True
        if len(self._keep) > 64:
            self.sync()

    def set_flag(self, dst: int, offset: int, value: int) -> None:
        import ctypes

        self._check(offset, 4)
        _no_capture("set_flag")  # no ring (guarded) and no old pageable copy inside a capture: the caller is wrong, named
        t = self._ring_target()
        if t is None:
            ok, why = self._ring_state()
            if not ok:  # N1: a prefill pass on this route runs host-synchronous flags -- say so (once per cause), the ON line says it too
                _pf1_named("flag_off:" + why, f"V100 {self.bdf}: the flag runs the OLD host-synchronous pageable copy ({why}); every put "
                                              "of a prefill pass waits for the compute stream (0.9-3.2 ms each)")
        if t is not None:
            kind, stream, idx = t
            fence = self.fence_on and self._dirty  # a payload / kernel put is in front of this flag: the read-back fence first
            if self._ring_put(kind, stream, idx, flag=(offset, value), fence=fence):
                self._pfs["ring_flags"] += 1
                if fence:
                    self._pfs["fences"] += 1
                    self._dirty = False
                return
            _pf1_named("set_flag:" + self._refusal_cause(kind), f"V100 {self.bdf}: the C++ put ring did not take a flag -- the old "
                       f"host-synchronous copy runs ({self._refusal_cause(kind)})")
        if self.ring_on:
            self._pfs["fallback_flags"] += 1  # the switch is on but the ring did not serve it: a defect on a prefill pass
        i = self._flag_i % self.FLAG_RING
        self._flag_i += 1
        self._flag_words[i] = int(value) % (1 << 32)
        src = ctypes.addressof(self._flag_words) + 4 * i
        self._cuda.memcpy_async(self.dev_ptr + int(offset), src, 4, self._strm())  # same stream: behind the payload

    def get(self, src: int, offset: int, out, stream: Optional[int] = None) -> None:
        import ctypes

        n = out.numel() * out.element_size()
        self._check(offset, n)
        self.sync()
        if getattr(out, "is_cuda", False):
            self._cuda.memcpy(int(out.data_ptr()), self.dev_ptr + int(offset), int(n))
        else:
            ctypes.memmove(int(out.data_ptr()), self.host_addr + int(offset), int(n))

    def graph_window_ptr(self, dst: int) -> int:
        """The device-visible base of the V100 window on the host card, for the captured decode exchange kernels."""
        return int(self.dev_ptr)

    def order_after_current(self) -> None:
        _no_capture("order_after_current")
        self._dirty = True  # kernel puts through graph_window_ptr are in front of the next flag (formhp_exchange._place_compact)
        self._strm()

    def sync(self) -> None:
        st = self._stream
        if st is not None and hasattr(st, "synchronize"):
            st.synchronize()
        elif hasattr(self._cuda, "sync"):
            self._cuda.sync()
        self._keep = []

    def read(self, off: int, n: int) -> bytes:
        import ctypes

        self._check(off, n)
        self.sync()
        return ctypes.string_at(self.host_addr + int(off), int(n))

    def close(self) -> None:
        if self._cuda is not None and self._map is not None:
            self.sync()
            if self._cuda.unregister(self.host_addr - (self.bar1_offset % 4096)):
                self._map.close()
            self._map = None


# ---------------------------------------------------------------------------------------------------------------- routes + the join
class ShmPeerRoute:
    """Host -> external peer over the peer's shm window file (the CPU variant; a host-staged route): the exchange transport ops
    ``stage / put / set_flag / get / read`` on the mapped file."""

    def __init__(self, win: ShmWindow):
        import torch

        self.win = win
        self.tensor = torch.frombuffer(win.mm, dtype=torch.uint8)
        self._pending = None

    def stage(self, tensor) -> None:
        self._pending = tensor

    def put(self, dst: int, source_ptr: int, nbytes: int, offset: int = 0, stream: Optional[int] = None) -> None:
        p = self._pending
        if p is None or source_ptr != p.data_ptr() or nbytes != p.numel():
            raise V100JoinError(f"{MARK}: put to external rank {dst}: the pointer is not the staged payload")
        self.tensor[offset: offset + nbytes] = p.reshape(-1).view(__import__("torch").uint8).cpu()

    def set_flag(self, dst: int, offset: int, value: int) -> None:
        import torch

        self.tensor[offset: offset + 4].view(torch.uint32).fill_(int(value) % (1 << 32))

    def get(self, src: int, offset: int, out, stream: Optional[int] = None) -> None:
        flat = out.view(__import__("torch").uint8).reshape(-1)
        flat.copy_(self.tensor[offset: offset + flat.numel()])

    def read(self, off: int, n: int) -> bytes:
        return self.win.read(off, n)


def attach_external_route(transport: Any, rank: int, route: Any) -> None:
    """Make ``rank`` reachable through the host's exchange transport: ``add_external_route`` when the transport has one, the routed
    transport's route table, or an in-process fabric's window table. Anything else refuses by name (never a silent drop)."""
    f = getattr(transport, "add_external_route", None)
    if callable(f):
        f(int(rank), route)
        return
    routes = getattr(transport, "routes", None)
    if isinstance(routes, dict):
        routes[int(rank)] = route
        subs = getattr(transport, "_subs", None)
        if isinstance(subs, list) and route not in subs:
            subs.append(route)
        return
    fab = getattr(transport, "fabric", None)
    if fab is not None and hasattr(fab, "windows") and hasattr(route, "tensor"):
        fab.windows[int(rank)] = route.tensor
        return
    raise V100JoinError(f"{MARK}: transport {type(transport).__name__} cannot take a route to external rank {rank}")


#: formhp-v100-1106 boot 230v5d: the dmabuf_holder attachments of the host's inbox region AS each V100 (kept for the process'
#: lifetime: dropping one unmaps that V100's BAR1 view of the inbox while it still writes partials into it)
_HOST_REGION_HOLDS: List[Tuple[Any, int, str]] = []


_FAULTHANDLER_FILE: Any = None


def _arm_faulthandler_file() -> Optional[str]:
    """Boot 230v5e #2 (06.11.): the host scheduler died by SIGSEGV with NO stack -- faulthandler wrote to stderr, which the
    D.log does not carry, and the container's docker log was gone with the container. In a V100 boot the host process' faulthandler
    writes ALL threads' Python stacks to ``$FLLIPER_PDFLIP_EVIDENCE_DIR/faulthandler-host-<pid>-<unix>.txt`` instead (kept open for
    the process' lifetime; the same signals faulthandler.enable() covers: SIGSEGV, SIGFPE, SIGABRT, SIGBUS, SIGILL)."""
    global _FAULTHANDLER_FILE
    if _FAULTHANDLER_FILE is not None:
        return getattr(_FAULTHANDLER_FILE, "name", None)
    import faulthandler

    d = str(os.environ.get("FLLIPER_PDFLIP_EVIDENCE_DIR", "") or "").strip() or "/var/lib/htsglang/evidence"
    try:
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, f"faulthandler-host-{os.getpid()}-{int(time.time())}.txt")
        f = open(path, "w", buffering=1)
        f.write(f"{MARK} faulthandler armed for pid {os.getpid()} (all threads) at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        faulthandler.enable(file=f, all_threads=True)
        _FAULTHANDLER_FILE = f
        logger.info("%s faulthandler -> %s (all threads; a SIGSEGV/SIGBUS/SIGABRT writes the stacks there)", MARK, path)
        return path
    except OSError as exc:
        logger.warning("%s faulthandler file not armed (%s); faulthandler stays on stderr", MARK, exc)
        return None


def release_host_region_holds() -> int:
    """Drop the dmabuf_holder attachments of the host's inbox AS the V100s (reviewer E, 06.11.): BEFORE the region is freed -- the
    holds must never outlive the buffer. Registered with atexit at the first hold (atexit is LIFO: it runs before the exchange's
    own teardown registered earlier); idempotent."""
    n = 0
    while _HOST_REGION_HOLDS:
        holder, hold, bdf = _HOST_REGION_HOLDS.pop()
        try:
            holder.release(hold)
            n += 1
        except Exception as exc:  # noqa: BLE001 -- teardown never masks
            logger.warning("%s release of the inbox hold as %s failed: %s", MARK, bdf, exc)
        try:
            holder.close()
        except Exception:  # noqa: BLE001
            pass
    return n


def _inbox_region(o: Any) -> Any:
    """The host's inbox as a barlink ``DirectedRegion`` (push mode: ``RoutedExchangeTransport.own`` is a ``Bar1ExchangeTransport``
    over the 5090's own VRAM region that the 3080s write into), or None."""
    reg = getattr(o, "bar1", None)
    if reg is None or getattr(reg, "own", None) is None or not hasattr(reg, "dmabuf_fd"):
        return None
    return reg


def _region_host_bdf(reg: Any) -> str:
    import torch

    dev = getattr(reg, "device", None)
    idx = getattr(dev, "index", None)
    if idx is None:
        idx = torch.cuda.current_device()
    p = torch.cuda.get_device_properties(int(idx))
    return f"{int(getattr(p, 'pci_domain_id', 0)):04x}:{int(p.pci_bus_id):02x}:{int(p.pci_device_id):02x}.0"


def _hold_inbox_for(reg: Any, v100_bdf: str, need: int) -> Dict[str, Any]:
    """The host's inbox region held AS the V100 (``dmabuf_holder``: programs the 5090's BAR1 pages the V100 will write through,
    the T2 path of 06.11.: V100 -> 5090 13.1 GB/s byte-exact) -> ``{"kind": "bar1", bdf, bar1_offset, size}``."""
    from flliper.srt.distributed.device_communicators import barlink_bar1 as bb

    host_bdf = _region_host_bdf(reg)
    dptr, handle, size = (int(x) for x in reg.own)
    if size < need:
        raise V100JoinError(f"{MARK}: the host's inbox region is {size} B, the exchange window needs {need} B")
    fd = int(reg.dmabuf_fd)
    if fd < 0:
        cu = getattr(reg, "cuda", None) or bb._Cuda()
        fd, _keep, _how = cu.dmabuf_fd(dptr, handle, size, int(getattr(getattr(reg, "device", None), "index", 0) or 0))
    holder = bb.Holder()
    hold, sg, _total = holder.hold(fd, v100_bdf)
    win = bb.bar1_window(host_bdf)
    start, length, _n = bb.bar1_contiguous_prefix(sg, win)
    if length < need:
        holder.release(hold)
        raise V100JoinError(f"{MARK}: host inbox for {v100_bdf}: only {length} B of {need} B mapped contiguously in {host_bdf}'s BAR1 "
                            f"from the region's first byte (sg start {start:#x})")
    off = int(start) - int(win.base)
    if off % 4096:
        holder.release(hold)
        raise V100JoinError(f"{MARK}: host inbox BAR1 offset {off:#x} not page aligned")
    if not _HOST_REGION_HOLDS:
        import atexit

        atexit.register(release_host_region_holds)
    _HOST_REGION_HOLDS.append((holder, hold, v100_bdf))
    logger.info("%s host inbox (push region, %s) held as %s: BAR1 offset %#x, %d B", MARK, host_bdf, v100_bdf, off, need)
    return {"kind": "bar1", "bdf": host_bdf, "bar1_offset": off, "size": int(need)}


def host_window_descriptor(ex: Any, shm_dir: str, v100_bdf: Optional[str] = None) -> Dict[str, Any]:
    """The host window the V100 pushes its partials into.

    Production push mode (boot 230v5d): the host's inbox is its OWN VRAM region (``RoutedExchangeTransport.own`` =
    ``Bar1ExchangeTransport`` over a ``DirectedRegion``), the one the 3080s write into -> held as the V100 -> ``kind bar1``.
    Otherwise the host's exchange window is a shared file (the host-staged inbox of ``RoutedExchangeTransport.own`` / a
    ``ShmHostTransport``), the host's slice at offset 0 -> ``{"kind": "shm", path, size}``."""
    t = ex.transport
    for o in (getattr(t, "own", None), t):
        reg = _inbox_region(o) if o is not None else None
        if reg is not None:
            if not v100_bdf:
                raise V100JoinError(f"{MARK}: the host's inbox is a BAR1 region; the V100 card names no bdf= (FLLIPER_FORMHP_PEER_CARDS)")
            return _hold_inbox_for(reg, str(v100_bdf), int(ex.geometry.window_bytes))
    for o in (t, getattr(t, "own", None)):
        if o is None:
            continue
        path = getattr(o, "window_path", None)
        wins = getattr(o, "windows", None)
        if path is None and wins is not None and hasattr(wins, "path"):
            if int(wins.layout.offset(ex.geometry.host_rank)) != 0:
                raise V100JoinError(f"{MARK}: the host's slice of {wins.path} is not at offset 0")
            path = wins.path
        if path:
            rel = os.path.relpath(path, shm_dir) if os.path.abspath(path).startswith(os.path.abspath(shm_dir)) else path
            return {"kind": "shm", "path": rel, "size": int(ex.geometry.window_bytes)}
    raise V100JoinError(f"{MARK}: the host's exchange window ({type(t).__name__}) is not a shared file the V100 can map")


class ShmHostTransport:
    """An in-process fabric transport whose LOCAL window is a shm file (the host side of the CPU join test, and the shape of the
    host-staged inbox): ``window_path`` for the handshake."""

    ordered_puts = True

    def __init__(self, fabric: Any, rank: int, path: str):
        from flliper.srt.layers.moe.formhp_transport import FabricTransport

        self._ft = FabricTransport(fabric, rank)
        self.fabric, self.rank, self.window_path = fabric, rank, path
        self._win: Optional[ShmWindow] = None

    def local_window(self, nbytes: int):
        import torch

        self._win = ShmWindow.create(self.window_path, int(nbytes))
        w = torch.frombuffer(self._win.mm, dtype=torch.uint8)
        self.fabric.register(self.rank, w)
        return w

    def __getattr__(self, name: str):  # stage / put / set_flag / get / read_flag of the fabric transport
        return getattr(self._ft, name)


@dataclass
class JoinedPeer:
    rank: int
    seat: int
    tier: int
    bdf: str
    reply: Dict[str, Any]
    route: Any


class ExternalJoin:
    """The host side of the join in THREE steps (formhp-v100-1106 EARLY JOIN; ``join_external_peers`` runs all three in a row):

    1. :meth:`write_handshakes` -- a handshake per external rank, once the exchange (geometry + the transport with its inbox region),
       the tier map and the swap mailbox exist: the V100s load their experts (10-40 s) from here;
    2. :meth:`until_serving` -- each ``pinned``: map its window (bar1: ``PeerBar1Mapping`` over its ``resource1_wc``; shm: its file),
       read the PROBE back through that mapping, check the fingerprints, route the rank in the host's transport; then every reply
       ``serving`` and every board slot SERVING. BEFORE the host's ``attach_graph_runtime``: the captured window bakes every partner's
       window pointer (``formhp_graph_ops.xchg_endpoint``) and CXXWARM drives real rounds over them;
    3. :meth:`complete` -- the detach: the slots still SERVING, the board file unlinked. Only then may a request go to these seats.

    Any failure raises ``V100JoinError`` naming the rank, the BDF and the last reply state."""

    def __init__(self, ex: Any, board: Any, tier_map: Any, ranks: Sequence[int], cards: Sequence[Any], *, shm_dir: str, boot_id: str,
                 max_cells: int, model_dir: str, peer_window_kind: str = "bar1", timeout_s: float = 300.0, deadline_s: float = 300.0,
                 host_timeout_s: float = 60.0, counter_base: int = 0, decode_buckets: Optional[Iterable[int]] = None,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep,
                 prefill_experts: Optional[Mapping[int, Sequence[int]]] = None, swap_mailbox: Any = None,
                 spare_by_seat: Optional[Mapping[int, int]] = None):
        if peer_window_kind not in ("bar1", "shm"):
            raise V100JoinError(f"{MARK}: peer window kind {peer_window_kind!r}, expected 'bar1' or 'shm'")
        self.ex, self.board, self.tier_map = ex, board, tier_map
        self.ranks, self.cards = tuple(int(r) for r in ranks), tuple(cards)
        self.shm_dir, self.boot_id, self.max_cells, self.model_dir = shm_dir, boot_id, int(max_cells), model_dir
        self.peer_window_kind, self.timeout_s, self.deadline_s = peer_window_kind, float(timeout_s), float(deadline_s)
        self.host_timeout_s, self.counter_base, self.decode_buckets = float(host_timeout_s), int(counter_base), decode_buckets
        self.clock, self.sleep = clock, sleep
        self.prefill_experts, self.swap_mailbox = prefill_experts, swap_mailbox
        #: formhp-v100-room-1106: {seat: spare_per_layer} -- the reserve the host's map keeps free of each swapping V100's tier
        self.spare_by_seat = {int(k): int(v) for k, v in (spare_by_seat or {}).items()}
        self.hss: Dict[int, Dict[str, Any]] = {}
        self.joined: List[JoinedPeer] = []
        #: formhp-v100-directlane-1107: per external rank the host-owned UP zone window (the V100 pushes into it) and its uint8 view, the
        #: lanes built once the peers pinned their staging
        self.up_wins: Dict[int, Any] = {}
        self.up_zones: Dict[int, Any] = {}
        self.lanes: Dict[int, Any] = {}
        self.step = "new"   # new -> handshakes -> serving -> complete
        self.t0: Optional[float] = None
        self.t_end: Optional[float] = None

    def _left(self) -> float:
        return max(0.0, float(self.t_end) - self.clock())

    def _format_payload(self):
        """(payload_bytes, payload_source) of the boot's format (``format_payload``), cached; (None, None) when the host has no kernel selection."""
        if getattr(self, "_fp", None) is None:
            sel = getattr(self, "sel", None)
            self._fp = format_payload(sel, self.model_dir, int(self.swap_mailbox.codec.nbytes)) if sel is not None else (None, None)
        return self._fp

    def _format_up(self):
        """formhp-v100-up-1107: the receipt route's ``up_source`` of the boot's format (None: payload route / no UP), cached."""
        if "_fu" not in self.__dict__:
            sel = getattr(self, "sel", None)
            self._fu = format_up_source(sel, self.model_dir) if sel is not None and self._format_payload()[1] is not None else None
        return self._fu

    def _static_seat(self, rank: int, seat: int, why: str) -> None:
        """This seat serves STATIC: named, and REPORTED to the planner's side (formhp_construct.note_join_static_seat -- the join runs before the
        cascade is wired, so the tier class table, the room tiers, the ladder and the V100 reserve never include it; no PREPARE / LAND goes to a peer
        that started without a swap section)."""
        logger.warning("%s rank %d seat %d: no swap seat (%s) -- it serves STATIC", MARK, rank, seat, why)
        try:
            from flliper.srt import formhp_construct as fc

            fc.note_join_static_seat(int(seat), why)
        except Exception as exc:  # noqa: BLE001 -- the seat is static in the handshake in any case
            logger.error("%s seat %d: could not report the static seat to the planner (%s: %s)", MARK, seat, type(exc).__name__, exc)

    def _swap_for(self, rank: int, seat: int, card: Any):
        """The handshake's swap section of one seat (None = a static seat). Every way into a static seat is NAMED and reported to the planner's
        side (:meth:`_static_seat`): the plan-time predicate :func:`raw_up_blocker` (the same function ``swap_static_seats`` asks), a GGUF payload
        layout that differs from the host codec, a failing source / section. A seat whose lane could not be built (:meth:`_lane_descriptor` names it and
        returns None) is NOT static: it swaps through the mailbox.

        formhp-v100-up-1107: ``mb_mode`` 'ckpt' in the section is set exactly when ``install_up_fill`` registered the source: the peer's header-only
        mailbox halves are tied to that flag, not to the format."""
        if self.swap_mailbox is None or not bool(getattr(card, "swaps", False)):
            return None
        spare = self.spare_by_seat.get(int(seat))
        try:
            raw = self._format_payload()[1] is not None
            up = self._format_up()
            if raw and up is None:
                self._static_seat(rank, seat, f"{getattr(self.sel, 'format', '?')} experts cannot be landed by this host: "
                                  f"{raw_up_blocker(getattr(self.sel, 'format', None)) or 'no source'}")
                return None
            lane = self._lane_descriptor(int(rank), card)
            sec = swap_section(self.swap_mailbox, seat, spare_per_layer=spare, lane=lane, mb_mode="ckpt" if raw else None)   # room-1106: spare
            if raw:   # the source is registered together with the flag that tells the peer its mailbox halves are header-only
                install_up_fill(self.swap_mailbox, int(seat), up)
                logger.info("%s rank %d seat %d: FORMHP-V100-UP ON %s: PREPARE = release receipt, the host lands from its own source (mailbox halves "
                            "header-only, lane UP %s)", MARK, rank, seat, self.sel.format, "ack" if lane and lane.get("up_mode") else "off")
            return sec
        except (V100JoinError, ValueError, RuntimeError) as exc:
            self._static_seat(rank, seat, f"{type(exc).__name__}: {exc}")
            return None

    def _lane_descriptor(self, rank: int, card: Any) -> Optional[Dict[str, Any]]:
        """formhp-v100-directlane-1107: the ``swap.lane`` of this seat's handshake -- the host-owned UP zone (a VMM buffer on the 5090 held AS
        the V100's BDF, :class:`HostBar1Window`; a shm file in the CPU variant) sized ``slots x stride``. None = the seat keeps the mailbox
        (switch off / no BDF / the window could not be made: named)."""
        from flliper.srt.layers.moe import formhp_swap_lane_profile as vl

        mb = self.swap_mailbox
        slots = vl.lane_slots()
        pb, _src = self._format_payload()
        need = slots * vl.lane_stride(mb.codec.nbytes if pb is None else pb)
        up_mode = "ack" if self._format_up() is not None else None
        try:
            if self.peer_window_kind == "bar1":
                import torch

                bdf = str(getattr(card, "bdf", "") or "")
                if not bdf:
                    raise V100JoinError(f"{MARK}: rank {rank}: the card names no bdf= (FLLIPER_FORMHP_PEER_CARDS) -- the UP zone cannot be held as it")
                idx = int(torch.cuda.current_device())
                win = HostBar1Window.create(idx, vl.host_card_bdf(idx), bdf, need)
                import atexit

                atexit.register(win.close)  # the V100's BAR1 view of the zone is released with the process
                self.up_wins[rank] = win
                self.up_zones[rank] = vl.device_view(win.dptr, win.size, idx)
                desc = win.descriptor()
            else:
                import torch

                sw = ShmWindow.create(os.path.join(self.shm_dir, f"formhp-v100-lane-up-r{int(rank)}.win"), need)
                self.up_wins[rank] = sw
                self.up_zones[rank] = torch.frombuffer(sw.mm, dtype=torch.uint8)
                desc = sw.descriptor(self.shm_dir)
        except Exception as exc:  # noqa: BLE001 -- named; the seat then swaps through the mailbox only, as before
            logger.warning("%s rank %d: no UP zone (%s: %s) -- this seat's halves go through the host mailbox", vl.MARK, rank,
                           type(exc).__name__, exc)
            self.up_wins.pop(rank, None)
            self.up_zones.pop(rank, None)
            return None
        self._book_zone(rank, need)
        stg = {"kind": "bar1"} if self.peer_window_kind == "bar1" else {"kind": "shm", "path": f"formhp-v100-lane-stg-r{int(rank)}.win"}
        return vl.lane_descriptor(mb.codec, slots, desc, stg, payload_bytes=pb, fmt=getattr(getattr(self, "sel", None), "format", None),
                                    up_mode=up_mode)

    def _book_zone(self, rank: int, nbytes: int) -> None:
        """formhp-v100-directlane-1107 (review A7): the UP zone's bytes are VRAM of the 5090 -- booked in the card's ledger (``serve`` phase) so the
        chunk fit / room / corridor see them. The V100's staging is booked by the peer against its own free VRAM (formhp_v100_peer)."""
        try:
            from flliper.srt import formhp_vram_ledger as _led

            led = _led.current()
            if led is not None:
                led.book(f"v100 lane UP zone rank {int(rank)}", float(nbytes) / float(1 << 20), source="formhp_swap_lane_profile")
        except Exception as exc:  # noqa: BLE001 -- the booking is accounting, never a reason to refuse the lane (named)
            logger.warning("%s rank %d: the UP zone (%.1f MiB) could not be booked in the VRAM ledger (%s: %s)", MARK, rank, nbytes / 2**20,
                           type(exc).__name__, exc)

    def _attach_lane(self, rank: int, card: Any, hs: Mapping[str, Any], rep: Mapping[str, Any]) -> None:
        """formhp-v100-directlane-1107 (review A2): a lane that cannot be attached (the peer's reply, the geometry, the mapping) is NAMED and the seat swaps
        through the host mailbox -- it never ends the boot."""
        try:
            self._attach_lane_inner(rank, card, hs, rep)
        except Exception as exc:  # noqa: BLE001 -- named; the seat keeps the mailbox
            logger.warning("FORMHP-V100-LANE rank %d: lane NOT attached (%s: %s) -- this seat's halves go through the host mailbox", rank,
                           type(exc).__name__, exc)
            (getattr(self.swap_mailbox, "vlanes", None) or {}).pop(int((hs or {}).get("seat", -1)), None)
            self.lanes.pop(rank, None)
            w = (getattr(self, "up_wins", None) or {}).pop(rank, None)
            (getattr(self, "up_zones", None) or {}).pop(rank, None)
            try:
                if w is not None and hasattr(w, "close"):
                    w.close()
            except Exception:  # noqa: BLE001
                pass

    def _attach_lane_inner(self, rank: int, card: Any, hs: Mapping[str, Any], rep: Mapping[str, Any]) -> None:
        """formhp-v100-directlane-1107: the peer pinned its staging (reply ``swap_lane``) -> map it on the 5090 (``PeerBar1Mapping`` = the PF1 /
        barlink path), build the seat's lane (:class:`formhp_swap_cascade.SwapBar1Lanes` with the card's lane profile) and register it on the mailbox (``mailbox.vlanes[seat]``) where the cascade asks."""
        pv = rep.get("vis")  # formhp-v100-visibility-1107: the V100's own GPUDirect-RDMA facts, measured by the peer on its card (with or without a lane)
        if isinstance(pv, Mapping):
            logger.info("FORMHP-RDMA-VIS rank %d V100 %s (peer): writes_ordering=%s flush_options=%s rdma_supported=%s peer flush %s%s", rank, card.bdf,
                        pv.get("ordering"), pv.get("flush_options"), pv.get("supported"),
                        "ON" if pv.get("can_flush") and pv.get("needed", True) else ("NOT NEEDED" if pv.get("can_flush") else "OFF"),
                        f" ({pv.get('why_off')})" if pv.get("why_off") else "")
        lane_hs = (hs.get("swap") or {}).get("lane")
        if not lane_hs:
            return
        from flliper.srt.layers.moe import formhp_swap_lane_profile as vl

        sl = rep.get("swap_lane")
        if not isinstance(sl, Mapping):
            logger.warning("%s rank %d: the peer pinned no swap lane (reply without swap_lane) -- the seat swaps through the host mailbox", vl.MARK, rank)
            return
        if int(sl.get("slots", -1)) != int(lane_hs["slots"]) or int(sl.get("stride", -1)) != int(lane_hs["stride"]):
            raise V100JoinError(f"{MARK}: rank {rank}: the peer's lane is {sl.get('slots')} x {sl.get('stride')} B, the handshake asked "
                                f"{lane_hs['slots']} x {lane_hs['stride']} B")
        if sl.get("kind") == "bar1":
            mapping = PeerBar1Mapping.map(sl, quiet=True)
        else:
            mapping = vl.ShmLaneMapping(ShmWindow.open(map_path(str(sl["path"]), self.shm_dir)))
        g = float(getattr(card, "link_gbs", 0.0) or 0.0)
        pb, src = self._format_payload()
        if pb is not None and int(lane_hs["payload_bytes"]) != int(pb):
            raise V100JoinError(f"{MARK}: rank {rank}: the lane descriptor says {lane_hs['payload_bytes']} B per payload, this checkpoint's is {pb} B")
        from flliper.srt import formhp_card_profile as _cp
        from flliper.srt import formhp_topology as _tp

        # formhp-lane-profile-1110: the SHARED lane (SwapBar1Lanes) with the profile the seat's card names (CardProfile.lane_profile)
        lane = vl.ring_lane(self.swap_mailbox.codec, int(lane_hs["slots"]), seat=int(hs["seat"]), tier=int(hs["tier"]), bdf=str(card.bdf),
                            mapping=mapping, up_zone=self.up_zones[rank], link_class=("x4" if 0.0 < g < 5.0 else "x16"),
                            payload_bytes=pb, fmt=getattr(getattr(self, "sel", None), "format", "nvfp4"), payload_source=src,
                            up_source=self._format_up(),
                            profile=_cp.for_peer_kernel(getattr(card, "kernel", _tp.KERNEL_SM70_NVFP4_FP16)).make_lane_profile())
        if getattr(self.swap_mailbox, "vlanes", None) is None:
            self.swap_mailbox.vlanes = {}
        self.swap_mailbox.vlanes[int(hs["seat"])] = lane
        self.lanes[rank] = lane
        logger.info("%s", lane.on_line())
        why = lane.warm()   # formhp-v100-lanebw-1107: the batched checksum kernel compiled before the first job; a failure is named, the reference serves
        if why:
            logger.warning("%s rank %d: the batched checksum kernel is not in (%s) -- the per-row reference computes the words (slower)", vl.MARK, rank, why)

    def write_handshakes(self) -> ExternalJoin:
        if self.step != "new":
            raise V100JoinError(f"{MARK}: handshakes written already (step {self.step})")
        g = self.ex.geometry
        self.t0 = self.clock()
        self.t_end = self.t0 + self.timeout_s
        from flliper.srt import formhp_topology as _topo
        from flliper.srt.formhp_placement import peer_tier as _pt
        from flliper.srt.layers.moe import formhp_prefill_compact as _pcm

        # formhp-v100-generic-1106: the kernel of the checkpoint (the peer derives the same and refuses a difference by name); ON line
        if forms().readable(self.model_dir):
            sel = kernel_selection(self.model_dir)  # a format without a built provider: refused here by name
            self.sel = sel
        else:  # no readable checkpoint on the host (unit tests): the v1 kernel; the peer derives its own and refuses a mismatch by name
            sel = None
            logger.warning("%s model dir %r has no readable config.json on the host: v1 kernel %s assumed (the peer checks it against "
                           "its checkpoint)", MARK, self.model_dir, forms().V1_KERNEL)
        # S5d PREFILL MIRROR: the seats each external holder mirrors (from the external cards, in seat order)
        seat0 = g.seat_of(self.ranks[0]) if self.ranks else 0
        mirrors = {seat0 + h: tuple(seat0 + m for m in ms) for h, ms in _topo.prefill_mirrors(list(self.cards)).items()}
        for r, card in zip(self.ranks, self.cards):
            # boot 230v5d: per V100 -- in push mode the host's inbox region is held AS this V100 (its own BAR1 view of the inbox)
            host_win = host_window_descriptor(self.ex, self.shm_dir, v100_bdf=getattr(card, "bdf", None))
            pw = {"kind": "bar1"} if self.peer_window_kind == "bar1" else {"kind": "shm", "path": f"formhp-v100-peer-r{int(r)}.win"}
            hs = build_handshake(geometry=g, rank=int(r), boot_id=self.boot_id, tier_map=self.tier_map, prefill=bool(card.prefill),
                                 max_cells=self.max_cells, counter_base=self.counter_base, host_window=host_win, peer_window=pw,
                                 board_path=self.board.path, board_world=int(self.board.world), model_dir=self.model_dir,
                                 deadline_s=self.deadline_s, host_timeout_s=self.host_timeout_s, decode_buckets=self.decode_buckets,
                                 prefill_tiers=tuple(_pt(m) for m in mirrors.get(g.seat_of(int(r)), ())),
                                 prefill_experts=self.prefill_experts if mirrors.get(g.seat_of(int(r))) else None,
                                 swap=self._swap_for(int(r), g.seat_of(int(r)), card),  # room-1106 spare, directlane-1107 lane, formats-1107 payload
                                 prefill_rows=_pcm.seat_prefill_rows(g.seat_of(int(r)), card),  # formhp-pfcompact-1106
                                 kernel=sel, pf2b_offer=_pf2b_offer(g, int(r)))
            if sel is not None:
                logger.info(sel.on_line("host", rank=int(r), seat=int(g.seat_of(int(r))), bdf=getattr(card, "bdf", None)))
            else:
                logger.info("%s side=host rank=%d %s (v1 kernel assumed, no config.json)", forms().MARK, int(r),
                            " ".join(f"{k}={v}" for k, v in forms().V1_KERNEL.items()))
            write_handshake(self.shm_dir, hs)
            self.hss[int(r)] = hs
        self.step = "handshakes"
        return self

    def until_serving(self) -> List[JoinedPeer]:
        """formhp-v100-t2events-1107: the waits of the join (reply ``pinned``, reply ``serving``, the board slots) are inotify events of the shm
        directory, armed here ONCE for the whole join before the first read (:func:`wait_reply`); an injected ``sleep`` keeps the interval form."""
        from flliper.srt.layers.moe import formhp_fs_event as _fs

        watch = None
        if self.step == "handshakes" and self.sleep is time.sleep:
            watch = _fs.DirWatch(self.shm_dir)
            if not watch.usable:
                logger.warning("%s: no inotify on %s (%s) -- the join waits fall back to intervals (named once)", MARK, self.shm_dir, watch.why)
                watch.close()
                watch = None
        self._watch = watch
        try:
            return self._until_serving()
        finally:
            self._watch = None
            if watch is not None:
                watch.close()

    def _until_serving(self) -> List[JoinedPeer]:
        if self.step != "handshakes":
            raise V100JoinError(f"{MARK}: until_serving needs the handshakes written (step {self.step})")
        from flliper.srt.formhp_detach import STATE_EMPTY, STATE_ERROR, STATE_EXITED, STATE_NAME, STATE_SERVING

        kind = self.peer_window_kind
        out: List[JoinedPeer] = []
        for r, card in zip(self.ranks, self.cards):
            hs = self.hss[r]
            try:
                rep = wait_reply(self.shm_dir, r, self.boot_id, ("pinned",), self._left(), clock=self.clock, sleep=self.sleep,
                                 watch=getattr(self, "_watch", None))
                check_reply(hs, rep)
                pwin = rep.get("peer_window") or {}
                if pwin.get("kind") != kind:
                    raise V100JoinError(f"{MARK}: rank {r} pinned a {pwin.get('kind')!r} window, the host asked for {kind!r}")
                if kind == "shm":
                    route = ShmPeerRoute(ShmWindow.open(map_path(str(pwin["path"]), self.shm_dir)))
                else:
                    route = PeerBar1Mapping.map(pwin)
                check_probe(rep, route.read)
                attach_external_route(self.ex.transport, r, route)
                self._attach_lane(r, card, hs, rep)  # formhp-v100-directlane-1107
            except V100JoinError as exc:
                last = read_reply(self.shm_dir, r, self.boot_id)
                raise V100JoinError(f"{exc} [rank {r}, bdf {card.bdf or '?'}, last reply state "
                                    f"{None if last is None else last.get('state')}]") from exc
            out.append(JoinedPeer(r, int(hs["seat"]), int(hs["tier"]), str(card.bdf), rep, route))
            logger.info("%s rank %d seat %d tier %d bdf %s: pinned (%s window, probe read back), routed %.1f s after the handshakes", MARK,
                        r, hs["seat"], hs["tier"], card.bdf or "?", kind, self.clock() - float(self.t0))
        for jp, card in zip(out, self.cards):
            try:
                jp.reply = wait_reply(self.shm_dir, jp.rank, self.boot_id, ("serving",), self._left(), clock=self.clock, sleep=self.sleep,
                                      watch=getattr(self, "_watch", None))
                _map_ask_sock(jp.reply, self.shm_dir)   # vramask-1110: the seat's ask socket in THIS process' view of the shm dir
            except V100JoinError as exc:
                raise V100JoinError(f"{exc} [rank {jp.rank}, bdf {card.bdf or '?'}]") from exc
        # the board slots: registered (left EMPTY) and SERVING -- the peer writes its slot SERVING with its serving reply
        b = self.board
        while True:
            states = {jp.rank: b.state(jp.rank) for jp in out}
            dead = [(r, STATE_NAME.get(s, s), b.reason(r)) for r, s in states.items() if s in (STATE_ERROR, STATE_EXITED)]
            if dead:
                raise V100JoinError(f"{MARK}: board slots {dead} (ranks, bdfs {[c.bdf for c in self.cards]})")
            if all(s == STATE_SERVING for s in states.values()):
                break
            if self._left() <= 0.0:
                missing = [r for r, s in states.items() if s == STATE_EMPTY]
                not_serving = [(r, STATE_NAME.get(s, s)) for r, s in states.items() if s != STATE_SERVING]
                raise V100JoinError(f"{MARK}: board slots not joined {missing} / not SERVING {not_serving} (ranks, bdfs "
                                    f"{[c.bdf for c in self.cards]})")
            w = getattr(self, "_watch", None)
            if w is not None:
                # the peer sets its board slot (mmap, no file event) BEFORE it writes the reply file: a slot that is not SERVING yet is changed by the
                # reply's file event; the deadline is the emergency brake (named when it finds the slot)
                if not w.wait(min(self._left(), FS_DEADLINE_S)):
                    logger.warning("%s EVENT-DEADLINE: board slots %s not SERVING after %.1f s without a file event -- looking again (brake)", MARK,
                                   {r: STATE_NAME.get(s, s) for r, s in states.items()}, FS_DEADLINE_S)
            else:
                self.sleep(0.05)
        self.joined = out
        self.step = "serving"
        logger.info("%s all %d external partners SERVING (ranks %s) %.1f s after the handshakes: routed in the host's transport before "
                    "its graph attach", MARK, len(out), [jp.rank for jp in out], self.clock() - float(self.t0))
        return out

    def complete(self) -> List[JoinedPeer]:
        if self.step != "serving":
            raise V100JoinError(f"{MARK}: complete needs every partner SERVING (step {self.step})")
        from flliper.srt.formhp_detach import STATE_NAME, STATE_SERVING, wait_external_join

        missing = wait_external_join(self.board, [jp.rank for jp in self.joined], 0.0, clock=self.clock, sleep=self.sleep)
        not_serving = [(jp.rank, STATE_NAME.get(self.board.state(jp.rank), self.board.state(jp.rank))) for jp in self.joined
                       if self.board.state(jp.rank) != STATE_SERVING]
        if missing or not_serving:
            raise V100JoinError(f"{MARK}: board slots not joined {list(missing)} / not SERVING {not_serving} (ranks, bdfs "
                                f"{[c.bdf for c in self.cards]})")
        self.step = "complete"
        logger.info("%s all %d external partners SERVING (ranks %s); the board file is unlinked -- requests go to their seats from now",
                    MARK, len(self.joined), [jp.rank for jp in self.joined])
        register_v100_households(self.board, self.joined)
        warn_vram_mismatch(self.joined, self.cards)
        _PF2B_JOINED[:] = list(self.joined)   # formhp-pf2b-runner-1108 REAL_RUNNER: the replies PF2b reads (pf2b_peer_replies)
        return self.joined


#: formhp-pf2b-runner-1108 REAL_RUNNER: the external seats of the completed join (their replies carry "pf2b_stage": 1 once the V100 peer speaks
#: the STAGE records -- formhp_pf2b_order.v100_capable)
_PF2B_JOINED: List[JoinedPeer] = []


def _pf2b_offer(geometry: Any, rank: int) -> Optional[Dict[str, Any]]:
    """R3-2: the static PF2b offer of V100 seat ``rank`` (formhp_pf2b_boot.pf2b_offer), None with the PF2b regions off or not computable (named
    once; the join goes on without the offer -- the V100 then refuses ARM by name, the episode runs today's path)."""
    try:
        from flliper.srt import formhp_pf2b_boot as _pbt

        if not _pbt.regions_on():
            return None
        return _pbt.pf2b_offer(geometry, int(rank))
    except Exception as exc:  # noqa: BLE001
        logger.warning("%s rank %d: no PF2b offer in the handshake: %s: %s", MARK, int(rank), type(exc).__name__, exc)
        return None


def pf2b_member_replies(shm_dir: Optional[str] = None, ranks: Optional[Sequence[int]] = None) -> List[Dict[str, Any]]:
    """LA13A: the replies of the V100 WORLD MEMBERS (ranks of the TP world named in FLLIPER_FOREIGN_RANKS): each member's stage service writes
    ``<shm>/formhp-pf2b-member-r<rank>.json`` (formhp_pf2b_stagesvc.write_member_reply) -- the members never JOIN (they are ranks), so the planner got "no reply" for them. A file of another
    boot (its ``boot`` tag differs from FLLIPER_BOOT_TAG when both are set) is no reply. Never raises."""
    out: List[Dict[str, Any]] = []
    try:
        import json as _json

        if ranks is None:
            from flliper.srt import formhp_vram_ledger as _vl

            ranks = sorted(_vl._foreign_cards())
        if not ranks:
            return out
        if shm_dir is None:
            from flliper.srt.formhp_detach import board_dir

            shm_dir = board_dir()
        tag = str(os.environ.get("FLLIPER_BOOT_TAG", "") or "")
        for r in ranks:
            path = os.path.join(shm_dir, f"formhp-pf2b-member-r{int(r)}.json")
            try:
                with open(path, "r") as fh:
                    rep = _json.load(fh)
            except (OSError, ValueError):
                continue
            if not isinstance(rep, dict) or int(rep.get("rank", -1)) != int(r):
                continue
            if tag and str(rep.get("boot", "") or "") and str(rep.get("boot")) != tag:
                continue
            out.append(rep)
    except Exception:  # noqa: BLE001 -- no member reply
        return out
    return out


def pf2b_peer_replies() -> Optional[List[Dict[str, Any]]]:
    """The V100 replies (each with its ``rank``): the completed join's external seats + (LA13A) the world members' reply files; None when there is neither (PF2b then refuses by name)."""
    out = [{**dict(jp.reply or {}), "rank": int(jp.rank), "bdf": str(jp.bdf)} for jp in _PF2B_JOINED]
    out += pf2b_member_replies()
    return out or None


#: formhp-v100vramconst2-1110: the cards a ROT line was written for this boot (bdf, vram, total): once per boot and card, never a flood
_VRAM_MISMATCH_SAID: set = set()
#: MiB: more than this between the operator's ``vram=`` and the NVML total the peer reported is a wrong card size (the 1-GB window is far smaller than the 1.1 GiB trap)
VRAM_MISMATCH_TOL_MIB = 32


def warn_vram_mismatch(joined: Sequence[JoinedPeer], cards: Sequence[Any]) -> int:
    """formhp-v100vramconst2-1110 (review B3/B4): ROT line when a card's ``vram=`` (``PeerCard.vram_mib``, FLLIPER_FORMHP_PEER_CARDS) differs from the NVML total the
    peer measured (reply ``vram.total_mib``). The room's plan carries EVERY fixed item itself now (context, window, lane, both graph pools, post-init), so ``vram=``
    must be the card's real total: a hand-made deduction (15000) wastes ~1.1 GiB of swap room per V100 (9 places per layer), and the old planning's 16144 on an old
    image plans past the card and runs into the near-OOM line. Only the message -- no abort (the 1-GB corridor is a planning target). The user's
    reserve does NOT belong in ``vram=`` but in FLLIPER_PDFLIP_USER_RESERVE_MIB_BY_CARD (or --rank-user-reserve-mib), the room and the boot plan subtract it
    themselves. Once per boot and card; never raises. -> lines written."""
    n = 0
    by_bdf = {str(getattr(c, "bdf", "")): c for c in cards}
    for jp in joined:
        try:
            total = float(dict((jp.reply or {}).get("vram") or {}).get("total_mib") or 0.0)
            card = by_bdf.get(str(jp.bdf))
            vram = int(getattr(card, "vram_mib", 0) or 0)
            if total <= 0 or vram <= 0 or abs(vram - total) <= VRAM_MISMATCH_TOL_MIB:
                continue
            key = (str(jp.bdf), vram, int(total))
            if key in _VRAM_MISMATCH_SAID:
                continue
            _VRAM_MISMATCH_SAID.add(key)
            places = int(round(abs(total - vram) / 123.9))
            logger.error("%s FORMHP-V100-VRAM-ROT rank %d bdf %s: vram=%d MiB is NOT the card's NVML total %d MiB (diff %+d MiB). %s vram= must be the card's real "
                         "total (FLLIPER_FORMHP_PEER_CARDS, per card); the user's reserve belongs in FLLIPER_PDFLIP_USER_RESERVE_MIB_BY_CARD (or "
                         "--rank-user-reserve-mib), never deducted in vram= (it would be counted twice). Message only, no abort.", MARK, int(jp.rank), jp.bdf,
                         vram, int(total), vram - int(total),
                         (f"The room planned with a too SMALL card: about {places} swap places per layer and card (~{abs(total - vram) / 1024:.1f} GiB) are wasted."
                          if vram < total else
                          f"The room planned past the card by {vram - int(total)} MiB (about {places} places per layer): OOM / near-OOM (<400 MiB) risk, "
                          "e.g. an image from before the full planning (formhp-v100vramconst2-1110) with the new value."))
            n += 1
        except Exception as exc:  # noqa: BLE001 -- an instrument
            logger.warning("%s FORMHP-V100-VRAM-ROT check failed for rank %s: %s: %s", MARK, getattr(jp, "rank", "?"), type(exc).__name__, exc)
    return n


def _map_ask_sock(reply: Optional[Dict[str, Any]], shm_dir: str) -> None:
    """formhp-v100vramask-1110: the join reply's ``vram.ask_sock`` (a PATH socket of the peer, relative to the shm dir it was started with) -> ``vram.ask_path`` = that file in THIS
    process' view of the directory (``FLLIPER_V100_PATH_MAP`` like every other descriptor: the container sees the host directory under its own mount point). Never raises."""
    try:
        v = (reply or {}).get("vram")
        if isinstance(v, dict) and v.get("ask_sock"):
            v["ask_path"] = map_path(str(v["ask_sock"]), shm_dir)
    except Exception:  # noqa: BLE001 -- the seat keeps the board word
        pass


def register_v100_households(board: Any, joined: Sequence[JoinedPeer]) -> int:
    """formhp-vramhaus-1108 V100 HOUSEHOLD: each SERVING V100 seat gets its household in the host process, card index = its board
    rank (PF2b's card numbering: formhp_pf2b_program.RANKS v100a=3, v100b=4), mirrored from the peer's slot word 7 + its heartbeat word (read at the
    asking event, O(1)); total = the card's total the peer reported (reply vram.total_mib). Never raises; -> households registered."""
    n = 0
    try:
        from flliper.srt import formhp_vram_haus as _vh
    except Exception:  # noqa: BLE001 -- no household module: the old path
        return 0
    u = getattr(board, "_u64", None)
    wf = getattr(board, "_w", None)
    if u is None or wf is None:
        return 0
    try:   # The V100 free memory comes from the V100 NVML helper (the helper client is bound once here, loud when it cannot be)
        from flliper.srt import formhp_peer_vramask as _nv2

        # formhp-v100vramask-1110 (M1 VRAM-ASK): each serving seat's join reply names the PATH socket its peer answers asks on (vram.ask_sock, relative to the shm dir; mapped to
        # this process' view as vram.ask_path by the join) and the NVML driver it loaded; a seat without one (older peer image / its NVML did not start) is named and keeps the board word
        _vr = {str(jp.bdf): dict((jp.reply or {}).get("vram") or {}) for jp in joined if getattr(jp, "bdf", None)}
        _socks = {b: str(v.get("ask_path") or (v.get("ask_sock") if str(v.get("ask_sock") or "").startswith("/") else "") or "") for b, v in _vr.items()}
        for _b, _n in sorted(_socks.items()):
            if not _n:
                logger.warning("%s FORMHP-V100-VRAMASK seat bdf %s: its join reply has no usable vram.ask_sock -- its V100 free figure stays board word 7 with the heartbeat age check", MARK, _b)
        _nv2.register_ask_socks(_socks, {b: str(v.get("nvml_driver") or "") for b, v in _vr.items()}, {b: int(v.get("pid") or 0) for b, v in _vr.items()},
                                {b: int(v.get("pid_ns") or 0) for b, v in _vr.items()})      # A2b: a pid counts for a pidfd only inside the host's PID namespace
        _nv2.connect()
    except Exception as exc:  # noqa: BLE001 -- named; the peers' word with its age check
        logger.warning("%s FORMHP-V100-NVML connect failed: %s: %s (the V100 free figures are the peers' board word)", MARK, type(exc).__name__, exc)
    for jp in joined:
        try:
            r = int(jp.rank)
            vram = dict((jp.reply or {}).get("vram") or {})
            total = float(vram.get("total_mib") or 0.0)
            gmib, wmib = float(vram.get("graph_mib") or 0.0), float(vram.get("work_mib") or 0.0)
            _vh.register_v100(r, (lambda rr=r: (int(u[wf(rr, 7)]), int(u[wf(rr, 2)]))), total_mib=total,
                              label=f"seat {int(jp.seat)} bdf {jp.bdf}", plan_mib=float(vram.get("plan_mib") or 0.0), bdf=str(jp.bdf or ""),
                              graph_mib=gmib, work_mib=wmib,
                              max_rows=int((jp.reply or {}).get("max_decode_rows") or 0))   # the peer's reported cap: lifts the seats' V100-CAP
            try:   # v100lend-host-1110 H5 (contract v2 §5.1): the peer's RELEASE geometry from its join -- without it the card lends nothing (named; ``_peer_lend_ok`` reads it)
                from flliper.srt import formhp_peer_release as _rel

                _rel.register(r, vram.get("geometry"))
            except Exception as exc:  # noqa: BLE001 -- named: no geometry = no lend
                logger.warning("%s rank %s: V100 release geometry not registered: %s: %s (the card lends nothing)", MARK, r, type(exc).__name__, exc)
            try:   # arena3: the card's ack ring for the Hauptverteiler's account -- ONE function for V100 and 3080 (formhp_arena_ackring.register_card_ring); PF2b numbering: the card IS the rank
                from flliper.srt import formhp_arena_ackring as _ar
                from flliper.srt import formhp_detach as _fd

                _ar.register_card_ring(r, r, _fd.board_dir(), log=lambda m: logger.info("%s %s", MARK, m))
            except Exception as exc:  # noqa: BLE001 -- named; the ROWS records' acks stay the transport without the ring
                logger.warning("%s rank %s: ack ring not registered: %s: %s", MARK, r, type(exc).__name__, exc)
            # formhp-v100eager-1109 (b1): the seat's decode buckets, booked: ONE DecodeWork + the graph pools measured after the capture
            logger.info("%s rank %d seat %d: decode buckets %s booked per seat: DecodeWork %.1f MiB (one shared instance, in the expert plan) + graph pools "
                        "%.1f MiB (measured after the capture, household owner graph) = %.1f MiB; the seat reports max_decode_rows=%s (the seat runtime's V100-CAP "
                        "= that many rows / tokens_per_bs seats; none reported = the legacy %d rows)", MARK, r, int(jp.seat),
                        list((jp.reply or {}).get("graphs") or []), wmib, gmib, wmib + gmib, (jp.reply or {}).get("max_decode_rows"),
                        _rows_mod.V100_LEGACY_MAX_ROWS)
            n += 1
        except Exception as exc:  # noqa: BLE001 -- named, the other seats go on
            logger.warning("%s V100 household for rank %s not registered: %s: %s", MARK, getattr(jp, "rank", "?"), type(exc).__name__, exc)
    return n


def join_external_peers(ex: Any, board: Any, tier_map: Any, ranks: Sequence[int], cards: Sequence[Any], *, shm_dir: str,
                        boot_id: str, max_cells: int, model_dir: str, peer_window_kind: str = "bar1", timeout_s: float = 300.0,
                        deadline_s: float = 300.0, host_timeout_s: float = 60.0, counter_base: int = 0,
                        decode_buckets: Optional[Iterable[int]] = None, clock: Callable[[], float] = time.monotonic,
                        sleep: Callable[[float], None] = time.sleep,
                        prefill_experts: Optional[Mapping[int, Sequence[int]]] = None, swap_mailbox: Any = None,
                        spare_by_seat: Optional[Mapping[int, int]] = None) -> List[JoinedPeer]:
    """The whole host side of the join in one call (S5c): :class:`ExternalJoin` handshakes -> every partner pinned, probed,
    routed and SERVING -> board unlinked. Production splits the steps around the host's construction (:func:`begin_early_join`)."""
    j = ExternalJoin(ex, board, tier_map, ranks, cards, shm_dir=shm_dir, boot_id=boot_id, max_cells=max_cells, model_dir=model_dir,
                     peer_window_kind=peer_window_kind, timeout_s=timeout_s, deadline_s=deadline_s, host_timeout_s=host_timeout_s,
                     counter_base=counter_base, decode_buckets=decode_buckets, clock=clock, sleep=sleep,
                     prefill_experts=prefill_experts, swap_mailbox=swap_mailbox, spare_by_seat=spare_by_seat)
    j.write_handshakes()
    j.until_serving()
    return j.complete()


#: formhp-v100-1106 EARLY JOIN: this host process' join (begun in the construction, completed in the detach)
_EARLY_JOIN: Dict[str, Any] = {"join": None}


def early_join() -> Optional[ExternalJoin]:
    return _EARLY_JOIN["join"]


def reset_early_join() -> None:
    _EARLY_JOIN["join"] = None


def ladder_for_launch(ex: Any, server_args: Any) -> Optional[List[int]]:
    """formhp-v100eager-1109 (b1) / formhp-v100bs32-1109: the V100 buckets of THIS launch from the ONE source (``formhp_rows.decode_ladder``): every count up to the
    V100 profile's dense rows plus the rungs of the host's own graph ladder (``bs x tokens_per_bs`` of the captured bs list) up to the exchange geometry's
    ``max_decode_rows`` (= ``max_running_requests x tokens_per_bs``). Above ``MAX_DECODE_BUCKET`` the top is CLAMPED to it with a WARNING naming the rows that then run
    eager (never silent). None without server args / the geometry: :func:`decode_buckets_for` then takes the ladder's default."""
    if server_args is None:
        return None
    try:
        from flliper.srt import formhp_rows as _fr

        want = max(_fr.PROTOCOL_MIN_ROWS, _fr._seats(server_args) * _fr.tokens_per_bs(server_args))
        rows = int(ex.geometry.max_decode_rows)
        if want > MAX_DECODE_BUCKET or rows > MAX_DECODE_BUCKET:
            logger.warning("%s: the widest verify window is %d rows (max_running_requests x tokens_per_bs), the V100 buckets stop at %d (kernel limit): "
                           "windows above %d rows are NOT covered by a graph and run eager", MARK, want, MAX_DECODE_BUCKET, MAX_DECODE_BUCKET)
        ladder = list(_fr.ladder_for_seats(server_args, rows, cap=MAX_DECODE_BUCKET))   # formhp-sitze16-1110: the one argument list, shared with the 3080 peers
        # formhp-sitze16-1110: the ON line of the V100 ladder (every effect names itself): the one row cap and what is derived from it, the rungs above the dense zone
        logger.info("%s: V100 LADDER ON seats=%d tokens_per_bs=%d rows=%d rungs=%d dense=1..%d above_dense=%s top=%d (row cap %d = MAX_DECODE_BUCKET; the seat's "
                    "DECODE_WORK_MAX_TOKENS and ROUTE_MAX_LANES are derived from it)", MARK, _fr._seats(server_args), _fr.tokens_per_bs(server_args), rows, len(ladder),
                    min(_rows_mod.V100_DENSE_ROWS, ladder[-1]), [r for r in ladder if r > _rows_mod.V100_DENSE_ROWS], ladder[-1], MAX_DECODE_BUCKET)
        return ladder
    except Exception as exc:  # noqa: BLE001 -- named; the default (every count up to the geometry's rows) is the fallback
        logger.warning("%s: no launch ladder (%s: %s) -- the geometry's rows are used", MARK, type(exc).__name__, exc)
        return None


def partial_format_note(geometry: Any) -> Optional[str]:
    """formhp-pfrefuse-v100-1110 (replaces formhp-v100bs32-1109 D1's ``partial_format_warning``): with unequal decode / prefill partial bytes (exactly one of
    FLLIPER_FORMHP_PARTIAL_BF16 / FLLIPER_FORMHP_PARTIAL_BF16_DECODE is 0) the one-chunk windows of 65..max_decode_rows rows on no decode rung are PREFILL windows on BOTH sides
    (``FormhpExchangeGeometry.is_prefill_window`` = ``formhp_rows.window_class`` over the boot-agreed ladder = the peer's ``Geometry.is_prefill``), so the host writes and the
    V100 piece reads the prefill wire format -- they used to run EAGER on the V100 seats ("cannot run under a piece"). Nothing is degraded any more: an INFO line says so once
    per boot, the old WARN (and the ``partial_bytes_unequal`` escape it described) is gone. None when the formats are equal or no such window exists."""
    mdr = getattr(geometry, "max_decode_rows", None)
    d, p = getattr(geometry, "decode_partial_bytes", None), getattr(geometry, "prefill_partial_bytes", None)
    if mdr is None or d is None or p is None or int(mdr) <= _rows_mod.V100_DENSE_ROWS or int(d) == int(p):
        return None
    return (f"{MARK}: max_decode_rows {int(mdr)} > {_rows_mod.V100_DENSE_ROWS} and decode_partial_bytes {int(d)} != prefill_partial_bytes {int(p)}: a one-chunk window of "
            f"{_rows_mod.V100_DENSE_ROWS + 1}..{int(mdr)} rows on no decode rung is a PREFILL window on the host and on the V100 seats alike (one rule: formhp_rows.window_class over "
            "the handshake ladder) -- it rides the prefill partial format and runs under a prefill piece, nothing runs eager for the unequal formats")


def begin_early_join(board: Any, ex: Any, tier_map: Any, *, boot: Any = None, server_args: Any = None, deadline_s: float = 300.0,
                     max_cells: Optional[int] = None, swap_mailbox: Any = None, spare_by_seat: Optional[Mapping[int, int]] = None,
                     start_heartbeat: Optional[Callable[[], Any]] = None) -> Optional[ExternalJoin]:
    """Production entry, host, IN THE CONSTRUCTION (``formhp_construct.construct_rank``, before the host runtime and the graph attach;
    the exchange, its transport with the inbox region and the tier map stand): the host's heartbeat
    on the early board (``formhp_detach.start_early_heartbeat``: from now on the board shows a LIVE host -- the V100 takes a handshake
    only from one), then the handshakes. Returns the join; the caller runs :meth:`ExternalJoin.until_serving` before the graph attach,
    the detach :meth:`ExternalJoin.complete`. None when the board has no external slot.

    The inputs of the handshake and their source at this point: the board (path / world: ``formhp_detach.open_early_board``), the
    exchange geometry + the host window (``host_window_descriptor``: the transport's own inbox region, held as each V100), the tier map
    (the one the host runtime is built with), the swap mailbox (``construct_rank``'s ``swap_mailbox``: the same object ``_wire_cascade``
    hands the runtime), ``spare_by_seat`` (formhp-v100-room-1106: ``formhp_construct.v100_room_reserve``, computed before the
    handshake from the same boot map the cascade mirrors; ``_wire_v100_room`` then takes that very reserve), ``max_cells`` (the value the exchange was built with), ``deadline_s`` (the host runtime's), the model path
    (``server_args.model_path``), the prefill mirror (``boot.prefill_mirror_experts``), FLLIPER_FORMHP_V100_PEER_WINDOW,
    FLLIPER_FORMHP_EXTERNAL_JOIN_S, FLLIPER_FORMHP_DETACH_HOST_TIMEOUT_S."""
    from flliper.srt import formhp_topology as topo
    from flliper.srt.formhp_detach import board_dir

    ranks = tuple(getattr(board, "external", ()) or ())
    if not ranks:
        return None
    if _EARLY_JOIN["join"] is not None:
        raise V100JoinError(f"{MARK}: an early join of this process is under way already")
    _arm_faulthandler_file()  # boot 230v5e #2: SIGSEGV 7 s after SERVING without any stack -- the next one is written to a file
    n = len(ex.geometry.peers)
    cards = topo.peer_cards_from_env(n)[n - len(ranks):]
    kind = str(os.environ.get("FLLIPER_FORMHP_V100_PEER_WINDOW", "bar1") or "bar1").strip()
    model_dir = str(getattr(server_args, "model_path", "") or "") if server_args is not None else ""
    if boot is None:
        from flliper.srt.formhp_construct import get_process_boot

        pb = get_process_boot()
        boot = pb[0] if pb is not None else None
    mirrored = dict(boot.prefill_mirror_experts) if boot is not None and boot.inputs.prefill_mirror else None
    ladder = ladder_for_launch(ex, server_args)
    # formhp-pfrefuse-v100-1110: the handshake now takes the GEOMETRY's ladder first (build_handshake); the launch ladder stays the fallback for geometries that carry none --
    # when both exist and differ, one warning names both (who wins is said in the text), nothing more is decided here
    _gb = sorted(int(x) for x in (getattr(ex.geometry, "decode_buckets", ()) or ()))
    if ladder and _gb and sorted(int(x) for x in ladder) != _gb:
        logger.warning("%s: two decode ladders at this boot -- launch ladder %s (formhp_rows ladder for the bs list / FLLIPER_FORMHP_PEER_GRAPH_ROWS), geometry ladder %s; "
                       "the handshake carries the geometry's, the launch ladder is the fallback only", MARK, sorted(int(x) for x in ladder), _gb)
    _w = partial_format_note(ex.geometry)
    if _w:
        logger.info("%s", _w)
    j = ExternalJoin(ex, board, tier_map, ranks, cards, shm_dir=board_dir(), boot_id=f"{os.getpid()}-{time.time_ns()}", decode_buckets=ladder,
                     prefill_experts=mirrored, max_cells=int(max_cells) if max_cells is not None else boot_max_cells(server_args),
                     model_dir=model_dir, peer_window_kind=kind, timeout_s=topo.external_join_timeout_s(), deadline_s=float(deadline_s),
                     host_timeout_s=float(os.environ.get("FLLIPER_FORMHP_DETACH_HOST_TIMEOUT_S", "60") or 60),
                     swap_mailbox=swap_mailbox, spare_by_seat=spare_by_seat)
    if start_heartbeat is None:
        from flliper.srt.formhp_detach import start_early_heartbeat as start_heartbeat
    start_heartbeat()
    _EARLY_JOIN["join"] = j
    j.write_handshakes()
    logger.info("%s handshakes for ranks %s written in the construction (board %s, host heartbeat on): pinned + route + serving "
                "before the graph attach", MARK, list(ranks), board.path)
    return j

