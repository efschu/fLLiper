# SPDX-License-Identifier: Apache-2.0
"""Form B (FormHP) construction: from a boot plan to installed runtimes (design WP11b).

Everything before this module is a part: the planner (WP1), the per-layer
placement (WP2), the tier map (WP3), the exchange transport (WP4), the CPU
tier engine (WP5), the door (WP6), the loader plan (WP7), the swap executor
(WP12), the cold-wave planner (WP9) and the worker forward / runtimes (WP11).
This module is the assembly: what ONE process of a ``--formhp`` boot builds
when it starts, per role, and the single-process form used by tests and by
the dry construction (``construct_in_process``: three fake ranks, one CPU
tier, real chain, no CUDA).

ROLES (design 2.2; the launcher fixes them by card, ``formhp_launch.check_inventory``)
    TP rank 0 = HOST (the largest card, attention + dense + host tier + the CPU tier's door)
    TP rank 1 = PEER1 (a 3080, seat 0)       TP rank 2 = PEER2 (a 3080, seat 1)
    (the vision tower: on the HOST, unsharded -- formhp-vision-1026; the spec's section 2.2 had it on peer2)

WHAT A ROLE BUILDS
    plan      ``solve_boot_plan``: WP1 solve (default dflash2 + BF16 dense/head since formhp-densebf16-1030, measured posts
              when a checkpoint is given)
              -> WP2 per-layer placement from the heat prior (Basalt ranking JSON, else uniform)
              -> WP7 loader plan (byte totals per rank / tier, read order) -> a tier map.
              Pure function of (cards, heat file, checkpoint): every rank derives the SAME plan; the boot
              agreement (``boot_agreement``) proves it with the tier-map fingerprint.
    arena     the role's experts in MARLIN layout (variant (a): one decode arithmetic on every card),
              taken from a source that is either the model's own ``mlp.experts`` after the regular loader
              (``MarlinArenas.from_model_layers``; the loader seams in qwen2_moe / qwen4_exp size the
              module to the tier and map logical ids to slots) or the checkpoint directly
              (``Nvfp4Source`` -> ``build_marlin_arenas``, used by the CPU tests and the dry construction).
    cold      host only: the CPU tier's experts in ggml block layout with the global scale kept SEPARATE
              (``build_cpu_arenas``; the AVX2 engine of wip/formhp-c-1025).
    runtime   ``FormhpHostRuntime`` / ``FormhpPeerRuntime`` over a ``FormhpExchangeV2`` on the chosen
              transport (``formhp_transport``: barlink BAR1 put on the real link, fabric in process),
              the CPU tier behind the door (``CpuService`` = WP6 mailbox + WP11 DoorCpuTier + poller
              thread over the AVX2 engine; WP15c's door loader plugs in as another ``CpuTier``), the WP9
              cold-wave hook for prefill (``ColdWavePrefill``), the WP12 swap executor wired in lockstep
              (``formhp_control``: seq-numbered table publish over the exchange window), the WP13
              ``FORMHP-ROUND`` instrument (default-on in the host runtime).

WHAT IS NOT HERE (named, never hidden)
    * the real spin kernels / mapped-pinned door (WP15a/c): the Python flag loop and the BytesMailbox
      reference run instead; the CPU door and the poller thread are real, the GPU side is the host's
      eager call.
    * the DATA plane of a cross-process swap (peer arena bytes move through CUDA IPC / BAR1; the executor's
      ``CopyBackend`` is injected). ``ArenaSwapBackend`` is the in-process reference that moves whole
      experts between arenas (NativeExpert pivot, all layout conversions bit-exact); the control plane
      (tables) is real and is what this module verifies.
    * ``Bar1ExchangeTransport`` has not carried a byte on metal.

Fremdprojekte: Basalt (MIT) door/flag/CPU-engine ideas are adopted through WP4/WP5/WP6;
sglang AFD roles (PR #45562, unmerged) only as the host/peer split; the model's own MoE/Marlin loader is
reused (seams, not a second loader); no new external code in this module.
"""

from __future__ import annotations

import contextlib
from flliper.srt.formhp_boot_window import SERVING_DEADLINE_S  # nemochonk-422b-1225
import ctypes
import contextvars
import dataclasses
import json
import logging
import math
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from flliper.srt import formhp_probes as _probes
from flliper.srt import formhp_worker_forward as fw
from flliper.srt.formhp_loader_plan import (
    FormHPLoaderPlan,
    LoaderPlanError,
    build_loader_plan,
    read_tensor_table,
)
from flliper.srt.formhp_placement import (
    GPU_TIERS,
    TIER_CPU,
    TIER_HOST,
    TIER_NAME,
    tier_label,
    TIER_PEER1,
    TIER_PEER2,
    PlacementTables,
    deal_placement,
    gpu_tiers_of,
    peer_tier,
    tier_heat_shares,
)
from flliper.srt.formhp_plan import (
    PREFILL_GROWTH_MEASURED_ROWS,
    QWEN38_FLASH_NEXT_GEOMETRY,
    FormHPCard,
    FormHPExpertGeometry,
    FormHPLevers,
    FormHPPlan,
    FormHPPosts,
    chunk_room_posts,
    prefill_graph_pool_posts,
    post_source_lines,
    solve_form_hp,
    unsourced_posts,
)
from flliper.srt.layers.moe import formhp_door as door
from flliper.srt.layers.moe import formhp_lane as _fl
from flliper.srt.layers.moe.formhp_control import (
    DEFAULT_MAX_CELLS,
    HostControl,
    HostTablePublisher,
    LockstepBackend,
    LockstepSwapDriver,
    PeerControl,
    geometry_with_control,
)
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry, FormhpExchangeV2
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap
from flliper.srt.layers.moe.formhp_transport import FabricTransport, InProcessFabric
from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl

logger = logging.getLogger(__name__)

try:  # formhp-outtrace-1101: name every CUDA stream the Form B parts make from here on by its creator (FORMHP-PFPOOL OUTTRACE)
    from flliper.srt import formhp_pfpool as _pp_names

    if _pp_names.outside_trace_on():
        _pp_names.install_stream_names()
except Exception:  # noqa: BLE001 -- an instrument
    pass

__all__ = [
    "FormhpConstructError",
    "ROLES",
    "TIER_OF_ROLE",
    "role_of_rank",
    "BootInputs",
    "BootPlan",
    "solve_boot_plan",
    "plan_lines",
    "NativeExpert",
    "ExpertSource",
    "Nvfp4Source",
    "CheckpointExpertSource",
    "build_marlin_arenas",
    "build_cpu_arenas",
    "attach_cold_stream",
    "MarlinArenas",
    "ReferenceMarlinExperts",
    "MarlinTierExperts",
    "Avx2CpuEngine",
    "CpuService",
    "ColdWavePrefill",
    "CpuWaveExecutor",
    "ExecutorObserver",
    "ArenaSwapBackend",
    "Nvfp4ArenaStore",
    "mirror_tables",
    "boot_agreement",
    "HostParts",
    "construct_host",
    "construct_peer",
    "FormhpWorld",
    "construct_in_process",
    "attach_seat_hits",
    "install_world",
    "RankParts",
    "construct_rank",
    "formhp_prepare_process",
    "construct_for_model_runner",
    "set_process_boot",
    "get_process_boot",
    "set_host_parts",
    "get_host_parts",
    "local_expert_count",
    "tier_module_scope",
    "in_tier_module_scope",
    "router_wanted",
    "DENSE_QUANT_WIRED",
    "effective_precisions",
    "vision_built_from_server_args",
    "dense_fp8_load_scope",
    "draft_quant_load_scope",
    "pool_budget_mib",
    "role_of_current_process",
    "expert_places_for_load",
    "expert_slot_for_load",
    "routed_expert_needed",
]

#: the v2 roles (host + two 3080s); formhp-v100-1106: ``roles(n_cards)`` for any number of partner cards
ROLES = ("host", "peer1", "peer2")


class _TierOfRole(dict):
    """formhp-v100-1106: ``TIER_OF_ROLE`` keeps its three v2 entries; ``peer<k>`` for k >= 3 resolves on lookup to the generic
    partner code (``formhp_placement.peer_tier(k - 1)``: peer3 -> 4, peer4 -> 5), never TIER_CPU."""

    def __missing__(self, role: str) -> int:
        from flliper.srt import formhp_topology as _topo

        try:
            r = _topo.rank_of_role(role)
        except ValueError:
            raise KeyError(role) from None
        return TIER_HOST if r == 0 else peer_tier(r - 1)


TIER_OF_ROLE = _TierOfRole({"host": TIER_HOST, "peer1": TIER_PEER1, "peer2": TIER_PEER2})


def fill_external(per_card: Sequence[int], n_external: int, need: int,
                  mirror: Sequence[Tuple[int, int]] = (), balance: Any = None) -> Tuple[int, ...]:
    """formhp-v100-1106 S5c: the TP cards (host + 3080s) keep what they buy; the LAST ``n_external`` cards (the
    V100s, seat order: x16 first, then x4) take what is left of ``need`` (experts per layer, or expert-layers), each at most what it
    buys -- the coldest experts land on them by the placement's order (``cold_tiers`` for the decode-only one). Nothing beyond need.

    Placement of the external cards (formhp-v100prefdec-1107): ALWAYS by capacity as the neutral base -- each card in proportion to what it
    buys, whatever its prefill role (compact / full / decode-only) or a mirror pair; the earlier sequential fill (first card up to its capacity,
    the next the rest) left the x4 the remainder and is gone. ``balance`` (formhp-p1v100class-1107, ``formhp_class_cost.ExternalBalance``;
    None = the neutral split itself): without a mirror pair the external cards then level their modelled layer time per card CLASS starting
    from that base (the step limit is measured against it) -- the hot experts stay on the 5090 / 3080s, the coldest go to the slowest class.
    Capacities (what a card buys, the V100's 128 per layer), the TP cards' counts and the total are unchanged."""
    v = [int(x) for x in per_card]
    n = int(n_external)
    if n <= 0:
        return tuple(v)
    if n >= len(v):
        raise FormhpConstructError(f"{n} external cards of {len(v)}: the host and the TP cards come first")
    rest = max(0, int(need) - sum(v[: len(v) - n]))
    if mirror:
        # formhp-v100-1106 S5e (real numbers of 230ee): the external cards carry the rest BY CAPACITY (their own VRAM,
        # each at most what it buys); what exceeds them stays a CPU rest (allowed, named by the plan). The prefill mirror of the
        # decode-only card goes onto the holder only where room is left (plan_prefill_mirror), never by forcing the split.
        ext = list(range(len(v) - n, len(v)))
        caps = [max(0, v[i]) for i in ext]
        for i, sh in zip(ext, _cap_share(caps, min(rest, sum(caps)))):
            v[i] = sh
        return tuple(v)
    if n >= 2:
        # formhp-v100prefdec-1107: the DECODE placement of the external cards does not depend on how a card is served in PREFILL. Without a
        # mirror pair (every external card takes prefill rows -- the x4 as COMPACT rows included) the base split is the same BY CAPACITY as with a
        # mirror pair; the old sequential fill ("the first card up to what it buys, the next the rest") left the x4 with the remainder only
        # (230v5m: x4 22-27 experts per layer next to the x16's 86-96; a probe with the x16 at 106 slots: the x4 at 2) -- not a VRAM booking
        # (the solver buys 91 + 91 slots for compact, full and decode-only alike), only the order of the fill. ``balance`` then levels the
        # modelled card times from that base.
        ext = list(range(len(v) - n, len(v)))
        caps = [max(0, v[i]) for i in ext]
        take = min(rest, sum(caps))
        base = _cap_share(caps, take)
        shares = base
        if balance is not None:
            scale = max(1, int(round(float(need) / float(balance.wm.E))))
            start = sum(v[: len(v) - n])
            shares = balance.split(caps, take, start, scale, seq=base)
            if getattr(balance, "record", True):
                balance.last_calls[scale] = {"caps": list(caps), "take": int(take), "start": int(start), "scale": int(scale),
                                             "seq": list(base), "shares": [int(x) for x in shares]}
        shares = drop_floor_shares([int(x) for x in shares], caps,
                                   max(1, int(round(float(need) / float(balance.wm.E)))) if balance is not None else 0)
        for i, sh in zip(ext, shares):
            v[i] = int(sh)
        return tuple(v)
    for i in range(len(v) - n, len(v)):
        take = min(v[i], rest)
        v[i] = take
        rest -= take
    return tuple(v)


ENV_EXTERNAL_FLOOR_DROP = "FLLIPER_FORMHP_EXTERNAL_FLOOR_DROP"
ENV_START_HEAD = "FLLIPER_FORMHP_START_HEAD"


def drop_floor_shares(shares: Sequence[int], caps: Sequence[int], floor: int) -> List[int]:
    """formhp-exl3-1121 (plan 1).
     The class balance (``ExternalBalance.split``)
    levels the external cards' modelled layer time but never goes below ONE expert per layer on a card (``floor`` expert-layers: the layers
    when the counts are expert-layers, 1 when they are experts per layer); boots X3A19 .. X3A29: "peer4=48/48 [1..1]" beside a V100 x16 with
    thousands of free homes. An external card the balance left AT that floor gives its experts to the faster external cards when they have
    the room, and holds none (an empty tier: ``allocate_layer_slots``' zero-unit tier, formhp-v100-1106 S5d; its free homes stay what
    they were -- places for a room's victims). ``shares`` / ``caps`` in seat order (the faster card first); ``floor`` 0 = no balance ran:
    nothing changes. ``FLLIPER_FORMHP_EXTERNAL_FLOOR_DROP=0`` = the floor as it was."""
    out = [int(x) for x in shares]
    if int(floor) <= 0 or os.environ.get(ENV_EXTERNAL_FLOOR_DROP, "1").strip().lower() in ("0", "false", "off", "no"):
        return out
    for i in range(len(out) - 1, 0, -1):                       # the slowest card first; the first external card has nobody faster beside it
        if not 0 < out[i] <= int(floor):
            continue
        room = [max(0, int(caps[j]) - out[j]) for j in range(i)]
        if sum(room) < out[i]:
            continue
        rest = out[i]
        for j in range(i - 1, -1, -1):                         # the next faster card first (it is the one "with the free homes beside it")
            give = min(rest, room[j])
            out[j] += give
            rest -= give
            if rest == 0:
                break
        out[i] = 0
    return out


def _cap_share(caps: Sequence[int], take: int) -> List[int]:
    """``take`` split over the external cards in proportion to their capacities, each at most its capacity, the rounding rest to the card with
    the most room (the S5e by-capacity split)."""
    tot = sum(caps)
    shares = [min(c, take * c // max(1, tot)) for c in caps]
    left = take - sum(shares)
    for j in sorted(range(len(caps)), key=lambda j: (-caps[j], j)):
        add = min(left, caps[j] - shares[j])
        shares[j] += add
        left -= add
    return shares


def _holder_units(inputs: "BootInputs", plan: Any, slots: Sequence[int], L: int) -> Dict[int, int]:
    """S5e: the expert-layers each mirror holder buys (its plan capacity; the slot count x layers without a byte plan)."""
    out = {}
    el = tuple(getattr(plan, "expert_layers", ()) or ())
    for h, _m in inputs.prefill_mirror:
        out[int(h)] = int(el[int(h)]) if len(el) > int(h) else int(slots[int(h)]) * int(L)
    return out


def _v100_cap(inputs: Any) -> int:
    """formhp-v100-generic-1106: experts per layer a V100 seat loads = its kernel form's limit for the boot's checkpoint
    (formhp_v100_host.max_experts_per_layer: NVFP4 fast 128, grouped = the model's experts; a format without a built V100 provider is
    refused by name HERE, at the plan). No model dir (tests): the v1 kernel's 128."""
    from flliper.srt.layers.moe.formhp_v100_host import max_experts_per_layer

    return int(max_experts_per_layer(str(getattr(inputs, "model_dir", "") or "")))


def plan_prefill_mirror(tables: PlacementTables, pairs: Sequence[Tuple[int, int]], *, holder_units: Mapping[int, int],
                        per_layer_cap: Optional[int] = None) -> Tuple[Dict[int, List[int]], Dict[int, List[int]], str]:
    """formhp-v100-1106 S5e: the PREFILL hits of the decode-only card's experts (tier m, the x4 V100) are computed
    (a) by the MIRROR on the holder (tier h, the x16) where it has room -- per layer at most ``per_layer_cap`` (128) of its own plus
    mirrored experts, and in total no more than its expert-layers minus its own -- the hottest of the layer's tier-m experts first
    (the deal's slot order), (b) else by a PREFILL COPY in the CPU tier. -> ({layer: mirrored}, {layer: cpu copies}, the named
    plan line). Never a refusal."""
    from flliper.srt.layers.moe.formhp_v100_host import MAX_EXPERTS_PER_LAYER as _vmax

    cap = int(per_layer_cap if per_layer_cap is not None else _vmax)  # the caller passes the boot kernel's cap (_v100_cap)
    mirrored: Dict[int, List[int]] = {}
    copies: Dict[int, List[int]] = {}
    n_mirror_layers = n_mirrored = n_copies = 0
    for h, m in pairs:
        th, tm = peer_tier(int(h) - 1), peer_tier(int(m) - 1)
        budget = int(holder_units.get(int(h), 0)) - int(tables.tier_totals().get(th, 0))
        for L in range(tables.num_layers):
            row = tables.tier_of[L]
            mine = np.flatnonzero(row == tm)
            order = mine[np.argsort(tables.slot_of[L][mine], kind="stable")]  # slot 0 = the layer's hottest of the tier
            room = max(0, min(cap - int((row == th).sum()), budget, order.size))
            mir = [int(e) for e in order[:room]]
            rest = [int(e) for e in order[room:]]
            budget -= len(mir)
            if mir:
                mirrored.setdefault(L, []).extend(mir)
                n_mirror_layers += 1
                n_mirrored += len(mir)
            if rest:
                copies.setdefault(L, []).extend(rest)
                n_copies += len(rest)
    line = (f"FORMHP-PLAN prefill-mirror mirror_layers={n_mirror_layers} mirrored={n_mirrored} cpu_prefill_copies={n_copies} "
            f"(pairs {list(pairs)}: the decode-only card's prefill hits are computed by the holder where it has room, else by a "
            "CPU-tier copy that counts in prefill windows only)")
    return mirrored, copies, line


def append_prefill_copies(cpu_arenas: Dict[int, list], source: Any, copies: Mapping[int, Sequence[int]]) -> Dict[int, Dict[int, int]]:
    """S5e: the CPU-tier PREFILL COPIES (ggml rows from the checkpoint, appended behind every other row of the layer's arena) of the
    decode-only card's experts the holder does not mirror. -> {layer: {expert: row}}. The live map never references these rows (the
    experts stay tier m in decode); the host's prefill view does (ExpertTierMap.set_prefill_copies), the cascade never takes them
    as a spare (CascadeSwapDriver.pinned_cpu_rows)."""
    from flliper.srt.formhp_expert_format import current as _ef_cur

    out: Dict[int, Dict[int, int]] = {}
    for L in sorted(copies):
        if L not in cpu_arenas:
            cpu_arenas[L] = []
        rows = cpu_arenas[L]
        got: Dict[int, int] = {}
        for e in copies[L]:
            ne = source.native_expert(int(L), int(e))
            got[int(e)] = len(rows)
            rows.append(_ef_cur().ggml_from_native(ne.gate, ne.up, ne.down))
        source.layer_done(int(L))
        out[int(L)] = got
    return out


def place_reserve_and_copies(cpu_arenas: Dict[int, list], tables: Any, copies: Mapping[int, Sequence[int]], source_factory: Callable[[], Any],
                             *, lazy: bool) -> Tuple[Optional[Dict[int, Dict[int, int]]], Dict[int, Dict[int, int]], bool]:
    """The host's rows behind the CPU tier, in their order -> (reserve holder or None, prefill copy rows, copies_first).

    * a CPU tier with rows (cpu_rest > 0, every three-card boot): the KV-elastic RESERVE rows (``lazy``), then the S5e prefill copies
      behind every other row -- the order of a475dc5e8, byte for byte;
    * an EMPTY CPU tier (cpu_rest = 0) with prefill copies (review 1107): the
      copies FIRST, the reserve rows behind them -- the layout of the boots before 53e87b55e (230v5h/i): the copies are the leading
      non-reserve rows, so ``formhp_peer_cold.n_shared`` counts them and the peer cold share holds them (ON), and the reserve rows' geometry
      comes from a copy row (no probe). The copies' rows are what ``append_prefill_copies`` returns (pinned in the cascade and in the
      KV elastic's free-row exclusions at their real index); the reserve rows behind them are free rows as before."""
    first = bool(copies) and not any(len(v) for v in cpu_arenas.values())
    rows: Dict[int, Dict[int, int]] = {}
    res = None
    if first:
        rows = append_prefill_copies(cpu_arenas, source_factory(), copies)
    if lazy:
        from flliper.srt import formhp_kv_elastic as _fke

        # formhp-v100-standby-1106: the checkpoint source gives the row geometry when no row exists (cpu_rest=0, no copies)
        res = _fke.append_reserve_rows(cpu_arenas, tables, source=source_factory())
    if copies and not first:
        rows = append_prefill_copies(cpu_arenas, source_factory(), copies)
    return res, rows, first


# -- nemochonk-1219 (e27): RESERVE rows page-locked at boot inside the shared cold file -----------------------------------
def _reserve_pin_upcoming(model_dir: str) -> Tuple[int, str]:
    """Host RAM this boot books AFTER the cold share as a STANDING post, out of the room for the pin: the host's Marlin form ring
    (:func:`_attach_host_marlin_formstore`: ``FLLIPER_FORMHP_FORMSTORE_HOST_MARLIN_MIB`` when the form store is on and this checkpoint's
    Marlin form file exists). The K/V stream's pinned rows are mapped BEFORE the construction (ks1: ``FORMHP-KVSTREAM ON``, the
    cold share): MemAvailable holds them already. Elastic posts (torch's pinned cache, the K/V growth) make their own room through
    the account's givers, as before. -> (bytes, what)."""
    try:
        from flliper.srt import formhp_expert_format as _ef_fs
        from flliper.srt.layers.moe import formhp_formstore as FS

        if not FS.on():
            return 0, "form ring off"
        f = _ef_fs.current()
        form = FS.marlin_form(f.name, f.descriptor.key if f.descriptor is not None else "")
        path = FS.default_path(model_dir, form) if model_dir else ""
        if not path or not os.path.exists(path):
            return 0, "no Marlin form file (no ring)"
        mib, _slots, _why = FS.ring_need(int(FS.read_header(path)["stride"]), keep=FS.keep_records_at_boot()[0])   # nemochonk-1220 (r1): the same size the ring is opened with
        return mib * 2**20, f"form ring marlin {mib} MiB ({_why})"
    except Exception as exc:  # noqa: BLE001 -- not sized: nothing held back for it (the account names a crossing of its floor)
        return 0, f"form ring not sized ({type(exc).__name__})"


def _reserve_pin_boot(cpu_arenas: Optional[Dict[int, list]], model_dir: str, *, konto: Any = None) -> Optional[Dict[str, Any]]:
    """The boot decision (host, BEFORE ``open_cold_share``: the 3080s bake the file's addresses into their captured zero-copy windows at
    their attach): the room = MemAvailable - the host account's floor - :func:`_reserve_pin_upcoming`, the rows by
    ``formhp_kv_elastic.plan_reserve_pin`` (rounds over the layers, a prefix of each layer's reserve rows), BOOKED on the post
    ``kv_reserve_pin`` before a page is committed (the peers pin the file at open). Never refuses, never stops the boot:
    no room = no row pinned, named. None = nothing to decide (no reserve row, switch off, no shared cold file)."""
    from flliper.srt import formhp_host_konto as _hk
    from flliper.srt import formhp_kv_elastic as _fke
    from flliper.srt.layers.moe import formhp_peer_cold as _fpc

    if not cpu_arenas or not any(getattr(e, "_reserve", False) for v in cpu_arenas.values() for e in v):
        return None
    if not _fke.reserve_pin_on():
        logger.info("%s boot OFF (FLLIPER_FORMHP_RESERVE_PIN=0): every RESERVE row stays lazy -- an expert the ladder demotes is computed "
                    "by the CPU door", _fke.RESERVE_PIN_MARK)
        return None
    if not _fpc.peer_cold_enabled():
        logger.info("%s boot: no shared cold file on this boot (the peer cold share is off): every RESERVE row stays lazy -- the 5090 / "
                    "3080 zero-copy views live in that file", _fke.RESERVE_PIN_MARK)
        return None
    k = konto if konto is not None else _hk.konto()
    avail = k.avail()
    if avail is None:
        logger.warning("%s boot: MemAvailable unreadable -- no row pinned, every RESERVE row stays lazy", _fke.RESERVE_PIN_MARK)
        return None
    floor = int(k.floor_bytes)
    up, up_why = _reserve_pin_upcoming(model_dir)
    rep = _fke.plan_reserve_pin(cpu_arenas, max(0, int(avail) - floor - int(up)))
    rep.update(avail=int(avail), floor=floor, upcoming=int(up), upcoming_why=up_why)
    if rep["bytes_pinned"] > 0:
        k.book("kv_reserve_pin", int(rep["bytes_pinned"]), "RESERVE rows page-locked at boot inside the shared cold file (nemochonk-1219 e27)")
    return rep


def _reserve_pin_probe(cpu_arenas: Dict[int, list], tables: Any, source_factory: Callable[[], Any]) -> str:
    """The zero-copy self-tests need ONE real expert on the lattice: when no layer holds a filled shared row (the CPU tier empty at boot), a
    host expert of the first layer with pinned reserve rows, converted the boot's way (``ggml_from_native``, the CPU tier's own path), is
    written into that layer's FIRST pinned reserve row -- after the relocation, before ``publish`` puts its scales on the board. The row
    stays EMPTY for everyone else (``_filled`` False: door-invisible, never owned, a demotion overwrites it whole); ``_zc_probe`` = (layer,
    expert) names it for ``formhp_zc.selftest_rows_fmt``. -> what was done (for the boot line)."""
    from flliper.srt.formhp_expert_format import current as _ef_cur
    from flliper.srt.layers.moe import formhp_peer_cold as _fpc

    for l in sorted(cpu_arenas):
        rows = cpu_arenas[l]
        n = _fpc.n_shared(rows)
        if any(not getattr(e, "_reserve", False) or getattr(e, "_filled", False) for e in rows[:n]):
            return "a filled shared row is on the lattice (no probe needed)"
    for l in sorted(cpu_arenas):
        rows = cpu_arenas[l]
        r = next((i for i, e in enumerate(rows) if getattr(e, "_reserve_pin", False) and getattr(e, "_arena", None) is not None), None)
        if r is None:
            continue
        order = _layer_order(tables, int(l), TIER_HOST)
        if not len(order):
            continue
        ex = int(order[0])
        try:
            src = source_factory()
            ne = src.native_expert(int(l), ex)
            pe = _ef_cur().ggml_from_native(ne.gate, ne.up, ne.down)
            done = getattr(src, "layer_done", None)
            if callable(done):
                done(int(l))
            e = rows[r]
            if tuple(pe.gu.shape) != tuple(e.gu.shape) or tuple(pe.down.shape) != tuple(e.down.shape):
                return f"probe NOT written: expert {ex} of layer {l} converts to {tuple(pe.gu.shape)} / {tuple(pe.down.shape)}, the row is {tuple(e.gu.shape)} / {tuple(e.down.shape)}"
            e.gu.copy_(pe.gu)
            e.down.copy_(pe.down)
            e.sg, e.su, e.sd = float(pe.sg), float(pe.su), float(pe.sd)
            e._zc_probe = (int(l), ex)
            return f"probe: expert {ex} of layer {l} written into pinned reserve row {r} for the zero-copy self-tests (the row stays empty)"
        except Exception as exc:  # noqa: BLE001 -- the self-test then names that it found no row (ZC off, named), never a dead boot
            return f"probe NOT written ({type(exc).__name__}: {str(exc)[:160]})"
    return "no pinned reserve row in the shared file (no probe)"


def _share_zc_probe(rv: Any, share: Any, cpu_arenas: Optional[Dict[int, list]], role: str) -> Optional[Dict[str, Any]]:
    """nemochonk-1223, collective (every rank with the shared cold file, behind the probe row): the host names the rows the 3080s test their zero-copy path on -- before they record their
    round graphs (``formhp_zc.PeerZc.test_before_capture``). The host's own error is an answer too: nobody waits for one that does not come."""
    from flliper.srt.layers.moe import formhp_zc as _fzc

    mine = None
    if role == "host":
        try:
            mine = _fzc.probe_rows(share, cpu_arenas)
        except Exception as exc:  # noqa: BLE001 -- named on every card; the cards then record without the zero-copy steps
            mine = {"layer": None, "rows": [], "what": f"the host could not name a row ({type(exc).__name__}: {str(exc)[:160]})"}
    return _fzc.share_probe(rv, mine)


def _reserve_pin_landed(cpu_arenas: Optional[Dict[int, list]], rep: Optional[Dict[str, Any]], tables: Any,
                        source_factory: Callable[[], Any], *, konto: Any = None) -> None:
    """After the cold share and the relocation: a row marked for the pin that did not land in the shared file stays lazy (its bytes go
    back to the account, ``formhp_kv_elastic.unpin_unshared``), the probe row for the self-tests, and the ONE boot line."""
    if rep is None or not cpu_arenas:
        return
    from flliper.srt import formhp_host_konto as _hk
    from flliper.srt import formhp_kv_elastic as _fke

    n_back, b_back = _fke.unpin_unshared(cpu_arenas)
    if int(rep["bytes_pinned"]) > 0:
        # the booking made the room BEFORE a page was committed; the file's own post now carries the landed rows (``open_cold_share`` notes
        # ``cold_arena_shared`` = the whole file, pinned reserve regions included) and the rows that did not land are lazy again -- one byte,
        # one post: the booking goes back WITHOUT a relief event (no host RAM came free)
        (konto if konto is not None else _hk.konto()).book(
            "kv_reserve_pin", -int(rep["bytes_pinned"]),
            f"landed {(int(rep['bytes_pinned']) - int(b_back)) / 2**30:.2f} GiB now in cold_arena_shared (the shared file's note), "
            f"{int(b_back) / 2**30:.2f} GiB not in the file (lazy again)", notify=False)
    pinned = int(rep["rows_pinned"]) - int(n_back)
    probe = _reserve_pin_probe(cpu_arenas, tables, source_factory) if pinned > 0 else "-"
    g = 2.0 ** 30
    logger.info("%s boot: pinned=%d rows (%.2f GiB) layers whole=%d partial=%d none=%d, lazy=%d rows (%.2f GiB), taken back=%d rows (%.2f GiB: "
                "not in the shared cold file) -- room = MemAvailable %.2f GiB - floor %.2f GiB - %s %.2f GiB = %.2f GiB; %s (the pinned rows "
                "sit in the shared cold file behind their layer's CPU rows: the 5090 and the 3080s compute what the ladder demotes into them "
                "zero-copy; FLLIPER_FORMHP_RESERVE_PIN=0 = every row lazy)", _fke.RESERVE_PIN_MARK, pinned,
                (int(rep["bytes_pinned"]) - int(b_back)) / g, rep["layers_whole"], rep["layers_partial"], rep["layers_none"],
                int(rep["rows_lazy"]) + int(n_back), (int(rep["bytes_lazy"]) + int(b_back)) / g, int(n_back), int(b_back) / g,
                rep["avail"] / g, rep["floor"] / g, rep["upcoming_why"], rep["upcoming"] / g, rep["room"] / g, probe)


def _mirror_cards(n_tp_cards: int, ext_cards: Sequence[Any]) -> Tuple[Tuple[int, int], ...]:
    """S5d: the prefill-mirror pairs as CARD indices (card = 1 + seat) of the external cards (formhp_topology.prefill_mirrors)."""
    from flliper.srt import formhp_topology as _topo

    if not ext_cards:
        return ()
    n_tp_peers = int(n_tp_cards) - 1
    cards = _topo.peer_cards_from_env(n_tp_peers + len(ext_cards))
    try:
        mm = _topo.prefill_mirrors(cards)
    except ValueError as exc:
        raise FormhpConstructError(f"FORMHP-PEER-CARDS: {exc}") from exc
    return tuple((1 + h, 1 + m) for h, ms in sorted(mm.items()) for m in ms)


def _tier_dict(per_card: Sequence[Any]) -> Dict[int, int]:
    """formhp-v100-1106: one value per card (host first, partners in seat order) -> {tier code: int(value)}."""
    return {(TIER_HOST if i == 0 else peer_tier(i - 1)): int(v) for i, v in enumerate(per_card)}


def roles(n_cards: int) -> Tuple[str, ...]:
    """The roles of a boot of ``n_cards`` cards: host, peer1 .. peer<n_cards - 1> (ROLES for three)."""
    from flliper.srt import formhp_topology as _topo

    return tuple(_topo.role_of(r) for r in range(int(n_cards)))


class FormhpConstructError(RuntimeError):
    """Form B construction cannot proceed -- by name."""


def role_of_rank(tp_rank: int) -> str:
    """TP rank -> role (launcher order_cards: rank0 = largest card = host). formhp-npeer-1104: the roles come from ``formhp_topology``; a rank
    beyond the planned peers stops by name with the list of what is still two-peer (``formhp_topology.check_planned``)."""
    from flliper.srt import formhp_topology as _topo

    if int(tp_rank) < 0:
        raise FormhpConstructError(f"Form B: TP rank {tp_rank}")
    gap = _topo.check_planned(int(tp_rank) + 1)
    if gap:
        raise FormhpConstructError(f"{gap}; this process is TP rank {tp_rank}")
    return _topo.role_of(int(tp_rank))


# ===========================================================================
# 1. The boot plan (WP1 -> WP2 -> WP7 -> WP3)
# ===========================================================================
@dataclass(frozen=True)
class BootInputs:
    """Everything the plan is a pure function of."""

    #: [host, peer1, peer2, ...]: one NVML total per card (formhp-v100-1106: any number of partner cards, the TP peers and the
    #: external ones such as the V100s in seat order); ``user_reserve_mib`` is deducted by the solve
    budgets_mib: Tuple[int, ...]
    card_names: Tuple[str, ...] = ("host", "peer1", "peer2")
    geometry: FormHPExpertGeometry = QWEN38_FLASH_NEXT_GEOMETRY
    posts: Optional[FormHPPosts] = None  # None: spec section 2.3 posts (+ measured MTP/PLE if model_dir)
    levers: FormHPLevers = FormHPLevers()
    drafter: str = "dflash2"
    #: formhp-densebf16-1030 (dense + head as in the original checkpoint): ``bf16`` like
    #: FLLIPER_FORMHP_DENSE_QUANT / _HEAD_QUANT -- the planner (pdflip/propose_formhp) solves with these defaults, so they
    #: must price what a default boot loads (fp8 / int8g32 are measurement switches, passed explicitly)
    dense_precision: str = "bf16"
    head_precision: str = "bf16"
    #: formhp-sharedhc-1030: shared experts + HC mixers ``bf16`` (default) | ``follow`` (dense_precision)
    shared_hc_precision: str = "bf16"
    heat_prior: str = ""  # formhp.heat JSON (WP2b); "" = uniform (section 4.2 fallback)
    model_dir: str = ""  # checkpoint dir: measured posts + the loader plan (headers only)
    with_loader_plan: bool = False
    hidden_size: int = 2560
    top_k: int = 10
    #: tests / tiny geometry: take the slot counts from here instead of the solver's floor
    capacity_override: Optional[Tuple[int, ...]] = None
    #: formhp-u-1025: vocabulary layout the plan books (True = embed+head full on the host only, the layout Form B builds).
    #: None = FLLIPER_FORMHP_HOST_ONLY_HEADS (default ON), the same switch the model build reads.
    host_only_heads: Optional[bool] = None
    #: formhp-hostplan-1026: GiB of the DFlash draft KV pool priced exactly (``pool_configurator.formhp_plan_draft_kv_gib``:
    #: window-pool rows x the drafter's real fp8 KV bytes per token). None = the spec's 0.1 GiB draft-KV post.
    draft_kv_gib: Optional[float] = None
    #: formhp-resident-1026: does this boot BUILD the vision tower? False = ``--no-enable-multimodal`` (``--pdflip-vision
    #: off``) or the ``language_model_only`` override: ``qwen3_vl`` builds no tower on any rank and reads no ``visual.*``
    #: tensor (formb12 06:58: "vision tower NOT BUILT" on TP0/1/2), so no vision post is booked. None / True = built.
    #: formhp-vision-1026: a built tower lives on the HOST (``formhp_vision``: unsharded, rank-local, the peers build
    #: none), so the HOST card carries the vision post -- measured from the checkpoint's ``visual.*`` headers.
    vision_built: Optional[bool] = None
    #: formhp-vision-1026: the card a BUILT tower is booked on. "host" (default) = what Form B builds (``formhp_vision``);
    #: "peer2" = the spec layout of section 2.2 (the boots up to formb12 planned it there) -- kept so those plans stay
    #: reproducible, nothing builds it there.
    vision_on: str = "host"
    #: formhp-vision-lease-1026: the tower is LEASED per image request (``FLLIPER_FORMHP_VISION=lease``, the Form B default):
    #: nothing is resident (``vision_built`` is False -- the model carries ``language_model_only``), so the plan books neither
    #: the tower nor a ViT post; the host keeps the text-only slot count. Only the plan note differs from a text-only boot.
    vision_lease: bool = False
    #: formhp-v100-1106 S5c: the LAST ``external_cards`` budgets are partner processes outside the TP group (the V100s,
    #: ``FLLIPER_FORMHP_EXTERNAL_PEERS``, budgets from ``PeerCard.vram_mib``): they take the experts the TP cards cannot hold
    #: (``fill_external``), never more than that -- their spare room is what the room rebudget may hand to the 5090 / 3080s.
    external_cards: int = 0
    #: formhp-v100-1106 S5d (PREFILL MIRROR): (holder card, mirrored card) index pairs -- the holder (x16 V100) also holds every
    #: expert of the mirrored card (x4 V100, no prefill rows) and computes them in prefill windows; its capacity must carry both
    prefill_mirror: Tuple[Tuple[int, int], ...] = ()

    #: formhp-slots-1026: the user's reserve per rank (``--rank-user-reserve-mib`` / launcher ``--d-reserve-mib``), MiB the
    #: card keeps free for someone else (VRAM rule 24.10.). Deducted from each card's
    #: budget BEFORE the slots are bought -- the peers build no pool, so a reserve that only the host's pool budget
    #: honoured did nothing on them, and the per-card OOM step (raise the reserve of the crashing card) had no effect.
    user_reserve_mib: Tuple[int, ...] = (0, 0, 0)
    #: KV rows the host pool holds (``--max-total-tokens``, else the context length); None = the posts' 262144.
    context_tokens: Optional[int] = None
    #: formhp-prefill2-1026: the boot's ``--chunked-prefill-size``; the measured posts book its prefill transient
    #: (``formhp_plan.prefill_chunk_growth_mib``). None = the 4096-row anchor.
    prefill_chunk_tokens: Optional[int] = None
    #: formhp-mamba-1026 FORMHP-GDN: the GDN state post priced from the model geometry (seat slots for
    #: ``max_running_requests`` + anchors over the booked KV depth + speculative rows, ``formhp_gdn_state``). Its context
    #: is re-set to the KV depth the plan books. None = the measured bs1 constant (named in the notes).
    gdn: Optional[Any] = None
    #: formhp-planer-rig-1026: the seats (``--max-running-requests``) -- part of the key of this rig's boot measurement of
    #: the chunk transient + allocator cache (``formhp_boot_measure``). None = the GDN post's seats, else no measurement.
    seats: Optional[int] = None
    #: formhp-ringplan-1110: (``max_running_requests``, ``speculative_num_draft_tokens``) of the boot, exactly as the server args carry them -- the resident
    #: K/V ring (FORMHP-KVSTREAM) is booked for ``formhp_kvstream.n_q_max_of`` of them, the rule the ring build uses. None = a planner view that does not
    #: know the boot's seats: the ring is booked for 48 rows (6 x 8) and the plan line / a warning say it is an assumption.
    ring_seats: Optional[Tuple[Any, Any]] = None
    #: formhp-ladder3080b-1110 (B1): the number of decode graphs the 3080 peers capture at this boot (``peer_ladder_rungs_for``) -- the plan books them as the ledger
    #: entry ``runtime: peer decode graph ladder`` (rungs x seed) and takes the same from the collective idle plan gap. None / 0 = no ladder known (a planner view without a
    #: launch, peer graph off): the gap stays whole, nothing extra is booked.
    peer_ladder_rungs: Optional[int] = None
    #: formhp-layerslots-1026: expert slots per LAYER by the prior's heat (``formhp_layer_slots``). None =
    #: ``FLLIPER_FORMHP_LAYER_SLOTS`` (default ON); needs a counts prior, else uniform (named in the plan).
    layer_slots: Optional[bool] = None
    #: rows of a decode round (6 seats x draft block) and of a prefill sub-chunk -- only for the instrument's
    #: "distinct cold experts per N-row round" figures.
    instrument_rows: Tuple[int, ...] = (48, 2048)
    #: nemochonk-1220 (v16): the decode rows the plan's window model prices (layer slots + class balance), from the
    #: LAUNCH (``formhp_rows.plan_rows``: seats x verify width, or the operator's pin) -- never the tier-cost store's ``rows`` (the last
    #: writer's operating point). None (a BootInputs built without a launch: tests, tools) = ``instrument_rows[0]``. ``plan_rows_how``: its words.
    plan_rows: Optional[int] = None
    plan_rows_how: str = ""
    #: formhp-hostslots-1026: the prefill chunk room lends a chunk's transient from the host expert slots
    #: (``formhp_chunk_fit.ChunkFit.room``), so the measured posts keep only the DECODE allocator cache fixed and drop the
    #: chunk-size transients (``formhp_plan.chunk_room_posts``). None = ``FLLIPER_FORMHP_CHUNK_ROOM`` (default ON).
    chunk_room: Optional[bool] = None
    #: formhp-vramledger-1029: the exact per-card VRAM booking (``formhp_vram_ledger``): floor = user reserve + near-OOM
    #: (additive, review Q1 MUSS 4) + OOM step, corridor 0, named runtime side items + the measured remainder as posts. None = FLLIPER_FORMHP_VRAMLEDGER
    #: (default ON) on the measured-posts path (caller posts keep the old reserve + corridor plan).
    vram_ledger: Optional[bool] = None
    #: nemochonk-1220 (v100 S1): the (layer, expert) cells an sm70 card can NOT hold without changing a value -- ``formhp_v100_experts_tm.sm70_refused_cells``
    #: (``Mxfp4Spec.admit`` over every expert), counted by the HOST at the boot and handed to every rank with the plan's gather. The deal keeps them off
    #: the sm70 seats (``formhp_placement.keep_cells_off_tiers``), the exchange holds them as fixed cells. () = none / no sm70 card.
    sm70_refused: Tuple[Tuple[int, int], ...] = ()
    #: conversations a round may be of where the plan is made for one of them (:class:`OneConversation`, ``seats`` is 1 then); None = the launch is planned as it is
    talks: Optional[int] = None
    #: qwen-v100-1223: the ranks (= card indices) of the V100 world members whose decode graphs will have ONE start a stage -- each such rank's own word in the plan's gather
    #: (:func:`_rank_one_start`), the same on every rank. The plan books their decode graph ladder at the price measured for it (``formhp_plan.v100_rank_graph_mib_per_rung``). () = the price of before.
    v100_one_start: Tuple[int, ...] = ()


def resident_tower_never(model_dir: Optional[str]) -> bool:
    """nemochonk-1219 (f2): True for a checkpoint whose model class builds NO resident vision tower on any rank, whatever the
    server args say (Mistral Large 5: 3.1 GiB of Pixtral beside the experts is never built; Form B leases it per image
    request). The plan then books neither the tower nor an encode transient on a card (``BootInputs.vision_built`` False)."""
    if not model_dir:
        return False
    if _is_deepseek_v41(model_dir):                              # (DeepSeek-V4.1: 0.9 GiB, leased likewise)
        return True
    try:
        with open(os.path.join(model_dir, "params.json")) as fh:
            params = json.load(fh)
    except (OSError, ValueError):
        return False
    from flliper.srt.configs.mistral_large_5 import is_mistral_large_5_params

    return isinstance(params, dict) and is_mistral_large_5_params(params)


def vision_built_from_server_args(sa) -> bool:
    """False exactly when the server args force the tower off -- ``enable_multimodal is False`` or the hf-config override
    ``language_model_only`` in ``--json-model-override-args`` (the two switches ``qwen3_vl.vision_tower_forced_off``
    builds the model by); auto / True / no server args = built."""
    if getattr(sa, "enable_multimodal", None) is False:
        return False
    raw = getattr(sa, "json_model_override_args", None)
    if isinstance(raw, str) and raw.strip():
        try:
            over = json.loads(raw)
        except ValueError:
            over = None
        if isinstance(over, dict) and bool(over.get("language_model_only", False)):
            return False
    elif isinstance(raw, dict) and bool(raw.get("language_model_only", False)):
        return False
    return True


@dataclass
class BootPlan:
    inputs: BootInputs
    plan: FormHPPlan
    tables: PlacementTables
    capacity: Dict[int, int]
    heat_source: str
    posts_source: str
    loader_plan: Optional[FormHPLoaderPlan] = None
    notes: List[str] = field(default_factory=list)
    #: formhp-v100-1106 S5e: {layer: experts of the decode-only card the holder MIRRORS (computes in prefill)} / {layer: experts of
    #: the decode-only card the CPU tier holds a PREFILL COPY of} (plan_prefill_mirror); {} = no decode-only card
    prefill_mirror_experts: Dict[int, List[int]] = field(default_factory=dict)
    prefill_cpu_copies: Dict[int, List[int]] = field(default_factory=dict)
    #: {layer: {expert: CPU row}} of the prefill copies in the CPU arenas (set by the host's arena build, append_prefill_copies)
    prefill_copy_rows: Dict[int, Dict[int, int]] = field(default_factory=dict)
    #: formhp-mamba-1026: the GDN post the plan booked (``formhp_gdn_state.GdnStatePost``); the runtime pool takes its
    #: ``pool_slots`` (``formhp_gdn_state.host_pool_slots``). None = the measured constant was booked.
    gdn_post: Optional[Any] = None
    #: formhp-layerslots-1026: the per-layer counts of every tier (uniform when no counts prior / switched off)
    layer_plan: Optional[Any] = None
    #: nemochonk-1219 (e11): {tier: [rows per layer]} the tier's arena is BUILT with (= what the plan bought there) on a plan whose
    #: placement leaves ``buffer_rows`` bought rows per card and layer unoccupied -- the buffer swap's buffer row
    #: (:func:`plan_buffer_rows`). {} / 0 = every bought row is a place (the plan of before).
    arena_rows: Dict[int, List[int]] = field(default_factory=dict)
    buffer_rows: int = 0
    #: nemochonk-422b-1225 (FORMHP-PARTNER-LEND): {partner tier: [rows per layer]} of ``arena_rows``, the last ones of the layer, that hold no expert at the boot either: a prefill's staging lies there, a decode
    #: fills them with experts out of the RAM (formhp_partner_lend.plan_tails). {} = none
    lent_rows: Dict[int, List[int]] = field(default_factory=dict)
    #: the heat prior ``[L][E]`` the placement was dealt on (None = uniform heat): the cascade's usage is seeded with it, so
    #: the boot placement IS the cascade's target (``formhp_layer_slots.seed_cascade_prior``)
    heat: Optional[Any] = None
    #: formhp-planer-rig-1026: the key under which the host records this boot's chunk transient + allocator cache
    #: (``formhp_boot_measure.arm``); None = no checkpoint / no seats (nothing is recorded)
    measure_key: Optional[str] = None
    #: formhp-vramledger-1029: the per-card booking this plan was solved with (``formhp_vram_ledger.PlanLedger``); None = the
    #: old reserve + corridor plan (Notaus / caller posts)
    vram_ledger: Optional[Any] = None
    #: formhp-kvtop-plan-1106: the top stage (tokens) whose KV the plan booked at once (``kv_top_booking``); None = the start stage only.
    #: The host's KV elastic keeps its executor when the pool budget then holds the top (``formhp_kv_elastic.set_plan_top``).
    kv_top_tokens: Optional[int] = None

    @property
    def num_layers(self) -> int:
        return self.tables.num_layers

    @property
    def num_experts(self) -> int:
        return self.tables.num_experts

    def tier_map(self, device: str = "cpu") -> ExpertTierMap:
        """A FRESH map (each rank edits its own copy)."""
        return ExpertTierMap.from_placement(self.tables, device=device)

    def slots_of(self, role: str, layer: Optional[int] = None) -> int:
        """The role's expert count on ``layer`` (formhp-layerslots-1026: per layer by heat). Without ``layer``: the plan's
        all-layer slot count -- every layer's count on a uniform placement, the record only on a per-layer one."""
        if layer is not None:
            return int(self.tables.cap(TIER_OF_ROLE[role], int(layer)))
        return int(self.capacity[TIER_OF_ROLE[role]])

    def rows_of(self, role: str, layer: int) -> int:
        """nemochonk-1219 (e11): the ROWS of the role's arena on ``layer`` -- what the tier module is built with
        (``local_expert_count``) and what the plan bought there: its experts (:meth:`slots_of`) plus, on a plan with buffer rows, the
        row the placement left unoccupied. A role is a card (``TIER_OF_ROLE``: host / peer<k>); the CPU tier is no role."""
        rows = self.arena_rows.get(TIER_OF_ROLE[role])
        return self.slots_of(role, int(layer)) if rows is None else int(rows[int(layer)])

    def buffer_rows_of(self, role: str, layer: int) -> int:
        """nemochonk-1219 (e11): the rows of the role's arena on ``layer`` that are NO place (the buffer swap's buffer row); 0 on a
        plan without buffer rows and on a layer the card bought no row on."""
        return self.rows_of(role, int(layer)) - self.slots_of(role, int(layer))

    def expert_layers_of(self, role: str) -> int:
        """Expert-layers the role's tier holds over ALL layers (x expert_layer_bytes = its arena bytes; nemochonk-1219 (e11): the
        buffer rows are arena rows)."""
        rows = self.arena_rows.get(TIER_OF_ROLE[role])
        return int(self.tables.tier_totals()[TIER_OF_ROLE[role]]) if rows is None else int(sum(int(x) for x in rows))

    def expert_bytes_of(self, role: str) -> int:
        """formhp-expfmt-gguf-1030: the role's expert bytes over all layers -- sum over layers of its count x the layer's bytes
        (``geometry.bytes_of``; one size for every layer = expert_layers_of x expert_layer_bytes)."""
        geo = self.inputs.geometry
        if geo.uniform_bytes:
            return self.expert_layers_of(role) * int(geo.expert_layer_bytes)
        return sum(self.rows_of(role, l) * geo.bytes_of(l) for l in range(self.num_layers))


#: Is the online BF16 -> FP8 E4M3 quantiser of the dense set / lm_head (``formhp_dense_quant``, WP8) wired into the
#: model load? formhp-x (26.10.) found it a spec without a loader call site (boot formb6: host dense set BF16, 9.28 GiB
#: == the BF16 plan, 2.87 GiB left for KV + mamba instead of 6.8) and made the plan follow the loader. formhp-fp8
#: (26.10.) wired it: ``dense_fp8_load_scope`` arms ``formhp_dense_quant.online_fp8_method`` while the HOST builds its
#: target model; ``LinearBase`` / ``ParallelLMHead`` take ``FormhpDenseFp8LinearMethod`` for the policy's FP8 set and
#: the head, whose weight loader quantises each BF16 checkpoint tensor (no BF16 copy on the card). The plan prices
#: what was asked again; the FORMHP-DENSE-FP8 line (end of the load) and FORMHP-LOAD-LEDGER (first forward) show the
#: loader did it. A host card without a native FP8 GEMM (``dense_fp8_load_scope`` refuses to arm there) loads BF16
#: and says so by name; the plan of such a boot is wrong by the FP8 delta (Form B's host is the 5090, sm_120).
DENSE_QUANT_WIRED = True


def effective_precisions(dense: str, head: str) -> Tuple[str, str, str]:
    """(dense, head, note) the PLAN prices: what was asked for, as far as the loader really does it."""
    if DENSE_QUANT_WIRED or (dense == "bf16" and head == "bf16"):
        return dense, head, ""
    return "bf16", "bf16", (
        f"dense {dense} / head {head} requested, but the online FP8 quantiser (formhp_dense_quant) is a spec without "
        f"a loader call site: the dense set and the head load as BF16, so the plan prices BF16 "
        f"(formhp_construct.DENSE_QUANT_WIRED = False). Wiring it returns the difference to the host as expert slots"
    )


def _measure_posts(posts: FormHPPosts, model_dir: str) -> Tuple[FormHPPosts, str]:
    """Replace the MTP post by the checkpoint's own bytes (section 2.2: the drafter is READ, never known), and the FP8
    dense saving by what the quantiser does to THIS checkpoint (formhp-fp8: the policy's FP8 set halved minus one fp32
    scale per row -- not half the whole post). Headers only. A checkpoint that cannot be read keeps the spec posts,
    named."""
    try:
        mtp = 0
        visual = 0
        heads = 0
        has_head = False
        embed_tensors: Dict[str, Tuple[int, str]] = {}
        shipped_dense = 0  # formhp-int4dense-1101: the dense set's bytes AS THE CHECKPOINT SHIPS THEM (any weight format)
        from flliper.srt.formhp_dense_quant import host_dense_tensor as _host_dense

        for name, nbytes, _shard in read_tensor_table(model_dir):
            if "embed_tokens." in name and not name.startswith(("mtp.", "model.visual.", "visual.")):
                embed_tensors[name] = (nbytes, _shard)  # formhp-embedhost-1102: the embedding's tensors (a quantised one ships more than the weight)
            if name.startswith("mtp.") or (name.startswith("mtp_") and not name.endswith(".qscale_weight")):
                # nemochonk-1219: Mistral Large 5 files its MTP head as ``mtp_layers.0.*`` / ``mtp_linear`` / ``mtp_norm*`` (the
                # QAT scales next to them are not loaded) -- read, not known, like the ``mtp.`` namespace
                mtp += nbytes
            elif name.startswith("model.visual.") or name.startswith("visual."):
                visual += nbytes
            elif name.endswith("embed_tokens.weight") or name.startswith("lm_head."):
                # formhp-planer-1026: the target's embed_tokens + lm_head (both on the host), read, not the spec's 2.37
                heads += nbytes
                if name.startswith("lm_head."):
                    has_head = True
            elif _host_dense(name):
                shipped_dense += nbytes
    except (LoaderPlanError, OSError) as exc:
        return posts, f"spec posts (checkpoint headers unreadable: {exc})"
    from flliper.srt.formhp_dense_quant import dense_fp8_census_from_dir

    gib = 1024.0**3
    census = None
    try:
        census = dense_fp8_census_from_dir(model_dir)
    except (LoaderPlanError, OSError, KeyError, ValueError):
        census = None
    parts, repl, src = [], {}, posts.source
    srcs = {}
    if heads:
        embed_host_b = 0
        try:  # formhp-embedhost-1102: the BF16 embedding table moves to pinned host RAM (formhp_embed_host): the card books the lm_head alone
            from flliper.srt import formhp_embed_host as _eh
            from flliper.srt.formhp_heads import host_only_heads_enabled as _hoh
            from flliper.srt.formhp_loader_plan import _safetensors_header as _hdr

            if _hoh():
                # ONE eligibility function (formhp_embed_host.decide): the checkpoint header's facts here, the module's at the build seam; the
                # decision is recorded and the build seam follows it or aborts loudly
                entries = {}
                for _n, (_b, _sh) in embed_tensors.items():
                    try:
                        _meta = _hdr(os.path.join(model_dir, _sh)).get(_n)
                    except Exception:  # noqa: BLE001 -- an unreadable header: the facts say "not 2-D", the table stays booked
                        _meta = None
                    entries[_n] = (_b, _meta)
                embed_host_b = int(_eh.plan_decide(entries, has_head, model_dir))
        except Exception:  # noqa: BLE001 -- the plan keeps the whole post (the safe direction)
            embed_host_b = 0
        repl["embed_head_gib"] = (heads - embed_host_b) / gib
        srcs["embed_head_gib"] = ("geometry", f"checkpoint embed_tokens + lm_head headers {model_dir}"
                                  + (f" less the embedding {embed_host_b / gib:.3f} GiB kept in pinned host RAM "
                                     f"(FORMHP-EMBED-HOST, FLLIPER_FORMHP_EMBED_HOST): +{embed_host_b / gib / 0.1236:.1f} expert slots"
                                     if embed_host_b else ""))
        src += " + measured embed/head" + (" (embedding on the host RAM)" if embed_host_b else "")
    if mtp:
        # D4-M1 (formhp-mtpfmt-1104): the MTP post is the drafter's VRAM in its FORMAT (FLLIPER_FORMHP_MTP_FORMAT), counted exactly from
        # the checkpoint's mtp.* shapes and the formats' block sizes (formhp_mtp_basalt.mtp_post_bytes); ckpt = the bytes as shipped
        from flliper.srt import formhp_mtp_basalt as _mb

        fmt = _mb.plan_format()   # ckpt unless drafter=mtp (a DFlash2 boot never reads the switch)
        post = mtp
        if fmt != "ckpt":
            try:
                rows = _mb.mtp_tensor_rows_from_dir(model_dir)
            except (OSError, KeyError, ValueError) as exc:
                parts.append(f"MTP format {fmt}: shapes unreadable ({type(exc).__name__}: {exc}) -- booked as shipped (the larger post)")
                rows = None
            if rows is not None:
                # the loader's decision, the same function (review M1 blocker 2): a refusal stops the boot here, by name
                planned = _mb.mtp_post_bytes_planned(rows, fmt, _mb.current_experts())
                post = planned["total"]
                parts.append(f"MTP experts decision {planned['decision']}")
        repl["mtp_gib"] = post / gib
        srcs["mtp_gib"] = ("geometry", f"checkpoint mtp.* headers {model_dir}" + (f" in format {fmt}" if fmt != "ckpt" else ""))
        src += " + measured mtp"
        parts.append(f"MTP measured from {model_dir} = {mtp / gib:.3f} GiB as shipped"
                     + (f", {post / gib:.3f} GiB as {fmt} (FLLIPER_FORMHP_MTP_FORMAT)" if fmt != "ckpt" else ""))
    if visual:
        # formhp-vision-1026: the tower's post is READ, like the drafter's (spec 0.84; dealignai 0.836 GiB BF16)
        repl["vision_gib"] = visual / gib
        srcs["vision_gib"] = ("geometry", f"checkpoint visual.* headers {model_dir}")
        src += " + measured vision"
        parts.append(f"vision tower measured from {model_dir} = {visual / gib:.3f} GiB")
        if posts.vision_transient_gib:
            # formhp-slots-1026: the encode transient at THIS checkpoint's tower and processor limit
            vt = _vision_transient_mib_of_dir(model_dir)
            if vt is not None:
                repl["vision_transient_gib"] = vt[0] / 1024.0
                srcs["vision_transient_gib"] = ("geometry", f"vision_config + processor limit {vt[1]} px of {model_dir}")
                src += " + vision encode transient from the processor limit"
                parts.append(f"vision encode transient {vt[0] / 1024.0:.3f} GiB at {vt[1]} px (computed, largest image)")
    if census is not None and census.dense_bf16_bytes:
        repl["dense_fp8_savings_gib"] = census.dense_savings_bytes / gib
        srcs["dense_fp8_savings_gib"] = ("geometry", "checkpoint FP8 census (formhp_dense_quant)")
        # formhp-planer-1026: the BF16 dense post itself is the census' two halves (the FP8 set + what stays BF16), not
        # the spec's 6.85
        repl["dense_gib"] = (census.dense_bf16_bytes + census.dense_kept_bytes) / gib
        srcs["dense_gib"] = ("geometry", f"checkpoint dense census {census.dense_bf16_bytes / gib:.3f} FP8-set BF16 + "
                                         f"{census.dense_kept_bytes / gib:.3f} kept BF16")
        src += " + measured dense FP8 set"
        # formhp-sharedhc-1030: the shared-expert + HC-mixer part of that saving (what FLLIPER_FORMHP_SHARED_HC_QUANT=bf16 keeps)
        repl["shared_hc_fp8_savings_gib"] = census.shared_hc_savings_bytes / gib
        srcs["shared_hc_fp8_savings_gib"] = (
            "geometry", f"checkpoint FP8 census: shared experts + HC mixers {census.tensors_shared_hc} tensors "
                        f"{census.shared_hc_bf16_bytes / gib:.3f} GiB BF16 -> {census.shared_hc_fp8_bytes / gib:.3f} GiB FP8+scales")
        parts.append(
            f"dense FP8 set measured = {census.tensors_fp8} tensors {census.dense_bf16_bytes / gib:.3f} GiB BF16 -> "
            f"{census.dense_fp8_bytes / gib:.3f} GiB FP8+scales (frees {census.dense_savings_bytes / gib:.3f}; kept "
            f"BF16 {census.dense_kept_bytes / gib:.3f}; of it shared experts + HC mixers {census.tensors_shared_hc} tensors "
            f"{census.shared_hc_bf16_bytes / gib:.3f} GiB BF16, FP8 frees {census.shared_hc_savings_bytes / gib:.3f})"
        )
    if "dense_gib" not in repl and shipped_dense:
        # formhp-int4dense-1101: a checkpoint whose dense set is NOT BF16 (int4 / int6 AutoRound: packed int32 + scales, w8a16 mixers) has no FP8 set,
        # so the census above replaced nothing and the plan kept the SPEC's 6.85 GiB BF16 dense post (formb229d int4: plan_dense_gib 7.451 against
        # dense_gib 4.126 loaded = 3.3 GiB of host expert slots booked for weights that never load). The dense set loads as shipped (same bytes, only
        # repacked): price the headers' bytes -- the generic rule of every weight format, what the census does for BF16 checkpoints to the byte
        # (FP8 set + kept) -- plus the Marlin fit's zero padding the census books for the 4/8-bit linears.
        pad = 0
        try:
            from flliper.srt.layers.quantization.compressed_tensors.schemes import wna16_marlin_fit as _mfit

            pad = int(_mfit.pad_bytes_from_checkpoint(model_dir, skip=lambda n: not _host_dense(n))[0] or 0)
        except Exception as exc:  # noqa: BLE001 -- the padding is a small term; named, not a gate
            logger.warning("FORMHP-PLAN dense post: Marlin-fit padding not booked (%s: %s)", type(exc).__name__, exc)
        repl["dense_gib"] = (shipped_dense + pad) / gib
        srcs["dense_gib"] = ("geometry", f"checkpoint dense tensors as shipped {shipped_dense / gib:.3f} GiB + Marlin-fit padding "
                                         f"{pad / gib:.3f} GiB (headers {model_dir}; no BF16 FP8 set to census)")
        src += " + measured dense set as shipped"
        parts.append(f"dense set as shipped = {shipped_dense / gib:.3f} GiB + {pad / gib:.3f} GiB padding")
    if not repl:
        return posts, "spec posts (no mtp.* tensors and no dense FP8 set in the checkpoint)"
    base = "measured Form B posts" if posts.source.startswith("measured") else "spec posts"
    return dataclasses.replace(posts, source=src, **repl).with_sources(**srcs), f"{base} + " + "; ".join(parts)


#: nemochonk-1219: what the Mistral Large 5 host holds beyond the measured Form B runtime lump (see _measure_posts_ml5). MEASURED
#: 19.12. (three boots with the MTP drafter, graphs, 132 host slots a layer, after a 14 042-token prefill and
#: decode): NVML 28 111 .. 28 129 MiB = slots 11 781 + everything else 16 348, while the plan's fixed posts stood at 19 957 MiB --
#: the two additions below (1062 from the boot, when two unused 40-layer K/V pools of 1.2 GiB each still existed, and the
#: 1068 MiB seed) over-booked by 3.6 GiB. Both are 0 now; the Form B runtime lump alone still books 1.47 GiB more than was used.
ML5_HOST_RUNTIME_EXTRA_MIB = 0.0
ML5_MTP_GRAPH_SEED_MIB = 0.0
#: nemochonk-1219 (q1): the pool path's host, post by post against the driver. MEASURED 19.12. (9fc26facc9, 8 seats, pool
#: 147 456 tokens, 131 host slots; FORMHP-VRAMLEDGER SELFTEST rank=0 of every phase) and (283d95c1cd, the pass pool):
#:   init          booked 1250, used 1192                                         -- as booked
#:   load          dense 6461 + embed/head 3072 + experts 11720 = 21253, torch allocated +21233, outside-torch +0
#:                 -> the Qwen lump's UNNAMED rest (353 MiB "context, modules, non-model torch") has nothing behind it
#:   load-draft    drafter 1783, allocated +1783
#:   pools         kv 1440 (+180 draft) + state 2031 + "attention backends + workspaces" 530, allocated +3483 = 1440 + 2031 + 12
#:                 -> the workspaces are Qwen's flashinfer set; the sparse-MQA / GDP backends hold 12 MiB
#:   prefill pass  kept pass pool up to 1186 MiB + the chunk's need 282 MiB at 4096 rows (INVENTORY of the p5 boot), booked by no
#:                 plan post while no K/V ladder lends its room
#: The profile below names exactly these; the other peak posts (graphs, caches, staging) stay the measured Form B values until a
#: boot measures each for this model.
ML5_POOL_POST_POOL_ITEMS_MIB = {"attention backends + workspaces": 16}
#: nemochonk-1220 (v100 dfplan; dflash):
#: the host's SPEC DECODE GRAPHS -- the target verify graph and the drafter's own graphs, as their captures spend them
#: ("Capture ... CUDA graph end ... mem usage=X GB" of every capture of the speculative stage) -- MEASURED per drafter variant on Mistral Large 5
#: (tree c3e43e4749, 8 seats, decode bs ladder 1..8). The table's ONE "draft verify graph" post (256 MiB up to 8 seats: Qwen's draft verify capture,
#: formb11 bootfix 090623Z) under-booked every variant; the VRAM ledger named it at the capture and CHUNK-FIT paid it out of the prefill:
#:   mtp      4 tokens a seat: target verify 0.15 + draft decode 0.08 + draft extend 0.12 GB = 359 MiB   (boot; capture delta +104)
#:   dflash2  4: target verify 0.15 + draft verify 0.95 GB = 1127 MiB    (boot; capture phase +869 unbooked; chunks 1023 / 594 / 488 rows)
#:   dflash2  8: target verify 0.22 + draft verify 1.24 GB = 1496 MiB    (boot; +1031; 3803 prefill chunks of ONE row)
#:   dflash2 16: target verify 0.36 + draft verify 1.62 GB = 2028 MiB    (boot; +1723; every chunk ONE row: "FORMHP-CHUNK-FIT rows=1
#:               cap=4096 need=256 MiB avail=348 MiB (free 448 + cache 1329 - graph-private 915)")
#: nemochonk-1223 (v100, formhp_window_fork): the mtp entry holds the window fork as well -- its side stream shares no buffer with the main stream, and still the verify graphs of BOTH
#: orders took 0.18 GB together (16783d42a4, boot 23.12.; one order alone 0.13 GB, 77de8edf0d), with the drafter's 0.04 + 0.06 GB 287 of the 359 MiB.
#: FORMHP-PENALTY: the drafter's chain has a second graph per batch size for rounds with a penalty (eagle_draft_cuda_graph_runner.PEN), in the same pool: 0.04 GB more at most, 328 of the 359.
#: Key (drafter, verify tokens a seat, seats, draft window -- 0: the drafter has none); MiB = ceil(the captures' GB summed x 1024; sglang's "GB" is
#: GiB). Not in here: the DFlash drafter's RoPE cos/sin table (512 MiB at load-draft) -- a defect dflash b12 removes, never a post (dflash).
ML5_SPEC_GRAPHS_MEASURED: Tuple[Tuple[str, int, int, int, int, str], ...] = (
    ("mtp", 4, 8, 0, 359, "boot 20.12. 13:57:37Z (c3e43e4749): target verify 0.15 + draft decode 0.08 + draft extend 0.12 GB"),
    ("dflash2", 4, 8, 4096, 1127, "boot 20.12. 14:40:14Z (c3e43e4749): target verify 0.15 + draft verify 0.95 GB"),
    ("dflash2", 8, 8, 4096, 1496, "boot 20.12. 15:13:21Z (c3e43e4749): target verify 0.22 + draft verify 1.24 GB"),
    ("dflash2", 16, 8, 4096, 2028, "boot 20.12. 14:53:44Z (c3e43e4749): target verify 0.36 + draft verify 1.62 GB"),
)


def ml5_spec_graphs_mib(drafter: str, tokens: Optional[int], seats: Optional[int], window: Optional[int] = None) -> Tuple[Optional[int], str]:
    """nemochonk-1220 (v100 dfplan): (MiB the boot's spec decode graphs take at their captures, how) from :data:`ML5_SPEC_GRAPHS_MEASURED`.
    ``None`` when the drafter has no measurement (the table's seat rule ``formhp_plan.draft_verify_graph_mib`` stays). The boot's key measured:
    that value. Else priced in the rows of the largest graph (``seats x tokens``, the bs ladder's top): linear between the two nearest measured
    rows; above the measured range the last segment's slope (one measured point: the table's growth per seat above 8,
    ``formhp_plan.DRAFT_VERIFY_GRAPH_PER_SEAT_ABOVE_8_MIB``); below it the smallest measurement (never under-booked). Another draft window than
    the measured one is priced at the measured window and NAMED -- no point at that window."""
    d = str(drafter or "").lower()
    kind = "dflash2" if d.startswith("dflash") else ("mtp" if d.startswith("mtp") else d)
    pts = sorted((int(t) * int(s), int(m), int(t), int(s), int(w), ev) for (k, t, s, w, m, ev) in ML5_SPEC_GRAPHS_MEASURED if k == kind)
    if not pts:
        return None, f"no measured spec decode graphs for drafter {drafter!r} on this model"
    if not tokens or int(tokens) <= 0:
        return None, "no verify tokens in the launch (no speculative decode, or no launch known): the table's seat rule stays"
    t_b = int(tokens)
    s_b = int(seats) if seats else pts[0][3]
    rows = max(1, t_b * s_b)
    wins = sorted({p[4] for p in pts})
    w_note = ""
    if window and wins != [0] and int(window) not in wins:
        w_note = (f"; measured at draft window {'/'.join(str(w) for w in wins)}, this boot runs {int(window)} -- priced at the measurement "
                  "(no point at this window)")
    for r, m, t, s, w, ev in pts:
        if t == t_b and s == s_b:
            return m, f"{m} MiB measured for {kind} {t} tokens x {s} seats ({ev}){w_note}"
    if rows <= pts[0][0]:
        r, m, t, s, w, ev = pts[0]
        return m, f"{m} MiB = the smallest measurement ({kind} {t} x {s} = {r} rows; this boot {t_b} x {s_b} = {rows} rows){w_note}"
    if rows >= pts[-1][0]:
        r, m, t, s, w, ev = pts[-1]
        if len(pts) >= 2:
            r0, m0 = pts[-2][0], pts[-2][1]
            slope = (m - m0) / float(r - r0)
            mib = int(math.ceil(m + slope * (rows - r)))
            return mib, (f"{mib} MiB = {kind} {t} x {s} measured {m} + {slope:.2f} MiB a row (slope of the last measured segment) x {rows - r} rows "
                         f"(this boot {t_b} x {s_b} = {rows} rows){w_note}")
        from flliper.srt.formhp_plan import DRAFT_VERIFY_GRAPH_PER_SEAT_ABOVE_8_MIB as _per_seat

        extra = max(0, s_b - max(8, s)) * int(_per_seat)
        return m + extra, (f"{m + extra} MiB = {kind} {t} x {s} measured {m} + {extra} MiB the table's growth per seat above 8 "
                           f"(this boot {t_b} x {s_b}){w_note}")
    for (r0, m0, *_a), (r1, m1, *_b) in zip(pts, pts[1:]):
        if r0 <= rows <= r1:
            mib = int(math.ceil(m0 + (m1 - m0) * (rows - r0) / float(max(1, r1 - r0))))
            return mib, f"{mib} MiB = linear between the measured {r0} rows ({m0} MiB) and {r1} rows ({m1} MiB) at {rows} rows ({t_b} x {s_b}){w_note}"
    return pts[-1][1], f"{pts[-1][1]} MiB (no segment held {rows} rows: the largest measurement){w_note}"


#: nemochonk-1223 (v100, formhp_window_fork): the three captures of the MTP variant on c13 (77de8edf0d, boot 23.12.): target verify 0.13 + draft decode 0.04 +
#: draft extend 0.06 GB, and the target verify graphs alone. With the fork the mixers' buffers live on the window's side stream and cannot share a block with the main
#: stream's, so the verify pool grows by its own size at most; a second set of verify graphs (both orders recorded) is at most one more of the same.
ML5_FORK_CAPTURES_MIB, ML5_FORK_VERIFY_MIB = 236, 134


def ml5_fork_graphs_mib(mib: int, how: str) -> Tuple[int, str]:
    """The spec decode graphs' post with the window fork: what is booked today, or the captures as c13 measured them plus the fork's upper bound, whichever is more."""
    from flliper.srt import formhp_window_fork as _fork

    sets = {"0": 0, "1": 1, "ab": 2}[_fork.mode()]
    need = ML5_FORK_CAPTURES_MIB + sets * ML5_FORK_VERIFY_MIB
    if sets == 0 or need <= int(mib):
        return int(mib), how
    return need, (f"{need} MiB = the captures {ML5_FORK_CAPTURES_MIB} MiB (boot 23.12. 07:07Z) + {sets} x {ML5_FORK_VERIFY_MIB} MiB at most for the window fork "
                  f"({_fork.ENV}={_fork.mode()}); without it {how}")


#: the drafter's output is as wide as its draft vocabulary: 65 792 numbers in the boots measured above. A longer list takes 4 bytes a number and row more in each of these: the buffer all recordings
#: write into, the row the head makes, the one a round with a penalty makes
ML5_DRAFT_LIST_MEASURED, ML5_DRAFT_LIST_COPIES = 65_792, 3
#: a longer list also keeps more rows for the exact reading (speculative/formhp_mtp_draft_vocab.screen_keep), and every recording has a place of 8 bytes for each of them and each row it makes. So many
#: times the widest round's rows are more than the recordings of all widths have together
ML5_DRAFT_LIST_RECORDINGS = 64


def ml5_draft_list_mib(inputs: "BootInputs") -> Tuple[int, str]:
    """(MiB, how) the drafter's outputs take beyond the measured captures, because this boot's draft vocabulary (speculative/formhp_mtp_draft_vocab) is longer than theirs. 0: another drafter, the list
    switched off, a packed head (it has no use for one), a list no longer than that. The list's own 2-bit copy is in the drafter's post. Never raises."""
    try:
        from flliper.srt.speculative import formhp_mtp_draft_vocab as _dv

        if not str(inputs.drafter or "").startswith("mtp") or not _dv.wanted() or _ml5_experts_exl3():
            return 0, "no draft vocabulary"
        vocab = _ml5_vocab_size(inputs.model_dir)
        path, _kind, pin, _meta = _dv.source(vocab, 0, str(inputs.model_dir or ""))
        n = int(_dv.load_ids(path, vocab, sha256=pin).shape[0])
        rs = tuple(inputs.ring_seats or ())
        rows = int((rs[0] if rs and rs[0] else inputs.seats) or 8) * int((rs[1] if len(rs) > 1 and rs[1] else 0) or 4)
        kept = _dv.screen_keep(n) - _dv.screen_keep(ML5_DRAFT_LIST_MEASURED)
        more = max(0, n - ML5_DRAFT_LIST_MEASURED) * rows * 4 * ML5_DRAFT_LIST_COPIES + kept * rows * 8 * ML5_DRAFT_LIST_RECORDINGS
        return -(-more // 2**20), (f"a draft vocabulary of {n} numbers, {ML5_DRAFT_LIST_MEASURED} in the measured boots: {rows} rows x 4 B x {ML5_DRAFT_LIST_COPIES}, and {kept} rows more to read exactly: "
                                   f"{rows} x 8 B x {ML5_DRAFT_LIST_RECORDINGS}")
    except Exception as exc:  # noqa: BLE001 -- the plan is never lost for it: the server says it again when it puts the head in
        return 0, f"no draft vocabulary to read ({type(exc).__name__})"


def _ml5_spec_graphs_of(inputs: "BootInputs") -> Tuple[Optional[int], str]:
    """The boot's spec decode graphs (:func:`ml5_spec_graphs_mib`) from its launch: the drafter, ``ring_seats`` = (max_running_requests,
    speculative_num_draft_tokens), the draft window of the server args (``--speculative-draft-window-size``; no server context: not named).
    Never raises."""
    try:
        rs = tuple(inputs.ring_seats or (None, None))
        seats = int(rs[0]) if rs and rs[0] else (int(inputs.seats) if inputs.seats else None)
        tokens = int(rs[1]) if len(rs) > 1 and rs[1] else None
        window = None
        try:
            from flliper.srt.runtime_context import get_server_args

            window = int(getattr(get_server_args(), "speculative_draft_window_size", 0) or 0) or None
        except Exception:  # noqa: BLE001 -- no server context (planner before the server, unit test)
            window = None
        return ml5_spec_graphs_mib(str(inputs.drafter), tokens, seats, window)
    except Exception as exc:  # noqa: BLE001 -- the plan is never lost for it: the table's rule stays
        return None, f"spec decode graphs not priced ({type(exc).__name__}: {exc}): the table's seat rule stays"


#: What the MTP drafter's recordings hold on the host card, greedy and sampling, as the engine's own line said it at the end of the warm-up (``FORMHP-CXXLOOP stage=tail VRAM``): 24.8 MiB for 2 batch sizes, 67.4 for 8. The formula
#: (formhp_plan.cxxloop_record_pool_mib) was measured with a DFlash2, whose keys keep nothing of their own; here the allocator takes a second segment of 20 MiB, the driver 2 for every few executable graphs, and every key keeps tensors of its own (0.131 MiB a
#: request). A line through both points: so much, and so much a batch size.
ML5_MTP_RECORDINGS_MIB = (11.0, 7.1)
#: a further family of keys, for 8 batch sizes: 4.7 of its own tensors, 3 of its graphs, at most one small segment 2
ML5_MTP_RECORDINGS_FAMILY_MIB = 10


def ml5_recordings_item(drafter: Optional[str]) -> Tuple[str, int, str]:
    """(item, MiB beyond the engine's own booking, how) of the MTP drafter's recordings; ("", 0, why) = nothing to add. Rounds with a penalty (speculative/formhp_penalties) have keys of their own, beside
    the sampling ones and beside the greedy ones: two families more. The DFlash2's recordings are not measured on this model: its booking stays the formula's."""
    from flliper.srt import formhp_plan as fp
    from flliper.srt.speculative import formhp_penalties as pen

    if not str(drafter or "").lower().startswith("mtp"):
        return "", 0, "recordings: no MTP drafter, the engine's formula stays"
    have = int(fp.host_post_pool_items_mib().get(fp.CXXLOOP_RECORD_ITEM, 0))
    if have <= 0:
        return "", 0, "recordings: the engine records nothing (its stage is off)"
    seats = max(1, int(fp.plan_seats() or 8))
    start, each = ML5_MTP_RECORDINGS_MIB
    measured = math.ceil(start + each * seats)
    more = 2 * math.ceil(ML5_MTP_RECORDINGS_FAMILY_MIB * seats / 8) if pen.switch_on() else 0
    return fp.CXXLOOP_RECORD_MORE_ITEM, max(0, measured + more - have), f"{fp.CXXLOOP_RECORD_MORE_ITEM}: {measured} measured for {seats} batch sizes + {more} for the rounds with a penalty - {have} booked by the formula"


ML5_POOL_QWEN_UNNAMED_LUMP_MIB = 353.0
#: nemochonk-1219 (q10): the PASS POST without a lender is a FORMULA of its measured parts at the chunk cap of 4096 rows, not one
#: measured sum + 2 MiB (1468 = the f1i pass 20.12. "rows=4096 emptied=1 pool_after_mib=1060 ... outside_gross_mib=406" + 2;
#: line prefill). The parts, each the LARGEST of every full-width pass measured on the pool path
#: (``FORMHP-PFPOOL PASS``, boots 9eb87565d1 f1i, 09376b2a12, ab7e325d0b, 6895a6d3f0, f2a385f059):
#:   * the kept pass pool of a FRESH pool, a row: 0.2686 MiB -- "id=136 rows=4096 emptied=1 pool_start_mib=0 pool_after_mib=1100
#:     ... mib_per_row=0.2686" (20.12., boot f2a385f059; the operating trees 0.2323-0.2505 at 3892-3980 rows, f1i 0.2588)
#:   * what the pass holds OUTSIDE its pool at the cap: 406 MiB -- "outside_gross_mib=406" of the same pass and of f1i's 4096-row pass
#:     (386-390 at 3892-3980 rows; ~0.1 MiB a row, nearly linear, so the cap's value stands for the cap)
#:   * the named SURCHARGE: the kept pool's CREEP over a second full-width pass, 22 MiB -- "id=137 rows=4096 emptied=0
#:     pool_start_mib=1100 pool_after_mib=1122 grow_mib=22 ... creep_mib=22" (the pass right after)
#: = ceil(1100.19 + 406 + 22) = 1529 MiB. Booked >= held for EVERY measured pass (the largest hold: 1506 MiB, id=136 above -- 38 MiB over
#: the old 1468). A new measurement moves ONE named part, and a hold above the post says which. Under an armed K/V ladder the post
#: stays the small pass's hold (ML5_POOL_SMALL_PASS_MIB, k16).
ML5_POOL_PASS_POOL_MIB_PER_ROW = 0.2686
ML5_POOL_PASS_OUTSIDE_MIB_AT_CAP = 406.0
ML5_POOL_PASS_CREEP_SURCHARGE_MIB = 22.0
ML5_POOL_PASS_CAP_ROWS = 4096
ML5_POOL_PASS_MIB_AT_4096 = float(math.ceil(ML5_POOL_PASS_POOL_MIB_PER_ROW * ML5_POOL_PASS_CAP_ROWS + ML5_POOL_PASS_OUTSIDE_MIB_AT_CAP
                                            + ML5_POOL_PASS_CREEP_SURCHARGE_MIB))
#: nemochonk-1222 (v100, the distributor never books less than is needed): the LARGEST hold a prefill pass ever had on
#: this model's host card, by the boot's pass width (--chunked-prefill-size) -- the kept pass pool after the pass + the pass's peak outside it ("FORMHP-PFPOOL
#: PASS ... pool_after_mib= ... outside_mib=") or the fresh-pool peak where that is larger ("WIDEN-PEAK ... peak_mib="). Read from ALL 25 167 passes of the 144
#: Mistral boots of 19.12.-22.12., whatever they served: images, a context of 411 566, several requests a pass (karte/v100/pass_spitzen.py prints the
#: table again from the logs). The old rule, 1529 MiB x width / 4096, stood 188 MiB under the hold at 8192. A hold above the post is named at runtime
#: (FORMHP-PASS-POST EXCEEDED) and belongs in this table. (width, MiB, boots of that width, where)
#: 26.12. (a2503b696b): the kept pool of a boot that serves for an hour grows past its first passes' size: what stays allocated in it between two passes (a prompt's staged K/V) lies in the middle of its one growing
#: segment, 2.3 GB were in use at the most and 3 522 MiB held. The MTP head's reading is not in the figure: it lies in the pool since FLLIPER_FORMHP_PFPOOL_DRAFT_TAIL is on for every model.
#: DeepSeek-V4.1: MiB a prompt pass of 4096 rows is booked at. NOT measured at that width yet: 2 992 rows stood 2 079 MiB over their start (boot 27.12.), some
#: 500 KiB a row of them the Engram step's, which works in portions since. The pass is fitted into the post; a wider one than it pays for is not run
DS41_PASS_MIB_AT_4096 = 1850
#: (rows, MiB) of passes that began a pool of their own (FORMHP-PFPOOL PASS: the pool after the pass + what stood beside it): the dearest of their widths in starts 46 to 48 (27.12., the first one start 22's), whose expert
#: calls took what the wide ones take since FORMHP-TIER-CALLS adds into the window's own sums. formhp_pass_price's line until a start has its own, and the plan's post of a prompt pass (formhp_vram_ledger.pass_post_mib)
DS41_PASSES_SEEN = ((2033, 2510.0), (2933, 2584.0), (3840, 2948.0), (5244, 3194.0), (5890, 3436.0), (6220, 3640.0), (6994, 3782.0), (7767, 3916.0), (7979, 4098.0), (8130, 4004.0))
#: ... beside the experts of UD-IQ1_S with GGUF-TILES, all of a pass as it was seen, up to 16 300 rows and with the prompt's own log probabilities asked for (12 446 rows, the dearest). An expert is two thirds of an EXL3 one, and so is
#: the ring they come through: by the passes above, a kernel's room on top, a pass of 16 384 rows would be booked 6 517 MiB, with the MMQ's 7 523; by these 5 953, and the dearest took 5 182
DS41_GGUF_PASSES_SEEN = ((1964, 1904.0), (2975, 2042.0), (4097, 2690.0), (5003, 2600.0), (5999, 2802.0), (7840, 3260.0), (8150, 3260.0), (12446, 4846.0), (14640, 4762.0), (15686, 4904.0), (16300, 5182.0))


#: the host card's item for the sums the drafts are drawn from (models/deepseek_v41_markov.Draws)
DS41_DRAWS_ITEM = "drawn drafts: the sums each came from (DS41-DRAW)"
#: .. and one for the drafter's launches that are kept beside those in use, and those for more than four conversations (models/deepseek_v41_dspark.twos_mib)
DS41_TWOS_ITEM = "the drafter recorded for two conversations a launch as well (DS41-DRAFT-AT-ONCE)"
#: the host card's item for rounds wider than eight rows (:func:`ds41_round_items`)
DS41_ROUNDS_ITEM = "rounds of several conversations (recordings, buffers)"
#: ... and for those that read a prompt (models/deepseek_v41_server.READ_TOKENS)
DS41_READS_ITEM = "rounds that read a prompt (recordings, buffers)"


def ds41_round_items(model_dir: Optional[str], talks: Optional[int]) -> Dict[str, float]:
    """MiB of the host card for the rounds of ``talks`` conversations: what they take beyond those of one (models/deepseek_v41_server.wider_rounds_mib), and what the drafts are drawn from. {} where they take no more."""
    from flliper.srt.formhp_model_geometry import read_config
    from flliper.srt.models import deepseek_v41_dspark, deepseek_v41_markov
    from flliper.srt.models.deepseek_v41_server import read_rounds_mib, wider_rounds_mib

    t, n = read_config(str(model_dir))["text_config"], int(talks or 1)
    draws = deepseek_v41_markov.mib(n, int(t.get("dspark_block_size", 0)), int(t.get("vocab_size", 0)))
    return {name: float(m) for name, m in ((DS41_ROUNDS_ITEM, wider_rounds_mib(t, n)), (DS41_READS_ITEM, read_rounds_mib(t)), (DS41_DRAWS_ITEM, draws), (DS41_TWOS_ITEM, deepseek_v41_dspark.twos_mib(n))) if m}


#: What such passes took beyond the price of the rows that ran (formhp_vram_rest.missed). Starts 86 to 90, 313 passes: 11 of the 126 that began a new pool above 4 096 rows, by 491 MiB at the most (10 387 rows: 111 of its pool, 380
#: beside it), none of the others. Who took the 380 is not known: the trace that is there to say it counted no page of an expandable segment. As soon as it has named them the item is to be split by owner.
#: ``took``: (up to so many rows, MiB) a pass took at the most, its pool and what stood beside it, in starts 85 to 194 (FORMHP-TOOK-PRICE, 1 209 passes). It follows the width, not the length of the conversation (2 989 rows of a
#: new one 1 840, 2 975 behind 109 000 tokens 1 844), and not a line: from 2 816 rows on (2 048 and the shortest range of 768) a pass runs in two ranges. A price below it is wrong whatever the passes of a run say
#: (formhp_chunk_fit.measured_price_bytes); a pass that takes more is the price of its width until the end of that run, and belongs in here.
#: WHOSE IT IS: this model's with llama.cpp's kernels (GGUF-TILES), nobody else's (:func:`ds41_pass_missed`). A lower bound by width, no figure of a card's size: what a pass holds are its rows, the ring of the experts it streams
#: and the kernels' buffers. It was seen on one machine. Where a pass takes less the price is too careful by that much; where it takes more the first one that does raises it, in that run and in the next starts.
DS41_GGUF_PASSES_TOOK = ((128, 671.0), (256, 919.0), (512, 923.0), (768, 1075.0), (1024, 1165.0), (2815, 1338.0), (3072, 1844.0), (3584, 1902.0), (4096, 1986.0))
#: ``streamed``: .. and where a pass streams EVERY cold expert, not those its rows ask for. From how many rows on it does the server learns as it runs (formhp_cold_stream.StreamAllPolicy): 2 816 to 3 264 in those starts, down to
#: 576 in start 83, whose passes these are
DS41_GGUF_STREAMED_TOOK = ((768, 1170.0), (1024, 1356.0), (1280, 1480.0), (1536, 1600.0), (4096, 2064.0))
DS41_GGUF_PASS_MISSED = {"from_rows": 4097, "mib": 491.0, "name": "a new pool above 4 096 rows, who takes it is open", "took": DS41_GGUF_PASSES_TOOK, "streamed": DS41_GGUF_STREAMED_TOOK}


#: .. and beside EXL3's experts of 2.5 bits (starts 53 to 72, 79, 81 and 82; from 2 816 rows on in two ranges; streamed ones from 2 033 rows on in starts 22 and 46 to 48, :data:`DS41_PASSES_SEEN`: a narrower one takes no more). What
#: stays free beside such a pass is measured, as it was
DS41_EXL3_TOOK = {"took": ((128, 927.0), (256, 939.0), (512, 1091.0), (768, 1182.0), (3072, 1480.0), (4096, 1638.0)), "streamed": ((2815, 2510.0), (3072, 2584.0), (4096, 3082.0))}


def ds41_pass_missed(passes: Tuple[Tuple[int, float], ...], beyond: Optional[Callable[[int], float]] = None) -> Dict[str, Any]:
    """.. for the kernels they were seen with. EXL3's: nobody has looked how they go over their booking, so what stays free beside them is measured; but what they take is no less known, and no price is under it. ``beyond`` = what
    another chain's call takes of the pass on top of that, MiB by its rows (:func:`_ds41_beyond`): 1 000 rows took 1 795 so and 1 986 took 1 958 (starts 73 to 77). {} = a chain nobody knows a figure of."""
    if passes is DS41_GGUF_PASSES_SEEN:
        return {"pass_missed": DS41_GGUF_PASS_MISSED}
    if passes is DS41_PASSES_SEEN:
        return {"passes_took": DS41_EXL3_TOOK}
    return {} if beyond is None else {"passes_took": {way: tuple((r, m + beyond(r)) for r, m in t) for way, t in DS41_EXL3_TOOK.items()}}


#: MiB a pass that works out a prompt's log probabilities took beyond the sizes below: what torch rounds its blocks up to, and the head's scratch. 1 001 of 1 088 rows took 382 beside the pass's pool, 142 without them (starts 92, 93)
DS41_ASKED_MISFIT_MIB = 150.0


def ds41_all_rows(model_dir: str) -> Dict[str, Any]:
    """{"all_rows": what a prompt pass takes more where a request asks for log probabilities}, by the sizes of what is made then (models/deepseek_v41._rows and layers/logits_processor): the residual streams of EVERY row in fp32 through
    the upper blocks, which otherwise see the rows the last token depends on; the last block's rows and their copy for the head; the logits of a portion, those that are asked for, and their softmax. Against the starts: 4 097 rows took
    2 710 MiB at the most, 1 986 of them without it. {} = there is no such checkpoint."""
    from flliper.srt.environ import envs
    from flliper.srt.formhp_model_geometry import read_config

    try:
        t = read_config(str(model_dir))["text_config"]
        hidden, streams, vocab = int(t["hidden_size"]), int(t["hc_mult"]), int(t["vocab_size"])
        portion = 3 * 4 * vocab
        chunked = bool(envs.FLLIPER_ENABLE_LOGITS_PROCESSER_CHUNK.get())
        return {"all_rows": {"row_bytes": 4 * hidden * (streams + 2) + (0 if chunked else portion),
                             "mib": (portion * int(envs.FLLIPER_LOGITS_PROCESSER_CHUNK_SIZE.get()) / 2.0**20 if chunked else 0.0) + DS41_ASKED_MISFIT_MIB}}
    except Exception as exc:  # noqa: BLE001 -- a tool, a test
        logger.warning("what log probabilities take of a prompt pass is not known for %s (%s: %s)", model_dir, type(exc).__name__, exc)
        return {}


def _ds41_beyond(model_dir: str) -> Callable[[int], float]:
    """MiB a call of llama.cpp's older chain takes out of a pass of so many rows, and the first call of a type beside it."""
    from flliper.srt import formhp_model_geometry as fmg
    from flliper.srt.expfmt.formats import gguf as gg
    from flliper.srt.layers.moe.formhp_exchange import DEFAULT_PREFILL_SUB_CHUNK_ROWS as sub

    g = fmg.from_checkpoint(model_dir)
    h, i, k = int(g.hidden), int(g.moe_intermediate), int(g.top_k)
    return lambda r: (gg.old_transient_bytes(min(r, sub), h, i, k) + gg.first_call_bytes(min(r, sub), h, k)) / 2.0 ** 20


def ds41_took(model_dir: str, passes: Tuple[Tuple[int, float], ...]) -> Dict[str, Any]:
    """:func:`ds41_pass_missed` of this start's kernels, whose passes are ``passes`` (:func:`ds41_passes`)."""
    try:
        return ds41_pass_missed(passes, None if passes is DS41_GGUF_PASSES_SEEN or passes is DS41_PASSES_SEEN else _ds41_beyond(model_dir))
    except Exception as exc:  # noqa: BLE001 -- a tool, a test: the prices as they were
        logger.warning("FORMHP-TOOK-PRICE what passes of these kernels took is not known (%s: %s)", type(exc).__name__, exc)
        return {}


def ds41_passes(model_dir: str) -> Tuple[Tuple[int, float], ...]:
    """:data:`DS41_PASSES_SEEN` as passes of this start may take: the EXL3 kernels that ran in them work in buffers of their own, which the plan books apart; llama.cpp's take theirs out of the pass, for as many rows as
    one call gets, by the sizes of the model in ``model_dir`` (this is asked before the start's geometry stands): as much as the older chain does, which runs where the fused one's self-test has not passed, and the first call
    of a type. For the types of UD-IQ1_S passes have been seen (:data:`DS41_GGUF_PASSES_SEEN`), and every chain has to do with GGUF-TILES' room there (``gguf.prompt_call_bytes``). What a decode does not need of it is the
    experts' (formhp_lend_rows)."""
    try:
        from flliper.srt import formhp_expert_format as ef

        if ef.current().name != "gguf":
            return DS41_PASSES_SEEN
        from flliper.srt.expfmt.formats import gguf as gg

        if gg.tiles_everywhere():
            return DS41_GGUF_PASSES_SEEN
        beyond = _ds41_beyond(model_dir)
        return tuple((r, m + beyond(r)) for r, m in DS41_PASSES_SEEN)
    except Exception as exc:  # noqa: BLE001 -- no format yet (a tool): as measured
        logger.warning("FORMHP-PASS-PRICE the experts' own part of a pass is not known (%s: %s)", type(exc).__name__, exc)
        return DS41_PASSES_SEEN


#: MiB of the host card's standing places for a prompt's unpacked weights (models/deepseek_v41_server._Trunk.scratch: 1 280 x 32 768 and 8 x 4 096 x 1 024 in fp16) and the bundles' buffers
DS41_WORK_MIB = 80 + 64 + 2
#: an item of the host card's runtime post: what the text model's plain tensors take beyond the checkpoint's bytes because they stand in 32 bits
DS41_WIDE_ITEM = "small tensors in 32 bits, beyond the checkpoint's bytes"
#: .. and one: what stands there beside the weights from the start on
DS41_BESIDE_ITEM = "beside the weights: a round's buffers, cuBLAS's memory, tables"
_DS41_WIDE: Dict[Tuple[str, str], Optional[float]] = {}


def ds41_wide_mib(model_dir: str) -> Optional[float]:
    """MiB of :data:`DS41_WIDE_ITEM` in this start, by the list the loader takes the weights' place by (``deepseek_v41_server.weights_of``), asked once a process; None = there is no such checkpoint."""
    from flliper.srt.models import deepseek_v41_server, deepseek_v41_small

    at = (str(model_dir), str(os.environ.get(deepseek_v41_small.ENV_HALVES, "")))
    if at not in _DS41_WIDE:
        try:
            more = [stands - size for _name, _n, _dtype, size, stands in deepseek_v41_server.weights_of(str(model_dir))]
            _DS41_WIDE[at] = sum(more) / 2.0**20 if more else None
        except Exception as exc:  # noqa: BLE001 -- a tool, a test: the runtime's post as it was
            logger.warning("%s: not read from the headers of %s (%s: %s)", DS41_WIDE_ITEM, model_dir, type(exc).__name__, exc)
            _DS41_WIDE[at] = None
    return _DS41_WIDE[at]


def ds41_standing_items(model_dir: str) -> Dict[str, float]:
    """{item: MiB} of the main card's runtime post that stand there from the start on. With them the post is the sum of its items (:func:`_measure_posts_ds41`): the 361 MiB an older start with another model had without a name are
    these, and the memory torch's blocks took beyond the weights. {} where the checkpoint cannot be read."""
    from flliper.srt.formhp_model_geometry import read_config
    from flliper.srt.models import deepseek_v41_server

    wide = ds41_wide_mib(model_dir)
    return {} if wide is None else {DS41_WIDE_ITEM: wide, DS41_BESIDE_ITEM: deepseek_v41_server.beside_mib(read_config(model_dir)["text_config"])}


#: what a partner card holds beside its experts, by the self-tests and the inventory of the boots of 27.12. (a 3080 with 1 556 expert-layers: init 715, load
#: 17 247, pools 17 267, capture 18 603 MiB used, at most 19 873 beside a prompt). Not in it: the prefill graph pieces (237 MiB; the start leaves them out, no window of a model
#: with experts in RAM ran one) and the staging of a prompt's cold experts (it lies in lent rows, FORMHP-PARTNER-LEND; a start whose
#: cards lent none stood 241 MiB over these posts on a 3080 and 265 on a V100, far into the near-OOM line). The dispatch post is booked on its own. A V100 held 334 MiB
#: less, and 312 less than that since the buffers of its layer calls share one piece of memory (``FLLIPER_FORMHP_PEER_SIDE_MIB=v100:-640``)
DS41_PEER_RUNTIME_ITEMS_MIB = (
    ("peer context + driver (before the load)", 715.0, "init"),
    ("peer idle non-expert after the load (torch, pools)", 75.0, "load"),
    ("peer capture (graphs, exchange region less the dispatch post)", 911.0, "capture"),          # (901 with rounds of eight widths; two more, of 20 and 24 rows, are 4.75 MiB each on a 3080)
    ("peer serve growth (prefill sub-chunk transient)", 150.0, "serve"),
)
#: a partner card's item for the rounds that read a prompt (models/deepseek_v41_server.read_peer_mib): worked out from their rows, until its line FORMHP-PEERGRAPH-POOL has said what they take
DS41_PEER_READS_ITEM = "peer capture of the rounds that read a prompt"


def ds41_peer_items() -> Tuple[Tuple[str, float, str], ...]:
    """:data:`DS41_PEER_RUNTIME_ITEMS_MIB` of this start, a partner card each. (What a V100 takes more a recording is a post of that card alone, by their number: formhp_plan.v100_rank_graph_extra_mib.)"""
    from flliper.srt.models.deepseek_v41_server import read_peer_mib

    mib = read_peer_mib()
    return DS41_PEER_RUNTIME_ITEMS_MIB + (((DS41_PEER_READS_ITEM, mib, "capture"),) if mib else ())


ML5_POOL_PASS_PEAKS = (
    (4096, 2574, 66, "boot e4e2e99101 20.12. 11:23Z: 4096 rows, kept pool 1984 + outside 590"),
    (8192, 3522, 78, "boot a2503b696b: 7790 rows at context 189585, kept pool 3522 (before: boot 71b34335fc, 8192 rows at context 411566, fresh pool 3246)"),
    (12288, 3650, 1, "boot 105d88e0f8 21.12. 14:57Z: 12288 rows, pool 3024 + outside 626"),
    (16384, 4954, 1, "boot 105d88e0f8 21.12. 12:36Z: 16384 rows, pool 4062 + outside 892"),
)
#: the 422B (EXL3): (rows, MiB) of passes that streamed every cold expert and began a pool of their own, the prompt's keys and values apart (the log's FORMHP-PASS-PRICE): the dearest of their widths in the starts nacht67
#: to nacht79 (27. and 28.12.), no range of them longer than 4 096 rows. formhp_pass_price's line until a start has its own: in nacht78 and 79 the first such pass of a start was priced by the routed ones before it (972 MiB at
#: 3 500 rows) at 1 657 MiB with the prompt's cells, held 2 458, and 91 and 109 MiB were left on the card
ML5_EXL3_PASSES_SEEN = ((1502, 1276.0), (2168, 1641.0), (2502, 1733.0), (3500, 1829.0), (4000, 1855.0), (5883, 2145.0), (6000, 2385.0), (8192, 2462.0), (11112, 2659.0), (14584, 3011.0))
#: .. and the most a pass of up to so many rows took, its pool and what stood beside it (formhp_chunk_fit.measured_price_bytes; FORMHP-TOOK-PRICE, 496 passes of seven starts). ``took``: it streams the cold experts its rows ask
#: for; ``streamed``: it streams them all, which the server decides by its own windows, from 1 088 to 6 144 rows on so far. :data:`ML5_EXL3_PASSES_SEEN` is a ceiling for the first kind and no floor.
#: * From 2 816 rows on (2 048 and the shortest range of 768) a pass runs in two ranges. Those of the first kind are too few to say what they take (six, 1 080 at the most): they cost what the others do.
#: * Two earlier starts had one pass each beyond this table: 4 000 rows, booked at 1 145 and 1 171 by narrower ones, took 2 588 and 2 586. Why is open, none has since. ``pass_over_mib`` stays free beside every pass and covers it.
#: * All of it without the prompt's keys and values, which are booked by its length: up to 512 rows had 125 to 173 MiB of them in the dearest passes (121 rows behind 20 010 tokens took 908 with 125, 171 behind 75 012 took 967
#:   with 173, 449 behind 20 138 took 1 086 with 128). Of 319 passes of seven starts below 1 024 rows ten could not be told apart, none of them near these.
#: * Up to 128 rows take no more behind 250 000 tokens, up to 512 behind 62 000. 1 239 to 4 039 rows behind 100 000 took 1 933 at the most beside the
#:   prompt's keys and values, less than the table has: those are booked by its length (formhp_kvstream.arena_admit). Nobody has seen 1 000 rows or more behind more than that.
ML5_EXL3_PASSES_TOOK = {"took": ((128, 783.0), (256, 794.0), (512, 958.0), (2815, 1277.0), (4096, 2102.0)), "streamed": ((1536, 1454.0), (2304, 1788.0), (2815, 1988.0), (4096, 2102.0))}
#: nemochonk-1219 (p6): the pass pool's MiB a row this model is priced at until the boot measured a pass of its own
#: (``formhp_pfpool.seed_pool_mib_per_row``; the Qwen boots' seed is 0.9, just above their measured 0.69-0.89). MEASURED, device 19.12.
#: (boot_prefill3_283d95c1cd_1219_233627.D.log): 124 x "FORMHP-PFPOOL PASS ... mib_per_row=" 0.2575-0.3229 (median 0.2897) at
#: 1406-4096 rows, the fresh-pool peak with everything outside the pool "WIDEN-PEAK ... learned_max=" at most 0.3147 -- the seed stands just
#: above the largest, as Qwen's does. With 0.9 the first passes of a boot booked 1313-2005 MiB for 1459-2109 rows that took 434-616.
ML5_POOL_SEED_MIB_PER_ROW = 0.33
#: nemochonk-1219 (p8): the per-row floor of CHUNK-FIT's small-chunk price for this model (``formhp_chunk_fit.small_floor_mib_per_row``; the
#: Qwen boots' constant is 0.40, under their measured 0.56-0.57). The floor prices every chunk of <= 4096 rows until this boot's passes are
#: measured -- under the K/V ladder the FIRST such price sizes the chunk room of the whole prefill, without a ladder it is the first hold against the
#: plan's pass post. One number, at or above BOTH measured anchors of 20.12.: WITH a cold stream "source=measured 2596 MiB at 4081 rows"
#: (launcher_boot_ncl11.D.log) -> 1.25 x 0.30 x 4081 + 256 + ring 816 = 2602 MiB (0.40 gave 3112); WITHOUT one "measured 1486 MiB at 3909-4095 rows",
#: 578 at 1367 (posten_boot_5102647000.D.log) -> 1792 MiB at 4096 rows, 768 at 1367 (the ring is no longer priced where nothing can stream:
#: ``formhp_chunk_fit.stream_cap_bytes``). The tensor demand itself measures 0.22-0.26 MiB/row; 0.30 carries what a streamed pass takes beyond its ring.
ML5_POOL_SMALL_FLOOR_MIB_PER_ROW = 0.30
def ml5_exl3_buffers_mib() -> Dict[str, int]:
    """Mistral Large 5 with EXL3 weights: what its work buffers take that ``exl3_cuda.host_work_buffers_plan_mib`` has other sizes for. The unpack scratch is as large as the model lets it be, the four projections' one
    launch has slabs of its own (3.8 MiB) in place of the bundles', and there is no n-gram table."""
    from flliper.srt.models.ml5_exl3 import UNPACK_MIB

    return {"unpack": int(UNPACK_MIB), "bundle": 4, "ple": 0}


#: main-1224: the most a wide pass took over its booking (``formhp_vram_rest.pass_over_mib``), MiB. The 95B: one pass of 334 in three starts of 24.12.2026, 60 over (8 192 rows). The 422B: 587, the first
#: wide pass of text behind the warm-up (4 095 rows: 4 714 MiB; priced by the 3 675 rows before it, whose cold experts were fewer, 3 871 and 256 beside it); behind it the most was 109, a prompt's second pass.
ML5_PASS_OVER_MIB = 60.0
EXL3_PASS_OVER_MIB = 587.0

#: qwen-1229 (FORMHP-PRICE-LEAST, formhp_chunk_fit.least_price_bytes): what passes of up to 4 096 rows took at the most, (up to so many rows, MiB) .., rising: the pool they made and what stood beside it, a conversation's keys and
#: values apart (they are priced by its length). No price of such a pass lies further under it than what stays free for one that misses its price (``pass_over_mib``). As the lines FORMHP-TOOK-PRICE and FORMHP-PFPOOL PASS say it:
#: Qwen3.8-Flash-Next, 11 499 passes of 28 starts, conversations of up to a million tokens (starts of four states of the code that are refused by now are left out). It follows the width and the experts a pass streams, not the
#: length. Mistral Large 5 with MXFP4 experts, 2 580 passes of 16 starts, none of which streamed an expert from host RAM: one that does takes more, and its price says so -- this is no more than the least.
#: ``beside``: .. and what one took beside a pool it found, over the 256 MiB that are booked there for the exchange (5 408 passes). The Qwen's never went over what is booked for them by more than 11 MiB (10 800): it needs none.
#: A pass that takes more than its price is the least of its width in the next starts (the last boots' table), and belongs in here. Models without a table keep their prices.
QWEN_PASSES_LEAST = {"took": ((128, 550.0), (256, 830.0), (512, 923.0), (1024, 1178.0), (1280, 1208.0), (1536, 1338.0), (2304, 1568.0), (2560, 1712.0), (2816, 1754.0), (3072, 1932.0), (4096, 2636.0))}
ML5_PASSES_LEAST = {"took": ((128, 150.0), (256, 345.0), (512, 436.0), (768, 502.0), (2048, 620.0), (2816, 718.0), (4096, 1064.0)), "beside": ((3072, 10.0), (4096, 92.0), (6144, 454.0), (8192, 618.0))}


def passes_least(model_dir: Optional[str]) -> Optional[Mapping[str, Tuple[Tuple[int, float], ...]]]:
    """The table of the model that starts; None = nobody has looked at its passes, or they have a table that IS their price (DeepSeek-V4.1)."""
    from flliper.srt import formhp_model_switches as _fms

    return {_fms.QWEN: QWEN_PASSES_LEAST, _fms.ML5: ML5_PASSES_LEAST}.get(_fms.family_of(model_dir) if model_dir else None)

#: nemochonk-1219 (q9, measurement line experten): the PEER card's runtime post of this model, MEASURED, by
#: item and ledger phase (MiB a 3080 with 191 expert rows). The plan's lump ``peer_runtime_gib`` (formhp_plan.peer_runtime_measured_mib) is a Qwen
#: measurement: "formb16/18 peer idle non-expert 1319 MiB - exchange region + computed sub-chunk transient 489 MiB + cold ring 612 MiB + measured plan
#: gap 283 MiB + decode graph ladder 128 MiB ..." = 2.745 GiB. On Mistral Large 5 with the load path of e3 (the per-expert repack leaves no stack blocks:
#: "reserved_gib=16.758 cached_free_gib=0.094" against the operation's "17.623 / 0.959") the cards hold far less -- device 20.12., self-test of the peers:
#:   run A' (f6f5d97a66: e3, buffer row + continuous exchange, pool 147456, no ladder), ranks 1 = 2:
#:     init used=715 | load booked=18505 used=17853 | pools used=17873 | capture booked=18977 used=19041 (+64) | serve booked=20078 used=19089;
#:     free at the end of the whole run 1331 / 1333 MiB (used 19149), max_reserved_mib 17766
#:   ncl12 (87ef483d36: the joint tree, K/V ladder armed, 253k prompt), rank 1 (191 rows filled):
#:     init used=765 | load used=17903 | pools used=17961 | capture used=18929 | serve booked=20078 used=19021; free at the end 1459 MiB
#: -> ~930-1060 MiB a card booked and never taken (no cold ring on a peer: "FORMHP-ARENA-RING none ... this peer writes no ring"; the sub-chunk
#: transient measures ~100 MiB), while the capture phase stood OVER its booking (+64) and the 715-765 MiB of the init phase were in no post.
#: Each item is the larger of the two boots' growth over the phase before it (experts: 191 x 89.25 = 17046.75 MiB); the load item carries the self-test's
#: tolerance (64) once; the capture item is less the dispatch post (184 MiB, booked on its own: the exchange region lands with the capture).
#: Rule: booked >= used in EVERY phase, no reserve on top. Only together with e3 (a tree whose load leaves the stack blocks needs the old post).
#: The value follows the next boot "e3 + buffer row + exchange on the operating candidate" (line experten delivers its self-test lines).
ML5_POOL_PEER_RUNTIME_ITEMS_MIB = (
    ("peer context + driver (before the load)", 765.0, "init"),
    ("peer idle non-expert after the load (torch, pools)", 213.0, "load"),
    ("peer capture (graphs, exchange region less the dispatch post)", 984.0, "capture"),
    ("peer serve growth (prefill sub-chunk transient)", 128.0, "serve"),
)

#: nemochonk-1221 (k40):
#: the host's
#: boot phases post by post against the driver, boot of 53b724747d 21.12. (FORMHP-VRAMLEDGER SELFTEST rank=0, PDFLIP-TAG-POOL occupancy,
#: FORMHP-STATECACHE born, FORMHP-TRANSPORT, FORMHP-MTP-RING) against the BF16 operating boot 057e550b1c:
#:   load        +130: torch allocated +103 beyond dense 3508 + head 792 + experts 15816 (BF16 +24) -- of it the MXFP8 boot selftest's GEMM
#:               workspaces (below); the weights tag pool's inactive blocks 157 MiB (BF16 133: "inactive_gib is what empty_cache cannot reach
#:               here"); outside torch +16 (BF16 +0: the b12x / cuBLASLt / act-quant modules) -- the last two the VRAM ledger now MEASURES and
#:               books at the boot (formhp_vram_ledger.TAGPOOL_ITEM / OUTSIDE_ITEM; the store hands them to the next plan); the exchange region
#:               (80) and the cxxloop recordings (8) booked at 'load' land after the pools (TRANSPORT, CXXLOOP) and hid them
#:   load-draft  the weights pool's inactive +128 (0.28 GiB): measured as above; the MTP ring (288.8 MiB) booked here lands after the pools
#:   pools       the stream's H5a miss stamps 16 MiB (now in the K/V cell), the state cache's mapping 390.0 MiB for 384.0 of runs and outside
#:               torch +18 beyond it (measured as above), allocator cache +40, torch allocated +19 beyond the posts (the allocator snapshots of
#:               FLLIPER_LOAD_MEMSNAP_DIR name the last two and the +54 of the load before they are booked by name)
#: The MXFP8 boot selftest (models.mistral_large_5._mx_selftest) runs the GEMMs of the serve path once at the load; what it leaves on the card
#: for the whole run is booked HERE -- k41: the last boot's MEASURED reading from the VRAM ledger's store (formhp_vram_ledger.SELFTEST_WS_STORE_KEY,
#: one item), the libraries' own figures (two items) only while the store holds no reading measured under this boot's MXFP8 switches:
ML5_MX_GEMM_WS_ITEM = "MXFP8 GEMM workspace (flashinfer mm_mxfp8_workspace, process-wide)"
ML5_MX_BLAS_WS_ITEM = "cuBLAS + cuBLASLt workspaces of the boot stream (MXFP8 selftest: scaled_mm, float32 reference)"
ML5_MX_WS_MEASURED_ITEM = "MXFP8 boot selftest: the GEMM workspaces it leaves (measured at the last boot, VRAM ledger store)"
#: flashinfer 0.7.0 gemm/gemm_base.py:149 -- only when the module cannot be read (a CPU test without flashinfer)
_FLASHINFER_WS_FALLBACK_B = 40 * 1024 * 1024
#: nemochonk-1222 (v100; booking and recording left out as long as the self-test refuses them, named in the log): why a Mistral boot builds no
#: prefill graphs. What such a graph replays is the light rest of the body (norms, router, shared expert); both mixers, GDP and the sparse attention, are BREAKS of it
#: (models.mistral_large_5: ``mixer_break``) and run from Python as in the eager pass. Since c11 no bucket passes ("FORMHP-PFGRAPH selftest", c12: 64 rows
#: 45.5 against 45.2 ms eager, 128: 55.5 / 53.2, 512: 65.7 / 54.6; the older boots kept one to three of the seven): each boot booked 462 MiB of the host card for them,
#: recorded them in 5 s and dropped them all. The MiB are the experts' now. To go when a mixer runs INSIDE the graph (test_ml5_prefill_graphs_off_1222 holds the two together).
ML5_PREFILL_GRAPHS_OFF = ("both mixers run from Python inside this model's prefill graphs, no bucket of 64 to 512 rows gained in the self-test since c11 (64 rows 45.5 against 45.2 ms, "
                          "512 rows 65.7 against 54.6) -- not recorded, their 462 MiB are not booked and go to the experts (FLLIPER_FORMHP_PFGRAPH=1 records, books and tests them again)")
#: formhp-422b-1227: the same for the 422B, by its own figures. In six starts one width of the seven stayed, 512 rows:
#: 276 ms against 311 (the others 7 to 28 % slower than from Python), 830 MiB of the 5090 for it. In four starts' traffic 14 passes had 385 to 512 rows and about 1 000 more than 512; an expert more on the card
#: saves such a pass 0.30 ms, the 105 of these MiB some 32 ms. Reckoned, not measured
ML5_EXL3_PREFILL_GRAPHS_OFF = ("both mixers run from Python inside this model's prefill graphs; of its widths only 512 rows gained in the self-test (276 against 311 ms), seldom met, "
                               "for 830 MiB -- not recorded, not booked, the MiB go to the experts (FLLIPER_FORMHP_PFGRAPH=1 records, books and tests them again)")
#: the phase the named host items become real in on Mistral Large 5 (formhp_plan model profile "host_item_phases")
ML5_HOST_ITEM_PHASES = {
    "exchange region (host: push inbox, formhp-push-1026)": "capture",
    "C++ round engine recordings (cxxloop)": "capture",
    ML5_MX_GEMM_WS_ITEM: "load",
    ML5_MX_BLAS_WS_ITEM: "load",
    ML5_MX_WS_MEASURED_ITEM: "load",
}
#: nemochonk-1221 (k41):
#: (label, the
#: distributions tried in order) -- read off the installed distributions (importlib.metadata: the library is not imported, no card needed)
PLAN_LIBRARIES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("flashinfer", ("flashinfer-python", "flashinfer")),
    ("torch", ("torch",)),
    ("cuBLAS", ("nvidia-cublas", "nvidia-cublas-cu13", "nvidia-cublas-cu12")),
    ("triton", ("triton",)),
)
#: the plan note's mark (the window greps it in the device's boot log and in the dry plan's output)
PLAN_LIBRARY_MARK = "libraries the plan reads figures from (k41)"


def plan_library_versions() -> Dict[str, str]:
    """nemochonk-1221 (k41): {label: version} of :data:`PLAN_LIBRARIES` in THIS process's environment ('-' = not installed), plus the CUDA build
    torch names (``torch.version.cuda``). k41b: torch by its OWN build identity -- ``torch.__version__`` and the first 9 of ``torch.version.git_version``
    (the production image's wheel carries '2.11.0' in its distribution metadata, the build box's '2.11.0+cu130': the same build 70d99e998, which the
    metadata would have named as a difference)."""
    import importlib.metadata as _md

    out: Dict[str, str] = {}
    for label, dists in PLAN_LIBRARIES:
        ver = "-"
        if label == "torch":
            ver = f"{torch.__version__}@{str(getattr(torch.version, 'git_version', '') or '-')[:9]}"
            out[label] = ver
            continue
        for d in dists:
            try:
                ver = str(_md.version(d))
                break
            except Exception:  # noqa: BLE001 -- not installed under this name: the next one
                continue
        out[label] = ver
    out["torch.cuda"] = str(getattr(torch.version, "cuda", None) or "-")
    return out


def plan_library_line(libs: Optional[Mapping[str, str]] = None) -> str:
    """nemochonk-1221 (k41): the plan note with the versions of :func:`plan_library_versions` -- ``<mark>: flashinfer=0.7.0 torch=2.11.0 ...``."""
    libs = plan_library_versions() if libs is None else libs
    return f"{PLAN_LIBRARY_MARK}: " + " ".join(f"{k}={v}" for k, v in dict(libs).items())


def mx_gemm_workspace_bytes() -> Tuple[int, str]:
    """(bytes, why) of flashinfer's MXFP8 GEMM workspace: ``mm_mxfp8`` takes ``_get_cache_buf("mm_mxfp8_workspace", DEFAULT_WORKSPACE_SIZE,
    device)`` at its first call -- one buffer for the process, kept (gemm_base.py of the image's flashinfer)."""
    try:
        from flashinfer.gemm import gemm_base as _gb

        return int(_gb.DEFAULT_WORKSPACE_SIZE), "flashinfer.gemm.gemm_base.DEFAULT_WORKSPACE_SIZE"
    except Exception as exc:  # noqa: BLE001 -- no flashinfer here (a CPU test): the image's figure
        return _FLASHINFER_WS_FALLBACK_B, f"flashinfer 0.7.0's DEFAULT_WORKSPACE_SIZE (module not readable: {type(exc).__name__})"


def blas_workspace_bytes(major: Optional[int] = None, minor: Optional[int] = None, env: Optional[Mapping[str, str]] = None) -> Tuple[int, str]:
    """(bytes, why) torch allocates for ONE (handle, stream) that runs a cuBLAS GEMM and a cuBLASLt GEMM -- torch 2.11
    aten/src/ATen/cuda/CublasHandlePool.cpp: ``parseChosenWorkspaceSize`` (CUBLAS_WORKSPACE_CONFIG ":SIZE:COUNT" KiB pairs; default ":4096:2:16:8",
    32 MiB only on sm90 exactly) + ``parseCUDABlasLtWorkspaceSize`` (CUBLASLT_WORKSPACE_SIZE KiB, default 1024; its own buffer unless
    TORCH_CUBLASLT_UNIFIED_WORKSPACE is set true, and then never above the cuBLAS one). ``major`` / ``minor``: the card (None = read it)."""
    import re as _re

    env = os.environ if env is None else env
    if major is None:
        try:
            import torch

            major, minor = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
        except Exception:  # noqa: BLE001 -- not readable: not sm90
            major, minor = 0, 0
    sm90 = int(major) == 9 and int(minor or 0) == 0
    cfg = str(env.get("CUBLAS_WORKSPACE_CONFIG", "") or "")
    pairs = _re.findall(r":([0-9]+):([0-9]+)", cfg)
    cublas = sum(int(s) * 1024 * int(c) for s, c in pairs) if pairs else (4096 * 8 * 1024 if sm90 else 4096 * 1024 * 2 + 16 * 1024 * 8)
    lt_env = str(env.get("CUBLASLT_WORKSPACE_SIZE", "") or "").strip()
    try:
        lt = int(lt_env) * 1024 if lt_env else 1024 * 1024
    except ValueError:
        lt = 1024 * 1024
    unified = str(env.get("TORCH_CUBLASLT_UNIFIED_WORKSPACE", "") or "").strip().lower() in ("1", "true", "yes", "on")
    total = cublas + (0 if unified else lt)
    return total, (f"cuBLAS {cublas / 2**20:.3f} MiB ({'CUBLAS_WORKSPACE_CONFIG' if pairs else 'torch default, ' + ('sm90' if sm90 else 'not sm90')})"
                   + (" + cuBLASLt shares it (TORCH_CUBLASLT_UNIFIED_WORKSPACE)" if unified else f" + cuBLASLt {lt / 2**20:.3f} MiB")
                   + " of the boot stream (torch 2.11 CublasHandlePool.cpp)")


def ml5_host_runtime_items(stored: Optional[Mapping[str, Any]] = None) -> Tuple[Dict[str, float], str]:
    """({name: MiB}, why) the Mistral Large 5 host holds beyond the measured runtime tables: with MXFP8 (FLLIPER_ML5_MXFP8) the GEMM workspaces the boot
    selftest leaves for the run. {} without MXFP8. The plan profile names them (``host_runtime_items``) and the runtime post carries their sum.
    nemochonk-1221 (k41): ``stored`` = the VRAM ledger store's selftest reading of this form (``formhp_vram_ledger.stored_selftest_workspace``) --
    measured under THIS boot's MXFP8 switches it is booked as ONE measured item; otherwise (none, other switches) the libraries' figures."""
    try:
        from flliper.srt.models import ml5_mxfp8 as _mx

        # mx3: four parts with their own switches -- the workspaces exist as soon as ONE part runs an MXFP8 GEMM on the host (the MTP head too)
        parts = getattr(_mx, "PARTS", None)
        mx = any(_mx.part_on(p) for p in parts) if parts else bool(_mx.on())
        parts_line = str(_mx.parts_line()) if hasattr(_mx, "parts_line") else ""
    except Exception:  # noqa: BLE001 -- the model module not importable: nothing of it is booked
        mx, parts_line = False, ""
    if not mx:
        return {}, "no MXFP8 part on (FLLIPER_ML5_MXFP8 / its part switches): no MXFP8 GEMM workspaces"
    st = dict(stored or {})
    if st and str(st.get("parts", "")) == parts_line:
        nb = int(st["bytes"])
        then, now = dict(st.get("libs") or {}), plan_library_versions()
        moved = [f"{k} {then.get(k, '-')} -> {now.get(k, '-')}" for k in sorted(set(then) | set(now)) if str(then.get(k, "-")) != str(now.get(k, "-"))]
        return ({ML5_MX_WS_MEASURED_ITEM: nb / 2**20},
                f"{ML5_MX_WS_MEASURED_ITEM} {nb / 2**20:.3f} MiB = {nb} B (the last boot's MXFP8 selftest under '{parts_line}', read from the VRAM "
                f"ledger's store -- the device and the dry plan book the same bytes)"
                + (f"; this process's libraries differ from the measuring boot's: {', '.join(moved)} -- named, the reading stands" if moved else ""))
    why = ("no selftest reading in the VRAM ledger's store" if not st else
           f"the store's selftest reading ran under '{st.get('parts', '')}', this boot under '{parts_line}'")
    bl, bl_why = blas_workspace_bytes()
    try:
        w8a8 = bool(_mx.any_act("e4m3"))
    except Exception:  # noqa: BLE001 -- an older module without the activation switch: every MXFP8 part was W8A8
        w8a8 = True
    if not w8a8:
        # nemochonk-1222 (v100 W8A16): no part quantises its activations -- no flashinfer MXFP8 GEMM runs, its workspace is never made
        return ({ML5_MX_BLAS_WS_ITEM: bl / 2**20},
                f"{why}: the libraries' figures -- {ML5_MX_BLAS_WS_ITEM} {bl / 2**20:.3f} MiB ({bl_why}); no {ML5_MX_GEMM_WS_ITEM} (every part "
                "W8A16: BF16 activations, no flashinfer MXFP8 GEMM)")
    ws, ws_why = mx_gemm_workspace_bytes()
    return ({ML5_MX_GEMM_WS_ITEM: ws / 2**20, ML5_MX_BLAS_WS_ITEM: bl / 2**20},
            f"{why}: the libraries' figures -- {ML5_MX_GEMM_WS_ITEM} {ws / 2**20:.3f} MiB ({ws_why}) + {ML5_MX_BLAS_WS_ITEM} {bl / 2**20:.3f} MiB ({bl_why})")


def _form_key_of(inputs: "BootInputs") -> str:
    """The VRAM ledger's form key of this boot (``formhp_vram_ledger.form_key``: the checkpoint's identity files, the cards' budgets, the seats) --
    ONE derivation for the ledger's plan (:func:`_vram_ledger_for`) and the profile's stored readings (:func:`_ml5_plan_profile`)."""
    from flliper.srt import formhp_boot_measure as _fbm
    from flliper.srt import formhp_vram_ledger as _fvl

    fp = _fbm.model_fingerprint(inputs.model_dir) if inputs.model_dir else ""
    seats = inputs.seats or (int(inputs.gdn.seats) if inputs.gdn is not None else None)
    return _fvl.form_key(fp, inputs.budgets_mib, seats)


def _stored_selftest_workspace_of(inputs: "BootInputs") -> Dict[str, Any]:
    """nemochonk-1221 (k41): the store's selftest reading of this boot's form -- {} when the VRAM ledger is off for this plan (it then books
    nothing measured), the plan brings its own posts, or the store holds none. Never raises (no reading = the libraries' figures)."""
    try:
        from flliper.srt import formhp_vram_ledger as _fvl

        on = inputs.vram_ledger
        if on is None:
            on = inputs.posts is None and _fvl.enabled()
        if not on:
            return {}
        return _fvl.stored_selftest_workspace(_form_key_of(inputs))
    except Exception:  # noqa: BLE001
        return {}


def _ml5_experts_exl3() -> bool:
    """True when this boot's routed experts are EXL3 rows (the 422B)."""
    try:
        from flliper.srt import formhp_expert_format as _ef

        return str(getattr(_ef.current(), "name", "")) == "exl3"
    except Exception:  # noqa: BLE001 -- no format yet: the 95B's profile
        return False


def _ml5_copy_ahead_gate() -> Tuple[bool, str]:
    """nemochonk-1219 (q3): can the cold stream's copy-ahead run for Mistral Large 5? The estimator's own class question
    (``formhp_copy_ahead.class_gate`` on the layer model the construction hands it) -- the SAME attribute the gate reads when the
    model is built, so the plan's 'copy-ahead slots' post follows the gate and heals with it. Device 19.12. / 20.12.: "FORMHP-COPYAHEAD
    estimate on: layers=28 routers=0", "GATE closed reason=no_router count=256 ... registered=28" (boot e9D, 13 cold slots a layer) and
    "FORMHP-COPYAHEAD SLOTS ON" in no Mistral log, while 306 MiB were booked for the pairs. Unreadable = open (booked, as before)."""
    try:
        from flliper.srt.layers.moe import formhp_copy_ahead as _fca
        from flliper.srt.models.mistral_large_5 import MistralLarge5TextModel

        return _fca.class_gate(MistralLarge5TextModel)
    except Exception as exc:  # noqa: BLE001 -- no answer: the slots stay booked
        return True, f"class not readable ({type(exc).__name__}): booked as before"


def _ml5_pool_checkpoint(model_dir: Optional[str]) -> bool:
    """True for a Mistral Large 5 checkpoint served on the pool path (``FLLIPER_ML5_STATE=pool``)."""
    try:
        if not model_dir:
            return False
        from flliper.srt.configs.mistral_large_5 import index_path, read_params, state_mode

        return read_params(model_dir) is not None and bool(index_path(model_dir)) and state_mode() == "pool"
    except Exception:  # noqa: BLE001 -- unreadable: no profile (the tables as measured)
        return False


def ml5_index_score_item() -> Tuple[str, int, str]:
    """nemochonk-1222 (v100 d1): (item name, MiB, why) of the prefill indexer's persistent score buffer the Mistral host makes at load
    (``kernels.ops.attention.dsa_index_score.index_score_buffer_plan``: the switches the model reads). MiB 0 = none booked, none made. The name
    is "" when the score module cannot be imported here; the model then cannot make the buffer either. Never raises."""
    try:
        from flliper.kernels.ops.attention import dsa_index_score as _dsi

        mib, why = _dsi.index_score_buffer_plan()
        return _dsi.INDEX_SCORE_ITEM, int(mib), str(why)
    except Exception as exc:  # noqa: BLE001
        return "", 0, f"the index score module is not importable here ({type(exc).__name__}): no buffer booked"


#: {(model_dir, parts line): ({text name: (N, K)}, {mtp name: (N, K)})} -- the meta build of the declared MXFP8 projections read once a
#: directory and set of switches (the parts line names the activations too)
_ML5_W16_TARGETS: Dict[Tuple[str, str], Tuple[Dict[str, Tuple[int, int]], Dict[str, Tuple[int, int]]]] = {}


def _ml5_config_of(model_dir: str):
    """The model configuration of a Mistral Large 5 checkpoint directory as the server builds it -- an EXL3 export's packed projections included."""
    from flliper.srt.configs.mistral_large_5 import MistralLarge5Config, mistral_large_5_config_dict, read_params

    params = read_params(model_dir)
    if params is None:
        raise ValueError(f"{model_dir}: no params.json of a Mistral Large 5 checkpoint")
    from flliper.srt.configs.mistral_large_5 import mtp_has_shortcut_norm

    d = mistral_large_5_config_dict(params)
    d["mtp_shortcut_norm"] = mtp_has_shortcut_norm(model_dir)
    if d["experts_format"] == "exl3":
        from flliper.srt.models.ml5_exl3 import dense_table

        d["exl3_dense_bits"] = dense_table(model_dir, MistralLarge5Config(**d))
    return MistralLarge5Config(**d)


def _ml5_w16_targets(model_dir: str):
    from flliper.srt.models import ml5_mxfp8 as _mx

    key = (str(model_dir), _mx.parts_line())
    got = _ML5_W16_TARGETS.get(key)
    if got is None:
        got = _ML5_W16_TARGETS[key] = _ml5_mx_targets(_ml5_config_of(model_dir))
    return got


def ml5_w16_scratch_item(model_dir: Optional[str]) -> Tuple[str, int, str]:
    """nemochonk-1222 (v100 W8A16; the prefill's scratch): (item name, MiB, why) of the
    unpack scratch the Mistral host makes at load (models.ml5_mxfp8.w16_scratch_bytes over the projections the text model DECLARES as
    MXFP8 but the head, built on meta: the same rule and the same shapes the card uses when it makes it). MiB 0 = none booked, none made.
    Never raises (unreadable: none booked, named)."""
    try:
        from flliper.srt.models import ml5_mxfp8 as _mx

        if not model_dir:
            return _mx.W16_SCRATCH_ITEM, 0, "no model directory: no scratch booked"
        text, _mtp = _ml5_w16_targets(model_dir)
        nb, why = _mx.w16_scratch_bytes([rk for name, rk in text.items() if name.rsplit(".", 1)[-1] != "lm_head"])
        return _mx.W16_SCRATCH_ITEM, int(nb) >> 20, str(why)
    except Exception as exc:  # noqa: BLE001
        return "", 0, f"the W8A16 scratch is not computable here ({type(exc).__name__}: {exc}): none booked"


def ml5_w16_sk_item(model_dir: Optional[str]) -> Tuple[str, int, str]:
    """nemochonk-1222 (v100 W8A16 decode GEMV): (item name, MiB, why) of the
    decode GEMV's split-K workspaces the Mistral host makes at load (kernels.ops.gemm.ml5_w8a16.sk_bytes over EVERY W8A16 projection the text
    model and the MTP head declare, built on meta -- the shapes and the rule the card uses: the selftest block for the text model, the MTP
    head's construction for its own). MiB 0 = none booked, none made. Never raises."""
    try:
        from flliper.kernels.ops.gemm import ml5_w8a16 as _w16
        from flliper.srt.models import ml5_mxfp8 as _mx

        if not model_dir:
            return _mx.W16_SK_ITEM, 0, "no model directory: no workspace booked"
        if not _mx.any_act("bf16") or _mx.decode_kernel() != "gemv":
            return _mx.W16_SK_ITEM, 0, f"no W8A16 decode GEMV (the decode kernel is {_mx.decode_kernel()}, activations {_mx.act_mode('qat')})"
        text, mtp = _ml5_w16_targets(model_dir)
        shapes = (list(text.values()) if _mx.act_mode("qat") == "bf16" else []) + (list(mtp.values()) if _mx.act_mode("mtp") == "bf16" else [])
        nb = int(_w16.sk_bytes(shapes))
        return _mx.W16_SK_ITEM, -(-nb // (1 << 20)), f"{nb} B in {len(_w16.sk_keys(shapes))} split-K keys (ml5_w8a16.sk_bytes)"
    except Exception as exc:  # noqa: BLE001
        return "", 0, f"the W8A16 GEMV workspaces are not computable here ({type(exc).__name__}: {exc}): none booked"


def _ml5_vocab_size(model_dir: Optional[str]) -> int:
    """nemochonk-1224: the vocabulary of the checkpoint (params.json); 0 = not readable, the plan takes the larger one it knows."""
    try:
        import json as _json

        with open(os.path.join(str(model_dir), "params.json")) as fh:
            return int(_json.load(fh)["vocab_size"])
    except Exception:  # noqa: BLE001
        return 0


def _ml5_plan_profile(inputs: "BootInputs") -> None:
    """nemochonk-1219 (q1): register the model plan profile of this boot BEFORE the VRAM ledger books the cards -- Mistral Large 5
    on the pool path gets its measured items, every other boot none (``formhp_plan.set_model_profile``)."""
    from flliper.srt import formhp_plan as _fp_prof

    if inputs.posts is None and _ml5_pool_checkpoint(inputs.model_dir):
        _ca_open, _ca_why = _ml5_copy_ahead_gate()
        _items = dict(ML5_POOL_POST_POOL_ITEMS_MIB)
        _sg_mib, _sg_how = _ml5_spec_graphs_of(inputs)   # nemochonk-1220 (v100 dfplan): the spec decode graphs measured for this drafter variant
        if _sg_mib is not None:
            if _ml5_experts_exl3():      # (the 95B's boots measured both orders of the fork inside its 359 MiB, c0971316be; the 422B's rows are wider and nobody has: it keeps the upper bound)
                _sg_mib, _sg_how = ml5_fork_graphs_mib(int(_sg_mib), _sg_how)
            _dl_mib, _dl_how = ml5_draft_list_mib(inputs)
            if _dl_mib > 0:
                _sg_mib, _sg_how = int(_sg_mib) + _dl_mib, f"{int(_sg_mib) + _dl_mib} MiB = {_sg_how} + {_dl_mib} MiB ({_dl_how})"
            _items["draft verify graph"] = int(_sg_mib)
        # nemochonk-1221 (k41): the MXFP8 selftest's workspaces as the last boot of this form MEASURED them (the store), else the libraries' figures
        _hri, _hri_why = ml5_host_runtime_items(_stored_selftest_workspace_of(inputs))
        _phases = dict(ML5_HOST_ITEM_PHASES)
        _sc_item, _sc_mib, _sc_why = ml5_index_score_item()
        if _sc_mib > 0:
            # nemochonk-1222 (v100 d1): the prefill indexer's persistent score buffer the boot's selftest block makes at load -- booked BEFORE the
            # pools are sized
            _hri = dict(_hri)
            _hri[_sc_item] = float(_sc_mib)
            _phases[_sc_item] = "load"
        _hri_why = f"{_hri_why}; {_sc_item}: {_sc_why}" if _sc_item else _hri_why
        _w16_item, _w16_mib, _w16_why = ml5_w16_scratch_item(inputs.model_dir)
        if _w16_mib > 0:
            # nemochonk-1222 (v100 W8A16): the prefill's unpack scratch the boot's MXFP8 selftest block makes at load -- booked BEFORE the
            # pools are sized
            _hri = dict(_hri)
            _hri[_w16_item] = float(_w16_mib)
            _phases[_w16_item] = "load"
        _hri_why = f"{_hri_why}; {_w16_item or 'W8A16 scratch'}: {_w16_why}"
        _sk_item, _sk_mib, _sk_why = ml5_w16_sk_item(inputs.model_dir)
        if _sk_mib > 0:
            # nemochonk-1222 (v100 W8A16): the decode GEMV's split-K workspaces, made at load (the host's selftest block, the MTP head)
            _hri = dict(_hri)
            _hri[_sk_item] = float(_sk_mib)
            _phases[_sk_item] = "load"
        _hri_why = f"{_hri_why}; {_sk_item or 'W8A16 GEMV workspaces'}: {_sk_why}"
        _rec_item, _rec_mib, _rec_why = ml5_recordings_item(getattr(inputs, "drafter", None))
        if _rec_mib > 0:
            _hri = dict(_hri)
            _hri[_rec_item] = float(_rec_mib)
            _phases[_rec_item] = "capture"          # as the engine's own item: made by the boot's warm rounds, behind the captures
        _hri_why = f"{_hri_why}; {_rec_why}"
        _fp_prof.set_model_profile({
            "post_pool_items": _items, "spec_graphs_how": _sg_how, "side_by_need": True, "pass_mib_at_4096": ML5_POOL_PASS_MIB_AT_4096,
            "pass_peaks": ML5_POOL_PASS_PEAKS,
            "prefill_graphs_off": ML5_EXL3_PREFILL_GRAPHS_OFF if _ml5_experts_exl3() else ML5_PREFILL_GRAPHS_OFF,
            "pass_saturates": _ml5_experts_exl3(),       # nemochonk-422b-1222: 8 MiB experts, half of them in RAM -- the pass's bytes are its distinct cold ones
            **({"passes_seen": ML5_EXL3_PASSES_SEEN, "passes_took": ML5_EXL3_PASSES_TOOK, "passes_seen_slots": 96, "exl3_buffers_mib": ml5_exl3_buffers_mib()} if _ml5_experts_exl3() else {}),
            "pool_seed_mib_per_row": ML5_POOL_SEED_MIB_PER_ROW, "copy_ahead": _ca_open, "copy_ahead_why": _ca_why,
            "small_floor_mib_per_row": ML5_POOL_SMALL_FLOOR_MIB_PER_ROW,
            "pass_over_mib": EXL3_PASS_OVER_MIB if _ml5_experts_exl3() else ML5_PASS_OVER_MIB,      # main-1224 (formhp_vram_rest)
            "peer_runtime_items": tuple(ML5_POOL_PEER_RUNTIME_ITEMS_MIB),
            # nemochonk-1221 (k40): the MXFP8 GEMM workspaces of the boot selftest (k41: measured, from the store); the phases the named host
            # items become real in; the MTP ring apart from the drafter's weights (its MiB noted when the construction adds it)
            "host_runtime_items": _hri, "host_runtime_items_why": _hri_why, "host_item_phases": _phases,
            "mtp_ring_phase": "capture",
            "vocab_size": _ml5_vocab_size(inputs.model_dir),   # nemochonk-1224: what the seats' penalty tables are as wide as (formhp_plan.penalty_tables_mib)
            "source": "Mistral Large 5 pool path, device boots 19.12. 23:44Z (9fc26facc9) and 23:36Z (283d95c1cd); k40 phases boot 21.12. "
                      "00:22:48Z (53b724747d)"})
    elif inputs.posts is None and _is_deepseek_v41(inputs.model_dir):
        _ds41_seen = ds41_passes(str(inputs.model_dir))
        _fp_prof.set_model_profile({"side_by_need": True, "pass_mib_at_4096": DS41_PASS_MIB_AT_4096, "pass_saturates": True, "copy_ahead": False,
                                    "passes_seen": _ds41_seen, **ds41_took(str(inputs.model_dir), _ds41_seen), **ds41_all_rows(str(inputs.model_dir)),
                                    "waits_each_round": True,      # (the next round's tokens are this one's: formhp_graph_window.tick_beside)
                                    "own_rounds": True,            # (models/deepseek_v41_ahead: the C++ engine records none of them, and no table counts what they have taken)
                                    "peer_runtime_items": ds41_peer_items(),
                                    "host_runtime_items": {**ds41_round_items(inputs.model_dir, inputs.talks), **ds41_standing_items(str(inputs.model_dir))},
                                    "host_item_phases": {DS41_ROUNDS_ITEM: "capture", DS41_READS_ITEM: "capture", DS41_DRAWS_ITEM: "pools", DS41_TWOS_ITEM: "capture"},
                                    "prefill_graphs_off": "a prompt pass of DeepSeek-V4.1 is not recorded (models/deepseek_v41_server)",
                                    "copy_ahead_why": "no router of this model is known to the estimator",
                                    "source": "DeepSeek-V4.1 Form B, device boot 26.12. 23:52Z"})
    else:
        _fp_prof.set_model_profile(None)
    _passes_least_of_boot(inputs)


def _passes_least_of_boot(inputs: "BootInputs") -> None:
    """qwen-1229 (FORMHP-PRICE-LEAST): what passes of this model have taken before, for the prices of this start. Never raises: without it they are what they were."""
    from flliper.srt import formhp_vram_rest as _rest

    table = None
    try:
        table = passes_least(inputs.model_dir) if inputs.posts is None else None
    except Exception as exc:  # noqa: BLE001 -- no figure is no reason to end a start
        logger.warning("FORMHP-PRICE-LEAST the model's passes are not known (%s: %s): prices as before", type(exc).__name__, exc)
    _rest.begin_with(table)
    if table:
        logger.info("FORMHP-PRICE-LEAST no prompt pass is priced further than %.0f MiB under what such passes took before: %s", _rest.carried_mib(),
                    "; ".join(f"{k} " + ", ".join(f"{m:.0f} MiB up to {r}" for r, m in v) + " rows" for k, v in table.items()))


def _pf2b_stage_path_of_boot(inputs: "BootInputs") -> None:
    """nemochonk-1220 (v100): tell the plan whether the boot's model has a PF2b stage path (``formhp_pf2b_gate.model_has_stage_path``) -- the V100 members
    book their PF2b stage post only then (``formhp_plan.v100_stage_mib``). Unknown = None (the booking of before). Never raises."""
    from flliper.srt import formhp_plan as _fp_st

    has: Optional[bool] = None
    try:
        if inputs.posts is None and inputs.model_dir:
            from flliper.srt import formhp_pf2b_gate as _gate

            has = _gate.model_has_stage_path(str(inputs.model_dir))
    except Exception:  # noqa: BLE001 -- unknown: booked as before
        has = None
    _fp_st.set_boot_pf2b_stage_path(has)
    if has is False:
        try:  # nemochonk-1222 (v100): named once, at the boot -- no prep bridging, no forced episodes (formhp_pf2b_gate.no_stage_path)
            from flliper.srt import formhp_pf2b_gate as _gate_ns

            _gate_ns.no_stage_path()
        except Exception:  # noqa: BLE001 -- an instrument
            pass


def _v100_one_start_of_boot(inputs: "BootInputs") -> None:
    """qwen-v100-1223: the card names of ``inputs.v100_one_start`` for the plan's booking (``formhp_plan.set_boot_v100_one_start``)."""
    from flliper.srt import formhp_plan as _fp_os

    names: Tuple[str, ...] = ()
    try:
        cards = tuple(inputs.card_names or ())
        names = tuple(cards[int(r)] for r in (inputs.v100_one_start or ()) if 0 <= int(r) < len(cards))
    except Exception:  # noqa: BLE001 -- a planner view that knows no cards: the price of before, never a plan lost
        names = ()
    _fp_os.set_boot_v100_one_start(names)


#: nemochonk-1219 (q1): the second solve's knowledge that the first one placed no cold expert (None = not known)
_SOLVE_CTX: Dict[str, Any] = {"cold_possible": None, "cold_max": None, "arena_ends": None}


def _ml5_mx_targets(cfg: Any) -> Tuple[Dict[str, Tuple[int, int]], Dict[str, Tuple[int, int]]]:
    """nemochonk-1220 (MXFP8): {parameter name: (rows, K)} of the projections the Mistral Large 5 model DECLARES as MXFP8 -- the text
    model and the MTP head built on meta (no memory), read off their ``_mx_rules``: the plan books exactly what the serving build
    materialises. Both empty when FLLIPER_ML5_MXFP8=0."""
    import torch

    from flliper.srt.models.mistral_large_5 import MistralLarge5MTPHead, MistralLarge5TextModel

    def collect(model: Any) -> Dict[str, Tuple[int, int]]:
        out: Dict[str, Tuple[int, int]] = {}
        for mod_name, mod in model.named_modules():
            for n in (mod.__dict__.get("_mx_rules") or {}):
                p = mod._parameters[n]
                out[(mod_name + "." if mod_name else "") + n] = (int(p.shape[0]), int(p.shape[1]))
        return out

    with torch.device("meta"):
        text = MistralLarge5TextModel(cfg, torch.bfloat16)
        head = MistralLarge5MTPHead(cfg, torch.bfloat16)
    return collect(text), collect(head)


def _mtp_exl3_bytes() -> int:
    """nemochonk-422b-1225: what the MTP head's experts take on the card when they come out of a file of their own (``FLLIPER_ML5_MTP_EXL3``); 0 = the checkpoint's. The plan booked 5.85 GiB for a head
    that took 4.3: 1.5 GiB of the 5090 held nothing, and as many experts more stood in the host's RAM."""
    path = str(os.environ.get("FLLIPER_ML5_MTP_EXL3", "") or "").strip()
    if not path:
        return 0
    size = int(os.path.getsize(path))
    try:                                                       # FORMHP-MTP-CACHE: a part of the file's experts on the card
        import json
        import struct

        from flliper.srt.formhp_mtp_cache import keep_of

        with open(path, "rb") as fh:
            names = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
        have = len({n.split(".")[1] for n in names if n.startswith("experts.")})
        return -(-size * keep_of(have) // have) if have else size
    except Exception:  # noqa: BLE001 -- the whole file is booked
        return size


def _is_deepseek_v41(model_dir: Optional[str]) -> bool:
    from flliper.srt.formhp_model_geometry import read_config

    cfg = read_config(model_dir) if model_dir else None
    return bool(cfg) and cfg.get("architectures") == ["DeepseekV41ForCausalLM"]


class OneConversation:
    """The launch arguments as the plan of a DeepSeek-V4.1 start reads them, whatever ``--max-running-requests`` says: one request, and as many tokens as one conversation may have. What a further conversation takes on the
    card comes when it does and goes with it (models/deepseek_v41_keep), out of the experts' room: nothing is booked for it. So the experts are placed as for one, one alone is as fast and takes as much memory as with
    one request slot, and what earlier starts have measured (their keys name the slots) stays valid. The one thing that stands from the start on is what rounds wider than one conversation's take, and the plan has an
    item for that (:func:`ds41_round_items`)."""

    def __init__(self, sa: Any):
        self._sa = sa
        self.max_running_requests, self.talks = 1, int(sa.max_running_requests)
        most, one = getattr(sa, "max_total_tokens", None), getattr(sa, "context_length", None)
        self.max_total_tokens = min(int(most), int(one)) if most and one else most

    def __getattr__(self, name: str) -> Any:
        return getattr(self._sa, name)


def planned(sa: Any, model_dir: Optional[str]) -> Any:
    """The launch arguments the plan is made from (:class:`OneConversation`; every other model: as they are)."""
    return OneConversation(sa) if int(getattr(sa, "max_running_requests", None) or 1) > 1 and _is_deepseek_v41(model_dir) else sa


def _measure_posts_ds41(posts: FormHPPosts, model_dir: str) -> Tuple[FormHPPosts, str]:
    """The host posts of a DeepSeek-V4.1 checkpoint in EXL3, read from the shard headers: the text model without its routed experts stays packed on the
    card, the embedding stands in host RAM; no drafter and no tower are loaded. The conversation's rows are the model's own (models/deepseek_v41.V41State:
    512 values of 4 bits with their scales + a key of 128 in fp8 per row, one row per ``ratio`` tokens and source block). The runtime lumps stay the measured Form B posts."""
    from flliper.srt.formhp_loader_plan import read_tensor_table
    from flliper.srt.formhp_model_geometry import read_config
    from flliper.srt.model_loader.exl3_dense import is_routed_expert

    gib = 1024.0**3
    dense = head = embed = 0
    from flliper.srt.models import deepseek_v41_draft_experts as draft_experts
    from flliper.srt.models.deepseek_v41_server import drafts, read_widths, widest

    t = read_config(model_dir)["text_config"]
    draft, standing = 0, draft_experts.chosen(t, model_dir)[0]
    from flliper.srt.models import deepseek_v41_engram_pack as engram_pack

    from_the_set, engram_sums = engram_pack.booked(model_dir)
    for name, nbytes, _shard in read_tensor_table(model_dir):
        nbytes = from_the_set.get(name, nbytes)
        if name.startswith("mtp."):
            draft += int(nbytes) if drafts() and draft_experts.stays(name, standing) else 0
            continue
        if is_routed_expert(name) or name.startswith(("vision.", "aligner.", "image_")):
            continue
        if name.startswith("embed."):
            embed += int(nbytes)
        elif name.startswith("head."):
            head += int(nbytes)
        else:
            dense += int(nbytes)
    dense += engram_sums
    draft += draft_experts.beside_bytes(t, standing) if draft else 0
    from flliper.srt.models.deepseek_v41 import row_bytes

    from flliper.srt.models import deepseek_v41_keep as keep

    per_row = row_bytes(int(t["head_dim"])) + int(t["index_head_dim"])
    from flliper.srt.mem_cache import host_lists

    lists = keep.LIST_BYTES if keep.on() and not host_lists.on() else 0
    kv = int(math.ceil(sum(per_row / int(t["compress_ratios"][s]) for s in t["kv_source_layer_ids"]))) + lists
    from flliper.srt.models.deepseek_v41_step import open_rows, standing_rows

    back, spare = (keep.BACK, keep.SPARE) if keep.on() else (0, 0)
    reads = max(read_widths(), default=0)
    ring, between, drafter = standing_rows(int(t["sliding_window"]), widest(), back, spare, reads)
    halves = 2 * sum(int(t["compress_ratios"][s]) - 1 for s in t["kv_source_layer_ids"])                  # (value and score of an open group's tokens)
    halves += 2 * sum(open_rows(widest(), reads) for s in t["kv_source_layer_ids"] if int(t["compress_ratios"][s]) > 1)         # (.. and as the rounds hold them)
    window = (int(t["num_hidden_layers"]) * (ring + between) + halves + (int(t["num_nextn_predict_layers"]) * drafter if drafts() else 0)) * int(t["head_dim"]) * 4
    window += sum(widest() // int(t["compress_ratios"][s]) + 1 for s in t["kv_source_layer_ids"]) * per_row              # (the tables' rows behind the context: deepseek_v41_step.Fixed)
    where = f"headers {model_dir}"
    from flliper.srt.models import deepseek_v41_few_rows as few_rows

    from flliper.srt.formhp_vram_ledger import DS41_TWO_SETS_MIB
    from flliper.srt.models.deepseek_v41_server import two_sets

    few, twice = few_rows.booked_mib(), DS41_TWO_SETS_MIB if two_sets() else 0
    repl = {"dense_gib": dense / gib + (DS41_WORK_MIB + few + twice) / 1024.0, "embed_head_gib": head / gib, "mtp_gib": draft / gib, "gdn_spec_state_gib": window / gib, "vision_gib": 0.0,
            "vision_transient_gib": 0.0, "kv_bytes_per_token": kv, "kv_mtp_extra_bytes_per_token": 0, "kv_ring_bytes": 0,
            "peer_runtime_gib": sum(m for _n, m, _ph in ds41_peer_items()) / 1024.0, "peer_cold_ring_gib": 0.0, "peer_zc_steps_gib": 0.0}
    srcs = {"dense_gib": ("geometry", f"DeepSeek-V4.1 text model without the routed experts, packed ({where}), {DS41_WORK_MIB} MiB for unpacked weights"
                          + (f" and {few} MiB for the workspace of ExLlamaV3's kernels for few rows ({few_rows.ENV})" if few else "") + (f", {twice} MiB for a second set of recorded rounds" if twice else "")),
            "embed_head_gib": ("geometry", f"head {head / gib:.3f} GiB packed; the embedding {embed / gib:.3f} GiB in {'a file (FLLIPER_DS41_EMBED_DIR)' if os.environ.get('FLLIPER_DS41_EMBED_DIR', '').strip() else 'host RAM'} ({where})"),
            "mtp_gib": ("geometry", f"the checkpoint's DSpark drafter with {sum(map(len, standing))} of its {t.get('dspark_n_routed_experts', 0) * len(standing)} experts ({draft_experts.ENV}), packed, on the host card ({where})" if draft
                        else "no drafter loaded"),
            "gdn_spec_state_gib": ("geometry", f"the raw K rows that stand on the card, fp32: {ring} a block for the rounds, {between} between two pieces of a prompt" + (f", {drafter} a stage of the drafter" if drafts() else "")),
            "peer_runtime_gib": ("measured", "DeepSeek-V4.1 partner cards: " + " + ".join(f"{n} {m:.0f} [{ph}]" for n, m, ph in ds41_peer_items())),
            "vision_gib": ("geometry", "no tower loaded"), "vision_transient_gib": ("geometry", "no tower loaded"),
            "kv_bytes_per_token": ("geometry", f"compressed rows + index keys of blocks {t['kv_source_layer_ids']}, 4 bit / fp8 ({kv - lists} B a token)" + (f", the prefix tree's list of their places ({lists} B)" if lists else ""))}
    from flliper.srt import formhp_plan as _fp

    own = {n: float(m) for n, m in dict(_fp.model_profile().get("host_runtime_items") or {}).items()}          # (the runtime post carries the sum of its named items: formhp_plan.host_runtime_items_gib)
    said = ", ".join(f"{m:.0f} MiB for {n}" for n, m in own.items())
    if DS41_BESIDE_ITEM in own:
        repl["host_runtime_gib"] = sum(_fp.host_runtime_items_gib(posts).values())
        srcs["host_runtime_gib"] = ("measured", f"the sum of its items ({said}); an older start with another model had {1024 * (posts.host_runtime_gib - repl['host_runtime_gib'] + sum(own.values()) / 1024):.0f} MiB more that nobody had named")
    elif own:
        repl["host_runtime_gib"] = float(posts.host_runtime_gib) + sum(own.values()) / 1024.0
        srcs["host_runtime_gib"] = ("measured", f"the Form B lump {posts.host_runtime_gib:.3f} GiB + {said}, by the pool the recordings held at 8 rows")
    note = f"measured Form B posts + DeepSeek-V4.1 read from {model_dir}: dense {dense / gib:.3f} GiB, head {head / gib:.3f} GiB, {kv} B a token"
    return dataclasses.replace(posts, source=posts.source + " + DeepSeek-V4.1 headers", **repl).with_sources(**srcs), note


def own_block_bytes(nbytes: int) -> int:
    """What a tensor of ``nbytes`` takes of the card when torch gives it a storage of its own: from 10 MiB on it asks the driver for whole granules of 2 MiB, and an end of up to 1 MiB is not split off, it stays in the block.
    A longer end is free for others, a smaller tensor shares its segment: those count as they are."""
    n, mib = int(nbytes), 1 << 20
    whole = -(-n // (2 * mib)) * 2 * mib
    return whole if n >= 10 * mib and whole - n <= mib else n


def _measure_posts_ml5(posts: FormHPPosts, model_dir: str, seats: Optional[int], drafter: str) -> Tuple[FormHPPosts, str]:
    """nemochonk-1219: the host posts of a Mistral Large 5 checkpoint (``consolidated.safetensors.index.json`` + ``params.json``), READ
    and COMPUTED instead of the Qwen seeds: the dense set and embedding + head as shipped (BF16, headers), the MTP head as shipped
    plus the drafter's own K/V rows, and the sequence state the model allocates once (GDP states, K/V + indexer rows of every request
    slot: ``models.mistral_large_5.host_state_bytes`` -- the function the allocation itself reads). The routed experts are the slots,
    the Pixtral tower and the QAT scales are not loaded. The runtime lumps (graph pools, allocator cache) stay the measured Form B
    posts. An unreadable checkpoint keeps the posts, named."""
    try:
        import json as _json

        from flliper.srt.configs.mistral_large_5 import (KIND_PARAM, KIND_VISION, QSCALE_SUFFIX, VISION_TOWER_PREFIXES,
                                                         index_path, is_mistral_large_5_params, map_checkpoint_name,
                                                         sublayer_index)
        from flliper.srt.formhp_loader_plan import _safetensors_header as _hdr
        from flliper.srt.formhp_loader_plan import _tensor_bytes as _tb

        with open(os.path.join(model_dir, "params.json")) as fh:
            params = _json.load(fh)
        if not is_mistral_large_5_params(params):
            return posts, posts.source
        cfg = _ml5_config_of(model_dir)
        from flliper.srt.model_loader.exl3_dense import is_routed_expert as _x3_routed
        from flliper.srt.models.ml5_exl3 import split_target as _x3_split

        exl3 = cfg.experts_format == "exl3"
        with open(index_path(model_dir)) as fh:
            weight_map = _json.load(fh)["weight_map"]
        index = sublayer_index(cfg.blocks)
        # nemochonk-1220 (MXFP8, scope 4): the projections the MODEL declares as
        # MXFP8 (built on meta here: the same declaration the serving build materialises) are booked at their card bytes (codes +
        # blocked scales), everything else as shipped; the token embedding off the card when the host keeps it in RAM
        mx_text, mx_mtp = _ml5_mx_targets(cfg)
        from flliper.srt.models.mistral_large_5 import embed_host_on as _ml5_embed_host_on
        from flliper.srt.models.ml5_mxfp8 import card_bytes as _mx_card_bytes
        from flliper.srt.configs.mistral_large_5 import map_mtp_name as _map_mtp

        emb_host = _ml5_embed_host_on()
        _mtp_x3 = _mtp_exl3_bytes()
        dense = heads = vision = 0
        mtp = _mtp_x3
        shipped_dense = shipped_heads = shipped_mtp = host_embed = ends = 0
        for shard in sorted(set(weight_map.values())):
            for name, meta in _hdr(os.path.join(model_dir, shard)).items():
                if name == "__metadata__" or name.endswith(QSCALE_SUFFIX):
                    continue
                nbytes = int(_tb(meta))
                if name.startswith("mtp_") and ".experts." in name and _mtp_x3 > 0:      # nemochonk-422b-1225: they come out of their own file (FLLIPER_ML5_MTP_EXL3)
                    shipped_mtp += nbytes
                    continue
                if name.startswith("mtp_"):
                    shipped_mtp += nbytes
                    try:
                        mt = _map_mtp(name)
                    except KeyError:
                        mt = None
                    if mt is not None and mt.kind == KIND_PARAM and mt.expert is None and mt.target in mx_mtp:
                        nbytes = _mx_card_bytes(*(int(v) for v in meta["shape"]))   # the header's shape, the model's rule
                    mtp += nbytes
                    continue
                # formhp-422b-1222: a packed projection's parts are booked as shipped (they stay packed on the card), under the projection's own target
                packed = _x3_split(name) if exl3 else None
                if packed is not None and (packed[1] is None or _x3_routed(name)):
                    continue                                   # the codebook marker / a routed expert (the slots)
                a = map_checkpoint_name(name if packed is None else packed[0], cfg.blocks, index)
                if a.kind == KIND_VISION and name.startswith(VISION_TOWER_PREFIXES):
                    vision += nbytes                           # the Pixtral tower as shipped: read, never resident (lease)
                if a.kind != KIND_PARAM or a.expert is not None:
                    continue                                   # vision (not loaded) / the routed experts (the slots)
                card = _mx_card_bytes(*(int(v) for v in meta["shape"])) if (packed is None and a.target in mx_text) else nbytes
                if packed is not None:
                    card = own_block_bytes(nbytes)             # each part of a packed projection keeps a storage of its own
                    ends += card - nbytes
                if a.target == "embed_tokens":
                    shipped_heads += nbytes
                    if emb_host:
                        host_embed += nbytes                   # pinned host RAM (models.mistral_large_5.HostTable), never on the card
                    else:
                        heads += card
                elif a.target == "lm_head":
                    shipped_heads += nbytes
                    heads += card
                else:
                    shipped_dense += nbytes
                    dense += card
    except (OSError, KeyError, ValueError, LoaderPlanError) as exc:
        return posts, f"{posts.source} (Mistral Large 5 checkpoint unreadable: {type(exc).__name__}: {exc} -- the seeds stay)"
    from flliper.srt import formhp_vram_ledger as _led
    from flliper.srt.models.mistral_large_5 import _spec_width, host_state_bytes

    _led.BLOCK_ENDS["booked_mib"] = ends / float(1 << 20)       # (the start measures all of them, and books what is not in here)
    gib = 1024.0**3
    is_mtp = str(drafter or "").startswith("mtp")
    try:
        spec_w = int(_spec_width())
    except Exception:  # noqa: BLE001 -- no server context: the launch words' chain
        spec_w = 4 if is_mtp else 0
    slots = int(seats or 1) + 1
    st = host_state_bytes(cfg, slots, spec_w, is_mtp)
    # The host's runtime lump is THIS model's, measured: boot 19.12. (2d19ddaee2, 139 host slots, no drafter loaded) NVML
    # 29 797 MiB at the high-water mark after a 14 042-token prefill + graph decode = experts 12 406 + dense + heads 9 533 + static state
    # 1 041 + the lumps this plan books (kv 208, runtime 2 958, allocator cache 1 044, prefill graph pool 462, ledger side posts 1 053)
    # + 1 062 MiB the Qwen lump does not hold (the 40-block decode capture pool). Under the MTP drafter the draft / verify graphs are
    # NOT measured yet: an estimate and a first-boot margin, named, until a boot with the drafter is read (ML5_MTP_GRAPH_SEED_MIB).
    runtime_mib = float(posts.host_runtime_gib) * 1024.0 + ML5_HOST_RUNTIME_EXTRA_MIB + (ML5_MTP_GRAPH_SEED_MIB if is_mtp else 0.0)
    from flliper.srt.configs.mistral_large_5 import state_mode as _ml5_state_mode_rt

    pool_runtime_cut = 0.0
    if _ml5_state_mode_rt() == "pool":
        # nemochonk-1219 (q1): the lump less what the pool path measurably does not hold (see ML5_POOL_POST_POOL_ITEMS_MIB)
        from flliper.srt import formhp_plan as _fp_items

        pool_runtime_cut = ML5_POOL_QWEN_UNNAMED_LUMP_MIB + sum(
            float(_fp_items.HOST_POST_POOL_ITEMS_MIB[k]) - float(v) for k, v in ML5_POOL_POST_POOL_ITEMS_MIB.items())
        runtime_mib -= pool_runtime_cut
    # nemochonk-1220 (v100 dfplan): the spec decode graphs MEASURED for this drafter variant (ML5_SPEC_GRAPHS_MEASURED, handed by the
    # boot's plan profile as its "draft verify graph" item) replace the 256 MiB the Form B lump names inside it -- the lump grows by the difference,
    # so the slot plan, the pool budget's post-pool reserve and the ledger's capture entry take the SAME MiB off the card (formhp-placeregress-1027 rule)
    from flliper.srt import formhp_plan as _fp_sg

    _sg_items = _fp_sg.model_profile().get("post_pool_items") or {}
    spec_graph_extra = 0.0
    if "draft verify graph" in _sg_items:
        spec_graph_extra = float(_sg_items["draft verify graph"]) - float(_fp_sg.HOST_POST_POOL_ITEMS_MIB["draft verify graph"])
        runtime_mib += spec_graph_extra
    # nemochonk-1221 (k40): the model's own named host items (the profile's "host_runtime_items": the MXFP8 GEMM workspaces the boot selftest
    # leaves) -- the lump carries their sum, so the named items (formhp_plan.host_runtime_items_gib) and the lump stay ONE sum, no unnamed rest
    k40_extra = float(sum(float(v) for v in dict(_fp_sg.model_profile().get("host_runtime_items") or {}).values()))
    runtime_mib += k40_extra
    # nemochonk-1219 (f2): the tower's post is READ like Qwen's (``_measure_posts``: "checkpoint visual.* headers") and its
    # encode transient COMPUTED for the largest image the tokenizer lets through. Neither is ever booked on a card for this
    # model: it builds no resident tower (``resident_tower_never``: BootInputs.vision_built is False) -- Form B LEASES the
    # tower per image request on rows of the host's own expert arena, the encode's work memory is checked against the card's
    # measured air before a byte moves (pdflip/vision_victim.encode_air_refusal).
    vt_gib, vt_why = 0.0, "no tower in the checkpoint, no encode transient"
    vc = getattr(cfg, "vision_config", None)
    if vision and vc is not None:
        from flliper.srt.pdflip.vision_rank_runner import pixtral_work_bytes

        side = int(vc.image_size) // int(vc.patch_size)
        vt_gib = pixtral_work_bytes(side * side, hidden=int(vc.hidden_size), intermediate=int(vc.intermediate_size),
                                    heads=int(vc.num_attention_heads), in_dim=int(vc.num_channels) * int(vc.patch_size) ** 2,
                                    out_hidden=int(vc.out_hidden_size), merge=int(vc.spatial_merge_size), max_side=side) / gib
        vt_why = (f"Pixtral forward of ONE image at the tokenizer's ceiling {int(vc.image_size)} px ({side * side} patches), "
                  "computed (pdflip/vision_rank_runner.pixtral_work_bytes); the lease checks the real image against the "
                  "card's air")
    # nemochonk-1221 (dvB, main): the draft head's 2-bit screen (speculative/formhp_mtp_draft_vocab) on the
    # host card when the drafter's subset head is MXFP8 (the head part on) and the screen is on: H / 4 + H / 16 bytes a subset row
    screen_b, screen_why = 0, "off"
    # .. The drafter shares the model's head, and behind a packed one it keeps the full head (formhp_mtp_draft_vocab.eligibility): there is no subset and no screen of it
    head_packed = "lm_head" in (getattr(cfg, "exl3_dense_bits", None) or {})
    if head_packed:
        screen_why = "none: the head is packed EXL3, the draft computes all of it"
    try:
        from flliper.srt.models import ml5_mxfp8 as _mxm
        from flliper.srt.speculative import formhp_mtp_draft_vocab as _dv

        if not head_packed and _dv.wanted() and _dv.screen_wanted() and _mxm.part_on("head"):
            _p, _kind, _pin, _meta = _dv.source(int(cfg.vocab_size), int(cfg.hidden_size), model_dir)
            n_ids = int(_dv.load_ids(_p, int(cfg.vocab_size), sha256=_pin).shape[0])
            screen_b = _dv.screen_bytes(n_ids, int(cfg.hidden_size))
            screen_why = f"{n_ids} subset rows x {screen_b // max(1, n_ids)} B ({_kind})"
    except Exception as exc:  # noqa: BLE001 -- the post without the screen, named
        screen_b, screen_why = 0, f"not booked ({type(exc).__name__}: {str(exc)[:80]})"
    repl = {"dense_gib": dense / gib, "embed_head_gib": heads / gib, "mtp_gib": (mtp + st["mtp_rows"] + screen_b) / gib,
            "gdn_spec_state_gib": st["static"] / gib, "host_runtime_gib": runtime_mib / 1024.0,
            "vision_gib": vision / gib, "vision_transient_gib": vt_gib}
    where = f"headers {model_dir}"
    from flliper.srt.models.ml5_mxfp8 import parts_line as _mx_parts_line

    # nemochonk-1221 (mx3): the four part switches as the plan read them -- the declaration built on meta follows them, so a part
    # switched off is booked as shipped (BF16)
    mx_how = (f"; MXFP8 (FLLIPER_ML5_MXFP8, {_mx_parts_line()}): {len(mx_text)} text + {len(mx_mtp)} MTP projections at codes + "
              "blocked scales (models.ml5_mxfp8.card_bytes, the model's own declaration built on meta), the rest as shipped"
              if (mx_text or mx_mtp) else f"; BF16 as shipped (FLLIPER_ML5_MXFP8 {_mx_parts_line()})")
    srcs = {
        "dense_gib": ("geometry", f"Mistral Large 5 text stack without the routed experts: {dense / gib:.3f} GiB on the card (shipped "
                                  f"{shipped_dense / gib:.3f} GiB){mx_how} ({where})"),
        "embed_head_gib": ("geometry", f"output {heads / gib:.3f} GiB on the card (tok_embeddings + output shipped {shipped_heads / gib:.3f} GiB)"
                                       + (f"; tok_embeddings {host_embed / gib:.3f} GiB in pinned host RAM (FLLIPER_ML5_EMBED_HOST, "
                                          "models.mistral_large_5.HostTable), not on the card" if emb_host else "; tok_embeddings on the card")
                                       + f"{mx_how} ({where})"),
        "mtp_gib": ("geometry", f"mtp_* {mtp / gib:.3f} GiB on the card (shipped {shipped_mtp / gib:.3f} GiB) + the drafter's K/V + indexer "
                                f"rows {st['mtp_rows'] / gib:.3f} GiB ({slots} slots x {st['ctx']} rows{mx_how}; {where}) + the draft "
                                f"head's 2-bit screen {screen_b / 2**20:.1f} MiB ({screen_why}; FLLIPER_ML5_DVOCAB_SCREEN)"),
        "host_runtime_gib": ("measured", f"Form B lump {float(posts.host_runtime_gib):.3f} GiB + {ML5_HOST_RUNTIME_EXTRA_MIB:.0f} MiB measured "
                                         "for Mistral Large 5 (nemochonk boot 19.12. 13:30Z: NVML 29797 MiB at the high-water mark, 139 slots)"
                                         + (f" - {pool_runtime_cut:.0f} MiB the pool path does not hold (attention workspaces 530 -> 16, the "
                                            "lump's unnamed rest 353 -> 0; self-tests of boot 19.12. 23:44Z)" if pool_runtime_cut else "")
                                         + (f" + {ML5_MTP_GRAPH_SEED_MIB:.0f} MiB SEED for the MTP draft / verify graphs (estimate 300 + "
                                            "first-boot margin; a measured boot replaces it)" if is_mtp else "")
                                         + (f" {'+' if spec_graph_extra >= 0 else '-'} {abs(spec_graph_extra):.0f} MiB spec decode graphs measured for this "
                                            f"drafter above the table's 256 MiB draft verify graph ({_fp_sg.model_profile().get('spec_graphs_how', '')})"
                                            if spec_graph_extra else "")
                                         + (f" + {k40_extra:.1f} MiB the GEMM workspaces the MXFP8 boot selftest leaves "
                                            f"({_fp_sg.model_profile().get('host_runtime_items_why') or ml5_host_runtime_items()[1]}; k40 / k41)"
                                            if k40_extra else "")),
        "vision_gib": ("geometry", f"checkpoint vision_encoder.* / patch_merger.* / pre_mm_projector_norm.* / "
                                   f"vision_language_adapter.* headers {model_dir} -- never resident: leased per image request"
                       if vision else "no Pixtral tower in this checkpoint: nothing to serve"),
        "vision_transient_gib": ("geometry", vt_why),
        "gdn_spec_state_gib": ("geometry", f"static sequence state {slots} slots x {st['per_slot'] / 2**20:.0f} MiB at {st['ctx']} rows a "
                                           f"slot, verify pass {spec_w} tokens (models.mistral_large_5.host_state_bytes)"
                                           + ("" if st["static"] else " -- over the static bound: the dict state, NOT a fixed post")),
    }
    note = (f"measured Form B posts + Mistral Large 5 read from {model_dir}: dense {dense / gib:.3f} GiB, embed + head {heads / gib:.3f} GiB, "
            f"MTP {mtp / gib:.3f} GiB + rows {st['mtp_rows'] / gib:.3f} GiB, static state {st['static'] / gib:.3f} GiB ({slots} slots)"
            + (f"; MXFP8 frees {(shipped_dense + shipped_heads + shipped_mtp - dense - heads - mtp - host_embed) / gib:.3f} GiB, the embedding "
               f"{host_embed / gib:.3f} GiB more (host RAM)" if (mx_text or mx_mtp or host_embed) else ""))
    from flliper.srt.configs.mistral_large_5 import state_mode as _ml5_state_mode

    if _ml5_state_mode() == "pool":
        # nemochonk-1219 (s4): the sequence state lives in the RUNTIME's pools -- the K/V post is the hybrid K/V pool's cell (K and V
        # rows of the attention blocks + one token-exact index key each, the model dtype; whole on the card: no ring yet), the MTP
        # extra is the draft pool's one layer, and the state post is the state pool: (slots + 1) x one request's GDP state + the
        # verify pass's intermediate caches -- each from the function the pool itself is sized by.
        from flliper.srt import formhp_kvint8 as _ki_ml5
        from flliper.srt.mem_cache import sparse_mqa_kv_pool as _smqa_ml5
        from flliper.srt.mem_cache.sparse_mqa_kv_pool import index_bytes_per_token

        n_attn = len(cfg.full_attention_layer_ids)
        # nemochonk-1220 (k36): the target pool's K / V rows int8 (formhp_kvint8, padded: 272 B a row at 1 x 256) and its index keys
        # e4m3 + fp32 scale (132 B) when the pool builds them (sparse_mqa_kv_pool.kv_int8_on / index_fp8_on -- the predicates of
        # model_runner_kv_cache_mixin); the MTP block's draft pool keeps the bf16 row and key (as Basalt: mtp_tok below)
        kv8_ml5 = _smqa_ml5.kv_int8_on(_ki_ml5.args_kv_dtype()) and _smqa_ml5.kv_int8_fits(int(cfg.num_key_value_heads), int(cfg.head_dim))
        ix8_ml5 = _smqa_ml5.index_fp8_on()
        row16 = 2 * int(cfg.num_key_value_heads) * int(cfg.head_dim) * 2
        row = 2 * _smqa_ml5.kv_row_bytes(int(cfg.num_key_value_heads), int(cfg.head_dim), kv8_ml5)
        kv_tok = n_attn * row + index_bytes_per_token(cfg.index_head_dim, n_attn, fp8=ix8_ml5)
        mtp_tok = (row16 + index_bytes_per_token(cfg.index_head_dim, 1)) if is_mtp else 0
        cp = cfg.mamba2_cache_params_host               # the host's shape on every rank: the ranks must book the same plan
        per_slot = int(cp.mamba_cache_per_req)
        try:
            from flliper.srt.runtime_context import get_server_args as _gsa

            state_slots = int(getattr(_gsa(), "max_mamba_cache_size", 0) or 0)
        except Exception:  # noqa: BLE001 -- no server context (the launcher's planner run)
            state_slots = 0
        state_slots = state_slots or slots
        n_gdp = len(cp.layers)
        ssm = 4 * n_gdp
        for d in cp.shape.temporal:
            ssm *= int(d)
        win = sum(int(dim) * (spec_w + int(w_) - 1) for dim, w_ in cp.shape.conv) * 2 * n_gdp
        spec_bytes = slots * (spec_w * ssm + win) if spec_w else 0
        state_bytes = (state_slots + 1) * per_slot + spec_bytes
        ring_bytes = stamp_tok = 0
        from flliper.srt import formhp_kvstream as _ks_ml5

        if _ks_ml5.wanted():
            # K/V in pinned host RAM (FORMHP-KVSTREAM): the card holds the index keys per token and the resident ring (a constant)
            from flliper.srt.environ import envs as _envs_ml5
            from flliper.srt.mem_cache.sparse_mqa_kv_pool import ring_slots as _ml5_ring_slots

            ring_slots_n = int(_envs_ml5.FLLIPER_FORMHP_KV_STREAM_SLOTS.get() or 0) or _ml5_ring_slots(int(seats or 1), max(1, spec_w),
                                                                                                    int(cfg.index_topk))
            ring_bytes = n_attn * 2 * _smqa_ml5.ring_arena_bytes(ring_slots_n, row // 2, _smqa_ml5.ring_grows(int(seats or 1), max(1, spec_w), int(cfg.index_topk)))
            kv_tok = index_bytes_per_token(cfg.index_head_dim, n_attn, fp8=ix8_ml5)
            # nemochonk-1221 (k40): the stream's H5a miss stamps (one int32 per 4-row block per layer = 1 B a row and layer) are card bytes of the
            # K/V stream that no post held -- formhp_kvstream.on_line named them ("+ H5a miss stamps 16.0 MiB ... ON", boot 53b724747d) next to
            # the ring; they grow with the pool's rows, so they ride in the cell (8 B a token here)
            stamp_tok = int(_ks_ml5.miss_stamp_bytes(n_attn, 1)) if bool(_envs_ml5.FLLIPER_FORMHP_KV_STREAM_MISS.get()) else 0
            kv_tok += stamp_tok
        repl.update(kv_bytes_per_token=int(kv_tok), kv_mtp_extra_bytes_per_token=int(mtp_tok), kv_ring_bytes=int(ring_bytes),
                    gdn_spec_state_gib=state_bytes / gib)
        # (q9, e21) the peer card's runtime post: this model's measured items instead of the Qwen lump (ML5_POOL_PEER_RUNTIME_ITEMS_MIB)
        _peer_mib = float(sum(m_ for _n, m_, _ph in ML5_POOL_PEER_RUNTIME_ITEMS_MIB))
        repl.update(peer_runtime_gib=_peer_mib / 1024.0, peer_cold_ring_gib=0.0, peer_zc_steps_gib=0.0)   # its items name neither a cold ring nor the zero-copy steps
        srcs["peer_runtime_gib"] = ("measured", "Mistral Large 5 peer self-tests 20.12. (A' 02:57Z, ncl12 04:02Z; load path e3): "
                                    + " + ".join(f"{n_} {m_:.0f} [{ph_}]" for n_, m_, ph_ in ML5_POOL_PEER_RUNTIME_ITEMS_MIB)
                                    + f" = {_peer_mib:.0f} MiB (the Qwen lump was {posts.peer_runtime_gib * 1024.0:.0f}); booked >= used in every phase")
        _key_ml5 = _smqa_ml5.index_row_bytes(int(cfg.index_head_dim), ix8_ml5)
        _fmt_ml5 = (f"K / V int8 + fp16 scale per 64 ({row // 2} B a row incl. pad, {_smqa_ml5.KV_INT8_ENV})" if kv8_ml5 else "K / V bf16") + \
            (f", index key e4m3 + fp32 pow2 scale ({_smqa_ml5.INDEX_FP8_ENV})" if ix8_ml5 else ", index key bf16")
        srcs["kv_bytes_per_token"] = ("geometry", f"runtime K/V pool of Mistral Large 5 (FLLIPER_ML5_STATE=pool; {_fmt_ml5}; the MTP block's "
                                                  f"draft row {row16} B + key {int(cfg.index_head_dim) * 2} B stay bf16 as Basalt's): {n_attn} attention blocks x "
                                                  + (f"{_key_ml5} B index key on the card; the K + V rows ({row} B) in pinned "
                                                     f"host RAM with a resident ring of {ring_bytes / 2**20:.0f} MiB (FORMHP-KVSTREAM)"
                                                     + (f"; + {n_attn} x 1 B the stream's H5a miss stamps (one int32 per 4-row block and layer, "
                                                        "FLLIPER_FORMHP_KV_STREAM_MISS, k40)" if stamp_tok else "")
                                                     if ring_bytes else
                                                     f"({row} B K + V row + {_key_ml5} B index key), whole on the card"))
        srcs["gdn_spec_state_gib"] = ("geometry", f"runtime state pool: ({state_slots} + 1) slots x {per_slot / 2**20:.1f} MiB GDP state "
                                                  f"(mamba2_cache_params) + verify caches {spec_bytes / 2**20:.0f} MiB ({slots} rows x {spec_w} tokens)")
        note += (f" | pool path: K/V cell {kv_tok} B a token (+ {mtp_tok} B draft), state pool {state_bytes / gib:.3f} GiB "
                 f"({state_slots} + 1 slots, verify caches {spec_bytes / gib:.3f} GiB)")
    return dataclasses.replace(posts, source=posts.source + " + Mistral Large 5 headers + state geometry", **repl).with_sources(**srcs), note


def _gguf_census_of(model_dir: str):
    """formhp-planfmt-1031: the :class:`expfmt.loaders.gguf.GgufCensus` of a GGUF set, or None when ``model_dir`` is no GGUF source / the
    header cannot be read (the plan then keeps its seeds, named)."""
    if not model_dir:
        return None
    try:
        from flliper.srt.expfmt.loaders.gguf import dense_census
        from flliper.srt.layers.moe import gguf_layout as _gl

        if not _gl.is_gguf_source(model_dir):
            return None
        return dense_census(model_dir)
    except Exception as exc:  # noqa: BLE001 -- unreadable header: seeds, named by the caller
        logger.warning("FORMHP-PLAN GGUF dense census unavailable (%s: %s): the dense / head posts stay the seeds", type(exc).__name__, exc)
        return None


def _measure_posts_gguf(posts: FormHPPosts, model_dir: str) -> Tuple[FormHPPosts, str]:
    """formhp-planfmt-1031: the dense set and the vocabulary of a GGUF checkpoint AS SHIPPED, read off its tensor directories (the same
    job ``_measure_posts`` does from safetensors headers; a GGUF has no ``model.safetensors.index.json`` and was planned with the NVFP4
    export's seeds: dense 6.85 + embed/head 2.37 GiB booked, 5.39 GiB on the card -- formb218 FORMHP-LOAD-LEDGER). Weights keep their ggml
    type (never requantised), so no FP8 saving exists: ``dense_fp8_savings_gib`` stays None."""
    c = _gguf_census_of(model_dir)
    if c is None:
        return posts, "spec posts (GGUF header unreadable)"
    gib = 1024.0**3
    repl, srcs, parts = {}, {}, []
    src = posts.source
    if c.heads:
        repl["embed_head_gib"] = c.heads / gib
        srcs["embed_head_gib"] = ("geometry", f"GGUF token_embd + output tensors as shipped ({model_dir})")
        src += " + measured GGUF embed/head"
        parts.append(f"GGUF embed/head as shipped = {c.heads / gib:.3f} GiB")
    if c.dense:
        repl["dense_gib"] = c.dense / gib
        srcs["dense_gib"] = ("geometry", f"GGUF non-expert tensors as shipped, {c.tensors} tensors read ({model_dir}); the PLE table "
                                         f"{c.ple_table / gib:.3f} GiB is mapped, not a VRAM post")
        src += " + measured GGUF dense set"
        parts.append(f"GGUF dense set as shipped = {c.dense / gib:.3f} GiB (PLE table {c.ple_table / gib:.3f} GiB mapped)")
    if c.mtp:
        repl["mtp_gib"] = c.mtp / gib
        srcs["mtp_gib"] = ("geometry", f"GGUF NEXTN tensors ({model_dir})")
        src += " + measured GGUF mtp"
        parts.append(f"GGUF MTP = {c.mtp / gib:.3f} GiB")
    if not repl:
        return posts, "spec posts (no dense tensors in the GGUF set)"
    base = "measured Form B posts" if posts.source.startswith("measured") else "spec posts"
    return dataclasses.replace(posts, source=src, **repl).with_sources(**srcs), f"{base} + " + "; ".join(parts)


def _vision_transient_mib_of_dir(model_dir: str) -> Optional[Tuple[float, int]]:
    """(MiB, max_pixels) of ``formhp_plan.vision_encode_transient_mib`` for this checkpoint: the processor's
    ``size.longest_edge`` (``max_pixels`` in older exports) and the tower dims of ``config.json`` ``vision_config``.
    None when neither file says anything (the posts keep their default)."""
    from flliper.srt.formhp_plan import vision_encode_transient_mib

    def _read(name):
        try:
            with open(os.path.join(model_dir, name)) as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return None

    proc, cfg = _read("preprocessor_config.json"), _read("config.json")
    size = (proc or {}).get("size") or {}
    max_px = size.get("longest_edge") or (proc or {}).get("max_pixels")
    vc = (cfg or {}).get("vision_config") or {}
    if not max_px and not vc:
        return None
    kw = {k: int(vc[c]) for k, c in (("patch", "patch_size"), ("temporal_patch", "temporal_patch_size"),
                                      ("channels", "in_channels"), ("hidden", "hidden_size"),
                                      ("intermediate", "intermediate_size"), ("heads", "num_heads")) if c in vc}
    px = int(max_px) if max_px else 16_777_216
    return vision_encode_transient_mib(max_pixels=px, **kw), px


def _chunk_room_on(flag: Optional[bool]) -> bool:
    """formhp-hostslots-1026: ``flag`` when given, else ``FLLIPER_FORMHP_CHUNK_ROOM`` (default ON)."""
    if flag is not None:
        return bool(flag)
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_CHUNK_ROOM.get())
    except Exception:  # noqa: BLE001 -- no env registry: the default
        return True


KV_TOP_AT_PLAN_ENV = "FLLIPER_FORMHP_KV_TOP_AT_PLAN"


def kv_top_at_plan_on() -> bool:
    """``FLLIPER_FORMHP_KV_TOP_AT_PLAN`` (formhp-kvtop-plan-1106, default ON): with external partner cards, the KV up to the top stage is
    booked in the boot plan (see :func:`kv_top_booking`); 0 = the start stage only (the boot form before)."""
    return str(os.environ.get(KV_TOP_AT_PLAN_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def kv_top_booking(inputs: "BootInputs", posts: Any, start: int) -> Tuple[int, int, str]:
    """formhp-kvtop-plan-1106 (5-card boot 1106_214156: ``FORMHP-KVSTREAM-STAGE deferred 92480->1048576`` for the whole boot -- the one-time
    grow to the top had to demote ~85 host experts per layer and found no place for them). -> (bytes, top tokens, why): the KV bytes from the
    elastic START stage to the TOP stage, priced by the plan's own cell (``kv_gib_for``: the geometry's bytes per token), booked at once when
      * the boot has external partner cards (``inputs.external_cards``: they take the slots the host gives up, ``fill_external``),
      * the K/V are streamed (``kv_ring_bytes`` > 0, FORMHP-KVSTREAM: the per-token cell is the index keys alone) and the runtime fixes the
        stage at the top anyway (``formhp_kvstream_stage.on``),
      * the switch is on (:func:`kv_top_at_plan_on`).
    (0, 0, why) otherwise -- then the plan is byte-identical to the start-stage booking.
    formhp-kv-stage-lean-1111: with the lean stage
    (``FLLIPER_FORMHP_KV_STAGE_LEAN``, default ON) the boot books the START stage only -- the index keys grow by use at run time,
    so nothing is booked up to the top (the booking below is the LEAN=0 fallback for the fixed-top form)."""
    from flliper.srt import formhp_kvstream_stage as _kss

    if not int(getattr(inputs, "external_cards", 0) or 0):
        return 0, 0, "no external partner cards"
    if _kss.lean_on():
        return 0, 0, f"{_kss.LEAN_ENV} (the stage grows by use; only the start stage is booked at the boot)"
    if not kv_top_at_plan_on():
        return 0, 0, f"{KV_TOP_AT_PLAN_ENV}=0"
    if not int(getattr(posts, "kv_ring_bytes", 0) or 0):
        return 0, 0, "the K/V are not streamed (the stage machine trades them at run time)"
    from flliper.srt import formhp_kv_elastic as _fke

    if not _kss.on():
        return 0, 0, f"{_kss.ENV}=0 (the stage machine runs)"
    top = int(_fke.stage_tokens()[-1])
    if top <= int(start):
        return 0, 0, f"top {top} <= start {int(start)}"
    at_top = dataclasses.replace(posts, context_tokens=top)
    extra = int(round((at_top.kv_gib_for(inputs.drafter) - posts.kv_gib_for(inputs.drafter)) * 1024 ** 3))
    if extra <= 0:
        return 0, 0, "no KV bytes between the start and the top stage"
    return extra, top, f"{int(start)}->{top} tokens"


def _plan_places_cold(bp: "BootPlan") -> bool:
    """True when the solved plan leaves an expert off the cards: a cold slot of the solve, or an expert-layer the PLACEMENT put in
    the CPU tier (a placement that fills fewer rows than the plan bought has cold experts with ``cold_slots == 0``). Unreadable
    reads as cold (the copy-ahead slots stay booked)."""
    try:
        return int(bp.plan.cold_slots) > 0 or int(bp.tables.tier_totals().get(TIER_CPU, 0) or 0) > 0
    except Exception:  # noqa: BLE001
        return True


def _cold_max_per_layer(bp: "BootPlan") -> Optional[int]:
    """(q5) the most experts one layer of the solved plan leaves off the cards (the placement's CPU tier); None = unreadable (one wave is booked)."""
    try:
        return int(max([int(x) for x in bp.tables.layer_counts(TIER_CPU)] or [0]))
    except Exception:  # noqa: BLE001
        return None


def solve_boot_plan(inputs: BootInputs) -> BootPlan:
    """:func:`_solve_boot_plan` -- and under a model profile that books the side posts by need (nemochonk-1219 (q1)) with no K/V
    ladder armed: FIRST the solve without the copy-ahead slots; it stands when it places no cold expert (the cold stream then
    moves nothing, the slots are never held). A plan that does place cold experts needs the slots: the solve with them."""
    _ml5_plan_profile(inputs)
    _pf2b_stage_path_of_boot(inputs)   # nemochonk-1220 (v100): before the VRAM ledger books the cards -- no PF2b stage post for a model without a stage path
    _v100_one_start_of_boot(inputs)    # qwen-v100-1223: likewise before the booking -- the price of a decode rung on each V100 member
    _SOLVE_CTX["cold_possible"] = None
    try:
        from flliper.srt import formhp_plan as _fp_prof
        from flliper.srt import formhp_vram_ledger as _fvl_prof

        if _fp_prof.model_profile().get("side_by_need") and inputs.posts is None and not _fvl_prof.room_lender_armed():
            _SOLVE_CTX["cold_possible"] = False
            bp = _solve_boot_plan(inputs)
            if not _plan_places_cold(bp):
                return bp
            _SOLVE_CTX["cold_possible"] = None
            # (q5) cold experts: the copy-ahead pairs are booked at the size their allocation takes for the most cold experts a layer of THIS plan
            # has. The post takes rows, which can add cold experts: solved again until the post no longer moves (it steps in 8 rows; four rounds
            # are a guard -- the last plan solved is the one returned, with the post it was solved with)
            n = _cold_max_per_layer(bp)
            for _ in range(4):
                _SOLVE_CTX["cold_max"] = n
                bp = _solve_boot_plan(inputs)
                n2 = _cold_max_per_layer(bp)
                if n2 is None or n is None or _fvl_prof.copy_ahead_slots_book_mib(n2) == _fvl_prof.copy_ahead_slots_book_mib(n):
                    return bp
                n = max(int(n), int(n2))
            return bp
        return _arena_ends_settled(inputs, _solve_boot_plan(inputs))
    finally:
        _SOLVE_CTX["cold_possible"] = None
        _SOLVE_CTX["cold_max"] = None
        _SOLVE_CTX["arena_ends"] = None


def _arena_ends_settled(inputs: BootInputs, bp: BootPlan) -> BootPlan:
    """ds41-1230 (FORMHP-ARENA-ENDS): ``bp``, or the plan made again with what the arena of ITS rows maps beyond them, where that is more than it booked: the post takes rows, and other rows end elsewhere in their granules. It only
    ever goes up; four rounds are a guard."""
    from flliper.srt import formhp_expert_format as _ef
    from flliper.srt import formhp_kv_elastic as _fke
    from flliper.srt import formhp_model_geometry as _fmg
    from flliper.srt import formhp_va_head as _fva
    from flliper.srt import formhp_vram_ledger as _fvl

    for _ in range(4):
        booked = None if bp.vram_ledger is None else bp.vram_ledger.cards[0].side_mib.get(_fvl.ARENA_ENDS_ITEM)
        if not booked:
            return bp
        rows = [int(bp.rows_of("host", l)) for l in range(int(bp.num_layers))]
        ends = _fke.arena_ends_of(getattr(_ef.current(), "descriptor", None), _fmg.boot_geometry(), [(n, _fva._plan_rows(bp, l) if _fva.enabled() else 0) for l, n in enumerate(rows)])
        need = 0 if ends is None else int(math.ceil(ends / float(1 << 20)))
        if need <= int(booked):
            return bp
        _SOLVE_CTX["arena_ends"] = need
        bp = _solve_boot_plan(inputs)
    return bp


def mtp_ring_geometry(model_dir: Optional[str], seats: int) -> Optional[Any]:
    """The ring ``EAGLEWorkerV2._configure_mtp_ring`` will make for ``seats`` decode seats, or None (no ring): Qwen's MTP block has 2 K/V heads x 256, Mistral Large 5's what its checkpoint says
    (nemochonk-1220 k33: one x 256). The bytes the plan books are this geometry's, in the ring's own cell format (``formhp_mtp_ring.ring_form``)."""
    from flliper.srt.speculative import formhp_mtp_ring as _mring

    fmt = _mring.ring_form()
    if fmt is None:
        return None
    heads, dim = 2, 256
    if _mring._sparse_mqa_model():
        from flliper.srt import formhp_model_geometry as _fmg_ring

        g = _fmg_ring.from_checkpoint(model_dir) if model_dir else None
        if g is not None and int(getattr(g, "kv_heads", 0) or 0) > 0:
            heads, dim = int(g.kv_heads), int(g.head_dim)
    return _mring.geometry(int(seats) + 1, _mring.ring_window(), _mring.RING_MAX_T, kv_heads=heads, head_dim=dim, fmt=fmt)


def _solve_boot_plan(inputs: BootInputs) -> BootPlan:
    """WP1 solve -> WP2 per-layer placement -> (optional) WP7 loader plan."""
    if inputs.vision_on not in ("host", "peer2"):
        raise FormhpConstructError(f"vision_on={inputs.vision_on!r}: the tower is booked on 'host' (Form B) or 'peer2' (spec)")
    built = inputs.vision_built is not False
    n_cards = len(inputs.budgets_mib)
    if n_cards < 2:
        raise FormhpConstructError(f"Form B needs a host and at least one partner card, budgets {inputs.budgets_mib}")
    if len(inputs.user_reserve_mib) > n_cards:
        raise FormhpConstructError(f"{len(inputs.user_reserve_mib)} user reserves for {n_cards} cards")
    # formhp-v100-1106: a card without a reserve entry keeps 0 (the v2 default tuple has three; a 5-card boot names its own)
    reserve = tuple(max(0, int(r)) for r in inputs.user_reserve_mib) + (0,) * (n_cards - len(inputs.user_reserve_mib))
    b = tuple(int(t) - r for t, r in zip(inputs.budgets_mib, reserve))
    old_budgets = b
    from flliper.srt import formhp_model_geometry as _fmg

    mgeo = _fmg.from_checkpoint(inputs.model_dir) if inputs.model_dir else None
    # formhp-planfmt-1031: the byte functions without a geometry argument price THIS checkpoint (formhp-reviewm-1031: set BEFORE the
    # VRAM ledger -- its group-padding post is computed from the boot geometry)
    _fmg.set_boot_geometry(mgeo)
    vram_led = _vram_ledger_for(inputs, reserve)
    if vram_led is not None:
        # formhp-vramledger-1029: the card keeps user reserve + near-OOM 400 + its OOM step free, nothing else; the
        # runtime items the corridor carried are named posts below (user reserve respected: the floor never undercuts it)
        b = tuple(int(c.budget_mib) for c in vram_led.cards)
    names = tuple(inputs.card_names) + roles(n_cards)[len(inputs.card_names):]
    # formhp-vision-1026: a built tower lives on the host (formhp_vision); the peers carry none (spec layout: peer2)
    # formhp-v100-1106: one card per budget, the partners in seat order
    no_ring = cards_without_cold_kernel(n_cards - 1)   # qwen-v100-1223: these cards build no cold ring (attach_peer_cold), so they book none
    cards = [FormHPCard(i, names[i], int(b[i]), "host" if i == 0 else "peer",
                        carries_vision=built and inputs.vision_on == ("host" if i == 0 else f"peer{i}"), cold_ring=i not in no_ring)
             for i in range(n_cards)]
    # formhp-planer-rig-1026 (finding 26.10.): the geometry is the
    # booked checkpoint's (config.json + safetensors headers), the cards are the NVML totals the ranks gathered, and the
    # chunk transient + allocator cache is THIS rig's boot measurement when one exists (formhp_boot_measure)
    from flliper.srt import formhp_boot_measure as _fbm

    rig_notes: List[str] = []
    if (mgeo is not None and mgeo.num_experts and mgeo.expert_layer_bytes
            and inputs.geometry == QWEN38_FLASH_NEXT_GEOMETRY):
        inputs = dataclasses.replace(inputs, geometry=FormHPExpertGeometry(
            num_experts=int(mgeo.num_experts), num_layers=int(mgeo.num_layers),
            expert_layer_bytes=int(mgeo.expert_layer_bytes),
            source=f"checkpoint {inputs.model_dir}: config.json + safetensors headers (expert 0 of the first MoE layer)"))
    inputs = _per_layer_expert_geometry(inputs, mgeo)
    chunk = int(inputs.prefill_chunk_tokens or PREFILL_GROWTH_MEASURED_ROWS)
    seats = inputs.seats or (int(inputs.gdn.seats) if inputs.gdn is not None else None)
    measure_key, boot_measure = None, None
    if inputs.posts is None and inputs.model_dir and seats:
        fp = _fbm.model_fingerprint(inputs.model_dir)
        if fp:
            from flliper.srt import formhp_pass_ways as _ways

            measure_key = _fbm.key_of(fp, int(inputs.budgets_mib[0]), int(seats)) + _ways.suffix(inputs.model_dir)     # (what passes took another way says nothing about this start's)
            boot_measure = _fbm.post_mib(measure_key, chunk)
            if boot_measure is None:
                rig_notes.append(_fbm.plan_seed_note(measure_key, chunk))
    posts = inputs.posts if inputs.posts is not None else FormHPPosts.measured_formb(
        mtp_gib=2.51, prefill_chunk_tokens=chunk, geometry=mgeo, host_total_mib=int(inputs.budgets_mib[0]),
        peer_total_mib=int(inputs.budgets_mib[1]), boot_measure=boot_measure, ring_seats=inputs.ring_seats,
        ladder_rungs=int(inputs.peer_ladder_rungs or 0))
    posts_source = "caller posts" if inputs.posts is not None else "measured Form B posts (formhp-slots-1026)"
    from flliper.srt.configs.mistral_large_5 import read_params as _ml5_read_params

    if inputs.posts is None and inputs.model_dir and _ml5_read_params(inputs.model_dir) is not None:
        # (first: an EXL3 export of the family names its index like an HF checkpoint -- formhp-422b-1222)
        posts, posts_source = _measure_posts_ml5(posts, inputs.model_dir, seats, str(inputs.drafter))
    elif inputs.posts is None and _is_deepseek_v41(inputs.model_dir):
        posts, posts_source = _measure_posts_ds41(posts, inputs.model_dir)
    elif inputs.posts is None and inputs.model_dir and os.path.exists(
        os.path.join(inputs.model_dir, "model.safetensors.index.json")
    ):
        posts, posts_source = _measure_posts(posts, inputs.model_dir)
    elif inputs.posts is None and inputs.model_dir and _gguf_census_of(inputs.model_dir) is not None:
        posts, posts_source = _measure_posts_gguf(posts, inputs.model_dir)
    chunk_room_note = ""
    if inputs.posts is None and _chunk_room_on(inputs.chunk_room):
        # formhp-hostslots-1026 (formb66: a 16384-row chunk's peak booked fixed AND lent from the expert slots -> 105 host
        # slots instead of ~130): the chunk fit prices each chunk and the room lends it; only the decode cache stays fixed
        before = posts
        posts = chunk_room_posts(posts, host_total_mib=int(inputs.budgets_mib[0]))
        if posts is not before:
            chunk_room_note = (
                f"chunk room ON (formhp-hostslots-1026): allocator cache {before.allocator_cache_gib:.3f} -> "
                f"{posts.allocator_cache_gib:.3f} GiB (the decode set), PLE conv {before.ple_conv_transient_gib:.3f} and HC mix "
                f"{before.hc_mix_transient_gib:.3f} GiB not booked fixed -- FORMHP-CHUNK-FIT prices every prefill chunk against "
                "the free VRAM and FORMHP-CHUNK-ROOM lends its lack from the host expert slots"
            )
    if inputs.posts is None:
        # formhp-placeregress-1027: the prefill graph pool is a host post of its own (the measured runtime lump predates it)
        posts = prefill_graph_pool_posts(posts)
        # formhp-exprec-1029: the expert precision's own VRAM (decode graph workspace, ZC fake-quant x, the 5090's PFFP4 scratch wave)
        from flliper.srt.layers.moe import formhp_exprec as _xp

        posts = _xp.ledger_posts(posts)
    if inputs.context_tokens is not None and int(inputs.context_tokens) > 0:
        posts = dataclasses.replace(posts, context_tokens=int(inputs.context_tokens))
    if inputs.posts is None and seats and posts.mtp_gib:
        # D4-M2a (formhp-mtpring-1104): the MTP ring is drafter VRAM -- booked into the MTP post (seats + 1 rows of the request pool)
        _ring = mtp_ring_geometry(getattr(inputs, "model_dir", None), int(seats))
        if _ring is not None:
            _rb = _ring.bytes_total
            posts = dataclasses.replace(posts, mtp_gib=float(posts.mtp_gib) + _rb / 1024.0**3,
                                        source=posts.source + f" + MTP ring {_rb / 2**20:.1f} MiB ({_ring.fmt}, {_ring.kv_heads} x {_ring.head_dim})")
            # nemochonk-1221 (k40): the ledger books the ring apart from the drafter's weights, in the phase it becomes real in (a model profile's
            # "mtp_ring_phase"; Mistral Large 5: FORMHP-MTP-RING ON after the pools) -- no profile, nothing noted (the Qwen drafter post as before)
            from flliper.srt import formhp_plan as _fp_ring

            _fp_ring.note_model_profile("mtp_ring_mib", _rb / 2**20)
    if inputs.draft_kv_gib is not None:
        posts = dataclasses.replace(posts, dflash2_draft_kv_gib=float(inputs.draft_kv_gib),
                                    source=posts.source + f" + exact draft KV {float(inputs.draft_kv_gib) * 1024:.1f} MiB")
        posts = posts.with_sources(dflash2_draft_kv_gib=("geometry", "window-pool rows x drafter KV cell"))
    from flliper.srt import formhp_kv_elastic as _fke

    if inputs.posts is None and _fke.armed():
        # formhp-bs6-1026 FORMHP-KVELASTIC: the plan books the KV of the START stage only; every byte above it is an expert
        # slot until the demand needs it (the runtime trades slots for pages, formhp_kv_elastic)
        start = int(_fke.stage_tokens()[0])
        posts = dataclasses.replace(posts, context_tokens=start,
                                    source=posts.source + f" + KV booked at the elastic start stage {start} tokens")
        _kvt_bytes, _kvt_top, _kvt_why = kv_top_booking(inputs, posts, start)
        if _kvt_bytes:
            # formhp-kvtop-plan-1106: the KV up to the top booked now -- the host buys fewer slots, the external cards take them
            posts = posts.with_post(
                "kv_top_booked_bytes", int(_kvt_bytes), "geometry",
                f"formhp-kvtop-plan-1106: the plan's KV cell x ({_kvt_why}) = {_kvt_bytes / 2**20:.1f} MiB booked at once (external partner "
                "cards take the host slots it costs; FORMHP-KVSTREAM-STAGE fixes the stage at the top)",
                source=posts.source + f" + KV up to the top stage {_kvt_top} tokens booked at once ({_kvt_bytes / 2**20:.1f} MiB, "
                "external partner cards)")
    gdn_post = None
    gdn_note = ""
    if inputs.gdn is not None:
        # formhp-mamba-1026 (formb21 OOM 26.10.): the GDN post from the geometry x seats + anchors over the KV
        # depth the plan books, instead of the bs1 constant (0.409 GiB booked, 2.23 GiB built at 6 seats)
        gdn_post = inputs.gdn.for_context(int(posts.context_tokens))
        posts = dataclasses.replace(posts, gdn_spec_state_gib=gdn_post.total_gib,
                                    source=posts.source + " + GDN state from the model geometry (seats + anchors)")
        posts = posts.with_sources(gdn_spec_state_gib=("geometry", gdn_post.line()))
        gdn_note = gdn_post.line()
    else:
        posts = dataclasses.replace(posts, source=posts.source + " + GDN/spec post = the MEASURED bs1 constant (no GDN "
                                    "geometry input: it does not grow with the seats or the anchors)")
    unsourced = unsourced_posts(posts)
    if unsourced:
        # formhp-planer-1026: a caller's posts without provenance are named as seeds, never left without a source
        posts = posts.with_sources(**{n: ("seed", "caller posts without provenance") for n in unsourced})
    if inputs.host_only_heads is None:
        from flliper.srt.environ import envs

        host_only_heads = bool(envs.FLLIPER_FORMHP_HOST_ONLY_HEADS.get())
    else:
        host_only_heads = bool(inputs.host_only_heads)
    dense_p, head_p, precision_note = effective_precisions(inputs.dense_precision, inputs.head_precision)
    old_plan_slots: Tuple[int, ...] = ()
    if vram_led is not None:
        try:
            # the counterfactual old plan (reserve + corridor 1.00, no ledger posts) -- only for the PLAN line's slot delta
            old_cards = [dataclasses.replace(c, budget_mib=int(ob)) for c, ob in zip(cards, old_budgets)]
            old_plan_slots = tuple(solve_form_hp(old_cards, posts, inputs.geometry, inputs.levers, drafter=inputs.drafter,
                                                 dense_precision=dense_p, head_precision=head_p,
                                                 shared_hc_precision=inputs.shared_hc_precision,
                                                 host_only_heads=host_only_heads).slots)
        except Exception:  # noqa: BLE001 -- the old plan infeasible: no delta in the line
            old_plan_slots = ()
        from flliper.srt import formhp_vram_ledger as _fvl_ends

        if inputs.posts is None and vram_led.cards[0].side_mib.get(_fvl_ends.ARENA_ENDS_ITEM):
            from flliper.srt.formhp_plan import runtime_by_name

            posts = runtime_by_name(posts, f"a part of what the expert arena maps beyond its rows, booked whole as '{_fvl_ends.ARENA_ENDS_ITEM}'")
        posts = dataclasses.replace(posts, corridor_gib=0.0).with_sources(corridor_gib=(
            "rule", "VRAM ledger 29.10. (formhp-vramledger-1029): no corridor post -- the runtime items it carried are booked by "
                    "name, the rest measured (ledger remainder); the floor user reserve + near-OOM 400 + OOM step stays free"))
    cards, _sm70_slot_note = sm70_slot_scaled(cards, inputs)   # nemochonk-1220 (v100 S1): an sm70 card buys its slots at its own arena bytes

    def _solve(posts_x):
        return solve_form_hp(
            cards, posts_x, inputs.geometry, inputs.levers,
            drafter=inputs.drafter, dense_precision=dense_p, head_precision=head_p,
            shared_hc_precision=inputs.shared_hc_precision, host_only_heads=host_only_heads,
            card_extra_terms=None if vram_led is None else tuple(c.extra_terms_gib() for c in vram_led.cards),
        )

    E, L = inputs.geometry.num_experts, inputs.geometry.num_layers
    # (moved up, formhp-p1v100class-1107: the class balance of the external cards needs the heat before the slots are filled)
    heat, heat_source = None, "uniform heat (id order; the adaptive tier does the rest)"
    if inputs.heat_prior:
        from flliper.srt.formhp_placement import heat_prior_for, usable_heat_prior

        _hp, _hp_said = usable_heat_prior(inputs.heat_prior)     # heat-guard-1224: an empty or thin list of a boot that died early is named, the last good one taken
        if _hp_said:
            logger.warning("FORMHP-PLAN HEAT-PRIOR: %s (heat-guard-1224)", _hp_said)
        if _hp != inputs.heat_prior:
            inputs = dataclasses.replace(inputs, heat_prior=_hp)
        heat, _no = heat_prior_for(inputs.heat_prior, L, E)
        if heat is None:
            logger.warning("FORMHP-PLAN HEAT-PRIOR: %s -- every layer gets the same share, the experts by their id", _no)
            inputs = dataclasses.replace(inputs, heat_prior="")
        else:
            heat_source = f"heat prior {inputs.heat_prior}"
    ext_balance, class_costs, class_note = _external_balance(inputs, heat)

    def _slots_of(plan_x):
        sl = tuple(plan_x.slots) if inputs.capacity_override is None else tuple(inputs.capacity_override)
        if int(inputs.external_cards) and inputs.capacity_override is None:
            _vmax = _v100_cap(inputs)

            _ne = int(inputs.external_cards)
            sl = tuple(min(int(x), _vmax) if i >= len(sl) - _ne else int(x) for i, x in enumerate(sl))  # S5e: <= 128 per layer
            sl = fill_external(sl, _ne, E, inputs.prefill_mirror, balance=ext_balance)  # S5c/S5e: the rest by class balance, else capacity
        return sl

    plan = _solve(posts)
    slots = _slots_of(plan)
    kv_top_note = ""
    if int(getattr(posts, "kv_top_booked_bytes", 0) or 0):
        # formhp-kvtop-plan-1106 ON line (§3b): the slots the booking moved, per card, against the start-stage booking
        if ext_balance is not None:
            ext_balance.record = False   # the counterfactual must not overwrite the real call's numbers (the ON line's plan-time effect)
        try:
            old_sl = _slots_of(_solve(dataclasses.replace(posts, kv_top_booked_bytes=0)))
        except Exception:  # noqa: BLE001 -- the counterfactual infeasible: the line names no delta
            old_sl = ()
        finally:
            if ext_balance is not None:
                ext_balance.record = True
        n_ext = int(inputs.external_cards)
        moved = (", ".join(f"tier {peer_tier(i - 1)} {int(old_sl[i])}->{int(slots[i])} ({int(slots[i]) - int(old_sl[i]):+d})"
                           for i in range(len(slots) - n_ext, len(slots))) if old_sl else "-")
        tp = (", ".join(f"tier {peer_tier(i - 1)} {int(old_sl[i])}->{int(slots[i])}" for i in range(1, len(slots) - n_ext))
              if old_sl else "-")
        kv_top_note = (
            f"FORMHP-PLAN kv-top ON: KV up to the top stage {_kvt_top} tokens booked at once = {int(posts.kv_top_booked_bytes) / 2**20:.1f} MiB "
            f"({_kvt_why}, the plan's own cell); host slots per layer "
            + (f"{int(old_sl[0])}->{int(slots[0])} ({int(slots[0]) - int(old_sl[0]):+d})" if old_sl else f"{int(slots[0])}")
            + f"; external cards: {moved}; other partner cards: {tp}; cpu rest per layer "
            + (f"{E - sum(int(x) for x in old_sl)}->{E - sum(int(x) for x in slots)}" if old_sl else f"{E - sum(int(x) for x in slots)}")
            + f" (the one-time FORMHP-KVSTREAM-STAGE grow has nothing to demote; {KV_TOP_AT_PLAN_ENV}=0 = the start stage only)")
    # nemochonk-1219 (e11 / e14): the buffer swap's buffer rows of this plan (0 = none) -- decided BEFORE the clip, which then leaves
    # every card its buffer row first; ``_bought`` = the rows each card's budget bought (what its arena may be built with)
    _cards = _peer_cards(len(slots) - 1)
    _buf, _buf_why = plan_buffer_rows(inputs, _cards)
    _bought_slots = tuple(int(x) for x in slots)
    if sum(slots) > E:
        # formhp-einecode LA12b (boot LA12B5 raised here on TP3 + TP4): the budgets buy MORE slots than the model
        # has experts. That is no defect of the boot and no reason to refuse it -- the experts all fit on the cards and the CPU tier is EMPTY (the good result; the construction supports an empty CPU
        # tier: ``min_rows=num_experts`` of the S5c door). Clipped, named: the COLDEST cards give up first (the last seat = the slowest V100, then the one before, ... the 3080s, the host last), what
        # a card does not take stays free VRAM for the room / the KV. Never touches a plan with sum(slots) <= E (every plan as before). FLLIPER_FORMHP_SLOTS_CLIP=0 = the old refusal.
        if os.environ.get("FLLIPER_FORMHP_SLOTS_CLIP", "1").strip().lower() in ("0", "false", "off", "no"):
            raise FormhpConstructError(
                f"the {len(slots)} cards' slots {slots} sum to {sum(slots)} > {E} experts: the CPU tier would be empty "
                "(the solver's floor on these budgets buys more than the model has)"
            )
        _clip = list(int(x) for x in slots)
        _over = sum(_clip) - int(E)
        if _buf:
            # nemochonk-1219 (e14): a plan with buffer rows gives up ONE ROW OF EVERY CARD first (coldest card first) -- the row a card
            # bought and does not fill IS its buffer row, no place is given up for it. Clipping the coldest card alone left it two
            # unfilled rows per layer and took a place from each of the others (Mistral Large 5, 5090 + 2 x 3080, pool 147456: 513
            # rows bought for 512 experts, three experts per layer cold instead of two).
            for _i in range(len(_clip) - 1, -1, -1):
                if _over <= 0:
                    break
                _cut = min(int(_buf), _clip[_i], _over)
                _clip[_i] -= _cut
                _over -= _cut
        # nemochonk-1219 (e25): the rest of the surplus -- the external cards coldest first, as before; then the PARTNER cards of the tensor-
        # parallel set, coldest first, but cards of EQUAL budget (the same card: two 3080s) as ONE group LEVELLED (one row at a time from the
        # one that holds the most, ties: the colder) instead of all of it at the last one (device 20.12.2026, two equal 3080s: 198 / 183
        # places -- the second's load lighter, the first one binds the round, and its 15 rows were booked and never built); the host last. A
        # plan whose external cards take the whole surplus is the plan of before.
        _n_tp = len(_clip) - int(inputs.external_cards or 0)
        _bud = tuple(int(x) for x in inputs.budgets_mib)
        _order = list(range(len(_clip) - 1, _n_tp - 1, -1))
        _i = _n_tp - 1
        _groups: List[List[int]] = [[j] for j in _order]
        while _i >= 1:
            _g = [_i]
            while _i - 1 >= 1 and _bud[_i - 1] == _bud[_i]:
                _i -= 1
                _g.append(_i)
            _groups.append(_g)
            _i -= 1
        _groups.append([0])
        for _g in _groups:
            while _over > 0 and any(_clip[_j] > 0 for _j in _g):
                _j = max(_g, key=lambda _k: (_clip[_k], _k))      # the most; ties: the colder (the higher seat)
                _cut = 1 if len(_g) > 1 else min(_clip[_j], _over)
                _clip[_j] -= _cut
                _over -= _cut
        logger.warning("FORMHP-PLAN slots-clip: the %d cards' slots %s sum to %d > %d experts per layer; clipped to %s (external cards coldest first, "
                       "the partner cards levelled, the host last; the CPU tier is empty, the unbought slots stay free VRAM)",
                       len(slots), tuple(int(x) for x in slots), sum(int(x) for x in slots), int(E), tuple(_clip))
        if _buf:
            logger.warning("FORMHP-PLAN slots-clip with buffer rows: %d row(s) of EVERY card went first (a row a card bought and does not fill is its buffer "
                           "row, no place is given up for it), the rest of the surplus as the clip line says", int(_buf))
        slots = tuple(_clip)
    capacity = {**_tier_dict(slots), TIER_CPU: E - sum(slots)}
    layer_plan, layer_note = _layer_slot_plan(inputs, plan, slots, heat, E, L, balance=ext_balance, class_costs=class_costs, buffer_rows=int(_buf))
    # formhp-slotcost-1026 (Basalt spread_experts: least load per speed): the peers' block is balanced by heat x the measured
    # time per touched expert of each peer -- one measured peer cost, so both 3080 weigh the same
    lp_costs = getattr(layer_plan, "costs", None)
    # formhp-v100-1106: per seat the reference peer cost x the card's heat weight (formhp_topology.peer_cost_scale; two reference
    # cards: {1: peer_us, 2: peer_us}, the table of before)
    from flliper.srt import formhp_topology as _topo_c
    from flliper.srt.formhp_layer_slots import cold_tiers_of as ls_cold_tiers_of, peer_cost_of as ls_peer_cost_of

    peer_cost = (ls_peer_cost_of(float(lp_costs.peer_us), _cards)
                 if lp_costs is not None and float(lp_costs.peer_us) > 0 else None)
    # nemochonk-1219 (e11): the buffer swap's BUFFER ROW.
    # The rows the plan bought stay what they are; the placement fills one less
    # per card and layer, the module is built with the bought rows (``local_expert_count`` -> ``BootPlan.rows_of``).
    _deal_capacity, _deal_layers = capacity, (None if layer_plan.is_uniform else layer_plan.layer_capacity())
    _arena_rows: Dict[int, List[int]] = {}
    _free_rows: Dict[int, int] = {}
    _taken_by: Dict[int, int] = {}   # nemochonk-1219 (e22b): places given up for buffer rows that a partner card's spare took
    _lent_rows: Dict[int, List[int]] = {}   # nemochonk-422b-1225 (FORMHP-PARTNER-LEND)
    _lent_note = ""
    if _buf:
        _gpu = [t for t in capacity if t != TIER_CPU]
        # the planner's rows per card and layer (clipped; per layer on a layer-slot plan); a layer a card has no row on has no buffer row
        _planned = {t: (np.full(L, int(capacity[t]), np.int64) if _deal_layers is None else np.asarray(_deal_layers[t], np.int64)) for t in _gpu}
        # nemochonk-1219 (e14): the rows each card BOUGHT beyond what the planner fills (the clip's rows; on a layer-slot plan the
        # unplaced expert-layers of its byte capacity) are its buffer rows -- free of charge. Only a card without them gives up a place.
        _bought_t = _tier_dict(_bought_slots)
        _units_t = _tier_dict(tuple(int(x) for x in plan.expert_layers)) if len(plan.expert_layers) == len(slots) else {}
        _places: Dict[int, np.ndarray] = {}
        # nemochonk-1219 (e22): on a layer-slot plan a card's unplaced expert-layers give the buffer row to AS MANY of its layers as they
        # reach -- e14 gave it to all its layers or to none (plan 20.12.: a 3080 with 27 spare expert-layers for 28 layers gave up
        # a place on EVERY layer, 84 experts lay cold where 30 must). A layer that still gives up a place is the one whose marginal expert
        # (the coldest the cards hold there, by the plan's heat as a share of the layer's) is coldest -- ``buffer_place_layers``.
        _P = (np.sum([_planned[t] for t in _gpu], axis=0).astype(np.int64) if _gpu else np.zeros(L, np.int64)) if _deal_layers is not None else None
        _share = layer_heat_shares(heat, E, L) if _deal_layers is not None else None
        for t in _gpu:
            _on = _planned[t] > 0
            if _deal_layers is None:
                _free_l = np.where(_on, min(int(_buf), max(0, int(_bought_t.get(t, 0)) - int(capacity[t]))), 0)   # the same on every layer
            else:
                _spare = max(0, int(_units_t.get(t, 0)) - int(_planned[t].sum()))                   # unplaced expert-layers of the card
                _give = buffer_place_layers(np.flatnonzero(_on), _spare, int(_buf), _P, _share)
                _free_l = np.where(_on, int(_buf), 0)
                _free_l[_give] = 0
                _P[_give] -= int(_buf)
            _rows = np.where(_on, _planned[t] + _free_l, 0)
            _places[t] = np.maximum(_rows - int(_buf), 0)
            _arena_rows[int(t)] = [int(x) for x in _rows.tolist()]
            _free_rows[int(t)] = int(_free_l.sum())
        if _deal_layers is not None:
            _taken_by = place_given_up_places(_gpu, _planned, _places, _arena_rows, _units_t,
                                              n_tp=len(slots) - int(inputs.external_cards or 0), share=_share)
        # a start without a heat record buys the same rows on every layer; its prompts stage like any other's, so it lends too, and from then on the placement counts per layer
        from flliper.srt import formhp_partner_lend as _fpl

        _lent_note = _fpl.why_none() or ("" if int(np.sum([_places[t] for t in _gpu])) < E * L else "every expert has a place on a card")
        _sm70 = sm70_tiers(_cards)
        _kinds = {int(t): int(t) in _sm70 for t in _gpu if t != TIER_HOST}
        if not _lent_note:
            _lent_rows, _lent_note = _fpl.plan_tails(_kinds, _places, model_dir=str(inputs.model_dir or ""),
                                                      row_bytes=None if getattr(inputs.geometry, "uniform_bytes", True) else tuple(int(b) for b in inputs.geometry.layer_bytes))
            for t, _per_l in _lent_rows.items():
                _places[t] = _places[t] - np.asarray(_per_l, np.int64)
        _lent_note += _fpl.bare_posts(_kinds, _lent_rows)
        # the record of the places (``BootPlan.slots_of`` without a layer): the planner's all-layer count less the places given up
        _deal_capacity = {t: max(0, int(capacity[t]) - int(_buf) + (int(_arena_rows[int(t)][int(np.argmax(_planned[t]))]) - int(_planned[t].max())))
                          for t in _gpu}
        _deal_capacity[TIER_CPU] = int(E) - sum(_deal_capacity.values())
        if _deal_layers is not None or _lent_rows:
            _deal_layers = {t: _places[t] for t in _gpu}
    tables = deal_placement(heat, _deal_capacity, E, L, heat_source=heat_source,
                            layer_capacity=_deal_layers,
                            peer_cost=peer_cost, cold_tiers=ls_cold_tiers_of(_cards))
    if _buf:
        capacity = dict(_deal_capacity)   # the record of the PLACES (BootPlan.slots_of); the rows are places + buffer rows
    loader_plan = None
    notes: List[str] = []
    # nemochonk-1221 (k41): the versions of the libraries the plan reads figures from -- the window compares the device's boot line with the
    # dry plan's and names a difference (K3⁵: the build box's flashinfer 0.6.14 against the device's 0.7.0 moved 2 expert-layers)
    notes.append(plan_library_line())
    # nemochonk-1220 (v100 S1): a cell an sm70 card cannot hold without changing a value (Mxfp4Spec.admit, counted by the host at the boot) is never
    # dealt to such a card -- it changes places with the nearest allowed expert of its layer; no special case, whatever admit refused
    _sm70_t = sm70_tiers(_cards)
    if _sm70_slot_note:
        notes.append(_sm70_slot_note)
    if no_ring and float(getattr(posts, "peer_cold_ring_gib", 0.0) or 0.0) > 0.0:
        _ring_mib = float(posts.peer_cold_ring_gib) * 1024.0
        notes.append(f"cold ring: none booked on cards {', '.join(f'{i} ({names[i]}, {k})' for i, k in sorted(no_ring.items()))} -- their expert kernel computes no cold row, they build no ring "
                     f"(FORMHP-PEERCOLD): {_ring_mib:.0f} MiB a card = {int(_ring_mib * 1048576.0 // inputs.geometry.expert_layer_bytes)} expert places more each")
    if tuple(getattr(inputs, "sm70_refused", ()) or ()) and _sm70_t:
        from flliper.srt.formhp_placement import keep_cells_off_tiers

        tables, _sm70_moved = keep_cells_off_tiers(tables, inputs.sm70_refused, _sm70_t, heat)
        notes.append(f"FORMHP-V100-ADMIT plan: {len(inputs.sm70_refused)} cell(s) never on an sm70 card (tiers {sorted(_sm70_t)}); "
                     + ("; ".join(f"layer {l_} expert {e_}: {TIER_NAME[t_]} -> {TIER_NAME[tp_]} (changed places with expert {p_})" for l_, e_, t_, p_, tp_ in _sm70_moved)
                        if _sm70_moved else "the deal had put none of them there"))
    # nemochonk-1219 (e25): the book holds what is BUILT. The VRAM ledger books a card's expert-layers from the plan's purchase
    # (``FormHPPlan.expert_layers``, ``formhp_vram_ledger.entries_for_card``); rows the clip gave up (and spare expert-layers no buffer row
    # took) are never built -- device 20.12.2026, the second 3080: "serve booked=20140 used=18237" with 199 bought and 183 + 1 rows
    # built, 1.9 GiB booked and never taken, i.e. no room for anything else (the K/V a 1M context needs). Lowered to the built rows only,
    # never raised; per-layer byte plans (GGUF) book their bytes as before.
    if len(plan.expert_layers) == len(slots) and getattr(inputs.geometry, "uniform_bytes", True):
        _built = []
        for _i, _t in enumerate(_tier_dict(slots)):
            _rows = _arena_rows.get(int(_t))
            _built.append(int(sum(int(x) for x in _rows)) if _rows is not None else int(tables.layer_counts(_t).sum()))
        # (e25b) only the cards whose expert module is BUILT from the plan's rows (the tensor-parallel set: ``local_expert_count`` /
        # ``rows_of``); an external card (a V100) sizes its own arena (its library, born with free rows the cascade restores into) and
        # keeps the booking of its purchase
        _n_tp_b = len(slots) - int(inputs.external_cards or 0)
        _el = tuple((min(int(b_), int(x_)) if i_ < _n_tp_b else int(x_)) for i_, (b_, x_) in enumerate(zip(_built, plan.expert_layers)))
        if _el != tuple(int(x) for x in plan.expert_layers):
            notes.append("booked expert rows = built rows: " + ", ".join(
                f"{TIER_NAME[_t]} {int(_el[_i])} of {int(plan.expert_layers[_i])} expert-layers bought"
                for _i, _t in enumerate(_tier_dict(slots)) if int(_el[_i]) != int(plan.expert_layers[_i]))
                + f" ({sum(int(a_) - int(b_) for a_, b_ in zip(plan.expert_layers, _el))} x {int(inputs.geometry.expert_layer_bytes) / 2**20:.1f} MiB "
                "never built -- the clip's rows / spare expert-layers no buffer row took: free VRAM, not booked; nemochonk-1219 e25)")
            plan = dataclasses.replace(plan, expert_layers=_el)
    # nemochonk-1220 (v100): a V100 seat of the GROUPED TurboMind form without headroom builds EXACTLY the
    # deal's places (finish_tier_modules: spare 0 unless the room switch is on AND the member swaps; the TurboMind arena takes its assignment) -- its
    # book holds them, like e25 for the tensor-parallel cards (e25b leaves the external cards whose library builds free rows: Qwen's NVFP4 form, a
    # swapping member). Device 20.12.2026: v100a bought 122 x 28 expert-layers, the deal placed 60 x 28 -- "serve booked=14506 used=8853".
    # The ledger prices these rows at the card's arena bytes (FormHPCard.slot_scale, formhp_vram_ledger.entries_for_card).
    _exact_t = sm70_exact_rows_tiers(_cards, inputs)
    if _exact_t and len(plan.expert_layers) == len(slots) and getattr(inputs.geometry, "uniform_bytes", True):
        _el2 = [int(x) for x in plan.expert_layers]
        _said = []
        for _i, _t in enumerate(_tier_dict(slots)):
            if int(_t) in _exact_t:
                _placed = int(tables.layer_counts(_t).sum())
                if _placed < _el2[_i]:
                    _said.append(f"{TIER_NAME[_t]} {_placed} of {_el2[_i]} expert-layers bought")
                    _el2[_i] = _placed
        if _said:
            notes.append("booked expert rows = built rows: " + ", ".join(_said) + " (a V100 seat of the grouped TurboMind form without headroom builds the "
                         "deal's places only, priced at its arena bytes; nemochonk-1220 v100)")
            plan = dataclasses.replace(plan, expert_layers=tuple(_el2))
    ledger_bytes = _ledger_bytes_of(inputs, plan, tables, mgeo, buffer_rows=int(_buf))
    if ledger_bytes:  # formhp-planfmt-1031: the host-RAM ledger counts the placement's own bytes (empty for NVFP4: byte-equal)
        plan = dataclasses.replace(plan, ledger_bytes=ledger_bytes)
    # the reason of a UNIFORM layer-slot plan stays in its own FORMHP-PLAN layer-slots line (layer_plan.source)
    del layer_note
    if int(inputs.external_cards):
        # formhp-v100-1106 S5c: the V100 peer loads at most its kernel form's experts per layer (formhp-v100-generic-1106: _v100_cap,
        # fast 128 / grouped = the model's) -- refused by name at the plan, not at the handshake
        _v100_max = _v100_cap(inputs)

        n_all = len(slots)
        for i in range(n_all - int(inputs.external_cards), n_all):
            t_ext = peer_tier(i - 1)
            worst = int(tables.layer_counts(t_ext).max())
            if worst > _v100_max:
                raise FormhpConstructError(f"external card {i} (tier {t_ext}) holds {worst} experts on a layer; the V100 peer loads at "
                                           f"most {_v100_max} -- give the TP cards more budget or the external cards fewer slots")
    if int(inputs.external_cards):
        # S5d: the room rebudget (formhp_layer_slots.rebudget_for_room) is NOT wired for boot 1 -- named
        notes.append("FORMHP-PLAN room-rebudget room_caps=none: rebudget_for_room not applied (boot 1); the external cards hold "
                     f"the rest by capacity, mirror pairs {list(inputs.prefill_mirror)}")
        _cpu_rest = int(tables.tier_totals().get(TIER_CPU, 0))
        _rows = tables.layer_counts(TIER_CPU)
        notes.append(f"FORMHP-PLAN cpu_rest expert_layers={_cpu_rest} (per layer {int(_rows.min())}..{int(_rows.max())}): the layers "
                     "whose rest exceeds the external cards' places keep a CPU rest (allowed)")
        for i in range(len(slots) - int(inputs.external_cards), len(slots)):
            if int(tables.tier_totals().get(peer_tier(i - 1), 0)) == 0:
                notes.append(f"FORMHP-PLAN external card {i} (tier {peer_tier(i - 1)}) holds 0 experts: its peer gets an empty "
                             "assignment (nothing to compute, no window traffic beyond the decode collect)")
    shares = tier_heat_shares(tables, heat)
    if shares:
        # formhp-int19-1026: the peers' block is dealt by balanced heat (balance_peer_block); this is the traffic
        # split the prior promises -- compare it with the live per-peer expert traffic of the boot.
        notes.append(
            "placement heat shares (of the prior, all layers): "
            + " ".join(f"{TIER_NAME[t]}={100.0 * v:.1f}%" for t, v in sorted(shares.items()))
            + ("; peers balanced by heat x measured peer cost per touched expert "
               f"({lp_costs.peer_us:.4g} us, both peers the same)" if peer_cost else "; peers balanced by heat")
        )
    notes.append("FORMHP-PEER-CARDS " + _topo_c.cards_line(_cards))
    if class_costs is not None:  # formhp-p1v100class-1107 (§3b): ON line = class costs + source + the plan-time effect
        notes.append(_class_cost_on_line(class_costs, ext_balance, class_note, slots, lp_costs))
    if inputs.with_loader_plan and inputs.model_dir:
        try:
            loader_plan = build_loader_plan(inputs.model_dir, plan, tables, inputs.geometry, posts,
                                            vision_built=inputs.vision_built is not False)
        except (LoaderPlanError, OSError, KeyError, ValueError) as exc:
            notes.append(f"loader plan NOT built: {type(exc).__name__}: {exc}")
    if inputs.capacity_override is not None:
        notes.append(f"slot counts OVERRIDDEN to {slots} (solver floor was {tuple(plan.slots)})")
    if vram_led is not None:
        from flliper.srt import formhp_vram_ledger as _fvl

        notes.append(
            f"VRAM ledger (formhp-vramledger-1029): per card floor user reserve {list(reserve)} + near-OOM "
            f"{_fvl.NEAR_OOM_MIB} + OOM step {[c.oom_step_mib for c in vram_led.cards]} = {[c.floor_mib for c in vram_led.cards]} "
            f"MiB deducted (budgets {[int(t) for t in inputs.budgets_mib]} -> {list(b)} MiB), corridor post 0; the user reserve "
            "stays free on every card"
        )
        notes.extend(vram_led.lines(plan.slots, old_plan_slots))  # "FORMHP-PLAN note: FORMHP-VRAMLEDGER PLAN card=..."
        try:   # nemochonk-1219 (q3): a copy-ahead that cannot run is named with the gate's own reason
            from flliper.srt import formhp_plan as _fp_ca

            _prof_ca = _fp_ca.model_profile()
            if _prof_ca.get("copy_ahead") is False:
                notes.append(f"copy-ahead slots 0: gate closed reason={_prof_ca.get('copy_ahead_why') or 'no_router'} (FORMHP-COPYAHEAD: the estimator "
                             "has no router for this model class -- no slot pair is ever allocated; formhp_copy_ahead.class_gate)")
        except Exception:  # noqa: BLE001 -- a note
            pass
        _fvl.set_plan(vram_led)
        try:  # §88 FORMHP-SLOTS: the host card's planned slots / floor / OOM step (plan - slots in the run = FEATURE-EFFECT slots-vs-plan)
            from flliper.srt import formhp_slots_budget as _sb88

            _sb88.set_plan(slots, vram_led.cards[0].floor_mib, vram_led.cards[0].oom_step_mib)
        except Exception:  # noqa: BLE001 -- an instrument
            pass
    elif any(reserve):
        notes.append(
            f"user reserve {list(reserve)} MiB deducted per card before the slots are bought (budgets "
            f"{[int(t) for t in inputs.budgets_mib]} -> {list(b)} MiB); the reserve stays free on every card"
        )
    if precision_note:
        notes.append(precision_note)
    if chunk_room_note:
        notes.append(chunk_room_note)
    if kv_top_note:
        notes.append(kv_top_note)
    if gdn_note:
        notes.append(gdn_note)
    notes.extend(rig_notes)
    if posts.hc_mix_transient_gib:
        # formhp-dense-1026 (formb22 OOM 26.10.): the hyper-connection mix's prefill transient is a named post of the 5090 (the
        # unblocked chain peaked at 1050 MiB at a 16384-row chunk and was in no post); the boot line carries the booked MiB
        from flliper.srt.environ import envs as _envs
        from flliper.srt.layers.hc_mix_transient import booking_note as _hc_note

        _g = mgeo if mgeo is not None else _fmg.SEED  # formhp-planer-rig-1026: the checkpoint's own mix geometry
        notes.append(_hc_note(int(inputs.prefill_chunk_tokens or PREFILL_GROWTH_MEASURED_ROWS),
                              int(_envs.FLLIPER_FORMHP_HC_MIX_BLOCK_MIB.get()), hc=int(_g.hc_count),
                              hidden=int(_g.hidden), lowrank=int(_g.hc_lowrank), act_bytes=int(_g.act_bytes)))
    if posts.ple_conv_transient_gib:
        from flliper.srt.layers.hc_mix_transient import ple_short_conv_note as _ple_note

        _gp = mgeo if mgeo is not None else _fmg.SEED  # formhp-planer-rig-1026: the checkpoint's own stream width
        notes.append(_ple_note(int(inputs.prefill_chunk_tokens or PREFILL_GROWTH_MEASURED_ROWS),
                               hc=max(1, int(_gp.hc_count)), hidden=int(_gp.hidden), act_bytes=int(_gp.act_bytes)))
    if inputs.vision_built is False and inputs.vision_lease:
        notes.append(
            f"vision tower LEASED on the HOST per image request (formhp-vision-lease-1026): no resident tower post "
            f"({plan.posts.vision_gib:.3f} GiB) and no ViT post are booked -- the host keeps {plan.slots[0]} slots (text-only "
            "count); per image the in-rank stage borrows host expert rows for the tower weights (host-RAM image, restore, "
            "checksum), the encode's work memory comes from the idle prefill transient"
        )
    elif inputs.vision_built is False:
        notes.append(
            f"vision tower NOT BUILT (--no-enable-multimodal / language_model_only): no vision post is booked "
            f"({plan.posts.vision_gib:.3f} GiB + encode transient {plan.posts.vision_transient_gib:.3f} GiB) -- the host "
            f"buys {plan.slots[0]} slots instead of "
            f"{int(math.floor((plan.expert_gib[0] - plan.posts.vision_gib - plan.posts.vision_transient_gib) / inputs.geometry.slot_gib))}; image "
            "requests are refused with HTTP 400 (text-only boot)"
        )
    elif inputs.vision_on == "host":
        notes.append(
            f"vision tower BUILT on the HOST (formhp-vision-1026: unsharded TP=1, rank-local, peers build none): "
            f"vision post {plan.posts.vision_gib:.3f} GiB + encode transient {plan.posts.vision_transient_gib:.3f} GiB "
            f"(largest image; a capped max_pixels shrinks it) booked on rank 0 -- the host buys {plan.slots[0]} slots "
            f"instead of {int(math.floor((plan.expert_gib[0] + plan.posts.vision_gib + plan.posts.vision_transient_gib) / inputs.geometry.slot_gib))}"
        )
    else:
        notes.append(f"vision post {plan.posts.vision_gib:.3f} GiB booked on peer2 (section 2.2 spec layout; Form B builds "
                     "the tower on the host -- vision_on='peer2' only reproduces the older plans)")
    if inputs.drafter != "mtp" and posts.mtp_gib:
        notes.append(
            f"MTP head {posts.mtp_gib:.3f} GiB (checkpoint mtp.*) is NOT booked and NOT loaded: drafter={inputs.drafter}, "
            "Qwen4Exp.weight_name_needed vetoes every mtp tensor before the read (no VRAM, no host RAM)"
        )
    if _buf:
        _geo = inputs.geometry
        _per = {t: [int(r) - int(tables.cap(t, l)) - (int(_lent_rows[t][l]) if t in _lent_rows else 0) for l, r in enumerate(rows)] for t, rows in _arena_rows.items()}
        _mib = {t: sum(n * int(_geo.bytes_of(l)) for l, n in enumerate(v)) / 2**20 for t, v in _per.items()}
        _n = sum(sum(v) for v in _per.values())
        _cpu = tables.layer_counts(TIER_CPU)
        notes.append(
            f"buffer rows: {_buf} per card and layer, {_n} rows on {len(_per)} cards x {L} layers ("
            + ", ".join(f"{TIER_NAME[t]} {sum(_per[t])} rows {_mib[t]:.1f} MiB" for t in sorted(_per))
            + f"; {sum(_mib.values()):.1f} MiB in all), BOUGHT with the cards' slots and NOT a place -- the buffer swap's landing row "
            f"(formhp_buffer_swap.BUFFER_ROWS; {_buf_why}); {sum(_free_rows.values())} of them are rows the cards bought beyond what "
            f"the model fills (no place given up: " + ", ".join(f"{TIER_NAME[t]} {_free_rows[t]}" for t in sorted(_free_rows))
            + f"), for the other {_n - sum(_free_rows.values())} the placement fills a place less"
            + (f" and {sum(_taken_by.values())} of those places went to a partner card's spare expert-layers instead of the cpu ("
               + ", ".join(f"{TIER_NAME[t]} {n}" for t, n in sorted(_taken_by.items()) if n) + "; nemochonk-1219 e22b)" if sum(_taken_by.values()) else "")
            + f"; the cpu tier holds "
            f"{int(_cpu.min())}..{int(_cpu.max())} experts per layer; {PLAN_BUFFER_ROWS_ENV}=0 = every bought row a place, as before")
        if _lent_note:
            notes.append(f"FORMHP-PARTNER-LEND {sum(sum(v) for v in _lent_rows.values())} rows of the partner cards hold no expert at the boot: a prefill stages in them, a decode fills them out of the RAM "
                         f"({_lent_note})" if _lent_rows else f"FORMHP-PARTNER-LEND none: {_lent_note}")
    elif _buf_why:
        notes.append(f"buffer rows: none ({_buf_why})")
    bp = BootPlan(inputs, plan, tables, capacity, heat_source, posts_source, loader_plan, notes, gdn_post=gdn_post,
                  layer_plan=layer_plan, heat=heat, measure_key=measure_key, vram_ledger=vram_led, arena_rows=_arena_rows,
                  buffer_rows=int(_buf), lent_rows=_lent_rows)
    if int(getattr(posts, "kv_top_booked_bytes", 0) or 0):
        bp.kv_top_tokens = int(_kvt_top)  # formhp-kvtop-plan-1106
    if inputs.prefill_mirror:
        bp.prefill_mirror_experts, bp.prefill_cpu_copies, line = plan_prefill_mirror(
            tables, inputs.prefill_mirror, holder_units=_holder_units(inputs, plan, slots, L), per_layer_cap=_v100_cap(inputs))
        notes.append(line)
    return bp


def _vram_ledger_for(inputs: BootInputs, reserve: Tuple[int, ...]) -> Optional[Any]:
    """formhp-vramledger-1029: the per-card booking of this boot (``formhp_vram_ledger.plan_ledger``), or None when the ledger
    is off (FLLIPER_FORMHP_VRAMLEDGER=0, ``inputs.vram_ledger`` False) or the caller brought its own posts."""
    from flliper.srt import formhp_vram_ledger as _fvl

    on = inputs.vram_ledger
    if on is None:
        on = inputs.posts is None and _fvl.enabled()
    if not on:
        _fvl.set_plan(None)
        return None
    key = _form_key_of(inputs)   # nemochonk-1221 (k41): the same derivation the profile's stored readings use
    return _fvl.plan_ledger(key=key, totals_mib=inputs.budgets_mib, user_reserve_mib=reserve,
                            roles=("host",) + ("peer",) * (len(inputs.budgets_mib) - 1),  # formhp-v100-1106: every card
                            boot=str(os.environ.get("FLLIPER_PDFLIP_BOOT_TAG", "") or ""),
                            names=tuple(inputs.card_names) if inputs.card_names else None,   # pf5l3b-1113: the external cards' seed OOM step is bound to the card NAME (removed LA12l)
                            cold_possible=_SOLVE_CTX.get("cold_possible"),          # nemochonk-1219 (q1)
                            cold_max=_SOLVE_CTX.get("cold_max"),                    # (q5)
                            arena_ends_mib=_SOLVE_CTX.get("arena_ends"),
                            pass_rows=int(inputs.prefill_chunk_tokens or PREFILL_GROWTH_MEASURED_ROWS),
                            peer_ladder_rungs=int(inputs.peer_ladder_rungs or 0))   # LA12l: the V100 members' graph pools are booked from the rung count


def _per_layer_expert_geometry(inputs: "BootInputs", mgeo: Any) -> "BootInputs":
    """formhp-expfmt-gguf-1030: a format that prices its layers differently (``ops.plan_layer_bytes``: GGUF, the ggml types per
    layer) gives the geometry its bytes per layer and ``expert_layer_bytes`` = their MAXIMUM (an all-layer rounding then books
    the largest layer -- a GGUF directory has no safetensors headers, and the NVFP4 seed of 2.76 MB would under-book its 3.48 MB
    layers).

    formhp-planfmt-1031: EVERY format is priced from its own bytes, never from the NVFP4 seed:
    * a checkpoint whose safetensors headers gave the expert bytes keeps them (the real bytes), raised to what the format books a slot
      at when that is more (arena slot > payload: ``ExpertFormat.plan_layer_bytes``) -- NVFP4 / INT4 g128 / AWQ g32: unchanged;
    * a checkpoint without headers (the geometry is still the seed's) takes ``plan_layer_bytes`` at ITS hidden / intermediate size
      -- an NVFP4 checkpoint of the seed's shape is the seed, byte-equal."""
    from flliper.srt import formhp_expert_format as _ef

    fmt = _ef.current()
    g0 = inputs.geometry
    h = int(getattr(mgeo, "hidden", 0) or 0) or int(inputs.hidden_size or 0) or 2560
    i = int(getattr(mgeo, "moe_intermediate", 0) or 0) or 640
    own = getattr(fmt.ops, "plan_layer_bytes", None) is not None
    # formhp-422b-1222: no header bytes read = the seed's layer count too: the MODEL's layers are the ones the format is asked for
    n_ask = int(getattr(mgeo, "num_layers", 0) or 0) if g0 == QWEN38_FLASH_NEXT_GEOMETRY else 0
    lb = tuple(int(fmt.plan_layer_bytes(h, i, l)) for l in range(n_ask or int(g0.num_layers))) if own else ()
    if len(set(lb)) > 1:  # per-layer prices (GGUF types): every layer at its own bytes, the largest as the solver's unit
        return dataclasses.replace(inputs, geometry=dataclasses.replace(
            g0, num_layers=len(lb), num_experts=(int(getattr(mgeo, "num_experts", 0) or 0) if n_ask else 0) or int(g0.num_experts), expert_layer_bytes=max(lb), layer_bytes=lb,
            source=f"expert format {fmt.name}: bytes per layer from the checkpoint's types (max {max(lb)}, min {min(lb)} B)"))
    price = int(lb[0]) if lb else int(fmt.plan_layer_bytes(h, i, None))
    if g0 == QWEN38_FLASH_NEXT_GEOMETRY:  # no header bytes read: the seed's NVFP4 constant must not price another format
        if price == int(g0.expert_layer_bytes):
            return inputs
        n_exp = int(getattr(mgeo, "num_experts", 0) or 0) or int(g0.num_experts)
        n_lay = int(getattr(mgeo, "num_layers", 0) or 0) or int(g0.num_layers)
        return dataclasses.replace(inputs, geometry=FormHPExpertGeometry(
            num_experts=n_exp, num_layers=n_lay, expert_layer_bytes=price,
            source=f"expert format {fmt.name} at the checkpoint's hidden {h} x intermediate {i}: {price} B per expert-layer "
                   "(no safetensors expert headers to read)"))
    if price > int(g0.expert_layer_bytes):  # headers read, the arena slot holds more than the payload: book the slot
        return dataclasses.replace(inputs, geometry=dataclasses.replace(
            g0, expert_layer_bytes=price,
            source=g0.source + f"; raised to the {fmt.name} arena slot {price} B (payload {int(g0.expert_layer_bytes)} B)"))
    return inputs


def _ledger_bytes_of(inputs: "BootInputs", plan: FormHPPlan, tables: PlacementTables, mgeo: Any, *,
                     buffer_rows: int = 0) -> Tuple[Tuple[str, int], ...]:
    """formhp-planfmt-1031: the host-RAM ledger's expert bytes from the REAL placement and the format's OWN rows -- ``(key, bytes)`` pairs
    for ``FormHPPlan.ledger_bytes``; only what differs from the all-layer rounding of the slot price is carried, so a plan of a format
    that prices every layer alike and whose CPU rows are its payload (NVFP4) stays byte-equal.

    * ``cold`` / ``host_copies``: per-layer formats (GGUF types per layer): sum over layers of the tier's count x THAT layer's CPU-row
      bytes (``ExpertFormat.cpu_layer_bytes``), not the largest layer's arena slot x the layer count (formb218: the ledger booked 39.53
      GiB cold against a 29.4 GiB CPU arena); a uniform format whose CPU rows are larger than the slot price (INT4 g128 / AWQ g32 in
      36 / 40-byte blocks per 64 values) books its rows;
    * ``peer_arena``: a format whose peers' arenas were MEASURED as the process's RssAnon (``ExpertFormat.peer_arena_rss_anon``: GGUF,
      formb218) -- the peers' expert bytes as their processes map them (see ``formhp_plan.host_ram_ledger``);
    * ``ple_table``: the checkpoint's own PLE table (GGUF ``per_layer_token_embd``), not the NVFP4 exports' 47.68 GiB."""
    from flliper.srt import formhp_expert_format as _ef

    fmt = _ef.current()
    geo = inputs.geometry
    L = int(geo.num_layers)
    h = int(getattr(mgeo, "hidden", 0) or 0) or int(inputs.hidden_size or 0) or 2560
    i = int(getattr(mgeo, "moe_intermediate", 0) or 0) or 640
    out: Dict[str, int] = {}
    try:
        cpu_b = [int(fmt.cpu_layer_bytes(h, i, l)) for l in range(L)]
        if not geo.uniform_bytes:
            out["cold"] = sum(int(tables.cap(TIER_CPU, l)) * cpu_b[l] for l in range(L))
            out["host_copies"] = sum(int(tables.cap(TIER_HOST, l)) * cpu_b[l] for l in range(L))
        elif max(cpu_b) != int(geo.expert_layer_bytes):
            eb = max(cpu_b)
            out["cold"] = int(plan.cold_slots) * L * eb
            out["host_copies"] = (int(plan.slots[0]) if plan.slots else 0) * L * eb
        if int(buffer_rows) > 0:
            # nemochonk-1219 (e11): the experts the buffer rows keep off the cards are CPU rows -- the cold post from the placement's own counts
            # (the plan's ``cold_slots`` is what the cards did not BUY)
            out["cold"] = sum(int(tables.cap(TIER_CPU, l)) * cpu_b[l] for l in range(L))
    except Exception as exc:  # noqa: BLE001 -- a format whose CPU rows cannot be priced here: the all-layer rounding, named
        logger.warning("FORMHP-PLAN host ledger: CPU-row bytes of format %s unavailable (%s: %s); the slot price stands", fmt.name,
                       type(exc).__name__, exc)
    from flliper.srt.layers.moe.gguf_layout import experts_source

    if fmt.peer_arena_rss_anon and experts_source(inputs.model_dir) == inputs.model_dir:
        # (experts out of a folder of their own are read straight into rows on the card, layers/quantization/gguf_rows: a start with 32 GiB of them on two partner cards had never less than 36.6 GiB free
        # where this post said there were none)
        _pts = [t for t in gpu_tiers_of(tables.capacity) if t != TIER_HOST]  # formhp-v100-1106: every partner card
        out["peer_arena"] = sum(sum(int(tables.cap(t, l)) for t in _pts) * int(geo.bytes_of(l)) for l in range(L))
    c = _gguf_census_of(inputs.model_dir)  # None unless the checkpoint IS a GGUF set
    if c is not None and c.ple_table:
        out["ple_table"] = int(c.ple_table)
    elif _checkpoint_has_no_ple(getattr(inputs, "model_dir", None)):
        # nemochonk-1220 (k36): a checkpoint WITHOUT a per-layer embedding table prices none -- a start of
        # Mistral Large 5 said "FORMHP-PLAN host RAM ledger: ple_table_gib=47.68 ... -> total 106.51 GiB of 125.7" -- Qwen4-Exp's table
        # (PLE_TABLE_GIB, the seed for an unread checkpoint) in the host ledger of a model that has no such table; the host account of
        # the same boot held 33.0 GiB. A ledger, never a gate (host RAM warns, never refuses) -- but the number the L2 is sized from.
        out["ple_table"] = 0
    return tuple(out.items())


def _checkpoint_has_no_ple(model_dir: Any) -> bool:
    """nemochonk-1220 (k36): the checkpoint declares its blocks and none is a per-layer embedding (Mistral Large 5's params.json). Any
    other checkpoint (unread, a GGUF without the table read, Qwen) keeps the ledger's seed. Never raises."""
    if not model_dir:
        return False
    try:
        from flliper.srt.configs.mistral_large_5 import declared_config_view

        # (DeepSeek-V4.1's Engram rows are read from the file, models/deepseek_v41._Fp8Table: no table in RAM)
        return declared_config_view(model_dir) is not None or _is_deepseek_v41(model_dir)
    except Exception:  # noqa: BLE001 -- a declaration read
        return False


def _layer_slot_plan(inputs: BootInputs, plan: FormHPPlan, slots: Tuple[int, ...], heat: Optional[np.ndarray],
                     E: int, L: int, balance: Any = None, class_costs: Any = None, buffer_rows: int = 0) -> Tuple[Any, str]:
    """formhp-layerslots-1026: the per-layer counts of every tier, or the uniform counts with the reason. Per layer needs
    the switch (default ON), no test override of the counts, a COUNTS prior and the plan's byte capacities."""
    from flliper.srt import formhp_layer_slots as ls

    uni = _tier_dict(slots)
    on = inputs.layer_slots
    if on is None:
        from flliper.srt.environ import envs

        on = bool(envs.FLLIPER_FORMHP_LAYER_SLOTS.get())
    why = ""
    if not on:
        why = "switched off (FLLIPER_FORMHP_LAYER_SLOTS=0)"
    elif inputs.capacity_override is not None:
        why = "slot counts overridden"
    elif heat is None:
        why = "no heat prior"
    elif len(plan.expert_layers) != len(slots):
        why = "the plan carries no byte capacity per card"
    else:
        counts, how = ls.prior_is_counts(inputs.heat_prior, heat)
        if not counts:
            why = f"the prior is not routed counts ({how})"
    if why:
        lp = ls.uniform_layer_slots(uni, L, E, source=f"uniform ({why})")
        if heat is not None:
            g0 = np.full(L, sum(uni.values()), np.int64)
            lp.metrics.update({f"after_{k}": v for k, v in
                               ls.expected_cold(heat, g0, top_k=inputs.top_k, rows=inputs.instrument_rows).items()})
        return lp, f"layer slots UNIFORM: {why}"
    units = _tier_dict(plan.expert_layers)
    if int(inputs.external_cards):
        # S5c: the external cards' expert-layers = what the TP cards cannot hold (every expert-layer once, the CPU tier empty)
        ul = fill_external(tuple(int(x) for x in plan.expert_layers), int(inputs.external_cards), E * L, inputs.prefill_mirror,
                           balance=balance)
        units = _tier_dict(ul)
    geo = plan.geometry
    byte_kw = {}
    if not geo.uniform_bytes and len(plan.expert_bytes) == len(slots):  # formhp-expfmt-gguf-1030: per-layer prices (GGUF types)
        byte_kw = dict(layer_bytes=tuple(int(b) for b in geo.layer_bytes), cap_bytes=_tier_dict(plan.expert_bytes))
    from flliper.srt import formhp_tier_cost as tc

    # formhp-slotcost-1026: the window objective prices every tier with THIS rig's measured costs (fixed per request + per
    # touched expert at the measured decode rows, FORMHP-TIER-COST store), else the explicit override / prior meta / seed
    # F3 (hostslots-flach-1106): the lend the chunk room is expected to make (learned from the store's measured fresh lends of this key), priced
    # as the victims the HEAT-LADDER takes from the host's coldest end; no history = none (named in the LEND-AWARE plan line)
    lend_rows, lend_note = 0, "off (FLLIPER_FORMHP_LEND_AWARE=0)"
    if ls.lend_aware_on():
        try:
            from flliper.srt.formhp_plan import expert_layer_bytes as _elb

            lend_rows, lend_note = tc.plan_lend_rows(inputs.model_dir, inputs.budgets_mib, int(units[TIER_HOST]), int(_elb()))
        except Exception as _e:  # noqa: BLE001 -- the plan is never lost for its lend assumption
            lend_rows, lend_note = 0, f"off ({type(_e).__name__}: {_e})"
    _pr, _pr_how = _plan_rows(inputs)
    costs = tc.plan_costs(inputs.heat_prior, inputs.model_dir, inputs.budgets_mib,
                          rows_hint=_pr, rows_how=_pr_how,   # §71 F1 + v16: EVERY source priced at the boot's decode rows, never the store's
                          num_layers=L)   # nemochonk-1219 (e18): the lines of the peers' points -- is a card tier's slope a measurement?
    if costs is not None:
        # formhp-v100-1106: unequal partner cards (FLLIPER_FORMHP_PEER_CARDS) scale the reference card's measured peer costs per
        # seat; identical cards return the very same costs object (the v2 plan unchanged)
        _pt = [t for t in ls.gpu_tiers_of(units) if t != TIER_HOST]
        # formhp-p1v100class-1107: the card CLASSES' measured costs (FORMHP-TIER-COST peer / peer_classes) replace the link-rate guess of
        # the per-seat scales; seeds / no store entry: the topology scales as before (``class_costs.measured`` False)
        _cs = class_costs.seat_scales() if (class_costs is not None and class_costs.scales_ready
                                            and len(class_costs.seat_class) == len(_pt)) else None
        costs = ls.with_peer_cards(costs, _peer_cards(len(_pt)), units=[units[t] for t in _pt], seat_scale=_cs)
    _caps = {}
    if int(inputs.external_cards):
        _vmax = _v100_cap(inputs)
        n_all = len(slots)
        _caps = {peer_tier(i - 1): _vmax for i in range(n_all - int(inputs.external_cards), n_all)}  # S5e: <= 128 per V100 layer
    # nemochonk-422b-1225: how many places a layer needs, by what the last boot's rounds used (the file beside the heat; FLLIPER_FORMHP_SLOT_USE=0 = by the heat)
    use, use_note = None, f"{ls.SLOT_USE_ENV}=0"
    if byte_kw:
        use_note = "the layers cost different bytes"
    elif sum(units.values()) >= E * L:
        use_note = ""                                      # every expert has a row on a card
    elif ls.slot_use_on():
        use, use_note = ls.read_slot_use(ls.slot_use_path(inputs.heat_prior), L, E)
    if use is not None:
        n_buf = min(E - 1, int(buffer_rows) * sum(1 for u in units.values() if int(u) > 0))     # a card's buffer row holds no expert: the n-th row of a layer is its (n - n_buf)-th place
        use = np.concatenate([np.repeat(use[:, :1], n_buf, axis=1), use[:, :E - n_buf]], axis=1)
    lp = ls.allocate_layer_slots(heat, units, num_experts=E, uniform_slots=uni, top_k=inputs.top_k,
                                 lend_rows_hint=lend_rows, lend_note=lend_note,
                                 rows=inputs.instrument_rows, source=f"heat prior ({how})",
                                 costs=costs, layer_caps=_caps or None, host_floor=_host_layer_floor(geo, L), cold_use=use, **byte_kw)
    lp.slot_use = use_note
    return lp, ""


def _host_layer_floor(geo: Any, n_layers: int) -> int:
    """qwen-v100-1223: the fewest experts the plan leaves on the host in ANY layer. ``FLLIPER_FORMHP_HOST_LAYER_FLOOR`` = a number (1 = no bound, as before) or "" = what the arena's virtual headroom
    needs (``formhp_va_head.layer_floor``: below it a layer's tail cannot be unmapped at its birth and the headroom of every layer behind it is off for the whole boot); only the NVFP4 experts have
    that headroom. Never raises."""
    raw = str(os.environ.get("FLLIPER_FORMHP_HOST_LAYER_FLOOR", "") or "").strip()
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            logger.warning("FLLIPER_FORMHP_HOST_LAYER_FLOOR=%r is no whole number: not used", raw)
    try:
        from flliper.srt import formhp_expert_format as _ef
        from flliper.srt import formhp_va_head as _vh

        if str(getattr(_ef.current(), "name", "")) != "nvfp4":
            return 1
        by = [int(geo.bytes_of(l)) for l in range(int(n_layers))]
        return _vh.layer_floor(min(by), sum(by))
    except Exception as exc:  # noqa: BLE001 -- the plan as before
        logger.warning("FORMHP-PLAN: no bound on the host's experts per layer (%s: %s)", type(exc).__name__, exc)
        return 1


def _topo_cold(cards) -> Tuple[int, ...]:
    from flliper.srt import formhp_topology as _topo

    return _topo.cold_seats(cards)


def _topo_static(cards) -> Tuple[int, ...]:
    from flliper.srt import formhp_topology as _topo

    return _topo.static_seats(cards)


def swap_static_seats(cards) -> Tuple[int, ...]:
    """formhp-v100-1106 S7: the partner seats whose experts the cascade does not move -- ``PeerCard.swaps`` False, AND every seat with
    ``prefill`` False (a decode-only card): its prefill hits have only boot-time routes (a mirror or a CPU prefill copy, S5e), so an
    expert swapped INTO its tier would have no prefill route at all (nobody computes it in a prefill window). formhp-pfcompact-1106:
    a seat that takes prefill rows -- full or COMPACT (the x4 V100 at prefill=1, rows=compact) -- computes its own experts in prefill
    windows, so it swaps. The v2 pair: ``static_seats`` exactly (both 3080s take prefill rows)."""
    from flliper.srt import formhp_topology as _topo

    st = set(_topo.static_seats(cards))
    st |= {s for s, c in enumerate(cards) if not bool(getattr(c, "prefill", True))}
    # formhp-v100-up-1107: a raw-format (int4 / FP8 / MXFP4) V100 releases its experts by a receipt and the HOST lands them from its own source; a host
    # without its own arena form of the format cannot -> those external seats are static for the planner (the same predicate the join asks)
    ext = {s for s, c in enumerate(cards) if getattr(c, "kernel", "") == _topo.KERNEL_SM70_NVFP4_FP16}
    if ext:
        try:
            from flliper.srt.layers.moe import formhp_v100_host as _vh

            why = _vh.raw_up_blocker()
        except Exception as exc:  # noqa: BLE001 -- the predicate itself failed: NOT "no blocker" (the plan would book a swap seat the join makes static)
            why = f"the raw-format predicate raised {type(exc).__name__}: {exc}"
        if why is not None:
            if not _JOIN_STATIC_SAID.get("plan") == why:
                _JOIN_STATIC_SAID["plan"] = why
                logger.warning("FORMHP-V100-UP seats %s serve static: %s", sorted(ext), why)
            st |= ext
    # formhp-v100-up-1107: what only the JOIN could decide (a swap section that cannot be built: the GGUF payload layout vs the host codec, a failed
    # raw-format source) was reported by the join (:func:`note_join_static_seat`) BEFORE the cascade is wired -- the one set every planner reads
    st |= set(_JOIN_STATIC)
    return tuple(sorted(st))


#: seat -> why: seats the external JOIN made static (event, written by formhp_v100_host.ExternalJoin._swap_for; read by swap_static_seats). The join
#: runs in construct_rank BEFORE construct_host wires the cascade, so the tier class table, the room tiers, the ladder and the V100 reserve all see it.
_JOIN_STATIC: Dict[int, str] = {}
_JOIN_STATIC_SAID: Dict[str, str] = {}


def note_join_static_seat(seat: int, why: str) -> None:
    """The external join found this partner seat cannot take swaps (named). From now on :func:`swap_static_seats` / :func:`external_swap_seats` /
    :func:`swap_link_rates` leave it out, the cascade's tier class table makes it STATIC and :func:`_wire_v100_room` books no reserve for it."""
    if _JOIN_STATIC.get(int(seat)) != str(why):
        _JOIN_STATIC[int(seat)] = str(why)
        logger.warning("FORMHP-V100-JOIN seat %d is STATIC for the planner: %s", int(seat), why)


def join_static_seats() -> Dict[int, str]:
    return dict(_JOIN_STATIC)


def reset_join_static() -> None:
    _JOIN_STATIC.clear()
    _JOIN_STATIC_SAID.clear()


def sm70_tiers(cards) -> frozenset:
    """nemochonk-1220 (v100 S1): the partner TIERS of the sm70 cards of this boot (``PeerCard.kernel`` sm70: the V100s, members or external) -- the cards whose fp16
    arithmetic cannot hold an MXFP4 scale below 2^-24 (``BootInputs.sm70_refused``)."""
    from flliper.srt import formhp_topology as _topo

    return frozenset(int(peer_tier(s)) for s, c in enumerate(cards) if getattr(c, "kernel", "") == _topo.KERNEL_SM70_NVFP4_FP16)


def sm70_slot_scaled(cards: Sequence[Any], inputs: Any) -> Tuple[List[Any], str]:
    """nemochonk-1220 (v100 S1): ``cards`` with the sm70 cards' ``slot_scale`` = their TurboMind arena bytes of one expert (``formhp_v100_forms.arena_expert_bytes``
    of the checkpoint's V100 form) over the plan's slot (``inputs.geometry.expert_layer_bytes``) -- the plan buys what the card's arena holds (gebucht >= belegt).
    Unchanged (and "" as the note) without an sm70 card, without a readable checkpoint, for a form whose arena slot is the plan's, or a scale <= 1."""
    cards = list(cards)
    if not cards or not getattr(inputs, "model_dir", ""):
        return cards, ""
    try:
        seats = sm70_tiers(_peer_cards(len(cards) - 1))
        from flliper.srt.layers.moe import formhp_v100_forms as _F

        if not seats or not _F.readable(str(inputs.model_dir)):
            return cards, ""
        sel = _F.select_for_checkpoint(str(inputs.model_dir))
        ab = _F.arena_expert_bytes(sel)
        base = int(getattr(inputs.geometry, "expert_layer_bytes", 0) or 0)
    except Exception:  # noqa: BLE001 -- the V100 cap of the plan names a refused selection itself (_v100_cap)
        return cards, ""
    if not ab or not base or ab <= base:
        return cards, ""
    scale = float(ab) / float(base)
    ranks = {s + 1 for s in range(len(cards) - 1) if int(peer_tier(s)) in seats}
    out = [dataclasses.replace(c, slot_scale=scale) if int(c.rank) in ranks else c for c in cards]
    return out, (f"FORMHP-V100-SLOT the sm70 cards (ranks {sorted(ranks)}) buy their slots at their arena bytes: {ab} B an expert ({sel.format} {sel.form}, kind "
                 f"{getattr(sel, 'kind', '?')}: the TurboMind stage's scale field) against the plan's {base} B -> x{scale:.4f}")


def sm70_exact_rows_tiers(cards: Sequence[Any], inputs: Any) -> frozenset:
    """nemochonk-1220 (v100): the sm70 tiers whose arena holds EXACTLY the deal's places -- the checkpoint's V100 form is the grouped TurboMind one (its
    slot is the card's own arena bytes: ``formhp_v100_forms.arena_expert_bytes``) and the seat has no headroom (``finish_tier_modules`` builds it with
    spare 0 unless ``formhp_v100_room.switch_on()`` AND ``formhp_onecat_tier.member_swaps_for``). Empty without such a card or checkpoint (Qwen's NVFP4
    form: its library builds free rows)."""
    seats = sm70_tiers(cards)
    model_dir = str(getattr(inputs, "model_dir", "") or "")
    if not seats or not model_dir:
        return frozenset()
    try:
        from flliper.srt import formhp_v100_room as _vr
        from flliper.srt.layers.moe import formhp_onecat_tier as _OT
        from flliper.srt.layers.moe import formhp_v100_forms as _F

        if not _F.readable(model_dir) or _F.arena_expert_bytes(_F.select_for_checkpoint(model_dir)) is None:
            return frozenset()
        if _vr.switch_on() and _OT.member_swaps_for(model_dir):
            return frozenset()
    except Exception:  # noqa: BLE001 -- unreadable: the plan of before (the capacity booked)
        return frozenset()
    return seats


#: nemochonk-1220 (v100 S1): the cells of THIS process's boot no sm70 card may hold (the plan's ``BootInputs.sm70_refused``) -- read by the exchange (fixed cells)
def sm70_refused_of_process() -> Tuple[Tuple[int, int], ...]:
    got = _PROCESS_BOOT
    if got is None:
        return ()
    return tuple((int(a), int(b)) for a, b in (getattr(got[0].inputs, "sm70_refused", ()) or ()))


def external_swap_seats(cards) -> frozenset:
    """formhp-v100-1106 S7: the seats of external partner cards that TAKE swaps (a V100: ``PeerCard.kernel`` sm70, not in
    :func:`swap_static_seats`) -- their moves go through the host-RAM mailbox only (no BAR1 / direct lane: the arena is not Marlin)."""
    from flliper.srt import formhp_topology as _topo

    static = set(swap_static_seats(cards))
    return frozenset(s for s, c in enumerate(cards)
                     if getattr(c, "kernel", "") == _topo.KERNEL_SM70_NVFP4_FP16 and s not in static)


def peer_headroom_for(boot: Any, cards: Sequence[Any], seats: Optional[Sequence[int]] = None) -> Tuple[Dict[int, int], Dict[int, List[int]], str]:
    """formhp-z2b-1116 PEER HEADROOM of the boot plan, for ANY partner card (``formhp_v100_room.peer_headroom``): per seat the slots the plan BOUGHT (``plan.slots[seat + 1]``) less its fullest
    layer, 0 for a full card. A pure function of the plan: the host (``_wire_v100_room``: ``add_spare_slots``) and the card's rank (``finish_tier_modules``: ``build_tier_experts(spare=)``)
    call THIS on the same plan -- one number, no handshake. Only a card whose arena can be born with free rows takes it (a 1cat card's library, ``spare=``; its per-layer cut is the kernel's
    ``_v100_cap``); a Marlin card (3080: one exportable VMM allocation per layer, born full) answers 0 with the named reason, so their arenas, rows and ``_caps`` are untouched (the 3080 homes are listed as lend targets once the room is wired -- ``lend_tiers_3080`` -- they are full: 0 free homes). A boot with overridden
    slot counts bought exactly what it placed."""
    from flliper.srt import formhp_topology as _topo
    from flliper.srt import formhp_v100_room as _vr
    from flliper.srt.formhp_placement import peer_tier

    asked = None if seats is None else [int(s) for s in seats]
    # formhp-v100homes-1118: the homes-by-need move depends on EVERY partner seat -- the rank (asking for itself) and the host (asking for all) compute over ALL seats and
    # return the asked ones, so both sides book the same homes (a divergence = the host lends onto rows the arena does not have: NACKs)
    seats = list(range(len(cards)))
    override = getattr(boot.inputs, "capacity_override", None) is not None
    counts = {s: [int(x) for x in boot.tables.layer_counts(peer_tier(s)).tolist()] for s in seats}
    # (an explicit capacity override bought exactly what each layer placed: the LAYER-WISE headroom of formhp-z2r4-1116 must stay 0 there, so ``bought`` is the SMALLEST layer then)
    bought = {s: (min(counts[s]) if override else (max(counts[s]) if len(boot.plan.slots) <= s + 1 else int(boot.plan.slots[s + 1]))) for s in seats}
    one_cat = {s for s in seats if getattr(cards[s], "kernel", "") == _topo.KERNEL_SM70_NVFP4_FP16}
    cap = {s: (_v100_cap(boot.inputs) if s in one_cat else int(boot.tables.tier_of.shape[1])) for s in seats}   # the kernel's per-layer cut; a Marlin card has none (cut at the model's experts)
    why = {s: "arena born full (Marlin: one exportable VMM allocation per layer)" for s in seats if s not in one_cat}
    if _vr.arena_in_one_piece() and not str(os.environ.get(_vr.SPARE_ENV, "") or "").strip():      # (a number the start names is what every layer gets, its memory with it)
        why.update({s: "arena in one piece, every row with its memory: its free rows are the ones the plan bought (FORMHP-V100-BUFFER-ROWS)" for s in one_cat})
    # formhp-v100homes-1118: what each layer needs beyond the boot's card rows -- its CPU experts of the boot map plus one buffer row per card (the Soll keeps one free per card and layer)
    try:
        from flliper.srt.formhp_placement import TIER_CPU as _TC

        n_cards = len(cards) + 1
        need = [int(x) + n_cards for x in boot.tables.layer_counts(_TC).tolist()]
    except Exception:  # noqa: BLE001 -- no CPU counts: the uniform homes as before
        need = None
    spare, per, note = _vr.peer_headroom_reserve(seats, counts, bought, cap, why, need=need)
    if asked is not None:
        spare = {s: v for s, v in spare.items() if int(s) in asked}
        keep_t = {int(peer_tier(s)) for s in asked}
        per = {t: v for t, v in per.items() if int(t) in keep_t}
    return spare, per, note


def v100_buffer_rows(boot: Any, tier: int) -> Optional[List[int]]:
    """nemochonk-422b-1225: the rows a layer a V100 member's arena is born with beyond its experts BECAUSE THE PLAN BOUGHT THEM as buffer rows (``boot.arena_rows`` less the places), None = none / it
    takes no swaps / the switch is off. A pure function of the plan and the environment: the card's rank builds them (:func:`finish_tier_modules`), the host books them as free homes -- one answer.

    Seen on the 422B: the plan booked 1 613 rows a V100 and 285 MiB for 36 of them, the library built 1 577 (``spare 0``), the host counted the 36 as free, and with no wired room
    (``FORMHP-V100-ROOM OFF (peer headroom 0)``) the exchange did not know the cards at all: 577 427 moves in 81 minutes, none of or onto a V100 -- 3 154 of 8 099 places on cards kept the
    experts of the boot."""
    from flliper.srt.layers.moe.formhp_ram_rule import XCHG_V100_ENV, xchg_v100_on

    rows = (getattr(boot, "arena_rows", None) or {}).get(int(tier))
    if rows is None or not xchg_v100_on():
        return None
    try:
        from flliper.srt import formhp_v100_room as _vr
        from flliper.srt.layers.moe import formhp_onecat_tier as _OT

        if not _vr.switch_on() or not _OT.member_swaps_for(str(getattr(boot.inputs, "model_dir", "") or "")):
            return None
        from flliper.srt.formhp_placement import peer_seat

        _per = peer_headroom_for(boot, _peer_cards(len(boot.inputs.budgets_mib) - 1), [int(peer_seat(int(tier)))])[1]
        if any(int(n) > 0 for n in _per.get(int(tier), ())):
            return None                                    # a card born with free homes: its buffer row is one of them, the room books them (_wire_v100_room)
    except Exception as exc:  # noqa: BLE001 -- unreadable on one side is unreadable on the other: no rows, named
        logger.warning("%s: the V100s' buffer rows are not decided (%s: %s) -- none are built, the V100s keep their experts", XCHG_V100_ENV, type(exc).__name__, exc)
        return None
    free = [max(0, int(r) - int(boot.tables.cap(int(tier), l))) for l, r in enumerate(rows)]
    return free if any(free) else None


def _book_buffer_rows(driver: Any, boot: Any, cards: Sequence[Any]) -> None:
    """nemochonk-1219 (e11): the partners' arenas were built with the plan's buffer rows behind their boot occupancy -- the driver's ``_caps`` (a 3080's rows = its occupancy) learns them the way a
    V100's reserve places are told (``add_spare_slots``); the 5090's ``_cap`` reads its block's rows. nemochonk-422b-1225: a V100's only where its rank builds them (:func:`v100_buffer_rows`), and
    the driver knows which cards those are (``v100_buffer_rows``: they exchange with the RAM)."""
    rows, sm70 = getattr(boot, "arena_rows", None) or {}, sm70_tiers(cards)
    for t in sorted(int(x) for x in driver.seat_of_tier):
        if t not in rows:
            continue
        free = v100_buffer_rows(boot, t) if t in sm70 else [max(0, int(r) - int(boot.tables.cap(t, l))) for l, r in enumerate(rows[t])]
        if free is not None:
            driver.add_spare_slots(t, free)
            if t in sm70:
                driver.v100_buffer_rows = (*(getattr(driver, "v100_buffer_rows", None) or ()), t)


def _wire_v100_room(driver: Any, executor: Any, rt: Any, boot: Any, cards: Sequence[Any], ext_seats: Any, reserve: Any = None) -> None:
    """formhp-v100-room-1106: the swapping V100 seats' reserve places (the cascade's free homes of their tiers + the handshake's
    ``spare_per_layer`` via ``rt.v100_spare_by_seat``), the room job's tiers (faster link first) and the ladder's tiers. Only with
    external partners (FLLIPER_FORMHP_EXTERNAL_PEERS > 0); FLLIPER_FORMHP_V100_ROOM=0 = reserve 0 (bisect only), the v2 rig never
    gets here. Never raises: a failure is named and leaves the V100 swaps as before (spare 0, no room job).

    ``reserve`` (formhp-v100-1106 join before the attach): the ``(spare, per, note)`` that :func:`v100_room_reserve` computed in
    ``construct_rank`` BEFORE the V100 handshakes (they carry its spare per seat) -- taken as is, so the host's free homes and the
    V100's ``spare_per_layer`` are one number; ``False`` = that computation failed (the handshakes carry no reserve -> none wired
    here either); None = compute it here (no join in this construction: tests, a host without external join)."""
    from flliper.srt import formhp_v100_room as _vr

    general = False
    if not _ext_room_armed(_vr):
        # formhp-z2b-1116: no external partner PROCESS -- the partner cards are TP-world ranks (the V100 members). The room is wired by what the plan BOUGHT for them: the peer headroom, any card.
        general = bool(_vr.switch_on()) and reserve is None
        if not general:
            logger.info("%s OFF (%s=0 or no external partner): no reserve, the lend victims go to the CPU tier", _vr.MARK, _vr.ENV)
            return
    if reserve is False:
        logger.error("%s not wired: the reserve before the V100 handshakes failed (see the line above); spare 0, the lend victims go "
                     "to the CPU tier", _vr.MARK)
        return
    try:
        seats = sorted(int(s) for s in ext_seats)
        if general:
            reserve = peer_headroom_for(boot, cards)
            logger.info("%s peer headroom: %s", _vr.MARK, reserve[2])
            # nemochonk-1223: every swapping seat (``ext_seats`` has no static one), also a card the plan filled to its last row. Only those with a free place were taken: the Qwen's start of
            # 23.12. (2639e5248a, a plan with the same count on every layer) bought the x16 V100 exactly full -- "external partner seats [3]" -- and with it out of the chain the ladder
            # counted 85 partner rows a layer too few and emptied layers 0-6 for the seats (478 experts on the CPU for 25 s), no expert of that card moved in the whole boot, and the exchange took
            # its 4 001 experts for the CPU's (212 165 loads dropped at the switch). A full card has a buffer row again as soon as its coldest expert goes to the next one
            if not any(int(reserve[0].get(int(s), 0)) > 0 for s in seats):
                logger.info("%s OFF (peer headroom 0 on every partner card): no reserve, the lend victims go to the CPU tier", _vr.MARK)
                return
            for s_ in seats:   # the host's side of the comparison line (the card's rank prints the same crc)
                logger.info("%s", _vr.headroom_fingerprint(s_, reserve[0][s_], reserve[1][peer_tier(s_)], "host"))
            reserve = ({s: reserve[0][s] for s in seats}, {peer_tier(s): reserve[1][peer_tier(s)] for s in seats}, reserve[2])
        if reserve is not None:
            spare, per, note = reserve
            # the reserve was computed BEFORE the handshakes: a seat the join then made static (note_join_static_seat) keeps no reserve
            tiers = {int(peer_tier(s)) for s in seats}
            dropped = sorted(int(k) for k in spare if int(k) not in seats)
            spare = {k: v for k, v in dict(spare).items() if int(k) in seats}
            per = {t: pl for t, pl in dict(per).items() if int(t) in tiers}
            if dropped:
                logger.info("%s: no reserve for the seats %s (static since the join)", _vr.MARK, dropped)
        else:
            # the cascade's host mirror of the boot map
            spare, per, note = _v100_boot_reserve(_vr, np.asarray(executor.tables.tier_of), boot, cards, seats)
        for t, pl in per.items():
            driver.add_spare_slots(int(t), pl)
        order = sorted(seats, key=lambda s: (-float(getattr(cards[s], "link_gbs", 0.0) or 0.0), s))
        driver.room_tiers = tuple(int(peer_tier(s)) for s in order)
        driver.v100_room = True
        from flliper.srt.layers.moe.formhp_swap_cascade import _peer_tiers_obj

        executor.ladder_tiers = tuple(int(t) for t in _peer_tiers_obj(executor))
        rt.v100_spare_by_seat = dict(spare)
        logger.info("%s", _vr.on_line(spare, {int(s): int(peer_tier(s)) for s in seats}, per, note, executor.ladder_tiers))
        try:   # formhp-opferkette-1110: the lend victims' fixed chain (3080 -> v100a -> v100b -> CPU) -- its ON line, once per boot
            from flliper.srt import formhp_lend_cascade as _lc

            logger.info("%s", _lc.on_line(driver.lend_chain(drv_order=False)))
        except Exception as exc2:  # noqa: BLE001 -- named; the chain itself does not depend on the line
            logger.warning("FORMHP-LEND-CASCADE ON line not written (%s: %s)", type(exc2).__name__, exc2)
    except Exception as exc:  # noqa: BLE001 -- named; the V100 swaps run as before (spare 0)
        logger.error("%s not wired (%s: %s): spare 0, the lend victims go to the CPU tier", _vr.MARK, type(exc).__name__, exc)


def _lend_room_seats(driver: Any, ext_all: Tuple[int, ...]) -> Tuple[int, ...]:
    """formhp-z2b-1116: the partner seats the FORMHP-LEND-VICTIMS topology names as lend targets: the external processes' seats, and -- with no external process -- the seats of the room
    tiers the peer headroom wired (TP-world ranks)."""
    if ext_all or not bool(getattr(driver, "v100_room", False)):
        return tuple(ext_all)
    sot = getattr(driver, "seat_of_tier", None) or {}
    return tuple(sorted(int(sot[int(t)]) for t in getattr(driver, "room_tiers", ()) if int(t) in sot))


def _room_off_reason(vr: Any) -> str:
    """formhp-z2b-1116: why the lend room is not wired, named for the FORMHP-LEND-VICTIMS ON line (the switch; a legacy external reserve that failed; or no partner card has peer headroom)."""
    if not vr.switch_on():
        return f"{vr.ENV}=0"
    return "reserve failed, see FORMHP-V100-ROOM" if vr.armed() else "no partner card has peer headroom (plan bought no free arena rows), see FORMHP-V100-ROOM"


def _ext_room_armed(vr: Any) -> bool:
    return bool(vr.armed())


def room_plan_start_mib(boot: Any) -> Tuple[float, str]:
    """formhp-room-plan-start-1106 (F6): the chunk room's priced lend of this boot's chunk -> (MiB, note): CHUNK-FIT's plan price of a
    ``prefill_chunk_tokens``-row chunk (``formhp_chunk_fit.plan_need_bytes``, from the plan geometry) less the decode allocator cache the
    plan books fixed (``chunk_room_posts``: the rest is lent from the host slots at run time). (0, why) when it cannot be priced."""
    try:
        from flliper.srt import formhp_chunk_fit as _cf

        rows = int(getattr(boot.inputs, "prefill_chunk_tokens", 0) or PREFILL_GROWTH_MEASURED_ROWS)
        need = _cf.plan_need_bytes(rows) / float(2 ** 20)
        booked = float(getattr(boot.plan.posts, "allocator_cache_gib", 0.0) or 0.0) * 1024.0
        lend = max(0.0, need - booked)
        return lend, (f"plan: CHUNK-FIT price of a {rows}-row chunk {need:.0f} MiB less the booked decode cache {booked:.0f} MiB "
                      f"= {lend:.0f} MiB")
    except Exception as exc:  # noqa: BLE001 -- no start size; the reserve stays at the ring minimum (named in its note)
        return 0.0, f"plan start not priced ({type(exc).__name__}: {exc})"


def _v100_boot_reserve(vr: Any, tier_of: Any, boot: Any, cards: Sequence[Any], seats: Sequence[int]):
    from flliper.srt.formhp_plan import expert_layer_bytes as _elb

    return vr.boot_reserve(np.asarray(tier_of), cards, [int(s) for s in seats], model_dir=str(boot.inputs.model_dir or ""),
                           budgets_mib=boot.inputs.budgets_mib, layer_bytes=int(_elb()),
                           mirror_experts=getattr(boot, "prefill_mirror_experts", None) or None,
                           plan_start=room_plan_start_mib(boot),
                           user_reserve_mib=tuple(getattr(boot.inputs, "user_reserve_mib", ()) or ()))


def v100_room_reserve(boot: Any, tier_map: Any, cards: Sequence[Any]) -> Any:
    """formhp-v100-1106 join before the attach + formhp-v100-room-1106: the swapping V100 seats' reserve, computed in ``construct_rank``
    BEFORE the handshakes (``swap.spare_per_layer`` per seat) from the boot map the cascade mirrors (``mirror_tables(tier_map)``, the
    same tables ``_wire_v100_room`` read from ``executor.tables``). None = nothing to reserve (no swapping V100 seat, or
    FLLIPER_FORMHP_V100_ROOM=0); False = it failed (named; the V100 swaps then run with spare 0 as before the room)."""
    from flliper.srt import formhp_v100_room as _vr

    ext = external_swap_seats(cards)
    if not ext or not _ext_room_armed(_vr):
        return None
    try:
        return _v100_boot_reserve(_vr, mirror_tables(tier_map).tier_of, boot, cards, sorted(int(x) for x in ext))
    except Exception as exc:  # noqa: BLE001 -- named; the handshakes then carry no reserve and the cascade wires none
        logger.error("%s reserve before the V100 handshakes failed (%s: %s): spare 0", _vr.MARK, type(exc).__name__, exc)
        return False


def swap_link_rates(cards) -> Dict[int, float]:
    """formhp-v100-1106 S7: ``{partner tier: link GB/s}`` of the swapping partners when they DIFFER (the planner's load per bandwidth
    and per-tier margin, formhp_swap_cascade.plan_lfu_layer); {} when every rate is unknown or equal -- the planner as before."""
    static = set(swap_static_seats(cards))
    rates = {peer_tier(s): float(getattr(c, "link_gbs", 0.0) or 0.0) for s, c in enumerate(cards) if s not in static}
    if not rates or any(v <= 0.0 for v in rates.values()) or len(set(rates.values())) < 2:
        return {}
    return rates


#: nemochonk-1219 (e11): default ON; 0 = every bought row is a place (the plan of before)
PLAN_BUFFER_ROWS_ENV = "FLLIPER_FORMHP_PLAN_BUFFER_ROWS"


def layer_heat_shares(heat: Optional[np.ndarray], num_experts: int, num_layers: int) -> np.ndarray:
    """nemochonk-1219 (e22): ``(L, E)`` -- each layer's heat as a share of the layer's sum, sorted hottest first. The layers of a heat
    table are only comparable as shares (a prior may be a ranking, ``heat_from_ranking_json``); a layer without heat (no table, a
    table shorter than the geometry, a layer summing to 0) is uniform, as ``deal_placement`` deals it."""
    out = np.full((int(num_layers), int(num_experts)), 1.0 / max(1, int(num_experts)), np.float64)
    if heat is None:
        return out
    h = np.asarray(heat, np.float64)
    for l in range(min(int(num_layers), int(h.shape[0]))):
        s = float(h[l].sum())
        if s > 0.0:
            out[l] = np.sort(h[l])[::-1] / s
    return out


def buffer_place_layers(layers_on: np.ndarray, spare: int, buf: int, places: np.ndarray, shares: np.ndarray) -> np.ndarray:
    """nemochonk-1219 (e22): the layers on which a card gives up ``buf`` places for its buffer row, on a layer-slot plan. Its ``spare``
    unplaced expert-layers give the buffer row to as many of its layers (``layers_on``) as they reach; the REST give up places -- those
    whose marginal expert is coldest: ``shares[l, places[l] - 1]``, the share of the layer's lookups of the coldest expert the cards
    hold there (``places``: every card's places per layer, lowered by the caller after each card). Ties by the lower layer."""
    layers_on = np.asarray(layers_on, np.int64)
    n_give = max(0, int(layers_on.size) - (int(spare) // max(1, int(buf))))
    if n_give <= 0:
        return layers_on[:0]
    if n_give >= int(layers_on.size):
        return layers_on
    cost = np.array([float(shares[int(l), max(0, min(int(places[int(l)]), shares.shape[1]) - 1)]) for l in layers_on])
    return np.sort(layers_on[np.argsort(cost, kind="stable")[:n_give]])


def place_given_up_places(gpu: Sequence[int], planned: Mapping[int, np.ndarray], places: Dict[int, np.ndarray],
                          arena_rows: Dict[int, List[int]], units: Mapping[int, int], *, n_tp: int,
                          share: Optional[np.ndarray] = None) -> Dict[int, int]:
    """nemochonk-1219 (e22b): on a layer-slot plan a place a card GAVE UP for its buffer row goes to a tensor-parallel partner card that
    still has unplaced expert-layers after its own buffer rows -- never to the CPU while one has them. Device 20.12.2026 (boot
    ``…_betrieb_1220_102512``, the first boot with a measured host / peer slope -> ``layer-slots: PER LAYER by heat``): the 5090 bought
    exactly what the plan placed (``host=3671/3671``), its buffer row gave up a place on every layer, the 3080s stood at their per-layer
    counts with 253 / 254 spare expert-layers -- ``placement … cpu=28 [1..1]``, the zero-copy assist armed for 28 rows, its format path ran
    20 launches a layer for nothing: decode 113.9-117.2 against 129.4 (``host_zc_ms`` 0.72-0.75, ``peer_wait_ms`` 1.73-2.00).

    Per layer, the places given up there (``planned - places`` summed over the cards), hottest layer first (by the share of the layer's
    lookups of the hottest expert that lost its place there: ``share``, the layer's sorted shares); each
    goes to the partner card (``gpu[:n_tp]``, the external cards size their own arenas) that has a row on that layer and the most spare
    expert-layers left (``units - rows``), ties by the lower tier: one more place AND one more row there (the row is an expert-layer it
    bought). IN PLACE on ``places`` / ``arena_rows``. -> {tier: places taken}."""
    tp = [t for t in list(gpu)[: max(0, int(n_tp))]]
    left = {t: max(0, int(units.get(t, 0)) - int(sum(int(x) for x in arena_rows[int(t)]))) for t in tp}
    taken = {int(t): 0 for t in tp}
    if not tp or not any(left.values()):
        return taken
    L = len(next(iter(planned.values())))
    given = np.zeros(L, np.int64)
    for t in gpu:
        given += np.maximum(np.asarray(planned[t], np.int64) - np.asarray(places[t], np.int64), 0)
    order = [int(l) for l in np.flatnonzero(given > 0)]
    if share is not None and order:
        tot = np.sum([np.asarray(places[t], np.int64) for t in gpu], axis=0)
        order.sort(key=lambda l: (-float(share[l, max(0, min(int(tot[l]), share.shape[1] - 1))]), l))   # the first expert NOT placed
    for l in order:
        for _ in range(int(given[l])):
            cand = [t for t in tp if left[t] > 0 and int(arena_rows[int(t)][l]) > 0]
            if not cand:
                break
            t = max(cand, key=lambda x: (left[x], -int(x)))
            places[t][l] += 1
            arena_rows[int(t)][l] += 1
            left[t] -= 1
            taken[int(t)] += 1
    return taken


def plan_buffer_rows(inputs: "BootInputs", cards: Sequence[Any]) -> Tuple[int, str]:
    """nemochonk-1219 (e11): ``(rows, why)`` -- the rows per GPU card and layer the placement leaves UNOCCUPIED for the buffer swap
    (formhp_buffer_swap;
    an exchange lands the incoming expert there, the old row is the next buffer).

    Until now no planner made that row: on the Qwen operation's five cards the V100s are born with free rows (``peer_headroom_for``:
    "its CPU experts of the boot map plus one buffer row per card") and a full 5090 / 3080 gets its buffer row at run time by sending
    its coldest expert to a card with a spare row (``xchg_buffer_restores``). A boot WITHOUT such a card has nowhere to send it: Mistral
    Large 5 on 5090 + 2 x 3080, device 19.12.2026 -- ``FORMHP-PLAN layer-slots ... host=3282/3282 peer1=5359/5359
    peer2=5359/5359``, the chain closed, ``FORMHP-BUFSWAP ticks=3521 plans=0 groups=0 ... switched_moves=0 ... xchg_scans=1855``: 1855
    scans, not one launch, no counter named why.

    Rows > 0 only when ALL hold -- a pure function of the plan's inputs, the same on every rank:
      * the buffer swap is on and will attach: ``FLLIPER_FORMHP_BUFSWAP``, ``FLLIPER_FORMHP_FORMSTORE``, and the Marlin form file of
        the boot's expert format lies in the checkpoint (without it the executor is not attached and a free row buys nothing);
      * no partner card brings free rows of its own (a card with its own expert library: the peer headroom) -- with one the plan stays
        exactly what it was;
      * ``FLLIPER_FORMHP_PLAN_BUFFER_ROWS`` is not 0."""
    if os.environ.get(PLAN_BUFFER_ROWS_ENV, "1").strip().lower() in ("0", "false", "off", "no"):
        return 0, f"{PLAN_BUFFER_ROWS_ENV}=0"
    try:
        from flliper.srt import formhp_expert_format as _ef
        from flliper.srt import formhp_topology as _topo
        from flliper.srt.layers.moe import formhp_buffer_swap as _bs
        from flliper.srt.layers.moe import formhp_bufswap_peer as _bsp
        from flliper.srt.layers.moe import formhp_formstore as _fs

        if not _bsp.on() or not _fs.on():
            return 0, ""   # no buffer swap by switch: nothing to say (the plan of before)
        # formhp-422b-1222 (boot11: xchg_no_buffer=140227, 36 moves in the whole boot): a V100 whose free rows are capped by hand
        # (FLLIPER_FORMHP_V100_SPARE_SLOTS, a card without room for more) cannot take in the coldest expert of every full card -- the 5090 and the 3080s then
        # hold a buffer row of their own per layer, booked, as on the 95B's three cards
        from flliper.srt import formhp_v100_room as _vr

        few = str(os.environ.get(_vr.SPARE_ENV, "") or "").strip() in ("0", "1")
        if not few and any(getattr(c, "kernel", "") == _topo.KERNEL_SM70_NVFP4_FP16 for c in cards):
            return 0, ""   # a partner card is born with free rows (peer_headroom_for): the plan of before, character for character
        model_dir = str(getattr(inputs, "model_dir", "") or "")
        if not model_dir:
            return 0, ""
        fmt = _ef.current()
        form = _fs.host_form(fmt.name) if _fs.one_form(fmt.name) else _fs.marlin_form(fmt.name, fmt.descriptor.key if fmt.descriptor is not None else "")
        path = _fs.default_path(model_dir, form)
        if not _fs.there(path, form):
            return 0, f"no Marlin form file {os.path.basename(path)}: the buffer swap does not attach"
        return int(_bs.BUFFER_ROWS), f"the buffer swap attaches ({os.path.basename(path)}) and no partner card is born with free rows"
    except Exception as exc:  # noqa: BLE001 -- unreadable: the plan of before, named
        return 0, f"not decided ({type(exc).__name__}: {exc})"


def _peer_cards(n_peers: int):
    """formhp-v100-1106: the partner cards of this boot (``formhp_topology.PeerCard`` per seat, FLLIPER_FORMHP_PEER_CARDS; unset =
    every seat the reference 3080). A malformed description stops the boot by name."""
    from flliper.srt import formhp_topology as _topo

    try:
        return _topo.peer_cards_from_env(int(n_peers))
    except ValueError as exc:
        raise FormhpConstructError(f"FORMHP-PEER-CARDS: {exc}") from exc


def _plan_rows(inputs: "BootInputs") -> Tuple[Optional[int], str]:
    """nemochonk-1220 (v16): ``(rows, how)`` the plan's window model prices -- the launch's decode window
    (``inputs.plan_rows``, ``formhp_rows.plan_rows``), else ``instrument_rows[0]`` (a BootInputs without a launch). The ONE source of both
    ``tc.plan_costs`` calls (layer slots, class balance): the store's ``rows`` is never the plan's."""
    pr = getattr(inputs, "plan_rows", None)
    if pr is not None and int(pr) > 0:
        return int(pr), str(getattr(inputs, "plan_rows_how", "") or f"{int(pr)} rows (BootInputs.plan_rows)")
    if inputs.instrument_rows:
        return int(inputs.instrument_rows[0]), f"{int(inputs.instrument_rows[0])} rows = instrument_rows[0] (no launch: BootInputs.plan_rows unset)"
    return None, ""


def _external_balance(inputs: "BootInputs", heat: Optional[np.ndarray]) -> Tuple[Any, Any, str]:
    """formhp-p1v100class-1107: (``formhp_class_cost.ExternalBalance`` | None, ``ClassCosts`` | None, why-not) of a boot with external
    partner cards. The class costs: this rig's measured store entry first, else ``FLLIPER_FORMHP_CLASS_COST_US``, else the SEED (the
    tier-cost peer cost x the cards' seat scales). No balance (the neutral capacity split) without external cards, with
    ONE, without a heat prior, with overridden slot counts, with a prefill-mirror pair (a decode-only card holds the cold end by design),
    or with ``FLLIPER_FORMHP_CLASS_COST=0``. Never raises: a failure is named and the capacity fill stands."""
    n_ext = int(getattr(inputs, "external_cards", 0) or 0)
    if not n_ext:
        return None, None, ""
    try:
        from flliper.srt import formhp_class_cost as cc
        from flliper.srt import formhp_tier_cost as tc

        tc._migrate_orphan_seed(os.environ, cc.seed_path(), logger.info)   # before the plan reads seed + prefill price (idempotent; announce_store runs later)
        if not cc.on():
            return None, None, f"{cc.ENV}=0 (the neutral capacity split)"
        cards = _peer_cards(len(inputs.budgets_mib) - 1)
        rows_hint, rows_how = _plan_rows(inputs)   # v16: the boot's decode rows, the layer slots' call's -- never the store's last writer's
        base = tc.plan_costs(inputs.heat_prior, inputs.model_dir, inputs.budgets_mib, rows_hint=rows_hint, rows_how=rows_how,
                             num_layers=int(inputs.geometry.num_layers))   # (e18) as the layer slots' call
        costs = cc.class_costs_for(cards, base, key=tc.plan_key(inputs.model_dir, inputs.budgets_mib))
        why = ""
        if inputs.capacity_override is not None:
            why = "slot counts overridden"
        elif heat is None:
            why = "no heat prior"
        elif inputs.prefill_mirror:
            why = "a prefill-mirror pair holds the cold end (decode-only card): neutral capacity split"
        elif n_ext < 2:
            why = "one external card: nothing to share"
        if why:
            return None, costs, why
        return cc.balance_for(heat, cards, n_ext, costs, top_k=int(inputs.top_k), rows=max(1, int(base.rows)),
                              hidden=int(inputs.hidden_size), chunk_tokens=int(inputs.prefill_chunk_tokens or PREFILL_GROWTH_MEASURED_ROWS)), costs, ""
    except Exception as exc:  # noqa: BLE001 -- the plan is never lost for its class balance
        logger.warning("FORMHP-CLASS-COST off: %s: %s (the capacity fill stands)", type(exc).__name__, exc)
        return None, None, f"off ({type(exc).__name__}: {exc})"


def _class_cost_on_line(costs: Any, bal: Any, why: str, slots: Sequence[int], lp_costs: Any) -> str:
    """The FORMHP-CLASS-COST ON line of the plan (class costs + source + the plan-time FEATURE-EFFECT numbers when it balanced)."""
    from flliper.srt import formhp_class_cost as cc

    if bal is None or not bal.last_calls:
        return (f"{cc.MARK} ON: per card class {costs.describe()}; neutral capacity split kept ({why or 'no external cards took a share'}); "
                f"{cc.ENV}=0 = off")
    call = bal.last_calls[max(bal.last_calls)]
    eff = cc.plan_effect(bal, call["start"], call["caps"], call["take"], call["scale"], seq=call["seq"],
                         host_us=float(getattr(lp_costs, "host_us", 0.0) or 0.0),
                         host_fixed_us=float(getattr(lp_costs, "host_fixed_us", 0.0) or 0.0), host_count=float(slots[0]))
    return cc.on_line(costs, eff)


def _seat_counts_fn(observer: Any, n_peers: int) -> Any:
    """formhp-classcost-lookup-1107: ``() -> {card index: experts per layer the seat holds NOW}`` from the LIVE tier table of the observer's executor (swaps change it) --
    the count a measured prefill hit share belongs to (``formhp_class_cost.hit_probability``). Read on the PFSEAT side thread, never in the round path."""
    def fn() -> Dict[int, float]:
        t = np.asarray(observer.executor.tables.tier_of)
        L = max(1, int(t.shape[0]))
        return {j: float((t == peer_tier(j)).sum()) / L for j in range(int(n_peers))}

    return fn


def attach_seat_hits(observer: Any, boot: "BootPlan") -> Any:
    """formhp-p1v100class-1107: the FORMHP-SEAT-HITS recorder on the host's heat observer (``ExecutorObserver.seat_hits``) of a boot WITH
    external partner cards; None (nothing attached, nothing logged) on every other boot -- the three-card form is untouched. Never raises."""
    try:
        if not int(getattr(boot.inputs, "external_cards", 0) or 0) or observer is None:
            return None
        from flliper.srt import formhp_class_cost as cc
        from flliper.srt import formhp_tier_cost as tc

        every = cc.hits_every()
        if every <= 0:
            logger.info("%s OFF (%s=0)", cc.MARK_HITS, cc.ENV_HITS)
            return None
        n_peers = len(boot.inputs.budgets_mib) - 1
        cards = _peer_cards(n_peers)
        lp = getattr(boot.layer_plan, "costs", None)
        costs = host_costs = None
        if lp is not None:
            costs = cc.class_costs_for(cards, lp, key=tc.plan_key(boot.inputs.model_dir, boot.inputs.budgets_mib))
            host_costs = (float(lp.host_fixed_us), float(lp.host_us))
        rec = cc.SeatHits([peer_tier(s) for s in range(n_peers)], layers=boot.num_layers, top_k=int(boot.inputs.top_k), host_tier=TIER_HOST,
                          every=every, costs=costs, host_costs=host_costs or (0.0, 0.0))
        observer.seat_hits = rec
        logger.info(rec.on_line())
        # the offline seed writer as events: PEERSKEW window x SEAT-HITS window -> the online seed, the running fit, the measured FEATURE-EFFECT keys
        observer.class_fit = cc.OnlineClassFit(cards, tc.plan_key(boot.inputs.model_dir, boot.inputs.budgets_mib), rec,
                                               n_external=int(boot.inputs.external_cards)).attach()
        # formhp-partnerbal-1108: the decode partner balance's measured picture (PEERSKEW window x SEAT-HITS window -> snapshot for the plan thread)
        try:
            from flliper.srt import formhp_partner_balance as _pb

            observer.partner_balance = _pb.PartnerBalance([peer_tier(s) for s in range(n_peers)], layers=boot.num_layers,
                                                          top_k=int(boot.inputs.top_k), costs=costs,
                                                          host_costs=host_costs or (0.0, 0.0)).attach(rec)
            logger.info(observer.partner_balance.on_line())
        except Exception as exc:  # noqa: BLE001 -- an instrument never fails the boot
            logger.warning("FORMHP-PARTNERBAL not wired: %s: %s", type(exc).__name__, exc)
        # the per-seat PREFILL clock (FORMHP-PFSEAT): the chunk-end event of the host's prefill round -> line + online fit of the prefill price
        try:
            _h = int(boot.inputs.hidden_size)
            observer.prefill_clock = cc.PrefillClock(cards, int(boot.inputs.external_cards), tc.plan_key(boot.inputs.model_dir, boot.inputs.budgets_mib),
                                                     bytes_row=2 * _h + 8 * int(boot.inputs.top_k) + 4 * _h,
                                                     counts_fn=_seat_counts_fn(observer, n_peers)).attach(rec)
            logger.info(observer.prefill_clock.on_line())
        except Exception as exc:  # noqa: BLE001 -- an instrument never fails the boot (nor takes the SEAT-HITS recorder down)
            logger.warning("FORMHP-PFSEAT not wired: %s: %s", type(exc).__name__, exc)
        logger.info("%s ON: the first valid paired window of every external class sets the online seed (per-lookup cost %g us; its own file, read "
                    "by the NEXT plan -- not the cascade), a running fit (FORMHP-CLASS-FIT) follows every 4 windows; FEATURE-EFFECT class-balance "
                    "gets late_seat_last_share / seat_sum_max_ms", cc.MARK_SEED, cc.SEED_PER_LOOKUP_US)
        return rec
    except Exception as exc:  # noqa: BLE001 -- an instrument never fails the boot
        logger.warning("%s not wired: %s: %s", "FORMHP-SEAT-HITS", type(exc).__name__, exc)
        return None


def plan_lines(boot: BootPlan) -> List[str]:
    """The ``FORMHP-PLAN`` log lines (launcher dry run and every rank's boot)."""
    out = [f"FORMHP-PLAN posts: {boot.posts_source}"]
    out += [f"FORMHP-PLAN {ln}" for ln in post_source_lines(boot.plan.posts)]
    out += [f"FORMHP-PLAN {ln}" for ln in boot.plan.report().splitlines()]
    out.append(f"FORMHP-PLAN {boot.tables.summary()}")
    if boot.layer_plan is not None:
        from flliper.srt.formhp_layer_slots import plan_lines as _layer_lines

        out += [f"FORMHP-PLAN {ln}" for ln in _layer_lines(boot.layer_plan)]
    if boot.loader_plan is not None:
        lp = boot.loader_plan
        out.append(
            "FORMHP-PLAN loader: " + ", ".join(f"{k}={v / 2**30:.2f}GiB" for k, v in sorted(lp.bytes_per_dest.items()))
            + f"; {lp.total_tensors} tensors in {len(lp.read_order)} shards (read order layer-by-layer, DONTNEED per shard)"
        )
    out += [f"FORMHP-PLAN note: {n}" for n in boot.notes]
    return out


# ===========================================================================
# 2. Expert sources and arenas (WP7 loader plan -> Marlin / ggml)
# ===========================================================================
@dataclass
class NativeExpert:
    """One expert as the checkpoint stores it (the canonical pivot of every layout conversion):
    per projection ``(w uint8 [R, C/2], block scale [R, C/group] row-major, per-projection factor float)`` -- formhp-expfmt-1030:
    in the boot's expert format (formhp_expert_format): NVFP4 e4m3 / 16 + ``weight_scale_2``; INT4 g128 fp16 / 128 + 1.0.
    nemochonk-1219 (e1): ``gate`` is None for an expert KIND with one first matrix (``expfmt.registry.ExpertKind.shards`` 1:
    Mistral Large 5 ``w1`` = up, ``w2`` = down) -- every converter of the format takes and returns it that way."""

    gate: Optional[Tuple[torch.Tensor, torch.Tensor, float]]
    up: Tuple[torch.Tensor, torch.Tensor, float]
    down: Tuple[torch.Tensor, torch.Tensor, float]


class ExpertSource:
    """``native_expert(layer, expert) -> NativeExpert`` -- where the bytes come from."""

    def native_expert(self, layer: int, expert: int) -> NativeExpert:  # pragma: no cover - interface
        raise NotImplementedError

    def layer_done(self, layer: int) -> None:
        """Called after a layer's experts were taken (the checkpoint source drops page cache here)."""


class CheckpointExpertSource(ExpertSource):
    """The checkpoint directory (safetensors index; one tensor read at a time via ``safe_open``), in its expert format
    (formhp-expfmt-1030: ``fmt`` None = the boot's, ``formhp_expert_format.current()``; the format's ``load_projection``
    names the tensors -- ModelOpt ``weight``/``weight_scale``/``weight_scale_2``, compressed-tensors ``weight_packed``/
    ``weight_scale``).

    WP7 loader discipline: layers are consumed in order by ``build_*_arenas`` and ``layer_done`` issues
    ``posix_fadvise(DONTNEED)`` on the shards it touched, so 63 GiB of expert shards do not pile up in page
    cache next to the pinned PLE table."""

    def __init__(self, model_dir: str, fmt: Any = None):
        self.model_dir = model_dir
        self.fmt = fmt
        self._touched: set = set()

    def _fmt(self):
        from flliper.srt import formhp_expert_format as _ef

        return self.fmt if self.fmt is not None else _ef.current()

    def native_expert(self, layer: int, expert: int) -> NativeExpert:
        f = self._fmt()
        return NativeExpert(*(f.load_projection(self.model_dir, layer, expert, p) for p in ("gate_proj", "up_proj", "down_proj")))

    def layer_done(self, layer: int) -> None:
        own = getattr(self._fmt().ops, "expert_source", None)
        if own is not None:  # formhp-expfmt-gguf-1030: the format's own reader drops its own page cache (GGUF byte ranges)
            own(self.model_dir).layer_done(layer)
            return
        if not hasattr(os, "posix_fadvise"):
            return
        try:
            from flliper.srt.layers.moe.formhp_cpu_nvfp4 import checkpoint_expert_shards

            for shard in checkpoint_expert_shards(self.model_dir, layer):
                fd = os.open(os.path.join(self.model_dir, shard), os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)
        except OSError:
            pass


#: formhp-expfmt-1030: the CheckpointExpertSource of the line's first format keeps its old name (tests, tools)
Nvfp4Source = CheckpointExpertSource


def _expert_fmt(experts: Sequence[NativeExpert], fmt: Any = None):
    from flliper.srt import formhp_expert_format as _ef

    if fmt is not None:
        return fmt
    return _ef.format_of_projection(experts[0].up) if experts else _ef.current()   # up: every kind has it (a one-matrix expert has no gate)


def _native_block(experts: Sequence[NativeExpert], fmt: Any = None):
    """Stack experts into the format's native block (formhp-expfmt-1030: ``ExpertFormat.native_block``; NVFP4: gate/up share
    ``weight_scale_2`` -- a checkpoint where they differ cannot be one Marlin w13 and is refused by name)."""
    from flliper.srt import formhp_expert_format as _ef

    try:
        return _expert_fmt(experts, fmt).native_block([(e.gate, e.up, e.down) for e in experts])
    except _ef.ExpertFormatError as exc:
        raise FormhpConstructError(str(exc)) from exc


def _konto_form_ring(name: str, store: Any) -> None:
    """formhp-statekonto-1121: the host's pinned form ring (the shared file the cards map by name) as a post of the host sub-account -- 10 GiB (Marlin) + 1 GiB (1Cat)
    that no HOSTKONTO line carried. Booked by the process that CREATES the ring (the host), once. A ledger, never a gate; never raises."""
    try:
        from flliper.srt import formhp_host_konto as _hk

        if _hk.enabled() and store is not None:
            _hk.konto().set_post("form_ring:" + str(name), int(store.n_slots) * int(store.stride), "pinned form ring created (host)")
    except Exception:  # noqa: BLE001 -- a ledger, never the ring
        pass


def buffer_row_census(driver: Any) -> Tuple[int, int, List[Tuple[int, int]]]:
    """nemochonk-1219 (e11): ``(cells, without, first cells without)`` over every (layer, swapping card) of the driver: a cell is
    WITHOUT a buffer row when its arena rows (``_cap``) do not exceed its occupancy by ``formhp_buffer_swap.BUFFER_ROWS``."""
    from flliper.srt.layers.moe import formhp_bufswap_exec as _bx

    cells, bad = _bx.buffer_cells_without(driver)   # (e18a) ONE census: the periodic FORMHP-BUFSWAP line reads the same
    return cells, len(bad), bad[:6]


def _name_buffer_rows(driver: Any, boot: Any) -> None:
    """nemochonk-1219 (e11): ONE line at the boot when the buffer swap is attached -- how many (layer, card) cells have their buffer row
    and, when some have none, that an exchange onto such a card cannot land (the case that ran silently on the device 19.12.). Never
    raises."""
    try:
        booked = int(getattr(boot, "buffer_rows", 0) or 0)
        if getattr(driver, "_bufswap", None) is None:
            if booked:   # the plan's premise (switches + form file) held, the executor still did not attach (its own line says why)
                logger.warning("FORMHP-BUFSWAP buffer rows booked (%d per card and layer) but the buffer swap is NOT attached: the rows stay "
                               "unoccupied homes of the cascade's own jobs (%s=0 = every bought row a place)", booked, PLAN_BUFFER_ROWS_ENV)
            return
        cells, without, first = buffer_row_census(driver)
        if without:
            logger.warning("FORMHP-BUFSWAP NO BUFFER ROW on %d of %d (layer, card) cells, first %s (tier 0 = the 5090): a full card "
                           "without an unoccupied row can take no expert and exchange none until a colder card has a spare row -- "
                           "the plan booked %d buffer row(s) per card and layer (%s; counters xchg_no_buffer / xchg_no_row_skips in the FORMHP-BUFSWAP line)",
                           without, cells, first, int(getattr(boot, "buffer_rows", 0) or 0), PLAN_BUFFER_ROWS_ENV)
        else:
            logger.info("FORMHP-BUFSWAP buffer rows: every one of the %d (layer, card) cells has an unoccupied row (the plan booked %d "
                        "per card and layer)", cells, int(getattr(boot, "buffer_rows", 0) or 0))
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.warning("FORMHP-BUFSWAP buffer row census failed: %s: %s", type(exc).__name__, exc)
def _boot_format_name() -> str:
    """The boot's expert format by name ("nvfp4" when none is active -- a stand-in driver of a test)."""
    try:
        from flliper.srt import formhp_expert_format as _ef

        return str(getattr(_ef.current(), "name", "") or "nvfp4")
    except Exception:  # noqa: BLE001
        return "nvfp4"


def _name_exchange_cards(driver: Any) -> None:
    """nemochonk-1223: ONE line at the start with the cards that take part in the exchange -- a WARNING with ``MISSING`` when a partner card holds experts and neither the chain nor
    a rule names it (Qwen 2639e5248a: the x16 V100, for a whole boot and without a word). Behind the wiring of the chain (:func:`_wire_v100_room`). Never raises."""
    if getattr(driver, "_bufswap", None) is None:
        return
    try:
        from flliper.srt.layers.moe import formhp_bufswap_exec as BX

        line = BX.cards_line(driver)
        (logger.warning if " MISSING " in line else logger.info)("%s", line)
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.warning("FORMHP-XCHG-CARDS line failed: %s: %s", type(exc).__name__, exc)


def v100s_fixed_on_purpose() -> str:
    """The word of this start that has the V100s keep the experts they are born with ("" = none has)."""
    from flliper.srt.environ import envs
    from flliper.srt.layers.moe import formhp_onecat_tier as OT
    from flliper.srt.layers.moe.formhp_ram_rule import XCHG_V100_ENV, xchg_v100_on

    words = ((OT.SWAPS_ENV, OT.member_swaps_on()), ("FLLIPER_FORMHP_SWAPS", bool(envs.FLLIPER_FORMHP_SWAPS.get())), (XCHG_V100_ENV, xchg_v100_on()))
    return next((f"{name}=0" for name, on in words if not on), "")


def no_fixed_v100(seats: Sequence[int], why: Optional[str]) -> None:
    """Ends the start where the V100s at ``seats`` would keep the experts they are born with for as long as the server runs (``why``; None = they would not), although nobody has asked for it
    (:func:`v100s_fixed_on_purpose`). Such a card holds a place for every expert it was given at the start, hot or not, and gets nobody who has become hot since; it said so in one line among thousands."""
    if why and seats and not v100s_fixed_on_purpose():
        from flliper.srt.layers.moe.formhp_onecat_tier import SWAPS_ENV

        raise FormhpConstructError(f"FORMHP-V100-FIXED: the exchange of experts is on, and the V100s at the seats {sorted(int(s) for s in seats)} would keep the ones they start with for as long as this server runs: "
                                   f"{why}. The start ends here. {SWAPS_ENV}=0 is the word for a start that is to run like that")


def _no_v100_left_out(driver: Any, cards: Sequence[Any]) -> None:
    """On the host, behind :func:`_name_exchange_cards` and the wiring it looks at: every V100 with experts takes part in the exchange, or the start ends (:func:`no_fixed_v100`). A card whose own words leave it out
    (``swaps=0`` / ``prefill=0`` in FLLIPER_FORMHP_PEER_CARDS) is left out on purpose, and so is everybody while the cascade's place jobs move the experts."""
    if getattr(driver, "_bufswap", None) is None:
        return
    try:
        from flliper.srt.layers.moe import formhp_bufswap_exec as BX

        w = BX.takes_part(driver)
    except Exception:  # noqa: BLE001 -- named by the line before
        return
    own = set(_topo_static(cards)) | {s for s, c in enumerate(cards) if not bool(getattr(c, "prefill", True))}
    out: Dict[int, str] = {}
    for t in sorted(sm70_tiers(cards)):
        s = w.seat_of.get(int(t))
        if s is None or s in own or not w.n.get(int(t)):
            continue
        if t in w.refused:
            out[s] = str(w.refused[t])
        elif t in w.static:
            out[s] = join_static_seats().get(s) or "its seat is static"
        elif t in w.gone and t not in w.alone:
            out[s] = "neither a room nor a free row of its own is known for it (FORMHP-XCHG-CARDS above): the plan bought it no row beside its experts, or FLLIPER_FORMHP_V100_ROOM=0"
    no_fixed_v100(sorted(out), "; ".join(f"seat {s}: {w_}" for s, w_ in sorted(out.items())))


def _attach_host_marlin_formstore(driver: Any, mailbox: Any, ckpt: str) -> None:
    """formhp-formstore-1117: the MARLIN form copies in the HOST process (``driver.form_marlin``): every CPU-tier expert on
    its way up (to a 3080 / V100 DOWN slot or a 5090 slot) is taken from its record instead of the ggml -> Marlin conversion on the 5090. Ring
    ``FLLIPER_FORMHP_FORMSTORE_HOST_MARLIN_MIB`` (10240 since 21.11. with the ring-only form stream; 16384; 8192 = the 8 GiB of 17.11.). Every reason it is not attached is one line;
    the ups then convert as before."""
    from flliper.srt.layers.moe import formhp_formstore as FS

    driver.form_marlin = None
    if not FS.on():
        logger.info("FORMHP-FORMSTORE host marlin OFF (%s=0): CPU experts are converted on the card on their way up", FS.ENV_ON)
        return
    # nemochonk-1219 (e4): the form of THIS boot's expert format ('marlin-nvfp4' for the line format: the path every boot knew);
    # formhp-exl3-1121: a ONE-FORM format (EXL3: the checkpoint's rows per expert, the one record every card family loads) names its payload form
    from flliper.srt import formhp_expert_format as _ef_fs

    _fmt_fs = _ef_fs.current()
    if FS.one_form(_fmt_fs.name):
        form = FS.host_form(_fmt_fs.name)
    else:
        form = FS.marlin_form(_fmt_fs.name, _fmt_fs.descriptor.key if _fmt_fs.descriptor is not None else "")
    path = FS.default_path(ckpt, form) if ckpt else ""
    if not FS.there(path, form):
        logger.info("FORMHP-FORMSTORE host marlin not attached: no %s form file %r (%s) -- CPU experts are converted on the card",
                    form if FS.one_form(_fmt_fs.name) else "Marlin", path,
                    FS.build_hint(_boot_format_name(), ckpt))
        return
    try:
        codec = mailbox.codec
        nb = int(codec.nbytes)
        table, _rb, _st = FS.record_layout({"payload": ((nb,), torch.uint8)})
        geo = {"payload_bytes": nb, "fields": [list(map(str, d)) for d in codec.describe()]}
        index = FS.gguf_index(ckpt, codec, geo, table, _rb, _st) if form in FS.NO_FILE else None
        # formhp-formfill-hb-1117: 8 GiB -- the hand-back returns a whole lend band (~5.5 GiB on 64k prefills) from this pinned ring, no conversion on the 5090
        # formhp-central-1118 r: P2B35/P2B37 breit lent 7.8-9.8 GB per prefill -- more than the 8 GiB ring; the rest came
        # from NVMe (3.3-3.4 GB/s at most, hit_rate 0.62-0.71) and the hand-back took 3-18 s instead of ~0.3 s. 16 GiB holds a whole lend (+ the distributor's traffic)
        # formhp-ring10-1120 (on the host-RAM table of the day): 10 GiB. The 16 GiB of
        # 18.11. were sized for lends of 7.8-9.8 GB per prefill; since 7.2 step 8 the victims that fit back stay and the rest goes to the partner cards -- measured
        # 20.11. (P2B98 / P2B99, agent load): lent_back median 690-764, p90 1343-1667 experts = 1.8-4.4 GiB (the day's largest lend: 3267 = 8.4 GiB). A record that
        # is not in the ring is read in the background (FormStore.ready_or_prefetch, step 21), never on the scheduler thread. The host could not start 8 sessions:
        # ~22 GB free after the boot, -7 GB in the first 40 s (snapshot arena +3.5 GB steps, KV L2 pages turning resident).
        # formhp-ring16-1120: the 10 GiB above was WRONG for the long single prefill. A long prefill out of
        # idle lends 4032 experts = 10.7 GB from the 5090 (FORMHP-KVELASTIC grow slots_per_layer=137->52 demoted=4032); a 10 GiB ring holds 3877 records, so
        # every 16k chunk read the rest from NVMe again: issue_ms 6.0 s of 8.2 s per chunk, 1.8-1.96k instead of 4.0-4.4k tok/s (P2B100). Lends of
        # up to 3276 experts ran at full speed -- the p90 of the multi-session load had hidden the wide lend. The ring is sized for the LARGEST lend + the
        # exchange traffic, never for a percentile. The host RAM for it comes out of the L2 / anchor rework (next construction site).
        # formhp-coldring-1121 (less use of system RAM in four steps: the cap of the mamba states, the release
        # of the K/V in the L2, the second copy of the lent band, the store of the states; step 3): 10 GiB, and this time the long prefill does not depend on the ring.
        # The cliff was the form stream's BLOCKING read of a record that was not in the ring (formhp_cold_stream._form_grouped -> get_many); the lend
        # band's experts also sit in pinned CPU rows (FORMHP-ROOM-RAM-COPY), which the cold stream converts on the card. ``form_ring_only_on`` now sends a layer
        # with a record outside the ring down that path. Measured on a test boot with the WHOLE cold stream on the ggml path and this 10 GiB ring:
        # one prefill of 161k new tokens out of idle (a lend of 4045 experts, standby=4045) 3.9-4.2k tok/s per 9.5k chunk; 8 agent sessions, chunks of
        # 13.5-16.3k tokens 4.6-4.9k tok/s (the form stream: 4.4-4.5k); the hand-back of that lend 0.67-0.90 s; host low 29.5 GB.
        # nemochonk-1220 (r1: a small ring for the exchange, the form file on NVMe as the source of every move): the ring is sized from its NEED
        # (formhp_formstore.ring_need: in-flight records + the next boundaries' batches); an explicit FLLIPER_FORMHP_FORMSTORE_HOST_MARLIN_MIB wins. The
        # 10 GiB above held nothing in the 1-Mio. operation of 20.12. ("ring=0/3208", "loads_host=0 loads_peer=0").
        mib, _slots_need, _why_need = FS.ring_need(int(FS.read_header(path)["stride"]) if index is None else _st, keep=FS.keep_records_at_boot()[0])
        logger.info("FORMHP-FORMSTORE NEED marlin %d MiB = %d slots (%s)", mib, _slots_need, _why_need)
        # formhp-buffer-swap-1119 S5c: with the buffer-swap executor the ring is a SHARED file the 3080s map by its name (their own loads)
        from flliper.srt.layers.moe import formhp_bufswap_peer as _bsp

        shm = _bsp.paths_for(mailbox.path)["marlin"] if (_bsp.on() and getattr(mailbox, "path", "")) else None
        driver.form_marlin = FS.FormStore(path, mib, form=form, geometry=geo, fields=table, fingerprint=FS.checkpoint_fingerprint(ckpt),
                                          log=lambda m: logger.info("%s", m), shm_path=shm, index=index)
        _konto_form_ring("marlin", driver.form_marlin)
        # formhp-pfrelief-1121: the relief ring is a second store on this file (its own pinned ring, _attach_pf_relief)
        driver.form_marlin_args = dict(path=path, form=form, geometry=geo, fields=table, fingerprint=FS.checkpoint_fingerprint(ckpt), index=index)
    except Exception as exc:  # noqa: BLE001 -- a refused file is named; the ups convert as before
        logger.info("FORMHP-FORMSTORE host marlin not attached: %s: %s -- CPU experts are converted on the card", type(exc).__name__, str(exc)[:240])
        driver.form_marlin = None


def _attach_pf_relief(driver: Any, rt: Any, exchange: Any, tmap: Any, mailbox: Any, device: Any) -> Any:
    """formhp-pfrelief-1121 FORMHP-PFRELIEF (default ON): the host's prefill relief of
    its slow-link seats -- ``rt.pf_relief`` (layers/moe/formhp_pf_relief.PfRelief). auto = every compact seat in force keeps ``FLLIPER_FORMHP_PF_RELIEF_KEEP``
    experts per layer in a multi-chunk prefill window, the host streams the others from a relief ring of its own on the Marlin form file. Every reason it is not
    attached is one line; the windows then run as before. Never raises."""
    try:
        from flliper.srt.layers.moe import formhp_formstore as FS
        from flliper.srt.layers.moe import formhp_pf_relief as PR

        if not PR.on():
            logger.info("%s off (%s=off): every seat computes its own tier in a prefill window", PR.MARK, PR.ENV)
            return None
        args = getattr(driver, "form_marlin_args", None)
        if getattr(driver, "form_marlin", None) is None or not args:
            logger.info("%s not attached: no Marlin form file in the host process (FORMHP-FORMSTORE host marlin) -- the relieved experts have no source", PR.MARK)
            return None
        # lane P's exchange (the host runtime's: the compact seats are set on it); ``exchange`` here is the cascade's control channel
        exchange = getattr(rt, "exchange", None) or exchange
        order = tuple(sorted(exchange.geometry.peers))
        compact = dict(exchange.compact_tiers()) if hasattr(exchange, "compact_tiers") else {}
        auto = [order.index(p) for p in sorted(compact)]
        try:
            want_seats = PR.parse_seats(os.environ.get(PR.ENV), auto)
        except ValueError as exc:
            logger.warning("%s not attached: %s", PR.MARK, exc)
            return None
        pf_peers = set(getattr(exchange, "prefill_peers", order))
        seats: Dict[int, Tuple[int, int]] = {}
        for s_, keep in sorted(want_seats.items()):
            if not (0 <= int(s_) < len(order)) or order[int(s_)] not in pf_peers:
                logger.info("%s seat %s is not a prefill seat of this boot: not relieved", PR.MARK, s_)
                continue
            seats[order[int(s_)]] = (int(peer_tier(int(s_))), int(keep))
        if not seats:
            logger.info("%s not attached: no seat to relieve (%s=%s, compact seats %s)", PR.MARK, PR.ENV, os.environ.get(PR.ENV, "auto"), auto)
            return None
        wave = PR.wave_slots()
        want = PR.wanted_keys(tmap, seats, wave)
        stride = int(driver.form_marlin.stride)
        mib = int(os.environ.get(PR.ENV_RING_MIB, "0") or 0)
        if mib <= 0:
            # 1.25 x the experts wanted now + 128: the placer moves experts onto / off the seat while the server runs; the line's ring=in/wanted names a ring
            # that became too small (the experts beyond it stay with the seat), FLLIPER_FORMHP_PF_RELIEF_RING_MIB sets it
            mib = int(math.ceil(max(PR.RING_MIN_RECORDS, (5 * len(want)) // 4 + 128) * stride / float(1 << 20)))
        # step 2 (default): the Marlin partner cards compute the relieved experts -- the ring is a SHARED file they map by its name (their own loads, as the
        # buffer swap's Marlin ring) and the table tells each its share; FLLIPER_FORMHP_PF_RELIEF_PEERS=0 = the host card computes them (step 1)
        paths = PR.relief_paths(getattr(mailbox, "path", "") or "") if (PR.peers_on() and getattr(mailbox, "path", "")) else None
        if paths is not None:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(paths["ring"])
        # (368) formhp-pfrelief-onestore-1129: where the host's
        # MAIN Marlin form ring is the shared file the partner cards map (the buffer swap's) and Marlin partner cards compute the relieved experts, their
        # records are taken from THAT ring -- no relief ring is opened or pinned. Counted on the running boot Z1E13 29.11. (pf2b-snap-977-ep8/9/11: tier
        # map against the ring's keys): the main ring (14735 records) holds 1855-1924 of the x4 seat's 2031-2103 residents (91 %); the 179 missing are
        # the layers the V100 compute as PF2b stages. A relief ring of its own was 4503 MiB pinned on the main line (24.11.), beside a host with 2-4.5
        # GiB available.
        one_store, one_why = False, ""
        main0 = driver.form_marlin
        if not PR.one_store_on():
            one_why = f"{PR.ENV_ONE_STORE}=0"
        elif paths is None:
            one_why = "the partner cards do not compute the relieved experts (no shared files): the host card needs a ring it can read on its own stream"
        elif not (bool(getattr(main0, "ring_path", "")) and str(main0.ring_path) == paths["main"]):
            one_why = "the host's Marlin form ring is not the shared file the cards map"
        else:
            from flliper.srt import formhp_topology as _topo0

            _cards0 = _peer_cards(len(order))
            if any(c_.kernel == _topo0.KERNEL_MARLIN and order[s_] in pf_peers and order[s_] not in seats for s_, c_ in enumerate(_cards0)):
                one_store = True
            else:
                one_why = "no Marlin partner card takes shares"
        if one_store:
            store = main0
        else:
            store = FS.FormStore(args["path"], mib, form=args["form"], geometry=args["geometry"], fields=args["fields"], fingerprint=args["fingerprint"],
                                 log=lambda m: logger.info("%s", m), shm_path=paths["ring"] if paths is not None else None, index=args.get("index"))
            _konto_form_ring("relief", store)
            driver.form_relief = store
        codec = mailbox.codec
        codec_fn = (lambda l: codec.for_layer(int(l))) if hasattr(codec, "for_layer") else (lambda l: codec)
        sub = int(getattr(exchange.geometry, "prefill_sub_chunk_rows", 2048) or 2048)
        table, owner_cards = None, []
        if paths is not None:
            from flliper.srt import formhp_topology as _topo

            cards = _peer_cards(len(order))
            owner_cards = [1 + s_ for s_, c_ in enumerate(cards) if c_.kernel == _topo.KERNEL_MARLIN and order[s_] in pf_peers and order[s_] not in seats]
            # step 3: the CPU-tier experts come from the host's MAIN Marlin form ring when it is the shared file the cards map (the buffer swap's) and has this
            # ring's record layout; FLLIPER_FORMHP_PF_RELIEF_CPU=0 = the host's cold stream keeps every cold expert
            main = driver.form_marlin
            main_ok = ((one_store or PR.cpu_on()) and bool(getattr(main, "ring_path", "")) and str(main.ring_path) == paths["main"]
                       and int(main.stride) == int(store.stride) and int(main.rec_bytes) == int(store.rec_bytes))
            if owner_cards:
                table = PR.ReliefTable.create(paths["tab"], int(tmap.num_layers), wave, stride=int(store.stride), rec_bytes=int(store.rec_bytes),
                                              ring_bytes=0 if one_store else int(store.n_slots) * int(store.stride), peer_slots_=PR.share_slots(),
                                              main_bytes=int(main.n_slots) * int(main.stride) if main_ok else 0)
        # (368) with the ONE store the table always names the main ring (the relieved experts come from it); the CPU-tier experts follow their own switch
        cpu_store = driver.form_marlin if (table is not None and (PR.cpu_on() or not one_store)) else None
        rl = PR.PfRelief(tmap, seats, store, codec_fn, device, wave=wave, sub_chunk_rows=sub, host_tier=int(TIER_HOST), table=table, owner_cards=owner_cards,
                         layers_per_round=int(exchange.geometry.layers_per_round), cpu_store=cpu_store,
                         seat_of={order[int(s_)]: int(s_) for s_ in want_seats if 0 <= int(s_) < len(order)},
                         store_ring=PR.RING_MAIN if one_store else PR.RING_RELIEF, own_store=not one_store,
                         link_of={order[s_]: float(getattr(c_, "link_gbs", 0.0) or 0.0) for s_, c_ in enumerate(_peer_cards(len(order)))},
                         heat_fn=lambda: getattr(getattr(driver, "executor", None), "heat_prefill", None), owner_ranks={int(c): int(order[int(c) - 1]) for c in owner_cards})
        started = rl.refresh_ring(force=True)
        rt.pf_relief = driver.pf_relief = rl         # (the driver: qwen-uebertrag-1223 q5, its decode rounds keep the records of the relieved seat in the ring)
        logger.info("%s computed by: %s", PR.MARK, (f"the Marlin partner cards {owner_cards} (board cards; each loads its share from the shared ring {paths['ring']} over "
                                                    f"its own link, table {paths['tab']}, up to {PR.share_slots()} experts a layer and card; a card takes shares once its READY "
                                                    "word is set)") if table is not None else "the host card (step 1)")
        logger.info("%s CPU tier: %s", PR.MARK, ("the CPU-tier experts of a stream-all prefill window go to the partner cards too, from the host's shared Marlin ring "
                                                f"{paths['main']} (the host's cold stream keeps those whose record is not in it or that no block holds; {PR.ENV_CPU}=0 = "
                                                "off)") if rl.cpu_store is not None else "the host's cold stream computes every cold expert (as before)")
        if one_store:
            logger.info("%s ONE STORE: the relieved experts' records are taken from the host's ONE Marlin form ring %s (%d records) -- no relief ring is opened or "
                        "pinned; %d of the %d records wanted now are in it, %d are being read in the background (%s=0 = none is asked for); an expert whose record is "
                        "missing stays with its seat for the window (%s=0 = a relief ring of its own; formhp-pfrelief-onestore-1129)", PR.MARK, paths["main"],
                        int(store.n_slots), int(rl.stats["in_ring"]), int(rl.stats["wanted"]), int(started), PR.ENV_WANT, PR.ENV_ONE_STORE)
            logger.info("%s ON: seats %s (peer rank: tier, keep) are relieved in prefill windows of >= %d sub-chunks (one store; one block of %d slots, %d MiB, plan "
                        "post '%s'; %s=off = no relief, %s=<n>, %s=seat=keep,...)", PR.MARK, {p: v for p, v in sorted(seats.items())}, rl.min_chunks, wave,
                        PR.block_book_mib(), "prefill relief block", PR.ENV, PR.ENV_KEEP, PR.ENV)
            return rl
        logger.info("%s a relief ring of its OWN is opened (%s)", PR.MARK, one_why or "-")
        logger.info("%s ON: seats %s (peer rank: tier, keep) are relieved in prefill windows of >= %d sub-chunks -- their experts beyond keep are computed on the "
                    "host card from the relief ring (%d MiB pinned = %d records, %d wanted now, %d background reads started), one block of %d slots (%d MiB, plan "
                    "post '%s'); a record that is not in the ring leaves its expert with the seat for that window (%s=off = no relief, %s=<n>, %s=seat=keep,...)",
                    PR.MARK, {p: v for p, v in sorted(seats.items())}, rl.min_chunks, mib, int(store.n_slots), len(want), int(started), wave, PR.block_book_mib(),
                    "prefill relief block", PR.ENV, PR.ENV_KEEP, PR.ENV)
        return rl
    except Exception as exc:  # noqa: BLE001 -- named; the windows run as before
        logger.warning("FORMHP-PFRELIEF not attached: %s: %s -- every seat computes its own tier in a prefill window", type(exc).__name__, str(exc)[:300])
        return None


def _attach_bufswap(driver: Any, mailbox: Any, ckpt: str) -> None:
    """formhp-buffer-swap-1119 S5c: the buffer-swap executor on the host -- the lane board and the shared 1Cat ring next to
    the shared Marlin ring (``_attach_host_marlin_formstore``), named after the swap mailbox's file so every card finds them (``formhp_bufswap_peer.paths_for``),
    and the executor that replaces the cascade's place jobs (``driver._bufswap``; ``CascadeSwapDriver._advance`` ticks it). Every reason it is not attached is
    one line; the cascade then plans as before."""
    from flliper.srt.layers.moe import formhp_bufswap_exec as BX
    from flliper.srt.layers.moe import formhp_bufswap_lanes as LN
    from flliper.srt.layers.moe import formhp_bufswap_peer as BSP
    from flliper.srt.layers.moe import formhp_formstore as FS

    driver._bufswap = None
    if not BSP.on():
        logger.info("FORMHP-BUFSWAP OFF (%s=0): the cascade's place jobs move the experts", BSP.ENV_ON)
        return
    store = getattr(driver, "form_marlin", None)
    if store is None or not getattr(store, "ring_path", "") or not getattr(mailbox, "path", ""):
        logger.info("FORMHP-BUFSWAP not attached: no shared Marlin ring (form file / mailbox path missing) -- the cascade's place jobs move the experts")
        return
    p = BSP.paths_for(mailbox.path)
    try:
        cap = int(os.environ.get("FLLIPER_FORMHP_BUFSWAP_LANE_CAP", "128") or 128)
        board = LN.create_shared(p["lanes"], int(mailbox.n_seats), cap, own=True)
        onecat = None
        # formhp-exl3-1121: a ONE-FORM format (EXL3: a V100's arena rows are the host record's bytes) has no 1Cat file -- the V100 lanes load the host ring
        one_form = FS.one_form(_boot_format_name())
        # the V100 members open the 1Cat file WITH its interleave tag (1cat-nvfp4-i0-v1.bin, P2B67): the same names, first existing
        path1 = next((q for q in (FS.default_path(ckpt, FS.FORM_ONECAT, t) for t in ("i0", "i1", "")) if os.path.exists(q)), "") if (ckpt and not one_form) else ""
        if path1 and os.path.exists(path1):
            hdr = FS.read_header(path1)
            mib1 = int(os.environ.get("FLLIPER_FORMHP_BUFSWAP_ONECAT_MIB", "1024") or 1024)
            onecat = FS.FormStore(path1, mib1, form=FS.FORM_ONECAT, geometry=hdr.get("geometry", {}), fields=hdr["fields"], fingerprint=FS.checkpoint_fingerprint(ckpt),
                                  log=lambda m: logger.info("%s", m), shm_path=p["onecat"])
            _konto_form_ring("1cat", onecat)
        stream = torch.cuda.Stream(device=getattr(driver, "device", None)) if torch.cuda.is_available() else None

        def host_land(l: int, e: int, row: int) -> Any:
            from flliper.srt.layers.moe import formhp_swap_cascade as SC

            codec = mailbox.codec.for_layer(int(l)) if hasattr(mailbox.codec, "for_layer") else mailbox.codec
            blk = driver.store.host.blocks[int(l)]
            if stream is None:
                if SC.form_land_rows(store, blk, [int(row)], [(int(l), int(e))], codec) is None:
                    raise LookupError(f"host form landing refused ({l}, {e})")
                return None
            # every round already queued on the compute stream may still read a row a switch vacated: the copy is ordered behind them (a stream
            # wait on the device -- the host does not block)
            stream.wait_stream(torch.cuda.current_stream(stream.device))
            with torch.cuda.stream(stream):
                if SC.form_land_rows(store, blk, [int(row)], [(int(l), int(e))], codec) is None:
                    raise LookupError(f"host form landing refused ({l}, {e})")
                ev = torch.cuda.Event()
                ev.record(stream)
            return ev

        try:   # nemochonk-1220 (v13): the V100 members of a raw-format checkpoint land from their own checkpoint (v9's mailbox mode 'ckpt'): no 1Cat ring needed
            from flliper.srt.layers.moe import formhp_onecat_tier as _OTb

            _v100_ckpt = bool(ckpt) and onecat is None and bool(_OTb.member_ckpt_mode(ckpt))
        except Exception:  # noqa: BLE001 -- unknown: the V100 tiers without a ring stay refused by name (v12)
            _v100_ckpt = False
        driver._bufswap = BX.BufSwapHost(driver, board, {LN.RING_MARLIN: store, LN.RING_ONECAT: onecat}, v100_tiers=None, host_land=host_land,
                                         v100_ckpt=_v100_ckpt, v100_ring=LN.RING_MARLIN if one_form else LN.RING_ONECAT)
        try:   # formhp-buffer-swap-1119 S6a: the prefill's cold stream takes the same Marlin records (no ggml copy, no convert on the 5090)
            from flliper.srt.layers.moe import formhp_cold_stream as _CS

            tabs = driver.executor.tables

            def row_expert(l: int) -> Any:
                cr = np.asarray(tabs.cpu_row[int(l)])
                ids = np.full(int(cr.max()) + 1 if cr.size and int(cr.max()) >= 0 else 0, -1, np.int64)
                m = cr >= 0
                ids[cr[m]] = np.nonzero(m)[0]
                return ids

            _CS.FORM_SOURCE.update(store=store, row_expert_fn=row_expert,
                                   codec_fn=lambda l: mailbox.codec.for_layer(int(l)) if hasattr(mailbox.codec, "for_layer") else mailbox.codec)
        except Exception as exc:  # noqa: BLE001 -- named; the prefill streams ggml as before
            logger.warning("FORMHP-COLDSTREAM form source not set: %s: %s", type(exc).__name__, exc)
        from flliper.srt.layers.moe.formhp_ram_refill import attach_ram_source

        attach_ram_source(driver)
        logger.info("FORMHP-BUFSWAP ON: lanes %s (%d seats x %d), Marlin ring %s, 1Cat ring %s -- the place jobs of the cascade are replaced (%s=0 = off)",
                    p["lanes"], int(mailbox.n_seats), cap, store.ring_path,
                    getattr(onecat, "ring_path", "-") if onecat is not None else ("- (one form: the V100 lanes load the host ring)" if one_form else "- (no 1Cat form file)"),
                    BSP.ENV_ON)
        from flliper.srt import formhp_partner_balance as _pb

        _pb.replaced_by("FORMHP-BUFSWAP")   # v100-1225: the partners' balance step belongs to the plan this executor replaces
    except Exception as exc:  # noqa: BLE001 -- named; the cascade plans as before
        logger.warning("FORMHP-BUFSWAP not attached: %s: %s -- the cascade's place jobs move the experts", type(exc).__name__, str(exc)[:240])
        driver._bufswap = None


def _layer_order(tables: PlacementTables, layer: int, tier: int) -> List[int]:
    """Expert ids of ``tier`` on ``layer`` in ARENA ROW order (slot_of / cpu_row ascending)."""
    ids = np.flatnonzero(tables.tier_of[layer] == tier)
    key = tables.cpu_row[layer][ids] if tier == TIER_CPU else tables.slot_of[layer][ids]
    return [int(e) for e in ids[np.argsort(key, kind="stable")]]


def build_marlin_arenas(source: ExpertSource, tables: PlacementTables, tier: int,
                        layers: Optional[Iterable[int]] = None,
                        param_dtype: torch.dtype = torch.bfloat16) -> Dict[int, nl.MarlinExpertBlock]:
    """Marlin-layout arena of ``tier`` per layer: slot ``s`` of layer ``l`` is the expert with
    ``slot_of[l][e] == s`` (variant (a): every GPU tier, Marlin W4A16)."""
    if tier not in GPU_TIERS:
        raise FormhpConstructError(f"{tier_label(tier)} is not a GPU tier")
    out: Dict[int, nl.MarlinExpertBlock] = {}
    for layer in (range(tables.num_layers) if layers is None else layers):
        order = _layer_order(tables, layer, tier)
        experts = [source.native_expert(layer, e) for e in order]
        out[layer] = _expert_fmt(experts).native_to_marlin(_native_block(experts), param_dtype)
        source.layer_done(layer)
    return out


def build_cpu_arenas(source: ExpertSource, tables: PlacementTables,
                     layers: Optional[Iterable[int]] = None) -> Dict[int, list]:
    """CPU tier arena per layer: ``ExpertGGML`` list indexed by ``cpu_row`` (the format's ggml block layout, the checkpoint's
    block-scale values untouched -- NVFP4 e4m3 bytes + ``weight_scale_2`` as separate fp32 factors, INT4 g128 the fp16 scale
    widened to fp32; formhp-expfmt-1030: ``ExpertFormat.ggml_from_native``)."""
    out: Dict[int, list] = {}
    for layer in (range(tables.num_layers) if layers is None else layers):
        order = _layer_order(tables, layer, TIER_CPU)
        # nemochonk-1219 (e1): every expert kind has its CPU rows (a one-matrix expert: ``gate`` None -> the up rows alone, the
        # format's row kernel computes its activation) -- the refusal of 19.12. is gone with the kernel
        out[layer] = [_expert_fmt([ne]).ggml_from_native(ne.gate, ne.up, ne.down)
                      for ne in (source.native_expert(layer, e) for e in order)]
        source.layer_done(layer)
    return out


class MarlinArenas:
    """``layer ordinal -> MarlinExpertBlock`` of one GPU tier."""

    def __init__(self, blocks: Mapping[int, nl.MarlinExpertBlock]):
        self.blocks = dict(blocks)

    @classmethod
    def from_model_layers(cls, moe_blocks: Sequence[Tuple[int, Any]]) -> "MarlinArenas":
        """From the model's own MoE blocks (``form_a_moe_blocks`` order = layer ordinal) AFTER the regular loader
        and ``process_weights_after_loading`` (the module holds exactly this tier's slots; the loader seams map
        logical ids to slots)."""
        return cls({ordinal: nl.MarlinExpertBlock.from_layer(mlp.experts) for ordinal, (_lid, mlp) in enumerate(moe_blocks)})


# ===========================================================================
# 3. Tier compute (what a TierExpertsFn is on each device)
# ===========================================================================
def _read_native_from_marlin(block: nl.MarlinExpertBlock, slot: int) -> NativeExpert:
    """Slot ``slot`` of a Marlin block -> NativeExpert (formhp-expfmt-1030: the block's own format, read from the block)."""
    from flliper.srt import formhp_expert_format as _ef

    return NativeExpert(*_ef.format_of_marlin_block(block).marlin_to_projections(block, slot))


def _dequant(proj: Tuple[torch.Tensor, torch.Tensor, float]) -> torch.Tensor:
    from flliper.srt import formhp_expert_format as _ef

    return _ef.format_of_projection(proj).dequant_projection_float64(proj).to(torch.float32)


def dense_expert_forward(ne: NativeExpert, x: torch.Tensor) -> torch.Tensor:
    """fp32 forward of one NativeExpert (float64-oracle dequant, fp32 matmuls): the dense reference. Gated SwiGLU, or -- nemochonk-1219
    (e1), ``ne.gate`` None -- the one-matrix kind ``down(clamped_relu2(up x))`` with the boot kind's clamp
    (``grouped_common.clamped_relu2_f32``: THE definition every stage is held to). A gated kind with a limit c (DeepSeek-V4.1): ``down(silu(min(gate x, c)) * clip(up x, -c, c))``."""
    from flliper.srt.expfmt.entry import current_kind

    x, kind = x.to(torch.float32), current_kind()
    if ne.gate is None:
        from flliper.srt.expfmt.loaders.grouped_common import clamped_relu2_f32

        if kind.gated:
            raise FormhpConstructError("an expert without a gate projection under a gated expert kind (the boot adapter names the kind)")
        return clamped_relu2_f32(x @ _dequant(ne.up).T, float(kind.clamp)) @ _dequant(ne.down).T
    wg, wu, wd = _dequant(ne.gate), _dequant(ne.up), _dequant(ne.down)
    g, u = x @ wg.T, x @ wu.T
    if float(kind.clamp) > 0.0:
        g, u = g.clamp_max(float(kind.clamp)), u.clamp(-float(kind.clamp), float(kind.clamp))
    return ((g * torch.sigmoid(g)) * u) @ wd.T


class ReferenceMarlinExperts(fw.ReferenceTierExperts):
    """CPU ``TierExpertsFn`` over Marlin arenas: slot -> bit-exact inverse conversion -> dequant -> fp32 SwiGLU.
    What the Marlin W4A16 masked-id call (``MarlinTierExperts``) is compared against; also exercises the arena
    ordering end to end (a wrong slot or layout is a wrong number)."""

    def __init__(self, arenas: MarlinArenas):
        self.arenas = arenas
        super().__init__(self._apply)

    def _apply(self, layer: int, slot: int, x: torch.Tensor) -> torch.Tensor:
        return dense_expert_forward(_read_native_from_marlin(self.arenas.blocks[layer], slot), x)


class MarlinTierExperts:
    """CUDA ``TierExpertsFn``: ``formhp_marlin_grouped.marlin_masked_moe`` over the tier's arena (lanes with
    slot -1 contribute exactly 0). Returns fp32 [T, H]. ``mode`` None (default) = the module's resolution:
    ``FLLIPER_FORMHP_MARLIN_CALL`` else ``filtered`` (the measured-fastest form, 25.10. window); before 26.10. this was
    hard-wired to "filtered" and the env knob never reached the live path."""

    def __init__(self, arenas: MarlinArenas, mode: Optional[str] = None):
        self.arenas = arenas
        self.mode = mode

    def __call__(self, layer, h, slots, weights):
        from flliper.srt.layers.moe.formhp_marlin_grouped import marlin_masked_moe

        return marlin_masked_moe(h, self.arenas.blocks[layer], slots.to(torch.int32).contiguous(),
                                 weights.to(torch.float32).contiguous(), mode=self.mode, out_fp32=True)

    @staticmethod
    def takes_beside(rows: int) -> bool:
        """qwen-1223 (FORMHP-COLD-BESIDE): does one call of ``rows`` rows compute this tier's experts and a second block now."""
        from flliper.srt.layers.moe.formhp_marlin_grouped import takes_beside

        return takes_beside(rows)

    def places(self, layer: int) -> int:
        """The places of the layer's arena: a second block's ids begin behind them."""
        return int(self.arenas.blocks[layer].w13.shape[0])

    def beside(self, layer, h, ids, weights, block):
        """:meth:`__call__` over the tier's arena and ``block``: an id from :meth:`places` on is a place of ``block``."""
        from flliper.srt.layers.moe.formhp_marlin_grouped import Beside, marlin_masked_moe

        return marlin_masked_moe(h, self.arenas.blocks[layer], ids.to(torch.int32).contiguous(), weights.to(torch.float32).contiguous(), mode=self.mode, out_fp32=True,
                                 beside=Beside(block, self.places(layer)))

    def call_bf16(self, layer, h, slots, weights):
        """The same call, the output left in the experts' own precision (bf16, contiguous): no widening kernel behind the Marlin call. The
        peer device window's put kernel reads it as is (formhp-peerrtt-1026 G); ``.to(float32)`` of this tensor == ``__call__``'s result."""
        from flliper.srt.layers.moe.formhp_marlin_grouped import marlin_masked_moe

        out = marlin_masked_moe(h, self.arenas.blocks[layer], slots.to(torch.int32).contiguous(),
                                weights.to(torch.float32).contiguous(), mode=self.mode)
        return (out if out.dtype == torch.bfloat16 else out.to(torch.bfloat16)).contiguous()

    def call_bf16_masked(self, layer, h, slots, weights):
        """formhp-moewin-1029 (FORMHP-MOE-LEAN): :meth:`call_bf16` for weights that are already +0.0 on the -1 lanes (the peer device window
        masks them right before the call): the lean chain may serve it (no second mask, one captured workspace, the masked sum-reduce
        epilog); bit-identical to :meth:`call_bf16`."""
        from flliper.srt.layers.moe.formhp_marlin_grouped import marlin_masked_moe

        out = marlin_masked_moe(h, self.arenas.blocks[layer], slots.to(torch.int32).contiguous(),
                                weights.to(torch.float32).contiguous(), mode=self.mode, masked_weights=True)
        return (out if out.dtype == torch.bfloat16 else out.to(torch.bfloat16)).contiguous()

    def call_own_masked(self, layer, h, slots, weights):
        """v100-1223: :meth:`call_bf16_masked`, but a pass that sums in FP32 (FORMHP-WINDOW-ONE) hands its sums over as they are; the peer window's put kernel rounds them on the way out."""
        from flliper.srt.layers.moe.formhp_marlin_grouped import marlin_masked_moe

        return marlin_masked_moe(h, self.arenas.blocks[layer], slots.to(torch.int32).contiguous(),
                                 weights.to(torch.float32).contiguous(), mode=self.mode, masked_weights=True, own_precision=True).contiguous()

    def call_add(self, layer, h, slots, weights, add):
        """formhp-moewin-1029 (FORMHP-MOE-LEAN): the host window's total in ONE call -- ``__call__(...) + add.to(float32)`` (fp32 [T, H],
        contiguous; ``add`` = the shared expert or None, a tensor or a thunk evaluated after the expert GEMMs: the window's stamp and
        side-stream join go there). ``weights`` must be +0.0 on the -1 lanes (``tier_inputs`` / the window prep kernel). Bit-identical to
        ``__call__`` + the window's widening add."""
        from flliper.srt.layers.moe.formhp_marlin_grouped import marlin_masked_moe

        return marlin_masked_moe(h, self.arenas.blocks[layer], slots.to(torch.int32).contiguous(),
                                 weights.to(torch.float32).contiguous(), mode=self.mode, masked_weights=True, out_fp32=True,
                                 add=add)


class Avx2CpuEngine:
    """The CPU tier's engine for the door poller / cold waves: ``(layer, x, rows, w) -> fp32 [n, H]`` over the
    AVX2 pools (per-CCD worker pools of wip/formhp-c-1025).

    Direct path (formhp-cpucold-1026, default; ``FLLIPER_FORMHP_CPU_ENGINE_DIRECT``): ONE ctypes call per request,
    ``formhp_tier_run_refs`` -- the same C++ body the GPU-visible door's adapter runs (miss union: each touched expert
    read once for all rows; one batched run of all of them on the pools; routing-weight combine), with the GIL released
    for all of it. The Python side only refreshes the ExpertRef of the touched experts (pointers + scales are read from
    ``self.arenas`` at call time, so an in-place swap write is seen exactly as by the Python loop). Needs bf16 ``x``
    (the door and the cold wave both carry the bf16 wire activations); anything else takes the Python loop.

    Python loop (the A/B form, and fp32 inputs): groups lookups by CPU row, runs the experts as one batch (<= 64 tokens
    per call), combines with the routing weights in fp32."""

    MAX_TOKENS = 64

    def __init__(self, cpu_arenas: Mapping[int, list], pool: Any = None, *, place: bool = True,
                 direct: Optional[bool] = None):
        from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
        from flliper.srt.layers.moe import formhp_cpu_tier as T

        self.pool = pool if pool is not None else T.CpuTier()
        self._owns_pool = pool is None
        self.arenas = {l: (self.pool.place(v) if place and v else v) for l, v in cpu_arenas.items()}
        self.calls = 0
        self.direct_calls = 0
        if direct is None:
            from flliper.srt.environ import envs

            direct = bool(envs.FLLIPER_FORMHP_CPU_ENGINE_DIRECT.get())
        self.direct = bool(direct)
        self._k = k
        self._refs = {l: (k.ExpertRef * max(len(v), 1))() for l, v in self.arenas.items()}
        self._ref_regrows = 0
        self._nstats = int(k.lib().formhp_tier_adapter_nstats())
        self._st = (ctypes.c_uint64 * self._nstats)()

    def close(self) -> None:
        if self._owns_pool:
            self.pool.close()

    def _refs_for(self, layer: int, n: int):
        """formhp-bootcrash-b5-1113 (boot b77afce948_1113_115339 TP0 'IndexError: invalid index' at ``ref = refs[r]``): the ExpertRef
        table of a layer holds one entry per arena row, but the arena is NOT fixed after __init__ -- the KV-elastic CPU-ROWS-GROW
        (formhp-verein-1111, ``append_reserve_rows_layer``) appends reserve rows IN PLACE to the very lists this engine reads (``engine.arenas``
        is the cascade store's ``cpu``, formhp_construct :2767) and may add a layer's list after the engine exists. The table sized at
        __init__ then ended below a valid row (ctypes: 'invalid index'), and the C call, which takes ``len(arena)`` as the table length,
        would have read past it. The table follows the arena: rebuilt to ``n`` entries (old entries copied) when it is shorter or missing.
        Entries are rewritten per call for the touched rows, so a rebuild loses nothing."""
        refs = self._refs.get(layer)
        if refs is None or len(refs) < n:
            grown = (self._k.ExpertRef * max(int(n), 1))()
            if refs is not None:
                ctypes.memmove(grown, refs, ctypes.sizeof(refs))
            self._refs[layer] = refs = grown
            self._ref_regrows += 1
        return refs

    def stats(self) -> Dict[str, int]:
        """C counters of the direct path (calls, rows, unique_experts, bytes, compute_ns, max_compute_ns, errors, last_err)."""
        names = ("calls", "rows", "unique_experts", "bytes", "compute_ns", "max_compute_ns", "errors", "last_err")
        return dict(zip(names, list(self._st)))

    def __call__(self, layer: int, x: torch.Tensor, rows: torch.Tensor, w: torch.Tensor, prompt: bool = False) -> torch.Tensor:
        self.calls += 1
        if self.direct and x.dtype == torch.bfloat16 and x.device.type == "cpu":
            return self._direct(layer, x, rows, w, prompt)
        return self._python(layer, x, rows, w, prompt)

    def prompt(self, layer: int, x: torch.Tensor, rows: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """gguf-cpu16-1229: the same for a window of a prompt. A format's own kernel may have a finer arithmetic for it (GGUF: activations of 15 bits, ``gguf_cpu.prompt_arith``)."""
        return self(layer, x, rows, w, True)

    def _direct(self, layer: int, x: torch.Tensor, rows: torch.Tensor, w: torch.Tensor, prompt: bool = False) -> torch.Tensor:
        from flliper.srt.layers.moe import formhp_door_runtime as R

        k = self._k
        n, kk = rows.shape
        H = int(x.shape[1])
        x = x.contiguous()
        r32 = rows.to(torch.int32).contiguous()
        w32 = w.to(torch.float32).contiguous()
        out = torch.empty((n, H), dtype=torch.float32)
        arena = self.arenas[layer]
        n_arena = len(arena)  # ONE read: the arena may grow under a CPU-ROWS-GROW between two len() calls
        refs = self._refs_for(layer, n_arena)
        live = r32.numpy()
        live = live[live >= 0]
        if live.size == 0:
            return out.zero_()
        for r in np.unique(live).tolist():
            if r >= n_arena:
                raise FormhpConstructError(f"CPU row {r} outside layer {layer}'s arena ({n_arena} experts)")
            e = arena[r]
            ref = refs[r]
            ref.gu, ref.down = e.gu.data_ptr(), e.down.data_ptr()
            ref.sg, ref.su, ref.sd = e.sg, e.su, e.sd
            ref.n_embd, ref.n_ff = e.n_embd, e.n_ff
            ref.fmt = k.fmt_word(e)  # formhp-expfmt-gguf-1030
        call = R.TierCall(0, int(layer), n, x.data_ptr(), r32.data_ptr(), w32.data_ptr(), out.data_ptr(),
                          R.Geom(n, H, kk, 0))
        rc = (k.lib().formhp_tier_run_prompt if prompt else k.lib().formhp_tier_run_refs)(self.pool.group_handle, refs, n_arena, ctypes.byref(call), self._st)
        if rc != 0:
            raise FormhpConstructError(
                f"CPU tier direct call refused layer {layer} ({n} rows): tier error {rc} "
                "(1 layer, 2 id range, 3 no expert, 4 geometry, 5 kernel)"
            )
        self.direct_calls += 1
        return out

    def _python(self, layer: int, x: torch.Tensor, rows: torch.Tensor, w: torch.Tensor, prompt: bool = False) -> torch.Tensor:
        n, k = rows.shape
        out = torch.zeros((n, x.shape[1]), dtype=torch.float32)
        arena = self.arenas[layer]
        xf = x.to(torch.float32)
        calls, meta = [], []
        for r in torch.unique(rows[rows >= 0]).tolist():
            tok = torch.nonzero((rows == r).any(dim=1)).squeeze(1)
            for s in range(0, tok.numel(), self.MAX_TOKENS):
                part = tok[s: s + self.MAX_TOKENS]
                calls.append((arena[int(r)], xf[part].contiguous()))
                meta.append((int(r), part))
        for (r, part), y in zip(meta, self.pool.run(calls, prompt=True) if prompt else self.pool.run(calls)):
            wt = torch.where(rows[part] == r, w[part], torch.zeros_like(w[part])).sum(dim=1, keepdim=True)
            out[part] += wt * y
        return out


class CpuService:
    """The CPU tier behind the door: WP6 mailbox + abort mirrors, the host-side ``DoorCpuTier`` (a
    ``fw.CpuTier``), and the poller THREAD over ``engine``. ``start()``/``stop()``; the poller never spins
    unbounded (it sleeps between reads, leaves on its mirror / the release word / ``stop``)."""

    def __init__(self, engine: Callable, *, hidden: int, topk: int, max_rows: int = 8,
                 layers_per_round: int = door.C["FORMHP_DOOR_LAYERS_PER_ROUND"],
                 deadline_ns: int = 10_000_000_000, poll_sleep_s: float = 50e-6):
        self.mailbox = door.BytesMailbox(door.MailboxLayout(max_rows=max_rows, hidden=hidden, topk=topk))
        self.mirrors = fw.DoorAbortMirrors()
        self.tier = fw.DoorCpuTier(self.mailbox, self.mirrors, layers_per_round=layers_per_round,
                                   deadline_ns=deadline_ns)
        self.poller = fw.DoorCpuPoller(self.mailbox, self.mirrors, engine, layers_per_round=layers_per_round,
                                       poll_sleep_s=poll_sleep_s)
        self.engine = engine
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.error: Optional[BaseException] = None

    def start(self) -> "CpuService":
        def run():
            try:
                self.poller.run(self._stop.is_set)
            except BaseException as exc:  # noqa: BLE001
                self.error = exc
                logger.error("FORMHP-CPU-POLLER died: %r", exc)

        self._thread = threading.Thread(target=run, name="formhp-cpu-poller", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)


# ---------------------------------------------------------------------------
# WP9 cold waves -> the prefill hook
# ---------------------------------------------------------------------------
class CpuWaveExecutor:
    """Executes ONE wave's experts for a prefill chunk. Default = the CPU engine computes them (always correct;
    the cold-wave plan decides the grouping and is the instrument). The metal executor (H2D of the wave's
    experts into per-card scratch + native/Marlin call on that card) is another object with the same call
    signature: ``(layer, wave_rows, x, rows, w) -> fp32 [T, H]`` where ``wave_rows`` is the tuple of CPU rows the
    wave covers."""

    name = "cpu-engine"

    def __init__(self, engine: Callable):
        self.engine = engine

    def __call__(self, layer: int, wave_rows: Sequence[int], x: torch.Tensor, rows: torch.Tensor,
                 w: torch.Tensor) -> torch.Tensor:
        keep = torch.zeros_like(rows, dtype=torch.bool)
        for r in wave_rows:
            keep |= rows == int(r)
        masked_rows = torch.where(keep, rows, torch.full_like(rows, -1))
        masked_w = torch.where(keep, w, torch.zeros_like(w))
        return self.engine(layer, x, masked_rows, masked_w)


class ColdWavePrefill:
    """The WP11 ``cold_wave`` hook for prefill / overflow windows (``FormhpHostRuntime(cold_wave=...)``).

    Plans the layer's cold experts into waves (WP9: link quotas proportional to the links, scratch-bounded
    waves, every touched cold expert exactly once) and runs the waves through ``executor``. ``stats`` keeps the
    plan numbers the instruments report (waves, experts, predicted stream seconds)."""

    def __init__(self, executor: Callable, links: Any = None, dram: Any = None, expert_bytes: Optional[int] = None):
        from flliper.srt.formhp_plan import expert_layer_bytes
        from flliper.srt.layers.moe import formhp_cold_waves as cw

        self.cw = cw
        self.executor = executor
        self.links = links if links is not None else cw.default_links()
        self.dram = dram if dram is not None else cw.HostDram.from_seat_state(False)
        self.expert_bytes = int(expert_bytes if expert_bytes is not None else expert_layer_bytes())  # formhp-expfmt-1030
        self.stats = {"calls": 0, "waves": 0, "experts": 0, "stream_s": 0.0}
        # formhp-cpucold-1026: the executor IS the CPU engine (no H2D metal executor installed). Then the waves are only the
        # plan/instrument: the layer's cold experts run as ONE engine request (the engine takes the miss union itself; per-wave
        # masked calls re-scanned the whole request once per wave), and a decode-size overflow window gains nothing from this
        # path -- FormhpHostRuntime keeps such a window on the door, overlapped (see ``runs_on_cpu`` there).
        self.runs_on_cpu = getattr(executor, "name", None) == CpuWaveExecutor.name and hasattr(executor, "engine")

    def __call__(self, layer: int, h: torch.Tensor, slots: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        cw = self.cw
        live = slots[slots >= 0]
        counts = torch.bincount(live.long()).tolist() if live.numel() else []
        ids = [r for r, c in enumerate(counts) if c > 0]
        demand = cw.layer_demand(layer, ids, counts) if ids else cw.LayerDemand(layer, (), ())
        plan = cw.plan_layer_waves(demand, self.links, self.dram, expert_bytes=self.expert_bytes) if ids else None
        out = torch.zeros((h.shape[0], h.shape[1]), dtype=torch.float32)
        self.stats["calls"] += 1
        if plan is None:
            return out
        self.stats["waves"] += len(plan.waves)
        self.stats["experts"] += plan.n_experts
        self.stats["stream_s"] += plan.stream_s
        if self.runs_on_cpu:
            return getattr(self.executor.engine, "prompt", self.executor.engine)(layer, h, slots, weights).to(torch.float32)      # (gguf-cpu16-1229: as PrefillCpuSplit.run)
        for wave in plan.waves:
            rows = tuple(e for per in wave.per_link for e in per)
            out += self.executor(layer, rows, h, slots, weights)
        return out


# ===========================================================================
# 4. Swaps: observer, mirror, in-process data plane
# ===========================================================================
class ExecutorObserver:
    """Feeds the executor's per-layer heat windows from the host's windows (``FormhpHostRuntime(observe=...)``).
    formhp-swaps-1026: the SAME counts also go to the live heat recorder (``formhp_swap_cascade.HeatRecorder``) whose
    dump is the next boot's ``FLLIPER_FORMHP_HEAT_PRIOR`` -- one counter set for the cascade and the placement."""

    def __init__(self, executor, num_experts: int, recorder: Any = None, tier_cost: Any = None):
        self.executor = executor
        self.num_experts = num_experts
        self.recorder = recorder
        if getattr(recorder, "prior", None) is not None and hasattr(executor, "__dict__"):
            executor.__dict__["_heat_prior"] = recorder.prior      # nemochonk-1223: formhp_promo.estimate_of
        #: formhp-slotcost-1026: FORMHP-TIER-COST recorder (``formhp_tier_cost.TierCostRecorder``): the same rows, counted per
        #: tier with the executor's LIVE table on the sampled decode rounds
        self.tier_cost = tier_cost
        #: formhp-p1v100class-1107: FORMHP-SEAT-HITS recorder (``attach_seat_hits``; None on a boot without external partner cards)
        self.seat_hits = None
        #: tuisignal-1109: FORMHP-TIER-HITS (formhp_tier_hits.py) -- the decode lookups each tier served, one line per 64 drained rounds, from the
        #: executor's own per-tier counters (``tier_lookups``); no device read, ticked by :meth:`counts_all` after ``observe_rows``
        self.tier_hits = self._make_tier_hits()
        self.class_fit = None
        self.prefill_clock = None

    def __call__(self, layer: int, ids: torch.Tensor) -> None:
        counts = torch.bincount(ids.reshape(-1).long().cpu(), minlength=self.num_experts)
        self.counts(layer, counts)

    def counts(self, layer: int, counts: torch.Tensor) -> None:
        """formhp-v-1025: the captured window counts the routed lookups per expert ON THE DEVICE; its drain hands the row here.
        formhp-cascadetune-1026: an executor with ``observe_row`` (the cascade's) takes the row as one numpy array -- the dict
        path cost 5.9 ms per round (48 layers) in the drain before every replay, i.e. on the host's critical path."""
        row = counts.reshape(-1).cpu() if isinstance(counts, torch.Tensor) else torch.as_tensor(counts).reshape(-1)
        if self.recorder is not None:
            self.recorder.add(layer, row)
        if self.tier_cost is not None:
            try:
                tables = getattr(self.executor, "tables", None)
                if tables is not None:
                    self.tier_cost.on_row(layer, row.numpy(), tables.tier_of[int(layer)])
            except Exception as exc:  # noqa: BLE001 -- an instrument never breaks the drain
                logger.debug("FORMHP-TIER-COST row feed failed: %s", exc)
        observe_row = getattr(self.executor, "observe_row", None)
        if observe_row is not None:
            observe_row(layer, row.numpy())
            return
        nz = torch.nonzero(row).squeeze(1).tolist()
        self.executor.observe_counts(layer, {int(e): int(row[e]) for e in nz})

    def prefill_counts(self, layer: int, counts: Any) -> None:
        """formhp-kvback-1030 Hebel 2: one PREFILL window's routed-lookup counts. The heat recorder (the next boot's prior)
        and the tier-cost recorder get the row as before (``counts``); the cascade executor takes it through
        ``observe_prefill_row`` -- kept out of the decode placement's heat under FLLIPER_FORMHP_SWAP_HEAT_SPLIT. An executor
        without it: ``counts`` unchanged. nemochonk-1224: the prompt of a probe goes nowhere (formhp_probes)."""
        if _probes.NOW[0]:
            if int(layer) == 0:
                _probes.left_out("prompts")
            return
        fn = getattr(self.executor, "observe_prefill_row", None)
        if fn is None:
            if self.recorder is not None:   # residency-1109: the recorder takes it as decode in ``counts``; book it as prefill too
                self._mark_prefill(layer, counts)
            self.counts(layer, counts)
            return
        row = counts.reshape(-1).cpu() if isinstance(counts, torch.Tensor) else torch.as_tensor(counts).reshape(-1)
        if self.recorder is not None:
            self.recorder.add(layer, row)
            self._mark_prefill(layer, row)
        if self.tier_cost is not None:
            try:
                tables = getattr(self.executor, "tables", None)
                if tables is not None:
                    self.tier_cost.on_row(layer, row.numpy(), tables.tier_of[int(layer)])
            except Exception as exc:  # noqa: BLE001 -- an instrument never breaks the drain
                logger.debug("FORMHP-TIER-COST row feed failed: %s", exc)
        fn(layer, row.numpy())

    def _mark_prefill(self, layer: int, row: Any) -> None:
        """residency-1109: the heat recorder's prefill share (``HeatRecorder.mark_prefill``) -- FORMHP-RESIDENCY's decode-only heat. An instrument."""
        try:
            mp = getattr(self.recorder, "mark_prefill", None)
            if mp is not None:
                mp(layer, row)
        except Exception as exc:  # noqa: BLE001
            logger.debug("FORMHP-RESIDENCY prefill mark failed: %s", exc)

    def _make_tier_hits(self) -> Any:
        try:
            from flliper.srt import formhp_tier_hits as _th

            if getattr(self.executor, "tier_lookups", None) is None:
                return None
            if not callable(getattr(self.executor, "observe_rows", None)):
                # review tuisignal-1109 A2: only the cascade executor has observe_rows (the drain's tick sits behind it); SwapExecutor has tier_lookups
                # but would never tick -- named once instead of silent
                logger.info("%s OFF by=no_observe_rows: the executor %s has no observe_rows (only the swap cascade's does)", _th.MARK,
                            type(self.executor).__name__)
                return None

            return _th.make(self.executor)
        except Exception as exc:  # noqa: BLE001 -- an instrument never stops the observer
            logger.warning("FORMHP-TIER-HITS not armed: %s: %s", type(exc).__name__, exc)
            return None

    #: formhp-heatcum-1120: ``counts_all`` takes ``rounds`` (one take of the cumulative heat can cover several decode rounds)
    takes_rounds = True

    def counts_all(self, heat: Any, rnd: Optional[int] = None, rounds: int = 1) -> None:
        """formhp-rundenaufwand-1027: the captured window's whole drain (``[L, E]``, row ``l`` = layer ``l``) -- what
        :meth:`counts` does for ``l = 0 .. L-1``, with ONE call into each consumer that has a matrix form (the heat recorder's
        ``add_all``, the tier-cost recorder's ``on_rows``, the cascade executor's ``observe_rows``). FORMHP-DSTEP
        ``v_drain`` was ~2 ms per round (19:27 boot 1.77, formb69 2.15) for 48 x ~15 small numpy calls in the host's serial
        stretch before the verify replay. A consumer without the matrix form gets its per-layer calls, as before."""
        m = heat.detach().reshape(heat.shape[0], -1).cpu() if isinstance(heat, torch.Tensor) else torch.as_tensor(heat)
        L = int(m.shape[0])
        if L == 0:
            return
        add_all = getattr(self.recorder, "add_all", None) if self.recorder is not None else None
        if self.recorder is not None:
            if add_all is not None:
                add_all(m)
            else:
                for l in range(L):
                    self.recorder.add(l, m[l])
        mn = m.numpy()
        # nemochonk-1222: a take can cover many rounds (the host a round ahead of the card: its counters come late). What describes ONE round -- the distinct experts a card
        # touched, set against that round's time -- must not see the sum of many: it pauses, its figures in force stand. What adds up (the heat, the lookups per tier, the
        # decay clock) takes the whole.
        one_round = int(rounds) <= 1
        if self.tier_cost is not None and one_round:
            try:
                tables = getattr(self.executor, "tables", None)
                if tables is not None:
                    on_rows = getattr(self.tier_cost, "on_rows", None)
                    if on_rows is not None:
                        on_rows(mn, tables.tier_of)
                    else:
                        for l in range(L):
                            self.tier_cost.on_row(l, mn[l], tables.tier_of[int(l)])
            except Exception as exc:  # noqa: BLE001 -- an instrument never breaks the drain
                logger.debug("FORMHP-TIER-COST row feed failed: %s", exc)
        cs = getattr(self, "cold_source", None)  # formhp-roundclock-1107 (D): FORMHP-COLD-SOURCE on the same matrix (sampled inside)
        if cs is not None and one_round:
            try:
                tables = getattr(self.executor, "tables", None)
                if tables is not None:
                    cs.on_rows(mn, tables.tier_of, tables.cpu_row)
            except Exception as exc:  # noqa: BLE001 -- an instrument never breaks the drain
                logger.debug("FORMHP-COLD-SOURCE feed failed: %s", exc)
        sh = getattr(self, "seat_hits", None)  # formhp-p1v100class-1107: FORMHP-SEAT-HITS (a counter test; snapshot every 16th round)
        if sh is not None:
            try:
                tables = getattr(self.executor, "tables", None)
                if tables is not None:
                    sh.on_rows(mn if one_round else None, tables.tier_of, rnd)   # (None: no sample; the decode clock behind it goes on)
            except Exception as exc:  # noqa: BLE001 -- an instrument never breaks the drain
                logger.debug("FORMHP-SEAT-HITS feed failed: %s", exc)
        observe_rows = getattr(self.executor, "observe_rows", None)
        if observe_rows is not None:
            # nemochonk-1221 (k46i): the windows this take covers -- Basalt counts an expert ONCE per window (formhp_promo.feed reads it); a
            # cumulative take (formhp-heatcum-1120) covers several decode rounds
            try:
                self.executor._take_windows = max(1, int(rounds))
            except Exception:  # noqa: BLE001 -- a stand-in executor: one window
                pass
            try:
                observe_rows(mn)
            finally:
                try:
                    self.executor._take_windows = 1
                except Exception:  # noqa: BLE001
                    pass
            if int(rounds) > 1:
                # formhp-heatcum-1120: this take covered ``rounds`` decode rounds -- the usage's round clock (decay, re-rank period, the tuner's
                # blocks) counts all of them, not one per take
                adv = getattr(self.executor, "advance_rounds", None)
                if adv is not None:
                    adv(int(rounds) - 1)
            th = self.tier_hits   # tuisignal-1109: the window line of the lookups per tier (one int compare per drained round)
            if th is not None:
                th.tick(rnd)
            return
        observe_row = getattr(self.executor, "observe_row", None)
        for l in range(L):
            if observe_row is not None:
                observe_row(l, mn[l])
            else:
                row = m[l]
                nz = torch.nonzero(row).squeeze(1).tolist()
                self.executor.observe_counts(l, {int(e): int(row[e]) for e in nz})


def _tier_cost_recorder(boot: "BootPlan") -> Any:
    """formhp-slotcost-1026: the host's FORMHP-TIER-COST recorder, sampling the decode rounds at the graph clock's rate
    (None when switched off or the boot has no checkpoint key). Never raises."""
    try:
        from flliper.srt import formhp_tier_cost as tc
        from flliper.srt.environ import envs

        return tc.recorder_for(boot, every=int(envs.FLLIPER_FORMHP_GRAPHCLOCK_EVERY.get()))
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.warning("FORMHP-TIER-COST recorder not armed: %s: %s", type(exc).__name__, exc)
        return None


def mirror_tables(tier_map: ExpertTierMap):
    """The swap executor's host mirror (numpy ``TierTables``) of a live map."""
    from flliper.srt.layers.moe.formhp_swaps import TierTables

    return TierTables(tier_map.tier_of.detach().cpu().numpy().copy(), tier_map.slot_of.detach().cpu().numpy().copy(),
                      tier_map.cpu_row.detach().cpu().numpy().copy())


class Nvfp4ArenaStore:
    """Read / write whole experts across the arenas of one process (``NativeExpert`` pivot): Marlin GPU tiers
    and the ggml CPU tier. Backing of :class:`ArenaSwapBackend`."""

    def __init__(self, gpu: Mapping[int, MarlinArenas], cpu: Optional[Mapping[int, list]] = None,
                 param_dtype: torch.dtype = torch.bfloat16):
        self.gpu = dict(gpu)
        self.cpu = cpu
        self.param_dtype = param_dtype

    def read(self, tier: int, layer: int, addr: int) -> NativeExpert:
        if tier == TIER_CPU:
            from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k

            from flliper.srt import formhp_expert_format as _ef

            return NativeExpert(*_ef.current().native_from_ggml(self.cpu[layer][addr]))  # formhp-expfmt-1030
        return _read_native_from_marlin(self.gpu[tier].blocks[layer], addr)

    def write(self, tier: int, layer: int, addr: int, ne: NativeExpert) -> None:
        if tier == TIER_CPU:
            from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k

            new = _expert_fmt([ne]).ggml_from_native(ne.gate, ne.up, ne.down)  # formhp-expfmt-1030
            old = self.cpu[layer][addr]
            from flliper.srt.layers.moe import formhp_row_gen as _rowgen

            _rowgen.busy(old)  # formhp-rmcp3-1104: this store writes a CPU row too -- its generation moves (busy, then a fresh stamp)
            old.gu.copy_(new.gu)
            old.down.copy_(new.down)
            old.sg, old.su, old.sd = new.sg, new.su, new.sd
            if getattr(old, "_reserve", False):  # formhp-int-1027: a RESERVE row is backed from now on (row_has_bytes)
                old._filled = True
            _rowgen.stamp(old)
            return
        blk = self.gpu[tier].blocks[layer]
        from flliper.srt import formhp_expert_format as _ef

        fmt = _ef.format_of_arena(blk)  # formhp-expfmt-gguf-1030: the arena's own format (GGUF raw rows, Marlin, ...)
        new = fmt.native_to_marlin(_native_block([ne], fmt), self.param_dtype)
        fields = tuple(blk.fields()) if hasattr(blk, "fields") else ("w13", "w2", "s13", "s2", "gs13", "gs2")
        for name in dict.fromkeys(fields + ("gs13_f32", "gs2_f32")):
            dst, src = getattr(blk, name, None), getattr(new, name, None)
            if dst is not None and src is not None:
                dst[addr: addr + 1].copy_(src.to(dst.device))


class ArenaSwapBackend:
    """In-process reference data plane of the swap executor: a pair program's bytes are the two experts
    exchanging homes (read both through the pivot, then write each into the other's address). Edits no table
    (the executor and the publisher do), moves nothing across the link, counts what a real plane would."""

    def __init__(self, store: Any):
        self.store = store
        self.pairs = 0
        self.fences = 0

    def run_pair(self, prog) -> None:
        up_tier, up_addr = _home_of(prog, up=False)  # promote's CURRENT home = demote's final address
        dn_tier, dn_addr = _home_of(prog, up=True)
        a = self.store.read(up_tier, prog.layer, up_addr)
        b = self.store.read(dn_tier, prog.layer, dn_addr)
        self.store.write(dn_tier, prog.layer, dn_addr, a)
        self.store.write(up_tier, prog.layer, up_addr, b)
        self.pairs += 1

    def publish_tables(self, programs) -> None:
        pass

    def fence(self):
        self.fences += 1
        return self.fences


def _home_of(prog, up: bool) -> Tuple[int, int]:
    """(tier, address) of a pair program's FINAL address of the promoted (``up``) or the demoted expert."""
    tier, slot, row = prog.new_promote if up else prog.new_demote
    return int(tier), int(row if tier == TIER_CPU else slot)


# ===========================================================================
# 5. Boot agreement
# ===========================================================================
def boot_agreement(declaration: Mapping[str, Any],
                   gather: Callable[[Mapping[str, Any]], Sequence[Mapping[str, Any]]]) -> List[Mapping[str, Any]]:
    """Every rank gathers every rank's declaration and checks them equal: protocol versions, geometry and the
    ``tier_map`` fingerprint (the plan is a pure function of its inputs, so equal fingerprints prove equal
    inputs). A collective is allowed at BOOT, never in the MoE path: ``gather`` is the TP group's
    ``all_gather_object`` (``lambda d: group.all_gather_object(d)``)."""
    decls = list(gather(dict(declaration)))
    fw.check_declarations(decls)
    return decls


# ===========================================================================
# 6. Per-role construction
# ===========================================================================
@dataclass
class HostParts:
    runtime: fw.FormhpHostRuntime
    exchange: FormhpExchangeV2
    tier_map: ExpertTierMap
    cpu_service: Optional[CpuService] = None
    cold_wave: Optional[ColdWavePrefill] = None
    control: Optional[HostControl] = None
    publisher: Optional[HostTablePublisher] = None
    executor: Any = None
    driver: Any = None  # LockstepSwapDriver (tests) | formhp_swap_cascade.CascadeSwapDriver (production)
    recorder: Any = None
    lanes: Any = None  # formhp_lane.HostLanes (formhp-pdconc1b-lane-1029); None = one lane

    def close(self) -> None:
        if self.cpu_service is not None:
            self.cpu_service.stop()


def exchange_buffer_depth() -> int:
    """formhp-collect-1029 FORMHP-XCHG-RING: request / partial slots per peer (``FLLIPER_FORMHP_PF_XCHG_DEPTH``, default 4; 2 = the
    ring before 29.10.). Rank-uniform (every rank reads the same env; the boot declaration carries the geometry)."""
    try:
        from flliper.srt.environ import envs

        d = int(envs.FLLIPER_FORMHP_PF_XCHG_DEPTH.get())
    except Exception:  # noqa: BLE001 -- a stub env (bare unit context): the default
        d = 4
    return max(1, d)


def exchange_wire_slots() -> bool:
    """formhp-collect-1029: host partial slots at the prefill wire precision (``FLLIPER_FORMHP_XCHG_WIRE_SLOTS``, default on)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_XCHG_WIRE_SLOTS.get())
    except Exception:  # noqa: BLE001 -- a stub env: the default
        return True


def _member_windows_of(cards: int) -> Tuple[int, ...]:
    """The V100s of a world of ``cards`` cards whose windows lie in their own memory (``layers/moe/formhp_member_windows``); () = none, or it is switched off. The same on every rank: it goes by the environment."""
    from flliper.srt import formhp_topology as _topo
    from flliper.srt.layers.moe import formhp_member_windows as _mw

    return tuple(r for r in _topo.member_ranks(int(cards)) if r != _topo.HOST_RANK) if _mw.on() else ()


def _short_peers_of(cards: int) -> Tuple[int, ...]:
    """The partners beside the V100s whose windows end where their use ends: all of them, unless a prompt's relief lays its block into the empty part of such a window (``formhp_pf_relief``, ``idle_own_window``).
    ``FLLIPER_FORMHP_SHORT_WINDOWS`` (default 1) = 0: every one as long as the host's. The same on every rank: it goes by the environment."""
    from flliper.srt import formhp_topology as _topo
    from flliper.srt.environ import envs
    from flliper.srt.layers.moe import formhp_pf_relief as _PR

    peers = tuple(_topo.bar1_peer_ranks(int(cards)))
    if not bool(envs.FLLIPER_FORMHP_SHORT_WINDOWS.get()):
        return ()
    used = _PR.on() and _PR.peers_on() and _PR.peer_has_work(_peer_cards(int(cards) - 1))
    return () if used else peers


def _short_windows_of(cards: int, lane: bool) -> Tuple[int, ...]:
    """Whose window ends where its use ends, in a world of ``cards`` cards. Lane D (``lane``) lies behind the control tail of every window alike: with it none does."""
    return () if lane else tuple(sorted(_member_windows_of(cards) + _short_peers_of(cards)))


def planned_exchange_geometry() -> FormhpExchangeGeometry:
    """The exchange's geometry as the plan knows it before there is one: :func:`exchange_geometry` over the boot's model, cards and launch. What a card's window takes is read off this one and nowhere reckoned again
    (``formhp_plan.member_window_bytes``, ``peer_window_saving_mib``)."""
    from types import SimpleNamespace

    from flliper.srt import formhp_model_geometry as _fmg
    from flliper.srt import formhp_topology as _topo

    geo = _fmg.boot_geometry()
    try:
        from flliper.srt.runtime_context import get_server_args

        kw = exchange_kw_for(get_server_args())
    except Exception:  # noqa: BLE001 -- no launch in this process (a dry plan): the rows of a launch without a ladder of its own; they do not decide the size, a prompt's sub-chunk does
        kw = dict(EXCHANGE_KW)
    boot = SimpleNamespace(inputs=SimpleNamespace(hidden_size=int(geo.hidden), top_k=int(geo.top_k), budgets_mib=(0,) * (1 + _topo.PLANNED_PEERS + int(_topo.world_member_count()))), num_layers=1)
    return exchange_geometry(boot, prefill_partial_bytes=prefill_partial_bytes(True), decode_partial_bytes=decode_partial_bytes(True), **kw)


def exchange_geometry(boot: BootPlan, *, sub_chunk_rows: int = 2048, max_decode_rows: int = 8,
                      buffer_depth: Optional[int] = None, max_cells: int = DEFAULT_MAX_CELLS,
                      window_bytes: int = 1, prefill_partial_bytes: int = 4, decode_partial_bytes: int = 4,
                      wire_slots: Optional[bool] = None, pdconc_lane: Optional[bool] = None,
                      decode_buckets: Sequence[int] = ()) -> FormhpExchangeGeometry:
    """The three-rank exchange geometry with the control tail (host rank 0, peers 1 and 2). ``prefill_partial_bytes`` /
    ``decode_partial_bytes``: the wire precision of a prefill / decode window's peer partials
    (``FormhpExchangeGeometry.partial_dtype``).
    ``pdconc_lane`` (formhp-pdconc1b-lane-1029, default: ``FLLIPER_FORMHP_PDCONC_LANE``): the window also holds lane D behind
    the control tail (``formhp_lane.geometry_with_lane``; nothing of lane P moves).

    formhp-collect-1029 FORMHP-XCHG-RING: ``buffer_depth`` None = :func:`exchange_buffer_depth` (4); ``wire_slots`` None =
    :func:`exchange_wire_slots` -- the host partial slots are then sized at ``prefill_partial_bytes`` (bf16 on a CUDA rank), so
    the 4-deep ring fits the window of the old 2-deep fp32 one. EVERY caller that sizes the transport region must pass the same
    partial bytes as the exchange's own geometry (the region is opened from this ``window_bytes``). Lane D (1-deep, decode rows,
    fp32 slots) lies behind the control tail of THIS ring, so it follows the ring's window on every rank alike."""
    depth = exchange_buffer_depth() if buffer_depth is None else int(buffer_depth)
    wire = exchange_wire_slots() if wire_slots is None else bool(wire_slots)
    from flliper.srt import formhp_topology as _topo

    # formhp-npeer-1104: the peers of the plan's cards (budgets: host + peers; three cards = ranks 1, 2 as before)
    _cards = len(getattr(boot.inputs, "budgets_mib", ()) or ()) or 1 + _topo.PLANNED_PEERS   # a plan without per-card budgets: the planned cards
    base = dict(host_rank=_topo.HOST_RANK, peers=_topo.peer_ranks(_cards), hidden_size=boot.inputs.hidden_size,
                top_k=boot.inputs.top_k,
                dtype_bytes=2, max_decode_rows=max_decode_rows, prefill_sub_chunk_rows=sub_chunk_rows,
                buffer_depth=depth, layers_per_round=boot.num_layers, window_bytes=window_bytes,
                prefill_partial_bytes=prefill_partial_bytes, decode_partial_bytes=decode_partial_bytes,
                partial_slot_bytes=int(prefill_partial_bytes) if wire else 4,
                # formhp-pfrefuse-1110 S2a: the decode ladder rides with the geometry (boot-agreed), so is_prefill_window and the
                # peers' window_class see the SAME rungs on every rank; empty = the wire rule of before
                decode_buckets=tuple(int(x) for x in decode_buckets),
                # v100-direkt-1228: a V100's window lies in memory made for it and ends where its use ends. (Lane D lies behind the control tail of every window alike: with it none is short)
                short_windows=_short_windows_of(_cards, _fl.enabled() if pdconc_lane is None else bool(pdconc_lane)))
    probe = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(probe.required_host_window_bytes, probe.required_peer_window_bytes)
    geo = geometry_with_control(FormhpExchangeGeometry(**base), max_cells)
    bad = geo.layout_violation() if (depth != 2 or base["partial_slot_bytes"] != 4) else None
    if bad is not None:
        # formhp-collect-1029: the ring's layout self-test failed (pure arithmetic: every rank sees the same) -> the 2-deep fp32
        # ring of before, named; never a window whose slots overlap
        _XCHG_RING_FALLBACK[0] = bad
        logger.warning("FORMHP-XCHG-RING self-test FAILED (%s): depth %d / %d-byte slots fall back to depth 2 / fp32 slots",
                       bad, depth, base["partial_slot_bytes"])
        return exchange_geometry(boot, sub_chunk_rows=sub_chunk_rows, max_decode_rows=max_decode_rows, buffer_depth=2,
                                 max_cells=max_cells, window_bytes=window_bytes, prefill_partial_bytes=prefill_partial_bytes,
                                 decode_partial_bytes=decode_partial_bytes, wire_slots=False, pdconc_lane=pdconc_lane,
                                 decode_buckets=decode_buckets)
    if _fl.enabled() if pdconc_lane is None else bool(pdconc_lane):
        geo = _fl.geometry_with_lane(geo, max_cells)  # formhp-pdconc1b-lane-1029: lane D behind the control tail
    return geo


#: formhp-collect-1029: the last FORMHP-XCHG-RING self-test failure of this process (None = passed / not run)
_XCHG_RING_FALLBACK: List[Optional[str]] = [None]


def xchg_ring_line(geo: FormhpExchangeGeometry) -> str:
    """formhp-collect-1029: ``FORMHP-XCHG-RING`` -- the exchange's credit ring as booted (one line on the host at construction):
    depth, slot bytes, the window against the old 2-deep fp32 ring, and range A of a 2-range wavefront for 8 / 16 / 32 sub-chunks
    (``formhp_pf_overlap.a_chunks``: min(depth, n // 2))."""
    from flliper.srt import formhp_pf_overlap as _pfo

    old = dataclasses.replace(geo, buffer_depth=2, partial_slot_bytes=4)
    old_mib = max(old.required_host_window_bytes, old.required_peer_window_bytes) / 2**20
    new_mib = max(geo.required_host_window_bytes, geo.required_peer_window_bytes) / 2**20
    sub = geo.prefill_sub_chunk_rows
    a = ",".join(f"{n * sub}:{min(geo.buffer_depth, n // 2) * sub}" for n in (4, 8, 16))
    bad = geo.layout_violation()
    st = "PASSED" if bad is None and _XCHG_RING_FALLBACK[0] is None else f"FAILED({bad or _XCHG_RING_FALLBACK[0]})"
    return (f"FORMHP-XCHG-RING self-test {st} depth={geo.buffer_depth} sub_rows={sub} partial_slot_bytes={geo.partial_slot_bytes} "
            f"prefill_partial_bytes={geo.prefill_partial_bytes} part_slot_mib={geo.part_chunk_bytes / 2**20:.2f} "
            f"moe_window_mib={new_mib:.1f} (2-deep fp32 ring: {old_mib:.1f}) window_bytes={geo.window_bytes} "
            f"range_a_rows={a} wavefront={'on' if _pfo.enabled() else 'off'} (request / partial slots per 3080; a 3080 holds up "
            f"to depth sub-chunks without the host thread; FLLIPER_FORMHP_PF_XCHG_DEPTH, FLLIPER_FORMHP_XCHG_WIRE_SLOTS)")


def construct_peer(boot: BootPlan, role: str, experts: fw.TierExpertsFn, exchange: FormhpExchangeV2, *,
                   tier_map: Optional[ExpertTierMap] = None, trace: Optional[fw.FormhpFlagTrace] = None,
                   deadline_s: float = SERVING_DEADLINE_S, max_cells: int = DEFAULT_MAX_CELLS,
                   swap_mailbox: Any = None, lane_exchange: Optional[FormhpExchangeV2] = None,
                   control_exchange: Optional[FormhpExchangeV2] = None) -> fw.FormhpPeerRuntime:
    """A peer's runtime: its OWN tier-map copy, the table-control inbox, the flag loop. Not installed yet.
    ``swap_mailbox`` (formhp-swaps-1026): the cascade's data plane -- the peer lands incoming experts in its Marlin
    arena (``experts.arenas``) and stages outgoing ones into the mailbox when the host's records say so.
    ``lane_exchange`` (formhp-pdconc1b-lane-1029): lane D's exchange -- the returned runtime serves lane D (the main thread,
    graph / C++ engine attach to it) and carries ``lanes`` (``formhp_lane.PeerLanes``) with a second runtime on ``exchange``
    (lane P, served by its own thread from ``serve_forever``). ``control_exchange``: the control tail's own transport."""
    from flliper.srt import formhp_topology as _topo

    if not _topo.is_peer_role(role) or _topo.check_planned(_topo.rank_of_role(role) + 1):   # formhp-npeer-1104
        raise FormhpConstructError(f"{role!r} is not a peer role of the plan")
    tmap = tier_map if tier_map is not None else boot.tier_map()
    data = None
    onecat_hooks = None
    if swap_mailbox is not None:
        from flliper.srt.layers.moe.formhp_swap_cascade import PeerSwapData

        arenas = getattr(experts, "arenas", None)
        if arenas is None and not getattr(experts, "swap_static", False) and getattr(experts, "lib", None) is not None:
            # formhp-einecode LA12 (plan E9): a 1cat member takes the heat swaps -- the 3080's PeerSwapData over this card's arena behind the card profile's hook, and the V100's COMMIT steps
            # (g2l sync, the release of the outgoing rows, the row -> id table the graphs read) as the commit hooks of PeerControl
            from flliper.srt.layers.moe import formhp_onecat_tier as _OT

            # formhp-onecat-ringsize-1129 (354): the card's NAME (v100a / v100b) sizes its 1Cat ring; an unnamed card takes the plain / default size
            _cn354 = tuple(getattr(getattr(boot, "inputs", None), "card_names", ()) or ())
            _nm354 = _cn354[int(exchange.rank)] if 0 <= int(exchange.rank) < len(_cn354) else None
            data = _OT.build_onecat_swap_data(experts.lib, swap_mailbox, TIER_OF_ROLE[role], exchange.geometry.seat_of(exchange.rank), tmap, profile=process_profile(),
                                              card_name=_nm354)
            onecat_hooks = _OT.OneCatCommitHooks(data, experts, tmap, TIER_OF_ROLE[role])
            # formhp-onecat-lend-1125 (221): the member lends by RELEASE like the external V100 partner did (the lender over its VMM arena + its geometry for the host)
            from flliper.srt.layers.moe.formhp_swap_cascade import _card_of_tier as _cot

            _card = _cot(int(TIER_OF_ROLE[role]))
            _OT.build_onecat_lend(experts.lib, getattr(getattr(data, "io", None), "ing", None), TIER_OF_ROLE[role],
                                  int(_card) if _card is not None else int(exchange.rank), profile=process_profile(),
                                  form_fn=lambda _d=data: getattr(getattr(_d, "io", None), "form", None),    # (246) the residents' way home: the card's 1Cat form store
                                  stream_fn=lambda _d=data: getattr(getattr(_d, "io", None), "stream", None))  # (320) ... on the arena io's landing stream
        elif arenas is None and getattr(experts, "swap_static", False):
            # formhp-einecode LA11: a 1cat seat takes no swaps yet (STATIC for the planner, note_join_static_seat; stage LA12 wires PeerSwapData with the card's arena_io) -- named, no data plane
            logger.info("FORMHP-SWAP %s: no swap data plane (1cat tier, STATIC seat until stage LA12)", role)
        elif arenas is None:
            raise FormhpConstructError(f"{role}: the swap cascade needs the tier's Marlin arenas (experts.arenas)")
        else:
            data = PeerSwapData(swap_mailbox, arenas, TIER_OF_ROLE[role], exchange.geometry.seat_of(exchange.rank), tmap)
    control = PeerControl(control_exchange if control_exchange is not None else exchange, tmap, max_cells, data=data)
    if onecat_hooks is not None:
        control.commit_hooks = onecat_hooks   # formhp-einecode LA12 (R3b port)
    control.tier = TIER_OF_ROLE[role]  # formhp-vramhaus-1108 S5b-P: the ROWS record's cells are filtered by this peer's tier
    from flliper.srt.layers.moe.formhp_card_out import PeerSeat

    if lane_exchange is None:
        rt = fw.FormhpPeerRuntime(exchange, tmap, TIER_OF_ROLE[role], experts, trace=trace, deadline_s=deadline_s,
                                  control=control)
        rt.card_out = PeerSeat(rt, control=control)         # FORMHP-CARD-OUT: this card may leave the group while the server runs
        return rt
    rt_d = fw.FormhpPeerRuntime(lane_exchange, tmap, TIER_OF_ROLE[role], experts, trace=trace, deadline_s=deadline_s,
                                control=control)
    rt_p = fw.FormhpPeerRuntime(exchange, tmap, TIER_OF_ROLE[role], experts, trace=trace, deadline_s=deadline_s,
                                control=control)
    _fl.PeerLanes(rt_d, rt_p)
    # formhp-round-stamp-1111 (review A2): both runtimes bound control.round_fn in their __init__ (last one wins = lane P);
    # the decode rounds run on lane D's cursor -- re-bind so the stamp gate reads the SAME count the rounds advance on.
    fw.bind_round_fn(control, rt_d)
    rt_d.card_out = PeerSeat(rt_d, control=control)         # (asked to leave, it says that it computes in two lanes)
    return rt_d


def construct_host(boot: BootPlan, experts: fw.TierExpertsFn, exchange: FormhpExchangeGeometry | FormhpExchangeV2, *,
                   cpu_engine: Optional[Callable] = None, cpu_service: Optional[CpuService] = None,
                   cold_executor: Optional[Callable] = None, tier_map: Optional[ExpertTierMap] = None,
                   data_backend: Any = None, swaps: bool = True, swap_cfg: Any = None,
                   trace: Optional[fw.FormhpFlagTrace] = None, layer_ids: Optional[Sequence[int]] = None,
                   route_fn: Any = None, shared_fn: Any = None, deadline_s: float = SERVING_DEADLINE_S,
                   door_rows: int = 8, collector: Any = None, max_cells: int = DEFAULT_MAX_CELLS,
                   overflow_threshold: Optional[int] = None,
                   p2p_ok: Callable[[int, int], bool] = lambda a, b: True,
                   swap_mailbox: Any = None, cascade: Any = None, swap_source: Any = None,
                   lane_exchange: Optional[FormhpExchangeV2] = None,
                   control_exchange: Optional[FormhpExchangeV2] = None, v100_reserve: Any = None) -> HostParts:
    """The host's runtime with everything wired: CPU tier + door, cold-wave hook, swap executor in lockstep,
    FORMHP-ROUND instrument. ``exchange`` is the host's ``FormhpExchangeV2`` (built on the chosen transport).
    ``lane_exchange`` (formhp-pdconc1b-lane-1029): lane D -- a second runtime on it serves the decode windows
    (``formhp_lane.HostLanes`` on ``parts.lanes``; ``parts.runtime`` stays lane P, the prefill runtime every other module
    holds); ``control_exchange``: the control tail's own transport (records never share a lane's transport instance)."""
    if not isinstance(exchange, FormhpExchangeV2):
        raise FormhpConstructError("construct_host needs the host's FormhpExchangeV2")
    tmap = tier_map if tier_map is not None else boot.tier_map()
    g = exchange.geometry
    service = cpu_service
    if service is None and cpu_engine is not None:
        service = CpuService(cpu_engine, hidden=g.hidden_size, topk=g.top_k, max_rows=door_rows,
                             layers_per_round=g.layers_per_round)
    cold = None
    if cpu_engine is not None or cold_executor is not None:
        cold = ColdWavePrefill(cold_executor if cold_executor is not None else CpuWaveExecutor(cpu_engine))
    kwargs: Dict[str, Any] = {}
    if overflow_threshold is not None:
        kwargs["overflow_threshold"] = overflow_threshold
    if collector is not None:
        kwargs["collector"] = collector
    rt = fw.FormhpHostRuntime(
        exchange, tmap, experts, cpu_tier=service.tier if service is not None else None, cold_wave=cold,
        trace=trace, deadline_s=deadline_s, layer_ids=layer_ids, route_fn=route_fn, shared_fn=shared_fn, **kwargs,
    )
    parts = HostParts(rt, exchange, tmap, service, cold)
    lanes = None
    if lane_exchange is not None:
        kw_d = {k: v for k, v in kwargs.items() if k != "collector"}  # each lane its own FORMHP-ROUND collector
        rt_d = fw.FormhpHostRuntime(
            lane_exchange, tmap, experts, cpu_tier=service.tier if service is not None else None, cold_wave=cold,
            trace=trace, deadline_s=deadline_s, layer_ids=layer_ids, route_fn=route_fn, shared_fn=shared_fn, **kw_d,
        )
        lanes = parts.lanes = _fl.HostLanes(rt, rt_d, control_exchange=control_exchange)
    ctl_ex = control_exchange if control_exchange is not None else exchange
    if swaps and swap_mailbox is not None:
        _wire_cascade(parts, boot, experts, ctl_ex, service, cpu_engine, swap_mailbox, cascade, swap_source,
                      max_cells, deadline_s, p2p_ok, v100_reserve=v100_reserve)
    elif swaps:
        from flliper.srt.layers.moe.formhp_swaps import RecordingBackend, SwapExecutor, SwapExecutorConfig

        control = HostControl(ctl_ex, max_cells)
        control.attach_map(tmap)  # formhp-r4div-1102 FORMHP-CONTROL SHADOW: the announced map beside the live one
        publisher = HostTablePublisher(tmap, control, at_boundary=lambda: rt.next_layer == 0)
        executor = SwapExecutor(
            mirror_tables(tmap), swap_cfg if swap_cfg is not None else SwapExecutorConfig(),
            LockstepBackend(data_backend if data_backend is not None else RecordingBackend(), publisher),
            p2p_ok=p2p_ok,
        )
        driver = LockstepSwapDriver(executor, rt, control, publisher)
        rt.after_layer0 = lambda: control.verify(deadline_s=deadline_s)
        # formhp-round-stamp-1111 ((b)Verklemmung 2): this verify BLOCKS in layer 0 of the next round for the record's ack; a stamped
        # record's ack only comes at round R while this very wait holds the rounds -- forbidden by construction, named in send().
        control.forbid_stamp("lockstep: verify blocks in layer 0")
        rt.observe = ExecutorObserver(executor, boot.num_experts, tier_cost=_tier_cost_recorder(boot))
        attach_seat_hits(rt.observe, boot)  # formhp-p1v100class-1107: only with external partner cards
        rt.swap_bytes_source = fw.swap_bytes_delta_source(lambda: executor.stats.link_bytes)
        parts.control, parts.publisher, parts.executor, parts.driver = control, publisher, executor, driver
    if parts.control is not None:
        parts.control.round_fn = lambda: int(rt.round_no)  # formhp-spinwait-1110 (E2'): HostControl._wake_idle_peers
        from flliper.srt import formhp_table_gate as _tgate

        _tgate.install(parts.control, parts.control.round_fn)   # nemochonk-1222: no round's result is used before every 3080 named its expert table
    if lanes is not None:
        lanes.share_hooks()  # swap tick, ack verify, heat observer: one set for both lanes (formhp_lane R-L2 / R-L5)
        if parts.control is not None:
            parts.control.gate = lanes.publish_block
            parts.control.after_send = lanes.note_control_sent
        if parts.driver is not None and hasattr(parts.driver, "host"):
            parts.driver.host = lanes.rt[_fl.LANE_D]  # the decode lane's replay events; next_layer aggregates both lanes
    return parts


def _wire_cascade(parts: "HostParts", boot: BootPlan, experts: Any, exchange: FormhpExchangeV2, service: Any,
                  cpu_engine: Any, mailbox: Any, cascade: Any, source: Any, max_cells: int, deadline_s: float,
                  p2p_ok: Callable[[int, int], bool], v100_reserve: Any = None) -> None:
    """formhp-swaps-1026: the production swap path -- the online cascade 5090 > 3080s > CPU over the shared mailbox,
    driven at every round boundary (``rt.round_start``). See ``formhp_swap_cascade``."""
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    rt, tmap = parts.runtime, parts.tier_map
    settings = cascade if cascade is not None else sc.CascadeSettings()
    host_arenas = getattr(experts, "arenas", None)
    if host_arenas is None:
        raise FormhpConstructError("the swap cascade needs the host tier's Marlin arenas (experts.arenas)")
    eng = getattr(service, "engine", None) or cpu_engine
    cpu_arenas = getattr(eng, "arenas", None)
    door_rt = getattr(service, "runtime", None)
    door_register = None
    if door_rt is not None and getattr(door_rt, "tiers", None):
        door_register = door_rt.tiers[0].register
    blk0 = next(iter(host_arenas.blocks.values()))
    # the Marlin processing dtype the loader used (bf16 on the NF model); formhp-generic-1031: an arena without a global scale
    # (INT4 / AWQ / GGUF ...) has no gs13 -- its payload carries no processing dtype, the activations' bf16 then
    _gs = getattr(blk0, "gs13", None)
    blk0_dev = getattr(blk0, sc.block_fields(blk0)[0]).device  # formhp-generic-1031: a GGUF arena may carry w1 / w3, no w13
    param_dtype = _gs.dtype if _gs is not None else torch.bfloat16
    # formhp-swaplfu-1026: policy decayed_lfu (default) -- the 5090 also exchanges with the CPU directly
    if settings.lfu:
        pairs, why = sc.ALL_CLASS_PAIRS, "all (host<->peer, host<->cpu, peer<->cpu)"
    else:
        pairs, why = sc.ADJACENT_CLASS_PAIRS, "adjacent (host<->peer, peer<->cpu)"
    if cpu_arenas is None:
        pairs, why = sc.HOST_PEER_ONLY_CLASS_PAIRS, "host<->peer only: no CPU tier arenas in this process"
    else:
        bad = sc.converter_selfcheck(host_arenas, source=source, tables=boot.tables if source is not None else None,
                                     param_dtype=param_dtype)
        if bad is not None:
            pairs, why = sc.HOST_PEER_ONLY_CLASS_PAIRS, f"host<->peer only: converter self-check FAILED ({bad})"
            logger.warning("FORMHP-SWAP converter self-check failed: %s -- CPU<->card moves stay off (they would move "
                           "wrong bytes), host<->peer Marlin copies stay on", bad)
    control = HostControl(exchange, max_cells)
    # formhp-v100-1106: a seat without prefill rows (the x4 V100) acks a table record at its next decode round, not in a prefill one
    control.lazy_seats = frozenset(_topo_cold(_peer_cards(len(exchange.geometry.peers))))
    # nemochonk-422b-1224: a V100 that is a member of the rank world counts the rounds as the 3080s do (rank r = partner seat r - 1)
    from flliper.srt import formhp_topology as _topo_m

    control.member_seats = control.lazy_seats & frozenset(int(r) - 1 for r in _topo_m.member_ranks(len(exchange.geometry.peers) + 1))
    control.attach_map(tmap)  # formhp-r4div-1102 FORMHP-CONTROL SHADOW: the announced map beside the live one
    # formhp-swaplfu-1026: the ggml <-> Marlin re-layout runs on the host card (raw bytes over DMA), checked byte for
    # byte against the host converters before the first move; a mismatch keeps the host converters by name (the batch
    # size is set per staging unit from the free VRAM, SwapTuner.convert_batch)
    mover = sc.ExpertLayoutMover(blk0_dev, param_dtype=param_dtype, batch=settings.seed_convert_batch,
                                 mode="auto" if settings.gpu_convert else "cpu",
                                 bulk=bool(getattr(settings, "cpu_bulk", True)))
    # formhp-grpconv-1031: the format's own device converters (fdev) are checked on the card too (fdev_selfcheck)
    if (mover.mode == "gpu" or mover.fdev is not None) and cpu_arenas is not None:
        bad_mv = sc.mover_selfcheck(mover, host_arenas, cpu_arenas)
        if bad_mv is not None:
            mover.disable_gpu(f"self-check FAILED ({bad_mv})")
            logger.warning("FORMHP-SWAP GPU re-layout self-check failed: %s -- CPU<->card moves convert on host threads "
                           "(slow, exact)", bad_mv)
    # formhp-cpuswap-1026: the commit's CPU-row writes as one parallel copy on the CPU tier's own pools
    row_copier = None
    if getattr(settings, "cpu_bulk", True) and door_rt is not None and getattr(door_rt, "tiers", None):
        row_copier = getattr(getattr(door_rt.tiers[0], "tier", None), "copy_rows", None)
    store = sc.HostSwapStore(host_arenas, cpu_arenas, door_register=door_register, param_dtype=param_dtype,
                             mover=mover, row_copier=row_copier)
    # formhp-cascadetune-1026: the cascade's own executor (numpy heat, significance / value / cool-down gates);
    # formhp-swaplfu-1026: policy decayed_lfu (every parameter derived at runtime, formhp_swap_tune) is its default mode
    # formhp-v100-1106: N partners / partners without swaps (PeerCard.swaps) -> the tier class table; the v2 pair keeps the default
    _ncards = _peer_cards(len(exchange.geometry.peers))
    _tc = None
    # formhp-peertier-1110 (decision 10.11.): one order class per partner CARD SPEED (the cards' link rates: 3080a = 3080b < v100a < v100b -> classes 1 / 2 / 3, the CPU 4); the
    # C++ planner exchanges experts by heat across every boundary of that order. Two equal cards (the v2 pair) / no rates: the table as before.
    from flliper.srt import formhp_topology as _topo_rk

    _rk = _topo_rk.partner_speed_ranks(_ncards, swap_static_seats(_ncards))
    if len(_ncards) != 2 or swap_static_seats(_ncards) or len(set(_rk)) > 1:
        from flliper.srt.layers.moe.expert_heat_migration import neighbor_class_pairs as _ncp
        from flliper.srt.layers.moe.expert_heat_migration import peer_classes as _pcl
        from flliper.srt.layers.moe.expert_heat_migration import tier_class_table as _tct

        _tc = _tct(len(_ncards), swap_static_seats(_ncards), ranks=_rk)
        if len(_pcl(_tc)) > 1:
            # several partner classes: the planner's pairs are the NEIGHBOURING classes (no class skipped: the victim chain 5090 -> 3080 -> v100a -> v100b -> CPU, the hot ones climb back)
            # -- (host, cpu) is no pair any more. Without CPU arenas / after a failed converter self-check only the Marlin byte copies stay: (0, 1) and the partner boundaries.
            _nb = _ncp(_tc)
            _cpu_c = _nb[-1][1]
            pairs = tuple(p_ for p_ in _nb if p_[1] != _cpu_c) if pairs == sc.HOST_PEER_ONLY_CLASS_PAIRS else _nb
            logger.info("FORMHP-SWAP partner classes %s (speed rank by link rate %s): class pairs %s", list(_tc), list(_rk), list(pairs))
        if set(swap_static_seats(_ncards)) - set(_topo_static(_ncards)):
            logger.info("FORMHP-SWAP seats %s static (prefill=0: an expert swapped into their tier would have no prefill route "
                        "-- mirror / CPU copy are boot-time); they swap once they take prefill rows (prefill=1, full or rows=compact)",
                        sorted(set(swap_static_seats(_ncards)) - set(_topo_static(_ncards))))
    executor = sc.CascadeExecutor(mirror_tables(tmap), settings.executor_config(pairs, tier_class=_tc), settings, p2p_ok=p2p_ok,
                                  top_k=int(getattr(boot.inputs, "top_k", 8) or 8))
    try:  # formhp-heatfix-1030 PROMPT_FLOOR: every decode window fits the door (FormhpHostRuntime: T > cpu_tier.max_rows =
        # a prefill window), so the door's rows x top_k bound every decode window's lookups per layer
        _door = getattr(getattr(rt, "cpu_tier", None), "max_rows", None)
        _rows = int(_door) if isinstance(_door, int) and 0 < _door < (1 << 30) else int(exchange.geometry.max_decode_rows)
        executor.tuner.max_window_lookups = float(_rows * executor.top_k)
    except Exception as exc:  # noqa: BLE001 -- the threshold then has no floor (the 12725d328 form), named
        logger.warning("FORMHP-SWAP-TUNE prompt floor not set (%s: %s): the prompt threshold has no door floor",
                       type(exc).__name__, exc)
    if door_rt is not None and getattr(door_rt, "tiers", None) and hasattr(door_rt.tiers[0], "warm_set_rows"):
        # formhp-cpuwarm-1026: the warm-up predicts against the cascade's host mirror (edited in place by every swap)
        door_rt.tiers[0].warm_set_rows(executor.tables.cpu_row)
    # formhp-layerslots-1026: the usage starts as the prior the placement was dealt on -> the cascade's target at boot is the
    # boot placement (zero pairs); only new heat moves experts
    from flliper.srt.formhp_layer_slots import seed_cascade_prior

    seed_note = seed_cascade_prior(executor, getattr(boot, "heat", None))
    recorder = sc.HeatRecorder(boot.num_layers, boot.num_experts, path=settings.dump_path(),
                               every_s=settings.heat_dump_every_s, prior_path=boot.inputs.heat_prior)
    driver = sc.CascadeSwapDriver(
        executor, rt, control, tmap, mailbox, store,
        seat_of_tier={peer_tier(s): s for s in range(len(exchange.geometry.peers))},  # formhp-v100-1106: N partners
        settings=settings,
        recorder=recorder, device=blk0_dev,
    )
    _book_buffer_rows(driver, boot, _ncards)
    _attach_host_marlin_formstore(driver, mailbox, str(getattr(getattr(boot, "inputs", None), "model_dir", "") or ""))
    _attach_bufswap(driver, mailbox, str(getattr(getattr(boot, "inputs", None), "model_dir", "") or ""))   # formhp-buffer-swap-1119 S5c
    _name_buffer_rows(driver, boot)
    from flliper.srt import formhp_partner_lend as _fpl

    _fpl.install(driver, boot)
    _attach_pf_relief(driver, rt, exchange, tmap, mailbox, blk0_dev)   # formhp-pfrelief-1121: the slow-link seats' prefill relief (default on)
    try:  # residency-1109: FORMHP-RESIDENCY (formhp_residency.py), default ON (FLLIPER_FORMHP_RESIDENCY=16 jobs per line, 0 = off)
        from flliper.srt import formhp_residency as _residency

        _residency.arm(driver, recorder)
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.warning("FORMHP-RESIDENCY not armed: %s: %s", type(exc).__name__, exc)
    if _tc is not None:  # formhp-roundclock-1107 (C): the ON line of the static-seat rule (N != 2 partners / static seats only)
        sc._static_note(driver, "boot", 0)
    # formhp-v100-1106 S7 / formhp-v100-directlane-1107: the external V100 seats take swaps through the same lanes as the 3080s (their lane is
    # registered by the join, mailbox.vlanes; the mailbox keeps the CPU-tier halves and the named fallback); the link rates weigh the plan (the
    # Python rule plans N > 2 partners); the mailbox goes to the external join (formhp_v100_host.begin_early_join writes the 'swap' section
    # from construct_rank's mailbox)
    _ext = external_swap_seats(_ncards)
    # formhp-cascade-x4cost-1107 (review F2): the absolute link rates (GB/s) of EVERY partner seat with a known rate, not filtered by the
    # differ rule of ``swap_link_rates`` -- ``peer_bw`` is the PLANNER's weight (dimensionless once the cascade measured the class speed); the
    # grow lane budget reads only this one
    executor.peer_link_gbs = {int(peer_tier(s)): float(getattr(c, "link_gbs", 0.0)) for s, c in enumerate(_ncards)
                              if float(getattr(c, "link_gbs", 0.0) or 0.0) > 0.0}
    if _ext:
        driver.external_seats = _ext
        _rates = swap_link_rates(_ncards)
        executor.peer_bw = _rates
        if _rates:
            executor.peer_margin_scale = {t: v / max(_rates.values()) for t, v in _rates.items()}
        rt.swap_mailbox = mailbox
        logger.info("FORMHP-SWAP v100 seats %s: BAR1 swap lanes registered by the external join (a seat whose lane cannot be built is named "
                    "there and swaps through the mailbox; the mailbox also keeps the CPU-tier halves and the fallback), link rates %s", sorted(_ext), dict(_rates))
        _wire_v100_room(driver, executor, rt, boot, _ncards, _ext, reserve=v100_reserve)
    try:  # formhp-f2-1107: FORMHP-LEND-VICTIMS ON -- the partner topology (external seats / swap lanes / room job) for the per-grow lines
        from flliper.srt import formhp_lend_victims as _lv
        from flliper.srt import formhp_topology as _topo_lv
        from flliper.srt import formhp_v100_room as _vr_lv

        _n_ext = int(_topo_lv.external_peers())
        _ext_all = tuple(range(len(_ncards) - _n_ext, len(_ncards))) if _n_ext > 0 else ()
        _ext_all = _lend_room_seats(driver, _ext_all)
        _room_ok = bool(getattr(driver, "v100_room", False))
        _lv.set_topology(_ext_all, tuple(_ext) if _ext else (), room=_room_ok, off="" if _room_ok else _room_off_reason(_vr_lv))
        _lv_line = _lv.on_line()
        if _lv_line:
            logger.info("%s", _lv_line)
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.warning("FORMHP-LEND-VICTIMS ON line failed: %s: %s", type(exc).__name__, exc)
    _name_exchange_cards(driver)
    _no_v100_left_out(driver, _ncards)
    # formhp-v100-1106 S5e: the CPU rows of the prefill copies are never a spare of the cascade (it would overwrite them)
    driver.pinned_cpu_rows = {int(l): set(int(r) for r in rows.values()) for l, rows in (boot.prefill_copy_rows or {}).items()}
    # formhp-acknoblock-1027: the ack check right after the verify launch does not wait -- it was a GIL-holding Python spin
    # (an ack read per poll) for as long as the peers took to apply a COMMIT, beside the swap staging thread (v_post 16-38 ms
    # CPU a round). The peers apply a record before their layer 0 by protocol order; this is only the fingerprint check, done
    # by the first call that finds the acks in (at the latest before the next record goes out, HostControl.send).
    rt.after_layer0 = lambda: control.verify(deadline_s=deadline_s, block=False)
    rt.observe = ExecutorObserver(executor, boot.num_experts, recorder, tier_cost=_tier_cost_recorder(boot))
    attach_seat_hits(rt.observe, boot)  # formhp-p1v100class-1107: only with external partner cards
    rt.swap_bytes_source = fw.swap_bytes_delta_source(lambda: executor.stats.link_bytes)
    rt.round_start = driver.tick
    # formhp-e1fix-1103 v5b (3): the live driver answers nan-guard hits / confirmed audit findings (rescue or halt by name)
    from flliper.srt.layers.moe import formhp_nan_response as _nan_resp

    _nan_resp.arm(driver)
    # formhp-rundenaufwand-1027: the captured decode round ticks before its replay with the staging grant held, and
    # releases it right after the launch (the burst overlaps the GPU window, not the card's idle pre-replay stretch)
    rt.round_start_deferred = driver.tick_deferred
    rt.round_grant = driver.grant
    # nemochonk-1220 (v19): the buffer-swap executor's scan half of a replay tick runs right after the launch (formhp_graph_window._after_launch_scan)
    rt.round_after_launch = driver.after_launch
    # formhp-hostrunde-1027 (FORMHP-PREWAIT): the next tick's IDLE plan is computed in the decode round's host length wait
    # (the card is busy then), not in the pre-replay stretch (the card waits for this thread there); the tick applies it
    from flliper.srt import formhp_prewait as _prewait

    if _prewait.install(driver.prewait):
        logger.info("FORMHP-PREWAIT on: the swap cascade's IDLE plan runs in the decode round's length wait, the tick applies it "
                    "(%s=0 plans inline in the tick as before)", _prewait.ENV)
    # formhp-bs1-1027 (FORMHP-POSTWAIT): right after the length wait (round N's graph done) the next COMMIT part's CPU-row
    # bytes are copied on a helper thread beside the pre-replay stretch; the tick joins and flips (formb94 v_tick 2.6-3.3 ms)
    if _prewait.install_post(driver.postwait):
        logger.info("FORMHP-POSTWAIT on: a COMMIT part's CPU rows are copied right after the decode round's length wait, the "
                    "tick joins and flips (%s=0 copies inline in the tick as before)", _prewait.ENV_POST)
    sc.install_driver(driver)  # formhp-swapbw-1026: the scheduler loop's idle push (FLLIPER_FORMHP_SWAP_IDLE_PUSH)
    try:  # ds41-1228: the 5090's own probe of the way into the 3080s, while nothing runs on it
        from flliper.srt.layers.moe.formhp_swap_direct import probe_at_start

        probe_at_start(getattr(mailbox, "bar", None), blk0_dev)
    except Exception as exc:  # noqa: BLE001 -- named; the first unit of the exchange probes, as before
        logger.warning("FORMHP-SWAP-D2D-PROBE at the start raised %s: %s -- it runs at the exchange's first unit", type(exc).__name__, exc)
    sc._close_at_exit(recorder)
    parts.control, parts.executor, parts.driver = control, executor, driver
    parts.recorder = recorder
    logger.info(
        "FORMHP-SWAP cascade ON: pairs=%s period_rounds=%d decay=%.2f hysteresis=%.2f min_gain=%.1f max_per_layer=%d "
        "slots_per_peer=%d mailbox=%.1fMiB pinned=%s heat_dump=%s every_s=%.0f prior=%s convert=%s%s gates: %s",
        why, settings.period_rounds, settings.decay, settings.hysteresis, settings.min_gain,
        settings.max_swaps_per_layer, mailbox.slots, mailbox.tensor.numel() / 2**20, mailbox.pinned,
        recorder.path or "-", settings.heat_dump_every_s, boot.inputs.heat_prior or "-", mover.convert_label,
        f" ({mover.why_cpu})" if mover.mode == "cpu" and mover.why_cpu else "", settings.describe_gates(),
    )
    logger.info("FORMHP-SWAP %s; inversions of the strict tier order at boot: %s", seed_note,
                _boot_inversions(executor))


def _boot_inversions(executor: Any) -> str:
    """(raw, beyond noise) violations of 5090 > 3080s > CPU on the seeded usage, summed over layers -- 0 = the placement is
    the cascade's target. Instrument only."""
    try:
        from flliper.srt.layers.moe import formhp_swap_cascade as sc

        raw = sig = 0
        d = executor.tuner.decay_per_round().value
        for l in range(executor.L):
            a, b = sc.tier_inversions(executor.heat[l], np.asarray(executor.tables.tier_of[l]), executor.cfg.tier_class, d)
            raw, sig = raw + a, sig + b
        return f"raw={raw} beyond_noise={sig}"
    except Exception as exc:  # noqa: BLE001 -- an instrument never fails the boot
        return f"unavailable ({type(exc).__name__})"


# ===========================================================================
# 7. The single-process world (tests, dry construction)
# ===========================================================================
@dataclass
class FormhpWorld:
    boot: BootPlan
    fabric: InProcessFabric
    exchanges: Dict[int, FormhpExchangeV2]
    host: HostParts
    peers: Dict[int, fw.FormhpPeerRuntime]
    tier_maps: Dict[str, ExpertTierMap]
    traces: Dict[int, fw.FormhpFlagTrace]
    stop: threading.Event = field(default_factory=threading.Event)
    threads: List[threading.Thread] = field(default_factory=list)
    errors: List[BaseException] = field(default_factory=list)

    def start_peers(self) -> None:
        for peer in self.peers.values():
            def run(p=peer):
                try:
                    p.serve_forever(self.stop.is_set)
                except BaseException as exc:  # noqa: BLE001
                    self.errors.append(exc)

            t = threading.Thread(target=run, name=f"formhp-peer-{peer.exchange.rank}", daemon=True)
            t.start()
            self.threads.append(t)
        if self.host.cpu_service is not None:
            self.host.cpu_service.start()

    def close(self) -> None:
        self.stop.set()
        for t in self.threads:
            t.join(timeout=5.0)
        self.host.close()

    def declarations(self) -> List[Mapping[str, Any]]:
        out = [fw.formhp_declaration(self.host.tier_map, self.exchanges[0])]
        for r in (1, 2):
            out.append(fw.formhp_declaration(self.peers[r].tier_map, self.exchanges[r]))
        return out

    def check_boot_agreement(self) -> None:
        fw.check_declarations(self.declarations())


def construct_in_process(boot: BootPlan, *, host_experts: fw.TierExpertsFn,
                         peer_experts: Mapping[int, fw.TierExpertsFn],
                         cpu_engine: Optional[Callable] = None, cold_executor: Optional[Callable] = None,
                         data_backend: Any = None, swaps: bool = True, swap_cfg: Any = None,
                         sub_chunk_rows: int = 2048, max_decode_rows: int = 8, deadline_s: float = SERVING_DEADLINE_S,
                         door_rows: int = 8, route_fn: Any = None, shared_fn: Any = None,
                         layer_ids: Optional[Sequence[int]] = None, collector: Any = None,
                         overflow_threshold: Optional[int] = None, swap_mailbox: Any = None,
                         cascade: Any = None, swap_source: Any = None) -> FormhpWorld:
    """Three ranks + the CPU tier in one process on the fake fabric. Each rank derives its OWN tier map from the
    plan (what separate processes do); the boot agreement is checked. Threads start with ``start_peers()``."""
    geo = exchange_geometry(boot, sub_chunk_rows=sub_chunk_rows, max_decode_rows=max_decode_rows)
    fabric = InProcessFabric()
    ex = {r: FormhpExchangeV2(FabricTransport(fabric, r), geo, r, dtype=torch.bfloat16) for r in (0, 1, 2)}
    traces = {r: fw.FormhpFlagTrace(r, "host" if r == 0 else "peer") for r in (0, 1, 2)}
    host_map = boot.tier_map()
    host = construct_host(
        boot, host_experts, ex[0], cpu_engine=cpu_engine, cold_executor=cold_executor, tier_map=host_map,
        data_backend=data_backend, swaps=swaps, swap_cfg=swap_cfg, trace=traces[0], deadline_s=deadline_s,
        door_rows=door_rows, route_fn=route_fn, shared_fn=shared_fn, layer_ids=layer_ids, collector=collector,
        overflow_threshold=overflow_threshold, swap_mailbox=swap_mailbox, cascade=cascade, swap_source=swap_source,
    )
    peers, maps = {}, {"host": host_map}
    from flliper.srt import formhp_topology as _topo

    for r in _topo.peer_ranks(len(getattr(boot.inputs, "budgets_mib", ()) or ()) or 1 + _topo.PLANNED_PEERS):   # formhp-npeer-1104: every peer of the plan
        role = _topo.role_of(r)
        pm = boot.tier_map()
        maps[role] = pm
        peers[r] = construct_peer(boot, role, peer_experts[r], ex[r], tier_map=pm, trace=traces[r],
                                  deadline_s=deadline_s, swap_mailbox=swap_mailbox)
    world = FormhpWorld(boot, fabric, ex, host, peers, maps, traces)
    world.check_boot_agreement()
    return world


def install_world(world: FormhpWorld, role: str = "host") -> None:
    """Install the runtime of ONE role as the process-global one (a real rank process installs exactly one)."""
    if role == "host":
        fw.install_formhp_host_runtime(world.host.runtime)
    else:
        from flliper.srt import formhp_topology as _topo

        fw.install_formhp_peer_runtime(world.peers[_topo.rank_of_role(role)])


# ===========================================================================
# 7b. One REAL rank: construct_rank (pure, injected collaborators) and the process entry points
# ===========================================================================
@dataclass
class RankParts:
    role: str
    boot: BootPlan
    exchange: FormhpExchangeV2
    tier_map: ExpertTierMap
    experts: Any
    declaration: Dict[str, Any]
    host: Optional[HostParts] = None
    peer: Optional[fw.FormhpPeerRuntime] = None
    graph: Any = None  # formhp_graph_window.FormhpGraphRuntime of the host (formhp-v-1025), None = every window eager
    #: formhp-208fix-1027: the group's ExchangeLink (its regions + the registered host-staged window file) and the other
    #: boot-time objects that own cudaHostRegister'ed mappings (swap mailbox, peer cold share). Held for the rank's lifetime:
    #: a mapping freed by GC under a live registration leaves a stale UVA range, and the next fresh allocation answers 208.
    link: Any = None
    keep: tuple = ()

    def start(self) -> None:
        if self.host is not None and self.host.cpu_service is not None:
            self.host.cpu_service.start()

    def close(self) -> None:
        if self.host is not None:
            self.host.close()


def host_part_attr(parts: Any, name: str) -> Any:
    """formhp-pf2b-aktiv-1109: ``control`` / ``driver`` of the HOST rank. They are fields of ``parts.host`` (HostParts), NOT of the RankParts the
    process entry holds: ``getattr(parts, "control", None)`` was always None, so the PF2b swap builder registered with the ingredient ``control``
    missing (230v7xb4: ``FORMHP-PF2B-SWAPBUILD registered (ingredient(s) ['control'] missing: every episode with a 3080 segment refuses by
    name)``) and PF2b's cascade hold had no driver. A bare fake without ``.host`` keeps working (the attribute of ``parts`` itself)."""
    h = getattr(parts, "host", None)
    v = getattr(h, name, None) if h is not None else None
    return v if v is not None else getattr(parts, name, None)


def _wire_peer_room(parts: Any) -> bool:
    """formhp-vramboss-s4d-1109 D1: the peer room's mechanism -- the cascade driver gets the record channel, the Hauptverteiler its starter / executor, the
    chunk fit its info. formhp-pf2b-aktiv-1109: ``driver`` / ``control`` are read from ``parts.host`` (``host_part_attr``); the old ``getattr(parts, ...)`` on the
    RankParts was always None, so this mechanism NEVER ran in a boot (no ``FORMHP-PEER-ROOM mechanism wired`` line in 230v7xb4). -> True when wired."""
    try:
        _drv = host_part_attr(parts, "driver")
        if _drv is not None and hasattr(_drv, "peer_room_attach"):
            from flliper.srt import formhp_peer_rows as _fpr_h
            from flliper.srt import formhp_vram_haus as _vh_h

            _drv.peer_room_attach(host_part_attr(parts, "control"), getattr(parts.host.runtime, "tier_map", None))
            _drv.link_row_bytes = 4 * int(parts.exchange.geometry.hidden_size)   # F3: a prefill row moves its request (bf16) and its partial (bf16) over the seat's link
            _fpr_h.register_host_driver(_drv)
            _vh_h.BOSS.peer_room_starter = _drv._peer_room_start
            _vh_h.BOSS.peer_room_executor = _drv._peer_room_exec_return
            logger.info("FORMHP-PEER-ROOM mechanism wired (host): peer rooms are decided by the Hauptverteiler (S4c) and executed by the cascade's 'peer-out' / 'peer-back' jobs "
                        "+ ROWS LEND_ROOM / RETURN (FLLIPER_FORMHP_VRAMBOSS_PEER_ROOM=0: the 5090 is priced at the narrowest peer's width only)")
            return True
    except Exception as _e:  # noqa: BLE001 -- no mechanism: no peer room is decided (S4a only), named
        logger.warning("FORMHP-PEER-ROOM mechanism not wired: %s: %s", type(_e).__name__, _e)
    return False


def prefill_partial_bytes(use_cuda: bool) -> int:
    """formhp-prefill2-1026 (partials): 2 (BF16) on a CUDA
    rank, whose expert tiers are the Marlin W4A16 call with BF16 output -- converting that output to fp32 and back is
    exact, so the BF16 wire loses nothing against the computation; 4 (fp32) for the CPU reference tiers, which compute
    in fp32. ``FLLIPER_FORMHP_PARTIAL_BF16=0`` = fp32 (A/B only). Every rank derives the same value (boot agreement)."""
    from flliper.srt.environ import envs

    return 2 if (use_cuda and bool(envs.FLLIPER_FORMHP_PARTIAL_BF16.get())) else 4


def decode_partial_bytes(use_cuda: bool) -> int:
    """formhp-peerrtt-1026 G (the decision 26.10. as :func:`prefill_partial_bytes`, applied to the DECODE windows the captured
    kernels serve): 2 (bf16) on a CUDA rank -- the Marlin output's own precision, 20 KiB per peer and layer at 4 rows instead of 40 KiB
    over the 3080 -> host RAM -> 5090 path -- 4 (fp32) for the CPU reference tiers. The host's sum stays fp32 in seat order and is
    bit-identical to the fp32 wire's (a widened bf16 round-trips exactly). ``FLLIPER_FORMHP_PARTIAL_BF16_DECODE=0`` = fp32 (A/B only).
    Every rank derives the same value; the boot declaration carries it."""
    from flliper.srt.environ import envs

    return 2 if (use_cuda and bool(envs.FLLIPER_FORMHP_PARTIAL_BF16_DECODE.get())) else 4


def _learn_the_way(rt: Any, boot: Any) -> None:
    """ds41-1227 (FORMHP-STREAM-LEARN): how a prompt's windows get their cold experts is chosen by what the windows of earlier prompts took, those of earlier starts too."""
    from flliper.srt import formhp_pf_overlap as _pfo
    from flliper.srt.formhp_chunk_fit import saturating_model
    from flliper.srt.layers.moe import formhp_stream_learn as _sl

    _sl.attach(getattr(getattr(rt, "cold_stream", None), "policy", None), boot, windows=saturating_model() and getattr(rt, "prefillclock", None) is not None,
               waves=lambda rows: _pfo.enabled() and bool(rt.range_cuts(int(rows))))


def _keep_the_prices(rt: Any, boot: Any) -> None:
    """ds41-1228 (FORMHP-LEVEL-KEEP): the experts of a short prompt are shared out by what every card took in the starts before."""
    from flliper.srt.layers.moe import formhp_level_keep as _lk

    _lk.attach(getattr(getattr(rt, "peer_cold", None), "level", None), boot)


def attach_cold_stream(host: Optional["HostParts"], *, sub_chunk_rows: int = 2048, device: Any = None,
                       factory: Optional[Callable[..., Any]] = None) -> Any:
    """formhp-prefill-1026: the host runtime's ``cold_stream`` -- prefill windows stream their cold experts out of the CPU tier's
    arena to this card (``layers/moe/formhp_cold_stream.GpuStreamColdWave``, ``FLLIPER_FORMHP_COLD_STREAM``, default on). The
    arenas are the cold-wave engine's (graph mode: the door pool's single copy). A failure is a NAMED fall-back (the CPU cold
    wave stays the prefill path), never a dead boot. ``factory`` (tests) replaces ``cold_stream_from_env``."""
    if host is None:
        return None
    try:
        from flliper.srt.layers.moe.formhp_cold_stream import cold_stream_from_env

        eng = getattr(getattr(host.cold_wave, "executor", None), "engine", None)
        arenas = getattr(eng, "arenas", None)
        if not arenas:
            logger.warning("FORMHP-COLDSTREAM off: the host has no CPU-tier arenas (no cold experts to stream)")
            return None
        if device is None:
            device = torch.device("cuda", torch.cuda.current_device())
        cs = (factory or cold_stream_from_env)(arenas, device=device, sub_chunk_rows=sub_chunk_rows)
        if cs is None:
            logger.warning("FORMHP-COLDSTREAM off (FLLIPER_FORMHP_COLD_STREAM=0): prefill cold experts run on the CPU engine")
            return None
        host.runtime.cold_stream = cs
        tm = getattr(host.runtime, "tier_map", None)
        if tm is not None and hasattr(tm, "live_cpu_rows") and hasattr(cs, "live_rows"):
            # formhp-prefill3-1026: a stream-all window streams only the LIVE CPU rows (tier == CPU), not the standby rows of the
            # host-resident experts. Boot self-test: the host mirror must equal the device map (one read), else it is re-read (named).
            bad = tm.verify_host_rows()
            n_rows = sum(len(v) for v in arenas.values())
            live = sum(len(tm.live_cpu_rows(l)) for l in arenas)
            # formhp-v100-1106 S5e: the cold stream serves PREFILL windows only -- the prefill view's live rows (+ the copies)
            cs.live_rows = (tm.prefill_view().live_cpu_rows if getattr(tm, "has_prefill_copies", lambda: False)()
                            else tm.live_cpu_rows)
            logger.info("FORMHP-COLDSTREAM live-rows on: mirror_selftest=%s live_rows=%d idle_rows=%d of %d (a stream-all prefill "
                        "window streams only the live rows; idle = standby copies of host-resident experts, no lookup)",
                        "ok" if bad == 0 else f"RESYNCED({bad} cells)", live, n_rows - live, n_rows)
        if tm is not None and hasattr(tm, "version") and hasattr(cs, "ca_tier_version"):
            # formhp-copyahead2-1104 (review F1b): the estimate pool's stale-guard source -- the tier map bumps its version on
            # swap commits / KV-elastic copy-down / KV-AHEAD rehanging rows; _ca_take refuses an entry filled under another version
            cs.ca_tier_version = lambda: int(tm.version)
        if hasattr(cs, "policy"):
            # formhp-prefill3-1026: the stream-all threshold follows the measured routed fraction (StreamAllPolicy)
            from flliper.srt.layers.moe.formhp_cold_stream import stream_all_policy_from_env

            pol = stream_all_policy_from_env(int(getattr(cs, "stream_all_min", 6144)))
            if pol is not None:
                pol.add_target(cs)
                cs.policy = pol
                logger.info("FORMHP-COLDSTREAM stream-all threshold auto: start=%d cap=%d frac=%.2f floor=%d q_seed=%.6f (seeded, "
                            "replaced by the first routed round's measurement)", pol.threshold, pol.cap, pol.frac, pol.floor,
                            pol.q_seed)
                logger.info(pol.on_line())  # formhp-streamprice-1103 (Paket 2a): the live ON line with its inputs (switches, band, budgets)
        # formhp-prefill3-1026 FORMHP-PREFILL-CPUSPLIT: routed prefill windows send their few-row cold experts to the CPU engine
        from flliper.srt.layers.moe import formhp_prefill_cpu_split as _fps

        if _fps.split_enabled() and eng is not None and callable(eng):
            pe, src = _fps.cpu_costs_from_store()
            host.runtime.cpu_split = _fps.PrefillCpuSplit(eng, cpu_per_expert_us=pe, cpu_source=src)
            logger.info("%s on: %s (routed prefill windows only; a cold expert whose measured CPU cost is below its stream cost is "
                        "computed by the CPU while the cards work, W4A16; FLLIPER_FORMHP_PREFILL_CPU_SPLIT=0 = stream every one; price scale "
                        "recover %s: one window moves it by at most x%.0f, a round without a CPU part pulls it %.0f %% back to 1.0, "
                        "FLLIPER_FORMHP_PF_SPLIT_SCALE_RECOVER)",
                        _fps.MARK, host.runtime.cpu_split.describe(), "on" if _fps.scale_recover_enabled() else "OFF",
                        _fps.RATIO_CLIP, 100.0 * _fps.RECOVER)
        else:
            from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as _k16

            logger.info("%s off (%s): every cold expert of a routed prefill window is streamed", _fps.MARK,
                        "no CPU engine" if eng is None or not callable(eng) else
                        ("CPU tier takes no prefill: %s" % _k16.tier_kernel_why()) if not _k16.tier_can_prefill() else
                        "FLLIPER_FORMHP_PREFILL_CPU_SPLIT=0")
        try:  # formhp-copyahead-1103 (P3 step 1, FORMHP-COPYAHEAD-EST): routed rounds measure the estimate of the next layer's experts
            from flliper.srt.layers.moe import formhp_copy_ahead as _fca

            _fca.attach(host.runtime, cs, tm, getattr(host.runtime, "cpu_split", None))
        except Exception as exc:  # noqa: BLE001 -- named; the routed rounds run as before, unmeasured
            logger.error("FORMHP-COPYAHEAD estimate off (wiring failed: %s: %s): routed prefill rounds are not measured",
                         type(exc).__name__, str(exc)[:300])
        from flliper.srt import formhp_expert_format as _efc

        if not _efc.current().fp4_tensor_cores:
            logger.info("FORMHP-PFFP4 not attached: expert format %s has no E2M1 codes (cold waves convert + Marlin)",
                        _efc.current().name)
            if getattr(cs, "cuda", False):  # formhp-i4layout-1031: the cold ring runs -- the precision line names it
                from flliper.srt.layers.moe.formhp_pffp4 import note_cold_ring_convert

                note_cold_ring_convert(getattr(cs, "device", None), f"expert format {_efc.current().name}: no E2M1 codes")
        elif hasattr(cs, "fused") and getattr(cs, "cuda", False):
            # formhp-pffp4-1026: the host card computes its cold waves straight from the ring on the FP4 tensor cores (self-test
            # first; every refusal is named and keeps convert + Marlin)
            from flliper.srt.layers.moe.formhp_pffp4 import attach_pffp4

            attach_pffp4(cs)
        spans = getattr(cs, "spans", None)
        if spans is not None:  # the stage events are read by FORMHP-PREFILLCLOCK only
            spans.enabled = getattr(host.runtime, "prefillclock", None) is not None
        describe = getattr(cs, "describe", None)
        logger.info("FORMHP-COLDSTREAM on: %s", describe() if describe is not None else type(cs).__name__)
        return cs
    except Exception as exc:  # noqa: BLE001 -- named fall-back
        logger.error("FORMHP-COLDSTREAM FALLBACK cpu (construction): %s: %s -- prefill cold experts stay on the CPU engine",
                     type(exc).__name__, str(exc).strip().splitlines()[0][:300] if str(exc).strip() else "")
        return None


def _relocate_threads() -> int:
    """Threads of the boot-time copy of the CPU tier into the shared cold file (the store's thread knob, else 8)."""
    try:
        from flliper.srt.environ import envs

        n = int(envs.FLLIPER_FORMHP_CPU_STORE_THREADS.get())
        return n if n > 0 else 8
    except Exception:  # noqa: BLE001
        return 8


def _cuda_checkpoint(step: str, device: Any) -> str:
    """formhp-push-1026 (formb64/65): consume + name a CUDA runtime error left pending since the previous checkpoint
    (``barlink_user_region.checkpoint``, every loaded libcudart). Never raises."""
    if device is None:
        return ""
    try:
        from flliper.srt.distributed.device_communicators.barlink_user_region import checkpoint

        return checkpoint(step, device=device)
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.warning("FORMHP-CUDA-PENDING step=%s checkpoint itself failed: %s: %s", step, type(exc).__name__, exc)
        return ""


def attach_vram_board(parts: "RankParts", board: Any, *, use_cuda: bool) -> bool:
    """formhp-vramboss-s4d-1109 D0b: wire the board-only share (no cold share on this boot). Host: ``formhp_peer_vram.attach_host`` (the chunk fit's ``cap_rows`` /
    ``widths`` and the Hauptverteiler's 3080 accounts read the peers' rows; arms the partner households). Peer: ``attach_peer`` (the process publishes on
    ``board.stats[1 + seat]``) with the rows knee of its prefill sub-chunk and NO cold staging (``staging_mib_per_ring_row`` 0: there is no cold ring), then the
    round-start publisher (``formhp_peer_vram.round_start`` at the serve loop's round boundary, ``PeerWorker.serve_round``) and the round price
    (``prefill_begin`` / ``prefill_end`` around a prefill round, ``_serve``) find the board attached. Never raises; -> attached."""
    try:
        from flliper.srt import formhp_peer_vram as _pv

        if parts.host is not None:
            _pv.attach_host(board)
            logger.info("FORMHP-PEERVRAM-BOARD host attached: peer cards %s read from the board-only share", _pv.peer_cards())
            return True
        if parts.peer is None or not use_cuda:
            return False
        seat = parts.exchange.geometry.seat_of(parts.exchange.rank)
        card = 1 + int(seat)
        if not 0 <= int(seat) < int(getattr(board, "n_cards", 0)) - 1:
            logger.warning("FORMHP-PEERVRAM-BOARD seat %d (card %d) has no row on this board of %s cards: no figure published", seat, card, getattr(board, "n_cards", "?"))
            return False
        device = torch.device("cuda", torch.cuda.current_device())
        _pv.attach_peer(board, card, device)
        _geo = parts.exchange.geometry
        _pv.set_room_geometry(int(_geo.prefill_sub_chunk_rows), 0.0, int(_geo.hidden_size))
        logger.info("FORMHP-PEERVRAM-BOARD peer attached: card %d publishes free / trimmable / price line on the board-only share at every round start "
                    "(no cold ring: staging 0; knee %d rows)", card, int(_geo.prefill_sub_chunk_rows))
        return True
    except Exception as exc:  # noqa: BLE001 -- named; the host then sees no figure, as before D0b
        logger.warning("FORMHP-PEERVRAM-BOARD attach failed on %s: %s: %s (no peer figure on the host)", getattr(parts, "role", "?"), type(exc).__name__, exc)
        return False


#: formhp-v100set-1110: the loud line of the known gap "pf3080-cold" -- a 3080 prefill window with an ACTIVE cold share (the host's CPU-tier rows shared with the peers) does not run under the
#: prefill graph pieces (its per-window cold apply is dynamic, see formhp_peer_pfgraph.PeerPfPieces._not_now) but on the eager loop, named + counted there (live reason ``cold_share``)
PF_COLD_GAP_LINE = ("FORMHP-PEER-PFGRAPH ROT cold-share active: prefill windows fall back eager (gap pf3080-cold, not built) in every pass the host deals cold rows in (FORMHP-PEERCOLD PASS says which)")


def _pf_cold_gap_line(peer: Any, share: Any, seat: int) -> bool:
    """Once per boot, at the peer's cold-share attach: when the 3080's prefill graph pieces are built AND on (``FLLIPER_FORMHP_PEER_PFGRAPH``), write :data:`PF_COLD_GAP_LINE` (error level,
    one line a watcher class can match). Why a line and not an abort: whether the share is ACTIVE for a given window is the host's board word (``share.active``, published by the host after the
    peers map the board, and re-read per window), so it is NOT certain at this init -- a hard stop could kill a boot whose share never goes active. The windows it does cover run the eager
    loop and are named + counted live (``3080 EAGER reason=prefill_defect:cold_share``, the pieces' ``eager_prefill`` counter). Returns True when the line was written. Never raises."""
    try:
        from flliper.srt import formhp_peer_pfgraph as _pfg

        gr = getattr(peer, "graph", None)
        pf = getattr(gr, "pf", None)
        if pf is None or not _pfg.enabled() or pf.pfg.off_why is not None:
            return False   # no pieces at all (switch off / refused by name already): nothing falls back because of the share
        logger.error("%s (peer seat %d)", PF_COLD_GAP_LINE, seat)
        return True
    except Exception:  # noqa: BLE001 -- an instrument
        return False


def cards_without_cold_kernel(n_peers: int) -> Dict[int, str]:
    """qwen-v100-1223: ``{board card (1 + seat): its expert kernel}`` of the partner cards that compute NO cold row. The cold ring turns a CPU row into Marlin's form and computes it with the
    Marlin MoE kernel (``formhp_cold_stream._default_convert`` / ``_default_tier_fn``); a card with another expert kernel (the V100s: 1Cat's sm70 kernel) has neither the kernel nor, in its
    environment, the library behind it. The rule of the prefill relief (``formhp_pf_relief``: "computed by the Marlin partner cards"). None of them in an EXL3 boot: there no card converts a
    row, and a V100 computes its streamed share with the sm_70 kernels that serve its arena (nemochonk-422b r6a; switched off, the host leaves it out by itself: :func:`attach_peer_cold`).
    Nor in one with GGUF experts, unless that is switched off."""
    from flliper.srt import formhp_topology as _topo

    if _boot_format_name() == "exl3" or _gguf_cold_on_v100():
        return {}
    return {1 + s_: str(c_.kernel) for s_, c_ in enumerate(_peer_cards(int(n_peers))) if str(c_.kernel) != _topo.KERNEL_MARLIN}


def _gguf_cold_on_v100() -> bool:
    """GGUF experts, and the V100s compute their part of the streamed ones with the kernels of their own arena (``formhp_v100_gguf_cold``)."""
    from flliper.srt.layers.moe import formhp_v100_gguf_cold as _vgc

    return _vgc.takes()


def cards_without_registration(n_peers: int) -> frozenset:
    """ds41-1227: the board cards (1 + seat) whose process registers none of the shared rows with its driver (``formhp_peer_cold.pins_share``: the V100 members under FLLIPER_FORMHP_COLD_PIN_V100=0)."""
    from flliper.srt.layers.moe import formhp_peer_cold as fpc

    cards = _peer_cards(int(n_peers))
    v100 = sm70_tiers(cards)
    return frozenset(1 + s_ for s_ in range(len(cards)) if not fpc.pins_share("peer", int(peer_tier(s_)) not in v100))


def _switched_in_service(split: Any) -> None:
    """HOST. The V100s that are part of the split take nothing while FLLIPER_FORMHP_V100_COLD is 0 in the running server; one that was started with 0 has no such card."""
    from flliper.srt.layers.moe.formhp_v100_experts_exl3 import cold_on

    cards = _peer_cards(int(split.n_cards) - 1)
    v100 = frozenset(1 + s for s in range(len(cards)) if int(peer_tier(s)) in sm70_tiers(cards)) - split.no_cold_cards
    if v100:
        split.none_now = lambda: frozenset() if cold_on() else v100


def attach_peer_cold(parts: "RankParts", share: Any, *, use_cuda: bool) -> Any:
    """formhp-peercold-1026: wire the cold split (``layers/moe/formhp_peer_cold``). Host: publish where every placed CPU-tier expert
    lives in the shared file, then ``runtime.peer_cold`` (the board goes ACTIVE -- the peers expect a stamped owner row for every
    prefill window from now on). Peer: ``peer.cold``. Every failure is a NAMED fall-back to the host card streaming every cold
    expert (the board stays inactive, the peers never wait for it), never a dead boot.

    qwen-v100-1223: a partner card without the cold ring's kernel (:func:`cards_without_cold_kernel`) is not part of the split -- the host gives it no row and the card builds no ring, so
    its prefill windows keep their recorded pieces. THE METAL (23.12., the first Qwen boot behind e27, whose pinned reserve rows turned the share ON): card 3, a V100, was dealt 72 % of
    the cold experts of a 5k pass, copied and converted 6.2 GB of them, computed none ("No module named 'sgl_kernel'", ``cold_compute_ms=0.0`` -- which the split then took for the fastest
    card), and the host computed them again; both V100s ran every prefill window eager."""
    from flliper.srt.environ import envs
    from flliper.srt.layers.moe import formhp_peer_cold as fpc

    try:
        no_kernel = cards_without_cold_kernel(int(getattr(share, "n_cards", fpc.N_CARDS)) - 1)
        if parts.host is not None:
            rt = parts.host.runtime
            cs = rt.cold_stream
            if cs is None or not getattr(cs, "arenas", None):
                logger.warning("%s off: the host has no cold stream (FLLIPER_FORMHP_COLD_STREAM / its construction): the 3080s take "
                               "no cold experts", fpc.MARK)
                return None
            try:  # formhp-zca16-1029 (Q1 MUSS 3): each card's assist arithmetic on the board BEFORE it goes active
                from flliper.srt.layers.moe import formhp_zc as _fzc_a

                _fzc_a.publish_zc_arith(share, host_a16=_fzc_a.zc_a16())
            except Exception as exc:  # noqa: BLE001 -- the words stay 0: every 3080 stays OFF (named there), never READY
                from flliper.srt.layers.moe.formhp_cpu_nvfp4_avx2 import FormhpW4A16Failed

                if isinstance(exc, FormhpW4A16Failed):
                    raise  # Q1 MUSS 4: a failed W4A16 self-test stops the host, never int8
                logger.error("FORMHP-ZC arithmetic not written to the board (%s: %s): the 3080s stay OFF", type(exc).__name__, exc)
            inside, outside = share.publish(cs.arenas)
            if inside == 0:
                share.header[3] = 0
                logger.warning("%s off: no placed CPU-tier expert lies in the shared file (%d outside, %d allocation failures)",
                               fpc.MARK, outside, share.alloc_failures)
                return None
            rt.peer_cold = fpc.HostPeerCold(share, layers=parts.exchange.geometry.layers_per_round,
                                            stream_all_min=int(getattr(cs, "stream_all_min", 1 << 30)))
            rt.peer_cold.live_rows = getattr(cs, "live_rows", None)  # formhp-prefill3-1026: the split covers the live rows only
            try:   # formhp-einecode LA12g A2 (review LA12B5f'): a compact seat (FORMHP-PFCOMPACT) takes no cold rows -- its requests carry only the rows that hit its experts
                _cx = parts.exchange
                _cc = frozenset(1 + int(_cx.geometry.seat_of(p_)) for p_ in _cx.compact_peers)
                from flliper.srt import formhp_expert_format as _ef_p
                from flliper.srt.layers.moe.formhp_v100_experts_exl3 import cold_on as _v100_on

                if _cc and (_ef_p.current().name == "exl3" and _v100_on() or _gguf_cold_on_v100()) and hasattr(getattr(rt, "tier_map", None), "host_cpu_rows"):
                    # nemochonk-422b-1223: the compact seat (the x2 V100) streams its share too: its requests then carry the rows that hit those experts as well
                    rt.peer_cold.expert_rows_fn = rt.tier_map.host_cpu_rows
                    _cx.compact_cold_of = rt.peer_cold.compact_cold_mask
                    logger.info("%s cards %s stream a cold share through COMPACT requests (rows that hit their resident or their streamed experts)", fpc.MARK, sorted(_cc))
                    _cc = frozenset()
                try:   # nemochonk-422b-1223: a V100 has no arena kernel for a streamed EXL3 share (exllamav3_ext is built for the host's torch and sm_86+): nacht13
                    # PEERCOLD FALLBACK failures=4096 -- 1 GiB a short prefill sent to it and computed again on the 5090
                    from flliper.srt import formhp_expert_format as _ef_c

                    from flliper.srt.layers.moe.formhp_v100_experts_exl3 import cold_on as _v100_cold_on

                    if _ef_c.current().name == "exl3" and not _v100_cold_on():      # (on: the V100 computes its share itself, cold_tier_fn)
                        _pc_c = _peer_cards(len(_cx.geometry.peers))
                        _v100 = sm70_tiers(_pc_c)
                        _cc = _cc | frozenset(1 + s_ for s_ in range(len(_pc_c)) if int(peer_tier(s_)) in _v100)
                except Exception as exc:  # noqa: BLE001 -- unknown cards: the split as before
                    logger.info("%s: the V100 seats not read (%s: %s)", fpc.MARK, type(exc).__name__, exc)
                rt.peer_cold.no_cold_cards = _cc
                if _cc:
                    logger.info("%s cards %s take no cold rows: their prefill requests are compact (FORMHP-PFCOMPACT), the cold share needs every row of a chunk", fpc.MARK, sorted(_cc))
            except Exception as exc:  # noqa: BLE001 -- a stand-in exchange: no compact seats known
                logger.info("%s: compact seats not read (%s: %s): every card stays in the cold split", fpc.MARK, type(exc).__name__, exc)
            if no_kernel:
                rt.peer_cold.no_cold_cards = frozenset(rt.peer_cold.no_cold_cards) | frozenset(no_kernel)
                logger.info("%s cards %s take no cold rows: their expert kernel (%s) computes none, the cold ring is Marlin's", fpc.MARK, sorted(no_kernel),
                            ", ".join(f"{c_}: {k_}" for c_, k_ in sorted(no_kernel.items())))
            _switched_in_service(rt.peer_cold)
            rt.peer_cold.bare_cards = cards_without_registration(int(getattr(share, "n_cards", fpc.N_CARDS)) - 1) - rt.peer_cold.no_cold_cards
            if rt.peer_cold.paged_first:
                logger.info("%s PAGED rows (the last of a layer, registered by no process: %s): cards %s, which registered none, load them, one for one of their own (FORMHP-PREFILLCLOCK paged=traded/left)",
                            fpc.MARK, fpc.PAGED_ENV, sorted(rt.peer_cold.bare_cards) or "none")
            rt.peer_cold.arenas = cs.arenas  # formhp-prefill3-1026: layer + 1's owners are stamped one window early
            rt.peer_cold.pre_assign = fpc._peer_prefetch_enabled()
            from flliper.srt.layers.moe import formhp_pfbal as fpb

            if fpb.pfbal_enabled():  # formhp-pfbal-1026: the split prices the measured round trip of the 3080s' partials
                rt.peer_cold.bal = fpb.PfBal(cuda=bool(use_cuda))
                _b = rt.peer_cold.bal
                _b.blob_bytes = int(getattr(getattr(rt.peer_cold, "share", None), "expert_bytes", 0) or 0)  # formhp-prefill4-1027
                if _b.hs is not None:
                    logger.info("%s HOST-SIDE on: the host's read of the 3080s' partials, its thread's issue ms per streamed expert "
                                "and that expert's ingress (blob %d B at %.1f GB/s = %.4f ms) are priced in the host's terms; a "
                                "window whose partials were in before the host looked bounds rt (FLLIPER_FORMHP_PFBAL_HOSTSIDE=0 "
                                "= the old model)", fpb.MARK, _b.blob_bytes, _b.hs.gbps, _b.hs.ingress_pe(_b.blob_bytes))
                else:
                    logger.info("%s HOST-SIDE off (FLLIPER_FORMHP_PFBAL_HOSTSIDE=0): the 3080s' rt carries the host's read",
                                fpb.MARK)
                logger.info("%s on (host): split=waterfill (t = fixed + n x per_expert per card, measured terms, re-solved per "
                            "window at its T) rt=%s copy=%s dense_overlap=%.2f seeds cet=%s conv=%s dense_ms_tl=%.6f; resident-"
                            "expert P2P moves evaluated per round at %.2f GB/s, not executed; FLLIPER_FORMHP_PFBAL=0 = the pfbw "
                            "LPT", fpb.MARK, "on" if _b.rt_on else "off", _b.copy_mode, _b.dense_overlap,
                            ",".join(f"{v:.3g}" for v in fpb.SEED_CET_MS), ",".join(f"{v:.3g}" for v in fpb.SEED_CONV_MS),
                            _b.dense_ms_tl, _b.gbps)
            else:
                logger.info("%s off (FLLIPER_FORMHP_PFBAL=0): the cold split is the pfbw LPT (two resources), no line", fpb.MARK)
            from flliper.srt.layers.moe import formhp_pflevel as _fplv

            rt.peer_cold.level = _fplv.Level(rt.peer_cold.n_cards)   # nemochonk-422b-1225: a routed window's experts over the CPU and the cards in one split
            logger.info("%s %s: the CPU and %d cards end a routed prompt window at one time, at the prices their own arrivals give; the CPU's part %s; this card loads %d experts at a time "
                        "(%s, %s, %s: also in the switch file, read at a round's first window)", _fplv.MARK, "on" if _fplv.on() else "OFF", rt.peer_cold.n_cards,
                        "beside the host thread" if _fplv.aside_on() else "on the host thread", _fplv.wave_slots(int(getattr(cs, "wave", 0) or 0)), _fplv.ENV, _fplv.ENV_ASIDE, _fplv.ENV_WAVE)
            if getattr(rt, "cpu_split", None) is not None:  # formhp-prefill3-1026: the stream side priced by the host's measured rates
                _pcold = rt.peer_cold
                rt.cpu_split.rates = lambda: tuple(float(v) for v in _pcold.rates.table()[fpc.CARD_HOST, fpc.ST_H2D:fpc.ST_COMP + 1])
                # formhp-pfuplink-1028: the routed split prices a streamed expert by its bytes over the shared uplink (the PFHYB
                # terms; formb164: the routed windows' copies sit in the chain, prefetch_hits=0, the three cards share ~26 GB/s)
                _eb = int(getattr(share, "expert_bytes", 0) or 0)
                if _eb > 0:
                    from flliper.srt.layers.moe import formhp_pfhyb as _fph_u

                    _gb = float(_fph_u._env("FLLIPER_FORMHP_PFHYB_UPLINK_GBPS", _fph_u.UPLINK_GBPS_MEASURED)) or _fph_u.UPLINK_GBPS_MEASURED
                    _ts = max(_eb / (_gb * 1e6), _eb / (_fph_u.UPLINK_GBPS_NOMINAL * 1e6))
                    _kp = float(_fph_u._env("FLLIPER_FORMHP_PFHYB_KAPPA", _fph_u.DEFAULT_KAPPA))
                    rt.cpu_split.uplink = lambda _ts=_ts, _kp=_kp: (_ts, _kp)
                    _ok, _why = rt.cpu_split.uplink_selftest()
                    if _ok:
                        logger.info("FORMHP-PREFILL-CPUSPLIT uplink price on: t_s=%.4f ms/expert (%d B over %.1f GB/s shared) "
                                    "kappa=%g, self-test PASSED (%s); a routed window's light cold experts go to the CPU while its "
                                    "part stays within the uplink time of the rest (FLLIPER_FORMHP_PF_SPLIT_UPLINK=0 = the per-card "
                                    "rule)", _ts, _eb, _gb, _kp, _why)
                    else:
                        rt.cpu_split.uplink = None
                        logger.warning("FORMHP-PREFILL-CPUSPLIT uplink price OFF: self-test FAILED (%s) -> the per-card rule",
                                       _why)
                # formhp-prefill-1027 FORMHP-PFHYB: a stream-all window streams only the live cold rows worth their uplink bytes;
                # the dropped rows' routed lookups run on the CPU engine (the heat = the swap cascade's live counter)
                from flliper.srt.layers.moe import formhp_pfhyb as fph

                if fph.enabled() and getattr(rt, "tier_map", None) is not None and hasattr(rt.tier_map, "host_cpu_rows"):
                    _csp = rt.cpu_split

                    def _heat(_rt=rt):
                        ex = getattr(getattr(_rt, "observe", None), "executor", None)
                        return getattr(ex, "heat", None)

                    rt.peer_cold.hyb = fph.HybridColdSet(
                        heat_fn=_heat, rows_fn=rt.tier_map.host_cpu_rows,
                        cpu_costs_fn=lambda: (float(_csp.pe), float(_csp.pr), float(_csp.scale)),
                        expert_bytes=int(getattr(share, "expert_bytes", 0) or 0))
                    _h = rt.peer_cold.hyb
                    logger.info("%s on: a stream-all prefill window streams the live cold rows worth their uplink bytes; the rest "
                                "stay in host RAM, their routed lookups run on the CPU engine (kappa=%g cpu_ms_max=%g stream floor "
                                "%.4f ms/expert, CPU %s; FLLIPER_FORMHP_PFHYB=0 = stream every live row)", fph.MARK, _h.kappa,
                                _h.cpu_ms_max, _h.stream_ms_floor(), _csp.describe())
                else:
                    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as _k16

                    logger.info("%s off (%s): every live cold row of a stream-all window streams", fph.MARK,
                                ("CPU tier takes no prefill: %s" % _k16.tier_kernel_why()) if not _k16.tier_can_prefill() else
                                "FLLIPER_FORMHP_PFHYB=0 or no tier-map mirror")
            pol = getattr(cs, "policy", None)
            if pol is not None:
                rt.peer_cold.policy = pol
                pol.add_target(rt.peer_cold)  # the split starts at the seeded threshold too (was: its 6144 until a round end)
            if hasattr(cs, "next_rows"):  # the host's prefetch of layer + 1 queues only the host's share of it
                pcold = rt.peer_cold
                cs.next_rows = lambda layer, T: pcold.predict(layer, len(cs.arenas.get(layer, []) or []), T)
            logger.info("%s on (host): backing=%s file_gib=%.2f thp_gib=%.2f rows_shared=%d rows_host_only=%d alloc_failures=%d "
                        "shmem_thp=%s split=lpt (measured rates, copy engine and SMs as two resources, 3080s first on ties) "
                        "peer_cap_seed=%d stream_all=%s", fpc.MARK,
                        getattr(share, "backing", "?"), share.size / 2**30, share.thp_mib() / 1024.0, inside, outside,
                        share.alloc_failures, fpc.shmem_thp_state(), fpc.START_PEER_CAP,
                        "host_only" if rt.peer_cold.stream_all_host_only else "three_cards")
            return rt.peer_cold
        peer = _fl.prefill_runtime(parts.peer)  # formhp-pdconc1b-lane-1029: the cold share is prefill work (lane P)
        seat = parts.exchange.geometry.seat_of(parts.exchange.rank)
        if 1 + int(seat) in no_kernel:
            attach_vram_board(parts, share, use_cuda=use_cuda)   # its memory figures go over the same board; no ring, so no staging in its price
            logger.info("%s none on this card (peer seat %d, card %d): its expert kernel is %s, the cold ring is Marlin's -- the host deals it no cold row, its prefill windows keep their "
                        "recorded pieces", fpc.MARK, int(seat), 1 + int(seat), no_kernel[1 + int(seat)])
            return None
        device = torch.device("cuda", torch.cuda.current_device()) if use_cuda else torch.device("cpu")
        wave = fpc.peer_wave()  # formhp-pfbal2-1031: the 3080s' booked ring (FLLIPER_FORMHP_PEER_COLD_WAVE, default 64; 0 = the host's wave)
        _geo = parts.exchange.geometry  # formhp-peerroom-1104 (package C): the peer's rows knee (its prefill sub-chunk) and the row tensors' hidden size
        _cold_kw: Dict[str, Any] = {}
        _lib = getattr(getattr(peer, "experts", None), "lib", None)
        from flliper.srt.layers.moe import formhp_v100_experts_exl3 as _vx3

        if isinstance(_lib, _vx3.V100ExpertsExl3) and _vx3.cold_on():   # nemochonk-422b-1223: a V100 computes its streamed share with its own kernels
            wave = min(int(wave) or _vx3.cold_wave(), _vx3.cold_wave())
            _cold_kw = {"tier_fn": _vx3.cold_tier_fn(_lib), "convert": _vx3.cold_convert(), "ring_max": wave}
        elif hasattr(_lib, "staged") and _gguf_cold_on_v100():       # GGUF experts: the same, in the rows they come in
            from flliper.srt.layers.moe import formhp_v100_gguf_cold as _vgc

            wave = min(int(wave) or _vx3.cold_wave(), _vx3.cold_wave())
            _cold_kw = {"tier_fn": _vgc.tier_fn(_lib), "convert": _vgc.convert(), "ring_max": wave}
        peer.cold = fpc.PeerColdExecutor(share, seat, device=device, wave=wave, deadline_s=peer.deadline_s,
                                         rank=parts.exchange.rank, sub_rows=int(_geo.prefill_sub_chunk_rows),
                                         hidden=int(_geo.hidden_size), **_cold_kw)
        peer.cold.compact_ok = bool(_cold_kw)
        if _gguf_cold_on_v100() and peer.cold.sm70:
            from flliper.srt.layers.moe.formhp_v100_gguf_cold import in_free_memory

            peer.cold.booked = in_free_memory()
        logger.info("%s on (peer seat %d): ring=%d experts pinned=%s backing=%s file_gib=%.2f prefetch_next=%d", fpc.MARK, seat,
                    wave, getattr(share, "pinned", False), getattr(share, "backing", "?"), share.size / 2**30,
                    int(peer.cold.prefetch))
        _pf_cold_gap_line(parts.peer, share, seat)   # formhp-v100set-1110: the loud, once-per-boot line for the known gap (cold share x prefill pieces)
        return peer.cold
    except Exception as exc:  # noqa: BLE001 -- named fall-back
        from flliper.srt.layers.moe.formhp_cpu_nvfp4_avx2 import FormhpW4A16Failed

        if isinstance(exc, FormhpW4A16Failed):
            raise  # formhp-zca16-1029 (Q1 MUSS 4): stop by name, never a host-only fall-back computing int8
        with contextlib.suppress(Exception):
            if parts.host is not None:
                share.header[3] = 0
                parts.host.runtime.peer_cold = None
        logger.error("%s FALLBACK host-only (construction, %s): %s: %s", fpc.MARK, parts.role, type(exc).__name__,
                     str(exc).strip().splitlines()[0][:300] if str(exc).strip() else "")
        return None


def _attach_lent_stage(parts: "RankParts", boot: BootPlan, role: str, blocks: Sequence[Tuple[int, Any]]) -> Any:
    """nemochonk-422b-1225 (FORMHP-PARTNER-LEND), CARD: its cold share stages in the lent rows of its arena (layers/moe/formhp_lent_stage). Never raises."""
    from flliper.srt import formhp_partner_lend as _fpl
    from flliper.srt.layers.moe import formhp_lent_stage as _ls

    stage = rt = None
    try:
        tier = TIER_OF_ROLE[role]
        lib = _ONECAT.get("lib")
        mods = (getattr(lib, "born", None) or {}) if lib is not None else {i: mlp.experts for i, (_lid, mlp) in enumerate(blocks)}
        rt = _fl.prefill_runtime(parts.peer)
        tails = _fpl.tails_of(boot, lambda _t, l: int(mods[l]._formhp_direct_arena.layout.fields["w13"][2]), only=tier)
        stage = _ls.attach(getattr(rt, "cold", None), getattr(rt.control, "data", None), rt.control, tier, mods, tails.get(tier, {}), rt.tier_map)
    except Exception as exc:  # noqa: BLE001 -- it stages in its free memory, as before
        logger.error("%s role=%s: not attached (%s: %s)", _ls.MARK, role, type(exc).__name__, exc)
    if stage is None and getattr(rt, "cold", None) is not None:
        rt.cold.keep_to_booked()
    return stage


def _warm_inputs(moe_blocks: Sequence[Tuple[int, Any]], boot: BootPlan) -> Optional[Dict[str, Any]]:
    """formhp-cpuwarm-1026: what the CPU warm-up needs -- every MoE layer's router weight (the host's own ``mlp.gate``) and the
    boot residency table (global expert -> CPU row). None (warm-up off, named by the door) when a layer has no router here."""
    routers = []
    for _lid, mlp in moe_blocks:
        gate = getattr(mlp, "gate", None)
        w = getattr(gate, "weight", None)
        if w is None or w.dim() != 2:
            logger.warning("FORMHP-CPU-WARM fallback=off reason=layer %s has no router weight on this rank", _lid)
            return None
        routers.append(w)
    return {"routers": routers, "row_of": boot.tables.cpu_row}


def _onecat_tier_experts(boot: BootPlan, role: str, rank: int) -> Any:
    """formhp-einecode LA11 (plan E7): the ``TierExpertsFn`` of a 1cat rank -- :class:`~flliper.srt.layers.moe.formhp_onecat_tier.OneCatTierExperts` over the library
    ``finish_tier_modules`` built (kept in :data:`_ONECAT`). Named refusals: no library (``finish_tier_modules`` did not run for this rank), or a layer whose expert rows differ from the
    plan's slots for this tier (the library was built from ``onecat_assignment`` with spare 0, so they must agree). The adapter is marked ``swap_static``: until stage LA12 its swaps are
    not wired (the seat is STATIC for the planner, ``note_join_static_seat``)."""
    exp = _ONECAT.get("experts")
    lib = _ONECAT.get("lib")
    if exp is None or lib is None:
        raise FormhpConstructError(f"FORMHP-CONSTRUCT rank {rank} role={role}: the 1cat expert library is missing (finish_tier_modules builds it after load_model; it did not run for this rank)")
    for ordinal in range(int(boot.num_layers)):
        want = int(boot.slots_of(role, ordinal))
        have = len(lib.experts[ordinal]) if ordinal in lib.experts else -1
        if have != want:
            raise FormhpConstructError(f"FORMHP-CONSTRUCT rank {rank} role={role}: layer ordinal {ordinal}: the 1cat library holds {have} expert rows, the plan gave this tier {want} slots")
    from flliper.srt.layers.moe import formhp_onecat_tier as _OT

    # formhp-einecode LA12: the member takes part in the heat swaps unless FLLIPER_FORMHP_V100_MEMBER_SWAPS=0 (the LA11 STATIC state); nemochonk-1220: or its checkpoint's format has no
    # member swap data plane (formhp_onecat_tier.member_swaps_refusal: a raw-format arena, e.g. Mistral's MXFP4 on the TurboMind form) -- the same answer on every rank
    exp.swap_static = not _OT.member_swaps_for(str(getattr(getattr(boot, "inputs", None), "model_dir", "") or ""))
    return exp


def _ram_expert_bytes(boot: BootPlan) -> int:
    """Bytes of the routed experts that lie in host RAM by the start's tables: what the 5090 registers with its driver behind the ways between the cards."""
    from flliper.srt import formhp_expert_format as _ef
    from flliper.srt import formhp_model_geometry as _fmg

    f, g, tier = _ef.current(), _fmg.boot_geometry(), boot.tables.tier_of
    return sum(int(n) * int(f.plan_layer_bytes(int(g.hidden), int(g.moe_intermediate), l)) for l, n in enumerate((tier == TIER_CPU).sum(1).tolist()))


def _open_card_paths(group: Any, device: Any, dlanes: Any, blocks: Sequence[Tuple[int, Any]], world: int, rank: int, boot: Optional[BootPlan] = None) -> None:
    """nemochonk-422b-1223: every card's way to every other card's experts (``formhp_card_paths``). COLLECTIVE where the direct lanes stand (their verdict is the
    same on every rank); a failure is named and leaves them."""
    from flliper.srt import formhp_topology as _topo

    if dlanes is None:
        return
    try:
        from flliper.srt.layers.moe import formhp_card_paths as _cp

        lib = _ONECAT.get("lib")
        mods = getattr(lib, "born", None) or {} if lib is not None else {i: mlp.experts for i, (_lid, mlp) in enumerate(blocks)}
        _cp.open_paths(getattr(group, "cpu_group", None), device, dlanes, rank=rank, host_rank=_topo.HOST_RANK, peers=_topo.peer_ranks(world),
                       members=_topo.member_ranks(world), world=world, mods=mods, group_name=getattr(group, "unique_name", ""), lib=lib,
                       coming=_ram_expert_bytes(boot) if boot is not None and rank == _topo.HOST_RANK else 0)
    except Exception as exc:  # noqa: BLE001 -- named; what goes between the partner cards then goes over the host's RAM, and every pair says so (FORMHP-BUFSWAP over_ram_..)
        logger.error("FORMHP-CARD-PATHS rank %d: %s: %s", rank, type(exc).__name__, exc, exc_info=True)


def construct_rank(role: str, boot: BootPlan, moe_blocks: Sequence[Tuple[int, Any]], *,
                   make_transport: Callable[[int], Any], gather: Callable[[Mapping[str, Any]], Sequence[Mapping[str, Any]]],
                   use_cuda: bool = False, cpu_arenas: Optional[Mapping[int, list]] = None,
                   cpu_engine: Optional[Callable] = None, data_backend: Any = None, swaps: bool = True,
                   swap_cfg: Any = None, sub_chunk_rows: int = 2048, max_decode_rows: int = 8,
                   deadline_s: float = SERVING_DEADLINE_S, door_rows: int = 8, max_cells: int = DEFAULT_MAX_CELLS,
                   route_fn: Any = None, shared_fn: Any = None, graph: bool = False,
                   p2p_ok: Callable[[int, int], bool] = lambda a, b: True,
                   swap_mailbox: Any = None, cascade: Any = None, swap_source: Any = None, peer_graph: bool = True,
                   peer_graph_rows: Optional[Sequence[int]] = None, peer_windows: Sequence[int] = (), pdconc_lane: Optional[bool] = None,
                   decode_buckets: Sequence[int] = (),
                   external_join: Optional[Callable[..., Any]] = None) -> RankParts:
    """What ONE rank process builds, with every collaborator injected (so three threads of a test can each run
    it): the role's arena from the model's own MoE blocks (the loader seams sized and filled them), its tier
    function (Marlin W4A16 on CUDA, the CPU reference otherwise), the exchange on ``make_transport(rank)``, the
    runtime of the role (host: CPU tier + door + cold waves + lockstep swaps; peer: control inbox + flag loop)
    and the boot agreement (``gather`` = the TP group's all_gather_object). Installs nothing.

    ``external_join`` (formhp-v100-1106, host with external partners: ``formhp_v100_host.begin_early_join`` bound to the board the
    construction opened): called with the host's exchange + tier map, then ``until_serving()`` -- both before the host runtime is built
    and the graph attached, so every partner is pinned, probed, ROUTED in the host's transport and SERVING when ``attach_graph_runtime``
    bakes the window pointers. None (no external partner): nothing changes."""
    from flliper.srt import formhp_topology as _topo_r

    rank = _topo_r.rank_of_role(role)  # formhp-v100-1106: any partner role (was ROLES.index: three)
    if len(moe_blocks) != boot.num_layers:
        raise FormhpConstructError(
            f"this rank's model has {len(moe_blocks)} MoE blocks, the plan has {boot.num_layers} layers: both count "
            "windows per round (layer ordinals), a mismatch is a hang"
        )
    layer_ids = [lid for lid, _mlp in moe_blocks]
    if layer_ids != list(range(boot.num_layers)):
        raise FormhpConstructError(
            f"the model's MoE layer ids are {layer_ids[:4]}..{layer_ids[-1]}, the plan and the loader seams index the "
            f"tier map by layer id 0..{boot.num_layers - 1} (every layer MoE): a model with dense layers needs an "
            "id -> ordinal map before Form B can window it"
        )
    _prof_r = process_profile() if use_cuda else None
    if _prof_r is not None and _prof_r.kernel_lib != "sglang":
        # formhp-einecode LA11 (plan E7 / E8): a card with its own expert library (kernel_lib 1cat, the V100 world member) serves its tier through ``OneCatTierExperts`` over the library
        # ``finish_tier_modules`` built after ``load_model`` -- no Marlin arenas, no ``MarlinTierExperts``, no exprec self-test arena. Named refusals when the library is missing / does not
        # match the plan (the same on every 1cat rank, before any collective of this function).
        experts: Any = _onecat_tier_experts(boot, role, rank)
        arenas = None
        from flliper.srt.layers.moe import formhp_exprec as _xp

        _xp.attach_card(None, torch.device("cuda", torch.cuda.current_device()), role)   # the FORMHP-EXPREC line of a 1cat card (formhp_exprec: card=v100 ... kernel=1cat)
    else:
        arenas = MarlinArenas.from_model_layers(moe_blocks)
        for ordinal, blk in arenas.blocks.items():
            want = boot.rows_of(role, ordinal)   # nemochonk-1219 (e11): the places + the plan's buffer rows
            # formhp-surplus-1109 F1: the host's module may carry ``_formhp_va_rows`` virtual rows behind the plan's slots (unmapped tail, formhp_va_head)
            want += int(getattr(moe_blocks[ordinal][1].experts, "_formhp_va_rows", 0) or 0) if ordinal < len(moe_blocks) else 0
            if blk.num_experts != want:
                raise FormhpConstructError(
                    f"layer ordinal {ordinal}: the model module of {role} holds {blk.num_experts} experts, the plan "
                    f"gave this tier {want} slots (the construction seam local_expert_count did not size it)"
                )
            _zero_buffer_rows(blk, boot.slots_of(role, ordinal), boot.buffer_rows_of(role, ordinal))
        experts = MarlinTierExperts(arenas) if use_cuda else ReferenceMarlinExperts(arenas)
        if use_cuda:
            # formhp-exprec-1029: this card's expert precision per phase, self-tested on its own arena BEFORE any capture (the graphs bake
            # the kernel the switch picks); a failure stops the boot by name (FLLIPER_FORMHP_EXPREC_ON_FAIL=abort, default)
            from flliper.srt.layers.moe import formhp_exprec as _xp

            _xp.attach_card(arenas, torch.device("cuda", torch.cuda.current_device()), role)
    lane_on = _fl.enabled() if pdconc_lane is None else bool(pdconc_lane)
    geo = exchange_geometry(boot, sub_chunk_rows=sub_chunk_rows, max_decode_rows=max_decode_rows, max_cells=max_cells,
                            prefill_partial_bytes=prefill_partial_bytes(use_cuda), decode_partial_bytes=decode_partial_bytes(use_cuda),
                            pdconc_lane=lane_on, decode_buckets=decode_buckets)
    if use_cuda and arenas is not None:
        # v100-1223 FORMHP-WINDOW-ONE: this card's verdict about a decode window's experts in one kernel start, before a window is recorded (never raises)
        from flliper.srt.layers.moe import formhp_window_one as _wo

        _wo.at_construction(experts, host=role == "host", topk=geo.top_k, max_rows=geo.max_decode_rows, rank=rank)
    if use_cuda:
        from flliper.srt.expfmt.kernel_impl import gguf_side as _gs
        from flliper.srt.expfmt.kernel_impl import gguf_tiles as _gt

        _tier = TIER_OF_ROLE[role]
        _mine = lambda l: np.where(np.asarray(boot.tables.tier_of[l]) == _tier, np.asarray(boot.tables.slot_of[l]).astype(np.int32), -1)  # noqa: E731
        # gguf-neben-1229: how many GGUF experts stand side by side in this card's recorded rounds, by its clock; in front of the next question, whose other way it is (never raises)
        _gs.at_construction(None if arenas is None else arenas.blocks, experts, _mine, boot.heat, peer_graph_rows, geo.top_k)
    if use_cuda and arenas is not None:
        # gguf-breit-1229: which kernels have this card's GGUF experts in the recorded rounds of many rows, by its clock (never raises)
        _gt.at_construction(arenas.blocks, _mine, boot.heat, peer_graph_rows, geo.top_k)
    ex = FormhpExchangeV2(make_transport(rank), geo, rank, dtype=torch.bfloat16)
    # formhp-v100-1106: lane P = the prefill seats (PeerCard.prefill; the x4 V100 takes no prefill rows); decode keeps every seat
    _pcards = _peer_cards(len(geo.peers))
    _lane_p = _fl.apply_prefill_seats(ex, _pcards)
    _push_only = [s for s, c in enumerate(_pcards) if not c.pull]
    if _push_only:
        # formhp-v100-1106 S5c: PULL PER SEAT -- the V100 seats (pull=0) push their prefill partials, the 3080s keep the pull path
        _order = sorted(geo.peers)
        ex.set_push_peers([_order[s] for s in _push_only])
        logger.info("%s rank %d role %s: push seats %s (FORMHP-PEER-CARDS pull=0), pulled seats %s", _fl.MARK, rank, role, _push_only,
                    [s for s in range(len(_order)) if s not in _push_only] if getattr(ex, "pull", False) else [])
    if tuple(_lane_p) != tuple(sorted(geo.peers)):
        logger.info("%s rank %d role %s: lane P (prefill) seats %s of %s (FORMHP-PEER-CARDS)", _fl.MARK, rank, role, list(_lane_p),
                    sorted(geo.peers))
    if role == "host":
        _dcl = ex.devcollect_outlook()          # qwen-uebertrag-1223 (q16): said at the boot, loudly when the host thread will have to wait for the partners
        (logger.warning if " OFF " in _dcl else logger.info)("%s", _dcl)
        _cwl = ex.collect_window_outlook(torch.device("cuda", torch.cuda.current_device()) if use_cuda else None)     # nemochonk-1223 FORMHP-COLLECT-WINDOW: tested on this card
        if _cwl:
            (logger.warning if " OFF " in _cwl else logger.info)("%s", _cwl)
        _swl = ex.send_window_outlook(torch.device("cuda", torch.cuda.current_device()) if use_cuda else None)        # nemochonk-1224 FORMHP-SEND-WINDOW: the same for the requests
        if _swl:
            (logger.warning if " OFF " in _swl else logger.info)("%s", _swl)
    if role != "host":
        # formhp-einecode LA12f (boot LA12B5d): the PEER side of FORMHP-PFCOMPACT -- the rank path decodes the compact request header of its seat and answers with the compact partial
        from flliper.srt.layers.moe import formhp_prefill_compact as _pcm

        _seat = geo.seat_of(rank)
        if 0 <= _seat < len(_pcards) and _pcm.peer_accepts_compact(_seat, _pcards[_seat]):
            ex.request_compact = True
            logger.info("%s peer rank %d seat %d (role %s): compact prefill requests ACCEPTED (the host compacts this seat; %s=1; FORMHP-PEER-CARDS rows=compact)",
                        _pcm.MARK, rank, _seat, role, _pcm.PEER_ENV)
    _fvl = ex.take_flag_view()      # FORMHP-FLAG-VIEW: a partner card's words, read by its processor; proven in its window before anybody writes there
    if _fvl:
        (logger.warning if " OFF " in _fvl else logger.info)("%s", _fvl)
    if use_cuda:
        # formhp-d2d-1029 (FORMHP-PEER-ORDER): payload -> flag order of the real put kernels on all four edges, in these windows, BEFORE
        # any endpoint of a captured window is built (they read the verdict); three gathers on every rank, never raises (named)
        from flliper.srt.formhp_peer_graph import _peer_bf16_src_enabled
        from flliper.srt.layers.moe import formhp_peer_order as _po

        _po.run_boot_probe(ex, gather=gather, device=torch.device("cuda", torch.cuda.current_device()),
                           src_bf16=bool(role != "host" and callable(getattr(experts, "call_bf16", None))
                                         and _peer_bf16_src_enabled()))
    tmap = boot.tier_map("cuda" if use_cuda else "cpu")
    if role == "host" and boot.prefill_copy_rows:
        tmap.set_prefill_copies(boot.prefill_copy_rows)  # formhp-v100-1106 S5e: the host's prefill view (copies on the CPU path)
    if role == "host":
        # formhp-pfcompact-1106 FORMHP-PFCOMPACT (default on: the seats whose card says rows=compact or whose link is < 6 GB/s): their
        # prefill chunks carry only the rows whose top-k hit their experts -- selected with the map the host classifies a PREFILL
        # window with (prefill_view: the same partition of the routes); a compact seat must push (pull=0)
        from flliper.srt.layers.moe import formhp_prefill_compact as _pcm

        _pcm.apply_compact_seats(ex, _pcards, tmap.prefill_view)
    parts = RankParts(role, boot, ex, tmap, experts, {})
    # formhp-pdconc1b-lane-1029: lane D (+ the control channel's own transport) -- built locally, then ONE group vote: every rank
    # builds the lane or none does (a named one-lane fallback, never a dead boot and never ranks that disagree)
    ex_d = ctl_ex = None
    lane_why: Optional[str] = None
    if lane_on:
        lane_why = _lane_local_verdict()
        _no_d = [s for s, c in enumerate(_pcards) if not c.lane_d]
        if lane_why is None and _no_d:
            # formhp-v100-1106: lane D work may go only to seats that serve it; the V100 peer v1 serves none -> one lane, named
            lane_why = f"partner seats {_no_d} serve no lane D (FORMHP-PEER-CARDS lane_d=0, V100 peer v1)"
        if lane_why is None:
            try:
                ex_d = _fl.make_lane_exchange(ex, make_transport, max_cells=max_cells)
                ctl_ex = _fl.clone_exchange(ex, make_transport)
            except Exception as exc:  # noqa: BLE001 -- reported through the vote
                lane_why = f"{type(exc).__name__}: {exc}"
        lane_why = _fl.vote(gather, lane_why)
        if lane_why is None:
            # the boot self-test on the real transport: every byte of both directions lands at the far end of the grown window
            lane_why = _fl.byte_check(ex_d, gather)
        if lane_why is not None:
            ex_d = ctl_ex = None
            logger.warning("%s FALLBACK one lane (rank %d, role %s): %s -- decode and prefill share lane P as before", _fl.MARK,
                           rank, role, lane_why)
        else:
            logger.info("%s rank %d role %s: lane D base=%d rows=%d span=%d B window_bytes=%d", _fl.MARK, rank, role,
                        ex_d.geometry.lane_base, ex_d.geometry.max_decode_rows,
                        ex_d.geometry.lane_end - ex_d.geometry.lane_base, geo.window_bytes)
    if role == "host":
        v100_reserve = None
        if external_join is not None:
            # formhp-v100-1106 JOIN BEFORE THE ATTACH: board (opened by construct_for_model_runner) -> host heartbeat -> handshakes ->
            # every external partner pinned, its window mapped, the probe read back, the fingerprints equal, ROUTED in the host's
            # transport, its reply and board slot SERVING -- all BEFORE the host runtime and the graph attach: attach_graph_runtime ->
            # CudaGraphBackend -> xchg_endpoint bakes every partner's window pointer (transport.graph_window_ptr), and CXXWARM drives
            # real rounds over them (the boot capture itself runs DRY, formhp_dry_scope). A failure ends the boot by name -- never the
            # eager fall-back (boot 1106_185818: "no route to rank 3").
            # formhp-v100-room-1106: the swapping V100s' reserve BEFORE the handshakes (they carry it as spare_per_layer); the cascade
            # wiring (construct_host -> _wire_cascade -> _wire_v100_room) takes the very same reserve
            v100_reserve = v100_room_reserve(boot, tmap, _pcards) if (swaps and swap_mailbox is not None) else None
            external_join(ex, tmap, swap_mailbox=swap_mailbox if swaps else None, deadline_s=deadline_s, max_cells=max_cells,
                          spare_by_seat=(dict(v100_reserve[0]) if v100_reserve else None)).until_serving()
        layer_ids = [lid for lid, _mlp in moe_blocks]
        engine = cpu_engine

        def make_host(eng, service):
            return construct_host(
                boot, experts, ex, cpu_engine=eng, cpu_service=service, tier_map=tmap, data_backend=data_backend, swaps=swaps,
                swap_cfg=swap_cfg, layer_ids=layer_ids, route_fn=route_fn, shared_fn=shared_fn, deadline_s=deadline_s,
                door_rows=door_rows, max_cells=max_cells, p2p_ok=p2p_ok,
                swap_mailbox=swap_mailbox, cascade=cascade, swap_source=swap_source,
                lane_exchange=ex_d, control_exchange=ctl_ex, v100_reserve=v100_reserve,
            )

        if graph and use_cuda and engine is None and cpu_arenas is not None:
            # formhp-v-1025 (WP15): the GPU-visible C++ door + the captured window. The CPU arenas are placed once into the door's
            # pool; the cold-wave engine shares it. formhp-v2-1026: a failure of any graph-only stage (kernel library build / ABI,
            # door, backend attach) is a NAMED fall-back to the eager Python window (FORMHP-GRAPH FALLBACK eager), never a dead boot.
            from flliper.srt.formhp_graph_wiring import attach_graph_runtime, build_graph_door, host_with_graph_or_eager

            parts.host, parts.graph, _reason = host_with_graph_or_eager(
                build_service=lambda: build_graph_door(cpu_arenas, hidden=geo.hidden_size, topk=geo.top_k,
                                                       layers=geo.layers_per_round, door_rows=door_rows,
                                                       warm=_warm_inputs(moe_blocks, boot),
                                                       min_rows=int(boot.inputs.geometry.num_experts)),  # S5c: empty CPU tier
                make_host=make_host,
                make_eager_engine=lambda: Avx2CpuEngine(cpu_arenas),
                attach=lambda host, service: attach_graph_runtime(
                    _fl.decode_runtime(host.runtime), service, device=torch.device("cuda", torch.cuda.current_device())),
            )
        else:
            if engine is None and cpu_arenas is not None:
                engine = Avx2CpuEngine(cpu_arenas)
            parts.host = make_host(engine, None)
        lanes = getattr(parts.host, "lanes", None)
        if lanes is not None:
            g_rt = getattr(lanes.rt[_fl.LANE_D], "graph", None)
            if g_rt is not None:
                # the captured window runs on lane D; prefill-size windows it is handed go to lane P, and every seam that asks the
                # installed (lane P) runtime for ``.graph`` (replay hooks, dry scope, capture caps) finds the same object
                g_rt.rt_large = lanes.rt[_fl.LANE_P]
                lanes.rt[_fl.LANE_P].graph = g_rt
                lanes.graph_on_d = True
        if use_cuda:
            attach_cold_stream(parts.host, sub_chunk_rows=geo.prefill_sub_chunk_rows)
            _learn_the_way(parts.host.runtime, boot)
            # qwen-uebertrag-1223 FORMHP-PFEXPERTS: this card's verdict about the prompt's own expert kernel, the arena whole
            from flliper.srt.layers.moe import formhp_pfexperts as _pxh

            _pxh.at_construction(experts, topk=geo.top_k, share=_pxh.HOST_SHARE, max_rows=geo.prefill_sub_chunk_rows, streams=getattr(parts.host.runtime, "cold_stream", None) is not None)
        parts.declaration = fw.formhp_declaration(tmap, ex, lane_exchange=ex_d if lane_on else None, lane_on=lane_on)
    else:
        parts.peer = construct_peer(boot, role, experts, ex, tier_map=tmap, deadline_s=deadline_s, max_cells=max_cells,
                                    swap_mailbox=swap_mailbox, lane_exchange=ex_d, control_exchange=ctl_ex)
        if use_cuda and _prof_r is not None and _prof_r.kernel_lib != "sglang":
            # formhp-einecode LA11 (plan E8): a 1cat card holds no Marlin prefill scratch (its prefill buffers are booked by ``V100Experts._alloc_prefill``) and takes no zero-copy CPU share
            # (the host never plans a CPU row for this seat): named once, nothing attached
            logger.info("FORMHP-PEER-SCRATCH rank %d role=%s: none (card profile %s, kernel_lib %s: the library books its own prefill buffers); FORMHP-ZC: next line",
                        rank, role, _prof_r.name, _prof_r.kernel_lib)
            try:
                from flliper.srt.layers.moe import formhp_v100_zc as _vzc

                _vzc.attach(parts.peer, experts)     # nemochonk-422b-1223: an EXL3 V100 takes its zero-copy share; another format's library: named, none
            except Exception as _e:  # noqa: BLE001 -- the note is an instrument, the seat simply has no ZC share
                logger.warning("FORMHP-ZC peer note for the 1cat seat failed: %s: %s", type(_e).__name__, _e)
        elif use_cuda:
            # formhp-peeroom-1029 (Befund 1, formb190 TP2): the prefill sub-chunk's Marlin caches are HELD from here on --
            # booked in the plan's peer transient post, allocated before the capture and before any prefill, never at the spike
            from flliper.srt.layers.moe import formhp_peer_scratch as _pscr

            from flliper.srt import formhp_expert_format as _ef_pf

            _pscr.book_peer_scratch(_fl.prefill_runtime(parts.peer), device=torch.device("cuda", torch.cuda.current_device()),
                                    rows=geo.prefill_sub_chunk_rows, top_k=geo.top_k, hidden=geo.hidden_size,
                                    moe_intermediate=_pscr.moe_intermediate_of(experts),
                                    marlin_arena=_ef_pf.current().arena_kind == _ef_pf.ARENA_MARLIN, experts=experts)
            # qwen-uebertrag-1223 FORMHP-PFEXPERTS: this card's verdict about the prompt's own expert kernel, before a prefill piece is recorded
            from flliper.srt.layers.moe import formhp_pfexperts as _pxp

            _pxp.at_construction(experts, topk=geo.top_k, share=_pxp.PEER_SHARE, max_rows=geo.prefill_sub_chunk_rows, scratch=getattr(_fl.prefill_runtime(parts.peer), "pf_scratch", None))
            # formhp-zc3-1027: this 3080's zero-copy share of the CPU tier (before the capture: the window bakes its tables)
            from flliper.srt.layers.moe import formhp_zc as _fzc

            _fzc.attach_peer_zc(parts.peer, device=torch.device("cuda", torch.cuda.current_device()))
            # formhp-pfrelief-1121 step 2: this Marlin card's executor for its share of the experts a slow-link seat is relieved of in a prefill window (it attaches
            # the host's shared relief ring + table at a round boundary and sets its READY word; inside the booked ``runtime: cold ring`` post)
            try:
                from flliper.srt.layers.moe import formhp_pf_relief as _PR

                if _PR.on() and _PR.peers_on() and not _PR.peer_has_work(_pcards):
                    logger.info("%s PEER rank %d role=%s: no executor -- no seat to relieve in this boot (%s=%s, no compact seat): the host makes no shared "
                                "files, this card waits for none", _PR.MARK, rank, role, _PR.ENV, os.environ.get(_PR.ENV, "auto"))
                elif _PR.on() and _PR.peers_on() and swap_mailbox is not None and getattr(swap_mailbox, "path", ""):
                    _prt = _fl.prefill_runtime(parts.peer)
                    _cd = swap_mailbox.codec
                    # qwen-uebertrag-1223 (q18): this card's plan books a cold ring of 192 experts and the card built none -> two shares side by side, the largest field that fits in the part
                    # of its exchange window nobody uses (a second lane has its slots there)
                    _n_blk = _PR.block_slots(cold_built=getattr(_prt, "cold", None) is not None)
                    _idle = ex.idle_own_window() if (_n_blk > _PR.peer_slots() and not lane_on) else None
                    _prt.pf_relief_peer = _PR.PfReliefPeer(
                        1 + int(geo.seat_of(rank)), torch.device("cuda", torch.cuda.current_device()),
                        (lambda l, _c=_cd: _c.for_layer(int(l))) if hasattr(_cd, "for_layer") else (lambda l, _c=_cd: _c),
                        str(swap_mailbox.path), layers_per_round=int(geo.layers_per_round), n_experts=int(boot.num_experts),
                        sub_chunk_rows=int(geo.prefill_sub_chunk_rows), slots=_n_blk, spare=_idle)
                    logger.info("%s PEER rank %d role=%s: executor built (card %d, block %d slots, shares of up to %d: %s; %.0f MiB of the card's exchange window lie idle and take what fits); it "
                                "maps the host's shared files at the end of this card's boot", _PR.MARK, rank, role, 1 + int(geo.seat_of(rank)), _n_blk, _PR.share_slots(),
                                "the next layer's is loaded beside the one being computed" if _n_blk >= 2 * _PR.share_slots() else "one after the other where two do not fit",
                                0.0 if _idle is None else int(_idle.numel()) / (1 << 20))
            except Exception as _e:  # noqa: BLE001 -- named; this card then takes no share (its READY word stays 0)
                logger.warning("FORMHP-PFRELIEF PEER rank %d not built: %s: %s", rank, type(_e).__name__, _e)
        if use_cuda and peer_graph:
            # formhp-peerdev-1026: the peer's device window, captured HERE -- before the boot agreement, so the host cannot put a
            # request while this peer is still capturing. A failure is a named eager fall-back (FORMHP-PEERGRAPH FALLBACK eager).
            from flliper.srt.formhp_peer_graph import attach_peer_graph, peer_graph_enabled

            if peer_graph_enabled():
                attach_peer_graph(parts.peer, device=torch.device("cuda", torch.cuda.current_device()), rows=peer_graph_rows, windows=peer_windows)
                v100_member_bill_line(parts.peer, role)
        # formhp-pfrelief-1121 step 3b: a Marlin card maps and pins the host's shared relief table + rings HERE, at its boot -- never at a round boundary of the
        # serving card (the registration took 13 - 17.6 s on P2B115 / P2B116 and killed round 0 through a V100's arrival deadline)
        _rpx = getattr(_fl.prefill_runtime(parts.peer), "pf_relief_peer", None) if use_cuda else None
        if _rpx is not None:
            _rpx.attach_at_boot()
        parts.declaration = fw.formhp_declaration(tmap, ex, lane_exchange=ex_d if lane_on else None, lane_on=lane_on)
    boot_agreement(parts.declaration, gather)
    if role == "host":
        lanes = getattr(parts.host, "lanes", None)
        if lanes is not None:
            lanes.agreed = True
            lanes.why_not_ready = None
            logger.info("%s", lanes.line())
        _fl.install_host(lanes, fallback=(None if lanes is not None else
                                          (f"one lane: {lane_why}" if lane_on else f"{_fl.ENV}=0")))
    return parts


def _lane_local_verdict() -> Optional[str]:
    """formhp-pdconc1b-lane-1029: why THIS rank cannot build lane D (None = it can). The peers serve lane P on a second thread
    from ``serve_forever``; the per-forward scheduler mirror (``formhp_worker_route``, detach off) serves one round per forward and
    could not serve two lanes."""
    try:
        from flliper.srt.environ import envs

        if not bool(envs.FLLIPER_FORMHP_PEER_DETACH.get()):
            return "FLLIPER_FORMHP_PEER_DETACH=0 (a scheduler-mirror peer serves one lane per forward)"
    except Exception:  # noqa: BLE001 -- a stub registry: detach is the default
        pass
    return None


def _host_sm70_count(model_runner: Any, *, count: Any = None) -> Optional[Dict[str, Any]]:
    """nemochonk-1220 (v100 S1): the HOST's count of the cells no sm70 card may hold, for the plan's gather -- None when the boot has no sm70 card (no V100 in
    FLLIPER_FORMHP_PEER_CARDS: nothing to count, nothing read). ``{"cells": [[layer, expert], ...], "line": the FORMHP-V100-ADMIT line}``, or ``{"error": text}``
    (every rank then raises the same named error). ``count`` = the injection point of tests (default ``formhp_v100_experts_tm.sm70_refused_cells``)."""
    from flliper.srt import formhp_topology as _topo

    try:
        n_peers = int(getattr(model_runner, "tp_size", 1) or 1) - 1 + int(_topo.external_peers())
        cards = _topo.peer_cards_from_env(n_peers)
    except Exception:  # noqa: BLE001 -- a malformed description is named by the plan itself (FORMHP-PEER-CARDS)
        return None
    if not sm70_tiers(cards):
        return None
    try:
        from flliper.srt.expfmt.loaders.gguf import checkpoint_dir as _ckpt_dir
        from flliper.srt.runtime_context import get_server_args

        model_dir = _ckpt_dir(str(getattr(get_server_args(), "model_path", "") or ""))
        if count is None:
            from flliper.srt.layers.moe.formhp_v100_experts_tm import sm70_refused_cells as count
        res = count(model_dir)
        return {"cells": [[int(a), int(b)] for a, b in res["cells"]], "line": str(res.get("line", ""))}
    except Exception as exc:  # noqa: BLE001 -- named for every rank (the gather carries it)
        return {"error": f"{type(exc).__name__}: {str(exc)[:400]}", "mark": "FORMHP-V100-ADMIT"}


def _rank_one_start(model_runner: Any) -> Optional[Tuple[bool, str]]:
    """qwen-v100-1223: THIS rank's word on its decode graphs for the plan's gather: None = no V100 world member; (True, library) = one start a stage; (False, why) = the plan keeps the price of before.
    Asked of the rank that will open the library -- its own environment and cache decide. Never raises: an unanswered question is a (False, why)."""
    from flliper.srt import formhp_topology as _topo

    try:
        if int(model_runner.tp_rank) not in _topo.member_ranks(int(model_runner.tp_size)):
            return None
        from flliper.srt.expfmt.loaders.gguf import checkpoint_dir as _ckpt_dir
        from flliper.srt.layers.moe import formhp_v100_forms as _F
        from flliper.srt.layers.moe import formhp_v100_launch as _VL
        from flliper.srt.runtime_context import get_server_args

        form = _F.select_for_checkpoint(_ckpt_dir(str(getattr(get_server_args(), "model_path", "") or ""))).form
        if form != "fast":
            return False, f"the {form} form: its rungs are not measured"
        ok, why = _VL.ready()
        return bool(ok), str(why)
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {str(exc)[:200]}"


def formhp_prepare_process(model_runner) -> Optional[BootPlan]:
    """BEFORE the model is built (``ModelRunner.initialize``): solve the plan on the real card totals of the three
    TP ranks (one boot-time all_gather_object) and publish it process-wide, so the construction / loader seams
    size this rank's MoE modules to its tier. No-op unless this process runs ``--formhp`` (and for the solo draft)."""
    if not fw.formhp_active() or getattr(model_runner, "is_draft_worker", False):
        return None
    from flliper.srt.distributed import get_tp_group
    from flliper.srt.environ import envs
    from flliper.srt.runtime_context import get_server_args

    from flliper.srt import formhp_topology as _topo

    _gap = _topo.check_world(int(model_runner.tp_size))   # formhp-npeer-1104: the planned world from the topology (was the literal 3)
    if _gap:
        raise FormhpConstructError(f"{_gap} (this boot has --tp-size {model_runner.tp_size})")
    role = role_of_rank(int(model_runner.tp_rank))
    from flliper.srt.layers.moe.formhp_transport import bounded_gather_object

    # formhp-slots-1026: each rank brings its card total AND its user reserve (``--rank-user-reserve-mib`` is per card),
    # so the one plan every rank solves deducts every card's own reserve.
    # formhp-statecache-1029: each rank also answers whether ITS card maps host-NUMA pages into a VMM range; the HOST's
    # answer (rank 0) decides the GDN pool's placement for every rank (the pool size must agree world-wide)
    from flliper.srt import formhp_statecache as _fsc

    _sc_ok = _fsc.supported() if _fsc.armed() else (False, f"{_fsc.ENV}=0", 0)
    # nemochonk-1220 (v100 S1): the HOST counts the cells no sm70 card may hold (Mxfp4Spec.admit over every expert of the checkpoint) BEFORE the
    # gather; the list reaches every rank with it, so every rank solves the same plan (a failed count: every rank raises the same named error after the gather)
    _sm70 = _host_sm70_count(model_runner) if int(model_runner.tp_rank) == 0 else None
    gathered = bounded_gather_object(
        get_tp_group(), (_card_total_mib(model_runner), _rank_user_reserve_mib(model_runner), bool(_sc_ok[0]),
                         str(_sc_ok[1]), int(_sc_ok[2]), _sm70, _rank_one_start(model_runner)), "formhp plan card totals")
    totals = [int(g[0]) for g in gathered]
    reserves = tuple(int(g[1]) for g in gathered)
    _sm70 = gathered[0][5] if len(gathered[0]) > 5 else None
    if isinstance(_sm70, dict) and _sm70.get("error"):
        raise FormhpConstructError(f"{_sm70.get('mark', 'FORMHP-V100-ADMIT')}: the host could not count the cells an sm70 card may not hold: {_sm70['error']} -- "
                                   "no V100 placement without that count (the load check would refuse such an expert by name)")
    sm70_refused = tuple((int(a), int(b)) for a, b in ((_sm70 or {}).get("cells") or ()))
    if _sm70 and int(model_runner.tp_rank) == 0:
        logger.info("%s", _sm70.get("line"))
    _starts = {r: g[6] for r, g in enumerate(gathered) if len(g) > 6 and g[6] is not None}   # qwen-v100-1223: each V100 member's own word
    v100_one_start = tuple(r for r, w in sorted(_starts.items()) if w[0])
    statecache_on = bool(_fsc.armed() and len(gathered[0]) > 2 and gathered[0][2])
    # the host's probed granule prices the hot range (review Q1 SOLL-1: booked, not only warned)
    statecache_granule = int(gathered[0][4]) if statecache_on and len(gathered[0]) > 4 else 0
    if _fsc.armed() and int(model_runner.tp_rank) == 0:
        logger.info("%s %s: %s", _fsc.MARK, "ON" if statecache_on else "OFF for this boot (the host card)",
                    gathered[0][3] if len(gathered[0]) > 3 else "?")
    sa = get_server_args()
    # formhp-expfmt-gguf-1030: a GGUF boot passes the metadata .gguf FILE (the GGUF loader takes files); Form B reads its directory
    from flliper.srt.expfmt.loaders.gguf import checkpoint_dir as _ckpt_dir

    model_dir = _ckpt_dir(str(getattr(sa, "model_path", "") or ""))
    # formhp-expfmt-1030: the routed experts' format of THIS checkpoint, process-wide before anything sizes or builds an expert
    # (every rank reads the same checkpoint -> host and peers agree; FLLIPER_FORMHP_EXPERT_FORMAT=auto|nvfp4|int4g128)
    from flliper.srt import formhp_expert_format as _ef

    try:
        _ef.activate_from_checkpoint(model_dir or None, log=logger if int(model_runner.tp_rank) == 0 else None)
    except _ef.ExpertFormatError as exc:
        raise FormhpConstructError(f"FORMHP-EXPFMT: {exc}") from exc
    # formhp-v100-1106 S5c: the external partners' budgets (PeerCard.vram_mib) after the TP cards; they take the rest of the experts
    from flliper.srt import formhp_topology as _topo_x

    # formhp-einecode 13.11.: V100 world members are TP-world ranks (their budget and reserve are in the gathered vectors already) of the EXTERNAL KIND for the planner (V100 cap per layer, class
    # balance, prefill mirror): the planner's external cards are the members (last ranks of the world) plus any real external partner process
    n_members = _topo_x.world_member_count()
    n_host = len(totals) - n_members
    from flliper.srt.layers.moe import formhp_onecat_tier as _OT0

    _why_st = _OT0.member_static_note(model_dir) if n_members else None   # nemochonk-1220: also a format without a member swap data plane
    no_fixed_v100([int(_r) - 1 for _r in _topo_x.member_ranks(len(totals))] if _why_st else (), _why_st)      # (the same on every rank, before a weight is read)
    for _r in _topo_x.member_ranks(len(totals)) if _why_st else ():
        # formhp-einecode LA11: a V100 world member serves its tier through the 1cat library and takes NO swaps until stage LA12 wires PeerSwapData with the card's arena_io (plan E9): its seat
        # is STATIC for every planner of this process -- a REPORTED deviation from the heat-swap goal, not a permanent state
        note_join_static_seat(int(_r) - 1, "world member (kernel_lib 1cat): " + _why_st)
    try:
        _members = _topo_x.world_member_cards(n_host, need_vram=False) if n_members else ()   # formhp-einecode LA10: the member's total is in ``totals`` (the gather above), vram= is the launcher's number only
        _real_ext = _topo_x.external_cards(len(totals) - 1)
    except ValueError as exc:
        raise FormhpConstructError(f"FORMHP-PEER-CARDS: {exc}") from exc
    _ext = tuple(_members) + tuple(_real_ext)
    totals = list(totals) + [int(c.vram_mib) for c in _real_ext]
    # review 1107 (hard: the user's reserve per card holds on EVERY card): the external partners' reserves from the same
    # sources -- the --rank-user-reserve-mib entries beyond the TP ranks (or its single value), the per-card JSON by the card's bdf /
    # name; 0 when nothing names them (the plan as before). World members carry theirs in the gathered vector.
    reserves = tuple(reserves) + external_user_reserves(getattr(sa, "rank_user_reserve_mib", None), len(totals) - len(_real_ext), _real_ext)
    from flliper.srt import formhp_model_geometry as _fmg_boot

    _mg_boot = _fmg_boot.from_checkpoint(model_dir) if model_dir else None
    _geo_kw = {}
    if _mg_boot is not None and int(_mg_boot.hidden) > 0 and int(_mg_boot.top_k) > 0:
        # nemochonk-1219: the exchange rows and the top-k are the checkpoint's (Qwen3.8-Flash-Next: 2560 / 10, the old defaults)
        _geo_kw = {"hidden_size": int(_mg_boot.expert_hidden or _mg_boot.hidden), "top_k": int(_mg_boot.top_k)}
    from flliper.srt import formhp_rows as _rows_pr

    sp = planned(sa, model_dir)
    _plan_r, _plan_r_how = _rows_pr.plan_rows(sp)   # nemochonk-1220 (v16): the plan's window rows from the launch, never from the cost store
    inputs = BootInputs(
        budgets_mib=tuple(int(t) for t in totals),
        card_names=tuple(f"rank{r}" for r in range(len(totals) - len(_ext))) + tuple(c.name or f"ext{i}" for i, c in enumerate(_ext)),
        external_cards=len(_ext),
        prefill_mirror=_mirror_cards(len(totals) - len(_ext), _ext),
        user_reserve_mib=reserves, context_tokens=_plan_context_tokens(sp),
        prefill_chunk_tokens=int(getattr(sa, "chunked_prefill_size", 0) or 0) or None,
        drafter=str(envs.FLLIPER_FORMHP_DRAFTER.get()), dense_precision=str(envs.FLLIPER_FORMHP_DENSE_QUANT.get()),
        head_precision=str(envs.FLLIPER_FORMHP_HEAD_QUANT.get()), heat_prior=str(envs.FLLIPER_FORMHP_HEAT_PRIOR.get()),
        shared_hc_precision=_shared_hc_switch(),
        model_dir=model_dir, with_loader_plan=False, draft_kv_gib=_plan_draft_kv_gib(model_runner),
        vision_built=vision_built_from_server_args(sa) and not resident_tower_never(model_dir),
        vision_lease=_vision_lease_from_env(),
        gdn=_plan_gdn_post(sp, model_dir, statecache=statecache_on, granule=statecache_granule),
        seats=int(getattr(sp, "max_running_requests", 0) or 0) or None,
        ring_seats=(getattr(sp, "max_running_requests", None), getattr(sp, "speculative_num_draft_tokens", None)),  # formhp-ringplan-1110
        peer_ladder_rungs=peer_ladder_rungs_for(sp),  # formhp-ladder3080b-1110 (B1): the 3080 decode graph ladder is booked, not hidden in the idle plan gap
        sm70_refused=sm70_refused,  # nemochonk-1220 (v100 S1): the host's count, the same on every rank
        v100_one_start=v100_one_start,  # qwen-v100-1223: the members' own word, the same on every rank
        plan_rows=_plan_r, plan_rows_how=_plan_r_how, talks=getattr(sp, "talks", None),
        **_geo_kw,
    )
    # cauto (the order): the prefill pass width was chosen at the LAUNCH (formhp_chunk_auto.resolve_launch_width, before the
    # launch ledger priced it); the ranks plan exactly that width (``prefill_chunk_tokens`` above: its fixed pass post) and never choose again
    boot = solve_boot_plan(inputs)
    if _starts and int(model_runner.tp_rank) == 0:
        from flliper.srt import formhp_plan as _fp_os

        for _r, _w in sorted(_starts.items()):
            _n = inputs.card_names[_r] if _r < len(inputs.card_names) else None
            _p, _k = _fp_os.v100_rank_graph_mib_per_rung(_n), int(inputs.peer_ladder_rungs or 0)
            logger.info("FORMHP-V100-LADDER rank %d %s: %s (%s) -> %g MiB a rung, %d rungs = %.0f MiB booked for its decode graphs", _r, _n, "one start a stage" if _w[0] else "the price of before",
                        _w[1], _p, _k, _p * _k)
    set_process_boot(boot, role)
    if role == "host":
        from flliper.srt import formhp_kv_elastic as _fke_top

        _fke_top.set_plan_top(boot.kv_top_tokens)  # formhp-kvtop-plan-1106 (None: the start stage only, as before)
    if boot.vram_ledger is not None:
        # formhp-vramledger-1029: this rank's card ledger (self-test per boot phase, runtime watch, OOM observer + step)
        from flliper.srt import formhp_vram_ledger as _fvl

        try:
            _fvl.arm(boot, role, rank=int(getattr(model_runner, "tp_rank", 0) or 0),
                     boot=str(os.environ.get("FLLIPER_PDFLIP_BOOT_TAG", "") or ""))
        except Exception as exc:  # noqa: BLE001 -- an instrument never stops the boot
            logger.warning("FORMHP-VRAMLEDGER not armed: %s: %s", type(exc).__name__, exc)
    register_user_reserve(model_runner)   # formhp-verein-1111 (Auflage 2): BEFORE the boot's graph capture, host AND peers
    try:   # formhp-pf2b-bootcut-1202 (468): every rank derives the boot's layer-bound cut for itself -- from its runner's config and this boot plan
        from flliper.srt import formhp_pf2b_bootspec as _bs468

        _bs468.note_runner(model_runner)
    except Exception:  # noqa: BLE001 -- no boot cut: the planner's nominal chain as before
        pass
    if role == "host" and boot.measure_key:
        # formhp-planer-rig-1026 FORMHP-BOOT-MEASURE: this boot's host chunks are recorded for the next plan
        from flliper.srt import formhp_boot_measure as _fbm

        _fbm.arm(boot.measure_key, chunk_rows=int(inputs.prefill_chunk_tokens or 0),
                 boot=str(os.environ.get("FLLIPER_PDFLIP_BOOT_TAG", "") or ""), model=model_dir,
                 card_total_mib=int(inputs.budgets_mib[0]))
    if role == "host":
        # qwen-1224: what the first wide prompt pass is priced at -- the last boots' own figure for this model on this card (formhp_pfpool.arm_seed; never raises)
        from flliper.srt import formhp_pf2b_gate as _gate_seed
        from flliper.srt import formhp_pfpool as _pp_seed

        _pp_seed.arm_seed(boot.measure_key, str(_gate_seed.architecture_of(str(model_dir or "")) or ""))
        from flliper.srt import formhp_chunk_fit as _cf_seed

        _cf_seed.arm_took(boot.measure_key)   # .. and the short ones, by what such passes took (never raises)
    if role == "host" and model_dir:
        # formhp-swapbw-1026 FORMHP-CPU-PLACE: the CPU tier (cold experts + the KV-elastic standby rows) builds in the
        # background from here -- store reads / the difference packed -- overlapping the GPU weight load; joined by the
        # construction (construct_for_model_runner)
        try:
            from flliper.srt import formhp_kv_elastic as _fke
            from flliper.srt.layers.moe import formhp_cpu_store as _fcs

            # formhp-kvdb-1026: no standby copies with the lazy reserve (the construction appends uncommitted rows)
            _fcs.prefetch(boot, standby=bool(torch.cuda.is_available() and _fke.armed() and not _fke.lazy_reserve()))
        except Exception as exc:  # noqa: BLE001 -- the construction builds it then
            logger.warning("FORMHP-CPU-PLACE prefetch not started: %s: %s", type(exc).__name__, exc)
    if int(model_runner.tp_rank) == 0:
        for line in plan_lines(boot):
            logger.info(line)
    lc = boot.tables.layer_counts(TIER_OF_ROLE[role])
    logger.info("FORMHP-CONSTRUCT rank %d role=%s tier slots=%d of %d experts (per layer %d..%d, %d expert-layers)",
                model_runner.tp_rank, role, boot.slots_of(role), boot.num_experts, int(lc.min()), int(lc.max()),
                int(lc.sum()))
    return boot


def register_user_reserve(model_runner: Any) -> int:
    """formhp-verein-1111 (Auflage 2): register THIS rank's user reserve (``--rank-user-reserve-mib``, ``ModelRunner._formhp_user_reserve_mib``) at the chunk fit's
    process register (``set_user_reserve_mib``) at the ARM of the ledger -- before the boot's graph capture and the seat capture's distributor decision. Until now only the
    Scheduler registered it (``register_decode_verify_geometry``), AFTER the capture, so every pre-scheduler decision (the capture scope, the hard line of ``_scope_avail_mib``)
    read 0 and could take the memory the user keeps free for others.
    Every rank registers its own value (host and peers: each process holds its own card). Never lowers a value already registered. -> the MiB registered (0 = none / unreadable)."""
    try:
        from flliper.srt import formhp_chunk_fit as _cf

        mib = max(0, int(model_runner._formhp_user_reserve_mib()))
        if mib * (1 << 20) > int(_cf._USER_RESERVE["bytes"]):
            _cf.set_user_reserve_mib(mib)
        return mib
    except Exception as exc:  # noqa: BLE001 -- the reserve then stays as the Scheduler registers it later; named, not silent
        logger.warning("FORMHP user reserve not registered at the ledger arm: %s: %s", type(exc).__name__, exc)
        return 0


def _vision_lease_from_env() -> bool:
    from flliper.srt.formhp_vision import formhp_vision_lease_active

    return formhp_vision_lease_active()

def external_user_reserves(raw: Any, n_tp: int, ext_cards: Sequence[Any], by_card: Optional[Mapping[str, int]] = None) -> Tuple[int, ...]:
    """review 1107 (hard): the user's
    reserve (MiB) of each EXTERNAL partner card, in their order. Sources, the larger wins:
      * ``--rank-user-reserve-mib`` (``raw``): a list / "a,b,c,..." -- entry ``n_tp + i`` is external card ``i`` (the TP ranks come first,
        as their own reader indexes them); a single value is every card's reserve (the same reading as the TP ranks');
      * ``FLLIPER_PDFLIP_USER_RESERVE_MIB_BY_CARD`` ({card id: MiB}, ``corridor_guard.user_reserve_by_card``): the card's ``bdf`` or
        ``name`` as the id (an external card has no NVML uuid in this process).
    0 for a card no source names (the plan unchanged); an unreadable value is 0, never a refusal."""
    n = len(ext_cards)
    out = [0] * n
    try:
        from flliper.srt.mem_ledger.terms import USER_RESERVE_UNSET

        unset = str(USER_RESERVE_UNSET)
    except Exception:  # noqa: BLE001
        unset = None
    try:
        if raw is not None and str(raw) != unset:
            parts = [int(p) for p in raw] if isinstance(raw, (list, tuple)) else [int(p) for p in str(raw).split(",") if p.strip()]
            if len(parts) == 1:
                out = [max(0, parts[0])] * n
            else:
                out = [max(0, parts[int(n_tp) + i]) if int(n_tp) + i < len(parts) else 0 for i in range(n)]
    except Exception:  # noqa: BLE001 -- unreadable: 0
        out = [0] * n
    if by_card is None:
        try:
            from flliper.srt.managers.corridor_guard import user_reserve_by_card

            by_card = user_reserve_by_card()
        except Exception:  # noqa: BLE001
            by_card = {}
    for i, c in enumerate(ext_cards):
        for key in (str(getattr(c, "bdf", "") or ""), str(getattr(c, "name", "") or "")):
            if key and key in (by_card or {}):
                out[i] = max(out[i], int(by_card[key]))
    return tuple(int(x) for x in out)


def _rank_user_reserve_mib(model_runner) -> int:
    """This rank's user reserve in MiB (0 when unset): the same reader the pool budget uses."""
    fn = getattr(model_runner, "_formhp_user_reserve_mib", None)
    try:
        return max(0, int(fn())) if callable(fn) else 0
    except Exception:  # noqa: BLE001 -- an unreadable reserve is 0, as in the pool budget
        return 0


def _plan_context_tokens(sa) -> Optional[int]:
    """KV rows the host pool will hold: ``--max-total-tokens`` (the pool is clamped to it), else the context length."""
    for name in ("max_total_tokens", "context_length"):
        v = getattr(sa, name, None)
        try:
            if v is not None and int(v) > 0:
                return int(v)
        except (TypeError, ValueError):
            continue
    return None


def _plan_gdn_post(sa, model_dir: str, statecache: Optional[bool] = None, granule: int = 0):
    """formhp-mamba-1026: the GDN post of this launch (``formhp_gdn_state``); None (named) when the config cannot be read --
    the plan then books the measured constant and says so in its notes. ``statecache``: the gathered FORMHP-STATECACHE
    decision (None = the env switch)."""
    try:
        from flliper.srt.formhp_gdn_state import post_from_server_args

        return post_from_server_args(sa, model_dir, int(_plan_context_tokens(sa) or 0), statecache=statecache,
                                     statecache_granule=int(granule or 0))
    except Exception as exc:  # noqa: BLE001 -- the plan must still solve; the note names the constant
        logger.warning("FORMHP-GDN: the GDN post cannot be priced from %s (%s: %s); the plan books the measured constant",
                       model_dir, type(exc).__name__, exc)
        return None


def _plan_draft_kv_gib(model_runner) -> Optional[float]:
    """The exact DFlash draft-KV post of the plan (None = the spec post). An instrument-grade lookup: a runner without
    the draft geometry keeps the spec number rather than failing the boot."""
    try:
        from flliper.srt.model_executor.pool_configurator import formhp_plan_draft_kv_gib

        return formhp_plan_draft_kv_gib(model_runner)
    except Exception as exc:  # noqa: BLE001
        logger.warning("FORMHP draft-KV post: exact pricing unavailable (%s: %s); the plan keeps the spec post",
                       type(exc).__name__, exc)
        return None


def _is_visual_param(name: str) -> bool:
    """A vision-tower parameter (``visual.*`` / ``model.visual.*``)."""
    return name.startswith("visual.") or ".visual." in name


def dense_ledger_detail(on_card, top: int = 8) -> str:
    """formhp-int4dense-1101: ``(name, dtype, nbytes)`` of the on-card dense parameters -> one line: bytes per dtype and the ``top`` largest parameters. The
    LOAD-LEDGER compares ONE number with the plan; when the two differ (GGUF formb228/230: loaded 5.393 GiB against a plan 0.409 GiB lower) the cause is a
    parameter whose loaded size is not its shipped size -- this line names it from the same boot (no second boot needed)."""
    gib = 2.0**30
    by_dtype: Dict[str, int] = {}
    for _n, dt, nb in on_card:
        by_dtype[str(dt)] = by_dtype.get(str(dt), 0) + int(nb)
    largest = sorted(on_card, key=lambda t: -int(t[2]))[: int(top)]
    return ("by_dtype " + ",".join(f"{k}={v / gib:.3f}" for k, v in sorted(by_dtype.items(), key=lambda t: -t[1]))
            + " | largest " + ", ".join(f"{n}[{dt}]={int(nb) / gib:.3f}" for n, dt, nb in largest))


def log_load_ledger(model_runner, boot: "BootPlan", role: str, inner) -> Optional[Dict[str, float]]:
    """``FORMHP-LOAD-LEDGER``: what the rank really holds after the loader, against what the plan booked.
    ``expert_gib`` (bytes of the tier's expert parameters) vs ``plan_expert_gib`` (slots x 0.1236 GiB), and
    ``cached_free_gib`` = torch reserved - allocated: blocks a per-chunk saver pool keeps for itself and never
    hands back (the first Form B boot lost 5.8 GiB per 3080 to exactly this, WP11d). Warns above 0.25 GiB.
    Measurement only; never a gate (VRAM rule: the corridor is a plan target)."""
    try:
        gib = 2.0**30
        from flliper.srt.expfmt.kernel_impl.gguf_arena import slot_guard_bytes

        # formhp-review7-1031: a guarded GGUF slot stack holds its zeroed guard rows behind every slot too (the plan books them,
        # gguf_arena_slot_bytes) -- counted here, so expert_gib and plan_expert_gib measure the same bytes
        expert = sum(
            p.numel() * p.element_size() + (int(p.shape[0]) * slot_guard_bytes(p) if p.dim() == 3 else 0)
            for blk in getattr(inner, "layers", ()) for _n, p in
            (getattr(getattr(blk, "mlp", None), "experts", None) or torch.nn.Module()).named_parameters()
        ) / gib
        plan = boot.expert_bytes_of(role) / gib  # formhp-expfmt-gguf-1030: per-layer bytes (GGUF), else layers x bytes
        out = {"expert_gib": expert, "plan_expert_gib": plan}
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info(int(getattr(model_runner, "gpu_id", 0)))
            alloc, resv = torch.cuda.memory_allocated() / gib, torch.cuda.memory_reserved() / gib
            out.update(free_gib=free / gib, total_gib=total / gib, allocated_gib=alloc, reserved_gib=resv,
                       cached_free_gib=resv - alloc)
        # formhp-fp8: the dense side of the same comparison -- every on-card parameter that is not a routed expert
        # (dense set + vocabulary, at the precision the loader gave it) against the plan's dense + embed/head posts.
        model = getattr(model_runner, "model", None) or inner
        if isinstance(model, torch.nn.Module):
            on_card = [(n, p.numel() * p.element_size()) for n, p in model.named_parameters()
                       if p.device.type == "cuda" and ".experts." not in n]
            # formhp-vision-1026: the vision tower is its own post (the host's, when built), not part of the dense set
            out["dense_gib"] = sum(b for n, b in on_card if not _is_visual_param(n)) / gib
            try:  # formhp-int4dense-1101: where the loaded dense bytes sit (instrument; a failure never reaches the ledger line)
                params = dict(model.named_parameters())
                logger.info("FORMHP-LOAD-LEDGER rank %s dense detail: %s", getattr(model_runner, "tp_rank", "?"),
                            dense_ledger_detail([(n, params[n].dtype, b) for n, b in on_card if not _is_visual_param(n)]))
            except Exception as exc:  # noqa: BLE001
                logger.warning("FORMHP-LOAD-LEDGER dense detail unavailable: %s: %s", type(exc).__name__, exc)
            out["plan_dense_gib"] = (
                boot.plan.dense_post_gib + boot.plan.heads_host_gib if role == "host" else boot.plan.heads_peer_gib
            )
            out["vision_gib"] = sum(b for n, b in on_card if _is_visual_param(n)) / gib
            vision_card = [i for i, c in enumerate(boot.plan.cards) if c.carries_vision]
            out["plan_vision_gib"] = (
                boot.plan.posts.vision_gib if vision_card and ROLES[vision_card[0]] == role else 0.0
            )
            out["fp8_dense_modules"] = float(sum(
                1 for _n, m in model.named_modules() if getattr(m, "_formhp_dense_fp8", False)))
            out["int8g32_dense_modules"] = float(sum(
                1 for _n, m in model.named_modules() if getattr(m, "_formhp_dense_int8g32", False)))
            # formhp-sharedhc-1030: shared-expert + HC-mixer modules the host holds in BF16 (the plan's shared+hc keep)
            from flliper.srt.formhp_precision import part_of as _part_of

            out["shared_hc_bf16_modules"] = float(sum(
                1 for n, m in model.named_modules()
                if _part_of(n) in ("shared", "hc") and getattr(getattr(m, "weight", None), "dtype", None) == torch.bfloat16))
            out["plan_shared_hc_keep_gib"] = float(boot.plan.shared_hc_keep_gib) if role == "host" else 0.0
        logger.info("FORMHP-LOAD-LEDGER rank %s role=%s %s", getattr(model_runner, "tp_rank", "?"), role,
                    " ".join(f"{k}={v:.3f}" for k, v in out.items()))
        if out.get("cached_free_gib", 0.0) > 0.25:
            logger.warning(
                "FORMHP-LOAD-LEDGER rank %s: %.2f GiB of reserved-but-free blocks after the load (a saver pool "
                "that never returns them); the plan books none of it", getattr(model_runner, "tp_rank", "?"),
                out["cached_free_gib"])
        return out
    except Exception as exc:  # noqa: BLE001 -- an instrument, never a gate
        logger.warning("FORMHP-LOAD-LEDGER unavailable: %s: %s", type(exc).__name__, exc)
        return None


def _card_total_mib(model_runner) -> int:
    # The rank's OWN card, resolved by UUID: each rank process sees its card as cuda:0 under its own
    # CUDA_VISIBLE_DEVICES, so an NVML *index* lookup with gpu_id lands every rank on NVML 0 (the 5090) --
    # boot 1 26.10. solved (134, 233, 226) slots from three 5090 budgets. NVML index order and CUDA order
    # also diverge in general; the UUID is the one identity both sides share.
    props = torch.cuda.get_device_properties(int(model_runner.gpu_id))
    try:   # LA12B5i5 (review A1): a V100 world MEMBER plans with what its process can allocate (cudaMemGetInfo total 16144), not NVML's 16384 -- the distributor must not hand out 240 MiB the card does not have
        from flliper.srt import formhp_vram_ledger as _fvl_t

        if int(getattr(model_runner, "tp_rank", -1)) in _fvl_t._foreign_cards():
            _usable = int(torch.cuda.mem_get_info(int(model_runner.gpu_id))[1]) // (1 << 20)
            logger.info("FORMHP-CARD-TOTAL rank %s V100 member: usable CUDA total %d MiB is the planned card size (NVML total is not used: it counts the driver's reserved bytes)",
                        getattr(model_runner, "tp_rank", "?"), _usable)
            return _usable
    except Exception as exc:  # noqa: BLE001 -- the NVML number below stays the answer
        logger.warning("FORMHP-CARD-TOTAL: the member's usable total is unreadable (%s: %s): NVML total", type(exc).__name__, exc)
    try:
        import pynvml

        pynvml.nvmlInit()
        uuid = str(props.uuid)
        h = pynvml.nvmlDeviceGetHandleByUUID(uuid if uuid.startswith("GPU-") else f"GPU-{uuid}")
        return int(pynvml.nvmlDeviceGetMemoryInfo(h).total) // (1 << 20)
    except Exception:  # noqa: BLE001 -- NVML or the UUID unavailable: torch's number for the same card (differs by at most a MiB or two)
        return int(props.total_memory) // (1 << 20)


#: The exchange geometry knobs ``construct_for_model_runner`` hands to BOTH the transport selection (which sizes the
#: window from them) and ``construct_rank`` (which builds the exchange on that window): one place, no drift.
EXCHANGE_KW: Dict[str, Any] = dict(sub_chunk_rows=2048, max_decode_rows=8, max_cells=DEFAULT_MAX_CELLS)


def exchange_kw_for(sa: Any) -> Dict[str, Any]:
    """formhp-bs6-1026: ``EXCHANGE_KW`` with the decode rows of THIS launch (``formhp_rows.decode_rows``: seats x verify
    width, 48 for 6 seats x DFlash2 block 8) instead of the literal 8. Rank-uniform: every rank reads the same server args."""
    from flliper.srt import formhp_rows

    from flliper.srt import formhp_kv_elastic as _fke

    kw = dict(EXCHANGE_KW)
    kw["max_decode_rows"] = formhp_rows.decode_rows(sa)
    # formhp-pfrefuse-1110 S2a: the SAME ladder the peers capture for (peer_graph_rows_for -> formhp_rows.ladder_for_seats) rides into the
    # geometry, so the host's is_prefill_window and the peers' window_class classify a window from one source. Boot-agreed via formhp_declaration.
    # formhp-pfrefuse-1110 S3b: this helper also serves the BOOT-sizing caller (``formhp_v100_host.boot_max_cells``, which reads only
    # ``max_cells``), so a refused ``FLLIPER_FORMHP_PEER_GRAPH_ROWS`` pin must not kill that sizing: here the ladder is an extra and falls back
    # to the wire rule with ONE named warning. The construction path is untouched -- ``construct_for_model_runner`` calls
    # :func:`peer_graph_rows_for` itself and still fails by name on the same pin.
    from flliper.srt.formhp_peer_graph import FormhpPeerGraphRefused

    try:
        kw["decode_buckets"] = tuple(peer_graph_rows_for(sa, int(kw["max_decode_rows"])))
    except FormhpPeerGraphRefused as _refused:
        kw["decode_buckets"] = ()
        logger.warning("FORMHP-WINDOW-LADDER: the decode ladder of this launch is unavailable (%s): the geometry carries no ladder "
                       "(wire rule only); the construction names the same pin when it builds the peer graphs", _refused)
    if _fke.armed():
        # a KV stage change publishes every demoted / moved host expert in ONE control record (FORMHP-KVELASTIC)
        kw["max_cells"] = max(int(kw["max_cells"]), _fke.MAX_CELLS)
    return kw


def peer_graph_rows_for(sa: Any, rows: int) -> Tuple[int, ...]:
    """The row counts a 3080 peer captures: ``FLLIPER_FORMHP_PEER_GRAPH_ROWS`` when set, else THE decode ladder of the launch -- ``formhp_rows.decode_ladder``, the very
    function (and arguments) the V100 seats get their buckets from (``formhp_v100_host.ladder_for_launch``): every count 1..min(rows, V100_DENSE_ROWS) plus the host's windows
    ``bs x tokens_per_bs`` above that, plus the top. formhp-ladder3080-1110: this was a second list (``decode_buckets`` + 1..8 = 1,2..8,16,24..64),
    so a short extend / compacted decode window of 9..63 rows with no 3080 rung (a 3080 count that is not a multiple of 8) ran the Python loop on the 3080 while the V100 ran
    it under a graph (7xb4: soft_declines rows 1639, ~41 of them no prefill). No rung between the ladder's steps any more; above the dense zone the ladder is the host's own."""
    from flliper.srt import formhp_rows
    from flliper.srt.environ import envs
    from flliper.srt.formhp_peer_graph import peer_graph_rows

    if str(envs.FLLIPER_FORMHP_PEER_GRAPH_ROWS.get() or "").strip():
        return peer_graph_rows(rows)
    return formhp_rows.ladder_for_seats(sa, int(rows))   # formhp-sitze16-1110: the one argument list (formhp_rows.ladder_for_seats), the same call as the V100 host's


def peer_windows_for(sa: Any) -> Tuple[int, ...]:
    """v100-1226 (FORMHP-PLAIN-ROUND): the rows of a decode round of 1, 2, ... answers."""
    from flliper.srt import formhp_rows

    return tuple(n * formhp_rows.tokens_per_bs(sa) for n in range(1, formhp_rows._seats(sa) + 1))


def peer_ladder_on_line_for(parts: Any, sa: Any, rows: int, rungs: Sequence[int], rank: int, role: str) -> Optional[str]:
    """formhp-ladder3080b-1110 (N1): the ``FORMHP-PEER-LADDER ON`` line -- only for a rank that RUNS the ladder: a peer whose ``attach_peer_graph`` succeeded (``parts.peer.graph``
    is set only then, next to ``FORMHP-PEERGRAPH ON``; it names the rows the capture really built). None on the host (no peer), with ``FLLIPER_FORMHP_PEER_GRAPH=0``, after a
    named fall-back to the eager loop, and with the rows pinned by ``FLLIPER_FORMHP_PEER_GRAPH_ROWS`` (a pin is no ladder)."""
    peer = getattr(parts, "peer", None)
    gr = getattr(peer, "graph", None) if peer is not None else None
    if gr is None:
        return None
    from flliper.srt.environ import envs

    if str(envs.FLLIPER_FORMHP_PEER_GRAPH_ROWS.get() or "").strip():
        return None
    return peer_ladder_line(sa, rows, tuple(getattr(gr, "rows", rungs)), rank, role)


def _uncommitted_headroom_bytes(lib: Any, plan: Any) -> int:
    """formhp-z2b2-1116: the arena bytes the plan counts for the peer headroom that no expert has claimed yet: ``plan["arena"]`` less what the arena's demand ledger has backed
    (``VmmFields.committed_bytes``). Only with headroom (``_ONECAT["headroom"] > 0``) and a VMM arena (``lib.vmm``); never negative; 0 on any doubt (the bill then stays as before)."""
    try:
        if int(_ONECAT.get("headroom", 0) or 0) <= 0:
            return 0
        vmm = getattr(lib, "vmm", None)
        if vmm is None:
            return 0
        return max(0, int(plan["arena"]) - int(vmm.committed_bytes()))
    except Exception:  # noqa: BLE001 -- an instrument
        return 0


def v100_member_bill_line(peer: Any, role: str) -> Optional[str]:
    """LA12B5i4 acceptance line ``V100-VRAM-BILL`` of a V100 WORLD MEMBER (rank-world, kernel_lib 1cat) after its PEERGRAPH capture: the card's free memory MEASURED against the plan's
    FORECAST (card total - the member's plan total, the same figures the main distributor booked). Allocations that are booked but not yet real are left out of the forecast by name:
    the PF2b stage (boot capture, later) and, while the prefill pieces are not built, their pool. ``forecast - measured`` must not be positive (the plan did not forecast less than
    was taken). Never raises; None without a member library."""
    try:
        lib = _ONECAT.get("lib")
        plan = getattr(lib, "plan", None) if lib is not None else None
        if not plan or "stage" not in plan:
            return None
        dev = torch.device("cuda", torch.cuda.current_device())
        free, total = (int(x) for x in torch.cuda.mem_get_info(dev))
        pf = getattr(getattr(peer, "graph", None), "pf", None)
        pieces_built = pf is not None and float(getattr(getattr(pf, "pfg", None), "pool_mib", 0) or 0) > 0
        not_yet = int(plan["stage"]) + (0 if pieces_built else int(plan["graph_prefill"]))
        # formhp-z2b2-1116: peer headroom rows are planned in the arena's bytes (plan["arena"]) but not BACKED until an expert lands (VmmFields demand commit,
        # formhp_arena_vmm.py ``committed_bytes``): they are "not yet real" like the stage. 0 without headroom / without a VMM arena.
        unc = _uncommitted_headroom_bytes(lib, plan)
        not_yet += unc
        planned_now = int(plan["total"]) - not_yet
        if "free_at_init" in plan:   # review A4: from the free at the member's init (torch's own bytes are already out of it, the resident part too) minus what the plan books after it
            forecast = int(plan["free_at_init"]) - (planned_now - int(plan["resident"]))
        else:
            forecast = total - planned_now
        M = 1 << 20
        rank = int(getattr(getattr(peer, "exchange", None), "rank", -1))
        line = (f"V100-VRAM-BILL rank {rank}: free {free // M} MiB measured vs forecast {forecast // M} MiB (card {total // M} - plan {planned_now // M} = plan total {int(plan['total']) // M} "
                f"- not yet real: stage {int(plan['stage']) // M} + prefill pieces {0 if pieces_built else int(plan['graph_prefill']) // M} + uncommitted headroom {unc // M}); forecast - measured = {(forecast - free) // M:+d} MiB "
                f"({'OK' if forecast - free <= 0 else 'DEFICIT: an allocation the plan did not book'}); decode ladder booked {int(plan['graph_decode']) // M} MiB; forecast from the free at the "
                f"member's init {int(plan.get('free_at_init', -1)) // M} MiB (torch {int(plan.get('torch_at_init', 0)) // M} MiB already out of it)")
        _mp = _ONECAT.get("main_posts_mib")
        if _mp is not None:   # the main plan's non-expert posts for this card against the member's own non-arena bill (stage and unbuilt pieces counted as booked, they are posts too)
            member_non_arena = (int(plan["total"]) - int(plan["arena"]) - int(plan["resident"])) / M
            line += (f"; main plan books {_mp:.0f} MiB of non-expert posts on this card vs the member's own non-arena bill {member_non_arena:.0f} MiB (without resident): main - member = "
                     f"{_mp - member_non_arena:+.0f} MiB ({'OK' if _mp - member_non_arena >= 0 else 'DEFICIT: the main plan books less than the member needs'})")

        logger.info("%s", line)
        return line
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.info("V100-VRAM-BILL not written (%s: %s)", type(exc).__name__, exc)
        return None


def peer_ladder_rungs_for(sa: Any) -> int:
    """formhp-ladder3080b-1110 (B1): how many decode graphs a 3080 peer captures at this launch -- ``len(peer_graph_rows_for)`` at the exchange's decode rows, the very list
    ``construct_for_model_runner`` hands the peers (so the plan books what the capture builds); 0 with ``FLLIPER_FORMHP_PEER_GRAPH=0`` (no graph, nothing to book) or when the
    ladder cannot be formed (named once; the plan then books the gap whole, as before)."""
    try:
        from flliper.srt import formhp_rows
        from flliper.srt.formhp_peer_graph import peer_both_rows, peer_graph_enabled

        if not peer_graph_enabled():
            return 0
        rungs = peer_graph_rows_for(sa, formhp_rows.decode_rows(sa))
        return len(rungs) + len(peer_both_rows(rungs))   # v100-1224: a row count recorded both ways is two recordings
    except Exception as exc:  # noqa: BLE001 -- the plan never stops for it
        logger.warning("FORMHP-PLAN: the 3080 decode graph ladder is not priced (%s: %s): the idle plan gap stays whole", type(exc).__name__, exc)
        return 0


def peer_ladder_line(sa: Any, rows: int, rungs: Sequence[int], rank: int, role: str) -> str:
    """formhp-ladder3080-1110: the ON line of the 3080 peers' ladder (every effect names itself): the one source, the dense zone and the rungs above it. The graph memory of the
    ladder is MEASURED at the capture (``FORMHP-PEERGRAPH-POOL``, formhp_peer_graph)."""
    from flliper.srt import formhp_rows

    top = rungs[-1] if rungs else 0
    return (f"FORMHP-PEER-LADDER ON rank={rank} role={role} seats={formhp_rows._seats(sa)} tokens_per_bs={formhp_rows.tokens_per_bs(sa)} rows={rows} rungs={len(rungs)} "
            f"dense=1..{min(formhp_rows.V100_DENSE_ROWS, top)} above_dense={[r for r in rungs if r > formhp_rows.V100_DENSE_ROWS]} top={top} "
            "(formhp_rows.decode_ladder: the same ladder as the V100 seats and the host; FLLIPER_FORMHP_PEER_GRAPH_ROWS pins a list)")


def _direct_swap_on() -> bool:
    from flliper.srt.layers.moe import formhp_swap_direct as _sd

    return _sd.direct_on()


def _swap_codec_uniform(group: Any, build: Callable[[], Any], label: str = "formhp swap codec vote") -> Tuple[Optional[Any], str]:
    """Plan R1: the swap codec is built from THIS rank's model blocks (Marlin blocks of a 3080); a rank that cannot (a card whose experts are not
    Marlin blocks, a broken layer) used to raise INSIDE the ``try`` that also holds ``open_swap_mailbox``, skipped that collective, and every other rank waited in it until the boot gather
    deadline. Now the build is answered by ONE gather every rank calls: ``(codec, "")`` where all built it, ``(None, why)`` -- the SAME verdict on every rank -- where any did not (the
    caller then runs no mailbox collective on any rank). The local answer changes, never the sequence of collectives."""
    from flliper.srt.layers.moe.formhp_transport import bounded_gather_object

    codec, err, static = None, "", ""
    try:
        codec = build()
    except StaticSeatNoCodec as exc:   # nemochonk-1220 (v100): a static seat needs no codec of its own -- it abstains and takes the host's layout below
        static = str(exc)
    except Exception as exc:  # noqa: BLE001 -- this rank's local answer; it still casts its vote
        err = f"{type(exc).__name__}: {exc}"
    # formhp-einecode LA10 (plan E10): the vote carries the payload size too -- the 3080s read it from their Marlin blocks, a V100 rank from the card profile's declared (hidden,
    # intermediate); the mailbox file is sized by ONE slot stride, so ranks that disagree on the bytes must not open it (the same refusal on every rank, named, before the collective).
    # nemochonk-1220 (v100): and the layout itself (codec_spec), so a static seat can open the mailbox with the host's very codec
    nbytes = getattr(codec, "nbytes", None) if codec is not None else None
    try:   # a stand-in codec (tests, a table without shapes) carries no layout: nothing to adopt, never an error before the collective
        spec = codec_spec(codec) if codec is not None and hasattr(codec, "fields") and hasattr(codec, "shapes") else None
    except Exception:  # noqa: BLE001
        spec = None
    votes = bounded_gather_object(group, (err, int(nbytes) if isinstance(nbytes, int) else -1, spec, static), label)
    bad = [f"rank {r}: {v[0]}" for r, v in enumerate(votes) if v[0]]
    if bad:
        return None, "swap codec unavailable (" + "; ".join(bad) + ")"
    sizes = {r: int(v[1]) for r, v in enumerate(votes) if int(v[1]) >= 0}
    if len(set(sizes.values())) > 1:
        return None, ("swap codec unavailable (the ranks disagree on the swap payload bytes of one expert: "
                      + "; ".join(f"rank {r}: {n} B" for r, n in sorted(sizes.items())) + ")")
    if codec is None and static:
        src = next((v[2] for v in votes if v[2] is not None), None)   # the host's (rank 0 votes first)
        if src is None:
            return None, "swap codec unavailable (no rank built one: every seat is static)"
        codec = codec_of_spec(src)
        logger.warning("FORMHP-SWAP static seat: no swap codec of its own (%s) -- the mailbox layout is the host's (%d B a slot payload); this seat lands and "
                       "prepares nothing, the cascade of the other cards stays on", static[:300], int(codec.nbytes))
    return codec, ""


def install_member_up_fill(mailbox: Any, boot: Any, world: Any) -> List[int]:
    """nemochonk-1220 (v100): the HOST's half of a member's mailbox mode 'ckpt' -- the external peer's ``formhp_v100_host.install_up_fill`` for every V100 MEMBER
    seat of a raw-format checkpoint (``formhp_onecat_tier.member_ckpt_mode``): the member's PREPARE writes the receipt header only, the cascade's read of that UP slot fills the
    payload from the host's own source (``format_up_source``: the checkpoint through the format's Marlin repack). -> the seats it registered. A source the host cannot build
    is named loudly (the planner made the seat a swapping one from the same checkpoint: ``member_swaps_refusal``)."""
    model_dir = str(getattr(getattr(boot, "inputs", None), "model_dir", "") or "")
    try:
        from flliper.srt import formhp_topology as _topo
        from flliper.srt.layers.moe import formhp_onecat_tier as _OT

        if not model_dir or not _OT.member_ckpt_mode(model_dir):
            return []
        members = [int(r) for r in _topo.member_ranks(world)]
    except Exception as exc:  # noqa: BLE001 -- named; no member seat registered
        logger.error("FORMHP-V100-UP member seats: not registered (%s: %s)", type(exc).__name__, exc)
        return []
    if not members:
        return []
    from flliper.srt.layers.moe import formhp_v100_forms as _F
    from flliper.srt.layers.moe import formhp_v100_host as _vh

    sel = _F.select_for_checkpoint(model_dir)
    up = _vh.format_up_source(sel, model_dir)
    if up is None:
        logger.error("FORMHP-V100-UP member seats %s: the host builds no UP source for %s (%s) -- a PREPARE of these seats is NACKed by the cascade",
                     [r - 1 for r in members], sel.format, _vh.raw_up_blocker(sel.format))
        return []
    seats = []
    for r in members:
        _vh.install_up_fill(mailbox, int(r) - 1, up)
        seats.append(int(r) - 1)
    logger.info("FORMHP-V100-UP ON member seats %s (%s, mailbox mode 'ckpt'): PREPARE = release receipt, the host lands from its own source (the checkpoint through the "
                "format's Marlin repack); LAND = the card reads its own checkpoint", seats, sel.format)
    return seats


class StaticSeatNoCodec(Exception):
    """nemochonk-1220 (v100, boot 20.12.2026: "FORMHP-SWAP mailbox unavailable ... profile sm70 builds the swap codec for the nvfp4 expert format only, this boot's
    format is 'grouped' ...: the cascade is OFF for this boot" on EVERY rank): this rank holds a STATIC seat (:func:`join_static_seats`: it takes no swaps) and its card cannot
    build the swap codec of this boot's expert format -- it needs none. :func:`_swap_codec_uniform` counts it as an abstention (not an error) and hands the rank the host's codec
    for the mailbox layout; the cascade of the cards that do swap stays on."""


def codec_spec(codec: Any) -> Dict[str, Any]:
    """nemochonk-1220 (v100): a picklable layout of a swap codec -- ``{"plain": {field: (shape, dtype)}}`` or, for a per-layer table, ``{"layers": {layer: {...}}}`` (field order kept)."""
    def plain(c: Any) -> Dict[str, Tuple[Tuple[int, ...], str]]:
        return {f: (tuple(int(d) for d in c.shapes[f][0]), str(c.shapes[f][1]).replace("torch.", "")) for f in c.fields}

    by_layer = getattr(codec, "_by_layer", None) or {}
    if by_layer:
        return {"layers": {int(l): plain(c) for l, c in by_layer.items()}}
    return {"plain": plain(codec)}


def codec_of_spec(spec: Mapping[str, Any]) -> Any:
    """nemochonk-1220 (v100): the swap codec of :func:`codec_spec` -- byte for byte the codec it was read from (same fields, order, shapes, dtypes: the same ``describe()``)."""
    from flliper.srt.layers.moe import formhp_swap_cascade as _scx

    def shapes(d: Mapping[str, Any]) -> Dict[str, Tuple[Tuple[int, ...], Any]]:
        return {f: (tuple(int(x) for x in sh), getattr(torch, str(dt))) for f, (sh, dt) in d.items()}

    if "layers" in spec:
        return _scx.MarlinPayloadCodec.from_layer_shapes({int(l): shapes(d) for l, d in spec["layers"].items()})
    return _scx.MarlinPayloadCodec(shapes(spec["plain"]))


def _swap_codec_of_blocks(blocks: Sequence[Tuple[int, Any]], rank: Optional[int] = None, model_dir: str = "") -> Any:
    """formhp-einecode LA10 (plan E10): the swap payload codec of THIS rank. A Marlin card (3080 / 5090): ``MarlinPayloadCodec.from_blocks`` over the module's own arena blocks, exactly as before.
    A card whose profile has its own expert library (kernel_lib 1cat, the V100): the profile's :meth:`~flliper.srt.formhp_card_profile.CardProfile.swap_codec` -- the module has no Marlin
    fields to read. ``_swap_codec_uniform`` then casts the group's one vote over the answer."""
    from flliper.srt import formhp_expert_format as _efx
    from flliper.srt.layers.moe import formhp_swap_cascade as _scx

    prof = process_profile()
    if prof is not None and prof.kernel_lib != "sglang":
        try:
            codec = prof.swap_codec(blocks, str(getattr(_efx.current(), "name", "nvfp4")))
        except ValueError as exc:
            # nemochonk-1220 (v100): a card that cannot build this format's codec needs none when its seat is STATIC (no swaps) or swaps in mailbox mode 'ckpt' (a raw
            # format: LAND reads its own checkpoint, the host fills the UP payloads) -- it abstains (StaticSeatNoCodec) and opens the mailbox with the host's layout.
            # Rank and checkpoint: given, else this process's boot (the call stays ``_swap_codec_of_blocks(blocks)``)
            if rank is None or not model_dir:
                try:
                    got = get_process_boot()
                    if got is not None:
                        from flliper.srt import formhp_topology as _topo_s

                        if rank is None:
                            rank = int(_topo_s.rank_of_role(got[1]))
                        if not model_dir:
                            model_dir = str(getattr(getattr(got[0], "inputs", None), "model_dir", "") or "")
                except Exception:  # noqa: BLE001 -- unknown: the refusal stays an error, as before
                    pass
            if rank is not None and int(rank) >= 1 and (int(rank) - 1) in _JOIN_STATIC:
                raise StaticSeatNoCodec(f"rank {int(rank)} seat {int(rank) - 1} is static ({_JOIN_STATIC[int(rank) - 1][:160]}): {exc}") from exc
            if model_dir:
                from flliper.srt.layers.moe import formhp_onecat_tier as _OTc

                if _OTc.member_ckpt_mode(model_dir):
                    raise StaticSeatNoCodec(f"rank {rank} swaps in mailbox mode 'ckpt' (a raw-format member: LAND reads its checkpoint, the host fills the UP payloads): "
                                            f"{exc}") from exc
            raise
        if codec is not None:
            return codec
    return _scx.MarlinPayloadCodec.from_blocks({int(l): nl.MarlinExpertBlock.from_layer(m.experts) for l, m in blocks})


def construct_for_model_runner(model_runner) -> Optional[RankParts]:
    """Once, at the FIRST forward (``ModelRunner._run_formhp_construct``): build and install this rank's runtime.
    Host: HostRuntime (+ CPU tier from the checkpoint, door poller thread, cold-wave hook, lockstep swaps) and the
    host-tier marks of WP16; peers: PeerRuntime. The boot agreement is the one collective. No-op unless ``--formhp``."""
    if not fw.formhp_active() or getattr(model_runner, "is_draft_worker", False):
        return None
    got = get_process_boot()
    if got is None:
        raise FormhpConstructError("construct_for_model_runner ran before formhp_prepare_process")
    boot, role = got
    from flliper.srt.distributed import get_tp_group
    from flliper.srt.form_a_worker_forward import form_a_moe_blocks
    from flliper.srt.layers.moe.formhp_transport import GroupRendezvous, bounded_gather_object, select_exchange_link

    group = get_tp_group()
    inner = getattr(model_runner.model, "model", model_runner.model)
    log_load_ledger(model_runner, boot, role, inner)
    try:  # formhp-gatheroob-1107: every rank -- a gather index outside its source is named on the host before the launch (eager only)
        from flliper.srt import formhp_gather_guard as _fgg

        _fgg.install()
    except Exception as _e:  # noqa: BLE001 -- an instrument never breaks the construction
        logger.warning("FORMHP-GATHERGUARD install failed: %s: %s", type(_e).__name__, _e)
    if role == "host":
        try:  # formhp-pfdense-1027: FORMHP-PFDENSE (the host's prefill dense layers per sub-step, sampled)
            from flliper.srt import formhp_pfdense as _pfd

            _pfd.install(inner)
        except Exception as _e:  # noqa: BLE001 -- an instrument never breaks the construction
            logger.warning("FORMHP-PFDENSE install failed: %s: %s", type(_e).__name__, _e)
    # formhp-bs6-1026: rows per window from the launch (6 seats x verify width), one FORMHP-ROWS line per rank
    from flliper.srt import formhp_rows
    from flliper.srt.runtime_context import get_server_args

    _sa = get_server_args()
    xkw = exchange_kw_for(_sa)
    _rows = int(xkw["max_decode_rows"])
    _peer_rows = peer_graph_rows_for(_sa, _rows)
    formhp_rows.note_rungs(_peer_rows)                          # (a pass of a few rows is filled up to the next of them, and priced as it)
    formhp_rows.note_pass_above(formhp_rows.pass_above(_sa))
    logger.info("%s rank=%d role=%s peer_graph_rows=%s", formhp_rows.rows_line(_sa, _rows, formhp_rows.decode_buckets(_sa, _rows)),
                model_runner.tp_rank, role, ",".join(map(str, _peer_rows)))
    # formhp-ladder3080b-1110 (N1): the FORMHP-PEER-LADDER ON line is written after the construction, only by a rank whose peer graph is ACTIVE (see peer_ladder_on_line_for)
    blocks = form_a_moe_blocks(inner)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda", int(model_runner.gpu_id)) if use_cuda else None
    # The exchange link (WP11c): host-staged shared windows always, host -> peer upgraded to the barlink BAR1
    # landing zones of the 3080s when they open and pass their byte check. Peer -> host cannot WRITE (the 5090 has no static
    # BAR1 window); formhp-pfbal-1026 R1: the 5090 READS a 3080's prefill partial out of that 3080's region instead (byte-checked,
    # to_host=bar1, FLLIPER_FORMHP_TO_HOST_PULL). A group decision, one FORMHP-TRANSPORT line; never refuses for a missing barlink.
    # formhp-push-1026 (formb64 fix): the swap UP landing zone is a TAIL of the one host-owned exchange region (each 3080 maps
    # one 5090 dma-buf, not two) -- its size is asked for here, before the region is opened
    up_extra = 0
    try:
        from flliper.srt.formhp_plan import SWAP_BAR1_SLOTS as _SLOTS
        from flliper.srt.layers.moe import formhp_swap_cascade as _sc0

        _cs0 = _sc0.CascadeSettings.from_env()
        from flliper.srt.layers.moe import formhp_swap_direct as _sd0

        if _cs0.enabled and _cs0.p2p and use_cuda and not _sd0.direct_on():  # formhp-p2pdirect-1028: no UP zone needed
            _codec0 = _swap_codec_of_blocks(blocks)   # formhp-einecode LA10: the card profile's codec where the module has no Marlin fields (a V100 member)
            up_extra = _sc0.SwapBar1Lanes.up_zone_bytes(_codec0, _SLOTS)
    except Exception as exc:  # noqa: BLE001 -- the same on every rank (same model, same env); named, the zone then stays off
        logger.warning("FORMHP-SWAP up zone not reserved in the host-owned region (%s: %s): swap UP keeps the BAR1 read",
                       type(exc).__name__, exc)
        up_extra = 0
    # formhp-collect-1029 FORMHP-XCHG-RING: the region is sized by the SAME geometry the exchange is built with below
    # (construct_rank: prefill / decode partial bytes of this rank kind) -- with wire-precision slots the window depends on them
    _xgeo = exchange_geometry(boot, prefill_partial_bytes=prefill_partial_bytes(use_cuda),
                              decode_partial_bytes=decode_partial_bytes(use_cuda), **xkw)
    # formhp-chunkbudget-1110 (S3-Auflage): the HARD, named boot check, computed on the BUILT geometry -- the numbers the exchange
    # really rides (prefill_sub_chunk_rows, the buffer_depth AFTER the ring self-test's possible fallback, max_uses_per_window),
    # not the field defaults. A mixed-chunk pass rides its running decode lines in the SAME pass, so extra_rows counts into the
    # chunk count. Every rank refuses with the SAME numbers (rank-independent), right here -- before the ring line, the link vote
    # and Rendezvous bind anything. Chunking off (None / <= 0): no abort, one named note on the host rank instead.
    _cps = getattr(_sa, "chunked_prefill_size", None)
    if _cps is None or int(_cps) <= 0:
        if model_runner.tp_rank == 0:
            logger.warning("FORMHP-WINDOW-BUDGET %s", formhp_rows.chunk_budget_unbounded_note(
                _xgeo.prefill_sub_chunk_rows, _xgeo.buffer_depth, _xgeo.max_uses_per_window))
    else:
        _mixed = int(_xgeo.max_decode_rows) if bool(getattr(_sa, "enable_mixed_chunk", False)) else 0
        _budget = formhp_rows.chunk_budget_violation(
            _cps, _xgeo.prefill_sub_chunk_rows, _xgeo.buffer_depth, _xgeo.max_uses_per_window, extra_rows=_mixed)
        if _budget is not None:
            raise FormhpConstructError(f"FORMHP-WINDOW-BUDGET: {_budget} -- lower --chunked-prefill-size")
    if model_runner.tp_rank == 0:
        logger.info("%s", xchg_ring_line(_xgeo))
    # formhp-einecode LA10 (plan E11/E12): with V100 WORLD MEMBERS the BAR1-over-dma-buf routes go to the BAR1 peers only (the 3080s), the members ride the host-staged windows;
    # without members nothing is passed and the call is exactly what it was
    from flliper.srt import formhp_topology as _topo_l

    _members_l = _topo_l.member_ranks(_topo_l.world_of(group))
    _link_kw = {"peers": _topo_l.bar1_peer_ranks(_topo_l.world_of(group)), "members": _members_l} if _members_l else {}
    if _members_l and _link_kw["peers"]:
        # qwen-uebertrag-1223 (q16): the 3080s write their answers straight into the 5090 although the V100 members cannot: the start of the host's window up to the end of their slots, as a
        # region in the host card (booked in the plan since push existed: "exchange region (host: push inbox)")
        # v100-direkt-1228: ... of all seats, where the V100s compute card to card too
        from flliper.srt.layers.moe import formhp_member_windows as _mw

        _link_kw["member_windows"] = _mw.on()
        _link_kw["member_bytes"] = max(_xgeo.window_bytes_of(m) for m in _members_l)
        _link_kw["near_bytes"] = int(_xgeo.host_part_slot(max(_xgeo.seat_of(p) for p in (*_link_kw["peers"], *(_members_l if _mw.on() else ()))) + 1, 0))
    link = select_exchange_link(
        GroupRendezvous(group, "formhp transport vote"), _xgeo.window_bytes, group=group,
        device=device, up_extra_bytes=up_extra, own_bytes={int(p): int(_xgeo.window_bytes_of(p)) for p in _xgeo.peers}, **_link_kw)
    _cuda_checkpoint('construct: after select_exchange_link', device)
    # formhp-pf2b-runner-1108 REAL_RUNNER step 3: the PF2b stage regions (req / part / hand / kv / state / credit), COLLECTIVE once at boot,
    # sized by the capacity plan (formhp_pf2b_boot); default ON (FLLIPER_FORMHP_PF2B_REGIONS). Never raises: a failure is one FORMHP-PF2B-REGIONS
    # line and PF2b stays off (every episode runs today's path).
    if use_cuda:
        try:
            from flliper.srt import formhp_pf2b_boot as _pf2bboot

            _pf2bboot.register_model(model_runner)   # R3-2: the V100 offer's DFLASH capture ids / rope theta (the V100 join comes later)
            _pf2bboot.boot_open(group, device, _xgeo, rank=int(model_runner.tp_rank), tp_world=int(getattr(group, "world_size", 3)),
                                host_rank=int(_xgeo.host_rank), peer_cards=_peer_cards(len(_xgeo.peers)))
        except Exception as _e:  # noqa: BLE001 -- the stage regions never break the boot
            logger.warning("FORMHP-PF2B-REGIONS boot hook failed on rank %s: %s: %s -- PF2b stays off", model_runner.tp_rank,
                           type(_e).__name__, _e)
        _cuda_checkpoint('construct: after the PF2b regions', device)
    # formhp-swaps-1026: the online cascade's shared mailbox (one boot-time collective, uniform verdict; default ON,
    # FLLIPER_FORMHP_SWAPS=0 turns it off). Without it the placement stays the boot placement for the whole run.
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    cascade = sc.CascadeSettings.from_env()
    mailbox = None
    from flliper.srt import formhp_topology as _topo

    _world = _topo.world_of(group)   # formhp-npeer-1104: the TP group's ranks (3 = host + two peers, as the literals said)
    if cascade.enabled:
        try:
            # formhp-generic-1031: every layer's arena -- a checkpoint with per-layer formats (GGUF) gets a table codec
            codec, _why_codec = _swap_codec_uniform(
                group, lambda: _swap_codec_of_blocks(blocks))
            if codec is None:
                raise FormhpConstructError(_why_codec)   # the same on every rank, BEFORE open_swap_mailbox: the except below logs it and no rank waits in that collective
            # formhp-v100-1106 S7: one mailbox seat per partner (an external V100 too); with an external partner that takes swaps
            # the file stays for its process (the handshake's 'swap' section names it). The v2 pair: 2 seats, unlinked, as before.
            _mb_seats = len(_xgeo.peers)
            _mb_ext = external_swap_seats(_peer_cards(_mb_seats))
            slots, slots_src = sc.mailbox_slots(codec, cascade.slots_per_peer, n_seats=_mb_seats)  # from the plan ledger
            cascade = dataclasses.replace(cascade, slots_per_peer=slots)
            logger.info("FORMHP-SWAP mailbox slots_per_peer=%d (%s) seats=%d external_swap_seats=%s", slots, slots_src, _mb_seats,
                        sorted(_mb_ext))
            mailbox, why = sc.open_swap_mailbox(GroupRendezvous(group, "formhp swap mailbox"), codec, slots, n_seats=_mb_seats,
                                                keep_file=bool(_mb_ext))
        except Exception as exc:  # noqa: BLE001 -- every rank raises the same way on the same model; logged by name
            mailbox, why = None, f"{type(exc).__name__}: {exc}"
        if mailbox is not None and role == "host":
            install_member_up_fill(mailbox, boot, _world)   # nemochonk-1220 (v100): a raw-format member swaps in mailbox mode 'ckpt' -- the host fills its UP payloads
        if mailbox is None:
            no_fixed_v100([int(r) - 1 for r in _topo.member_ranks(_world)], f"the mailbox of the exchange could not be opened: {why}")      # (one verdict on every rank)
            logger.warning("FORMHP-SWAP mailbox unavailable on rank %d (%s): the cascade is OFF for this boot",
                           model_runner.tp_rank, why)
        elif cascade.p2p and use_cuda and _direct_swap_on():
            # formhp-p2pdirect-1028: host <-> 3080 moves straight into the 3080's expert slots -- the 3080s move their arena into
            # exportable allocations, the 5090 maps them through each 3080's BAR1 (collective, uniform verdict; a failure keeps
            # those moves in the mailbox, by name -- the slot region is not booked in this mode)
            from flliper.srt.layers.moe import formhp_swap_direct as _sd

            dlanes, why_d = None, "no gloo cpu_group on the TP group"
            try:
                if getattr(group, "cpu_group", None) is not None:
                    hb = ({i: nl.MarlinExpertBlock.from_layer(mlp.experts) for i, (_lid, mlp) in enumerate(blocks)}
                          if role == "host" else None)
                    dlanes, why_d = _sd.open_swap_direct(
                        getattr(group, "cpu_group", None), device, rank=int(model_runner.tp_rank), peers=_topo.bar1_peer_ranks(_world),
                        host_rank=_topo.HOST_RANK, world=_world, moe_blocks=blocks, host_blocks=hb, group_name=getattr(group, "unique_name", ""))
                    hb = None
            except Exception as exc:  # noqa: BLE001 -- the opener votes; an exception here is local and named
                dlanes, why_d = None, f"{type(exc).__name__}: {exc}"
            _open_card_paths(group, device, dlanes, blocks, _world, int(model_runner.tp_rank), boot)
            if dlanes is not None:
                mailbox.bar = dlanes
                if role != "host":
                    # formhp-pf2b-xput-1123: this 3080 executes a ROWS XPUT (its rows into the other 3080's rows over BAR1) -- registered when the boot probe
                    # proved the pair path (lanes.peer_seats); without it every XPUT is NACKed by name and the host uses the form ring as before
                    try:
                        from flliper.srt import formhp_peer_rows as _prx

                        # formhp-pf2b-epbuf-1123 (70): a 3080 seat executes the episode buffer's runs too (its own link) -- registered on every seat;
                        # the runs to ANOTHER card are refused by name inside while lanes.peer_seats is empty
                        _is_seat = int(model_runner.tp_rank) in [int(x) for x in _topo.bar1_peer_ranks(_world)]
                        from flliper.srt import formhp_pf2b_epbuf as _epb

                        _prx.register_xput(_sd.peer_xput(dlanes, blocks) if _is_seat else None, end=(_epb.peer_drop if _is_seat else None))
                        logger.info("FORMHP-PEER-ROWS rank %d: XPUT executor %s (peer seats %s%s)", model_runner.tp_rank,
                                    "registered" if _is_seat else "NOT registered", dlanes.peer_seats,
                                    f"; {dlanes.peer_why}" if dlanes.peer_why else "")
                    except Exception as exc:  # noqa: BLE001 -- an addition: its failure is named, the lanes stand
                        logger.warning("FORMHP-PEER-ROWS rank %d: the XPUT executor could not be registered (%s: %s)", model_runner.tp_rank,
                                       type(exc).__name__, exc)
                logger.info("FORMHP-SWAP p2p=bar1_direct on rank %d: host <-> 3080 moves straight into the 3080's expert slots "
                            "over BAR1 (no slot region, no LAND copy, no PREPARE copy-out); the mailbox keeps the CPU moves and "
                            "the checksum fallback (FLLIPER_FORMHP_SWAP_P2P_DIRECT)", model_runner.tp_rank)
            else:
                logger.warning("FORMHP-SWAP p2p=off on rank %d (direct: %s): host <-> 3080 moves stay in the host mailbox",
                               model_runner.tp_rank, why_d)
        elif cascade.p2p and use_cuda:
            # formhp-p2p-1026: host <-> 3080 moves card to card over barlink BAR1 (collective, uniform verdict; a failure
            # keeps those moves in the mailbox, by name)
            from flliper.srt.formhp_plan import SWAP_BAR1_SLOTS

            lanes, why_p2p = None, "no gloo cpu_group on the TP group"
            n_bar, why_n = SWAP_BAR1_SLOTS, "booked"
            try:
                if getattr(group, "cpu_group", None) is not None:  # the same fact on every rank: all open or none
                    # formhp-p2pslots-1028: the 3080 region's slot count from the 3080s' measured free VRAM (collective,
                    # uniform); the 5090's UP zone keeps its booked SWAP_BAR1_SLOTS (up_slots), the rest is read over BAR1
                    n_bar, why_n = sc.bar1_slots_for_group(getattr(group, "cpu_group", None), device,
                                                           rank=int(model_runner.tp_rank), peers=_topo.bar1_peer_ranks(_world), world=_world,
                                                           slot_bytes=sc.SwapBar1Lanes.bytes_needed(mailbox.codec, 1, 0) // 2)
                    lanes, why_p2p = sc.open_swap_bar1(
                        getattr(group, "cpu_group", None), device, mailbox.codec, n_bar,
                        rank=int(model_runner.tp_rank), peers=_topo.bar1_peer_ranks(_world), host_rank=_topo.HOST_RANK, world=_world,
                        group_name=getattr(group, "unique_name", ""),
                        up_region=getattr(link, "up_region", None), up_offset=int(getattr(link, "up_extra_offset", 0)),
                        up_slots=SWAP_BAR1_SLOTS)
            except Exception as exc:  # noqa: BLE001 -- the opener votes; an exception here is local and named
                lanes, why_p2p = None, f"{type(exc).__name__}: {exc}"
            if lanes is not None:
                mailbox.bar = lanes
                # formhp-p2pslots-1028: the job's host <-> peer pairs are bounded by the region's slots (admission reads
                # bar.slots); the 5090 / 3080 base share per job follows them so it is not the binding limit
                if 2 * int(lanes.slots) > int(cascade.adapt_swaps):
                    cascade = dataclasses.replace(cascade, adapt_swaps=2 * int(lanes.slots))
                logger.info("FORMHP-SWAP p2p=bar1 on rank %d: host <-> 3080 moves card to card over barlink BAR1 "
                            "(region formhp-swap, %d DOWN + %d UP slots per 3080, %.1f MiB; 5090 UP zone %d slots per "
                            "3080, the rest read over BAR1; slots: %s; adapt_swaps=%d); the mailbox keeps the CPU "
                            "moves; up_path=%s%s", model_runner.tp_rank, lanes.slots, lanes.slots,
                            sc.SwapBar1Lanes.bytes_needed(mailbox.codec, lanes.slots) / 2**20,
                            int(getattr(lanes, "up_slots", lanes.slots)), why_n, int(cascade.adapt_swaps),
                            "push_bar1_write" if lanes.push_up else "pull_bar1_read",
                            f" (push: {lanes.up_why})" if getattr(lanes, "up_why", "") else "")
            else:
                logger.warning("FORMHP-SWAP p2p=off on rank %d (%s): host <-> 3080 moves stay in the host mailbox",
                               model_runner.tp_rank, why_p2p)
    _cuda_checkpoint("construct: after the swap mailbox + open_swap_bar1 + attach_shared_up", device)
    cpu_arenas = None
    from flliper.srt import formhp_kv_elastic as _fke

    elastic = role == "host" and use_cuda and _fke.armed()
    _onecat_rank = bool(use_cuda and process_profile() is not None and process_profile().kernel_lib != "sglang")   # formhp-einecode LA11: a 1cat rank has no born Marlin arena / scratch / zero-copy share
    if role != "host" and use_cuda and not _onecat_rank:
        # formhp-vramhaus-1108 S5b-P: a 3080's born expert arena (one exportable allocation per layer, BAR1-bound into the 5090) -- its field tails can be
        # lent to this peer's stage pool by an acked ROWS record after PF2b's place swap emptied them (formhp_peer_rows; never unmapped). Never raises.
        try:
            from flliper.srt import formhp_peer_rows as _fpr

            _fpr.register_born(blocks, TIER_OF_ROLE[role])
        except Exception as _e:  # noqa: BLE001 -- the rows stay unlendable (every ROWS of this tier is refused, named)
            logger.warning("FORMHP-PEER-ROWS register failed on %s: %s: %s", role, type(_e).__name__, _e)
    lazy = elastic and _fke.lazy_reserve()  # formhp-kvdb-1026: reserve rows instead of standby copies (host RAM rule)
    standby: Dict[int, Dict[int, int]] = {}
    arena = None
    lend_arena = None   # nemochonk-1221 (k48 S2): the arena-only lattice of the lend rows (the Mistral host: no K/V ladder)
    _pin_rep = None   # nemochonk-1219 (e27): the boot decision on the RESERVE rows' pin (host)
    if role == "host":
        from flliper.srt.layers.moe import formhp_cpu_store as _fcs

        def _serial():
            ca = build_cpu_arenas(CheckpointExpertSource(boot.inputs.model_dir), boot.tables)
            sb = _fke.append_standby_rows(ca, CheckpointExpertSource(boot.inputs.model_dir), boot.tables) if elastic and not lazy else {}
            return ca, sb

        # formhp-swapbw-1026 FORMHP-CPU-PLACE: the background build (store reads + the packed difference, in parallel,
        # straight into the arenas; standby rows filled once) is joined here; a failure takes the serial path by name
        cpu_arenas, standby = _fcs.take(boot, standby=elastic and not lazy, fallback=_serial)
        # 07.11. (230v5j host construction failed): the copy rows must NOT reuse the name ``_rows`` -- that is the decode window's row
        # count (int, line ``_rows = int(xkw["max_decode_rows"])``) passed below as ``door_rows``; the dict reached the door as max_rows
        _res, _copy_rows, _first = place_reserve_and_copies(cpu_arenas, boot.tables, boot.prefill_cpu_copies,
                                                            lambda: CheckpointExpertSource(boot.inputs.model_dir), lazy=lazy)
        if lazy:
            standby = _res
            # nemochonk-1219 (e27): the RESERVE rows the host RAM holds are page-locked inside the shared cold file -- decided and
            # booked HERE, before open_cold_share lays the file out (the 3080s bake its addresses into their zero-copy windows)
            _pin_rep = _reserve_pin_boot(cpu_arenas, str(boot.inputs.model_dir or ""))
        if boot.prefill_cpu_copies:
            boot.prefill_copy_rows = _copy_rows
            logger.info("FORMHP-PLAN prefill copies: %d CPU rows over %d layers (prefill windows only; decode: the x4 V100) -- %s",
                        sum(len(v) for v in boot.prefill_copy_rows.values()), len(boot.prefill_copy_rows),
                        "the LEADING rows (empty CPU tier): in the shared cold file, the peers' cold stream takes its share; the "
                        "RESERVE rows behind them" if _first else "behind every other row (host-only)")
        if elastic:
            # formhp-bs6-1026 FORMHP-KVELASTIC: standby CPU copies of the host experts + the host arena re-mapped IN PLACE onto a
            # row lattice of the memory saver (both before the arenas / the door / the graphs take any address)
            arena = _fke.ArenaRows.relattice(_fke.host_blocks(blocks))
        elif use_cuda and any(int(getattr(_m, "_formhp_va_rows", 0) or 0) > 0 for _o, _m in _fke.host_blocks(blocks)):
            # nemochonk-1221 (k48 S2): the host's tier modules were born with VA headroom WITHOUT the K/V ladder (the lend
            # rows, formhp_va_head.rows_for): the same in-place row lattice, built here at the same point, owned by formhp_lend_rows
            from flliper.srt import formhp_lend_vmm as _flv_c

            lend_arena = _flv_c.arena() or _fke.ArenaRows.relattice(_fke.host_blocks(blocks))   # k48 way B: the VMM arena is the lattice itself
    # formhp-peercold-1026: ONE shared file holds the CPU tier's arena (the host places into it) + the cold-split board; every rank
    # maps and pins it, so each 3080 streams its share of a prefill window's cold experts over its own link. Collective, uniform.
    peer_share = None
    from flliper.srt.layers.moe import formhp_peer_cold as _fpc

    if _fpc.peer_cold_enabled():
        try:
            # the host pins its share per layer through the cold stream (pin_cold_arenas); a peer pins the whole mapping here
            _prof = process_profile()
            from flliper.srt.layers.moe import formhp_later_rows as _flr

            peer_share, why = _fpc.open_cold_share(GroupRendezvous(group, "formhp peer cold"), cpu_arenas,
                                                   pin=use_cuda and _fpc.pins_share(role, _prof is None or bool(_prof.experts_via_model_loader())),
                                                   later=lambda: _flr.at_start(boot.tables, cpu_arenas, str(boot.inputs.model_dir or "")))
        except Exception as exc:  # noqa: BLE001 -- every rank raises the same way; logged by name
            peer_share, why = None, f"{type(exc).__name__}: {exc}"
        if peer_share is not None and role != "host":
            from flliper.srt import formhp_card_orders as _fco

            _do, _between = _flr.hands(peer_share)
            if _fco.serve(peer_share, model_runner.tp_rank, _do, device, _between) is not None:
                from flliper.srt import formhp_cards as _fcards

                _fcards.at_card(device)
        elif peer_share is not None and peer_share.layout.get("later"):
            from flliper.srt import formhp_cards as _fcards  # noqa: F401 -- (loaded: the scheduler's loop attaches it at its first turn)
        if peer_share is None:
            logger.warning("%s off on rank %d (%s): the host card streams every cold expert", _fpc.MARK, model_runner.tp_rank, why)
        elif role == "host" and cpu_arenas:
            # formhp-prefill3-1026: the boot store placed the CPU tier into PRIVATE mappings (formhp-swapbw-1026), which left the
            # shared file empty and the board inactive (formb31: 11066 outside). Move them into the file NOW -- before the door, the
            # cold stream and the graphs take any address -- so the 3080s stream their cold share out of the same bytes and the
            # host RAM holds one copy, not the private one plus the peers' pinned empty file.
            try:
                rel = _fpc.relocate_into_share(peer_share, cpu_arenas, threads=_relocate_threads())
                logger.info("%s arena relocated into the shared file: layers=%d experts=%d gib=%.2f s=%.1f gbps=%.1f "
                            "kept_private=%d private_maps_closed=%d still_open=%d row_shapes=%d off_plan=%d backing=%s pinned_reserve=%d (one copy "
                            "of the CPU tier for the door, the host's cold stream and both 3080s; pinned_reserve = empty RESERVE rows of the boot "
                            "pin among the experts, nemochonk-1219 e27)", _fpc.MARK, rel["layers"], rel["experts"],
                            rel["bytes"] / 2**30, rel["s"], (rel["bytes"] / 1e9) / rel["s"] if rel["s"] > 0 else 0.0,
                            rel["kept_private"], rel["closed"], rel["open"], rel.get("row_shapes", 0), rel.get("off_plan", 0),
                            getattr(peer_share, "backing", "?"), rel.get("pinned_reserve", 0))
            except Exception as exc:  # noqa: BLE001 -- named: the rows stay private, publish counts them outside
                logger.error("%s arena relocation FAILED (%s: %s): the CPU tier stays in private mappings, the 3080s take no "
                             "cold expert", _fpc.MARK, type(exc).__name__, exc)
    if role == "host" and cpu_arenas:
        from flliper.srt.layers.moe import formhp_cpu_store as _fcs_d

        _n_def = _fcs_d.fill_deferred(cpu_arenas, threads=_relocate_threads())
        if _n_def:
            logger.info("FORMHP-CPU-PLACE %d rows found no place in the shared cold file: read into their private one", _n_def)
    if role == "host" and _pin_rep is not None:
        # nemochonk-1219 (e27): rows that did not land in the file stay lazy (booked back), the probe row for the self-tests, the boot line
        _reserve_pin_landed(cpu_arenas, _pin_rep, boot.tables, lambda: CheckpointExpertSource(boot.inputs.model_dir))
    if peer_share is not None:
        _share_zc_probe(GroupRendezvous(group, "formhp zc probe"), peer_share, cpu_arenas, role)
    # formhp-vramboss-s4d-1109 D0b (7xa: "FORMHP-PEERCOLD off ... the CPU tier holds no shared row", the 3080 households "frei=0 (-, alt)" the whole boot): the peers' VRAM
    # figures (formhp_peer_vram) live on the cold share's board, so a boot WITHOUT a cold share never published them and neither the Hauptverteiler's 3080 accounts
    # nor the chunk fit's peer width saw a free byte. The verdict above is uniform on every rank, so this collective runs on every rank or on none: a board-only share
    # (no region, inactive, nothing pinned) carries the figures instead. Switch FLLIPER_FORMHP_PEER_VRAM_BOARD (default ON).
    vram_board = None
    if peer_share is None and _fpc.vram_board_enabled():
        try:
            vram_board, _why_vb = _fpc.open_cold_share(GroupRendezvous(group, "formhp peer vram"), None, pin=False, board_only=True)
        except Exception as exc:  # noqa: BLE001 -- every rank raises the same way; named
            vram_board, _why_vb = None, f"{type(exc).__name__}: {exc}"
        if vram_board is None:
            logger.warning("FORMHP-PEERVRAM-BOARD off on rank %d (%s): no peer VRAM figure reaches the host (the 3080 accounts stay unmeasured)", model_runner.tp_rank, _why_vb)
        else:
            logger.info("FORMHP-PEERVRAM-BOARD on rank %d: no cold share on this boot -> a board-only share (%.2f MiB, backing=%s) carries the peers' free / trimmable / price "
                        "figures to the host (formhp_peer_vram; FLLIPER_FORMHP_PEER_VRAM_BOARD=0 = none)", model_runner.tp_rank, vram_board.size / 2**20,
                        getattr(vram_board, "backing", "?"))
    _cuda_checkpoint("construct: after open_cold_share (cudaHostRegister of the shared cold file on the 3080s)", device)
    from flliper.srt.layers.moe import formhp_cpu_tier as _fct

    _fct.set_arena_source(peer_share if role == "host" else None)
    _cuda_checkpoint("construct: before construct_rank (after mailbox, swap lanes, cold share pin)", device)

    # formhp-zc3-1027: the same shared board on every rank -- the host's ZcHost writes owners / scales / the round ring, each 3080's
    # PeerZc reads them (None: the 5090 computes the GPU share alone)
    from flliper.srt.layers.moe import formhp_zc as _fzc

    _fzc.set_share(peer_share)
    if role == "host" and use_cuda:
        # formhp-schedcore-1104 (H4): scheduler-main's own WHOLE core, claimed BEFORE construct_rank builds the CPU tier / door poller /
        # predictors (they place around it) and before the peers read the published reservation; pinned + RT at pin_main_thread below
        try:
            from flliper.srt import formhp_sched_core as _fsc

            _fsc.claim("scheduler-main")
        except Exception:  # noqa: BLE001 -- a placement never breaks the construction (claim names its own fallback)
            logger.warning("FORMHP-SCHED-CORE claim raised: the old placement holds", exc_info=True)
    # formhp-v100-1106 EARLY JOIN: with external partners the detach board opens HERE (collective, every TP rank), so the host can
    # write the V100 handshakes inside construct_rank and have every V100 SERVING before its graph attach (formhp_detach takes this
    # board; without external partners nothing happens here and the board opens in the detach as before)
    _ext_join = None
    if _topo.external_peers():
        from flliper.srt import formhp_detach as _fdt
        from flliper.srt.environ import envs as _envs_x

        if not bool(_envs_x.FLLIPER_FORMHP_PEER_DETACH.get()):
            raise FormhpConstructError(f"FORMHP-V100-JOIN: {_topo.external_peers()} external partner(s) join through the detach board; "
                                       "FLLIPER_FORMHP_PEER_DETACH=0 has none")
        _early_board = _fdt.open_early_board(GroupRendezvous(group, "formhp detach board (external partners)"), _world,
                                             external=_topo.external_peers())
        if role == "host":
            from flliper.srt.layers.moe import formhp_v100_host as _vh
            import functools as _functools

            _ext_join = _functools.partial(_vh.begin_early_join, _early_board, boot=boot, server_args=_sa)
    from flliper.srt.layers.moe import formhp_rows_check as _frk

    _frk.at_start(boot.tables, TIER_OF_ROLE[role], str(boot.inputs.model_dir or ""), lib=_ONECAT.get("lib"), device=device, cpu=cpu_arenas if role == "host" else None,
                  blocks=None if _ONECAT.get("lib") is not None else lambda: {i: nl.MarlinExpertBlock.from_layer(m.experts) for i, (_l, m) in enumerate(blocks)})
    try:
        parts = construct_rank(
            role, boot, blocks, use_cuda=use_cuda, cpu_arenas=cpu_arenas,
            # formhp-v-1025: the captured host window (FLLIPER_FORMHP_GRAPH, default on); formhp-v2-1026: only where the host forward is
            # collective-free (host-only heads, formhp-u) -- the same named verdict the runner seam asks (formhp_host_graph_blocker)
            graph=use_cuda and fw.formhp_host_graph_blocker(False) is None,
            make_transport=link.make, **xkw, door_rows=_rows, peer_graph_rows=_peer_rows, peer_windows=peer_windows_for(_sa),
            gather=lambda d: bounded_gather_object(group, d, "formhp construct agreement"),
            # GPU window 25.10. (formb-gpu-window-1025.md, item 5): cudaDeviceCanAccessPeer is False for ALL six card
            # pairs (GeForce, driver NS/CNS), torch copy_ between cards is host-staged (~260 us per 2.64 MiB expert).
            # The planner must price a card<->card swap as the RAM bounce (4 x B link bytes), not as a direct P2P
            # (2 x B); WP12's "p2p" path exists only over barlink BAR1, which that window did not measure.
            p2p_ok=lambda a, b: False,
            swap_mailbox=mailbox, cascade=cascade,
            swap_source=CheckpointExpertSource(boot.inputs.model_dir) if (role == "host" and boot.inputs.model_dir) else None,
            external_join=_ext_join,
        )
    except BaseException as exc:
        if _ext_join is not None:
            # formhp-v100-1106: the host leading the external join failed -- its board slot shows ERROR and its heartbeat stops, so a
            # V100 never takes this boot's handshake as live (formhp_v100_peer._fresh_handshake) and a serving one stops
            _fdt.fail_early_board(f"host construction failed: {type(exc).__name__}: {exc}")
        raise
    _fct.set_arena_source(None)
    _cuda_checkpoint("construct: after construct_rank (exchange, transports, peer graph capture)", device)
    _ladder_on = peer_ladder_on_line_for(parts, _sa, _rows, _peer_rows, model_runner.tp_rank, role)
    if _ladder_on:
        logger.info("%s", _ladder_on)
    if peer_share is not None:
        attach_peer_cold(parts, peer_share, use_cuda=use_cuda)
        if role == "host" and use_cuda:
            _keep_the_prices(parts.host.runtime, boot)
        if role != "host":
            _attach_lent_stage(parts, boot, role, blocks)   # nemochonk-422b-1225 (FORMHP-PARTNER-LEND)
        _cuda_checkpoint('construct: after attach_peer_cold', device)
    elif vram_board is not None:
        attach_vram_board(parts, vram_board, use_cuda=use_cuda)
    if role == "host":
        try:  # formhp-haus3080boot-1109: the 3080 VRAM households arm at the host construction's end WHETHER OR NOT the peer cold share opened (idempotent
            # with the board's attach; 230v... No share -> no HostPeerCold -> only card=0/3/4 armed). Boot event, nothing in the round path.
            from flliper.srt import formhp_peer_vram as _fpv_h

            _fpv_h.arm_households_at_boot("host construction, " + ("peer cold share open" if peer_share is not None else "no peer cold share"))
        except Exception:  # noqa: BLE001 -- the households then arm at their first ask as before
            logger.warning("FORMHP-VRAMHAUS: 3080 households not armed at the host construction", exc_info=True)
        fw.install_formhp_host_runtime(parts.host.runtime)
        fw.mark_host_tier_layers(inner)
        try:  # formhp-pf2b-runner-1108 REAL_RUNNER: the swap driver a PF2b episode holds back (formhp_lendack "pf2b"), read by formhp_pf2b_exec
            from flliper.srt import formhp_pf2b_boot as _pf2bboot

            _pf2bboot.register_host(cascade=host_part_attr(parts, "driver"), control=host_part_attr(parts, "control"))   # formhp-pf2b-aktiv-1109: the driver lives on parts.host (RankParts has none)
        except Exception as _e:  # noqa: BLE001 -- PF2b then books without the cascade hold, named in its line
            logger.warning("FORMHP-PF2B-REGIONS host context not registered: %s: %s", type(_e).__name__, _e)
        _wire_peer_room(parts)   # formhp-vramboss-s4d-1109 D1 (the body moved into a function by formhp-pf2b-aktiv-1109 so a test can run it)
        try:  # formhp-pf2b-runner-1108 REAL_RUNNER: the place-swap builder of a PF2b episode (formhp_pf2b_swapbuild; never raises)
            # formhp-pf2bswmm-1110: ``model`` = the TOP-LEVEL model (model_runner.model), not ``inner``: the worker's shell paths
            # (formhp_pf2b_episode.shell_paths over mr.model) and so the dense manifest's keys are named from there ('model.language_model.layers.N...')
            from flliper.srt import formhp_pf2b_swapbuild as _pf2bsw

            _rt = parts.host.runtime
            _lanes = getattr(mailbox, "bar", None)
            _lanes = _lanes if getattr(_lanes, "direct", False) else None
            _hblocks = None
            if _lanes is not None:
                _hblocks = {i: nl.MarlinExpertBlock.from_layer(_m.experts) for i, (_lid, _m) in enumerate(blocks)}
            _pf2bsw.register_from_construct(lanes=_lanes, control=host_part_attr(parts, "control"), live_map=getattr(_rt, "tier_map", None),
                                            driver=host_part_attr(parts, "driver"), model=getattr(model_runner, "model", inner), moe_blocks=blocks,
                                            tp_world=int(getattr(group, "world_size", 3)), host_blocks=_hblocks)
        except Exception as _e:  # noqa: BLE001
            logger.warning("FORMHP-PF2B-SWAPBUILD not registered: %s: %s", type(_e).__name__, _e)
        try:  # formhp-d1overlap-1031 (D1b, FORMHP-L2PF): the decoder layers by MoE ordinal for the next-layer L2 prefetch (nothing is allocated here)
            from flliper.srt import formhp_l2pf as _l2pf

            _l2pf.install(inner, parts.host.runtime.layer_ids)
        except Exception:  # noqa: BLE001 -- an optimisation never breaks the construction
            logger.warning("FORMHP-L2PF: the layers were not registered (the prefetch stays off)", exc_info=True)
        try:  # formhp-copyahead-1103 (P3): the routers by MoE ordinal + the FORMHP-COPYAHEAD ON line (nothing is allocated here)
            from flliper.srt.layers.moe import formhp_copy_ahead as _fca

            _fca.install_layers(parts.host.runtime, inner)
        except Exception as exc:  # noqa: BLE001 -- named; without routers every window's gate says no_router
            logger.error("FORMHP-COPYAHEAD: the routers were not registered (%s: %s): routed rounds are not measured",
                         type(exc).__name__, str(exc)[:300])
        try:  # formhp-pfhost-1028: where TP0's main thread runs (FORMHP-BG-PIN thread=scheduler-main, now and every 60 s)
            from flliper.srt.formhp_bg_pin import pin_main_thread, start_main_thread_watch

            pin_main_thread(name="scheduler-main")  # formhp-mainpin-1028: off the CPU tier's spinning cpus
            start_main_thread_watch("scheduler-main")
        except Exception:  # noqa: BLE001 -- an instrument never breaks the construction
            logger.debug("FORMHP-BG-PIN: the main-thread watch did not start", exc_info=True)
        # formhp-pfovl-1026: the two-range prefill wavefront (formhp_pf_overlap.py) builds its two child attention backends from
        # the runner's own factory on the first prefill chunk it takes
        from flliper.srt import formhp_pf_overlap as _pfo

        _pfo.set_backend_factory(getattr(model_runner, "_get_attention_backend", None))
        # formhp-cublaswf-1028 (formb137): the wavefront's persistent children make their cuBLAS handle + workspace NOW, before
        # READY, on the forward stream -- the bytes the plan books as the "prefill wavefront cuBLAS" post-pool item; a failure
        # here is named and leaves the chunks sequential, it never fails the construction
        try:
            _pfo.prewarm_at_construction(model_runner)
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s cublas prewarm at construction raised %s: %s (the first wavefront chunk retries, named site=late)",
                           _pfo.MARK, type(exc).__name__, str(exc)[:200])
        set_host_parts(parts)  # formhp-vision-lease-1026: the leased tower's victim source reads the host arenas from here
        _lend_rows_wire(parts, blocks, lend_arena, ladder=bool(elastic and arena is not None))   # nemochonk-1221 (k48 S2): the spare rule never names a row without pages
        if elastic and arena is not None:
            ex = _fke.build_for_host(parts.host, arena, standby, use_cuda=use_cuda)
            if ex is None:
                # review 26.10. M3: the plan booked only the START stage's KV for six seats; without the executor the pool
                # could never grow -- refused by name instead of a boot that silently admits ~1/8 of its KV ceiling
                raise FormhpConstructError(
                    f"{_fke.MARK}: armed, but the executor could not be built (see the '{_fke.MARK} OFF' line): the plan "
                    f"booked only {_fke.stage_tokens()[0]} KV tokens for {_sa.max_running_requests} seats."
                    " Boot with FLLIPER_FORMHP_KV_ELASTIC=0 for a fixed pool booked at 262144 tokens.")
            _fke.install(ex)
            _fke.attach_host_konto(ex)   # (425) its RESERVE rows are a post of the host account and give below its floor
            try:
                # formhp-lendcopy2-1030 FORMHP-ROOM-RAM-COPY: the lend band's permanent host-RAM copies (Basalt's lend region),
                # filled from the CPU-tier store / the checkpoint on a background thread from the first tick on
                from flliper.srt import formhp_room_copy as _frc

                ex.room_copy = _frc.build_for_host(ex, boot.inputs.model_dir)
            except Exception as exc:  # noqa: BLE001 -- the old form (copy-down + conversion) stays, named
                ex.room_copy = None
                logger.error("FORMHP-ROOM-RAM-COPY OFF (wiring failed: %s: %s): the old form stays", type(exc).__name__, exc)
            drv = getattr(parts.host, "driver", None)
            if drv is not None:
                # formhp-cpuswap-1026 (commit = flip): the cascade shares KV-elastic's standby holders (the SAME dict: a
                # standby row is a zero-copy flip target, a row the cascade overwrites stops being one) and its mapped
                # 5090 arena rows per layer (a spare slot beyond them is not memory)
                drv.holder = ex.holder
                # formhp-unmapfix-1030: never above the rows that HAVE pages (``_grow`` sets ``k`` only after the unmap)
                drv.slot_bound = lambda l, ex=ex: min(int(ex.arena.rows_of(int(l), int(ex.k))), int(ex.arena.mapped_rows(int(l))))
                # formhp-noinline-1107 (review 230v7k): every layer's bound is a function of these two numbers (rows_of(l, k), mapped_rows(l) = rows_of(l, rows_on)): the
                # cascade's aux key holds them instead of 48 calls per boundary; review K2: ``rows_of`` also reads the pending / applied FLOORS (the ladder), whose changes bump
                # ``arena.plan_gen`` -- the third number
                drv.slot_bound_gen = lambda ex=ex: (int(ex.k), int(ex.arena.rows_on), int(getattr(ex.arena, "plan_gen", 0)))
        parts.start()
    else:
        fw.install_formhp_peer_runtime(parts.peer)
        try:  # formhp-pf2b-runner-1108: the PF2b stage service learns the runner here (a detached peer never reaches worker_route)
            from flliper.srt import formhp_pf2b_stagesvc as _pf2b_svc

            _pf2b_svc.bind_model_runner(model_runner)
        except Exception as exc:  # noqa: BLE001 -- without it every ARM is the named NACK "no model runner seen yet on this rank"
            logger.warning("FORMHP-PF2B-STAGE bind_model_runner failed: %s: %s (every ARM is refused)", type(exc).__name__, exc)
    # formhp-208fix-1027 (formb64..99): ``link`` was a LOCAL of this function and the caller dropped ``parts`` -- in push mode no
    # transport kept the host-staged window file (cudaHostRegister'ed, MAP_SHARED), so returning from here munmapped it under a
    # live registration and the 3080s' next fresh cudaMalloc answered 208 'resource already mapped'. Everything that owns a
    # registered mapping is now held by the rank's parts, and the parts by the process (set_rank_parts).
    parts.link = link
    parts.keep = tuple(x for x in (mailbox, peer_share, vram_board) if x is not None)
    set_rank_parts(parts)
    _cuda_checkpoint("construct: after the runtime install (end of Form B construction)", device)
    logger.info("FORMHP-CONSTRUCT rank %d role=%s runtime installed (exchange_mode=%s, transport=%s)",
                model_runner.tp_rank, role, parts.exchange.exchange_mode, link.name)
    logger.info("FORMHP-PIN-KEEP rank %d: link=%s windows_pinned=%d windows_mib=%.1f kept=%s held for the process (no "
                "registered mapping is released by the construction's return)", model_runner.tp_rank, link.name,
                int(bool(getattr(link, "pinned", False))), float(getattr(getattr(link, "layout", None), "total", 0) or 0) / 2**20,
                ",".join(type(x).__name__ for x in parts.keep) or "-")
    return parts


# ===========================================================================
# 8. Process-level state and the model-loader seams (qwen2_moe / qwen4_exp)
# ===========================================================================
_PROCESS_BOOT: Optional[Tuple[BootPlan, str]] = None


def set_process_boot(boot: Optional[BootPlan], role: Optional[str] = None) -> None:
    global _PROCESS_BOOT
    _PROCESS_BOOT = None if boot is None else (boot, str(role))


def get_process_boot() -> Optional[Tuple[BootPlan, str]]:
    return _PROCESS_BOOT


# --- formhp-einecode LA9: the card profile of THIS process decides what the tier module is built from ----------------------------------------------------------------
_PROCESS_PROFILE: Any = None
_PROFILE_SET = False


def set_process_profile(profile: Any) -> None:
    """Pin the card profile of this process (tests; ``None`` = ask the card again)."""
    global _PROCESS_PROFILE, _PROFILE_SET
    _PROCESS_PROFILE, _PROFILE_SET = profile, profile is not None


def process_profile() -> Any:
    """``formhp_card_profile.current()`` of THIS process's card, asked once; ``None`` when there is no CUDA device (a desk) or the capability has no profile -- the callers then keep
    the stock (Marlin) path, exactly as before the profile reached the tier module."""
    global _PROCESS_PROFILE, _PROFILE_SET
    if _PROFILE_SET:
        return _PROCESS_PROFILE
    prof = None
    try:
        if torch.cuda.is_available():
            from flliper.srt import formhp_card_profile as _cp

            prof = _cp.current()
    except Exception as exc:  # noqa: BLE001 -- a probe: no profile = the stock path, named once
        logger.warning("FORMHP-TIER-MODULE: no card profile for this process (%s: %s): the stock expert path", type(exc).__name__, exc)
    _PROCESS_PROFILE, _PROFILE_SET = prof, True
    return prof


_ONECAT: Dict[str, Any] = {}


def tier_modules_of(model: Any) -> List[Any]:
    """The tier ``FusedMoE`` modules of a built model (``FusedMoE._formhp_tier_module``), in module order."""
    return [m for m in model.modules() if bool(getattr(m, "_formhp_tier_module", False))]


def _tier_expert_param_bytes(modules: Sequence[Any]) -> int:
    """Bytes of routed-expert tensors the MODEL LOADER put into the tier modules (parameters ``w13_*`` / ``w2_*`` of the module itself): what the Marlin card holds as module
    parameters, and what a 1cat card must NOT hold there (its library does)."""
    total = 0
    for m in modules:
        for n, p in m.named_parameters(recurse=False):
            if n.startswith("w13_") or n.startswith("w2_"):
                total += int(p.numel()) * int(p.element_size())
    return total


def onecat_assignment(boot: BootPlan, role: str) -> Dict[int, List[int]]:
    """``{layer: expert ids of THIS rank's tier in arena-row order}`` -- the list is POSITIONAL (index = the host's slot), so the card's library lands / answers by the slot the host
    names. A tier whose slots are not 0..n-1 on some layer is a named refusal (plan R6): the identity of row and slot is what the host's tables mean."""
    t = boot.tables
    tier = TIER_OF_ROLE[role]
    out: Dict[int, List[int]] = {}
    for layer in range(int(t.num_layers)):
        ids = _layer_order(t, layer, tier)
        slots = [int(t.slot_of[layer][e]) for e in ids]
        if slots != list(range(len(ids))):
            raise FormhpConstructError(f"FORMHP-TIER-MODULE: layer {layer} of tier {tier} ({role}): the host's slots {slots[:8]}... are not 0..{len(ids) - 1} -- the 1cat arena's "
                                       "row order would differ from the host's slot table")
        out[layer] = ids
    return out


def finish_tier_modules(model_runner, *, make: Any = None) -> Optional[Any]:
    """formhp-einecode LA9 (plan E5), called right after ``load_model`` of every Form B target rank: ONE ``FORMHP-TIER-MODULE`` line (rank, role, profile, kernel library, the quant
    method of the tier modules, layers, experts, ``model_loader_expert_bytes``), and, where the card profile has its own expert library (kernel_lib 1cat), the library of THIS rank's tier
    -- built once from the checkpoint over :func:`onecat_assignment` and the host's ladders, bound to every tier module (``_formhp_onecat_lib``), kept in :data:`_ONECAT`. No effect on a
    Marlin card beyond the line. Returns the library (None on Marlin cards / when Form B is off)."""
    if not fw.formhp_active() or getattr(model_runner, "is_draft_worker", False):
        return None
    got = get_process_boot()
    if got is None:
        return None
    boot, role = got
    prof = process_profile()
    mods = tier_modules_of(model_runner.model)
    layers = len(mods)
    experts = sum(int(getattr(m, "num_local_experts", 0) or 0) for m in mods)
    method = type(mods[0].quant_method).__name__ if mods else "-"
    pname = prof.name if prof is not None else "none"
    kernel = prof.kernel_lib if prof is not None else "-"
    rank = int(getattr(model_runner, "tp_rank", 0) or 0)
    loader_bytes = _tier_expert_param_bytes(mods)
    if prof is None or prof.kernel_lib == "sglang":
        logger.info("FORMHP-TIER-MODULE rank=%d role=%s profile=%s kernel_lib=%s method=%s layers=%d experts=%d model_loader_expert_bytes=%d",
                    rank, role, pname, kernel, method, layers, experts, loader_bytes)
        return None
    if loader_bytes:
        raise FormhpConstructError(f"FORMHP-TIER-MODULE rank={rank}: profile {pname} (kernel_lib {kernel}) but the model loader put {loader_bytes} B of expert tensors into the tier "
                                   "modules -- the loader veto (routed_expert_needed) did not hold")
    device = torch.device("cuda", int(getattr(model_runner, "gpu_id", 0) or 0))
    from flliper.srt.layers.moe import formhp_onecat_tier as OT
    from flliper.srt.layers.moe.formhp_v100_host import decode_buckets_for
    from flliper.srt import formhp_rows
    from flliper.srt.runtime_context import get_server_args

    sa = get_server_args()
    xkw = exchange_kw_for(sa)
    rows = int(xkw["max_decode_rows"])
    decode_ladder = decode_buckets_for(rows, tuple(xkw.get("decode_buckets") or ()) or None)
    try:
        pf_ladder: Optional[Tuple[int, ...]] = tuple(formhp_rows.prefill_ladder(rows, int(xkw.get("sub_chunk_rows", 2048))))
    except ValueError:
        pf_ladder = None
    assignment = onecat_assignment(boot, role)
    seen: List[str] = []

    def _log(line: str) -> None:
        seen.append(line)
        logger.info("%s", line)

    t0 = time.time()
    # LA12B5i4/i5: the member's own plan books the SAME figures the main distributor booked for this card (formhp_plan.v100_member_posts_mib: graph ladder at the
    # measured per-rung cost, prefill pieces pool, PF2b stage MiB by card NAME) -- one number, no hidden allocation at the capture. Only for a rank in FLLIPER_FOREIGN_RANKS (review A7): the main
    # plan books the posts for those cards only, and only V100Experts reads the book.
    _is_member = False
    try:
        from flliper.srt import formhp_plan as _fp_member
        from flliper.srt import formhp_vram_ledger as _fvl_m
        from flliper.srt.layers.moe import formhp_v100_experts as _X_member

        _is_member = int(rank) in _fvl_m._foreign_cards()
        _names = tuple(getattr(boot.inputs, "card_names", ()) or ())
        _cname = _names[int(rank)] if 0 <= int(rank) < len(_names) else None
        if not _is_member:
            _X_member.set_member_book(None)
            logger.info("FORMHP-V100-BOOK rank=%d not a world member (FLLIPER_FOREIGN_RANKS): the library plans with its own estimates", rank)
        else:
            _stage_mib = _fp_member.v100_stage_mib(_cname)
            _rung_mib = _fp_member.v100_rank_graph_mib_per_rung(_cname)
            _book: Dict[str, float] = {"graph_decode_mib_per_rung": _rung_mib, "stage_bytes": float(_stage_mib << 20), "station_bytes": float(_fp_member.v100_station_mib() << 20)}
            if _fp_member.peer_pf_pieces_seed_mib() > 0.0:
                _book["graph_prefill_pool_mib"] = _fp_member.V100_RANK_PF_PIECES_MIB - 12.0   # the static buffers (12 MiB) sit in the prefill figure; the pool is the rest (measured 236)
            _X_member.set_member_book(_book)
            _main_rungs = int(getattr(boot.inputs, "peer_ladder_rungs", 0) or 0)   # the rung count the MAIN plan booked (the 3080 ladder, peer_ladder_rungs_for)
            _own_rungs = len(decode_ladder)                                          # the rungs this member captures (decode_buckets_for, capped)
            logger.info("FORMHP-V100-BOOK rank=%d card=%s graph_mib_per_rung=%.2f pieces_pool_mib=%s stage_mib=%d rungs_main_plan=%d rungs_member=%d%s (the member's plan = the main "
                        "distributor's posts)", rank, _cname, _rung_mib, _book.get("graph_prefill_pool_mib", "off"), _stage_mib, _main_rungs, _own_rungs,
                        "" if _main_rungs == _own_rungs else " RUNG-MISMATCH: the main plan books the 3080 ladder, the member captures its own -- re-measure the per-rung cost at the next ladder size")
            try:   # formhp-v100fixedwarn-1129: fixed PF2b stage layers cost this card decode homes for the whole boot -- said by name
                _fixw = _fp_member.v100_fixed_boot_warning(_cname)
                if _fixw:
                    logger.warning("%s", _fixw)
            except Exception:  # noqa: BLE001 -- an instrument
                pass
            try:   # the card's non-expert posts as the main plan solved them (review A4: the bill is read against the MAIN plan too)
                _ct = getattr(boot.plan, "card_terms", None)
                _ONECAT["main_posts_mib"] = (sum(float(v) for v in dict(_ct[int(rank)]).values()) * 1024.0) if _ct else None
            except Exception:  # noqa: BLE001 -- an instrument
                _ONECAT["main_posts_mib"] = None
    except Exception as exc:  # noqa: BLE001 -- named; the member then plans with the old estimates
        logger.warning("FORMHP-V100-BOOK rank=%d not set (%s: %s): the member plans with the old peer estimates", rank, type(exc).__name__, exc)
    # formhp-z2b-1116 PEER HEADROOM: the free arena rows of this card (the plan's bought slots less its fullest layer), the SAME number the host books (add_spare_slots). Computed FIRST and on its own:
    # a failure here STOPS the boot by name -- never a silent spare 0 while the host wires the room with the homes (the host then lends onto rows the arena does not have: NACKs)
    headroom, _per_h, _note_h = 0, None, ""
    from flliper.srt import formhp_v100_room as _vr_h

    _hr_on = bool(_vr_h.switch_on() and OT.member_swaps_for(str(boot.inputs.model_dir or "")))   # nemochonk-1220: a STATIC member (no swap data plane) has no headroom
    if _hr_on:
        try:
            _res_h = peer_headroom_for(boot, _peer_cards(len(boot.inputs.budgets_mib) - 1), [int(rank) - 1])
            headroom = int(_res_h[0][int(rank) - 1])
            _per_h = [int(x) for x in _res_h[1][peer_tier(int(rank) - 1)]]
            _note_h = _res_h[2]
        except Exception as exc:  # noqa: BLE001 -- named, and the boot stops: host and rank must agree
            raise FormhpConstructError(f"FORMHP-V100-ROOM peer headroom rank={rank}: not computable ({type(exc).__name__}: {exc}) -- the host books the same homes from the same plan; "
                                       f"refusing a silent spare 0 ({_vr_h.ENV}=0 switches the room off on every rank)") from exc
    try:  # the lines are an instrument: their failure changes nothing
        if _hr_on:
            logger.info("FORMHP-V100-ROOM peer headroom rank=%d seat=%d role=%s headroom=%d/layer (cap per layer %d..%d; %d free homes in all layers, the host books the same: add_spare_slots; "
                        "free arena rows are backed only when an expert lands) -- %s", rank, int(rank) - 1, role, headroom,
                        min(len(assignment[l]) + p for l, p in enumerate(_per_h)), max(len(assignment[l]) + p for l, p in enumerate(_per_h)), int(sum(_per_h)), _note_h)
            logger.info("%s", _vr_h.headroom_fingerprint(int(rank) - 1, headroom, _per_h, "rank"))
        else:
            logger.info("FORMHP-V100-ROOM OFF peer headroom rank=%d: %s=0 or member swaps off -- spare 0, the lend victims go to the CPU tier", rank, _vr_h.ENV)
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.warning("FORMHP-V100-ROOM peer headroom rank=%d line failed: %s: %s", rank, type(exc).__name__, exc)
    # formhp-z2r4-1116: the headroom is LAYER-WISE (each layer's bought slots less its own experts): the member's arena is born with exactly the homes the host books (``add_spare_slots(per)``)
    _spare_arg: Any = {int(l): int(p) for l, p in enumerate(_per_h)} if (_hr_on and _per_h is not None and any(int(p) > 0 for p in _per_h)) else 0
    if _hr_on and _per_h is not None and any(int(p) > 0 for p in _per_h) and _vr_h.rows_by_need_on():
        # formhp-central-1118 ll: VA rows up to rows_max() per layer (free rows are uncommitted until an expert lands) -- the host moves its booked homes to the layers that need them
        try:
            from flliper.srt.layers.moe import formhp_v100_experts as _vx_ll
            _top_ll = min(int(_vr_h.rows_max()), int(_vx_ll.MAX_EXPERTS_PER_LAYER))
        except Exception:  # noqa: BLE001 -- the kernel module's cut unreadable: the switch's own cut
            _top_ll = int(_vr_h.rows_max())
        _spare_arg = {int(l): max(int(p), _top_ll - len(assignment.get(l, ()) or ())) for l, p in enumerate(_per_h)}
        logger.info("FORMHP-V100-ROWS-BY-NEED rank=%d: arena born with %d VA rows per layer (homes booked %d; free rows cost no VRAM until an expert lands)", rank, _top_ll,
                    int(sum(int(p) for p in _per_h)))
    _buf_h = v100_buffer_rows(boot, peer_tier(int(rank) - 1))
    if _buf_h is not None:
        _spare_arg = {int(l): int(n) for l, n in enumerate(_buf_h)}
        logger.info("FORMHP-V100-BUFFER-ROWS rank=%d: %d arena rows beyond the experts, the ones the plan bought and booked (%d a layer at most) -- the exchange with the host's RAM lands there "
                    "(FLLIPER_FORMHP_XCHG_V100=0 at the boot = none, this card then keeps the experts it was born with)", rank, sum(_buf_h), max(_buf_h))
    _ll_kw: Dict[str, Any] = {}
    if _hr_on and _per_h is not None and any(int(p) > 0 for p in _per_h) and _vr_h.rows_by_need_on():
        _ll_kw["spare_booked"] = {int(l): int(p) for l, p in enumerate(_per_h)}   # formhp-central-1118 ll: the fit check prices the booked homes (P2B59: 18468 > 15467 MiB with the VA rows priced)
    lib = prof.build_tier_experts(str(boot.inputs.model_dir), assignment, device, spare=_spare_arg, decode_ladder=decode_ladder, prefill_ladder=pf_ladder,
                                  prefill_graph=True, log=_log, make=make, **_ll_kw)
    margin = OT.OneCatTierExperts.margin_mib_of(seen)
    try:  # formhp-z2b-1116: the card's predicted free memory after its headroom, against the planning line (a plan TARGET, never a runtime gate), named for every card
        from flliper.srt.formhp_vram_haus import PLAN_FREE_MIB as _PLAN_LINE

        logger.info("FORMHP-V100-ROOM peer headroom rank=%d headroom=%d/layer predicted_margin_mib=%s planlinie=%d %s", rank, headroom, margin if margin is not None else "?", int(_PLAN_LINE),
                    "(below the planning line: a named plan deviation, nothing refused)" if margin is not None and margin < _PLAN_LINE else "(planning line met)")
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    plan_mib = int(lib.plan["total"] >> 20) if getattr(lib, "plan", None) else -1
    for m in mods:
        m._formhp_onecat_lib = lib
    _ONECAT["lib"] = lib
    _ONECAT["headroom"] = int(headroom)
    _ONECAT["experts"] = OT.OneCatTierExperts(lib)
    model_runner._formhp_onecat_lib = lib
    logger.info("FORMHP-TIER-MODULE rank=%d role=%s profile=%s kernel_lib=%s method=%s layers=%d experts=%d spare=%d "
                "model_loader_expert_bytes=%d plan_mib=%d margin_mib=%s load_s=%.1f", rank, role, pname, kernel, method, layers,
                sum(len(v) for v in assignment.values()), headroom, loader_bytes, plan_mib, margin if margin is not None else "?", time.time() - t0)
    return lib


def tier_moe_method_for(layer: Any, prefix: str = "") -> Any:
    """Seam of ``FusedMoE.__init__`` (BEFORE ``get_quant_method``): the quant method of a TIER module by the card profile; ``None`` = the stock method (every Marlin card, no profile)."""
    prof = process_profile()
    return None if prof is None else prof.tier_moe_method(layer, prefix)


#: formhp-208fix-1027: THIS rank's constructed parts (every role), held for the process lifetime -- see RankParts.link / keep
_RANK_PARTS: Optional[RankParts] = None


def set_rank_parts(parts: Optional[RankParts]) -> None:
    global _RANK_PARTS
    _RANK_PARTS = parts


def get_rank_parts() -> Optional[RankParts]:
    return _RANK_PARTS


#: formhp-vision-lease-1026: the HOST process's constructed parts (arenas, cascade driver), None before the construction /
#: on a peer. Read by ``pdflip.vision_victim_formhp`` (the leased tower's victims are rows of ``experts.arenas``).
_HOST_PARTS: Optional[RankParts] = None


def set_host_parts(parts: Optional[RankParts]) -> None:
    global _HOST_PARTS
    _HOST_PARTS = parts


def get_host_parts() -> Optional[RankParts]:
    return _HOST_PARTS


def _zero_buffer_rows(blk: Any, places: int, rows: int) -> None:
    """nemochonk-1219 (e11): the ``rows`` buffer rows behind the ``places`` loaded experts of an arena block hold what the allocator left
    (the loader fills places only): zeroed once, as BYTES (a 1-byte scale dtype has no ``zero_`` kernel on every device). Nothing routes
    to them until a swap lands an expert there. Never raises."""
    if int(rows) <= 0:
        return
    try:
        for f in blk.fields():
            t = getattr(blk, f)
            if isinstance(t, torch.Tensor) and t.shape[0] >= int(places) + int(rows):
                v = t[int(places):int(places) + int(rows)]
                (v.view(torch.uint8) if v.element_size() == 1 else v).zero_()
    except Exception as exc:  # noqa: BLE001 -- named; the rows are unrouted either way
        logger.warning("FORMHP-PLAN buffer rows of a block not zeroed: %s: %s", type(exc).__name__, exc)


def local_expert_count(default: int, *, is_nextn: bool = False, layer_id: Optional[int] = None) -> int:
    """Construction seam (``Qwen2MoeSparseMoeBlock``): the number of routed experts the module of THIS rank holds ON
    ``layer_id`` (formhp-layerslots-1026: per layer by heat). Form B off, no process boot, or the solo draft ->
    ``default`` (the classic count)."""
    if is_nextn or _PROCESS_BOOT is None or not fw.formhp_active():
        return default
    boot, role = _PROCESS_BOOT
    if layer_id is None:
        if not boot.tables.uniform:
            raise FormhpConstructError(
                "local_expert_count: the placement has per-layer counts, the caller must name its layer_id")
        _rows = boot.arena_rows.get(TIER_OF_ROLE[role])   # nemochonk-1219 (e11): the module holds the bought ROWS
        return boot.slots_of(role) if _rows is None else int(_rows[0])
    return boot.rows_of(role, int(layer_id))


_TIER_SCOPE: "contextvars.ContextVar[bool]" = contextvars.ContextVar("formhp.tier_module_scope", default=False)


@contextlib.contextmanager
def tier_module_scope(*, is_nextn: bool = False):
    """Construction seam (``Qwen2MoeSparseMoeBlock``): wraps the construction of the routed-expert module of ONE
    layer when its size comes from the tier map (``local_expert_count`` changed it). Inside, ``FusedMoE`` is a
    plain LOCAL module holding every expert it was given with the FULL expert intermediate size: no Form A
    expert-index shard (``--rank-moe-ratio`` + ``FLLIPER_UNEVEN_MOE_EXPERT_SHARD=1`` would cut the tier's slots
    again by the dense ratio), no TP split of the intermediate size, no expert offload (the Form B profile still
    carries the Form A residency fractions; they describe a different layout). The exchange, not a collective,
    combines the ranks. Identity when Form B is off, before a process boot plan exists, and for the solo draft."""
    on = not (is_nextn or _PROCESS_BOOT is None or not fw.formhp_active())
    token = _TIER_SCOPE.set(on)
    try:
        yield on
    finally:
        _TIER_SCOPE.reset(token)


def in_tier_module_scope() -> bool:
    return _TIER_SCOPE.get()


def role_of_current_process() -> Optional[str]:
    """The Form B role of this process (None before ``formhp_prepare_process`` / when Form B is off)."""
    if _PROCESS_BOOT is None or not fw.formhp_active():
        return None
    return _PROCESS_BOOT[1]


def _native_fp8_refusal(model_runner) -> Optional[str]:
    """Why this rank's card cannot run the online-FP8 dense GEMM (cutlass ``fp8_scaled_mm`` needs sm_89+ / sm_90+ /
    sm_120 with CUDA 12.x), or None when it can. Asked once, before the model is built."""
    if not torch.cuda.is_available():
        return "no CUDA device in this process"
    try:
        from flliper.srt.layers.quantization.fp8_utils import cutlass_fp8_supported

        dev = int(getattr(model_runner, "gpu_id", 0) or 0)
        if cutlass_fp8_supported(dev):
            return None
        return f"card cuda:{dev} sm_{''.join(map(str, torch.cuda.get_device_capability(dev)))} has no native FP8 GEMM"
    except Exception as exc:  # noqa: BLE001 -- a probe; its failure is the refusal reason
        return f"FP8 capability probe failed: {type(exc).__name__}: {exc}"


def _marlin_int8_refusal(model_runner) -> Optional[str]:
    """Why this rank's card cannot run the Marlin W8A16 int8g32 GEMM (sm_80+; formhp-int8g32-1030), or None."""
    if not torch.cuda.is_available():
        return "no CUDA device in this process"
    try:
        dev = int(getattr(model_runner, "gpu_id", 0) or 0)
        cap = torch.cuda.get_device_capability(dev)
        if cap[0] * 10 + cap[1] >= 80:
            return None
        return f"card cuda:{dev} sm_{cap[0]}{cap[1]} is below Marlin's sm_80"
    except Exception as exc:  # noqa: BLE001 -- a probe; its failure is the refusal reason
        return f"Marlin capability probe failed: {type(exc).__name__}: {exc}"


def _shared_hc_switch() -> str:
    """FLLIPER_FORMHP_SHARED_HC_QUANT, validated (formhp-sharedhc-1030): ``bf16`` (default) | ``follow``; any other word is a
    named refusal of the boot (a typo must not silently move 0.8 GiB)."""
    from flliper.srt import formhp_dense_quant as fdq

    try:
        return fdq.shared_hc_switch()
    except ValueError as exc:
        raise FormhpConstructError(str(exc)) from exc


def _prefill_act_switch() -> str:
    """FLLIPER_FORMHP_DENSE_PREFILL_ACT, validated (formhp-a16-1030): ``a16`` (default) | ``a8``; another word refuses the boot."""
    from flliper.srt.layers.quantization.formhp_dense_fp8 import prefill_act_switch

    try:
        return prefill_act_switch()
    except ValueError as exc:
        raise FormhpConstructError(str(exc)) from exc


def _log_shared_hc(model_runner, arm) -> Optional[str]:
    """formhp-sharedhc-1030: one ``FORMHP-SHARED-HC`` line at the end of the host load -- what the switch kept BF16, and which HC
    fused paths serve the BF16 modules (formhp-hcbf16-1030: their BF16 port, or OFF under FLLIPER_FORMHP_HC_FUSED_BF16=0; named here
    once, so no slower path is taken silently). An instrument."""
    try:
        from flliper.srt import formhp_dense_quant as fdq

        eff = fdq.shared_hc_effective(arm.dense_mode, arm.shared_hc)
        kept = list(getattr(arm, "shared_hc_kept", ()) or ())
        n_sh = sum(1 for p in kept if ".shared_expert." in p)
        n_hc = sum(1 for p in kept if "input_mix_weight_" in p)
        if eff == "bf16" and arm.dense:
            from flliper.srt.layers.hyperconnection import hc_fused_bf16_on

            if hc_fused_bf16_on():
                # formhp-hcbf16-1030: the fused HC read / mix serve BF16 mixers with the same kernels (BF16 weight tiles, WQ=False)
                hc_paths = ("HC fused mix (FORMHP-HC-MIX) and HC fused read (FORMHP-HC-READ, incl. its router / shared-gate fold) run "
                            "their BF16 port (FLLIPER_FORMHP_HC_FUSED_BF16=1: same kernels, BF16 weight tiles, no scale; decode rows "
                            "only, prefill chunks the unfused BF16 mix chain in row blocks)")
            else:
                hc_paths = ("HC fused mix (FORMHP-HC-MIX) and HC fused read (FORMHP-HC-READ, incl. its router / shared-gate fold) OFF "
                            "(FLLIPER_FORMHP_HC_FUSED_BF16=0) -> unfused BF16 mix chain in row blocks + the unfused read chain")
            line = (f"FORMHP-SHARED-HC rank {getattr(model_runner, 'tp_rank', '?')} role=host switch={arm.shared_hc} "
                    f"shared=bf16 hc=bf16 (dense={arm.dense_mode}): kept BF16 {len(kept)} module(s) (shared {n_sh}, hc {n_hc}); "
                    f"{hc_paths}; shared experts on the BF16 linear method; GDN fused in/out unchanged (follow dense)")
        else:
            line = (f"FORMHP-SHARED-HC rank {getattr(model_runner, 'tp_rank', '?')} role=host switch={arm.shared_hc} "
                    f"shared={eff} hc={eff} (dense={arm.dense_mode or 'bf16'}): shared experts + HC mixers follow the dense set")
        logger.info("%s", line)
        return line
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.warning("FORMHP-SHARED-HC unavailable: %s: %s", type(exc).__name__, exc)
        return None


def dense_fp8_census(model) -> Dict[str, float]:
    """What the loader really did to the dense set (end of the load, after ``process_weights_after_loading``): modules
    carrying the online-FP8 method, how many of them hold e4m3 weights, their bytes (codes + scales) and the BF16 bytes
    the same weights would have taken."""
    gib = 2.0**30
    out = {"modules": 0, "head": 0, "fp8_weights": 0, "int8g32_weights": 0, "held_gib": 0.0, "bf16_gib": 0.0}
    for name, mod in model.named_modules():
        int8 = getattr(mod, "_formhp_dense_int8g32", False)
        if not (getattr(mod, "_formhp_dense_fp8", False) or int8):
            continue
        w, sc = getattr(mod, "weight", None), getattr(mod, "weight_scale", None)
        out["modules"] += 1
        if name.endswith("lm_head"):
            out["head"] += 1
        if w is None:
            continue
        held = w.numel() * w.element_size() + (sc.numel() * sc.element_size() if sc is not None else 0)
        out["held_gib"] += held / gib
        if int8:
            # formhp-int8g32-1030: the BF16 bytes are 2 per weight; the weight is int8 [N, K] or Marlin int32 [K/16, 4N]
            n_k = getattr(mod, "_formhp_int8g32_n_k", None) or getattr(mod, "_formhp_int8g32_shape", None)
            numel = int(n_k[0]) * int(n_k[1]) if n_k else w.numel() * w.element_size()
            out["bf16_gib"] += numel * 2 / gib
            if getattr(mod, "_formhp_int8g32_packed", False) and w.dtype == torch.int32:
                out["int8g32_weights"] += 1
            continue
        if w.dtype == torch.float8_e4m3fn:
            out["fp8_weights"] += 1
        out["bf16_gib"] += w.numel() * 2 / gib
    return out


@contextlib.contextmanager
def dense_fp8_load_scope(model_runner):
    """``ModelRunner.initialize`` around ``load_model``: arm the online-FP8 construction seam
    (``formhp_dense_quant.online_fp8_method``) while the Form B HOST builds and loads its TARGET model, then log one
    ``FORMHP-DENSE-FP8`` line with what the loader did. Not armed: Form B off, the draft runner (DFlash2 builds its
    own linears in the same process afterwards -- they must stay BF16), a peer (no dense set), dense and head both
    ``bf16`` (``--formhp-dense-quant bf16``, D7), or a card without a native FP8 GEMM (named WARNING: the dense set
    then loads BF16 against an FP8 plan)."""
    from flliper.srt import formhp_dense_quant as fdq

    arm = None
    if fw.formhp_active() and not getattr(model_runner, "is_draft_worker", False) and role_of_current_process() == "host":
        from flliper.srt.environ import envs

        dense_p = str(envs.FLLIPER_FORMHP_DENSE_QUANT.get())
        head_p = str(envs.FLLIPER_FORMHP_HEAD_QUANT.get())
        shared_hc = _shared_hc_switch()
        prefill_act = _prefill_act_switch()
        dense = dense_p if dense_p in fdq.ONLINE_MODES else None
        head = head_p if head_p in fdq.ONLINE_MODES else None
        if dense or head:
            # formhp-int8g32-1030: each online mode asks for its own kernel -- FP8 the native FP8 GEMM, int8g32 Marlin
            refusal = _native_fp8_refusal(model_runner) if "fp8" in (dense, head) else None
            if refusal is None and "int8g32" in (dense, head):
                refusal = _marlin_int8_refusal(model_runner)
            if refusal is None:
                arm = fdq.arm(dense, head, shared_hc=shared_hc)
            else:
                logger.warning(
                    "FORMHP-DENSE-FP8 rank %s role=host NOT armed: %s -- the dense set and the head load BF16 while the "
                    "plan priced dense=%s head=%s (the host holds ~4 GiB more than planned)",
                    getattr(model_runner, "tp_rank", "?"), refusal, dense or "bf16", head or "bf16")
    try:
        yield arm
    finally:
        if arm is not None:
            fdq.disarm()
    if arm is None:
        return
    _log_shared_hc(model_runner, arm)  # formhp-sharedhc-1030: what the switch kept BF16 + the FP8 fused paths that decline
    try:
        c = dense_fp8_census(model_runner.model)
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.warning("FORMHP-DENSE-FP8 census unavailable: %s: %s", type(exc).__name__, exc)
        return
    logger.info(
        "FORMHP-DENSE-FP8 rank %s role=host dense=%s head=%s shared_hc=%s fp8_prefill_act=%s: modules=%d (head %d) fp8_weights=%d "
        "held_gib=%.3f bf16_gib=%.3f frees_gib=%.3f decisions=%s int8g32_weights=%d",
        getattr(model_runner, "tp_rank", "?"), arm.dense_mode or "bf16", arm.head_mode or "bf16",
        fdq.shared_hc_effective(arm.dense_mode, arm.shared_hc), _prefill_act_switch(),
        c["modules"], c["head"], c["fp8_weights"], c["held_gib"], c["bf16_gib"], c["bf16_gib"] - c["held_gib"],
        dict(sorted(arm.decisions.items())), c["int8g32_weights"])
    quantised = c["fp8_weights"] + c["int8g32_weights"]
    if (arm.dense and c["modules"] - c["head"] == 0) or quantised != c["modules"]:
        logger.warning(
            "FORMHP-DENSE-FP8 rank %s: armed, but %d dense module(s) took an online method and %d of %d hold e4m3 / "
            "Marlin-int8g32 weights -- the plan priced dense=%s head=%s; the host holds the difference in BF16",
            getattr(model_runner, "tp_rank", "?"), c["modules"] - c["head"], quantised, c["modules"],
            arm.dense_mode or "bf16", arm.head_mode or "bf16")


def _draft_quant_refusal(model_runner, mode: str) -> Optional[str]:
    """Why this card cannot run the kernel of ``mode`` (None = it can): FP8 W8A8 needs the native FP8 GEMM (cutlass
    ``fp8_scaled_mm``, sm_89+); Marlin (FP8 / INT8 W8A16) and ``int8_scaled_mm`` need sm_80+."""
    if mode == "fp8_w8a8":
        return _native_fp8_refusal(model_runner)
    if mode == "int8_w8a8":
        from flliper.srt.layers.quantization.w8a8_int8 import int8_arm_available

        if not int8_arm_available():
            return "sgl_kernel.int8_scaled_mm is not importable in this image"
    if not torch.cuda.is_available():
        return "no CUDA device in this process"
    try:
        dev = int(getattr(model_runner, "gpu_id", 0) or 0)
        cap = torch.cuda.get_device_capability(dev)
        return None if tuple(cap) >= (8, 0) else f"card cuda:{dev} sm_{cap[0]}{cap[1]} < sm_80 (Marlin / int8_scaled_mm)"
    except Exception as exc:  # noqa: BLE001 -- a probe; its failure is the refusal reason
        return f"capability probe failed: {type(exc).__name__}: {exc}"


@contextlib.contextmanager
def mtp_format_load_scope(model_runner, rank="?"):
    """D4-M1 (formhp-mtpfmt-1104): arm ``formhp_mtp_basalt`` while the Form B HOST builds and loads its MTP draft, then self-test the
    kernels of the format on the card and log ONE ``FORMHP-MTP-FORMAT fmt=... dense=... experts_mib=... total_mib=... saves_mib=...``
    line. ``q2q8`` + a Basalt dense source whose file is missing or does not hash to Basalt's section falls back to our own Q8_0 of the
    checkpoint's dense, named (WARNING) -- never silently. An unknown value raises (a typo must not measure another drafter)."""
    from flliper.srt import formhp_mtp_basalt as mb

    fmt = mb.current_format()
    # nemochonk-1219 (d1): Basalt's sections are Qwen3.8-Flash-Next's drafter -- a model of another geometry asks for its OWN (the defaults follow the model)
    _hf = getattr(getattr(model_runner, "model_config", None), "hf_config", None)
    fits = mb.basalt_fits(getattr(_hf, "hidden_size", None), getattr(_hf, "vocab_size", None))
    # review M1 blocker 1: the arm always gets a valid dense source; the boot line says "-" where the format has no dense choice
    dense = mb.current_dense(fits) if fmt == "q2q8" else mb.DEFAULT_DENSE
    dense_line = dense if fmt == "q2q8" else "-"
    basalt = None
    note = ""
    rows = None
    try:
        from flliper.srt.configs.mistral_large_5 import read_params as _ml5_read_params

        _mdir = str(getattr(getattr(model_runner, "model_config", None), "model_path", "") or "")
        # formhp-422b-1222: a Mistral Large 5 head loads its own MXFP4 experts (models/mistral_large_5.MistralLarge5MTP); this module's formats are
        # Qwen's. The 95B's index name hid its rows from this reader, an EXL3 export's does not -- both answer "no rows to decide about"
        rows = None if _ml5_read_params(_mdir) is not None else mb.mtp_tensor_rows_from_dir(_mdir)
    except (OSError, KeyError, ValueError, TypeError):
        rows = None   # unreadable headers: the MoE seam still refuses a quantised MTP expert method by name
    if fmt == "q2q8" and dense != "own":
        try:
            basalt = mb.load_basalt_dense(dense)
        except (OSError, ValueError) as exc:
            logger.warning("%s rank %s: Basalt dense %s unavailable (%s: %s) -- the drafter's projections are OUR Q8_0 of the checkpoint",
                           mb.MARK, rank, dense, type(exc).__name__, exc)
            note = f"requested_dense={dense} refused"
            dense = dense_line = "own"
    experts_path = None
    if fmt == "q2q8" and mb.current_experts(fits) == "basalt":
        try:
            experts_path = mb.basalt_experts_path()
        except (OSError, ValueError) as exc:
            logger.warning("%s rank %s: Basalt mtp/experts unavailable (%s: %s)", mb.MARK, rank, type(exc).__name__, exc)
            note = (note + " " if note else "") + "requested_experts=basalt refused"
    # review M1 blocker 2: the planner's decision, the same function -- a quantised MTP export without the Basalt section is refused here
    decision = mb.experts_decision(fmt, mb.current_experts(fits), True if rows is None else mb.ckpt_experts_bf16(rows), experts_path is not None)
    if not fits:
        note = (note + " " if note else "") + (f"sources=own (no Basalt section is this model's: hidden {getattr(_hf, 'hidden_size', '?')} / vocabulary "
                                               f"{getattr(_hf, 'vocab_size', '?')}, Basalt's drafter {mb.MTP_H} / {mb.BASALT_VOCAB})").replace(" ", "_")
    a = mb.arm(fmt, dense, basalt, note=note, experts_path=experts_path) if fmt != "ckpt" else None
    try:
        with mb.shipped_scope(fmt == "ckpt"):   # qwen-mtp-1224: FP8 experts as shipped need a method with a kernel on this card (Fp8MoEMethod)
            yield a
    finally:
        if a is not None:
            mb.disarm()
    mb.set_effective(fmt, dense_line)
    census = None
    try:
        from flliper.srt.layers.quantization.formhp_mtp_quant_methods import mtp_census

        census = mtp_census(model_runner.model)
        shipped = sum(int(r[2]) for r in rows) if rows else mb.BF16_MTP_BYTES
        census["shipped_mib"] = shipped / 1048576.0   # review M1 item 8: the checkpoint's own MTP bytes (FP8 experts on nvidia)
        census["saves_mib"] = census["shipped_mib"] - census["total_mib"]
        if rows:
            planned = mb.mtp_post_bytes_planned(rows, fmt, mb.current_experts(fits), experts_path is not None)["total"] / 1048576.0
            census["planned_mib"] = planned
            if abs(planned - census["total_mib"]) > 64.0:
                logger.warning("%s rank %s: LEDGER MISMATCH drafter holds %.1f MiB, the plan books %.1f MiB (decision %s)", mb.MARK, rank,
                               census["total_mib"], planned, decision)
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.warning("%s census unavailable: %s: %s", mb.MARK, type(exc).__name__, exc)
    st = [f"experts={decision}"]
    if fmt == "q2q8":
        st.append(_mtp_selftests(model_runner))
    if experts_path is not None:
        st.append(f"basalt_experts={mb.BASALT_SHA256['experts'][:16]}")
    logger.info("%s", mb.boot_line(fmt, dense_line, census, rank=rank, note=" ".join(x for x in [note] + st if x),
                                   decisions=dict(a.decisions) if a is not None else None))


def _mtp_selftests(model_runner) -> str:
    """The q2q8 kernels against their references on the host card, once, before any round. A failing Q2_0 kernel is REFUSED by name
    (review M1 item 5: its torch reference reads the expert ids on the host and cannot run inside the draft graph's capture); a failing
    GGUF Q8_0 kernel falls back to the dequant + matmul reference, which is capture-safe. Without a CUDA device (CPU tests) nothing runs
    and the kernel flags stay untouched."""
    import torch

    from flliper.srt.layers.moe import formhp_mtp_q2_moe as q2
    from flliper.srt.layers.quantization import formhp_mtp_quant_methods as qm
    from flliper.srt import formhp_mtp_basalt as mb

    if not torch.cuda.is_available():
        return "selftest=skipped(no cuda)"
    out = []
    dev = torch.device("cuda", int(getattr(model_runner, "gpu_id", 0) or 0))
    ok, why = q2.selftest(dev)
    out.append(f"q2moe_selftest={'ok' if ok else 'FAIL'}({why})")
    if not ok:
        raise mb.MtpFormatRefused(f"{mb.MARK} SELFTEST FAIL q2moe {why}: the Q2_0 kernel disagrees with its reference on this card -- "
                                  "set FLLIPER_FORMHP_MTP_FORMAT=nvfp4 (Marlin) until it is fixed")
    try:
        g = torch.Generator(device="cpu").manual_seed(1)
        w = torch.randn(256, 512, generator=g)
        x = torch.randn(3, 512, generator=g).to(torch.bfloat16)
        qw = mb.quantize_q8_0(w)
        ref = (x.float() @ mb.dequantize_q8_0(qw, 512).t())
        got = qm.q8_0_matmul(x.to(dev), qw.to(dev), 512, torch.float32).cpu()
        err = float((got - ref).abs().max() / ref.abs().max().clamp_min(1e-6))
        ok8 = err < 2e-2  # the GGUF kernel quantises the activations to q8_1: ~1e-3 relative, drafter-only
        why8 = f"max_rel={err:.2e}"
    except Exception as exc:  # noqa: BLE001 -- e.g. the GGUF op missing in the image: the capture-safe reference serves
        ok8, why8 = False, f"{type(exc).__name__}: {exc}"
    qm.set_q8_kernel_ok(ok8)
    out.append(f"q8_selftest={'ok' if ok8 else 'FAIL'}({why8})")
    if not ok8:
        logger.warning("%s SELFTEST FAIL q8_0 gguf %s -> dequant+matmul reference (capture-safe)", mb.MARK, why8)
    return " ".join(out)


@contextlib.contextmanager
def draft_quant_load_scope(model_runner):
    """``ModelRunner.initialize`` around ``load_model`` of the DRAFT runner (formhp-draftq-1030, measurement switch
    ``FLLIPER_FORMHP_DRAFT_QUANT``): arm ``formhp_draft_quant.draft_quant_method`` while the Form B HOST builds and loads
    its DFlash2 draft model, then log ONE ``FORMHP-DRAFT-QUANT mode=... weights_mib=... kernel=...`` line. Not armed (no
    line): Form B off, the target runner, a peer, a draft-solo shadow (builds on ``meta``). Armed-or-not line on the
    host's draft runner: mode ``bf16`` (the default -- nothing armed, the line names it so a window log always says which
    drafter numerics ran), a non-DFlash2 drafter or a card without the kernel (named WARNING, BF16 drafter). An unknown
    value raises (a typo must not silently measure BF16)."""
    from flliper.srt import formhp_draft_quant as dq

    host_draft = bool(
        fw.formhp_active()
        and getattr(model_runner, "is_draft_worker", False)
        and not getattr(model_runner, "is_draft_solo_shadow", False)
        and role_of_current_process() == "host"
    )
    arm = None
    mode = "bf16"
    note = ""
    rank = getattr(model_runner, "tp_rank", "?")
    if host_draft:
        from flliper.srt.environ import envs

        mode = dq.parse_mode(str(envs.FLLIPER_FORMHP_DRAFT_QUANT.get()))
        drafter = str(envs.FLLIPER_FORMHP_DRAFTER.get())
        if mode != "bf16":
            refusal = None if drafter == "dflash2" else f"drafter={drafter} (the switch quantises the DFlash2 drafter only)"
            refusal = refusal or _draft_quant_refusal(model_runner, mode)
            if refusal is None:
                arm = dq.arm(mode)
            else:
                logger.warning("FORMHP-DRAFT-QUANT rank %s requested mode=%s NOT armed: %s -- the drafter loads BF16",
                               rank, mode, refusal)
                note = f"requested={mode} refused"
                mode = "bf16"
    mtp_scope = contextlib.nullcontext()
    if host_draft:
        from flliper.srt.environ import envs as _envs

        if str(_envs.FLLIPER_FORMHP_DRAFTER.get()).startswith("mtp"):
            # D4-M1 (formhp-mtpfmt-1104): the MTP drafter's own format switch (FLLIPER_FORMHP_MTP_FORMAT) arms around the same load;
            # the DFlash2 switch above stays refused by name for it
            mtp_scope = mtp_format_load_scope(model_runner, rank)
    try:
        with mtp_scope:
            yield arm
    finally:
        if arm is not None:
            dq.disarm()
    if not host_draft:
        return
    dq.set_effective(mode)
    try:
        model = model_runner.model
        census = dq.draft_quant_census(model)
        fused_kv = None
        layers = getattr(model, "layers", None)
        if layers is not None and len(layers) and hasattr(layers[0], "self_attn"):
            from flliper.srt.speculative.dflash_utils import can_dflash_use_fused_qkv_proj

            fused_kv = bool(can_dflash_use_fused_qkv_proj(layers[0].self_attn.qkv_proj)[0])
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.warning("FORMHP-DRAFT-QUANT census unavailable: %s: %s", type(exc).__name__, exc)
        census, fused_kv = None, None
    logger.info("%s", dq.boot_line(mode, census, rank=rank, fused_kv=fused_kv,
                                    decisions=dict(arm.decisions) if arm is not None else None, note=note))
    if arm is not None and census is not None and (census["modules"] == 0 or census["kept_linears"] > 0):
        logger.warning(
            "FORMHP-DRAFT-QUANT rank %s: armed mode=%s, but %d drafter linear(s) took the 8-bit method and %d stayed BF16 "
            "(decisions %s) -- the measurement is not the pure mode", rank, mode, census["modules"],
            census["kept_linears"], dict(sorted(arm.decisions.items())))


def pool_budget_mib(role: str, pre_load_free_gib: float, user_reserve_mib: int = 0,
                    corridor_gib: float = 1.0, post_pool_reserve_mib: int = 0) -> int:
    """Budget the KV / mamba pool sizing of a Form B rank is priced against (``--rank-gpu-memory-mib`` of the launcher
    is the FORM A D budget -- total - corridor - dormant_other - served growth - carve - awake_rest, 26176 / 16792 /
    17376 MiB -- which a layout that keeps its whole expert tier resident cannot meet: boot formb6 died on all three
    ranks with total_rest_memory -3.36 / -2.02 / -0.71 GB).

    The sizing's currency is the free memory at the rank's load begin (``pre_model_load_memory``; the CUDA context is
    already out of it): rest = budget - (pre_load - free_now) = free_now - holdbacks. So the budget IS the pre-load
    free memory, less the user's reserve, less -- on the HOST, the only rank that builds pools -- the plan's corridor
    target (formhp_plan ``corridor_gib``; a plan target the pool leaves free, never a runtime gate: the pool is just
    sized that much smaller). Peers build no KV / mamba pool (the world min-sync takes the host's bound), so nothing
    on them grows into the corridor.

    ``post_pool_reserve_mib`` (host only, formhp-hostplan-1026): what the host still allocates AFTER the pools --
    attention backends + workspaces, the draft verify graph, the post-capture runtime (``formhp_plan.
    host_post_pool_reserve_mib``, 842 MiB measured on formb11). Without it the pools took the whole budget and those
    bytes came out of the corridor (formb8 ended with 0.001 GiB free; formb11 only kept 2.1 GiB because
    ``--max-total-tokens`` clamped the pool 1.1 GiB below what the budget offered). The DFlash window pool itself is
    priced separately, per row, in the cell / reserve of the pool configurator."""
    host = role == "host"
    gib = float(pre_load_free_gib) - (float(corridor_gib) if host else 0.0)
    return max(0, int(gib * 1024.0) - max(0, int(user_reserve_mib)) - (max(0, int(post_pool_reserve_mib)) if host else 0))


def router_wanted(*, is_nextn: bool = False) -> bool:
    """Construction seam (``Qwen2MoeSparseMoeBlock.gate``): does THIS rank's block hold the router? Only the host
    routes in Form B (router -> classify -> put); a peer's loop takes ids and weights from the exchange windows
    (``FormhpPeerRuntime``: "no dense module, no router"). The Form A worker keeps the router; carried over to a
    Form B peer it is 48 x 512 x 2560 x 2 B = 0.117 GiB of VRAM the plan does not book (peer fixed post =
    runtime + dispatch + corridor). True when Form B is off, before a plan exists, for the draft, and on the host."""
    if is_nextn or _PROCESS_BOOT is None or not fw.formhp_active():
        return True
    return _PROCESS_BOOT[1] == "host"


def expert_slot_for_load(layer: int, expert: int) -> Optional[int]:
    """Loader seam: slot of logical ``expert`` of ``layer`` in THIS rank's tier module, or ``None`` when the
    expert belongs to another tier (never read, never copied)."""
    if _PROCESS_BOOT is None:
        return expert
    boot, role = _PROCESS_BOOT
    t = boot.tables
    if expert >= t.num_experts or layer >= t.num_layers:
        return expert  # the fused shared expert (id == num_experts): not a routed expert, untouched
    if int(t.tier_of[layer][expert]) != TIER_OF_ROLE[role]:
        return None
    return int(t.slot_of[layer][expert])


def _lend_rows_wire(parts: Any, blocks: Any, lend_arena: Any, ladder: bool = False) -> None:
    """nemochonk-1221 (k48 S2): a host whose tier modules carry VA headroom WITHOUT the K/V ladder (the lend rows): the exchange driver's 5090
    capacity (``CascadeSwapDriver._cap``: the block's rows, cut at ``slot_bound``) must stop at the rows that HAVE pages -- without the cut the
    spare rule would place an expert into an unmapped tail row. With the lattice: its mapped rows (the plan's until S3 maps more); a lattice
    that did not take (the fields stay whole, their tails unmapped at birth): the rows born mapped. Then the lend's census line. Never raises
    into the construction except when the cut cannot be set although rows without pages exist (that boot must not serve).
    ``ladder``: the K/V ladder's executor stands behind this call and sets the cut from its own arena (the Qwen): nothing here."""
    if ladder:
        return
    from flliper.srt import formhp_kv_elastic as _fke

    hb = _fke.host_blocks(blocks)
    born = {int(o): int(next(getattr(m, n) for n in ("w13_weight_packed", "w13_weight", "w13_trellis", "w13_qweight") if hasattr(m, n)).shape[0])
                    - int(getattr(m, "_formhp_va_rows", 0) or 0) for o, m in hb}
    if not any(int(getattr(m, "_formhp_va_rows", 0) or 0) > 0 for _o, m in hb):
        return
    drv = getattr(getattr(parts, "host", None), "driver", None)
    if drv is None:
        raise FormhpConstructError("FORMHP-LEND-ROWS: the host's tier modules carry unmapped headroom rows but the exchange driver is missing -- "
                                   "nothing could keep the spare rule off them (FLLIPER_FORMHP_LEND_ROWS=0 = born as booked)")
    from flliper.srt import formhp_lend_rows as _flr
    from flliper.srt import formhp_vram_ledger as _fvl_l

    lend = _flr.build(lend_arena, pass_post_mib=_fvl_l.pass_post_booked_mib()) if lend_arena is not None else None
    if lend is not None:
        # k48 S3/S4: the lend's bound -- the mapped rows while lent levels stand, the boot rows while a give-back drains them
        drv.slot_bound = lambda l, z=lend: int(z.bound(int(l)))
        drv.slot_bound_gen = lambda z=lend: z.bound_gen()
        from flliper.srt import formhp_row_guard as _rwg

        lend.guard = _rwg.attach(lend_arena, drv, hb)
    elif lend_arena is not None and bool(getattr(lend_arena, "elastic", False)):
        drv.slot_bound = lambda l, a=lend_arena: int(a.mapped_rows(int(l)))   # the rows with pages now
        drv.slot_bound_gen = lambda a=lend_arena: (int(a.rows_on), int(a.rows_on), int(getattr(a, "plan_gen", 0)))
    else:
        drv.slot_bound = lambda l, b=born: int(b.get(int(l), 0))
        drv.slot_bound_gen = lambda: (0, 0, 0)


def expert_places_for_load(layer: int, default: int) -> int:
    """Loader seam (nemochonk-1219 (e11)): the number of experts THIS rank's tier module is LOADED with on ``layer`` -- the plan's places.
    Its rows beyond them (the buffer swap's buffer row, ``BootPlan.buffer_rows_of``) are loaded by nobody. ``default`` (the module's own
    rows) without a process boot."""
    if _PROCESS_BOOT is None:
        return int(default)
    boot, role = _PROCESS_BOOT
    if int(layer) >= int(boot.num_layers):
        return int(default)
    return int(boot.slots_of(role, int(layer)))


_EXPERT_RE = None


def routed_expert_needed(name: str, num_experts: int) -> bool:
    """``weight_name_needed`` seam: False for a routed-expert checkpoint tensor of another tier (the cold tier is
    the host process's CPU arena, read separately from the checkpoint, never through the model loader) and for the
    router tensors on a peer (``router_wanted``)."""
    global _EXPERT_RE
    if _PROCESS_BOOT is None or not fw.formhp_active():
        return True
    import re

    if _EXPERT_RE is None:
        _EXPERT_RE = re.compile(r"layers\.(\d+)\.mlp\.experts\.(\d+)\.")
    m = _EXPERT_RE.search(name)
    if m is None:
        # the router tensor of a language-model layer: host only (router_wanted)
        if ".mlp.gate." in name and not (name.startswith("mtp.") or ".mtp." in name):
            return router_wanted()
        return True
    layer, expert = int(m.group(1)), int(m.group(2))
    if expert >= num_experts or name.startswith("mtp.") or ".mtp." in name:
        return True  # fused shared expert id / the drafter's own experts
    if expert_slot_for_load(layer, expert) is None:
        return False
    # formhp-einecode LA9 (plan E4): the experts of THIS tier are read by the model loader only where the card's tier module takes them as tensors (Marlin cards); a 1cat card's
    # library reads them itself from the checkpoint after load_model (finish_tier_modules) -- the loader never touches them (same pattern as the CPU tier above)
    prof = process_profile()
    return prof is None or prof.experts_via_model_loader()
