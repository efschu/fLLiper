# SPDX-License-Identifier: Apache-2.0
"""FORMHP-STATECACHE: the Form B host keeps only the ACTIVE GDN states of its seats in VRAM; every checkpoint lives in
pinned host RAM (formhp-statecache-1029).

WHY (boot 190b, ``boot_weg2_dkrnfnvfp4bbar1sw310291147_4cf36229e4_1029_114814.D.log`` L369): the 5090 booked 35 GDN state
sets x 56.11 MiB = 1.918 GiB (+ 0.172 spec rows + 0.058 elastic conv tail = 2.147 GiB). Of the 35 only SIX are read by a
forward: the seats' active states. The rest are snapshots and checkpoints (``mamba_pool_floor``: 2 ping-pong track
buffers, 1 donation slot and 1 pinned radix checkpoint per seat; 4 prefix anchors; 1 padding slot). Basalt holds one
state per slot in VRAM (``SessionState::gdn_state``) and copies a checkpoint OUT to host RAM (``conversation_checkpoint_
save``, src/core/conversation_state.cpp:154, ~118 MB per checkpoint, docs/configuration/index.md "Conversation cache")
and back on a resume (``checkpoint_restore``).

WHAT THIS DOES (a PLACEMENT change, no slot logic changes)
* The pool's SSM tensor ``temporal [L, V+1, HV, V, K]`` keeps its shape, its virtual addresses and its slot ids -- every
  consumer (the tree, the ping-pong donation, the HiCache write-back/load-back, the forward and commit kernels) indexes
  it exactly as before. Its BACKING is split by slot id: ids ``0..A`` (the padding slot + ``A`` = seats + spare active
  states) are VRAM pages, every id above ``A`` is pinned host RAM on the card's NUMA node, mapped into the same virtual
  range with the driver's VMM API (``cuMemCreate`` with ``CU_MEM_LOCATION_TYPE_HOST_NUMA`` + ``cuMemMap`` +
  ``cuMemSetAccess``, CUDA >= 12.2). The kernels reach a host-backed slot over PCIe through the same pointer.
* The allocator hands ACTIVE states hot ids (``MambaSlotAllocator.alloc_hot``: the request's own slot, the prefix-resume
  COW target, the host load-back target) and every other slot -- ping-pong track snapshots, donation replacements, tree
  anchors, fork/turn anchors -- a cold id. A forward therefore reads and writes VRAM only, except:
    - the TRACK write at an interval crossing (every ``mamba_track_interval`` = 256 tokens per seat; the commit kernel
      or the extend track copy writes the 54 MiB snapshot straight into host RAM: the D2H way, inside the kernel),
    - the prefix-resume COW (``MambaPool.copy_from`` cold -> hot, the H2D way back), once per admission with a hit,
      queued on the forward stream without a host wait (the CPU never blocks on it).
* Spec-decode rollback needs NO state set (verified, unchanged): the ReplaySSM spec ring reads the slot's state
  untouched during verify (``gdn_replayssm_spec_decode.py`` h0 load only) and the commit folds the accepted rows in place
  (``gdn_replayssm_compact_commit_kernel``) -- Basalt's ``dec_gdn_rec`` "from the untouched state" + ``gdn_commit_layers``
  replay of ``n_keep`` rows (verify.cpp:3304-3420), same structure.
* The id policy is positional and sync-free (``MambaSlotAllocator._order_free``: the free list is kept hot ids first,
  host-RAM ids last; an active draw takes the front, every other draw the back). Before the peer detach a draw succeeds
  or fails exactly as the plain allocator's would (a pure count: the ranks are replicas).
* STRICT (after the detach, review Q1 MUSS-1): a snapshot draw never takes a VRAM id while the tree holds an evictable
  state -- the allocator evicts the tree's LRU state first (``_strict_make_room``). The tree's states are then always
  host-RAM ids and, with seats <= A, every active state gets a VRAM id. The host knows the free list's split only as
  LOWER BOUNDS (no device wait): exact at boot, refreshed by a lagged census every tick (one async 16-byte copy, never
  waited on), lowered by every draw, raised by every eviction it ran. A bound that errs low costs an LRU state evicted
  a round early, never a VRAM id given to a snapshot.
* RECLAIM (the cleanup of a VRAM id a snapshot took when the tree had nothing evictable, and of the time before the
  detach): in an IDLE round only (nothing running, no chunk, no batch cut -- its survey waits on the device and the
  move ends in a device-wide sync, ``d_seat_compact.execute``), the tree states in VRAM ids move to free host-RAM ids
  (copy, sync, re-point, free), after an LRU eviction of as many tree states as host-RAM ids are missing. Every run,
  with or without movers, goes into the status line with its ms and cause.
* Every Form B rank sets the same hot limit (``engage``: the peers' pools are zero-byte, but their allocators keep the
  host's id order, so the ranks stay replicas until the detach).
* The plan books VRAM for the hot range only (+ the conv state of every slot, 2.11 MiB each, which stays in VRAM because
  its per-slot rows are not granule-aligned) and names the host bytes; the elastic GDN anchors (formhp-mamba-1026 (b))
  are off: anchors cost host RAM now, so the pool holds the anchors of the KV ceiling from the start.

SELF-TEST (boot, real path): the device attributes (gathered at the plan; the host's "no" boots the old pool, named),
the card's free VRAM around the mapping (it may drop by the VRAM runs only), then a pattern through ``MambaPool.copy_from``
host RAM -> VRAM -> host RAM, compared bit for bit -- one ``FORMHP-STATECACHE selftest ok`` line with both measured copy
times, else a named StateCacheError (``FLLIPER_FORMHP_STATECACHE=0`` boots the old all-VRAM pool).

Notaus: ``FLLIPER_FORMHP_STATECACHE=0`` (default ON). ``FLLIPER_FORMHP_STATECACHE_SPARE`` (default 1, rounded up to a
granule): hot ids beyond the seats. ``FLLIPER_FORMHP_STATECACHE_ANCHOR_TOKENS``: the KV depth the host anchors cover
(default the KV ceiling). ``FLLIPER_FORMHP_STATECACHE_RECLAIM_S`` (default 2.0, 0 = off): the reclaim's minimum spacing.
``FLLIPER_FORMHP_STATECACHE_STRICT=0``: snapshot draws stay the pure count after the detach too.

Fremdprojekte: Basalt (MIT, Basalt b9f9b125) -- the design (one state per slot in VRAM, checkpoints in host
RAM, spec rollback by replaying kept rows); its code is C++ over its own session layout and is not importable here.
PyTorch/CUDA VMM (``cuMemCreate`` HOST_NUMA, NVIDIA driver API) -- used directly via ctypes; torch_memory_saver (already
in the image) maps device pages only, so it cannot back a span with host RAM. vLLM/SGLang offload GDN states to the host
only whole-request (swap), not per slot id under live kernels.
"""

from __future__ import annotations

from flliper.srt.formhp_capture_gate import gated_pin as _gated_pin, gated_pin_if as _gated_pin_if  # capgate-1103: capture-unsafe pinned alloc under the gate
from flliper.srt import formhp_vram_mapper as _vm        # the ONE ctypes driver layer (VmmDriver); the mapper imports no formhp_* at module level, so this stays acyclic
from flliper.srt import formhp_one_piece as _one         # (stdlib and torch alone)
from flliper.srt.formhp_vram_mapper import (            # the driver attributes the plan still reads HERE (the rest lives with the class)
    _CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID,
    _CU_DEVICE_ATTRIBUTE_HOST_NUMA_VMM_SUPPORTED,
    _CU_DEVICE_ATTRIBUTE_VMM_SUPPORTED,
)
import logging
import math
import os
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, List, Mapping, Optional, Sequence, Set, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-STATECACHE"
ENV = "FLLIPER_FORMHP_STATECACHE"
ENV_SPARE = "FLLIPER_FORMHP_STATECACHE_SPARE"
ENV_ANCHOR_TOKENS = "FLLIPER_FORMHP_STATECACHE_ANCHOR_TOKENS"
ENV_RECLAIM = "FLLIPER_FORMHP_STATECACHE_RECLAIM_S"
ENV_STRICT = "FLLIPER_FORMHP_STATECACHE_STRICT"
#: line l3 (G2): the host ids' CPU view for the disk tier (formhp_l3d); 0 = the device view only, as before
ENV_CPU_VIEW = "FLLIPER_FORMHP_STATECACHE_CPU_VIEW"
DEFAULT_SPARE = 1
DEFAULT_RECLAIM_S = 2.0
DEFAULT_GRANULE = 2 << 20
_MIB = float(1 << 20)
_GIB = float(1 << 30)

# CUDA driver API constants: the device attributes are imported above, the allocation/access ones sit with VmmDriver
# (formhp_vram_mapper) -- the driver layer lives at ONE place.

__all__ = [
    "MARK",
    "ENV",
    "armed",
    "spare_slots",
    "hot_slot_count",
    "aligned_pool_slots",
    "anchor_tokens",
    "StateCacheGeom",
    "Run",
    "plan_runs",
    "split_bytes",
    "pair_step",
    "zone_ranges",
    "carve_zone",
    "zone_state",
    "zone_map",
    "zone_unmap",
    "supported",
    "born_temporal",
    "engage",
    "engaged",
    "cpu_view_wanted",
    "cpu_view_ok",
    "note_hot_alloc",
    "status_line",
    "reclaim_every_s",
    "strict_now",
    "reclaim",
    "tick",
]

_OFF = ("0", "false", "no", "off")


def _env_on(env: Mapping[str, str], name: str, default: bool) -> bool:
    raw = str(env.get(name, "") or "").strip().lower()
    if not raw:
        return default
    return raw not in _OFF


def armed(env: Optional[Mapping[str, str]] = None) -> bool:
    """Form B (``FLLIPER_FORMHP``) on group D with ``FLLIPER_FORMHP_STATECACHE`` (default ON). Pure env: every rank of the
    boot answers alike (the plan's pool size must agree world-wide; the peers hold zero-byte rows either way)."""
    env = os.environ if env is None else env
    if not _env_on(env, "FLLIPER_FORMHP", False):
        return False
    # nemochonk-1220 (k32): group D's part is the ROLE (k21 ``pdflip.d_turn_end_l2.plays_group_d``): the launcher's group D, or a
    # Form B server started without the pdflip groups (the Mistral Large 5 operating start). Group P and the dual layout: off.
    from flliper.srt.pdflip.d_turn_end_l2 import plays_group_d

    if not plays_group_d(env):
        return False
    return _env_on(env, ENV, True)


def spare_slots(env: Optional[Mapping[str, str]] = None) -> int:
    env = os.environ if env is None else env
    raw = str(env.get(ENV_SPARE, "") or "").strip()
    try:
        v = int(raw) if raw else DEFAULT_SPARE
    except ValueError:
        v = DEFAULT_SPARE
    return max(0, v)


_DETACHED: list = []


def strict_now(env: Optional[Mapping[str, str]] = None) -> bool:
    """STRICT snapshot draws (``MambaSlotAllocator._strict_make_room``): only on the Form B host after the peer detach
    (a world of one: the tree is no replica, an eviction the peers do not make cannot diverge them) and
    ``FLLIPER_FORMHP_STATECACHE_STRICT`` (default ON). Read per snapshot draw; the detach flag is cached once true."""
    env = os.environ if env is None else env
    if not _env_on(env, ENV_STRICT, True):
        return False
    if _DETACHED:
        return True
    try:
        from flliper.srt.formhp_detach import host_is_detached

        if host_is_detached():
            _DETACHED.append(True)
            return True
    except Exception:  # noqa: BLE001 -- no detach module: never strict
        pass
    return False


def cpu_view_wanted(env: Optional[Mapping[str, str]] = None) -> bool:
    """line l3 (G2):
    the host-RAM ids get a SECOND access entry, the CPU's (``VmmDriver.set_access_host``:
    location DEVICE + location HOST_NUMA in one ``cuMemSetAccess``, the K/V host copy's way since formhp-hostram-1111). No byte moves, no
    page is added: the same pages are readable by the CPU at the same virtual address. The disk tier (``formhp_l3d``) then copies a tree
    anchor's state between the NVMe and its host id with ``memcpy`` -- no copy engine, no PCIe, no staging. The ORDER is the disk tier's:
    it reads an id only under the tree's lock and after the CUDA event of the turn that wrote it, and writes a fresh id only before the
    tree knows it. Default ON while the disk tier is on (``formhp_l3d.wants_state_cpu_view``); ``FLLIPER_FORMHP_STATECACHE_CPU_VIEW=0``
    keeps the device view only, as before."""
    env = os.environ if env is None else env
    if not _env_on(env, ENV_CPU_VIEW, True):
        return False
    try:
        from flliper.srt import formhp_l3d as _l3d

        return bool(_l3d.wants_state_cpu_view(env))
    except Exception:  # noqa: BLE001 -- no disk tier: no reader for the view
        return False


def _cpu_ids(runs: Sequence[Run], layers: int, slots: int, slot_bytes: int) -> bytearray:
    """1 for every id whose bytes of EVERY layer lie in host runs (the CPU view covers them), else 0 (a VRAM byte: no CPU access)."""
    out = bytearray(int(slots))
    host = [(r.offset, r.offset + r.length) for r in runs if not r.device]
    stride = int(slots) * int(slot_bytes)
    for sid in range(int(slots)):
        ok = True
        for layer in range(int(layers)):
            a = layer * stride + sid * int(slot_bytes)
            b = a + int(slot_bytes)
            if not any(lo <= a and b <= hi for lo, hi in host):
                ok = False
                break
        out[sid] = 1 if ok else 0
    return out


def _grant_cpu_view(drv: Any, ptr: int, items: Sequence[Tuple[int, int, str, Any]], zone: Optional[dict], dev: int, numa: int) -> bool:
    """The CPU view of every MAPPED host piece of a birth (a zone pair mapped later gets it at ``zone_map``). False + one named line
    when the driver refuses it: the device view stands (it was set first), the disk tier takes the copy engine."""
    try:
        for off, ln, kind, key in items:
            if kind not in ("host", "zone_host"):
                continue
            if key is not None:
                zn = zone["zones"][key[0]]
                if not zn["mapped"][key[1]]:
                    continue
                zn.setdefault("cpu", {})[key[1]] = True
            drv.set_access_host(ptr + off, ln, dev, numa)
        return True
    except Exception as exc:  # noqa: BLE001 -- the view is an attachment: the device view stands
        logger.warning("%s CPU-VIEW refused (%s: %s): the host ids keep the device view only -- the disk tier copies their states with "
                       "the copy engine (%s=0 skips the attempt)", MARK, type(exc).__name__, exc, ENV_CPU_VIEW)
        return False


def cpu_view_ok(sid: int) -> bool:
    """May the CPU read / write id ``sid`` of the born tensor through its virtual address NOW? True only for an id whose every layer
    lies in host runs that carry the CPU view and, inside a growth zone, whose pair is mapped with it. The caller holds the id (a
    tree lock, or an id it allocated and nobody else knows): an unmapped pair is never an allocated id's."""
    st = _STATE
    if not st or not st.get("cpu_view"):
        return False
    sid = int(sid)
    ids = st.get("cpu_ids")
    if ids is None or sid < 0 or sid >= len(ids) or not ids[sid]:
        return False
    z = st.get("zone")
    if z:
        for zn in z["zones"].values():
            first, n = int(zn["first"]), int(zn["ids"])
            if first <= sid < first + n:
                if zn.get("kind") != "host":
                    return False
                width = max(1, n // max(1, len(zn["pairs"])))
                pair = (sid - first) // width
                return bool(zn["mapped"][pair]) and bool(zn.get("cpu", {}).get(pair, False))
    return True


def reclaim_every_s(env: Optional[Mapping[str, str]] = None) -> float:
    """``FLLIPER_FORMHP_STATECACHE_RECLAIM_S`` (default 2.0 s; <= 0 = the reclaim off)."""
    env = os.environ if env is None else env
    raw = str(env.get(ENV_RECLAIM, "") or "").strip()
    try:
        v = float(raw) if raw else DEFAULT_RECLAIM_S
    except ValueError:
        v = DEFAULT_RECLAIM_S
    return max(0.0, v)


def hot_slot_count(seats: int, env: Optional[Mapping[str, str]] = None, *, layer_slot_bytes: int = 0,
                   granule: int = DEFAULT_GRANULE) -> int:
    """``A``: the active states VRAM holds -- one per seat (``--max-running-requests``) + at least the spare for the
    transients (a chunked request beside full seats, an admission before the finished request's slot is back), rounded up
    so that the hot range ``0..A`` of a layer ends on a granule (the VRAM a granule holds anyway becomes hot ids instead
    of the head of a host-RAM slot). Qwen3.8-Flash-Next: 1.5 MiB per slot and layer, 2 MiB granules -> 6 seats + 1 = 7."""
    a = max(1, int(seats)) + spare_slots(env)
    sb, g = int(layer_slot_bytes), int(granule)
    if sb > 0 and g > 0:
        step = g // math.gcd(sb, g)  # (A + 1) must be a multiple of this
        a = -(-(a + 1) // step) * step - 1
    return a


def aligned_pool_slots(slots: int, layer_slot_bytes: int, granule: int = DEFAULT_GRANULE) -> int:
    """The smallest pool size ``>= slots`` whose layer stride ``(size + 1) x slot`` is a whole number of granules, so
    every layer's hot range starts on a granule (the extra ids are host-RAM anchors)."""
    sb, g = int(layer_slot_bytes), int(granule)
    if sb <= 0 or g <= 0:
        return int(slots)
    step = g // math.gcd(sb, g)
    return -(-(int(slots) + 1) // step) * step - 1


#: formhp-statecache96-1121, Qwen's Form B profile (tools/profiles/profconv/nf-nvfp4-b.env:276-284, NF_FORMB_STATE_ANCHORS_PER_SEAT
#: default 12): the pinned state cache keeps 12 anchors per seat, not one per anchor spacing of the whole KV ceiling -- the peak of
#: 68 boots of 19./20.11. was 114 host ids in use; 96 anchors for 8 agent sessions never had fewer than 37 of 128 ids free,
#: strict_evicted=0. Capped at the KV ceiling.
ANCHORS_PER_SEAT = 12


def _solo(env: Mapping[str, str]) -> bool:
    """No pdflip group set and the process plays group D: a Form B server alone (no launcher profile exports the depth)."""
    if str(env.get("FLLIPER_PDFLIP_GROUP", "") or "").strip():
        return False
    from flliper.srt.pdflip.d_turn_end_l2 import plays_group_d

    return plays_group_d(env)


def anchor_tokens(top_tokens: int, env: Optional[Mapping[str, str]] = None, *, seats: int = 0, spacing: int = 0) -> int:
    """The KV depth the host anchors cover: ``FLLIPER_FORMHP_STATECACHE_ANCHOR_TOKENS`` (> 0), else the KV ceiling.

    nemochonk-1220 (k32): a Form B server WITHOUT the pdflip groups has no launcher profile to export the depth -- unset there, the
    profile's rule is the default: :data:`ANCHORS_PER_SEAT` anchors a seat at the post's anchor spacing (``seats`` x 12 x
    ``spacing``), capped at the KV ceiling. Mistral Large 5 (chunked prefill 4096, 8 seats): 96 anchors over 393 216 tokens -- the
    same 96 ids Qwen's 16 384-token spacing gives, not 384."""
    env = os.environ if env is None else env
    raw = str(env.get(ENV_ANCHOR_TOKENS, "") or "").strip()
    try:
        v = int(raw) if raw else 0
    except ValueError:
        v = 0
    if v > 0:
        return v
    if int(seats) > 0 and int(spacing) > 0 and _solo(env):
        depth = int(seats) * ANCHORS_PER_SEAT * int(spacing)
        return min(depth, int(top_tokens)) if int(top_tokens) > 0 else depth
    return int(top_tokens)


@dataclass(frozen=True)
class StateCacheGeom:
    """The placement the plan priced: ids ``0..hot_slots`` in VRAM, the rest in pinned host RAM."""

    hot_slots: int  # A (the padding slot 0 comes on top)
    granule: int = DEFAULT_GRANULE
    #: formhp-seats-1109 (stage 2a): A0, the FIXED hot range (1 seat + spare). ids ``zone_floor+1..hot_slots`` are the GROWTH
    #: ZONE -- virtual addresses reserved for the cap, pages mapped per seat pair by the seats map thread
    #: (``formhp_seats``). 0 = no zone (the whole hot range is fixed, as before).
    zone_floor: int = 0
    #: formhp-seats-1109: the first ``track_ids`` host-RAM ids above the hot range are the zone "track" (the seats' track / donation / pin slots)
    track_ids: int = 0
    #: > 0: a slot lies in one piece of so many bytes, all layers' states and then their convolutions' inputs, on pages of its own (formhp_one_piece): :func:`born_slots`
    entry_bytes: int = 0
    #: > 0: so does a request's row of the check of drafted tokens; the plan books one a seat
    row_bytes: int = 0
    #: a slot in one piece whose pages follow FORMHP-SEATS (Qwen3.8-Flash-Next: the zone "hot", one id a seat; its rows are the requests' own, row 0 is nobody's) and not FORMHP-SEAT-PAGES
    seats: bool = False


@dataclass(frozen=True)
class Run:
    offset: int
    length: int
    device: bool


def plan_runs(layers: int, slots: int, slot_bytes: int, hot_slots: int, granule: int, padding_on_host: bool = False) -> List[Run]:
    """The backing of a ``[layers, slots, <slot_bytes>]`` tensor, granule by granule: a granule is VRAM when it holds any
    byte of a hot slot (ids ``0..hot_slots``) of any layer, else host RAM. Adjacent granules of one kind merge into one
    run. The runs cover the tensor rounded up to whole granules. ``padding_on_host`` (slots in one piece): id 0 is nobody's, only recordings of a padded batch write there; of its granules the first one
    alone stays in VRAM (the tensor's address must be the card's)."""
    layers, slots, slot_bytes, g = int(layers), int(slots), int(slot_bytes), int(granule)
    if layers <= 0 or slots <= 0 or slot_bytes <= 0 or g <= 0:
        return []
    hot = min(int(hot_slots) + 1, slots)  # ids 0..A
    total = layers * slots * slot_bytes
    n = -(-total // g)
    dev = bytearray(n)
    stride = slots * slot_bytes
    for layer in range(layers):
        a = layer * stride
        b = a + hot * slot_bytes
        for gi in range(a // g, (b - 1) // g + 1):
            dev[gi] = 1
    if padding_on_host and layers == 1 and slot_bytes % g == 0:
        dev[1:slot_bytes // g] = bytes(slot_bytes // g - 1)
    runs: List[Run] = []
    start = 0
    for gi in range(1, n + 1):
        if gi == n or dev[gi] != dev[start]:
            runs.append(Run(start * g, (gi - start) * g, bool(dev[start])))
            start = gi
    return runs


def split_bytes(runs: Sequence[Run]) -> Tuple[int, int]:
    """(VRAM bytes, host bytes) of a run list."""
    d = sum(r.length for r in runs if r.device)
    return d, sum(r.length for r in runs) - d


def pair_step(layer_slot_bytes: int, granule: int = DEFAULT_GRANULE) -> int:
    """Ids per seat pair: the smallest id count whose bytes of one layer are whole granules (Qwen3.8-Flash-Next fp32 SSM
    3 MiB per slot and layer, 2 MiB granules -> 2 ids = 3 granules; ``hot_slot_count``'s ``(A + 1)`` is a multiple of it)."""
    sb, g = int(layer_slot_bytes), int(granule)
    if sb <= 0 or g <= 0:
        return 1
    return g // math.gcd(sb, g)


def zone_ranges(layers: int, slots: int, slot_bytes: int, id_from: int, id_to: int, granule: int) -> List[Tuple[int, int]]:
    """formhp-seats-1109: the byte ranges ``(offset, length)`` of ids ``id_from..id_to`` (inclusive) of every layer of a
    ``[layers, slots, <slot_bytes>]`` tensor -- one range per layer, in layer order. Both ends must sit on granules
    (``hot_slot_count`` / ``pair_step`` make them so); a range that does not is a named error, never a partial granule."""
    layers, slots, sb, g = int(layers), int(slots), int(slot_bytes), int(granule)
    lo, hi = int(id_from), int(id_to)
    if lo > hi or layers <= 0 or sb <= 0 or g <= 0:
        return []
    if lo < 0 or hi >= slots:
        raise ValueError(f"zone ids {lo}..{hi} outside the {slots} slots")
    out: List[Tuple[int, int]] = []
    for layer in range(layers):
        off = layer * slots * sb + lo * sb
        ln = (hi - lo + 1) * sb
        if off % g or ln % g:
            raise ValueError(f"zone ids {lo}..{hi} of layer {layer} are not whole granules (offset {off}, length {ln}, "
                             f"granule {g}) -- the hot range must end on a granule (hot_slot_count)")
        out.append((off, ln))
    return out


def carve_zone(runs: Sequence[Run], zones: Sequence[Tuple[Any, Sequence[Tuple[int, int]]]]) -> List[Tuple[int, int, str, Any]]:
    """formhp-seats-1109: split the runs of a birth around the growth zones' pair ranges. ``zones`` = ``[(key, ranges)]`` with
    ``key`` = ``(zone name, pair index)`` and ``ranges`` = the pair's byte ranges (one per layer, ``zone_ranges``). ->
    ``[(offset, length, kind, key)]`` in address order; kind ``dev`` / ``host`` (a plain run piece, key None) or ``zone`` (one
    range of one pair: its own mapping, so a pair can be unmapped alone; it keeps the memory kind of the run it lies in, named
    ``zone_dev`` / ``zone_host``). Every zone range must lie inside one run (a named error otherwise)."""
    flat = sorted((int(o), int(n), key) for key, rs in zones for o, n in rs)
    out: List[Tuple[int, int, str, Any]] = []
    zi = 0
    for r in runs:
        pos, end = r.offset, r.offset + r.length
        plain = "dev" if r.device else "host"
        while zi < len(flat) and flat[zi][0] < end:
            o, n, key = flat[zi]
            if o < pos or o + n > end:
                raise ValueError(f"zone range [{o}, {o + n}) of {key} is not inside the run [{r.offset}, {end})")
            if o > pos:
                out.append((pos, o - pos, plain, None))
            out.append((o, n, "zone_dev" if r.device else "zone_host", key))
            pos = o + n
            zi += 1
        if pos < end:
            out.append((pos, end - pos, plain, None))
    if zi != len(flat):
        raise ValueError(f"{len(flat) - zi} zone range(s) lie outside every run")
    return out


# ---------------------------------------------------------------------------------------------------------------------
# formhp-ankerzone-1130 (431): the anchor ids' pinned host RAM follows the demand
# ---------------------------------------------------------------------------------------------------------------------
# Measured 30.11. (Z1E59): the 104 anchor / checkpoint ids behind the seats' track zone pin 11 232 MiB of host RAM at the birth; the boot's peak used 75
# of the 128 host ids, an idle server ~36 -- and a 524k prefill pressed the host to 0 MiB available. The ids above the track zone are now the zone
# "anchor": groups of ``ANCHOR_GROUP_IDS`` ids with their own mappings (the seats' zone mechanics: ``zone_map`` / ``zone_unmap``, the allocator's zone
# limit). ``ANCHOR_BOOT_IDS`` are pinned at the birth, the next group is mapped when a snapshot / anchor draw finds fewer than the headroom free
# (``anchor_grow``, the draw's thread, 45-200 ms per 864 MiB measured for a seat pair), and under host pressure (the Host-Konto's floor) the free top
# groups go back to the OS in an idle round (``anchor_shrink``). Only beside the seats' zones (the lowest-first draw order keeps the zone's top free).
ANCHOR_ZONE = "anchor"
ENV_ANCHOR_ELASTIC = "FLLIPER_FORMHP_STATECACHE_ANCHOR_ELASTIC"
ENV_ANCHOR_GROUP = "FLLIPER_FORMHP_STATECACHE_ANCHOR_GROUP_IDS"
ENV_ANCHOR_BOOT = "FLLIPER_FORMHP_STATECACHE_ANCHOR_BOOT_IDS"
ENV_ANCHOR_HEADROOM = "FLLIPER_FORMHP_STATECACHE_ANCHOR_HEADROOM_IDS"
DEFAULT_ANCHOR_GROUP, DEFAULT_ANCHOR_BOOT, DEFAULT_ANCHOR_HEADROOM = 8, 16, 8
ANCHOR_RETRY_S = 1.0          # a failed map (the host could not pin the pages) is not asked again within this time
ANCHOR_POKE_BACKOFF_S = 60.0  # the idle poke asks the zone at most this often while the host stays below its floor
#: formhp-ankerzone-hold-1201 (437): a group a draw just pinned is not given back within this time. Z1E65 "GROW groups=4..4 ... ms=316.2"
#:  "GIVE groups=1 mib=864" -- one second apart: the host was below its floor while a request still drew anchors.
ANCHOR_GROW_HOLD_S = 30.0


def _env_int(env: Mapping[str, str], name: str, default: int, lo: int = 0) -> int:
    raw = str(env.get(name, "") or "").strip()
    try:
        v = int(raw) if raw else int(default)
    except ValueError:
        v = int(default)
    return max(int(lo), v)


def anchor_elastic_on(env: Optional[Mapping[str, str]] = None) -> bool:
    return _env_on(os.environ if env is None else env, ENV_ANCHOR_ELASTIC, True)


def anchor_headroom(env: Optional[Mapping[str, str]] = None) -> int:
    return _env_int(os.environ if env is None else env, ENV_ANCHOR_HEADROOM, DEFAULT_ANCHOR_HEADROOM if _STATE.get("entry") is None else ONE_PIECE_AHEAD, 1)


@dataclass(frozen=True)
class AnchorPlan:
    """The zone "anchor": ids ``first .. first + ids - 1`` (the pool's top), ``group`` ids per mapping group, ``boot`` groups pinned at the birth."""

    first: int
    ids: int
    group: int
    boot: int

    @property
    def groups(self) -> int:
        return self.ids // self.group

    @property
    def cap(self) -> int:
        return self.first + self.ids - 1

    def limit_for(self, m: int) -> int:
        """The allocator's zone limit with ``m`` groups mapped (ids ``<= limit`` are drawable)."""
        return self.first - 1 + max(0, min(int(m), self.groups)) * self.group


#: slots in one piece: every id has a mapping of its own; the first ones a conversation takes are there from the start, and so many more are made ready ahead of the draws, beside the rounds
ONE_PIECE_GROUP, ONE_PIECE_BOOT, ONE_PIECE_AHEAD = 1, 4, 3


def anchor_plan(slots: int, hot_slots: int, track_ids: int, slot_bytes: int, granule: int,
                env: Optional[Mapping[str, str]] = None, one_piece: bool = False) -> Optional[AnchorPlan]:
    """Pure (every rank answers alike): the anchor zone of a ``[layers, slots, <slot_bytes>]`` tensor whose ids ``0..hot_slots`` are VRAM and whose
    next ``track_ids`` ids are the seats' track zone. The zone ends at the pool's top; ids between the track zone and the zone's first group stay
    pinned as before. None: off, no seats' track zone, fewer than two groups, or a top that is not on a granule."""
    env = os.environ if env is None else env
    slots, sb, g = int(slots), int(slot_bytes), int(granule)
    if not anchor_elastic_on(env) or (int(track_ids) <= 0 and not one_piece) or slots <= 0 or sb <= 0 or g <= 0:
        return None
    step = pair_step(sb, g)
    if slots % step:
        return None
    group = -(-_env_int(env, ENV_ANCHOR_GROUP, ONE_PIECE_GROUP if one_piece else DEFAULT_ANCHOR_GROUP, 1) // step) * step
    n = (slots - (int(hot_slots) + int(track_ids) + 1)) // group
    if n < 2:
        return None
    boot = max(1, min(n, -(-_env_int(env, ENV_ANCHOR_BOOT, ONE_PIECE_BOOT if one_piece else DEFAULT_ANCHOR_BOOT, 1) // group)))
    return AnchorPlan(slots - n * group, n * group, group, boot)


# ---------------------------------------------------------------------------------------------------------------------
# the CUDA driver (ctypes; libcuda.so.1 is the host driver's, whatever toolkit the image carries)
# ---------------------------------------------------------------------------------------------------------------------
class StateCacheError(RuntimeError):
    pass


class _Driver(_vm.VmmDriver):
    """The placement's driver: the mapper's VMM layer with this component's error name and mark (``__init__(lib=None)``,
    ``device``/``attr``/``granularity``/``reserve``/``create``/``map``/``set_access``/``release``/``unmap``/
    ``address_free`` all come from ``formhp_vram_mapper.VmmDriver``). Tests inject a fake lib through the parent."""

    error = StateCacheError
    mark = MARK


_DRIVER: dict = {}


def _driver() -> _Driver:
    d = _DRIVER.get("d")
    if d is None:
        d = _DRIVER["d"] = _Driver()
    return d


def _probe(drv: Any, dev: int, numa: int, g: int) -> None:
    """One granule of pinned host-NUMA memory through the whole VMM path the pool takes (create, reserve, map, device
    access) and back -- raises the driver's named error (memlock limit, NUMA node, access) like the birth would."""
    h = drv.create(g, False, numa)
    ptr = None
    mapped = False
    try:
        ptr = drv.reserve(g, g)
        drv.map(ptr, g, h)
        mapped = True
        drv.set_access(ptr, g, dev)
    finally:
        if mapped:
            drv.unmap(ptr, g)
        if ptr is not None:
            drv.address_free(ptr, g)
        drv.release(h)


def supported(driver: Any = None) -> Tuple[bool, str, int]:
    """(True, why, granule) when THIS process' card can back a VMM range with host-NUMA pages -- the attributes AND a
    real one-granule probe of the path (review Q1 SOLL-5: a memlock or NUMA failure turns the placement OFF here, at the
    plan, instead of failing the birth after the plan was solved). ``granule``: the larger of the device and the
    host-NUMA allocation granule -- the plan prices the hot range with it (SOLL-1). Never raises. Called on every rank at
    the plan (``formhp_prepare_process`` gathers the answers: the HOST's answer decides for all ranks)."""
    try:
        drv = driver if driver is not None else _driver()
        ordinal = None
        try:
            import torch

            if torch.cuda.is_available() and torch.cuda.is_initialized():
                ordinal = int(torch.cuda.current_device())
        except Exception:  # noqa: BLE001
            ordinal = None
        dev = drv.device(ordinal)
        if not drv.attr(_CU_DEVICE_ATTRIBUTE_VMM_SUPPORTED, dev):
            return False, "the card has no virtual memory management (attribute 102 = 0)", 0
        if not drv.attr(_CU_DEVICE_ATTRIBUTE_HOST_NUMA_VMM_SUPPORTED, dev):
            return False, "the driver cannot map host-NUMA pages into a VMM range (attribute 141 = 0)", 0
        numa = _numa_node(drv, dev)
        g = max(int(drv.granularity(True, dev)), int(drv.granularity(False, numa)), 1)
        try:
            _probe(drv, dev, numa, g)
        except Exception as exc:  # noqa: BLE001 -- the probe's named failure is the answer
            return False, f"the host-NUMA probe failed ({type(exc).__name__}: {exc})", 0
        return True, f"VMM + host-NUMA VMM supported, probe ok (NUMA {numa}, granule {g >> 10} KiB)", g
    except Exception as exc:  # noqa: BLE001 -- no libcuda / no card: not supported, named
        return False, f"{type(exc).__name__}: {exc}", 0


# ---------------------------------------------------------------------------------------------------------------------
# the tensor (host process, the GDN pool's SSM state)
# ---------------------------------------------------------------------------------------------------------------------
class _CudaArray:
    """A raw device range as ``__cuda_array_interface__`` (uint8): torch wraps it zero-copy and keeps this object alive."""

    def __init__(self, ptr: int, nbytes: int, keep: Any):
        self._keep = keep
        self.__cuda_array_interface__ = {"shape": (int(nbytes),), "typestr": "|u1", "data": (int(ptr), False),
                                         "version": 3, "strides": None}


#: the born tensor: {"ptr", "va_bytes", "runs", "handles", "hot", "slots", "layers", "slot_bytes", "t", "dev",
#: "numa", "granule", "allocator", "pool", "selftest_ms"}
_STATE: dict = {}
_LOCK = threading.Lock()


def engaged() -> Optional[dict]:
    return _STATE or None


def _numa_node(drv: Any, dev: int) -> int:
    try:
        n = int(drv.attr(_CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, dev))
    except Exception:  # noqa: BLE001
        n = -1
    return n if n >= 0 else 0


def konto_host(post: str, nbytes: int, why: str) -> None:
    """formhp-statekonto-1121: book the state cache's PINNED HOST RAM in the Hauptverteiler's host sub-account (``formhp_host_konto``). Measured 20.11.: 16.9 GiB (now
    13.5) pinned by the driver at boot -- in no process RSS and in no HOSTKONTO line; the account said 31 GB while the cgroup held 77 GB. A ledger entry, never a gate
    (host RAM warns, never refuses); set_post books the difference, so a repeated call moves the post. Never raises."""
    try:
        from flliper.srt import formhp_host_konto as _hk

        if _hk.enabled():
            _hk.konto().set_post(str(post), max(0, int(nbytes)), str(why))
    except Exception:  # noqa: BLE001 -- a ledger, never the pool
        pass


def born_temporal(layers: int, slots: int, slot_shape: Sequence[int], dtype: Any, device: Any, hot_slots: int, *,
                  planned_granule: int = DEFAULT_GRANULE, driver: Any = None, as_tensor: Any = None,
                  zone_floor: int = 0, track_ids: int = 0, zone_mapped: bool = False, anchor: bool = True, one_piece: bool = False, by_id: bool = True) -> Any:
    """The SSM state tensor ``[layers, slots, *slot_shape]`` with ids ``0..hot_slots`` in VRAM and the rest in pinned
    host RAM, zeroed. ``planned_granule``: the granule the plan priced the hot range with -- the VRAM runs of the birth
    may not exceed the plan's (named refusal, review Q1 SOLL-1). ``as_tensor`` (tests) turns ``(ptr, nbytes)`` into a
    uint8 tensor.

    ``zone_floor`` (formhp-seats-1109, stage 2a; 0 = none): ids ``zone_floor+1..hot_slots`` are the GROWTH ZONE "hot" of the
    seats (``formhp_seats``): mapped at the birth exactly like every hot id (the boot, the self-test and the graph captures run on
    the cap, as before), but each pair of ids (``pair_step``) of each layer is its OWN mapping -- the seats map thread unmaps and
    re-maps them one seat pair at a time (``zone_unmap`` / ``zone_map``). ``track_ids`` (> 0): the first ``track_ids`` host-RAM ids
    ``hot_slots+1..hot_slots+track_ids`` are the zone "track" (the seats' track / donation / pin slots, pinned host RAM), likewise
    one mapping per pair of ``pair_step`` ids. The runs, the planned VRAM and the VA are unchanged.

    The zones are born UNMAPPED (``zone_mapped=False``): only their virtual addresses are reserved; the
    seats map thread maps a pair at ``seat_book`` (``zone_map``), and the boot's graph capture maps them for the capture only (``formhp_seats.capture_window``).

    ``one_piece`` (:func:`born_slots`; one "layer" whose slots are whole granules): every VRAM id 1..hot_slots is a zone of its own, ``hot<id>``, born with its pages, and any of them can go and come back; the host-RAM ids are the
    anchor zone, one id a group. ``by_id`` False: no such zones, the seats' growth zone (``zone_floor``) as for a pool that lies layer by layer -- a "pair" is one id there."""
    import torch

    drv = driver if driver is not None else _driver()
    elem = int(torch.empty((), dtype=dtype).element_size())
    slot_bytes = int(math.prod(int(x) for x in slot_shape)) * elem
    idx = torch.device(device).index
    if idx is None and torch.cuda.is_available():
        idx = int(torch.cuda.current_device())
    dev = drv.device(None if idx is None else int(idx))
    numa = _numa_node(drv, dev)
    g = max(int(drv.granularity(True, dev)), int(drv.granularity(False, numa)), 1)
    if one_piece and (int(layers) != 1 or slot_bytes % g):
        raise StateCacheError(f"{MARK}: a slot of {slot_bytes} B in {layers} pieces is not whole pages of {g >> 10} KiB -- {_one.ENV}=0 starts with the old pool")
    runs = plan_runs(layers, slots, slot_bytes, hot_slots, g, one_piece)
    pg = int(planned_granule or DEFAULT_GRANULE)
    planned = split_bytes(plan_runs(layers, slots, slot_bytes, hot_slots, pg, one_piece))[0]
    if runs and split_bytes(runs)[0] > planned:
        raise StateCacheError(f"{MARK}: the driver's granule {g >> 10} KiB puts {split_bytes(runs)[0] / _MIB:.1f} MiB of "
                              f"the GDN state in VRAM, the plan booked {planned / _MIB:.1f} MiB (granule {pg >> 10} KiB) "
                              "-- unbooked VRAM. FLLIPER_FORMHP_STATECACHE=0 boots the old all-VRAM pool")
    if not runs:
        raise StateCacheError(f"{MARK}: empty GDN state tensor ({layers} x {slots} x {slot_bytes} B)")
    if not runs[0].device:
        raise StateCacheError(f"{MARK}: the tensor must start with a VRAM granule (the pointer's device)")
    va_bytes = runs[-1].offset + runs[-1].length
    d_b, h_b = split_bytes(runs)
    # the physical check of the placement (real path only): the card's free VRAM may drop by the VRAM runs, never by
    # the host-RAM part -- a driver that backed the HOST_NUMA runs with VRAM would show here, not in the plan
    free0 = None
    if as_tensor is None:
        try:
            free0 = int(torch.cuda.mem_get_info(torch.device(device))[0])
        except Exception:  # noqa: BLE001 -- no reading: the self-test below still runs
            free0 = None
    ptr = drv.reserve(va_bytes, g)
    handles: List[int] = []
    zone = None
    items = [(r.offset, r.length, "dev" if r.device else "host", None) for r in runs]
    specs = []  # (name, first id, ids) of each zone
    if int(zone_floor) > 0 and int(zone_floor) < int(hot_slots):
        specs.append(("hot", int(zone_floor) + 1, int(hot_slots) - int(zone_floor)))
    if int(track_ids) > 0:
        specs.append(("track", int(hot_slots) + 1, int(track_ids)))
    singles = bool(one_piece and by_id)
    if singles:
        specs.extend((f"hot{k}", k, 1) for k in range(1, int(hot_slots) + 1))
    # formhp-ankerzone-1130 (431): the anchor / checkpoint ids above the track zone follow the demand (planned on the PLAN's granule: the peers answer alike)
    ap = anchor_plan(int(slots), int(hot_slots), int(track_ids), slot_bytes, pg, one_piece=one_piece) if anchor else None
    if ap is not None and ((ap.first * slot_bytes) % g or (ap.group * slot_bytes) % g):
        raise StateCacheError(f"{MARK}: the anchor zone (ids {ap.first}..{ap.cap}, {ap.group} per group) is not on the driver's granule {g >> 10} KiB "
                              f"(planned on {pg >> 10} KiB) -- {ENV_ANCHOR_ELASTIC}=0 pins every anchor id at the birth")
    if ap is not None:
        specs.append((ANCHOR_ZONE, ap.first, ap.ids))
    if specs:
        step = pair_step(slot_bytes, g)
        keyed, zones = [], {}
        hot_pairs = (int(hot_slots) - int(zone_floor)) // step if int(zone_floor) > 0 and int(zone_floor) < int(hot_slots) else 0
        for name, first, n_ids in specs:
            # a seat pair of the zone "track" holds the track ids of the ``step`` seats a hot pair carries: ids / hot pairs
            hot = name.startswith("hot")
            width = ap.group if name == ANCHOR_ZONE else (step if (hot or hot_pairs <= 0) else n_ids // hot_pairs)
            if n_ids % step or width % step or n_ids % width:
                raise StateCacheError(f"{MARK}: the growth zone '{name}' ids {first}..{first + n_ids - 1} are not whole seat "
                                      f"pairs ({step} ids per pair, {width} per track pair) -- hot_slot_count must round both ends")
            pairs = [zone_ranges(layers, slots, slot_bytes, first + k * width, first + (k + 1) * width - 1, g)
                     for k in range(n_ids // width)]
            keyed.extend(((name, k), rs) for k, rs in enumerate(pairs))
            zones[name] = {"first": first, "ids": n_ids, "pairs": pairs, "mapped": [bool(zone_mapped) or singles] * len(pairs),
                           "kind": "dev" if hot else "host"}
            if name == ANCHOR_ZONE:   # its first groups are pinned at the birth, the rest follow the demand -- whatever the seats' zones are born as
                zones[name]["mapped"] = [k < ap.boot for k in range(len(pairs))]
                zones[name]["elastic"] = True
        items = carve_zone(runs, keyed)
        zone = {"step": step, "layers": int(layers), "slot_bytes": slot_bytes, "zones": zones,
                "floor": int(zone_floor), "cap": int(hot_slots)}
    mapped_items = []
    host_mapped = 0   # formhp-statekonto-1121: the host-RAM bytes this birth really pins (the unmapped track zone follows by seat pair)
    whole = zone is None or all(all(zn["mapped"]) for zn in zone["zones"].values())
    for off, ln, kind, _p in items:
        if _p is not None and not zone["zones"][_p[0]]["mapped"][_p[1]]:
            continue  # virtual addresses only: no page behind it until a seat asks (an anchor group: until a draw needs it)
        mapped_items.append((off, ln))
        on_dev = kind in ("dev", "zone_dev")
        if not on_dev:
            host_mapped += int(ln)
        h = drv.create(ln, on_dev, dev if on_dev else numa)
        handles.append(h)
        drv.map(ptr + off, ln, h)
        drv.release(h)  # the mapping holds the memory; the handle is not needed after the map (CUDA VMM idiom)
    if whole:
        drv.set_access(ptr, va_bytes, dev)
    else:  # cuMemSetAccess needs mapped memory: the mapped pieces only (a zone pair gets its access at zone_map)
        for off, ln in mapped_items:
            drv.set_access(ptr + off, ln, dev)
    # line l3 (G2): the CPU view of the mapped host pieces, AFTER the device view (a refusal leaves the device view as it was)
    cpu_view = _grant_cpu_view(drv, ptr, items, zone, dev, numa) if cpu_view_wanted() else False
    vram_taken = None
    if free0 is not None:
        try:
            vram_taken = free0 - int(torch.cuda.mem_get_info(torch.device(device))[0])
        except Exception:  # noqa: BLE001
            vram_taken = None
        if vram_taken is not None and h_b > 0 and vram_taken >= d_b + h_b // 2:
            raise StateCacheError(f"{MARK}: mapping the GDN state took {vram_taken / _MIB:.1f} MiB of VRAM, the VRAM runs "
                                  f"are {d_b / _MIB:.1f} MiB -- the host-RAM part ({h_b / _MIB:.1f} MiB) landed on the "
                                  "card. FLLIPER_FORMHP_STATECACHE=0 boots the old all-VRAM pool")
    nbytes = int(layers) * int(slots) * slot_bytes
    keep = {"ptr": ptr, "va": va_bytes}
    if as_tensor is not None:
        raw = as_tensor(ptr, nbytes)
    else:
        raw = torch.as_tensor(_CudaArray(ptr, nbytes, keep), device=torch.device(device))
    t = raw.view(dtype).view(int(layers), int(slots), *[int(x) for x in slot_shape])
    if whole:
        t.zero_()
    else:  # the unmapped zones' addresses must not be touched: zero the mapped pieces only
        flat = raw.reshape(-1)
        for off, ln in mapped_items:
            if off < nbytes:
                flat[off: min(off + ln, nbytes)].zero_()
    _STATE.update(ptr=ptr, va_bytes=va_bytes, runs=runs, handles=handles, hot=int(hot_slots), slots=int(slots),
                  layers=int(layers), slot_bytes=slot_bytes, t=t, dev=dev, numa=numa, granule=g, device_bytes=d_b,
                  host_bytes=h_b, vram_taken=vram_taken, counters={"hot_alloc": 0, "cold_active": 0, "probed": 0},
                  probes=[], zone=zone, cpu_view=bool(cpu_view), by_id=singles,
                  cpu_ids=_cpu_ids(runs, int(layers), int(slots), slot_bytes) if cpu_view else None)
    _STATE.pop("anchor", None), _STATE.pop("entry", None)
    if ap is not None:
        _per = sum(ln for _o, ln in zone["zones"][ANCHOR_ZONE]["pairs"][0])
        _STATE["anchor"] = {"plan": ap, "group_bytes": _per, "host_fixed": host_mapped - ap.boot * _per, "grows": 0, "shrinks": 0, "grow_ms_max": 0.0,
                            "failed": 0, "stranded": 0, "kept": 0, "capture_skips": 0, "give_req": 0}
        logger.info("%s ANCHOR-ZONE born: ids %d..%d in %d groups of %d ids (%.0f MiB each); %d group(s) pinned at the birth = %.0f MiB, %.0f MiB follow "
                    "the demand (headroom %d ids; %s=0 pins every anchor id at the birth)", MARK, ap.first, ap.cap, ap.groups, ap.group, _per / _MIB,
                    ap.boot, ap.boot * _per / _MIB, (ap.groups - ap.boot) * _per / _MIB, anchor_headroom(), ENV_ANCHOR_ELASTIC)
    konto_host("gdn_statecache", host_mapped, "pinned at the pool's birth (anchor / checkpoint ids; the seats' track zone is its own post)")
    logger.info("%s born: SSM state [%d layers x %d slots x %.2f MiB] = %.1f MiB -- ids 0..%d in VRAM %.1f MiB, ids %d..%d "
                "in pinned host RAM (NUMA %d) %.1f MiB, %d mapping runs, granule %d KiB; card VRAM taken by the mapping %s",
                MARK, int(layers), int(slots), slot_bytes / _MIB, nbytes / _MIB, int(hot_slots), d_b / _MIB,
                int(hot_slots) + 1, int(slots) - 1, numa, h_b / _MIB, len(runs), g >> 10,
                "n/a" if vram_taken is None else f"{vram_taken / _MIB:.1f} MiB")
    return t


def born_slots(entry: Any, slots: int, device: Any, hot_slots: int, **kw: Any) -> Tuple[Any, List[Any]]:
    """The pool with every slot in one piece (``entry``: formhp_one_piece.Entry): (the recurrent states ``[layers, slots, ...]``, [the convolutions' inputs ``[layers, slots, ...]``]), zeroed. ``kw`` as :func:`born_temporal`."""
    import torch

    raw = born_temporal(1, slots, (int(entry.bytes),), torch.uint8, device, hot_slots, one_piece=True, **kw)
    t = entry.view(raw, slots, "ssm")
    zones = (_STATE.get("zone") or {}).get("zones") or {}
    away = sum(ln for zn in zones.values() if zn["kind"] == "dev" for on, rs in zip(zn["mapped"], zn["pairs"]) if not on for _o, ln in rs)
    _STATE.update(entry=entry, t=t, raw=raw, device_bytes=int(_STATE["device_bytes"]) - away)
    logger.info("%s ONE-PIECE: a slot is %.0f MiB on pages of its own (%d layers: states %.2f MiB each, then the convolutions' inputs), ids 1..%d on the card%s, id 0 (nobody's) in host RAM but for its first page",
                MARK, entry.bytes / _MIB, entry.layers, entry.layer_bytes("ssm") / _MIB, int(hot_slots), " with pages for each" if not away else f", {away / _MIB:.0f} MiB of them come with the seats")
    return t, [entry.view(raw, slots, k) for k in entry.parts if k != "ssm"]


def born_pool(size: int, rows: int, params: Any, steps: Optional[int], device: Any, *, ring: int = 0, slots_kw: Optional[dict] = None, rows_kw: Optional[dict] = None) -> Optional[Any]:
    """The pool of ``size`` slots and ``rows`` rows of the check (one more of each is nobody's) with every slot and row in one piece, where the plan priced it so (:func:`wants_pool`); None = the caller makes its own.
    -> ``temporal`` / ``conv`` (list) of the slots, ``row_ssm`` / ``row_conv`` (list) of the rows, None without a check. Everything that can run at once has its pages: the recordings of the start use it all.
    ``ring`` > 0: the check keeps lists of so many updates and no states: ``row_ssm`` is None, ``lists`` = {the pool's field: ``[layers, rows, ...]``}. (The slots of a pool whose pages follow FORMHP-SEATS get theirs from there, for
    the recordings too: formhp_seats.capture_window.)"""
    geom = wants_pool(size)
    if geom is None or not geom.entry_bytes:
        return None
    from types import SimpleNamespace

    slot, row = _one.entries_of(params, int(steps or 0), int(geom.granule), int(ring or 0))
    if slot.bytes != int(geom.entry_bytes) or (0 if row is None else row.bytes) != int(geom.row_bytes):
        raise StateCacheError(f"{MARK}: the plan booked {geom.entry_bytes} B a slot and {geom.row_bytes} B a row of the check, the pool has {slot.bytes} and {0 if row is None else row.bytes}")
    t, conv = born_slots(slot, int(size) + 1, device, int(geom.hot_slots), planned_granule=int(geom.granule), zone_floor=int(geom.zone_floor), track_ids=int(geom.track_ids), by_id=not geom.seats, **(slots_kw or {}))
    if ring and row is not None:
        got = _one.born_seat_rows(row, int(rows) + 1, device, **(rows_kw or {}))
        return SimpleNamespace(temporal=t, conv=conv, row_ssm=None, row_conv=[v for k, v in got.items() if k not in _one.LISTS], lists={k: got.get(k) for k in _one.LISTS})
    row_ssm, row_conv = _one.born_rows(row, int(rows) + 1, int(rows), device, **(rows_kw or {})) if row is not None else (None, [])
    return SimpleNamespace(temporal=t, conv=conv, row_ssm=row_ssm, row_conv=row_conv, lists=None)


def one_piece() -> Optional[Any]:
    """The layout of a slot (formhp_one_piece.Entry) where the pool lies slot by slot, else None."""
    return _STATE.get("entry")


def by_id() -> bool:
    """Has every VRAM id a zone of its own (:func:`hot_zone`; FORMHP-SEAT-PAGES)?"""
    return bool(_STATE.get("by_id"))


def hot_zone(sid: int) -> str:
    """The zone of a VRAM id that has pages of its own (:func:`one_piece`)."""
    return f"hot{int(sid)}"


def hot_mapped() -> List[int]:
    """The VRAM ids whose pages stand (:func:`one_piece`)."""
    z = _STATE.get("zone")
    return [int(zn["first"]) for name, zn in z["zones"].items() if name.startswith("hot") and all(zn["mapped"])] if z and _STATE.get("entry") is not None else []


def layer_span(sid: int, name: str = "ssm") -> Tuple[int, int, int]:
    """(address of the first layer's state of slot ``sid``, bytes from one layer to the next, bytes of a layer), for who copies a slot through the CPU's view."""
    e = _STATE.get("entry")
    if e is None:
        sb = int(_STATE["slot_bytes"])
        return int(_STATE["ptr"]) + int(sid) * sb, int(_STATE["slots"]) * sb, sb
    n = e.layer_bytes(name)
    return int(_STATE["ptr"]) + int(sid) * e.bytes + e.parts[name][0], n, n


def away_ids() -> Set[int]:
    """The ids of the growth zones that have no pages at the moment."""
    z = _STATE.get("zone") or {"zones": {}}
    return {int(zn["first"]) + i for zn in z["zones"].values() for i in range(int(zn["ids"])) if not zn["mapped"][i // (int(zn["ids"]) // len(zn["mapped"]))]}


def _ids_with_pages() -> Tuple[int, int]:
    """(VRAM ids, host-RAM ids) that are free or somebody's. The others are neither: no count of the free ids knows them, and nobody holds them."""
    hot, away = int(_STATE["hot"]), away_ids()
    n = sum(1 for i in away if i <= hot)
    return hot - n, int(_STATE.get("slots", hot + 1)) - 1 - hot - (len(away) - n)


def zero_slots(keep_rows: int = 0, of: Any = None) -> bool:
    """Everything the slots ``[keep_rows, ...)`` with pages hold is zero (states and convolutions' inputs). False = no pool in one piece, or not that of the states ``of``: the caller does it."""
    e = _STATE.get("entry")
    if e is None or of is not None and int(of.data_ptr()) != int(_STATE["ptr"]):
        return False
    seats = sys.modules.get("flliper.srt.formhp_seats")
    if seats is not None:
        seats.pages_settled()                           # (pages on their way: which ones stand is known behind that)
    raw, end, away = _STATE["raw"].reshape(-1), int(_STATE["slots"]), away_ids()
    for sid in range(max(0, int(keep_rows)), end):
        if sid not in away:
            raw[sid * e.bytes: (sid + 1) * e.bytes].zero_()
    return True


def zone_state() -> Optional[dict]:
    """The born growth zones ({"step", "zones": {name: {"first", "ids", "pairs", "mapped", "kind"}}, ...}) or None. (The seats' of formhp_seats: a pool whose ids have a zone each has none of those, they are formhp_seat_pages'.)"""
    z = _STATE.get("zone")
    return z if z and not by_id() else None


def _zone(name: str) -> dict:
    z = _STATE.get("zone")
    if not z or name not in z["zones"]:
        raise StateCacheError(f"{MARK}: no growth zone '{name}' born")
    return z["zones"][name]


def zone_unmap(name: str, pair: int, *, driver: Any = None) -> int:
    """formhp-seats-1109: give seat pair ``pair`` (0 = the first pair of the zone) of zone ``name`` ("hot": VRAM; "track": pinned
    host RAM) back to the driver: ``cuMemUnmap`` of each layer's range (36 calls for a 36-layer model). The caller (the seats map
    thread) has fenced every reader of the pair's ids first -- no request holds one, no round that could read one is in flight.
    Returns the bytes released. Idempotent: an unmapped pair releases 0. A failure half way (review M7) leaves the pair UNMAPPED in
    the flag (nothing zeroes it) and names the ranges still mapped (``part``): ``zone_map`` then maps only the missing ranges."""
    zn = _zone(name)
    pair = int(pair)
    zn.setdefault("part", {})
    if not zn["mapped"][pair] and pair not in zn["part"]:
        return 0
    drv = driver if driver is not None else _driver()
    ptr = int(_STATE["ptr"])
    rs = zn["pairs"][pair]
    have = zn["part"].get(pair, [True] * len(rs))  # ranges currently mapped
    freed = 0
    try:
        for i, (off, ln) in enumerate(rs):
            if have[i]:
                drv.unmap(ptr + off, ln)
                have[i] = False
                freed += ln
    except Exception:
        zn["mapped"][pair] = False
        zn["part"][pair] = have
        raise
    zn["mapped"][pair] = False
    zn["part"].pop(pair, None)
    if name == ANCHOR_ZONE:
        _anchor_book("an anchor group went back to the OS")
    elif _STATE.get("entry") is not None and zn["kind"] == "dev":
        _STATE["device_bytes"] -= freed
    return freed


def zone_map(name: str, pair: int, *, driver: Any = None, zero: Any = None) -> int:
    """formhp-seats-1109: back seat pair ``pair`` of zone ``name`` again: ``cuMemCreate`` (device, or host-NUMA for "track") +
    ``cuMemMap`` + ``cuMemSetAccess`` per layer range, then ``zero(ptr, nbytes)`` over the pair's ranges (fresh pages carry no
    state: the SSM page of a new id must start at zero like ``born_temporal``'s). Returns the bytes mapped. A failed
    ``cuMemCreate`` (the card cannot back it) unwinds what it mapped of this pair and raises the driver's named error. A pair a failed
    unmap left partly mapped (``part``) maps only its missing ranges."""
    zn = _zone(name)
    pair = int(pair)
    if zn["mapped"][pair]:
        return 0
    drv = driver if driver is not None else _driver()
    ptr, dev, numa = int(_STATE["ptr"]), int(_STATE["dev"]), int(_STATE["numa"])
    on_dev = zn["kind"] == "dev"
    rs = zn["pairs"][pair]
    have = zn.setdefault("part", {}).get(pair, [False] * len(rs))
    done: List[int] = []
    cpu_fail = ""
    try:
        for i, (off, ln) in enumerate(rs):
            if have[i]:
                continue
            h = drv.create(ln, on_dev, dev if on_dev else numa)
            try:
                drv.map(ptr + off, ln, h)
            except Exception:
                drv.release(h)
                raise
            drv.release(h)
            drv.set_access(ptr + off, ln, dev)
            done.append(i)
            if not on_dev and _STATE.get("cpu_view"):
                # line l3 (G2): the CPU view of this pair's range too; a refusal leaves the pair's ids to the copy engine (cpu_view_ok)
                try:
                    drv.set_access_host(ptr + off, ln, dev, numa)
                except Exception as exc:  # noqa: BLE001 -- the device view of the pair stands
                    cpu_fail = f"{type(exc).__name__}: {exc}"
    except Exception:
        for i in done:  # unwind: the pair stays as it was, whole
            try:
                drv.unmap(ptr + rs[i][0], rs[i][1])
            except Exception:  # noqa: BLE001
                pass
        raise
    if zero is not None:
        for off, ln in rs:
            zero(ptr + off, ln)
    zn["mapped"][pair] = True
    zn["part"].pop(pair, None)
    if not on_dev and _STATE.get("cpu_view"):
        zn.setdefault("cpu", {})[pair] = not cpu_fail and not any(have)
        if cpu_fail:
            logger.warning("%s CPU-VIEW zone %s pair %d refused (%s): its ids keep the device view only", MARK, name, pair, cpu_fail)
    if name == ANCHOR_ZONE:
        _anchor_book("an anchor group was pinned")
    elif _STATE.get("entry") is not None and on_dev:
        _STATE["device_bytes"] += sum(ln for _o, ln in rs)
    return sum(ln for _o, ln in rs)


def zero_temporal_mapped(t: Any, keep_rows: int = 0) -> bool:
    """formhp-seats-1109 (review K3): zero the SSM table's slots ``[keep_rows, slots)`` EXCEPT the ids of unmapped growth-zone pairs. True = done; False = no zone is born
    on THIS tensor (the caller zeroes as before). Only the mapped intervals are written; both ends of every pair are granule exact."""
    z = _STATE.get("zone")
    if not z or int(t.data_ptr()) != int(_STATE.get("ptr", -1)):
        return False
    cut = []  # unmapped id ranges [lo, hi] inclusive
    for zn in z["zones"].values():
        width = zn["ids"] // len(zn["pairs"])
        for k, m in enumerate(zn["mapped"]):
            if not m:
                cut.append((zn["first"] + k * width, zn["first"] + (k + 1) * width - 1))
    start, end = max(0, int(keep_rows)), int(t.shape[1])
    pos = start
    for lo, hi in sorted(cut):
        if hi < pos:
            continue
        if lo > pos:
            t[:, pos:min(lo, end)].zero_()
        pos = max(pos, hi + 1)
    if pos < end:
        t[:, pos:end].zero_()
    return True


# ---------------------------------------------------------------------------------------------------------------------
# formhp-ankerzone-1130 (431): the anchor zone at run time
# ---------------------------------------------------------------------------------------------------------------------
def anchor_state() -> Optional[dict]:
    a = _STATE.get("anchor")
    return a if a else None


def _anchor_zone() -> Optional[dict]:
    z = _STATE.get("zone")
    return z["zones"].get(ANCHOR_ZONE) if z else None


def anchor_mapped_groups() -> int:
    """Groups pinned from the zone's bottom without a gap (the allocator's limit stands at exactly these)."""
    zn = _anchor_zone()
    m = 0
    for ok in (zn["mapped"] if zn else ()):
        if not ok:
            break
        m += 1
    return m


def anchor_bytes_to_come() -> int:
    """What the anchors' zone may still ask the driver for: its groups without pages."""
    a = _STATE.get("anchor")
    return 0 if not a else max(0, int(a["plan"].groups) - anchor_mapped_groups()) * int(a["group_bytes"])


def _anchor_book(why: str) -> None:
    a, zn = _STATE.get("anchor"), _anchor_zone()
    if a and zn is not None:
        konto_host("gdn_statecache", int(a["host_fixed"]) + sum(1 for m in zn["mapped"] if m) * int(a["group_bytes"]), why)


def _anchor_ready(m: int, cause: str, ms: float = 0.0, nbytes: int = 0, now: Optional[float] = None) -> int:
    """The scheduler's thread: groups up to ``m`` have pages, their ids can be drawn. -> ids added."""
    a, alloc = _STATE["anchor"], _STATE["allocator"]
    ap = a["plan"]
    had = alloc.zone_limit(ANCHOR_ZONE)
    had = ap.groups if had is None else (int(had) - ap.first + 1) // ap.group
    if m <= had:
        return 0
    alloc.set_zone_limit(None if m >= ap.groups else ap.limit_for(m), ap.cap, ANCHOR_ZONE)
    a["grows"] += m - had
    a["grow_t"] = time.monotonic() if now is None else now
    a["grow_ms_max"] = max(float(a["grow_ms_max"]), ms)
    logger.info("%s ANCHOR-ZONE GROW groups=%d..%d ids %d..%d mib=%.0f ms=%.1f pinned=%d/%d groups = %.0f MiB (%s)", MARK, had, m - 1,
                ap.limit_for(had) + 1, ap.limit_for(m), nbytes / _MIB, ms, m, ap.groups, m * a["group_bytes"] / _MIB, cause)
    return (m - had) * ap.group


def _anchor_pin(m: int, n: int, driver: Any, zero: Any) -> Tuple[int, int, float, Optional[BaseException]]:
    """The mapping thread (:func:`anchor_ahead`): pages for the groups ``m .. m + n - 1``, zero when this returns. -> (groups that have pages now, bytes, ms, what went wrong)."""
    import contextlib

    t0, done, nbytes, err = time.perf_counter(), m, 0, None
    real = driver is None and zero is None
    try:
        import torch

        with torch.cuda.device(_STATE["t"].device) if real else contextlib.nullcontext():
            for g in range(m, m + n):
                with _capture_gate("statecache-ahead") if real else contextlib.nullcontext():
                    nbytes += zone_map(ANCHOR_ZONE, g, driver=driver, zero=zero if zero is not None else _anchor_zero)
                    if real:
                        _STATE["anchor"]["stream"].synchronize()
                done = g + 1
    except Exception as exc:  # noqa: BLE001 -- the draw asks for itself then, and says it
        err = exc
    return done, nbytes, (time.perf_counter() - t0) * 1e3, err


def _capture_gate(what: str) -> Any:
    from flliper.srt.formhp_capture_gate import CAPTURE_GATE

    return CAPTURE_GATE.foreign(what)


def _anchor_settle(wait: bool) -> int:
    """The scheduler's thread: what the mapping thread has made ready joins the free ids; ``wait``: also what it is at. -> ids added."""
    a = _STATE["anchor"]
    job = a.get("job")
    if job is None or not (wait or job.done()):
        return 0
    a["job"] = None
    done, nbytes, ms, err = job.result()
    if err is not None:
        a["failed"] += 1
        a["retry_t"] = time.monotonic() + ANCHOR_RETRY_S
        logger.warning("%s ANCHOR-ZONE: no pages for a further state ahead of its draw (%s: %s; n=%d) -- a draw that finds none asks itself", MARK, type(err).__name__, err, a["failed"])
    return _anchor_ready(done, "ahead of the draws", ms, nbytes)


def anchor_ahead(now: Optional[float] = None, *, executor: Any = None, driver: Any = None, zero: Any = None) -> None:
    """Once a round, slots in one piece: fewer than :func:`anchor_headroom` states in host RAM are certainly free -> the next pages are made on the mapping thread, beside the rounds; the draw that needs them finds them. A state
    is pinned when a conversation needs it and not at the start for as many as there could ever be (28 or 58 MiB each)."""
    a, alloc = _STATE.get("anchor"), _STATE.get("allocator")
    if not a or alloc is None or _STATE.get("entry") is None:
        return
    _anchor_settle(False)
    ap, m = a["plan"], anchor_mapped_groups()
    short = anchor_headroom() - int(getattr(alloc, "_cold_lb", 0))
    if a.get("job") is not None or m >= ap.groups or short <= 0 or (time.monotonic() if now is None else float(now)) < float(a.get("retry_t", 0.0)):
        return
    if executor is None:
        from flliper.srt.pdflip.d_seat_vram import _lend_executor

        executor = _lend_executor()
    a["job"] = executor.submit(_anchor_pin, m, max(1, min(ap.groups - m, -(-short // ap.group))), driver, zero)


def _anchor_zero(ptr: int, nbytes: int) -> None:
    """Zero a freshly pinned range on the zone's OWN stream (``anchor_grow`` waits for that stream only, not for a forward in flight)."""
    import torch

    a = _STATE["anchor"]
    dev = _STATE["t"].device
    if a.get("stream") is None:
        a["stream"] = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(a["stream"]):
        torch.as_tensor(_CudaArray(ptr, nbytes, None), device=dev).zero_()


def anchor_grow(need_ids: int = 1, *, cause: str = "draw", driver: Any = None, zero: Any = None, now: Optional[float] = None) -> int:
    """THE DRAWING THREAD (the scheduler's): pin the next group(s) so that ``need_ids`` more anchor ids have pages, then raise the allocator's limit
    (sync-free: the ids join the free list). The pages are zeroed and the zero has RUN before an id is drawable. -> ids added; 0 = the zone is
    whole, a graph capture is recording, or the host could not pin the pages (named, counted, asked again after ``ANCHOR_RETRY_S`` -- the draw then
    evicts the tree's LRU state as it did before this zone)."""
    a, zn, alloc = _STATE.get("anchor"), _anchor_zone(), _STATE.get("allocator")
    if not a or zn is None or alloc is None:
        return 0
    ap = a["plan"]
    real = driver is None and zero is None
    if real:
        try:
            import torch

            if torch.cuda.is_current_stream_capturing():   # the zero kernels would be recorded into the graph
                a["capture_skips"] += 1
                return 0
        except Exception:  # noqa: BLE001
            pass
    got = _anchor_settle(True)          # (they are being made: waiting for them is shorter than beginning anew)
    m = anchor_mapped_groups()
    t = time.monotonic() if now is None else float(now)
    if got >= max(1, int(need_ids)) or m >= ap.groups or t < float(a.get("retry_t", 0.0)):
        return got
    n = max(1, min(ap.groups - m, -(-max(1, int(need_ids)) // ap.group)))
    t0 = time.perf_counter()
    done, nbytes, err = m, 0, None
    try:
        for g in range(m, m + n):
            nbytes += zone_map(ANCHOR_ZONE, g, driver=driver, zero=zero if zero is not None else _anchor_zero)
            done = g + 1
    except Exception as exc:  # noqa: BLE001 -- the host did not give the pages: named, the draw goes on as before the zone
        err = exc
    if real and done > m and a.get("stream") is not None:
        a["stream"].synchronize()   # the zero RAN: nothing a later copy writes into a new id can be zeroed behind it
    if err is not None:
        a["failed"] += 1
        a["retry_t"] = t + ANCHOR_RETRY_S
        logger.error("%s ANCHOR-ZONE GROW FAILED at group %d of %d (%s: %s) -- physical: the pinned host pages did not come from the driver (n=%d); the "
                     "draw evicts the tree's LRU state instead, the group is asked again in %.0f s (host RAM is no refusal rule)", MARK, done,
                     ap.groups, type(err).__name__, err, a["failed"], ANCHOR_RETRY_S)
        from flliper.srt.formhp_registered import refused_growth

        refused_growth("the states in host RAM", int(a["group_bytes"]), a["failed"], err)
    return got + (_anchor_ready(done, cause, (time.perf_counter() - t0) * 1e3, nbytes, t) if done > m else 0)


def _anchor_sync_all() -> None:
    import torch

    torch.cuda.synchronize()


def anchor_shrink(max_groups: int = 1, *, cause: str = "host", driver: Any = None, synchronize: Any = None, now: Optional[float] = None) -> int:
    """SCHEDULER THREAD, IDLE ROUND ONLY (nothing in flight; device reads allowed): give the zone's top group(s) back to the OS -- only a group
    whose ids are all free, and only while the ids that stay cover the headroom plus one group (else the next draw would pin it again). The
    allocator withholds the ids FIRST (``set_zone_limit``: refused when one is in use), then every queued kernel is waited for, then the pages go.
    -> bytes released."""
    a, zn, alloc = _STATE.get("anchor"), _anchor_zone(), _STATE.get("allocator")
    if not a or zn is None or alloc is None:
        return 0
    _anchor_settle(True)
    ap = a["plan"]
    freed, n, why = 0, 0, ""
    t0 = time.perf_counter()
    tn = time.monotonic() if now is None else float(now)
    for _ in range(max(1, int(max_groups))):
        m = anchor_mapped_groups()
        if m <= ap.boot:
            why = "the groups of the birth stay"
            break
        held = float(a.get("grow_t", -1e18)) + ANCHOR_GROW_HOLD_S - tn
        if held > 0:   # (437) a draw pinned a group moments ago: demand is live, the give waits
            a["held"] = int(a.get("held", 0)) + 1
            why = f"a group was pinned {ANCHOR_GROW_HOLD_S - held:.0f} s ago (held {ANCHOR_GROW_HOLD_S:.0f} s)"
            break
        try:
            alloc._reset_bounds()   # the exact free count (one device read: the round is idle)
            free_cold = int(getattr(alloc, "_cold_lb", 0))
        except Exception as exc:  # noqa: BLE001
            why = f"free count unreadable ({type(exc).__name__})"
            break
        if free_cold - ap.group < anchor_headroom() + ap.group:
            a["kept"] += 1
            why = f"{free_cold} host-RAM ids free: the group is needed"
            break
        if not alloc.set_zone_limit(ap.limit_for(m - 1), ap.cap, ANCHOR_ZONE):
            a["stranded"] += 1
            why = f"a live state holds an id of group {m - 1}"
            break
        try:
            (synchronize if synchronize is not None else _anchor_sync_all)()
            freed += zone_unmap(ANCHOR_ZONE, m - 1, driver=driver)
        except Exception as exc:  # noqa: BLE001 -- the ids stay withheld (``zone_unmap`` names what is still mapped: the next grow maps the rest)
            from flliper.srt.distributed.device_communicators.barlink_abort_gate import note_poison

            note_poison("formhp_statecache.anchor_shrink", exc)
            a["failed"] += 1
            why = f"unmap failed: {type(exc).__name__}: {exc}"
            break
        n += 1
        a["shrinks"] += 1
    logger.info("%s ANCHOR-ZONE GIVE groups=%d mib=%.0f ms=%.1f pinned=%d/%d groups = %.0f MiB (%s)%s", MARK, n, freed / _MIB,
                (time.perf_counter() - t0) * 1e3, anchor_mapped_groups(), ap.groups, anchor_mapped_groups() * a["group_bytes"] / _MIB, cause,
                f"; stopped: {why}" if why else "")
    return freed


def _anchor_map_all(cause: str) -> int:
    """Pin every group (the seats fall back to the whole pool). -> groups pinned from the bottom."""
    a = _STATE.get("anchor")
    if a:
        a["retry_t"] = 0.0
        anchor_grow(int(a["plan"].ids), cause=cause)
    return anchor_mapped_groups()


def anchor_host_give(need_bytes: int) -> int:
    """The Host-Konto's giver (ANY thread): a request only -- the scheduler thread's next idle tick serves it (``tick``). -> 0 (nothing is free yet;
    the post falls when the pages went)."""
    a = _STATE.get("anchor")
    if not a or anchor_mapped_groups() <= a["plan"].boot:
        return 0
    a["give_req"] = max(int(a.get("give_req", 0) or 0), int(need_bytes))
    return 0


def anchor_give_pending() -> bool:
    a = _STATE.get("anchor")
    return bool(a and a.get("give_req"))


def anchor_idle_poke(now: Optional[float] = None) -> bool:
    """The host-memory thread (every few seconds): the host is below its account's floor while groups above the birth's are pinned -> one give
    request (at most every ``ANCHOR_POKE_BACKOFF_S``: a group a live state holds would be asked forever). Never raises."""
    try:
        a = _STATE.get("anchor")
        if not a or a.get("give_req") or anchor_mapped_groups() <= a["plan"].boot:
            return False
        from flliper.srt import formhp_host_konto as _hk

        if not _hk.enabled():
            return False
        short = _hk.konto().shortfall()
        if not short or int(short) <= 0:
            return False
        t = time.monotonic() if now is None else float(now)
        if t < float(a.get("poke_t", -1e18)) + ANCHOR_POKE_BACKOFF_S:
            return False
        a["poke_t"] = t
        a["give_req"] = int(short)
        return True
    except Exception:  # noqa: BLE001 -- an attachment
        return False


def _anchor_serve_give(sched: Any) -> None:
    """``tick``: a standing give request is served in an idle round (one pass; a group that cannot go ends the request)."""
    a = _STATE.get("anchor")
    if not a or not a.get("give_req") or sched is None or not _idle(sched):
        return
    need, a["give_req"] = int(a["give_req"]), 0
    try:
        anchor_shrink(max(1, -(-need // max(1, int(a["group_bytes"])))), cause=f"the host is {need / _MIB:.0f} MiB below its account's floor")
    except Exception as exc:  # noqa: BLE001 -- named, the zone stays as it is
        logger.error("%s ANCHOR-ZONE GIVE failed: %s: %s", MARK, type(exc).__name__, exc)


def wants_pool(size: int) -> Optional[Any]:
    """The plan's placement when THIS pool (size ``size``) is the Form B host's GDN pool the plan priced with the state
    cache, else None (a peer, the draft, another size, the cache off)."""
    try:
        from flliper.srt.formhp_construct import get_process_boot

        got = get_process_boot()
    except Exception:  # noqa: BLE001
        return None
    if got is None or got[1] != "host":
        return None
    post = getattr(got[0], "gdn_post", None)
    sc = getattr(post, "statecache", None)
    if sc is None or int(size) != int(post.pool_slots):
        return None
    if _STATE:
        # one GDN pool per host process; a second pool of the same size is an unknown path -- the plain tensor, named
        logger.warning("%s: a second GDN pool of %d slots on the host -- built in VRAM as before (unpriced)", MARK,
                       int(size))
        return None
    return sc


def _planned_geom(req_to_token_pool: Any) -> Optional[Tuple[Any, str, Any]]:
    """(placement, role, post) when the boot plan priced FORMHP-STATECACHE for THIS process' GDN pool, else None."""
    try:
        from flliper.srt.formhp_construct import get_process_boot

        got = get_process_boot()
    except Exception:  # noqa: BLE001
        return None
    if got is None:
        return None
    post = getattr(got[0], "gdn_post", None)
    sc = getattr(post, "statecache", None)
    pool = getattr(req_to_token_pool, "mamba_pool", None)
    if sc is None or pool is None or int(getattr(pool, "size", -1)) != int(post.pool_slots):
        return None
    return sc, str(got[1]), post


def _tree_evictor(req_to_token_pool: Any):
    """``evict(n)`` -> tree states evicted (the LRU mamba eviction every allocation site already runs on a None draw);
    0 while no tree is bound (boot)."""

    def evict(n: int) -> int:
        tree = getattr(req_to_token_pool, "tree_cache", None)
        if tree is None or int(n) <= 0:
            return 0
        from flliper.srt.mem_cache.base_prefix_cache import EvictParams

        res = tree.evict(EvictParams(num_tokens=0, mamba_num=int(n)))
        return int(getattr(res, "mamba_num_evicted", 0) or 0) if res is not None else 0

    return evict


def declare_zones(alloc: Any, zone_floor: int, hot_slots: int, track_ids: int, anchor: Optional[AnchorPlan] = None) -> None:
    """formhp-seats-1109: the allocator withholds the ids of the (unmapped) growth zones from the first draw on: hot ``zone_floor+1..hot_slots`` and the first
    ``track_ids`` host-RAM ids behind them. Boot: every id is free, the one device read of the lowering is a no-wait."""
    if int(zone_floor) > 0 and int(zone_floor) < int(hot_slots):
        alloc.set_zone_limit(int(zone_floor), int(hot_slots), "hot")
    if int(track_ids) > 0:
        alloc.set_zone_limit(int(hot_slots), int(hot_slots) + int(track_ids), "track")
    if anchor is not None:   # formhp-ankerzone-1130: the HOST's ids above the groups of the birth have no pages yet (a peer's zero-byte pool declares none)
        alloc.set_zone_limit(int(anchor.limit_for(anchor.boot)), int(anchor.cap), ANCHOR_ZONE)
    _DECLARED.append((alloc, int(zone_floor), int(hot_slots), int(track_ids), anchor))


#: every allocator whose zones were declared (the host's AND the peers' replicas): ``undeclare_zones`` gives their ids back (the fallbacks, review A2)
_DECLARED: list = []


def undeclare_zones() -> int:
    """formhp-seats-1109 (review A1/A2): the seats are NOT engaging -- every declared allocator (host and peers: replicas draw the same ids) gets its zones' ids back. The pages
    of the host's zones are mapped by the caller (``formhp_seats.map_all_zones``); a peer's pools hold none. -> allocators released."""
    n = 0
    for alloc, floor, hot, trk, *_rest in list(_DECLARED):
        try:
            _anc = _rest[0] if _rest else None
            if _anc is not None:   # formhp-ankerzone-1130: the whole pool again -- the pages first, then the ids (never an id without a page)
                _m = _anchor_map_all("the seats fall back to the whole pool")
                alloc.set_zone_limit(None if _m >= _anc.groups else _anc.limit_for(_m), int(_anc.cap), ANCHOR_ZONE)
            alloc.zone_unpend()
            if floor > 0 and floor < hot:
                alloc.set_zone_limit(None, hot, "hot")
            if trk > 0:
                alloc.set_zone_limit(None, hot + trk, "track")
            n += 1
        except Exception:  # noqa: BLE001 -- named by the caller's line
            logger.exception("%s undeclare_zones failed", MARK)
    _DECLARED.clear()
    return n


def engage(req_to_token_pool: Any) -> Optional[str]:
    """After the pools exist (next to the KV boot cap): the allocator hands hot ids to active states, then the boot
    self-test. Returns the self-test line (the host) or the peer line, None when the plan priced no placement here.

    A peer (zero-byte GDN pool) sets the same hot limit: its allocator then draws the same ids as the host's, the
    replicas stay identical until the detach. The host whose plan priced the placement but whose pool was NOT born with
    it refuses by name: the budget charged only the hot range, the whole tensor would sit in VRAM unpriced."""
    if _STATE.get("allocator") is not None:
        return None
    if not _STATE:
        planned = _planned_geom(req_to_token_pool)
        if planned is None:
            return None
        sc, role, post = planned
        if role == "host":
            raise StateCacheError(f"{MARK}: the plan priced the host-RAM placement ({post.pool_slots} slots, hot ids "
                                  f"0..{sc.hot_slots}) but the GDN pool was born whole in VRAM (no birth hook reached) -- "
                                  "its SSM pages would sit on the card unpriced. FLLIPER_FORMHP_STATECACHE=0 books it whole")
        alloc = getattr(req_to_token_pool, "mamba_allocator", None)
        if alloc is None or not hasattr(alloc, "set_hot_limit"):
            return None
        alloc.set_hot_limit(int(sc.hot_slots))
        declare_zones(alloc, int(getattr(sc, "zone_floor", 0) or 0), int(sc.hot_slots), int(getattr(sc, "track_ids", 0) or 0))  # same ids as the host: replicas
        try:   # formhp-ankerzone-1130: the host draws the LOWEST free anchor id (its zone's top stays free); the replica keeps the same order, every id (zero bytes)
            _g = post.geometry
            if int(getattr(sc, "entry_bytes", 0) or 0) > 0:
                alloc.set_cold_low_first(True), alloc.set_seat_lowest(True)
            if hasattr(alloc, "set_cold_low_first") and anchor_plan(int(post.pool_slots) + 1, int(sc.hot_slots), int(getattr(sc, "track_ids", 0) or 0),
                                                                    int(_g.ssm_slot_bytes) // max(1, int(_g.layers)), int(sc.granule)) is not None:
                alloc.set_cold_low_first(True)
        except Exception as exc:  # noqa: BLE001 -- named: the replica's order would differ from the host's
            logger.error("%s peer: the anchor zone's draw order could not be set (%s: %s)", MARK, type(exc).__name__, exc)
        line = (f"{MARK} peer: the GDN allocator keeps the host's id order (hot ids 1..{int(sc.hot_slots)} first, "
                f"{post.pool_slots} slots) -- the replicas draw the same ids")
        logger.info(line)
        return line
    alloc = getattr(req_to_token_pool, "mamba_allocator", None)
    pool = getattr(req_to_token_pool, "mamba_pool", None)
    t = getattr(getattr(pool, "mamba_cache", None), "temporal", None)
    if alloc is None or pool is None or t is None or int(t.data_ptr()) != int(_STATE["ptr"]):
        raise StateCacheError(f"{MARK}: the GDN pool's SSM tensor is not the one born with the host-RAM placement "
                              f"(allocator={type(alloc).__name__}) -- FLLIPER_FORMHP_STATECACHE=0 boots the old pool")
    if not hasattr(alloc, "set_hot_limit"):
        raise StateCacheError(f"{MARK}: the GDN allocator {type(alloc).__name__} cannot hand out hot ids")
    alloc.set_hot_limit(int(_STATE["hot"]))
    if _STATE.get("entry") is not None:
        alloc.set_seat_lowest(True)
    _z = _STATE.get("zone")
    if _z:  # the growth zones are born unmapped: their ids are not drawable until a seat maps their pair (formhp_seats)
        _an = _STATE.get("anchor")
        if _an and not (hasattr(alloc, "set_cold_grow") and hasattr(alloc, "set_cold_low_first")):
            raise StateCacheError(f"{MARK}: the anchor zone was born with unpinned groups but the GDN allocator {type(alloc).__name__} cannot follow it "
                                  f"-- {ENV_ANCHOR_ELASTIC}=0 pins every anchor id at the birth")
        declare_zones(alloc, int(_z["floor"]), int(_STATE["hot"]), int(_z["zones"]["track"]["ids"]) if "track" in _z["zones"] else 0,
                      anchor=_an["plan"] if _an else None)
        if _an:   # formhp-ankerzone-1130 (431): a snapshot / anchor draw pins the next group before it would evict; the Host-Konto may ask free groups back
            alloc.set_cold_low_first(True)
            alloc.set_cold_grow(anchor_grow, anchor_headroom() if _STATE.get("entry") is None else 0)      # (in one piece: ahead of the draws, :func:`anchor_ahead`)
            try:
                from flliper.srt import formhp_host_konto as _hk

                if _hk.enabled():
                    _hk.konto().register_giver("gdn_statecache", anchor_host_give, 0.5)
            except Exception:  # noqa: BLE001 -- a ledger, never the pool
                pass
    if hasattr(alloc, "set_cold_strict"):
        alloc.set_cold_strict(strict_now, _tree_evictor(req_to_token_pool))
    _STATE["allocator"], _STATE["pool"] = alloc, pool
    line = selftest(pool)
    logger.info(line)
    return line


def _pattern(like: Any) -> Any:
    """A deterministic, non-constant slot pattern in the slot's own dtype, built without a float32 transient: 251
    distinct values repeated (1.5 MiB for a Qwen3.8-Flash-Next slot)."""
    import torch

    n = int(like.numel())
    base = torch.arange(251, device=like.device, dtype=torch.float32).sub_(125.0).mul_(0.0078125).to(like.dtype)
    reps = -(-n // 251)
    return base.repeat(reps)[:n].view_as(like)


def _gdn_step_check(t: Any, hot_id: int, cold_id: int) -> str:
    """Review Q1 SOLL-6: one real GDN decode step (the Triton ``fused_sigmoid_gating_delta_rule_update`` the decode path
    runs: it reads the slot's state and writes it back in place) on a VRAM id and on a host-RAM id from the same state
    and the same inputs -- outputs and written states must agree bit for bit. Raises on a mismatch; a kernel that
    cannot run here (import / shape) is named in the returned text, not a refusal."""
    import torch

    layer = t[0]
    if layer.dim() != 4 or int(layer.shape[-1]) != int(layer.shape[-2]):
        return f"gdn step skipped (state layout {tuple(layer.shape[1:])} not [HV, D, D])"
    apart = int(layer.stride(0)) != int(layer[0].numel())        # slots in one piece: the kernel that takes the distance from one to the next
    try:
        if apart:
            from flliper.srt.layers.attention.fla.fused_recurrent import fused_recurrent_gated_delta_rule_packed_decode as packed
        else:
            from flliper.srt.layers.attention.fla.fused_sigmoid_gating_recurrent import fused_sigmoid_gating_delta_rule_update as step
    except Exception as exc:  # noqa: BLE001
        return f"gdn step skipped ({type(exc).__name__}: {exc})"
    dev, hv, d = layer.device, int(layer.shape[1]), int(layer.shape[-1])
    gen = torch.Generator(device=dev)
    gen.manual_seed(1029)

    def rnd(*shape, dtype=torch.bfloat16, scale=1.0):
        return (torch.randn(*shape, generator=gen, device=dev, dtype=torch.float32) * scale).to(dtype)

    init = rnd(hv, d, d, dtype=layer.dtype, scale=0.05)
    q, k, v = rnd(1, 1, hv, d), rnd(1, 1, hv, d), rnd(1, 1, hv, d)
    a, b = rnd(1, hv), rnd(1, hv)
    a_log, dt_bias = rnd(hv, dtype=torch.float32, scale=0.5), rnd(hv, dtype=torch.float32, scale=0.5)
    cu = torch.tensor([0, 1], device=dev, dtype=torch.int32)
    outs = []
    try:
        for sid in (hot_id, cold_id):
            layer[sid].copy_(init)
            at = torch.tensor([sid], device=dev, dtype=torch.int32)
            if apart:
                o = torch.empty((1, 1, hv, d), dtype=v.dtype, device=dev)
                packed(mixed_qkv=torch.cat([x.reshape(1, -1) for x in (q, k, v)], dim=1), a=a, b=b, A_log=a_log, dt_bias=dt_bias, scale=d ** -0.5, initial_state=layer, out=o,
                       ssm_state_indices=at, use_qk_l2norm_in_kernel=True)
            else:
                o = step(A_log=a_log, a=a, dt_bias=dt_bias, softplus_beta=1.0, softplus_threshold=20.0, q=q, k=k, v=v, b=b,
                         initial_state_source=layer, initial_state_indices=at, cu_seqlens=cu, use_qk_l2norm_in_kernel=True)
            outs.append(o)
        torch.cuda.current_stream(dev).synchronize()
    except Exception as exc:  # noqa: BLE001 -- the kernel did not run: named, the copy checks still stand
        layer[hot_id].zero_()
        layer[cold_id].zero_()
        return f"gdn step skipped ({type(exc).__name__}: {exc})"
    same_out = bool(torch.equal(outs[0], outs[1]))
    same_state = bool(torch.equal(layer[hot_id], layer[cold_id]))
    moved = not bool(torch.equal(layer[hot_id], init))
    layer[hot_id].zero_()
    layer[cold_id].zero_()
    if not (same_out and same_state and moved):
        raise StateCacheError(f"{MARK} SELFTEST FAILED: one GDN decode step on host-RAM id {cold_id} against VRAM id "
                              f"{hot_id}: output {'equal' if same_out else 'DIFFERS'}, written state "
                              f"{'equal' if same_state else 'DIFFERS'}{'' if moved else ', the state was not written'} "
                              "-- FLLIPER_FORMHP_STATECACHE=0 boots the old all-VRAM pool")
    return f"gdn decode step on ids {hot_id} (VRAM) / {cold_id} (host RAM) bit-exact (output + written state)"


def selftest_ids(state: Mapping[str, Any]) -> Tuple[int, int, int, str]:
    """(hot id, host-RAM id, second host-RAM id, skip reason) the boot self-test copies between. With the growth zones BORN UNMAPPED (formhp-seats-1109, review K1) the
    topmost hot id and the first host-RAM ids are virtual addresses without pages until a seat maps their pair: the hot id is the last FIXED one (``zone["floor"]``), the
    host-RAM ids are the highest ones behind the "track" zone. Fewer than two such ids: skipped, named (never a write into an unmapped range)."""
    hot, slots = int(state["hot"]), int(state["slots"])
    z = state.get("zone")
    dst, fixed_cold_from = hot, hot
    if z:
        dst = int(z["floor"]) if int(z["floor"]) > 0 and int(z["floor"]) < hot else hot
        trk = z["zones"].get("track")
        if trk:
            fixed_cold_from = int(trk["first"]) + int(trk["ids"]) - 1  # the last id of the track zone: every id above it is a fixed, mapped host-RAM id
    cold = slots - 1
    cold2 = cold - 1
    anc = z["zones"].get(ANCHOR_ZONE) if z else None
    if anc:   # formhp-ankerzone-1130: the pool's top ids have no pages yet -- the first group of the birth is pinned
        cold, cold2 = int(anc["first"]) + 1, int(anc["first"])
    if cold2 <= fixed_cold_from:
        return dst, cold, cold2, (f"fewer than two mapped host-RAM slots (pool {slots} slots, hot ids 0..{hot}, the track zone ends at id {fixed_cold_from})"
                                  if z else f"fewer than two host-RAM slots (pool {cold} slots, hot ids 0..{hot})")
    return dst, cold, cold2, ""


def selftest(pool: Any) -> str:
    """Both ways of the placement through the pool's own ``copy_from`` (index kernels, the paths the tree uses): a pattern
    written into the LAST host-RAM slot, copied host RAM -> VRAM (the prefix-resume COW, H2D) into the last hot id, then
    VRAM -> host RAM (a donation / track snapshot, D2H) into the second-to-last host-RAM slot; every copy compared bit
    for bit on the device, layer by layer, in the slot's dtype (no float32 copy of the state, review Q1 SOLL-1). Then
    one real GDN decode step on a VRAM and a host-RAM id (SOLL-6). All slots zeroed again. Raises on a mismatch. Run at
    boot on the real path (``engage``)."""
    import torch

    t = pool.mamba_cache.temporal
    hot = int(_STATE["hot"])
    dst, cold, cold2, skip = selftest_ids(_STATE)
    if skip:
        line = f"{MARK} selftest skipped: {skip}"
        _STATE["selftest"] = line
        return line
    dev = t.device
    stream = torch.cuda.current_stream(dev)
    pat = _pattern(t[0, 0])
    for layer in range(int(t.shape[0])):
        t[layer, cold].copy_(pat)
    ix = {k: torch.tensor([v], device=dev, dtype=torch.int64) for k, v in (("cold", cold), ("dst", dst),
                                                                             ("cold2", cold2))}
    stream.synchronize()
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    ev[0].record(stream)
    pool.copy_from(ix["cold"], ix["dst"])  # host RAM -> VRAM
    ev[1].record(stream)
    pool.copy_from(ix["dst"], ix["cold2"])  # VRAM -> host RAM
    ev[2].record(stream)
    ev[2].synchronize()
    ms_in, ms_out = float(ev[0].elapsed_time(ev[1])), float(ev[1].elapsed_time(ev[2]))
    bad = []
    for name, sid in ((f"host-RAM slot {cold} as written", cold), (f"VRAM slot {dst} after the copy in", dst),
                      (f"host-RAM slot {cold2} after the copy out", cold2)):
        if not all(bool(torch.equal(t[layer, sid], pat)) for layer in range(int(t.shape[0]))):
            bad.append(name)
    for sid in (cold, dst, cold2):
        t[:, sid].zero_()
    try:
        pool.clear_slots(torch.tensor([cold, dst, cold2], device=dev, dtype=torch.int64))
    except Exception:  # noqa: BLE001 -- the conv / sibling rows were zeroed by the copies of zero rows anyway
        pass
    stream.synchronize()
    if bad:
        raise StateCacheError(f"{MARK} SELFTEST FAILED: the pattern came back wrong in {', '.join(bad)} -- "
                              "FLLIPER_FORMHP_STATECACHE=0 boots the old all-VRAM pool")
    gdn = _gdn_step_check(t, dst, cold)
    del pat
    try:
        torch.cuda.empty_cache()  # the self-test's few MiB of transients go back (nothing of them stays reserved)
    except Exception:  # noqa: BLE001
        pass
    mib = int(_STATE["layers"]) * int(_STATE["slot_bytes"]) / _MIB

    def _rate(ms: float) -> float:
        return mib / 1024.0 / max(ms / 1000.0, 1e-9)

    _STATE["selftest_ms"] = (ms_in, ms_out)
    taken = _STATE.get("vram_taken")
    line = (f"{MARK} selftest ok: {mib:.1f} MiB state host RAM -> VRAM (slot {cold} -> {dst}) {ms_in:.2f} ms "
            f"({_rate(ms_in):.1f} GiB/s), VRAM -> host RAM (slot {dst} -> {cold2}) {ms_out:.2f} ms "
            f"({_rate(ms_out):.1f} GiB/s), bit-exact; {gdn}; VRAM {_STATE['device_bytes'] / _MIB:.1f} MiB for ids "
            f"0..{hot} (card VRAM taken {'n/a' if taken is None else f'{taken / _MIB:.1f} MiB'}), pinned host RAM "
            f"{_STATE['host_bytes'] / _MIB:.1f} MiB for ids {hot + 1}..{cold}")
    _STATE["selftest"] = line
    return line


# ---------------------------------------------------------------------------------------------------------------------
# instruments: hot allocations whose id came out cold (hot ids exhausted or a missed active site) -- read lazily, the
# allocator never waits on the device for it
# ---------------------------------------------------------------------------------------------------------------------
_PROBE_MAX = 64


def note_hot_alloc(ids: Any) -> None:
    """``MambaSlotAllocator.alloc_hot`` result: copied to pinned host memory without a wait, judged later."""
    st = _STATE
    if not st:
        return
    try:
        import torch

        st["counters"]["hot_alloc"] += int(ids.numel())
        if len(st["probes"]) >= _PROBE_MAX:
            return
        if ids.is_cuda:
            buf = _gated_pin(torch.empty, ids.shape, dtype=ids.dtype, what="formhp_statecache.note_hot_alloc")
            buf.copy_(ids, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record()
            st["probes"].append((ev, buf))
        else:
            st["probes"].append((None, ids.clone()))
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _drain_probes() -> None:
    st = _STATE
    keep = []
    for ev, buf in st.get("probes", ()):
        if ev is not None and not ev.query():
            keep.append((ev, buf))
            continue
        vals = [int(v) for v in buf.reshape(-1).tolist()]
        st["counters"]["probed"] += len(vals)
        st["counters"]["cold_active"] += sum(1 for v in vals if v > int(st["hot"]))
        # formhp-seatmap-1113 v2 (A1): of the active draws that overflowed the hot ids, those that landed in the seat pairs' TRACK zone (a shrink pair's host ids: the draw order keeps
        # them behind the permanent host ids; this counts the draws the lagged probes saw, a sample like ``cold_active``)
        _tz = ((st.get("zone") or {}).get("zones") or {}).get("track")
        if _tz is not None:
            _lo = int(_tz["first"])
            _hi = _lo + int(_tz["ids"]) - 1
            st["counters"]["hot_overflow_into_zone"] = st["counters"].get("hot_overflow_into_zone", 0) + sum(1 for v in vals if _lo <= v <= _hi)
    st["probes"] = keep


def status_line(tree: Any = None, sched: Any = None) -> Optional[str]:
    """The placement's state from the lagged census (no device wait): free hot / host-RAM ids, the reclaim, the cold
    actives the probes saw. With the tree: who holds the ids (``mamba_evict_probe.holder_text``: one LRU walk, read only,
    once per line)."""
    st = _STATE
    if not st or st.get("allocator") is None:
        return None
    _drain_probes()
    alloc = st["allocator"]
    c = st["counters"]
    cv = st.get("census_vals")
    free = f"free hot {cv[0]} host-RAM {cv[1]}" if cv is not None else f"free total {alloc.available_size()}"
    sc = dict(getattr(alloc, "_strict_counters", None) or {})
    last = st.get("reclaim_last")
    last_s = "-" if last is None else f"{last[3]:.1f} ms ({last[0]}: moved {last[1]}, evicted {last[2]})"
    holders = ""
    if tree is not None:
        try:
            from flliper.srt.mem_cache import mamba_evict_probe as _mep

            n_hot, n_host = _ids_with_pages()
            host_used = hot_used = None
            if cv is not None:
                hot_used, host_used = max(0, n_hot - int(cv[0])), max(0, n_host - int(cv[1]))
            holders = " " + _mep.holder_text(tree, host_ids_used=host_used, hot_ids_used=hot_used,
                                             active_reqs=_active_holders(sched) if sched is not None else None)
        except Exception:  # noqa: BLE001 -- an instrument
            holders = " holders=?"
    return (f"{MARK} hot ids 1..{st['hot']} VRAM, ids {st['hot'] + 1}..{st['slots'] - 1} host RAM; {free}; "
            f"strict={'on' if strict_now() else 'off'} strict_evicted={sc.get('strict_evicted', 0)} "
            f"strict_short={sc.get('strict_short', 0)} bounds hot>={getattr(alloc, '_hot_lb', '?')} "
            f"host-RAM>={getattr(alloc, '_cold_lb', '?')}; leak_est={st.get('leak_est', '?')} reclaim runs="
            f"{c.get('reclaim_runs', 0)} empty={c.get('reclaim_empty', 0)} moved={c.get('reclaim_moved', 0)} "
            f"evicted={c.get('reclaim_evicted', 0)} ms_total={c.get('reclaim_ms', 0.0):.1f} last={last_s} empty_streak={int(st.get('reclaim_empty_streak', 0) or 0)}; "
            f"hot_alloc={c['hot_alloc']} probed={c['probed']} cold_active={c['cold_active']} (an active state in host "
            f"RAM: correct, slower)" + holders)


_LINE_EVERY_S = 60.0
#: the lagged free-id census is issued every tick once the previous one has landed (two reductions + one 16-byte async
#: copy); its answer refreshes the allocator's STRICT bounds and the reclaim's leak estimate
_CENSUS_EVERY_S = 0.0
#: reclaim refusals / failures logged at most this many times (then every power of two)
_LOG_FIRST = 8


def _census_issue(st: dict, now: float) -> None:
    """(free hot ids, free host-RAM ids) of the allocator's free list into pinned host memory -- queued, never waited on;
    ``_census_read`` takes it once its event has completed. The allocator's draw/evict counters at the issue go with it
    (``note_census`` subtracts what came after)."""
    import torch

    alloc = st["allocator"]
    fs = alloc.free_slots
    hl = int(st["hot"])
    mark = alloc.census_mark() if hasattr(alloc, "census_mark") else None
    vals = torch.stack(((fs <= hl).sum(), (fs > hl).sum()))
    if fs.is_cuda:
        buf = st.get("census_buf")
        if buf is None:
            buf = st["census_buf"] = _gated_pin(torch.zeros, 2, dtype=torch.int64, what="formhp_statecache._census_issue")
        buf.copy_(vals, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        st["census"] = (ev, buf, now, mark)
    else:
        st["census"] = (None, vals.clone(), now, mark)
    st["census_t"] = now


def _census_read(st: dict) -> Optional[Tuple[int, int, float]]:
    c = st.get("census")
    if c is None:
        return None
    ev, buf, t_issued, mark = c
    if ev is not None and not ev.query():
        return None
    st["census"] = None
    hot_free, cold_free = int(buf[0]), int(buf[1])
    st["census_vals"] = (hot_free, cold_free, t_issued)
    alloc = st["allocator"]
    if mark is not None and hasattr(alloc, "note_census"):
        alloc.note_census(hot_free, cold_free, mark)
    return hot_free, cold_free, t_issued


# ---------------------------------------------------------------------------------------------------------------------
# formhp-s3b-1105 (FORMHP-STATECACHE-CENSUS-SIDE): the lagged census as a side job of FORMHP-ROUND-SIDE.
# ROUNDGAP 230cz (601ddeb6b5, 05.11.): kv_statecache 0.37-0.66 ms per round (p50 of 64-gap windows), max 10 ms -- the in-path
# census launched five kernels (two compares, two sums, a stack), a pinned D2H copy and an event per tick on the scheduler thread, and
# read the previous answer back (two pinned indexings). Design rules §3c: device work between two rounds is a side job.
# Now: at the round boundary the job's ``state_fn`` takes only references (the free list tensor, its host-side length, the
# allocator's draw/evict mark) and records one event on the scheduler's stream -- and only when the previous census has been taken
# (one in flight, as before) and at least FLLIPER_FORMHP_STATECACHE_CENSUS_SIDE_MS (default 20 = the side thread's floor) has passed.
# The side thread waits for that event on ITS stream, counts the free hot ids (one compare + one sum; the free host-RAM ids are the
# list's length minus that -- the same number the second reduction gave), copies the 8 bytes into pinned memory and synchronises its
# own stream. The boundary takes the answer (one store); ``tick`` applies it exactly as before (``note_census`` with the mark of
# the issue, the leak estimate, the idle reclaim, the status line). Decision-identical: the census answers "free ids as of the mark"
# and ``note_census`` subtracts what came after the mark, whichever thread counted -- the answer is lagged before and after.
# The free list is never written in place (every allocator change builds a new tensor or a new view), so the referenced tensor is
# exactly the list as of the mark. Switch FLLIPER_FORMHP_STATECACHE_CENSUS_SIDE (default ON; 0 = the in-path census as before).
# A host-resident list (CPU desk) or FORMHP-ROUND-SIDE off keeps the in-path census (no device work there / no side thread);
# a side job the worker disabled (3 failures) falls back to the in-path census, named once.
#
# formhp-a2-sc-census-1108 (Auflage A2 aus): the issue gate is an EVENT, not the window. The census
# answer changes exactly when the allocator's free list changes: every allocator change builds a new tensor or a new view (mamba.py) and every
# draw / eviction moves the census mark. ``state_fn`` issues a new part when the free-list OBJECT or the MARK differs from the last issued one
# AND the previous census has been counted (one in flight, as before); unchanged list + mark = the same part object = ``publish_state`` sees no
# change = no side wake. The old window (>= FLLIPER_FORMHP_STATECACHE_CENSUS_SIDE_MS since the last issue) repeated censuses whose answer could
# not have changed -- between two bursts that was a steady ~50 wakes/min*s of the side thread for equal numbers. One safety net stays and it is
# an event itself: EACH APPLIED census arms ONE delayed look (``kick(after_s=_CS_SAFETY_S)``, counted ``armed``) so a lost wake or the single
# side thread held by another job cannot strand the census beyond _CS_SAFETY_S; no further look follows while nothing lands, so it is not a
# cadence. Switch FLLIPER_FORMHP_SC_CENSUS_EVENTS (default ON; 0 = the old window). FEATURE-EFFECT statecache-census-side names
# wakes_per_min / reads_per_min per window (before: a boot with the switch at 0 or a boot before this commit).
# ---------------------------------------------------------------------------------------------------------------------
ENV_CENSUS_SIDE = "FLLIPER_FORMHP_STATECACHE_CENSUS_SIDE"
ENV_CENSUS_SIDE_MS = "FLLIPER_FORMHP_STATECACHE_CENSUS_SIDE_MS"
ENV_CENSUS_SIDE_EVENTS = "FLLIPER_FORMHP_SC_CENSUS_EVENTS"
CENSUS_SIDE_JOB = "sc-census"
CENSUS_SIDE_MARK = "FORMHP-STATECACHE-CENSUS-SIDE"
CENSUS_SIDE_FE = "statecache-census-side"
CENSUS_SIDE_TARGET_MS = 0.05


def census_side_on(env: Optional[Mapping[str, str]] = None) -> bool:
    return _env_on(os.environ if env is None else env, ENV_CENSUS_SIDE, True)


def census_events_on(env: Optional[Mapping[str, str]] = None) -> bool:
    """formhp-a2-sc-census-1108: event form of the census issue gate (default on); 0 = the old time window."""
    return _env_on(os.environ if env is None else env, ENV_CENSUS_SIDE_EVENTS, True)


#: One delayed safety look per APPLIED census (formhp-a2-sc-census-1108). Long against everything it guards (a census count takes ms, a
#: round tens of ms); it bounds the damage of a lost wake / of the single side thread being held by another job. Re-armed only BY an
#: applied result, so between bursts it stops after one look -- a safety net, not a cadence.
_CS_SAFETY_S = 2.0


def _census_side_period_s(env: Optional[Mapping[str, str]] = None) -> float:
    e = os.environ if env is None else env
    try:
        return max(0.0, float(e.get(ENV_CENSUS_SIDE_MS, "") or 20.0) / 1e3)
    except ValueError:
        return 0.02


def _cs(st: dict) -> dict:
    cs = st.get("cs")
    if cs is None:
        cs = st["cs"] = {"mode": None, "part": None, "done": None, "result": None, "stream": None, "buf": None,
                         "period_s": _census_side_period_s(),
                         # formhp-a2-sc-census-1108: the issued part's free-list identity and mark -- the event the next issue waits for
                         "last_fs": None, "last_mark": None, "fe_last": {}, "win_t": None, "win_last": None,
                         # formhp-a2-review-1108: the switch read once (state_fn runs at every boundary -- no env read there)
                         "events": census_events_on(),
                         "stats": {"issued": 0, "side_results": 0, "taken": 0, "path_ms": 0.0, "path_n": 0, "side_ms": 0.0,
                                   "wakes": 0, "armed": 0}}
    return cs


def _cs_record() -> Any:
    """Round boundary: one event on the scheduler's current stream -- a record, never a wait."""
    import torch

    ev = torch.cuda.Event()
    ev.record()
    return ev


def _cs_state(sched: Any) -> Any:
    """``state_fn`` of the side job (scheduler thread, round boundary): references only, a new part (= one event record) only when the
    previous census has been counted by the side thread AND the answer can have changed: the free list is a new object or the allocator's
    mark moved (formhp-a2-sc-census-1108 -- every allocator change builds one of the two, see the block above; with
    FLLIPER_FORMHP_SC_CENSUS_EVENTS=0 the old >= period_s window decides). Else the same part object (``publish_state`` sees no change:
    no side wake, the census answer of the last issue still stands -- ``note_census`` subtracts draws/evictions made after its mark)."""
    st = _STATE
    cs = st.get("cs")
    alloc = st.get("allocator") if st else None
    if cs is None or alloc is None:
        return None
    part = cs["part"]
    if part is not None and cs["done"] is not part:
        return part                       # one in flight: the side thread has not counted it yet
    fs = alloc.free_slots
    mark = alloc.census_mark() if hasattr(alloc, "census_mark") else None
    now = time.monotonic()
    if cs["events"]:
        changed = part is None or cs["last_fs"] is not fs or cs["last_mark"] != mark
    else:                                  # old form: the time window decides
        changed = part is None or now - part[3] >= cs["period_s"]
    if not changed:
        return part
    part = cs["part"] = (fs, int(fs.numel()), int(st["hot"]), now, mark, _cs_record())
    cs["last_fs"], cs["last_mark"] = fs, mark
    cs["stats"]["issued"] += 1
    return part


def _cs_count(fs: Any, hl: int, ev: Any, cs: dict) -> int:
    """Side thread: the free hot ids of ``fs`` behind ``ev`` -- one compare + one sum on the side stream, 8 bytes into pinned memory,
    then a wait for the SIDE stream only (never the scheduler thread)."""
    import torch

    side = cs.get("stream")
    if side is None:
        side = cs["stream"] = torch.cuda.Stream(device=fs.device)
    buf = cs.get("buf")
    if buf is None:
        buf = cs["buf"] = _gated_pin(torch.zeros, 1, dtype=torch.int64, what="formhp_statecache._cs_count")
    side.wait_event(ev)
    with torch.cuda.stream(side):
        buf.copy_((fs <= hl).sum().view(1), non_blocking=True)
    side.synchronize()
    return int(buf[0])


def _cs_tick(state: Any) -> Any:
    """``tick_fn`` of the side job (side thread)."""
    st = _STATE
    cs = st.get("cs") if st else None
    part = state.get(CENSUS_SIDE_JOB) if (state is not None and cs is not None) else None
    if part is None or cs["done"] is part:
        return None
    fs, n, hl, t_iss, mark, ev = part
    cs["stats"]["wakes"] += 1             # formhp-a2-sc-census-1108: one counted wake = one counted census (wakes/min on the FE line)
    t0 = time.perf_counter()
    hot_free = int(_cs_count(fs, hl, ev, cs)) if n else 0
    cs["stats"]["side_ms"] += (time.perf_counter() - t0) * 1e3
    cs["done"] = part                     # the boundary may take the next census
    cs["stats"]["side_results"] += 1
    return (hot_free, int(n) - hot_free, t_iss, mark)


def _cs_apply(res: Any) -> None:
    """``apply_fn`` (round boundary): one store; ``tick`` takes it. Each APPLIED census arms the one delayed safety look (events form)."""
    st = _STATE
    if st and st.get("cs") is not None:
        st["cs"]["result"] = res
        if res is not None and st["cs"]["events"]:
            _cs_arm_safety(st["cs"])


def _cs_arm_safety(cs: dict) -> None:
    """ONE delayed look per applied census (formhp-a2-sc-census-1108): bounds a lost wake / a side thread held by another job at
    _CS_SAFETY_S. The arm is itself an event (this applied result); while nothing lands, no look follows -- not a cadence. An untaken
    result (``done`` already covers the part) or an unchanged list needs no look either: the answer of the last issue still stands.

    formhp-a2-review-1108: what the look really covers is a part issued but never counted (a side tick that raised once: the worker
    set ``last_part`` before the tick, so nothing re-runs it) -- the look re-counts THAT part; it never issues a new census (the
    boundary's ``state_fn`` does). ``kick(after_s)`` sets the side thread's wake to recompute its sleep, so an arm per applied census
    cost one extra side loop each; one arm stands at a time now (``arm_due``), a census landing inside it adds nothing."""
    now = time.monotonic()
    if now < float(cs.get("arm_due") or 0.0):
        return
    cs["arm_due"] = now + _CS_SAFETY_S
    try:
        import sys

        _rsm = sys.modules.get("flliper.srt.formhp_round_side")
        if _rsm is None:
            from flliper.srt import formhp_round_side as _rsm
        cs["stats"]["armed"] += 1
        _rsm.kick(CENSUS_SIDE_JOB, after_s=_CS_SAFETY_S)
    except Exception:  # noqa: BLE001 -- the safety net must never break the round boundary
        pass


def _census_take_side(st: dict) -> Optional[Tuple[int, int, float]]:
    """The side job's answer, applied exactly as :func:`_census_read` applies the in-path one."""
    cs = st["cs"]
    res = cs["result"]
    if res is None:
        return None
    cs["result"] = None
    hot_free, cold_free, t_issued, mark = res
    st["census_vals"] = (hot_free, cold_free, t_issued)
    alloc = st["allocator"]
    if mark is not None and hasattr(alloc, "note_census"):
        alloc.note_census(hot_free, cold_free, mark)
    cs["stats"]["taken"] += 1
    return hot_free, cold_free, t_issued


def _reclaim_wait_answer(st: dict, sched: Any, t: float) -> Optional[Tuple[int, int, float]]:
    """formhp-a2-review-1108 F1 (review of formhp-a2-sc-census-1108): the census answer a held reclaim waits on -- valid only
    while it is still the answer of the newest issue and the free list has not moved since (same list object, same census
    mark, nothing in flight, nothing untaken). Then it is exactly what a fresh census would count, and no device work is
    needed to ask the reclaim again. Before (the 20 ms window) a fresh census arrived anyway; in the event form none does
    while the list stands still, so a reclaim held by a busy round or by the reclaim interval was lost until the next
    allocator change -- tree states kept their VRAM ids and the next admissions' active states went to host RAM (cold).
    A moved list clears the wait: its own census is issued at the next boundary and decides afresh. While the reclaim's own
    gate is still shut (inside the interval, a round in flight) the tick pays one compare and keeps the wait."""
    wait = st.get("reclaim_wait")
    cs = st.get("cs")
    if wait is None or cs is None:
        return None
    if t - float(st.get("reclaim_t", -1e18)) < reclaim_every_s() or not _idle(sched):
        return None
    got, part = wait
    alloc = st["allocator"]
    mark = alloc.census_mark() if hasattr(alloc, "census_mark") else None
    if (part is None or cs["part"] is not part or cs["done"] is not part or cs["result"] is not None
            or cs["last_fs"] is not alloc.free_slots or cs["last_mark"] != mark):
        st["reclaim_wait"] = None
        return None
    cs["stats"]["rewaits"] = cs["stats"].get("rewaits", 0) + 1
    return got


def _census_fe_verdict(f: Any, win_s: float):
    """FEATURE-EFFECT ``statecache-census-side`` (formhp-a2-sc-census-1108): the default path_ms verdict plus the wake/read rates of the
    window -- wakes/min = censuses counted on the side thread, reads/min = answers taken at the boundary (before/after comparison of the
    event form: compare this line with a boot with FLLIPER_FORMHP_SC_CENSUS_EVENTS=0 -- the old window form)."""
    try:
        from flliper.srt import feature_effect as _fe

        verdict, why = _fe.default_verdict(f, win_s)
    except Exception:  # noqa: BLE001 -- an instrument
        verdict, why = "OK", "-"
    c = f.counters
    per_min = 60.0 / max(1e-9, float(win_s))
    extra = (f"wakes_per_min={float(c.get('wakes', 0.0)) * per_min:.1f} reads_per_min={float(c.get('taken', 0.0)) * per_min:.1f} "
             f"issued={int(c.get('issued', 0))} arms={int(c.get('armed', 0))} "
             f"events={'on' if census_events_on() else f'off (window {_census_side_period_s() * 1e3:.0f} ms)'}")
    return verdict, why, extra


def _census_side_fe():
    try:
        from flliper.srt import feature_effect as fe

        fe.register(CENSUS_SIDE_FE, "path_ms", CENSUS_SIDE_TARGET_MS, 0.0,
                    cost="one event record per census at the round boundary; the count runs on the side thread",
                    physics_src="the round path takes a host store; counting the free list is the side thread's",
                    verdict_fn=_census_fe_verdict)
        return fe
    except Exception:  # noqa: BLE001 -- an instrument
        return None


def _census_side_active(st: dict) -> bool:
    """True when the census runs as the side job this tick (decided once per process, re-checked for a disabled job)."""
    cs = _cs(st)
    mode = cs["mode"]
    if mode is None:
        why = ""
        if not census_side_on():
            mode, why = "off", f"switch_off ({ENV_CENSUS_SIDE}=0: the census runs in the round path as before)"
        elif not getattr(st["allocator"].free_slots, "is_cuda", False):
            mode, why = "off", "host_list (the free list lives in host memory: counting it is no device work, it stays in the path)"
        else:
            try:
                from flliper.srt import formhp_round_side as _rs

                ok = _rs.register(CENSUS_SIDE_JOB, _cs_tick, _cs_apply, state_fn=_cs_state)
            except Exception as exc:  # noqa: BLE001 -- the in-path census as before, named
                ok, why = False, f"register_failed ({type(exc).__name__}: {exc})"
            if ok:
                mode = "side"
            else:
                mode, why = "off", why or "round_side_off (FLLIPER_FORMHP_ROUND_SIDE=0: no side thread)"
        cs["mode"] = mode
        if mode == "side":
            logger.info("%s ON: the GDN free-id census (FORMHP-STATECACHE STRICT bounds, leak estimate) is counted on the side thread "
                        "(job %s: one compare + one sum + 8-byte D2H on its own stream behind an event of the round boundary); the round "
                        "path records that event and takes the answer -- no kernel, no copy, no readback between two rounds; issued on the "
                        "free-list/mark change event (events=%s on %s; 0 = the old >= period window); one delayed safety look per applied "
                        "census (%.0f s); inputs: events=%s period_ms=%.0f switch=%s (ROUNDGAP span kv_statecache = the usefulness measure, "
                        "FEATURE-EFFECT %s)",
                        CENSUS_SIDE_MARK, CENSUS_SIDE_JOB, "on" if census_events_on() else "off", ENV_CENSUS_SIDE_EVENTS, _CS_SAFETY_S,
                        "on" if census_events_on() else "off", cs["period_s"] * 1e3, ENV_CENSUS_SIDE, CENSUS_SIDE_FE)
        else:
            logger.info("%s BLOCKED reason=%s", CENSUS_SIDE_MARK, why)
    if mode != "side":
        return False
    import sys

    _rsm = sys.modules.get("flliper.srt.formhp_round_side")
    w = _rsm._W[0] if _rsm is not None else None
    job = w.jobs.get(CENSUS_SIDE_JOB) if w is not None else None
    if job is None or job.disabled or not _rsm.enabled():
        cs["mode"] = "off"
        cs["part"] = cs["done"] = cs["result"] = None
        logger.warning("%s OFF for this process (side job %s): the census goes back into the round path", CENSUS_SIDE_MARK,
                       "gone" if job is None else (job.disabled or "switched off"))
        return False
    return True


def _census_side_effect(st: dict, path_ms: float) -> None:
    cs = st.get("cs")
    if cs is None or cs["mode"] != "side":
        return
    s = cs["stats"]
    s["path_ms"] += path_ms
    s["path_n"] += 1
    fe = cs.get("fe")
    if fe is None:
        fe = cs["fe"] = _census_side_fe() or False   # registered once (the FEATURE-EFFECT register takes a lock)
    if fe:
        fe.observe(CENSUS_SIDE_FE, path_ms)
        # formhp-a2-sc-census-1108: per-window deltas of the counters (the FEATURE-EFFECT window clears them); wakes/min and reads/min
        last = cs.get("fe_last") or {}
        cur = {"issued": float(s["issued"]), "wakes": float(s["wakes"]), "taken": float(s["taken"]), "armed": float(s["armed"])}
        for k, v in cur.items():
            d = v - float(last.get(k, 0.0))
            if d:
                fe.count(CENSUS_SIDE_FE, k, d)
        cs["fe_last"] = cur
        if s["path_n"] % 4096 == 0:
            # formhp-a2-review-1108: the rates are the DELTAS of this line's window (before: the totals since boot over the last
            # window, and a first window assumed as 60 s -- the rate grew with the boot's age)
            now = time.monotonic()
            prev_t, prev = cs.get("win_t"), cs.get("win_last") or (0, 0)
            cs["win_t"], cs["win_last"] = now, (s["wakes"], s["taken"])
            rates = "-"
            if prev_t is not None and now > prev_t:
                per_min = 60.0 / (now - prev_t)
                rates = f"{(s['wakes'] - prev[0]) * per_min:.1f}/{(s['taken'] - prev[1]) * per_min:.1f}"
            logger.info("%s ticks=%d issued=%d wakes=%d side_results=%d taken=%d arms=%d rewaits=%d wakes/reads_per_min=%s "
                        "path_ms_mean=%.4f side_ms_mean=%.3f", CENSUS_SIDE_MARK, s["path_n"], s["issued"], s["wakes"], s["side_results"],
                        s["taken"], s["armed"], s.get("rewaits", 0), rates, s["path_ms"] / max(1, s["path_n"]),
                        s["side_ms"] / max(1, s["side_results"]))


def _batch_reqs(b: Any) -> list:
    return list(getattr(b, "reqs", None) or ()) if b is not None else []


def _active_holders(sched: Any) -> int:
    """Requests that hold an active GDN state: the running batch, the chunked request, and a batch already cut but not
    merged yet (``cur_batch`` / ``last_batch``) -- distinct requests. An estimate: the reclaim it gates only ever moves
    TREE states, so a wrong estimate costs one empty pass, never a wrong move."""
    seen = set()
    for r in (_batch_reqs(getattr(sched, "running_batch", None)) + _batch_reqs(getattr(sched, "cur_batch", None))
              + _batch_reqs(getattr(sched, "last_batch", None))):
        seen.add(id(r))
    ch = getattr(sched, "chunked_req", None)
    if ch is not None:
        seen.add(id(ch))
    return len(seen)


def _idle(sched: Any) -> bool:
    """No forward can be in flight: nothing running, no chunked request, no batch cut (MUSS-2: the reclaim's host
    waits and its device sync never land in a round)."""
    return (not _batch_reqs(getattr(sched, "running_batch", None)) and getattr(sched, "chunked_req", None) is None
            and not _batch_reqs(getattr(sched, "cur_batch", None)))


def _somebody_waits(sched: Any) -> bool:
    """Is there a request without its first token (``formhp_kv_elastic.first_token_waits``, the KV tick's own question)? A process without that module: nobody."""
    ask = getattr(sys.modules.get("flliper.srt.formhp_kv_elastic"), "first_token_waits", None)
    return bool(ask(sched)) if callable(ask) else False


def _note(st: dict, key: str, msg: str, *args: Any, level: int = logging.INFO) -> None:
    n = st["counters"][key] = st["counters"].get(key, 0) + 1
    if n <= _LOG_FIRST or (n & (n - 1)) == 0:
        logger.log(level, msg + " (%s=%d)", *args, key, n)


def _record_run(st: dict, cause: str, moved: int, evicted: int, ms: float, why: str = "") -> None:
    """Every reclaim run, with or without movers, goes into the counters the status line prints (MUSS-2)."""
    c = st["counters"]
    c["reclaim_runs"] = c.get("reclaim_runs", 0) + 1
    if moved == 0:
        c["reclaim_empty"] = c.get("reclaim_empty", 0) + 1
    c["reclaim_moved"] = c.get("reclaim_moved", 0) + int(moved)
    c["reclaim_evicted"] = c.get("reclaim_evicted", 0) + int(evicted)
    c["reclaim_ms"] = c.get("reclaim_ms", 0.0) + float(ms)
    st["reclaim_last"] = (cause, int(moved), int(evicted), float(ms), why)
    _note(st, "reclaim_lines", "%s reclaim (%s): moved %d, evicted %d, %.1f ms%s (runs %d, empty %d, moved total %d)",
          MARK, cause, int(moved), int(evicted), float(ms), f" -- {why}" if why else "", c["reclaim_runs"],
          c.get("reclaim_empty", 0), c["reclaim_moved"])


def reclaim(sched: Any, *, compact: Any = None, now: Optional[float] = None, cause: str = "manual") -> Tuple[int, int]:
    """Move the tree's GDN states out of VRAM ids (1..hot) into free host-RAM ids -- after an LRU eviction of as many
    tree states as free host-RAM ids are missing. Returns (moved, evicted). Host only, IDLE rounds only (``tick``): its
    survey reads every tree value to the host and the move ends in a device-wide sync (``d_seat_compact.execute``).

    Under STRICT a tree state reaches a VRAM id only when a snapshot draw found nothing evictable; the reclaim is the
    cleanup of that rare case and of the time before the detach.

    The move is ``d_seat_compact``'s (the elastic GDN shrink's): only a state nothing reads or writes right now (no lock,
    no write-through or load-back in flight); copy, sync, re-point the node, free the source -- whose id goes to the
    front of the free list, where the next active draw takes it. ``compact`` (tests): ``(cache, alloc, movers,
    free_cold)`` -> moved, instead of the real move."""
    st = _STATE
    if not st or st.get("allocator") is None:
        return 0, 0
    from flliper.srt.pdflip import d_seat_compact as C

    t0 = time.perf_counter()
    cache = getattr(sched, "tree_cache", None)
    view = C.TreeView(cache)
    if view.kind is None:
        _record_run(st, cause, 0, 0, (time.perf_counter() - t0) * 1000.0, f"skipped: {view.why or 'no tree'}")
        return 0, 0
    alloc = st["allocator"]
    hot, top = int(st["hot"]), int(st["slots"]) - 1

    def _survey():
        anchors = view.anchors()  # one D2H copy of every tree value
        movers = [a for a in anchors if 1 <= int(a.slot) <= hot and not a.pinned]
        # where a snapshot's draw would put it, in its order: an id whose zone has no pages (yet, or not for long) is not on the list, or no draw takes it. Any free id at all, the highest first, was a state's place in a group
        # nobody had pinned: the claim refused it, every time, and the next question's state was in host RAM, where it is slower
        used = set(C.used_ids(alloc.slot_used))
        going = [(int(lo), int(hi)) for lo, hi, _cap in alloc.zone_pend_ranges().values()]
        free_cold = [i for i in reversed([int(i) for i in alloc.free_slots.tolist()]) if hot < i <= top and i not in used and not any(lo < i <= hi for lo, hi in going)]
        return movers, free_cold

    movers, free_cold = _survey()
    evicted = 0
    if movers and len(free_cold) < len(movers):
        alloc._cold_grow_first(len(movers))      # (host RAM first, as for a draw; then the state that was not used for longest)
        movers, free_cold = _survey()
    if movers and len(free_cold) < len(movers):
        from flliper.srt.mem_cache.base_prefix_cache import EvictParams

        want = len(movers) - len(free_cold)
        res = cache.evict(EvictParams(num_tokens=0, mamba_num=want))
        evicted = int(getattr(res, "mamba_num_evicted", 0) or 0) if res is not None else 0
        movers, free_cold = _survey()  # an evicted mover freed its VRAM id itself
    if not movers:
        _record_run(st, cause, 0, evicted, (time.perf_counter() - t0) * 1000.0, "no unpinned tree state in a VRAM id")
        return 0, evicted
    pairs = list(zip(movers, free_cold))
    why = ""
    if compact is not None:
        moved = int(compact(cache, alloc, [a for a, _d in pairs], [d for _a, d in pairs]))
    else:
        plan = C.Plan(limit=hot, moves=[(a, int(d)) for a, d in pairs], evicts=[])
        try:
            moved = int(C.execute(cache, alloc, view, plan).moved)
        except C.CompactRefused as exc:
            moved, why = 0, f"refused: {exc}"
    if moved:
        alloc._reset_bounds()                    # (who claims given places leaves the bound of the free ones too high: a snapshot's draw would believe in one that is taken, and get a VRAM id)
    if moved and not why:
        why = (f"VRAM ids {[int(a.slot) for a, _d in pairs[:moved]]} -> host-RAM ids "
               f"{[int(d) for _a, d in pairs[:moved]]}")
    _record_run(st, cause, moved, evicted, (time.perf_counter() - t0) * 1000.0, why)
    return moved, evicted


#: formhp-z4e-1114: how many EMPTY reclaim runs of one standing leak estimate keep the idle quiet state out (``formhp_scheduler_hooks.round_tick_pending``)
RECLAIM_EMPTY_HOLD_RUNS = 3


def tick(sched: Any = None, now: Optional[float] = None) -> None:
    """Once per scheduler tick on the Form B host (cheap, never waits): the lagged census (it refreshes the
    allocator's STRICT bounds), the RECLAIM in an IDLE round when the census says a VRAM id is held outside the active
    states, the status line at most once a minute (and at once when a new cold active appears)."""
    st = _STATE
    if not st or st.get("allocator") is None:
        return
    t = time.monotonic() if now is None else float(now)
    before = st["counters"]["cold_active"]
    _drain_probes()
    _anchor_serve_give(sched)
    try:
        anchor_ahead(now)
    except Exception as exc:  # noqa: BLE001 -- named; the draws ask for themselves
        _note(st, "ahead", "%s: no pages ahead of the draws (%s: %s)", MARK, type(exc).__name__, exc, level=logging.ERROR)
    if sched is not None and not st.get("census_broken"):
        try:
            _t_cs = time.perf_counter()
            side = _census_side_active(st)   # formhp-s3b-1105: the census on the side thread (FORMHP-STATECACHE-CENSUS-SIDE)
            got = _census_take_side(st) if side else _census_read(st)
            if got is None and side and st.get("reclaim_wait") is not None:
                got = _reclaim_wait_answer(st, sched, t)   # formhp-a2-review-1108 F1: a held reclaim re-asks the standing answer
            if got is not None:
                hot_free, _cold_free, _t_iss = got
                leak = (_ids_with_pages()[0] - hot_free) - _active_holders(sched)
                st["leak_est"] = leak
                every = reclaim_every_s()
                _idle_now = _idle(sched)
                # formhp-z4e-1114 (Z4EK boot: FORMHP-STATECACHE leak_est=6 standing for 50 min with "reclaim runs=84 empty=84 moved=0 evicted=0"): the EMPTY runs of one standing estimate are COUNTED
                # (``reclaim_empty_streak``); the idle quiet state is held out by the estimate only while the streak is below RECLAIM_EMPTY_HOLD_RUNS (``formhp_scheduler_hooks.round_tick_pending``). A run that moved / evicted
                # something, a CHANGED estimate or a round that ran starts the count again. The reclaim's own 2-s cadence is unchanged (in the quiet state the round tick -- and with it this reclaim -- does not run).
                if not _idle_now or st.get("reclaim_empty_leak") not in (None, leak):
                    st["reclaim_empty_streak"], st["reclaim_empty_leak"] = 0, None
                due = (every > 0 and leak > 0 and not st.get("reclaim_broken") and _idle_now
                       and t - float(st.get("reclaim_t", -1e18)) >= every
                       and not _somebody_waits(sched))   # qwen-1224: idle, and a question has come: its look at the tree waits for the card (65 ms and more, 24.12.); the answer is kept, the next quiet tick takes it
                # formhp-a2-review-1108 F1: in the event form no further census lands while the free list stands still, so a
                # leak whose reclaim was held (a round not idle, or inside the reclaim interval) keeps its answer here and is
                # re-asked at the next tick from that answer -- exactly what a fresh census of the unchanged list would say
                st["reclaim_wait"] = (got, st["cs"]["part"]) if (
                    side and not due and every > 0 and leak > 0 and not st.get("reclaim_broken")
                    and st["cs"].get("events")) else None
                if due:
                    st["reclaim_t"] = t
                    try:
                        _mv, _ev = reclaim(sched, now=t, cause=f"idle, leak_est={leak}")
                        if int(_mv) == 0 and int(_ev) == 0:
                            st["reclaim_empty_streak"] = int(st.get("reclaim_empty_streak", 0)) + 1   # nothing to reclaim for this estimate (formhp-z4e-1114)
                            st["reclaim_empty_leak"] = leak
                        else:
                            st["reclaim_empty_streak"], st["reclaim_empty_leak"] = 0, None
                    except Exception as exc:  # noqa: BLE001 -- named once, the reclaim stays off
                        st["reclaim_broken"] = f"{type(exc).__name__}: {exc}"
                        logger.error("%s reclaim OFF for this boot (%s): a tree state in a VRAM id stays until the "
                                     "LRU evicts it", MARK, st["reclaim_broken"])
            if side:
                _census_side_effect(st, (time.perf_counter() - _t_cs) * 1e3)
            elif st.get("census") is None and t - float(st.get("census_t", -1e18)) >= _CENSUS_EVERY_S:
                _census_issue(st, t)
        except Exception as exc:  # noqa: BLE001 -- named once; the STRICT bounds then only fall (more early evictions)
            st["census_broken"] = f"{type(exc).__name__}: {exc}"
            logger.error("%s census OFF for this boot (%s): the STRICT bounds are no longer refreshed", MARK,
                         st["census_broken"])
    if t - float(st.get("line_t", 0.0)) >= _LINE_EVERY_S or st["counters"]["cold_active"] != before:
        st["line_t"] = t
        line = status_line(tree=getattr(sched, "tree_cache", None), sched=sched)
        if line:
            logger.info(line)
