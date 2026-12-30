# SPDX-License-Identifier: Apache-2.0
"""formhp-p2pdirect-1028: host <-> 3080 swap moves straight into the 3080's EXPERT SLOTS over barlink BAR1.

The rule is of 28.10.
Before: a 5090 -> 3080 move went into the 3080's 'formhp-swap' region (32 DOWN + 32 UP slots,
169 MiB on every 3080), the 3080 copied it into its arena on its swap thread (LAND); a 3080 -> 5090 move was copied out by
the 3080 first (PREPARE) and pushed / read. Now:

* the 3080's expert arena (every Marlin field of every MoE layer: w13 / w2 / s13 / s2 / gs13 / gs2) lives in exportable VMM
  allocations, ONE per layer (:func:`adopt_layers`: allocate, copy, the module parameters become views, the old storage is
  freed -- one layer of extra VRAM at the peak, no host RAM round trip, refused by name where a parameter has another alias);
* every layer allocation is exported as a dma-buf and bound into the 5090's address space through the 3080's BAR1
  (``barlink_user_region.open_adopted_regions``: the same attach + BAR1 mmap + IoMemory registration as 'formhp-swap', no
  zero prefault -- it would wipe the weights --, the byte check in a tail area of each allocation);
* DOWN: the 5090 writes the expert's fields straight into the 3080's SPARE slot (the flip's destination, unreferenced by every
  round after the commit that vacated it), fences (a non-posted read on the same path) and syncs; the LAND record then only
  marks the slot landed on the 3080 (no copy), the COMMIT flips the table -- a half-written slot is never routed to;
* UP: the 5090 reads the expert's fields straight out of the 3080's occupied slot into its own spare slot (the 3080 keeps
  routing to it until the COMMIT; nothing writes it before); the PREPARE only validates the 3080's map (no copy-out);
* every N-th expert is checked bit-exact (formhp-p2pcheck-1028, rig task #174): DOWN read back over BAR1 and compared, UP read
  a second time and compared; a mismatch is rewritten / re-read once, then the lanes fall back to the host mailbox for every
  new plan, a second mismatch raises (the cascade disables itself by name: nothing wrong is ever landed);
* a boot self-test writes N host experts into a tail area of a 3080 allocation, the 3080 checksums what landed in its own VRAM,
  and the 5090 reads N of the 3080's arena experts and compares them with the 3080's own checksums.

``FLLIPER_FORMHP_SWAP_P2P_DIRECT`` (default on); 0 = the 'formhp-swap' slot region as before. The mailbox stays for every
move with the CPU tier and for the checksum fallback.

formhp-directnative-1029: :meth:`DirectLanes.write_runs` / :meth:`DirectLanes.read_runs` are ONE C++ swap-engine job per call
(``formhp_swap_engine.submit_copies``) built from the raw slot addresses the lanes carry (``ptr`` / ``fence_src`` /
``fence_ptr``): every field run one COPY, the exact sidecars copy-merge-copy over a local temp (MERGE_F32 = the slot path's
finite-replaces rule), the read-back fence last; then one parked wait (``formhp_swap_cascade._sync``). Before: per (layer,
field, run) a tensor slice + a ctypes cudaMemcpyAsync from Python, the sidecars per layer an index tensor + ``.float().cpu()``
(implicit sync) + ``tolist`` (DOWN) / per expert ``empty_like`` + read + spinning sync (UP) -- Python units that keep the seat
lanes serial beside the decode (``_LANE_UNITS_NATIVE["host_peer"]``; formb171 parallel Python units: GIL wait 10.1 vs 6.4 ms a
round). Same bytes in the same slots; the sampled read-back check, its rewrite / re-read and the fallback stay Python (rare).
``FLLIPER_FORMHP_SWAP_DIRECT_NATIVE`` (default on); 0, no raw addresses, or the engine not taking the job = the Python path.

formhp-coldstart-1029 stage 2b (MOVES): the production swap moved 3.7 GB/s per seat (formb187b, STEPS ``down_direct_seat`` /
``up_direct_to_host_seat``) against 27.9 GB/s for one expert by the copy engine over the same BAR1 path (D2D bench 29.10. 13:32) -- factor 7,
software only: ~270 ops per job built here in numpy per (layer, field), every exact sidecar copy-merge-copy over a temp with a non-posted read of
the 3080's word, 11-15 ms of lane CPU per unit. Now :meth:`DirectLanes.write_runs` / :meth:`read_runs` hand the engine a FIELD TABLE (cached per
layer) and the MOVES (``formhp_swap_engine.run_moves``); the engine merges consecutive slots and adjacent fields into the fewest runs, issues ONE
copy-engine call per large run (posted writes into BAR1 / reads out of it), the small words (gs13 / gs2) and the sidecars (finite replaces, the
3080's word never read) in ONE small-op launch, ONE fence per job, and times the job on the GPU; the jobs of one link direction run one after the
other on the GPU (``FLLIPER_FORMHP_SWAP_LINK_SERIAL``). The device rate goes into the STEPS line (``<step>_dev``) and, below
``FLLIPER_FORMHP_SWAP_D2D_MIN_GBPS``, the named warning ``FORMHP-SWAP-D2D-SLOW``. The sampled check reads the checked experts back in ONE moves
job and compares them in one tensor op. A boot probe in the real BAR1 path (:meth:`DirectLanes.d2d_probe`, ``FORMHP-SWAP-D2D-PROBE``) checks
the moves path bit-exact both ways and times CE vs SM for one expert and for 64 small runs -- the routes follow the measurement. In-place swap:
``landed`` = (word address, value) pairs the engine stores (release) after the payload and the fence (contract: formhp_swap_engine.h).
``FLLIPER_FORMHP_SWAP_MOVES`` (default on); 0 / a refused set / a failed probe = the op path above.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)

#: (cascade field, module parameter) -- the Marlin form of one MoE layer (MarlinExpertBlock.from_layer reads exactly these)
FIELD_PARAMS: Tuple[Tuple[str, str], ...] = (
    ("w13", "w13_weight"), ("w2", "w2_weight"), ("s13", "w13_weight_scale"), ("s2", "w2_weight_scale"),
    ("gs13", "w13_weight_scale_2"), ("gs2", "w2_weight_scale_2"),
)
FIELDS: Tuple[str, ...] = tuple(f for f, _p in FIELD_PARAMS)
#: the exact-scale sidecars [E] fp32 a block MAY carry (MarlinExpertBlock.gs13_f32 / gs2_f32): the slot path's rule (a finite
#: exact scale replaces the destination's sidecar value, a NaN keeps it -- scatter_rows_multi) holds on the direct path too
SIDECARS: Tuple[str, ...] = ("gs13_f32", "gs2_f32")
#: a PREPARE / LAND cell's k at or above this names a DIRECT item (no slot, no copy on the 3080); below BAR_K0 a mailbox slot
DIRECT_K0 = 1 << 21
_ALIGN = 4096
#: the byte-check area per allocation: one 64-KiB slot per rank (barlink's USER_REGION_CHECK_SLOT)
CHECK_SLOT = 64 * 1024
#: experts the boot self-test writes into the tail area of one 3080 allocation
SELFTEST_EXPERTS = 2


def _align(n: int, a: int = _ALIGN) -> int:
    return -(-int(n) // a) * a


def _env_flag(name: str, default: bool) -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(getattr(envs, name).get())
    except Exception:  # noqa: BLE001 -- no registry (unit context)
        raw = str(os.environ.get(name, "") or "").strip().lower()
        return default if not raw else raw not in ("0", "false", "off", "no")


def direct_on() -> bool:
    """``FLLIPER_FORMHP_SWAP_P2P_DIRECT`` (default on): host <-> 3080 moves straight into the 3080's expert slots."""
    return _env_flag("FLLIPER_FORMHP_SWAP_P2P_DIRECT", True)


#: formhp-coldstart-1029: the SM-copy gate of the DOWN job: None = not probed yet, True = the probe wrote through the kernel and read back bit-exact,
#: False = refused (named once); a refusal keeps the copy-engine runs
_SM = {"state": None}


PEERS_ENV = "FLLIPER_FORMHP_SWAP_P2P_PEERS"


def peers_on() -> bool:
    """formhp-p2ppeers-1123, ``FLLIPER_FORMHP_SWAP_P2P_PEERS`` (default on): the 3080s bind EACH OTHER's expert arena through
    BAR1 too (``open_adopted_regions(optional_sources=...)``), so a 3080 writes / reads the other 3080's expert slots with the same lanes the 5090
    uses (:meth:`DirectLanes.write_cross` / :meth:`DirectLanes.read_cross` with its own blocks as the near side).
    0 = only the 5090 binds, as before."""
    return _env_flag(PEERS_ENV, True)


def sm_copy_on() -> bool:
    """formhp-coldstart-1029: the DOWN field runs of the OP path as ONE SM-kernel launch (COPY_SM) -- when the large route is SM: forced
    (``FLLIPER_FORMHP_SWAP_LARGE_ROUTE=sm``) or measured faster by the D2D probe (``auto``, the probe also checked its bytes). The old
    switch FLLIPER_FORMHP_SWAP_COPY_SM is gone (stage 2b review): one route decision for the moves AND the op path, nothing lost -- the
    kernel stays, the measurement picks it (the D2D bench 29.10.: CE 27.9 vs SM 23.5 GB/s at expert size)."""
    return moves_routes()[1] and _SM["state"] is not False


# ---------------------------------------------------------------------------------------------------------------------
# formhp-coldstart-1029 stage 2b: the moves path's switches and its probe state
# ---------------------------------------------------------------------------------------------------------------------
#: the engine's link ids: the 5090's TX (DOWN writes into a 3080) and RX (UP reads out of a 3080)
LINK_DOWN, LINK_UP = 1, 2
#: the probe: state None = not probed, True = the moves path wrote / read bit-exact in the real BAR1 path, False = refused (named once);
#: ``large`` / ``small`` = the measured routes ('ce' / 'sm'), ``seats`` = the seats whose path was checked
_D2D: Dict[str, Any] = {"state": None, "large": "ce", "small": "sm", "seats": set(), "timed": False}
#: the two seat lanes reach their first unit together: one probe at a time (its timing must not share the link with the other's)
_D2D_LOCK = threading.Lock()
_RATE_LOCK = threading.Lock()
#: the probe's small-run arm: 64 runs of 64 B (the size class of gs13 / gs2 / the sidecars, a few per expert)
PROBE_SMALL_RUNS, PROBE_SMALL_BYTES = 64, 64


def _env_val(name: str, default: Any) -> Any:
    try:
        from flliper.srt.environ import envs

        return getattr(envs, name).get()
    except Exception:  # noqa: BLE001 -- no registry (unit context)
        raw = os.environ.get(name)
        if raw is None or raw == "":
            return default
        try:
            return type(default)(raw)
        except Exception:  # noqa: BLE001
            return default


def moves_on() -> bool:
    """``FLLIPER_FORMHP_SWAP_MOVES`` (default on): the direct units as ONE moves job (the engine builds the copies)."""
    return _env_flag("FLLIPER_FORMHP_SWAP_MOVES", True)


def link_serial_on() -> bool:
    """``FLLIPER_FORMHP_SWAP_LINK_SERIAL`` (default on): the moves jobs of one link direction run one after the other on the GPU."""
    return _env_flag("FLLIPER_FORMHP_SWAP_LINK_SERIAL", True)


def _route(name: str) -> str:
    v = str(_env_val(name, "auto") or "auto").strip().lower()
    return v if v in ("auto", "ce", "sm") else "auto"


def moves_routes() -> Tuple[int, bool]:
    """(ce_min, large_sm) of the moves jobs: the forced routes, else the probe's measured choice (``auto``; before a timed probe: large = CE
    -- the bench -- and small = the small-op launch)."""
    lr, sr = _route("FLLIPER_FORMHP_SWAP_LARGE_ROUTE"), _route("FLLIPER_FORMHP_SWAP_SMALL_ROUTE")
    large_sm = lr == "sm" or (lr == "auto" and _D2D["large"] == "sm")
    small_sm = sr == "sm" or (sr == "auto" and _D2D["small"] == "sm")
    ce_min = int(_env_val("FLLIPER_FORMHP_SWAP_CE_MIN_BYTES", 16384)) if small_sm else 0
    return ce_min, large_sm


def xchg_p2p_sm_on() -> bool:
    """nemochonk-1221 (k46e) ``FLLIPER_FORMHP_XCHG_P2P_SM`` (default off): the exchange's card <-> card runs by SM stores instead of the copy
    engine. Off by default: the decode's SMs
    stay the verify's; the small scale sidecars take the small-op launch either way."""
    return _env_flag("FLLIPER_FORMHP_XCHG_P2P_SM", False)


def d2d_min_gbps() -> float:
    return float(_env_val("FLLIPER_FORMHP_SWAP_D2D_MIN_GBPS", 20.0))


def d2d_warn_min_bytes() -> int:
    return int(_env_val("FLLIPER_FORMHP_SWAP_D2D_WARN_MIN_BYTES", 2 << 20))


def direct_native_on() -> bool:
    """formhp-directnative-1029 ``FLLIPER_FORMHP_SWAP_DIRECT_NATIVE`` (default on): ``write_runs`` / ``read_runs`` as ONE
    swap-engine job per call."""
    return _env_flag("FLLIPER_FORMHP_SWAP_DIRECT_NATIVE", True)


def _field_geo(t: torch.Tensor) -> Optional[Tuple[int, int, int]]:
    """(data pointer, bytes per expert, slots) of a contiguous Marlin field -- metadata only, no tensor op; None = not the
    rows :func:`field_rows` takes (the Python path names it)."""
    if not isinstance(t, torch.Tensor) or t.dim() == 0 or not t.is_contiguous():
        return None
    n = int(t.shape[0])
    nb = int(t.numel()) * int(t.element_size())
    if n <= 0 or nb % n:
        return None
    return int(t.data_ptr()), nb // n, n


def _side_geo(side: torch.Tensor) -> Optional[Tuple[int, int]]:
    """(data pointer, element stride in bytes) of an exact sidecar the engine's MERGE_F32 takes: contiguous float32 ``[E]`` /
    ``[E, 1]`` (the Python path's ``field_rows(side.reshape(-1, 1))`` rows); None = the Python path."""
    if side.dtype != torch.float32 or not side.is_contiguous():
        return None
    if not (side.dim() == 1 or (side.dim() == 2 and int(side.shape[1]) == 1)):
        return None
    return int(side.data_ptr()), int(side.stride(0)) * 4


def direct_peer_post_bytes(num_layers: int, expert_layer_bytes: int, granularity: int = 2 << 20) -> int:
    """What the direct path costs a 3080 beyond its arena (the plan's peer dispatch post, replacing the 'formhp-swap' slot
    region): at most one VMM granule of rounding per layer allocation (its byte-check area and the reserved global-scale
    rows live in that rounding or the granule it opens) + the self-test allocation (:data:`SELFTEST_EXPERTS` expert-layers +
    its check area, granule-rounded). formhp-p2pborn-1029: the arena is BORN in its allocations (no move, no peak), so this
    is the whole cost -- nothing transient beside it."""
    st = _align(SELFTEST_EXPERTS * _align(int(expert_layer_bytes)) + 3 * CHECK_SLOT, int(granularity))
    return int(num_layers) * int(granularity) + st


# ---------------------------------------------------------------------------------------------------------------------
# formhp-p2pborn-1029: the arena BORN in exportable allocations (create_weights) -- no move, no per-layer peak
# ---------------------------------------------------------------------------------------------------------------------
#: (field, parameter) the MoE method creates as views of the layer's allocation; the in-place Marlin repack of a Form B tier
#: module (``reuse_storage``) keeps every one of them in that storage
BORN_FIELDS: Tuple[Tuple[str, str], ...] = (
    ("w13", "w13_weight"), ("w2", "w2_weight"), ("s13", "w13_weight_scale"), ("s2", "w2_weight_scale"))
#: (field, parameter) the repack creates NEW (``[E, 1]`` of the activation dtype); rows reserved in the allocation, copied
#: in at the open (a few hundred bytes: no peak)
GS_FIELDS: Tuple[Tuple[str, str], ...] = (("gs13", "w13_weight_scale_2"), ("gs2", "w2_weight_scale_2"))
#: bytes reserved per expert and global scale (fp32 [E] at load, bf16 / fp16 [E, 1] after the repack -- both fit)
GS_RESERVE = 8


# formhp-expfmt-1030: the constants above are the line format's (NVFP4) names; what THIS boot moves is the expert format's
# (formhp_expert_format.ExpertFormat.layer_params: INT4 g128 = w13_weight_packed / w2_weight_packed / the two group scales,
# no global scales). Every use below goes through these.
def _fmt():
    from flliper.srt import formhp_expert_format as _ef

    return _ef.current()


def _field_params() -> Tuple[Tuple[str, str], ...]:
    return _fmt().module_params()  # the boot adapter's quant method names (compressed-tensors / GPTQ / ModelOpt)


_VERIFY_SAID: Dict[str, float] = {"t": -1e18}


def verify_fit_on() -> bool:
    """``FLLIPER_FORMHP_SWAP_VERIFY_FIT`` (environ.py, default ON; 0 = the whole unit's read-back buffers at once, as before)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_SWAP_VERIFY_FIT.get())
    except Exception:  # noqa: BLE001 -- env layer not up: the variable itself
        return (os.environ.get("FLLIPER_FORMHP_SWAP_VERIFY_FIT") or "1").strip().lower() not in ("0", "false", "off", "no", "n")


def verify_step(dev: Any, k: int, eb: int) -> int:
    """formhp-verifyfit-1104: how many experts one read-back piece checks: the two local rows (back + want, ``2 x eb`` bytes per expert) inside
    the swap staging room (``formhp_swap_cascade.staging_room_bytes``: the booked "swap staging room", beside a prefill pass what CHUNK-FIT booked,
    split by the lanes) -- never below one expert (the room is soft), all of them on a CPU device / an unreadable room / the switch off."""
    k = max(1, int(k))
    if not verify_fit_on() or int(eb) <= 0:
        return k
    try:
        from flliper.srt.layers.moe import formhp_swap_cascade as _sc

        room = _sc.staging_room_bytes(dev)
    except Exception:  # noqa: BLE001
        room = None
    if room is None:
        return k
    return max(1, min(k, int(room) // (2 * int(eb))))


def _fields() -> Tuple[str, ...]:
    return tuple(f for f, _p in _field_params())


#: nemochonk-422b-1223: an EXL3 row's sign / scale vectors -- whole fields of the checkpoint, born beside the trellises (no global scale rows)
EXL3_VECTORS = ("su13", "sv13", "su2", "sv2")


def _born_fields() -> Tuple[Tuple[str, str], ...]:
    return tuple((f, p) for f, p in _field_params() if f in ("w13", "w2", "s13", "s2") + EXL3_VECTORS)


def _gs_fields() -> Tuple[Tuple[str, str], ...]:
    return tuple((f, p) for f, p in _field_params() if f in ("gs13", "gs2"))


@torch.no_grad()
def born_replace(layer: Any, name: str, new: torch.Tensor) -> bool:
    """formhp-expfmt-1030 4/n: write a repacked field INTO its born view (same element count, same dtype: the Marlin repack of
    a 4-bit / group-scale field is a permutation of equal size) and re-shape the parameter over the same bytes -- the arena stays
    in its exportable allocation. False = not a born view of this layer (the caller replaces the parameter as before)."""
    arena = getattr(layer, "_formhp_direct_arena", None)
    p = getattr(layer, name, None)
    if arena is None or not isinstance(p, torch.Tensor) or p.numel() != new.numel() or p.dtype != new.dtype:
        return False
    base, end = int(arena.buf.data_ptr()), int(arena.buf.data_ptr()) + int(arena.buf.numel())
    if not (base <= int(p.data_ptr()) < end) or not p.is_contiguous():
        return False
    view = p.data.view(tuple(new.shape))
    view.copy_(new)
    p.data = view
    return True
_BORN_SAID: List[str] = []


def born_on(in_place: Optional[bool] = None) -> bool:
    """``FLLIPER_FORMHP_SWAP_P2P_DIRECT_BORN`` (default on, under ``FLLIPER_FORMHP_SWAP_P2P_DIRECT``): a Form B peer creates its
    expert arena inside exportable VMM allocations (one per MoE layer) at load. formb175 (e984d7aba, boot_..._1029_004112):
    the move afterwards needs a whole layer as peak -- "layer 2: its allocation of 553 MiB does not fit the free 661 MiB less
    the near-OOM line 400 MiB" on both 3080s -- and every host <-> 3080 move stayed in the RAM mailbox."""
    # formhp-expfmt-1030: only a format whose quant method creates the fields as views of the allocation AND repacks in place
    # (ExpertFormat.born_in_place); another format's arena is moved into the allocations after the load (the move path).
    # ``in_place``: a quant method that does so for a format whose other methods do not says it itself
    return direct_on() and _env_flag("FLLIPER_FORMHP_SWAP_P2P_DIRECT_BORN", True) and bool(_fmt().born_in_place if in_place is None else in_place)


@dataclass
class BornArena:
    """The allocation one MoE layer was born in: ``handle`` = the allocator's tuple (dptr, handle, size), ``buf`` = its uint8
    tensor, ``layout`` = offsets (the big fields exact, the global scales as reserved rows until the open fills them)."""

    handle: Any
    buf: torch.Tensor
    layout: "LayerLayout"
    gs_reserved: Dict[str, Tuple[int, int]] = field(default_factory=dict)  # field -> (offset, reserved bytes)


def born_layout(specs: Sequence[Tuple[str, Tuple[int, ...], torch.dtype]], *, world: int) -> "LayerLayout":
    """``specs`` = (field, shape [E, ...], dtype) of the big fields -> their 4-KiB-aligned offsets, then the reserved
    global-scale rows (:data:`GS_RESERVE` bytes per expert each), then the byte-check area."""
    off = 0
    fields: Dict[str, Tuple[int, int, int]] = {}
    n0 = None
    for f, shape, dt in specs:
        n = int(shape[0])
        if n0 is None:
            n0 = n
        elif n != n0:
            raise ValueError(f"born arena: {f} has {n} slots, the first field {n0}")
        nb = 1
        for d in shape:
            nb *= int(d)
        nb *= torch.empty((), dtype=dt).element_size()
        if n <= 0 or nb % n:
            raise ValueError(f"born arena: {f} {nb} B is not {n} equal slot rows")
        fields[f] = (off, nb // n, n)
        off = _align(off + nb)
    for f, _name in _gs_fields():
        fields[f] = (off, GS_RESERVE, int(n0 or 0))
        off = _align(off + GS_RESERVE * int(n0 or 0))
    check_off = off
    off = _align(off + int(world) * CHECK_SLOT)
    return LayerLayout(-1, int(off), fields, int(check_off), -1)


BORN_ADJACENT_ENV = "FLLIPER_FORMHP_BORN_ADJACENT"
_BORN_NEXT: Dict[int, int] = {}
_BORN_STATS: Dict[str, int] = {"n": 0, "adjacent": 0}


def born_adjacent_on() -> bool:
    return str(os.environ.get(BORN_ADJACENT_ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


BORN_REGION_ENV = "FLLIPER_FORMHP_BORN_REGION_GIB"
_BORN_REGION: Dict[int, List[int]] = {}      # ordinal -> [base, capacity, used]


def born_region_gib() -> float:
    try:
        return max(0.0, float(str(os.environ.get(BORN_REGION_ENV, "") or "32").strip()))
    except ValueError:
        return 32.0


def _born_in_region(cuda: Any, ordinal: int, size: int) -> Optional[Tuple[int, int, int]]:
    """(440) One arena mapped right behind the previous one inside the card's ONE reserved address range (addresses only: no memory is held by the
    range itself). None = no range (the driver wrapper has no ``vmm_reserve``, the reserve failed, the range is full, 0 GiB set): the caller takes
    the old way. Never raises for a missing range; a failed map of an arena raises as ``vmm_alloc`` did."""
    if not hasattr(cuda, "vmm_reserve") or not hasattr(cuda, "vmm_alloc_at"):
        return None
    reg = _BORN_REGION.get(int(ordinal))
    if reg is None:
        cap = int(born_region_gib() * (1 << 30))
        if cap <= 0:
            return None
        try:
            base, cap = cuda.vmm_reserve(ordinal, cap)
        except Exception as exc:  # noqa: BLE001 -- named once, the arenas are born one by one as before
            logger.warning("FORMHP-SWAP-P2P-DIRECT born region not reserved (%s: %s): arenas are born with their own addresses", type(exc).__name__, exc)
            _BORN_REGION[int(ordinal)] = [0, 0, 0]
            return None
        reg = _BORN_REGION[int(ordinal)] = [int(base), int(cap), 0]
        logger.info("FORMHP-SWAP-P2P-DIRECT born region: %.0f GiB of ADDRESSES reserved at %#x on card %d -- every layer arena is mapped right behind "
                    "the previous one (%s=0 = own addresses)", cap / (1 << 30), int(base), int(ordinal), BORN_REGION_ENV)
    if reg[1] <= 0:
        return None
    gran = int(cuda.granularity(ordinal)) if hasattr(cuda, "granularity") else (2 << 20)
    full = ((int(size) + gran - 1) // gran) * gran
    if reg[2] + full > reg[1]:
        return None
    got = cuda.vmm_alloc_at(ordinal, int(size), reg[0] + reg[2])
    reg[2] += int(got[2])
    return got


def _default_born_alloc(size: int) -> Tuple[Any, torch.Tensor]:
    from flliper.srt.distributed.device_communicators import barlink_bar1 as bb
    from flliper.srt.distributed.device_communicators.barlink_user_region import _CudaArrayView

    cuda = bb._Cuda()
    ordinal = torch.cuda.current_device()
    # formhp-born-adjacent-1201 (438): each layer's arena is ASKED to start where the previous one ended, so neighbouring layers lie back to back in the
    # address space (each keeps its own handle: the BAR1 export is per handle and does not change). A PF2b stage's K buffer above ~716k token rows
    # (410 MiB at 786k, 543 MiB at 1M) fits no single layer (largest whole layer 380-401 MiB, Z1E60-Z1E65); two neighbours lent whole are one range.
    # formhp-born-region-1201 (440): the asked address alone was followed for 1-2 of 47 neighbours (Z1E67) -- now ONE address range per card
    # is reserved at the first arena and every arena is mapped into it right behind the previous one (its own handle, no reservation of its own).
    got = _born_in_region(cuda, int(ordinal), int(size)) if born_adjacent_on() else None
    if got is None:
        hint = int(_BORN_NEXT.get(int(ordinal), 0)) if born_adjacent_on() else 0
        try:
            got = cuda.vmm_alloc(ordinal, int(size), hint)
        except TypeError:  # a driver wrapper without the hint
            got = cuda.vmm_alloc(ordinal, int(size))
        if hint and int(got[0]) == hint:
            _BORN_STATS["adjacent"] += 1
    else:
        _BORN_STATS["adjacent"] += 1 if _BORN_STATS["n"] else 0
    dptr, handle, full = got
    _BORN_STATS["n"] += 1
    _BORN_NEXT[int(ordinal)] = int(dptr) + int(full)
    keep: List[Any] = []
    buf = torch.as_tensor(_CudaArrayView(dptr, full, keep=keep), device=torch.device("cuda", ordinal))
    keep.append(cuda)
    return (dptr, handle, full), buf


def born_world() -> int:
    """z1b21-1115 (boot Z1B20 ab64e111c4, D log ..._223426.D.log Z.7826-7836 / 8284: ``barlink-BAR1: adopted regions 'formhp-arena' NOT opened (precondition: an allocation of rank 1 has no 5 x 65536 B check
    area at its check_off)`` -> ``FORMHP-SWAP p2p=off`` -> ``SWAPBUILD registered (ingredient(s) ['lanes', 'host_blocks'] missing)`` -> every episode with a 3080 segment ``XferRefused ... ingredient 'lanes' not
    registered``): the BORN arena sized its byte-check area for the default THREE ranks (host + two 3080s -- the world of the Z1B17 line), but ``open_adopted_regions`` demands one 64-KiB slot per rank of
    the TP group (``world x USER_REGION_CHECK_SLOT``, barlink_user_region.py:1009) and the V100 members of LA14 make that world 5. The slot count of the allocation is the TP world, read where the
    allocation is made (``create_weights`` runs after the TP group stands); an unreadable group keeps the 3 of before. Never below 3."""
    try:
        from flliper.srt.distributed import get_tp_group

        return max(3, int(get_tp_group().world_size))
    except Exception:  # noqa: BLE001 -- no TP group yet / a unit context: the three-rank world of before
        return 3


def born_tensors(layer: Any, specs: Sequence[Tuple[str, Tuple[int, ...], torch.dtype]], *, world: int = 3,
                 alloc: Optional[Callable[[int], Tuple[Any, torch.Tensor]]] = None) -> Optional[Dict[str, torch.Tensor]]:
    """One exportable allocation for ``layer``'s big Marlin fields; ``{field: view}`` (zero-filled) to build the parameters
    from, the arena recorded on ``layer._formhp_direct_arena``. None (the stock ``torch.empty`` path) when the allocation is
    refused -- named once."""
    try:
        lay = born_layout(specs, world=world)
        handle, buf = (alloc or _default_born_alloc)(lay.size)
        out: Dict[str, torch.Tensor] = {}
        for f, shape, dt in specs:
            off, per, n = lay.fields[f]
            out[f] = buf[off:off + per * n].view(dt).view(tuple(int(d) for d in shape))
        buf.zero_()
        layer._formhp_direct_arena = BornArena(handle, buf, lay,
                                               {f: (lay.fields[f][0], GS_RESERVE * lay.fields[f][2]) for f, _n in _gs_fields()})
        return out
    except Exception as exc:  # noqa: BLE001 -- the stock path, by name
        if not _BORN_SAID:
            _BORN_SAID.append(str(exc))
            logger.warning("FORMHP-SWAP-P2P-DIRECT born arena refused (%s: %s): this layer loads into torch memory and the "
                           "open moves it (with a layer as peak)", type(exc).__name__, exc)
        return None


def born_for_create(layer: Any, specs: Sequence[Tuple[str, Tuple[int, ...], torch.dtype]], *,
                    host_staged: bool = False, in_place: Optional[bool] = None) -> Optional[Dict[str, torch.Tensor]]:
    """The MoE method's hook (``ModelOptNvFp4FusedMoEMethod.create_weights``): views for the big fields when THIS process
    is a Form B 3080 peer building a tier module on its card with the direct path on; None = the stock path."""
    if host_staged or not bool(getattr(layer, "_formhp_tier_module", False)) or not born_on(in_place):
        return None
    if not torch.cuda.is_available():
        return None
    try:
        from flliper.srt.formhp_construct import role_of_current_process

        role = role_of_current_process()
    except Exception:  # noqa: BLE001
        role = None
    if role is None or role == "host":
        return None
    return born_tensors(layer, specs, world=born_world())


@torch.no_grad()
def adopt_born(mod: Any, layer: int, arena: BornArena) -> Tuple[Optional["LayerLayout"], str]:
    """A layer born in its allocation: the big fields must still be views at their offsets (the repack wrote in place);
    the global scales (new [E, 1] tensors of the repack) are copied into their reserved rows, compared, re-pointed.
    -> (layout with the real per-expert sizes, '') or (None, why)."""
    lay = arena.layout
    fields = dict(lay.fields)
    why = _born_intact(mod, layer, arena)
    if why:
        return None, why
    news: List[Tuple[Any, torch.Tensor]] = []
    for f, name in _gs_fields():
        p = getattr(mod, name, None)
        off, cap = arena.gs_reserved[f]
        if not isinstance(p, torch.Tensor) or p.dim() == 0:
            return None, f"layer {layer}: no tensor parameter {name}"
        n = int(p.shape[0])
        nb = int(p.numel() * p.element_size())
        if n != int(lay.fields["w13"][2]) or nb > int(cap) or nb % n:
            return None, f"layer {layer}: {name} ({nb} B for {n} slots) does not fit its reserved {cap} B"
        src = p.data.contiguous()
        dst = arena.buf[off:off + nb].view(src.dtype).view(src.shape)
        dst.copy_(src)
        if not torch.equal(dst.reshape(-1).view(torch.uint8), src.reshape(-1).view(torch.uint8)):
            return None, f"layer {layer}: the copy of {name} is not bit-identical"
        news.append((p, dst))
        fields[f] = (int(off), nb // n, n)
    for p, dst in news:
        p.data = dst
    return LayerLayout(int(layer), int(lay.size), fields, int(lay.check_off), -1), ""


def born_geometry(mod: Any, arena: BornArena) -> "LayerLayout":
    """formhp-bornmove-1110: the layout of a born layer as the 5090 sees it after the open (:func:`adopt_born`): the big fields exact, the global
    scales with their REAL bytes per expert (``[E, 1]`` of the activation dtype, 2 B) instead of the reserved :data:`GS_RESERVE` -- the dense views
    PF2b writes over BAR1 are addressed with the real ones (``lanes.ptr``), so a pool range cut with the reserved width would run into them. Read only
    (no copy, no re-pointing); a global scale that is not there / does not fit keeps its reserved row. Never raises."""
    lay = arena.layout
    fields = dict(lay.fields)
    for f, name in _gs_fields():
        p = getattr(mod, name, None)
        if f not in fields or not isinstance(p, torch.Tensor) or p.dim() == 0:
            continue
        off, _per, slots = fields[f]
        n = int(p.shape[0])
        nb = int(p.numel() * p.element_size())
        if n == int(slots) and n > 0 and nb % n == 0 and nb <= GS_RESERVE * n:
            fields[f] = (int(off), nb // n, n)
    return LayerLayout(int(lay.layer), int(lay.size), fields, int(lay.check_off), int(lay.selftest_off))


# ---------------------------------------------------------------------------------------------------------------------
# the 3080 side: the arena into exportable allocations
# ---------------------------------------------------------------------------------------------------------------------
def storage_alone(t: torch.Tensor) -> bool:
    """``t`` is the only tensor on its storage and covers all of it (contiguous, offset 0) -- re-pointing it then frees the
    old bytes and no other reader keeps routing to them."""
    if not t.is_contiguous() or t.storage_offset() != 0:
        return False
    st = t.untyped_storage()
    if int(st.nbytes()) != int(t.numel() * t.element_size()):
        return False
    fn = getattr(torch._C, "_storage_Use_Count", None)
    if fn is None:
        return False
    return int(fn(st._cdata)) <= 2  # the tensor + the temporary storage object of this call


@dataclass
class LayerLayout:
    """One layer allocation: ``fields[f] = (offset, bytes per expert, slots)``, the byte-check area and the self-test tail."""

    layer: int
    size: int
    fields: Dict[str, Tuple[int, int, int]]
    check_off: int
    selftest_off: int = -1

    @property
    def expert_bytes(self) -> int:
        return sum(p for _o, p, _n in self.fields.values())


def layer_layout(mod: Any, layer: int, *, world: int, selftest: bool = False) -> Tuple[Optional[LayerLayout], str]:
    """The layout of ``mod``'s Marlin parameters in one allocation (fields 4-KiB aligned, then the check area, then -- for the
    self-test layer -- :data:`SELFTEST_EXPERTS` expert rows). -> (layout, '') or (None, why)."""
    off = 0
    fields: Dict[str, Tuple[int, int, int]] = {}
    n0 = None
    for f, name in _field_params():
        p = getattr(mod, name, None)
        if not isinstance(p, torch.Tensor) or p.dim() == 0:
            return None, f"layer {layer}: no tensor parameter {name}"
        n = int(p.shape[0])
        if n0 is None:
            n0 = n
        elif n != n0:
            return None, f"layer {layer}: {name} has {n} slots, w13 {n0}"
        if not storage_alone(p):
            return None, f"layer {layer}: {name} is not alone on its storage (a view / another alias would keep routing)"
        nb = int(p.numel() * p.element_size())
        if n <= 0 or nb % n:
            return None, f"layer {layer}: {name} {nb} B is not {n} equal slot rows"
        fields[f] = (off, nb // n, n)
        off = _align(off + nb)
    check_off = off
    off = _align(off + int(world) * CHECK_SLOT)
    st_off = -1
    if selftest:
        st_off = off
        off = _align(off + SELFTEST_EXPERTS * _align(sum(p for _o, p, _n in fields.values())))
    return LayerLayout(int(layer), int(off), fields, int(check_off), int(st_off)), ""


@dataclass
class Adopted:
    """What :func:`adopt_layers` did on this 3080: per layer its layout and allocation (``owned``: the allocator's handle
    tuples in layer order), ``why`` = '' when every layer moved."""

    layouts: Dict[int, LayerLayout] = field(default_factory=dict)
    owned: List[Any] = field(default_factory=list)
    order: List[int] = field(default_factory=list)
    why: str = ""
    moved_bytes: int = 0
    born: int = 0  # formhp-p2pborn-1029: layers born in their allocation (no move)
    #: the self-test allocation: (handle, layout with selftest_off 0 and its check area)
    selftest: Optional[Tuple[Any, LayerLayout]] = None


@torch.no_grad()
def adopt_layers(mods: Mapping[int, Any], alloc: Callable[[int], Tuple[Any, torch.Tensor]], *, world: int,
                 free_bytes: Optional[Callable[[], Optional[int]]] = None, release: Optional[Callable[[], None]] = None,
                 margin: int = 400 << 20, allow_move: bool = False,
                 free: Optional[Callable[[Any], None]] = None, granule: int = 2 << 20) -> Adopted:
    """Move every layer's Marlin parameters into its own allocation from ``alloc(size) -> (handle, uint8 tensor of size)``:
    copy, compare bit for bit, re-point the parameter (``param.data``: the module, the Marlin call and every block built
    afterwards see the new bytes), drop the old storage, ``release()`` (the allocator cache back to the driver) before the
    next layer -- one layer of extra VRAM at the peak. Stops by name (``why``) before a layer whose allocation the free VRAM
    (``free_bytes() - margin``, the near-OOM line) does not pay or whose parameter is not alone on its storage; the layers
    moved so far stay moved (the compute does not care where its bytes live).

    formhp-p2pborn-1029 (formb175 boot_..._1029_004905: TP2 moved layers 0-2, stopped at 3 "445 MiB does not fit the free
    403 MiB", then OOM deaths on both 3080s -- the freed old storage stayed in the memory saver's tag pool, never back at the
    driver, so every moved layer counted twice and the abort stranded it): production (``allow_move`` False) MOVES NOTHING.
    Every layer must be born in its allocation; that is verified for all layers BEFORE the first allocation, so an abort costs
    net 0 MiB. The self-test allocation (the only one made here) is handed back through ``free`` on every later failure.
    ``allow_move`` (tests / an explicit opt-in) keeps the copy-then-repoint path and stops as soon as the measured free VRAM
    shows the old bytes did not return to the driver."""
    out = Adopted()
    if not allow_move:  # verify everything first: nothing is allocated or re-pointed before the whole arena is known born
        for layer in sorted(mods):
            arena = getattr(mods[layer], "_formhp_direct_arena", None)
            if arena is None:
                out.why = (f"layer {layer}: not born in an exportable allocation (FLLIPER_FORMHP_SWAP_P2P_DIRECT_BORN off or the "
                           "allocation was refused at load) -- nothing moved, nothing allocated (no move with a layer as peak)")
                return out
            why = _born_intact(mods[layer], layer, arena)
            if why:
                out.why = why
                return out
            # z1b21-1115: the byte-check area of the born allocation holds one slot per rank of the TP group (open_adopted_regions would refuse it later, collectively, with a message that names no cause)
            have = int(arena.layout.size) - int(arena.layout.check_off)
            if have < int(world) * CHECK_SLOT:
                out.why = (f"layer {layer}: its born allocation has a byte-check area of {have // CHECK_SLOT} slot(s), the TP world of {int(world)} ranks needs {int(world)} "
                           f"(born_world() read {have // CHECK_SLOT} when the arena was created)")
                return out
    for layer in sorted(mods):
        mod = mods[layer]
        arena = getattr(mod, "_formhp_direct_arena", None)
        if arena is not None:  # formhp-p2pborn-1029: born in its allocation -- nothing to move, no peak
            lay, why = adopt_born(mod, layer, arena)
            if lay is None:
                out.why = why
                return out
            out.layouts[layer] = lay
            out.owned.append(arena.handle)
            out.order.append(int(layer))
            out.born += 1
            continue
        lay, why = layer_layout(mod, layer, world=world)
        if lay is None:
            out.why = why
            return out
        fb = None
        if free_bytes is not None:
            fb = free_bytes()
            if fb is not None and int(fb) - int(margin) < lay.size:
                out.why = (f"layer {layer}: its allocation of {lay.size >> 20} MiB does not fit the free "
                           f"{int(fb) >> 20} MiB less the near-OOM line {int(margin) >> 20} MiB")
                return out
        f0 = fb  # the free VRAM measured before this layer's allocation (None = unmeasured: no release check)
        try:
            handle, buf = alloc(lay.size)
        except Exception as exc:  # noqa: BLE001 -- a refused allocation stops the move by name
            out.why = f"layer {layer}: allocation of {lay.size} B failed ({type(exc).__name__}: {exc})"
            return out
        news: List[Tuple[Any, torch.Tensor]] = []
        for f, name in _field_params():
            p = getattr(mod, name)
            off, per, n = lay.fields[f]
            dst = buf[off:off + per * n].view(p.dtype).view(p.shape)
            dst.copy_(p.data)
            news.append((p, dst))
        for p, dst in news:
            if not torch.equal(dst.reshape(-1).view(torch.uint8), p.data.reshape(-1).view(torch.uint8)):
                out.why = f"layer {layer}: the copy into the allocation is not bit-identical"
                return out
        for p, dst in news:
            p.data = dst
        del news
        # formhp-bornmove-1110: the moved arena's geometry for the peer's stage pool (formhp_peer_rows.register_born); undo_adopted drops it again
        mod._formhp_moved_arena = (int(buf.data_ptr()), lay)
        out.layouts[layer] = lay
        out.owned.append(handle)
        out.order.append(int(layer))
        out.moved_bytes += lay.size
        if release is not None:
            release()
        if f0 is not None:
            f1 = free_bytes()
            # the old bytes must be back at the driver: free may only drop by the allocation's rounding beyond them
            old_b = sum(int(lay.fields[f][1]) * int(lay.fields[f][2]) for f in lay.fields)
            # (f0 - f1) = the new allocation (+ its rounding up to one granule) - the old bytes that came back
            if f1 is not None and (int(f0) - int(f1)) - (int(lay.size) - old_b) - int(granule) > old_b // 2:
                out.why = (f"layer {layer}: the old storage did not return to the driver (free {int(f0) >> 20} -> "
                           f"{int(f1) >> 20} MiB for a {lay.size >> 20} MiB allocation) -- moving stopped")
                return out
    # the self-test allocation (SELFTEST_EXPERTS expert rows + its check area): small, booked in the plan's peer post
    if out.layouts:
        eb = max(l_.expert_bytes for l_ in out.layouts.values())
        st_size = _align(SELFTEST_EXPERTS * _align(eb))
        size = _align(st_size + int(world) * CHECK_SLOT)
        if free_bytes is not None:
            fb = free_bytes()
            if fb is not None and int(fb) - int(margin) < size:
                out.why = (f"the self-test allocation of {size >> 20} MiB does not fit the free {int(fb) >> 20} MiB less the "
                           f"near-OOM line {int(margin) >> 20} MiB")
                return out
        try:
            handle, _buf = alloc(size)
        except Exception as exc:  # noqa: BLE001
            out.why = f"the self-test allocation of {size} B failed ({type(exc).__name__}: {exc})"
            return out
        out.selftest = (handle, LayerLayout(-1, size, {}, st_size, 0))
    return out


def release_selftest(adopted: Adopted, free: Optional[Callable[[Any], None]]) -> None:
    """Hand the self-test allocation back (every failure after :func:`adopt_layers`): an abort costs net 0 MiB."""
    if adopted.selftest is not None and free is not None:
        try:
            free(adopted.selftest[0])
        finally:
            adopted.selftest = None


def _born_intact(mod: Any, layer: int, arena: BornArena) -> str:
    """'' when every big field of ``mod`` is still the view at its offset of the born allocation, else why."""
    base = int(arena.buf.data_ptr())
    for f, name in _born_fields():
        p = getattr(mod, name, None)
        off, per, n = arena.layout.fields[f]
        if not isinstance(p, torch.Tensor) or int(p.data_ptr()) != base + int(off) or \
                int(p.numel() * p.element_size()) != int(per) * int(n) or int(p.shape[0]) != int(n):
            return (f"layer {layer}: {name} is no longer the view at offset {off} of its born allocation (the load or the "
                    "repack re-allocated it)")
    return ""


def undo_on() -> bool:
    """formhp-adoptundo-1029: FLLIPER_FORMHP_SWAP_DIRECT_UNDO (default on; 0 = an abandoned adoption keeps its layers moved)."""
    return _env_flag("FLLIPER_FORMHP_SWAP_DIRECT_UNDO", True)


def undo_adopted(mods: Mapping[int, Any], adopted: Adopted, free: Callable[[Any], None], *,
                 sync: Optional[Callable[[], None]] = None, release: Optional[Callable[[], None]] = None) -> int:
    """formhp-adoptundo-1029 (formb175 e984d7aba6 TP1/TP2: "direct: arena adoption: layer 2: its allocation of 553 MiB
    does not fit the free 661 MiB less the near-OOM line 400 MiB" -> p2p=off, yet layers 0 and 1 STAYED in their VMM
    allocations while their old storage stayed in the torch cache: FORMHP-PEERGRAPH "allocated=16452 ... graph_pool+live_cache=
    1450MiB" against 17488 / 338 the boots before, FORMHP-PEER-VRAM free_mib 47/53 against 1079-1117 -- ~1.1 GiB per 3080 paid
    twice for lanes that never opened; TP1 died in fused_marlin_moe, "Tried to allocate 100.00 MiB ... 31.44 MiB is
    free"): an adoption that does not open the lanes goes back. Every moved layer's parameters are copied into fresh torch
    storage (the cache that still holds the old blocks pays it first), re-pointed, ``sync()``, then its allocation is freed
    (``free(handle)``) and ``release()`` hands the cache back. ``adopted`` is emptied. -> bytes given back."""
    back = 0
    for layer, handle in zip(list(adopted.order), list(adopted.owned)):
        mod = mods[layer]
        if getattr(mod, "_formhp_direct_arena", None) is not None:
            continue  # formhp-p2pborn-1029: a born layer's allocation IS its weights (nothing paid twice): it stays
        for _f, name in _field_params():
            p = getattr(mod, name)
            dst = torch.empty_like(p.data, memory_format=torch.contiguous_format)
            dst.copy_(p.data)
            p.data = dst
        if getattr(mod, "_formhp_moved_arena", None) is not None:  # formhp-bornmove-1110: its allocation goes back -- no pool range may point into it
            try:
                delattr(mod, "_formhp_moved_arena")
            except AttributeError:
                pass
        if sync is not None:
            sync()
        free(handle)
        back += int(adopted.layouts[layer].size)
    adopted.order.clear()
    adopted.owned.clear()
    adopted.layouts.clear()
    adopted.moved_bytes = 0
    if release is not None:
        release()
    return back


def abandon_adoption(mods: Mapping[int, Any], adopted: Adopted, *, mine: bool, free: Callable[[Any], None],
                     sync: Optional[Callable[[], None]] = None, release: Optional[Callable[[], None]] = None,
                     region: Any = None, reason: str = "", rank: int = -1) -> int:
    """formhp-adoptundo-1029: the direct lanes do not open -- the region (if bound) closes and, on a 3080 that moved layers,
    :func:`undo_adopted` gives them back (FLLIPER_FORMHP_SWAP_DIRECT_UNDO). A failing undo is named, the layers then stay
    (they compute either way). -> bytes given back."""
    if region is not None:
        region.close()
    if not (mine and adopted.order and undo_on()):
        return 0
    n = len(adopted.order)
    try:
        back = undo_adopted(mods, adopted, free, sync=sync, release=release)
    except Exception as exc:  # noqa: BLE001
        logger.error("FORMHP-SWAP-P2P-DIRECT adoption NOT undone on rank %d (%s: %s): %d layer(s) stay in VMM",
                     rank, type(exc).__name__, exc, len(adopted.order))
        return 0
    logger.warning("FORMHP-SWAP-P2P-DIRECT adoption undone on rank %d: %d layer(s) back in torch storage, %d MiB of VMM "
                   "freed (%s; FLLIPER_FORMHP_SWAP_DIRECT_UNDO)", rank, n, back >> 20, reason)
    return back


def field_rows(t: torch.Tensor) -> torch.Tensor:
    """A Marlin field ``[E, ...]`` as ``[E, bytes per expert]`` uint8 rows (a view)."""
    if not t.is_contiguous():
        raise RuntimeError("a Marlin field is not contiguous")
    return t.reshape(t.shape[0], -1).view(torch.uint8).reshape(t.shape[0], -1)


def bytes_checksum(flat: torch.Tensor) -> Tuple[int, int]:
    """(sum of bytes, position-weighted sum) of a uint8 tensor -- exact in int64, position-sensitive."""
    a = flat.reshape(-1).to(torch.int64)
    w = (torch.arange(a.numel(), dtype=torch.int64, device=a.device) % 1021) + 1
    return int(a.sum()), int((a * w).sum())


# ---------------------------------------------------------------------------------------------------------------------
# the lanes (host side: writes / reads into the 3080 slots; 3080 side: the pointer witness)
# ---------------------------------------------------------------------------------------------------------------------
def landed_scale_gate(lanes: Any, items: Sequence[Tuple[int, int, int, int]], dtype: torch.dtype, dev: Any, job: int,
                      bad_out: Optional[List[Tuple[int, int, int, int]]] = None) -> int:
    """formhp-e1fix-1103 (boot 230bf, 03.11.): the processed global-scale words of the 3080 SPARE slots a DOWN staging just
    wrote (``items`` = (seat, layer, expert, slot)) read back and checked finite BEFORE any commit may route tokens to them.

    230bf: job 1199 committed; the same second ``[nan-guard] FIRST non-finite mlp_out at layer 47`` (input finite, output
    rows bad: a tier partial); 14 s later job 1214 read (47, 296) out of its LIVE peer1 slot with (nan, nan, nan) -- the cascade was
    disabled and the corrupt expert computed for 20 more minutes (58 DISCRIMINATE lines, greedy ``elif n == !1:``). The DOWN path
    had no scale gate: its bit-exact read-back samples every 16th expert. The destination is what goes live, so it is what is read:
    ONE swap-engine job of raw slot addresses (``lanes.ptr``: the 5090's mapping of the 3080 allocations) into host memory, one
    stream wait, a numpy ``isfinite`` -- on the staging thread after the lanes synced (their fence + sync: the writes are complete),
    never on the scheduler thread; no tensor op. Without raw addresses / the engine: the lanes' plain field read per word. A
    non-finite word raises ``ScaleNonfiniteError`` naming the items (quarantined); the cascade's tick drops the job -- nothing of it
    was committed. -> words read."""
    from flliper.srt.layers.moe import formhp_swap_engine as se  # noqa: PLC0415
    from flliper.srt.layers.moe.formhp_swap_cascade import ScaleNonfiniteError  # noqa: PLC0415

    words: List[Tuple[int, int, int, int]] = []
    srcs: List[int] = []
    width = None
    for seat, layer, expert, slot in items:
        lay = lanes._layout(int(seat), int(layer)) if hasattr(lanes, "_layout") else lanes.layouts[int(seat)][int(layer)]
        for f in ("gs13", "gs2"):
            if f not in lay:
                continue
            per = int(lay[f][0])
            width = per if width is None else width
            if per != width:
                return 0   # a mixed geometry: not this gate's form (never the case for one format)
            words.append((int(seat), int(layer), int(expert), int(slot)))
            srcs.append(int(lanes.ptr(int(seat), int(layer), f, int(slot))) if getattr(lanes, "ptr", None) is not None else -1)
    if not words or width not in (2, 4):
        return 0
    # formhp-e1fix-1103 v5 (5): a PINNED host buffer (the engine's async D2H into pageable memory is not proven safe), unwritten = NaN
    from flliper.srt.formhp_capture_gate import gated_pin_if  # capgate-1103: a cudaHostAlloc under the capture gate

    host_t = gated_pin_if(bool(getattr(dev, "type", "cpu") == "cuda" and torch.cuda.is_available()), torch.empty,
                          (len(words) * width,), dtype=torch.uint8, what="landed_scale_gate")
    host = host_t.numpy()
    host[:] = 0xFF
    done = False
    if all(a >= 0 for a in srcs):
        ops = se.copy_ops(len(words))
        ops["dst"] = np.uint64(host_t.data_ptr()) + np.arange(len(words), dtype=np.uint64) * np.uint64(width)
        ops["src"] = np.asarray(srcs, dtype=np.uint64)
        ops["width"] = width
        from flliper.srt.formhp_capture_gate import CAPTURE_GATE  # formhp-auditfix-1104: never beside a capture (staging thread)

        with CAPTURE_GATE.foreign("landed_scale_gate"):
            if se.submit_copies(dev, host_t, ops, "down_landed_gate"):
                if getattr(dev, "type", "cpu") == "cuda":
                    torch.cuda.current_stream(dev).synchronize()
                done = True
    if not done:   # the lanes' own field reads (Python), one word at a time
        i = 0
        for seat, layer, expert, slot in items:
            lay = lanes._layout(int(seat), int(layer)) if hasattr(lanes, "_layout") else lanes.layouts[int(seat)][int(layer)]
            for f in ("gs13", "gs2"):
                if f not in lay:
                    continue
                buf = torch.empty((1, width), dtype=torch.uint8, device=dev)
                lanes._read(int(seat), int(layer), f, int(slot), buf)
                lanes._sync(buf.device)
                host[i * width:(i + 1) * width] = buf.reshape(-1).cpu().numpy()
                i += 1
    if dtype == torch.bfloat16 and width == 2:
        vals = (host.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    elif dtype == torch.float16 and width == 2:
        vals = host.view(np.float16).astype(np.float32)
    elif width == 4:
        vals = host.view(np.float32)
    else:
        return 0
    from flliper.srt.layers.moe import formhp_globals_guard as _gg  # noqa: PLC0415  (formhp-gs0-1110: non-finite OR zero)

    bad_idx = np.flatnonzero(_gg.bad_words(vals))
    if bad_idx.size == 0:
        return len(words)
    if bad_out is not None:   # v5b (3): the nan-guard's response collects instead of raising
        seen_b = set()
        for i in bad_idx.tolist():
            if words[i] not in seen_b:
                seen_b.add(words[i])
                bad_out.append(words[i])
        return len(words)
    from flliper.srt import formhp_quarantine as _fq  # noqa: PLC0415

    bad, seen, bad_slots = [], set(), []
    for i in bad_idx.tolist():
        seat, layer, expert, slot = words[i]
        if (layer, expert) in seen:
            continue
        seen.add((layer, expert))
        _fq.add(layer, expert, "DOWN landing: non-finite scale in the 3080 slot")
        bad.append(f"layer={layer} expert={expert} -> seat{seat}:{slot}")
        bad_slots.append((int(seat), int(layer), int(expert), int(slot)))
    msg = (f"DOWN landing job {job}: {len(bad)} 3080 slot(s) hold non-finite / zero global scales after the write -- not committed "
           f"(quarantined): " + "; ".join(bad[:4]) + (" ..." if len(bad) > 4 else ""))
    logger.error("FORMHP-SWAP SCALE-NONFINITE %s", msg)
    from flliper.srt.layers.moe.formhp_swap_cascade import ZeroGlobalsError  # noqa: PLC0415

    err = (ZeroGlobalsError if _gg.guard_on() and _gg.any_zero(vals) else ScaleNonfiniteError)(msg)
    err.bad_slots = bad_slots   # slotquar-1104: (seat, layer, expert, 3080 slot) -- the drop quarantines the SLOTS, not only the experts
    raise err


class DirectAddressRefused(RuntimeError):
    """pf5i-1113: a direct-lane copy whose source or destination range the DRIVER does not know (reserved-but-unmapped VMM, freed, never mapped). ``cudaMemcpyAsync(cudaMemcpyDefault)`` reads such an address as
    pageable HOST memory and the CPU copy faults: SIGSEGV of the whole scheduler process, no Python frame, no name (boots PF5F / PF5G: ``barlink_bar1.memcpy_async <- formhp_swap_direct.read <-
    read_runs <- formhp_pf2b_xfer.run``). Raised BEFORE the call, named; the PF2b place swap turns it into a refusal (today's path)."""


#: probe step along a range: the VMM chunk / granule (a hole is whole granules)
_PROBE_STEP = 2 << 20
_PROBE_MAX = 4096
ADDR_CHECK_ENV = "FLLIPER_FORMHP_SWAP_DIRECT_ADDR_CHECK"


def addr_check_on() -> bool:
    return str(os.environ.get(ADDR_CHECK_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def check_range_known(what: str, addr: int, n: int, probe: Optional[Callable[[int], bool]] = None) -> None:
    """pf5i-1113: ``[addr, addr + n)`` must be known to the driver at its first byte, its last byte and every ``_PROBE_STEP`` between (``cuPointerGetAttribute`` through
    ``weight_exchange_bounce.ptr_attrs``: a READ that cannot fault, rc != 0 = no context knows the address). Raises :class:`DirectAddressRefused` naming the first unknown address.
    ``n <= 0`` or a null address is refused too. ``probe(addr) -> bool`` for tests. Nothing is checked with the switch off (``FLLIPER_FORMHP_SWAP_DIRECT_ADDR_CHECK=0``)."""
    if not addr_check_on():
        return
    a, ln = int(addr), int(n)
    if a <= 0 or ln <= 0:
        raise DirectAddressRefused(f"direct lanes: {what}: address {a:#x} length {ln} is no range")
    if probe is None:
        try:
            from flliper.srt.pdflip.weight_exchange_bounce import ptr_attrs
        except Exception:  # noqa: BLE001 -- no probe in this process: the copy runs unchecked as before
            return

        def probe(x: int) -> bool:
            rc, _t, _d = ptr_attrs(int(x))
            return rc in (0, -1)      # -1 = the probe itself failed (named by ptr_attrs): never a refusal of a copy that may be fine
    pts = [a, a + ln - 1]
    step = max(_PROBE_STEP, ln // _PROBE_MAX + 1)
    pts.extend(range(a + step, a + ln - 1, step))
    for x in pts:
        if not probe(x):
            raise DirectAddressRefused(f"direct lanes: {what}: address {x:#x} (range {a:#x} + {ln} B, offset {x - a}) is not known to the driver (unmapped / freed): the copy is refused by name "
                                       "(cudaMemcpyDefault would read it as host memory and fault the process)")


class SeatLaneError(RuntimeError):
    """formhp-p1cascade-1107: an error that belongs to ONE partner seat's lane (no allocation of a layer on that seat; a data MISMATCH stays a
    whole-cascade DISABLED: a corruption signal is not a lane-layout question). ``seat`` = the lane seat index (``seat_of_tier`` value). The cascade answers it with ``FORMHP-SWAP
    SEAT-OFF seat=..`` for that seat alone (a staging job is dropped, the seat's tiers become static, every other seat keeps swapping)
    instead of ``FORMHP-SWAP DISABLED`` for the whole cascade (07.11.: 4 of 4 five-card boots had jobs=0 for this reason, 230v5k..l)."""

    def __init__(self, seat: int, msg: str):
        super().__init__(msg)
        self.seat = int(seat)


#: nemochonk-1223: how long :meth:`DirectLanes._cross_table` takes the arenas' addresses for read -- the jobs of one flush, never the next round's
CROSS_SIG_S = 1e-3


class DirectLanes:
    """formhp-p2pdirect-1028 host <-> 3080 lanes straight into the expert slots. The cascade reads ``direct`` (True),
    ``slots`` (the admission's lane cap: never binding -- the 3080's spare ring is), ``disabled`` (fallback), ``label``,
    ``check``, ``xfer``.

    Backend (host): ``write(seat, layer, field, slot0, src_rows)`` posts ``src_rows`` ([m, bytes] uint8, this card) into the
    3080's slots ``slot0..slot0+m-1``; ``read(seat, layer, field, slot0, dst_rows)`` reads them into ``dst_rows``;
    ``fence(seat)`` = a non-posted read on that 3080's path; ``sync(device)`` = the stream is done."""

    direct = True
    push_up = False
    up_put = None
    up_own = None

    def __init__(self, layouts: Mapping[int, Mapping[int, Mapping[str, Tuple[int, int]]]], *, write: Callable,
                 read: Callable, fence: Callable, sync: Optional[Callable] = None, label: str = "direct",
                 slots: int = 1 << 20):
        #: layouts[seat][layer][field] = (bytes per expert, slots on that 3080)
        self.layouts = {int(s): {int(l): dict(v) for l, v in d.items()} for s, d in layouts.items()}
        self._write, self._read, self._fence = write, read, fence
        self._sync = sync or (lambda dev: torch.cuda.current_stream(dev).synchronize()
                              if isinstance(dev, torch.device) and dev.type == "cuda" else None)
        self.label = label
        self.slots = int(slots)
        self.disabled = ""
        self._ck_n = 0
        self.check: Dict[str, int] = {"down_checked": 0, "up_checked": 0, "mismatch": 0, "retry_ok": 0}
        self.xfer: Dict[str, int] = {"down": 0, "up": 0, "down_bytes": 0, "up_bytes": 0, "down_calls": 0, "up_calls": 0}
        #: 3080 side: {(layer, field): data_ptr} of the adopted allocation -- a block that no longer points there refuses
        self.peer_ptrs: Dict[Tuple[int, str], int] = {}
        self.region: Any = None
        #: formhp-directnative-1029 raw addresses for the native path (None = the Python path): ``ptr(seat, layer, field,
        #: slot)`` = the address of that 3080 slot as the engine's copies see it (linear in the slot: + slot x bytes per
        #: expert), ``fence_src(seat)`` = 4 bytes on that 3080's path, ``fence_ptr`` = the local fence word
        self.ptr: Optional[Callable[[int, int, str, int], int]] = None
        self.fence_src: Optional[Callable[[int], int]] = None
        self.fence_ptr: Optional[int] = None
        #: formhp-coldstart-1029: the SM-copy probe's material -- {seat: (BAR1 address of the self-test tail, a device tensor with the bytes to write)}
        #: and the raw write / read of an address (set by the creation; absent in the in-process tests)
        self.sm_area: Dict[int, Tuple[int, torch.Tensor]] = {}
        self.raw_write: Optional[Callable] = None
        self.raw_read: Optional[Callable] = None
        #: formhp-coldstart-1029 stage 2b: the engine's field table per (seat, layer, down) -- (signature, rows, the 3080's slots) -- and the
        #: device rate per direction [jobs, bytes, device ns, slow jobs]
        self._ft: Dict[Tuple[int, int, bool], Tuple[Tuple, np.ndarray, int]] = {}
        self.rate: Dict[str, List[int]] = {"down": [0, 0, 0, 0], "up": [0, 0, 0, 0]}
        #: formhp-p2ppeers-1123: on a 3080, the OTHER seats whose slots this card writes / reads straight over BAR1 -- proven at boot
        #: (``_peer_probe``: bit-exact both ways, the owner's checksum, the moves path's own probe); [] = no such path on this rank. On the
        #: 5090: the seats that have it among each other (what a plan may ask of them). ``peer_why`` = why not, ``peer_rate`` = the probe's line.
        self.peer_seats: List[int] = []
        self.peer_why: str = ""
        self.peer_rate: str = ""
        #: nemochonk-422b-1223: formhp_card_paths.CardPaths -- every card reads every other one (the V100s too); None = only the lanes above
        self.paths: Any = None

    def _member(self, seat: int) -> bool:
        """``seat`` is a V100 the card paths opened (not one of the 3080 lanes)."""
        return self.paths is not None and int(seat) not in self.layouts and int(seat) in self.paths.layouts

    # -- the checks ----------------------------------------------------------------------------------------------
    def _ck_take(self, down: bool = False) -> bool:
        from flliper.srt.layers.moe.formhp_swap_cascade import p2p_check_every, p2p_check_every_down

        every = p2p_check_every_down() if down else p2p_check_every()   # formhp-e1fix-1103 v5 (2): every DOWN expert
        if every <= 0:
            return False
        self._ck_n += 1
        return (self._ck_n - 1) % every == 0

    def _fall_back(self, why: str) -> None:
        if not self.disabled:
            self.disabled = why
            logger.error("FORMHP-SWAP-P2P-CHECKSUM fallback: direct BAR1 lanes off for new plans (%s); host <-> 3080 moves go "
                         "through the host mailbox", why)

    def _mismatch(self, direction: str, seat: int, job: int, bad: Sequence[Tuple[int, int, int]], what: str) -> None:
        self.check["mismatch"] += len(bad)
        logger.error("FORMHP-SWAP-P2P-CHECKSUM MISMATCH %s seat=%d job=%s (layer, expert, slot)=%s (%s) -- not landed as read; "
                     "rewritten / re-read once, later jobs move host <-> 3080 through the mailbox "
                     "(FLLIPER_FORMHP_SWAP_P2P_CHECK)", direction, seat, job, [tuple(b) for b in bad], what)

    def has_seat(self, seat: int) -> bool:
        """formhp-p1cascade-1107: True when ``seat`` has a direct lane at all (its 3080 adopted allocations are known here). The
        lanes are keyed by the position in the BAR1 seat list (the 3080s); a partner without a swap lane (a V100 seat, a seat started
        with swaps=0) is not among them -- the cascade asks this instead of discovering it as an error inside a job."""
        return int(seat) in self.layouts

    def _layout(self, seat: int, layer: int) -> Mapping[str, Tuple[int, int]]:
        lay = self.layouts.get(int(seat), {}).get(int(layer)) or (self.paths.layouts.get(int(seat), {}).get(int(layer)) if self.paths is not None else None)
        if lay is None:
            raise SeatLaneError(int(seat), f"direct lanes: no allocation of layer {layer} on seat {seat}")
        return lay

    @staticmethod
    def _runs(items: Sequence[Tuple[int, int]]) -> List[Tuple[int, int, int]]:
        """(src, dst) pairs -> (src0, dst0, m) runs where both sides are consecutive."""
        out: List[Tuple[int, int, int]] = []
        for s, d in items:
            if out and out[-1][0] + out[-1][2] == s and out[-1][1] + out[-1][2] == d:
                out[-1] = (out[-1][0], out[-1][1], out[-1][2] + 1)
            else:
                out.append((int(s), int(d), 1))
        return out

    def _check_rows(self, seat: int, layer: int, slot: int, want: Mapping[str, torch.Tensor],
                    sync: Optional[Callable] = None) -> bool:
        """The 3080's slot ``slot`` read back over BAR1, every field equal to ``want[f]`` ([bytes] uint8). ``sync`` = the wait
        after each read (default the lanes' ``_sync``; the native path passes the parked one)."""
        sync = sync or self._sync
        for f in _fields():
            tmp = torch.empty_like(want[f]).reshape(1, -1)
            self._read(seat, layer, f, slot, tmp)
            sync(tmp.device)
            if not torch.equal(tmp.reshape(-1), want[f].reshape(-1)):
                return False
        return True

    # -- the sampled check after a DOWN / UP (shared by the Python and the native path) ---------------------------------
    def _down_verify(self, seat: int, job: int, checks: Sequence[Tuple[int, int, int, int]], blocks: Mapping[int, Any],
                     dev: Any, sync: Callable, bad: Optional[List[Tuple]] = None) -> None:
        """``checks`` = (layer, expert, 5090 slot, 3080 slot) read back over BAR1 and compared; a mismatch is rewritten once
        (every field), a second mismatch raises, a repaired one falls back to the mailbox for new plans. ``bad`` = the mismatches a moves
        read-back already found (formhp-coldstart-1029: one job + one compare instead of a read + sync per field)."""
        if bad is None:
            bad = [c for c in checks if not self._check_rows(seat, c[0], c[3], self._src_rows(blocks[c[0]], c[2]), sync)]
        self.check["down_checked"] += len(checks)
        if bad:
            self._mismatch("down", seat, job, [(l, e, d) for l, e, _s, d in bad], "read-back over BAR1 != the 5090's slot")
            for layer, _e, s, d in bad:  # every field of the expert once more
                for f in _fields():
                    self._write(seat, layer, f, d, field_rows(getattr(blocks[layer], f))[s:s + 1])
            self._fence(seat)
            sync(dev)
            if any(not self._check_rows(seat, l, d, self._src_rows(blocks[l], s), sync) for l, _e, s, d in bad):
                self._fall_back(f"DOWN seat {seat} job {job}: the rewrite mismatches too")
                raise RuntimeError(f"FORMHP-SWAP-P2P-CHECKSUM MISMATCH down seat {seat} job {job}: the rewrite over BAR1 "
                                   "mismatches too")
            self.check["retry_ok"] += 1
            self._fall_back(f"DOWN seat {seat} job {job}: {len(bad)} expert(s) mismatched, rewrite matched")

    def _up_verify(self, seat: int, job: int, checks: Sequence[Tuple[int, int, int, Any, int]], dev: Any,
                   sync: Callable, bad: Optional[List[Tuple]] = None) -> None:
        """``checks`` = (layer, expert, 3080 slot, 5090 block, 5090 slot): a second read compared with what landed; a mismatch
        is re-read once (every field), a second mismatch raises (not landed), a repaired one falls back. ``bad``: as _down_verify."""
        if bad is None:
            bad = [c for c in checks if not self._check_rows(seat, c[0], c[2], self._src_rows(c[3], c[4]), sync)]
        self.check["up_checked"] += len(checks)
        if bad:
            self._mismatch("up", seat, job, [(l, e, s) for l, e, s, _b, _d in bad], "a second read != what landed")
            for layer, _e, s, b, d in bad:
                for f in _fields():
                    self._read(seat, layer, f, s, field_rows(getattr(b, f))[d:d + 1])
            sync(dev)
            if any(not self._check_rows(seat, l, s, self._src_rows(b, d), sync) for l, _e, s, b, d in bad):
                self._fall_back(f"UP seat {seat} job {job}: the re-read mismatches too")
                raise RuntimeError(f"FORMHP-SWAP-P2P-CHECKSUM MISMATCH up seat {seat} job {job}: the re-read over BAR1 "
                                   "mismatches too -- not landed")
            self.check["retry_ok"] += 1
            self._fall_back(f"UP seat {seat} job {job}: {len(bad)} expert(s) mismatched, re-read matched")

    def _native_checks(self, order: Sequence[Tuple], n: int, down: bool = False) -> List[Tuple]:
        """The sampled experts of a native call: = :meth:`_ck_take` once per moved expert in the Python path's order (the
        1st, the N+1-th, ... across calls). formhp-e1fix-1103 v5 (2): ``down`` -> ``p2p_check_every_down`` (every expert)."""
        from flliper.srt.layers.moe.formhp_swap_cascade import p2p_check_every, p2p_check_every_down

        every = p2p_check_every_down() if down else p2p_check_every()
        if every <= 0:
            return []
        out = [order[i] for i in range((-self._ck_n) % every, n, every)]
        self._ck_n += n
        return out

    # -- the native path (formhp-directnative-1029) ----------------------------------------------------------------------
    def sm_probe(self, seat: int) -> bool:
        """formhp-coldstart-1029: the one-time probe of the SM copy kernel in the REAL BAR1 path, before the first job uses it: the self-test tail of
        the 3080 is zeroed (copy engine), the self-test bytes are written through ONE ``COPY_SM`` engine job + the fence, the stream is synced, and the
        tail is read back (copy engine) and compared. True = it matches (the gate opens for every later job); False = it differs / the engine refused
        (named once, the copy-engine runs stay). None-state (no probe material, engine not up) answers False for THIS job and is retried."""
        from flliper.srt.layers.moe import formhp_swap_engine as se

        if _SM["state"] is not None:
            return bool(_SM["state"])
        area = self.sm_area.get(int(seat))
        if area is None or self.raw_write is None or self.raw_read is None or self.fence_ptr is None or self.fence_src is None:
            return False  # nothing to probe with: retried
        dst, src = area
        dev = src.device
        try:
            zeros = torch.zeros_like(src)
            self.raw_write(dst, zeros)
            sc = self._sc()
            sc._sync(dev)
            ops = se.copy_ops(2)
            ops["dst"][0], ops["src"][0], ops["width"][0], ops["kind"][0] = int(dst), int(src.data_ptr()), int(src.numel()), se.COPY_SM
            ops["dst"][1], ops["src"][1], ops["width"][1] = int(self.fence_ptr), int(self.fence_src(seat)), 4
            if not se.submit_copies(dev, src, ops, "direct_sm_probe"):
                return False  # the engine is not up / refused: retried at the next job, the copy-engine runs meanwhile
            sc._sync(dev)
            back = torch.empty_like(src)
            self.raw_read(back, dst)
            sc._sync(dev)
            same = bool(torch.equal(back, src))
        except Exception as exc:  # noqa: BLE001 -- a failed probe is a refusal, never a crash
            logger.error("FORMHP-SWAP-COPY-SM probe raised %s: %s -- the copy-engine runs stay", type(exc).__name__, exc)
            _SM["state"] = False
            return False
        _SM["state"] = same
        if same:
            logger.info("FORMHP-SWAP-COPY-SM probe ok: %d B written through the SM copy kernel into seat %d's BAR1 slot area (one launch + fence) and read back "
                        "bit-exact -- the op path's DOWN field runs may be one kernel launch (the large route: FLLIPER_FORMHP_SWAP_LARGE_ROUTE)",
                        int(src.numel()), int(seat))
        else:
            logger.error("FORMHP-SWAP-COPY-SM probe MISMATCH: %d of %d bytes differ after the SM write into seat %d -- the copy-engine runs stay",
                         int((back != src).sum()), int(src.numel()), int(seat))
        return same

    @staticmethod
    def _sc() -> Any:
        from flliper.srt.layers.moe import formhp_swap_cascade as sc

        return sc

    def _native_ready(self, down: bool) -> bool:
        if self.ptr is None or not direct_native_on():
            return False
        return not down or (self.fence_src is not None and self.fence_ptr is not None)

    @staticmethod
    def _side_ops(se: Any, sides: Sequence[Tuple[int, int]], dev: Any, down: bool) -> Tuple[List[Any], Any]:
        """The exact sidecars as copy-merge-copy over ONE local temp (the merge only ever has a local target: BAR1 is read and
        written with COPY). DOWN ``sides`` = (3080 address, 5090 value): temp <- 3080, MERGE temp <- 5090 if finite, 3080 <-
        temp; UP ``sides`` = (3080 address, 5090 target): temp <- 3080, MERGE 5090 <- temp if finite. -> (ops, temp: alive
        until after the wait)."""
        k = len(sides)
        if k <= 0:
            return [], None
        tmp = torch.empty(4 * k, dtype=torch.uint8, device=dev)
        tp = np.uint64(tmp.data_ptr()) + np.arange(k, dtype=np.uint64) * np.uint64(4)
        far = np.asarray([a for a, _b in sides], dtype=np.uint64)
        near = np.asarray([b for _a, b in sides], dtype=np.uint64)
        rd = se.copy_ops(k)
        rd["dst"], rd["src"], rd["width"] = tp, far, 4
        mg = se.copy_ops(k)
        mg["kind"], mg["width"] = se.MERGE_F32, 4
        if down:
            mg["dst"], mg["src"] = tp, near
            wr = se.copy_ops(k)
            wr["dst"], wr["src"], wr["width"] = far, tp, 4
            return [rd, mg, wr], tmp
        mg["dst"], mg["src"] = near, tp
        return [rd, mg], tmp

    def _write_runs_native(self, seat: int, job: int, by_layer: Mapping[int, List[Tuple[int, int, int]]],
                           blocks: Mapping[int, Any], n: int) -> Optional[int]:
        """formhp-directnative-1029: ``write_runs`` as ONE swap-engine job -- every field run one COPY 5090 slot -> the 3080's
        slot address, the sidecars copy-merge-copy, the read-back fence last -- then one parked wait and the sampled check.
        Same validation errors as the Python path, raised before anything is issued. None = not taken (a field / sidecar
        the raw path does not take, the engine refused): nothing was issued, the Python path runs."""
        from flliper.srt.layers.moe import formhp_swap_cascade as sc
        from flliper.srt.layers.moe import formhp_swap_engine as se

        ptr = self.ptr
        use_sm = sm_copy_on() and (_SM["state"] is True or (_SM["state"] is None and self.sm_probe(seat)))
        dev = host = None
        parts: List[Any] = []
        sides: List[Tuple[int, int]] = []
        order: List[Tuple[int, int, int, int]] = []  # (layer, expert, src, dst) in the Python path's order
        calls = moved = 0
        for layer, its in sorted(by_layer.items()):
            blk = blocks[layer]
            lay = self._layout(seat, layer)
            its.sort(key=lambda t: t[1])
            runs = np.asarray(self._runs([(s, d) for s, d, _e in its]), dtype=np.int64).reshape(-1, 3)
            for f in _fields():
                t = getattr(blk, f)
                geo = _field_geo(t)
                if geo is None:
                    return None
                if dev is None:
                    dev, host = t.device, t
                elif t.device != dev:
                    return None
                sp, per, _ne = geo
                pp, nslot = lay[f]
                if per != int(pp):
                    raise RuntimeError(f"direct lanes: field {f} of layer {layer} is {per} B on the 5090, {pp} B on seat {seat}")
                out = (runs[:, 1] < 0) | (runs[:, 1] + runs[:, 2] > int(nslot))
                if out.any():
                    _s0, d0, m = (int(v) for v in runs[int(np.argmax(out))])
                    raise RuntimeError(f"direct lanes: slots {d0}..{d0 + m - 1} outside the {nslot} of layer {layer}")
                op = se.copy_ops(int(runs.shape[0]))
                op["dst"] = int(ptr(seat, layer, f, 0)) + runs[:, 1] * per
                op["src"] = sp + runs[:, 0] * per
                op["width"] = runs[:, 2] * per
                if use_sm:
                    op["kind"] = se.COPY_SM  # one kernel launch for the consecutive runs (the engine issues a small / misaligned one as COPY)
                parts.append(op)
                calls += int(runs.shape[0])
                moved += int(runs[:, 2].sum()) * per
            for name in SIDECARS:
                side = getattr(blk, name, None)
                if name not in lay or side is None:
                    continue
                sg = _side_geo(side)
                if sg is None or int(lay[name][0]) != 4 or len({d for _s, d, _e in its}) != len(its):
                    return None  # the Python path: its byte rule / a slot named twice (sequential last-finite-wins)
                base = int(ptr(seat, layer, name, 0))
                sides.extend((base + 4 * d, sg[0] + s * sg[1]) for s, d, _e in its)
                moved += 4 * len(its)  # the 3080's slot gets 4 B either way (a non-finite 5090 value writes its own back)
            order.extend((layer, e, s, d) for s, d, e in its)
        sops, tmp = self._side_ops(se, sides, dev, down=True)
        fence = se.copy_ops(1)
        fence["dst"], fence["src"], fence["width"] = int(self.fence_ptr), int(self.fence_src(seat)), 4
        if not se.submit_copies(dev, host, np.concatenate(parts + sops + [fence]), "direct_write"):
            return None
        self.xfer["down_calls"] += calls  # the BAR1 field copies of the job (= the Python path's ctypes calls)
        checks = self._native_checks(order, n, down=True)
        sc._sync(dev)
        del tmp
        self._down_verify(seat, job, checks, blocks, dev, sc._sync)
        self.xfer["native"] = int(self.xfer.get("native", 0)) + 1
        return moved

    def _read_runs_native(self, seat: int, job: int, by_layer: Mapping[int, List[Tuple[int, int, int, Any]]],
                          n: int) -> Optional[int]:
        """formhp-directnative-1029: ``read_runs`` as ONE swap-engine job -- every field run one COPY the 3080's slot address
        -> the 5090 slot, the sidecars copy + merge (finite replaces) -- then one parked wait and the sampled second read.
        None = not taken: nothing was issued, the Python path runs."""
        from flliper.srt.layers.moe import formhp_swap_cascade as sc
        from flliper.srt.layers.moe import formhp_swap_engine as se

        ptr = self.ptr
        dev = host = None
        parts: List[Any] = []
        sides: List[Tuple[int, int]] = []
        order: List[Tuple[int, int, int, Any, int]] = []  # (layer, expert, src, block, dst)
        calls = moved = 0
        for layer, its in sorted(by_layer.items()):
            lay = self._layout(seat, layer)
            its.sort(key=lambda t: t[0])
            blk = its[0][3]
            runs = np.asarray(self._runs([(s, d) for s, d, _e, _b in its]), dtype=np.int64).reshape(-1, 3)
            for f in _fields():
                t = getattr(blk, f)
                geo = _field_geo(t)
                if geo is None:
                    return None
                if dev is None:
                    dev, host = t.device, t
                elif t.device != dev:
                    return None
                dp, per, _ne = geo
                pp, nslot = lay[f]
                if per != int(pp):
                    raise RuntimeError(f"direct lanes: field {f} of layer {layer} is {per} B on the 5090, {pp} B on seat {seat}")
                out = (runs[:, 0] < 0) | (runs[:, 0] + runs[:, 2] > int(nslot))
                if out.any():
                    s0, _d0, m = (int(v) for v in runs[int(np.argmax(out))])
                    raise RuntimeError(f"direct lanes: slots {s0}..{s0 + m - 1} outside the {nslot} of layer {layer}")
                op = se.copy_ops(int(runs.shape[0]))
                op["dst"] = dp + runs[:, 1] * per
                op["src"] = int(ptr(seat, layer, f, 0)) + runs[:, 0] * per
                op["width"] = runs[:, 2] * per
                parts.append(op)
                calls += int(runs.shape[0])
                moved += int(runs[:, 2].sum()) * per
            for name in SIDECARS:
                side = getattr(blk, name, None)
                if name not in lay or side is None:
                    continue
                sg = _side_geo(side)
                if sg is None or int(lay[name][0]) != 4 or len({d for _s, d, _e, _b in its}) != len(its):
                    return None  # the Python path: its byte rule / a 5090 slot named twice (one merge kernel, no order)
                base = int(ptr(seat, layer, name, 0))
                sides.extend((base + 4 * s, sg[0] + d * sg[1]) for s, d, _e, _b in its)
                moved += 4 * len(its)  # read over BAR1 either way (a non-finite 3080 value keeps the 5090's)
            order.extend((layer, e, s, b, d) for s, d, e, b in its)
        sops, tmp = self._side_ops(se, sides, dev, down=False)
        if not se.submit_copies(dev, host, np.concatenate(parts + sops), "direct_read"):
            return None
        self.xfer["up_calls"] += calls  # the BAR1 field copies of the job (= the Python path's ctypes calls)
        checks = self._native_checks(order, n)
        sc._sync(dev)
        del tmp
        self._up_verify(seat, job, checks, dev, sc._sync)
        self.xfer["native"] = int(self.xfer.get("native", 0)) + 1
        return moved

    # -- the moves path (formhp-coldstart-1029 stage 2b) ------------------------------------------------------------------------------
    def _ft_layer(self, seat: int, layer: int, blk: Any, down: bool, src_layer: Optional[int] = None) -> Optional[Tuple[np.ndarray, int]]:
        """The engine's field table of ONE layer (group 0, the caller sets it): every Marlin field a COPY row, every exact sidecar both sides
        carry an F32_FINITE row (finite replaces, the destination word is never read). ``down`` = 5090 block -> the 3080's slots, else the
        3080's slots -> the 5090 block. Cached per (seat, layer, direction) by the block's data pointers. -> (rows, the 3080's slots) or None (a
        field / sidecar the moves path does not take: the op path decides). A field width that differs raises the op path's error."""
        from flliper.srt.layers.moe import formhp_swap_engine as se

        lay = self._layout(seat, layer)
        sides = [(name, getattr(blk, name, None)) for name in SIDECARS if name in lay]
        sides = [(name, t) for name, t in sides if t is not None]
        ts = [getattr(blk, f) for f in _fields()]
        try:
            # Q1 SOLL-5: the 3080's addresses and every tensor's slot count belong to the key too (a scratch of another n can reuse
            # the id and the data pointers through the caching allocator)
            sig = ((id(blk),) + tuple((int(t.data_ptr()), int(t.shape[0])) for t in ts)
                   + tuple((int(t.data_ptr()), int(t.shape[0])) for _n, t in sides)
                   + tuple(int(self.ptr(seat, layer, f, 0)) for f in _fields()))
        except Exception:  # noqa: BLE001 -- not tensors: the op path names it
            return None
        # formhp-pf2b-layerbound-1121 (7): ``src_layer`` = the 5090 block is ANOTHER layer's than the 3080's slots (a cross write) -- its own cache entry
        key = (int(seat), int(layer), bool(down)) if src_layer is None else (int(seat), int(layer), bool(down), int(src_layer))
        hit = self._ft.get(key)
        if hit is not None and hit[0] == sig:
            return hit[1], hit[2]
        rows = se.fields_array(len(_fields()) + len(sides))
        nslot: Optional[int] = None
        for i, (f, t) in enumerate(zip(_fields(), ts)):
            geo = _field_geo(t)
            if geo is None:
                return None
            bp, per, ne = geo
            pp, ns = lay[f]
            if per != int(pp):
                raise RuntimeError(f"direct lanes: field {f} of layer {layer} is {per} B on the 5090, {pp} B on seat {seat}")
            far = int(self.ptr(seat, layer, f, 0))
            nslot = int(ns) if nslot is None else min(nslot, int(ns))
            src, dst, sn, dn = (bp, far, ne, int(ns)) if down else (far, bp, int(ns), ne)
            rows[i] = (src, dst, per, per, per, sn, dn, 0, se.FIELD_COPY)
        for j, (name, side) in enumerate(sides):
            sg = _side_geo(side)
            if sg is None or int(lay[name][0]) != 4:
                return None
            far = int(self.ptr(seat, layer, name, 0))
            ns, ne = int(lay[name][1]), int(side.shape[0])
            if down:
                rows[len(_fields()) + j] = (sg[0], far, 4, sg[1], 4, ne, ns, 0, se.FIELD_F32_FINITE)
            else:
                rows[len(_fields()) + j] = (far, sg[0], 4, 4, sg[1], ns, ne, 0, se.FIELD_F32_FINITE)
        self._ft[key] = (sig, rows, int(nslot or 0))
        return rows, int(nslot or 0)

    def _moves_build(self, seat: int, by_layer: Mapping[int, List[Tuple]], down: bool,
                     blocks: Optional[Mapping[int, Any]] = None) -> Optional[Tuple[np.ndarray, np.ndarray, Any, Any, List[Tuple]]]:
        """(fields, moves, device, a tensor of the call, the experts in the op path's order) of one direct unit; per LAYER Python (a cached
        table + a slot check), nothing per field or expert beyond the move list. None = the op path decides (a field / sidecar it does not take,
        a destination slot named twice: the sequential rule, blocks on two devices). The op path's range error is raised here too."""
        from flliper.srt.layers.moe import formhp_swap_engine as se

        parts: List[np.ndarray] = []
        mv: List[Tuple[int, int, int]] = []
        order: List[Tuple] = []
        dev = host = None
        for g, (layer, its) in enumerate(sorted(by_layer.items())):
            blk = blocks[layer] if down else its[0][3]
            its.sort(key=(lambda t: t[1]) if down else (lambda t: t[0]))
            got = self._ft_layer(seat, layer, blk, down)
            if got is None:
                return None
            rows, nslot = got
            far = [t[1] if down else t[0] for t in its]
            if min(far) < 0 or max(far) >= nslot:  # the op path's message: the first run of the 3080's slots outside the layout
                for a, b, m in self._runs([(t[0], t[1]) for t in its]):
                    f0 = b if down else a
                    if f0 < 0 or f0 + m > nslot:
                        raise RuntimeError(f"direct lanes: slots {f0}..{f0 + m - 1} outside the {nslot} of layer {layer}")
            if len({t[1] for t in its}) != len(its):
                return None
            t0 = getattr(blk, _fields()[0])
            if dev is None:
                dev, host = t0.device, t0
            elif t0.device != dev:
                return None
            r = rows.copy()
            r["group"] = g
            parts.append(r)
            mv.extend((g, int(t[0]), int(t[1])) for t in its)
            if down:
                order.extend((layer, t[2], t[0], t[1]) for t in its)
            else:
                order.extend((layer, t[2], t[0], t[3], t[1]) for t in its)
        if not parts:
            return None
        a = np.asarray(mv, dtype=np.int32).reshape(-1, 3)
        moves = se.moves_array(int(a.shape[0]))
        moves["group"], moves["src_slot"], moves["dst_slot"] = a[:, 0], a[:, 1], a[:, 2]
        return np.concatenate(parts), moves, dev, host, order

    def _moves_ready(self, dev: Any, seat: int) -> bool:
        """The moves path may write / read this seat: the CPU build always; a card once the probe passed for the seat (it is run here, once)."""
        if getattr(dev, "type", "cpu") != "cuda":
            return True
        if _D2D["state"] is False:
            return False
        if self._member(seat):
            return True                                     # its bytes were checked by the card paths; the copy engine only, no small-op launch
        if _D2D["state"] is True and int(seat) in _D2D["seats"]:
            return True
        return bool(self.d2d_probe(seat))

    def _landed_array(self, dev: Any, landed: Optional[Sequence[Tuple[int, int]]]) -> Optional[np.ndarray]:
        from flliper.srt.layers.moe import formhp_swap_engine as se

        if not landed:
            return None
        if not se.landed_ok(dev):
            raise RuntimeError("FORMHP-SWAP-LANDED: landed words requested, but the landed selftest of this card's swap engine did not pass "
                               "(or the engine is not open) -- no in-place swap")
        fl = np.zeros(len(landed), dtype=se.FLAG_DTYPE)
        fl["dst"] = [int(a) for a, _v in landed]
        fl["value"] = [int(v) & 0xFFFFFFFF for _a, v in landed]
        return fl

    def _store_landed(self, dev: Any, host: Any, landed: Optional[Sequence[Tuple[int, int]]]) -> None:
        """The landed words after a unit that did NOT run as a moves job (its bytes are landed: the op / Python path waited): STORE_U32 ops."""
        from flliper.srt.layers.moe import formhp_swap_engine as se

        fl = self._landed_array(dev, landed)
        if fl is None:
            return
        ops = se.copy_ops(int(fl.shape[0]))
        ops["dst"], ops["src"], ops["width"], ops["kind"] = fl["dst"], fl["value"].astype(np.uint64), 4, se.STORE_U32
        if not se.submit_copies(dev, host, ops, "direct_landed"):
            raise RuntimeError("FORMHP-SWAP-LANDED: the swap engine did not take the landed words of a unit")

    def _rate(self, direction: str, seat: int, job: int, dev: Any, info: Mapping[str, int], rec: Optional[Callable]) -> None:
        """The job's device rate: into ``rec`` (the STEPS line's ``<step>_dev``), the per-direction totals, and below the floor the named
        warning FORMHP-SWAP-D2D-SLOW (a card job of >= FLLIPER_FORMHP_SWAP_D2D_WARN_MIN_BYTES only: the fixed launch + fence cost of a tiny job
        says nothing about the link)."""
        if self._member(seat):
            return                                          # a V100: its link is below this floor by nature; what it carries was measured at the start (FORMHP-CARD-STATION), and the totals are the 3080s'
        ns = int(info.get("device_ns", -1))
        b = int(info.get("bytes", 0))
        with _RATE_LOCK:  # Q1 SOLL-5: two seat lanes count into the same totals
            r = self.rate[direction]
            r[0] += 1
            r[1] += b
            if ns > 0:
                r[2] += ns
        if rec is not None:
            try:
                rec(b, ns / 1e9 if ns > 0 else 0.0, info)
            except Exception as exc:  # noqa: BLE001 -- an instrument never fails the unit
                logger.debug("direct lanes: the rate recorder raised %s", exc)
        if getattr(dev, "type", "cpu") != "cuda" or ns <= 0 or b < d2d_warn_min_bytes():
            return
        gbps = b / ns  # bytes per ns = GB/s
        floor = d2d_min_gbps()
        if gbps >= floor:
            return
        with _RATE_LOCK:
            r[3] += 1
            slow = r[3]
        if slow <= 5 or slow % 100 == 0:
            logger.warning(
                "FORMHP-SWAP-D2D-SLOW %s seat=%d job=%s %.1f MB in %.3f ms on the GPU = %.2f GB/s < %.1f GB/s (runs=%d merged=%d ce=%d "
                "sm_large=%d small=%d in %d launch(es) fence=%d link=%s; slow %d of %d %s jobs) -- a D2D path below the floor is implemented "
                "wrong (FLLIPER_FORMHP_SWAP_D2D_MIN_GBPS)", direction, seat, job, b / 1e6, ns / 1e6, gbps, floor,
                int(info.get("runs", 0)), int(info.get("merged", 0)), int(info.get("ce", 0)), int(info.get("sm_large", 0)),
                int(info.get("small", 0)), int(info.get("small_launches", 0)), int(info.get("fence", 0)),
                "serial" if link_serial_on() else "shared", r[3], r[0], direction)

    def rate_str(self) -> str:
        """``down=<jobs>x/<GB>/<GB/s> up=...`` over the boot (device time), for the lanes' label line."""
        out = []
        for d, (n, b, ns, slow) in self.rate.items():
            out.append(f"{d}={n}x/{b / 1e9:.2f}GB/{(b / ns) if ns > 0 else 0.0:.2f}GBps/slow{slow}")
        return " ".join(out)

    def write_cross(self, seat: int, job: int, items: Sequence[Tuple[int, int, int, int, int]], blocks: Mapping[int, Any],
                    rec: Optional[Callable] = None) -> Optional[int]:
        """formhp-pf2b-layerbound-1121 (7): ``items`` = (src_layer, expert, 5090 slot, dst_layer, 3080 slot) -- the 5090's copy of an expert of
        ``src_layer`` straight into a slot of the 3080's arena of ANOTHER layer, over BAR1, as ONE moves job (the fields' runs, the exact
        sidecars by the finite rule, one fence, waited, the device rate recorded like every direct unit).

        WHY: a layer-bound PF2b episode puts the experts of a stage card's OWN layers on that card; a 3080's arena is laid out per layer, so
        their place for the episode is the rows of the layers the card does not compute. Every MoE
        layer's row has the same fields and widths, so the field table of such a write is the one of :meth:`write_runs` with the near side
        taken from the source layer's block (the widths are checked as there). This is that path for
        5090 -> 3080 (boot probe Z1B35 21.11.: 28.28 GB/s for one expert).

        Nothing is booked and no table changes: the caller owns the meaning of the rows it names. -> bytes, or None = not taken and NOTHING
        written (no raw addresses, the moves switch off, a field / sidecar the moves path does not take, blocks on two devices)."""
        if not items:
            return 0
        if not (self._native_ready(down=True) and moves_on()):
            return None
        from flliper.srt.layers.moe import formhp_swap_engine as se

        by_pair: Dict[Tuple[int, int], List[Tuple[int, int, int]]] = {}
        for sl, e, ss, dl, ds in items:
            by_pair.setdefault((int(sl), int(dl)), []).append((int(ss), int(ds), int(e)))
        parts: List[np.ndarray] = []
        mv: List[Tuple[int, int, int]] = []
        named: set = set()
        dev = host = None
        for g, ((sl, dl), its) in enumerate(sorted(by_pair.items())):
            blk = blocks[sl]
            got = self._ft_layer(seat, dl, blk, True, src_layer=sl)
            if got is None:
                return None
            rows, nslot = got
            its.sort(key=lambda t: t[1])
            n_src = int(getattr(blk, _fields()[0]).shape[0])
            for s_, d_, _e in its:
                if d_ < 0 or d_ >= nslot:
                    raise RuntimeError(f"direct lanes: slot {d_} outside the {nslot} of layer {dl}")
                if s_ < 0 or s_ >= n_src:
                    raise RuntimeError(f"direct lanes: 5090 slot {s_} outside the {n_src} of layer {sl}")
                if (dl, d_) in named:
                    raise RuntimeError(f"direct lanes: slot {d_} of layer {dl} named twice in one cross write")
                named.add((dl, d_))
            t0 = getattr(blk, _fields()[0])
            if dev is None:
                dev, host = t0.device, t0
            elif t0.device != dev:
                return None
            r = rows.copy()
            r["group"] = g
            parts.append(r)
            mv.extend((g, s_, d_) for s_, d_, _e in its)
        a = np.asarray(mv, dtype=np.int32).reshape(-1, 3)
        moves = se.moves_array(int(a.shape[0]))
        moves["group"], moves["src_slot"], moves["dst_slot"] = a[:, 0], a[:, 1], a[:, 2]
        if not self._moves_ready(dev, seat):
            return None
        ce_min, large_sm = moves_routes()
        info = se.run_moves(dev, host, np.concatenate(parts), moves, what="direct_write_cross",
                            fence=(int(self.fence_ptr), int(self.fence_src(seat))), ce_min=ce_min, large_sm=large_sm,
                            link=LINK_DOWN if link_serial_on() else 0)
        if info is None:
            return None
        self._rate("down", seat, job, dev, info, rec)
        self.xfer["cross"] = int(self.xfer.get("cross", 0)) + len(items)
        self.xfer["cross_bytes"] = int(self.xfer.get("cross_bytes", 0)) + int(info.get("bytes", 0))
        return int(info.get("bytes", 0))

    def read_cross(self, seat: int, job: int, items: Sequence[Tuple[int, int, int, int, int]], blocks: Mapping[int, Any],
                   rec: Optional[Callable] = None) -> Optional[int]:
        """formhp-pf2b-layerbound-1121 (9): ``items`` = (src_layer, expert, 3080 slot, dst_layer, 5090 slot) -- the 3080's copy of an expert of
        ``src_layer`` straight into a row of the 5090's block of ANOTHER layer, over BAR1, as ONE moves job (CE reads for the large runs, the
        sidecars by the finite rule, no fence: a read is complete when it lands; waited, the device rate recorded). The counterpart of
        :meth:`write_cross`: the 5090 is a stage card too, and the experts of ITS layers that the decode keeps on a 3080 come to it this way.

        The 3080 keeps routing to its slot (nothing is written there); nothing is booked and no table changes -- the caller owns the meaning
        of the 5090 rows it names (they must be mapped rows it may overwrite). -> bytes, or None = not taken and NOTHING read."""
        if not items:
            return 0
        if not (self._native_ready(down=False) and moves_on()):
            return None
        from flliper.srt.layers.moe import formhp_swap_engine as se

        by_pair: Dict[Tuple[int, int], List[Tuple[int, int, int]]] = {}
        for sl, e, ss, dl, ds in items:
            by_pair.setdefault((int(sl), int(dl)), []).append((int(ss), int(ds), int(e)))
        parts: List[np.ndarray] = []
        mv: List[Tuple[int, int, int]] = []
        named: set = set()
        dev = host = None
        for g, ((sl, dl), its) in enumerate(sorted(by_pair.items())):
            blk = blocks[dl]
            got = self._ft_layer(seat, sl, blk, False, src_layer=dl)
            if got is None:
                return None
            rows, nslot = got
            its.sort(key=lambda t: t[0])
            n_dst = int(getattr(blk, _fields()[0]).shape[0])
            for s_, d_, _e in its:
                if s_ < 0 or s_ >= nslot:
                    raise RuntimeError(f"direct lanes: slot {s_} outside the {nslot} of layer {sl}")
                if d_ < 0 or d_ >= n_dst:
                    raise RuntimeError(f"direct lanes: 5090 slot {d_} outside the {n_dst} of layer {dl}")
                if (dl, d_) in named:
                    raise RuntimeError(f"direct lanes: 5090 slot {d_} of layer {dl} named twice in one cross read")
                named.add((dl, d_))
            t0 = getattr(blk, _fields()[0])
            if dev is None:
                dev, host = t0.device, t0
            elif t0.device != dev:
                return None
            r = rows.copy()
            r["group"] = g
            parts.append(r)
            mv.extend((g, s_, d_) for s_, d_, _e in its)
        a = np.asarray(mv, dtype=np.int32).reshape(-1, 3)
        moves = se.moves_array(int(a.shape[0]))
        moves["group"], moves["src_slot"], moves["dst_slot"] = a[:, 0], a[:, 1], a[:, 2]
        if not self._moves_ready(dev, seat):
            return None
        ce_min, large_sm = moves_routes()
        info = se.run_moves(dev, host, np.concatenate(parts), moves, what="direct_read_cross", ce_min=ce_min, large_sm=large_sm,
                            link=LINK_UP if link_serial_on() else 0)
        if info is None:
            return None
        self._rate("up", seat, job, dev, info, rec)
        self.xfer["cross_up"] = int(self.xfer.get("cross_up", 0)) + len(items)
        self.xfer["cross_up_bytes"] = int(self.xfer.get("cross_up_bytes", 0)) + int(info.get("bytes", 0))
        return int(info.get("bytes", 0))

    # -- nemochonk-1221 (k46e): the exchange's card <-> card copies as ONE job a seat and direction, not waited ----------------------------
    def _cross_plan(self, seat: int, items: Sequence[Tuple[int, int, int, int, int]], blocks: Mapping[int, Any],
                    down: bool) -> Optional[Tuple[Any, Any, np.ndarray, np.ndarray]]:
        """The field table and the move list of :meth:`write_cross` (``down``: items = (src_layer, expert, 5090 slot, dst_layer, 3080 slot))
        / :meth:`read_cross` (up: items = (src_layer, expert, 3080 slot, dst_layer, 5090 slot)) -- the same arithmetic and the same checks,
        nothing issued. -> (device, the 5090 tensor the engine routes by, fields, moves) or None = not taken."""
        from flliper.srt.layers.moe import formhp_swap_engine as se

        if isinstance(items, np.ndarray):
            return self._cross_rows(seat, items, blocks, down)
        by_pair: Dict[Tuple[int, int], List[Tuple[int, int, int]]] = {}
        for sl, e, ss, dl, ds in items:
            by_pair.setdefault((int(sl), int(dl)), []).append((int(ss), int(ds), int(e)))
        parts: List[np.ndarray] = []
        mv: List[Tuple[int, int, int]] = []
        named: set = set()
        dev = host = None
        for g, ((sl, dl), its) in enumerate(sorted(by_pair.items())):
            blk = blocks[sl] if down else blocks[dl]
            got = self._ft_layer(seat, dl if down else sl, blk, bool(down), src_layer=sl if down else dl)
            if got is None:
                return None
            rows, nslot = got
            its.sort(key=(lambda t: t[1]) if down else (lambda t: t[0]))
            n_blk = int(getattr(blk, _fields()[0]).shape[0])
            for s_, d_, _e in its:
                far, near = (d_, s_) if down else (s_, d_)
                if far < 0 or far >= nslot:
                    raise RuntimeError(f"direct lanes: slot {far} outside the {nslot} of layer {dl if down else sl}")
                if near < 0 or near >= n_blk:
                    raise RuntimeError(f"direct lanes: 5090 slot {near} outside the {n_blk} of layer {sl if down else dl}")
                if (dl, d_) in named:
                    raise RuntimeError(f"direct lanes: slot {d_} of layer {dl} named twice in one cross {'write' if down else 'read'}")
                named.add((dl, d_))
            t0 = getattr(blk, _fields()[0])
            if dev is None:
                dev, host = t0.device, t0
            elif t0.device != dev:
                return None
            r = rows.copy()
            r["group"] = g
            parts.append(r)
            mv.extend((g, s_, d_) for s_, d_, _e in its)
        if not parts:
            return None
        a = np.asarray(mv, dtype=np.int32).reshape(-1, 3)
        moves = se.moves_array(int(a.shape[0]))
        moves["group"], moves["src_slot"], moves["dst_slot"] = a[:, 0], a[:, 1], a[:, 2]
        return dev, host, np.concatenate(parts), moves

    def _cross_table(self, seat: int, blocks: Mapping[int, Any], down: bool) -> Optional[Tuple[Any, ...]]:
        """nemochonk-1223: the field tables of EVERY layer as one (group = layer), for a seat and direction: (device, a 5090 tensor, fields, the 3080's slots a layer, the
        5090's rows a layer). :meth:`_ft_layer` asks every field's address on both cards at every job -- 56 times a scan over all layers, 1.3 ms on the round thread. The fields of
        a layer lie in ONE allocation a card: compared are the first field's address and rows on the 5090 and its address on the 3080, layer by layer -- once for the jobs of one
        flush (they go out back to back: ``CROSS_SIG_S``). One that differs (an arena that moved, a region mapped anew) builds the table anew, through :meth:`_ft_layer`'s full
        comparison. None = a layer the moves path does not take."""
        f0 = _fields()[0]
        key = (int(seat), bool(down))
        t, sig = time.perf_counter(), self.__dict__.setdefault("_ct_sig", {})
        near = sig.get("near")
        if near is None or near[0] is not blocks or not 0.0 <= t - near[1] < CROSS_SIG_S:
            near = sig["near"] = (blocks, t, [(b.data_ptr(), b.size(0)) for b in (getattr(blocks[l], f0) for l in sorted(blocks))])
        far = sig.get(key[0])
        if far is None or far[0] is not self.ptr or not 0.0 <= t - far[1] < CROSS_SIG_S:
            far = sig[key[0]] = (self.ptr, t, [self.ptr(key[0], l, f0, 0) for l in sorted(blocks)] if self.ptr is not None else [])
        now = (near[2], far[2])
        hit = self.__dict__.setdefault("_ct", {}).get(key)
        if hit is not None and hit[0] == now:
            return hit[1]
        parts, far, near, dev, host = [], [], [], None, None
        for l in sorted(blocks):
            blk = blocks[l]
            t0 = getattr(blk, f0)
            got = self._ft_layer(seat, int(l), blk, bool(down), src_layer=int(l))
            if got is None or int(l) != len(parts) or (dev is not None and t0.device != dev):
                return None
            dev, host = t0.device, t0 if host is None else host
            r = got[0].copy()
            r["group"] = int(l)
            parts.append(r)
            far.append(int(got[1]))
            near.append(int(t0.shape[0]))
        out = (dev, host, np.concatenate(parts), np.array(far, np.int64), np.array(near, np.int64)) if parts else None
        self._ct[key] = (now, out)
        return out

    def _cross_rows(self, seat: int, a: np.ndarray, blocks: Mapping[int, Any], down: bool) -> Optional[Tuple[Any, Any, np.ndarray, np.ndarray]]:
        """nemochonk-1223: :meth:`_cross_plan` for items as one array ``[n, 5]`` within their layers: the same bounds, the same "named twice", no pass an item."""
        from flliper.srt.layers.moe import formhp_swap_engine as se

        tab = self._cross_table(seat, blocks, down)
        if tab is None or a.shape[0] == 0:
            return None
        dev, host, fields, far_n, near_n = tab
        l, src, dst = a[:, 0], a[:, 2], a[:, 4]
        far, near = (dst, src) if down else (src, dst)
        if not np.array_equal(l, a[:, 3]) or (l < 0).any() or (l >= far_n.size).any():
            raise RuntimeError("direct lanes: a batch of rows stays within its layers")
        bad = np.flatnonzero((far < 0) | (far >= far_n[l]) | (near < 0) | (near >= near_n[l]))
        if bad.size:
            i = int(bad[0])
            raise RuntimeError(f"direct lanes: layer {int(l[i])}: slot {int(far[i])} of {int(far_n[l[i]])} on the 3080 or {int(near[i])} of {int(near_n[l[i]])} on the 5090 is outside")
        if np.unique(l * (1 << 20) + dst).size != l.size:
            raise RuntimeError(f"direct lanes: a slot named twice in one cross {'write' if down else 'read'}")
        moves = se.moves_array(int(l.size))
        moves["group"], moves["src_slot"], moves["dst_slot"] = l, src, dst
        return dev, host, fields, moves

    def cross_async(self, seat: int, items: Sequence[Tuple[int, int, int, int, int]], blocks: Mapping[int, Any], *,
                    down: bool, **tie: Any) -> Optional[int]:
        """nemochonk-1221 (k46e): the exchange's
        copies between the 5090 and the 3080 of ``seat`` -- ``down`` = :meth:`write_cross` (the 5090's rows into the 3080's slots, with the
        BAR1 fence), else :meth:`read_cross` (the 3080's slots into the 5090's rows) -- as ONE moves job handed to the engine's lane and NOT
        waited (formhp_swap_engine.submit_moves_async: ordered behind the caller stream's work, copy engine for the large runs, the scale
        sidecars by the small-op launch). -> the engine handle (``formhp_swap_engine.async_done`` / ``async_info`` / ``async_release``;
        :meth:`cross_note` books the finished job) or None = not taken: NOTHING was issued, the caller keeps its own path. ``tie`` = ``after`` / ``tell`` / ``wait_s`` of a job
        that waits for another card's part or says when it is through (formhp_card_station)."""
        if len(items) == 0:
            return None
        if not (self._native_ready(down=bool(down)) and moves_on()):
            return None
        from flliper.srt.layers.moe import formhp_swap_engine as se

        plan = self._cross_plan(seat, items, blocks, bool(down))
        if plan is None:
            return None
        dev, host, fields, moves = plan
        if not self._moves_ready(dev, seat):
            return None
        ce_min, _large_sm = moves_routes()
        sm = xchg_p2p_sm_on()
        serial = link_serial_on()
        if self._member(seat):                              # its own slow link: never in the 3080s' queue, whole fields by the copy engine
            ce_min, sm, serial = 1, False, False
        if down:
            hd = se.submit_moves_async(dev, host, fields, moves, what="direct_write_cross_async",
                                       fence=(int(self.fence_ptr), int(self.fence_src(seat))), ce_min=ce_min, large_sm=sm,
                                       link=LINK_DOWN if serial else 0, **tie)
        else:
            hd = se.submit_moves_async(dev, host, fields, moves, what="direct_read_cross_async", ce_min=ce_min, large_sm=sm,
                                       link=LINK_UP if serial else 0, **tie)
        if hd is None:
            return None
        k = "cross" if down else "cross_up"
        self.xfer[k] = int(self.xfer.get(k, 0)) + len(items)
        return hd

    def pairs_told(self) -> str:
        """How fast the exchange's copies ran since this was asked last, for every card the 5090 changes experts with, in one word of the log: ``seat0>5090:25.1GB/s/3.2GB,..`` ("-" = none has run). The time a job's
        copies took on the card, what they waited for included."""
        with _RATE_LOCK:
            was = self.__dict__.pop("_pairs", {})                       # (seat, down) -> [bytes, ns on the card], :meth:`cross_note`
        return ",".join(f"{f'5090>seat{s}' if down else f'seat{s}>5090'}:{b / ns:.1f}GB/s/{b / 1e9:.1f}GB" for (s, down), (b, ns) in sorted(was.items())) or "-"

    def cross_note(self, seat: int, down: bool, dev: Any, info: Mapping[str, int]) -> int:
        """k46e: a finished :meth:`cross_async` job into the lanes' books (the device rate, the cross byte totals). -> its bytes."""
        b = int(info.get("bytes", 0))
        self._rate("down" if down else "up", seat, 0, dev, info, None)
        ns = int(info.get("device_ns", -1))
        if ns > 0:
            with _RATE_LOCK:
                r = self.__dict__.setdefault("_pairs", {}).setdefault((int(seat), bool(down)), [0, 0])
                r[0], r[1] = r[0] + b, r[1] + ns
        k = "cross_bytes" if down else "cross_up_bytes"
        self.xfer[k] = int(self.xfer.get(k, 0)) + b
        return b

    def _write_moves(self, seat: int, job: int, by_layer: Mapping[int, List[Tuple[int, int, int]]], blocks: Mapping[int, Any], n: int,
                     rec: Optional[Callable], landed: Optional[Sequence[Tuple[int, int]]]) -> Optional[int]:
        """formhp-coldstart-1029 stage 2b: ``write_runs`` as ONE moves job (the engine builds runs, CE / small-op launch, fence, landed words),
        waited, its device rate recorded, the sampled check in ONE read-back job. None = not taken: nothing was issued, the op path runs."""
        from flliper.srt.layers.moe import formhp_swap_engine as se

        built = self._moves_build(seat, by_layer, True, blocks)
        if built is None:
            return None
        fields, moves, dev, host, order = built
        if not self._moves_ready(dev, seat):
            return None
        ce_min, large_sm = moves_routes()
        info = se.run_moves(dev, host, fields, moves, what="direct_write", flags=self._landed_array(dev, landed),
                            fence=(int(self.fence_ptr), int(self.fence_src(seat))), ce_min=ce_min, large_sm=large_sm,
                            link=LINK_DOWN if link_serial_on() else 0)
        if info is None:
            return None
        self.xfer["down_calls"] += int(info.get("runs", 0))  # the field runs (= the op / Python path's calls)
        checks = self._native_checks(order, n, down=True)
        self._rate("down", seat, job, dev, info, rec)
        if checks:
            self._verify_moves(seat, job, checks, dev, True, blocks)
        self.xfer["native"] = int(self.xfer.get("native", 0)) + 1
        self.xfer["moves"] = int(self.xfer.get("moves", 0)) + 1
        return int(info.get("bytes", 0))

    def _read_moves(self, seat: int, job: int, by_layer: Mapping[int, List[Tuple[int, int, int, Any]]], n: int,
                    rec: Optional[Callable], landed: Optional[Sequence[Tuple[int, int]]]) -> Optional[int]:
        """formhp-coldstart-1029 stage 2b: ``read_runs`` as ONE moves job (CE reads out of BAR1 for the large runs, SM loads for the small
        words and the sidecars, no fence: a read is complete when it lands), waited, rate, check. None = not taken."""
        from flliper.srt.layers.moe import formhp_swap_engine as se

        built = self._moves_build(seat, by_layer, False)
        if built is None:
            return None
        fields, moves, dev, host, order = built
        if not self._moves_ready(dev, seat):
            return None
        ce_min, large_sm = moves_routes()
        info = se.run_moves(dev, host, fields, moves, what="direct_read", flags=self._landed_array(dev, landed), ce_min=ce_min,
                            large_sm=large_sm, link=LINK_UP if link_serial_on() else 0)
        if info is None:
            return None
        self.xfer["up_calls"] += int(info.get("runs", 0))
        checks = self._native_checks(order, n)
        self._rate("up", seat, job, dev, info, rec)
        if checks:
            self._verify_moves(seat, job, checks, dev, False)
        self.xfer["native"] = int(self.xfer.get("native", 0)) + 1
        self.xfer["moves"] = int(self.xfer.get("moves", 0)) + 1
        return int(info.get("bytes", 0))

    def _verify_moves(self, seat: int, job: int, checks: Sequence[Tuple], dev: Any, down: bool,
                      blocks: Optional[Mapping[int, Any]] = None) -> None:
        """The sampled check of a moves unit: ONE moves job reads every checked expert's 3080 slot (the far copy) and its 5090 slot (what it
        must equal: the source of a DOWN, what landed of an UP) into two local rows, ONE tensor compare, ONE sync. A mismatch goes to the op
        path's repair (rewrite / re-read once, fallback, raise). The engine not taking the job: the op path's per-field check."""
        from flliper.srt.layers.moe import formhp_swap_engine as se

        sc = self._sc()
        layers = sorted({int(c[0]) for c in checks})
        geo: Dict[int, List[Tuple[str, int, int]]] = {}
        eb = 0
        for layer in layers:
            lay = self._layout(seat, layer)
            off, g = 0, []
            for f in _fields():
                per = int(lay[f][0])
                g.append((f, off, per))
                off += per
            geo[layer] = g
            eb = max(eb, off)
        k = len(checks)
        step = verify_step(dev, k, eb)
        if step < k:
            # formhp-verifyfit-1104 (230bh 658d3f7c3, ..._1104_055626.D.log: card 0 NEAR-OOM x7 in DECODE, "CUDA free at the
            # peak 11 MiB ... delta=+956 open scopes={prefill chunk (FORMHP-CHUNK-FIT need) 457}" -- the scope a stale 64-row hold; PDFLIP-VRAM-PEAK
            # phase=round transient 641-782 MiB with alloc_retries 1-3 exactly while FORMHP-SWAP jobs 5-37 moved host<->peer=96 (48 per seat,
            # down_direct_seat0 141 MB @formhp-swap-stage beside down_direct_seat1 124 MB @formhp-swap-lane_1); from job 43 on (44-56 per job) the
            # transient fell to 120-270): e1fix v5a (8aed3ea1f) reads EVERY DOWN expert back (p2p_check_every_down = 1, was every 16th), and this
            # check held back + want = 2 x k x eb for the whole unit at once -- 2 x 48 x ~2.9 MiB = ~280 MiB per seat, both seats on parallel
            # lanes, outside staging_room_bytes and outside every booking (the card books "swap staging room 256"). Every expert is still checked
            # (no precision traded): the check runs in pieces the staging room pays, the same two buffers' size per piece, one moves job each.
            self._verify_split(k, step, eb)
            for i in range(0, k, step):
                self._verify_moves(seat, job, checks[i:i + step], dev, down, blocks)
            return
        back = torch.zeros((k, eb), dtype=torch.uint8, device=dev)
        want = torch.zeros((k, eb), dtype=torch.uint8, device=dev)
        fields = se.fields_array(2 * len(layers) * len(_fields()))
        gi = {layer: i for i, layer in enumerate(layers)}
        row = 0
        for i, layer in enumerate(layers):
            lay = self._layout(seat, layer)
            near_blk = blocks[layer] if down else next(c[3] for c in checks if int(c[0]) == layer)
            for f, off, per in geo[layer]:
                t = getattr(near_blk, f)
                fields[row] = (int(self.ptr(seat, layer, f, 0)), int(back.data_ptr()) + off, per, per, eb, int(lay[f][1]), k, 2 * i,
                               se.FIELD_COPY)
                fields[row + 1] = (int(t.data_ptr()), int(want.data_ptr()) + off, per, per, eb, int(t.shape[0]), k, 2 * i + 1,
                                   se.FIELD_COPY)
                row += 2
        mv = []
        for j, c in enumerate(checks):
            g = 2 * gi[int(c[0])]
            far, near = (int(c[3]), int(c[2])) if down else (int(c[2]), int(c[4]))
            mv.append((g, far, j))
            mv.append((g + 1, near, j))
        a = np.asarray(mv, dtype=np.int32).reshape(-1, 3)
        moves = se.moves_array(int(a.shape[0]))
        moves["group"], moves["src_slot"], moves["dst_slot"] = a[:, 0], a[:, 1], a[:, 2]
        ce_min, _large_sm = moves_routes()
        info = se.run_moves(dev, back, fields, moves, what="direct_check", ce_min=ce_min, link=LINK_UP if link_serial_on() else 0)
        if info is None:  # the op path's per-field reads
            if down:
                self._down_verify(seat, job, checks, blocks, dev, sc._sync)
            else:
                self._up_verify(seat, job, checks, dev, sc._sync)
            return
        bad_i = (back != want).any(dim=1).nonzero().flatten().tolist()  # the one sync
        bad = [checks[i] for i in bad_i]
        if down:
            self._down_verify(seat, job, checks, blocks, dev, sc._sync, bad=bad)
        else:
            self._up_verify(seat, job, checks, dev, sc._sync, bad=bad)

    def _verify_split(self, k: int, step: int, eb: int) -> None:
        """formhp-verifyfit-1104: counted (``check["verify_split"]``, the largest piece in MiB) and named at most once per 60 s."""
        self.check["verify_split"] = int(self.check.get("verify_split", 0)) + 1
        mib = 2.0 * step * eb / float(1 << 20)
        self.check["verify_piece_max_mib"] = max(float(self.check.get("verify_piece_max_mib", 0.0)), mib)
        now = time.monotonic()
        if now - float(_VERIFY_SAID["t"]) >= 60.0:
            _VERIFY_SAID["t"] = now
            logger.info("FORMHP-SWAP-VERIFY-FIT read-back of %d experts in pieces of %d (2 x %d x %.1f MiB = %.0f MiB per piece, the staging room's "
                        "share; was %.0f MiB at once) -- every expert still checked; splits=%d formhp-verifyfit-1104", k, step, step, eb / float(1 << 20),
                        mib, 2.0 * k * eb / float(1 << 20), int(self.check["verify_split"]))

    def d2d_probe(self, seat: int) -> Optional[bool]:
        """formhp-coldstart-1029 stage 2b, ``FORMHP-SWAP-D2D-PROBE``: the moves path in the REAL BAR1 path of ``seat``, once, before its first
        unit (the 3080's self-test tail: written at boot, checksummed, never routed). DOWN: the tail zeroed, ONE moves job writes a large run
        (copy engine), 48 misaligned 6-B runs (small-op launch), 64 F32 words (finite replaces) and a landed word + the fence, read back and
        compared bit-exact; UP: ONE moves job reads it all back (CE reads + SM loads over BAR1), compared. Then (first seat only) the timing:
        one expert by CE vs COPY_SM, 64 runs of 64 B by CE vs one small-op launch (device time, best of 3) -> the routes (``auto``). True =
        the moves path runs for this seat; False = refused for the boot (named; the op path stays); None = no material / engine not up yet
        (retried at the next unit)."""
        if _D2D["state"] is False:
            return False
        if _D2D["state"] is True and int(seat) in _D2D["seats"]:
            return True
        with _D2D_LOCK:
            return self._d2d_probe_locked(seat)

    def _d2d_probe_locked(self, seat: int) -> Optional[bool]:
        from flliper.srt.layers.moe import formhp_swap_engine as se

        if _D2D["state"] is False:
            return False
        if _D2D["state"] is True and int(seat) in _D2D["seats"]:
            return True
        area = self.sm_area.get(int(seat))
        if area is None or self.raw_write is None or self.raw_read is None or self.fence_ptr is None or self.fence_src is None:
            return None
        far, src = area
        dev = src.device
        sc = self._sc()
        n = int(src.numel())
        if n < 3 * 8192:
            return None
        nb = ((n - 4096) // 16) * 16
        SP = int(src.data_ptr())

        def table(src_base: int, dst_base: int) -> Tuple[np.ndarray, np.ndarray]:
            f = se.fields_array(3)
            f[0] = (src_base, dst_base, nb, nb, nb, 1, 1, 0, se.FIELD_COPY)
            f[1] = (src_base + nb, dst_base + nb, 6, 64, 64, 48, 48, 1, se.FIELD_COPY)
            f[2] = (src_base + nb + 3072, dst_base + nb + 3072, 4, 4, 4, 64, 64, 2, se.FIELD_F32_FINITE)
            m = se.moves_array(1 + 48 + 64)
            m["group"] = [0] + [1] * 48 + [2] * 64
            m["src_slot"] = [0] + list(range(48)) + list(range(64))
            m["dst_slot"] = m["src_slot"]
            return f, m

        def expect(base: torch.Tensor, srcb: torch.Tensor, flag: Optional[int]) -> torch.Tensor:
            out = base.clone()
            out[:nb] = srcb[:nb]
            idx = (nb + torch.arange(48, device=dev).repeat_interleave(6) * 64 + torch.arange(6, device=dev).repeat(48))
            out[idx] = srcb[idx]
            w_src = srcb[nb + 3072: nb + 3328].view(torch.int32)
            w_old = out[nb + 3072: nb + 3328].view(torch.int32)
            fin = (w_src & 0x7F800000) != 0x7F800000
            out[nb + 3072: nb + 3328].view(torch.int32).copy_(torch.where(fin, w_src, w_old))
            if flag is not None:
                out[fo:fo + 4].view(torch.int32).fill_(int(np.int32(np.uint32(flag))))
            return out

        flag = 0x5EED0000 | (int(seat) & 0xFFFF)
        fo = ((n - 4) // 4) * 4  # the landed word's offset (4-byte aligned, past the F32 words)
        t_probe = time.perf_counter()
        try:
            zeros = torch.zeros_like(src)
            self.raw_write(far, zeros)
            sc._sync(dev)
            fl = np.zeros(1, dtype=se.FLAG_DTYPE)
            fl["dst"], fl["value"] = int(far) + fo, flag
            f, m = table(SP, int(far))
            info = se.run_moves(dev, src, f, m, what="direct_probe", flags=fl, fence=(int(self.fence_ptr), int(self.fence_src(seat))),
                                link=LINK_DOWN)
            if info is None:
                return None  # the engine is not up / refused: retried, the op path meanwhile
            back = torch.empty_like(src)
            self.raw_read(back, far)
            sc._sync(dev)
            want_down = expect(zeros, src, flag)
            ok_down = bool(torch.equal(back, want_down))
            up = torch.zeros_like(src)
            f2, m2 = table(int(far), int(up.data_ptr()))
            info2 = se.run_moves(dev, up, f2, m2, what="direct_probe", link=LINK_UP)
            if info2 is None:
                return None
            ok_up = bool(torch.equal(up, expect(torch.zeros_like(src), want_down, None)))
        except Exception as exc:  # noqa: BLE001 -- a failed probe is a refusal, never a crash
            logger.error("FORMHP-SWAP-D2D-PROBE seat=%d raised %s: %s -- the moves path is off for this boot, the op path runs", seat,
                         type(exc).__name__, exc)
            _D2D["state"] = False
            return False
        if not (ok_down and ok_up):
            logger.error("FORMHP-SWAP-D2D-PROBE MISMATCH seat=%d down=%s up=%s (%d / %d bytes differ) -- the moves path is off for this "
                         "boot, the op path runs", seat, ok_down, ok_up, int((back != want_down).sum()),
                         int((up != expect(torch.zeros_like(src), want_down, None)).sum()))
            _D2D["state"] = False
            return False
        _D2D["seats"].add(int(seat))
        _D2D["state"] = True
        if _D2D["timed"]:
            logger.info("FORMHP-SWAP-D2D-PROBE seat=%d ok: the moves path wrote and read back bit-exact over BAR1 (large=%s small=%s)", seat,
                        _D2D["large"], _D2D["small"])
            return True
        _D2D["timed"] = True
        eb = ((n // 2) // 16) * 16

        def best(fields: np.ndarray, moves: np.ndarray, ce_min: int, large_sm: bool) -> int:
            ts = []
            for _ in range(3):
                # Q1 SOLL-4: on the DOWN link, so the other seat's jobs never share the measurement
                inf = se.run_moves(dev, src, fields, moves, what="direct_probe", ce_min=ce_min, large_sm=large_sm, link=LINK_DOWN)
                if inf is not None and int(inf.get("device_ns", -1)) > 0:
                    ts.append(int(inf["device_ns"]))
            return min(ts) if ts else -1

        fx = se.fields_array(1)
        fx[0] = (SP, int(far), eb, eb, eb, 1, 1, 0, se.FIELD_COPY)
        mx = se.moves_array(1)
        fs = se.fields_array(1)
        fs[0] = (SP, int(far), PROBE_SMALL_BYTES, 2 * PROBE_SMALL_BYTES, 2 * PROBE_SMALL_BYTES, PROBE_SMALL_RUNS, PROBE_SMALL_RUNS, 0,
                 se.FIELD_COPY)
        ms = se.moves_array(PROBE_SMALL_RUNS)
        ms["src_slot"] = np.arange(PROBE_SMALL_RUNS)
        ms["dst_slot"] = ms["src_slot"]
        ce, sm = best(fx, mx, 16384, False), best(fx, mx, 16384, True)
        sm_ok = False
        if sm > 0:  # the COPY_SM arm wrote the expert range last: its bytes are checked before it may be chosen
            try:
                chk = torch.empty(eb, dtype=torch.uint8, device=dev)
                self.raw_read(chk, far)
                sc._sync(dev)
                sm_ok = bool(torch.equal(chk, src[:eb]))
            except Exception:  # noqa: BLE001 -- unchecked = not chosen
                sm_ok = False
        ce_s, sm_s = best(fs, ms, 1, False), best(fs, ms, 1 << 20, False)
        if ce > 0 and sm > 0:
            _D2D["large"] = "sm" if (sm_ok and sm < 0.97 * ce) else "ce"
        if ce_s > 0 and sm_s > 0:
            _D2D["small"] = "sm" if sm_s < ce_s else "ce"
        gb = (lambda ns: eb / ns if ns > 0 else 0.0)
        logger.info("FORMHP-SWAP-D2D-PROBE seat=%d ok: the moves path wrote and read back bit-exact over BAR1 (large CE run, 48 misaligned "
                    "small runs, 64 F32 words, a landed word, fence); timing one expert %d B: CE %.1f us (%.2f GB/s) vs COPY_SM %.1f us "
                    "(%.2f GB/s, bytes %s); %d runs of %d B: CE %.1f us vs one small-op launch %.1f us -> large=%s small=%s; probe %.1f ms "
                    "(FLLIPER_FORMHP_SWAP_LARGE_ROUTE / _SMALL_ROUTE = auto; ce / sm force)", seat, eb, ce / 1e3, gb(ce), sm / 1e3, gb(sm),
                    "ok" if sm_ok else "NOT checked ok", PROBE_SMALL_RUNS, PROBE_SMALL_BYTES, ce_s / 1e3, sm_s / 1e3, _D2D["large"],
                    _D2D["small"], (time.perf_counter() - t_probe) * 1e3)
        return True

    # -- formhp-coldstart-1029 stage 2c: CPU <-> 3080 moves without the host-RAM mailbox ------------------------------------------
    def write_fields(self, seat: int, job: int, items: Sequence[Tuple[int, int, int, int]], fields: Mapping[str, torch.Tensor],
                     exact: torch.Tensor, rec: Optional[Callable] = None) -> Optional[int]:
        """CPU -> 3080, the card leg: the experts the 5090 just converted from the CPU tier (``fields``: stacked Marlin ``[n, ...]`` on the
        5090, ``exact``: float32 ``[n, 2]`` = the exact gs13 / gs2) go straight into the 3080's SPARE slots over BAR1 as ONE moves job (CE
        posted runs, the exact sidecars by the finite rule, ONE fence) -- before: a D2H of the converted run into the host mailbox and the
        3080's own H2D + LAND copy out of it (the converted bytes crossed host RAM twice). ``items`` = (layer, expert, row of the stacked
        fields, 3080 spare slot). Sampled check as write_runs. None = not taken (no raw addresses / engine / probe, a field the table does
        not take): nothing was issued, the caller's mailbox run stays."""
        from types import SimpleNamespace

        from flliper.srt.layers.moe import formhp_swap_engine as se

        if not items or self.disabled or self.ptr is None or self.fence_ptr is None or self.fence_src is None:
            return None
        if not (moves_on() and direct_native_on()):
            return None
        n = int(fields["w13"].shape[0])
        dev = fields["w13"].device
        if exact.dtype != torch.float32 or tuple(exact.shape) != (n, 2) or not exact.is_contiguous() or exact.device != dev:
            return None
        geo: Dict[str, Tuple[int, int]] = {}
        for f in _fields():
            g = _field_geo(fields[f])
            if g is None or int(fields[f].shape[0]) != n or fields[f].device != dev:
                return None
            geo[f] = (g[0], g[1])
        if not self._moves_ready(dev, seat):
            return None
        by_layer: Dict[int, List[Tuple[int, int, int]]] = {}
        for layer, expert, idx, dst in items:
            by_layer.setdefault(int(layer), []).append((int(idx), int(dst), int(expert)))
        parts: List[np.ndarray] = []
        mv: List[Tuple[int, int, int]] = []
        order: List[Tuple[int, int, int, int]] = []
        for g, (layer, its) in enumerate(sorted(by_layer.items())):
            lay = self._layout(seat, layer)
            its.sort(key=lambda t: t[1])
            if len({t[1] for t in its}) != len(its):
                return None
            sides = [nm for nm in SIDECARS if nm in lay]
            rows = se.fields_array(len(_fields()) + len(sides))
            nslot = None
            for i, f in enumerate(_fields()):
                sp, per = geo[f]
                pp, ns = lay[f]
                if per != int(pp):
                    raise RuntimeError(f"direct lanes: field {f} of layer {layer} is {per} B converted on the 5090, {pp} B on seat {seat}")
                nslot = int(ns) if nslot is None else min(nslot, int(ns))
                rows[i] = (sp, int(self.ptr(seat, layer, f, 0)), per, per, per, n, int(ns), g, se.FIELD_COPY)
            for j, nm in enumerate(sides):
                if int(lay[nm][0]) != 4:
                    return None
                col = 0 if nm == "gs13_f32" else 1
                rows[len(_fields()) + j] = (int(exact.data_ptr()) + 4 * col, int(self.ptr(seat, layer, nm, 0)), 4, 8, 4, n, int(lay[nm][1]), g,
                                         se.FIELD_F32_FINITE)
            bad = [t for t in its if t[1] < 0 or t[1] >= int(nslot or 0) or t[0] < 0 or t[0] >= n]
            if bad:
                raise RuntimeError(f"direct lanes: slots {bad[0][1]}..{bad[0][1]} outside the {nslot} of layer {layer}")
            parts.append(rows)
            mv.extend((g, t[0], t[1]) for t in its)
            order.extend((layer, t[2], t[0], t[1]) for t in its)
        a = np.asarray(mv, dtype=np.int32).reshape(-1, 3)
        moves = se.moves_array(int(a.shape[0]))
        moves["group"], moves["src_slot"], moves["dst_slot"] = a[:, 0], a[:, 1], a[:, 2]
        ce_min, large_sm = moves_routes()
        info = se.run_moves(dev, fields["w13"], np.concatenate(parts), moves, what="direct_cpu_write",
                            fence=(int(self.fence_ptr), int(self.fence_src(seat))), ce_min=ce_min, large_sm=large_sm,
                            link=LINK_DOWN if link_serial_on() else 0)
        if info is None:
            return None
        self.xfer["cpu_down"] = int(self.xfer.get("cpu_down", 0)) + len(order)
        checks = self._native_checks(order, len(order), down=True)
        self._rate("down", seat, job, dev, info, rec)
        if checks:
            stacked = SimpleNamespace(**{f: fields[f] for f in _fields()})
            self._verify_moves(seat, job, checks, dev, True, {layer: stacked for layer in by_layer})
        self.xfer["moves"] = int(self.xfer.get("moves", 0)) + 1
        return int(info.get("bytes", 0))

    def read_fields(self, seat: int, job: int, items: Sequence[Tuple[int, int, int, int]], like: Any,
                    rec: Optional[Callable] = None) -> Any:
        """3080 -> CPU, the card leg: the 3080's occupied slots read straight over BAR1 into a stacked scratch on the 5090 (``like``: a
        5090 block for the field shapes), which the caller converts into the spare CPU rows (one re-layout + one D2H) -- before: the 3080
        copied each slot into the host mailbox (D2H), the 5090 read the run back (H2D) and converted it (D2H): the bytes crossed host RAM
        three times. ``items`` = (layer, expert, 3080 slot, row of the scratch). The exact sidecars: the 3080's finite value, NaN where it
        carries none or a non-finite one (= the mailbox row's exact). One moves job (CE reads, SM loads for the small words, the sampled
        re-read); without the engine the lanes' Python reads (the 3080 did not copy anything: this leg is the only one). -> the scratch
        ``MarlinExpertBlock``."""
        from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl

        n = len(items)
        dev = getattr(like, _fields()[0]).device

        def emp(t: torch.Tensor) -> torch.Tensor:
            return torch.empty((n,) + tuple(t.shape[1:]), dtype=t.dtype, device=t.device)

        fs = {f: emp(getattr(like, f)) for f in _fields()}
        # formhp-e1fix-1103: the processed global-scale words start as NaN, not as whatever torch.empty hands out -- a word the read
        # leaves unwritten (230bc job 448 / 1101 jobs 3658, 2545: (nan, nan, nan) and (0.0, 0.0, nan) on the 3080 -> CPU direct leg)
        # must be caught by the flip's gate (_flip_cpu_scales), never land as a finite garbage scale
        for f in ("gs13", "gs2"):
            if f in fs and fs[f].is_floating_point():
                fs[f].fill_(float("nan"))
        side = {nm: torch.full((n,), float("nan"), dtype=torch.float32, device=dev) for nm in SIDECARS}
        from flliper.srt import formhp_expert_format as _ef

        # nemochonk-1220 (v15, device 20.12.2026 TP1: "ExpertFormatError: Marlin block with scales float8_e8m0fnu and global scale absent: no expert format ... has this arena"): a block filled from the boot's form records carries the boot's format by name, as every other builder -- the Marlin call asks format_of_arena first, and a non-built-in format (grouped MXFP4: e8m0, no global scale) is never guessed from its fields
        blk = nl.MarlinExpertBlock(fs["w13"], fs["w2"], fs["s13"], fs["s2"], fs.get("gs13"), fs.get("gs2"), side.get("gs13_f32"),
                                   side.get("gs2_f32"), fmt=_ef.current().name)  # formhp-expfmt-1030: no gs fields for a format without a global scale
        by_layer: Dict[int, List[Tuple[int, int, int, Any]]] = {}
        for layer, expert, src, idx in items:
            by_layer.setdefault(int(layer), []).append((int(src), int(idx), int(expert), blk))
        # ``self.disabled`` is deliberately NOT asked here: the PREPARE of these items already told the 3080 to copy nothing into the
        # mailbox (DIRECT_K0) -- a fallback that happened since must not reroute them; this leg is their only one (Q1 7d)
        moved = None
        if self.ptr is not None and moves_on() and direct_native_on():
            moved = self._read_moves(seat, job, by_layer, n, rec, None)
        if moved is None:  # the lanes' own reads (Python), field by field
            order: List[Tuple[int, int, int, Any, int]] = []
            for layer, its in sorted(by_layer.items()):
                lay = self._layout(seat, layer)
                its.sort(key=lambda t: t[0])
                for s, d, _e, _b in its:
                    for f in _fields():
                        self._read(seat, layer, f, s, field_rows(getattr(blk, f))[d:d + 1])
                        self.xfer["up_calls"] += 1
                self._sync(dev)
                self._read_sides(seat, layer, lay, blk, [(s, d) for s, d, _e, _b in its])
                order.extend((layer, e, s, b, d) for s, d, e, b in its)
            self._sync(dev)
            # Q1 SOLL-7: the sampled second read as read_runs has it -- the only leg of these items, no mailbox behind it
            self._up_verify(seat, job, self._native_checks(order, n), dev, self._sync)
        self.xfer["cpu_up"] = int(self.xfer.get("cpu_up", 0)) + n
        return blk

    # -- DOWN: 5090 slot -> 3080 spare slot ----------------------------------------------------------------------------
    @torch.no_grad()
    def write_runs(self, seat: int, job: int, items: Sequence[Tuple[int, int, int, int]], blocks: Mapping[int, Any],
                   rec: Optional[Callable] = None, landed: Optional[Sequence[Tuple[int, int]]] = None) -> int:
        """``items`` = (layer, expert, 5090 slot, 3080 spare slot): every field written straight into the 3080's slot (one
        posted write per field and run of consecutive slots), one fence, one sync, then the sampled read-back. -> bytes.
        formhp-directnative-1029: ONE swap-engine job when the lanes carry raw addresses (:meth:`_write_runs_native`).
        formhp-coldstart-1029 stage 2b: first the MOVES job (:meth:`_write_moves`); ``rec(bytes, device_s, info)`` gets its device rate,
        ``landed`` = (word address, value) pairs stored (release) after the payload -- the in-place swap's producer."""
        n = len(items)
        if n <= 0:
            return 0
        by_layer: Dict[int, List[Tuple[int, int, int]]] = {}
        for layer, expert, src, dst in items:
            by_layer.setdefault(int(layer), []).append((int(src), int(dst), int(expert)))
        if self._native_ready(down=True):
            moved = self._write_moves(seat, job, by_layer, blocks, n, rec, landed) if moves_on() else None
            if moved is not None:
                self.xfer["down"] += n
                self.xfer["down_bytes"] += moved
                return moved
            moved = self._write_runs_native(seat, job, by_layer, blocks, n)
            if moved is not None:
                self.xfer["down"] += n
                self.xfer["down_bytes"] += moved
                if landed:
                    t = getattr(blocks[min(by_layer)], _fields()[0])
                    self._store_landed(t.device, t, landed)
                return moved
        moved = 0
        dev = None
        checks: List[Tuple[int, int, int, int]] = []  # (layer, expert, src, dst)
        for layer, its in sorted(by_layer.items()):
            blk = blocks[layer]
            lay = self._layout(seat, layer)
            its.sort(key=lambda t: t[1])
            for f in _fields():
                rows = field_rows(getattr(blk, f))
                per, nslot = lay[f]
                if int(rows.shape[1]) != int(per):
                    raise RuntimeError(f"direct lanes: field {f} of layer {layer} is {rows.shape[1]} B on the 5090, "
                                       f"{per} B on seat {seat}")
                for s0, d0, m in self._runs([(s, d) for s, d, _e in its]):
                    if d0 < 0 or d0 + m > nslot:
                        raise RuntimeError(f"direct lanes: slots {d0}..{d0 + m - 1} outside the {nslot} of layer {layer}")
                    self._write(seat, layer, f, d0, rows[s0:s0 + m])
                    self.xfer["down_calls"] += 1
                    moved += m * per
                dev = rows.device
            moved += self._write_sides(seat, layer, lay, blk, [(s, d) for s, d, _e in its])
            for s, d, e in its:
                if self._ck_take(down=True):
                    checks.append((layer, e, s, d))
        self._fence(seat)
        self._sync(dev)
        self._down_verify(seat, job, checks, blocks, dev, self._sync)
        self.xfer["down"] += n
        self.xfer["down_bytes"] += moved
        if landed:
            self._store_landed(dev, getattr(blocks[min(by_layer)], _fields()[0]), landed)
        return moved

    def _write_sides(self, seat: int, layer: int, lay: Mapping[str, Tuple[int, int]], blk: Any,
                     pairs: Sequence[Tuple[int, int]]) -> int:
        """DOWN sidecars: where the 3080's block carries one AND the 5090's value is finite, it replaces the 3080's (the slot
        path's rule; a NaN / a missing 5090 sidecar keeps the 3080's value)."""
        moved = 0
        for name in SIDECARS:
            side = getattr(blk, name, None)
            if name not in lay or side is None:
                continue
            rows = field_rows(side.reshape(-1, 1))
            vals = side.reshape(-1)[torch.as_tensor([s for s, _d in pairs], device=side.device)].float().cpu()
            for (s, d), v in zip(pairs, vals.tolist()):
                if v == v and abs(v) != float("inf"):
                    self._write(seat, layer, name, d, rows[s:s + 1])
                    moved += int(rows.shape[1])
        return moved

    def _read_sides(self, seat: int, layer: int, lay: Mapping[str, Tuple[int, int]], blk: Any,
                    pairs: Sequence[Tuple[int, int]]) -> int:
        """UP sidecars: the 3080's exact value replaces the 5090's where it is finite (both carry the sidecar)."""
        moved = 0
        for name in SIDECARS:
            side = getattr(blk, name, None)
            if name not in lay or side is None:
                continue
            rows = field_rows(side.reshape(-1, 1))
            for s, d in pairs:
                tmp = torch.empty_like(rows[d:d + 1])
                self._read(seat, layer, name, s, tmp)
                self._sync(tmp.device)
                v = float(tmp.view(side.dtype).reshape(-1)[0])
                if v == v and abs(v) != float("inf"):
                    rows[d:d + 1].copy_(tmp)
                    moved += int(rows.shape[1])
        return moved

    @staticmethod
    def _src_rows(blk: Any, slot: int) -> Dict[str, torch.Tensor]:
        return {f: field_rows(getattr(blk, f))[slot] for f in _fields()}

    # -- UP: 3080 slot -> 5090 spare slot ------------------------------------------------------------------------------
    @torch.no_grad()
    def read_runs(self, seat: int, job: int, items: Sequence[Tuple[int, int, int, Any, int]], rec: Optional[Callable] = None,
                  landed: Optional[Sequence[Tuple[int, int]]] = None) -> int:
        """``items`` = (layer, expert, 3080 slot, 5090 block, 5090 spare slot): every field read straight out of the 3080's
        slot into the 5090's (one read per field and run), one sync, the sampled second read compared. -> bytes.
        formhp-directnative-1029: ONE swap-engine job when the lanes carry raw addresses (:meth:`_read_runs_native`).
        formhp-coldstart-1029 stage 2b: first the MOVES job (:meth:`_read_moves`); ``rec`` / ``landed`` as :meth:`write_runs`."""
        n = len(items)
        if n <= 0:
            return 0
        by_layer: Dict[int, List[Tuple[int, int, int, Any]]] = {}
        for layer, expert, src, blk, dst in items:
            by_layer.setdefault(int(layer), []).append((int(src), int(dst), int(expert), blk))
        if self._native_ready(down=False):
            moved = self._read_moves(seat, job, by_layer, n, rec, landed) if moves_on() else None
            if moved is not None:
                self.xfer["up"] += n
                self.xfer["up_bytes"] += moved
                return moved
            moved = self._read_runs_native(seat, job, by_layer, n)
            if moved is not None:
                self.xfer["up"] += n
                self.xfer["up_bytes"] += moved
                if landed:
                    t = getattr(by_layer[min(by_layer)][0][3], _fields()[0])
                    self._store_landed(t.device, t, landed)
                return moved
        moved = 0
        dev = None
        checks: List[Tuple[int, int, int, Any, int]] = []  # (layer, expert, src, block, dst)
        for layer, its in sorted(by_layer.items()):
            lay = self._layout(seat, layer)
            its.sort(key=lambda t: t[0])
            blk = its[0][3]
            for f in _fields():
                rows = field_rows(getattr(blk, f))
                per, nslot = lay[f]
                if int(rows.shape[1]) != int(per):
                    raise RuntimeError(f"direct lanes: field {f} of layer {layer} is {rows.shape[1]} B on the 5090, "
                                       f"{per} B on seat {seat}")
                for s0, d0, m in self._runs([(s, d) for s, d, _e, _b in its]):
                    if s0 < 0 or s0 + m > nslot:
                        raise RuntimeError(f"direct lanes: slots {s0}..{s0 + m - 1} outside the {nslot} of layer {layer}")
                    self._read(seat, layer, f, s0, rows[d0:d0 + m])
                    self.xfer["up_calls"] += 1
                    moved += m * per
                dev = rows.device
            self._sync(dev)
            moved += self._read_sides(seat, layer, lay, blk, [(s, d) for s, d, _e, _b in its])
            for s, d, e, b in its:
                if self._ck_take():
                    checks.append((layer, e, s, b, d))
        self._sync(dev)
        self._up_verify(seat, job, checks, dev, self._sync)
        self.xfer["up"] += n
        self.xfer["up_bytes"] += moved
        if landed:
            self._store_landed(dev, getattr(by_layer[min(by_layer)][0][3], _fields()[0]), landed)
        return moved

    # -- the 3080 side ---------------------------------------------------------------------------------------------
    def verify_block(self, layer: int, block: Any) -> None:
        """3080: the block of ``layer`` still points into its adopted allocation (a re-allocated arena would route to bytes
        the 5090 no longer writes)."""
        for f in _fields():
            want = self.peer_ptrs.get((int(layer), f))
            if want is None:
                continue
            got = int(getattr(block, f).data_ptr())
            if got != int(want):
                raise RuntimeError(f"direct lanes: layer {layer} field {f} points to {got:#x}, its adopted allocation is "
                                   f"{int(want):#x} -- the arena moved after the direct lanes opened")

    def label_str(self) -> str:
        c = self.check
        out = self.label + ("-fallback" if self.disabled else "")
        return (f"{out}(check down={c['down_checked']} up={c['up_checked']} mismatch={c['mismatch']} "
                f"reread_ok={c['retry_ok']} moves={int(self.xfer.get('moves', 0))} dev {self.rate_str()})")

    # -- tests -----------------------------------------------------------------------------------------------------
    @classmethod
    def in_process(cls, peer_blocks: Mapping[int, Mapping[int, Any]], *, log: Optional[List[Tuple]] = None,
                   corrupt: Optional[Callable[[int, int, str, int, torch.Tensor], None]] = None) -> "DirectLanes":
        """Tests: ``peer_blocks[seat][layer]`` are the 3080s' blocks in this process; write / read are plain copies into /
        out of their field rows, ``log`` records every call (('write'|'read'|'fence', seat, ...)), ``corrupt`` may damage a
        written row after the copy (the switch delivering wrong bytes)."""
        layouts = {int(s): {int(l): {f: (int(field_rows(getattr(b, f)).shape[1]), int(getattr(b, f).shape[0]))
                                     for f in _fields() + SIDECARS if getattr(b, f, None) is not None}
                            for l, b in d.items()} for s, d in peer_blocks.items()}

        def write(seat, layer, f, slot0, src):
            dst = field_rows(getattr(peer_blocks[seat][layer], f))
            m = int(src.shape[0])
            dst[slot0:slot0 + m].copy_(src)
            if log is not None:
                log.append(("write", seat, layer, f, slot0, m))
            if corrupt is not None:
                corrupt(seat, layer, f, slot0, dst[slot0:slot0 + m])

        def read(seat, layer, f, slot0, dst):
            src = field_rows(getattr(peer_blocks[seat][layer], f))
            m = int(dst.shape[0])
            dst.copy_(src[slot0:slot0 + m])
            if log is not None:
                log.append(("read", seat, layer, f, slot0, m))

        def fence(seat):
            if log is not None:
                log.append(("fence", seat))

        lanes = cls(layouts, write=write, read=read, fence=fence, sync=lambda dev: None, label="in_process_direct")
        lanes.peer_blocks = peer_blocks
        # formhp-directnative-1029: CPU addresses into the peer blocks' field rows + a CPU fence word, so the CPU tests take the
        # engine path (the CPU build copies with memcpy); ``log`` / ``corrupt`` only see the Python path's calls
        lanes.ptr = lambda seat, layer, f, slot: (int(getattr(peer_blocks[seat][layer], f).data_ptr())
                                                  + int(slot) * int(layouts[int(seat)][int(layer)][f][0]))
        lanes.fence_word = torch.zeros(1, dtype=torch.int32)
        lanes.fence_ptr = int(lanes.fence_word.data_ptr())
        lanes.fence_src = lambda seat: int(getattr(peer_blocks[seat][min(peer_blocks[seat])], "w13").data_ptr())
        return lanes


# ---------------------------------------------------------------------------------------------------------------------
# the collective open (real cards)
# ---------------------------------------------------------------------------------------------------------------------
def _vote(cpu_group: Any, ok: bool) -> bool:
    import torch.distributed as dist

    got: List[Any] = [None] * dist.get_world_size(cpu_group)
    dist.all_gather_object(got, bool(ok), group=cpu_group)
    return all(bool(g) for g in got)


def _gather(cpu_group: Any, obj: Any) -> List[Any]:
    import torch.distributed as dist

    got: List[Any] = [None] * dist.get_world_size(cpu_group)
    dist.all_gather_object(got, obj, group=cpu_group)
    return got


@torch.no_grad()
def open_swap_direct(cpu_group: Any, device: Any, *, rank: int, peers: Sequence[int], host_rank: int, world: int,
                     moe_blocks: Sequence[Tuple[int, Any]], host_blocks: Optional[Mapping[int, Any]] = None,
                     group_name: str = "") -> Tuple[Optional[DirectLanes], str]:
    """COLLECTIVE (every rank, same arguments shape). 3080s: :func:`adopt_layers` into barlink VMM allocations; all: the
    allocations exported and bound into the 5090 (``open_adopted_regions``, byte check per allocation); the boot self-test
    (write + read, bit-exact against the 3080's own checksums). -> (lanes, '') on every rank or (None, why) on every rank --
    the host <-> 3080 moves then go through the mailbox."""
    from flliper.srt.distributed.device_communicators import barlink_bar1 as bb
    from flliper.srt.distributed.device_communicators.barlink_user_region import _CudaArrayView, open_adopted_regions

    seats = sorted(int(p) for p in peers)
    mods = {int(ordinal): mlp.experts for ordinal, (_lid, mlp) in enumerate(moe_blocks)}
    ordinal = device.index if getattr(device, "index", None) is not None else torch.cuda.current_device()
    cuda = None
    why = ""
    adopted = Adopted()
    t0 = time.perf_counter()
    try:
        cuda = bb._Cuda()
    except Exception as exc:  # noqa: BLE001
        why = f"libcuda: {type(exc).__name__}: {exc}"
    if not _vote(cpu_group, not why):
        return None, why or "a rank has no libcuda"
    if rank in seats:
        keep: List[Any] = []

        def alloc(size: int):
            dptr, handle, full = cuda.vmm_alloc(ordinal, int(size))
            buf = torch.as_tensor(_CudaArrayView(dptr, full, keep=keep), device=device)
            keep.append(buf)
            return (dptr, handle, full), buf

        def free_bytes():
            try:
                return int(torch.cuda.mem_get_info(device)[0])
            except Exception:  # noqa: BLE001
                return None

        def release():
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()

        def free_alloc(h):
            cuda.vmm_free(int(h[0]), int(h[1]), int(h[2]))

        adopted = adopt_layers(mods, alloc, world=world, free_bytes=free_bytes, release=release, free=free_alloc)
        if not adopted.why and len(adopted.order) != len(mods):
            adopted.why = f"{len(adopted.order)} of {len(mods)} layers moved"
        if not adopted.why and adopted.selftest is None:
            adopted.why = "no self-test allocation"
        why = adopted.why

    def abandon(reason: str, region: Any = None) -> Tuple[None, str]:
        """formhp-adoptundo-1029: every way out after the adoption gives the moved layers back (``abandon_adoption``)."""
        mine = rank in seats

        def free(h):
            keep[:] = [b for b in keep if int(b.data_ptr()) != int(h[0])]
            cuda.vmm_free(int(h[0]), int(h[1]), int(h[2]))

        abandon_adoption(mods, adopted, mine=mine, free=free, sync=lambda: torch.cuda.synchronize(device),
                         release=release if mine else None, region=region, reason=reason, rank=rank)
        if mine:
            release_selftest(adopted, free)  # formhp-p2pborn-1029: the only allocation of a born adoption -- net 0 MiB
        return None, reason

    if not _vote(cpu_group, not why):
        return abandon(f"arena adoption: {why}" if why else "a 3080 could not move its arena into exportable allocations")
    t_adopt = time.perf_counter() - t0
    own = [(h[0], h[1], h[2], adopted.layouts[l].check_off) for h, l in zip(adopted.owned, adopted.order)]
    st_index, st_off = -1, -1
    if adopted.selftest is not None:  # formhp-p2pborn-1029: the self-test rows are an allocation of their own (last)
        h, sl = adopted.selftest
        st_index, st_off = len(own), int(sl.selftest_off)
        own.append((h[0], h[1], h[2], int(sl.check_off)))
    rep: Dict[str, Any] = {}
    region = open_adopted_regions(cpu_group, device, own, sources=[host_rank], name="formhp-arena", group=group_name,
                                  report=rep, optional_sources=(seats if peers_on() and len(seats) > 1 else ()))
    if region is None:
        return abandon(f"region {rep.get('stage', '?')}: {rep.get('reason', '?')}")
    # the layouts travel to the host (layer -> region index, field offsets); the host checks its field geometry
    mine = {l: (i, {f: tuple(v) for f, v in adopted.layouts[l].fields.items()}, adopted.layouts[l].selftest_off)
            for i, l in enumerate(adopted.order)} if rank in seats else {}
    host_geo = ({l: {f: int(field_rows(getattr(b, f)).shape[1]) for f in _fields()} for l, b in host_blocks.items()}
                if rank == host_rank and host_blocks is not None else {})
    every = _gather(cpu_group, (mine, host_geo, (st_index, st_off)))
    geo = every[host_rank][1]
    why = ""
    if rank in seats:
        for l, (_i, flds, _st) in mine.items():
            for f, (_o, per, _n) in flds.items():
                if int(geo.get(l, {}).get(f, -1)) != int(per):
                    why = f"layer {l} field {f}: {per} B per expert here, {geo.get(l, {}).get(f)} on the 5090"
    if not _vote(cpu_group, not why):
        return abandon(why or "the 3080 and 5090 Marlin geometry differ", region)
    layouts = {seats.index(r): {l: {f: (v[1], v[2]) for f, v in flds.items()} for l, (_i, flds, _st) in every[r][0].items()}
               for r in seats}
    stream = lambda: torch.cuda.current_stream(device).cuda_stream  # noqa: E731

    def ptr(seat: int, layer: int, f: str, slot: int) -> int:
        r = seats[seat]
        i, flds, _st = every[r][0][layer]
        off, per, _n = flds[f]
        return int(region.ptr(r, i)) + int(off) + int(slot) * int(per)

    def write(seat, layer, f, slot0, src):
        d, n = ptr(seat, layer, f, slot0), int(src.numel())
        check_range_known(f"write seat {seat} layer {layer} {f} slot {slot0}: BAR1 destination", d, n)       # pf5i-1113
        check_range_known(f"write seat {seat} layer {layer} {f} slot {slot0}: source tensor", int(src.data_ptr()), n)
        cuda.memcpy_async(d, int(src.data_ptr()), n, stream())

    def read(seat, layer, f, slot0, dst):
        sp, n = ptr(seat, layer, f, slot0), int(dst.numel())
        check_range_known(f"read seat {seat} layer {layer} {f} slot {slot0}: BAR1 source", sp, n)         # pf5i-1113: a hole is a named refusal, never a SIGSEGV
        check_range_known(f"read seat {seat} layer {layer} {f} slot {slot0}: destination tensor (the 5090's row)", int(dst.data_ptr()), n)
        cuda.memcpy_async(int(dst.data_ptr()), sp, n, stream())

    def fence(seat):
        region.fence(seats[seat], stream())

    lanes = DirectLanes(layouts, write=write, read=read, fence=fence, label="bar1_direct")
    lanes.region = region
    # formhp-coldstart-1029: the SM-copy probe writes / reads a raw BAR1 address on the cascade's stream
    def raw_write(dptr, src_t):
        check_range_known("raw_write: BAR1 destination", int(dptr), int(src_t.numel()))
        check_range_known("raw_write: source tensor", int(src_t.data_ptr()), int(src_t.numel()))
        cuda.memcpy_async(int(dptr), int(src_t.data_ptr()), int(src_t.numel()), stream())

    def raw_read(dst_t, sptr):
        check_range_known("raw_read: BAR1 source", int(sptr), int(dst_t.numel()))
        check_range_known("raw_read: destination tensor", int(dst_t.data_ptr()), int(dst_t.numel()))
        cuda.memcpy_async(int(dst_t.data_ptr()), int(sptr), int(dst_t.numel()), stream())

    lanes.raw_write, lanes.raw_read = raw_write, raw_read
    # formhp-directnative-1029: the raw BAR1 addresses (the 5090's mappings of the 3080 allocations) + the fence's 4-byte read
    # (= region.fence: allocation 0 of that 3080 -> the local fence word) -- the native write_runs / read_runs build their engine
    # ops from these
    lanes.ptr = lambda seat, layer, f, slot: (lanes.paths._far(seat, layer, f, slot) if lanes._member(seat) else ptr(seat, layer, f, slot))
    lanes.fence_src = lambda seat: (int(lanes.paths._far(seat, min(lanes.paths.layouts[int(seat)]), "w13", 0)) if lanes._member(seat)
                                    else int(region.ptr(seats[seat], 0)))
    lanes.fence_ptr = int(region.fence_word.data_ptr()) if getattr(region, "fence_word", None) is not None else None
    if rank in seats:
        for l in adopted.order:
            for f, name in _field_params():
                lanes.peer_ptrs[(l, f)] = int(getattr(mods[l], name).data_ptr())
    why = _selftest(cpu_group, device, lanes, region, every, seats, rank, host_rank, host_blocks, mods, ptr, stream, cuda)
    if not _vote(cpu_group, not why):
        logger.error("FORMHP-SWAP-P2P-CHECKSUM MISMATCH direct selftest rank %d: %s", rank, why or "(another rank)")
        return abandon(f"selftest: {why or 'failed on another rank'}", region)
    try:
        _peer_probe(cpu_group, device, lanes, region, every, seats, rank, host_rank, mods, stream, cuda, rep)
    except Exception as exc:  # noqa: BLE001 -- the 3080 <-> 3080 path is an addition: its failure is named, the lanes stand
        lanes.peer_seats, lanes.peer_why = [], f"{type(exc).__name__}: {exc}"
        logger.error("FORMHP-SWAP-P2P-PEERS rank %d: the probe raised %s: %s -- no 3080 <-> 3080 path on this rank", rank,
                     type(exc).__name__, exc, exc_info=True)
    if rank in seats:   # formhp-pf2b-epbuf-1123 (69): the rates of the episode's RAM buffer, measured once per 3080 (local, no collective)
        try:
            i_st, st_off = every[rank][2]
            tail = region.own_tensor(i_st)[int(st_off):int(st_off) + SELFTEST_EXPERTS * (2 << 20)] if i_st >= 0 and st_off >= 0 else None
            lanes.epbuf_rates = epbuf_probe(device, mods, cuda, stream, tail, rank)
        except Exception as exc:  # noqa: BLE001
            logger.warning("FORMHP-PF2B-EPBUF PROBE rank %d not run (%s: %s)", rank, type(exc).__name__, exc)
    mib = sum(lay.size for lay in adopted.layouts.values()) / 2**20
    logger.info("FORMHP-SWAP-P2P-DIRECT selftest rank %d: %d expert(s) written straight into a 3080 allocation and checksummed "
                "there, %d of its arena experts read back bit-exact; arena born=%d moved=%d (adopt %.1f s, %.0f MiB in %d "
                "allocations) -- host <-> 3080 moves go straight into the expert slots (FLLIPER_FORMHP_SWAP_P2P_DIRECT)",
                rank, SELFTEST_EXPERTS, SELFTEST_EXPERTS, int(adopted.born), len(adopted.order) - int(adopted.born),
                t_adopt, mib, len(adopted.order))
    return lanes, ""


def peer_xput(lanes: "DirectLanes", moe_blocks: Sequence[Tuple[int, Any]]) -> Callable[[Sequence[Tuple[int, int, int, int, int, int]], int], Tuple[Optional[int], str]]:
    """formhp-pf2b-xput-1123: the executor of a ROWS XPUT on a 3080 (``formhp_peer_rows.register_xput``). ``runs`` = (src_layer, src_row0, n, dst_seat, dst_layer,
    dst_row0): this card's rows written into the rows of the 3080 on ``dst_seat`` -- :meth:`DirectLanes.write_cross` with this card's own blocks as the near side, ONE
    moves job per destination seat (the fields' runs merged by the engine, the exact sidecars by the finite rule, one fence, waited).

    -> (bytes, '') or (None, why): no path on this card (the boot probe), a seat that is not a peer seat, a job the moves path did not take. A job that was not
    taken wrote nothing; a later seat's failure leaves the earlier seats written -- the host treats the whole record as not written (the rows are its own)."""
    cache: Dict[int, Any] = {}

    def blocks() -> Dict[int, Any]:
        if not cache:
            from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl

            for i, (_lid, mlp) in enumerate(moe_blocks):
                cache[int(i)] = nl.MarlinExpertBlock.from_layer(mlp.experts)
        return cache

    def card_blocks(data: Any) -> Any:
        """The card's OWN arena blocks -- the ones its loader lands into (``PeerSwapData.arenas.blocks``: they carry the exact scale sidecars). Z1B96:
        blocks rebuilt from the layers (``MarlinExpertBlock.from_layer``) carry none -> "a block of this card does not fit the buffer's record layout", both
        saves refused. Without a data plane (a test): the rebuilt ones."""
        got = getattr(getattr(data, "arenas", None), "blocks", None)
        return got if got is not None else blocks()

    def fn(runs: Sequence[Tuple[int, int, int, int, int, int]], job: int, data: Any = None) -> Tuple[Optional[int], str]:
        from flliper.srt import formhp_pf2b_epbuf as _eb

        # formhp-pf2b-epbuf-1123 (70): the runs whose seat word names the EPISODE BUFFER (save / load / attach / drop) -- this card's rows into pinned RAM
        # and back (its own link, the engine's moves job); they need no 3080 <-> 3080 path
        buf_runs = [r for r in runs if _eb.is_buf_seat(int(r[3]))]
        runs = [r for r in runs if not _eb.is_buf_seat(int(r[3]))]
        total0 = 0
        if buf_runs:
            moved, why = _eb.peer_runs(buf_runs, (lambda: card_blocks(data)), int(job))
            if moved is None:
                return None, f"episode buffer: {why}"
            total0 = int(moved)
            if not runs:
                return total0, ""
        if not lanes.peer_seats:
            return None, f"no 3080 <-> 3080 path on this card ({lanes.peer_why or 'not probed'})"
        by_seat: Dict[int, List[Tuple[int, int, int, int, int]]] = {}
        for sl, sr, n, ds, dl, dr in runs:
            if int(ds) not in lanes.peer_seats:
                return None, f"seat {ds} is no peer seat of this card (peer seats {lanes.peer_seats})"
            by_seat.setdefault(int(ds), []).extend((int(sl), -1, int(sr) + k, int(dl), int(dr) + k) for k in range(int(n)))
        hb = card_blocks(data)
        total = total0
        for seat, items in sorted(by_seat.items()):
            moved = lanes.write_cross(seat, int(job), items, hb)
            if moved is None:
                return None, f"the moves path did not take the cross write to seat {seat} ({len(items)} experts; total written before it: {total} B)"
            total += int(moved)
        return total, ""

    return fn


EPBUF_PROBE_ENV = "FLLIPER_FORMHP_PF2B_EPBUF_PROBE_MIB"


def epbuf_probe_mib() -> int:
    """formhp-pf2b-epbuf-1123 (69), ``FLLIPER_FORMHP_PF2B_EPBUF_PROBE_MIB`` (default 1024; 0 = no probe): the size of the boot measurement below."""
    try:
        return max(0, int(float(str(os.environ.get(EPBUF_PROBE_ENV, "") or 1024))))
    except ValueError:
        return 1024


def epbuf_probe(device: Any, mods: Mapping[int, Any], cuda: Any, stream: Callable[[], int], tail: Optional[torch.Tensor], rank: int) -> Optional[Dict[str, float]]:
    """formhp-pf2b-epbuf-1123 (69): a MEASUREMENT at boot, once per 3080 -- the three rates the episode's RAM buffer stands on (plan 0a items 2 / 14: what a stage
    card displaces lies in RAM only WHILE the episode stands; the RAM reservation 22.11.: nothing more held for good).

    (1) how fast fresh ``/dev/shm`` memory becomes pinned memory of this card (``PinnedBlock``: create + ``cudaHostRegister`` -- the kernel fills and locks the
    pages there); (2) D2H: this card's own arena bytes into it; (3) H2D: out of it into the card (the self-test tail, scratch). Everything is released again
    (unregistered, unmapped, unlinked). Host RAM measured 23.11.: ``mlock`` of 8 fresh GiB 5.5 GiB/s (THP 7.1); inside the running server a 3080 has too little
    free VRAM for a process of its own, so the numbers come from here. Never raises; -> the numbers or None (switched off, no CUDA, no material)."""
    mib = epbuf_probe_mib()
    if mib <= 0 or getattr(device, "type", "cpu") != "cuda":
        return None
    blk = None
    try:
        from flliper.srt.layers.moe.formhp_formstore import PinnedBlock

        _p0 = _field_params()[0][1]
        src = max((getattr(m, _p0).data for m in mods.values()), key=lambda t: int(t.numel()) * int(t.element_size()))
        nb = min(int(src.numel()) * int(src.element_size()), 256 << 20) // 4096 * 4096
        n = (mib << 20) // nb * nb
        if nb <= 0 or n <= 0 or not src.is_contiguous():
            return None
        path = f"/dev/shm/flliper-pf2b-epbuf-probe-{os.getpid()}"
        try:
            os.unlink(path)
        except OSError:
            pass
        _cur_sync(device)
        # the way the episode buffer is made (formhp_pf2b_epbuf): the kernel fills the file first (no CUDA call), the registration then only pins
        ta = time.perf_counter()
        fd = os.open(path + ".f", os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.posix_fallocate(fd, 0, n)
        finally:
            os.close(fd)
        tb_ = time.perf_counter()
        pre = PinnedBlock.attach(path + ".f", n)
        tc = time.perf_counter()
        pre_ok = bool(pre.pinned)
        pre.release()
        try:
            os.unlink(path + ".f")
        except OSError:
            pass
        fill_gib_s, reg_gib_s = n / 2**30 / max(1e-9, tb_ - ta), n / 2**30 / max(1e-9, tc - tb_)
        t0 = time.perf_counter()
        blk = PinnedBlock(n, shm_path=path)
        t1 = time.perf_counter()
        if not blk.pinned:
            logger.warning("FORMHP-PF2B-EPBUF PROBE rank %d: %d MiB of /dev/shm could NOT be registered as pinned memory -- no rates", rank, n >> 20)
            return None
        k = n // nb
        for j in range(k):
            cuda.memcpy_async(int(blk.ptr) + j * nb, int(src.data_ptr()), nb, stream())
        _cur_sync(device)
        t2 = time.perf_counter()
        step = max(1, nb // 3 // 4096 * 4096)
        ok = all(torch.equal(blk.t[o:o + (1 << 20)], src.view(-1).view(torch.uint8)[o:o + (1 << 20)].cpu()) for o in (0, step, 2 * step) if o + (1 << 20) <= nb)
        h2d_gbps, k2, tb = 0.0, 0, 0
        if tail is not None and int(tail.numel()) >= 1 << 20:
            tb = int(tail.numel())
            k2 = max(1, min(n, 256 << 20) // tb)
            _cur_sync(device)
            t3 = time.perf_counter()
            for j in range(k2):
                cuda.memcpy_async(int(tail.data_ptr()), int(blk.ptr) + (j * tb) % (n - tb + 1), tb, stream())
            _cur_sync(device)
            h2d_gbps = k2 * tb / max(1e-9, time.perf_counter() - t3) / 1e9
        t4 = time.perf_counter()
        unmapped = blk.release()
        blk = None
        t5 = time.perf_counter()
        out = {"mib": float(n >> 20), "pin_gib_s": n / 2**30 / max(1e-9, t1 - t0), "d2h_gbps": n / max(1e-9, t2 - t1) / 1e9, "h2d_gbps": h2d_gbps,
               "release_ms": (t5 - t4) * 1e3, "fill_gib_s": fill_gib_s, "reg_gib_s": reg_gib_s}
        logger.info("FORMHP-PF2B-EPBUF PROBE rank %d: filled first: fill %.1f GiB/s (posix_fallocate), then cudaHostRegister of the filled file %.1f GiB/s "
                    "(pinned=%d) -- the episode buffer's way", rank, fill_gib_s, reg_gib_s, int(pre_ok))
        logger.info("FORMHP-PF2B-EPBUF PROBE rank %d: %d MiB of fresh /dev/shm made pinned memory of this card in %.0f ms = %.1f GiB/s (create + cudaHostRegister); "
                    "D2H %.2f GB/s (%d x %d MiB of the arena into it, bytes %s); H2D %.2f GB/s (%d x %.1f MiB out of it into the self-test tail); released in "
                    "%.0f ms (unmapped=%s) -- the rates of the episode's RAM buffer (%s; 0 = no probe)", rank, n >> 20, (t1 - t0) * 1e3, out["pin_gib_s"],
                    out["d2h_gbps"], k, nb >> 20, "ok" if ok else "DIFFER", h2d_gbps, k2, tb / 2**20, out["release_ms"], unmapped, EPBUF_PROBE_ENV)
        return out
    except Exception as exc:  # noqa: BLE001 -- a measurement never fails the boot
        from flliper.srt.formhp_swallowed import note_poison

        note_poison("formhp_swap_direct.epbuf_probe", exc)
        logger.warning("FORMHP-PF2B-EPBUF PROBE rank %d raised %s: %s -- no rates", rank, type(exc).__name__, exc)
        return None
    finally:
        if blk is not None:
            try:
                blk.release()
            except Exception:  # noqa: BLE001
                pass
        for leftover in (f"/dev/shm/flliper-pf2b-epbuf-probe-{os.getpid()}", f"/dev/shm/flliper-pf2b-epbuf-probe-{os.getpid()}.f"):
            try:
                os.unlink(leftover)
            except OSError:
                pass


def _cur_sync(device: Any) -> None:
    """The current stream of a card is done (nothing to wait for on a CPU device: the tests' stand-in copies are synchronous)."""
    if getattr(device, "type", "cpu") == "cuda":
        torch.cuda.current_stream(device).synchronize()


def peer_rounds(n_seats: int) -> List[List[Tuple[int, int]]]:
    """formhp-p2ppeers-1123: the probe's rounds over ``n_seats`` seats -- round k (1..n-1): seat s writes the self-test tail of seat (s + k) % n.
    Every directed pair once, and in a round every tail has exactly ONE writer (two writers of one tail would read back each other's bytes)."""
    n = int(n_seats)
    return [[(s_, (s_ + k) % n) for s_ in range(n)] for k in range(1, n)]


def _arena_bytes(mods: Mapping[int, Any], n: int) -> torch.Tensor:
    """``n`` of this card's own arena experts as one uint8 run (every Marlin field of each, the order of :func:`_selftest`)."""
    _p0 = _field_params()[0][1]
    pairs = selftest_source_rows(list(mods), n, lambda l: int(getattr(mods[l], _p0).shape[0]))
    return torch.cat([getattr(mods[l], name).data.reshape(getattr(mods[l], name).shape[0], -1)
                      .view(torch.uint8).reshape(getattr(mods[l], name).shape[0], -1)[j].reshape(-1)
                      for l, j in pairs for _f, name in _field_params()]).contiguous()


def _peer_probe(cpu_group, device, lanes, region, every, seats, rank, host_rank, mods, stream, cuda, rep) -> None:
    """formhp-p2ppeers-1123 (COLLECTIVE, every rank): the 3080 <-> 3080 path of the lanes, proven before anything may use it.

    Per round of :func:`peer_rounds` and per writing 3080: (1) :data:`SELFTEST_EXPERTS` of its OWN arena experts written raw into the other 3080's
    self-test tail over that card's BAR1, fenced, read back bit-exact; the OWNER checksums what landed in its own VRAM against the writer's
    checksum. (2) the moves path's own probe over the same edge (:meth:`DirectLanes.d2d_probe`: large run, misaligned small runs, F32 words, a
    landed word, the fence; DOWN and UP; the timing of one expert). It runs HERE, while the 5090 stands in this collective: the 5090's own probe
    writes the same tails, lazily at its first unit -- never at the same time.

    Uniform verdict: every pair passed -> ``lanes.peer_seats`` (on a 3080: the other seats; on the 5090: all seats that have the path); else []
    on every rank with ``lanes.peer_why``. Never raises for a failed pair and never undoes the 5090's lanes."""
    from flliper.srt.layers.moe import formhp_swap_engine as se

    opt = [r for r in (getattr(region, "opt_sources", None) or ()) if r in seats]
    if len(opt) < 2 or sorted(opt) != sorted(seats):
        why = str(rep.get("peer_reason", "") or ("switched off" if not peers_on() else "fewer than two 3080 seats bound each other"))
        lanes.peer_seats, lanes.peer_why = [], why
        if len(seats) > 1:
            logger.warning("FORMHP-SWAP-P2P-PEERS rank %d: no 3080 <-> 3080 path (%s) -- the 5090's lanes are not affected (%s)", rank, why, PEERS_ENV)
        return
    n = SELFTEST_EXPERTS
    lines: List[str] = []
    why = ""
    for rnd in peer_rounds(len(seats)):
        err, ck, nb, far, src, tgt_seat = "", None, 0, 0, None, -1
        if rank in seats:
            try:
                tgt_seat = dict(rnd)[seats.index(rank)]
                tgt = seats[tgt_seat]
                i_st, st_off = every[tgt][2]
                if i_st < 0 or st_off < 0:
                    raise RuntimeError(f"rank {tgt} has no self-test allocation")
                src = _arena_bytes(mods, n)
                nb = int(src.numel())
                far = int(region.ptr(tgt, i_st)) + int(st_off)
                check_range_known(f"peer probe: BAR1 tail of rank {tgt}", far, nb)
                cuda.memcpy_async(far, int(src.data_ptr()), nb, stream())
                region.fence(tgt, stream())
                _cur_sync(device)
                back = torch.empty_like(src)
                cuda.memcpy_async(int(back.data_ptr()), far, nb, stream())
                _cur_sync(device)
                if not torch.equal(back, src):
                    err = f"rank {rank} -> rank {tgt}: the write reads back with {int((back != src).sum())} of {nb} bytes differing"
                ck = bytes_checksum(src)
            except Exception as exc:  # noqa: BLE001
                from flliper.srt.formhp_swallowed import note_poison

                note_poison("formhp_swap_direct peer probe", exc)
                err = err or f"rank {rank}: {type(exc).__name__}: {exc}"
        got = _gather(cpu_group, (err, ck, nb, tgt_seat))
        bad = next((g[0] for g in got if g[0]), "")
        if not bad and rank in seats:
            try:
                i_st, st_off = every[rank][2]
                for r in seats:
                    e_, ck_r, nb_r, tgt_r = got[r]
                    if r == rank or tgt_r != seats.index(rank) or ck_r is None:
                        continue
                    own = region.own_tensor(i_st)[int(st_off):int(st_off) + int(nb_r)]
                    _cur_sync(device)
                    if bytes_checksum(own) != tuple(ck_r):
                        bad = f"rank {rank}: its own VRAM holds another checksum than rank {r} wrote ({nb_r} B)"
            except Exception as exc:  # noqa: BLE001
                bad = f"rank {rank}: {type(exc).__name__}: {exc}"
        got = _gather(cpu_group, bad)
        why = next((g for g in got if g), "")
        if why:
            break
        res: Any = None
        line = ""
        if rank in seats:
            try:
                se.prepare([device], wait=True)          # the engine of this card, now: the probe below is the only one that may write this tail
                lanes.sm_area[int(tgt_seat)] = (int(far), src)
                t0 = time.perf_counter()
                res = lanes.d2d_probe(int(tgt_seat))
                # the rate of a job of the size a wave of the swap has: the tail's bytes written K times in one stream, fenced, waited
                k = max(1, (256 << 20) // max(1, nb))
                _cur_sync(device)
                t1 = time.perf_counter()
                for _ in range(k):
                    cuda.memcpy_async(far, int(src.data_ptr()), nb, stream())
                region.fence(seats[tgt_seat], stream())
                _cur_sync(device)
                t2 = time.perf_counter()
                back = torch.empty_like(src)
                for _ in range(k):
                    cuda.memcpy_async(int(back.data_ptr()), far, nb, stream())
                _cur_sync(device)
                t3 = time.perf_counter()
                line = (f"rank {rank} -> rank {seats[tgt_seat]}: moves probe {res} ({(t1 - t0) * 1e3:.0f} ms); {k} x {nb / 2**20:.2f} MiB raw: write "
                        f"{k * nb / max(1e-9, t2 - t1) / 1e9:.2f} GB/s, read {k * nb / max(1e-9, t3 - t2) / 1e9:.2f} GB/s")
            except Exception as exc:  # noqa: BLE001
                from flliper.srt.formhp_swallowed import note_poison

                note_poison("formhp_swap_direct moves probe", exc)
                res, line = False, f"rank {rank}: the moves probe raised {type(exc).__name__}: {exc}"
        got = _gather(cpu_group, (res, line))
        lines += [g[1] for g in got if g[1]]
        notok = [seats[i] for i, r in enumerate(seats) if got[r][0] is not True]
        if notok:
            why = f"the moves probe did not pass on rank(s) {notok}: " + "; ".join(g[1] for g in got if g[1])
            break
    if why:
        lanes.peer_seats, lanes.peer_why = [], why
        lanes.sm_area = {} if rank in seats else lanes.sm_area      # no lazy retry on a 3080: it could meet the 5090's probe in the same tail
        logger.error("FORMHP-SWAP-P2P-PEERS rank %d: the 3080 <-> 3080 path is OFF for this boot (%s) -- the 5090's lanes are not affected", rank, why)
        return
    # a 3080: the OTHER seats; the 5090: every seat that has the path (what a plan may ask of them); any other rank of the group: none
    lanes.peer_seats = ([i for i, r in enumerate(seats) if r != rank] if rank in seats else list(range(len(seats))) if rank == host_rank else [])
    lanes.peer_why = ""
    lanes.peer_rate = " | ".join(lines)
    logger.info("FORMHP-SWAP-P2P-PEERS rank %d: the 3080s write and read EACH OTHER's expert slots straight over BAR1 (%d expert(s) of the own "
                "arena into the other card's self-test tail, read back bit-exact, checksummed by its owner; the moves path probed on every "
                "directed pair) -- %s (%s)", rank, n, " | ".join(lines) or "-", PEERS_ENV)


def probe_at_start(lanes: Any, device: Any) -> Dict[int, Optional[bool]]:
    """ds41-1228: the 5090's own probe of the moves path (:meth:`DirectLanes.d2d_probe`), every 3080 in turn, before there is a round. -> seat: what the probe said ({} = nothing to probe).

    It ran at the first unit of the exchange until now, beside the first answer's rounds: 41 ms on a 3080, where it has always run at the start, 3.63 to 3.89 s on the 5090 in every start of DeepSeek-V4.1
    from 45 to 55 (27./28.12.; 56 ms on 26.12., before its drafter ran behind every round). The scheduler's thread stood in the probe's comparison and waited for the card, and on the card the drafter waited for
    an embedding row that thread was to lay -- until it gave up. The 3080s have written their own part of these tails by now (``_peer_probe``) and leave them alone. A seat without an answer (the engine is not
    there) is probed at its first unit, as before."""
    seats = sorted(getattr(lanes, "sm_area", None) or {})
    if not seats or getattr(device, "type", "") != "cuda" or not moves_on():
        return {}
    from flliper.srt.layers.moe import formhp_swap_engine as se

    t0 = time.perf_counter()
    se.prepare([device], wait=True)                                  # (opened in the background a moment ago: it takes no job before it is ready)
    t1 = time.perf_counter()
    said = {int(s): lanes.d2d_probe(int(s)) for s in seats}
    logger.info("FORMHP-SWAP-D2D-PROBE at the start: %s in %.1f ms, behind %.1f ms for the engine", ", ".join(f"seat {s} {'ok' if v else 'refused' if v is False else 'later'}" for s, v in said.items()),
                (time.perf_counter() - t1) * 1e3, (t1 - t0) * 1e3)
    return said


def selftest_source_rows(layers: Sequence[int], n: int, rows_of: Callable[[int], int]) -> List[Tuple[int, int]]:
    """formhp-p2pselftest-1102 (every boot since 22.10.: ``FORMHP-SWAP-P2P-CHECKSUM MISMATCH direct selftest rank 0: IndexError: index 1 is out of
    bounds for dimension 0 with size 1`` -> the adoption was undone, p2p=off, every host <-> 3080 move through the host mailbox): the self-test took
    its :data:`SELFTEST_EXPERTS` experts as rows ``0..n-1`` of the FIRST layer's block -- a layer that holds ONE expert slot on that card (the
    resident set is a placement result, not a constant; the 3080 side read its first layer's slots 0..n-1 the same way). Here: ``n`` DISTINCT expert
    rows as ``(layer, row)``, lowest layer first, as many rows of a layer as it has before the next one (``rows_of(layer)`` = its slot count; the
    expert byte size is one number for every layer, the geometry vote checks it per layer). Raises when the card holds fewer than ``n`` rows in all."""
    out: List[Tuple[int, int]] = []
    for layer in sorted(layers):
        for j in range(int(rows_of(layer))):
            out.append((int(layer), j))
            if len(out) == int(n):
                return out
    raise RuntimeError(f"the card holds {len(out)} expert row(s) in all, the self-test needs {int(n)}")


def _selftest(cpu_group, device, lanes, region, every, seats, rank, host_rank, host_blocks, mods, ptr, stream, cuda) -> str:
    """Boot self-test (collective): the host writes :data:`SELFTEST_EXPERTS` of its layer-0 experts into the self-test tail of
    every 3080's last allocation (fence, sync, read back bit-exact), the 3080 checksums what landed in its OWN VRAM; the 3080
    checksums its first layer's slots 0..N-1, the host reads them over BAR1 and compares. -> '' or why."""
    why = ""
    n = SELFTEST_EXPERTS
    want: Dict[int, Tuple[int, int]] = {}
    if rank == host_rank:
        try:
            _f0 = _fields()[0]
            pairs = selftest_source_rows(  # formhp-p2pselftest-1102: n distinct rows, not rows 0..n-1 of a one-slot layer 0
                list(host_blocks), n, lambda l: int(field_rows(getattr(host_blocks[l], _f0)).shape[0])
            )
            src = torch.cat([field_rows(getattr(host_blocks[l], f))[j].reshape(-1) for l, j in pairs for f in _fields()])
            for seat, r in enumerate(seats):
                i, st_off = every[r][2]
                if i < 0 or st_off < 0:
                    raise RuntimeError(f"rank {r} has no self-test allocation")
                cuda.memcpy_async(int(region.ptr(r, i)) + int(st_off), int(src.data_ptr()), int(src.numel()), stream())
                region.fence(r, stream())
                torch.cuda.current_stream(device).synchronize()
                back = torch.empty_like(src)
                cuda.memcpy_async(int(back.data_ptr()), int(region.ptr(r, i)) + int(st_off), int(back.numel()), stream())
                torch.cuda.current_stream(device).synchronize()
                if not torch.equal(back, src):
                    why = f"rank {r}: the self-test write reads back with {int((back != src).sum())} bytes differing"
            want = {0: bytes_checksum(src)}
            # formhp-coldstart-1029: the SM-copy probe re-writes this tail through the kernel later (the 3080's checksum below is taken first)
            lanes.sm_area = {seat: (int(region.ptr(r, every[r][2][0])) + int(every[r][2][1]), src) for seat, r in enumerate(seats)}
        except Exception as exc:  # noqa: BLE001
            why = why or f"{type(exc).__name__}: {exc}"
    if not _vote(cpu_group, not why):
        return why or "the self-test write failed on the 5090"
    # the 3080s: what landed in their own VRAM + their first layer's slots 0..n-1
    mine: Any = None
    if rank in seats:
        try:
            i_st, st_off = every[rank][2]
            l0h = min(every[host_rank][1])
            nbytes = n * sum(int(v) for v in every[host_rank][1][l0h].values())  # the 5090's layer-0 expert bytes
            own = region.own_tensor(i_st)[st_off:st_off + nbytes]
            torch.cuda.current_stream(device).synchronize()
            _p0 = _field_params()[0][1]
            own_pairs = selftest_source_rows(  # formhp-p2pselftest-1102: the 3080's own first n distinct arena rows (a layer may hold one slot)
                list(mods), n, lambda l: int(getattr(mods[l], _p0).shape[0])
            )
            arena = torch.cat([getattr(mods[l], name).data.reshape(getattr(mods[l], name).shape[0], -1)
                               .view(torch.uint8).reshape(getattr(mods[l], name).shape[0], -1)[j].reshape(-1)
                               for l, j in own_pairs for _f, name in _field_params()])
            mine = (bytes_checksum(own), bytes_checksum(arena), own_pairs)
        except Exception as exc:  # noqa: BLE001
            why = f"{type(exc).__name__}: {exc}"
    got = _gather(cpu_group, (mine, why))
    if any(g[1] for g in got):
        return next(g[1] for g in got if g[1])
    if rank == host_rank:
        for seat, r in enumerate(seats):
            landed, arena_ck, r_pairs = got[r][0]
            if tuple(landed) != tuple(want[0]):
                return f"rank {r}: its own VRAM holds checksum {landed}, the 5090 wrote {want[0]}"
            back = torch.cat([_read_row(lanes, seat, int(l), f, int(j), device) for l, j in r_pairs for f in _fields()])
            if bytes_checksum(back) != tuple(arena_ck):
                return f"rank {r}: its expert rows {[tuple(p) for p in r_pairs]} (layer, slot) read over BAR1 differ from its own checksum"
    return ""


def lanes_region_index(table: Mapping[int, Tuple[int, Any, int]], layer: int) -> int:
    return int(table[layer][0])


def _read_row(lanes: DirectLanes, seat: int, layer: int, f: str, slot: int, device: Any) -> torch.Tensor:
    per, _n = lanes.layouts[seat][layer][f]
    out = torch.empty((1, int(per)), dtype=torch.uint8, device=device)
    lanes._read(seat, layer, f, slot, out)
    torch.cuda.current_stream(device).synchronize()
    return out.reshape(-1)


# ---------------------------------------------------------------------------------------------------------------------
# formhp-coldstart-1029 stage 2c: CPU -> 5090 landing without the host round trip
# ---------------------------------------------------------------------------------------------------------------------
def local_land_on() -> bool:
    """``FLLIPER_FORMHP_SWAP_LOCAL_LAND`` (default on): converted CPU experts land in the 5090's spare slots as ONE local moves job."""
    return _env_flag("FLLIPER_FORMHP_SWAP_LOCAL_LAND", True)


def land_fields_local(blocks: Mapping[int, Any], items: Sequence[Tuple[int, int, int]], fields: Mapping[str, torch.Tensor],
                      exact: torch.Tensor) -> Optional[int]:
    """The stacked Marlin fields the 5090 just converted from the CPU tier (``fields`` ``[n, ...]``, ``exact`` float32 ``[n, 2]``) straight
    into the 5090's own slots: ``items`` = (layer, row of the stacked fields, slot of ``blocks[layer]``). ONE moves job on the card
    (D2D, no fence), the exact sidecars by the finite rule (= ``scatter_rows_multi``). formb194: ``down_cpu_to_host`` 0.35 GB/s, 15.5 ms
    per unit -- with little VRAM above the floor the converted run was packed into PINNED HOST rows (D2H) and landed from there (H2D),
    i.e. the card-local leg crossed host RAM twice; on the card it went through a slot-shaped staging copy. Here: no staging rows at all.
    None = not taken (switch off, engine off / not ready, a field the table does not take, a slot named twice): the caller's path runs."""
    from flliper.srt.layers.moe import formhp_swap_engine as se

    if not items or not local_land_on():
        return None
    n = int(fields["w13"].shape[0])
    dev = fields["w13"].device
    if exact.dtype != torch.float32 or tuple(exact.shape) != (n, 2) or not exact.is_contiguous() or exact.device != dev:
        return None
    by_layer: Dict[int, List[Tuple[int, int]]] = {}
    for layer, idx, slot in items:
        by_layer.setdefault(int(layer), []).append((int(idx), int(slot)))
    parts: List[np.ndarray] = []
    mv: List[Tuple[int, int, int]] = []
    for g, (layer, its) in enumerate(sorted(by_layer.items())):
        blk = blocks[layer]
        if len({d for _i, d in its}) != len(its):
            return None
        sides = [nm for nm in SIDECARS if getattr(blk, nm, None) is not None]
        rows = se.fields_array(len(_fields()) + len(sides))
        for i, f in enumerate(_fields()):
            sg, dg = _field_geo(fields[f]), _field_geo(getattr(blk, f))
            if sg is None or dg is None or sg[1] != dg[1] or getattr(blk, f).device != dev or int(fields[f].shape[0]) != n:
                return None
            rows[i] = (sg[0], dg[0], sg[1], sg[1], dg[1], n, dg[2], g, se.FIELD_COPY)
        for j, nm in enumerate(sides):
            bg = _side_geo(getattr(blk, nm))
            if bg is None:
                return None
            col = 0 if nm == "gs13_f32" else 1
            rows[len(_fields()) + j] = (int(exact.data_ptr()) + 4 * col, bg[0], 4, 8, bg[1], n, int(getattr(blk, nm).shape[0]), g,
                                     se.FIELD_F32_FINITE)
        parts.append(rows)
        mv.extend((g, i, d) for i, d in its)
    a = np.asarray(mv, dtype=np.int32).reshape(-1, 3)
    moves = se.moves_array(int(a.shape[0]))
    moves["group"], moves["src_slot"], moves["dst_slot"] = a[:, 0], a[:, 1], a[:, 2]
    ce_min, large_sm = moves_routes()
    info = se.run_moves(dev, fields["w13"], np.concatenate(parts), moves, what="local_land", ce_min=ce_min, large_sm=large_sm)
    return None if info is None else int(info.get("bytes", 0))
