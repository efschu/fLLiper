# SPDX-License-Identifier: Apache-2.0
"""fnFL2 H33 -- the item outside the D budget, as a MEASURED term.

THE FINDING (H30 R1, 24.09.). The dry run let FR_D[0] 0.10/0.15 and SCRATCH_D[0] 86 through
on the 5090 (D-TP0, host of Form A) (W122 FITS, EDGE
0.150), on the metal fnFL2x128 died with SCRATCH 86 of an OOM in extend
("74.81 MiB is free ... 4.75 GiB allocated in private pools (e.g., CUDA
Graphs)"), and fnFL2x141 has only 1,05 GiB free on TP0 during decode. The W122
ledger checks the BUDGET (``--rank-gpu-memory-mib``), and there everything fits:
the KV is capped with ``--max-total-tokens 262144``, the rest of the budget
is left over. What fills the CARD is in no budget item:

* the content of the PRIVATE pools (graph pools, tag pools of the memory saver).
  Free blocks in them are NEVER returned to the driver by ``empty_cache``
  (``phase_flip_runtime.graph_pool_free_bytes_from_segments``, #852 R3);
  measured on TP0: 5235679744 B = 4993 MiB (x141/x144, ``#1027 ...
  trapped=``), 5097435648 B = 4861 MiB (x128) -- the same number that torch names in the
  OOM text of x128 "allocated in private pools" (4.75 GiB);
* the transient of the heaviest forward (``allocator peak since pools``).

THE BALANCE, per rank and measurement point (all torch view, MiB)::

    cap      = card_free + reserved          what this process can get at all
                                             (card minus foreign processes minus
                                             non-torch)
    headroom = cap - peak - private_free     what remains after the heaviest
                                             forward, IF the allocator gives up its
                                             whole general cache

The general cache (``reserved - allocated - private_free``) is NOT
counted: the allocator releases it under pressure (``alloc retries`` in the
``[vram-peak]`` lines), it is air, not an item. The private free blocks
on the other hand are occupied as long as their pool lives.

Measured (``[vram-peak]`` + ``#1027``, TP0): x141 decode ``card free 1.05,
reserved 27.66, peak 23.23`` -> 28.71 - 23.23 - 4.876 = 0.60 GiB; x144
the same (0.59 GiB); x128 (scratch 86, 4 rows x 48 layers more)
28.71 - 23.68 - 4.747 = 0.28 GiB -- and x128 died. The limit is
``corridor_guard.NEAR_OOM_MIB`` (400): "one allocation from death, a stopper
in any phase".

WHAT IS HERE (pure, no torch -- the launcher computes it without CUDA):

* :class:`GraphPoolSample` -- a measurement point, with ``cap``/``headroom``;
* :func:`sample_from_stats` -- from the raw numbers of the allocator (bytes) and
  the segment snapshot; the runtime (``vram_family_census``) calls it;
* :func:`format_line` / :func:`samples_from_log` -- the ``PDFLIP-GRAPH-POOL``
  line and its reader. For boots BEFORE this instrument the reader reads
  the same terms from ``[vram-peak]`` (card free/reserved/peak) and the
  ``#1027`` probe (``trapped=`` = private_free); the resolution there is that
  of the ``[vram-peak]`` line (0.01 GiB per term).
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import msgspec

from flliper.srt.name_compat import tolerant_compile

MIB = float(1 << 20)
GIB_IN_MIB = 1024.0

#: The prefix of the instrument row. ONE marker, so that ``grep -c`` yields a number
#: returns.
MARKER = "PDFLIP-GRAPH-POOL"

#: Where a measurement point comes from.
SOURCE_INSTRUMENT = "instrument"
SOURCE_LEGACY = "vram-peak+#1027"

#: Resolution per term in MiB: the instrument row prints whole MiB, the
#: ``[vram-peak]`` row GiB with two places (+-0.005 GiB per term).
PRECISION_MIB = {SOURCE_INSTRUMENT: 1.0, SOURCE_LEGACY: 0.005 * GIB_IN_MIB}


class GraphPoolSample(msgspec.Struct, frozen=True, kw_only=True):
    """A measure point of a rank, all sizes in MiB (torch view)."""

    rank: int
    phase: str
    card_free_mib: float
    card_total_mib: float
    reserved_mib: float
    allocated_mib: float
    #: ``max_memory_allocated`` since the pools (same number as
    #: ``[vram-peak] allocator peak since pools``).
    peak_mib: float
    #: Sum ``total_size`` of all segments in private pools (graph pools,
    #: Tag pools); ``-1`` = the measurement point does not know them (old log).
    private_total_mib: float
    #: Free bytes in private pools -- what ``empty_cache`` does not
    #: reached (``graph_pool_free_bytes_from_segments``).
    private_free_mib: float
    source: str = SOURCE_INSTRUMENT
    #: The biggest private pools, ``((pool_id, total_mib, allocated_mib),
    #: ...)``; only for display, not a computed quantity.
    pools: Tuple[Tuple[str, float, float], ...] = ()

    @property
    def cap_mib(self) -> float:
        return self.card_free_mib + self.reserved_mib

    @property
    def allocator_cache_mib(self) -> float:
        return self.reserved_mib - self.allocated_mib

    @property
    def general_cache_mib(self) -> float:
        return self.allocator_cache_mib - self.private_free_mib

    @property
    def headroom_mib(self) -> float:
        return self.cap_mib - self.peak_mib - self.private_free_mib

    @property
    def precision_mib(self) -> float:
        """Measurement error of the balance ``headroom`` (four terms, each one half
        print position; ``private_free`` is byte-exact in both sources)."""
        return 3.0 * PRECISION_MIB.get(self.source, 1.0)


# ---------------------------------------------------------------------------
# die Runtime-Seite: Rohzahlen -> Messpunkt
# ---------------------------------------------------------------------------


def segment_pool_id(seg: Mapping) -> Tuple[int, ...]:
    """``phase_flip_runtime._segment_pool_id``, char for char (bound by
    test): ``(0, 0)`` is the general pool."""
    raw = seg.get("segment_pool_id", seg.get("owner_private_pool_id", (0, 0)))
    try:
        return tuple(int(x) for x in raw)
    except (TypeError, ValueError):
        return (0, 0)


#: formhp-oomab2-1027: the private pools' free bytes at the last record with a snapshot (FORMHP-CHUNK-FIT subtracts them from the
#: allocator cache it counts as avail: no eager allocation can take a graph pool's free block); None before the first record
#: ds41-1227: ``returned`` = the bytes the allocator had handed back to the driver by then (formhp_side_mem.returned_bytes), None = nobody said
_LAST_PRIVATE_FREE = {"bytes": None, "excluded": 0, "returned": None}


def last_private_free_or_none() -> Optional[int]:
    """formhp-swapbatch-1027: like :func:`last_private_free_bytes`, but None when this process never recorded a snapshot (a
    caller that may only count the GENERAL allocator cache must then not count the cache at all)."""
    v = _LAST_PRIVATE_FREE["bytes"]
    return None if v is None else int(v)


def last_private_free_bytes() -> int:
    """Free bytes of the private (graph/tag) pools at the last PDFLIP-GRAPH-POOL record with a snapshot; 0 before one."""
    v = _LAST_PRIVATE_FREE["bytes"]
    return 0 if v is None else int(v)


def last_graph_split_free_bytes() -> int:
    """formhp-pfpool-fix-1030: the split-free bytes (free blocks in segments that hold a live block) of the private pools the last
    record did not leave out; 0 before a record (the general split-free book then keeps them: the over-booking side)."""
    return max(0, int(_LAST_PRIVATE_FREE.get("graph_split", 0) or 0))


def last_graph_private_free_bytes() -> int:
    """formhp-pfpool-fix-1030: :func:`last_private_free_bytes` WITHOUT the pools the record was told to leave out
    (``sample_from_stats(exclude_pools=...)``: the Form B prefill pass pools, ``formhp_pfpool.kept_pool_ids``). Their free bytes
    are re-used by the next prefill pass of the lend -- FORMHP-CHUNK-FIT counts them as avail (live, inside the allocator cache),
    while every other caller (the swap cascade's side threads cannot allocate there) keeps the whole figure. 0 before a record."""
    return max(0, int(last_private_free_bytes()) - int(_LAST_PRIVATE_FREE.get("excluded", 0) or 0))


def private_pools_from_segments(
    segments: Iterable,
) -> Dict[Tuple[int, ...], Tuple[int, int]]:
    """``{pool_id: (total_bytes, allocated_bytes)}`` of the PRIVATE pools of a
    ``torch.cuda.memory_snapshot()``; the general pool is missing from it."""
    out: Dict[Tuple[int, ...], Tuple[int, int]] = {}
    for seg in segments:
        if not isinstance(seg, dict):
            continue
        pid = segment_pool_id(seg)
        if pid == (0, 0):
            continue
        tot, used = out.get(pid, (0, 0))
        out[pid] = (
            tot + int(seg.get("total_size", 0)),
            used + int(seg.get("allocated_size", 0)),
        )
    return out


def sample_from_stats(
    *,
    rank: int,
    phase: str,
    free_bytes: int,
    total_bytes: int,
    reserved_bytes: int,
    allocated_bytes: int,
    peak_bytes: int,
    segments: Optional[Iterable],
    top_pools: int = 4,
    exclude_pools: Optional[Iterable] = None,
    returned: Optional[int] = None,
) -> GraphPoolSample:
    """The measurement point from ``mem_get_info``, ``memory_reserved/allocated``,
    ``max_memory_allocated`` and ``memory_snapshot()``. Without a snapshot
    (``segments=None``) the private terms are ``-1`` and the point is NOT a
    ledger entry (:func:`usable`)."""
    if segments is None:
        priv_total = priv_free = -1.0
        pools: Tuple[Tuple[str, float, float], ...] = ()
    else:
        per_pool = private_pools_from_segments(segments)
        priv_total = sum(t for t, _ in per_pool.values()) / MIB
        priv_free = sum(max(0, t - u) for t, u in per_pool.values()) / MIB
        _LAST_PRIVATE_FREE["bytes"] = int(sum(max(0, t - u) for t, u in per_pool.values()))
        _LAST_PRIVATE_FREE["returned"] = returned
        ex = set()
        for pid in exclude_pools or ():
            try:
                ex.add(tuple(int(x) for x in pid))
            except (TypeError, ValueError):
                continue
        _LAST_PRIVATE_FREE["excluded"] = int(sum(max(0, t - u) for pid, (t, u) in per_pool.items() if pid in ex))
        # formhp-pfpool-fix-1030: the split-free bytes of the private pools that stay (free blocks inside segments that hold a
        # live block) -- torch's inactive_split_bytes counts them device-wide beside the general pool's; FORMHP-CHUNK-FIT's
        # general split-free book (formhp_pfpool.pinned_general_bytes) takes them out
        split = 0
        for seg in segments:
            if not isinstance(seg, dict):
                continue
            pid = segment_pool_id(seg)
            if pid == (0, 0) or pid in ex:
                continue
            tot, used = int(seg.get("total_size", 0) or 0), int(seg.get("allocated_size", 0) or 0)
            if used > 0:
                split += max(0, tot - used)
        _LAST_PRIVATE_FREE["graph_split"] = int(split)
        ranked = sorted(per_pool.items(), key=lambda kv: kv[1][0], reverse=True)
        pools = tuple(
            (
                ".".join(str(x) for x in pid),
                round(t / MIB, 1),
                round(u / MIB, 1),
            )
            for pid, (t, u) in ranked[: max(0, int(top_pools))]
        )
    return GraphPoolSample(
        rank=int(rank),
        phase=str(phase),
        card_free_mib=free_bytes / MIB,
        card_total_mib=total_bytes / MIB,
        reserved_mib=reserved_bytes / MIB,
        allocated_mib=allocated_bytes / MIB,
        peak_mib=peak_bytes / MIB,
        private_total_mib=priv_total,
        private_free_mib=priv_free,
        source=SOURCE_INSTRUMENT,
        pools=pools,
    )


def usable(sample: GraphPoolSample) -> bool:
    """Only a point with a measured private term is a ledger entry --
    without it ``headroom`` would be too high by the whole item."""
    return sample.private_free_mib >= 0.0


def format_line(sample: GraphPoolSample) -> str:
    """The instrument row. Field names are contract (:func:`samples_from_log`)."""
    pools = ",".join("%s:%.0f/%.0f" % p for p in sample.pools) or "-"
    return (
        "%s rank=%d phase=%s captured_mib=%.0f private_free_mib=%.0f "
        "reserved_after_mib=%.0f allocated_mib=%.0f peak_mib=%.0f "
        "allocator_cache_mib=%.0f general_cache_mib=%.0f card_free_mib=%.0f "
        "card_total_mib=%.0f cap_mib=%.0f headroom_mib=%.0f pools=%s -- "
        "captured = segments of private pools (graph/tag), private_free = thereof "
        "free and unreachable for empty_cache; headroom = cap - peak - "
        "private_free is what the heaviest forward on this card has left "
        "lets (ledger entry of the D-KARTE guard, H33)"
        % (
            MARKER,
            sample.rank,
            sample.phase,
            sample.private_total_mib,
            sample.private_free_mib,
            sample.reserved_mib,
            sample.allocated_mib,
            sample.peak_mib,
            sample.allocator_cache_mib,
            sample.general_cache_mib,
            sample.card_free_mib,
            sample.card_total_mib,
            sample.cap_mib,
            sample.headroom_mib,
            pools,
        )
    )


# ---------------------------------------------------------------------------
# the reader
# ---------------------------------------------------------------------------

_TP = r"\[(?:[0-9-]+ [0-9:]+ )?TP(\d+)\]"
_RX_LINE = tolerant_compile(re.escape(MARKER) + r" rank=(\d+) phase=(\S+) (.*)$")
_RX_KV = re.compile(r"(\w+)=(-?[0-9.]+)")
_RX_PEAK = re.compile(
    _TP + r" \[vram-peak\] (\S+) \((-?\d+) rows\): allocator peak since pools "
    r"([0-9.]+) GiB, allocated now ([0-9.]+), reserved ([0-9.]+), card free "
    r"([0-9.]+) of ([0-9.]+) GiB"
)
_RX_TRAPPED = re.compile(_TP + r" #1027 graph-pool-free probe: .*?trapped=(\d+)")

_NEED = (
    "captured_mib",
    "private_free_mib",
    "reserved_after_mib",
    "allocated_mib",
    "peak_mib",
    "card_free_mib",
    "card_total_mib",
)


def samples_from_log(text: str) -> Dict[int, List[GraphPoolSample]]:
    """All measurement points of a D log per rank, in log order.

    If a rank has ``PDFLIP-GRAPH-POOL`` lines, ONLY they count (the instrument
    measures the private term at every point). Otherwise the old form: every
    ``[vram-peak]`` line AFTER the rank's first ``#1027`` probe, with its
    ``trapped=`` as the private term (the probe prints only its first value;
    the term changes only at capture and flip). ``[vram-peak]`` lines
    BEFORE the probe lie within the capture and are not counted.
    """
    inst: Dict[int, List[GraphPoolSample]] = {}
    legacy: Dict[int, List[GraphPoolSample]] = {}
    trapped: Dict[int, float] = {}
    for line in text.splitlines():
        m = _RX_LINE.search(line)
        if m:
            kv = {k: float(v) for k, v in _RX_KV.findall(m.group(3))}
            if all(k in kv for k in _NEED):
                r = int(m.group(1))
                inst.setdefault(r, []).append(
                    GraphPoolSample(
                        rank=r,
                        phase=m.group(2),
                        card_free_mib=kv["card_free_mib"],
                        card_total_mib=kv["card_total_mib"],
                        reserved_mib=kv["reserved_after_mib"],
                        allocated_mib=kv["allocated_mib"],
                        peak_mib=kv["peak_mib"],
                        private_total_mib=kv["captured_mib"],
                        private_free_mib=kv["private_free_mib"],
                        source=SOURCE_INSTRUMENT,
                    )
                )
            continue
        m = _RX_TRAPPED.search(line)
        if m:
            trapped[int(m.group(1))] = int(m.group(2)) / MIB
            continue
        m = _RX_PEAK.search(line)
        if m:
            r = int(m.group(1))
            if r not in trapped:
                continue
            legacy.setdefault(r, []).append(
                GraphPoolSample(
                    rank=r,
                    phase=m.group(2),
                    card_free_mib=float(m.group(7)) * GIB_IN_MIB,
                    card_total_mib=float(m.group(8)) * GIB_IN_MIB,
                    reserved_mib=float(m.group(6)) * GIB_IN_MIB,
                    allocated_mib=float(m.group(5)) * GIB_IN_MIB,
                    peak_mib=float(m.group(4)) * GIB_IN_MIB,
                    private_total_mib=-1.0,
                    private_free_mib=trapped[r],
                    source=SOURCE_LEGACY,
                )
            )
    out: Dict[int, List[GraphPoolSample]] = {}
    for r in set(inst) | set(legacy):
        out[r] = [s for s in inst[r] if usable(s)] if r in inst else legacy[r]
    return out


def binding_sample(samples: Sequence[GraphPoolSample]) -> Optional[GraphPoolSample]:
    """The point with the SMALLEST ``headroom`` -- it binds."""
    good = [s for s in samples if usable(s)]
    if not good:
        return None
    return min(good, key=lambda s: s.headroom_mib)


def decode_sample(samples: Sequence[GraphPoolSample]) -> Optional[GraphPoolSample]:
    """The first decode point (``[vram-peak] decode`` or ``phase=decode``):
    the card in steady-state decode."""
    for s in samples:
        if s.phase == "decode" and usable(s):
            return s
    return None
