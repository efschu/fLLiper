"""Small DFLASH solo draft-KV pool (T156 task D).

PROBLEM: the solo-hosted DFLASH draft KV pool mirrors the GLOBAL KV slot
space -- every writer addresses it with the allocator's global cache
locations, so the pool must span max_total_num_tokens (~10 KiB/token for the
5-layer drafter; ~4.7 GiB at C=484k on rank 0) even though, under the
deterministic drafter policy (and under the bandit's context gate), DFLASH
only ever serves batches whose context is BELOW a known threshold.

DESIGN: keep the global cache locations as the EXTERNAL addressing scheme
(they encode radix sharing and per-request rows), but give the solo host a
small draft pool of S slots plus an explicit global->draft slot mapping:

* ``DraftKVSlotMapper`` owns ``map[global_slot] -> draft_slot`` (int32, -1 =
  unmapped; ~2 MB at C=500k), a free stack of draft slots and a reverse map.
  WRITERS translate through ``translate_write`` (allocating draft slots for
  unmapped globals); the per-round decode prep translates the request's
  prefix locations through ``translate_read`` and materializes them into the
  draft's PRIVATE req_to_token table, so the draft attention (incl. its CUDA
  graphs) runs entirely in draft-slot space. No global index ever reaches
  the small pool.
* Draft slot 0 is the reserved HOLE slot (mirroring the allocator's padded
  global slot 0): reads of unmapped globals -- possible only after an LRU
  reclaim dropped a radix-retained prefix, or when an over-threshold request
  shares a radix prefix with a sub-threshold one (its draft writes are
  skipped by design) -- resolve to slot 0 (zero K/V: attention-neutral,
  accept-rate-degrading only) and are counted + logged.
* LIFECYCLE: draft slots die when their global slots are freed. The global
  allocator notifies a registered free listener; because allocator.free runs
  on the scheduler thread while the mapper mutates on the worker thread
  (overlap scheduling), the listener only ENQUEUES the freed indices and the
  mapper drains the queue at the start of its next translate call -- all
  tensor mutation stays on one thread. ``clear`` (flush_cache, resizes)
  resets the whole mapping the same way.
* CAPACITY: S = (ctx_cap + block_size) * max_running_requests * factor
  (factor default 2.0, env FLLIPER_DFLASH_SOLO_POOL_FACTOR): the first term
  bounds the LIVE sub-threshold requests, the factor is the safety margin
  for radix-retained sub-threshold prefixes, which keep their draft KV (and
  their radix reuse) as long as slots last. If retained prefixes ever
  exceed the margin, an LRU sweep (by last-use round) reclaims the oldest
  slots not touched in the current round -- logged, accept-degrading for
  later radix hits on the dropped prefixes, never wrong. A readable
  RuntimeError (never a silent OOB) fires only when even the sweep cannot
  satisfy an allocation.

ENABLEMENT (resolve_dflash_solo_pool_cap): force=policy -> the max upper
context bound over the table's DFLASH stages (next stage start, min'd with
the ctx-gate threshold; an unbounded DFLASH stage disables the feature);
force=auto -> the ctx-gate threshold (gate + eviction already guarantee
DFLASH never runs a batch at/above it; the decode-path assert enforces it
at the pool boundary). Static force=dflash / schedule / single-algorithm
servers keep the full mirror pool. Env FLLIPER_DFLASH_SOLO_POOL_CAP: 'off'/
'0' disables, an integer overrides the cap.

Phase-2 option (NOT built, documented for the report): additionally
offloading the 3.3 GiB DFLASH draft WEIGHTS to host RAM with hysteresis
would cost 0.2-0.4 s per direction over PCIe and only pays off in long
phases without sub-threshold requests.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import List, Optional, Tuple

import torch


def _dbuild_lean() -> bool:
    """formhp-dbuild-1028: FLLIPER_FORMHP_DBUILD_LEAN (environ.py, default on), read once per mapper."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_DBUILD_LEAN.get())
    except Exception:  # noqa: BLE001 -- registry unavailable (stand-alone use): the default
        v = os.environ.get("FLLIPER_FORMHP_DBUILD_LEAN", "1").strip().lower()
        return v not in ("0", "false", "off", "no")

logger = logging.getLogger(__name__)


def _rec_forbid(what: str) -> None:
    """formhp-cxxloop-1029: refuse (RecordUnsupported, before any CUDA call) while this thread records a round for the C++
    engine (speculative/formhp_round_record.py)."""
    from flliper.srt.speculative.formhp_round_record import forbid

    forbid(what)


def _rec_stands_for(cur, owner) -> bool:
    from flliper.srt.speculative.formhp_round_record import stands_for

    return stands_for(cur, owner)

SOLO_POOL_CAP_ENV = "FLLIPER_DFLASH_SOLO_POOL_CAP"
SOLO_POOL_FACTOR_ENV = "FLLIPER_DFLASH_SOLO_POOL_FACTOR"
DEFAULT_SOLO_POOL_FACTOR = 2.0


def _window_pool_exact_on() -> bool:
    """formhp-drafter-1029: FLLIPER_DFLASH_WINDOW_POOL_EXACT (environ.py, default on)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_DFLASH_WINDOW_POOL_EXACT.get())
    except Exception:  # noqa: BLE001 -- registry unavailable (stand-alone use): the default
        v = os.environ.get("FLLIPER_DFLASH_WINDOW_POOL_EXACT", "1").strip().lower()
        return v not in ("0", "false", "off", "no")


#: formhp-padsink-1102: padded rows of a draft graph replay write their K/V to ``out_cache_loc`` = 0 (the registry zeroes the padded
#: tail), i.e. into draft slot 0 -- the HOLE slot every unmapped window entry reads. The draft pool has ``size + page_size`` physical
#: rows and the mapper only hands out rows [0, size): row ``size`` is a sink nothing reads. ON by default;
#: FLLIPER_FORMHP_DRAFT_PAD_SINK=0 = the padded rows write slot 0 as before (the hole is then not zero K/V).
PAD_SINK_ENV = "FLLIPER_FORMHP_DRAFT_PAD_SINK"


def pad_sink_on() -> bool:
    return str(os.environ.get(PAD_SINK_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def solo_pool_draft_slots(
    cap: int, block: int, mrr: int, factor: float, chunk: int = 0, exact: Optional[bool] = None
) -> int:
    """THE slot count of the small solo draft pool -- one formula for the worker that allocates it
    (``dflash_worker_v2._maybe_init_solo_small_pool``) and for every planner that prices it
    (``pool_configurator.window_pool_draft_slots``, ``formhp_construct``).

    ``1 + (cap + block) x mrr x factor``: live sub-cap requests plus the radix-retained margin, +1 for the
    reserved zero-KV hole slot. ``chunk`` > 0 (the Form B window pool passes ``--chunked-prefill-size``) adds
    the prefill-chunk margin: one prefill forward writes up to ``chunk`` rows before the window trims.

    The chunk margin, two forms (``exact``; None = ``FLLIPER_DFLASH_WINDOW_POOL_EXACT``, default on):

    * exact (formhp-drafter-1029): ``max(n, 1 + chunk + (cap + block) x mrr)``. ``chunk`` bounds the rows of ONE
      prefill forward IN ALL (``PrefillAdder.rem_chunk_tokens`` starts at ``--chunked-prefill-size`` and every
      admitted extend is charged against it), and a forward is one mapper round (``begin_round``): the rows a round
      touches are that forward's <= chunk rows plus, at most, the last (W + block) rows of each of the mrr live
      requests (their decode windows / window tails). Everything else in the pool is retained radix prefix,
      reclaimable LRU. Outside a prefill forward the chunk rows are that cache's room -- the prefill peak and the
      retained prefixes share one block of rows. Boot 190b (W 2048, block 8, mrr 6, chunk 16384): 28721 rows,
      280 MiB at 10240 B/row.
    * legacy: ``max(n, 1 + (chunk + cap + block) x mrr)`` -- the chunk counted once PER running request (review
      26.10. RISK-1, written at mrr 1 where both forms agree: 6149 rows); at mrr 6 it is 110641 rows, 1081 MiB.

    The caller passes ``chunk`` = 0 where a single write can exceed one prefill forward (a HiCache draft-tier load
    writes a whole restored prefix in one call -- ``window_pool_chunk_margin``), so neither form is used there."""
    n = 1 + int((int(cap) + int(block)) * int(mrr) * float(factor))
    if int(chunk) > 0:
        if exact is None:
            exact = _window_pool_exact_on()
        if exact:
            n = max(n, window_pool_round_need(cap, block, mrr, chunk))
        else:
            n = max(n, 1 + (int(chunk) + int(cap) + int(block)) * int(mrr))
    return n


def window_pool_round_need(cap: int, block: int, mrr: int, chunk: int) -> int:
    """Rows ONE mapper round of the Form B window pool can need at once, +1 for the hole slot: one prefill
    forward's ``chunk`` rows and the (W + block) window rows of every one of ``mrr`` live requests. A pool of at
    least this many slots never reaches ``DraftKVSlotMapper._reclaim``'s exhaustion error and never reclaims a
    live window row (the reclaim takes retained, untouched rows first; ``selftest_round_capacity``)."""
    return 1 + int(chunk) + (int(cap) + int(block)) * int(mrr)


def window_pool_chunk_margin(server_args) -> Tuple[int, str]:
    """``(chunk, why)`` for ``solo_pool_draft_slots`` under ``--formhp`` (window pool): ``--chunked-prefill-size``,
    i.e. the rows of one prefill forward -- the largest single write besides a decode round. A HiCache draft tier
    (``--enable-hierarchical-cache`` and ``FLLIPER_PDFLIP_HICACHE_DRAFT_TIER`` not ``off``) loads a restored
    prefix's draft rows in ONE ``translate_write`` (cache_controller ``_draft_device_indices``), longer than any
    chunk; then the legacy per-request margin stays (exact=False). Rank-uniform: server args and env only.
    Returns ``(chunk, "exact" | "legacy: <reason>")``."""
    chunk = int(getattr(server_args, "chunked_prefill_size", 0) or 0)
    if chunk <= 0:
        return 0, "legacy: no chunked prefill"
    if not _window_pool_exact_on():
        return chunk, "legacy: FLLIPER_DFLASH_WINDOW_POOL_EXACT=0"
    if bool(getattr(server_args, "enable_hierarchical_cache", False)):
        try:
            from flliper.srt.mem_cache.hicache_storage import hicache_draft_tier_off

            tier_off = bool(hicache_draft_tier_off())
        except Exception:  # noqa: BLE001 -- module unavailable: assume the draft tier may load
            tier_off = False
        if not tier_off:
            return chunk, "legacy: HiCache draft tier on (a restore writes a whole prefix in one call)"
    return chunk, "exact"


def selftest_round_capacity(mapper: "DraftKVSlotMapper", cap: int, block: int, mrr: int, chunk: int) -> dict:
    """Boot self-test of the window pool's sizing ON THE REAL MAPPER (formhp-drafter-1029), before any request.

    Plays the worst round the sizing claims to hold: round 1 = a decode round that writes the (W + block) window
    rows of all ``mrr`` live requests (tail-marked, as the prefill marks a fresh request's window); round 2 = a
    prefill forward that writes ``chunk`` fresh rows. Passes when no reclaim fired (so no live window lost a row and
    the exhaustion error is out of reach) and every window row still translates to its own non-hole slot. The
    mapper is reset afterwards (the same reset ``flush_cache`` drives), so the pool enters service pristine.

    Uses the legacy (exact-count) bodies on any mode -- the sync-free mapper runs them inside ``_exact_section``,
    the same way a write past its free bound does. Returns a dict for the boot line; ``ok`` False names why."""
    windows = int(mrr) * (int(cap) + int(block))
    need = windows + int(chunk)
    out = {"ok": False, "rows_needed": need + 1, "slots": int(mapper.num_draft_slots), "reclaims": 0, "holes": -1,
           "why": ""}
    if need + 1 > int(mapper.num_draft_slots):
        out["why"] = f"pool {mapper.num_draft_slots} < need {need + 1}"
        return out
    if need > int(mapper.num_global_slots):
        out["ok"] = True
        out["why"] = f"skipped: global index space {mapper.num_global_slots} < {need} test rows"
        return out
    dev = mapper.map.device
    before = int(mapper.reclaim_events)
    before_slots = int(mapper.reclaimed_slots_total)

    def _write(g: torch.Tensor) -> torch.Tensor:
        if mapper.sync_free:
            return mapper._exact_section(mapper._translate_write_legacy, g, None)
        return mapper._translate_write_legacy(g, None)

    try:
        win = torch.arange(1, windows + 1, dtype=torch.int64, device=dev)
        mapper.begin_round()
        _write(win)
        mapper.mark_window_tail(win)
        mapper.begin_round()
        _write(torch.arange(windows + 1, need + 1, dtype=torch.int64, device=dev))
        d = mapper.map[win].to(torch.int64)
        holes = int((d <= 0).sum().item())
        distinct = int(torch.unique(d).numel())
        out["reclaims"] = int(mapper.reclaim_events) - before
        out["holes"] = holes
        out["ok"] = out["reclaims"] == 0 and holes == 0 and distinct == windows
        if not out["ok"]:
            out["why"] = f"reclaims {out['reclaims']}, window holes {holes}, distinct {distinct}/{windows}"
    except RuntimeError as e:  # the exhaustion error itself: the sizing is wrong
        out["why"] = f"raised: {e}"
    finally:
        mapper.reclaim_events = before
        mapper.reclaimed_slots_total = before_slots
        mapper._reset()
    return out


# Hole warning throttle. One hole READ is one prefix row of one draft window, so a draft-cold request (a prefix
# restored from L2/L3 without draft KV, ``PDFLIP DRAFT-COLD``) reads up to W rows PER ROUND: counting rows made the
# old "every 1000 rows" throttle fire on every round (formb22: 271 warning lines and 276032 rows
# in 15 s for ONE request). The throttle is now by time: the first hole is logged at once, later ones at most once
# per interval, carrying the rows and rounds accumulated since the last line. The interval is a start value
# (FLLIPER_DFLASH_HOLE_LOG_INTERVAL_S); the totals stay exact (``holes_read_total``).
HOLE_LOG_INTERVAL_ENV = "FLLIPER_DFLASH_HOLE_LOG_INTERVAL_S"
_DEFAULT_HOLE_LOG_INTERVAL_S = 10.0


def _hole_log_interval_s() -> float:
    raw = os.environ.get(HOLE_LOG_INTERVAL_ENV)
    if raw is None or not raw.strip():
        return _DEFAULT_HOLE_LOG_INTERVAL_S
    try:
        return max(0.0, float(raw))
    except ValueError:
        return _DEFAULT_HOLE_LOG_INTERVAL_S


def resolve_dflash_solo_pool_cap(server_args) -> Tuple[Optional[int], str]:
    """(ctx cap in tokens or None=disabled, human-readable source)."""
    raw = os.environ.get(SOLO_POOL_CAP_ENV)
    if raw is not None:
        val = raw.strip().lower()
        if val in ("off", "0", "false", "disable"):
            return None, f"{SOLO_POOL_CAP_ENV}={raw} (disabled)"
        try:
            cap = int(val)
        except ValueError:
            raise ValueError(
                f"{SOLO_POOL_CAP_ENV} must be 'off' or a positive integer; "
                f"got {raw!r}."
            )
        if cap < 1:
            raise ValueError(f"{SOLO_POOL_CAP_ENV} must be >= 1; got {cap}.")
        return cap, f"{SOLO_POOL_CAP_ENV}={cap} (explicit)"

    from flliper.srt.speculative.cross_algo_utils import CROSS_SHAPES_ATTR

    shapes = getattr(server_args, CROSS_SHAPES_ATTR, None)
    if shapes is None:
        return None, "not cross-algorithm (full-context DFLASH server)"
    force = shapes.get("force")
    gate = (shapes.get("ctx_gate") or {}).get("threshold")
    if force == "auto":
        if gate is None:
            return None, "force=auto with ctx gate off"
        return int(gate), f"force=auto ctx-gate threshold {int(gate)}"
    if force == "policy":
        table = shapes.get("policy_table") or []
        bounds: List[Optional[int]] = []
        for i, (_start, (fam, _val)) in enumerate(table):
            if fam != "dflash":
                continue
            end = table[i + 1][0] if i + 1 < len(table) else None
            if end is None:
                end = gate  # the gate still fences an unbounded stage
            elif gate is not None:
                end = min(int(end), int(gate))
            bounds.append(None if end is None else int(end))
        if not bounds:
            # No DFLASH stage at all: the rung never runs; a minimal pool
            # (cap 0 -> block-size head room only) suffices.
            return 0, "force=policy without a DFLASH stage"
        if any(b is None for b in bounds):
            return None, (
                "force=policy with an unbounded DFLASH stage (no next stage, "
                "ctx gate off)"
            )
        cap = max(bounds)
        return cap, f"force=policy DFLASH stage bound {cap}"
    return None, f"force={force!r} (DFLASH may serve any context)"


class DraftKVSlotMapper:
    """Global-KV-slot -> small-draft-pool-slot mapping (module docstring).

    THREADING: all translate/drain mutation happens on the worker thread;
    ``on_global_free``/``on_global_clear`` (scheduler thread, allocator
    listener) only enqueue under a lock.

    SYNC-FREE MODE (``sync_free=True``; the worker sets it only for the
    window pool under ``FLLIPER_DFLASH_WINDOW_POOL_SYNC_FREE=1``, default
    off). The legacy mapper reads the device on every call -- ``.item()``
    for the allocation count, boolean-mask indexing (an implicit nonzero),
    ``torch.unique`` and a scalar index_put -- and each of those makes the
    host wait for the stream to drain. On the DFLASH decode round the last
    of them sits AFTER the verify launch (the draft-KV append), so the host
    cannot run ahead of the verify and the overlap scheduler has nothing to
    overlap (census xsn421/422: dflash_solo_pool.py 253/271/294/300/309 on
    every round). In this mode the allocation count lives on the device
    (``_counters[0]``) and every translate/free is fixed-shape tensor math:
    the j-th allocating entry pops ``_free[count - n + j]`` exactly as the
    legacy pop does, frees push in the legacy (sorted, deduplicated) order,
    so the map, the reverse map and the free stack stay IDENTICAL to the
    legacy mapper's. What changes is only what the host knows: a lower
    bound on the free count (``_host_free_lb``), kept from non-blocking
    pinned snapshots minus the allocations issued since; a write whose size
    exceeds that bound -- a large prefill append, or a pool close to full --
    takes the legacy path with ONE exact read (and the legacy LRU reclaim /
    exhaustion error unchanged). Hole counts are summed on the device and
    reported from the snapshots, i.e. up to one snapshot late.

    STREAMS. Only the stream bound by ``bind_owner_stream`` (the worker's
    forward stream, bound at the start of every forward) takes the
    sync-free path. A call from any other stream (the HiCache load/write
    paths translate draft rows on their own streams) first orders itself
    after the owner's queued work, then runs the legacy body on an exact
    count and synchronizes its own stream before returning -- strictly more
    ordered than the legacy mapper ever was, and off the decode hot path.
    """

    def __init__(
        self,
        num_global_slots: int,
        num_draft_slots: int,
        ctx_cap: int,
        device,
        sync_free: bool = False,
    ):
        assert num_draft_slots >= 2, "need at least the hole slot + one slot"
        self.num_global_slots = int(num_global_slots)
        self.num_draft_slots = int(num_draft_slots)
        self.ctx_cap = int(ctx_cap)
        self.device = device
        # global slot -> draft slot; -1 unmapped. Global slot 0 is the
        # allocator's padded dummy slot and permanently maps to the hole.
        self.map = torch.full(
            (self.num_global_slots + 1,), -1, dtype=torch.int32, device=device
        )
        self.map[0] = 0
        # Free stack of draft slots 1..S-1 (slot 0 = hole, never allocated).
        self._free = torch.arange(
            1, self.num_draft_slots, dtype=torch.int32, device=device
        )
        self._free_count = self.num_draft_slots - 1
        # Reverse map + last-use round per draft slot (LRU reclaim).
        self._slot_global = torch.full(
            (self.num_draft_slots,), -1, dtype=torch.int64, device=device
        )
        self._slot_epoch = torch.zeros(
            (self.num_draft_slots,), dtype=torch.int64, device=device
        )
        self._epoch = 1
        # formhp-drafter-1029: the epoch of the last decode round (begin_decode_round); 0 = none yet.
        self._decode_epoch = 0
        # FLLIPER_DFLASH_WINDOW_POOL_EXACT: the reclaim takes retained rows before live ones (and never more than the
        # retained rows on top of the shortfall). Read once per mapper; off = the reclaim below verbatim.
        self._live_first = _window_pool_exact_on()
        # 27b-ddeath-1023: window-tail marks (the next decode window of a
        # prefilled request); the reclaim takes marked slots LAST. Set by the
        # window-pool prefill, cleared by the decode prep and on allocation.
        self._slot_tail = torch.zeros(
            (self.num_draft_slots,), dtype=torch.bool, device=device
        )
        # Cross-thread free queue (allocator listener -> worker drain).
        self._pending_lock = threading.Lock()
        self._pending_free: List[torch.Tensor] = []
        self._pending_clear = False
        # Observability.
        self.holes_read_total = 0
        self.reclaim_events = 0
        self.reclaimed_slots_total = 0
        # Hole-warning throttle state (``_log_holes``): time of the last line, rows and rounds since it.
        self._holes_last_log_t: Optional[float] = None
        self._holes_unlogged_rows = 0
        self._holes_unlogged_rounds = 0
        # Draft rows carried across radix dedup (on_global_alias); device.
        self._alias_carried = torch.zeros(1, dtype=torch.int64, device=device)
        # Sync-free mode (class docstring). Off: nothing below is allocated
        # and every method runs its legacy body unchanged.
        self.sync_free = bool(sync_free)
        # formhp-dbuild-1028 (FLLIPER_FORMHP_DBUILD_LEAN, default on): the per-round draft prep (window-tail clear, row
        # rebuild, padded translate) with fewer small torch calls -- a cached index ramp instead of a fresh arange, in-place
        # masks on tensors the call itself created, index_select/index_copy_ on the row block instead of a 2-D advanced
        # read + write. Bit-identical outputs and mapper state (test_formhp_dbuild_lean_1028.py); off = the bodies below verbatim.
        self._lean = _dbuild_lean()
        self._ramp: Optional[torch.Tensor] = None
        self._in_exact = False
        if self.sync_free:
            self._init_sync_free_state()

    # -- sync-free state -------------------------------------------------
    def _init_sync_free_state(self) -> None:
        S = self.num_draft_slots
        dev = self.map.device
        # Free stack with ONE extra cell at index S-1: the dump target of
        # the masked scatters (the stack itself never holds more than S-1
        # entries, so indices 0..S-2 are the only ones ever popped).
        self._dump_pos = S - 1
        self._free = torch.zeros(S, dtype=torch.int32, device=dev)
        # [0] = free count (authoritative in sync-free mode), [1] = holes read.
        self._counters = torch.zeros(2, dtype=torch.int64, device=dev)
        self._alloc_ub_total = 0
        self._holes_dev_seen = 0
        self._owner_stream = None
        self._snap_inflight = False
        self._snap_alloc_ub = 0
        self._snap_host = None
        self._snap_event = None
        self._fill_sync_free_device_state(fold_holes=False)
        if dev.type == "cuda":
            self._stream_mode = "cuda"
            try:
                self._snap_host = torch.zeros(2, dtype=torch.int64, pin_memory=True)
                self._snap_event = torch.cuda.Event()
            except Exception as e:  # noqa: BLE001 -- degrade to exact reads
                logger.warning(
                    "DFLASH window pool (sync-free): no pinned snapshot (%s); "
                    "the free-count bound is refreshed by exact reads only.",
                    e,
                )
                self._snap_host = None
                self._snap_event = None
        elif dev.type == "meta":
            # Shape-only device (tests): no data, nothing to snapshot.
            self._stream_mode = "off"
        else:
            # CPU: every op is synchronous, so a read IS the snapshot.
            self._stream_mode = "immediate"

    def _fill_sync_free_device_state(self, fold_holes: bool) -> None:
        """(Re)build the device stack and counters from HOST constants only.

        Never from device bytes the mapper held before: a phase release of an
        un-backed memory-saver region can hand them back arbitrary, and the
        legacy ``_reset`` never read them either (it allocates a fresh
        arange). The device hole counter restarts at zero; on a CPU mapper its
        unharvested part is folded in first (a free read), on CUDA at most one
        snapshot's worth of hole COUNTS is dropped -- observability only."""
        S = self.num_draft_slots
        dev = self._free.device
        if fold_holes and dev.type == "cpu":
            self._note_holes(int(self._counters[1]))
        self._free[: S - 1].copy_(torch.arange(1, S, dtype=torch.int32, device=dev))
        self._free[S - 1 :].zero_()
        self._counters[0].fill_(S - 1)
        self._counters[1].zero_()
        self._holes_dev_seen = 0
        self._host_free_lb = S - 1
        # A snapshot in flight predates this; the next one is queued on the
        # same (owner) stream behind it, so dropping its bookkeeping is safe.
        self._snap_inflight = False

    def _reset_sync_free_state(self) -> None:
        self._fill_sync_free_device_state(fold_holes=True)

    def bind_owner_stream(self) -> None:
        """Make the CURRENT stream the one that takes the sync-free path.

        Called by the worker at the start of every forward. Rebinding to a
        different stream orders the new stream after the old one's queued
        work first -- including an in-flight snapshot copy, so the next copy
        into the same pinned page still lands after it -- and drops that
        snapshot's bookkeeping."""
        if not self.sync_free or self._stream_mode != "cuda":
            return
        # formhp-pdconc1b-ts-1029: the owner stream is the DECODE's; a rebind from the prefill side thread would order the decode
        # behind the side stream (wait_stream both ways) -- the draft KV of a side read goes through the SideRead mailbox on the
        # scheduler thread. Named refusal there; one global read otherwise.
        from flliper.srt.formhp_pdconc_tsafe import assert_not_side

        assert_not_side("the draft window mapper's owner-stream bind (DFlash forward)")
        cur = torch.cuda.current_stream(self.map.device)
        owner = self._owner_stream
        if owner is None:
            self._owner_stream = cur
            return
        if cur == owner:
            return
        cur.wait_stream(owner)
        self._snap_inflight = False
        self._owner_stream = cur

    def _on_owner_stream(self) -> bool:
        if self._stream_mode != "cuda":
            return True
        owner = self._owner_stream
        if owner is None:
            return False
        cur = torch.cuda.current_stream(self.map.device)
        if cur == owner:
            return True
        # formhp-cxxloop-1029: the C++ round engine records the stretch on a private capture stream that stands in for the
        # owner (the program is replayed on the owner stream). Without this the recording took the foreign-stream exact section
        # (a host read) inside the capture -- formb193b: cudaErrorStreamCaptureInvalidated, the key dead.
        return _rec_stands_for(cur, owner)

    @property
    def pad_sink_slot(self) -> int:
        """formhp-padsink-1102: the first physical row of the draft pool BEYOND the mapper's range [0, num_draft_slots): the pool
        is built with ``size = num_draft_slots`` and holds ``size + page_size`` rows, so this row always exists, is never handed out by
        the mapper (``translate_write``) and never appears in a window (``translate_read``): a write sink for padded graph rows."""
        return int(self.num_draft_slots)

    def _note_holes(self, dev_total: int) -> None:
        delta = int(dev_total) - self._holes_dev_seen
        if delta <= 0:
            return
        self._holes_dev_seen = int(dev_total)
        self.holes_read_total += delta
        self._log_holes(delta, " [sync-free mapper: counted on the device, reported up to one snapshot late]")

    def _log_holes(self, rows: int, note: str = "") -> None:
        """Count ``rows`` hole reads of ONE round and warn at most once per interval (see ``HOLE_LOG_INTERVAL_ENV``)."""
        self._holes_unlogged_rows += int(rows)
        self._holes_unlogged_rounds += 1
        now = time.monotonic()
        last = self._holes_last_log_t
        if last is not None and now - last < _hole_log_interval_s():
            return
        self._holes_last_log_t = now
        logger.warning(
            "DFLASH small solo pool: %d unmapped prefix slots read since the last line (%d translate call(s), "
            "total %d) -- zero-KV holes. Expected for a draft-cold request (prefix restored from L2/L3 "
            "without draft KV: see 'PDFLIP DRAFT-COLD'); a hole count with no such request is a radix prefix "
            "whose draft KV was reclaimed (see 'LRU reclaim'; raise %s). Accept degrades only until the "
            "window holds real rows.%s",
            self._holes_unlogged_rows,
            self._holes_unlogged_rounds,
            self.holes_read_total,
            SOLO_POOL_FACTOR_ENV,
            note,
        )
        self._holes_unlogged_rows = 0
        self._holes_unlogged_rounds = 0

    def _poll_snapshot(self) -> None:
        """Refresh the host's free-count lower bound WITHOUT waiting.

        CUDA: harvest a completed pinned copy (``Event.query``, never a
        synchronize) and queue the next one behind the work issued so far.
        The bound is the snapshot minus every allocation upper bound issued
        after the snapshot was queued; frees issued since only make the truth
        larger, so the bound can lag but never overshoot."""
        mode = self._stream_mode
        if mode == "off":
            return
        _rec_forbid("the draft-window mapper's snapshot poll")  # formhp-cxxloop-1029
        if mode == "immediate":
            vals = self._counters.tolist()
            self._host_free_lb = int(vals[0])
            self._note_holes(int(vals[1]))
            return
        if self._snap_host is None or not self._on_owner_stream():
            return
        if self._snap_inflight:
            if not self._snap_event.query():
                return
            self._host_free_lb = int(self._snap_host[0]) - (
                self._alloc_ub_total - self._snap_alloc_ub
            )
            self._note_holes(int(self._snap_host[1]))
            self._snap_inflight = False
        self._snap_host.copy_(self._counters, non_blocking=True)
        self._snap_event.record()
        self._snap_alloc_ub = self._alloc_ub_total
        self._snap_inflight = True

    def _exact_section(self, body, *args, **kwargs):
        """Run a LEGACY body on an exact host free count (sync-free mode).

        One device read for the count; the legacy body then mutates the
        host count as it always did, and the result is written back to the
        device counter. Off the owner stream, the read is first ordered
        after the owner's queued mapper work and the call ends with a
        synchronize of its own stream, so the owner's next op (issued later
        by the host) can never overtake it."""
        _rec_forbid("the draft-window mapper's exact section (a host read + synchronize)")  # formhp-cxxloop-1029
        cuda = self._stream_mode == "cuda"
        foreign = cuda and not self._on_owner_stream()
        cur = torch.cuda.current_stream(self.map.device) if cuda else None
        if foreign and self._owner_stream is not None:
            cur.wait_stream(self._owner_stream)
        self._free_count = int(self._counters[0].item())
        self._in_exact = True
        try:
            return body(*args, **kwargs)
        finally:
            self._in_exact = False
            self._counters[0].fill_(self._free_count)
            if foreign:
                cur.synchronize()
            self._host_free_lb = self._free_count
            # A snapshot queued before this call predates its writes. Its copy
            # is behind the read above (owner stream, or ordered by the wait),
            # so the next copy into the pinned page lands after it.
            self._snap_inflight = False

    # -- allocator listener side (scheduler thread; enqueue only) --------
    def on_global_free(self, free_index: torch.Tensor) -> None:
        if free_index is None or free_index.numel() == 0:
            return
        with self._pending_lock:
            # Clone: the allocator may go on to cat/mutate its tensors.
            self._pending_free.append(free_index.detach().clone())

    def on_global_alias(self, src: torch.Tensor, dst: torch.Tensor) -> None:
        """Radix dedup (allocator alias listener, scheduler thread; enqueue
        only): the tree keeps its slots ``dst`` and is about to free the
        request's fresh duplicates ``src``. Queued IN ORDER with the frees,
        so the drain carries the draft rows ``src`` holds over to ``dst``
        before the free of ``src`` is applied (FLLIPER_DFLASH_WINDOW_POOL_
        DEDUP_CARRY). Never registered without the switch."""
        if src is None or dst is None or src.numel() == 0:
            return
        if src.numel() != dst.numel():
            return  # not an element-wise pairing; the free stays as it was
        with self._pending_lock:
            self._pending_free.append(
                ("alias", src.detach().clone(), dst.detach().clone())
            )

    def on_global_clear(self) -> None:
        with self._pending_lock:
            self._pending_free.clear()
            self._pending_clear = True

    # -- worker-thread side ----------------------------------------------
    def begin_round(self) -> None:
        self._epoch += 1

    def begin_decode_round(self) -> None:
        """``begin_round`` for a DECODE round's draft prep (formhp-drafter-1029). Records the round's epoch: every row
        that round reads (the running requests' windows) or writes (their verify blocks, the draft-KV append) carries
        it, so until the next decode round those rows ARE the live decode windows -- the reclaim takes them after
        every retained row (``_reclaim``, exact mode). A prefill forward stays a plain ``begin_round``."""
        self._epoch += 1
        self._decode_epoch = self._epoch

    # -- window-tail marks (27b-ddeath-1023) -------------------------------
    def _ramp_view(self, n: int, device) -> torch.Tensor:
        """formhp-dbuild-1028: ``torch.arange(n, int64)`` on *device* as a view of a cached ramp (grown, never shrunk;
        read-only for every caller). Under a CUDA graph capture a fresh arange, as before (no allocation into the pool)."""
        r = self._ramp
        if r is None or int(r.shape[0]) < n or r.device != torch.device(device):
            if torch.device(device).type == "cuda" and torch.cuda.is_current_stream_capturing():
                return torch.arange(n, device=device, dtype=torch.int64)
            cap = max(int(n), 4096, 2 * (int(r.shape[0]) if r is not None and r.device == torch.device(device) else 0))
            r = torch.arange(cap, device=device, dtype=torch.int64)
            self._ramp = r
        return r[:n]

    def _tail_slots(self, global_locs: torch.Tensor):
        g = global_locs.to(device=self.map.device, dtype=torch.int64).reshape(-1)
        ok = (g >= 0) & (g <= self.num_global_slots)
        if self._lean:
            # formhp-dbuild-1028: an out-of-range entry only needs a SAFE index (its result is masked by ``live``, which
            # includes ``ok``), so clamp instead of where + zeros; ``d`` is this call's own tensor -> mask in place.
            d = self.map[g.clamp(0, self.num_global_slots)].to(torch.int64)
            live = ok & (d > 0)
            return d.mul_(live), live
        g = torch.where(ok, g, torch.zeros_like(g))
        d = self.map[g].to(torch.int64)
        live = ok & (d > 0)
        return torch.where(live, d, torch.zeros_like(d)), live

    def mark_window_tail(self, global_locs: torch.Tensor) -> None:
        """Mark the mapped draft slots of *global_locs* as a live request's
        window tail (reclaimed last). Fixed-shape, no host read; unmapped
        globals mark nothing (the hole slot is reset after the scatter)."""
        self._drain_pending()
        if global_locs.numel() == 0:
            return
        d, live = self._tail_slots(global_locs)
        self._slot_tail.index_put_((d,), live)
        self._slot_tail[0] = False

    def unmark_window_tail(self, global_locs: torch.Tensor) -> None:
        self._drain_pending()
        if global_locs.numel() == 0:
            return
        d, _ = self._tail_slots(global_locs)
        self._slot_tail.index_fill_(0, d, False)

    def clear_window_tail(self) -> None:
        # Global clear: reset paths only. A decode prep must use
        # clear_window_tail_for / clear_window_tail_for_rows (review RISK
        # 27b-ddeath2-1023: the global form also drops the marks of requests
        # that are prefilled but not yet in a decode batch).
        self._slot_tail.zero_()

    def clear_window_tail_for(self, global_locs: torch.Tensor) -> None:
        """Per-request clear: drop the tail marks of the mapped draft slots of
        *global_locs* (the window rows of the requests in the current decode
        batch); marks of every other request survive. Device ops only."""
        self.unmark_window_tail(global_locs)

    def clear_window_tail_for_rows(
        self,
        target_req_to_token: torch.Tensor,
        req_pool_indices: torch.Tensor,
        start: torch.Tensor,
        lengths: torch.Tensor,
        max_len: int,
        lookback: int = 0,
    ) -> None:
        """Per-request clear for the decode prep: rows
        ``[start[b] - lookback, start[b] + lengths[b])`` (lower end clamped at
        0) of target req_to_token row ``req_pool_indices[b]``, padded to the
        host bound *max_len* + *lookback*. *lookback* (the window size) also
        drops the stale marks of rows that slid out of the window since the
        prefill marked them. No host read; padding columns clear nothing."""
        bs = int(req_pool_indices.shape[0])
        if bs == 0 or max_len <= 0:
            return
        if lookback > 0:
            start = start.to(torch.int64)
            lo = (start - lookback).clamp_(min=0)
            lengths = lengths.to(torch.int64) + (start - lo)
            start = lo
            max_len = max_len + int(lookback)
        device = target_req_to_token.device
        rows = req_pool_indices.to(device=device, dtype=torch.int64).unsqueeze(1)
        if self._lean:
            # formhp-dbuild-1028: the same rows, cached ramp + in-place masks on this call's own tensors
            offsets = self._ramp_view(max_len, device).unsqueeze(0)
            mask = offsets < lengths.to(device=device, dtype=torch.int64).unsqueeze(1)
            off = ~mask
            pos = (start.to(device=device, dtype=torch.int64).unsqueeze(1) + offsets).masked_fill_(off, 0)
            g = target_req_to_token[rows, pos]
            g = g.to(torch.int64) if g.dtype != torch.int64 else g
            self.unmark_window_tail(g.masked_fill_(off, 0))
            return
        offsets = torch.arange(max_len, device=device, dtype=torch.int64).unsqueeze(0)
        mask = offsets < lengths.to(device=device, dtype=torch.int64).unsqueeze(1)
        pos = (start.to(device=device, dtype=torch.int64).unsqueeze(1) + offsets)
        pos = pos.masked_fill(~mask, 0)
        g = target_req_to_token[rows, pos].to(torch.int64)
        g = torch.where(mask, g, torch.zeros_like(g))
        self.unmark_window_tail(g)

    def _drain_pending(self) -> None:
        # formhp-cxxloop-1029: the Python mapper bodies (all of them start here) bake host state -- the epoch, the drained frees,
        # the free bound -- into a recording; inside one only the native round-tail launches (epoch word) are legal
        _rec_forbid("the draft-window mapper's Python body (drain)")
        with self._pending_lock:
            pending = self._pending_free
            clear = self._pending_clear
            self._pending_free = []
            self._pending_clear = False
        if clear:
            self._reset()
            return
        for idx in pending:
            if isinstance(idx, tuple):
                self._apply_alias(idx[1], idx[2])
            else:
                self._apply_free(idx)

    def _apply_alias(self, src: torch.Tensor, dst: torch.Tensor) -> None:
        """Move the draft slot of each fresh ``src`` to its kept ``dst`` when
        ``dst`` has none: map[dst] := map[src], map[src] := -1, reverse map
        follows. Where ``dst`` already has a row (or ``src`` has none) nothing
        moves and the following free of ``src`` recycles as before. Fixed-shape
        device math, no host read (safe on the sync-free hot path); the free
        count is untouched (a slot changes owner, none is allocated)."""
        dev = self.map.device
        s = src.to(device=dev, dtype=torch.int64).reshape(-1)
        d = dst.to(device=dev, dtype=torch.int64).reshape(-1)
        ok = (s > 0) & (s <= self.num_global_slots) & (d > 0) & (d <= self.num_global_slots)
        zero = torch.zeros_like(s)
        s_safe = torch.where(ok, s, zero)
        d_safe = torch.where(ok, d, zero)
        ms = self.map[s_safe].to(torch.int64)
        md = self.map[d_safe].to(torch.int64)
        take = ok & (ms > 0) & (md < 0)
        # Non-taking entries write harmless constants: map[0] := 0 (always 0)
        # and the hole slot's reverse entry := -1 (always -1).
        self.map.index_put_(
            (torch.where(take, d_safe, zero),),
            torch.where(take, ms, zero).to(self.map.dtype),
        )
        self.map.index_put_(
            (torch.where(take, s_safe, zero),),
            torch.where(take, torch.full_like(ms, -1), zero).to(self.map.dtype),
        )
        self._slot_global.index_put_(
            (torch.where(take, ms, zero),),
            torch.where(take, d_safe, torch.full_like(d_safe, -1)),
        )
        # Observability without a host read: summed on the device, read by
        # stats() (a diagnostic sync, never on the decode path).
        self._alias_carried.add_(take.sum())

    def _reset(self) -> None:
        self.map.fill_(-1)
        self.map[0] = 0
        if self.sync_free:
            # Same state, in place (the stack keeps its dump cell).
            self._reset_sync_free_state()
        else:
            self._free = torch.arange(
                1, self.num_draft_slots, dtype=torch.int32, device=self.device
            )
        self._free_count = self.num_draft_slots - 1
        self._slot_global.fill_(-1)
        self._slot_epoch.zero_()
        self._slot_tail.zero_()

    def _apply_free(self, free_index: torch.Tensor) -> None:
        if self.sync_free and not self._in_exact and self._on_owner_stream():
            self._apply_free_sync_free(free_index)
            return
        self._apply_free_legacy(free_index)

    def _apply_free_sync_free(self, free_index: torch.Tensor) -> None:
        """``_apply_free`` without a host read: the same pushes, in the same
        (sorted, first-occurrence) order, as fixed-shape masked scatters."""
        if free_index.device != self.map.device:
            free_index = free_index.to(self.map.device)
        idx = free_index.to(torch.int64).reshape(-1)
        if idx.numel() == 0:
            return
        s, _ = torch.sort(idx)
        first = torch.ones_like(s, dtype=torch.bool)
        if s.numel() > 1:
            first[1:] = s[1:] != s[:-1]
        in_range = (s >= 0) & (s <= self.num_global_slots)
        zero = torch.zeros_like(s)
        s_safe = torch.where(in_range, s, zero)
        d = self.map[s_safe]
        live = (d > 0) & first & in_range  # never the hole slot
        live64 = live.to(torch.int64)
        rank = torch.cumsum(live64, 0) - 1
        n = live64.sum()
        # Non-live entries write harmless constants: the stack's dump cell,
        # map[0] (always 0) and the hole slot's reverse entry (always -1).
        pos = torch.where(
            live, self._counters[0] + rank, torch.full_like(s, self._dump_pos)
        )
        self._free.index_put_((pos,), torch.where(live, d, torch.zeros_like(d)))
        self.map.index_put_(
            (torch.where(live, s_safe, zero),),
            torch.where(live, torch.full_like(d, -1), torch.zeros_like(d)),
        )
        self._slot_global.index_put_(
            (torch.where(live, d.to(torch.int64), zero),), torch.full_like(s, -1)
        )
        self._counters[0].add_(n)

    def _apply_free_legacy(self, free_index: torch.Tensor) -> None:
        if free_index.device != self.map.device:
            free_index = free_index.to(self.map.device)
        # Dedupe defensively: a duplicated index would push the same draft
        # slot onto the free stack twice (double-alloc corruption later).
        free_index = torch.unique(free_index.to(torch.int64))
        in_range = (free_index >= 0) & (free_index <= self.num_global_slots)
        if not bool(in_range.all()):
            free_index = free_index[in_range]
            if free_index.numel() == 0:
                return
        d = self.map[free_index]
        live = d > 0  # never the hole slot
        n = int(live.sum().item())
        if n == 0:
            return
        slots = d[live]
        self.map[free_index[live]] = -1
        self._slot_global[slots.to(torch.int64)] = -1
        self._free[self._free_count : self._free_count + n] = slots
        self._free_count += n

    def translate_read(self, global_locs: torch.Tensor) -> torch.Tensor:
        """Draft slots for *global_locs*; unmapped -> hole slot 0 (counted)."""
        if self.sync_free and not self._in_exact:
            if self._on_owner_stream():
                return self._translate_read_sync_free(global_locs)
            return self._exact_section(self._translate_read_legacy, global_locs)
        return self._translate_read_legacy(global_locs)

    def _translate_read_sync_free(self, global_locs: torch.Tensor) -> torch.Tensor:
        self._drain_pending()
        if global_locs.numel() == 0:
            return global_locs.to(torch.int64)
        g = global_locs.to(torch.int64)
        d = self.map[g].to(torch.int64)
        holes = d < 0
        self._counters[1].add_(holes.sum())
        d = torch.where(holes, torch.zeros_like(d), d)
        self._slot_epoch.index_fill_(0, d.reshape(-1), self._epoch)
        self._poll_snapshot()
        return d

    def translate_read_rows(
        self, global_2d: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """``translate_read`` over a PADDED block, without compacting it.

        ``mask`` (bool, same shape) marks the real entries. Masked entries get
        exactly what ``translate_read`` of the compacted entries would give
        (unmapped -> hole slot 0, counted); unmasked ones get 0 and are not
        counted. Sync-free mode, owner stream only -- the legacy mapper
        compacts with a boolean index instead (an implicit nonzero)."""
        if not self.sync_free or not self._on_owner_stream():
            raise RuntimeError(
                "translate_read_rows is the sync-free window-pool path: it "
                "needs sync_free=True and the owner stream "
                "(bind_owner_stream() at the start of the forward)."
            )
        self._drain_pending()
        if global_2d.numel() == 0:
            return global_2d.to(torch.int64)
        g = global_2d.to(torch.int64)
        d = self.map[g].to(torch.int64)
        m = mask.to(device=d.device, dtype=torch.bool)
        holes = (d < 0) & m
        self._counters[1].add_(holes.sum())
        if self._lean:
            # formhp-dbuild-1028: d is this call's own tensor; keep d where (m and d >= 0), else 0 -- in place
            d = d.clamp_(min=0).mul_(m)
        else:
            d = torch.where(m & (d >= 0), d, torch.zeros_like(d))
        self._slot_epoch.index_fill_(0, d.reshape(-1), self._epoch)
        self._poll_snapshot()
        return d

    def _translate_read_legacy(self, global_locs: torch.Tensor) -> torch.Tensor:
        self._drain_pending()
        if global_locs.numel() == 0:
            return global_locs.to(torch.int64)
        g = global_locs.to(torch.int64)
        d = self.map[g].to(torch.int64)
        holes = d < 0
        num_holes = int(holes.sum().item())
        if num_holes:
            self.holes_read_total += num_holes
            self._log_holes(num_holes)
            d = torch.where(holes, torch.zeros_like(d), d)
        self._slot_epoch[d] = self._epoch
        return d

    def translate_write(
        self,
        global_locs: torch.Tensor,
        valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Draft slots for a WRITE at *global_locs*, allocating unmapped
        entries. ``valid`` (bool, same shape flat): rows outside the mask
        (e.g. beyond a request's commit length, or gated requests) get the
        hole slot and allocate nothing -- prefix-valid writers never touch
        those rows."""
        if self.sync_free and not self._in_exact:
            if self._on_owner_stream():
                return self._translate_write_sync_free(global_locs, valid)
            return self._exact_section(
                self._translate_write_legacy, global_locs, valid
            )
        return self._translate_write_legacy(global_locs, valid)

    def _translate_write_sync_free(
        self,
        global_locs: torch.Tensor,
        valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """The allocation as fixed-shape device math (class docstring).

        Needs the host to KNOW the pop cannot underflow: the entries that can
        allocate are at most ``numel`` (a host fact), so the fast path runs
        only while that fits under the snapshot bound; otherwise the legacy
        body runs on one exact read, reclaim and exhaustion error included."""
        self._drain_pending()
        if global_locs.numel() == 0:
            return global_locs.to(torch.int64)
        n_max = int(global_locs.numel())
        if n_max > self._host_free_lb:
            self._poll_snapshot()
            if n_max > self._host_free_lb:
                return self._exact_section(
                    self._translate_write_legacy, global_locs, valid
                )
        g = global_locs.to(torch.int64).reshape(-1)
        if valid is None:
            valid_mask = torch.ones_like(g, dtype=torch.bool)
        else:
            valid_mask = valid.reshape(-1).to(device=g.device, dtype=torch.bool)
        cur = self.map[g]
        need = (cur < 0) & valid_mask
        need64 = need.to(torch.int64)
        rank = torch.cumsum(need64, 0) - 1
        n = need64.sum()
        # Legacy pop: the j-th allocating entry takes _free[count - n + j].
        pos = (self._counters[0] - n + rank).clamp_(min=0)
        new_slots = self._free[pos]
        zero = torch.zeros_like(g)
        # Non-allocating entries write map[0] := 0 and the hole slot's
        # reverse entry := -1, both of which already hold those values.
        self.map.index_put_(
            (torch.where(need, g, zero),),
            torch.where(need, new_slots, torch.zeros_like(new_slots)),
        )
        self._slot_global.index_put_(
            (torch.where(need, new_slots.to(torch.int64), zero),),
            torch.where(need, g, torch.full_like(g, -1)),
        )
        self._slot_tail.index_fill_(
            0, torch.where(need, new_slots.to(torch.int64), zero), False
        )
        self._counters[0].sub_(n)
        cur = self.map[g]
        d = torch.where(valid_mask & (cur >= 0), cur.to(torch.int64), zero)
        self._slot_epoch.index_fill_(0, d, self._epoch)
        self._alloc_ub_total += n_max
        self._host_free_lb -= n_max
        self._poll_snapshot()
        return d.view(global_locs.shape)

    def _translate_write_legacy(
        self,
        global_locs: torch.Tensor,
        valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self._drain_pending()
        if global_locs.numel() == 0:
            return global_locs.to(torch.int64)
        g = global_locs.to(torch.int64).reshape(-1)
        if valid is None:
            valid_mask = torch.ones_like(g, dtype=torch.bool)
        else:
            valid_mask = valid.reshape(-1).to(device=g.device, dtype=torch.bool)
        cur = self.map[g]
        need = (cur < 0) & valid_mask
        n = int(need.sum().item())
        if n:
            if n > self._free_count:
                self._reclaim(n - self._free_count)
            new_slots = self._free[self._free_count - n : self._free_count]
            self._free_count -= n
            fresh_g = g[need]
            self.map[fresh_g] = new_slots
            self._slot_global[new_slots.to(torch.int64)] = fresh_g
            self._slot_tail[new_slots.to(torch.int64)] = False
            cur = self.map[g]
        d = torch.where(
            valid_mask & (cur >= 0),
            cur.to(torch.int64),
            torch.zeros_like(g),
        )
        self._slot_epoch[d] = self._epoch
        return d.view(global_locs.shape)

    def _reclaim(self, shortfall: int) -> None:
        """LRU sweep: free the oldest mapped slots not touched this round."""
        target = max(int(shortfall), self.num_draft_slots // 8)
        mapped = self._slot_global >= 0
        mapped[0] = False
        untouched = self._slot_epoch < self._epoch
        cand = (mapped & untouched).nonzero(as_tuple=False).flatten()
        if int(cand.numel()) < shortfall:
            raise RuntimeError(
                "DFLASH small solo pool exhausted: need "
                f"{shortfall} more draft slots but only {int(cand.numel())} "
                f"reclaimable of {self.num_draft_slots} total "
                f"(ctx cap {self.ctx_cap}). The live sub-threshold working "
                "set exceeds the sizing model -- raise "
                f"{SOLO_POOL_FACTOR_ENV} (safety factor) or override "
                f"{SOLO_POOL_CAP_ENV}."
            )
        take = min(int(cand.numel()), target)
        # 27b-ddeath-1023 review: order by (window tail, epoch). Rows of one
        # prefill forward share an epoch, so epoch alone breaks ties
        # arbitrarily and could hole the next decode window of an earlier
        # request of a burst; marked window-tail slots go LAST.
        key = self._slot_epoch[cand] + self._slot_tail[cand].to(torch.int64) * (
            1 << 40
        )
        if self._live_first and self._decode_epoch > 0:
            # formhp-drafter-1029 (exact window pool): the decode windows lose their tail marks in the draft prep and
            # keep only their epoch, so a prefill forward's retained rows (a later epoch) used to outlive the running
            # requests' windows (an earlier one) -- two prefill forwards between decode rounds holed live windows.
            # Rows of the last decode round's epoch are those windows: they go after every retained row, before the
            # marked tails. And the batch sweep (S // 8) stops at the retained rows: past the shortfall it never
            # takes a live one. With the exact size the retained rows always cover the shortfall
            # (selftest_round_capacity), so a live window loses no row.
            live = (self._slot_epoch[cand] == self._decode_epoch).to(torch.int64)
            key = key + live * (1 << 41) + self._slot_tail[cand].to(torch.int64) * (1 << 41)
            retained = int(((live == 0) & (~self._slot_tail[cand])).sum().item())
            take = min(int(cand.numel()), max(int(shortfall), min(target, retained)))
        order = torch.argsort(key)
        victims = cand[order[:take]]
        self.reclaim_events += 1
        self.reclaimed_slots_total += take
        # sweep: this call is unconditional (no debug/trace gate) and
        # sits on the decode-time draft-slot allocation path
        # (`translate_write` -> `_reclaim`), so it runs under real load, not
        # only when a human opted into extra tracing. The previous line read
        # `self._slot_epoch[victims].max().item()` -- an `.item()` inside a
        # log argument is exactly the shape: a D2H copy + stream sync
        # whose only purpose is a diagnostic string. `victims` are drawn
        # from the ASCENDING argsort's low end (the oldest, untouched
        # entries), so their epoch is bounded above by `self._epoch` (the
        # current round, already a plain host int -- see `self._epoch += 1`
        # a few lines above the caller) by construction: nothing here can be
        # "younger" than the round being evicted at. Reporting `self._epoch`
        # instead of the exact per-victim max is a tight, zero-cost stand-in
        # -- "reclaimed at round X" rather than "victims' newest round was
        # X" -- without ever reading `_slot_epoch`'s device values.
        logger.warning(
            "DFLASH small solo pool: LRU reclaim of %d draft slots "
            "(event #%d, at round %d; radix prefixes untouched since before "
            "this round lose their draft KV -- accept rate degrades on "
            "their next hit).",
            take,
            self.reclaim_events,
            self._epoch,
        )
        self.map[self._slot_global[victims]] = -1
        self._slot_global[victims] = -1
        self._free[self._free_count : self._free_count + take] = victims.to(
            torch.int32
        )
        self._free_count += take

    def reclaim_retained(self, upto: int) -> int:
        """§28 (230dk bs6: the exact free count 184-498 slots at the RUN start against need 288 -> 1.4 mapper pauses / s inside the RUNs and
        RUN ends "why=mapper"): free up to ``upto`` RETAINED slots -- mapped, untouched this round, not a window tail, not a row of the last
        decode round's epoch (the running requests' windows) -- oldest first. Never raises, never takes a live row: a retained row is a
        radix prefix's draft KV, its next hit reads zero-KV holes until the window holds real rows (counted in ``holes_read_total``).
        Call inside ``_exact_section`` (it mutates the host free count like ``_reclaim``). Returns the slots freed."""
        upto = int(upto)
        if upto <= 0:
            return 0
        mapped = self._slot_global >= 0
        mapped[0] = False
        sel = mapped & (self._slot_epoch < self._epoch) & (~self._slot_tail)
        if int(self._decode_epoch) > 0:
            sel = sel & (self._slot_epoch != int(self._decode_epoch))
        cand = sel.nonzero(as_tuple=False).flatten()
        n = int(cand.numel())
        if n <= 0:
            return 0
        take = min(n, upto)
        victims = cand[torch.argsort(self._slot_epoch[cand])[:take]]
        self.map[self._slot_global[victims]] = -1
        self._slot_global[victims] = -1
        self._free[self._free_count : self._free_count + take] = victims.to(torch.int32)
        self._free_count += take
        self.retained_reclaimed_total = int(getattr(self, "retained_reclaimed_total", 0)) + take
        return take

    def stats(self) -> dict:
        free = self._free_count
        if self.sync_free:
            # The device counter is authoritative in sync-free mode; this is a
            # diagnostic read (a sync), never on the decode hot path.
            if (
                self._stream_mode == "cuda"
                and self._owner_stream is not None
                and not self._on_owner_stream()
            ):
                torch.cuda.current_stream(self.map.device).wait_stream(
                    self._owner_stream
                )
            vals = self._counters.tolist()
            free = int(vals[0])
            self._note_holes(int(vals[1]))
        return {
            "draft_slots": self.num_draft_slots,
            "mapped": int((self._slot_global >= 0).sum().item()),
            "free": free,
            "holes_read_total": self.holes_read_total,
            "reclaim_events": self.reclaim_events,
            "reclaimed_slots_total": self.reclaimed_slots_total,
            "alias_carried_total": int(self._alias_carried.sum().item()),
        }


def window_rebuild_width(bound: int, cap: int, len_data: bool) -> int:
    """formhp-draft-window-width-1130 (407): the width (columns) the sync-free window rebuild of a decode round reads and writes.

    Under the draft's lengths-as-data plan (``FLLIPER_FORMHP_DRAFT_LEN_DATA``, default on) the round's program is RECORDED once per key (batch
    size / sampling) and REPLAYED for every later request of that key; the width is a host number and is baked into the recording. Before this
    it was the length bound of the request that happened to record: boot Z1E37 30.11. -- after a 126k prefill had grown the workspace
    ("FORMHP-CXXLOOP REALLOC fused_kv.workspace ... generation 4": every recording stale), the key ``bs1/.../sampling=selacc`` was recorded
    again at a 301-token request, "RECORD-READS ... gather(int32[1, 385]...)" (every other recording of four boots: ``[bs, 2049]``). From then
    on every single sampling request rebuilt columns [0, 384) of its 2048-token draft window and kept stale slots in the other 1664: accept
    length 1.00-1.25 for hundreds of rounds, the hole counter in exact multiples of
    384 ("98688 unmapped prefix slots" = 257 x 384), batch-of-two and greedy rounds (recorded at full width) untouched.

    The rebuild is masked by the DEVICE lengths (row ``b`` writes ``[0, lengths[b])``, every other column keeps what it held), so any width >=
    the longest row is the same result: with ``len_data`` the width is ``cap`` -- the largest value the host bound takes for ANY request (the
    window; plus one page with a paged draft backend, whose compact length reaches window + page - 1), what a recording made at any request
    then covers. Without ``len_data`` (short rows are not recorded: dflash_draft_chain) the host bound as before."""
    b, c = max(0, int(bound)), max(0, int(cap))
    return max(b, c) if (len_data and c > 0) else b


def rebuild_window_rows_sync_free(
    *,
    mapper: DraftKVSlotMapper,
    target_req_to_token: torch.Tensor,
    draft_req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    start: torch.Tensor,
    lengths: torch.Tensor,
    max_len: int,
    return_holes: bool = False,
) -> Optional[torch.Tensor]:
    """Window pool, sync-free: rows ``[0, lengths[b])`` of the draft's private
    req_to_token, in draft-slot space, WITHOUT a host read.

    ``return_holes`` (FLLIPER_DFLASH_WINDOW_HOLE_MASK): also return the bool
    ``[bs, max_len]`` block that marks the real window rows reading the hole
    slot 0 (mapped draft slots are >= 1), or None when nothing was rebuilt.
    Default: returns None, as before.

    The legacy chain (``_gather_req_to_token_segments`` -> ``translate_read``
    -> ``assign_req_to_token_pool_func``) reads ``lengths.max().item()`` and
    compacts with a boolean mask -- two host syncs per round before the draft
    forward. Here the width is the HOST bound ``max_len`` (the compact
    seq-lens mirror the backends already plan with, >= every device length),
    the block stays padded, and the write back is masked: row ``b`` gets
    exactly the legacy values in ``[0, lengths[b])`` and every other column
    keeps what it held (the verify block is written right after by the
    caller, as before).
    """
    bs = int(req_pool_indices.shape[0])
    if bs == 0 or max_len <= 0:
        return None
    if max_len > int(draft_req_to_token.shape[1]):
        raise RuntimeError(
            f"DFLASH window pool: host length bound {max_len} exceeds the "
            f"draft req_to_token width {int(draft_req_to_token.shape[1])}."
        )
    device = target_req_to_token.device
    if getattr(mapper, "_lean", False):
        # formhp-dbuild-1028 (FLLIPER_FORMHP_DBUILD_LEAN): the same writes -- cached ramp, in-place pos mask, and the row
        # block [:, :max_len] read with index_select / written with index_copy_ (the rows of one decode batch are distinct
        # req_pool slots, as the 2-D index_put below already assumes) instead of a 2-D advanced read + index_put.
        rows1 = req_pool_indices.to(device=device, dtype=torch.int64)
        rows = rows1.unsqueeze(1)
        offsets = mapper._ramp_view(max_len, device).unsqueeze(0)
        mask = offsets < lengths.to(device=device, dtype=torch.int64).unsqueeze(1)
        pos = (start.to(device=device, dtype=torch.int64).unsqueeze(1) + offsets).masked_fill_(~mask, 0)
        draft_slots = mapper.translate_read_rows(target_req_to_token[rows, pos], mask)
        block = draft_req_to_token[:, :max_len]
        held = block.index_select(0, rows1)
        block.index_copy_(0, rows1, torch.where(mask, draft_slots.to(draft_req_to_token.dtype), held))
        if return_holes:
            return mask & (draft_slots == 0)
        return None
    rows = req_pool_indices.to(device=device, dtype=torch.int64).unsqueeze(1)
    offsets = torch.arange(max_len, device=device, dtype=torch.int64).unsqueeze(0)
    mask = offsets < lengths.to(device=device, dtype=torch.int64).unsqueeze(1)
    pos = (start.to(device=device, dtype=torch.int64).unsqueeze(1) + offsets)
    pos = pos.masked_fill(~mask, 0)
    draft_slots = mapper.translate_read_rows(target_req_to_token[rows, pos], mask)
    rows2d = rows.expand(-1, max_len)
    cols2d = offsets.expand(bs, -1)
    held = draft_req_to_token[rows2d, cols2d]
    draft_req_to_token[rows2d, cols2d] = torch.where(
        mask, draft_slots.to(draft_req_to_token.dtype), held
    )
    if return_holes:
        return mask & (draft_slots == 0)
    return None
