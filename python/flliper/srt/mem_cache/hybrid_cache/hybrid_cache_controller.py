from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from queue import Queue
from typing import TYPE_CHECKING, Any, Callable, List, Optional

import torch

from flliper.srt.managers.cache_controller import CacheOperation as BaseCacheOperation
from flliper.srt.mem_cache.hicache_drain_budget import coalesce_host_releases


def _draft_device_rows(draft_pool, device_indices, direction: str):
    """weg2xsn277/278 (18.09.): row-addressed draft transfers name TARGET
    slots; a draft pool smaller than the target pool (the DFlash window pool
    on group D: 4113 slots) carries ``pdflip_slot_mapper`` and the base
    controller translates through it (`_draft_device_indices`). This
    controller passed the RAW target rows: the 4k smoke wrote rows up to
    4314 into a 4114-row draft pool (silent), the first 98k load ran off
    the allocation ('illegal memory access', xsn277); xsn278's
    PDFLIP-ARENA-LOAD guard named it: dst=[1025,4314] of 4114. Same rule as
    the base controller: a backup reads the draft slot behind each target
    slot, a load allocates one; a mirror pool needs no translation."""
    mapper = getattr(draft_pool, "pdflip_slot_mapper", None)
    if mapper is None:
        return device_indices
    # xsn279: the hybrid path carries the rows on the CPU (the 'direct' io
    # backend's pair lists); the mapper's table lives on the device and
    # `translate_write` masks against it ("Expected all tensors to be on the
    # same device, cuda:0 and cpu"). Translate on the mapper's device.
    dev = getattr(mapper, "device", None)
    rows = device_indices if dev is None else device_indices.to(device=dev)
    if direction == "write":
        return mapper.translate_read(rows)
    return mapper.translate_write(rows)


_DRAFT_SKIP_LOGGED = {"n": 0}


_DRAFT_MISMATCH_LOGGED = {"n": 0}
_DRAFT_OUT_OF_POOL_LOGGED = {"n": 0}


def _draft_host_addressable(draft_host_pool, host_rows, dev_rows):
    """formhp-draftdisk-1027 (formb118 / formb119, both TP0: "transfer_kv_direct ... The size of tensor
    a (2011|2048) must match the size of tensor b (0)", CUDA error: invalid argument, all ranks down): a load-back carried
    S36 KV-DURCHLAUF disk ids (>= 2**40) -- the arena was full -- and ``move_indices`` sorts the pairs by host id, so the
    draft window's ``[-ctx_cap:]`` took exactly those ids. The plain draft host pool has no disk branch: ``at::slice``
    clamps the source to empty and ``copy_`` raises. Rows outside the draft host pool carry no draft KV (KV-DURCHLAUF reads
    the target KV only): dropped BY NAME before the window and before the mapper allocates a draft slot for them; the target
    KV load is unchanged. ``(host_rows, dev_rows)``, flat."""
    h = host_rows.reshape(-1)
    d = dev_rows.reshape(-1)
    size = int(getattr(draft_host_pool, "size", 0) or 0)
    if size <= 0 or h.numel() == 0:
        return h, d
    keep = (h >= 0) & (h < size)
    n_drop = int(h.numel() - int(keep.sum()))
    if not n_drop:
        return h, d
    _DRAFT_OUT_OF_POOL_LOGGED["n"] += 1
    n = _DRAFT_OUT_OF_POOL_LOGGED["n"]
    if n <= 8 or (n & (n - 1)) == 0:
        logger.warning(
            "PDFLIP-DRAFT-LOAD OUT-OF-POOL rows=%d of %d dropped (host ids outside the draft host pool of %d rows -- "
            "KV-DURCHLAUF disk ids or placeholders; no draft KV behind them); the rest of the draft half loads, target KV "
            "unchanged (n=%d)", n_drop, int(h.numel()), size, n,
        )
    return h[keep], d[keep.to(d.device)]


def _draft_pair_or_skip(draft_rows, host_rows, skipped: bool, device_indices):
    """formhp-draftpair-1027 (formb118 cb68843089, TP0: "transfer_kv_direct ... The size of tensor a (2011) must
    match the size of tensor b (0)" -- the draft half of a load got 2011 host rows and 0 device rows, the rank died with
    CUDA error: invalid argument): the draft KV only feeds the DFlash draft's acceptance, so an unequal pair skips the draft
    half BY NAME (target load unchanged), like an over-threshold context -- never a rank death. ``(draft_rows, skipped)``."""
    if draft_rows is None or host_rows is None:
        return draft_rows, skipped
    n_dev, n_host = int(draft_rows.numel()), int(host_rows.numel())
    if n_dev == n_host:
        return draft_rows, skipped
    _DRAFT_MISMATCH_LOGGED["n"] += 1
    n = _DRAFT_MISMATCH_LOGGED["n"]
    if n <= 8 or (n & (n - 1)) == 0:
        logger.warning(
            "PDFLIP-DRAFT-LOAD MISMATCH draft device rows=%d host rows=%d (load device_indices=%d): the draft half of "
            "this load is skipped, target KV loads unchanged, draft KV absent (accept-rate only) (n=%d)",
            n_dev, n_host, int(getattr(device_indices, "numel", lambda: -1)()), n,
        )
    return None, True


_DRAFT_WINDOW_LOGGED = {"n": 0}


def _draft_rows_or_skip(draft_pool, device_indices, direction: str, *, nrows: int,
                        host_indices=None):
    """weg2xsn281/xsn288: ``(draft_rows, host_rows, skipped)``.

    THE WINDOW IS THE LOAD (xsn288). DFlash2's draft attends over the last
    ``draft_window_size`` positions only (2048; the window pool on group D
    is sized for exactly that: 4113 slots = (2048 + 8) x running x 2). A
    98k prefix therefore needs its LAST 2048 draft rows on D, not all 98k
    -- xsn281 skipped the whole draft half whenever the prefix exceeded
    the pool ("DFLASH small solo pool exhausted"), so the draft read zero
    holes for the window's tail and accepted 2.9-3.3 (measured xsn288, five
    98k prompts) against 5.5-5.9 on the same checkpoint with the window
    present. Rows are the prefix in token order (the load_back node chain),
    so the tail slice IS the window; ``host_indices`` is sliced alike so the
    pair lists stay aligned.

    The skip stays for the case the tail still does not fit (the pool holds
    fewer than ``ctx_cap`` reclaimable slots): skipped BY NAME, target load
    unchanged, accept-rate only."""
    mapper = getattr(draft_pool, "pdflip_slot_mapper", None)
    cap = int(getattr(mapper, "ctx_cap", 0) or 0)
    dev_rows, host_rows = device_indices, host_indices
    if mapper is not None and cap > 0 and int(device_indices.numel()) > cap:
        dev_rows = device_indices.reshape(-1)[-cap:]
        if host_indices is not None:
            host_rows = host_indices.reshape(-1)[-cap:]
        _DRAFT_WINDOW_LOGGED["n"] += 1
        n = _DRAFT_WINDOW_LOGGED["n"]
        if n <= 3 or (n & (n - 1)) == 0:
            logger.info(
                "PDFLIP-DRAFT-LOAD WINDOW rows=%d of %d: the DFlash draft attends the "
                "last ctx_cap=%d positions only, so the prefix's tail is the load "
                "(window pool slots=%s) (n=%d)",
                int(dev_rows.numel()), nrows, cap,
                getattr(mapper, "num_draft_slots", "?"), n,
            )
    try:
        return _draft_device_rows(draft_pool, dev_rows, direction), host_rows, False
    except RuntimeError as exc:
        if "solo pool exhausted" not in str(exc):
            raise
        _DRAFT_SKIP_LOGGED["n"] += 1
        n = _DRAFT_SKIP_LOGGED["n"]
        if n <= 3 or (n & (n - 1)) == 0:
            mapper = getattr(draft_pool, "pdflip_slot_mapper", None)
            logger.info(
                "PDFLIP-DRAFT-LOAD SKIPPED rows=%d: the DFlash window pool cannot hold "
                "this load (slots=%s ctx_cap=%s) -- over-threshold context, target KV "
                "loads unchanged, draft KV absent (accept-rate only) (n=%d): %s",
                nrows, getattr(mapper, "num_draft_slots", "?"),
                getattr(mapper, "ctx_cap", "?"), n, str(exc)[:160],
            )
        return None, None, True
from flliper.srt.managers.cache_controller import consume_gate
from flliper.srt.managers.cache_controller import (
    HiCacheAck,
)
from flliper.srt.managers.cache_controller import (
    HiCacheController as BaseHiCacheController,
)
from flliper.srt.managers.cache_controller import (
    StorageOperation as BaseStorageOperation,
)
from flliper.srt.managers.cache_controller import split_host_state_pools
from flliper.srt.managers.cache_controller import places_left as _places_left, places_through
from flliper.srt.mem_cache import hicache_write_path
from flliper.srt.mem_cache.hybrid_cache import mamba_load_dedup as _mld
from flliper.srt.pdflip import first_fwd_timing as _fft
from flliper.srt.mem_cache.hicache_phase_guard import device_tier_disarmed
from flliper.srt.mem_cache.hicache_storage import (
    HiCacheStorageExtraInfo,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
    PrefetchTimeoutConfig,
)
from flliper.srt.mem_cache.memory_pool_host import PoolEntry
from flliper.srt.pdflip import p_fork_cut
from flliper.srt.pdflip import claim_line as _claim_line
from flliper.srt.utils import get_device_module
from flliper.srt.environ import envs

if TYPE_CHECKING:
    from flliper.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator

logger = logging.getLogger(__name__)
device_module = get_device_module()

#: PPAUSE-LOAD-FENCE counter (lines printed)
_LOAD_FENCE_N = [0]


def _load_fence_event(stream):
    """A timing event recorded on ``stream`` (PPAUSE-LOAD-FENCE), or None where events cannot be made."""
    try:
        ev = device_module.Event(enable_timing=True)
        ev.record(stream)
        return ev
    except Exception:  # noqa: BLE001 -- an instrument never breaks the load
        return None


def _load_fence_harvest(ctrl) -> None:
    """PPAUSE-LOAD-FENCE (27B rc35i4ar 23.10., PP1 'PDFLIP-START-LOADING tokens=29184 ... kv_issue_ms=2190' while
    PP0 loads the same arena slots in 12 ms): print the fence probes of earlier loads whose end event completed --
    ``query()`` only, never ``synchronize()``. ``fence_wait_ms`` = device time the load stream stood at
    ``load_stream.wait_stream(forward/spill)``; ``l0_host_ms`` / ``guard_host_ms`` = the scheduler thread's wall of
    layer 0 and of the arena guard's index min/max inside it. A guard ms close to the fence wait names the
    host block: the guard's ``int(device_indices.min())`` waits for everything the fence put in front of it."""
    q = getattr(ctrl, "_pdflip_load_fence_pending", None)
    while q:
        e0, e1, n_tok, l0_ms, guard_ms = q[0]
        try:
            if not e1.query():
                return
            wait_ms = float(e0.elapsed_time(e1))
        except Exception:  # noqa: BLE001
            q.pop(0)
            continue
        q.pop(0)
        _LOAD_FENCE_N[0] += 1
        n = _LOAD_FENCE_N[0]
        if wait_ms >= 50.0 or guard_ms >= 50.0 or n <= 16 or (n & (n - 1)) == 0:
            logger.info(
                "PDFLIP-LOAD-FENCE tokens=%d fence_wait_ms=%.1f l0_host_ms=%.1f guard_host_ms=%.1f (n=%d): device time "
                "the load stream waited at the forward/spill fence, against the scheduler thread's layer-0 and arena-guard "
                "wall (FLLIPER_PDFLIP_LOAD_FENCE_PROBE)",
                n_tok, wait_ms, l0_ms, guard_ms, n,
            )


#: QSA-PAIR (S99): marks an operation queued by :func:`put_backup_ahead`.
BACKUP_AHEAD_ATTR = "_qsa_pair_ahead"


def put_backup_ahead(q, operation) -> int:
    """QSA-PAIR (S99, NF rc22 P, pdflip-12-238): a direct write's
    plain-sidecar store write (the QSA index, #106S) is what its KV slot's
    completion waits for (``UnifiedRadixCache._qsa_pair_settle``) -- queued
    behind D's flip backlog (``hicache_backup(34)`` on TP0) it kept 192 KV
    pages unreadable-by-claim for the whole backlog. It goes ahead of every
    queued KV backup instead, FIFO among the sidecar writes, in the SAME
    queue (``join_storage_backups``, ``qsize`` and the K12 guard see it as
    before). Small: 768 B/token against 12288 B/token of KV. Returns its
    position in the queue."""
    setattr(operation, BACKUP_AHEAD_ATTR, True)
    with q.mutex:
        dq = q.queue
        pos = 0
        for item in dq:
            if item is None or not getattr(item, BACKUP_AHEAD_ATTR, False):
                break
            pos += 1
        dq.insert(pos, operation)
        q.unfinished_tasks += 1
        q.not_empty.notify()
    return pos


def _mamba_snapshot_fence_needed(pool_transfers) -> bool:
    """MAMBA-SNAPSHOT-FENCE (N2): does this write op snapshot recurrent state
    (a MAMBA pool transfer with rows)? Switch FLLIPER_PDFLIP_MAMBA_SNAPSHOT_FENCE."""
    if not pool_transfers:
        return False
    try:
        from flliper.srt.environ import envs

        if not bool(envs.FLLIPER_PDFLIP_MAMBA_SNAPSHOT_FENCE.get()):
            return False
    except Exception:  # noqa: BLE001 - an unreadable switch keeps the fence
        pass
    from flliper.srt.mem_cache.hicache_storage import PoolName

    for t in pool_transfers:
        if getattr(t, "name", None) != PoolName.MAMBA:
            continue
        idx = getattr(t, "device_indices", None)
        if idx is not None and hasattr(idx, "numel") and int(idx.numel()) > 0:
            return True
    return False


def _host_pool_covers_layer(host_pool, layer_id: int) -> bool:
    """Does this host tier hold GLOBAL layer `layer_id`? Membership, not a count.

    HAZARD this replaces: a COUNT compared against a GLOBAL layer id
    skips every mapped id at or above the count and visits unmapped ids below
    it. A COMPOSITE tier answers from its entries' own mappings; a plain tier's
    key space is dense from 0, so `range(layer_num)` is that same membership
    written out and the conversion is byte-identical there.
    """
    entries = getattr(host_pool, "entries", None)
    if entries:
        return any(layer_id in entry.layer_mapping for entry in entries)
    return 0 <= layer_id < host_pool.layer_num


class CacheOperation(BaseCacheOperation):
    def __init__(
        self,
        host_indices: torch.Tensor,
        device_indices: torch.Tensor,
        node_id: int,
        priority: Optional[int] = None,
        pool_transfers: Optional[list[PoolTransfer]] = None,
    ):
        super().__init__(host_indices, device_indices, node_id, priority)
        self.pool_transfers = pool_transfers

    @staticmethod
    def merge_pool_transfers(
        ops: List[CacheOperation],
    ) -> Optional[list[PoolTransfer]]:
        grouped: dict[tuple[PoolName, Optional[PoolName]], list[PoolTransfer]] = {}
        for op in ops:
            for t in op.pool_transfers or []:
                grouped.setdefault((t.name, t.indices_from_pool), []).append(t)
        if not grouped:
            return None

        def cat_or_none(tensors):
            parts = [x for x in tensors if x is not None]
            return torch.cat(parts) if parts else None

        def orders_of(ts):   # FORMHP-ACK-BY-WRITE: row by row beside the host indices
            if not any(getattr(t, "orders", None) for t in ts):
                return None
            return [o for t in ts if t.host_indices is not None for o in (t.orders or [None] * int(t.host_indices.numel()))]

        return [
            PoolTransfer(
                name=ts[0].name,
                host_indices=cat_or_none(t.host_indices for t in ts),
                device_indices=cat_or_none(t.device_indices for t in ts),
                keys=[k for t in ts if t.keys for k in t.keys] or None,
                hit_policy=ts[0].hit_policy,
                indices_from_pool=ts[0].indices_from_pool,
                orders=orders_of(ts),
            )
            for ts in grouped.values()
        ]

    @staticmethod
    def merge_ops(ops: List[CacheOperation]) -> CacheOperation:
        if len(ops) == 1:
            return ops[0]
        host_indices = torch.cat([op.host_indices for op in ops])
        device_indices = torch.cat([op.device_indices for op in ops])
        node_ids = []
        priority = min(op.priority for op in ops)
        for op in ops:
            node_ids.extend(op.node_ids)
        merged = CacheOperation(
            host_indices,
            device_indices,
            -1,
            priority,
            pool_transfers=CacheOperation.merge_pool_transfers(ops),
        )
        merged.node_ids = node_ids
        return merged


class StorageOperation(BaseStorageOperation):
    def __init__(
        self,
        host_indices: torch.Tensor,
        token_ids: List[int],
        last_hash: Optional[str] = None,
        hash_value: Optional[List[str]] = None,
        prefix_keys: Optional[List[str]] = None,
        pool_transfers: Optional[list[PoolTransfer]] = None,
    ):
        super().__init__(host_indices, token_ids, last_hash, hash_value, prefix_keys)
        self.pool_transfers = pool_transfers
        self.pool_storage_result = PoolTransferResult.empty()


class PrefetchOperation(StorageOperation):
    def __init__(
        self,
        request_id: str,
        host_indices: torch.Tensor,
        token_ids: List[int],
        last_hash: Optional[str] = None,
        prefix_keys: Optional[List[str]] = None,
        pool_transfers: Optional[list[PoolTransfer]] = None,
    ):
        self.request_id = request_id
        self._lock = threading.Lock()
        self._terminated_flag = False
        self.start_time = time.monotonic()
        #: DP-NACHLAUF 02.10.: the queue stamps (managers.cache_controller.
        #: prefetch_queue_parts) -- N5m printed queue_parts with every stage
        #: '-': this hybrid operation never carried them.
        self.stage_times: dict = {}
        super().__init__(
            host_indices,
            token_ids,
            last_hash,
            prefix_keys=prefix_keys,
            pool_transfers=pool_transfers,
        )
        self.pool_transfers_done = not bool(pool_transfers)
        #: SA: pages of a SHORT read up to whose last one the recurrent state
        #: was read (0 = none could be); None = not a short read of this arm.
        self._pdflip_short_anchor_pages: Optional[int] = None
        #: READ-PLACES, under ``_lock``: what the scheduler has left to the storage thread -- component places, K/V rows -- and whether that thread is through with this read's pools
        self._places_left: list[PoolTransfer] = []
        self._rows_left: Optional[torch.Tensor] = None
        self._places_through = self.pool_transfers_done
        self.places_left_at = 0.0

    #: see `managers.cache_controller.PrefetchOperation.probed_hit_tokens`.
    probed_hit_tokens: Optional[int] = None

    def leave_places(self, transfers, rows: Optional[torch.Tensor] = None) -> bool:
        """READ-PLACES: nobody wants the component places of this read any more (a recurrent state, a window), nor -- with ``rows`` -- the K/V that has landed. True: the storage thread is not
        through with the pools and gives all of it back when it is; nobody else may, not now and not later. False: it is through, the caller gives it back.

        Ending a read is a flag and no join. The thread looks at it between two batches of K/V; the state behind them it reads in one go, and that is most of the bytes. Given back in the
        meantime, a row of the pool's own goes to somebody else and holds two states at once; and where only a placeholder stands, the thread writes the number of the place it has just
        taken over it when the giving back is long over: that place is nobody's and stays taken. A pool that lies on the K/V's rows is written behind the K/V, so they wait as well. What the
        read has not counted the thread has always given back itself."""
        with self._lock:
            if self._places_through:
                return False
            self._places_left.extend(transfers)
            self._rows_left = rows
            self.places_left_at = time.monotonic()
            return True

    def places_left(self) -> bool:
        return bool(self._places_left) or self._rows_left is not None

    def places_through(self, results=None, read: bool = True, whole: Optional[int] = None) -> tuple:
        """READ-PLACES: a storage thread will not touch the pools of this read again. ``results``: what it read into them; ``read=False``: it never came to read; ``whole``: so many tokens of the
        K/V have the index that belongs to them (``cache_controller.whole_tokens``) -- the read counts no more than these, and the thread gives the rest back like all it has not counted. Returns
        what the scheduler has left to it, ``(places, rows)``, to be given back now -- and then the results count for nobody: who left the places has gone on without them."""
        with self._lock:
            first, self._places_through = not self._places_through, True
            left, self._places_left, rows, self._rows_left = self._places_left, [], self._rows_left, None
            # (only the first time: an error behind a read that was through comes by here again, without results -- and the K/V may be the tree's by now)
            if first and whole is not None and rows is None and not left and whole < self.completed_tokens:
                self.completed_tokens, self._terminated_flag = whole, True
            if results and not left:
                self.pool_storage_result.update_extra_pool_hit_pages(results)
            if read:
                self.pool_transfers_done = True
        return left, rows

    def increment(self, num_tokens: int):
        with self._lock:
            if self._terminated_flag:
                return False
            self.completed_tokens += num_tokens
            return True

    def mark_terminate(self):
        with self._lock:
            self._terminated_flag = True

    def is_terminated(self) -> bool:
        return self._terminated_flag


def split_components_text(comp) -> tuple:
    """(components_ms text, roads text, devices text) of the START-LOADING sub-stage dict: CPU milliseconds of the scheduler thread stay in ``components_ms``; COUNTS (the ``*_layers`` the pools note per road and the ``*direct_why_*`` reasons)
    go to ``roads``; DEVICE milliseconds of the load stream (``*_dev_ms``, read from events one load later) go to ``devices`` -- a parser that sums ``components_ms`` must never add layers or device time to scheduler
    milliseconds (linec review N4 / A2)."""
    ms, roads, dev = [], [], []
    for k, v in sorted((comp or {}).items()):
        if k.endswith("_dev_ms") or k.endswith(".dev_prev_ms"):
            dev.append(f"{k}={v:.1f}")
        elif k.endswith("_layers") or ".direct_why_" in k or k.startswith("direct_why_"):
            roads.append(f"{k}={v:.0f}")
        else:
            ms.append(f"{k}={v:.0f}")
    return ",".join(ms), ",".join(roads), ",".join(dev)


class HybridCacheController(BaseHiCacheController):
    #: SA: True only when the tree this controller serves cuts a short read
    #: to the anchor the read VOTES (``UnifiedRadixCache._anchor_reach_local``,
    #: set by ``hybrid_pool_assembler._apply_stack_result``). HiMambaRadixCache
    #: inserts the whole landed span with the state attached at its end, so a
    #: state read at an earlier anchor would land at a foreign depth there.
    short_read_anchor_consumer: bool = False

    def __init__(
        self,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
        mem_pool_host: Any,
        page_size: int,
        tp_group: torch.distributed.ProcessGroup,
        load_cache_event: threading.Event,
        attn_cp_group: Optional[torch.distributed.ProcessGroup] = None,
        attn_tp_group: Optional[torch.distributed.ProcessGroup] = None,
        pp_group: Optional[torch.distributed.ProcessGroup] = None,
        write_policy: str = "write_through_selective",
        io_backend: str = "",
        storage_backend: Optional[str] = None,
        prefetch_threshold: int = 256,
        model_name: Optional[str] = None,
        storage_backend_extra_config: Optional[dict] = None,
        enable_storage_metrics: bool = False,
    ):
        startup_storage_backend = storage_backend
        self.extra_host_mem_release_queues: dict[PoolName, Queue[torch.Tensor]] = {}
        super().__init__(
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
            mem_pool_host=mem_pool_host,
            page_size=page_size,
            tp_group=tp_group,
            load_cache_event=load_cache_event,
            attn_cp_group=attn_cp_group,
            attn_tp_group=attn_tp_group,
            pp_group=pp_group,
            write_policy=write_policy,
            io_backend=io_backend,
            storage_backend=None,
            prefetch_threshold=prefetch_threshold,
            model_name=model_name,
            storage_backend_extra_config=storage_backend_extra_config,
            enable_storage_metrics=enable_storage_metrics,
        )
        # The counter's index space IS the driven domain -- the
        # entries' GLOBAL key space, read from the group. RESIZED in place,
        # never replaced: `layer_done_counter` is registered into the device
        # and req pools by the assembler, so a fresh object would be a rebind
        # nobody enumerates. `self.layer_num` keeps the base's meaning (the
        # device pool's own layer count) and is no longer a transfer domain.
        self.layer_done_counter.resize(self.mem_pool_host.transfer_layer_domain)

        if startup_storage_backend is not None:
            self.attach_storage_backend(
                storage_backend=startup_storage_backend,
                prefetch_threshold=prefetch_threshold,
                model_name=model_name,
                storage_backend_extra_config=storage_backend_extra_config,
                host_pools=getattr(mem_pool_host, "entries", None),
            )

    def _start_storage_threads(self):
        super()._start_storage_threads()
        self._init_extra_host_mem_release_queues()

    def attach_storage_backend(
        self,
        storage_backend: str,
        prefetch_threshold: int = 256,
        model_name: Optional[str] = None,
        storage_backend_extra_config: Optional[dict] = None,
        host_pools: Optional[list[PoolEntry]] = None,
    ):
        super().attach_storage_backend(
            storage_backend=storage_backend,
            prefetch_threshold=prefetch_threshold,
            model_name=model_name,
            storage_backend_extra_config=storage_backend_extra_config,
        )

        for entry in host_pools or []:
            self.storage_backend.register_mem_host_pool_v2(entry.host_pool, entry.name)

    @staticmethod
    def parse_storage_backend_extra_config(
        storage_backend_extra_config: Optional[str],
    ) -> tuple[dict, int, float, float, bool]:
        extra_config = {}
        if storage_backend_extra_config:
            if storage_backend_extra_config.startswith("@"):
                path = storage_backend_extra_config[1:]
                ext = os.path.splitext(path)[1].lower()
                with open(path, "rb" if ext == ".toml" else "r") as f:
                    if ext == ".json":
                        extra_config = json.load(f)
                    elif ext == ".toml":
                        import tomllib

                        extra_config = tomllib.load(f)
                    elif ext in (".yaml", ".yml"):
                        import yaml

                        extra_config = yaml.safe_load(f)
                    else:
                        raise ValueError(
                            f"Unsupported config file {path} (config format: {ext})"
                        )
            else:
                extra_config = json.loads(storage_backend_extra_config)

        prefetch_threshold = extra_config.pop("prefetch_threshold", 256)
        # ONE source of truth for the prefetch timeout. The literals
        # that stood here (1 / 0.25) were the EFFECTIVE serving values while
        # the re-pricing (2.0 s + 1.0 s/KiToken) lived only in
        # `PrefetchTimeoutConfig` (read by hiradix/hi_mamba) and in a pair of
        # dead locals in `UnifiedRadixCache.init_hicache` that this parse's
        # tuple overwrote -- measured boot weg1b3: a re-admitted 84k-token
        # request reaped at the bare 1.0 s base. The defaults are read from
        # the config the pin itself declared; an extra-config override still
        # wins, exactly as before.
        _timeout_defaults = PrefetchTimeoutConfig()
        prefetch_timeout_base = extra_config.pop(
            "prefetch_timeout_base", _timeout_defaults.base
        )
        prefetch_timeout_per_ki_token = extra_config.pop(
            "prefetch_timeout_per_ki_token", _timeout_defaults.per_ki_token
        )
        hicache_storage_pass_prefix_keys = extra_config.pop(
            "hicache_storage_pass_prefix_keys", False
        )

        if not isinstance(prefetch_threshold, int):
            raise ValueError(
                f"prefetch_threshold must be int, got {type(prefetch_threshold).__name__}"
            )
        if not isinstance(prefetch_timeout_base, (int, float)):
            raise ValueError(
                f"prefetch_timeout_base must be number, got {type(prefetch_timeout_base).__name__}"
            )
        if not isinstance(prefetch_timeout_per_ki_token, (int, float)):
            raise ValueError(
                "prefetch_timeout_per_ki_token must be number, got "
                f"{type(prefetch_timeout_per_ki_token).__name__}"
            )
        if not isinstance(hicache_storage_pass_prefix_keys, bool):
            raise ValueError(
                "hicache_storage_pass_prefix_keys must be bool, got "
                f"{type(hicache_storage_pass_prefix_keys).__name__}"
            )

        return (
            extra_config,
            prefetch_threshold,
            float(prefetch_timeout_base),
            float(prefetch_timeout_per_ki_token),
            hicache_storage_pass_prefix_keys,
        )

    def clear_storage_backend(self, force: bool = False) -> bool:
        if not self.enable_storage:
            logger.warning("Hierarchical cache storage backend is not enabled.")
            return False
        if not hasattr(self.storage_backend, "clear"):
            logger.warning(
                "Storage backend %s does not support clear operation.",
                type(self.storage_backend).__name__,
            )
            return False
        from flliper.srt.mem_cache.hicache_storage import clear_storage

        return clear_storage(self.storage_backend, force=force)

    def _init_extra_host_mem_release_queues(self) -> None:
        self.extra_host_mem_release_queues = {}
        # The OWNING entry, captured next to its queue.
        # `extra_host_mem_release_queues` outlives a phase rebind (it is built
        # once, at storage-thread start), but the lookup that used to resolve a
        # release went through the CURRENTLY bound `entry_map` -- so after a
        # rebind onto a narrower tier every extra-pool release fell through an
        # `entry is None -> continue` and those host slots were neither queued
        # nor freed. Silent leak, one per load-back, for the whole phase.
        # Keeping the entry beside the queue makes the pair inseparable, which
        # is what the anchor path achieves with its generation lookup.
        self.extra_host_mem_release_entries = {}
        entries = getattr(self.mem_pool_host, "entries", None) or []
        anchor_entry = getattr(self.mem_pool_host, "anchor_entry", None)
        for entry in entries:
            if entry is anchor_entry or entry.is_primary_index_anchor:
                continue
            self.extra_host_mem_release_queues[entry.name] = Queue()
            self.extra_host_mem_release_entries[entry.name] = entry

    def entry_for_extra_release(self, pool_name):
        """The entry that OWNS an extra pool's host slots, rebind or not.

        Prefers the currently bound tier and falls back to the entry captured
        when the release queue was created. Returns None only when neither
        knows the pool, which is the caller's cue to say so rather than to drop
        the slots.
        """
        entry = self.mem_pool_host.entry_map.get(pool_name)
        if entry is not None:
            return entry
        return getattr(self, "extra_host_mem_release_entries", {}).get(pool_name)

    def _append_host_mem_release_pages(
        self, release_queue: Queue, host_indices: torch.Tensor, page_size: int
    ) -> None:
        if host_indices.numel() == 0:
            return
        if coalesce_host_releases() and host_indices.numel() % max(1, int(page_size or 1)) == 0:
            # FLLIPER_HICACHE_DRAIN_BUDGET (27B, 24.09.): ONE entry per release.
            # Page size 1 (the arena host pool) made a 95k-token prefetch span
            # 95k entries -- ~1.5 us each here and again in the scheduler
            # thread's drain (xsn429: 171.96 ms drain spike). The budgeted
            # drain cuts large entries on page boundaries itself.
            release_queue.put(host_indices)
            return
        for page in host_indices.split(page_size):
            release_queue.put(page)

    def append_host_mem_release(
        self,
        host_indices: Optional[torch.Tensor] = None,
        extra_pools: Optional[list[PoolTransfer]] = None,
        generation=None,
    ):
        """W35: the override must route stale releases too, or the fix is inert.

        THIS SIGNATURE SHADOWS THE BASE ONE, and this is the live path on the
        mamba/hybrid rig. The base `append_host_mem_release` gained
        produce-time routing so a release opened under an older binding is
        freed against the pool it came from; an override that silently dropped
        the `generation` argument would leave that fix installed and
        unreachable on the only lane that runs -- the same shape that cost W31
        (below the drain gate), W32 (a second copy) and W33 (unreachable
        writer). Caught at the desk this time rather than on metal.
        """
        if host_indices is not None and generation is not None:
            from flliper.srt.mem_cache.hicache_phase_binding import (
                host_pool_for_generation,
                write_back_stamp_is_current,
            )

            if not write_back_stamp_is_current(generation):
                owner = host_pool_for_generation(generation)
                self._stale_release_routed = (
                    getattr(self, "_stale_release_routed", 0) + 1
                )
                if owner is None:
                    self._stale_release_orphaned = (
                        getattr(self, "_stale_release_orphaned", 0) + 1
                    )
                    logger.error(
                        "#719/W35 STALE RELEASE ORPHANED (hybrid): %d host "
                        "slot(s) from binding generation %s name no known "
                        "pool; neither queued nor freed. (%d so far.)",
                        int(host_indices.numel()),
                        generation,
                        self._stale_release_orphaned,
                    )
                else:
                    n = self._stale_release_routed
                    if n <= 3 or n % 200 == 0:
                        logger.warning(
                            "#719/W35 STALE RELEASE ROUTED (hybrid): %d host "
                            "slot(s) from binding generation %s freed against "
                            "THAT generation's pool. (%d so far.)",
                            int(host_indices.numel()),
                            generation,
                            n,
                        )
                    owner.free(host_indices)
                host_indices = None
        if host_indices is not None:
            # This override skipped the base's provenance stamp, so every
            # conflict on the hybrid/mamba lane named its producers '?'. Keyed
            # like the base: the first slot of each queued entry.
            if host_indices.numel():
                try:
                    f = sys._getframe(1)
                    site = f"{f.f_globals.get('__name__', '?').rsplit('.', 1)[-1]}:{f.f_lineno}"
                    prov = self.__dict__.setdefault("host_release_provenance", {})
                    ps = int(self.mem_pool_host.page_size or 1)
                    step = (
                        int(host_indices.numel())
                        if coalesce_host_releases() and host_indices.numel() % max(1, ps) == 0
                        else max(1, ps)
                    )
                    for i in range(0, int(host_indices.numel()), step):
                        prov[int(host_indices[i])] = site
                except Exception:  # noqa: BLE001 - provenance may never break a release
                    pass
            self._append_host_mem_release_pages(
                self.host_mem_release_queue,
                host_indices,
                self.mem_pool_host.page_size,
            )
        for transfer in extra_pools or []:
            if transfer.host_indices is None or transfer.host_indices.numel() == 0:
                continue
            if transfer.indices_from_pool is not None:
                # A derived transfer borrows another pool's indices; the owner
                # releases them, and releasing them twice is the real bug.
                continue
            entry = self.entry_for_extra_release(transfer.name)
            if entry is None:
                n = getattr(self, "_orphaned_extra_release", 0) + 1
                self._orphaned_extra_release = n
                # Rate-limited on the same cadence as the stale-release routing
                # above: this fires per release, so an unbounded emitter here is
                # the log-flood class. The COUNT is the finding, not the line.
                if n <= 3 or n % 200 == 0:
                    logger.error(
                        "#718/#847 EXTRA RELEASE ORPHANED: %d host slot(s) of "
                        "pool '%s' name no known entry in the bound tier (%s) "
                        "nor in the queue registry; neither queued nor freed. "
                        "(%d so far.)",
                        int(transfer.host_indices.numel()),
                        transfer.name,
                        sorted(str(name) for name in self.mem_pool_host.entry_map),
                        n,
                    )
                continue
            if entry.is_primary_index_anchor:
                continue
            release_queue = self.extra_host_mem_release_queues.get(transfer.name)
            if release_queue is None:
                continue
            self._append_host_mem_release_pages(
                release_queue, transfer.host_indices, entry.host_pool.page_size
            )

    def reset(self):
        # S108: a turn-end copy still on the copier would write into the pools reset() clears
        self._s108_join()
        super().reset()
        if self.enable_storage and not self.pdflip_reset_reaper_alive():
            self.host_mem_release_queue.queue.clear()
            for release_queue in self.extra_host_mem_release_queues.values():
                release_queue.queue.clear()
            self.prefetch_tokens_occupied = 0

    def write(
        self,
        device_indices: torch.Tensor,
        priority: Optional[int] = None,
        node_id: int = -1,
        extra_pools: Optional[list[PoolTransfer]] = None,
        host_indices: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        # THE OVERRIDE IS THE HOLE THE CRASH WENT THROUGH. The base
        # class asks device_tier_disarmed at enqueue; this override did not,
        # so the guard's every metal reading on a Unified/hybrid deployment
        # was vacuously zero while TP-phase inserts (cache_finished_req ->
        # insert -> _inc_hit_count -> write_backup -> here) enqueued copies
        # against the PP-bound pools -- the exact stack of the 2026-08-19
        # 20:40 specimen, SIGSEGV in transfer_kv_direct seconds after a
        # pp_to_tp cutover, with zero refusal lines. Same contract as the
        # base: a refused write is a prefix that misses later, which is the
        # cheap failure.
        if device_tier_disarmed("write"):
            return None
        # THE SAME OMISSION, one question further on. The base
        # class now also asks whether the row this copy would READ is a row of
        # this rank's device pool; this override must ask it too, because on a
        # hybrid deployment this override IS the write path. The specimen is a
        # global allocator slot reaching the TP phase's compact pool after a
        # cutover: below the row count it copies another token's KV under this
        # request's key, above it the kernel's slice clamps to empty and the
        # copy dies with a bare tensor-size RuntimeError.
        # S108: a turn-end op (``_s108_defer_issue``) asks the question on the copier thread,
        # exactly and before its copy (``_s108_issue``) -- here it would read the device rows.
        if not self.__dict__.get("_s108_defer_issue", False) and self._refuse_unaddressable_kv_rows(
                device_indices, "write"):
            return None
        if host_indices is None:  # a direct write brings its arena slots along
            host_indices = self.mem_pool_host.alloc(len(device_indices))
        if host_indices is None:
            return None
        pool_transfers = self._resolve_pool_transfers_allocation(
            extra_pools,
            alloc_host=True,
            kv_device_indices=device_indices,
            kv_host_indices=host_indices,
        )
        if pool_transfers is None and extra_pools:
            self.mem_pool_host.free(host_indices)
            return None
        self._note_copy_orders(pool_transfers, node_id)

        self.write_queue.append(
            CacheOperation(
                host_indices,
                device_indices,
                node_id,
                priority,
                pool_transfers=pool_transfers or None,
            )
        )
        self.start_writing()
        return host_indices

    def _note_copy_orders(self, pool_transfers, node_id: int) -> None:
        """nemochonk-1224 (FORMHP-ACK-BY-WRITE): each claimed state slot of this write gets its order (node, running number, time) from
        its own pool. It travels with the transfer to the copier; the tree's receipt keeps the same one for the acknowledgement."""
        entries = getattr(self.mem_pool_host, "entry_map", None)
        if not isinstance(entries, dict):
            return
        for t in pool_transfers or ():
            note = getattr(getattr(entries.get(t.name), "host_pool", None), "order_copy", None)
            if callable(note) and t.host_indices is not None:
                got = note(t.host_indices, node_id)
                t.orders = got if isinstance(got, list) else None

    def request_write_fence(self) -> None:
        """formhp-wfence-1102: the NEXT write op issued here is ordered after the forward(s) queued so far on the fence streams (forward /
        spill) -- a publisher of the chunk just stashed (its new KV rows) calls this before ``write``. Consumed by ``start_writing``."""
        self._fence_next_write = True

    def start_writing(self) -> None:
        if not self.write_queue:
            return
        # W35: THE CONSUME HALF, WHICH THIS SUBCLASS NEVER HAD.
        # `write()` above carries the ENQUEUE-time checks; the base class also
        # re-asks them at consume, and this override did not. That made the
        # mamba/hybrid path -- the live path on this rig -- the one lane where
        # a write-back queued before a cutover is consumed after it, which is
        # the shape this file's own note describes.
        if not consume_gate(self, "write_queue", "write"):
            return
        if self.__dict__.get("_s108_defer_issue", False):
            self._s108_submit()   # S108: a finished turn's copy -- the copier issues it, not this thread
            return
        op = CacheOperation.merge_ops(self.write_queue)
        # H2: the op's host cost is timed; `busy` = the compute stream still
        # had queued work, i.e. a sync here would wait for (part of) a forward.
        clock = hicache_write_path.IssueClock(
            busy=hicache_write_path.compute_stream_busy(device_module)
        )
        refusal = self._device_index_write_refusal(op)
        on_card = not refusal
        # Page-first write-back JIT kernels can keep destination host indices on CPU.
        if on_card or (
            self.io_backend == "kernel"
            and self.mem_pool_host.layout == "page_first"
            and getattr(self.mem_pool_host, "can_use_write_back_jit", False)
        ):
            # H2 device-index form: every pool of the op takes its device
            # indices on the card, so the direct backend's `.cpu()` -- a sync
            # of the COMPUTE stream, the forward in flight -- is skipped.
            host_indices = op.host_indices
            device_indices = op.device_indices
            resolved_pool_transfers = op.pool_transfers
        else:
            clock.move_begin()
            host_indices, device_indices, resolved_pool_transfers = (
                self.move_hybrid_indices(op)
            )
            clock.move_end()
        self.write_queue.clear()
        # Weighted uneven-DCP: back up only this rank's owned tokens, from
        # their COMPACT device slots (identity when the gate is off). Only the
        # anchor KV transfer is token-sharded; pool_transfers (mamba/SWA) use
        # their own per-rank indices and the draft pool holds the full token
        # context with global indices -- both keep the raw pair list.
        kv_host_indices, kv_device_indices = self._dcp_kv_write_pairs(
            host_indices, device_indices
        )
        # MAMBA-SNAPSHOT-STAGE (N2): a write op that snapshots recurrent state
        # first copies the rows D2D into a staging buffer ON THIS (compute)
        # stream -- ordered before start_event, so the write stream reads the
        # staging copy, and no later forward waits for the D2H. An op that
        # cannot be staged keeps the fence below.
        snap_tokens = None
        snap_needed = _mamba_snapshot_fence_needed(resolved_pool_transfers)
        # formhp-wfence-1102 (WRITE-FENCE): under the overlap scheduler this runs on the SCHEDULE stream while the forward that wrote the
        # state / the new KV (chunk N) may still be queued on forward_stream -- the WAR barrier's fast path only waited for its READS. An op
        # that snapshots state, or that a publisher marked (``request_write_fence``: the new KV of the chunk just stashed), records one event
        # per fence stream NOW (chunk N+1 is not launched yet: the event is the end of N); the write stream waits on it and runs the stage
        # copy itself, and the fence streams wait for the stage-done event (N+1 cannot overwrite the state before its snapshot). Events only:
        # no host wait, no extra slot. Without a fence stream (no overlap scheduler) N2 runs exactly as before.
        fence_streams = (self._load_fence_streams()
                         if (snap_needed or self.__dict__.pop("_fence_next_write", False)) else ())
        fwd_events = []
        for _fs in fence_streams:
            _ev = device_module.Event()
            _ev.record(_fs)
            fwd_events.append(_ev)
        stage_done = None
        if snap_needed and not fwd_events:
            stage = getattr(self.mem_pool_host, "snapshot_mamba_transfers", None)
            staged = stage(resolved_pool_transfers) if callable(stage) else None
            if staged is not None:
                resolved_pool_transfers, snap_tokens = staged
        start_event = device_module.Event()
        finish_event = device_module.Event()
        start_event.record()
        with device_module.stream(self.write_stream):
            start_event.wait(self.write_stream)
            for _ev in fwd_events:
                _ev.wait(self.write_stream)
            if snap_needed and fwd_events:
                # MAMBA-SNAPSHOT-STAGE on the write stream, AFTER chunk N (the D2D reads the state N wrote)
                stage = getattr(self.mem_pool_host, "snapshot_mamba_transfers", None)
                staged = stage(resolved_pool_transfers) if callable(stage) else None
                if staged is not None:
                    # review sc-hw1-1104 MUSS-1: the pre-stage transfers' device indices (fresh tensors of move_hybrid_indices under
                    # the P/D no-sync branch of move_indices, allocated on the schedule stream) are READ by the stage copy on this
                    # stream after the forward-fence wait -- keep them alive here before the list is replaced by the staged one
                    self._record_transfer_indices_on_stream(
                        self.write_stream, host_indices, device_indices, resolved_pool_transfers)
                    resolved_pool_transfers, snap_tokens = staged
                    stage_done = device_module.Event()
                    stage_done.record(self.write_stream)
            if on_card:
                # the refusal above asked every pool of this op; the draft
                # tier and the DCP owner rule are unarmed (identity pairs)
                self.mem_pool_host.backup_from_device_indices(
                    self.mem_pool_device,
                    kv_host_indices,
                    kv_device_indices,
                    pool_transfers=resolved_pool_transfers,
                )
            else:
                self.mem_pool_host.backup_from_device_all_layer(
                    self.mem_pool_device,
                    kv_host_indices,
                    kv_device_indices,
                    self.io_backend,
                    pool_transfers=resolved_pool_transfers,
                )
            if not on_card and self.draft_tier_armed("write") and host_indices.numel() > 0:
                self.mem_pool_host_draft.backup_from_device_all_layer(
                    self.mem_pool_device_draft,
                    host_indices,
                    _draft_device_rows(self.mem_pool_device_draft, device_indices, "write"),
                    self.io_backend,
                )
            finish_event.record()
            self._record_transfer_indices_on_stream(
                self.write_stream,
                host_indices,
                device_indices,
                resolved_pool_transfers,
            )
            self._record_transfer_indices_on_stream(
                self.write_stream, kv_host_indices, kv_device_indices
            )
        if stage_done is not None:
            # chunk N+1 (queued on the fence streams after this issue) waits for the snapshot copy only -- a D2D of the slot, not the D2H
            for _fs in fence_streams:
                _fs.wait_event(stage_done)
        elif fwd_events and snap_needed:
            # not staged: the D2H itself reads the live slot -- N+1 waits for it (the MAMBA-SNAPSHOT-FENCE below, on the fence streams)
            for _fs in fence_streams:
                _fs.wait_event(finish_event)
        if snap_tokens is not None:
            for host_pool, tok in snap_tokens:
                host_pool.snapshot_release(tok, finish_event)
        elif _mamba_snapshot_fence_needed(resolved_pool_transfers):
            # MAMBA-SNAPSHOT-FENCE: the recurrent state is MUTABLE in place (a
            # KV row is append-only). The write stream waits for the compute
            # stream at issue (start_event), but nothing made the compute
            # stream wait for the copy: a forward launched after this issue
            # could change the state rows while the async D2H still reads
            # them, and the arena / L3 would hold a plausible state of ANOTHER
            # position under this node's key. The next forward now starts
            # only after the snapshot has been read.
            device_module.current_stream().wait_event(finish_event)
            n_f = self._mamba_fence_n = getattr(self, "_mamba_fence_n", 0) + 1
            if n_f <= 8 or (n_f & (n_f - 1)) == 0:
                # the fence's price is read off the forwards around these
                # lines (Prefill/Decode rank batch gpu-ms, bubble_ms)
                logger.info("PDFLIP-MAMBA-FENCE n=%d (the compute stream waits for this write op's "
                            "recurrent-state D2H; switch FLLIPER_PDFLIP_MAMBA_SNAPSHOT_FENCE)", n_f)
        self.ack_write_queue.append(HiCacheAck(start_event, finish_event, op.node_ids))
        clock.finish(device=on_card, reason=refusal)

    def write_mark(self):
        """An event behind every copy the write stream has been given by now; None = they are all through. What a write that failed half way holds
        is given back behind it (``UnifiedRadixCache._under_way``): its first copies may not even have begun, they wait for a forward."""
        ev = device_module.Event()
        ev.record(self.write_stream)
        return None if ev.query() else ev

    # ---------------------------------------------------------------- S108 turn end
    def _s108_submit(self) -> None:
        """S108, scheduler thread: hand the queued turn-end op to the copier.

        Host work only: merge the queue, record ONE event on the current (compute) stream --
        asynchronous, it waits for nothing -- and queue the ack. No device value is read, no
        stream or event is waited on, no lock is taken (``SimpleQueue.put`` never blocks)."""
        from flliper.srt.pdflip import d_turn_end_l2 as _te

        op = CacheOperation.merge_ops(self.write_queue)
        self.write_queue.clear()
        start_event = device_module.Event()
        start_event.record()
        done = _te.DoneEvent(tag=str(self.__dict__.get("_s108_tag", "")))
        self.ack_write_queue.append(HiCacheAck(start_event, done, op.node_ids))
        self._s108_ops_submitted = self.__dict__.get("_s108_ops_submitted", 0) + 1
        # K2B-1102: a Form B chunk publish runs under ``chunk_publish_b.ordered_after`` -- the events it recorded on the
        # forward stream(s) right after chunk N's forward ride along, and the copier waits for them too (the current
        # stream's ``start_event`` alone does not order after a forward on ``forward_stream``: strand 1's race)
        order = self.__dict__.get("_k2b_order_events")
        fence = order if order is not None else self._write_fence_events()   # every S108 op: after the forward(s)
        waits = (start_event, *fence) if fence else start_event
        if order is not None:
            from flliper.srt.pdflip import chunk_publish_b as _k2b

            _k2b.note_submitted(self, done, op)
        _te.copier_of(self).submit(self._s108_issue, op, waits, done)

    def _write_fence_events(self) -> tuple:
        """K2B-1102 FENCE for the S108 copier path (the inline path has formhp-wfence-1102 in ``start_writing``): one
        event per stream the scheduler launches forwards on (``_load_fence_streams``: forward_stream [+ the spill lane],
        bound by ``Scheduler._bind_hicache_load_fence``), recorded NOW -- the forward that produced the rows/state an op
        copies is ordered before it. The current stream is skipped (``start_event`` covers it). No host wait. () without
        a bound fence (controllers built outside a scheduler: the pre-K2B behaviour)."""
        streams = self._load_fence_streams()
        if not streams:
            return ()
        cur = device_module.current_stream()
        out = []
        for s in streams:
            if s is cur or s == cur:
                continue
            ev = device_module.Event()
            ev.record(s)
            out.append(ev)
        return tuple(out)

    def _s108_issue(self, op: CacheOperation, start_event, done) -> None:
        """S108, COPIER THREAD: the issue ``start_writing`` does inline, for one turn-end op.

        Everything runs on the write stream behind ``start_event`` (the compute stream's work at
        the turn end), so the owner rows, the check and the direct backend's index moves --
        the reads that would wait for the card -- wait in THIS thread only. No mamba fence: the
        finished turn's anchor is the tree's copy-on-match slot (module docstring of
        ``pdflip.d_turn_end_l2``). A hit copies nothing and REFUSES the op by name; the
        ack drain undoes the commit (review A4)."""
        from flliper.srt.pdflip import d_turn_end_l2 as _te

        t0 = time.perf_counter()
        with device_module.stream(self.write_stream):
            # K2B-1102: ``start_event`` may be a tuple (start event + a chunk publish's forward-stream order events);
            # the write stream waits for EVERY one before the first device read or D2H below
            for _ev in (start_event if isinstance(start_event, (tuple, list)) else (start_event,)):
                _ev.wait(self.write_stream)
            # exact (the inline write asks it before the commit; here the op is committed,
            # so a hit is a named stop, never a silent copy from another token's row)
            cap = self._kv_device_row_capacity()
            if cap is not None and op.device_indices is not None and op.device_indices.numel():
                _, rows = self._dcp_owned_device_rows(op.device_indices)
                if rows.numel():
                    lo_r, hi_r = int(rows.min()), int(rows.max())
                    if lo_r < 0 or hi_r >= cap:
                        self._unaddressable_kv_rows_refused = (
                            getattr(self, "_unaddressable_kv_rows_refused", 0) + 1)
                        logger.error(
                            "#923 HICACHE write REFUSED (S108 turn end): rows [%d, %d] of a pool with %d "
                            "rows, owner ctx %s -- nothing was copied, the ack undoes the commit",
                            lo_r, hi_r, cap, self._dcp_owner_ctx())
                        done.refuse("923:rows[%d,%d]>=%d" % (lo_r, hi_r, cap))
                        return
            t_wait = time.perf_counter()
            refusal = self._device_index_write_refusal(op)
            on_card = not refusal
            if on_card or (
                self.io_backend == "kernel"
                and self.mem_pool_host.layout == "page_first"
                and getattr(self.mem_pool_host, "can_use_write_back_jit", False)
            ):
                host_indices = op.host_indices
                device_indices = op.device_indices
                resolved_pool_transfers = op.pool_transfers
            else:
                host_indices, device_indices, resolved_pool_transfers = (
                    self.move_hybrid_indices(op)
                )
            kv_host_indices, kv_device_indices = self._dcp_kv_write_pairs(
                host_indices, device_indices
            )
            finish_event = device_module.Event()
            if on_card:
                self.mem_pool_host.backup_from_device_indices(
                    self.mem_pool_device,
                    kv_host_indices,
                    kv_device_indices,
                    pool_transfers=resolved_pool_transfers,
                )
            else:
                self.mem_pool_host.backup_from_device_all_layer(
                    self.mem_pool_device,
                    kv_host_indices,
                    kv_device_indices,
                    self.io_backend,
                    pool_transfers=resolved_pool_transfers,
                )
            if not on_card and self.draft_tier_armed("write") and host_indices.numel() > 0:
                self.mem_pool_host_draft.backup_from_device_all_layer(
                    self.mem_pool_device_draft,
                    host_indices,
                    _draft_device_rows(self.mem_pool_device_draft, device_indices, "write"),
                    self.io_backend,
                )
            finish_event.record()
            self._record_transfer_indices_on_stream(
                self.write_stream, host_indices, device_indices, resolved_pool_transfers,
            )
            self._record_transfer_indices_on_stream(
                self.write_stream, kv_host_indices, kv_device_indices
            )
        _te.wait_finish(finish_event)   # the copier waits for its own copy; nobody else does (formhp-pkgf-1027: in C++)
        done.kv_rows = int(kv_device_indices.numel()) if kv_device_indices is not None else 0
        done.kv_bytes = done.kv_rows * self._s108_kv_row_bytes()
        done.wait_ms = (t_wait - t0) * 1000.0
        done.copy_ms = (time.perf_counter() - t0) * 1000.0
        done.set_done(finish_event)
        n = self._s108_ops_copied = self.__dict__.get("_s108_ops_copied", 0) + 1
        if n <= 32 or n % 64 == 0:
            logger.info("%s", _te.format_copy_line(done, n))

    def _s108_kv_row_bytes(self) -> int:
        """Bytes of one token row of this rank's device KV (every layer, K and V); 0 if unreadable."""
        b = self.__dict__.get("_s108_row_bytes")
        if b is not None:
            return b
        total = 0
        try:
            for name in ("k_buffer", "v_buffer"):
                for t in getattr(self.mem_pool_device, name, None) or ():
                    total += int(t[0].numel()) * int(t.element_size())
        except Exception:  # noqa: BLE001 - an instrument
            total = 0
        self._s108_row_bytes = total
        return total

    def _s108_join(self, timeout: Optional[float] = 120.0) -> None:
        """Reset/flush only: let the copier finish what it holds (never on the turn-end path)."""
        c = self.__dict__.get("_s108_copier")
        if c is not None and c.inflight > 0 and not c.join(timeout):
            logger.error("S108 TURN-END-COPY join timed out with %d op(s) in flight", c.inflight)

    def _device_index_write_refusal(self, op: CacheOperation) -> str:
        """H2: "" = this write op goes out with its device indices on the card
        (``HostPoolGroup.backup_from_device_indices``); otherwise why the
        old normalisation runs. Every term is this op's own or this rank's
        configuration; the bytes written are the same either way, so a
        rank-local answer changes when the host waits, never what lands."""
        why = hicache_write_path.device_index_write_gate(
            enabled=hicache_write_path.device_index_write_on(),
            io_backend=self.io_backend,
            device_on_card=op.device_indices.is_cuda,
        )
        if why:
            return why
        if self.draft_tier_armed("write"):
            # the draft pool's backup keeps the direct backend's host rows
            return "draft"
        if self._dcp_owner_ctx() is not None:
            # the owner rule masks host AND device indices together
            return "dcp"
        return self.mem_pool_host.backup_accepts_device_indices(
            op.host_indices, op.device_indices, op.pool_transfers
        )

    def load(
        self,
        host_indices: torch.Tensor,
        priority: Optional[int] = None,
        node_id: int = -1,
        extra_pools: Optional[list[PoolTransfer]] = None,
    ) -> Optional[torch.Tensor]:
        # mirror of write() above -- the base class refuses a load while
        # the active phase is not the one the bindings belong to (it would
        # fill rows the model does not read while the tree marks the prefix
        # resident); this override skipped that question entirely. A refused
        # load is a prefetch that does not land: a miss now, recomputed.
        if device_tier_disarmed("load"):
            return None
        need_load_kv = host_indices.numel() > 0

        full_allocator = getattr(
            self.mem_pool_device_allocator,
            "full_attn_allocator",
            self.mem_pool_device_allocator,
        )
        if not need_load_kv:
            device_indices = torch.empty((0,), dtype=torch.int64, device=self.device)
        else:
            device_indices = full_allocator.alloc(len(host_indices))
            if device_indices is None:
                return None
            # sibling of the write refusal. Asked before any extra pool
            # allocation, and the KV allocation is handed back so a refusal
            # costs nothing but the prefetch.
            if self._refuse_unaddressable_kv_rows(device_indices, "load"):
                full_allocator.free(device_indices)
                return None

        pool_transfers = self._resolve_pool_transfers_allocation(
            extra_pools,
            alloc_host=False,
            kv_device_indices=device_indices,
            kv_host_indices=host_indices,
        )
        if pool_transfers is None and extra_pools:
            if need_load_kv:
                full_allocator.free(device_indices)
            return None

        self.load_queue.append(
            CacheOperation(
                host_indices,
                device_indices,
                node_id,
                priority,
                pool_transfers=pool_transfers or None,
            )
        )
        return device_indices

    def forget_state_into(self, slot: torch.Tensor) -> int:
        """A request gives back the state slot its own load was to fill: it was refused behind the load, because the pass had no rows left for it. The next request that draws the slot has a state
        of its own, so the copy is taken out of the loads that have not been started yet (:meth:`start_loading` comes behind the last admission of a pass). The tree's node keeps its rows and its
        own slot: the request finds them there when it is asked again. ``slot``: the request's number, told by where it lies -- nobody reads it from the card. -> copies taken out"""
        at, n = slot.data_ptr(), 0

        def others(transfers):
            return [t for t in transfers if not (t.name == PoolName.MAMBA and t.device_indices is not None and t.device_indices.data_ptr() == at)]

        for op in self.load_queue:
            if op.pool_transfers:
                left = others(op.pool_transfers)
                n += len(op.pool_transfers) - len(left)
                op.pool_transfers = left or None
            pairs = getattr(op, "on_card", None)
            if pairs:
                keep = [p for p in pairs if others([p[0]])]
                n += len(pairs) - len(keep)
                op.on_card = keep
        return n

    def take_over(self, offer, host_indices: torch.Tensor, node_id: int, states: List[PoolTransfer]) -> Optional[torch.Tensor]:
        """A load without a copy: the rows and the state are on the card already and leave the free lists (pdflip/direct_handover.py). ``states``: the
        node's, and behind it the request's own, which :meth:`start_loading` copies from the node's on the card. The operation is empty, it carries the node
        to its ack in the order of the loads. None: they cannot be had, nothing was touched and the load is an ordinary one."""
        got = offer.claim()
        if got is None:
            return None
        rows, states[0].device_indices = got
        from flliper.srt.pdflip import change_switches, direct_handover

        if change_switches.on(direct_handover.CHECK, False):
            try:
                self._check_against_the_host(offer, host_indices, rows, states[0])
            except Exception:  # noqa: BLE001 -- a check that cannot be made says so and stops nothing: it has only read
                logger.exception("%s CHECK ERROR: %s could not be compared", direct_handover.MARK, offer.rid)
        op = CacheOperation(host_indices[:0], rows[:0], node_id)
        op.on_card = [(own, states[0]) for own in states[1:]]
        self.load_queue.append(op)
        return rows

    def _check_against_the_host(self, offer, host_indices: torch.Tensor, rows: torch.Tensor, state: PoolTransfer) -> None:
        """What came, row by row against what the RAM holds of it. Neither is touched, the group goes on with what came. Slow: every row is read back from the card."""
        kv, pool = (self.mem_pool_host.entry_map[name].host_pool for name in (PoolName.KV, PoolName.MAMBA))
        host_indices = host_indices.cpu()
        offer.compare(*self._dcp_kv_transfer_pairs(host_indices, rows), kv, pool, int(state.host_indices))
        if bool(offer.older.any()):
            kv.older_than_mine(host_indices[offer.older], all_of_them=True)      # these rows are on this card now: for the check of the next change

    def start_loading(self) -> int:
        if not self.load_queue:
            return -1
        # W35: same consume half, load side. A stale load fills device
        # rows from host slots this phase does not own and the tree then marks
        # the prefix RESIDENT, so attention reads KV nobody wrote -- a silent
        # wrong answer, with no assertion anywhere to catch it. Checked before
        # a producer is allocated.
        if not consume_gate(self, "load_queue", "load"):
            return -1
        _sl_t0 = time.perf_counter()  # 19.09. Task #3: the wake's start_loading, sectioned
        from flliper.srt import formhp_r1_effect as _r1  # formhp-r1effect-1102
        _r1_n0 = _r1.LEDGER.load_calls_total
        # PPAUSE-LOAD-FENCE: the fence probes of earlier loads whose events have completed (query only)
        _lfp = bool(envs.FLLIPER_PDFLIP_LOAD_FENCE_PROBE.get())
        if _lfp:
            _load_fence_harvest(self)
        producer_id = self.layer_done_counter.update_producer()
        _on_card = [pair for x in self.load_queue for pair in getattr(x, "on_card", ())]   # take_over
        op = CacheOperation.merge_ops(self.load_queue)
        host_indices, device_indices, resolved_pool_transfers = (
            self.move_hybrid_indices(op)
        )
        self.load_queue.clear()
        _sl_t1 = time.perf_counter()
        # Weighted uneven-DCP: load only this rank's owned tokens into their
        # COMPACT device slots (identity when the gate is off). pool_transfers
        # and the draft pool keep the raw pair list (see start_writing).
        kv_host_indices, kv_device_indices = self._dcp_kv_transfer_pairs(
            host_indices, device_indices
        )
        _sl_t2 = time.perf_counter()
        _sl_kv_ms = 0.0
        _sl_draft_ms = 0.0
        producer_event = self.layer_done_counter.events[producer_id]
        producer_event.start_event.record()
        # xsn281: the draft rows are translated ONCE per load (the mapper
        # allocates draft slots; a per-layer call would allocate per layer)
        # and the draft half is skipped by name when the window pool cannot
        # hold this load (an over-threshold context DFLASH will not serve).
        draft_rows, draft_host_rows, draft_rows_skipped = None, None, False
        # DP-NACHLAUF: one host mamba state loaded once (mamba_load_dedup)
        load_transfers, _dups = _mld.split_for(self.mem_pool_host, resolved_pool_transfers)
        _dups = [*_dups, *_on_card]
        _dup_layers = 0
        with device_module.stream(self.load_stream):
            producer_event.start_event.wait(self.load_stream)
            # PPAUSE-LOAD-FENCE: device time the load stream waits at the fence below (events, never a sync)
            _lf_e0 = _load_fence_event(self.load_stream) if _lfp else None
            # upstream #36738 (see HiCacheController.start_loading): the H2D
            # (KV + Mamba pool_transfers + draft rows) into reclaimed device
            # rows waits for the forward(s) in flight -- this override is the
            # load path the 27B/NF hybrid UnifiedRadixCache actually runs.
            for fence_stream in self._load_fence_streams():
                self.load_stream.wait_stream(fence_stream)
            _lf_e1 = _load_fence_event(self.load_stream) if _lfp else None
            _sl_l0 = 0.0
            _fft.on_load(self.load_stream, "begin")   # DP-NACHLAUF PDFLIP-FIRST-FWD-TIMING
            _lies_there = host_indices.numel() == 0 and not resolved_pool_transfers   # every operation was a take_over
            for i in range(self.mem_pool_host.transfer_layer_domain):
                if _lies_there:
                    _dup_layers += _mld.copy_dups(self.mem_pool_host, _dups, i)
                    producer_event.complete(i)
                    continue
                _sl_a = time.perf_counter()
                self.mem_pool_host.load_to_device_per_layer(
                    self.mem_pool_device,
                    kv_host_indices,
                    kv_device_indices,
                    i,
                    self.io_backend,
                    pool_transfers=load_transfers,
                )
                _sl_kv_ms += (time.perf_counter() - _sl_a) * 1000.0
                if i == 0:
                    _sl_l0 = (time.perf_counter() - _sl_a) * 1000.0
                _dup_layers += _mld.copy_dups(self.mem_pool_host, _dups, i)
                if (
                    self.draft_tier_armed("load")
                    and host_indices.numel() > 0
                    and _host_pool_covers_layer(self.mem_pool_host_draft, i)
                ):
                    if draft_rows is None and not draft_rows_skipped:
                        _dh, _dd = _draft_host_addressable(self.mem_pool_host_draft, host_indices, device_indices)
                        draft_rows, draft_host_rows, draft_rows_skipped = (None, None, True) if _dh.numel() == 0 else \
                            _draft_rows_or_skip(self.mem_pool_device_draft, _dd, "load", nrows=int(_dh.numel()),
                                                host_indices=_dh)
                        draft_rows, draft_rows_skipped = _draft_pair_or_skip(
                            draft_rows, draft_host_rows if draft_host_rows is not None else host_indices,
                            draft_rows_skipped, device_indices)
                    if draft_rows is not None:
                        _sl_c = time.perf_counter()
                        self.mem_pool_host_draft.load_to_device_per_layer(
                            self.mem_pool_device_draft,
                            draft_host_rows if draft_host_rows is not None else host_indices,
                            draft_rows,
                            i,
                            self.io_backend,
                        )
                        _sl_draft_ms += (time.perf_counter() - _sl_c) * 1000.0
                producer_event.complete(i)
            self._record_transfer_indices_on_stream(
                self.load_stream,
                host_indices,
                device_indices,
                [*(resolved_pool_transfers or ()), *(x for pair in _on_card for x in pair)],
            )
            self._record_transfer_indices_on_stream(
                self.load_stream, kv_host_indices, kv_device_indices
            )
            _fft.on_load(self.load_stream, "end")
        if _dups:
            _mld.note(_dups, _dup_layers)
        self.ack_load_queue.append(
            HiCacheAck(
                producer_event.start_event,
                producer_event.finish_event,
                op.node_ids,
            )
        )
        _sl_t3 = time.perf_counter()
        _n_tok = int(host_indices.numel()) if hasattr(host_indices, "numel") else -1
        _comp = getattr(self.mem_pool_host, "_pdflip_load_ms", None)
        if _lfp and isinstance(_comp, dict):
            # PPAUSE-LOAD-FENCE: host ms of layer 0 (where the arena guard's index sync sits)
            _comp["kv.l0"] = _sl_l0
            if _lf_e0 is not None and _lf_e1 is not None:
                _q = self.__dict__.setdefault("_pdflip_load_fence_pending", [])
                _q.append((_lf_e0, _lf_e1, int(host_indices.numel()) if hasattr(host_indices, "numel") else -1,
                           float(_sl_l0), float(_comp.get("kv.guard", 0.0))))
                del _q[:-64]
        _comp_txt, _roads_txt, _dev_txt = split_components_text(_comp)
        if isinstance(_comp, dict) and "kv" in _comp and _r1.LEDGER.load_calls_total != _r1_n0:
            # formhp-r1effect-1102: the kv issue of a load that went through the L2 host copy (kernel or its torch fallback)
            _r1.LEDGER.issue(float(_comp["kv"]))
        if isinstance(_comp, dict):
            _comp.clear()
        try:  # S82 A3 (pdflip/pp0_commit_park): PP0's measured START-LOADING rate prices a park admit
            from flliper.srt.pdflip import pp0_commit_park as _s82cp

            _s82cp.note_start_loading(_n_tok, (_sl_t3 - _sl_t0) * 1000.0)
        except Exception:  # noqa: BLE001 -- an instrument feed never breaks the load
            pass
        if _n_tok >= 8192 or (_sl_t3 - _sl_t0) > 0.05:
            logger.info(
                "PDFLIP-START-LOADING tokens=%d nodes=%d total_ms=%.0f merge_move_ms=%.0f dcp_pairs_ms=%.0f "
                "kv_issue_ms=%.0f draft_issue_ms=%.0f tail_ms=%.0f components_ms=[%s] roads=[%s] devices=[%s] (CPU time of the "
                "scheduler thread; the copies run on the load stream; kv_issue includes the page loadback's "
                "own sync under FLLIPER_PDFLIP_ARENA_PAGE_LOAD_TIMING=1; roads = COUNTS of the layers that took each road of a pool, never milliseconds -- not to be summed with components_ms; devices = DEVICE ms of the PREVIOUS load's QSA kernel launches on the load stream (event pair, read at this load, no sync))",
                _n_tok, len(getattr(op, "node_ids", ()) or ()),
                (_sl_t3 - _sl_t0) * 1000.0, (_sl_t1 - _sl_t0) * 1000.0, (_sl_t2 - _sl_t1) * 1000.0,
                _sl_kv_ms, _sl_draft_ms,
                (_sl_t3 - _sl_t2) * 1000.0 - _sl_kv_ms - _sl_draft_ms, _comp_txt, _roads_txt, _dev_txt,
            )
        return producer_id

    def _record_transfer_indices_on_stream(
        self,
        stream: torch.Stream,
        host_indices: torch.Tensor,
        device_indices: torch.Tensor,
        pool_transfers: Optional[list[PoolTransfer]] = None,
    ) -> None:
        if host_indices.is_cuda:
            host_indices.record_stream(stream)
        if device_indices.is_cuda:
            device_indices.record_stream(stream)
        for transfer in pool_transfers or []:
            if transfer.host_indices is not None and transfer.host_indices.is_cuda:
                transfer.host_indices.record_stream(stream)
            if transfer.device_indices is not None and transfer.device_indices.is_cuda:
                transfer.device_indices.record_stream(stream)

    def prefetch(
        self,
        request_id: str,
        host_indices: torch.Tensor,
        new_input_tokens: List[int],
        last_hash: Optional[str] = None,
        prefix_keys: Optional[List[str]] = None,
        extra_pools: Optional[list[PoolTransfer]] = None,
    ) -> PrefetchOperation:
        self.pdflip_await_reset_reaper("prefetch")  # PARK-READ-DETACH
        operation = PrefetchOperation(
            request_id,
            host_indices,
            new_input_tokens,
            last_hash,
            prefix_keys=prefix_keys,
            pool_transfers=extra_pools,
        )
        self.prefetch_queue.put(operation)
        return operation

    def write_storage(
        self,
        host_indices: torch.Tensor,
        token_ids: List[int],
        hash_value: Optional[List[str]] = None,
        prefix_keys: Optional[List[str]] = None,
        extra_pools: Optional[list[PoolTransfer]] = None,
        kv_page_owner_mask: Optional[torch.Tensor] = None,
        sidecar_only: bool = False,
    ) -> int:
        """``sidecar_only`` (fnFL2x62): the KV pages are already in the store
        (direct-written arena slots); only ``extra_pools`` are persisted and
        the operation acks as complete for every token."""
        self.pdflip_await_reset_reaper("write_storage")  # PARK-READ-DETACH
        operation = StorageOperation(
            host_indices,
            token_ids,
            hash_value=hash_value,
            prefix_keys=prefix_keys,
            pool_transfers=extra_pools,
        )
        operation.kv_page_owner_mask = kv_page_owner_mask
        operation.sidecar_only = bool(sidecar_only)
        if operation.sidecar_only:
            put_backup_ahead(self.backup_queue, operation)
        else:
            self.backup_queue.put(operation)
        return operation.id

    def _storage_hit_query(self, operation) -> tuple[list[str], int]:
        if operation.is_terminated():
            # (A12.4 amendment (b), slice 2 fix 4): this is a FULL
            # override of the base probe (ONE batch_exists / batch_exists_v2
            # call over the whole span, no per-batch loop), so the base
            # class's per-batch is_terminated() guard never reaches it. A
            # terminated operation (stop event at the cutover, or a revoke)
            # asks the store nothing. Without this line every operation
            # dequeued after the stop still cost one presence walk of its
            # span on the store (39365 tokens on the acceptance population,
            # times drained_ops), and the join bound of
            # _stop_storage_threads held on the serving controller only by
            # luck (review round 4, B1b). The zero is the same answer the
            # base class gives; the rank-uniform MIN all_reduce in
            # prefetch_thread_func then agrees on it.
            return [], 0
        # xsn328-333: P's handed-over page keys for the covered prefix
        # (the scheduler's registry is sliced at the MATCHED length; the
        # tree's operation.pdflip_page_keys assumed a tail read -- offset 2 for
        # a from-root read) are compared with the own ones, which are read with
        # (pdflip.handoff_keys.own_keys).
        own_hashes = self.get_hash_str(
            operation.token_ids, operation.last_hash, page_size=self.page_size
        )
        _st = getattr(operation, "stage_times", None)
        if _st is not None:
            _st["hashed"] = time.monotonic()
        from flliper.srt.managers import cache_controller as _cc_mod
        from flliper.srt.pdflip.handoff_keys import own_keys as _own_keys
        _hk = _cc_mod.PDFLIP_HANDOFF_PAGE_KEYS.get(operation.request_id) or getattr(operation, "pdflip_page_keys", None)
        hash_value = _own_keys(own_hashes, _hk, operation.request_id, operation.last_hash)
        if not _hk:
            if str(operation.request_id).startswith("pdflip-"):
                _hn0 = getattr(self, "_1442_nokeys_n", 0) + 1
                self._1442_nokeys_n = _hn0
                if _hn0 <= 12 or _hn0 % 256 == 0:
                    logger.info("#1442 HANDOFF-KEYS NONE rid=%r pages=%d registry=%s (n=%d)", operation.request_id,
                                len(own_hashes), sorted(_cc_mod.PDFLIP_HANDOFF_PAGE_KEYS.keys())[:6], _hn0)

        extra_info = HiCacheStorageExtraInfo(
            prefix_keys=operation.prefix_keys.copy() if operation.prefix_keys else None
        )
        draft_probe = self._draft_presence_transfer()
        if operation.pool_transfers or draft_probe is not None:
            self._hitq_v2_n = getattr(self, "_hitq_v2_n", 0) + 1
            _arm = "v2"
            # Blocker 5: a KV-row worker asks its store about its KV rows
            # only; the host's pools (mamba anchor, sidecars) are reported
            # present at the KV boundary below -- never a cap on this rank.
            tree_transfers, host_pools = split_host_state_pools(
                self, operation.pool_transfers
            )
            probe_transfers = tree_transfers + ([draft_probe] if draft_probe else [])
            hit_result = self.storage_backend.batch_exists_v2(
                hash_value, probe_transfers, extra_info
            )
            if host_pools and hit_result.kv_hit_pages:
                hit_result.extra_pool_hit_pages.update(
                    {t.name: int(hit_result.kv_hit_pages) for t in host_pools}
                )
            if draft_probe is not None:
                hit_result = self._apply_draft_claim(
                    operation, hash_value, tree_transfers, draft_probe, hit_result, extra_info
                )
        elif getattr(self, "extra_host_mem_release_entries", None):
            # THE SILENT DEGRADATION, NAMED AND REFUSED.
            #
            # The `else` below is upstream's path for a controller that has NO
            # non-KV pools at all: nothing to cap with, so an uncapped KV answer
            # is the correct answer. On THIS controller non-KV pools ARE
            # registered (`extra_host_mem_release_entries` is populated in
            # __init__ from `mem_pool_host.entries`, one per non-anchor pool),
            # so reaching it means a component DECLINED to build its transfer
            # list -- e.g. `MambaComponent.build_hicache_transfers` returning an
            # empty list on an exhausted host anchor pool.
            #
            # Answering that request through `batch_exists` returns the KV span
            # WITHOUT the component boundary that makes it usable, and the node
            # then published carries KV and no anchor. The conjunctive match walk
            # (`unified_radix_cache.py`, mamba validator) rejects such a node for
            # good, so the uncapped answer is not a generous answer -- it is an
            # unmatchable one, bought at full host-memory price. Both counters
            # ("success") stay green while read-through stays dead: the
            # `instrument-text-luegt` shape.
            #
            # A refusal is the honest answer: report 0 pages, exactly as a real
            # miss does, and SAY SO with a counter so a zero here is readable as
            # "never happened" rather than as "not instrumented". Nothing is
            # published, nothing leaks, and the cost shows up as a named number
            # instead of as a mysteriously dead read path.
            self._hitq_v1_refused_n = getattr(self, "_hitq_v1_refused_n", 0) + 1
            if self._hitq_v1_refused_n <= 40 or self._hitq_v1_refused_n % 256 == 0:
                logger.warning(
                    "#1035 UNCAPPED-PUBLISH REFUSED n=%d: %d non-KV pool(s) are "
                    "registered (%s) but this prefetch carries NO pool transfers "
                    "-- a component could not build its list (exhausted host "
                    "anchor pool is the known cause). Answering uncapped would "
                    "publish a KV-only node the match walk can never match. "
                    "Refusing with 0 pages. v2_queries=%d",
                    self._hitq_v1_refused_n,
                    len(self.extra_host_mem_release_entries),
                    ",".join(str(n) for n in self.extra_host_mem_release_entries),
                    getattr(self, "_hitq_v2_n", 0),
                )
            _arm = "refused-uncapped-publish"
            hit_result = PoolTransferResult(
                kv_hit_pages=0,
                extra_pool_hit_pages={},
                keys_asked=len(hash_value),
            )
        else:
            _arm = "v1-uncapped"
            kv_hit_count = self.storage_backend.batch_exists(hash_value, extra_info)
            hit_result = PoolTransferResult(
                kv_hit_pages=kv_hit_count,
                extra_pool_hit_pages={},
                keys_asked=len(hash_value),
                kv_uncapped=kv_hit_count,
            )

        # ZERO-ANCHOR 1015: the claim's shortfall, per rid and never rate
        # limited (#1028B carries no rid and stops after 40) -- an instrument
        _claim_line.claim_short(
            operation, hit_result, self.page_size, getattr(self, "pp_rank", "?")
        )
        kv_hit_pages = hit_result.kv_hit_pages
        operation.pool_storage_result.update_kv_hit_pages(kv_hit_pages)
        # L3ANCHOR-1102 (review 50b): the anchor this claim carries is the queued request's resume anchor -- the L3 evictor
        # may not take it while the read runs (released at the prefetch's end / abort / the request's finish)
        from flliper.srt.mem_cache import l3_anchor_policy as _l3ap
        from flliper.srt.mem_cache.hicache_storage import PoolName as _PN

        _l3ap.note_prefetch_claim(
            getattr(operation, "request_id", None), hash_value, int(kv_hit_pages or 0),
            int(hit_result.extra_pool_hit_pages.get(_PN.MAMBA, 0) or 0), int(getattr(self, "page_size", 1) or 1))
        # DP-NACHLAUF: PP0's told clamp reuses this anchor-clamped answer when
        # the read completes exactly this span (pdflip_store_told._anchor_clamp)
        try:
            from flliper.srt.managers import pdflip_store_told as _wst

            _wst.note_probe_hit(self, getattr(operation, "request_id", None), kv_hit_pages)
        except Exception:  # noqa: BLE001 -- an accelerator, never a wall
            pass
        # P-FORK-CUT: KV the store holds past the anchor claim is a shared prefix
        # without a recurrent state; PP0's adder ends a chunk at its depth.
        p_fork_cut.note_store_uncapped(
            getattr(operation, "request_id", None),
            # QS: the fork stands on what every ALL_PAGES pool holds with KV
            p_fork_cut.store_fork_pages(
                getattr(hit_result, "kv_uncapped", 0),
                getattr(hit_result, "all_pages_uncapped", None),
            ),
            kv_hit_pages,
        )

        # RESOLVE "ANSWERED ZERO" INTO ITS THREE CAUSES.
        #
        # WHAT WAS INVISIBLE. `len(hash_value)` is the number of keys this probe
        # was GIVEN, it is computed on the line above, and it died at the return
        # -- so `([], 0)` from an empty key set and `([], 0)` after asking about
        # 8564 keys were byte-identical to every reader. Downstream that zero
        # reaches `completed_local`, whose own value at that point is its
        # `__init__` default, so a zero there is an INITIALISATION and not a
        # measurement. Three different states, one indistinguishable output.
        #
        # THE PARTITION, and each term names the field that decides it:
        #   NEVER-ASKED  keys_asked == 0     -- nothing was put to the store.
        #   ASKED-AND-NO kv_uncapped == 0    -- the store holds no leading page.
        #   CAPPED       kv_uncapped > 0     -- pages EXIST and a component pool
        #                                       cut the claim; `by=` names it.
        # `by=` reads `zero_capped_pools`, NOT `extra_pool_hit_pages`: that dict
        # records only non-zero boundaries, so the pool that capped to exactly 0
        # is ABSENT from it and its emptiness reads as "uncapped" while meaning
        # "capped to nothing". That misreading is the reason this line exists.
        #
        # THIS IS NOT A SECOND COUNTER. The prohibition at
        # `phase_flip_runtime.py:8807-8810` governs a quantity measured TWICE;
        # this one is measured ZERO times -- the terms are already computed and
        # then discarded, and nothing below changes a decision.
        #
        # Emitted only on the zero answer, which is the ambiguous case; a
        # non-zero claim is already attributable from `#1028B`. Rate-limited
        # WITH its suppressed count, because a bounded emitter that hides its
        # own suppression is how a zero becomes unreadable a second time.
        #
        # NO SECOND CLASSIFIER. `by=` says WHICH pool capped the claim to zero
        # and stops there. Whether that pool's shortfall is a SPAN problem (an
        # anchor exists but not in range) or a DENSITY problem (no anchor at
        # all) is already answered by `anchors_in_range(count,
        # deepest_idx)` on the `#1028B` line -- `(0, -1)` is "none in range",
        # `(1, 4095)` is "one, and here it ends". Read that field for the
        # cause; this line only partitions the zero.
        if kv_hit_pages == 0:
            self._1035c_n = getattr(self, "_1035c_n", 0) + 1
            n = self._1035c_n
            if n <= 40 or n % 256 == 0:
                asked = hit_result.keys_asked
                uncapped = hit_result.kv_uncapped
                if asked == 0:
                    cause = "NEVER-ASKED (no keys were put to the store)"
                elif uncapped == 0:
                    cause = "ASKED-AND-NO (store holds no leading page)"
                else:
                    cause = (
                        f"CAPPED (store holds {uncapped} leading KV page(s); a "
                        f"component pool cut the claim to 0)"
                    )
                logger.warning(
                    "#1035c ZERO-ANSWER PARTITION n=%d arm=%s cause=%s "
                    "asked=%d kv_uncapped=%d claimed=%d by=%s "
                    "(suppressed_so_far=%d). `by` lists pools capped to EXACTLY "
                    "0 -- they are absent from extra_pool_hit_pages by "
                    "construction, so an empty caps dict there means 'capped to "
                    "nothing', never 'uncapped'.",
                    n,
                    _arm,
                    cause,
                    asked,
                    uncapped,
                    kv_hit_pages,
                    ",".join(hit_result.zero_capped_pools) or "-",
                    max(0, n - min(n, 40) - (n // 256)),
                )

        return (
            hash_value[:kv_hit_pages],
            kv_hit_pages * self.page_size,
        )

    def _draft_presence_transfer(self) -> Optional[PoolTransfer]:
        """C13: the draft page as a PRESENCE-ONLY ALL_PAGES pool of the
        probe, asked in the same round trip as the KV pages and the mamba
        anchor. ``caps_claim=False``: its boundary is reported, never min-ed
        into the KV claim -- ``resolve_draft_claim`` decides from both."""
        if not self.draft_tier_armed("admission"):
            return None
        return PoolTransfer(
            name=self._draft_component_name(),
            keys=[],
            hit_policy=PoolHitPolicy.ALL_PAGES,
            caps_claim=False,
        )

    def _draft_chunk_pages(self) -> int:
        """The bound in pages: ``chunked_prefill_size / page_size``."""
        try:
            from flliper.srt.runtime_context import get_server_args

            chunk = int(getattr(get_server_args(), "chunked_prefill_size", 0) or 0)
        except Exception:  # noqa: BLE001 - bare controllers (unit tests)
            chunk = 0
        if chunk <= 0:
            chunk = 4096
        return max(1, chunk // max(1, int(self.page_size)))

    def _apply_draft_claim(
        self, operation, hash_value, tree_transfers, draft_probe, hit_result, extra_info
    ):
        """Q10/Q12: full | trim | cold-by-name, from ``kv_hit_pages`` and the
        draft boundary. Emits L5. A trim re-asks the store about the shorter
        span with the TREE's transfers only, so the claim ends on a page the
        mamba anchor also covers (the shape otherwise)."""
        from flliper.srt.managers.cache_controller import resolve_draft_claim

        k = int(hit_result.kv_hit_pages)
        d = int(hit_result.extra_pool_hit_pages.get(str(draft_probe.name), 0) or 0)
        if k == 0:
            return hit_result

        def reprobe(depth: int) -> int:
            if depth <= 0:
                return 0
            if not tree_transfers:
                return depth
            return int(
                self.storage_backend.batch_exists_v2(
                    hash_value[:depth], tree_transfers, extra_info
                ).kv_hit_pages
            )

        claim, draft_claim, mode, span = resolve_draft_claim(
            k, d, self._draft_chunk_pages(), reprobe
        )
        operation.draft_claim_pages = draft_claim
        operation.draft_cold_span = span
        rid = getattr(operation, "request_id", "?")
        if mode == "trim":
            self._draft_trim_requests += 1
        elif mode == "cold":
            self._draft_cold_requests += 1
            self.draft_cold_spans[rid] = (
                span[0] * int(self.page_size),
                span[1] * int(self.page_size),
            )
        self._draft_presence_n += 1
        n = self._draft_presence_n
        if mode != "full" or n <= 16 or n % 64 == 0:
            logger.info(
                "PDFLIP DRAFT-PRESENCE rid=%s rank=TP%d kv_pages=%d draft_pages=%d "
                "claim=%d mode=%s (denominator kv_pages; n=%d)",
                rid,
                int(self.tp_rank),
                k,
                d,
                claim,
                mode,
                n,
            )
        if claim != k:
            hit_result.kv_hit_pages = claim
        return hit_result

    def move_hybrid_indices(
        self, operation: CacheOperation
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[list[PoolTransfer]]]:
        host_indices, device_indices = self.move_indices(
            operation.host_indices, operation.device_indices
        )
        resolved_pool_transfers = None
        if operation.pool_transfers:
            resolved_pool_transfers = []
            for transfer in operation.pool_transfers:
                transfer_host_indices, transfer_device_indices = self.move_indices(
                    transfer.host_indices, transfer.device_indices
                )
                # Keep the original PoolTransfer unchanged because tree-owned
                # transfers may still reference radix-tree host state. The
                # controller only needs a normalized execution-time copy.
                resolved_pool_transfers.append(
                    PoolTransfer(
                        name=transfer.name,
                        host_indices=transfer_host_indices,
                        device_indices=transfer_device_indices,
                        keys=transfer.keys,
                        hit_policy=transfer.hit_policy,
                        indices_from_pool=transfer.indices_from_pool,
                        orders=getattr(transfer, "orders", None),
                    )
                )
        return host_indices, device_indices, resolved_pool_transfers

    def _page_transfer(self, operation):
        # KV pools first — determines actual completed page count
        super()._page_transfer(operation)

        # Extra pools only after KV fully completes. If KV terminated early
        # (IO failure, timeout, TP mismatch), skip extra IO entirely to avoid
        # data misalignment.
        kv_completed_pages = operation.completed_tokens // self.page_size
        results = None
        if operation.pool_transfers and _places_left(operation):
            pass  # READ-PLACES: nobody waits for the state any more -- it takes no place from another one
        elif operation.pool_transfers and kv_completed_pages == len(operation.hash_value):
            self._sync_trailing_keys(
                operation.pool_transfers, operation.hash_value, kv_completed_pages
            )
            # Blocker 5: the host's pools move nothing on a KV-row worker
            # (byteless there); they land as the null tier's answer did, so the
            # group MIN of their hit pages stays the host's.
            own, host_pools = split_host_state_pools(self, operation.pool_transfers)
            self._resolve_sidecar_derived_pool_transfers(operation)
            _te = time.perf_counter()
            results = self.storage_backend.batch_get_v2(own) if own else {}
            results.update({t.name: [True] * len(t.keys or []) for t in host_pools})
            try:  # H2D phase 1 (a): the extra pools' read (mamba anchor, sidecars)
                from flliper.srt.managers.cache_controller import _read_stages

                _rs = _read_stages(operation)
                _rs["extra"] = _rs.get("extra", 0.0) + (time.perf_counter() - _te) * 1000.0
            except Exception:  # noqa: BLE001
                pass
        elif operation.pool_transfers and 0 < kv_completed_pages < len(operation.hash_value):
            self._short_read_anchor_transfer(operation, kv_completed_pages)
        places_through(self, operation, results)

    def _short_read_anchor_armed(self) -> bool:
        """SA (NF y3v 5327bdfa17, PP0, pdflip-46-98): the arm below runs
        where the rank decides its own cut -- no attention-TP reduce in
        ``check_prefetch_progress`` (P's carrierless PP stages, tp 1). On a
        TP group the MIN over the ranks' hit pages would let one rank's
        state at its own anchor ride with another rank's state at a
        different depth; there the short read keeps its old answer."""
        if not envs.FLLIPER_PDFLIP_ENABLE_SHORT_READ_ANCHOR.get():
            return False
        if not self.short_read_anchor_consumer:
            return False
        group = self.tp_group
        if group is None:
            return True
        try:
            return int(torch.distributed.get_world_size(group=group)) <= 1
        except Exception:  # noqa: BLE001 - an unanswerable group is not alone
            return False

    def _short_read_anchor_transfer(self, operation, kv_completed_pages: int) -> None:
        """SA: a KV read that ended SHORT still reads the recurrent state at
        the deepest anchor INSIDE the pages that landed.

        THE BREAK (NF y3v 5327bdfa17, PP0, pdflip-46-98,
        prompt 54226): the probe held 823 pages, the read got 757 (48448
        tokens; READ-STAGES without an ``extra_ms`` term -- this branch was
        never entered), (b) cut the claim to the store's deepest mamba
        anchor inside them (``BELOW-ANCHOR read=48448 of 52672
        anchored=45824``) and inserted 45824 KV tokens -- with NO state,
        because the extra pools were skipped for any short read. Five
        seconds later PP0's own walk refused the node
        (``#904 ... refusers=MambaComponent:45824 why=MambaComponent:absent``),
        ``#TF TOLD-FIDELITY ... pp0_admissible=0`` put told=0 on the wire and
        all three stages re-prefilled 54226 tokens (37.7 s) although PP1 and
        PP2 had read the same 45824 WITH their state.

        THE RULE: ask the store for the deepest page <= kv_completed_pages at
        which every own pool is present (the same ``batch_exists_v2`` the
        registration probe asked, over the landed pages only), move the
        trailing keys there (mamba: exactly that page), cut the KV-indexed
        sidecars (QSA index) to the same pages, and read. The anchor that
        was READ is recorded on the operation
        (``_pdflip_short_anchor_pages``; 0 = no state could be read) and is
        this rank's anchor vote -- the cut lands on the page whose
        state is on the host, never on a page whose state was only seen.
        Host slots: the ones the registration already allocated for this
        read (one mamba slot, the KV rows' sidecar rows); nothing new."""
        if not self._short_read_anchor_armed():
            return
        own, host_pools = split_host_state_pools(self, operation.pool_transfers)
        if host_pools or not own:
            return  # a Form A worker's pools are the host's (tp > 1 anyway)
        hash_value = list(operation.hash_value)
        anchor_pages = 0
        try:
            from flliper.srt.mem_cache.hicache_storage import HiCacheStorageExtraInfo

            res = self.storage_backend.batch_exists_v2(
                hash_value[:kv_completed_pages], own, HiCacheStorageExtraInfo(prefix_keys=None)
            )
            anchor_pages = min(int(res.kv_hit_pages or 0), int(kv_completed_pages))
        except Exception:  # noqa: BLE001 - an unanswerable probe reads nothing
            logger.warning("SA short-read anchor probe failed for rid=%s",
                           getattr(operation, "request_id", "?"), exc_info=True)
            anchor_pages = 0
        ok = False
        results: dict = {}
        _te = time.perf_counter()
        if anchor_pages > 0:
            self._sync_trailing_keys(operation.pool_transfers, hash_value, anchor_pages)
            self._resolve_sidecar_derived_pool_transfers(operation)
            for t in operation.pool_transfers:
                if t.indices_from_pool == PoolName.KV:
                    t.keys = hash_value[:anchor_pages]
                    t.host_indices = operation.host_indices[: anchor_pages * self.page_size]
            try:
                results = self.storage_backend.batch_get_v2(own) or {}
                ok = all(
                    len(results.get(t.name, ())) > 0 and all(results.get(t.name, ()))
                    for t in own
                )
            except Exception:  # noqa: BLE001 - a failed read is an unread state
                logger.warning("SA short-read anchor read failed for rid=%s",
                               getattr(operation, "request_id", "?"), exc_info=True)
                ok = False
        try:
            from flliper.srt.managers.cache_controller import _read_stages

            _rs = _read_stages(operation)
            _rs["extra"] = _rs.get("extra", 0.0) + (time.perf_counter() - _te) * 1000.0
        except Exception:  # noqa: BLE001
            pass
        if ok:
            operation.pool_storage_result.update_extra_pool_hit_pages(results)
        operation._pdflip_short_anchor_pages = int(anchor_pages) if ok else 0
        n = getattr(self, "_sa_short_anchor_n", 0) + 1
        self._sa_short_anchor_n = n
        if n <= 16 or n % 256 == 0:
            logger.warning(
                "SA SHORT-READ ANCHOR rid=%s landed=%d of %d pages anchor=%d read=%s "
                "(n=%d): the recurrent state at the deepest anchor inside the landed "
                "pages is read, so the #257 cut resumes there instead of re-prefilling",
                getattr(operation, "request_id", "?"), int(kv_completed_pages),
                len(hash_value), int(anchor_pages), "ok" if ok else "none", n,
            )

    def _page_backup(self, operation):
        # Backup extra pools
        if operation.pool_transfers:
            self._resolve_sidecar_derived_pool_transfers(operation)
            # Blocker 5: a KV-row worker never writes the host's pools
            own, host_pools = split_host_state_pools(self, operation.pool_transfers)
            results = self.storage_backend.batch_set_v2(own) if own else {}
            results.update({t.name: [True] * len(t.keys or []) for t in host_pools})
            operation.pool_storage_result.update_extra_pool_hit_pages(results)

        if getattr(operation, "sidecar_only", False):
            # fnFL2x62: the KV pages of this operation are direct-written
            # arena slots, already complete in the store; only the plain
            # sidecars above had to be persisted. Ack every token.
            operation.completed_tokens = len(operation.hash_value) * self.page_size
            return

        # Backup kv pools
        super()._page_backup(operation)

    def _resolve_sidecar_derived_pool_transfers(self, operation):
        for transfer in operation.pool_transfers:
            if transfer.indices_from_pool is None:
                continue
            if transfer.indices_from_pool != PoolName.KV:
                source = next(
                    (
                        t
                        for t in operation.pool_transfers
                        if t.indices_from_pool is None
                        and t.name == transfer.indices_from_pool
                    ),
                    None,
                )
                if source is None:
                    raise AssertionError(
                        "Storage sidecar derived pool source missing: "
                        f"{transfer.name} from {transfer.indices_from_pool}."
                    )
                transfer.host_indices = source.host_indices
                if transfer.keys is None:
                    transfer.keys = source.keys
            else:
                transfer.host_indices = operation.host_indices
                if transfer.keys is None:
                    transfer.keys = operation.hash_value

    def _sync_trailing_keys(
        self,
        pool_transfers: list[PoolTransfer],
        all_hashes: list[str],
        kv_hit_pages: int,
    ) -> None:
        """Re-align trailing-page sidecar keys after KV hit truncation.

        When the storage hit is shorter than the original target prefix, each
        pool transfer's keys must be updated to the last N hashes of the actual
        hit range instead of the last N hashes of the original target range.
        For mamba (N=1) this is just the last hit page hash; for SWA (N>1) it
        is a sliding window of the last N hit pages.
        """
        for transfer in pool_transfers:
            if transfer.hit_policy != PoolHitPolicy.TRAILING_PAGES:
                continue
            trailing_n = len(transfer.keys) if transfer.keys else 1
            transfer.keys = all_hashes[max(0, kv_hit_pages - trailing_n) : kv_hit_pages]

    def _resolve_pool_transfers_allocation(
        self,
        extra_pools: Optional[list[PoolTransfer]],
        alloc_host: bool,
        kv_device_indices: Optional[torch.Tensor] = None,
        kv_host_indices: Optional[torch.Tensor] = None,
    ) -> Optional[list[PoolTransfer]]:
        """Auto-alloc host or device indices for PoolTransfers where they are None."""
        if not extra_pools:
            return None
        # (pool, free_fn, indices) for atomic rollback on failure.
        newly_allocated: list[tuple[PoolTransfer, Callable, torch.Tensor]] = []
        derived_transfers: list[PoolTransfer] = []

        def rollback_allocated() -> None:
            for prev_pool, prev_free_fn, prev_indices in newly_allocated:
                prev_free_fn(prev_indices)
                if alloc_host:
                    prev_pool.host_indices = None
                else:
                    prev_pool.device_indices = None

        for pool in extra_pools:
            if pool.indices_from_pool is not None:
                derived_transfers.append(pool)
                continue
            entry = self.mem_pool_host.entry_map.get(pool.name)
            if entry is None:
                # THE BOUND TIER CANNOT DESCRIBE THIS POOL. Both
                # other answers are wrong. Returning the transfer unresolved
                # hands a None index set to `move_indices` (the W38-B crash at
                # cache_controller.py:1217, and its write-side twin one line
                # below); dropping it silently moves the KV while this pool's
                # state stays behind and the tree calls the prefix RESIDENT --
                # a wrong ANSWER, which is worse than a crash. Refusing costs
                # one recompute, which is merely slow.
                #
                # This is reachable because a phase rebind REPLACES
                # `mem_pool_host` (hicache_phase_binding._stamp), and a bound
                # tier can be narrower than the transfers built against it.
                # (The TP pin at phase_flip_boot.py:2244-2273 carries KV AND
                # MAMBA; the earlier text here named a KV-only pin and a line
                # range that no longer exists.)
                # `check_pool_coverage` refuses that rebind now; this stays as
                # the class guard for every other way a tier can be narrower
                # than the transfers built against it.
                self._refuse_unresolvable_transfer(pool)
                rollback_allocated()
                return None
            if alloc_host:
                if pool.host_indices is not None:
                    continue
                if pool.device_indices is None:
                    self._refuse_unresolvable_transfer(pool)
                    rollback_allocated()
                    return None
                alloc_fn = entry.host_pool.alloc
                free_fn = entry.host_pool.free
                evict_fn = entry.host_evict_fn
                size = len(pool.device_indices)
            else:
                if pool.device_indices is not None:
                    continue
                if pool.host_indices is None:
                    self._refuse_unresolvable_transfer(pool)
                    rollback_allocated()
                    return None
                # device_alloc_fn / device_free_fn override entry.device_pool's
                # methods for pools whose device_pool is a raw KV pool (layout)
                # rather than an allocator (e.g. SWA).
                alloc_fn = entry.device_alloc_fn or entry.device_pool.alloc
                free_fn = entry.device_free_fn or entry.device_pool.free
                evict_fn = entry.device_evict_fn
                size = len(pool.host_indices)
            indices = alloc_fn(size)
            if indices is None and evict_fn:
                evict_fn(size)
                indices = alloc_fn(size)
            if indices is None:
                # Atomic rollback: free everything we successfully allocated.
                rollback_allocated()
                return None
            if alloc_host:
                pool.host_indices = indices
            else:
                pool.device_indices = indices
            newly_allocated.append((pool, free_fn, indices))

        # Assign indices to deferred pools from their source.
        for pool in derived_transfers:
            if pool.indices_from_pool == PoolName.KV:
                pool.host_indices = kv_host_indices
                pool.device_indices = kv_device_indices
                continue

            source = next(
                (
                    transfer
                    for transfer in extra_pools
                    if transfer.indices_from_pool is None
                    and transfer.name == pool.indices_from_pool
                ),
                None,
            )
            if source is None:
                rollback_allocated()
                return None
            pool.host_indices = source.host_indices
            pool.device_indices = source.device_indices

        # THE POST-CONDITION IS THE POINT OF THIS FUNCTION, so it is stated
        # here rather than discovered at cache_controller.py:1217 on boot
        # second 20. Contract: a returned list contains no unresolved index
        # set. Anything else is refused, and the callers (write():439,
        # load():554) already know how to give back what they took.
        for pool in extra_pools:
            if pool.host_indices is None or pool.device_indices is None:
                self._refuse_unresolvable_transfer(pool)
                rollback_allocated()
                return None
        return extra_pools

    def _refuse_unresolvable_transfer(self, pool: PoolTransfer) -> None:
        """Log one refusal, rate-limited.

        `match_prefix` re-derives the host hit every scheduler tick, so a
        refused load-back is RETRIED every tick for as long as the state stays
        on the host. The request still makes progress (it re-prefills the
        segment); what must not happen is one line per tick -- that is the
        449 MB/20 min flood class. First three, then every 200th, which is the
        cadence the stale-release routing above already uses.
        """
        n = getattr(self, "_unresolvable_transfer_refusals", 0) + 1
        self._unresolvable_transfer_refusals = n
        if n <= 3 or n % 200 == 0:
            logger.error(
                "#718/#847 POOL-SET MISMATCH: cannot resolve the '%s' transfer "
                "against the bound host tier (it describes %s; host=%s "
                "device=%s). Refusing the whole transfer set: moving the KV "
                "while this pool's state stays behind would leave the tree "
                "reporting a prefix as resident that is not, which is a wrong "
                "answer. These tokens are recomputed. (%d refusal(s) so far.)",
                pool.name,
                sorted(str(name) for name in self.mem_pool_host.entry_map),
                "set" if pool.host_indices is not None else "None",
                "set" if pool.device_indices is not None else "None",
                n,
            )
