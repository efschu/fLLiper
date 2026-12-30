"""formhp-linec-1112, B2 (an anchor read from L3 costs ~200 ms synchronously on the scheduler thread -- DISPATCH dispatch_ms 182-252, INTAKE prefetch_kvcache_ms 214-232, one 115 MB page's L3->L2 fill ~200 ms,
worst case ~1 s with the fallbacks).

PRIOR ART (searched before building): the HiCache storage prefetch (``UnifiedRadixCache.prefetch_from_storage`` / ``check_prefetch_progress``, the cache controller's prefetch IO thread; upstream sglang HiCache prefetch) is the asynchronous
L3 read with the request HELD until it lands (``ongoing_prefetch`` + the group ballot); the admission preload (FORMHP-PRELOAD, node host_hit -> device) moves a host state to the device by event. Neither can carry THIS read: the
prefetch registers a KV span through a group vote with collectives (the anchor-only case is KV already ON DEVICE, only its Mamba anchor in the store -- ``prefetch_from_storage`` finds no span to read), and the preload starts after the host
copy exists. What IS taken over unchanged: (1) the HOLD -- ``check_prefetch_progress`` answers False while a read is pending, so the existing drain + group ballot (MIN) keeps the request out of every rank's batch (no new collective, no
rank-local ``continue`` after the ballot); (2) a read thread like the prefetch IO thread. What is new is only the blob read itself moved off the scheduler thread: one daemon worker runs ``backend.batch_get_v2`` for a prepared
``PoolTransfer``; the scheduler thread allocates the read row before (``mp.alloc_read``) and attaches / frees after, never waits. No timer, no polling: the drain pass that already visits every waiting request harvests.
"""
from __future__ import annotations

import logging
import os
import queue
import sys
import threading
import time
from typing import Any, Dict, List, Optional

from flliper.srt.mem_cache import l3_returns as _returns  # qwen-1226: for whom a state is read (stdlib only)

logger = logging.getLogger(__name__)

ENV = "FLLIPER_PDFLIP_ANCHOR_READ_ASYNC"
ENV_TIMEOUT = "FLLIPER_PDFLIP_ANCHOR_ASYNC_TIMEOUT_S"
#: the match-time sites (intake + admission + fallback) are async; the S43 / tf_floor / S90b follower sites keep the synchronous read (PP floors are PP0's one verdict)
ASYNC_SITES = ("match", "match-shallower")
ENV_FLOW_MAX = "FLLIPER_PDFLIP_ANCHOR_FLOW_MAX_READS"
#: qwen-1224 (FORMHP-ANCHOR-KNOWN): 1 (default) = a state no tier's directory names and nobody of this process ever wrote is a miss at once; 0 = the disk is asked and the request held for it, as before
ENV_KNOWN = "FLLIPER_FORMHP_ANCHOR_KNOWN"
ENV_ATTACH_TIMEOUT = "FLLIPER_PDFLIP_ANCHOR_ATTACH_TIMEOUT_S"


def enabled(env=None) -> bool:
    e = os.environ if env is None else env
    return str(e.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def known_on(env=None) -> bool:
    e = os.environ if env is None else env
    return str(e.get(ENV_KNOWN, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def attach_async(env=None) -> bool:
    """B2-2: the H2D of the device attach (S90b / S109R) runs on the load stream and is committed at a later drain on the event, never waited for on the scheduler thread. ``FLLIPER_PDFLIP_ANCHOR_ATTACH_ASYNC=0`` = the synchronous copy."""
    e = os.environ if env is None else env
    return enabled(e) and str(e.get("FLLIPER_PDFLIP_ANCHOR_ATTACH_ASYNC", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def timeout_s(env=None) -> float:
    e = os.environ if env is None else env
    try:
        return max(0.5, float(e.get(ENV_TIMEOUT, "") or 10.0))
    except ValueError:
        return 10.0


def flow_max_reads(env=None) -> int:
    """formhp-z4wedge-1115 (boot 28fba5e798: 262144 reads of ONE anchor for three requests, the requests held for hours): the blob reads ONE request may start in
    its life -- past it the flow is given up and the request goes on without the anchor (``ANCHOR-FLOW-CAP``). Default 16 (a flow needs 1-4); 0 = no cap."""
    e = os.environ if env is None else env
    try:
        return max(0, int(float(e.get(ENV_FLOW_MAX, "") or 16)))
    except ValueError:
        return 16


def attach_timeout_s(env=None) -> float:
    """formhp-z4wedge-1115: a device attach whose copy event did not finish in this long is given up (the request is released, not held for ever). Default 30 s."""
    e = os.environ if env is None else env
    try:
        return max(0.01, float(e.get(ENV_ATTACH_TIMEOUT, "") or 30.0))
    except ValueError:
        return 30.0


def note_flow_cap(req, n: int) -> None:
    """Once per request: the flow was given up (named, counted)."""
    STATS["flow_capped"] = STATS.get("flow_capped", 0) + 1
    if not req.__dict__.get("_aor_cap_said"):
        req.__dict__["_aor_cap_said"] = True
        logger.warning("ANCHOR-FLOW-CAP rid=%s reads=%d: this request started %d anchor blob reads without an attach -- the flow is given up, the request is released and prefilled "
                       "without the anchor (FLLIPER_PDFLIP_ANCHOR_FLOW_MAX_READS; formhp-z4wedge-1115: 262144 reads of one anchor held three requests for hours)",
                       getattr(req, "rid", "?"), n, n)


def site_async(site: str) -> bool:
    return enabled() and str(site) in ASYNC_SITES


class Job:
    __slots__ = ("rid", "depth", "transfer", "backend", "t0", "done", "ok", "abandoned", "ms", "pool_name", "req", "tree_id", "reaped", "rows_freed")

    def __init__(self, rid: str, depth: int, transfer: Any, backend: Any, pool_name: Any):
        self.rid, self.depth, self.transfer, self.backend, self.pool_name = rid, int(depth), transfer, backend, pool_name
        self.t0 = time.monotonic()
        self.done = False
        self.ok = False
        self.abandoned = False
        self.ms = 0.0
        self.req = None            # the request the job belongs to (the reap clears its flow state)
        self.tree_id = None        # id of the tree whose read row this is (a foreign tree's job is no job)
        self.reaped = False        # review B2-1: the reap gave this job up (its row is freed / will be) -- never consumed
        self.rows_freed = False


def _ring(rid: str) -> None:
    """qwen-1224 (FORMHP-STATE-ONLY): the request waits for this read alone now (the store is not asked for K/V that stands in the tree), so a C++ loop that decodes beside it ends for it as for a store read
    (``formhp_round_run_sched.note_landing``: one dict read when no loop is armed). Any thread; never raises."""
    m = sys.modules.get("flliper.srt.speculative.formhp_round_run_sched")
    if m is None:
        return
    try:
        m.note_landing("prefetch", rid=rid)
    except Exception:  # noqa: BLE001 -- the read stands; the loop ends by its grant as before
        pass


class _Worker:
    def __init__(self):
        self._q: "queue.SimpleQueue[Optional[Job]]" = queue.SimpleQueue()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    def submit(self, job: Job) -> None:
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._loop, name="anchor-async-read", daemon=True)
                self._thread.start()
        self._q.put(job)

    def _loop(self) -> None:
        while True:
            job = self._q.get()
            if job is None:
                return
            t = time.perf_counter()
            ok = False
            try:
                with _returns.of(job.rid):
                    ok = bool((job.backend.batch_get_v2([job.transfer]) or {}).get(job.pool_name, [False])[0])
            except Exception as exc:  # noqa: BLE001 -- a failed read is an unread anchor, named once per failure
                logger.warning("ANCHOR-ASYNC read failed rid=%s depth=%d: %r", job.rid, job.depth, exc)
            job.ms = (time.perf_counter() - t) * 1000.0
            job.ok = ok
            job.done = True
            _HUNG[0] = False       # the worker answered: reads may be started again
            _ring(job.rid)


WORKER = _Worker()
_HUNG = [False]


def hung() -> bool:
    """review B2-4: the worker did not answer a read within the timeout -- no new read is started until it answers one."""
    return bool(_HUNG[0])


def mark_hung() -> None:
    _HUNG[0] = True
STATS: Dict[str, float] = {"submitted": 0, "ok": 0, "miss": 0, "abandoned": 0, "ms_sum": 0.0, "ms_max": 0.0}


def submit(job: Job) -> None:
    STATS["submitted"] += 1
    WORKER.submit(job)


def note_known(rid: str, depth: int) -> None:
    """The directories in memory answered (``UnifiedRadixCache._aor_known_absent``): counted, named for the first eight and at every power of two."""
    n = STATS["known_absent"] = int(STATS.get("known_absent", 0)) + 1
    if n <= 8 or (n & (n - 1)) == 0:
        logger.info("FORMHP-ANCHOR-KNOWN n=%d rid=%s depth=%d: neither the arena's nor the disk's directory names a state there and this server never wrote one -- nobody waits for the disk to say "
                    "the same (reads so far: %d found, %d not; %s=0 = asked, as before)", n, rid, int(depth), int(STATS["ok"]), int(STATS["miss"]), ENV_KNOWN)


def note_done(job: Job) -> None:
    """Scheduler-thread bookkeeping of a harvested job (counts + the named line)."""
    STATS["ok" if job.ok else "miss"] += 1
    STATS["ms_sum"] += job.ms
    if job.ms > STATS["ms_max"]:
        STATS["ms_max"] = job.ms
    n = int(STATS["ok"] + STATS["miss"])
    if n <= 16 or (n & (n - 1)) == 0:
        logger.info("ANCHOR-ASYNC read n=%d rid=%s depth=%d ok=%d read_ms=%.1f wait_ms=%.1f (the blob read ran on the anchor-async-read thread, the scheduler thread did not wait; held request = "
                    "check_prefetch_progress False until it landed) ok=%d miss=%d ms_sum=%.0f ms_max=%.1f",
                    n, job.rid, job.depth, int(job.ok), job.ms, (time.monotonic() - job.t0) * 1000.0, int(STATS["ok"]), int(STATS["miss"]), STATS["ms_sum"], STATS["ms_max"])
