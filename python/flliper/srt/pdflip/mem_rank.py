"""PDFLIP-MEM-RANK: one memory line per process, every 60 s, log only (MEMRANK-1015).

WHY IT EXISTS.  The NF host runs at MemAvailable 1.6-2.3 GiB (Shmem ~61 GiB,
Anon ~44-46 GiB).  The swap storm of 15.10. (45k major faults/s)
killed h16n by flip stall (proposal V2).
Host anon grew ~4 GiB in the first 2.5 h of boot ``...042125`` and NOBODY could
say which process grew: VictoriaMetrics has the host sums only, and the
``PDFLIP-HOST-CENSUS`` front line is a RECORD (max over boots) -- constant to
the digit for server_main/detokenizer over the whole boot -- not a live
sample.  The only per-rank series was ``PDFLIP-SLEEP-HOST-HEAP`` (RssAnon at a
sleep, i.e. the dormant minimum: 3 P ranks +160..+290 MiB, 3 D ranks +75 MiB
over 2.2 h = ~1.0 GiB of ~4) and ``PDFLIP-IDLE-CENSUS`` (idle moments only).

WHAT IT DOES.  A daemon thread per process wakes every
``FLLIPER_PDFLIP_MEM_RANK_S`` (60) seconds and logs ONE line::

    PDFLIP-MEM-RANK role=PP0 group=P rank=0 pid=.. up_s=.. rss_mib=.. anon_mib=..
        shmem_mib=.. file_mib=.. lck_mib=.. swap_mib=.. rss_peak_mib=..
        d_anon_mib_min=+.. threads=.. majflt=.. d_majflt=.. pyblocks=..
        malloc_use_mib=.. malloc_free_mib=.. pin_torch_mib=.. pin_torch_held_mib=.. pin_torch_active_mib=.. pin_posts_mib=..
        <structure gauges: n_tree_dev=.. n_tail_jobs=.. ...> top=name:len,..
        cost_ms=..

* ``anon_mib`` / ``shmem_mib`` / ``file_mib`` / ``lck_mib`` / ``swap_mib``:
  ``/proc/self/status`` (RssAnon / RssShmem / RssFile / VmLck / VmSwap).  VmLck
  is the process's pinned (mlocked) host memory; Shmem is the arena share.
  ``swap_mib`` names the process the kernel is swapping out.
* ``pyblocks`` (``sys.getallocatedblocks``) vs ``malloc_use_mib`` /
  ``malloc_free_mib`` (glibc ``mallinfo2``: bytes in use vs free-but-held) tell
  a LEAK (blocks and in-use grow) from FRAGMENTATION (in-use flat, free grows,
  anon grows) -- the one question a plain RssAnon series cannot answer.
* ``pin_torch_mib`` / ``pin_torch_held_mib``: torch's pinned-host caching
  allocator -- BOTH carry the HELD bytes (``allocated_bytes.current`` = active
  + cached): what the allocator actually keeps is the size that counts.
  The checked-out ``active_bytes.current`` stays on the line as
  ``pin_torch_active_mib`` (the drift measure: it grows upward on torch 2.11,
  measured 1103: active 128205 MiB against held 3435 MiB); it only backs
  ``pin_torch_mib`` up when HELD is the absent key. An absent key prints
  ``-1``, never 0.  ``pin_posts_mib``: the sum of the process's registered
  PLANNED pinned host posts (``pinned_host_budget``, ``requested_bytes``),
  not the bytes actually pinned.
* structure gauges: the long-lived tables that could grow with requests or
  flips -- radix tree nodes (device / host LRU lists), the tail registry,
  tail hand-off writers/captures, hand-back claims, PLE pending, anchors, A2
  lost-rows settle counters (orphaned pages), the RefLedger tables (slots,
  bytes, outstanding references), memory-saver pool lists, and the front's
  request / flip tables.  Plus ``top=``: the six biggest container attributes
  of the process's main object, so a table nobody listed still shows up.

HARD PROPERTIES (each one has a test):

* LOCAL.  No collective, no ZMQ, no RPC, no ``torch.distributed``: the thread
  reads ``/proc/self``, ``len()`` of Python containers (atomic under the GIL)
  and one ``mallinfo2``.  It decides NOTHING and writes NO state -- the law
  "ranks never disagree" has nothing to bite on, since no rank's behaviour
  depends on this line.
* NEVER RAISES.  Every reader is guarded; a failed gauge prints ``-1`` and the
  rest of the line stands.  A failed thread start is logged once and ignored.
* CHEAP.  Tens of microseconds for ``/proc`` and ``len()``; ``mallinfo2`` walks
  the free chunks of every arena, so the line carries its own ``cost_ms``.
* Default ON.  ``FLLIPER_PDFLIP_MEM_RANK=0`` switches it off.

Pure stdlib at import; torch is only looked up in ``sys.modules``.
"""

from __future__ import annotations

import ctypes
import logging
import os
import sys
import threading
import time
from collections import deque
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

MARKER = "PDFLIP-MEM-RANK"
MIB = float(1 << 20)
TOP_N = 6
#: a container attribute is named in ``top=`` only from this length on
TOP_MIN_LEN = 32

_CONTAINERS = (dict, list, set, frozenset, deque)


# --------------------------------------------------------------------------
# readers (each one guarded; -1 = unreadable)
# --------------------------------------------------------------------------
_STATUS_KEYS = (b"VmRSS:", b"RssAnon:", b"RssShmem:", b"RssFile:", b"VmLck:", b"VmSwap:",
                b"VmHWM:", b"Threads:")


def read_status(path: str = "/proc/self/status") -> Dict[str, int]:
    """``{key: kB}`` of the keys above (``Threads`` is a count). Missing = absent."""
    out: Dict[str, int] = {}
    try:
        with open(path, "rb") as fh:
            for raw in fh:
                if raw.startswith(_STATUS_KEYS):
                    k, _, v = raw.partition(b":")
                    out[k.decode()] = int(v.split()[0])
    except (OSError, ValueError, IndexError):
        pass
    return out


def read_group(root: str = "/sys/fs/cgroup") -> Optional[Tuple[int, int]]:
    """``(anon, swap)`` bytes of the whole container (cgroup v2), or None. Processes forked from one template (srt/rank_template.py) share pages: each one's ``anon_mib`` counts them, the
    kernel's sum for the group has them once. ``swap`` includes shared memory that is swapped out."""
    try:
        with open(root + "/memory.stat", "rb") as fh:
            anon = next(int(z.split()[1]) for z in fh if z.startswith(b"anon "))
        with open(root + "/memory.swap.current", "rb") as fh:
            return anon, int(fh.read())
    except (OSError, ValueError, StopIteration, IndexError):
        return None


def read_majflt(path: str = "/proc/self/stat") -> int:
    """Cumulative major page faults of this process (``/proc/self/stat`` field 12)."""
    try:
        with open(path, "rb") as fh:
            raw = fh.read()
        # comm may hold spaces/parens: split after the LAST ')'
        rest = raw[raw.rindex(b")") + 2:].split()
        return int(rest[9])  # field 12 = index 9 after pid, comm, state
    except (OSError, ValueError, IndexError):
        return -1


class _Mallinfo2(ctypes.Structure):
    _fields_ = [(n, ctypes.c_size_t) for n in (
        "arena", "ordblks", "smblks", "hblks", "hblkhd", "usmblks", "fsmblks",
        "uordblks", "fordblks", "keepcost")]


_MALLINFO2: Any = False  # False = not looked up yet, None = unavailable


def read_malloc() -> Optional[Tuple[int, int]]:
    """``(in_use_bytes, free_bytes)`` of the glibc heap (``mallinfo2``), or None.

    in_use = ``uordblks + hblkhd`` (arenas + mmapped chunks), free = ``fordblks``
    (free chunks the allocator still holds -- what ``malloc_trim`` could hand
    back, or what fragmentation keeps). ``read_malloc_keep`` has ``keepcost``:
    the free space at the TOP of the heap, what a trim can release at once."""
    global _MALLINFO2
    try:
        if _MALLINFO2 is False:
            fn = getattr(ctypes.CDLL(None), "mallinfo2", None)
            if fn is not None:
                fn.restype = _Mallinfo2
                fn.argtypes = []
            _MALLINFO2 = fn
        if _MALLINFO2 is None:
            return None
        mi = _MALLINFO2()
        _LAST_KEEPCOST[0] = int(mi.keepcost)
        return int(mi.uordblks) + int(mi.hblkhd), int(mi.fordblks)
    except Exception:  # noqa: BLE001 -- an instrument never takes a process down
        _MALLINFO2 = None
        return None


_LAST_KEEPCOST = [-1]  # keepcost of the last read_malloc() (bytes), -1 = none


def read_pyblocks() -> int:
    try:
        return int(sys.getallocatedblocks())
    except Exception:  # noqa: BLE001
        return -1


# --------------------------------------------------------------------------
# formhp-memrank-1028: heap walks under the GIL wait for a resident heap
# --------------------------------------------------------------------------
#: ``sys.getallocatedblocks()`` (CPython 3.12 ``_PyInterpreterState_GetAllocatedBlocks``) reads the header of EVERY pymalloc
#: pool -- one page per pool -- with the GIL held; ``gc.get_objects()`` touches every tracked object. With the process's heap
#: in swap each page is a major fault and every other Python thread of the process (the scheduler's) stands still for the
#: whole walk. formb156 (72410cec5, ``boot_..._1028_185531``): PDFLIP-MEM-RANK cost_ms 1.1-2.8 s on all three ranks once
#: swap_mib reached ~2 GB on the peers (anon resident 28-165 MiB of 1.4 GB malloc in use; 12 ms at up_s=60, swap 290 MiB);
#: each probe sat right before a prefill collect stall -- probes 1725/1665/1869 ms "tokens=1536
#: collect_ms=2580.0"; probes 2373/2436/2650 ms collect_ms=4589. Measured on this host
#: (cgroup MemoryMax 400M, 1 GB of small objects, 818 MB swapped): getallocatedblocks 7937 ms, 62769 major faults, a second
#: Python thread stood still 7938 ms; mallinfo2 (GIL released, free chunks only) 0.4 ms, 5 faults, the thread ran on.
#: The walk runs only while the process's swap stays below this many MiB (0 = never skip).
try:
    HEAP_WALK_SWAP_MIB = max(0.0, float(os.environ.get("FLLIPER_HEAP_WALK_SWAP_MIB", "64")))
except (TypeError, ValueError):
    HEAP_WALK_SWAP_MIB = 64.0
#: a walk that took longer than this (resident pages, but a big heap) pauses the next ones for HEAP_WALK_BACKOFF_S
HEAP_WALK_SLOW_MS = 100.0
HEAP_WALK_BACKOFF_S = 600.0


def heap_walk_skip(swap_kib: Optional[int]) -> Optional[str]:
    """formhp-memrank-1028: why a GIL-held heap walk must not run now (None = it may): the process has more than
    HEAP_WALK_SWAP_MIB in swap (``/proc/self/status`` VmSwap, kB)."""
    if HEAP_WALK_SWAP_MIB <= 0 or swap_kib is None:
        return None
    if int(swap_kib) > HEAP_WALK_SWAP_MIB * 1024.0:
        return f"swap:{int(swap_kib) // 1024}"
    return None


#: the real keys of torch 2.11's pinned-HOST caching allocator
#: (``torch.cuda.memory.host_memory_stats``): ``active_bytes.current`` = bytes of the
#: blocks checked out to callers (what is USED), ``allocated_bytes.current`` = bytes of
#: pinned blocks the allocator OWNS (active + cached = what is HELD).  The host
#: allocator has NO ``reserved_bytes`` (that key exists only on the device allocator).
PIN_TORCH_ACTIVE_KEY = "active_bytes.current"
PIN_TORCH_HELD_KEY = "allocated_bytes.current"


def read_pinned_torch() -> Optional[Tuple[int, int]]:
    """``(active, held)`` bytes of torch's pinned-host caching allocator, or None.

    ``-1`` in a slot = that key is absent (an empty dict -- no pinned allocation yet,
    CPU-only torch -- or a torch whose key names changed): never a default 0, which
    would look like a plausible reading.  Only when torch is already imported (never
    imports it)."""
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    try:
        st = torch.cuda.memory.host_memory_stats()
        act = st.get(PIN_TORCH_ACTIVE_KEY)
        held = st.get(PIN_TORCH_HELD_KEY)
        return (int(act) if act is not None else -1, int(held) if held is not None else -1)
    except Exception:  # noqa: BLE001
        return None


def read_pinned_posts() -> Optional[int]:
    """Sum of the registered pinned-host posts of this process, or None."""
    mod = sys.modules.get("flliper.srt.mem_cache.pinned_host_budget")
    if mod is None:
        return None
    try:
        return sum(int(getattr(p, "nbytes", 0)) for p in list(getattr(mod, "_registered", {}).values()))
    except Exception:  # noqa: BLE001
        return None


# --------------------------------------------------------------------------
# structure gauges
# --------------------------------------------------------------------------
def _len(obj: Any) -> int:
    return len(obj)


def _sumlen(obj: Any) -> int:
    # list(...) is one atomic C call under the GIL: no "changed size during iteration"
    return sum(len(v) for v in list(obj.values()))


def _ints(obj: Any) -> Tuple[int, ...]:
    return tuple(int(x) for x in list(obj))


#: (name, module, attribute, mode).  Resolved lazily through ``sys.modules``:
#: a table whose module this process never imported is absent from the line.
#: Every attribute is a module-level table keyed per request / flip / slot --
#: the candidates of the leak scan.
MODULE_GAUGES: Tuple[Tuple[str, str, str, str], ...] = (
    # the tail registry (tail_adopt): per-rid jobs, agreed tails, installs, skip plans
    ("tail_jobs", "flliper.srt.pdflip.tail_adopt", "_JOBS", "len"),
    ("tail_agreed", "flliper.srt.pdflip.tail_adopt", "_AGREED", "len"),
    ("tail_t_first", "flliper.srt.pdflip.tail_adopt", "_T_FIRST", "len"),
    ("tail_verifying", "flliper.srt.pdflip.tail_adopt", "_VERIFYING", "len"),
    ("tail_deferred", "flliper.srt.pdflip.tail_adopt", "_CONSUME_DEFERRED", "len"),
    ("tail_installs", "flliper.srt.pdflip.tail_adopt", "PENDING_INSTALLS", "len"),
    ("tail_skip_plans", "flliper.srt.pdflip.tail_adopt", "SKIP_PLANS", "len"),
    # tail hand-off writers / captures
    ("tailho_writers", "flliper.srt.pdflip.tail_handoff", "_WRITERS", "len"),
    ("tailho_inflight", "flliper.srt.pdflip.tail_handoff", "_INFLIGHT", "len"),
    ("tailho_captures", "flliper.srt.pdflip.tail_handoff", "_CAPTURES", "len"),
    ("handback_origin", "flliper.srt.pdflip.handback_claim", "_ORIGIN", "len"),
    ("ple_pending", "flliper.srt.pdflip.ple_state", "PENDING", "len"),
    ("short_read_held", "flliper.srt.pdflip.short_read", "_HELD", "len"),
    ("short_read_more", "flliper.srt.pdflip.short_read", "_MORE", "len"),
    ("twin_shared", "flliper.srt.pdflip.twin_anchor", "_SHARED", "len"),
    ("twin_status", "flliper.srt.pdflip.twin_anchor", "_STATUS", "len"),
    ("lost_seen", "flliper.srt.pdflip.handoff_pending", "_LOST_SEEN", "len"),
    ("prefix_trace_seen", "flliper.srt.pdflip.prefix_trace", "_walk_seen", "len"),
    ("vote_why", "flliper.srt.managers.tp_match_floor", "_VOTE_WHY", "len"),
    ("stale_repeat", "flliper.srt.managers.tp_match_floor", "_STALE_REPEAT", "len"),
    ("admission_wait", "flliper.srt.managers.tp_match_floor", "_ADMISSION_WAIT", "len"),
    ("fill_adopt_seen", "flliper.srt.managers.pp_admission_congruence", "_FILL_ADOPT_SEEN", "len"),
    ("producer_ledger", "flliper.srt.mem_cache.producer_phase_census", "_ledger", "len"),
    ("producer_arrived", "flliper.srt.mem_cache.producer_phase_census", "_arrived", "len"),
    ("producer_tokens", "flliper.srt.mem_cache.producer_phase_census", "_prefill_producer_tokens", "len"),
    ("producer_gen_phases", "flliper.srt.mem_cache.producer_phase_census", "_gen_phases", "len"),
    # A2 lost-rows settle: [calls, pages re-pointed, pages ORPHANED]
    ("a2_settle", "flliper.srt.mem_cache.pool_host.arena_pool", "_LOST_SETTLED", "ints"),
    # open eviction candidates per arena file (slot -> generation)
    ("arena_evict_gens", "flliper.srt.mem_cache.storage.file.hicache_arena", "_EVICT_GENS", "sumlen"),
    ("arena_ledgers", "flliper.srt.mem_cache.storage.file.hicache_arena", "_LEDGERS", "len"),
    # memory-saver pool lists, weight-exchange host buffers
    ("tag_pools", "flliper.srt.managers.pdflip_memory_saver", "_TAG_MEM_POOLS", "len"),
    ("kept_pools", "flliper.srt.managers.pdflip_memory_saver", "_KEPT_TRANSIENT_POOLS", "len"),
    ("stepped_pools", "flliper.srt.managers.pdflip_memory_saver", "_STEPPED_OUT_POOLS", "len"),
    ("seq_host_buf", "flliper.srt.pdflip.weight_exchange_bounce", "_SEQ_HOST_BUF", "len"),
    ("seq_stage", "flliper.srt.pdflip.weight_exchange_bounce", "_SEQ_STAGE", "len"),
    ("tms_suspended", "flliper.srt.managers.pdflip_memory_saver", "_TMS_SUSPENDED", "len"),
)

_MODES: Dict[str, Callable[[Any], Any]] = {"len": _len, "sumlen": _sumlen, "ints": _ints}


def module_gauges() -> List[Tuple[str, Callable[[], Any]]]:
    """The module-table gauges whose module is imported in this process."""
    out: List[Tuple[str, Callable[[], Any]]] = []
    for name, modname, attr, mode in MODULE_GAUGES:
        mod = sys.modules.get(modname)
        if mod is None or not hasattr(mod, attr):
            continue
        fn = _MODES[mode]

        def _get(mod=mod, attr=attr, fn=fn):
            return fn(getattr(mod, attr))

        out.append((name, _get))
    return out


def _path(root: Any, dotted: str) -> Any:
    cur = root
    for part in dotted.split("."):
        cur = getattr(cur, part)
    return cur


def _lru_nodes(lists_attr: str) -> Callable[[Any], int]:
    """Nodes in a tree's LRU lists: ``sum(len(lru.cache))`` over the components.

    A node sits in the LRU list of every component it holds, so the sum counts
    a node once per component; the growth is what matters, not the absolute."""

    def _get(sched: Any) -> int:
        lists = _path(sched, "tree_cache." + lists_attr)
        return sum(len(l.cache) for l in list(lists.values()))

    return _get


def _tree_len(attr: str) -> Callable[[Any], int]:
    def _get(sched: Any) -> int:
        return len(_path(sched, "tree_cache." + attr))

    return _get


def _ledger_slots(_: Any = None) -> int:
    mod = sys.modules.get("flliper.srt.mem_cache.storage.file.hicache_arena")
    return sum(int(l.held.numel()) for l in list(mod._LEDGERS.values()))


def _ledger_bytes(_: Any = None) -> int:
    mod = sys.modules.get("flliper.srt.mem_cache.storage.file.hicache_arena")
    return sum(int(l.held.numel() * l.held.element_size() + l.gen.numel() * l.gen.element_size())
               for l in list(mod._LEDGERS.values()))


def _ledger_held(_: Any = None) -> int:
    """References THIS process holds on arena slots (sum of the ledger's ``held``).

    Taken without blocking the ledger's lock: a busy ledger reads as -1."""
    mod = sys.modules.get("flliper.srt.mem_cache.storage.file.hicache_arena")
    total = 0
    for led in list(mod._LEDGERS.values()):
        if not led.lock.acquire(False):
            return -1
        try:
            # MEMRANK-1015 A7: a numpy VIEW of the CPU tensor (shared memory, no copy):
            # numpy's sum is single-threaded, torch's ``.sum()`` may start an OMP team
            # from this daemon thread.
            try:
                total += int(led.held.numpy().sum(dtype="int64"))
            except Exception:  # noqa: BLE001 -- no numpy view: the tensor sum
                total += int(led.held.sum())
        finally:
            led.lock.release()
    return total


def ledger_gauges() -> List[Tuple[str, Callable[[], Any]]]:
    if sys.modules.get("flliper.srt.mem_cache.storage.file.hicache_arena") is None:
        return []
    return [("reflg_slots", _ledger_slots), ("reflg_bytes", _ledger_bytes), ("reflg_held", _ledger_held)]


#: object gauges per process kind: (name, getter(owner))
SCHEDULER_GAUGES: Tuple[Tuple[str, Callable[[Any], Any]], ...] = (
    ("tree_dev", _lru_nodes("lru_lists")),
    ("tree_host", _lru_nodes("host_lru_lists")),
    ("waiting", lambda s: len(s.waiting_queue)),
    ("running", lambda s: len(s.running_batch.reqs)),
    ("anchor_only", _tree_len("_pdflip_anchor_only_ids")),
    ("retired_prefetch", _tree_len("_retired_prefetch_attempts")),
    ("ongoing_wt", _tree_len("ongoing_write_through")),
    ("ongoing_lb", _tree_len("ongoing_load_back")),
    ("ongoing_backup", _tree_len("ongoing_backup")),
    # PP only: sends posted and not yet joined (bounded by the lap drain; a growth here is a leak)
    ("pp_pending_sends", lambda s: sum(len(v) for v in list(s._pp_pending_sends.values()))),
)
FRONT_GAUGES: Tuple[Tuple[str, Callable[[Any], Any]], ...] = tuple(
    (n, (lambda o, a=a: len(getattr(o, a))))
    for n, a in (
        ("queue", "queue"), ("ready_for_d", "_ready_for_d"), ("x_exact_rid", "_x_exact_rid"),
        ("flip_log", "flip_log"), ("x_requeues", "_x_requeues"), ("exact_tokens", "exact_tokens"),
        ("dormant_image", "dormant_image"), ("d_parked", "_d_parked"), ("resume_ms_log", "_resume_ms_log"),
        ("d_seats_live", "_d_seats_live"), ("x_grants", "_x_grants"), ("front_price", "_front_price"),
        ("rvp_bodies", "_rvp_bodies"), ("rvp_requeue", "_rvp_requeue"), ("rvp_ended", "_rvp_ended"),
        ("dc_tasks", "_dc_tasks"), ("p_cost_tasks", "_p_cost_tasks"),
    )
)
TOKENIZER_GAUGES: Tuple[Tuple[str, Callable[[Any], Any]], ...] = tuple(
    (n, (lambda o, a=a: len(getattr(o, a))))
    for n, a in (
        ("rid_to_state", "rid_to_state"), ("asyncio_tasks", "asyncio_tasks"),
        ("dump_requests", "dump_request_list"), ("lora_refs", "lora_ref_cache"),
    )
)
DETOKENIZER_GAUGES: Tuple[Tuple[str, Callable[[Any], Any]], ...] = tuple(
    (n, (lambda o, a=a: len(getattr(o, a))))
    for n, a in (("decode_status", "decode_status"),)
)

KIND_GAUGES: Dict[str, Tuple[Tuple[str, Callable[[Any], Any]], ...]] = {
    "scheduler": SCHEDULER_GAUGES,
    "front": FRONT_GAUGES,
    "tokenizer": TOKENIZER_GAUGES,
    "detokenizer": DETOKENIZER_GAUGES,
}


def top_containers(obj: Any, n: int = TOP_N, min_len: int = TOP_MIN_LEN) -> List[Tuple[str, int]]:
    """The ``n`` biggest container attributes of ``obj`` (depth 1), len >= ``min_len``."""
    rows: List[Tuple[str, int]] = []
    try:
        items = list(vars(obj).items())
    except TypeError:
        return rows
    for name, val in items:
        if isinstance(val, _CONTAINERS):
            try:
                ln = len(val)
            except Exception:  # noqa: BLE001
                continue
            if ln >= min_len:
                rows.append((name, ln))
    rows.sort(key=lambda r: (-r[1], r[0]))
    return rows[:n]


def _fmt_gauge(val: Any) -> str:
    if isinstance(val, tuple):
        return "/".join(str(int(v)) for v in val)
    return str(int(val))


# --------------------------------------------------------------------------
# the probe
# --------------------------------------------------------------------------
class MemRankProbe:
    """One process's memory line. ``line()`` is pure of side effects but the
    delta bookkeeping; the thread is a separate concern (``start``)."""

    def __init__(self, role: str, group: str = "", rank: int = -1, kind: str = "",
                 owner: Any = None, extra: Sequence[Tuple[str, Callable[[], Any]]] = ()):
        self.role = role
        self.group = group or os.environ.get("FLLIPER_PDFLIP_GROUP", "") or "?"
        self.rank = rank
        self.kind = kind
        self.owner = owner
        self.extra = list(extra)
        self.t0 = time.monotonic()
        self._last_t: Optional[float] = None
        self._last_anon_kib: Optional[int] = None
        self._last_majflt: Optional[int] = None
        self.lines = 0
        #: formhp-memrank-1028: the last pyblocks walk's ms and when it ran (the slow-walk backoff); skips counted
        self._py_ms: Optional[float] = None
        self._py_t: Optional[float] = None
        self._py_last = -1
        self.py_skips = 0
        self.stop = threading.Event()

    # -- gauges ------------------------------------------------------------
    def _gauges(self) -> List[Tuple[str, str]]:
        out: List[Tuple[str, str]] = []
        calls: List[Tuple[str, Callable[[], Any]]] = []
        calls.extend(module_gauges())
        calls.extend(ledger_gauges())
        calls.extend(self.extra)
        if self.owner is not None:
            for name, fn in KIND_GAUGES.get(self.kind, ()):
                calls.append((name, (lambda fn=fn: fn(self.owner))))
        for name, fn in calls:
            try:
                out.append((name, _fmt_gauge(fn())))
            except (AttributeError, KeyError):
                continue  # this process has no such table (another tree / form): absent, not -1
            except Exception:  # noqa: BLE001 -- a failed gauge prints -1, the line stands
                out.append((name, "-1"))
        return out

    # -- the line ----------------------------------------------------------
    def _pyblocks(self, swap_kib: Optional[int], now: float) -> Tuple[int, str]:
        """formhp-memrank-1028: ``sys.getallocatedblocks()`` only while it cannot page the heap in under the GIL --
        the process's swap below HEAP_WALK_SWAP_MIB, and no slow walk (> HEAP_WALK_SLOW_MS) within HEAP_WALK_BACKOFF_S.
        A skipped walk prints the last value (``-1`` before the first) and names why."""
        why = heap_walk_skip(swap_kib)
        if why is None and self._py_ms is not None and self._py_ms > HEAP_WALK_SLOW_MS and self._py_t is not None \
                and now - self._py_t < HEAP_WALK_BACKOFF_S:
            why = "slow:%.0f" % self._py_ms
        if why is not None:
            self.py_skips += 1
            return self._py_last, " pyblocks_skip=%s(n=%d)" % (why, self.py_skips)
        t = time.perf_counter()
        self._py_last = read_pyblocks()
        self._py_ms = (time.perf_counter() - t) * 1000.0
        self._py_t = now
        return self._py_last, ""

    def line(self) -> str:
        c0 = time.perf_counter()
        now = time.monotonic()
        st = read_status()
        anon_kib = st.get("RssAnon")
        majflt = read_majflt()
        c_proc = time.perf_counter()
        pyblocks, py_note = self._pyblocks(st.get("VmSwap"), now)
        c_py = time.perf_counter()
        if anon_kib is None or self._last_anon_kib is None or self._last_t is None:
            d_anon = float("nan")
        else:
            d_anon = (anon_kib - self._last_anon_kib) / 1024.0 / max(1e-9, (now - self._last_t) / 60.0)
        d_maj = (majflt - self._last_majflt) if (majflt >= 0 and self._last_majflt is not None
                                                   and self._last_majflt >= 0) else -1

        def _mib(key: str) -> str:
            v = st.get(key)
            return "-1" if v is None else "%.1f" % (v / 1024.0)

        parts = [
            "role=%s group=%s rank=%d pid=%d up_s=%d" % (self.role, self.group, self.rank, os.getpid(),
                                                         int(now - self.t0)),
            "rss_mib=%s anon_mib=%s shmem_mib=%s file_mib=%s lck_mib=%s swap_mib=%s rss_peak_mib=%s" % (
                _mib("VmRSS"), _mib("RssAnon"), _mib("RssShmem"), _mib("RssFile"), _mib("VmLck"),
                _mib("VmSwap"), _mib("VmHWM")),
            "d_anon_mib_min=%+.2f threads=%d majflt=%d d_majflt=%d pyblocks=%d%s" % (
                d_anon, st.get("Threads", -1), majflt, d_maj, pyblocks, py_note),
        ]
        g = read_group() if self.role == "tokenizer" else None
        if g is not None:
            parts.append("group_anon_mib=%.0f group_swap_mib=%.0f" % (g[0] / MIB, g[1] / MIB))
        ma = read_malloc()
        c_ma = time.perf_counter()
        ma_u, ma_f = (("%.1f" % (ma[0] / MIB)), ("%.1f" % (ma[1] / MIB))) if ma else ("-1", "-1")
        keep = _LAST_KEEPCOST[0]
        parts.append("malloc_use_mib=%s malloc_free_mib=%s malloc_keep_mib=%s" % (
            ma_u, ma_f, "%.1f" % (keep / MIB) if ma and keep >= 0 else "-1"))
        pt = read_pinned_torch()
        pp = read_pinned_posts()
        act, held = pt if pt is not None else (-1, -1)
        # hostram-audit-1103 point 6: the sized post is the HELD bytes. torch
        # 2.11's ``active_bytes.current`` drifts upward (audited boot
        # 1103_214945: active 128205 MiB against held 3435 MiB in 21 min --
        # above the host's whole RAM, and active > held is not possible), so
        # it only backs the sized field up when HELD is the absent key.
        # the drifting active counter stays on the line as ``pin_torch_active_mib``
        # so the drift itself remains measurable (review 1104 T2)
        sized = held if held >= 0 else act
        pt_s = "%.1f" % (sized / MIB) if sized >= 0 else "-1"
        pt_h = "%.1f" % (held / MIB) if held >= 0 else "-1"
        pt_a = "%.1f" % (act / MIB) if act >= 0 else "-1"
        parts.append("pin_torch_mib=%s pin_torch_held_mib=%s pin_torch_active_mib=%s pin_posts_mib=%s" % (
            pt_s, pt_h, pt_a, "%.1f" % (pp / MIB) if pp is not None else "-1"))
        c_pin = time.perf_counter()
        for name, val in self._gauges():
            parts.append("n_%s=%s" % (name, val))
        c_g = time.perf_counter()
        top = top_containers(self.owner) if self.owner is not None else []
        parts.append("top=%s" % (",".join("%s:%d" % r for r in top) if top else "-"))
        c_end = time.perf_counter()
        # formhp-memrank-1028: the cost by part -- proc / pyblocks (GIL, pool walk) / malloc (mallinfo2, GIL released) /
        # pinned / gauges / top -- so a slow line names what was slow
        parts.append("cost_ms=%.2f cost_parts=proc:%.1f,pyblocks:%.1f,malloc:%.1f,pin:%.1f,gauges:%.1f,top:%.1f" % (
            (c_end - c0) * 1000.0, (c_proc - c0) * 1e3, (c_py - c_proc) * 1e3, (c_ma - c_py) * 1e3,
            (c_pin - c_ma) * 1e3, (c_g - c_pin) * 1e3, (c_end - c_g) * 1e3))
        self._last_t, self._last_anon_kib, self._last_majflt = now, anon_kib, majflt
        self.lines += 1
        return MARKER + " " + " ".join(parts)


# --------------------------------------------------------------------------
# switches and the thread
# --------------------------------------------------------------------------
def enabled() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_PDFLIP_MEM_RANK.get())
    except Exception:  # noqa: BLE001
        return os.environ.get("FLLIPER_PDFLIP_MEM_RANK", "1").strip().lower() not in ("0", "false", "off", "no")


def period_s() -> float:
    try:
        from flliper.srt.environ import envs

        return float(envs.FLLIPER_PDFLIP_MEM_RANK_S.get())
    except Exception:  # noqa: BLE001
        try:
            return float(os.environ.get("FLLIPER_PDFLIP_MEM_RANK_S", "60"))
        except ValueError:
            return 60.0


#: formhp-rankcensus-1129 (351): ONE census a process, this many seconds after its start (0 = none) -- what a rank's heap holds once the boot is
#: through. Z1E02 (2b7d38f0c3) 29.11., the server at rest: 19 853 MiB of the container lie in the swap, and it is the PROCESSES'
#: memory, not the form ring (SwapPss: TP0 4372, TP3 3009, TP4 2964, TP1 2628, TP2 2588, detokenizer 1012, launcher 887 + 958 MiB); every
#: rank holds ~2.1 GiB in malloc ("PDFLIP-MEM-RANK role=TP1 ... anon_mib=117.1 ... swap_mib=2670.3 ... malloc_use_mib=2131.9", TP2 2130,
#: TP3 2213, TP4 2126, TP0 4151) that it never touches again. The line names the torch CPU tensors by (dtype, shape) with the owner of the
#: biggest group, and the big anonymous blocks no tensor explains (formhp_hostmem.torch_cpu_census / big_anon_maps: metadata only, no page
#: of the data is read).
#: OFF unless it is asked for. ``gc.get_objects()`` from this thread takes a reference to every tracked object, also to a tuple another thread is
#: still filling: ``tuple(<iterator>)`` then finds two references when it cuts the tuple to size, and THAT thread gets ``SystemError: ...
#: tupleobject.c ...: bad argument to internal function``. The scheduler ended on it. A measurement on request, never beside a server at work.
CENSUS_ENV = "FLLIPER_PDFLIP_MEM_RANK_CENSUS_S"
CENSUS_AT_S = 0.0
CENSUS_MARKER = "PDFLIP-MEM-RANK-CENSUS"


def census_at_s() -> float:
    try:
        return max(0.0, float(os.environ.get(CENSUS_ENV, "") or CENSUS_AT_S))
    except ValueError:
        return CENSUS_AT_S


def census_line(role: str, rank: int, up_s: float) -> str:
    """(351) the one census line of this process. Never raises (a failed reader says so in the line)."""
    try:
        from flliper.srt import formhp_hostmem as _hm

        c = _hm.torch_cpu_census(top=8, min_bytes=1 << 20, owner=True)
        mal = read_malloc()
        if c is None:
            return "%s role=%s rank=%d pid=%d up_s=%d torch not loaded" % (CENSUS_MARKER, role, int(rank), os.getpid(), int(up_s))
        maps = _hm.big_anon_maps(min_bytes=64 << 20, top=8, owned=c.get("owned") or (), resident=True)
        top = " ".join("%s x%d=%.0f" % (name, int(n), float(nb) / MIB) for name, n, nb in c.get("top") or ()) or "-"
        if maps:
            blocks = " ".join("%.0f(res %.0f)%s" % (float(sz) / MIB, float(res) / MIB if res >= 0 else -1.0, "" if lab == "?" else "=" + lab)
                              for (sz, lab), res in zip(maps.get("top") or (), maps.get("resident") or ())) or "-"
            maps_txt = "anon_blocks_ge_64mib n=%d mib=%.0f top=[%s]" % (int(maps.get("n", 0)), float(maps.get("bytes", 0)) / MIB, blocks)
        else:
            maps_txt = "anon_blocks unreadable"
        return ("%s role=%s rank=%d pid=%d up_s=%d malloc_use_mib=%s malloc_free_mib=%s | torch_cpu n=%d mib=%.0f top=[%s] owner_of_biggest=%s | %s | "
                "cost_ms=%.1f (one census a process, %s s after its start; %s=0 = none; formhp-rankcensus-1129)"
                % (CENSUS_MARKER, role, int(rank), os.getpid(), int(up_s),
                   "-1" if mal is None else "%.0f" % (float(mal[0]) / MIB), "-1" if mal is None else "%.0f" % (float(mal[1]) / MIB),
                   int(c.get("n", 0)), float(c.get("bytes", 0)) / MIB, top, str(c.get("owner", "-"))[:300], maps_txt,
                   float(c.get("cost_ms", 0.0)), "%.0f" % census_at_s(), CENSUS_ENV))
    except Exception as exc:  # noqa: BLE001 -- an instrument
        return "%s role=%s rank=%d pid=%d census failed: %s: %s" % (CENSUS_MARKER, role, int(rank), os.getpid(), type(exc).__name__, str(exc)[:160])


def formstore_traffic() -> List[str]:
    """formhp-formstore-traffic-1129 (353): the traffic lines of this process's form stores (formhp_formstore.traffic_lines). [] for a process
    that never loaded the module (front, tokenizer, detokenizer: nothing is imported here) and whenever the reader fails."""
    out: List[str] = []
    # (357) + the swap mailbox's use line of this process (formhp_swap_cascade.mailbox_use_lines), by the same rule
    for name, attr in (("flliper.srt.layers.moe.formhp_formstore", "traffic_lines"), ("flliper.srt.layers.moe.formhp_swap_cascade", "mailbox_use_lines")):
        mod = sys.modules.get(name)
        fn = getattr(mod, attr, None) if mod is not None else None
        if not callable(fn):
            continue
        try:
            out.extend(str(x) for x in fn())
        except Exception:  # noqa: BLE001 -- an instrument
            continue
    return out


_lock = threading.Lock()
_probe: Optional[MemRankProbe] = None


def current() -> Optional[MemRankProbe]:
    return _probe


def start(role: str, *, group: str = "", rank: int = -1, kind: str = "", owner: Any = None,
          extra: Sequence[Tuple[str, Callable[[], Any]]] = (),
          log: Optional[Callable[[str], Any]] = None,
          period: Optional[float] = None) -> Optional[MemRankProbe]:
    """Start this process's memory-line thread (idempotent; None when switched off).

    ``kind`` picks the object gauges (``scheduler`` / ``front`` / ``tokenizer`` /
    ``detokenizer``), ``owner`` is the object they read. ``log`` overrides the
    sink (the front passes its own logger)."""
    global _probe
    try:
        if not enabled():
            return None
        with _lock:
            if _probe is not None:
                return _probe
            per = float(period if period is not None else period_s())
            if per <= 0:
                return None
            probe = MemRankProbe(role, group=group, rank=rank, kind=kind, owner=owner, extra=extra)
            sink = log or logger.info

            def _run() -> None:
                from flliper.srt.formhp_bg_pin import safe_pin_background_thread  # formhp-pinning-1027

                safe_pin_background_thread("pdflip-mem-rank")
                t_start, census_due = time.monotonic(), census_at_s()
                while not probe.stop.wait(per):
                    try:
                        sink(probe.line())
                    except Exception:  # noqa: BLE001 -- the instrument never ends the process
                        pass
                    try:                             # (353) the form rings' traffic with the file, one line a store that moved
                        for ln in formstore_traffic():
                            sink(ln)
                    except Exception:  # noqa: BLE001
                        pass
                    if census_due > 0.0 and time.monotonic() - t_start >= census_due:
                        census_due = 0.0             # (351) once
                        try:
                            sink(census_line(role, rank, time.monotonic() - t_start))
                        except Exception:  # noqa: BLE001
                            pass

            th = threading.Thread(target=_run, name="pdflip-mem-rank", daemon=True)
            th.start()
            _probe = probe
        return probe
    except Exception as exc:  # noqa: BLE001
        try:
            logger.warning("%s thread not started: %r", MARKER, exc)
        except Exception:  # noqa: BLE001
            pass
        return None


def _reset_for_tests() -> None:
    global _probe
    with _lock:
        if _probe is not None:
            _probe.stop.set()
        _probe = None
