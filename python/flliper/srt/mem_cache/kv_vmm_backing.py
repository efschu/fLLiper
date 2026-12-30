from __future__ import annotations

import time as _time
import bisect
import contextlib
import ctypes
import dataclasses
import logging
import os
import sys
import tempfile
import threading
import time
import weakref
from math import prod
from operator import itemgetter
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.utils.cpp_extension
from torch.cuda.memory import CUDAPluggableAllocator

if TYPE_CHECKING:
    from .memory_pool import KvBufferDesc

logger = logging.getLogger(__name__)

#: kv-vmm-extentindex-1129 (370): an extent is (start, size, handle); the lists are kept ascending by START and asked by bisection
_REL = itemgetter(0)

#: what giving memory back is made of (:meth:`KvVmmArena.back_clock`): the pages that went, and the seconds in every kind of call it takes -- ``card`` = the wait for the card in front of them, ``unmap`` =
#: cuMemUnmap, ``cover`` / ``access`` = cuMemMap / cuMemSetAccess of the replacement page, ``release`` = cuMemRelease
BACK_PARTS = ("pages", "card", "unmap", "cover", "access", "release")
#: ds41-1229 FORMHP-VMM-BACK-RUNS (default ON, also in the switch file, read at every give-back): pages that lie side by side go together (:meth:`KvVmmArena._unmap_release_run`); 0 = every page by itself
BACK_RUNS_ENV = "FLLIPER_FORMHP_VMM_BACK_RUNS"


def back_runs_on() -> bool:
    return str(os.environ.get(BACK_RUNS_ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


#: (370) the running clock of the corridor probe in front of every cuMemCreate (``_corridor_preempt``: the card's floor + one free-memory
#: read): {ms, n} of this process, and what the last CREATE-PROBE line said. Measured in the server's container (image Z1E15, 29.11.):
#: ``corridor_floor_for_current_device`` alone is 11.3 ms a call on a rank that can import the corridor guard -- it lists every card through
#: NVML (``nvmlDeviceGetMaxClockInfo`` 2.5 ms a card). How many creates pay that, no line said.
CREATE_PROBE = {"ms": 0.0, "n": 0, "said_t": 0.0, "said_n": 0, "said_ms": 0.0}
CREATE_PROBE_SAY_S = 60.0


def _create_probe_note(dt_ms: float) -> None:
    """Count one probe; at most one line a minute names how many creates this process issued and what their probes cost."""
    c = CREATE_PROBE
    c["ms"] += dt_ms
    c["n"] += 1
    now = _time.perf_counter()
    if now - c["said_t"] < CREATE_PROBE_SAY_S:
        return
    n, ms = c["n"] - c["said_n"], c["ms"] - c["said_ms"]
    c["said_t"], c["said_n"], c["said_ms"] = now, c["n"], c["ms"]
    logger.info(
        "kv-vmm: CREATE-PROBE pid=%d: %d cuMemCreate(s) since the last line, %.1f ms in the corridor probe in front of them (%.2f ms each; "
        "totals n=%d ms=%.0f; (371) readings taken %d, creates that stood on a reading %d, %s=%.0f ms) -- kv-vmm-extentindex-1129 (370) "
        "instrument, at most one line a minute%s",
        os.getpid(), n, ms, ms / max(n, 1), c["n"], c["ms"], CORRIDOR_PROBE_STATS["read"], CORRIDOR_PROBE_STATS["stood"],
        CORRIDOR_PROBE_ENV, _corridor_probe_ttl_s() * 1e3,
        f"; FORMHP-KV-VMM-LATE-RETURN torch's unused blocks went back {LATE_RETURN['ran']} time(s), at the runtime line it would have been "
        f"{LATE_RETURN['at_line']}" if _late_return_on() else "",
    )

_drv = None


def _driver():
    global _drv
    if _drv is None:
        from cuda.bindings import driver

        _drv = driver
    return _drv


def _check(result, label: str):
    drv = _driver()
    err = result[0] if isinstance(result, tuple) else result
    if err != drv.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{label} failed: {err}")
    return result[1] if isinstance(result, tuple) and len(result) > 1 else None


#: Below this much torch slack the preemption is not worth its cost: spending
#: ``empty_cache`` to recover a few MiB re-warms the allocator for nothing, and
#: on a walk that is genuinely short it would fire on every commit step.
_CORRIDOR_MIN_SLACK_BYTES = 64 * 1024 * 1024
_CORRIDOR_OFF_SAID = False

#: main-1224 FORMHP-KV-VMM-LATE-RETURN: on a Form B rank torch's unused blocks go back to the driver when a page does not fit any more, not at the
#: ledger's runtime line (1 836 MiB there, 1 044 of them for peaks that are not running). The 422B's night run of 24.12.: 1 633 times in 13 minutes
#: with 888 to 1 834 MiB free and pages of 2 MiB, up to 126 a second on the page thread beside the decode -- and nothing came back: the blocks lay in
#: the graphs' own pools, which ``empty_cache`` does not touch, so the very next page asked again. 0 = that line, as before.
LATE_RETURN_ENV = "FLLIPER_FORMHP_KV_VMM_LATE_RETURN"
#: per device: the unused bytes the last ``empty_cache`` left in torch's pools. Only what has come on top since can come back.
_LEFT_BEHIND: Dict[object, int] = {}
#: returns that ran / those the runtime line would have asked for (one a page below it, while torch holds unused blocks)
LATE_RETURN = {"ran": 0, "at_line": 0, "said_t": 0.0}


def _late_return_on() -> bool:
    return (os.environ.get("FLLIPER_FORMHP", "0") or "0").strip().lower() in ("1", "true", "yes", "on") and (
        os.environ.get(LATE_RETURN_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _no_second_try_bytes() -> int:
    """What stays at the driver beside a page: the most this process ever asks the driver for at one go WITHOUT a second try behind it.

    torch's own allocations need nothing here: refused, the allocator gives its unused blocks back and asks again; a copy's buffer is one of
    them, and a page has its own second try (:func:`_mem_create_reclaiming`). ``cublasCreate`` has none: the first matrix product of every new
    thread takes cuBLAS's pool straight from the driver, and refused it ends the request with blocks by the gigabyte in torch's cache
    (``formhp_pf_overlap``: the start that died of it, and the 52.5 MiB measured on the 5090). A kernel's code and the driver's own tables are
    smaller: 4 MiB is the largest jump of the driver's memory while serving, over three starts of the 95B."""
    m = sys.modules.get("flliper.srt.formhp_pf_overlap")
    return int(m.cublas_default_pool_bytes()) if m is not None else 0


def _runtime_line_bytes() -> int:
    """The line the pages kept before (for the count beside the new rule); 0 without a ledger."""
    try:
        m = sys.modules.get("flliper.srt.formhp_vram_ledger")
        return int(m.runtime_line_mib(0)) << 20 if m is not None else 0
    except Exception:  # noqa: BLE001 -- a count
        return 0


def _corridor_law_floor_bytes() -> int:
    """The corridor law floor in bytes, or 0 when the preemption is disabled.

    Read per call rather than cached at import: the arena is built long before
    the first flip, and a value frozen at import time cannot be corrected by a
    boot that sets the variable later. The read is a dict lookup.

    This is the LAW floor (1024 MiB), deliberately NOT
    ``FLLIPER_CORRIDOR_FLOOR_MIB`` (1536), which is the admission gate's ARMING
    floor and carries a margin on top of the law. Preempting on the arming
    floor here would spend the allocator cache on a walk that was never going
    to break the law.
    """
    if _late_return_on():
        return max(1, _no_second_try_bytes())
    # 656: read through the ONE declaration rather than re-implementing the
    # env read with a private "1024" fallback here. Three modules had their
    # own copy, so the law could be moved for one and not the others -- a
    # divergence with no symptom until a breach is judged twice and answered
    # differently. Still read per call, for the reason above.
    # REFUTER FINDING 6 (2026-09-09): the law is no longer rig-wide.
    # ``corridor_law_bytes`` is the flat stated law; the floor THIS card is
    # actually graded against is the awake group's measured transient plus the
    # operator's reserve, and on this rig those differ by 239 MiB between two
    # cards. Preempting against a number 239 MiB away from the one the guard
    # enforces is the same two-floors defect at a third site. THE FLOOR, not
    # the verdict floor: this decides whether to spend the allocator cache
    # before crossing, and the -20 % grading tolerance is not a licence to
    # cross. Falls back to the flat law if the derivation cannot run -- the
    # preempt must never break a restore walk.
    # v100lend-peer-1110 (contract P1): PACKAGE-RELATIVE, and a module loaded BY PATH (the V100 peer's expert arena, ``python -I``, no flliper) has no
    # package to reach it through -> no corridor floor there: the preemption is off, said ONCE by name (never a silent fallback)
    try:
        from ..managers.corridor_guard import (
            corridor_floor_for_current_device,
            corridor_law_bytes,
        )
    except ImportError as exc:
        global _CORRIDOR_OFF_SAID
        if not _CORRIDOR_OFF_SAID:
            _CORRIDOR_OFF_SAID = True
            logger.info(
                "kv-vmm: corridor preemption OFF (corridor_guard not importable here: %s) -- a commit that would cross the law floor is not preceded by "
                "an empty_cache; the OUT_OF_MEMORY retry stays",
                exc,
            )
        return 0

    try:
        return int(corridor_floor_for_current_device().mib) * (1 << 20)
    except Exception:  # noqa: BLE001 -- a probe must never break the walk
        return corridor_law_bytes()


#: kv-vmm-probeahead-1129 (371): how long one corridor reading stands for the creates behind it (ms; 0 = every create reads, the form before),
#: and the room above the floor inside which every create reads again.
CORRIDOR_PROBE_ENV = "FLLIPER_KV_VMM_CORRIDOR_PROBE_MS"
CORRIDOR_PROBE_MARGIN_BYTES = 256 * 1024 * 1024
#: per current CUDA device: [perf_counter of the reading, floor bytes (<= 0 = the preemption is off here), free bytes left by the creates since,
#: main-1224: free bytes below which the runtime line would have had torch's blocks back at this page (0 = it would not)]
_CORRIDOR_SEEN: Dict[object, List[float]] = {}
#: counters of this process: readings taken / creates that stood on a reading
CORRIDOR_PROBE_STATS = {"read": 0, "stood": 0}


def _corridor_probe_ttl_s() -> float:
    try:
        return max(float(os.environ.get(CORRIDOR_PROBE_ENV, "50") or 0.0), 0.0) / 1e3
    except ValueError:
        return 0.05


def _corridor_device_key() -> object:
    try:
        return int(torch.cuda.current_device())
    except Exception:  # noqa: BLE001 -- no device to tell apart: one key
        return None


def _corridor_stands(step: int) -> bool:
    """kv-vmm-probeahead-1129 (371). THE METAL (boot ..._7625742643_1129_184003.D.log, image Z1E16, v100a's way home): "kv-vmm:
    CREATE-PROBE pid=981: 7205 cuMemCreate(s) since the last line, 3413.4 ms in the corridor probe in front of them (0.47 ms each; totals
    n=36440 ms=17905)" and, per way home, "3585 granule(s) newly backed: create 1789 | ... of 'create' 1695 ms reading the card's free memory":
    the create itself is 0.03 ms a granule, the probe in front of it sixteen times that -- 1.7 s of every PF2b request, to learn 3600 times
    that a card with gigabytes free is not about to cross its floor.

    THE RULE. One reading (the card's floor + its free memory) stands for the creates of the next CORRIDOR_PROBE_ENV ms (default 50) on
    the same device, each of which takes its own bytes off the free figure -- as long as what is left stays CORRIDOR_PROBE_MARGIN_BYTES above
    the floor. Inside that margin, behind the time, on another device, or after a reading that had to act: every create reads again, as
    before. What a foreign allocation takes inside 50 ms is not seen until the next reading; the margin stands for it, and the line this
    probe guards is a planning line (soft at run time) -- the driver's own OUT_OF_MEMORY retry below is untouched.
    True = this create needs no reading."""
    ttl = _corridor_probe_ttl_s()
    if ttl <= 0.0:
        return False
    c = _CORRIDOR_SEEN.get(_corridor_device_key())
    if c is None or _time.perf_counter() - c[0] >= ttl:
        return False
    if c[1] <= 0:          # the preemption is off on this device (no floor): nothing to read for
        CORRIDOR_PROBE_STATS["stood"] += 1
        return True
    if c[2] - int(step) >= c[1] + CORRIDOR_PROBE_MARGIN_BYTES:
        c[2] -= int(step)
        CORRIDOR_PROBE_STATS["stood"] += 1
        LATE_RETURN["at_line"] += int(c[2] < c[3])
        return True
    return False


def _corridor_note(floor: int, free: Optional[int], at_line: float = 0.0) -> None:
    """A reading was taken: it stands for the creates behind it (``free`` None = it must not: the next create reads)."""
    key = _corridor_device_key()
    CORRIDOR_PROBE_STATS["read"] += 1
    if free is None:
        _CORRIDOR_SEEN.pop(key, None)
    else:
        _CORRIDOR_SEEN[key] = [_time.perf_counter(), float(floor), float(free), float(at_line)]


def _corridor_preempt(step: int, label: str, reclaim: Optional[callable]) -> None:
    """Spend torch's cache BEFORE a commit that would cross the corridor law.

    THE DEFECT THIS CLOSES, measured on metal (2026-08-12,
    PP1 on a 3080). ``_mem_create_reclaiming`` below already knows the exact
    remedy -- torch sits on reserved-but-unused blocks that the arena needs as
    RAW driver pages, and ``empty_cache`` returns them. Its trigger, however,
    is ``CUDA_ERROR_OUT_OF_MEMORY``: it fires when free memory reaches ZERO.
    The corridor law floor is 1024 MiB ABOVE zero, so a restore walk marching
    down in 8-24 MiB commit steps crosses the law long before anything refuses,
    and the remedy never runs.

    That is not hypothetical. A ``pp_to_tp`` cutover entered on the law with
    3006 MiB free, drew a 2066 MiB transient through this very path, and sat at
    **940 MiB free for 1.5 s** -- 84 MiB under the law. The seam census recorded
    ``slack=1054`` at the trough: torch was holding 1054 MiB of cached blocks
    throughout, more than enough to have kept the walk legal, and nothing asked
    for them because nothing had failed yet.

    So the trigger moves from "the driver refused" to "the next commit would
    cross the law", and the remedy is unchanged. Properties that matter:

    * **Rank-local.** No collective is entered and no group verdict is
      consumed, so this cannot split a group decision (register laws 14, 15).
      Every rank makes the same KIND of decision on its own card's numbers.
    * **It does not shrink the pool.** The bytes come from torch's cache, which
      by definition nothing is using; the KV pool's capacity is untouched
      (register law 13 -- a smaller pool is never the fix).
    * **The common path is one driver read.** ``mem_get_info`` is the same call
      the seam census already makes at every stage boundary.
    * **It preempts rather than recovers**, which is the whole point: a walk
      that has already crossed the law cannot be un-crossed by a later reclaim.

    Silent by design when it does nothing. When it acts it says so once per
    commit, because a mechanism that cannot be shown to have fired is
    indistinguishable from one that is never reached.
    """
    if _corridor_stands(step):     # (371) a reading of the last 50 ms on this device still says "far above the floor"
        return
    floor = _corridor_law_floor_bytes()
    if floor <= 0:
        _corridor_note(0, 0)
        return
    try:
        free, _total = torch.cuda.mem_get_info()
    except Exception:  # noqa: BLE001 -- a probe must never break the walk
        _corridor_note(floor, None)
        return
    late = _late_return_on()
    line = _runtime_line_bytes() if late else 0
    if line > 0:                     # counted beside it: the line had torch's blocks back at every page below it, while torch holds unused ones
        try:
            line = line if int(torch.cuda.memory_reserved()) - int(torch.cuda.memory_allocated()) >= _CORRIDOR_MIN_SLACK_BYTES else 0
        except Exception:  # noqa: BLE001 -- a count
            line = 0
        LATE_RETURN["at_line"] += int(free - int(step) < line)
    if free - int(step) >= floor:
        _corridor_note(floor, int(free) - int(step), line)
        return
    _corridor_note(floor, None)    # at the floor: whatever happens below, the next create reads for itself
    try:
        reserved = int(torch.cuda.memory_reserved())
        allocated = int(torch.cuda.memory_allocated())
    except Exception:  # noqa: BLE001
        return
    slack = reserved - allocated
    if late:
        slack -= _LEFT_BEHIND.get(_corridor_device_key(), 0)      # the last return has shown that these do not come back
    if slack < _CORRIDOR_MIN_SLACK_BYTES:
        # Nothing worth spending. The walk proceeds and the census records
        # where it went: an unfundable walk is a REAL finding about the
        # configuration, and hiding it behind pointless cache churn would
        # remove the evidence that the budget is too tight.
        return
    if late:
        LATE_RETURN["ran"] += 1
        if LATE_RETURN["ran"] == 1 or _time.perf_counter() - LATE_RETURN["said_t"] >= CREATE_PROBE_SAY_S:
            LATE_RETURN["said_t"] = _time.perf_counter()
            logger.warning("FORMHP-KV-VMM-LATE-RETURN %s: a page of %d bytes beside %d MiB free does not fit over the %d MiB that get no second try; torch gives %d MiB of unused blocks back first "
                           "(n=%d, at the runtime line it would have been %d)", label, int(step), int(free) >> 20, floor >> 20, slack >> 20, LATE_RETURN["ran"], LATE_RETURN["at_line"])
    else:
        logger.warning(
            "%s: committing %d bytes would leave %d MiB free, below the %d MiB "
            "corridor law floor. Releasing torch's cached blocks FIRST (%d MiB of "
            "slack held, reserved %.2f GiB / allocated %.2f GiB). This is the "
            "same reclaim the OUT_OF_MEMORY path takes, moved ahead of the "
            "crossing instead of after the refusal.",
            label,
            int(step),
            (free - int(step)) // (1024 * 1024),
            floor // (1024 * 1024),
            slack // (1024 * 1024),
            reserved / (1 << 30),
            allocated / (1 << 30),
        )
    try:
        if _blocks_back() and late:
            _LEFT_BEHIND[_corridor_device_key()] = max(0, int(torch.cuda.memory_reserved()) - int(torch.cuda.memory_allocated()))
        if reclaim is not None:
            freed = reclaim()
            if freed:
                logger.warning(
                    "%s: released %.2f GiB of parked handles as well, ahead of "
                    "the corridor crossing.",
                    label,
                    freed / (1 << 30),
                )
    except Exception as err:  # noqa: BLE001 -- the walk owns the no-return path
        logger.warning("%s: corridor preemption failed: %s", label, err)


#: FORMHP-RESERVE: what the owner of the card keeps free for others is held against a page where pages are made. Who lays memory looks first whether it is there, and between his look and his page another thread
#: may take it (a level of expert rows, a chunk of a conversation): the look here and the page are one, for everybody who says :func:`leaving`
_LEAVES = threading.local()
_LOOK_AND_TAKE = threading.RLock()
#: per device: [when the driver was read, what it had then less the pages made here since]
_LEFT: Dict[object, List[float]] = {}


class PageKept(RuntimeError):
    """The driver has the page, and it is part of what the owner of the card keeps free for others."""


@contextlib.contextmanager
def leaving(nbytes: int) -> Iterator[None]:
    """Pages this thread makes in here leave ``nbytes`` of the card with the driver, or are not made (:class:`PageKept`). 0 = what the driver has is there to be taken, as outside."""
    before = getattr(_LEAVES, "n", 0)
    _LEAVES.n = max(before, int(nbytes))
    try:
        yield
    finally:
        _LEAVES.n = before


class _LetGoFirst(BaseException):
    """torch's unused blocks are wanted by a thread that holds :data:`_LOOK_AND_TAKE` (no error: :func:`_mem_create_reclaiming` lets go, gives them back and comes again)."""


def _owing(ask: str) -> bool:
    """formhp_blocking_sync, where this process has it (this file is also loaded by its path, without the package around it: there nobody owes the card a word)."""
    m = sys.modules.get("flliper.srt.formhp_blocking_sync")
    return True if m is None else bool(getattr(m, ask)())


def note_poison(where: str, exc: BaseException) -> None:
    """An error of the card that is survived here is counted and named, and whoever has to know hears of it when the context is gone (formhp_swallowed, where this process has it: see :func:`_owing`)."""
    m = sys.modules.get("flliper.srt.formhp_swallowed")
    if m is not None:
        m.note_poison(where, exc)


def may_empty_card() -> bool:
    return _owing("may_empty_card")


def nothing_owed() -> bool:
    return _owing("nothing_owed")


def _blocks_back() -> bool:
    """torch's unused blocks go back to the driver. That waits for the card, the card may wait for a word of the scheduler's thread, and that thread for the lock: nobody does it with the lock in his hand.
    -> have they gone back just now? A page thread beside a scheduler's thread that hands the card words does not do it at all (formhp_blocking_sync.may_empty_card): it holds locks of its callers as well, and the
    scheduler's thread takes those in every round. The page is refused then, as where torch has nothing to give back; the scheduler's thread gives the blocks back in its next turn (:func:`give_blocks`), and whoever
    wanted the page beside the rounds asks again."""
    turn = getattr(_LEAVES, "turn", 0)
    if turn == 1:
        raise _LetGoFirst()
    if turn == 2:                                                # (they went back between the two turns, for this very page, or could not)
        return False
    if not may_empty_card():
        _WANTED["n"] += 1
        _WANTED["blocks"] = True                                 # (last: who sees it finds the rest)
        return False
    torch.cuda.empty_cache()
    return True


#: a page thread was refused a page and could not give torch's unused blocks back itself: how often, and how often the scheduler's thread did it for him
_WANTED: Dict[str, Any] = {"blocks": False, "n": 0, "given": 0}


def blocks_wanted() -> bool:
    return _WANTED["blocks"]


def give_blocks() -> int:
    """In a turn of the scheduler's thread, which holds nothing: torch's unused blocks go back to the driver, for a page thread that was refused a page (:func:`_blocks_back`). The card gets the word it waits for in front of
    it, so this waits a round at the most. -> bytes; 0 = there are none worth it, or (it is asked again in the next turn) the word is not due yet."""
    if not _WANTED["blocks"]:
        return 0
    try:
        key, had = _corridor_device_key(), int(torch.cuda.memory_reserved())
        if had - int(torch.cuda.memory_allocated()) - _LEFT_BEHIND.get(key, 0) < _CORRIDOR_MIN_SLACK_BYTES:
            _WANTED["blocks"] = False
            return 0
        if not nothing_owed():
            return 0
        _WANTED["blocks"] = False                                # (in front of it: who is refused meanwhile is heard in the next turn)
        t0 = _time.perf_counter()
        torch.cuda.empty_cache()
        left = int(torch.cuda.memory_reserved())
        _LEFT_BEHIND[key] = max(0, left - int(torch.cuda.memory_allocated()))
        _WANTED["given"] += 1
        if _WANTED["given"] <= 8 or _WANTED["given"] % 64 == 0:
            logger.warning("FORMHP-KV-VMM-BLOCKS a page thread was refused a page by the driver: %d MiB of torch's unused blocks went back on the scheduler's thread in %.1f ms (no. %d, %d page(s) refused so far)", max(0, had - left) >> 20,
                           (_time.perf_counter() - t0) * 1e3, _WANTED["given"], _WANTED["n"])
        return max(0, had - left)
    except Exception as exc:  # noqa: BLE001 -- a remedy: the page stays refused
        _WANTED["blocks"] = False
        logger.warning("FORMHP-KV-VMM-BLOCKS torch's unused blocks could not be given back: %s: %s", type(exc).__name__, str(exc)[:160])
        return 0


def _leave(step: int, keep: int, label: str, reclaim: Optional[callable]) -> None:
    """``step`` bytes more may be made and ``keep`` stay (:data:`_LOOK_AND_TAKE` held), the parked handles given back first if they are needed for it. One reading of the driver stands for the pages of the next moment as
    long as it is far above the line (:func:`_corridor_stands`). torch's unused blocks are not asked for here: giving them back waits for the card, the card may wait for a word of the scheduler's thread, and that one for
    this lock. Who cannot do without the page gives them back himself, on the scheduler's thread (formhp_talks, formhp_reserve)."""
    key, now = _corridor_device_key(), _time.perf_counter()
    seen = _LEFT.get(key)
    if seen is not None and now - seen[0] < _corridor_probe_ttl_s() and seen[1] - step >= keep + CORRIDOR_PROBE_MARGIN_BYTES:
        seen[1] -= step
        return
    free = 0
    for again in (True, False):
        try:
            free = int(torch.cuda.mem_get_info()[0])
        except Exception as exc:  # noqa: BLE001 -- nobody can say: the driver refuses what it has not got
            note_poison("the look in front of a page", exc)
            return
        if free - step >= keep:
            _LEFT[key] = [now, float(free - step)]
            return
        _LEFT.pop(key, None)
        if not again or reclaim is None or not reclaim():
            break
    raise PageKept(f"{label}: a page of {step} bytes would leave {max(0, free - step) >> 20} MiB on the card, {keep >> 20} MiB of it are kept free for other programs by its owner")


def _mem_create_reclaiming(step: int, prop, label: str = "cuMemCreate", reclaim: Optional[callable] = None):
    """:func:`_create_reclaiming`, beside what has to stay free (:func:`leaving`)."""
    keep = int(getattr(_LEAVES, "n", 0))
    if keep <= 0:
        return _create_reclaiming(step, prop, label, reclaim)
    turn = 1
    while True:
        try:
            with _LOOK_AND_TAKE:
                _LEAVES.turn = turn
                try:
                    _leave(int(step), keep, label, reclaim)      # (the second time too: others may have been here in between)
                    return _create_reclaiming(step, prop, label, reclaim)
                finally:
                    _LEAVES.turn = 0
        except _LetGoFirst:
            turn = 2                                             # (it is raised in the first turn only)
            _LEFT.pop(_corridor_device_key(), None)              # (what the last look saw is not there: the second turn looks itself)
        try:
            if _blocks_back():
                _LEFT_BEHIND[_corridor_device_key()] = max(0, int(torch.cuda.memory_reserved()) - int(torch.cuda.memory_allocated()))
        except Exception as exc:  # noqa: BLE001 -- a remedy: the second turn decides
            logger.warning("%s: torch.cuda.empty_cache() failed (%s: %s); asking for the page again without it.", label, type(exc).__name__, str(exc)[:120])


def _create_reclaiming(
    step: int,
    prop,
    label: str = "cuMemCreate",
    reclaim: Optional[callable] = None,
):
    """``cuMemCreate``, and on OUT_OF_MEMORY reclaim torch's cache and retry.

    THE COMPETITION THIS RESOLVES, measured on metal (2026-08-09,
    rank 1 on a 3080). The arena allocates RAW DRIVER memory:
    ``cuMemCreate`` can only be served by physical pages the driver holds
    free. torch's caching allocator, by design, does NOT return freed
    blocks to the driver -- it keeps them reserved for its own reuse. A
    long prefill grows that reserve and never gives it back, so the free
    physical memory the arena can see SHRINKS over the life of the
    process even though nothing is actually using the pages.

    The phase flip is where that bites. ``_build_kv_backing_swap``
    releases the source pool's pages and immediately commits the
    destination's, and its comment asserted the restore "cannot fail for
    want of memory" because boot sized the budget for max(PP, TP). That
    reasoning holds only against a static allocator. Under the acceptance
    load it was false: the flip died with

        RuntimeError: cuMemCreate failed: CUDA_ERROR_OUT_OF_MEMORY

    inside restore_backing, taking the whole server down via SIGQUIT --
    a crash whose root is that torch was SITTING on the pages, not that
    the card lacked them.

    ``empty_cache`` returns exactly those unused-but-reserved blocks to
    the driver, which is the one reclaim that makes an arena commit
    possible. It costs nothing on the happy path (only reached after a
    real OOM) and costs a re-warm of torch's cache when it does fire --
    which is strictly better than losing the instance. If the retry still
    fails, the error is genuine and propagates unchanged.
    """
    drv = _driver()
    # PREEMPT THE CORRIDOR CROSSING BEFORE THE COMMIT, not after a refusal.
    # The OUT_OF_MEMORY branch below is the same remedy at a trigger 1024 MiB
    # too late: it waits for the driver to refuse, and the corridor law is
    # broken long before anything is refused. See ``_corridor_preempt``.
    _tp = _time.perf_counter()
    _corridor_preempt(step, label, reclaim)
    _create_probe_note((_time.perf_counter() - _tp) * 1e3)
    result = drv.cuMemCreate(step, prop, 0)
    err = result[0] if isinstance(result, tuple) else result
    if err == drv.CUresult.CUDA_ERROR_OUT_OF_MEMORY:
        logger.warning(
            "%s: %d bytes refused by the driver; releasing torch's cached "
            "blocks and retrying once. torch reserved %.2f GiB / allocated "
            "%.2f GiB before the reclaim.",
            label,
            int(step),
            torch.cuda.memory_reserved() / (1 << 30),
            torch.cuda.memory_allocated() / (1 << 30),
        )
        try:
            _blocks_back()
        except Exception as exc:  # noqa: BLE001 -- pf5f-1113: the reclaim is a remedy, its failure is named and the retry below decides (boot PF5D: AcceleratorError "invalid argument" here turned a driver OOM into an unnamed land_nack)
            logger.warning("%s: torch.cuda.empty_cache() failed (%s: %s); retrying the create without it.", label, type(exc).__name__, str(exc)[:120])
        if reclaim is not None:
            # the arena's own parked handles are the other thing that
            # can be sitting on the pages this create needs. Dropping them
            # costs the zero-allocation property until the next release
            # re-parks -- strictly better than failing the flip.
            freed = reclaim()
            if freed:
                logger.warning(
                    "%s: released %.2f GiB of parked handles as well.",
                    label,
                    freed / (1 << 30),
                )
        result = drv.cuMemCreate(step, prop, 0)
    return _check(result, label)


def align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def query_granularity(device_id: int) -> int:
    """Minimum CUDA virtual-memory allocation granularity (bytes) for ``device_id``."""
    drv = _driver()
    prop = drv.CUmemAllocationProp()
    prop.type = drv.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = int(device_id)
    return int(
        _check(
            drv.cuMemGetAllocationGranularity(
                prop,
                drv.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM,
            ),
            "cuMemGetAllocationGranularity",
        )
    )


# Bump allocator: hands back base+cursor, bounded by the RESERVED size (not the
# committed watermark) so upper-bound tensors can be allocated before physical
# commit. Allocations are granularity-aligned so each pointer can be committed at
# its own VA range (cuMemMap requires it; GB300 rejects partial-handle maps).
# Symbols are SUFFIXED per (process, arena instance) and each instance loads its
# own .so, so neither multiple arenas per process (hybrid-SWA: full + swa) nor
# co-located engine processes sharing the tempdir clobber each other.
def _stub_source(sfx: str) -> str:
    return f"""
#include <cstddef>
#include <cstdint>
#include <mutex>
extern "C" {{
static uintptr_t g_base = 0;
static size_t g_cursor = 0;
static size_t g_reserved = 0;
static size_t g_align = 512;
static std::mutex g_mu;
static size_t align_up(size_t v, size_t a){{ return (v + a - 1) / a * a; }}
void kvarena_set_base_{sfx}(uintptr_t b){{ std::lock_guard<std::mutex> lk(g_mu); g_base=b; g_cursor=0; }}
void kvarena_set_reserved_{sfx}(size_t r){{ std::lock_guard<std::mutex> lk(g_mu); g_reserved=r; }}
void kvarena_set_align_{sfx}(size_t a){{ std::lock_guard<std::mutex> lk(g_mu); if (a) g_align=a; }}
size_t kvarena_cursor_{sfx}(void){{ std::lock_guard<std::mutex> lk(g_mu); return g_cursor; }}
void* kvarena_malloc_{sfx}(size_t size, int device, void* stream){{
  std::lock_guard<std::mutex> lk(g_mu);
  size_t need = g_cursor + align_up(size, g_align);
  if (need > g_reserved) return 0;   // never exceed the reserved VA range
  void* p = reinterpret_cast<void*>(g_base + g_cursor);
  g_cursor = need;
  return p;
}}
void kvarena_free_{sfx}(void* ptr, size_t size, int device, void* stream){{}}
}}
"""


_DEFAULT_RESERVE_BYTES = 256 * (1024**3)  # 256 GiB virtual; free until committed

#: Every live arena, for READ-ONLY census by the VRAM flight recorder.
#:
#: WHY THIS EXISTS. torch's ``reserved`` counts what this allocator handed out
#: -- the pool's LOGICAL size -- while NVML counts the pages actually mapped.
#: On the ship config the two differ by 4.6-8.3 GiB per rank, and with no way
#: to read the arena's own committed total that difference could only be
#: ARGUED. The census makes "commit watermark -> free VRAM -> corridor" a
#: measured chain.
#:
#: A ``WeakValueDictionary`` and not a ``WeakSet``: an arena must not be kept
#: alive by being observed, and the WeakSet form of this pattern was already
#: fixed once in the attention workspace registry for exactly that reason.
#: Keyed by instance counter, which is unique per process.
_LIVE_ARENAS: weakref.WeakValueDictionary[int, KvVmmArena] = (
    weakref.WeakValueDictionary()
)


def arena_census() -> Dict[int, Dict[str, int]]:
    """``{device_id: {reserved, backed, retained, arenas}}`` over live arenas.

    Read-only and allocation-free: it reads counters the arena already keeps.
    Never raises -- a census that can fail a boot is not an instrument.

    ``backed`` is mapped physical memory. ``retained`` is physical memory this
    arena still OWNS but has unmapped (parked handles); NVML charges the
    process for it while ``backed`` does not, so reporting only ``backed``
    would leave a real, resident post invisible.
    """
    out: Dict[int, Dict[str, int]] = {}
    try:
        arenas = list(_LIVE_ARENAS.values())
    except Exception:  # pragma: no cover - registry races are not worth a boot
        return out
    for arena in arenas:
        try:
            if getattr(arena, "_closed", True):
                continue
            row = out.setdefault(
                int(arena.device_id),
                {"reserved": 0, "backed": 0, "retained": 0, "arenas": 0},
            )
            row["reserved"] += int(getattr(arena, "reserved", 0) or 0)
            row["backed"] += int(getattr(arena, "_range_backed", 0) or 0)
            row["retained"] += int(getattr(arena, "_retained_bytes", 0) or 0)
            row["arenas"] += 1
        except Exception:  # pragma: no cover
            continue
    return out


#: The lever that makes it reachable from a boot. See
#: :func:`resolve_coalesce_resume`.
COALESCE_RESUME_ENV = "FLLIPER_VMM_COALESCE_RESUME"


def resolve_coalesce_resume(explicit: Optional[bool]) -> bool:
    """Decide whether ``commit_range`` coalesces, honouring an explicit caller.

    WHY THIS EXISTS. The coalescer shipped with a constructor flag and the
    stated purpose "so the measurement can be taken". Nothing passed it: both
    carrier arenas (``phase_flip_spill.py:597``, ``:927``) and the KV seam
    owner (``memory_pool.py:2488``) construct without the argument, so the flag
    was False in every real boot and the measurement it exists for could not be
    taken. A switch whose actuator is unreachable is not a dark feature, it is
    an absent one.

    Resolved HERE, at the single place the flag is stored, rather than threaded
    through every construction site: a site that has no opinion needs no edit
    and cannot drift out of sync with the others.

    An explicit argument WINS over the environment -- ambient state must not
    overrule a caller that has decided. Only ``None`` (no opinion) consults the
    lever.

    Parsed locally rather than through ``utils.common.get_bool_env_var``
    because this module deliberately imports nothing from ``flliper``; the
    truthy set is kept identical to it.
    """
    if explicit is not None:
        return bool(explicit)
    return os.environ.get(COALESCE_RESUME_ENV, "").strip().lower() in ("1", "true")


class VmmCoalesceRefused(RuntimeError):
    """A coalesce was REQUIRED by the caller and the region could not honour it."""


@dataclasses.dataclass(frozen=True)
class CoalesceReport:
    """What the coalescer did, so a caller can log it rather than guess."""

    coalesced: bool
    extents_before: int
    extents_after: int
    bytes_total: int
    reason: str

    @property
    def driver_calls_saved(self) -> int:
        """One map + one setAccess per extent removed."""
        return max(0, (self.extents_before - self.extents_after) * 2)


def coalesce_commit_plan(plan, *, enabled: bool, require_contiguous: bool = False):
    """One physical handle per CONTIGUOUS VA run, not one per chunk.

    ``KvVmmArena.commit_range`` splits a gap into ``self._chunk``-sized extents
    (the dial), so a ~1 GiB resume becomes ~500 x 2 MiB extents and hence
    ~500 map + ~500 setAccess driver calls. When the run is contiguous those
    extents describe ONE VA region and can be backed by one handle, taking the
    resume to ~3 calls (map, setAccess, memset).

    **Contiguity is a precondition, not an assumption.** ``decommit_span`` can
    leave an interior HOLE -- see the note inside ``commit_range`` -- so a
    non-contiguous plan is a legitimate state, not a bug. This function then
    REFUSES TO COALESCE and says why, rather than merging across the hole
    (which would map pages nobody asked for) or splitting into some other shape
    silently (which the caller cannot predict).

    Asset classes are respected by construction: a plan is built inside a
    single ``commit_range`` call, which addresses ONE ``offset`` -- one buffer
    -- so no coalesced run can span two independently parked assets.

    DEFAULT OFF. The 40-85 ms band is unmeasured; the flag exists so the
    measurement can be taken, not because the win is assumed.
    """
    plan = list(plan)
    total = sum(step for _, step in plan)
    if not enabled:
        return plan, CoalesceReport(
            False, len(plan), len(plan), total, "coalescing disabled (default)"
        )
    if len(plan) <= 1:
        return plan, CoalesceReport(
            False, len(plan), len(plan), total, "nothing to coalesce"
        )

    gaps = []
    for (pos_a, step_a), (pos_b, _) in zip(plan, plan[1:]):
        if pos_a + step_a != pos_b:
            gaps.append((pos_a + step_a, pos_b))
    if gaps:
        reason = (
            f"region is not contiguous: {len(gaps)} hole(s), first at "
            f"[{gaps[0][0]}, {gaps[0][1]}). Refusing to coalesce -- merging "
            "across a hole would map pages nobody asked for, and splitting "
            "silently would give a shape the caller cannot predict."
        )
        if require_contiguous:
            raise VmmCoalesceRefused(reason)
        return plan, CoalesceReport(False, len(plan), len(plan), total, reason)

    merged = [(plan[0][0], total)]
    return merged, CoalesceReport(
        True,
        len(plan),
        1,
        total,
        f"coalesced {len(plan)} contiguous extents into one {total}-byte handle",
    )


class KvVmmArena:
    """One device's CUDA virtual-memory reservation exposed as a ``torch.cuda.MemPool``."""

    # Per-instance suffix source -> isolated allocator symbols/state (see _stub_source).
    _instance_count = 0

    def __init__(
        self,
        device_id: int,
        reserve_bytes: int = _DEFAULT_RESERVE_BYTES,
        commit_chunk_bytes: Optional[int] = None,
        retain_handles: bool = False,
        coalesce_resume: Optional[bool] = None,
        with_pool: bool = True,
        sink: bool = False,
    ):
        """``with_pool=False`` (v100lend-peer-1110, the V100 expert arena): a bare VA reservation -- no ``load_inline`` stub (a JIT build per boot), no
        ``MemPool``; the caller lays its own tensors on ``base``. ``sink=True``: a 2-MiB REPLACEMENT PAGE (filled 0xFF) is created once; ``decommit_span`` maps
        it over every VA chunk it un-maps (the tensors keep their address and a stray access reads 0xFF = e4m3 NaN, never a fault), ``commit_span`` /
        ``commit_range`` un-map it again before the real handle goes in. KV callers pass neither: byte-identical to before."""
        # DEFAULT OFF: the 40-85 ms band is unmeasured, so the flag
        # exists to make the measurement possible, not because the win is
        # assumed. Off reproduces the per-#330-chunk plan byte-for-byte.
        self._coalesce_resume = resolve_coalesce_resume(coalesce_resume)
        self.device_id = int(device_id)
        # Unique per (process, arena instance): the stub .so lives in a host-shared
        # tempdir, so co-located engine processes must not build the same-named .so
        # (they race and one loads a half-relinked copy -> undefined symbol crash).
        self._sfx = f"{os.getpid()}_{KvVmmArena._instance_count}"
        # Read-only census hook. Registered before any mapping happens so
        # a crash during construction still leaves a countable arena.
        _LIVE_ARENAS[KvVmmArena._instance_count] = self
        KvVmmArena._instance_count += 1
        drv = _driver()
        with torch.cuda.device(self.device_id):
            _check(drv.cuInit(0), "cuInit")
            self._prop = drv.CUmemAllocationProp()
            self._prop.type = drv.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
            self._prop.location.type = drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
            self._prop.location.id = self.device_id
            self.granularity = query_granularity(self.device_id)
            self._access = drv.CUmemAccessDesc()
            self._access.location.type = (
                drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
            )
            self._access.location.id = self.device_id
            self._access.flags = (
                drv.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
            )

            self.reserved = self._align(reserve_bytes)
            # Align the base to granularity so base + (granularity-aligned cursor) is
            # always a valid cuMemMap address for per-buffer commit_range().
            self.base = int(
                _check(
                    drv.cuMemAddressReserve(self.reserved, self.granularity, 0, 0),
                    "cuMemAddressReserve",
                )
            )
            # commit_range bookkeeping, per bump-allocator offset: an ordered
            # list of physically-mapped extents [(rel_start, size, handle)]
            # plus the contiguous committed watermark. Extents are the unit of
            # release: cuMemUnmap operates on whole mappings only, so
            # decommit_range can only give back whole extents.
            self._extents_by_offset = {}
            self._committed_by_offset = {}
            self._range_backed = 0
            self._closed = False
            # dial: cap each physical handle at commit_chunk_bytes so a
            # later decommit_range can release the tail at chunk granularity.
            # None keeps the pre-behavior: one handle per extension.
            self._chunk = (
                None if commit_chunk_bytes is None else self._align(commit_chunk_bytes)
            )
            # #631 ZERO-ALLOCATION SEAM. With retention on, decommit_range
            # UNMAPS an extent but does not cuMemRelease its physical
            # handle: the handle is parked here, keyed by its exact byte
            # size, and the next commit of that size re-maps it instead of
            # asking the driver for pages.
            #
            # WHY THE SIZE KEY IS EXACT AND WHY THAT NEEDS A COMMIT CHUNK.
            # A CUDA physical handle is created at a fixed size; there is
            # no API to split or merge one, so a parked handle can only
            # serve a request of the SAME size. With commit_chunk_bytes
            # unset the arena makes ONE monolithic handle per buffer, so
            # the PP span and the TP span produce differently-sized
            # handles and nothing is ever reusable -- retention alone
            # would park memory and still allocate. Chunked commits make
            # every handle the same granule, and only then are the pages
            # fungible AT ALL. Enabling retention without a chunk is a
            # no-op that costs memory, which is why _back_spans logs the
            # pairing.
            #
            # BUT FUNGIBLE WITHIN ONE ARENA ONLY, and the phase flip's two
            # layouts are two arenas -- one per KV pool, each with its own
            # ``_retained``. The PP arena parks exactly the pages the TP
            # arena is about to ask the driver for, and ``_take_retained``
            # on the TP side can never see them, so both layouts stay
            # resident and exclusive backing is defeated. Retention is
            # therefore OFF by default even when a chunk is set; see
            # ``memory_pool.seam_chunk_and_retention``. It stays reachable
            # because a single-layout arena that grows and shrinks in place
            # (the dial) does recycle its own handles.
            self._retain_handles = bool(retain_handles)
            self._retained = {}
            self._retained_bytes = 0
            # the replacement page (sink=True only): handle, its home mapping, and per buffer offset the chunk starts that map it right now
            self._sink_handle = None
            self._sink_home = None
            self._sink_by_offset = {}
            self._with_pool = bool(with_pool)
            if sink:
                self._init_sink()

        if not with_pool:
            # a bare reservation: no stub, no allocator, no pool (the caller's tensors sit on ``base`` themselves)
            self._lib = None
            self._so_path = None
            self._allocator = None
            self.pool = None
            self._fn_cursor = None
            logger.info(
                "KvVmmArena[%s] ready (bare VA, no pool): device=%d reserved=%.1f GiB granularity=%d KiB sink=%s",
                self._sfx,
                self.device_id,
                self.reserved / (1024**3),
                self.granularity // 1024,
                self._sink_handle is not None,
            )
            return
        self._lib = self._build_stub()
        self._fn_set_base(ctypes.c_void_p(self.base))
        self._fn_set_reserved(ctypes.c_size_t(self.reserved))
        self._fn_set_align(ctypes.c_size_t(self.granularity))
        self._allocator = CUDAPluggableAllocator(
            self._so_path, f"kvarena_malloc_{self._sfx}", f"kvarena_free_{self._sfx}"
        ).allocator()
        # no_split so the caching allocator hands our bump pointers back verbatim.
        self.pool = torch.cuda.MemPool(self._allocator, no_split=True)
        logger.info(
            "KvVmmArena[%s] ready: device=%d reserved=%.1f GiB granularity=%d KiB",
            self._sfx,
            self.device_id,
            self.reserved / (1024**3),
            self.granularity // 1024,
        )

    @property
    def commit_chunk_bytes(self) -> int:
        """The commit granule, or 0 when the arena maps monolithic extents.

        Read by ``KvVmmBufferOwner.has_commit_chunk``, which the phase
        flip's seam gate consults before choosing the span-granular path.
        """
        return int(self._chunk or 0)

    def _align(self, v: int) -> int:
        return align_up(v, self.granularity)

    def _build_stub(self) -> ctypes.CDLL:
        # Per-arena build dir: load_inline writes every caller's source to the same
        # main.cpp inside build_directory, so any sharing (across co-located engine
        # processes under the host tempdir, or across arenas within one process)
        # can compile another arena's source and link a .so missing this arena's
        # symbols. One dir per stub means no shared ninja scratch or .so, ever.
        out_dir = os.path.join(tempfile.gettempdir(), "sgl_kv_vmm_arena", self._sfx)
        os.makedirs(out_dir, exist_ok=True)
        libname = f"sgl_kv_vmm_arena_stub_{self._sfx}"
        # A build killed before it released torch's `lock` here would stall
        # every later arena with the same suffix; the guard bounds that wait.
        # See flliper.jit_kernel.baton_health.
        from ...jit_kernel.baton_health import jit_build_guard

        with jit_build_guard(libname, build_directory=out_dir):
            torch.utils.cpp_extension.load_inline(
                name=libname,
                cpp_sources=_stub_source(self._sfx),
                with_cuda=False,  # pure arithmetic — no nvcc, no CUDA headers
                is_python_module=False,
                verbose=False,
                build_directory=out_dir,
            )
        self._so_path = f"{out_dir}/{libname}.so"
        lib = ctypes.CDLL(self._so_path)
        self._fn_set_base = getattr(lib, f"kvarena_set_base_{self._sfx}")
        self._fn_set_base.argtypes = [ctypes.c_void_p]
        self._fn_set_base.restype = None
        self._fn_set_reserved = getattr(lib, f"kvarena_set_reserved_{self._sfx}")
        self._fn_set_reserved.argtypes = [ctypes.c_size_t]
        self._fn_set_reserved.restype = None
        self._fn_set_align = getattr(lib, f"kvarena_set_align_{self._sfx}")
        self._fn_set_align.argtypes = [ctypes.c_size_t]
        self._fn_set_align.restype = None
        self._fn_cursor = getattr(lib, f"kvarena_cursor_{self._sfx}")
        self._fn_cursor.argtypes = []
        self._fn_cursor.restype = ctypes.c_size_t
        return lib

    # -- the replacement page (v100lend-peer-1110) ----------------------------------------------------------------
    #
    # A V100 expert arena is one VA range per big field; the decode graphs and the kernels' pointer tables hold those addresses for good. Lending a
    # tail therefore must NOT move or free any VA: the physical chunks inside the tail are un-mapped and every un-mapped chunk is mapped onto ONE shared
    # 2-MiB page filled with 0xFF (e4m3 NaN: the coherence gate sees a stray read, the driver sees a mapped address -- no Xid). Taking the rows back
    # un-maps the page and maps real memory again at the same address.
    _sink_handle = None
    _sink_home = None
    _leaked_handles = 0

    def _init_sink(self) -> None:
        drv = _driver()
        g = self.granularity
        with torch.cuda.device(self.device_id):
            handle = _mem_create_reclaiming(g, self._prop, label="cuMemCreate(sink)")
            home = int(_check(drv.cuMemAddressReserve(g, g, 0, 0), "cuMemAddressReserve(sink)"))
            _check(drv.cuMemMap(home, g, 0, handle, 0), "cuMemMap(sink)")
            _check(drv.cuMemSetAccess(home, g, [self._access], 1), "cuMemSetAccess(sink)")
            _check(drv.cuMemsetD8(home, 0xFF, g), "cuMemsetD8(sink)")
            torch.cuda.synchronize()
        self._sink_handle, self._sink_home = handle, home

    def _sink_map(self, offset: int, rel: int, size: int) -> None:
        """Map the replacement page over every granule of ``[rel, rel+size)`` at ``offset``; on a failure the granules mapped so far are un-mapped again."""
        drv = _driver()
        g = self.granularity
        if int(rel) % g:   # (370) never seen (every extent starts on a granule): if it happens, ``_unsink`` walks the whole set again
            self.__dict__["_sink_unaligned"] = True
        done = []
        clock, now = self._back_book(), time.perf_counter
        try:
            for p in range(int(rel), int(rel) + int(size), g):
                t0 = now()
                _check(drv.cuMemMap(self.base + offset + p, g, 0, self._sink_handle, 0), "cuMemMap(sink)")
                done.append(p)
                t1 = now()
                _check(drv.cuMemSetAccess(self.base + offset + p, g, [self._access], 1), "cuMemSetAccess(sink)")
                clock["cover"] += t1 - t0
                clock["access"] += now() - t1
        except Exception:
            for p in done:
                drv.cuMemUnmap(self.base + offset + p, g)
            raise
        self._sink_by_offset.setdefault(offset, set()).update(done)

    def _back_book(self) -> Dict[str, float]:
        book = self.__dict__.get("_back_clock")
        if book is None:
            book = self.__dict__["_back_clock"] = dict.fromkeys(BACK_PARTS, 0.0)
        return book

    def back_clock(self) -> Dict[str, float]:
        """What giving memory back has cost this arena so far, by :data:`BACK_PARTS`. The sums only grow: who wants the share of one call reads them in front of it and behind it."""
        return dict(self._back_book())

    # formhp-xid31-1112 (instrument): a bounded ring of the mapping changes that open a window in which a reader of that VA faults -- un-sink (the replacement page leaves),
    # real map, un-map, sink map -- each with its VA (offset in the reservation), size, thread and time. ``trace_mark`` / ``trace_since`` let a caller (the arena event)
    # name the changes ONE call made; the Xid's address is then matched against this by eye, not guessed.
    def _trace(self, kind: str, va: int, size: int) -> None:
        d = self.__dict__
        ring = d.get("_wtrace")
        if ring is None:
            import collections
            import itertools
            ring = d.setdefault("_wtrace", collections.deque(maxlen=1024))
            d.setdefault("_wtrace_seq", itertools.count(1))
        ring.append((next(d["_wtrace_seq"]), time.monotonic_ns(), kind, int(va), int(size), threading.get_ident()))

    def trace_mark(self) -> int:
        ring = self.__dict__.get("_wtrace")
        return (ring[-1][0] + 1) if ring else 0

    def trace_since(self, mark: int) -> List[tuple]:
        ring = self.__dict__.get("_wtrace")
        return [e for e in list(ring) if e[0] >= mark] if ring else []

    def _unsink(self, offset: int, lo: int, hi: int) -> List[int]:
        """Un-map the replacement page from every granule inside ``[lo, hi)`` at ``offset``; -> the granule starts it freed (for a rollback)."""
        if self._sink_handle is None:
            return []
        drv = _driver()
        g = self.granularity
        have = self._sink_by_offset.get(offset)
        if not have:
            return []
        if lo % g == 0 and (hi - lo) // g < len(have) and not self.__dict__.get("_sink_unaligned"):
            # (370) the entries are granule starts (``_sink_map``): a span of a few granules asks for ITS granules instead of walking the set of
            # every replacement mapping of the buffer once per newly backed granule (Z1E15 v100a: 3644 walks over up to ~3000 entries per way home)
            out = [p for p in range(lo, hi, g) if p in have]
        else:
            out = sorted(p for p in have if lo <= p < hi)
        for p in out:
            self._trace("unsink", offset + p, g)
            _check(drv.cuMemUnmap(self.base + offset + p, g), "cuMemUnmap(sink)")
            have.discard(p)
        return out

    def _resink(self, offset: int, starts: Sequence[int]) -> None:
        """Rollback of :meth:`_unsink` after a failed real map: the replacement page goes back (best effort, named)."""
        for p in starts:
            try:
                self._sink_map(offset, p, self.granularity)
            except Exception as err:  # noqa: BLE001
                logger.error("kv-vmm: replacement page could not be restored at offset %d+%d: %s -- that VA is UNMAPPED", offset, p, err)

    def _unmap_release_run(self, offset: int, run: Sequence[Tuple[int, int, Any]]) -> Tuple[List[int], Optional[Exception]]:
        """Extents that touch each other go in one step, the card at rest: ONE cuMemUnmap over all of them, the replacement page under every page, ONE cuMemSetAccess over all of these, then the handles. -> (the places in
        ``run`` of those that are gone; what the driver refused for good, the caller's to raise when its books are right). What it refuses for all of them at once it is asked for one by one, and from then on this arena
        gives its pages back that way (:meth:`_unmap_release`), as before: one that cannot be covered has its own memory again and stays, and the others go all the same.

        342 give-backs of lent expert rows (DeepSeek-V4.1, starts 88 to 90) took 120 us a page of 2 MiB, 18 ms a level of rows: 44 of them cuMemSetAccess and 31 cuMemUnmap, a call a page each, in front of a prompt that
        waits and with no card at work. cuda.h lets a cuMemSetAccess span several mappings (PyTorch's expandable segments do it so), and torch_memory_saver unmaps such runs in one call since its patch 7
        (pdflip/tms_csrc: ``weg2_unmap_going``)."""
        drv, g = _driver(), self.granularity
        rel, size = run[0][0], run[-1][0] + run[-1][1] - run[0][0]
        va, clock, now = self.base + offset + rel, self._back_book(), time.perf_counter
        ok = drv.CUresult.CUDA_SUCCESS
        code = lambda err: err[0] if isinstance(err, tuple) else err  # noqa: E731

        def one_by_one(what: str, err: Any) -> None:
            self.__dict__["_runs_refused"] = True
            logger.warning("kv-vmm: %s over %d mappings side by side (%d MiB) -> %s: they are given back one by one from now on", what, len(run), size >> 20, err)

        self._trace("unmap", offset + rel, size)
        t0 = now()
        err = code(drv.cuMemUnmap(va, size))
        clock["unmap"] += now() - t0
        if err != ok:
            one_by_one("cuMemUnmap", err)
            for r, n, handle in run:                             # (it says that nothing went. Had a part of them, those have their memory again; the driver says no to the others, they still have it)
                if code(drv.cuMemMap(self.base + offset + r, n, 0, handle, 0)) == ok:
                    drv.cuMemSetAccess(self.base + offset + r, n, [self._access], 1)
            return [], None
        covered: List[int] = []
        t0 = now()
        for p in range(rel, rel + size, g):
            err = code(drv.cuMemMap(self.base + offset + p, g, 0, self._sink_handle, 0))
            if err != ok:
                break
            covered.append(p)
        t1, what = now(), "cuMemMap(sink)"
        if err == ok:
            what, err = "cuMemSetAccess(sink)", code(drv.cuMemSetAccess(va, size, [self._access], 1))
        clock["cover"] += t1 - t0
        clock["access"] += now() - t1
        went, first = list(range(len(run))), None
        if err == ok:
            if rel % g:                                          # (as in :meth:`_sink_map`)
                self.__dict__["_sink_unaligned"] = True
            self._sink_by_offset.setdefault(offset, set()).update(covered)
        else:
            one_by_one(what, err)
            for p in covered:
                drv.cuMemUnmap(self.base + offset + p, g)
            went = []
            for i, (r, n, handle) in enumerate(run):
                try:
                    self._sink_map(offset, r, n)
                    went.append(i)
                except Exception as exc:  # noqa: BLE001 -- the caller raises the first one, behind the others
                    first = first or exc
                    self._own_back(offset, r, n, handle)
        self._trace("sinkmap", offset + rel, size)
        clock["pages"] += size // g
        t0 = now()
        for i in went:
            if self._retain_handles:
                self._park_retained(run[i][1], run[i][2])
                continue
            err = code(drv.cuMemRelease(run[i][2]))
            if err != ok:                                        # the VA is covered already: a leaked handle is counted, never a half-state
                self._leaked_handles += 1
                logger.error("kv-vmm: cuMemRelease -> %s after the cover (handle leaked: %d)", err, self._leaked_handles)
        clock["release"] += now() - t0
        return went, first

    def _own_back(self, offset: int, rel: int, size: int, handle: Any) -> None:
        """An extent the replacement page could not take the place of, under its own memory again (best effort, named)."""
        drv, va = _driver(), self.base + offset + rel
        try:
            _check(drv.cuMemMap(va, size, 0, handle, 0), "cuMemMap(rollback)")
            _check(drv.cuMemSetAccess(va, size, [self._access], 1), "cuMemSetAccess(rollback)")
        except Exception as err:  # noqa: BLE001
            logger.error("kv-vmm: neither the replacement page nor its own memory could be mapped at offset %d+%d: %s -- nothing may read that VA", offset, rel, err)

    def _run_end(self, extents: Sequence[Tuple[int, int, Any]], i: int, hi: int) -> int:
        """The list position behind the last extent that touches the one at ``i`` and the ones between them, all of them in front of ``hi``."""
        end, j = extents[i][0] + extents[i][1], i + 1
        while j < len(extents) and extents[j][0] == end and end + extents[j][1] <= hi:
            end += extents[j][1]
            j += 1
        return j

    def _unmap_release(self, offset: int, rel: int, size: int, handle) -> None:
        """Un-map one extent and give its physical handle up (or park it). With the replacement page the VA is covered BEFORE the handle goes: a failed
        cover maps the extent's own handle back (nothing is lost) and raises."""
        drv = _driver()
        va = self.base + offset + rel
        self._trace("unmap", offset + rel, size)
        clock, now = self._back_book(), time.perf_counter
        t0 = now()
        _check(drv.cuMemUnmap(va, size), "cuMemUnmap")
        clock["unmap"] += now() - t0
        clock["pages"] += int(size) // self.granularity
        if self._sink_handle is not None:
            try:
                self._sink_map(offset, rel, size)
                self._trace("sinkmap", offset + rel, size)
            except Exception:
                _check(drv.cuMemMap(va, size, 0, handle, 0), "cuMemMap(rollback)")
                _check(drv.cuMemSetAccess(va, size, [self._access], 1), "cuMemSetAccess(rollback)")
                raise
        t0 = now()
        if self._retain_handles:
            self._park_retained(size, handle)
        elif self._sink_handle is not None:
            err = drv.cuMemRelease(handle)
            err = err[0] if isinstance(err, tuple) else err
            if err != drv.CUresult.CUDA_SUCCESS:   # the VA is covered already: a leaked handle is counted, never a half-state
                self._leaked_handles += 1
                logger.error("kv-vmm: cuMemRelease -> %s after the cover (handle leaked: %d)", err, self._leaked_handles)
        else:
            _check(drv.cuMemRelease(handle), "cuMemRelease")
        clock["release"] += now() - t0

    @property
    def sunk_bytes(self) -> int:
        """Bytes of VA that map the replacement page right now = the physical bytes this arena has given back (lent)."""
        return sum(len(v) for v in (self.__dict__.get("_sink_by_offset") or {}).values()) * int(self.granularity)

    def cover_sink(self, offset: int, lo_bytes: int, hi_bytes: int) -> int:
        """Cover every granule of ``[offset+lo, offset+hi)`` that is neither backed nor covered yet with the replacement page, WITHOUT committing any memory (S5b / v3: a
        slot nobody owns points at the ONE page; ``commit_span`` backs a granule when its first owner arrives, ``decommit_span`` covers it again). -> granules newly covered."""
        if self._closed:
            raise RuntimeError("KvVmmArena.cover_sink after close")
        if self._sink_handle is None:
            raise RuntimeError("KvVmmArena.cover_sink needs sink=True (the replacement page)")
        g = self.granularity
        lo, hi = self.span_bounds(lo_bytes, hi_bytes, g, True)
        if hi <= lo or offset % g:
            return 0
        if offset + hi > self.reserved:
            raise RuntimeError(f"cover_sink [{offset + lo}, {offset + hi}) exceeds reservation {self.reserved}")
        backed = set()
        for rel, size, _h in self._extents_by_offset.get(offset, []):
            backed.update(range(rel, rel + size, g))
        have = self._sink_by_offset.get(offset, set())
        todo = [p for p in range(lo, hi, g) if p not in backed and p not in have]
        with torch.cuda.device(self.device_id):
            for p in todo:
                self._sink_map(offset, p, g)
        return len(todo)

    def commit_range(self, offset: int, want_bytes: int) -> None:
        """Back ``[base+offset, base+offset+want_bytes)`` (monotonic per offset).
        ``offset`` must be granularity-aligned (the bump allocator guarantees it).
        Maps one full handle per extension -- GB300 rejects partial-handle maps."""
        if self._closed:
            raise RuntimeError("KvVmmArena.commit_range after close")
        if offset % self.granularity != 0:
            raise ValueError(
                f"commit_range offset {offset} not granularity-aligned "
                f"({self.granularity})"
            )
        want = self._align(int(want_bytes))
        prev = self._committed_by_offset.get(offset, 0)
        if want <= prev:
            return
        if offset + want > self.reserved:
            raise RuntimeError(
                f"commit_range [{offset}, {offset + want}) exceeds reservation "
                f"{self.reserved}"
            )
        drv = _driver()
        extents = self._extents_by_offset.setdefault(offset, [])
        # fill only the UNMAPPED parts of [prev, want).
        #
        # This used to walk straight from the watermark to `want`, which is
        # correct only while coverage is contiguous from zero. decommit_span
        # can leave an interior HOLE, and the watermark then reports the
        # contiguous prefix BELOW that hole -- so a later whole-pool commit
        # (finalize -> restore_backing, the streamed seam's completion step)
        # would re-map extents that are still mapped, double-counting
        # _range_backed and issuing cuMemMap over live mappings. With no
        # holes there is exactly one gap, [prev, want), so the legacy path
        # is byte-identical.
        plan = []
        for gap_lo, gap_hi in self._gaps_in(offset, prev, want):
            p = gap_lo
            while p < gap_hi:
                step = gap_hi - p
                if self._chunk is not None:
                    step = min(step, self._chunk)
                plan.append((p, step))
                p += step
        # (flag-gated, DEFAULT OFF): back one CONTIGUOUS run with one
        # handle instead of one per chunk. Refuses on a hole rather than
        # merging across it; see coalesce_commit_plan.
        plan, coalesce_report = coalesce_commit_plan(
            plan, enabled=self._coalesce_resume
        )
        if coalesce_report.coalesced:
            logger.info(
                "kv-vmm: #464 %s (%d driver calls saved)",
                coalesce_report.reason,
                coalesce_report.driver_calls_saved,
            )
        with torch.cuda.device(self.device_id):
            for pos, step in plan:
                addr = self.base + offset + pos
                handle = self._take_retained(step)
                reused = handle is not None
                if handle is None:
                    # The park is checked FIRST and the driver only after,
                    # so the steady state after one round trip is zero
                    # driver allocations. On a genuine miss the park itself
                    # may be what is holding the pages this create needs
                    # (sizes changed), so it is offered as a reclaim source
                    # alongside torch's cache.
                    handle = _mem_create_reclaiming(
                        step, self._prop, reclaim=self.drop_retained
                    )
                unsunk = self._unsink(offset, pos, pos + step)
                try:
                    _check(drv.cuMemMap(addr, step, 0, handle, 0), "cuMemMap")
                    _check(
                        drv.cuMemSetAccess(addr, step, [self._access], 1),
                        "cuMemSetAccess",
                    )
                except Exception:
                    # Roll back this failed extent; keep the extents mapped so
                    # far (the watermark below reflects them truthfully).
                    unmap = drv.cuMemUnmap(addr, step)
                    self._resink(offset, unsunk)
                    unmap = unmap[0] if isinstance(unmap, tuple) else unmap
                    # A REUSED handle goes back to the park, not to the
                    # driver. Releasing it here would silently shrink the
                    # retained pool on every failed map, so a transient
                    # mapping error would degrade the seam to allocating
                    # again -- with no log line saying so.
                    if reused:
                        self._park_retained(step, handle)
                    else:
                        rel = drv.cuMemRelease(handle)
                        rel = rel[0] if isinstance(rel, tuple) else rel
                    extents.sort()
                    self._refresh_watermark(offset)
                    raise
                extents.append((pos, step, handle))
                self._range_backed += step
        extents.sort()
        self._refresh_watermark(offset)

    def decommit_range(self, offset: int, keep_bytes: int) -> int:
        """Release every whole extent of ``offset`` at or above ``keep_bytes``
        back to the driver (dial). The keep point is rounded UP to the
        next extent boundary so bytes below it are never lost; with chunked
        commits the rounding error is bounded by one chunk. Returns the bytes
        actually released. Caller must ensure the released tail is quiescent
        (idle boundary); a defensive synchronize still precedes the unmap.
        """
        if self._closed:
            raise RuntimeError("KvVmmArena.decommit_range after close")
        keep = align_up(max(int(keep_bytes), 0), self.granularity)
        extents = self._extents_sorted(offset)
        if not extents or self._committed_by_offset.get(offset, 0) <= keep:
            return 0
        kept = []
        released = 0
        with torch.cuda.device(self.device_id):
            torch.cuda.synchronize()
            for i, (rel, size, handle) in enumerate(extents):
                if rel >= keep:
                    try:
                        self._unmap_release(offset, rel, size, handle)
                    except BaseException:
                        # the state stays true: what was released is gone from the list, the failing extent and the rest stay
                        self._extents_put(offset, kept + list(extents[i:]))
                        self._committed_by_offset[offset] = max(
                            (r + z for r, z, _ in self._extents_by_offset[offset]), default=0
                        )
                        self._watermark_raw(offset)
                        raise
                    released += size
                    self._range_backed -= size
                else:
                    kept.append((rel, size, handle))
        self._extents_put(offset, kept)
        self._committed_by_offset[offset] = max(
            (rel + size for rel, size, _ in kept), default=0
        )
        self._watermark_raw(offset)
        return released

    # -- arbitrary-extent backing, for the STREAMED seam ----------------
    #
    # commit_range/decommit_range are both PREFIX operations: one grows a
    # contiguous watermark up from zero, the other drops the tail above a
    # keep point. The flip's seam cannot be streamed with only those,
    # because reading consumes from one end while writing fills the other:
    # walking rows ascending lets the destination grow as a prefix but
    # leaves the source owing a suffix it cannot release, and walking them
    # descending does the mirror. Either way the two layouts peak at twice
    # one layout. The source and destination row lists are index-aligned
    # and both ascending, so the two directions are LOCKED and no
    # scheduling choice escapes it -- the arena has to be able to back a
    # range that does not start at zero.
    #
    # ROUNDING IS ASYMMETRIC ON PURPOSE. commit rounds OUTWARD so every
    # byte asked for is covered; decommit rounds INWARD so a chunk that is
    # only partly inside the range -- and therefore still holds live rows
    # -- is never unmapped. Reversing either one produces a fault or
    # silent KV corruption at a chunk boundary.

    @staticmethod
    def span_bounds(lo_bytes: int, hi_bytes: int, granularity: int, outward: bool):
        """Normalise a byte span to the MAPPING unit, which is granularity.

        THE CHUNK IS A HANDLE SIZE, NOT AN ALIGNMENT, and conflating the two
        took all three ranks down on the first boot where the streamed seam
        actually engaged (cuMemMap -> CUDA_ERROR_INVALID_VALUE).

        ``commit_span`` used to round outward to the CHUNK while
        ``commit_range`` rounds to the granularity. Buffer VA extents are
        laid out granularity-aligned, so a chunk-rounded ``hi`` overshoots
        the end of its own buffer -- by up to chunk-1 bytes -- and asks the
        driver to map over the NEXT buffer's live mapping. cuMemMap answers
        INVALID_VALUE, the exception climbs out of the seam inside the
        no-return region, and the instance dies.

        It hid because the legacy whole-pool path never produced a span
        ending anywhere but at a buffer's own end, and because the span
        unit tests do not run against a real arena with a neighbour to
        collide with.

        ``outward`` covers every byte asked for (commit); inward keeps a
        chunk that still holds live rows out of the range (decommit), where
        over-releasing is silent KV corruption rather than a fault.
        """
        g = int(granularity)
        lo = max(int(lo_bytes), 0)
        hi = max(int(hi_bytes), 0)
        if outward:
            return (lo // g) * g, align_up(hi, g)
        return align_up(lo, g), (hi // g) * g

    def _require_chunk(self, op: str) -> int:
        if self._chunk is None:
            raise RuntimeError(
                f"KvVmmArena.{op} requires a commit chunk. Without "
                f"commit_chunk_bytes the arena maps ONE monolithic extent "
                f"per buffer, and cuMemUnmap only takes whole mappings, so "
                f"an extent-range op could only release everything or "
                f"nothing. Construct the pool with a commit chunk."
            )
        return self._chunk

    # ------------------------------------------------------------------------------------------------------------------------------------
    # kv-vmm-extentindex-1129 (370): the extent lists are an INDEX, not a bag that is sorted again for every question.
    #
    # THE METAL (boot ..._d3749187ed_1129_173220.D.log, image Z1E15, chain g25zr38k, v100a's way home behind
    # a PF2b episode): "YIELD HOME: 2673 resident(s) ... backing the slots 4173 ... 3644 granule(s) newly backed: create 1755 | unsink 478 |
    # map 14 | access 206 | zero fill 47 ms" -- 2500 ms named, 1673 ms (1.67-1.79 s in the three lines) without a name. Every granule is one
    # ``commit_span`` (layers/moe/formhp_arena_vmm ``_claim_u``), and every ``commit_span`` sorted the buffer's whole extent list three times
    # (``_gaps_in``, ``extents.sort()``, ``_refresh_watermark``) and walked the watermark from zero: with ~3300 extents of the 13-bit weights
    # that is 0.5 ms of list work per 2 MiB granule (counted off the card: 1.12 s for that buffer alone).
    #
    # THE RULE. A list is ascending by start and STAYS so (new extents are inserted in place); a question about a span bisects to it; the
    # watermark is continued from where it stood. A list this class did not order itself (a hand-built one, another length than the one it
    # ordered) is ordered once, by reference and length. Mapped ranges never overlap (a map over a mapped range fails at the driver).
    # ------------------------------------------------------------------------------------------------------------------------------------
    def _extents_sorted(self, offset: int) -> list:
        """The extent list at ``offset`` (the LIVE list, ascending by start); [] where there is none -- no entry is created."""
        lst = self._extents_by_offset.get(offset)
        marks = self.__dict__.setdefault("_extents_marks", {})
        m = marks.get(offset)
        if lst is None:
            if m is not None:   # the list this class ordered is gone: neither its order nor its watermark is known any more
                del marks[offset]
                self._watermark_raw(offset)
            return []
        if m is None or m[0] is not lst or m[1] != len(lst):
            # not the list (or not the length) this class left behind: order it once, and do not continue a watermark from before
            lst.sort(key=_REL)
            marks[offset] = (lst, len(lst))
            self._watermark_raw(offset)
        return lst

    def _extents_mark(self, offset: int, lst: list) -> None:
        """``lst`` IS the list at ``offset`` and is ascending (the caller inserted in place / filtered an ascending one)."""
        self.__dict__.setdefault("_extents_marks", {})[offset] = (lst, len(lst))

    def _extents_put(self, offset: int, lst: list) -> None:
        """Replace the list at ``offset`` by an ascending one."""
        self._extents_by_offset[offset] = lst
        self._extents_mark(offset, lst)

    def _extent_intervals(self, offset: int):
        """Mapped [start, end) intervals at ``offset``, ascending."""
        return [(rel, rel + size) for rel, size, _h in self._extents_sorted(offset)]

    def _gaps_in(self, offset: int, lo: int, hi: int):
        """The UNMAPPED sub-ranges of ``[lo, hi)`` at ``offset``, ascending.

        Shared by ``commit_range`` and ``commit_span`` so the two cannot
        disagree about what is already backed. When coverage is contiguous
        and reaches ``lo`` there is exactly one gap, ``[lo, hi)``, which is
        what makes the legacy prefix path byte-identical through here.

        (370) asked by bisection: the walk begins at the last extent that starts at or below ``lo`` (the only one that can reach into the
        span from below) and ends at the first one that starts at or behind ``hi``.
        """
        ext = self._extents_sorted(offset)
        gaps = []
        cursor = lo
        i = bisect.bisect_right(ext, lo, key=_REL)
        if i > 0:
            i -= 1
        n = len(ext)
        while i < n:
            start, size, _h = ext[i]
            i += 1
            stop = start + size
            if stop <= lo:
                continue
            if start >= hi:
                break
            if start > cursor:
                gaps.append((cursor, min(start, hi)))
            cursor = max(cursor, stop)
            if cursor >= hi:
                break
        if cursor < hi:
            gaps.append((cursor, hi))
        return gaps

    def _refresh_watermark(self, offset: int) -> None:
        """``_committed_by_offset`` is the CONTIGUOUS-from-zero watermark.

        Keeping it contiguous rather than "highest mapped byte" is what
        lets the legacy prefix path stay correct while a span op has left
        a hole: a watermark that counted a suffix would make
        ``commit_range`` skip the gap below it and hand back a pool with
        unbacked rows in the middle.

        The FULL walk from zero (no sort: the list is ascending). The span ops continue it instead (``_watermark_grown`` /
        ``_watermark_shrunk``) wherever the value that stands is this walk's own.
        """
        end = 0
        for start, size, _h in self._extents_sorted(offset):
            if start > end:
                break
            end = max(end, start + size)
        self._committed_by_offset[offset] = end
        self.__dict__.setdefault("_watermark_own", {})[offset] = end

    def _watermark_is_own(self, offset: int) -> bool:
        """True = the value that stands at ``offset`` is the contiguous walk's (nobody wrote another one behind it)."""
        own = self.__dict__.get("_watermark_own")
        return own is not None and offset in own and own[offset] == self._committed_by_offset.get(offset, 0)

    def _watermark_raw(self, offset: int) -> None:
        """The value at ``offset`` was just written by a rule of its own (``decommit_range``: the highest kept byte): the next span op walks."""
        own = self.__dict__.get("_watermark_own")
        if own is not None:
            own.pop(offset, None)

    def _watermark_grown(self, offset: int) -> None:
        """Extents were only ADDED since the watermark was written: it can only grow, and only by extents that begin where it ends."""
        if not self._watermark_is_own(offset):
            self._refresh_watermark(offset)
            return
        ext = self._extents_sorted(offset)
        end = self._committed_by_offset.get(offset, 0)
        i = bisect.bisect_left(ext, end, key=_REL)
        n = len(ext)
        while i < n:
            start, size, _h = ext[i]
            if start > end:
                break
            end = max(end, start + size)
            i += 1
        self._committed_by_offset[offset] = end
        self.__dict__["_watermark_own"][offset] = end

    def _watermark_shrunk(self, offset: int, lowest: int) -> None:
        """Extents were only REMOVED since the watermark was written, the lowest of them began at ``lowest``: the watermark ends there if
        that is below it (everything under ``lowest`` is as it was), and stands otherwise."""
        if not self._watermark_is_own(offset):
            self._refresh_watermark(offset)
            return
        end = self._committed_by_offset.get(offset, 0)
        if lowest < end:
            self._committed_by_offset[offset] = int(lowest)
            self.__dict__["_watermark_own"][offset] = int(lowest)

    def handle_at(self, offset: int, rel: int) -> Tuple[object, int]:
        """The memory behind the extent that begins at ``offset + rel``: (its handle, taken once more: whoever gets it gives it back, its bytes)."""
        ext = self._extents_sorted(offset)
        i = bisect.bisect_left(ext, int(rel), key=_REL)
        if i >= len(ext) or ext[i][0] != int(rel):
            raise RuntimeError(f"KvVmmArena.handle_at: no memory begins at {offset}+{rel}")
        return _check(_driver().cuMemRetainAllocationHandle(self.base + offset + int(rel)), "cuMemRetainAllocationHandle"), int(ext[i][1])

    def commit_span(self, offset: int, lo_bytes: int, hi_bytes: int, *, handle: object = None) -> int:
        """Back ``[offset+lo, offset+hi)``, skipping chunks already mapped.

        ``handle``: the one chunk that is missing there gets this memory (:meth:`handle_at` of another arena) and none is made; it is this
        arena's from here on, given back also when the mapping fails.

        Returns the bytes newly committed. Idempotent: re-committing a
        covered span allocates nothing, which is what keeps a streamed
        seam from allocating once per row block.
        """
        if self._closed:
            raise RuntimeError("KvVmmArena.commit_span after close")
        chunk = self._require_chunk("commit_span")
        if offset % self.granularity != 0:
            raise ValueError(
                f"commit_span offset {offset} not granularity-aligned "
                f"({self.granularity})"
            )
        # Granularity, NOT chunk: the chunk caps the HANDLE size below, but
        # the mapping unit -- and the alignment every buffer's VA extent was
        # laid out on -- is the granularity. See span_bounds.
        lo, hi = self.span_bounds(lo_bytes, hi_bytes, self.granularity, True)
        if hi <= lo:
            return 0
        if offset + hi > self.reserved:
            raise RuntimeError(
                f"commit_span [{offset + lo}, {offset + hi}) exceeds "
                f"reservation {self.reserved}"
            )
        # Fill only the GAPS, computed from the real extent list rather
        # than a watermark -- the boot page commit can leave a first
        # extent smaller than a chunk, so chunk-aligned arithmetic alone
        # would mis-detect coverage.
        gaps = self._gaps_in(offset, lo, hi)

        drv = _driver()
        if handle is not None and (len(gaps) != 1 or gaps[0][1] - gaps[0][0] > chunk):
            _check(drv.cuMemRelease(handle), "cuMemRelease")
            raise RuntimeError(f"commit_span: one handle for [{lo}, {hi}), of which {gaps} is missing")
        given = handle
        extents = self._extents_by_offset.setdefault(offset, [])
        committed = 0
        with torch.cuda.device(self.device_id):
            for gap_lo, gap_hi in gaps:
                pos = gap_lo
                while pos < gap_hi:
                    step = min(chunk, gap_hi - pos)
                    addr = self.base + offset + pos
                    # formhp-pf2b-homesplit-1128 (321): where a newly backed extent's time goes, call by call (read by the V100's way home)
                    _sm = self.__dict__.setdefault("span_ms", {"n": 0, "create": 0.0, "unsink": 0.0, "map": 0.0, "access": 0.0})
                    _p0 = CREATE_PROBE["ms"]
                    _t0 = _time.perf_counter()
                    handle = given if given is not None else self._take_retained(step)
                    reused = handle is not None and given is None
                    if handle is None:
                        handle = _mem_create_reclaiming(
                            step, self._prop, reclaim=self.drop_retained
                        )
                    _t1 = _time.perf_counter()
                    unsunk = self._unsink(offset, pos, pos + step)
                    _t2 = _time.perf_counter()
                    try:
                        _check(drv.cuMemMap(addr, step, 0, handle, 0), "cuMemMap")
                        _t3 = _time.perf_counter()
                        _check(
                            drv.cuMemSetAccess(addr, step, [self._access], 1),
                            "cuMemSetAccess",
                        )
                        _t4 = _time.perf_counter()
                        _sm["n"] += 1
                        _sm["probe"] = _sm.get("probe", 0.0) + (CREATE_PROBE["ms"] - _p0)   # (370) of ``create``: the free-memory read
                        _sm["create"] += (_t1 - _t0) * 1e3
                        _sm["unsink"] += (_t2 - _t1) * 1e3
                        _sm["map"] += (_t3 - _t2) * 1e3
                        _sm["access"] += (_t4 - _t3) * 1e3
                        self._trace("map", offset + pos, step)
                    except Exception:
                        unmap = drv.cuMemUnmap(addr, step)
                        unmap = unmap[0] if isinstance(unmap, tuple) else unmap
                        self._resink(offset, unsunk)
                        if reused:
                            self._park_retained(step, handle)
                        else:
                            rel = drv.cuMemRelease(handle)
                            rel = rel[0] if isinstance(rel, tuple) else rel
                        self._extents_mark(offset, extents)
                        self._refresh_watermark(offset)
                        raise
                    bisect.insort(extents, (pos, step, handle), key=_REL)   # (370) in place: the list stays ascending
                    self._range_backed += step
                    committed += step
                    pos += step
        self._extents_mark(offset, extents)
        self._watermark_grown(offset)
        return committed

    def decommit_span(self, offset: int, lo_bytes: int, hi_bytes: int, *, after: object = None) -> int:
        """Release every extent lying WHOLLY inside ``[lo, hi)``.

        Returns the bytes released. Caller must hold an idle boundary for
        the released rows; a defensive synchronize precedes the unmap.
        ``after`` (an object with ``synchronize()``, e.g. a ``torch.cuda.Event`` recorded behind the work that read the span): wait for THAT instead of the whole device
        (S5b: waiting by event, not by a device-wide synchronize per discard).
        """
        if self._closed:
            raise RuntimeError("KvVmmArena.decommit_span after close")
        # Kept for its REFUSAL, not its value: on an unchunked arena the
        # extents are per-buffer monoliths and a range release could only
        # give back everything or nothing.
        self._require_chunk("decommit_span")
        lo, hi = self.span_bounds(lo_bytes, hi_bytes, self.granularity, False)
        extents = self._extents_sorted(offset)
        if not extents or hi <= lo:
            return 0
        released = 0
        gone: List[int] = []     # (370) list positions of the released extents: only the span's own window is walked
        with torch.cuda.device(self.device_id):
            t0 = time.perf_counter()
            if after is not None:
                after.synchronize()
            else:
                torch.cuda.synchronize()
            self._back_book()["card"] += time.perf_counter() - t0
            i = bisect.bisect_left(extents, lo, key=_REL)
            n = len(extents)
            # together only behind a card that stood still (no ``after``): a run is without memory for longer than a page is, and work that came behind the event may be under way
            together = after is None and self._sink_handle is not None and back_runs_on() and not self.__dict__.get("_runs_refused")
            try:
                while i < n:
                    rel, size, handle = extents[i]
                    if rel >= hi:
                        break
                    j = self._run_end(extents, i, hi) if together else i
                    if j - i >= 2:
                        went, refused = self._unmap_release_run(offset, extents[i:j])
                        nbytes = sum(extents[i + k][1] for k in went)
                        released += nbytes
                        self._range_backed -= nbytes
                        gone.extend(i + k for k in went)
                        if refused is not None:
                            raise refused
                        together = not self.__dict__.get("_runs_refused")
                        if went:
                            i = j
                            continue
                    if rel + size <= hi:
                        self._unmap_release(offset, rel, size, handle)
                        released += size
                        self._range_backed -= size
                        gone.append(i)
                    i += 1
            except BaseException:
                # the state stays true: what was released is gone from the list, the failing extent and the rest stay
                for k in reversed(gone):
                    del extents[k]
                self._extents_mark(offset, extents)
                self._refresh_watermark(offset)
                raise
        if gone:
            lowest = extents[gone[0]][0]
            if gone[-1] - gone[0] + 1 == len(gone):
                del extents[gone[0]:gone[-1] + 1]
            else:
                for k in reversed(gone):
                    del extents[k]
            self._extents_mark(offset, extents)
            self._watermark_shrunk(offset, lowest)
        elif not self._watermark_is_own(offset):
            self._refresh_watermark(offset)   # nothing left the list: only a value that is not the walk's is walked again (as before)
        return released

    def _park_retained(self, size: int, handle) -> None:
        self._retained.setdefault(int(size), []).append(handle)
        self._retained_bytes += int(size)

    def _take_retained(self, size: int):
        """A parked handle of EXACTLY ``size`` bytes, or None."""
        if not self._retain_handles:
            return None
        bucket = self._retained.get(int(size))
        if not bucket:
            return None
        handle = bucket.pop()
        self._retained_bytes -= int(size)
        return handle

    @property
    def retained_bytes(self) -> int:
        """Physical bytes parked: unmapped, still owned, NOT driver-free.

        This is the honest name for what retention costs. ``decommit_range``
        keeps returning bytes UNMAPPED, which is what its callers log, and
        with retention on those bytes are no longer the same thing as bytes
        handed back to the driver -- so a caller that reports "released N
        MiB" while this is non-zero is reporting address space, not free
        memory. Read both or neither.
        """
        return int(self._retained_bytes)

    def drop_retained(self) -> int:
        """Release every parked handle to the driver; return bytes freed.

        The escape hatch for the one case retention cannot serve: a commit
        whose size never matches anything parked (a layout resize), where
        the park would otherwise hold pages the commit needs.
        """
        drv = _driver()
        freed = 0
        for size, bucket in self._retained.items():
            for handle in bucket:
                err = drv.cuMemRelease(handle)
                err = err[0] if isinstance(err, tuple) else err
                if err != drv.CUresult.CUDA_SUCCESS:  # pragma: no cover
                    logger.warning("cuMemRelease(retained) -> %s", err)
                else:
                    freed += int(size)
        self._retained.clear()
        self._retained_bytes = 0
        return freed

    def committed_bytes(self, offset: int) -> int:
        """The contiguous physically-committed watermark at ``offset``."""
        return self._committed_by_offset.get(offset, 0)

    @property
    def backed_bytes(self) -> int:
        """Total physically-backed bytes (sum of scattered per-buffer ranges)."""
        return self._range_backed

    @property
    def cursor_bytes(self) -> int:
        if self._fn_cursor is None:   # a bare reservation (with_pool=False) has no bump allocator
            return 0
        return int(self._fn_cursor())

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        drv = _driver()
        try:
            torch.cuda.synchronize()
        except Exception as e:  # pragma: no cover
            logger.warning("KvVmmArena.close synchronize failed: %s", e)
        for offset, extents in self._extents_by_offset.items():
            for rel, size, handle in extents:
                err = drv.cuMemUnmap(self.base + offset + rel, size)
                err = err[0] if isinstance(err, tuple) else err
                if err != drv.CUresult.CUDA_SUCCESS:
                    logger.warning("cuMemUnmap range -> %s", err)
                err = drv.cuMemRelease(handle)
                err = err[0] if isinstance(err, tuple) else err
                if err != drv.CUresult.CUDA_SUCCESS:
                    logger.warning("cuMemRelease range -> %s", err)
        self._extents_by_offset.clear()
        # the replacement page: every mapping of it, its home, its handle
        if self._sink_handle is not None:
            g = self.granularity
            for off, starts in list(self._sink_by_offset.items()):
                for p in sorted(starts):
                    err = drv.cuMemUnmap(self.base + off + p, g)
                    err = err[0] if isinstance(err, tuple) else err
                    if err != drv.CUresult.CUDA_SUCCESS:
                        logger.warning("cuMemUnmap sink -> %s", err)
            self._sink_by_offset.clear()
            for what, fn, args in (("cuMemUnmap sink home", drv.cuMemUnmap, (self._sink_home, g)),
                                   ("cuMemAddressFree sink home", drv.cuMemAddressFree, (self._sink_home, g)),
                                   ("cuMemRelease sink", drv.cuMemRelease, (self._sink_handle,))):
                err = fn(*args)
                err = err[0] if isinstance(err, tuple) else err
                if err != drv.CUresult.CUDA_SUCCESS:
                    logger.warning("%s -> %s", what, err)
            self._sink_handle = self._sink_home = None
        # Parked handles are owned physical memory; skipping them here
        # leaks the entire retention pool for the life of the process.
        self.drop_retained()
        err = drv.cuMemAddressFree(self.base, self.reserved)
        err = err[0] if isinstance(err, tuple) else err
        if err != drv.CUresult.CUDA_SUCCESS:
            logger.warning("cuMemAddressFree -> %s", err)


# torch's caching allocator hands the pluggable allocator whole large-pool segments
# (rounded up to >= ~20 MiB) per tensor, so reserve slack beyond the tight tensor sum.
# VA is free until committed, so this costs only address space, not GPU memory.
_PER_BUFFER_VA_SLACK = 32 << 20


def arena_reserve_bytes(reserved_spans: Sequence[int], granularity: int) -> int:
    """VA bytes ``KvVmmBufferOwner`` reserves for a set of buffer spans.

    EXTRACTED SO IT CAN BE ASKED WITHOUT A GPU. The arena's size is a pure
    function of the per-buffer spans and the driver granularity, but it used to
    be spelled inline inside ``__init__`` between two CUDA calls, so the only
    way to learn what a configuration would reserve was to boot and read the
    log. That is how the gapped boot spent six windows discovering a number
    that is arithmetic:

        PP0, 30 buffers (15 layers x k+v) x 754020 slots x 1024 B
          -> 22.56 GiB, logged as "reserved=22.6 GiB", on a 32.6 GiB card
             already holding 27.1 GiB -> cuMemCreate refused at 49.70 GiB
        PP1/PP2, 16 buffers (8 layers) at the same token count
          -> 12.03 GiB, logged as "reserved=12.0 GiB"

    The 15 against the 8 is the defect (see ``model_runner_kv_cache_mixin``'s
    owned-attention-layer resolution): PP0 owns ZERO full-attention layers
    under the gapped set and was sized for fifteen. With ownership resolved
    correctly the same expression returns ``granularity`` -- one 2 MiB page of
    address space, which is the floor, not a 22.6 GiB reservation.

    Note it is VA, not physical memory. The reservation itself is not what the
    driver refused; it is the torch-visible ceiling this arena's MemPool then
    commits against, which is why an over-sized reservation ends in
    ``cuMemCreate: ... refused`` rather than in a clean sizing error.
    """
    gran = int(granularity)
    if gran <= 0:
        raise ValueError(f"granularity must be positive, got {granularity!r}")
    total = gran
    for span in reserved_spans:
        total += align_up(int(span), gran) + _PER_BUFFER_VA_SLACK
    return total


def serviceable_reserved_tokens(
    buffer_descs: Sequence[KvBufferDesc], itemsize: int, page_size: int
) -> int:
    """The largest ``final_num_tokens`` these buffers' BYTES can actually serve.

    AND IT IS THE OTHER HALF OF A NUMBER THAT WAS ONLY EVER RAISED ON ONE
    SIDE. ``KvVmmBufferOwner`` carries two independent derivations of "the
    reservation" and enforces them in two different places:

    * ``_check_final`` bounds a request by ``_reserved_num_tokens`` -- a TOKEN
      COUNT the caller passes in, since F2 (``e62b1fae26``)
      ``lawful_reservation_rows(size, admission_reserve, 0)`` = ``size + 1 +
      reserve``;
    * ``_check_span`` bounds the resulting BYTES by ``spec.reserved_span`` =
      ``prod(desc.shape) * itemsize`` -- the tensor, whose leading dimension
      came from ``size + page_size``.

    Nothing ever tied the two together. F2 raised the token ceiling by
    ``1 + reserve`` rows and left the byte reservation exactly where it was, so
    every value in ``(shape rows - page_size, reserved_num_tokens]`` passes the
    first check and fails the second. Measured, boot_rerun0826, PP1::

        reserved tensor bytes 118305792 = (115532 + 1) rows x 1024 B
        _reserved_num_tokens  131917    = 115532 + 1 + 16384
        the dial exposed       124127   -> span (124127 + 1) x 1024
                                        =  127107072  > 118305792   BOOM

    Pure, so the divergence is constructible without a card, a driver or a
    boot -- which is what it took to find it, because both numbers are correct
    in isolation and only their RELATION is wrong.

    ``final_span_bytes(n)`` is ``ceil((n + page_size) / tokens_per_row) *
    row_bytes``, monotone in ``n``, so the inverse is exact: a buffer holding
    ``R = reserved_span // row_bytes`` whole rows serves at most
    ``R * tokens_per_row - page_size`` tokens. The minimum across buffers is
    the owner's real ceiling.
    """
    page = int(page_size)
    best: Optional[int] = None
    for desc in buffer_descs:
        row_bytes = int(desc.row_bytes)
        if row_bytes <= 0:
            return 0
        rows = int(desc.reserved_span_bytes(int(itemsize))) // row_bytes
        per_row = max(1, int(desc.tokens_per_row))
        serviceable = rows * per_row - page
        if best is None or serviceable < best:
            best = serviceable
    return max(0, int(best)) if best is not None else 0


class _BufferSpec:
    """Per-buffer placement + backing state inside the shared VA reservation."""

    __slots__ = ("desc", "offset", "reserved_span", "aligned_reserved", "backed_to")

    def __init__(
        self,
        desc: KvBufferDesc,
        offset: int,
        reserved_span: int,
        aligned_reserved: int,
    ):
        self.desc = desc
        self.offset = offset  # granularity-aligned arena offset of this buffer
        self.reserved_span = reserved_span  # logical (unaligned) tensor bytes
        self.aligned_reserved = aligned_reserved  # reserved span rounded to granularity
        self.backed_to = 0  # bytes from offset currently backed


class KvVmmBufferOwner:
    """Owns one ``KvVmmArena`` plus its incrementally-backed KV buffers.

    ``buffer_descs`` is an ordered list of ``KvBufferDesc``; the created ``torch.empty``
    tensors are exposed in the same order as ``self.tensors``.
    """

    def __init__(
        self,
        *,
        device: str,
        device_id: int,
        store_dtype: torch.dtype,
        page_size: int,
        reserved_num_tokens: int,
        buffer_descs: Sequence[KvBufferDesc],
        commit_chunk_bytes: Optional[int] = None,
        retain_handles: bool = False,
    ):
        self.device = device
        self.device_id = int(device_id)
        self.store_dtype = store_dtype
        self.page_size = int(page_size)
        self._reserved_num_tokens = int(reserved_num_tokens)
        self._final_num_tokens: Optional[int] = None
        self._arena: Optional[KvVmmArena] = None
        self._specs: List[_BufferSpec] = []
        self.tensors: List[torch.Tensor] = []

        itemsize = store_dtype.itemsize

        # THE TWO DERIVATIONS OF "THE RESERVATION" MUST AGREE, AND THE
        # ONLY PLACE THAT CAN SEE BOTH IS HERE. ``reserved_num_tokens`` arrives
        # as a token count from the caller; ``buffer_descs`` arrive as shapes.
        # ``_check_final`` enforces the first and ``_check_span`` the second,
        # 13 seconds and one phase flip apart, so a caller that raises one
        # without the other ships a ceiling that is pure fiction and finds out
        # from a dead rank. Refuse at construction instead, naming BOTH numbers
        # and the row count each implies -- a boot-time refusal is recoverable,
        # an unbackable exposed id space is not.
        serviceable = serviceable_reserved_tokens(
            buffer_descs, itemsize, self.page_size
        )
        if self._reserved_num_tokens > serviceable:
            raise ValueError(
                f"KvVmmBufferOwner: reserved_num_tokens={self._reserved_num_tokens} "
                f"exceeds the {serviceable} tokens these buffer shapes can hold "
                f"(smallest buffer's reserved tensor bytes / row_bytes, minus the "
                f"padded page). The token ceiling and the byte reservation are two "
                f"derivations of ONE quantity: raising only the first publishes a "
                f"ceiling `_check_final` accepts and `_check_span` then refuses, "
                f"which is #918. Size the buffer_descs for the reservation "
                f"(MHATokenToKVPool._alloc_post_capture_buffers passes the same "
                f"_lawful_reserved_tokens() to both), or lower the ceiling."
            )

        with torch.cuda.device(self.device_id):
            gran = query_granularity(self.device_id)
            reserved_spans = [d.reserved_span_bytes(itemsize) for d in buffer_descs]
            aligned = [align_up(s, gran) for s in reserved_spans]
            reserve_bytes = arena_reserve_bytes(reserved_spans, gran)
            if retain_handles and commit_chunk_bytes is None:
                # Named loudly rather than silently tolerated: retention
                # with one monolithic handle per buffer parks memory that
                # the other layout's differently-sized commit can never
                # reuse, so it is pure cost. See KvVmmArena.__init__.
                logger.warning(
                    "KvVmmBufferOwner: retain_handles was requested without a "
                    "commit chunk. Handles are then per-buffer monoliths whose "
                    "sizes differ between the PP and TP layouts, so nothing is "
                    "reusable and the park is pure cost. Retention is DISABLED "
                    "for this owner; set a commit chunk to enable it."
                )
                retain_handles = False
            self._arena = KvVmmArena(
                self.device_id,
                reserve_bytes=reserve_bytes,
                commit_chunk_bytes=commit_chunk_bytes,
                retain_handles=retain_handles,
            )
            assert self._arena.granularity == gran, (self._arena.granularity, gran)

            # NORMAL torch tensors through the arena MemPool; torch.empty never touches
            # the unbacked tail.
            with torch.cuda.use_mem_pool(self._arena.pool):
                self.tensors = [
                    torch.empty(d.shape, dtype=store_dtype, device=self.device)
                    for d in buffer_descs
                ]

            specs: List[_BufferSpec] = []
            for desc, tensor, reserved_span, aligned_reserved in zip(
                buffer_descs, self.tensors, reserved_spans, aligned
            ):
                if prod(tensor.shape) * itemsize != reserved_span:
                    raise RuntimeError(
                        f"buffer {desc.name!r} tensor bytes "
                        f"{prod(tensor.shape) * itemsize} != reserved span {reserved_span}"
                    )
                offset = tensor.data_ptr() - self._arena.base
                if offset < 0 or offset % gran != 0:
                    raise RuntimeError(
                        f"buffer {desc.name!r} arena offset {offset} not "
                        f"granularity-aligned ({gran})"
                    )
                if offset + aligned_reserved > self._arena.reserved:
                    raise RuntimeError(
                        f"buffer {desc.name!r} [{offset}, {offset + aligned_reserved}) "
                        f"exceeds reservation {self._arena.reserved}"
                    )
                specs.append(_BufferSpec(desc, offset, reserved_span, aligned_reserved))
            self._specs = specs

            # Back one page so slot 0 is resident before capture: capture routes every
            # dummy KV write to slot 0 (out_cache_loc is zeros). finalize() backs the rest.
            self.ensure_prefix(self.page_size)

        for t in self.tensors:
            assert t.is_cuda and t.device.index == self.device_id, (
                f"post-capture KV buffer landed on {t.device}, expected cuda:{self.device_id}"
            )

    # -- backing --------------------------------------------------------------

    @staticmethod
    def _check_span(spec: _BufferSpec, span: int) -> int:
        """Return ``span`` if it fits ``[0, reserved_span]``; raise otherwise."""
        span = int(span)
        if not (0 <= span <= spec.reserved_span):
            raise ValueError(
                f"buffer {spec.desc.name!r}: span {span} outside "
                f"[0, {spec.reserved_span}] (reserved tensor bytes)"
            )
        return span

    def _back_spans(self, span_bytes: Sequence[int]) -> None:
        """Back each buffer to (at least) ``span_bytes[i]``. An out-of-reservation
        span is a descriptor bug: raise before committing anything, never clamp."""
        if self._arena is None:
            raise RuntimeError("backing after close / before construction")
        for spec, span in zip(self._specs, span_bytes):
            self._check_span(spec, span)
        gran = self._arena.granularity
        for spec, span in zip(self._specs, span_bytes):
            want = align_up(
                int(span), gran
            )  # <= aligned_reserved since span <= reserved
            if want > spec.backed_to:
                self._arena.commit_range(spec.offset, want)
                spec.backed_to = want

    def _back_subset(self, pairs: Sequence[Tuple[int, int]]) -> None:
        """``_back_spans`` for an explicit ``(buffer index, span)`` list."""
        if self._arena is None:
            raise RuntimeError("backing after close / before construction")
        for idx, span in pairs:
            self._check_span(self._specs[idx], span)
        gran = self._arena.granularity
        for idx, span in pairs:
            spec = self._specs[idx]
            want = align_up(int(span), gran)
            if want > spec.backed_to:
                self._arena.commit_range(spec.offset, want)
                spec.backed_to = want

    def ensure_prefix(self, num_tokens: int) -> None:
        """Ensure the first ``num_tokens`` slots of every buffer are physically backed."""
        self._back_spans(
            [s.desc.prefix_span_bytes(num_tokens, self.page_size) for s in self._specs]
        )

    def _check_final(self, final_num_tokens: int) -> int:
        final = int(final_num_tokens)
        if not (self.page_size <= final <= self._reserved_num_tokens):
            raise ValueError(
                f"final_num_tokens={final} must satisfy page_size="
                f"{self.page_size} <= final <= reserved={self._reserved_num_tokens}"
            )
        return final

    def _resolve_indices(self, buffer_indices: Optional[Sequence[int]]) -> List[int]:
        """Validate a buffer subset, or return every index when None.

        An out-of-range index is a caller bug and is raised BEFORE anything
        commits or decommits: the seam calls these per wave from
        inside the flip's no-return region, where a half-applied subset
        would leave one layout's layers backed and the other's not.
        """
        if buffer_indices is None:
            return list(range(len(self._specs)))
        out: List[int] = []
        for i in buffer_indices:
            idx = int(i)
            if not (0 <= idx < len(self._specs)):
                raise ValueError(
                    f"buffer index {idx} outside [0, {len(self._specs)}) -- "
                    f"the owner holds {len(self._specs)} buffers"
                )
            out.append(idx)
        return out

    def finalize(
        self,
        final_num_tokens: int,
        buffer_indices: Optional[Sequence[int]] = None,
    ) -> None:
        """Back each buffer's final advertised span; set the final serving capacity.

        ``buffer_indices`` restricts the commit to a SUBSET of the buffers
        (waved seam): the phase flip commits the destination layout
        one layer wave at a time so that only one wave's worth of pages is
        ever held on top of the resting layout. None = every buffer, which
        is the whole-pool behaviour this call has always had.
        """
        final = self._check_final(final_num_tokens)
        indices = self._resolve_indices(buffer_indices)
        self._back_subset(
            [
                (i, self._specs[i].desc.final_span_bytes(final, self.page_size))
                for i in indices
            ]
        )
        if buffer_indices is None:
            self._final_num_tokens = final

    def shrink(
        self,
        final_num_tokens: int,
        buffer_indices: Optional[Sequence[int]] = None,
    ) -> int:
        """dial: decommit every buffer's backing above the span of
        ``final_num_tokens`` and return the bytes actually released to the
        driver. Release is extent-granular (see ``decommit_range``), so the
        remaining backing may exceed the exact span by < 1 commit chunk per
        buffer — ``backed_bytes`` stays the truthful number. Caller must hold
        an idle boundary: rows above the new span must be dead.

        ``buffer_indices`` restricts the release to a SUBSET (waved
        seam), which is what lets the flip hand back one layer wave at a
        time instead of the whole source layout at once."""
        if self._arena is None:
            raise RuntimeError("shrink after close / before construction")
        final = self._check_final(final_num_tokens)
        released = 0
        for idx in self._resolve_indices(buffer_indices):
            spec = self._specs[idx]
            keep = spec.desc.final_span_bytes(final, self.page_size)
            released += self._arena.decommit_range(spec.offset, keep)
            spec.backed_to = self._arena.committed_bytes(spec.offset)
        if buffer_indices is None:
            self._final_num_tokens = final
        return released

    # -- row-range backing, the streamed seam's unit ---------------------
    #
    # ROUNDING IS ASYMMETRIC AND DELIBERATE. A commit must cover every row
    # that will be WRITTEN, so its span runs from the row's own byte offset
    # up to the PADDED end of the top row. A release must never drop a row
    # that will still be READ, so its span starts past the padded end of
    # the bottom row and stops at the plain offset of the top one. Folding
    # these two into one helper -- they look like the same arithmetic --
    # makes the seam unmap live rows at a chunk boundary, which surfaces as
    # data-dependent KV corruption rather than a fault.

    def back_token_span(
        self,
        lo_tokens: int,
        hi_tokens: int,
        buffer_indices: Optional[Sequence[int]] = None,
    ) -> int:
        """Back tokens ``[lo, hi)`` of a buffer subset. Rounds OUTWARD."""
        if self._arena is None:
            raise RuntimeError("back_token_span after close / before construction")
        committed = 0
        for idx in self._resolve_indices(buffer_indices):
            spec = self._specs[idx]
            lo_b = spec.desc.prefix_span_bytes(lo_tokens, self.page_size)
            hi_b = spec.desc.final_span_bytes(hi_tokens, self.page_size)
            hi_b = min(hi_b, spec.reserved_span)
            committed += self._arena.commit_span(spec.offset, lo_b, hi_b)
            spec.backed_to = self._arena.committed_bytes(spec.offset)
        return committed

    def release_token_span(
        self,
        lo_tokens: int,
        hi_tokens: int,
        buffer_indices: Optional[Sequence[int]] = None,
    ) -> int:
        """Release tokens ``[lo, hi)`` of a buffer subset. Rounds INWARD."""
        if self._arena is None:
            raise RuntimeError("release_token_span after close / before construction")
        released = 0
        for idx in self._resolve_indices(buffer_indices):
            spec = self._specs[idx]
            lo_b = spec.desc.final_span_bytes(lo_tokens, self.page_size)
            hi_b = spec.desc.prefix_span_bytes(hi_tokens, self.page_size)
            released += self._arena.decommit_span(spec.offset, lo_b, hi_b)
            spec.backed_to = self._arena.committed_bytes(spec.offset)
        return released

    # -- accessors / teardown -------------------------------------------------

    @property
    def has_commit_chunk(self) -> bool:
        """Whether the span calls can run at all (see ``_require_chunk``)."""
        return bool(self._arena is not None and self._arena.commit_chunk_bytes)

    @property
    def backed_bytes(self) -> int:
        return self._arena.backed_bytes if self._arena is not None else 0

    @property
    def reserved_rows(self) -> int:
        """The VA reservation in rows -- the CEILING a grow can ever reach.

        IMMUTABLE, and that is why it has to be readable. It is fixed
        once at construction and never assigned again, while ``size`` itself
        is mutable at runtime -- the dial writes it on every step. So a
        caller that derives a grow target from a remembered or configured row
        count can aim ABOVE this number, and ``_check_final`` will refuse it
        every single time.

        WHAT THE CONSTRUCTION VALUE IS, and do not re-read the old answer.
        Until F2 it was ``reserved_num_tokens=self.size`` -- the size at
        that instant -- and THAT is the wall: the dial moved ``size``
        past the boot reservation and no grow could ever be accepted again.
        Since e62b1fae26 the caller passes
        ``MHATokenToKVPool._lawful_reserved_tokens()``, i.e.
        ``lawful_reservation_rows(size, admission_reserve, 0)`` =
        ``size + 1 + reserve`` (memory_pool.py, ``KvVmmBufferOwner(...)``), so
        the reservation covers the largest floor the rung can demand AT THE
        BOOT SIZE. Closed and measured 0 from W24 onward.

        AND UNTIL #918 THIS NUMBER WAS NOT BACKED BY BYTES. F2 raised the
        token ceiling and left ``buffer_descs`` sized for ``self.size``, so
        ``reserved_rows`` ran ``1 + reserve`` rows ahead of the tensors it
        claims to describe: ``_check_final`` accepted targets in that gap and
        ``_check_span`` refused them, one phase flip later, on a live rank.
        ``__init__`` now refuses that pair outright and the caller passes ONE
        ``_lawful_reserved_tokens()`` to both sides, so this property and
        ``MHATokenToKVPool.store_bound_rows`` describe the same extent again.

        WHAT IS STILL NOT COVERED, named rather than implied: the law is not
        a FIXED POINT. ``size`` may lawfully climb to this reservation, and at
        ``size == reserved_rows`` the rung's floor is ``reserved_rows + 1 +
        reserve`` -- above the ceiling again. See
        ``test_reservation_fixed_point_848.py`` for the arithmetic and the
        reason it is pinned rather than patched.

        Measured 2026-08-16, 59 times on three ranks:
        ``recovery to 270646 rows failed: ... <= reserved=190596``. Recovery
        is what LIFTS the backing cap, so 59 refusals meant the cap never
        lifted and the corridor guard's only rung above the allocator cache
        stayed dead for the whole boot.
        """
        return int(self._reserved_num_tokens)

    @property
    def uniform_backed_tokens(self) -> int:
        """Tokens backed in EVERY buffer -- the depth a shrink can act on.

        ``backed_bytes`` is a SUM across buffers, so dividing it by the
        all-buffers per-row size yields an AVERAGE depth. That is only the
        real depth when the backing is uniform, and it is not: the waved seam
        releases and restores a layer at a time, and ``decommit_range`` frees
        only extents lying wholly above the keep point PER BUFFER. So a caller
        that trusts the average computes a keep point above the shallowest
        buffer's watermark, and the shrink returns nothing while looking like
        a large one.

        Measured 2026-08-15 on the 2048-chunk boot: the rung read 591872 rows
        from the average, asked to shrink to 320217 and 352067, and got 0 MiB
        nine times; the shrinks that DID pay were the ones whose target was
        below every buffer (73345 from 149504). This is that minimum.

        Zero when the arena is gone, which reads as "nothing to give" -- the
        safe direction for a number that decides how deep to cut.
        """
        if self._arena is None or not self._specs:
            return 0
        depths = []
        for spec in self._specs:
            committed = self._arena.committed_bytes(spec.offset)
            row_bytes = int(getattr(spec.desc, "row_bytes", 0) or 0)
            if row_bytes <= 0:
                return 0
            per_row = max(1, int(getattr(spec.desc, "tokens_per_row", 1) or 1))
            depths.append((committed // row_bytes) * per_row)
        return int(min(depths)) if depths else 0

    def close(self) -> None:
        self.tensors = []
        self._specs = []
        if self._arena is not None:
            self._arena.close()
            self._arena = None
