# SPDX-License-Identifier: Apache-2.0
"""PAGE-WATCH (formhp-xid-door-1111 (c)): a LAGGED, sync-free witness that names the WRITER of a page id / KV slot of the wrong unit.

hf6s (857 024 x 64 at t=7) and hf6w (301 059 x 64 at t=30) died on a KV slot far outside the pool; the entry door (a) and the reader checks (b) turn the
death into a named line, but the id's ORIGIN is still unknown: ALLOC-DOOR reads only the extremes, one stats line late, and its stack is the READ boundary's. Both times the
value was a valid, page-aligned TOKEN index sitting where a page id belongs -- the signature of aliasing / use-after-free of an index tensor between streams, or of a unit
mix-up in one writer. This module keeps the evidence at the moment it happens, in the pattern of MAMBA-COW-WATCH (``mem_cache/mamba_cow_watch.py``):

  * at ``free`` (the index list that enters the free list, token indices) and at the allocator's outputs (``alloc`` / ``alloc_extend`` / ``alloc_decode``: the slots handed to a
    request, which end up in ``req_to_token`` through ``assign_req_to_token_pool_func``) the index tensor is copied ``non_blocking`` into a ring of PINNED host buffers and an event is
    recorded behind the copy; nothing waits;
  * with the capture the PYTHON STACK of the writer (file:line:function, 10 frames), the tensor's ``data_ptr`` and its storage's ``data_ptr`` are stored in the ring entry
    (the storage pointer says whether two writers share one buffer -- aliasing), plus the aborts the scheduler received in the 5 s before (``note_abort``: the rid and its age --
    all three deaths came ~2 s after an abort of a request that had just finished);
  * the next capture (or ``poll()``, called by ``PagedTokenToKVPoolAllocator.door_poll``) reads every entry whose event has completed (``event.query()``, never a wait) and, for a
    value outside ``[lo, hi)``, writes ONE named ERROR line with exactly THAT stored stack. A ring slot whose event is not done is not reused (the capture is dropped and
    counted); a tensor longer than ``CAP`` is dropped and counted (prefill-sized allocations; the verify / decode allocations that died are small); a capture inside a CUDA graph
    capture is skipped (a pinned copy and an event record are illegal there).

Decision rule (printed in the line): the witness fires at the FREE of the value -> that caller's unit is wrong (the stack names it); at the allocator's OUTPUT only -> the free list
held the value (a writer the entry door did not see; compare ``ALLOC-DOOR ENTRY``); in neither, but ``req_to_token`` held it -> the value changed after the allocation (aliasing:
repeat the boot with ``TORCH_CUDA_SANITIZER=1``). Never hidden, never changed: the allocator runs as before. ``FLLIPER_PAGE_WATCH=0``: off (default ON).
"""
from __future__ import annotations

import collections
import logging
import os
import sys
import threading
import time
from typing import Any, Deque, List, Optional

logger = logging.getLogger(__name__)

RING = 32
CAP = 4096
ABORT_WINDOW_S = 5.0
_LOCK = threading.Lock()
_RING: List[dict] = []
_PENDING: Deque[dict] = collections.deque()
_ABORTS: Deque[tuple] = collections.deque(maxlen=64)   # (t_monotonic, rid)
_STAT = {"captured": 0, "dropped_busy": 0, "dropped_big": 0, "dropped_noncontig": 0, "skipped_capture": 0, "checked": 0, "bad": 0, "capture_ns": 0, "said": 0}
#: tests read the lines here (capped)
LINES: List[str] = []


def enabled() -> bool:
    return str(os.environ.get("FLLIPER_PAGE_WATCH", "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def _say(msg: str) -> None:
    LINES.append(msg)
    if len(LINES) > 200:
        del LINES[:100]
    logger.error("%s", msg)


def note_abort(rid: Any, now: Optional[float] = None) -> None:
    """The scheduler received an abort for ``rid`` (``Scheduler.abort_request``): remembered for 5 s next to every capture. A deque append -- no lock, no I/O."""
    _ABORTS.append((time.monotonic() if now is None else now, str(rid)))


def _recent_aborts(now: float) -> List[tuple]:
    return [(rid, round(now - t, 2)) for t, rid in list(_ABORTS) if 0.0 <= now - t <= ABORT_WINDOW_S]


def stack_of(n: int = 10, skip: int = 2) -> str:
    """The first ``n`` frames above ``skip``: ``file:line:function`` inner < outer. Names only: no source read, no I/O."""
    out: List[str] = []
    try:
        f = sys._getframe(skip)
        while f is not None and len(out) < n:
            co = f.f_code
            out.append(f"{os.path.basename(co.co_filename)}:{f.f_lineno}:{co.co_name}")
            f = f.f_back
    except Exception:  # noqa: BLE001
        pass
    return "<".join(out) or "-"


def _slot(dev: str, dtype: Any = None) -> Optional[dict]:
    """A FREE ring slot of ``dev`` in the tensor's own dtype (the copy never casts: a cast of a device tensor would allocate unbooked device memory), or None -> the capture
    is dropped. A slot is reused ONLY when it is ``free`` -- i.e. ``poll`` has judged its entry; a slot whose event merely completed still belongs to its pending entry
    (reusing it would make the old entry check NEW data under the OLD stack)."""
    import torch

    dtype = dtype or torch.int64
    for s in _RING:
        if s["dev"] == dev and s["free"] and s["buf"].dtype == dtype:
            return s
    if len(_RING) < RING:
        from flliper.srt.formhp_capture_gate import gated_pin_if

        s = {"dev": dev, "buf": gated_pin_if(dev != "cpu", torch.empty, CAP, dtype=dtype, what="page_watch"), "ev": None, "free": True}
        _RING.append(s)
        return s
    return None


def _check(e: dict) -> int:
    t = e["buf"][: e["n"]]
    lo, hi = int(e["lo"]), int(e["hi"])
    _STAT["checked"] += int(e["n"])
    if lo <= int(t.min()) and int(t.max()) < hi:   # the common case: two host reductions over <= CAP values, no list
        return 0
    vals = t.tolist()
    bad = [(i, int(v)) for i, v in enumerate(vals) if not (lo <= int(v) < hi)]
    if not bad:
        return 0
    _STAT["bad"] += len(bad)
    i0, v0 = bad[0]
    aborts = e["aborts"]
    _say(f"PAGE-WATCH BAD kind={e['kind']} n_bad={len(bad)} of {len(vals)} first: idx={i0} value={v0} (value % 64 = {v0 % 64}, value // 64 = {v0 // 64}) range=[{lo}, {hi}) "
         f"data_ptr={e['ptr']:#x} storage_ptr={e['sptr']:#x} aborts_in_5s_before={aborts if aborts else 'none'} via={e['via']} "
         f"STACK-OF-THE-WRITER={e['stack']} -- read: bad at this FREE = that caller's unit is wrong; bad only at the allocator OUTPUT = the free list held it (compare ALLOC-DOOR ENTRY); "
         f"in neither but in req_to_token = it changed after the allocation (aliasing: TORCH_CUDA_SANITIZER=1). The allocator ran as before.")
    return len(bad)


def _say_cost() -> None:
    """One INFO line per 4096 captures: the witness's own host cost per capture (the measurement the review asked for), the drops and the checked / bad counts."""
    k = _STAT["captured"] // 4096
    if k > _STAT["said"]:
        _STAT["said"] = k
        n = max(1, _STAT["captured"])
        logger.info("PAGE-WATCH captured=%d checked=%d bad=%d capture_host_us_avg=%.1f dropped_busy=%d dropped_big=%d dropped_noncontig=%d skipped_in_graph_capture=%d "
                    "(lagged, sync-free: pinned copy in the tensor's own dtype + event, read when the event is done)", _STAT["captured"], _STAT["checked"], _STAT["bad"],
                    _STAT["capture_ns"] / n / 1e3, _STAT["dropped_busy"], _STAT["dropped_big"], _STAT["dropped_noncontig"], _STAT["skipped_capture"])


def poll() -> int:
    """Read every completed capture (never waits). Returns the bad values found."""
    _say_cost()
    bad = 0
    with _LOCK:
        keep: Deque[dict] = collections.deque()
        while _PENDING:
            e = _PENDING.popleft()
            ev = e["slot"]["ev"]
            if ev is not None and not ev.query():
                keep.append(e)
                continue
            bad += _check(e)
            e["slot"]["free"] = True
        _PENDING.extend(keep)
    return bad


def capture(kind: str, tensor: Any, lo: int, hi: int, via: str = "-", skip: int = 2) -> bool:
    """Queue one lagged range check of the int tensor ``tensor`` (values must lie in ``[lo, hi)``). True = queued / checked. Never raises, never syncs."""
    if not enabled():
        return False
    try:
        import torch

        if tensor is None or not torch.is_tensor(tensor) or tensor.numel() == 0:
            return False
        n = int(tensor.numel())
        if n > CAP:
            _STAT["dropped_big"] += 1
            return False
        if tensor.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            _STAT["skipped_capture"] += 1
            return False
        if not tensor.is_contiguous():
            _STAT["dropped_noncontig"] += 1   # a reshape of a strided tensor would allocate a copy: dropped, counted
            return False
        flat = tensor.reshape(-1)
        t0 = time.perf_counter_ns()
        now = time.monotonic()
        with _LOCK:
            pending = bool(_PENDING)
        if pending:
            poll()
        _STAT["captured"] += 1
        entry = {"n": n, "lo": lo, "hi": hi, "kind": kind, "via": via, "stack": stack_of(10, skip), "ptr": int(tensor.data_ptr()),
                 "sptr": int(tensor.untyped_storage().data_ptr()), "aborts": _recent_aborts(now)}
        if flat.device.type == "cpu":
            entry["buf"] = flat
            _check(entry)
            _STAT["capture_ns"] += time.perf_counter_ns() - t0
            return True
        with _LOCK:
            slot = _slot(str(flat.device), flat.dtype)
            if slot is None:
                _STAT["dropped_busy"] += 1
                return False
            slot["free"] = False
            slot["buf"][:n].copy_(flat, non_blocking=True)   # the SAME dtype: a plain pinned D2H, no temporary on the card
            ev = torch.cuda.Event()
            ev.record()
            slot["ev"] = ev
            entry["slot"], entry["buf"] = slot, slot["buf"]
            _PENDING.append(entry)
        _STAT["capture_ns"] += time.perf_counter_ns() - t0
        return True
    except Exception:  # noqa: BLE001 -- an instrument
        return False


def stats() -> dict:
    return dict(_STAT)


def reset_for_tests() -> None:
    with _LOCK:
        _RING.clear()
        _PENDING.clear()
    _ABORTS.clear()
    del LINES[:]
    for k in _STAT:
        _STAT[k] = 0
