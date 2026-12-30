# SPDX-License-Identifier: Apache-2.0
"""formhp-kvfloor-async-1105 (FORMHP-KV-FLOOR-ASYNC): the KV stage machine's live floor without a device sync on the scheduler thread.

WHAT THE METAL SHOWED (230cq, 729175d9e, ``boot_..._1105_075934``, MTP drafter, queue 5). Two regimes of the decode round:
DECODE-HOST-SPLIT ``sched_ms`` median ~2 ms with ``sync_ms``/``result_wait_ms`` 5-13 ms (the host waits for the card at the result, as the
spec-v2 overlap should), and ``sched_ms`` 14-26 ms with ``sync_ms`` 0 and ``gpu_idle_ms`` up to 3.7 ms -- the device wait
moved INTO the scheduler span. The timeline segment (TIMELINE-SELF, timeline_top) names it: ``max_live_page``
(``pdflip/d_seat_vram.py:1349``, ``live[ids.detach().to("cpu")] = False``) 11.1 s = 18.1 % of the scheduler thread's minute, the top self
frame; the slow-sched stack sampler of the same boot has ``_shrink_to -> formhp_kv_elastic.<lambda> -> max_live_page`` as its top chain.
Cause: while a KV stage shrink is PENDING (``MemSched.step``), every scheduler iteration asks the floor (``floor_tokens`` lambda in
``formhp_kv_elastic.scheduler_tick``), and ``max_live_page`` copies the allocator's free lists device -> host: a synchronous copy behind the
schedule stream, which waits (``resolve_seq_lens_cpu``: ``publish_ready.wait``) for the round in flight. Under the MTP / spec-v2 order the
host is a whole round ahead, so that copy costs up to a round. The pdflip D path has a back-off for the same read (``_floor_for_shrink``,
NF y6k 01.10.); its premise -- a pending cap keeps new pages below the pending stage, so the floor can only fall -- does NOT hold on Form B
(the Form B tick engages the cap only when a stage change is applied), so it is not reused as is.

WHAT. The floor is read from a SNAPSHOT of the free lists taken without a host wait: the device -> pinned copies are queued on a side stream
behind the current stream (``wait_stream``, GPU-side), with an event. The snapshot is used only when (a) its event completed (``query``, no
wait) and (b) the allocator's free lists are the very tensors it copied -- same storage pointer and length for ``free_pages`` /
``release_pages`` and the stage cap's withheld ids. Every allocation that takes pages re-slices ``free_pages`` (new pointer), every free /
merge / cap edit builds a new tensor; the snapshot holds a reference to the copied tensors, so their storage cannot be reused under the same
pointer. (b) therefore means: no page was taken or returned since the copy was queued, and the snapshot floor IS the live floor -- the same
number ``max_live_page`` returns (same mask, same maximum). A snapshot that fails (b) is dropped and a new one queued; one still in flight
answers "not known yet" (None): ``MemSched._shrink_to`` then keeps the shrink PENDING for this iteration without a compaction pass (the
stage stays where it is -- never a shrink on an unknown floor). A floor is thus late by one or a few rounds, never wrong.

Switch ``FLLIPER_FORMHP_KV_FLOOR_ASYNC`` (default on; 0/false/no/off = ``max_live_page`` as before). One ``FORMHP-KV-FLOOR-ASYNC ON`` line at
the first floor read. FEATURE-EFFECT ``kv-floor-async``: metric = scheduler-thread ms per floor read (target 0.2, physics 0: host bookkeeping
without a wait), counters hit / inflight / stale / queued / sync_reads; ``sync_reads`` > 0 with the switch on = IMPL_GAP.

Fremdprojekte: the pdflip D path's ``_floor_for_shrink`` back-off (this tree) -- looked at, premise does not hold on Form B (above); the
pattern "non-blocking D2H into pinned memory + event, consume on completion" is the one upstream SGLang's overlap scheduler uses for its
result copies (``copy_done``, ``batch_result.copy_to_cpu``) and torch's own ``non_blocking`` contract -- used as is, nothing ported.
"""

from __future__ import annotations

import logging

from flliper.srt.formhp_capture_gate import gated_pin as _gated_pin  # item 12: capgate-1103 -- a cudaHostAlloc beside another thread's recording invalidates it
import os
import time
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

__all__ = ["ENV", "MARK", "enabled", "AsyncFloor", "floor_of", "reset_for_tests"]

ENV = "FLLIPER_FORMHP_KV_FLOOR_ASYNC"
MARK = "FORMHP-KV-FLOOR-ASYNC"
FE_NAME = "kv-floor-async"

_on: Optional[bool] = None
_said = False


def enabled() -> bool:
    global _on
    if _on is None:
        _on = str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")
    return _on


def _tsig(t: Any) -> Optional[Tuple[int, int]]:
    if t is None:
        return None
    try:
        return (int(t.data_ptr()), int(t.numel()))
    except Exception:  # noqa: BLE001 -- not a tensor: identity
        return (id(t), -1)


def _lists(alloc: Any) -> Tuple[Any, Any, Any]:
    cap = getattr(alloc, "_pdflip_kv_stage_cap", None)
    held = getattr(cap, "_withheld", None) if cap is not None else None
    return getattr(alloc, "free_pages", None), getattr(alloc, "release_pages", None), held


def _guard(alloc: Any) -> tuple:
    fp, rp, held = _lists(alloc)
    return (int(getattr(alloc, "num_pages", 0) or 0), _tsig(fp), _tsig(rp), _tsig(held))


def floor_of(num_pages: int, free: Any, release: Any, held: Any) -> int:
    """``max_live_page`` on host tensors: the highest page id in no free list and not withheld (0 = none)."""
    import torch

    n = int(num_pages)
    if n <= 0:
        return 0
    live = torch.ones(n + 1, dtype=torch.bool)
    live[0] = False
    for ids in (free, release, held):
        if ids is not None and ids.numel():
            live[ids.to(torch.int64)] = False
    idx = torch.nonzero(live).flatten()
    return int(idx.max()) if idx.numel() else 0


def _fe():
    try:
        from flliper.srt import feature_effect as fe

        fe.register(FE_NAME, "sched_ms_per_floor_read", 0.2, 0.0,
                    cost="one D2H of the free lists per snapshot on a side stream (no host wait); a shrink waits 1+ rounds for its floor",
                    physics_src="host bookkeeping without a device wait")
        return fe
    except Exception:  # noqa: BLE001
        return None


class AsyncFloor:
    """One per KV elastic executor. ``tokens(alloc, page)`` -> the live floor in tokens, or None while it is not known yet."""

    def __init__(self) -> None:
        self.snap: Optional[Dict[str, Any]] = None
        self.stats = {"hit": 0, "inflight": 0, "stale": 0, "queued": 0, "sync_reads": 0}

    def _queue(self, alloc: Any, guard: tuple) -> None:
        import torch

        fp, rp, held = _lists(alloc)
        srcs = [fp, rp, held]
        host = [None, None, None]
        ev = None
        cuda = [t for t in srcs if t is not None and getattr(t, "is_cuda", False) and t.numel()]
        if cuda:
            dev = cuda[0].device
            side = getattr(self, "_side", None)
            if side is None or getattr(self, "_side_dev", None) != dev:
                side = self._side = torch.cuda.Stream(device=dev)
                self._side_dev = dev
            side.wait_stream(torch.cuda.current_stream(dev))  # GPU-side: behind everything queued so far, the host does not wait
            with torch.cuda.stream(side):
                for i, t in enumerate(srcs):
                    if t is None or not t.numel():
                        host[i] = t
                    elif getattr(t, "is_cuda", False):
                        h = _gated_pin(torch.empty, t.shape, dtype=t.dtype, what="formhp_kv_floor_async.copy")
                        h.copy_(t, non_blocking=True)
                        t.record_stream(side)
                        host[i] = h
                    else:
                        host[i] = t.clone()
                ev = torch.cuda.Event()
                ev.record(side)
        else:
            host = [None if t is None else t.clone() for t in srcs]
        # the device tensors stay referenced with the snapshot: their storage cannot come back under the same pointer
        self.snap = {"guard": guard, "ev": ev, "host": host, "refs": srcs, "value": None}
        self.stats["queued"] += 1

    # -- formhp-roundside-1105: the side-thread job "kv-floor" (FORMHP-ROUND-SIDE) -------------------------------------
    # The HOST MIRROR of the free lists: the side thread copies the lists the round boundary published (references + an event
    # recorded on the scheduler's stream, no wait there), waits for the copy on ITS stream, computes the floor and posts
    # (guard, floor) to the job's mailbox; the round boundary takes it (apply). The round's read below uses it only while the
    # allocator's lists are still the copied tensors (the guard) -- exact, the same number max_live_page returns.
    def _state(self, sched: Any) -> Any:
        from flliper.srt.pdflip import d_seat_vram as V

        alloc = V._kv_allocator(sched)
        if alloc is None:
            return None
        g = _guard(alloc)
        last = getattr(self, "_last_part", None)
        if last is not None and last[0] == g:
            return last   # unchanged lists: the same part, no new event
        fp, rp, held = _lists(alloc)
        ev = self._record() if any(t is not None and getattr(t, "is_cuda", False) for t in (fp, rp, held)) else None
        part = self._last_part = (g, (fp, rp, held), ev)
        return part

    def _record(self) -> Any:
        import torch

        ev = torch.cuda.Event()
        ev.record()   # the scheduler's current stream at the boundary: a record, never a wait
        return ev

    def _copy(self, srcs: Any, ev: Any) -> list:
        """Side thread: the lists into host memory behind ``ev``, then wait for the copy on the side stream."""
        import torch

        host = []
        dev = next(t.device for t in srcs if t is not None and getattr(t, "is_cuda", False))
        side = getattr(self, "_side_stream", None)
        if side is None:
            side = self._side_stream = torch.cuda.Stream(device=dev)
        side.wait_event(ev)
        with torch.cuda.stream(side):
            for t in srcs:
                if t is None or not t.numel():
                    host.append(t)
                elif getattr(t, "is_cuda", False):
                    h = _gated_pin(torch.empty, t.shape, dtype=t.dtype, what="formhp_kv_floor_async.copy")
                    h.copy_(t, non_blocking=True)
                    host.append(h)
                else:
                    host.append(t.clone())
        side.synchronize()   # the SIDE thread waits for its own copy -- never the scheduler thread
        return host

    def _tick(self, state: Any) -> Any:
        part = state.get("kv-floor") if state is not None else None
        if part is None:
            return None
        g, srcs, ev = part
        if getattr(self, "_side_done", None) == g:
            return None
        host = self._copy(srcs, ev) if ev is not None else [None if t is None else t.clone() for t in srcs]
        self._side_done = g
        return (g, floor_of(g[0], host[0], host[1], host[2]))

    def _apply(self, res: Any) -> None:
        self.side_ready = res   # one reference store: O(us), no sync

    def _side_tokens(self, alloc: Any, page: int) -> Optional[int]:
        lists = _lists(alloc)
        if not any(t is not None and getattr(t, "is_cuda", False) for t in lists):
            # host-resident lists (CPU desk, a host allocator): reading them is no device sync -- the exact floor in the path
            self.stats["hit"] += 1
            from flliper.srt.pdflip import d_seat_vram as V

            return int(V.max_live_page(alloc)) * int(page)
        if not getattr(self, "_registered", False):
            from flliper.srt import formhp_round_side as _rs

            self._registered = _rs.register("kv-floor", self._tick, self._apply, state_fn=self._state)
        r = getattr(self, "side_ready", None)
        if r is not None and r[0] == _guard(alloc):
            self.stats["hit"] += 1
            return int(r[1]) * int(page)
        self.stats["inflight" if r is None else "stale"] += 1
        return None

    def tokens(self, alloc: Any, page: int) -> Optional[int]:
        global _said
        t0 = time.perf_counter()
        fe = _fe()
        if not _said:
            _said = True
            logger.info("%s %s: the pending KV shrink reads its live floor from an async snapshot of the free lists (no device sync on "
                        "the scheduler thread; a shrink waits until a snapshot of unchanged lists is in)%s", MARK,
                        "ON" if enabled() else "OFF", "" if enabled() else f" -- {ENV}=0: max_live_page per read as before")
        try:
            if alloc is None:
                return 0
            if not enabled():
                from flliper.srt.pdflip import d_seat_vram as V

                self.stats["sync_reads"] += 1
                if fe is not None:
                    fe.count(FE_NAME, "sync_reads")
                return int(V.max_live_page(alloc)) * int(page)
            lists = _lists(alloc)
            if not any(t is not None and getattr(t, "is_cuda", False) for t in lists):
                # host-resident lists (CPU desk, a host allocator, a test fake): reading them is no device sync -- exact, in the path
                self.stats["hit"] += 1
                if fe is not None:
                    fe.count(FE_NAME, "host_lists")
                from flliper.srt.pdflip import d_seat_vram as V

                return int(V.max_live_page(alloc)) * int(page)   # host tensors: the same function, no device behind it
            try:
                from flliper.srt import formhp_round_side as _rs

                side_on = _rs.enabled()
            except Exception:  # noqa: BLE001
                side_on = False
            if side_on:
                out = self._side_tokens(alloc, page)
                if fe is not None:
                    fe.count(FE_NAME, "hit" if out is not None else "wait")
                return out
            g = _guard(alloc)
            s = self.snap
            if s is not None and s["guard"] != g:
                self.snap = s = None
                self.stats["stale"] += 1
                if fe is not None:
                    fe.count(FE_NAME, "stale")
            if s is not None:
                ev = s["ev"]
                if ev is None or ev.query():
                    if s["value"] is None:
                        h = s["host"]
                        s["value"] = floor_of(s["guard"][0], h[0], h[1], h[2])
                        s["ev"] = None
                    self.stats["hit"] += 1
                    if fe is not None:
                        fe.count(FE_NAME, "hit")
                    return int(s["value"]) * int(page)
                self.stats["inflight"] += 1
                if fe is not None:
                    fe.count(FE_NAME, "inflight")
                return None
            self._queue(alloc, g)
            if fe is not None:
                fe.count(FE_NAME, "queued")
            return None
        finally:
            if fe is not None:
                fe.observe(FE_NAME, (time.perf_counter() - t0) * 1e3)


def floor_callable(ex: Any, alloc: Any, page: int):
    """The Form B tick's ``floor_tokens`` for ``MemSched.step``: the executor's AsyncFloor (built once). Round path: no device read."""
    af = getattr(ex, "_kv_floor_async", None)
    if af is None:
        af = ex._kv_floor_async = AsyncFloor()
    return lambda: af.tokens(alloc, page) if alloc is not None else 0


def reset_for_tests() -> None:
    global _on, _said
    _on = None
    _said = False
