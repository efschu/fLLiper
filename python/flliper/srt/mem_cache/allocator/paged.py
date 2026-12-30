"""
Copyright 2025 SGLang Team
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

from __future__ import annotations

"""
Page-aligned memory pool.
"""


import logging
from typing import TYPE_CHECKING, Optional

import torch

from flliper.kernels.ops.memory.allocator import (
    alloc_decode_kernel,
    alloc_extend_kernel,
)
from flliper.srt.mem_cache import home_stream as _home
from flliper.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator, note_drawn
from flliper.srt.utils import (
    get_bool_env_var,
    get_num_new_pages,
    is_hip,
    next_power_of_2,
)

_is_hip = is_hip()
logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from flliper.srt.mem_cache.memory_pool import KVCache


_SEGMENT_SHUT_SAID = [False]


def segment_ordered() -> bool:
    """What a release that does not wait for the card relies on: that the stream which reads a node's rows comes before whoever gets their memory next. Lists and rows are the planner's and are worked
    on there (home_stream); without that stream on a card nobody makes the order. ``free`` has the card's answer before it lets the rows go."""
    return _home.stream() is not None or not torch.cuda.is_available()


def free_segment_on() -> bool:
    """``FLLIPER_FORMHP_FREE_SEGMENT``: read at every release, so the switch file turns it while the server runs. It does nothing where :func:`segment_ordered` says no."""
    asked = get_bool_env_var("FLLIPER_FORMHP_FREE_SEGMENT")
    if asked and not segment_ordered():
        if not _SEGMENT_SHUT_SAID[0]:
            _SEGMENT_SHUT_SAID[0] = True
            logger.warning("FORMHP-FREE-SEGMENT stays off although FLLIPER_FORMHP_FREE_SEGMENT asks for it: the planner's stream is not known here, rows could be read after their memory has a new owner")
        return False
    return asked


def few_pieces_on() -> bool:
    """``FLLIPER_FORMHP_KV_FEW_PIECES``: read at every order of pages, so the switch file turns it while the server runs."""
    return get_bool_env_var("FLLIPER_FORMHP_KV_FEW_PIECES", "true")


def few_pieces_first(pages: torch.Tensor, need: int, num_pages: int, last_page: Optional[torch.Tensor] = None) -> torch.Tensor:
    """The free pages ``pages`` in the order in which an order of ``need`` of them is served in the fewest pieces: the stretch that begins right behind ``last_page``, the page the sequence ends in
    (it goes on where it lies), then the smallest free stretch that holds the rest whole (of two alike the lower one) and the next larger ones; is there none, the longest stretches first. Inside a
    stretch ascending. The same pages, only their order; a pure function of the list, so every rank that holds the same list has the same order. Nothing here waits for the card (no size that only
    the card knows)."""
    p = torch.sort(pages)[0]
    first = torch.ones_like(p)
    first[1:] = (p[1:] != p[:-1] + 1).to(p.dtype)
    stretch = torch.cumsum(first, 0) - 1
    length = torch.zeros_like(p).scatter_add_(0, stretch, torch.ones_like(p))[stretch]
    top = int(num_pages) + 2
    if last_page is None:
        key = torch.where(length >= int(need), length, 2 * top - length)
    else:
        goes_on = torch.zeros_like(p).scatter_reduce_(0, stretch, p, "amin", include_self=False)[stretch] == last_page.to(p.dtype) + 1
        key = torch.where(length >= int(need) - goes_on.sum(), length, 2 * top - length)          # what does not fit behind it is the order that is left
        key = torch.where(goes_on, torch.zeros_like(key), key)
    return p[torch.sort(key, stable=True)[1]]


def alloc_extend_naive(
    prefix_lens,
    seq_lens,
    last_loc,
    free_pages,
    out_indices,
    page_size,
    device,
):
    extend_lens = seq_lens - prefix_lens
    end_pos = torch.cumsum(extend_lens, 0)
    start_pos = end_pos - extend_lens
    num_new_pages = (seq_lens + page_size - 1) // page_size - (
        prefix_lens + page_size - 1
    ) // page_size
    num_full_new_pages = (seq_lens) // page_size - (
        prefix_lens + page_size - 1
    ) // page_size
    need_page = num_new_pages - num_full_new_pages
    end_new_pages = torch.cumsum(num_new_pages, 0)
    start_new_pages = end_new_pages - num_new_pages
    pos_in_page = torch.arange(page_size, device=device, dtype=torch.int32)
    for i in range(len(prefix_lens)):
        num1 = (
            min(
                seq_lens[i],
                (prefix_lens[i] + page_size - 1) // page_size * page_size,
            )
            - prefix_lens[i]
        )
        if num1:
            out_indices[start_pos[i] : start_pos[i] + num1] = (
                last_loc[i] + 1 + pos_in_page[:num1].view(-1)
            )

        if prefix_lens[i] + num1 == seq_lens[i]:
            continue

        num2 = (
            seq_lens[i] // page_size - (prefix_lens[i] + page_size - 1) // page_size
        ) * page_size
        if num2:
            pages = (
                free_pages[start_new_pages[i] : end_new_pages[i] - need_page[i]]
                * page_size
            )
            out_indices[start_pos[i] + num1 : start_pos[i] + num1 + num2] = (
                pages.view(-1, 1) + pos_in_page.view(1, -1)
            ).view(-1)

        if prefix_lens[i] + num1 + num2 == seq_lens[i]:
            continue

        num3 = seq_lens[i] - seq_lens[i] // page_size * page_size
        if num3:
            out_indices[end_pos[i] - num3 : end_pos[i]] = (
                free_pages[end_new_pages[i] - 1] * page_size + pos_in_page[:num3]
            ).view(-1)


class PagedTokenToKVPoolAllocator(BaseTokenToKVPoolAllocator):
    """
    An allocator managing the indices to kv cache data.

    This class has the same interface as `TokenToKVPoolAllocator` but the output
    of one request is always page-aligned.

    TODO: fuse last_loc into the kernel.
    """

    def __init__(
        self,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        device: str,
        kvcache: KVCache,
        need_sort: bool,
    ):
        super().__init__(size, page_size, dtype, device, kvcache, need_sort)
        self.num_pages = size // page_size
        self.debug_mode = get_bool_env_var("FLLIPER_DEBUG_MEMORY_POOL")

        # Pre-warm the torch.unique HIP kernel used in free(). When a request
        # finishes with a prompt that already exists in the radix tree (e.g.
        # bench_serving sending the same warmup+measured prompt), the radix
        # cache's _insert_helper frees the duplicate KV indices via
        # token_to_kv_pool_allocator.free(value[start:prefix_len]). That call
        # path runs `torch.unique(free_index // self.page_size)` on a
        # ~prompt_len-sized int64 tensor. The first such call on AMD ROCm
        # JIT-compiles rocPRIM sort/unique kernels and costs ~200ms, which
        # shows up as a mysterious "second-request slow" (Run 1) for
        # repeated-prompt benchmarks. Running it once at init time moves
        # that JIT cost to startup. This is a ROCm-only JIT cost, so the
        # warm-up is gated on _is_hip and skipped on other platforms.
        if _is_hip and torch.cuda.is_available():
            try:
                _warmup = torch.arange(1024, dtype=torch.int64, device=device)
                _ = torch.unique(_warmup // page_size)
                torch.cuda.synchronize()
            except Exception:
                pass
        self.clear()

    # -- ALLOC-DOOR (formhp-alloc-door-1112; hf6s Xid 13: append_kernel got a KV row 54 849 536 = 857 024 x 64, 857 024 is itself a page-aligned TOKEN index) ----
    # An instrument, no behaviour (switch FLLIPER_ALLOC_DOOR, default on): on the device and WITHOUT a sync the allocator keeps the RUNNING MIN and MAX of every page id it hands
    # out (alloc / alloc_extend / alloc_decode: the ids it takes off the free list) and of every index ``free`` receives -- per call one ``torch.aminmax`` plus two in-place
    # ``torch.minimum`` / ``torch.maximum`` into a four-word device tensor (three launches, no O(n) helper tensor). The read judges the extremes: ids outside 1..num_pages
    # at alloc, indices outside 0..size+page_size-1 at free. ``door_poll`` (called from the pool-stats read, the census every stats line takes) copies the tensor to a pinned
    # host buffer with a non-blocking copy and reads the PREVIOUS copy once its event says it is done (a query, never a wait), names a hit ONCE with the stack of that
    # READ boundary (not the writer's: the extremes say WHAT, the value's shape says WHO) and writes one ``ALLOC-DOOR armed`` line at the first poll. A hit at alloc = the free
    # list already held an invalid id (a writer that bypasses ``free``'s division: token index in free_pages / release_pages); at free = a caller passed a non-token index.
    _DOOR_A_LO, _DOOR_A_HI, _DOOR_F_LO, _DOOR_F_HI = 0, 1, 2, 3
    _I64MAX, _I64MIN = 2 ** 63 - 1, -(2 ** 63)
    # formhp-xid-door-1111 (a): the ENTRY door. Words [4 .. 4 + _DOOR_E_N) count, per SOURCE of a page-id list, the ids that entered it outside 0..num_pages (see
    # ``sanitize_pages``); the door tensor is 4 + _DOOR_E_N words, the four extremes above are unchanged.
    _DOOR_E0, _DOOR_E_N = 4, 8
    #: qwen-1224: the word behind them: orders ``alloc_extend_kernel`` refused, because the lengths on the card were not the ones the host had counted the block and the pages for
    _DOOR_R = _DOOR_E0 + _DOOR_E_N

    def _door_enabled(self) -> bool:
        on = self.__dict__.get("_door_on")
        if on is None:
            try:
                from flliper.srt.environ import envs

                on = bool(envs.FLLIPER_ALLOC_DOOR.get())
            except Exception:  # noqa: BLE001 - no env layer: on
                import os as _os

                on = str(_os.environ.get("FLLIPER_ALLOC_DOOR", "1") or "1").strip().lower() not in ("0", "false", "no", "off")
            self._door_on = on
        return on

    def _door_tensor(self):
        d = self.__dict__.get("_door")
        if d is None:
            d = self._door = torch.tensor([self._I64MAX, self._I64MIN, self._I64MAX, self._I64MIN] + [0] * (self._DOOR_E_N + 1), dtype=torch.int64, device=self.device)
            self._door_host = [self._I64MAX, self._I64MIN]   # free() of a CPU tensor: the running (min, max) on the host
            self._door_polls = 0
            self._door_named = False
            self._door_armed = False
        return d

    def _door_extremes(self, x: torch.Tensor, lo_i: int, hi_i: int) -> None:
        d = self._door
        mn, mx = torch.aminmax(x)
        torch.minimum(d[lo_i], mn, out=d[lo_i])
        torch.maximum(d[hi_i], mx, out=d[hi_i])

    def _door_pages(self, pages: torch.Tensor) -> None:
        """Fold the ids about to be handed out into the running min / max. Device only, no sync, no O(n) temporary."""
        try:
            if not self._door_enabled() or pages.numel() == 0:
                return
            d = self._door_tensor()
            if pages.device != d.device:
                return
            self._door_extremes(pages, self._DOOR_A_LO, self._DOOR_A_HI)
        except Exception:  # noqa: BLE001 - an instrument never raises
            pass

    def _door_free(self, free_index: torch.Tensor) -> None:
        """Fold the indices ``free`` receives into the running min / max (device tensors on the device; CPU tensors on the host). No sync, no O(n) temporary."""
        try:
            if not self._door_enabled():
                return
            d = self._door_tensor()
            if free_index.device == d.device:
                self._door_extremes(free_index, self._DOOR_F_LO, self._DOOR_F_HI)
            else:
                mn, mx = torch.aminmax(free_index)
                self._door_host[0] = min(self._door_host[0], int(mn))
                self._door_host[1] = max(self._door_host[1], int(mx))
        except Exception:  # noqa: BLE001
            pass

    def _door_verdict(self, vals):
        """(alloc_bad_value | None, free_bad_value | None) from the 4 extremes (+ the host-side free extremes)."""
        a_lo, a_hi, f_lo, f_hi = (int(x) for x in list(vals)[:4])
        f_lo, f_hi = min(f_lo, self._door_host[0]), max(f_hi, self._door_host[1])
        a_bad = a_hi if a_hi > self.num_pages else (a_lo if a_lo < 1 and a_lo != self._I64MAX else None)
        hi = int(self.size) + int(self.page_size)
        f_bad = f_hi if f_hi >= hi else (f_lo if f_lo < 0 and f_lo != self._I64MAX else None)
        return a_bad, f_bad

    # -- formhp-xid-door-1111 (a): the ENTRY door of the free lists --------------------------------------------------------------------------------------
    # hf6s and hf6w: a page id of the wrong unit (857 024, 301 059 = token indices of the pool) reached a request's req_to_token row; the cause is a
    # writer not yet named (formhp-xid-door-1111 (c) is the witness). Every page id that ENTERS a free list through ``free`` goes through ``sanitize_pages``: an id outside
    # 0..num_pages is replaced, on the device and WITHOUT a sync (``torch.where``, the length stays), by the SENTINEL page ``num_pages + 1`` -- a page whose rows lie at or
    # above ``size`` (so APPEND-OOB and the readers of (b) refuse every access to it: nothing is written, nothing outside the pool is read) -- and the replaced ids are
    # COUNTED per source into the door tensor. The sentinel must never reach a request: (1) the count is read by ``door_poll`` (async copy + event query, no clock); a hit
    # COMPACTS both free lists once (the one boolean-index SYNC of this path, named: the defect path); (2) a sentinel that was handed out before the compaction shows
    # as an alloc extreme == num_pages + 1; the scheduler hook ``formhp_alloc_sentinel.scheduler_tick`` then names and ABORTS the requests whose req_to_token row holds it.
    # The valid path is bit-identical (same ids, same order); id 0 (the padded page) is not touched (unchanged behaviour).
    def _entry_source_id(self, source: str) -> int:
        srcs = self.__dict__.setdefault("_entry_sources", [])
        if source in srcs:
            return srcs.index(source)
        if len(srcs) < self._DOOR_E_N:
            srcs.append(source)
            return len(srcs) - 1
        return self._DOOR_E_N - 1   # more sources than words: the last word is shared (named "other" in the line)

    def sanitize_pages(self, pages: torch.Tensor, source: str = "free") -> torch.Tensor:
        """``pages`` with every id outside ``0..num_pages`` replaced by the sentinel page ``num_pages + 1`` (same length, no sync) and counted for ``source``.
        Door off / a page tensor on another device than the door: unchanged. Never raises."""
        try:
            if not self._door_enabled() or pages.numel() == 0:
                return pages
            d = self._door_tensor()
            if pages.device != d.device:
                return pages
            bad = (pages < 0) | (pages > self.num_pages)
            d[self._DOOR_E0 + self._entry_source_id(source)] += bad.sum()
            return torch.where(bad, torch.full_like(pages, self.num_pages + 1), pages)
        except Exception:  # noqa: BLE001 - the door never breaks the free path
            return pages

    def _watch(self, kind: str, tensor: torch.Tensor) -> None:
        """formhp-xid-door-1111 (c): hand an index tensor (the slots this allocator hands out, the token indices ``free`` receives) to the lagged witness
        (``formhp_page_watch``: pinned copy + event, the writer's stack stored, read when the event is done -- no sync, no clock). Token indices must lie in ``[0, size + page_size)``.
        Door off / any error: nothing happens."""
        try:
            if not self._door_enabled():
                return
            from flliper.srt import formhp_page_watch as _pw

            _pw.capture(kind, tensor, 0, int(self.size) + int(self.page_size), via=type(self).__name__, skip=3)
        except Exception:  # noqa: BLE001 - an instrument never raises
            pass

    def sentinel_page(self) -> int:
        return int(self.num_pages) + 1

    def door_entry_counts(self, vals) -> dict:
        """{source: replaced ids} from the door words (``vals`` = the door tensor's values)."""
        out = {}
        srcs = self.__dict__.get("_entry_sources", [])
        v = list(vals)
        for i, name in enumerate(srcs):
            n = int(v[self._DOOR_E0 + i]) if len(v) > self._DOOR_E0 + i else 0
            if n:
                out[name] = n
        return out

    def compact_free_lists(self) -> int:
        """The DEFECT PATH of the entry door: take every id outside ``0..num_pages`` (the sentinel) out of ``free_pages`` and ``release_pages``. ONE boolean-index pass per
        list -- a device sync; allowed here and named in the line (the normal path never calls it). Returns the ids removed."""
        removed = 0
        for name in ("free_pages", "release_pages"):
            lst = getattr(self, name, None)
            if lst is None or lst.numel() == 0:
                continue
            keep = (lst >= 0) & (lst <= self.num_pages)
            n_bad = int((~keep).sum().item())
            if n_bad:
                setattr(self, name, lst[keep])
                removed += n_bad
        if removed:
            notify = getattr(self, "_notify_lists_rewritten", None)
            if callable(notify):
                notify()
        logger.error("ALLOC-DOOR COMPACT removed=%d sync=yes (defect path: the free lists held page ids outside 0..%d; the sentinel page %d never stays on a list)",
                     removed, self.num_pages, self.num_pages + 1)
        return removed

    def door_state(self):
        """(alloc_bad_value | None, free_bad_value | None) from ONE device read (a SYNC: tests / manual use only, never the stats path). Never raises."""
        try:
            d = self._door_tensor()
            return self._door_verdict([int(x) for x in d.tolist()])
        except Exception:  # noqa: BLE001
            return None, None

    class _DoorStage:
        """The sync-free read of the door: a pinned host buffer, an async device->host copy and an event that says the copy is done. ``done`` is a QUERY (never a wait)."""

        def __init__(self, device, n: int = 4 + 8 + 1):
            from flliper.srt.formhp_capture_gate import gated_pin

            self.buf = gated_pin(torch.zeros, int(n), dtype=torch.int64, what="paged.door")
            self.event = torch.cuda.Event()
            self.device = device

        def copy(self, d) -> None:
            self.buf.copy_(d, non_blocking=True)
            self.event.record()

        def done(self) -> bool:
            return bool(self.event.query())

        def values(self):
            return self.buf.tolist()

    def _door_async_values(self, d):
        """The door's 4 words WITHOUT a sync, one stats line late: at each call, if the copy issued by an earlier call has finished (event query, no wait) its
        buffer is returned, and a new async copy is issued when none is in flight. A CPU door is read directly (no device). None = nothing new to read."""
        if d.device.type != "cuda" and getattr(self, "_door_stage_factory", None) is None:
            return [int(x) for x in d.tolist()]
        st = self.__dict__.get("_door_stage")
        if st is None:
            factory = getattr(self, "_door_stage_factory", None) or PagedTokenToKVPoolAllocator._DoorStage
            st = self._door_stage = factory(d.device)  # the test stubs take only the device; the real stage sizes itself by the door tensor
            if factory is PagedTokenToKVPoolAllocator._DoorStage and st.buf.numel() != d.numel():
                st = self._door_stage = factory(d.device, int(d.numel()))
            self._door_inflight = False
        out = None
        if self._door_inflight and st.done():
            out = st.values()
            self._door_inflight = False
        if not self._door_inflight:
            st.copy(d)
            self._door_inflight = True
        return out

    def _door_entry_verdict(self, d, vals) -> None:
        """The entry door's words: a rise names the sources once (ERROR) and COMPACTS the free lists (the defect path, a named sync). Never raises."""
        counts = self.door_entry_counts(vals)
        total = sum(counts.values())
        seen = int(self.__dict__.get("_entry_seen", 0))
        if total <= seen:
            return
        self._entry_seen = total
        first = not self.__dict__.get("_entry_named", False)
        self._entry_named = True
        logger.error("ALLOC-DOOR ENTRY n=%d (new %d)%s by source %s: page ids outside 0..%d entered a free list and were replaced by the sentinel page %d "
                     "(rows >= size: every access to it is refused by APPEND-OOB and the QSA readers). The ids' unit is the cause to find: a token index / a bad cell "
                     "reached free() (formhp-xid-door-1111 (c) names the writer).", total, total - seen, " first" if first else "", counts, self.num_pages, self.num_pages + 1)
        self.compact_free_lists()
        from flliper.srt import formhp_pool_rebuild as _rebuild   # qwen-1224

        _rebuild.lost(f"{total - seen} page number(s) outside 0..{self.num_pages} entered the K/V free list")

    def _door_refused_verdict(self, vals) -> None:
        """qwen-1224: the kernel refused an order (see ``alloc_extend_kernel``): named, and the scheduler hook looks for the request whose rows were not given (``formhp_alloc_sentinel._refused_order``)."""
        n = int(vals[self._DOOR_R]) if len(vals) > self._DOOR_R else 0
        seen = int(self.__dict__.get("_refused_seen", 0))
        if n <= seen:
            return
        self._refused_seen = n
        self.sentinel_alloc_pending = self.order_refused_pending = True
        logger.error("ALLOC-DOOR REFUSED n=%d (new %d): the lengths of an order on the card were not the ones the host had counted its block for -- nothing was written, no foreign byte was touched; the request's rows "
                     "are not its own now, the scheduler hook looks for it (a DEFECT: somebody changed the lengths under the card)", n, n - seen)

    def door_poll(self) -> None:
        """Called from the pool-stats census (an event of that line, no clock, no wait for the device): reads the door's previous async copy and issues the next. The first
        poll writes one ``ALLOC-DOOR armed`` line; the first hit is named ONCE (ERROR + the stack of this READ boundary), a later new extreme as one short line. Never raises."""
        try:
            if not self._door_enabled():
                return
            d = self._door_tensor()
            if not self._door_armed:
                self._door_armed = True
                logger.info("ALLOC-DOOR armed on %s: num_pages=%d size=%d page_size=%d device=%s (running min/max of the ids handed out and freed, read one stats line late; "
                            "silence = nothing out of range; FLLIPER_ALLOC_DOOR=0 off)", type(self).__name__, int(self.num_pages), int(self.size), int(self.page_size), d.device)
            self._door_polls += 1
            try:  # formhp-xid-door-1111 (c): the lagged witness is read at the same census (completed captures only, never a wait)
                from flliper.srt import formhp_page_watch as _pw

                _pw.poll()
            except Exception:  # noqa: BLE001
                pass
            vals = self._door_async_values(d)
            if vals is None:
                return
            self._door_entry_verdict(d, vals)
            self._door_refused_verdict(vals)
            a_bad, f_bad = self._door_verdict(vals)
            if a_bad == self.num_pages + 1:
                # the SENTINEL page was handed out to a request before the compaction ran (formhp-xid-door-1111 (a)): a named event for the scheduler hook, and the
                # alloc extreme is reset (an async device write) so the NEXT sentinel alloc is seen again; the generic HIT line below stays for every other extreme
                self.sentinel_alloc_pending = True
                self.sentinel_allocs = int(self.__dict__.get("sentinel_allocs", 0)) + 1
                logger.error("ALLOC-DOOR SENTINEL-ALLOC #%d: page %d (the entry door's placeholder, rows >= size %d) was handed out to a request -- the scheduler hook names "
                             "and aborts the requests that hold it", self.sentinel_allocs, self.num_pages + 1, int(self.size))
                try:
                    d[self._DOOR_A_HI] = self._I64MIN
                except Exception:  # noqa: BLE001
                    pass
                a_bad = None
            if a_bad is None and f_bad is None:
                return
            key = (a_bad, f_bad)
            if not self._door_named:
                self._door_named = True
                import traceback as _tb

                logger.error(
                    "ALLOC-DOOR HIT alloc_extreme=%s (%% page_size == 0: %s; // page_size = %s) free_extreme=%s num_pages=%d size=%d page_size=%d "
                    "-- an id outside the allocator's range was on the free list when it was handed out (alloc) / a non-token index reached free(). "
                    "A page-aligned extreme (x %% page_size == 0) is a TOKEN index that entered free_pages / release_pages without ``// page_size``. "
                    "Stack of the READ boundary (the writer is not on it): %s",
                    a_bad, (a_bad % self.page_size == 0) if a_bad is not None and self.page_size else "-", (a_bad // self.page_size) if a_bad is not None and self.page_size else "-",
                    f_bad, self.num_pages, int(self.size), self.page_size,
                    " | ".join(_tb.format_stack(limit=6)[:-1]).replace("\n", " ")[-900:])
                self._door_last = key
            elif key != getattr(self, "_door_last", None):
                self._door_last = key
                logger.error("ALLOC-DOOR HIT (a new extreme) alloc_extreme=%s free_extreme=%s", a_bad, f_bad)
        except Exception as exc:  # noqa: BLE001 - an instrument never raises, but a dead door is named once
            if not self.__dict__.get("_door_dead_named"):
                self._door_dead_named = True
                logger.warning("ALLOC-DOOR poll failed (%s: %s): the door is not read on this allocator", type(exc).__name__, exc)

    # -- FORMHP-KV-FEW-PIECES ----------------------------------------------------------------------------------------------------------------------------------
    # ``free`` puts what comes back in FRONT of the list and nobody ever sorts it (``need_sort`` is for a disaggregated server), so a new prompt is made of the leaves the tree gave up last, each a
    # stretch of its own, and what it leaves behind one day is cut smaller again. On the device the loads of a layer's keys and values that run ahead of a prompt's attention copy stretch by stretch and
    # gave up above 96 of them: in 1 of 64 deep wide passes of the first ten minutes of three starts, in 168 of 301 later; each such pass took 47 to 80 ms longer than the same one with its loads ahead.
    #
    # PLACEMENT only: nothing is copied or freed, ``available_size()`` is the same. An order that two others wrote the list for (an owner bias or placement, D-LOW-FIRST) is left to them.
    #
    # What it can do: played through on this pool's size with leaves as small as the device's (10 to 50 pages), the pieces a thousand pages in the last quarter of 96 conversations go from 91 to 52, of
    # one long agent's from 200 to 81. A pool that is always full leaves no choice; with 2 048 of the 32 768 pages kept free (room made ahead, not built here) they would be 15 and 4.
    _FEW_MARK = "FORMHP-KV-FEW-PIECES"

    def _in_few_pieces(self, need: int, last_loc: Optional[torch.Tensor] = None) -> None:
        """Before ``need`` pages are taken off the head of the list; ``last_loc`` = the row ONE sequence ends in (a tensor of one, on the list's device: it is not read here). Without it the list is
        ordered anew only when somebody gave pages back or changed it since, or when it was ordered for a smaller order."""
        if need < 2 or self.drawn is not None or not few_pieces_on():      # (drawn: some rows on the list hold something and stand last)
            return
        f = self.free_pages
        if f.numel() < 2 or getattr(self, "_owner_bias", None) is not None or getattr(self, "_owner_placement", None) is not None or getattr(self, "_pdflip_low_first_every", 0):
            return
        was = None if last_loc is not None else self.__dict__.get("_few_list")
        if was is not None and need <= was[1] and f.untyped_storage().data_ptr() == was[0].untyped_storage().data_ptr():
            return                                                                         # was[0] is alive, so nobody else's list can lie at its address
        self.free_pages = few_pieces_first(f, need, self.num_pages, None if last_loc is None else last_loc.reshape(-1)[:1] // self.page_size)
        n = self.__dict__.get("_few_n", 0) + 1
        self._few_n, self._few_list = n, (self.free_pages, int(need))
        if n == 1:
            logger.info("%s ON: %d free pages ordered for one of %d (page_size %d): right behind the sequence's last page, else the smallest free stretch that holds it whole, else the longest first "
                        "(FLLIPER_FORMHP_KV_FEW_PIECES=0 = off the head of the list as it comes, also in the switch file)", self._FEW_MARK, int(f.numel()), int(need), int(self.page_size))

    def alloc(self, need_size: int):
        # page-aligned allocation, returning contiguous indices of pages
        if self.debug_mode:
            assert (
                need_size % self.page_size == 0
            ), "The allocation size should be page-aligned"

        num_pages = need_size // self.page_size
        if getattr(self, "_owner_placement", None) is not None:
            self._owner_placement_tick()
        if getattr(self, "_pdflip_low_first_every", 0):
            self._pdflip_low_first_tick()
        if self.need_sort and num_pages > len(self.free_pages):
            self.merge_and_sort_free()
        if num_pages > len(self.free_pages):
            return None
        self._in_few_pieces(num_pages)

        out_pages = self.free_pages[:num_pages]
        self._door_pages(out_pages)
        self.free_pages = self.free_pages[num_pages:]
        note_drawn(self, out_pages)

        out_indices = (
            out_pages[:, None] * self.page_size
            + torch.arange(self.page_size, device=self.device)
        ).reshape(-1)
        self._watch("alloc:out", out_indices)

        return out_indices

    def alloc_extend(
        self,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
        extend_num_tokens: int,
        num_new_pages: int = None,
    ):
        if self.debug_mode:
            assert torch.all(
                (last_loc + 1) % self.page_size == prefix_lens % self.page_size
            )

        bs = len(prefix_lens)
        if getattr(self, "_owner_placement", None) is not None:
            self._owner_placement_tick()
        if getattr(self, "_pdflip_low_first_every", 0):
            self._pdflip_low_first_tick()
        if self.need_sort and extend_num_tokens // self.page_size + bs + 1 > len(
            self.free_pages
        ):
            self.merge_and_sort_free()

        # formhp-allocnull-1103: the page count is checked BEFORE the kernel, never after it.
        # An exhausted free list is a zero-numel tensor and torch hands such a tensor's data_ptr() out as
        # NULL (torch.arange(5)[5:].data_ptr() == 0), so the kernel's free_page_ptr loads read address 0.
        # gpucore.771 (formb230ap2 TP0 2026-11-03, rid e9d2d17f pre_len=168384 seq_len=168556)
        # and gpucore.715 (formb205 TP0 2026-10-30 14:01, full_available_size=0): alloc_extend_kernel
        # errorpc +3728 = LDG.E.64 on free_page_ptr, base register UR4:UR5 = 0x0. The old order returned
        # None afterwards and the next synchronizing call (torch.unique in free()) met the device fault.
        # Same order as MultiEndedAllocator.alloc_extend ("CPU-only count BEFORE the kernel").
        if num_new_pages is None:
            num_new_pages = get_num_new_pages(
                seq_lens=seq_lens_cpu,
                page_size=self.page_size,
                prefix_lens=prefix_lens_cpu,
            )
        if num_new_pages > len(self.free_pages):
            return None
        self._in_few_pieces(num_new_pages, last_loc if bs == 1 and last_loc.device == self.free_pages.device else None)

        self._door_pages(self.free_pages[:num_new_pages])
        # qwen-1224: rows of the sentinel page until the kernel has filled them: what an order it refuses leaves behind is written and read by nobody (APPEND-OOB, the QSA readers)
        out_indices = torch.full((extend_num_tokens,), self.sentinel_page() * self.page_size, dtype=torch.int64, device=self.device)

        alloc_extend_kernel[(bs,)](
            prefix_lens,
            seq_lens,
            last_loc,
            self.free_pages,
            out_indices,
            next_power_of_2(bs),
            self.page_size,
            self._door_tensor()[self._DOOR_R :],
            int(extend_num_tokens),
            int(num_new_pages),
        )

        if self.debug_mode:
            assert len(torch.unique(out_indices)) == len(out_indices)

        note_drawn(self, self.free_pages[:num_new_pages])
        self.free_pages = self.free_pages[num_new_pages:]
        self._watch("alloc_extend:out", out_indices)
        return out_indices

    def alloc_decode(
        self,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
    ):
        if self.debug_mode:
            assert torch.all(
                (last_loc + 2) % self.page_size == seq_lens % self.page_size
            )

        bs = len(seq_lens)
        if getattr(self, "_owner_placement", None) is not None:
            self._owner_placement_tick()
        if getattr(self, "_pdflip_low_first_every", 0):
            self._pdflip_low_first_tick()
        if self.need_sort and bs > len(self.free_pages):
            self.merge_and_sort_free()

        # formhp-allocnull-1103: same order as alloc_extend -- an empty free list is a NULL free_page_ptr.
        num_new_pages = get_num_new_pages(
            seq_lens=seq_lens_cpu,
            page_size=self.page_size,
            decode=True,
        )
        if num_new_pages > len(self.free_pages):
            return None

        self._door_pages(self.free_pages[:num_new_pages])
        out_indices = torch.empty((bs,), dtype=torch.int64, device=self.device)
        alloc_decode_kernel[(bs,)](
            seq_lens,
            last_loc,
            self.free_pages,
            out_indices,
            next_power_of_2(bs),
            self.page_size,
        )

        if self.debug_mode:
            assert len(torch.unique(out_indices)) == len(out_indices)

        note_drawn(self, self.free_pages[:num_new_pages])
        self.free_pages = self.free_pages[num_new_pages:]
        self._watch("alloc_decode:out", out_indices)
        return out_indices

    def alloc_owner_matched_classes(self, mod, class_bounds, class_needs):
        """kv-session-offload (S1) restore: allocate slots whose residue
        ``slot % mod`` falls into per-class bounds ``[lo, hi)`` -- one class
        per DCP rank under the weighted owner rule, so each restored token
        lands on the rank that holds its host-backup row.

        page_size must be 1 (the uneven-DCP allocator keeps the natural page
        size, so page id == slot id). Deterministic: picks the FIRST n free
        slots of each class in current free-list order, identical on every
        rank (the free list is replicated scheduler state). Returns a list
        of int64 slot tensors (one per class, ascending pick order) and
        removes them from the free list, or None (state unchanged) when any
        class has too few free slots. Never called on the default path."""
        assert self.page_size == 1, (
            "alloc_owner_matched_classes requires page_size == 1"
        )
        if len(self.release_pages) > 0:
            self.merge_and_sort_free()
        pages = self.free_pages
        res = pages % mod
        take_mask = torch.zeros_like(pages, dtype=torch.bool)
        picks = []
        for (lo, hi), need in zip(class_bounds, class_needs):
            m = (res >= lo) & (res < hi)
            idxs = m.nonzero(as_tuple=False).flatten()[:need]
            if idxs.numel() < need:
                return None
            take_mask[idxs] = True
            picks.append(pages[idxs].to(torch.int64))
        self.free_pages = pages[~take_mask]
        for pick in picks:
            note_drawn(self, pick)
        return picks

    def free(self, free_index: torch.Tensor):
        if free_index.numel() == 0:
            return

        _home.read_here(free_index)
        self._door_free(free_index)
        self._watch("free:in", free_index)
        if self.is_not_in_free_group:
            self._release_pages(self.sanitize_pages(torch.unique(free_index // self.page_size), "free"), free_index)
        else:
            self.free_group.append(free_index)

        if self.debug_mode:
            assert len(torch.unique(self.free_pages)) == len(self.free_pages)

    def _release_pages(self, page_ids: torch.Tensor, free_index: torch.Tensor) -> None:
        """The pages of the rows ``free_index`` onto the free list."""
        trail = getattr(self, "_free_trail", None)
        if trail is not None:   # KV-FREE-TRAIL: which call gave a page back twice, :meth:`free` or :meth:`free_segment` (a reference to the ids just made + a short stack, no sync; free_trail.py)
            trail.note(page_ids)
        if self.need_sort:
            self.release_pages = torch.cat((page_ids, self.release_pages))
        else:
            self.free_pages = torch.cat((page_ids, self.free_pages))
        # Token-index semantics for listeners (grouped frees are
        # notified once, via free_group_end re-entering here).
        self._notify_free(free_index)
        if getattr(self, "_owner_placement", None) is not None:
            self._owner_placement_touch()

    def free_segment(self, free_index: torch.Tensor, *, start_pos: int = 0) -> None:
        """:meth:`free` for whole pages of ONE sequence, its rows in their order from position ``start_pos`` on: no wait for the card (SGLang #32701, Apache-2.0: ``free_segment``, adapted).

        ``free`` asks the card how many pages ``torch.unique`` found, and the scheduler stands until everything queued in front of that answer has run -- once a leaf, while the tree makes room for the
        next piece of a long prompt: 6 to 14 ms of a pause in which every card stands still (Qwen, starts 16e, 16g2, 16h of 24.12.2026). Every ``page_size``-th row names its page: the host knows the
        number, and the free list is the one ``free`` would have left, id for id (the pages in ascending order).

        Ours beside theirs: that the rows of a page are that page's is not taken for granted but looked at on the card, without waiting. A page whose rows are not, or that is there twice, goes to nobody:
        the entry door's sentinel takes its place, is counted under this name and taken out again (``sanitize_pages``) -- pages lost by name, never one handed to two requests. Rows that are no whole
        pages, a window of staged frees, no door: the old way."""
        ps, n = int(self.page_size), int(free_index.numel())
        if n == 0:
            return
        if not free_segment_on():
            self.free(free_index)
            return
        why = ("the rows begin inside a page" if int(start_pos) % ps else "no whole pages" if n % ps else "a window of staged frees is open" if not self.is_not_in_free_group else
               "the allocator's door is off (FLLIPER_ALLOC_DOOR)" if not self._door_enabled() else "the rows are not on the allocator's device" if free_index.device != self._door_tensor().device else "")
        said = self.__dict__.setdefault("_segment_said", set())
        if why not in said:
            said.add(why)
            logger.info("FORMHP-FREE-SEGMENT %s", f"{n} rows go the old way, the card is asked for their pages: {why} (said once)" if why else
                        f"ON: {n // ps} page(s) of a tree node released without asking the card for their number (page_size {ps}; FLLIPER_FORMHP_FREE_SEGMENT, also in the switch file)")
        if why:
            self.free(free_index)
            return
        _home.read_here(free_index)
        self._door_free(free_index)
        self._watch("free:in", free_index)
        rows = free_index.reshape(-1, ps) // ps
        pages = rows[:, 0]
        if ps > 1:
            pages = torch.where((rows == pages[:, None]).all(1), pages, torch.full_like(pages, -1))
        pages = torch.sort(pages)[0]
        if n > ps:
            pages = torch.where(torch.cat((torch.zeros_like(pages[:1], dtype=torch.bool), pages[1:] == pages[:-1])), torch.full_like(pages, -1), pages)
        self._release_pages(self.sanitize_pages(pages, "free_segment"), free_index)

        if self.debug_mode:
            assert len(torch.unique(self.free_pages)) == len(self.free_pages)

    def clear(self):
        # The padded slot 0 is used for writing dummy outputs from padded tokens.
        self.free_pages = torch.arange(
            1, self.num_pages + 1, dtype=torch.int64, device=self.device
        )
        self.is_not_in_free_group = True
        self.free_group = []
        self.release_pages = torch.empty((0,), dtype=torch.int64, device=self.device)
        self.drawn = None
        self._notify_clear()
        try:   # KV-FREE-TRAIL (FLLIPER_KV_FREE_TRAIL=0 = off), as the allocator of single tokens has it
            from flliper.srt.mem_cache.allocator import free_trail as _ft

            _ft.attach(self)
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    def get_cpu_copy(self, indices, mamba_indices=None):
        return self._kvcache.get_cpu_copy(indices, mamba_indices=mamba_indices)

    def load_cpu_copy(self, kv_cache_cpu, indices, mamba_indices=None):
        return self._kvcache.load_cpu_copy(
            kv_cache_cpu, indices, mamba_indices=mamba_indices
        )


# qwen-1226 (FORMHP-HOME-STREAM): the lists are the planner's; whoever takes rows or gives them back does it on the planner's stream
_home.keep_home(PagedTokenToKVPoolAllocator, "alloc", "alloc_extend", "alloc_decode", "alloc_owner_matched_classes", "free", "free_segment", "compact_free_lists")
