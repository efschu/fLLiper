# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1: its conversations on the disk, behind host RAM (deepseek_v41_keep) and across a restart of the server.

As soon as an answer is over a conversation's rows lie in host RAM, 1 040 bytes a token, and its anchors, the small states somebody can go on from, 2.9 MiB each. From there both go to the disk, beside whoever comes next. When a
prompt comes that goes on with a conversation host RAM does not have, or has less of, what is missing is read into host RAM, and the prompt finds it there like one of a minute ago: 100 000 tokens are 104 MB to read instead of 100 000
to compute.

The store, the threads and the rules of what goes first are those of the other models (formhp_l3d): files of :data:`FILE_TOKENS` tokens' rows, named by the text up to their end, a file for every state, whole sections from state to
state, the last one of a conversation first, the conversation used longest ago before the others. Here is only what differs, where the bytes come from and where they go:

* READ OUT OF HOST RAM, NEVER OFF THE CARD. The keeper says what it has there (``on_rows``, ``on_anchor``). An anchor at the end of a prompt is told of long before its rows are there, so it waits for them. Nothing is locked
  for the disk's sake: somebody may need the room, and then the conversation goes, written or not (formhp_talks_ram.Store.reading says no). A place is asked for with the number of its turn, so nobody else's rows can come into a
  file; what the tree says of the tokens counts at the moment a job is made (:meth:`Disk._look`), not when the anchor was told of.
* AN ANCHOR SERVES SEVERAL PLACES, the last pages in front of its end, since the next prompt often differs in the very last token (deepseek_v41_keep). Its file is named by the FIRST of them: whoever agrees up to there can use it, and
  how much further he agrees is seen when it is read. The rows and tokens from the last whole page file up to its last place stand in it.
* AN ANSWER THAT WAITS IS NOT OVER (formhp_places.pause: the card has no room for all of them, and one goes to host RAM in the middle of what it says). Nothing of it goes to the disk meanwhile, and the place it stopped at never does,
  if it goes on from there (:meth:`Disk._goes_on`): nobody's next prompt begins there. The keeper holds its rows in host RAM, so a conversation that comes back from the disk cannot take their room.
* AN ANCHOR BETWEEN TWO PIECES OF A PROMPT has no rows of the upper blocks and serves only who has enough tokens behind it (:meth:`deepseek_v41_keep.Keeper.serves`). Places are even, so its file is named one token further
  forward: an odd depth says which kind it is (:meth:`Disk._serves`).
* INTO HOST RAM: the read thread takes the places itself, in small parts. Only where there is no room the scheduler is asked, for the tree is his, and what was used longest ago goes. What is here of the beginning is held, not read
  again. The conversation enters the books and the tree in one step on the scheduler's thread (:meth:`deepseek_v41_keep.Keeper.bring`); until then nobody can find a part of it.

What holds the answers right: every file has a checksum over all of it, and its name's full 256 bits stand in it; the store belongs to one model, by its weights and by the shape of what is kept (:meth:`Files.describe`); the keeper
compares an anchor's own checksum of the tokens with the prompt before it uses it. Whatever does not fit is computed.

NOBODY WAITS FOR A WRITE. It runs on a thread of its own, past the page cache; while somebody computes the disk gets a rest as long as each write took, for the Engram tables are read from one like it at every token. At the orderly end
of a server the end of the last answer comes off the card first (:meth:`Disk.ending`), then what is still open is written, the last conversation first.

Switches: those of formhp_l3d (``FLLIPER_FORMHP_L3D`` 0 = none of it, ``_DIR``, ``_GIB``, ``_MIN_FREE_GIB``, ``_PERSIST``, ``_RESTORE``, ...); ``_MIN_TOKENS`` is 1 024 here. Without a folder of a local disk at :data:`DIR` the tier
stays off and says so.

Third-party projects: none taken. LMCache's and SGLang HiCache's file backends (Apache-2.0) store pages and know no state a page is worthless without; which of them goes first is each page's own age."""

from __future__ import annotations

import collections
import ctypes
import json
import logging
import mmap
import os
import struct
import threading
import time
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from flliper.srt import formhp_l3d as L3
from flliper.srt import formhp_places
from flliper.srt.formhp_talks_ram import NoRoom
from flliper.srt.mem_cache.state_radix_cache import _array
from flliper.srt.models import deepseek_v41_keep as KEEP

logger = logging.getLogger(__name__)

DIR = "/var/lib/htsglang/l3/deepseek-v4.1"
FORMAT = "ds41-1"
#: tokens whose rows are one file, 532 KB
FILE_TOKENS = 512
#: bytes of such files that are read or written at once
BATCH = 16 << 20
#: pages whose places in host RAM are taken at once (8.5 MB): whoever takes or gives back some meanwhile waits for that long at the most
PART = 4096
#: anchors that wait for their rows at the most, a conversation on the card (it has no more, and they are the keeper's own as long as it has them)
WAIT = 2 * KEEP.OWN
#: seconds the end of the last answer has to come off the card when the server ends
ENDING_S = 2.0
MAGIC = b"DS41ANC1"
KINDS = {"fp8": torch.uint8, "bf16": torch.bfloat16, "fp32": torch.float32}


class Files:
    """What stands in a file, as numbers (:class:`formhp_l3d.Geometry`'s part for the store). A page file has the rows of ``P`` tokens, area by area as they lie in host RAM."""

    def __init__(self, k: Any, P: int):
        self.P, self.page, self.widths = int(P), int(k.page), [int(w) for w in k.home.store.widths]
        if self.P % self.page:
            raise ValueError(f"files of {self.P} tokens, and pages of {self.page}")
        #: pages of the tree in a file
        self.n = self.P // self.page
        self.L, self.row_kv, self.row_idx, self.m_layers = len(self.widths), sum(self.widths), 0, 1
        self.page_payload = self.n * self.row_kv
        self.page_file = L3._align(L3.PAGE_HDR + self.page_payload)
        c, w = k.cfg, k.fixed.window
        self._anchor = c.layers * (c.window - 1 + KEEP.BACK) * int(w.shape[-1]) * 33 // 32
        self._describe = {"format": FORMAT, "page_tokens": self.P, "page_file": self.page_file, "rows": [[int(s), int(g), int(r), int(x)] for s, g, r, x in k.parts], "blocks": int(c.layers), "window": int(c.window), "row": int(w.shape[-1])}

    def state_file(self, _tail: int) -> int:
        """(About: how large one is, its own bytes say.)"""
        return L3._align(L3.STATE_HDR + (self.P + KEEP.BACK) * 8 + self.page_payload + self._anchor)

    def describe(self) -> dict:
        return self._describe


class _Buffer:
    """Page-aligned memory for files, as large as the largest so far."""

    def __init__(self) -> None:
        self.bytes, self.at = np.zeros(0, np.uint8), 0

    def of(self, n: int) -> np.ndarray:
        if n > len(self.bytes):
            self.bytes = np.frombuffer(mmap.mmap(-1, L3._align(n)), np.uint8)
            self.at = int(self.bytes.ctypes.data)
        return self.bytes


class _Memory:
    """One thread's: ``pages`` and ``state`` as :meth:`formhp_l3d.L3D._persist` asks for them, (.., address)."""

    def __init__(self) -> None:
        self.for_pages, self.for_state = _Buffer(), _Buffer()

    pages = property(lambda self: (None, self.for_pages.at))
    state = property(lambda self: (None, self.for_state.at))


class Told:
    """An anchor the keeper has told of. Its tensors are never written again, but the keeper may let go of them any time: here they stay until they are on the disk. ``first``, ``last``: the places it serves; ``depth``: by which one
    its file goes; ``page``: the last one of its pages when it was told of; ``text``: [the tokens], one list for all anchors of a conversation: whoever reaches further puts his in it. ``req``: whose it is."""

    __slots__ = ("at", "low", "whole", "sums", "form", "rows", "drafts_form", "drafts", "text", "key", "rid", "first", "last", "depth", "page", "req")

    def __init__(self, a: KEEP.Anchor, ids: np.ndarray, key: Any, req: Any, page: int):
        self.at, self.low, self.whole, self.sums = a.at, a.low, a.whole, dict(a.sums)
        self.form, self.rows, self.drafts_form, self.drafts = a.form, a.rows, a.drafts_form, a.drafts
        self.first, self.last = min(self.sums), max(self.sums)
        self.text, self.key, self.rid, self.page, self.req = [ids[: self.last]], key, getattr(req, "rid", None), int(page), req
        self.depth = self.first - (not self.whole)

    @property
    def ids(self) -> np.ndarray:
        return self.text[0][: self.last]

    def follows(self, a: "Told") -> None:
        """Of one conversation with ``a``, if it is so: the tokens of both are there once (8 bytes each, and a long prompt has some twenty anchors)."""
        if a.key == self.key and len(a.text[0]) <= self.last and np.array_equal(a.text[0], self.ids[: len(a.text[0])]):
            a.text[0] = self.text[0]
            self.text = a.text


class Back(L3.RestoreJob):
    """A conversation on its way back. ``m``: so many of its first tokens have their rows here, on the card or in host RAM; ``parts``: the places taken for the others (none, if only the anchor was missing); ``to``: the place the prompt
    goes on from, ``anchor``: with this one."""

    __slots__ = ("parts", "to", "anchor")

    def __init__(self, **kw: Any):
        super().__init__()
        for x in L3.RestoreJob.__slots__:
            setattr(self, x, kw.get(x, getattr(self, x, None)))
        self.parts, self.to, self.anchor = [], 0, None

    def places(self) -> np.ndarray:
        return np.concatenate([np.zeros(0, np.int64), *self.parts])


class Disk(L3.L3D):
    """The disk tier of a model whose conversations a :class:`deepseek_v41_keep.Keeper` keeps. ``tokens``: of a file."""

    KEPT = "the anchors host RAM may have"

    def __init__(self, tokens: int = FILE_TOKENS):
        super().__init__()
        self.tokens, self.keeper = int(tokens), None
        self.min_tokens = int(L3._env_f(L3.ENV_MIN_TOKENS, 1024))
        #: anchors whose rows are not all in host RAM yet; somebody has said that some are
        self.told: List[Told] = []
        self.news = False
        #: whose anchors wait because their answer does
        self.waited: List[Any] = []
        #: ``formhp_nan_response.disk_turn`` when :attr:`told` was looked at last
        self.turn = L3._disk_turn()

    # -- the start
    def _attach(self, sched: Any, start: bool) -> bool:
        from flliper.srt.mem_cache.storage.file import l3d_native as nat

        if nat.lib() is None:
            return self._refuse(f"native helper unavailable ({nat.failure()})")
        tree = sched.tree_cache
        k = tree.keeper
        if tree.disable or k.places <= 0:
            return self._refuse("no conversation is kept in host RAM")
        why = self._folder(DIR)
        if why:
            return self._refuse(why)
        self.nat, self.sched, self.tree, self.keeper, self.geo = nat, sched, tree, k, Files(k, self.tokens)
        self._wrap_resets(tree)
        self._make_store(sched)
        self.batch_pages = max(1, BATCH // self.geo.page_file)
        self.w, self.r = _Memory(), _Memory()
        self._book(2 * (BATCH + self.geo.state_file(0)))
        self._begin(sched, start)
        k.on_rows, k.on_anchor = self.rows_told, self.anchor_told
        logger.info("%s ATTACH dir=%s DeepSeek-V4.1's conversations behind host RAM: %s, %.1f KiB a file of rows, about %.1f MiB one of a state; from %d tokens on; persist=%s restore=%s (runtime: %s / %s); the identity check and the "
                       "census run on the write thread", L3.MARK, self.file_path, json.dumps(self.geo.describe()), self.geo.page_file / 1024.0, self.geo.state_file(0) / L3._MIB, self.min_tokens, L3.persist_on(), L3.restore_on(),
                       L3.ENV_PERSIST, L3.ENV_RESTORE)
        return True

    # -- the keeper tells (the scheduler's thread, often in the middle of the tree's work: nothing here looks into the tree)
    def anchor_told(self, a: KEEP.Anchor, ids: np.ndarray, key: Any, pages: np.ndarray) -> None:
        if self.state not in ("starting", "ready") or not L3.persist_on() or not len(pages):
            return
        req = getattr(self.keeper, "req", None)
        t = Told(a, ids, key, req, pages[-1])
        if t.depth < self.min_tokens:
            return
        from flliper.srt.mem_cache import l3_own_requests as own

        if own.mode() == own.REAL_ONLY and own.own(t.rid, key):
            self._inc("persist_probe")
            return
        if getattr(req, "multimodal_inputs", None) is not None and not self._images_ok(req, _array(t.ids), "persist"):
            return
        if self.told:
            t.follows(self.told[-1])
        self.told.append(t)
        if len(self.told) > WAIT * max(1, int(getattr(self.keeper, "talks", 1))):
            self.told.pop(0)
            self._inc("persist_path_evicted")
        self.news = True

    def rows_told(self, _pages: np.ndarray, _places: np.ndarray) -> None:
        self.news = True

    def _goes_on(self, t: Told) -> bool:
        """The anchor is where an answer had to wait, and that has gone on: it has begun once more and is not over."""
        said = getattr(t.req, "origin_input_ids", None)
        return said is not None and t.at > len(said) and not L3._req_gone(t.req) and getattr(t.req, formhp_places.PAUSED, None) is False

    def _look(self, ends: bool = False) -> None:
        """Anchors whose rows are all in host RAM go to the write thread, those of one conversation together. Which rows are theirs the tree says, now: a page an anchor was told of with may be somebody else's by this time.
        ``ends``: the server does, so nobody who waits goes on."""
        self.news = False
        k, page, jobs, left = self.keeper, self.geo.page, [], []
        waits = [] if ends else [p[0] for p in getattr(k, "paused", ())]
        self.waited = [r for r in waits if any(t.req is r for t in self.told)]
        self.told = [t for t in self.told if any(t.req is r for r in waits) or not self._goes_on(t)]
        for t in sorted(self.told, key=lambda t: -t.last):
            if any(t.req is r for r in waits):
                left.append(t)
                continue
            if k._where(np.array([t.page]))[0] < 0:                         # (a conversation's rows come all at once: without the last one there is nothing to look for)
                left.append(t)
                continue
            job = next((j for j in jobs if j[0].text is t.text or j[0].key == t.key and np.array_equal(j[0].ids[: t.last], t.ids)), None)
            if job is not None:
                job[1].setdefault(t.depth, t)                               # (the one that reaches furthest, of two that begin at one place)
                continue
            pages = self.tree._path(_array(t.ids), t.key)[0]
            if len(pages) * page < t.last:
                self._inc("persist_path_evicted")
                continue
            places = k._where(pages).astype(np.int64)
            if (places < 0).any():
                left.append(t)
                continue
            jobs.append((t, {t.depth: t}, places))
        self.told = [t for t in self.told if any(t is x for x in left)]
        for t, states, places in reversed(jobs):
            depths = sorted(states)
            self.persist_q.append(L3.PersistJob(t.rid, _array(t.ids), t.key, (places, k.home.store.turns(places)), depths[-1], [(d, states[d]) for d in depths], [], [], self.gen))
            self._inc("persist_queued")
            self._inc("persist_turn")
        if jobs:
            self.wake_w.set()

    def service(self, sched: Any) -> None:
        if self.turn != L3._disk_turn():                                    # (something was computed wrong. An anchor has its tensors with it: told of before that was out, it would go to the disk with the same text, read anew and right)
            self.turn, self.told = L3._disk_turn(), []
        if self.waited and any(all(p[0] is not r for p in self.keeper.paused) for r in self.waited):
            self.news = True
        if self.news and self.told:
            t0 = time.perf_counter_ns()
            try:
                self._look()
            except Exception as exc:  # noqa: BLE001 -- they are not kept on the disk, and go on here
                self.told, self.news = [], False
                self._inc("persist_hook_error")
                logger.warning("%s what host RAM has of a conversation is not written (%s: %s)", L3.MARK, type(exc).__name__, exc)
            self.sched_ns += time.perf_counter_ns() - t0
        super().service(sched)

    def ending(self, sched: Any) -> None:
        """Nobody asks any more: the rows of the last answers and their ends, which still stand on the card, go to host RAM."""
        k, t0 = self.keeper, time.monotonic()
        while any(s.job is not None or s.end is not None and (s.may_close or s.closed) for s in k.seats) and time.monotonic() - t0 < ENDING_S:
            k.tick(sched)
            time.sleep(0.0002)
        if self.told:
            self._look(True)

    def _share(self, waiting: Sequence[Any]) -> float:
        """What waits to be written leaves host RAM like anything else, and is not written then (:meth:`_rows_out`). Only its anchors stay for the disk's sake, and the keeper has a number of them it may have."""
        return sum(len(job.states) for job in waiting) / max(1, self.keeper.most)

    # -- the write thread: formhp_l3d.L3D._persist, out of host RAM
    def _slots_to_host(self, _w: Any, values: Any, _n: int, _stream: Any, _what: str) -> Any:
        return values                                                       # (places, their turns): one a page of the tree

    def _sid_ints(self, told: Sequence[Any], _stream: Any) -> List[Any]:
        return list(told)

    def _move(self, places: np.ndarray, file: np.ndarray, out: bool, skip: int = 0) -> None:
        """The rows in these places and those of as many pages in a stretch of a file, which has them area by area: into it (``out``) or from there. ``skip``: behind so many pages of the stretch."""
        n, at, have, store = len(places), 0, len(file) // self.geo.row_kv, self.keeper.home.store
        if not n:
            return
        first = int(places[0])
        where = slice(first, first + n) if int(places[-1]) - first == n - 1 and (np.diff(places) == 1).all() else places
        for rows, w in zip(store.rows, store.widths):
            some = file[at + skip * w: at + (skip + n) * w].reshape(n, w)
            if out:
                some[:] = rows[where]
            else:
                rows[where] = some
            at += have * w

    def _rows_out(self, places: np.ndarray, turns: np.ndarray, to: Sequence[np.ndarray]) -> None:
        """The rows in ``places`` into the stretches ``to``, the same number into each, if they still are the conversation's."""
        store, n = self.keeper.home.store, len(places) // len(to)
        if not store.reading(places, turns):
            raise L3._Void("the conversation has left host RAM")
        try:
            for i, some in enumerate(to):
                self._move(places[i * n: (i + 1) * n], some, True)
        finally:
            store.read(places)

    def _gather_pages(self, pages: Sequence[int], slots_np: Any, _stream: Any) -> None:
        g, buf = self.geo, self.w.for_pages.of(self.batch_pages * self.geo.page_file)
        at = np.concatenate([np.arange(p * g.n, (p + 1) * g.n) for p in pages])
        self._rows_out(slots_np[0][at], slots_np[1][at], [buf[i * g.page_file + L3.PAGE_HDR:][: g.page_payload] for i in range(len(pages))])

    def _write_page_batch(self, *a: Any) -> None:
        t0 = time.monotonic()
        super()._write_page_batch(*a)
        if self._computes() and not self._ending:
            time.sleep(min(0.1, time.monotonic() - t0))

    def _computes(self) -> bool:
        s = self.sched
        try:
            return bool(getattr(s, "waiting_queue", None)) or not s.running_batch.is_empty()
        except Exception:  # noqa: BLE001 -- (nobody says so)
            return False

    def _drafter(self) -> Optional[str]:
        d = getattr(self.keeper.m, "drafter", None)
        return None if d is None else f"{type(d).__name__} {int(d.window.shape[0])}x{int(d.window.shape[-1])}"

    def _laid(self, j: int, t: Told) -> Tuple[List[int], List[int]]:
        """The parts of an anchor's file behind its header: the tokens from the last whole page file on, their rows, its own rows, the drafter's. -> (their bytes, where each begins, and the end)"""
        g = self.geo
        sizes = [t.ids.dtype.itemsize * (t.last - j * g.P), (t.last // g.page - j * g.n) * g.row_kv, *(0 if x is None else x.numel() * x.element_size() for x in (t.rows, t.drafts))]
        return sizes, [0, *np.cumsum([L3._align(n, 64) for n in sizes]).tolist()]

    def _state_size(self, d: int, _tail: int, t: Told) -> int:
        return L3._align(L3.STATE_HDR + self._laid(d // self.geo.P, t)[1][-1])

    def _gather_state(self, job: Any, d: int, j: int, tail: int, fh: str, sk: str, t: Told, slots_np: Any, _stream: Any) -> int:
        """An anchor's file: a header with everything that is said of it, the tokens and rows from the last whole page file up to its last place, its rows, the drafter's. -> bytes"""
        g, nat = self.geo, self.nat
        a, e, ids = j * g.n, t.last // g.page, t.ids[j * g.P:]
        tensors = [None if x is None else x.contiguous().reshape(-1).view(torch.uint8).numpy() for x in (t.rows, t.drafts)]
        sizes, at = self._laid(j, t)
        head = json.dumps({"d": d, "tail": tail, "floor": fh, "key": sk, "at": t.at, "low": t.low, "whole": t.whole, "sums": sorted(t.sums.items()), "sizes": sizes, "rows": [t.form, list(t.rows.shape)],
                           "drafts": None if t.drafts is None else [t.drafts_form, list(t.drafts.shape), self._drafter()]}, separators=(",", ":")).encode()
        n = L3._align(L3.STATE_HDR + at[-1])
        buf = self.w.for_state.of(n)
        body = buf[L3.STATE_HDR:]
        body[: sizes[0]] = ids.view(np.uint8)
        self._rows_out(slots_np[0][a:e], slots_np[1][a:e], [body[at[1]: at[1] + sizes[1]]])
        for x, o in zip(tensors, at[2:]):
            if x is not None:
                body[o: o + len(x)] = x
        first = struct.pack("<8sIIQ", MAGIC, len(head), nat.crc32c(self.w.for_state.at + L3.STATE_HDR, at[-1]), at[-1]) + head
        if len(first) + 4 > L3.STATE_HDR:
            raise RuntimeError(f"a header of {len(first)} bytes")
        buf[: L3.STATE_HDR] = 0
        buf[: len(first)] = np.frombuffer(first, np.uint8)
        buf[L3.STATE_HDR - 4: L3.STATE_HDR] = np.frombuffer(struct.pack("<I", nat.crc32c(self.w.for_state.at, L3.STATE_HDR - 4)), np.uint8)
        return n

    # -- a prompt comes (the scheduler's thread)
    def _card_cover(self, tree: Any, tokens: Any, extra_key: Any, units: int) -> Tuple[int, int]:
        """(So many of the first ``units`` tokens have their rows here, on the card or in host RAM; the last place the prompt can go on from without the disk.)"""
        ids, page = _ids(tokens), self.geo.page
        pages, node = tree._path(_array(ids[:units]), extra_key)
        there = self.keeper.there(pages) * page
        for _node, _end, at, a in tree._places(node, len(pages) * page):
            if at <= min(there, units) and self.keeper.serves(a, at, ids, True) is None:
                return there, at
        return there, 0

    def _owed(self) -> int:
        """Tokens that have to be behind an anchor between two pieces."""
        return int(self.keeper.m.text.owed(max(self.keeper.cfg.kv_sources)))

    @staticmethod
    def _plain(req: Any) -> bool:
        return not any(getattr(req, x, False) for x in ("return_logprob", "return_hidden_states", "is_prefill_only"))

    def _serves(self, lk: L3.Lookup, d: int) -> bool:
        return d % 2 == 0 or self._plain(lk.req) and len(lk.tokens) - (d + 1) >= self._owed()

    def _plan_restore(self, lk: L3.Lookup) -> None:
        """The disk has a state further on than what is here: what is here of its beginning is held, the rest is read. (Rows that stand on the card alone count: they are somebody's who computes. They go to host RAM behind his
        answer, and others in their place there would not be the same bit for bit: deepseek_v41_keep.Keeper._look.)"""
        rid, a, req, tree, page = lk.rid, lk.answer, lk.req, self.tree, self.geo.page
        self.lookups.pop(rid, None)
        if a is None or rid not in self.held_since or not L3.restore_on() or self.state != "ready" or L3._rebuild.closed() or L3._req_gone(req) or getattr(req, "req_pool_idx", None) is not None:
            self._release_hold(rid)
            return
        d, j, fh, sk16, tail, sbytes, hexes = a
        if (fh, tail) in self.inflight:
            self.waiters.setdefault((fh, tail), []).append(lk)              # (one read of a state: it looks again when that has landed)
            self._inc("restore_waits")
            return
        cover = self._card_cover(tree, lk.tokens, lk.extra_key, lk.limit)[1]
        if d - cover < int(L3._env_f(L3.ENV_MIN_GAIN, 512)):
            self._inc("restore_not_needed")
            self._release_hold(rid)
            return
        ids, lock = _array(_ids(lk.tokens)[:d]), None
        known = self.keeper.there(tree._path(ids, lk.extra_key)[0])
        if known:
            node = tree._path(ids[: known * page], lk.extra_key)[1]
            lock = (node, tree.inc_lock_ref(node))
        rj = Back(rid=rid, req=req, tokens=lk.tokens, extra_key=lk.extra_key, d=d, m=known * page, j=j, fh=fh, sk16=sk16, tail=tail, sbytes=sbytes, hexes=hexes, lock=lock, gen=self.gen, takes=self.store.takes)
        self.restores[rid] = rj
        self.inflight[(fh, tail)] = rid
        self._hold(rid, d - cover, lk.spent)
        self.restore_q.append(rj)
        self._inc("restores_planned")
        self.wake_r.set()

    # -- the read thread
    def _asked(self, f: Callable[[], Any], seconds: float = 10.0) -> Any:
        """``f()`` on the scheduler's thread. -> what it says; None: he has not come to it, and will not any more."""
        over, lock, said = threading.Event(), threading.Lock(), []

        def run() -> None:
            with lock:
                try:
                    if not over.is_set():
                        said.append(f())
                finally:
                    over.set()

        self.done_q.append(run)
        if not over.wait(seconds):
            with lock:
                over.set()
        return said[0] if said else None

    def _take(self, rj: Back, n: int) -> np.ndarray:
        """Places for ``n`` pages. Where host RAM has no room for them what was used longest ago goes."""
        store, have = self.keeper.home.store, 0
        while have < n:
            try:
                rj.parts.append(store.take(min(PART, n - have)))
                have += len(rj.parts[-1])
            except NoRoom as exc:
                if not self._asked(lambda: rj.gen == self.gen and self.keeper._drop(True)):
                    raise RuntimeError(f"host RAM has no room for it: {exc}") from exc
        return rj.places()

    def _damaged(self, rj: Back, at: int, n: int) -> str:
        """What is wrong with the anchor's file of ``n`` bytes at this address, "" = nothing."""
        nat = self.nat
        if n < L3.STATE_HDR or struct.unpack("<I", ctypes.string_at(at + L3.STATE_HDR - 4, 4))[0] != nat.crc32c(at, L3.STATE_HDR - 4):
            return "the header is damaged"
        magic, size, crc, body = struct.unpack("<8sIIQ", ctypes.string_at(at, 24))
        h = json.loads(ctypes.string_at(at + 24, size)) if magic == MAGIC else {}
        if (h.get("d"), h.get("tail"), h.get("floor"), str(h.get("key"))[:16]) != (rj.d, rj.tail, rj.fh, rj.sk16) or L3.STATE_HDR + body > n:
            return "the header does not match the lookup"
        return "" if nat.crc32c(at + L3.STATE_HDR, body) == crc else "crc32c mismatch"

    def _goes(self, path: str, n: int, status: int, right: Callable[[int], bool]) -> None:
        """A file that could not be used: one that is damaged leaves its place (:meth:`formhp_l3d.L3D._put_aside`), one that is gone the index, so what is computed instead is written. One the disk did not give stays."""
        if status == 1:
            self.store.drop_named([os.path.basename(path)], voids=False)
        elif status in (0, 2):
            self._put_aside(path, n, right)

    def _read_state(self, rj: Back) -> np.ndarray:
        """The anchor and the place the prompt goes on from. -> the rows behind the last whole page file, up to the anchor's last place"""
        g, st, n = self.geo, self.store, int(rj.sbytes)
        buf, path = self.r.for_state.of(n), self.store.state_path(rj.fh, rj.tail, rj.sk16)
        got = self.nat.read_files([path], [self.r.for_state.at], [n], 1, touch=False)[0][0]
        why = f"read status {got}" if got else self._damaged(rj, self.r.for_state.at, n)
        if why:
            self._goes(path, n, got, lambda at: not self._damaged(rj, at, n))
            raise RuntimeError(f"state at {rj.d}: {why}")
        h = json.loads(bytes(buf[24: 24 + struct.unpack("<I", bytes(buf[8:12]))[0]]))
        body, sizes = buf[L3.STATE_HDR:], h["sizes"]
        at = [0, *np.cumsum([L3._align(x, 64) for x in sizes]).tolist()]
        theirs, start = np.frombuffer(body[: sizes[0]], np.int64), rj.j * g.P
        mine = _ids(rj.tokens[start: start + len(theirs)])
        same = theirs[: len(mine)] == mine
        agree, whole, behind = start + (len(same) if same.all() else int(same.argmin())), len(rj.tokens), self._owed() if not h["whole"] else 1
        sums = {int(p): int(s) for p, s in h["sums"] if p <= agree and whole - p >= behind}
        if not sums:
            raise RuntimeError(f"state at {rj.d}: it serves nothing of this prompt")
        a = KEEP.Anchor(h["at"], h["low"], h["whole"], sums)

        def tensor(k: int, form: str, shape: Sequence[int]) -> torch.Tensor:
            return torch.from_numpy(body[at[k]: at[k] + sizes[k]].copy()).view(KINDS[form]).view(*shape)

        a.form, a.rows = h["rows"][0], tensor(2, *h["rows"])
        if h["drafts"] is not None and h["drafts"][2] == self._drafter():   # (another drafter's rows are of no use to this one: it begins without)
            a.drafts_form, a.drafts = h["drafts"][0], tensor(3, *h["drafts"][:2])
        rj.anchor, rj.to = a, max(sums)
        rj.bytes += n
        return body[at[1]: at[1] + sizes[1]]

    def _restore(self, rj: Back) -> None:
        g, st, nat = self.geo, self.store, self.nat
        rj.tm, t0 = collections.Counter(), time.monotonic()
        t = t0

        def lap(what: str) -> None:
            nonlocal t
            rj.tm[what] += (time.monotonic() - t) * 1e3
            t = time.monotonic()

        now = int(time.time())
        with st.lock:                                                       # (before it is read: what is being read is not the oldest)
            used = st.anchors(rj.hexes, rj.tokens, rj.extra_key, rj.d)
            st.used([L3.key64(h) for h in rj.hexes], used, now)
        tail = self._read_state(rj)
        lap("state")
        known, to = rj.m // g.page, rj.to // g.page
        places = self._take(rj, to - known)
        lap("room")

        def there(first: int, file: np.ndarray) -> None:
            """The rows of the pages from ``first`` on, as far as somebody needs them."""
            a, e = max(first, known), min(first + len(file) // g.row_kv, to)
            if a < e:
                self._move(places[a - known: e - known], file, False, a - first)

        for a in range(rj.m // g.P, rj.j, self.batch_pages):
            self._go_on(rj)                                                 # (their places are this restore's until :meth:`_finish_restore`, whoever is not waiting any more)
            some = rj.hexes[a: a + self.batch_pages]
            buf = self.r.for_pages.of(len(some) * g.page_file)
            paths, ats = [st.page_path(h) for h in some], [self.r.for_pages.at + i * g.page_file for i in range(len(some))]
            got, crcs = nat.read_files_crc(paths, ats, [g.page_file] * len(some), self.read_threads, L3.PAGE_HDR, g.page_payload)
            lap("read")

            def right(at: Sequence[int], hexes: Sequence[str], crcs: Any = None) -> List[int]:
                return nat.check_pages(at, b"".join(bytes.fromhex(h) for h in hexes), g.P, g.L, g.row_kv, g.row_idx, g.page_payload, L3.PAGE_HDR, crcs)

            good = [1 if s else c for s, c in zip(got, right(ats, some, crcs))]
            if any(good):
                for path, h, s, c in zip(paths, some, got, good):
                    if c:
                        self._goes(path, g.page_file, s, lambda at, h=h: right([at], [h])[0] == 0)
                raise RuntimeError(f"files of rows: read status {sorted(set(got))}, check {sorted(set(good))}")
            for i in range(len(some)):
                there((a + i) * g.n, buf[i * g.page_file + L3.PAGE_HDR:][: g.page_payload])
            rj.bytes += len(some) * g.page_file
            lap("rows")
        there(rj.j * g.n, tail)
        lap("rows")
        rj.read_ms = (time.monotonic() - t0) * 1e3
        self.touch_q.append((rj.hexes, used, now))
        self.wake_w.set()

    # -- the scheduler's thread again
    def _finish_restore(self, rj: Back) -> None:
        """What was read goes into the books and the tree, in one step, and stays there until its request is seated. Whatever is in the way: the request computes, and nothing is left behind."""
        k, tree, page = self.keeper, self.tree, self.geo.page
        try:
            if rj.gen != self.gen:
                raise RuntimeError("the tree was reset while it was read")
            if not rj.ok and not rj.let_go:
                raise RuntimeError(rj.why or "read failed")
            unwanted = rj.let_go or self._unwanted(rj)
            if unwanted:
                raise L3._LetGo(unwanted)
            if rj.takes != self.store.takes:
                raise RuntimeError("files that are wrong were taken off the disk while it was read")
            ids, known = _ids(rj.tokens)[: rj.to], rj.m // page
            pages = tree._path(_array(ids), rj.extra_key)[0]
            if (~k._wrong(pages) & (k._where(pages) < 0))[known:].any():
                raise RuntimeError("somebody has computed a part of it meanwhile")
            places, rj.parts = rj.places(), []
            if not k.bring(ids, rj.extra_key, places, rj.anchor, known):
                raise RuntimeError("there was no room for it in the tree, or its beginning has left")
            node = tree._path(_array(ids), rj.extra_key)[1]
            rj.hold_lock, rj.hold_t = (node, tree.inc_lock_ref(node)), time.monotonic()
            self.hold_locks.append(rj)
            if getattr(rj.req, "req_pool_idx", None) is None:               # (else it is computed, and this was read to the end for somebody else who waits for it)
                rj.req._l3d_restored, rj.req._l3d_depth = rj.to - rj.m, rj.to
            for name, n in (("restores_done", 1), ("restored_tokens", rj.to), ("restored_rows", rj.to - rj.m), ("bytes_read", rj.bytes)):
                self._inc(name, n)
            ms, held = (time.monotonic() - rj.t0) * 1e3, self.held_since.get(rj.rid)
            hold = (time.monotonic() - held) * 1e3 if held is not None else -1.0
            self._obs("restore_ms", ms)
            if hold >= 0:
                self._obs("restore_hold_ms", hold)
            logger.info("%s RESTORE rid=%s depth=%d of %d rows=%d (%d were here) read=%.1f MiB in %.0f ms total %.0f ms hold=%.0f ms | ms per link: %s", L3.MARK, rj.rid, rj.to, len(rj.tokens), rj.to - rj.m, rj.m,
                        rj.bytes / L3._MIB, rj.read_ms, ms, hold, " ".join(f"{x}={v:.0f}" for x, v in (rj.tm or {}).items()))
        except L3._LetGo as exc:
            self._inc("restore_let_go")
            logger.info("%s RESTORE LET GO rid=%s depth=%d, %.0f ms after it was planned, %.1f MiB had come: %s", L3.MARK, rj.rid, rj.d, (time.monotonic() - rj.t0) * 1e3, rj.bytes / L3._MIB, exc)
        except Exception as exc:  # noqa: BLE001 -- the request computes its prompt
            self._inc("restore_void" if rj.gen != self.gen else "restore_failed")
            if self._count("restore_failed") <= 8:
                logger.warning("%s RESTORE FAILED rid=%s depth=%d (%s: %s) -- the request computes it", L3.MARK, rj.rid, rj.d, type(exc).__name__, exc)
        finally:
            for some in rj.parts:
                k.unlend(some)
            rj.parts, rj.anchor = [], None
            if rj.gen == self.gen:                                          # (else the locks went with the tree)
                self._unlock(rj.lock)
            rj.lock = None
            self.restores.pop(rj.rid, None)
            self.inflight.pop((rj.fh, rj.tail), None)
            self._release_hold(rj.rid)
            for lk in self.waiters.pop((rj.fh, rj.tail), []):
                lk.spent += time.monotonic() - max(rj.t0, lk.t0)
                self._plan_restore(lk)


def _ids(tokens: Any) -> np.ndarray:
    """int64, a copy: an array somebody looks into cannot grow."""
    return np.frombuffer(tokens, np.int64).copy() if hasattr(tokens, "typecode") and len(tokens) else np.array(tokens, np.int64)
