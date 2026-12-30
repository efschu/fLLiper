# SPDX-License-Identifier: Apache-2.0
"""FORMHP-KVINDEX: the Mistral host's K/V index keys on their own VMM reservation, their cap elastic -- the K/V first, the expert tail yields.

nemochonk-1221 (k48 (iii)).
The K/V of the QSA layers stream from pinned host RAM (FORMHP-KVSTREAM); what the
card keeps for EVERY token slot is the indexer key: ``SparseMqaTokenToKVPool.index_k_buffer_pool`` (mem_cache/sparse_mqa_kv_pool.py), 8 x
[2 097 216 x 132 B] = 2.06 GiB at the 2 Mi-token capacity of the plan's kv post. Operation 77940b7d7f: 21 % of the slots in use.

  (a) ``alloc_index_buffers``: the keys on ONE reservation (``formhp_arena_vmm.open_fields``, demand mode -- the way-B arena's backing), every
      row backed (zeroed by the claim) at the boot: the birth changes nothing;
  (b) ``KvIndexCtl.tick`` at the scheduler's replicated round tick, from replicated facts only (the token allocator, the waiting queue, the tick
      count): the cap in pages = max(the highest live page + 1, the live pages + the next admissions + air) -- a grow at once, a shrink after a
      hysteresis. Every rank offers what it stands behind (the host the rows it has MAPPED, every other rank the ask), the GROUP MIN is engaged
      (``Scheduler._pdflip_group_min_ints``, the pattern of ``formhp_hostkv.group_cap``; the cap itself ``d_seat_vram._engage_kv_cap_plain`` =
      ``KvRowCap``) -- never a rank-local cap (the ranks' ``available_size`` would part and hang a collective);
  (c) the host maps the rows before a cap rises (the lend's levels go back first: ``idle_mib_for_lend`` shrinks with the WANTED rows, the lend's
      tick gives the levels back, the next evaluation claims) and gives the rows above a lowered cap back to the driver -- never under a live page.
      The released rows are a ROOM in the ledger (``ROOM_NAME``, formhp_vram_ledger.ROOM_SCOPE_PREFIX): the lend's use beyond the pass post is paid
      from it. Cached prefixes give way through the adder's own eviction (L3D brings them back).

Basalt: basalt-v010 include/basalt/core/expert_cache.hpp:142-154 (the arena on VMM segments; "THE ELASTIC TAIL ... can be lent to the elastic KV
pools one granule at a time (shrink/grow, same rules as above)") and src/core/expert_cache.cpp:286-341 (shrink / grow): the K/V takes first.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch

from flliper.srt.formhp_blocking_sync import wait_done

logger = logging.getLogger(__name__)

MARK = "FORMHP-KVINDEX"
MIB = 1 << 20
ENV = "FLLIPER_FORMHP_KVINDEX_ELASTIC"
FIELD = "ik"
#: formhp_vram_ledger.ROOM_SCOPE_PREFIX ("chunk room lent"): the released index rows are room -- the lend's use beyond the pass post is paid from it
ROOM_NAME = "chunk room lent: K/V index rows released (FORMHP-KVINDEX)"
OVER_NAME = "K/V index VMM: replacement page + granule rounding (FORMHP-KVINDEX)"
#: the replacement page of the reservation (one granule)
REPLACEMENT_BYTES = 2 * MIB
#: rows that rest and wake together (FORMHP-KEYS-REST): at 132 bytes a row a little more than a granule a layer
UNIT_ROWS = 16384
#: the allocator's attribute with the free ids whose rows have no memory (formhp_keys_rest): under the cap, and in nobody's free list
HELD_ATTR = "_formhp_keys_rest_held"

_STATE: Dict[str, Any] = {"arena": None, "ctl": None, "sched": None, "boot_rows": 0}


def _env_int(name: str, default: int) -> int:
    try:
        return int(str(os.environ.get(name, "") or "").strip() or default)
    except ValueError:
        return int(default)


def on() -> bool:
    """``FLLIPER_FORMHP_KVINDEX_ELASTIC`` (default ON; 0/false/off/no = the plain buffers and no cap)."""
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def cap_on() -> bool:
    """``FLLIPER_FORMHP_KVINDEX_CAP`` (default ON): the controller caps the allocator and gives the index rows above the cap back; 0 = the index
    keys stay on their VMM reservation, every row backed, no cap (22.12.: the measurement that splits the VMM buffers from the released rows)."""
    return str(os.environ.get("FLLIPER_FORMHP_KVINDEX_CAP", "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def boot_rows_env() -> int:
    """``FLLIPER_FORMHP_KVINDEX_BOOT_ROWS`` (default 262144): index rows backed at the boot when the pool is sized at the full context; 0 = off (every
    row backed, the pool cut to what the boot's free memory backs at once)."""
    return max(0, _env_int("FLLIPER_FORMHP_KVINDEX_BOOT_ROWS", 262144))


def pool_tokens(user_limit: Optional[int], profiled: int, cell_bytes: Optional[int], index_dim: Optional[int], is_draft: bool = False) -> int:
    """nemochonk-422b-1223 (1 Mi context): the pool's token slots. The K/V rows
    live in host RAM and a slot costs the card its index keys alone, which stand on a reservation and are backed as the cap grows -- so the pool is
    ``user_limit`` slots although the boot's free memory backs only ``profiled`` of them at once (nacht25: 879 522 of the asked 1 048 576, cut without a
    refusal: a longer prompt could never have been served). ``profiled`` stays the answer where a slot costs more than the keys (K/V on the card), where
    this module's cap does not govern, or where the free memory cannot even back the boot rows."""
    profiled = int(profiled)
    first = boot_rows_env()
    if is_draft or first <= 0 or user_limit is None or int(user_limit) <= profiled or not index_dim or not cell_bytes or not (cap_on() and wanted()):
        return profiled
    try:
        from flliper.srt.mem_cache.sparse_mqa_kv_pool import index_row_bytes

        if int(cell_bytes) % int(index_row_bytes(int(index_dim), True)):
            return profiled                                   # K/V rows in the cell: every slot costs the card now
    except Exception:  # noqa: BLE001
        return profiled
    if profiled < min(first, int(user_limit)):
        logger.warning("%s the boot's free memory backs %d index rows, fewer than the %d boot rows -- the pool stays at %d tokens", MARK, profiled, first, profiled)
        return profiled
    _STATE["boot_rows"] = first
    logger.info("%s pool of %d tokens on the reservation, %d index rows backed at the boot (the free memory backs %d at once; the cap grows as the "
                "context does)", MARK, int(user_limit), first, profiled)
    return int(user_limit)


def wanted() -> bool:
    """The host process of a boot whose expert arena runs on its own VMM reservation (way B, ``formhp_lend_vmm.backend() == 'vmm'``)."""
    if not on():
        return False
    try:
        from flliper.srt import formhp_kv_elastic as _ke
        from flliper.srt import formhp_lend_vmm as _lv

        return bool(_ke.host_process()) and _lv.backend() == "vmm"
    except Exception:  # noqa: BLE001
        return False


class IndexArena:
    """The index keys of ``layers`` attention layers, ``rows`` slots each of ``width`` bytes, back to back on one field; ``mapped`` rows of EVERY
    layer are backed, ``wanted`` rows are what the controller asks for (>= mapped while a grow waits for room)."""

    def __init__(self, vf: Any, layers: int, rows: int, width: int, chunk_rows: Optional[int] = None):
        self.vf, self.layers, self.rows, self.width = vf, int(layers), int(rows), int(width)
        self.mapped = 0
        self.wanted = 0
        self.stats: Dict[str, int] = {"claims": 0, "releases": 0, "refused": 0}
        #: nemochonk-1221 (k48 (i) c): rows are claimed in CHUNKS and given back in whole chunks -- the ledger counts claims per granule, a release of
        #: part of one claim would decommit the granule its cut runs through under live rows (the lend arena's defect).
        #: ``bounds`` = the claimed chunks' ends, in order; a shrink to a row inside a chunk keeps that chunk (Basalt keeps every segment holding a kept byte)
        self.chunk_rows = max(1, int(chunk_rows if chunk_rows is not None else _env_int("FLLIPER_FORMHP_KVINDEX_CHUNK_ROWS", 65536)))
        self.bounds: List[int] = [0]
        #: nemochonk-1221 (k48 (iii) g): chunks mapped AHEAD of the cap by the page thread (formhp_hostkv's HostKvWorker) -- a grow of the cap then
        #: offers rows that are backed already and claims nothing on the round tick. ``_lock`` serializes the ledger between the threads.
        self._lock = threading.Lock()
        self._job: Optional[Dict[str, Any]] = None
        self._worker: Any = None
        self._booked: Any = None
        #: FORMHP-KEYS-REST (formhp_keys_rest): below ``mapped`` as well a unit of rows may be without memory, while its conversations rest. Claimed and given back unit by unit, so a granule two units share stays
        #: until both are gone. ``off`` = the units without memory, ``off_wanted`` of them are waited for (the lend must not take their room)
        self.unit_rows = UNIT_ROWS if self.chunk_rows % UNIT_ROWS == 0 else self.chunk_rows
        self.off: Set[int] = set()
        self.guard: Any = None
        self.off_wanted = 0

    def _spans(self, lo: int, hi: int, off: bool = False) -> List[Tuple[str, int, int]]:
        """The bytes of rows [lo, hi) in every layer, a piece a unit; the units without memory are left out (``off``: they are not)."""
        per, u = self.rows * self.width, self.unit_rows
        cuts = [(max(int(lo), k * u), min(int(hi), (k + 1) * u)) for k in range(int(lo) // u, -(-int(hi) // u)) if off or k not in self.off]
        return [(FIELD, l * per + a * self.width, l * per + b * self.width) for l in range(self.layers) for a, b in cuts if b > a]

    def unit_span(self, unit: int) -> Tuple[int, int]:
        """The rows of a unit: [first, behind the last)."""
        return int(unit) * self.unit_rows, min(self.rows, (int(unit) + 1) * self.unit_rows)

    def off_rows(self) -> int:
        return sum(b - a for a, b in map(self.unit_span, self.off))

    def rest(self, units: Sequence[int], fence: Any = None) -> int:
        """The memory of these units (all of them backed) goes back to the driver; ``fence``: behind everybody who read or wrote them. -> bytes."""
        with self._lock:
            spans = [x for k in units for x in self._spans(*self.unit_span(k))]
            freed = self.vf.release_many(spans, fence) if fence is not None else self.vf.release_many(spans)
            self.off.update(int(k) for k in units)
        self.stats["rested"] = self.stats.get("rested", 0) + len(units)
        return int(freed or 0)

    def wake(self, units: Sequence[int]) -> None:
        """These units have memory again (zeros), all of them or, with the exception of the card's refusal, none."""
        with self._lock:
            some = [int(k) for k in units if int(k) in self.off]
            self.vf.claim_many([x for k in some for x in self._spans(*self.unit_span(k), off=True)])
            self.off.difference_update(some)
        self.stats["woken"] = self.stats.get("woken", 0) + len(some)

    def set_mapped(self, rows: int) -> int:
        """Back rows [0, rows) of every layer, in whole chunks: a grow claims the chunks up to the one holding row ``rows - 1`` (all or nothing -- a refused
        claim keeps nothing new), a shrink waits for the device and releases the chunks wholly above ``rows``. -> the rows backed now (a chunk end)."""
        rows = max(0, min(int(rows), self.rows))
        if rows > self.mapped:
            self._stop_job()
            with self._lock:
                if not self._claim_to(rows):
                    return self.mapped
        elif rows < self.mapped and len(self.bounds) > 1 and self.bounds[-2] >= rows:
            self._stop_job()
            if torch.cuda.is_available():
                torch.cuda.synchronize()          # no kernel still reads a row given back (Basalt's shrink: cudaDeviceSynchronize first)
            with self._lock:
                spans: List[Tuple[str, int, int]] = []
                while len(self.bounds) > 1 and self.bounds[-2] >= rows:
                    spans.extend(self._spans(self.bounds[-2], self.bounds[-1]))
                    self.bounds.pop()
                self.vf.release_many(spans)
                self.off = {k for k in self.off if self.unit_span(k)[0] < self.bounds[-1]}
                self.mapped = self.bounds[-1]
            self.stats["releases"] += 1
        self._book()
        return self.mapped

    def _claim_to(self, rows: int, stop: Optional[Dict[str, Any]] = None) -> bool:
        """Claim whole chunks up to the one holding row ``rows - 1`` (``_lock`` held); a chunk the card cannot back keeps nothing of it, named.
        ``stop``: the page thread's job (its cancel flag is read between chunks). -> False = refused."""
        while self.bounds[-1] < rows and not (stop is not None and stop["cancel"]):
            b = self.bounds[-1]
            e = min(self.rows, b + self.chunk_rows)
            if self.guard is not None and not self.guard((e - b) * self.width * self.layers / MIB):
                self.stats["refused"] += 1                 # what the owner of the card keeps free is no room (``guard``: set when the cap's controller starts): the pool is as full as it would be on a smaller card
                return False
            done: List[Tuple[str, int, int]] = []
            try:
                for f, lo, hi in self._spans(b, e):
                    self.vf.claim(f, lo, hi)
                    done.append((f, lo, hi))
            except Exception as exc:  # noqa: BLE001 -- the card has no room yet (the lend still holds it): nothing of this chunk stays
                if done:
                    try:
                        self.vf.release_many(done)
                    except Exception:  # noqa: BLE001
                        pass
                self.stats["refused"] += 1
                if self.stats["refused"] <= 8 or self.stats["refused"] % 64 == 0:
                    logger.info("%s grow %d -> %d rows refused (%s: %s) -- the cap waits (%d)", MARK, self.mapped, rows, type(exc).__name__,
                                str(exc)[:120], self.stats["refused"])
                return False
            self.bounds.append(e)
            self.mapped = e
            self.stats["claims"] += 1
        return True

    def prepare(self, rows: int) -> str:
        """Rows up to ``rows`` backed BESIDE the rounds (the page thread; formhp_hostkv: "an uncovered ask never maps on the scheduler thread"):
        8fa830120c's grows claimed index chunks inside the round tick. -> 'ready' / 'running' / 'started'."""
        rows = max(0, min(int(rows), self.rows))
        if rows <= self.mapped:
            return "ready"
        job = self._job
        if job is not None and not job["done"].is_set():
            return "running"
        job = {"target": rows, "done": threading.Event(), "cancel": False}
        self._job = job
        dev = getattr(self.vf, "dev", None)

        def run() -> None:
            try:
                ctx: Any = None
                if dev is not None and torch.cuda.is_available():
                    ctx = torch.cuda.device(dev)           # the thread's current device: the claim's cuMemsetD8 needs the context
                if ctx is not None:
                    ctx.__enter__()
                try:
                    with self._lock:
                        self._claim_to(int(job["target"]), stop=job)
                finally:
                    if ctx is not None:
                        ctx.__exit__(None, None, None)
            finally:
                job["done"].set()

        if self._worker is None:
            from flliper.srt.formhp_hostkv import HostKvWorker

            self._worker = HostKvWorker(inline=False)
        self._worker.run(run)
        return "started"

    def laying(self) -> bool:
        """The page thread is backing a chunk: its memory may be gone at the driver already, and ``mapped`` counts it when all of it stands."""
        return self._job is not None and not self._job["done"].is_set()

    def _stop_job(self, wait_s: float = 5.0) -> None:
        job = self._job
        if job is not None and not job["done"].is_set():
            job["cancel"] = True
            wait_done(job["done"], wait_s)

    def book_if_moved(self) -> None:
        """The ledger's room follows the mapped rows -- booked on the SCHEDULER thread (the page thread only maps)."""
        if self._booked != (self.mapped, len(self.off)):
            self._book()

    def released_bytes(self) -> int:
        return (max(0, self.rows - self.mapped) + self.off_rows()) * self.width * self.layers

    def idle_bytes(self) -> int:
        """The rows neither backed nor wanted -- what the lend may take."""
        return (max(0, self.rows - max(self.mapped, self.wanted)) + max(0, self.off_rows() - int(self.off_wanted) * self.unit_rows)) * self.width * self.layers

    def coming_bytes(self) -> int:
        """What is about to be taken and is still free by the driver's word: the units at rest somebody waits for, and the rows the pool is to grow by. With what is idle (:meth:`idle_bytes`) all that has no memory."""
        return (max(0, min(self.rows, self.wanted) - self.mapped) + min(self.off_rows(), max(0, int(self.off_wanted)) * self.unit_rows)) * self.width * self.layers

    def _book(self) -> None:
        try:
            from flliper.srt import formhp_vram_ledger as _fvl

            m = (int(self.mapped), len(self.off))
            _fvl.hold(ROOM_NAME, self.released_bytes() / MIB, lent=True)
            self._booked = m
        except Exception:  # noqa: BLE001 -- an instrument
            pass


def alloc_index_buffers(dev: Any, layers: int, rows: int, width: int, dtype: torch.dtype, **kw: Any) -> Optional[List[torch.Tensor]]:
    """(a) The ``layers`` index-key buffers [rows, width] on one VMM reservation, every row backed and zero; None (named) = the plain ``torch.zeros``.
    ``kw`` reaches ``open_fields`` (a test's stand-ins)."""
    if not wanted() or int(rows) <= 0 or int(layers) <= 0 or dtype != torch.uint8:
        return None
    from flliper.srt.layers.moe import formhp_arena_vmm as _av

    rows, width, layers = int(rows), int(width), int(layers)
    vf, why = _av.open_fields(torch.device(dev), {FIELD: layers * rows * width}, logger.info, **{"demand": True, **kw})
    if vf is None:
        logger.warning("%s OFF: no VMM reservation for the index keys (%s) -- plain buffers, no cap", MARK, why)
        return None
    try:
        bufs = [vf.tensor(FIELD, l * rows * width, (rows, width), dtype, fill=0) for l in range(layers)]
        arena = IndexArena(vf, layers, rows, width)
        first = int(_STATE.get("boot_rows") or 0)
        first = rows if first <= 0 else min(rows, first)       # nemochonk-422b-1223: ``pool_tokens`` sized the pool beyond the boot's memory
        if arena.set_mapped(first) < first:
            raise RuntimeError(f"the boot claim of {first} rows was refused")
        arena.wanted = arena.mapped
    except Exception as exc:  # noqa: BLE001 -- the plain buffers then
        logger.warning("%s OFF: %s: %s -- plain buffers, no cap", MARK, type(exc).__name__, exc)
        try:
            vf.close()
        except Exception:  # noqa: BLE001
            pass
        return None
    _STATE["arena"] = arena
    try:
        from flliper.srt import formhp_vram_ledger as _fvl

        _fvl.hold(OVER_NAME, max(0.0, (int(vf.committed_bytes()) - layers * rows * width) / MIB) + REPLACEMENT_BYTES / MIB)
    except Exception:  # noqa: BLE001
        pass
    logger.info("%s ON: %d index-key buffers x %d rows x %d B on one VMM reservation (%.0f MiB, %s backed at the boot); the cap follows the "
                "live pages + the next admissions + air, the rows above it go to the lend", MARK, layers, rows, width, layers * rows * width / MIB,
                "every row" if arena.mapped >= rows else f"{arena.mapped} rows")
    return bufs


def arena() -> Optional[IndexArena]:
    return _STATE["arena"]


def install(tables: Any, ctl: Any = None) -> None:
    """A model whose conversations have memory of their own (formhp_talks.Talks) says here what of the plan's kv post they do not need: ``idle_bytes()`` for the lend, ``owed_bytes()`` = free by the driver's word and on its
    way to them, ``vf`` = the reservation. ``tick(sched)`` is called where the index controller's is; ``ctl`` = who gets it in their stead."""
    _STATE.update(arena=tables, ctl=tables if ctl is None else ctl)
    try:
        from flliper.srt import formhp_vram_ledger as _fvl

        _fvl.hold(OVER_NAME, max(0.0, (int(tables.vf.committed_bytes()) - (tables.booked - tables.idle_bytes())) / MIB) + REPLACEMENT_BYTES / MIB)
    except Exception:  # noqa: BLE001 -- the books follow
        pass


def owed_bytes() -> int:
    """Bytes the driver calls free and the K/V tables are about to take (:func:`install`); 0 for the index arena, whose pages are handed out behind their memory."""
    f = getattr(_STATE["arena"], "owed_bytes", None)
    return int(f()) if callable(f) else 0


def coming_mib_for_lend() -> float:
    """MiB the index keys are about to take (:meth:`IndexArena.coming_bytes`); 0 for a reservation of another kind."""
    f = getattr(_STATE["arena"], "coming_bytes", None)
    return float(f()) / MIB if callable(f) else 0.0


def parked_bytes() -> int:
    """Bytes the driver does not call free and a lent expert row may have all the same (formhp_talks_pages): room of a decode, not of a prompt's pass. 0 for the index arena."""
    f = getattr(_STATE["arena"], "parked_bytes", None)
    return int(f()) if callable(f) else 0


def room_bytes(give: int = 0) -> int:
    """Bytes a prompt's pass gets from the conversations' regions before it is launched (formhp_talks.Talks.make_room): pages nobody owns. ``give`` = so many go to the driver now, -> how many went. 0 for the index arena."""
    a = _STATE["arena"]
    if give > 0:
        f = getattr(a, "make_room", None)
        return int(f(give)) if callable(f) else 0
    p = getattr(a, "pages", None)
    return int(p.free_bytes()) if p is not None else 0


def device_bytes() -> int:
    """The reservation's bytes on the card outside torch (backed chunks + the replacement page): the kv post books them -- the ledger's measured
    outside-torch post leaves them out. 0 without the arena."""
    a = _STATE["arena"]
    if a is None:
        return 0
    try:
        f = getattr(a, "device_bytes", None)
        return int(f() if callable(f) else a.vf.committed_bytes()) + REPLACEMENT_BYTES
    except Exception:  # noqa: BLE001
        return 0


def idle_mib_for_lend() -> float:
    """MiB of index rows neither backed nor wanted -- room the lend may fill (formhp_lend_rows.keep_levels). 0 without the arena. Below 0: several conversations have, or are about to get, so much more than the plan's post
    (formhp_talks.Talks.over_bytes), and the lend has that much less of the other posts."""
    a = _STATE["arena"]
    if a is None:
        return 0.0
    over = getattr(a, "over_bytes", None)
    return (a.idle_bytes() - (int(over()) if callable(over) else 0)) / MIB


# -- (b) the cap ---------------------------------------------------------------------------------------------------------------------------
def num_pages_of(alloc: Any) -> int:
    """The allocator's page ids 1..n: ``num_pages`` (the paged allocator) or ``size // page_size`` -- the Mistral host's allocator is the TOKEN
    allocator (page_size 1, dcp 1: mem_cache/allocator/token.py, model_runner_kv_cache_mixin), which has no ``num_pages``: a controller reading only
    that attribute saw 0 pages and never evaluated (9f95a3745c: "FORMHP-KVINDEX ON", no cap line). 0 = no allocator."""
    n = getattr(alloc, "num_pages", None)
    if n is not None:
        return max(0, int(n))
    size = getattr(alloc, "size", None)
    if size is None:
        return 0
    return max(0, int(size) // max(1, int(getattr(alloc, "page_size", 1) or 1)))


CAP_ATTR = "_formhp_kvindex_cap"


class TopCap:
    """FORMHP-KVINDEX's allocator cap -- Basalt's K/V growth (include/basalt/core/elastic_array.hpp: ``ensure`` maps the next extents at the END
    of a reserved range, ``trim`` gives back what lies past a size; kv_pool.hpp: the pool only COUNTS take / give): the ids 1..cap circulate,
    every id above it is out of circulation, and that set is the contiguous range (cap, n] -- a count, never an id set. It holds by the
    controller's own rule: the cap falls only above the highest live id (the census) and rises otherwise, so no id above the cap is ever
    handed out and none is ever freed above it.

    A grow appends arange(cap + 1, new + 1) to the free list: the cost of the free list under the cap + the growth, never of the pool, and no
    host sync (a queued arange + cat; every length is host metadata). A shrink -- the rare direction, behind the census -- drops the
    (cap - new) free ids above the new cap: sorted, then sliced by that host-known count (no sync either). KvRowCap
    (managers/kv_backing_relief.py) keeps a general withheld id SET and settles it by torch.isin over the whole id space: 0.5 s a grow at the
    operation's 2 097 152 slots on the CPU (isin 82 %, sort 14 %), 8fa830120c: "D-DECODE-GAP gap_ms=426 ... round_tick:405",
    DECODE-HOST-PERIOD host_other_ms max ~430, DEC bs1 -69 %."""

    def __init__(self, alloc: Any, n_pages: int):
        self.alloc, self.n = alloc, int(n_pages)
        self.cap: Optional[int] = None
        self._subscribed = False

    @property
    def engaged(self) -> bool:
        return self.cap is not None

    @property
    def withheld(self) -> int:
        return 0 if self.cap is None else max(0, self.n - int(self.cap))

    def set(self, pages: int) -> None:
        """The ids 1..pages circulate (pages >= n: all of them)."""
        pages = int(pages)
        if pages >= self.n:
            if self.cap is not None:
                self._append(int(self.cap) + 1, self.n)
            self.cap = None
        elif self.cap is None:
            self._drop_above(self.n - pages)
            self.cap = pages
        elif pages > self.cap:
            self._append(int(self.cap) + 1, pages)
            self.cap = pages
        elif pages < self.cap:
            self._drop_above(int(self.cap) - pages)
            self.cap = pages
        self._subscribe()
        self._publish()

    def _append(self, lo: int, hi: int) -> None:
        if hi < lo:
            return
        fp = self.alloc.free_pages
        self.alloc.free_pages = torch.cat((fp, torch.arange(int(lo), int(hi) + 1, dtype=fp.dtype, device=fp.device)))

    def _drop_above(self, count: int) -> None:
        """The ``count`` highest free ids out of circulation -- exactly the ids above the new cap (every one of them is free: the census)."""
        a = self.alloc
        fp = a.free_pages
        rp = getattr(a, "release_pages", None)
        if rp is not None and rp.numel():
            fp = torch.cat((fp, rp))
            a.release_pages = rp[:0]
        fp = torch.sort(fp).values
        from flliper.srt.mem_cache.allocator.base import note_drawn

        kept = max(0, int(fp.numel()) - int(count))
        a.free_pages = fp[:kept]
        note_drawn(a, fp[kept:])

    def _on_clear(self) -> None:
        """The allocator rebuilt its free list (arange(1, size + 1), ascending): the ids above the cap leave it again -- a slice."""
        if self.cap is not None:
            self.alloc.free_pages = self.alloc.free_pages[: int(self.cap)]
            self._publish()

    def _subscribe(self) -> None:
        if self._subscribed:
            return
        register = getattr(self.alloc, "register_free_listener", None)
        if register is None:
            return
        from flliper.srt.mem_cache.allocator.base import LISTENER_ROLE_CAP_FILTER, mark_listener

        # a free never brings back an id above the cap (none is ever handed out): the free hook is empty; the clear hook re-applies the cap
        register(mark_listener(lambda idx: None, LISTENER_ROLE_CAP_FILTER, self),
                 mark_listener(lambda: self._on_clear(), LISTENER_ROLE_CAP_FILTER, self))   # a lambda: a bound method takes no marker attribute
        self._subscribed = True

    def _publish(self) -> None:
        """The withheld capacity for the scheduler's idle invariant (available + evictable + ... + withheld == total) -- in TOKENS."""
        publish_withheld(self.alloc)
        try:
            self.alloc.residency_cap_pages = self.cap
        except Exception:  # noqa: BLE001
            pass


def publish_withheld(alloc: Any) -> None:
    """What is free and in no free list, in tokens: the ids above the cap, and those whose rows have no memory (FORMHP-KEYS-REST)."""
    top = getattr(alloc, CAP_ATTR, None)
    try:
        alloc.residency_withheld_slots = (0 if top is None else top.withheld) * max(1, int(getattr(alloc, "page_size", 1) or 1)) + int(getattr(alloc, HELD_ATTR, 0) or 0)
    except Exception:  # noqa: BLE001
        pass


def _withheld_pages(alloc: Any) -> int:
    cap = getattr(alloc, CAP_ATTR, None) or getattr(alloc, "_pdflip_kv_stage_cap", None)
    try:
        return int(getattr(cap, "withheld", 0) or 0) if cap is not None else 0
    except Exception:  # noqa: BLE001
        return 0


def _live_count(alloc: Any, n_pages: int) -> int:
    """The live pages from host counts only (no free-list read): the page ids less the free and released ids (``available_size``, tokens) less the
    withheld. O(1) -- the round tick's every evaluation; the census (``_live_pages``) only where a shrink needs the highest live page."""
    page = max(1, int(getattr(alloc, "page_size", 1) or 1))
    return max(0, int(n_pages) - int(alloc.available_size()) // page - _withheld_pages(alloc))


def _live_pages(alloc: Any) -> Tuple[int, int]:
    """(highest live page id, number of live pages): every page id in no free list and not withheld by the cap (d_seat_vram.max_live_page's
    census, the count beside it). Replicated like the allocator. COSTLY at the operation's pool (2 097 152 slots: 28 ms of CPU in the container + the free
    list's 16.7 MB from the card): the controller asks it only when a shrink is due, at most once per ``census_ticks``."""
    n = num_pages_of(alloc)
    if n <= 0:
        return 0, 0
    live = torch.ones(n + 1, dtype=torch.bool)
    live[0] = False
    for name in ("free_pages", "release_pages"):
        ids = getattr(alloc, name, None)
        if ids is not None and ids.numel():
            live[ids.detach().to("cpu", torch.int64)] = False
    top = getattr(alloc, CAP_ATTR, None)
    if top is not None and top.cap is not None:
        live[int(top.cap) + 1:] = False                     # the withheld top range
    cap = getattr(alloc, "_pdflip_kv_stage_cap", None)
    held = getattr(cap, "_withheld", None) if cap is not None else None
    if held is not None and held.numel():
        live[held.to("cpu", torch.int64)] = False
    idx = torch.nonzero(live).flatten()
    return (int(idx.max()) if idx.numel() else 0), int(idx.numel())


def slots_needed(req: Any) -> int:
    """The token slots a request still takes on the card: its prompt less its DEVICE prefix -- a host / L3 hit needs slots too (its K/V streams, its index
    keys live on the card), so it is NOT taken off as ``formhp_chunk_fit.uncached_rows`` takes it off for the prefill's price. Never negative."""
    ids = getattr(req, "origin_input_ids", None)
    n = len(ids) if ids is not None else 0
    try:
        dev = len(req.prefix_indices) if getattr(req, "prefix_indices", None) is not None else 0
    except TypeError:
        dev = 0
    return max(0, int(n) - int(dev))


def _need_tokens(sched: Any) -> int:
    """The slots the next admissions take: the chunked request's rest + the slots of the waiting requests the free seats take (at least one) --
    replicated scheduler state."""
    try:
        from flliper.srt.formhp_scheduler_hooks import reads_next

        n = 0
        ch = getattr(sched, "chunked_req", None)
        if ch is not None:
            n += slots_needed(ch)
        running = len(getattr(getattr(sched, "running_batch", None), "reqs", None) or [])
        seats = max(1, int(getattr(sched, "max_running_requests", 0) or 0) - running)
        for r in reads_next(sched)[:seats]:
            n += slots_needed(r)
        return max(0, n)
    except Exception:  # noqa: BLE001
        return 0


def _group_min(sched: Any, v: int) -> int:
    fn = getattr(sched, "_pdflip_group_min_ints", None)
    if fn is None:
        return int(v)
    return int(fn([int(v)])[0])


def _engage(alloc: Any, pages: int, page: int) -> None:
    """The cap at ``pages`` on the allocator's own ``TopCap`` (O(growth), no sync) -- not ``d_seat_vram._engage_kv_cap_plain`` / KvRowCap, whose
    whole-pool settle cost 0.4-0.5 s a grow at 2 Mi slots."""
    top = getattr(alloc, CAP_ATTR, None)
    if top is None:
        top = TopCap(alloc, num_pages_of(alloc))
        setattr(alloc, CAP_ATTR, top)
    top.set(int(pages))


def other_cap_owner(alloc: Any) -> Optional[str]:
    """Another controller that owns the allocator's ``KvRowCap`` (``_pdflip_kv_stage_cap``): the K/V stage form (d_seat_vram.stage_form -- its
    stage machine engages the cap, the staged host copy formhp_hostkv inside it), or a cap engaged before the index controller started. Two owners
    of one cap would undo each other -- the index cap then stays off, named. None = the cap is the index controller's (the Mistral host: no K/V stage
    form, 77940b7d7f / 9f95a3745c: no "#251c KV-STAGE" line, no FORMHP-KVELASTIC line)."""
    try:
        from flliper.srt.pdflip import d_seat_vram as _dsv

        if _dsv.stage_form() is not None:
            return "the K/V stage form (d_seat_vram.stage_form)"
    except Exception:  # noqa: BLE001
        pass
    cap = getattr(alloc, "_pdflip_kv_stage_cap", None)
    if cap is not None and bool(getattr(cap, "engaged", False)):
        return f"a cap engaged before the index controller started (at {getattr(cap, 'cap', '?')} pages)"
    return None


def host_boot_rows(rows: int) -> Optional[int]:
    """nemochonk-422b-1223: rows of the pinned K/V host copy mapped at the boot when THIS module's cap governs the pool (1 Mi context;
    the host's 125 GiB are full, 1 048 576 rows x 12 layers would pin 6.4 GiB at once). ``FLLIPER_FORMHP_KVINDEX_HOST_ROWS`` (default 262144; 0 = whole).
    None = no such cap, or the copy is no larger: pinned whole, as before."""
    first = _env_int("FLLIPER_FORMHP_KVINDEX_HOST_ROWS", 262144)
    if first <= 0 or not (wanted() and cap_on()) or int(rows) <= first + 2:
        return None
    return first + 2


def _host_stage() -> Any:
    """This rank's staged host copy (formhp_hostkv), None = pinned whole / another rank: it stands behind every row."""
    try:
        from flliper.srt import formhp_hostkv as _hk

        return _hk._STAGE if _hk.active() else None
    except Exception:  # noqa: BLE001
        return None


def _fetch_rows() -> int:
    """Rows the K/V stream takes from the host copy at once: a row never comes alone, its whole block does."""
    from flliper.srt.formhp_kvstream import CELLS_PER_BLOCK

    return max(1, int(CELLS_PER_BLOCK))


def _host_cover(want_pages: int, page: int, sync: bool) -> Optional[int]:
    """The highest cap the mapped host rows stand behind (None = all). Rows ``want_pages`` lacks are mapped here (``sync``: an allocation waits for them)
    or by the host copy's page thread beside the rounds -- the next evaluation offers them.

    nemochonk-422b-1225 (FORMHP-KVINDEX): a row counts when its whole BLOCK is mapped (:func:`_fetch_rows`). The mapping ends on 2 MiB, anywhere in a block; counted row by row, a pool with one token
    a page hands out the rows of a block whose last bytes lie behind the mapping, and fetching that block reads the first byte that is not mapped: a fault that ends the process."""
    st = _host_stage()
    if st is None:
        return None
    full, block = int(st.regions[0].rows_full), _fetch_rows()
    rows = min(full, -(-((int(want_pages) + 1) * int(page)) // block) * block)
    if st.mapped_rows() < rows:
        if sync:
            st.ensure_rows(rows, why="index cap: an allocation waits", must=True)
        else:
            from flliper.srt import formhp_hostkv as _hk

            st.worker.run(lambda: _hk._prefetch_job(st, rows, "index cap"))
    with st.lock:
        mapped = st.mapped_rows()
        # what is offered is the pool's from now on: the host account's giver (formhp_hostkv.give_prefetch) takes back rows above ``level_rows`` nobody has read
        # yet -- under an engaged cap that is an unmapped page below a live id
        st.level_rows = max(int(st.level_rows), int(mapped))
    return None if mapped >= full else mapped // block * block // int(page) - 1


def _node_tokens(node: Any) -> int:
    k = getattr(node, "key", None)
    try:
        return len(k) if k is not None else 0
    except TypeError:
        return 0


def _path_tokens(node: Any) -> int:
    n = 0
    while node is not None:
        n += _node_tokens(node)
        node = getattr(node, "parent", None)
    return n


class KvIndexCtl:
    """The replicated cap decision. ``cap`` = the engaged cap in pages (None = no cap: every page)."""

    def __init__(self) -> None:
        self.ticks = 0
        self.cap: Optional[int] = None
        self.below = 0
        self.stats: Dict[str, int] = {"evals": 0, "grows": 0, "shrinks": 0, "short": 0, "census": 0}
        self.air_tokens = _env_int("FLLIPER_FORMHP_KVINDEX_AIR_TOKENS", 131072)
        self.eval_ticks = max(1, _env_int("FLLIPER_FORMHP_KVINDEX_EVAL_TICKS", 16))
        self.shrink_evals = max(1, _env_int("FLLIPER_FORMHP_KVINDEX_SHRINK_EVALS", 4))
        #: the census (the highest live page) at most once per this many ticks -- a TICK count, replicated like the ticks (a clock would part the
        #: ranks' verdicts and so their collectives)
        self.census_ticks = max(1, _env_int("FLLIPER_FORMHP_KVINDEX_CENSUS_TICKS", 1024))
        self.census_at: Optional[int] = None
        self.said_hold = False
        self.host_capped = False
        #: ``stale_first``: the longest path (tokens) given up for a grow, 0 = never; the most recently used leaves that always stay
        self.keep_path = _env_int("FLLIPER_FORMHP_KVINDEX_STALE_PATH", 16384)
        self.keep_leaves = max(0, _env_int("FLLIPER_FORMHP_KVINDEX_STALE_KEEP", 16))

    @staticmethod
    def rows_for(pages: Optional[int], page: int, rows_max: int) -> int:
        """Rows that cover every page id <= ``pages`` (a page id p holds rows [p x page, (p + 1) x page)); None = all."""
        return int(rows_max) if pages is None else min(int(rows_max), (int(pages) + 1) * int(page))

    def tick(self, sched: Any) -> Optional[str]:
        """One replicated round tick (every rank alike). -> what it did. Never raises (a failure is named; the cap stays)."""
        alloc = getattr(sched, "token_to_kv_pool_allocator", None)
        if alloc is None:
            return None
        try:
            page = max(1, int(getattr(alloc, "page_size", 1) or 1))
            n_pages = num_pages_of(alloc)
            if n_pages <= 0 or not cap_on():
                return None                                 # FLLIPER_FORMHP_KVINDEX_CAP=0: the index rows stay backed whole, no cap (a measurement's split)
            self.ticks += 1
            a0 = _STATE["arena"]
            if a0 is not None:
                a0.book_if_moved()                          # the page thread mapped since the last tick: the ledger's room follows here
                _tell_the_lend(a0, sched)
            need = _need_tokens(sched)
            air = -(-int(self.air_tokens) // page)
            if self.cap is None and not self.host_capped:
                # the first tick: no id above what the staged host copy has mapped may be handed out (every rank asks the group; one without a stage offers all)
                self.host_capped = True
                cover = _host_cover(0, page, False)
                offer0 = n_pages if cover is None else cover
                if a0 is not None and a0.mapped < a0.rows:
                    offer0 = min(offer0, max(1, a0.mapped // page - 1))     # nemochonk-422b-1223: ... nor an id whose index row is not backed yet
                g0 = min(n_pages, _group_min(sched, offer0))
                if g0 < n_pages:
                    hi0, live0 = _live_pages(alloc)
                    return self._move(sched, alloc, g0, n_pages, hi0, live0, need, air, page, n_pages, " -- the boot rows")
            cur = n_pages if self.cap is None else int(self.cap)
            # a short pool between evaluations (replicated: the allocator's own count) evaluates at once
            missing = need + int(self.air_tokens) // 2 - int(alloc.available_size())
            if missing > 0:
                _supply(alloc, missing, must=cur >= n_pages)      # (free rows without memory come first: they lie under the cap)
            short = int(alloc.available_size()) < need + int(self.air_tokens) // 2 and cur < n_pages
            if self.ticks % self.eval_ticks and not short:
                return None
            self.stats["evals"] += 1
            self.stats["short"] += int(short)
            # the evaluation from host counts (O(1)); the census only where a shrink is due -- it is the one that needs the highest live page
            n_live = _live_count(alloc, n_pages)
            ask = min(n_pages, max(n_live + -(-need // page) + air, air))
            hi = cur                                     # a grow: no live page lies above the cap (KvRowCap withholds every id above it)
            # a grow when the free air under the cap fell below HALF the air (the ``short`` line above), then to the full air: 8fa830120c
            # grew at every evaluation by the few slots the decode took (75 cap lines in two minutes, each a KvRowCap release +
            # engage over the whole id space)
            if n_live + -(-need // page) + air // 2 > cur and ask > cur:
                if self.stale_first(sched, (ask - cur) * page):
                    return None                              # old cheap conversations made the room: the next evaluation counts again
                want, self.below = ask, 0
            elif ask < cur - 2 * air:
                self.below += 1
                want = cur
                if self.below >= self.shrink_evals and (self.census_at is None or self.ticks - self.census_at >= self.census_ticks):
                    self.census_at = self.ticks
                    self.stats["census"] += 1
                    hi, n_live = _live_pages(alloc)
                    target = min(n_pages, max(hi + 1, n_live + -(-need // page) + air, air))
                    if target < cur - 2 * air:
                        want = target
                    elif not self.said_hold:
                        self.said_hold = True
                        logger.info("%s cap stays at %d pages: the highest live page %d holds it (%d live, next admissions %d tokens, air %d pages) -- "
                                    "the next census in %d ticks", MARK, cur, hi, n_live, need, air, self.census_ticks)
            else:
                self.below = 0
                want = cur
            if want == cur:
                a = _STATE["arena"]
                if a is not None:
                    a.wanted = self.rows_for(self.cap, page, a.rows)
                return None
            return self._move(sched, alloc, want, cur, hi, n_live, need, air, page, n_pages, "")
        except Exception as exc:  # noqa: BLE001
            if _torn(exc):
                raise
            logger.warning("%s tick failed: %s: %s (the cap stays)", MARK, type(exc).__name__, exc)
            return None

    def stale_first(self, sched: Any, tokens: int) -> bool:
        """nemochonk-422b-1223: before the cap grows, ``tokens`` slots out of the prefix cache's old CHEAP conversations. nacht24 / 25: a soak of 4k prompts
        walked the cap 434k -> 700k (0.4 GiB, ~1.4 expert levels) for finished conversations nobody came back to. Only leaves whose whole path is at most
        ``keep_path`` tokens (seconds to read again) and that are not among the ``keep_leaves`` most recently used ones; a long prompt is never given up
        here. The order is ``last_access_time`` -- the tree's access COUNTER, no clock: every rank picks the same leaves. All or nothing: a set that does
        not cover ``tokens`` evicts nothing and the cap grows. -> True = evicted."""
        tree = getattr(sched, "tree_cache", None)
        leaves = getattr(tree, "evictable_device_leaves", None)
        if self.keep_path <= 0 or tokens <= 0 or not leaves or not hasattr(tree, "peel_only"):
            return False
        old = sorted(leaves, key=lambda n: n.last_access_time)
        old = old[: max(0, len(old) - self.keep_leaves)]
        picks, got = [], 0
        for n in old:
            own = _node_tokens(n)
            if own <= 0 or _path_tokens(n) > self.keep_path:
                continue
            picks.append(n)
            got += own
            if got >= tokens:
                break
        if got < tokens:
            return False
        from flliper.srt.mem_cache.base_prefix_cache import EvictParams

        with tree.peel_only(picks):
            res = tree.evict(EvictParams(num_tokens=int(tokens)))
        freed = int(getattr(res, "num_tokens_evicted", 0) or 0)
        self.stats["stale_runs"] = self.stats.get("stale_runs", 0) + 1
        self.stats["stale_tokens"] = self.stats.get("stale_tokens", 0) + freed
        logger.info("%s kept at %s pages: %d tokens of %d old conversations left the prefix cache instead of a grow (paths <= %d tokens, the %d newest stay; "
                    "%d runs, %d tokens)", MARK, self.cap, freed, len(picks), self.keep_path, self.keep_leaves, self.stats["stale_runs"],
                    self.stats["stale_tokens"])
        return freed > 0

    def _move(self, sched: Any, alloc: Any, want: int, cur: int, hi: int, n_live: int, need: int, air: int, page: int, n_pages: int,
              why: str, sync: bool = False) -> Optional[str]:
        """The cap from ``cur`` toward ``want``: a grow offers only what the backed rows cover -- the page thread maps them beside the rounds (k48
        (iii) g; ``sync``: the allocation-time grow, whose allocation waits for its rows, claims them here); the group's MIN is engaged (never
        under the highest live page ``hi`` on a shrink); a shrink gives the rows above the new cap back, a grow keeps a chunk mapped ahead.
        -> "grow" / "shrink" / None (no change)."""
        a = _STATE["arena"]
        offer = want
        if a is not None and want > cur:
            a.wanted = self.rows_for(want, page, a.rows)
            if a.mapped < a.wanted:
                if sync:
                    a.set_mapped(a.wanted)
                else:
                    a.prepare(a.wanted + a.chunk_rows)
            offer = min(want, a.mapped // page - 1)       # the pages the backed rows cover
        if want > cur:
            cover = _host_cover(want, page, sync)
            if cover is not None:
                offer = max(cur, min(offer, cover))           # ... and the host copy's mapped rows
        g = max(_group_min(sched, offer), hi + 1 if want < cur else 0)
        g = min(g, n_pages)
        if g == cur:
            return None
        t0 = time.perf_counter()
        _engage(alloc, g, page)
        eng_ms = (time.perf_counter() - t0) * 1000.0      # the host's cost of the cap change (the decode path's: DEC_GATE host_other_ms)
        self.stats["engage_ms_max"] = max(float(self.stats.get("engage_ms_max", 0.0)), eng_ms)
        old, self.cap = cur, (None if g >= n_pages else int(g))
        if a is not None:
            if want < cur:
                keep = max(self.rows_for(self.cap, page, a.rows), (hi + 1) * page)
                if keep < a.mapped:
                    a.set_mapped(keep)
                a.wanted = keep
            else:
                a.wanted = self.rows_for(want, page, a.rows) if want > g else self.rows_for(self.cap, page, a.rows)
                ahead = min(a.rows, self.rows_for(self.cap, page, a.rows) + a.chunk_rows)
                if a.mapped < ahead:
                    a.prepare(ahead)                       # the next grow finds its rows backed (the page thread)
            a.book_if_moved()
        self.stats["grows" if g > old else "shrinks"] += 1
        top = f"live up to page {hi}" if want < cur else f"live up to page <= {hi} (no census on a grow)"
        logger.info("%s cap %d -> %d pages of %d (x %d tokens; %s, %d live; next admissions %d tokens, air %d pages; census %d; engage %.2f ms, max %.2f)%s%s",
                    MARK, old, g, n_pages, page, top, n_live, need, air, self.stats["census"], eng_ms, self.stats["engage_ms_max"], why,
                    "" if a is None else f"; index rows backed {a.mapped} of {a.rows} "
                    f"({a.released_bytes() / MIB:.0f} MiB released, {a.idle_bytes() / MIB:.0f} MiB for the lend)")
        return "grow" if g > old else "shrink"

    def grow_now(self, sched: Any, alloc: Any, need_tokens: int) -> bool:
        """The K/V first AT the allocation (Basalt's priority: the K/V pool takes, the expert tail yields): an allocation of ``need_tokens`` the cap
        would refuse raises the cap now -- the rows mapped first (into the card's free room: the 1-GB line is a plan, at run time it is soft), the
        lend then gives its levels back to the plan (``idle_mib_for_lend`` shrinks with the wanted rows). The V100 group's divert allocates D's rows
        at the request's ARRIVAL (formhp_pdv100_adopt.maybe_divert) -- before any round tick saw the request: a prompt beyond the cap's air was
        refused there ("divert refused: no N free KV rows -- rank 0 prefills it"). -> True = the cap rose (the allocation may succeed now)."""
        if alloc is None:
            return False
        got = _supply(alloc, int(need_tokens) - int(alloc.available_size()), must=True, now=True)
        if self.cap is None or int(alloc.available_size()) >= int(need_tokens):
            return got
        try:
            page = max(1, int(getattr(alloc, "page_size", 1) or 1))
            n_pages = num_pages_of(alloc)
            missing = int(need_tokens) - int(alloc.available_size())
            if n_pages <= 0 or missing <= 0:
                return got
            air = -(-int(self.air_tokens) // page)
            self.stats["at_alloc"] = self.stats.get("at_alloc", 0) + 1
            self.below = 0
            grew = False
            first: Optional[int] = None
            # with the air first; a card that cannot back that much gets the bare need (a set_mapped call is all or nothing)
            for extra in (air, 0):
                cur = int(self.cap) if self.cap is not None else n_pages
                missing = int(need_tokens) - int(alloc.available_size())
                want = min(n_pages, cur + -(-missing // page) + extra)
                if missing <= 0 or want <= cur:
                    break
                first = want if first is None else first
                did = self._move(sched, alloc, want, cur, cur, _live_count(alloc, n_pages), int(need_tokens), air, page, n_pages,
                                 f" -- at an allocation of {int(need_tokens)} tokens the cap refused (the K/V first)", sync=True)
                grew = grew or did == "grow"
            a = _STATE["arena"]
            if a is not None and first is not None and int(alloc.available_size()) < int(need_tokens):
                a.wanted = max(int(a.wanted), self.rows_for(first, page, a.rows))   # the lend gives back the need + the air for the next look
            return grew or got
        except Exception as exc:  # noqa: BLE001 -- the allocation then fails as it would have
            if _torn(exc):
                raise
            logger.warning("%s grow at an allocation failed: %s: %s (the allocation is refused as before)", MARK, type(exc).__name__, exc)
            return False


_OWNER: Dict[str, Any] = {"part": None}
_CLOCK = time.monotonic


def _runs(sched: Any) -> bool:
    from flliper.srt.formhp_seats import _live_count as sit

    return sched is not None and sit(sched) > 0


def _owner() -> Any:
    """The rows a pool grows by, against what the owner of the card keeps free (formhp_seat_pages.OwnersPart)."""
    if _OWNER["part"] is None:
        from flliper.srt import formhp_seat_pages as _sp
        from flliper.srt import formhp_vram_rest as _rest

        _OWNER["part"] = _sp.OwnersPart(lambda: _rest.user_reserve_mib(), _sp._lent_levels, _sp._level_mib, _sp._giving_back, lambda: _CLOCK(), "a pool that grows", lambda: _runs(_STATE["sched"]))
    return _OWNER["part"]


def _left(mib: float) -> Optional[float]:
    from flliper.srt.formhp_lend_rows import driver_free_mib

    from flliper.srt import formhp_seat_pages as _sp

    free = driver_free_mib()
    return None if free is None else free - _sp.pending_mib() - float(mib)       # (a seat's pages on their way are free at the driver still)


def rows_above_the_cap(alloc: Any) -> int:
    """Rows that have their memory while the pool's cap still withholds them: an allocation that needs them raises the cap (:meth:`KvIndexCtl.grow_now`), and nothing is asked of the card for it."""
    a, ctl = _STATE["arena"], _STATE["ctl"]
    cap = getattr(ctl, "cap", None)
    if a is None or cap is None:
        return 0
    page = max(1, int(getattr(alloc, "page_size", 1) or 1))
    top, low = min(num_pages_of(alloc), int(a.mapped) // page - 1) * page, int(cap) * page
    return max(0, top - low - sum(max(0, hi - max(lo, low)) for lo, hi in map(a.unit_span, a.off)))


def laying_mib() -> float:
    """What the page thread is laying for the pool's rows at the moment: free at the driver, and taken in the next."""
    a = _STATE["arena"]
    job = getattr(a, "_job", None)
    return 0.0 if job is None or job["done"].is_set() else max(0, int(job["target"]) - int(a.mapped)) * int(a.width) * int(a.layers) / MIB


def _beside_the_owner(mib: float) -> bool:
    """May the index rows take ``mib`` more? (Any thread; nothing is asked of the driver where the owner keeps nothing.)"""
    kept = _owner().kept()
    return kept <= 0.0 or (left := _left(mib)) is None or left >= kept


def _tell_the_lend(a: Any, sched: Any = None) -> None:
    """Once a round: rows are wanted that would take what the owner keeps free -> the lend is told how many levels may stand; else nothing. Does nobody run and nothing move any more, and the first of the queue does not fit
    into the rows that stand though every one of them were his, he is refused: he would wait for ever."""
    part = _OWNER["part"]
    if part is None:
        return
    want = (int(getattr(a, "wanted", 0)) - int(getattr(a, "mapped", 0))) * int(getattr(a, "width", 0)) * int(getattr(a, "layers", 0)) / MIB
    if want <= 0.0:
        part.over()
        return
    if part.kept() > 0.0:
        part.may(_left(want))
    from flliper.srt.formhp_scheduler_hooks import reads_next

    queue = reads_next(sched) if sched is not None else None                    # (not a request whose picture waits for room: it is told by its own line)
    if not queue or getattr(sched, "_formhp_solo", False) is not True:
        return
    job = getattr(a, "_job", None)
    if job is not None and not job["done"].is_set():
        part.still = None                                  # (pages are being laid)
        return
    if part.moves() or not part.hopeless():
        return
    from flliper.srt import formhp_vram_rest as _rest
    from flliper.srt.pdflip.d_seat_vram import _clip_max_new, _page_size, _req_max_new, _req_tokens

    req = queue[0]
    price = int(_req_tokens(req)) + int(_req_max_new(req, _clip_max_new())) + max(1, int(_page_size(sched)))
    here = int(a.mapped) - int(a.off_rows())               # (the rows that have memory: those of conversations at rest have none)
    if price < here:
        return                                             # (it fits once the prefixes of others have gone, which the admission sees to)
    kept, left = part.kept(), _left((price - here) * int(a.width) * int(a.layers) / MIB)
    if left is not None and left >= max(1.0, kept):
        return                                             # (there is room by now)
    short = max(1, -(-int((kept - (0.0 if left is None else left)) * 1024) // 1024))
    lent = int(part.lent())
    if lent > 0:
        logger.error("%s %d levels of experts are lent and did not go for a prompt of %d tokens", MARK, lent, price)
    _rest.refuse(sched, req, _rest.no_room(price, short, kept), MARK)
    part.over()


def most_levels() -> Optional[int]:
    """The levels of experts that may stand at the most while the pool's rows wait for room; None = as many as the lend's own reckoning allows."""
    part = _OWNER["part"]
    return None if part is None else part.most


def _torn(exc: BaseException) -> bool:
    """Room was asked of the lend, and the cards' tables disagree since: the server has to end (formhp_scheduler_hooks.tables_torn)."""
    from flliper.srt.formhp_scheduler_hooks import tables_torn

    return tables_torn(exc)


def _supply(alloc: Any, tokens: int, must: bool, now: bool = False) -> bool:
    """Free ids whose rows have no memory (FORMHP-KEYS-REST) go back to the free list, their rows backed. -> did any. (None rests: one attribute read.)"""
    if tokens <= 0 or not getattr(alloc, HELD_ATTR, 0):
        return False
    from flliper.srt import formhp_keys_rest as _kr

    rt = _kr.runtime()
    return rt is not None and rt.supply(tokens, must, now)


def make_room(alloc: Any, need_tokens: int) -> bool:
    """The allocator's hook (``_kv_room_hook``): an allocation of ``need_tokens`` the free list cannot serve while the index cap withholds ids above it
    -> the cap rises now if the rows can be mapped (``KvIndexCtl.grow_now``). False = nothing changed (no controller, no cap, or the card has no room:
    the allocation is refused as before and the lend gives the wanted rows back for the next look)."""
    ctl = _STATE["ctl"]
    if not isinstance(ctl, KvIndexCtl):
        return False
    return ctl.grow_now(_STATE.get("sched"), alloc, need_tokens)


def kv_pool_of(sched: Any) -> Any:
    """The scheduler's K/V pool: the allocator's (``get_kvcache``; the Scheduler holds the allocator, not the pool -- a8a55e3a10 and 9f22f5027f never
    started the controller: ``sched.token_to_kv_pool`` does not exist), else a ``token_to_kv_pool`` attribute. None = no pool. Never raises."""
    try:
        alloc = getattr(sched, "token_to_kv_pool_allocator", None)
        fn = getattr(alloc, "get_kvcache", None)
        pool = fn() if callable(fn) else None
        return pool if pool is not None else getattr(sched, "token_to_kv_pool", None)
    except Exception:  # noqa: BLE001
        return getattr(sched, "token_to_kv_pool", None)


def tick(sched: Any) -> Optional[str]:
    """The scheduler hook: every rank, every round tick, BEFORE the lend's (it reads ``idle_mib_for_lend``). Nothing unless the switch is on and the
    pool holds index keys (the Mistral form: ``SparseMqaTokenToKVPool``; a peer's pool holds 0 rows and still joins the group verdict)."""
    if not on():
        return None
    ctl = _STATE["ctl"]
    if ctl is False:
        return None                                       # another owner holds the allocator's cap (named once at the start)
    if ctl is None:
        pool = kv_pool_of(sched)
        if pool is None or not hasattr(pool, "index_k_buffer_pool"):
            return None
        other = other_cap_owner(getattr(sched, "token_to_kv_pool_allocator", None))
        if other is not None:
            _STATE["ctl"] = False
            logger.warning("%s cap OFF: %s owns the allocator's cap -- the index rows stay backed whole (no second owner of one KvRowCap)", MARK, other)
            return None
        ctl = _STATE["ctl"] = KvIndexCtl()
        if isinstance(_STATE["arena"], IndexArena):
            _owner()
            _STATE["arena"].guard = _beside_the_owner
        _STATE["sched"] = sched
        alloc0 = getattr(sched, "token_to_kv_pool_allocator", None)
        if alloc0 is not None:
            # the K/V first at every allocation the cap would refuse (mem_cache/allocator/token.py alloc: the hook before its refusal)
            alloc0._kv_room_hook = lambda n, _a=alloc0: make_room(_a, n)
        logger.info("%s controller started: %d pages of %d tokens (the allocator's %s), air %d tokens, an evaluation every %d ticks, a shrink after %d, "
                    "the census at most every %d ticks", MARK, num_pages_of(getattr(sched, "token_to_kv_pool_allocator", None)),
                    int(getattr(getattr(sched, "token_to_kv_pool_allocator", None), "page_size", 1) or 1),
                    type(getattr(sched, "token_to_kv_pool_allocator", None)).__name__, ctl.air_tokens, ctl.eval_ticks, ctl.shrink_evals, ctl.census_ticks)
        # the lowest free page first (the allocator's own D-LOW-FIRST: a replicated count of allocation calls triggers the ascending sort, every rank
        # alike): the live pages stay low, so a lowered cap can give the rows above them back
        alloc = getattr(sched, "token_to_kv_pool_allocator", None)
        fn = getattr(alloc, "set_low_first", None)
        every = _env_int("FLLIPER_FORMHP_KVINDEX_LOW_FIRST_EVERY", 64)
        if callable(fn) and every > 0 and not getattr(alloc, "_pdflip_low_first_every", 0):
            fn(int(every))                                 # 0 = the allocator's order as it is (a measurement's split, 22.12.)
    return ctl.tick(sched)


def reset_for_tests() -> None:
    _STATE.update(arena=None, ctl=None, sched=None, boot_rows=0)
    _OWNER["part"] = None
