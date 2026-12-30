"""#248 PARK-DEMOTE: the kept spans get an L3 copy in the background.

rc12s (tmp/r989/befund_248_park_l2_pinnt.md): D held 5213 of the
5461 KV arena slots by reference while it slept -- the sleep prefetch of two
parked and three held requests -- and P's claims found no free slot. #248
takes those references away (the hold read runs at the wake), so the spans
are kept by rule only (``handoff_pending``: role ``park`` for D's parked and
held rids, role ``handoff`` for P's hand-offs waiting for a seat). An order
alone still loses the page when a claim has nothing else to take.

The L3 copy closes that: this thread copies every kept page from the arena to
the HiCacheFile disk store WITHOUT freeing it (``HiCacheFile.
arena_copy_to_disk``). A claim then frees a kept page that has a copy without
any I/O (stage ii of ``_evict_for_claim``), and the read at the wake takes it
back (``arena_fill_from_disk``, already on the ARENA-GET path). Only a kept
page WITHOUT a copy is lost (stage iii, PARK-LOST / HANDOFF-LOST).

Where it runs: ONE thread, in group D's attention rank 0 (the process with a
real store backend; Form A workers have the null backend), never a scheduler
thread (H81: no copy in the compute path). Parks first, oldest first; a rid
whose chain is on disk is not asked again until its mark changes.

What it takes from the others: what group P has read is copied just when group
D wakes, and D's first pass is launched layer by layer from Python, in this
process, while every rank waits for it. The thread never stands for that pass
(a write from L2 to L3 goes on whatever is computed) and must therefore cost it
nothing: a batch is one call into C for each thing that has to be done, and what
is left in Python gets at most ``SHARE`` of the time, unless a read waits for
room in host RAM.

Line: ``#248 PARK-DEMOTE rid= role= pool= pages= written= l3_pages= absent=
bytes= ms=`` once per rid (and when a later tick completes it).
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Iterable, Optional

logger = logging.getLogger(__name__)

THREAD_NAME = "pdflip-park-demote"
#: of the time this thread is at work, the part in which it may hold the interpreter's lock
SHARE = 0.06
#: ... and the longest rest behind a batch
REST_S = 0.1


def _env():
    from flliper.srt.environ import envs

    return envs


def enabled() -> bool:
    try:
        e = _env()
        return bool(e.FLLIPER_PDFLIP_ENABLE_PARK_L3.get()) and float(e.FLLIPER_PDFLIP_PARK_DEMOTE_S.get()) > 0
    except Exception:  # noqa: BLE001
        return False


def _batch() -> int:
    try:
        return max(1, int(_env().FLLIPER_PDFLIP_PARK_DEMOTE_BATCH.get()))
    except Exception:  # noqa: BLE001
        return 256


def demote_once(backend, pools: Iterable, *, state: Optional[dict] = None, batch: Optional[int] = None, rest=time.sleep) -> list:
    """One pass over every kept span of ``pools``: copy what has no disk copy
    yet. ``state`` remembers the rids already fully on disk (keyed by pool,
    role, rid and the chain length). Returns one record per rid touched."""
    from flliper.srt.mem_cache import l3_write_behind as _wb
    from flliper.srt.mem_cache.storage.file import pageio
    from flliper.srt.pdflip import handoff_pending as _hp

    copy = getattr(backend, "arena_copy_to_disk", None)
    if copy is None:
        return []
    state = {} if state is None else state
    batch = batch or _batch()
    done_now = []
    live = set()
    for pool in pools:
        arena = getattr(pool, "arena", None)
        if arena is None:
            continue
        prole = getattr(pool, _hp.ROLE_ATTR, "kv")
        for role, rid, stems in _hp.rid_spans(pool):
            key = (id(pool), role, rid, len(stems))
            live.add(key)
            if state.get(key):
                continue
            t0, began, python = time.perf_counter(), time.time(), 0.0
            tot = {"written": 0, "on_disk": 0, "absent": 0, "missing": 0, "busy": 0, "bytes": 0}
            for i in range(0, len(stems), batch):
                t1, held = time.perf_counter(), pageio.outside_s() - time.thread_time()
                r = copy(arena, stems[i:i + batch])
                for k in tot:
                    tot[k] += int(r.get(k, 0))
                held += time.thread_time() - pageio.outside_s()
                python += held
                pause = min(REST_S, held / SHARE - (time.perf_counter() - t1))
                if pause > 0.0 and not _wb.room_starved():
                    rest(pause)
            l3 = tot["written"] + tot["on_disk"]
            full = l3 >= len(stems)
            if prole == "anchor" and not full:
                # the anchor pool keeps ANCHOR_TAIL_KEYS candidate pages and the
                # end anchor sits on exactly one of them: the other one has no
                # slot at all (`missing`), it is not a page to copy. Done once
                # the existing one is on disk and nothing is merely busy.
                full = l3 >= 1 and tot["busy"] == 0 and l3 + tot["missing"] >= len(stems)
            if full:
                state[key] = True
            elif prole != "anchor" and tot["absent"] and not tot["written"]:
                # S73 (rc16 190-747/190-722/174-648): a kept KV span with pages
                # absent from the arena and nothing to copy printed NO line --
                # the span the wake would read short of was invisible. Once per
                # (rid, absent, missing, busy) change.
                sig = (tot["absent"], tot["missing"], tot["busy"])
                if _INCOMPLETE_SEEN.get(key) != sig:
                    _INCOMPLETE_SEEN[key] = sig
                    _note_incomplete(rid, role, prole, len(stems), tot)
            if tot["written"] or full:
                rec = dict(rid=rid, role=role, pool=prole, pages=len(stems), l3_pages=l3,
                           ms=(time.perf_counter() - t0) * 1e3, **tot)
                done_now.append(rec)
                if tot["written"]:
                    logger.info(
                        "#248 PARK-DEMOTE rid=%s role=%s pool=%s pages=%d written=%d l3_pages=%d absent=%d "
                        "(missing=%d busy=%d) complete=%d bytes=%d ms=%.0f python_ms=%.0f t0_unix_ms=%d (kept span copied to L3 without a "
                        "free: a claim may now take it without I/O, the wake reads it back; anchor pool: one "
                        "of its two candidate pages has no slot by design)", rid, role, prole, len(stems),
                        tot["written"], l3, tot["absent"], tot["missing"], tot["busy"], int(full),
                        tot["bytes"], rec["ms"], python * 1e3, int(began * 1e3))
    for k in [k for k in state if k not in live]:
        state.pop(k, None)
    for k in [k for k in _INCOMPLETE_SEEN if k not in live]:
        _INCOMPLETE_SEEN.pop(k, None)
    return done_now


#: S73: (pool, role, rid, chain length) -> the (absent, missing, busy) last named
_INCOMPLETE_SEEN: dict = {}


def _note_incomplete(rid, role, prole, pages: int, tot: dict) -> None:
    """S73 ``#248 PARK-DEMOTE-INCOMPLETE``: the kept span's pages that are in
    neither L3 nor a COMPLETE arena slot. ``busy`` = a CLAIMED slot (a writer
    claimed the page, the owners never completed it -- under the token cut
    typically TP0's share-0 claim the owners skipped (S74: l3_present set on the incomplete page), census line
    ``ARENA-REF-CENSUS-CLAIM ... pid=<TP0> host-write open0``); ``missing`` = no
    slot at all. Either way the wake's read ends at the last complete page."""
    l3 = int(tot.get("written", 0)) + int(tot.get("on_disk", 0))
    logger.warning(
        "#248 PARK-DEMOTE-INCOMPLETE rid=%s role=%s pool=%s pages=%d l3_pages=%d absent=%d (missing=%d busy=%d) "
        "-- kept span NOT whole in the store: the wake reads it short (S73: busy = claimed, never completed by "
        "its owners; missing = no slot)", rid, role, prole, int(pages), l3, int(tot.get("absent", 0)),
        int(tot.get("missing", 0)), int(tot.get("busy", 0)))


class _Demoter:
    def __init__(self, backend, pools_fn, every: float):
        self.backend, self.pools_fn, self.every = backend, pools_fn, float(every)
        self.stop = threading.Event()
        self.state: dict = {}
        self.thread = threading.Thread(target=self._run, name=THREAD_NAME, daemon=True)

    def _run(self):
        from flliper.srt.formhp_bg_pin import safe_pin_background_thread  # formhp-pinning-1027

        safe_pin_background_thread("pdflip-park-demote")
        n = 0
        while not self.stop.wait(self.every):
            try:
                demote_once(self.backend, list(self.pools_fn()), state=self.state, rest=self.stop.wait)
            except Exception as exc:  # noqa: BLE001 - the demoter never takes the process down
                n += 1
                if n <= 8 or n % 256 == 0:
                    logger.warning("#248 PARK-DEMOTE pass failed (n=%d): %r", n, exc)


_DEMOTERS: dict = {}


def start(backend, pools_fn, *, key: str = "default") -> bool:
    """Start the one demoter of this process (idempotent per ``key``)."""
    if not enabled() or getattr(backend, "arena_copy_to_disk", None) is None:
        return False
    if key in _DEMOTERS:
        return False
    d = _Demoter(backend, pools_fn, float(_env().FLLIPER_PDFLIP_PARK_DEMOTE_S.get()))
    _DEMOTERS[key] = d
    d.thread.start()
    logger.info("#248 PARK-DEMOTE thread started (every %.1f s, batch %d): kept spans get an L3 copy",
                d.every, _batch())
    return True
