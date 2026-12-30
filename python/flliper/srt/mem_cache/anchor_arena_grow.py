"""formhp-linec-1112: the mamba ANCHOR arena grows by stage, on demand (nothing on reserve, host RAM a sub-account of the main distributor that grows by need, never refused because of host RAM).

hf7a: the anchor arena is 64 slots x 110 MiB (FLLIPER_HICACHE_ARENA_MAMBA_SLOTS=64), D's own tree holds 63-64 of them (ARENA-REF-HOLDERS tree=64 own_held=64 arena_pinned=64/64 at 09:59-10:01), 108 of 198 cap losses saw it
full: no anchor-only backup can be made -- a capacity ceiling, not a leak. Here the ceiling moves with the need.

REVIEW OF d914106be9 (review BLOCK, A1-A6): the registration of the new pages runs on a side thread in 16 MiB chunks and the arena is activated only after the last chunk is registered (no active-but-unpinned slot, ALREADY_REGISTERED is an error); the
scheduler thread only starts (``request_grow``) and commits (``poll`` at the drain); the refused backup is asked again when the stage is active; single-user = the detached Form B host; the shrink waits for events on the streams and
checks the unregister rc; a failed growth takes its booking back.

DESIGN (a short outline went to main before the build): the arena FILE is laid out once for ``slots_max`` (sparse tmpfs: untouched pages cost nothing; arena.c ``ArenaHeader.slots_max``), the header's ``slots`` is the ACTIVE count and
every loop of arena.c reads it, so growing is one release store (``arena_grow``); only the first ``slots`` slots are registered (cudaHostRegister) and first-touched. TRIGGER: only the EVENT "an anchor-only backup was refused by a full
anchor arena" (``request_grow``, called by the cap's secure-first release and the K15 save) -- never a clock; one step of ``FLLIPER_HICACHE_ARENA_MAMBA_GROW_STEP`` slots per event, up to ``slots_max``. Booking: the host RAM ledger / host
account post of this arena (``formhp_plan.note_l2_arena`` -> ``formhp_host_konto`` set_post) moves to the active size BEFORE the pages are touched; a booking is never refused. SHRINK: only the last grown stage, only when all its slots are FREE and
unreferenced (arena.c ``arena_shrink`` decides under the slot states), unregistered and its pages punched out of tmpfs. RANKS: the arena has ONE user process on the detached Form B host (TP0; the peers hold no recurrent state, tree_cache.tp_world_size 3 -> 1 at the
detach), so no rank decides alone; with several users (an un-detached TP group, group P) growth is OFF and a line says so (a multi-user growth needs the front's event, R11).
Switches: ``FLLIPER_HICACHE_ARENA_MAMBA_GROW`` (default ON), ``..._SLOTS_MAX`` (default twice the boot slots = 128, the ceiling of that demand file), ``..._GROW_STEP`` (default max(4, active // 2): 64 -> 96 -> 128, the stages recommends -- hf7b: need median 69 / p90 83 / max 88 at four anchors per family).
"""
from __future__ import annotations

import logging
import os
import time
from collections import deque
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

ENV = "FLLIPER_HICACHE_ARENA_MAMBA_GROW"
ENV_MAX = "FLLIPER_HICACHE_ARENA_MAMBA_SLOTS_MAX"
ENV_STEP = "FLLIPER_HICACHE_ARENA_MAMBA_GROW_STEP"
MARK = "ARENA-GROW"

STATS: Dict[str, Any] = {"asked": 0, "started": 0, "failed": 0, "grown": 0, "slots_added": 0, "refused_user": 0, "at_max": 0, "shrunk": 0, "slots_returned": 0}
_SAID: Dict[str, bool] = {}


def enabled(env=None) -> bool:
    e = os.environ if env is None else env
    return str(e.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def slots_max_for(slots: int, env=None) -> int:
    """The file's geometry count for a boot count of ``slots``: twice by default, ``slots`` itself when growth is off."""
    e = os.environ if env is None else env
    slots = int(slots)
    if not enabled(e):
        return slots
    try:
        mx = int(e.get(ENV_MAX, "") or 2 * slots)
    except ValueError:
        mx = 2 * slots
    return max(slots, mx)


def step_slots(slots: int, env=None) -> int:
    e = os.environ if env is None else env
    try:
        st = int(e.get(ENV_STEP, "") or max(4, int(slots) // 2))
    except ValueError:
        st = max(4, int(slots) // 2)
    return max(1, st)


# ---- instrument (review, ce0511f764 M1): the decode step times in the window of a growth / a shrink against the window before, to see a possible driver context lock of cudaHostRegister / Unregister --------------------
# The interval between two drain passes of the scheduler IS the decode step time while it decodes (the poll is called once per pass); gaps over 2 s (idle) are dropped. No timer, no thread: the passes themselves are the clock.
_PASS: Dict[str, Any] = {"last": None, "ring": deque(maxlen=256), "win": None, "base": None, "kind": None, "t0": 0.0}
_IDLE_GAP_MS = 2000.0


def note_pass() -> None:
    try:
        from flliper.srt.mem_cache.pool_host.arena_mamba_pool import ArenaMambaPoolHost

        ArenaMambaPoolHost.note_scheduler_pass()     # the registration / unregistration side thread takes ONE chunk per pass
    except Exception:  # noqa: BLE001
        pass
    now = time.perf_counter()
    last, _PASS["last"] = _PASS["last"], now
    if last is None:
        return
    dt = (now - last) * 1000.0
    if dt > _IDLE_GAP_MS:
        return
    if _PASS["win"] is not None:
        _PASS["win"].append(dt)
    else:
        _PASS["ring"].append(dt)


def _q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * (len(xs) - 1) + 0.5))] if xs else 0.0


def window_open(kind: str) -> None:
    _PASS["base"] = list(_PASS["ring"])
    _PASS["win"] = []
    _PASS["kind"] = kind
    _PASS["t0"] = time.perf_counter()


def window_close(why: str = "") -> None:
    win, base = _PASS["win"], _PASS["base"] or []
    kind = _PASS["kind"]
    _PASS["win"] = None
    if win is None:
        return
    logger.info("%s-DECODE-WINDOW kind=%s %s window_s=%.2f in_window[n=%d p50=%.1f p90=%.1f max=%.1f]ms before[n=%d p50=%.1f p90=%.1f max=%.1f]ms (the interval between scheduler drain passes = the decode step time while decoding; "
                "idle gaps > 2 s dropped; a driver context lock of cudaHostRegister / cudaHostUnregister shows as an in-window max far above the before max)", MARK, kind, why, time.perf_counter() - _PASS["t0"], len(win), _q(win, .5), _q(win, .9),
                max(win) if win else 0.0, len(base), _q(base, .5), _q(base, .9), max(base) if base else 0.0)


def single_user(tree: Any) -> bool:
    """One process uses the anchor arena (review A4): the Form B host AFTER the peer detach (``formhp_detach.host_is_detached()``: a world of one, the peers hold no recurrent state) and the tree's rank / stage counts are 1.
    A TP=1 Form A / D process that shares the arena directory with another group is NOT single-user: tp/pp <= 1 alone does not say who else has the file open."""
    try:
        from flliper.srt import formhp_detach as _fd

        if not _fd.host_is_detached():
            return False
        return int(getattr(tree, "tp_world_size", 1) or 1) <= 1 and int(getattr(tree, "pp_size", 1) or 1) <= 1
    except Exception:  # noqa: BLE001 -- cannot tell: not single-user
        return False


def _said_once(key: str, text: str) -> None:
    if not _SAID.get(key):
        _SAID[key] = True
        logger.info("%s %s", MARK, text)


def _book(arena: Any, active: int) -> None:
    """Move the host-RAM post of this arena file to its ACTIVE size (a booking is never refused; the ledger / host account only names a shortfall)."""
    try:
        from flliper.srt import formhp_plan as _fpl

        nb = int(os.path.getsize(arena.path)) - (int(getattr(arena, "slots_max", active)) - int(active)) * int(arena.slot_bytes)
        _fpl.note_l2_arena(str(arena.path), max(0, nb))
    except Exception as exc:  # noqa: BLE001 -- a ledger, never the arena
        logger.debug("%s booking raised %r", MARK, exc)


def _pool_of(tree: Any, pool: Optional[Any]) -> Optional[Any]:
    if pool is not None:
        return pool
    return tree._pdflip_mamba_pool() if hasattr(tree, "_pdflip_mamba_pool") else None


def request_grow(tree: Any, why: str, pool: Optional[Any] = None) -> bool:
    """The EVENT: an anchor-only backup was refused by a full anchor arena. Starts ONE growth step (up to slots_max) when allowed: the booking first, then the registration of the new slots' pages on a side thread (review A1: the
    scheduler thread never waits for it). Nothing is active yet: the refused backup stays refused THIS time and is asked again when ``poll`` activated the stage. Returns True when a growth is under way (started now or already running).
    Never raises."""
    try:
        if not enabled():
            return False
        pool = _pool_of(tree, pool)
        arena = getattr(pool, "arena", None)
        begin = getattr(pool, "grow_begin", None)
        if arena is None or not callable(begin) or int(getattr(arena, "slots_max", 0) or 0) <= int(arena.slots):
            if arena is not None and int(getattr(arena, "slots_max", 0) or 0) and int(getattr(arena, "slots_max", 0)) <= int(arena.slots):
                STATS["at_max"] += 1
                _said_once("at_max", "the anchor arena is at its ceiling (%d slots, %s): a refused backup stays refused" % (int(arena.slots), why))
            return False
        if pool.__dict__.get("_grow_job"):
            return True                          # one step at a time: the refusals that come meanwhile ride on it
        if pool.__dict__.get("_shrink_job"):
            return False                         # a stage is going back: asked again after it
        STATS["asked"] += 1
        if not single_user(tree):
            STATS["refused_user"] += 1
            _said_once("multi", "OFF: this anchor arena is not provably single-user (host_is_detached=%s tp_world_size=%s pp_size=%s) -- growth needs the detached world of one or the front's event (R11), not built; a refused backup stays refused"
                       % (_detached_text(), getattr(tree, "tp_world_size", "?"), getattr(tree, "pp_size", "?")))
            return False
        old = int(arena.slots)
        want = min(int(arena.slots_max), old + step_slots(old))
        _book(arena, want)                       # the booking comes BEFORE the pages are touched
        if not begin(want):
            _book(arena, old)                    # review A6: nothing started, the booking goes back
            return False
        STATS["started"] = STATS.get("started", 0) + 1
        window_open("grow")
        n = int(STATS["started"])
        if n <= 16 or (n & (n - 1)) == 0:
            logger.info("%s start n=%d slots %d -> %d (max %d, +%.2f GiB) why=%s -- the new slots' pages are registered on a side thread (booked in the host ledger before the pages are touched); the arena is activated at the "
                        "drain that finds the registration finished, the refused backup is asked again then", MARK, n, old, want, int(arena.slots_max), (want - old) * int(arena.slot_bytes) / (1 << 30), why)
        return True
    except Exception as exc:  # noqa: BLE001 -- the refused backup stays refused, named
        logger.warning("%s raised %r (the arena stays as it was)", MARK, exc)
        return False


def _detached_text() -> str:
    try:
        from flliper.srt import formhp_detach as _fd

        return str(bool(_fd.host_is_detached()))
    except Exception:  # noqa: BLE001
        return "?"


def poll(tree: Any, pool: Optional[Any] = None) -> int:
    """Scheduler thread, once per drain pass (an event of the drain, no clock): a growth whose registration finished is committed (arena activated, pinned bits, ``arena_slots``) and the waiting anchor-only backups are asked again
    (the cap's secure-first generation moves); a shrink whose events completed is finished. Returns the number of finished steps. Never raises."""
    n = 0
    try:
        pool = _pool_of(tree, pool)
        if pool is None:
            return 0
        arena = getattr(pool, "arena", None)
        job = pool.__dict__.get("_grow_job")
        if job is not None and (int(job.get("done_slots", 0)) > int(job.get("committed", 0)) or job.get("done")):
            old = int(job["old"])
            before, new, finished, err = pool.grow_commit()
            n += 1
            if new > before:
                # slots whose pieces are all registered are active NOW (one by one while the side thread goes on): the waiting anchor-only backups are asked again at once
                STATS["slots_added"] += new - before
                gen = int(tree.__dict__.get("_cap_secure_gen", 0) or 0) + 1
                tree.__dict__["_cap_secure_gen"] = gen
                # the shrink check of the drain treats THIS generation as seen: a stage that was just grown is not given back before it was used
                tree.__dict__["_aag_shrink_gen"] = (tree.__dict__.get("_anchor_release_gen", 0), gen)
                drain = getattr(tree, "_pdflip_cap_drain", None)
                if callable(drain):
                    drain()
            if finished:
                window_close("activated" if not err else "failed")
                if err:
                    STATS["failed"] = STATS.get("failed", 0) + 1
                    logger.warning("%s growth from %d slots ended with %s: the finished slots stand (%d -> %d), the rest was given back", MARK, old, err, old, int(pool.arena_slots))
                if int(pool.arena_slots) > old:
                    STATS["grown"] += 1
                    k = int(STATS["grown"])
                    if k <= 16 or (k & (k - 1)) == 0:
                        logger.info("%s n=%d slots %d -> %d (max %d, %.2f GiB active) -- registered on the side thread piece by piece, each slot activated when its last piece was registered; the refused anchor-only backups were asked "
                                    "again at every activation", MARK, k, old, int(pool.arena_slots), int(arena.slots_max), int(pool.arena_slots) * int(arena.slot_bytes) / (1 << 30))
                if arena is not None and int(pool.arena_slots) != int(job["want"]):
                    _book(arena, int(pool.arena_slots))      # a growth that did not reach its target (error / diverged): the booking follows the real count (review A6)
        sj = pool.__dict__.get("_shrink_job")
        had_thread = bool(sj and sj.get("thread") is not None)
        res = pool.shrink_poll() if callable(getattr(pool, "shrink_poll", None)) else None
        sj2 = pool.__dict__.get("_shrink_job")
        if not had_thread and sj2 is not None and sj2.get("thread") is not None:
            window_open("shrink")       # the unregister + punch run on the side thread from here
        if res is not None:
            n += 1
            if _PASS["win"] is not None and _PASS["kind"] == "shrink":
                window_close(res[0])
            if res[0] == "shrunk":
                STATS["shrunk"] += 1
                STATS["slots_returned"] += res[1] - res[2]
                if arena is not None:
                    _book(arena, int(res[2]))
                logger.info("%s shrink slots %d -> %d (the last grown stage was free and the streams' events completed: unregistered, pages returned to tmpfs, booking released)", MARK, res[1], res[2])
            else:
                if arena is not None:
                    _book(arena, int(pool.arena_slots))
    except Exception as exc:  # noqa: BLE001
        logger.warning("%s poll raised %r", MARK, exc)
    return n


def maybe_shrink(tree: Any, pool: Optional[Any] = None) -> bool:
    """The EVENT 'an anchor was released' may let the last grown stage go back: only when every slot of it is free (arena.c decides). Starts the give-back; ``poll`` finishes it after the streams' events (review A5).
    True = started. Never raises."""
    try:
        pool = _pool_of(tree, pool)
        stages = getattr(pool, "_grow_stages", None) if pool is not None else None
        if not stages or not single_user(tree) or pool.__dict__.get("_shrink_job") or pool.__dict__.get("_grow_job"):
            return False
        arena = pool.arena
        lo = stages[-1][0]
        st = arena.stats() if callable(getattr(arena, "stats", None)) else None
        if st is not None and int(st.get("complete", 0)) + int(st.get("claimed", 0)) > lo - 1:
            return False                         # the live anchors still reach into the stage: nothing to ask C
        cc = getattr(tree, "cache_controller", None)
        streams = [getattr(cc, "load_stream", None), getattr(cc, "write_stream", None)]
        return bool(pool.shrink_begin(streams))
    except Exception as exc:  # noqa: BLE001
        logger.warning("%s shrink raised %r", MARK, exc)
        return False
