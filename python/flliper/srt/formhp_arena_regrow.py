# SPDX-License-Identifier: Apache-2.0
"""formhp-arenaregrow-1029: the host expert arena's way back after a prefill -- measured, named, and taken as far as the card
pays it.

Finding (formb183 / 183g / 183h / 183i / 183k, f49a81e1a, all PF_POOL=0):
* the give-back DOES regrow the arena (FORMHP-KVELASTIC shrink + fill after every prefill) -- down to the physical floor of an
  owed rest (near-OOM 400 + user reserve 640 MiB, formhp-ackroom-1028 OWED STEP): 183k "give 1264 MiB (was 1580)
  ... card free 1487 MiB pays 316", "give 1158 (was 1264) ... card free 1171 pays 106", then "keep 1158 ... card free 1065 MiB";
  183 the same down to "card free 1069 MiB" with 1812 MiB still owed;
* what keeps the arena below its boot rows (156 -> 148 / 143 / 135) is memory that is gone elsewhere, not free VRAM: live
  allocations after the first big prefill +485 MiB (183 06:06 -> 06:08, PDFLIP-VRAM-PEAK allocated 35722 -> 36207 MiB), +1663
  MiB by 06:16 (37385); 183k +777 (35474 -> 36251); plus the general cache the give-back's empty_cache cannot return ("general
  cache left" 0.5-1.1 GiB);
* the wächter's free-vram-5090 windows (2085-4377 MiB free for 10-61 s) fall (a) before any prefill, with the arena AT its boot
  rows (it cannot map more rows than it was born with: ``ArenaRows`` fields are ``rows_max`` rows) -- the plan corridor 1.0 GiB
  + the decode allocator-cache post 1.02 GiB once trimmed; (b) inside multi-pass prefills while the lent room waits for the pass
  end ("keep 4377 MiB for a 2880-row chunk: card free 4500 MiB ... waits for the pass end").

Here, per closed hand-back and every ``LINE_EVERY_S`` while a rest stays owed: FORMHP-ARENA-REGROW names slots now / boot, the
owed rest, the card's free bytes against the physical floor, the slots the card could still pay and -- when it pays none -- the
holders: live growth since the lend opened (torch allocated now minus at the lend) and the general cache left. When a rest stays
owed with no prefill for ``SETTLE_S``, ONE snapshot diff against the lend's baseline names the blocks born during the lend that
are still alive (FORMHP-ARENA-REGROW GROWTH, by first flliper frame / size / stream). The repayment itself is the chunk room's
give-back + owed step (immediate to the physical floor, no 1-GB gate: the corridor is a planning target).
"""
from __future__ import annotations

import logging
import os
import time
import weakref
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-ARENA-REGROW"
MIB = 1 << 20
#: a rest still owed is named at most this often (and on every closed hand-back)
LINE_EVERY_S = 15.0
#: no prefill for this long with a rest still owed: the lend's growth is named once (snapshot diff)
SETTLE_S = 10.0
#: the growth diff names this many sites
TOP = 12

_STATE: Dict[str, Any] = {"alloc0": None, "reserved0": None, "base": None, "t_lend": None, "t_prefill": None,
                          "line_t": -1e9, "growth_done": False, "lends": 0}


def on() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_ARENA_REGROW.get())
    except Exception:  # noqa: BLE001 -- env layer not up: the variable itself
        raw = str(os.environ.get("FLLIPER_FORMHP_ARENA_REGROW", "") or "").strip().lower()
        return not raw or raw not in ("0", "false", "off", "no")


def _torch():
    import torch

    return torch


def _segments(snapshot: Any) -> Sequence[Dict[str, Any]]:
    """formhp-holder2-1029: ``torch.cuda.memory_snapshot()`` is the LIST of segments (``torch.cuda.memory._snapshot()`` the dict
    with "segments") -- formb188 took the list, ``.get`` raised, the baseline stayed None and no GROWTH line was ever printed."""
    if isinstance(snapshot, dict):
        return snapshot.get("segments", ()) or ()
    return snapshot or ()


def _active_blocks(snapshot: Any) -> Dict[Tuple[int, int], Dict[str, Any]]:
    out: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for seg in _segments(snapshot):
        for b in seg.get("blocks", ()) or ():
            if b.get("state") == "active_allocated":
                d = dict(b)
                d["_stream"] = seg.get("stream")
                d["_pool"] = tuple(seg.get("segment_pool_id", (0, 0)) or (0, 0))
                out[(int(b.get("address", 0) or 0), int(b.get("size", 0) or 0))] = d
    return out


def note_lend(torch_mod: Any = None) -> None:
    """A chunk room grew from nothing lent (an idle card -> a lend). The boot's FIRST lend is the baseline -- torch allocated /
    reserved and the live blocks (address, size) -- for the growth the prefills leave behind. Never raises."""
    if not on():
        return
    try:
        t = torch_mod if torch_mod is not None else _torch()
        _STATE["lends"] = int(_STATE["lends"]) + 1
        if _STATE["alloc0"] is not None:
            return  # the FIRST lend of the boot is the baseline: the growth named is everything the prefills leave behind
        _STATE["alloc0"] = int(t.cuda.memory_allocated())
        _STATE["reserved0"] = int(t.cuda.memory_reserved())
        # one snapshot per boot (60-230 ms on the scheduler thread, formb183 "snapshot 234.7 ms"), never per lend
        _STATE["base"] = set(_active_blocks(t.cuda.memory_snapshot()).keys())
        _STATE["t_lend"] = time.monotonic()
        return
    except Exception as exc:  # noqa: BLE001 -- an instrument
        _STATE["base"] = None
        logger.warning("%s baseline not taken (no GROWTH lines this boot): %s: %s", MARK, type(exc).__name__, exc)


def note_prefill(now: Optional[float] = None) -> None:
    """A prefill decision with long work pending (the settle clock restarts)."""
    _STATE["t_prefill"] = time.monotonic() if now is None else float(now)


def slot_bytes(arena: Any, k: int, boot: int) -> int:
    """formhp-holder2-1029: the bytes ONE more slot per layer maps at ``k`` of ``boot`` slots -- the AVERAGE over the missing
    slots ``(mapped(boot) - mapped(k)) / (boot - k)``, not the top slot alone: the top slot shares granules already mapped
    (formb188 printed slot_mib=28 while FORMHP-KVELASTIC shrink 116 -> 148 mapped +3406 MiB = 106 MiB per slot, so
    ``payable_slots`` claimed 7 / 3 / 1 with the card at the physical floor). At the boot rows: the top slot's bytes."""
    try:
        k, boot = int(k), int(boot)
        if 0 <= k < boot:
            return max(0, int(arena.mapped(boot) - arena.mapped(k)) // (boot - k))
        return max(0, int(arena.mapped(boot) - arena.mapped(max(0, boot - 1))))
    except Exception:  # noqa: BLE001
        return 0


def regrowable_slots(free: int, floor: int, row_bytes_per_slot: int) -> int:
    """Slots (all layers one row each) the card's free bytes above the physical floor still pay."""
    if row_bytes_per_slot <= 0:
        return 0
    return max(0, (int(free) - int(floor)) // int(row_bytes_per_slot))


def note_owed(ex: Any, owed: int, free: int, floor: int, cache_left: Optional[int] = None, *, closed: bool = False,
              now: Optional[float] = None, torch_mod: Any = None, floor_why: Optional[str] = None) -> Optional[str]:
    """After a give-back (``closed`` = a hand-back just closed) with ``owed`` bytes still lent: FORMHP-ARENA-REGROW (slots,
    rest, card free vs floor, payable slots, holders). Returns the line (None = rate-limited / off)."""
    if not on():
        return None
    t_now = time.monotonic() if now is None else float(now)
    if not closed and t_now - float(_STATE["line_t"]) < LINE_EVERY_S:
        return None
    _STATE["line_t"] = t_now
    try:
        k = int(getattr(ex, "k", 0))
        boot = int(getattr(getattr(ex, "arena", None), "slots_boot", k) or k)
        per = slot_bytes(getattr(ex, "arena", None), k, boot)
        pay = min(regrowable_slots(free, floor, per), max(0, boot - k))
        live = None
        t = None
        try:
            t = torch_mod if torch_mod is not None else _torch()
            if _STATE["alloc0"] is not None:
                live = int(t.cuda.memory_allocated()) - int(_STATE["alloc0"])
        except Exception:  # noqa: BLE001
            live = None
        held = (f"live growth since the first lend {live / MIB:+.0f} MiB" if live is not None else "live growth unmeasured") + (
            f", general cache left {int(cache_left) / MIB:.0f} MiB" if cache_left is not None else "")
        verdict = (f"the card pays {pay} more slot(s) -- the owed step maps them" if pay > 0 else
                   "no free VRAM to regrow into (card free at the give-back's keep): the rest is held by " + held)
        why = floor_why or "near-OOM + user reserve"
        line = (f"{MARK} slots/layer={k} of boot {boot} owed={int(owed) / MIB:.0f} MiB card_free={int(free) / MIB:.0f} MiB "
                f"floor={int(floor) / MIB:.0f} MiB ({why}; the 1-GB corridor is a planning target) "
                f"payable_slots={pay} slot_mib={per / MIB:.0f} {'hand-back closed' if closed else 'still owed'} -- {verdict}")
        logger.info(line)
        tp = _STATE["t_prefill"]
        if (int(owed) > 0 and not _STATE["growth_done"] and _STATE["base"] is not None and t is not None
                and (tp is None or t_now - float(tp) >= SETTLE_S)):
            growth_lines(t)
        if int(owed) > 0 and (tp is None or t_now - float(tp) >= SETTLE_S):  # §26 (2a): who holds the cache the rest waits for
            maybe_pins(t_now, t)
        return line
    except Exception as exc:  # noqa: BLE001 -- an instrument never breaks the give-back
        logger.debug("%s line failed: %s", MARK, exc)
        return None


def _site(frames: Sequence[Dict[str, Any]]) -> str:
    try:
        from flliper.srt.formhp_owed_alloc import _site as s

        return s(frames)
    except Exception:  # noqa: BLE001
        return "<no stack>"


def growth_lines(torch_mod: Any = None, snapshot: Optional[Dict[str, Any]] = None) -> List[str]:
    """ONE snapshot diff against the lend's baseline: blocks born during the lend and still alive, by first flliper frame
    (stacks only where the allocation history recorded them), with size and stream. Logged as FORMHP-ARENA-REGROW GROWTH."""
    _STATE["growth_done"] = True
    try:
        if snapshot is None:
            t = torch_mod if torch_mod is not None else _torch()
            snapshot = t.cuda.memory_snapshot()
        base = _STATE["base"] or set()
        now = _active_blocks(snapshot)
        acc: Dict[Tuple[str, Any, Any], List[int]] = {}
        for key, b in now.items():
            if key in base:
                continue
            s = _site(b.get("frames", ()))
            a = acc.setdefault((s, b["_stream"], b["_pool"]), [0, 0])
            a[0] += int(b.get("size", 0) or 0)
            a[1] += 1
        rows = sorted(((s, st, pl, v[0], v[1]) for (s, st, pl), v in acc.items()), key=lambda r: -r[3])
        tot = sum(r[3] for r in rows)
        out = [f"{MARK} GROWTH live blocks born during the lend and still alive: {tot / MIB:.0f} MiB in "
               f"{sum(r[4] for r in rows)} block(s), top {min(TOP, len(rows))} by site follow"]
        for s, st, pl, n, c in rows[:TOP]:
            out.append(f"{MARK} GROWTH site={s} mib={n / MIB:.1f} blocks={c} stream={st} pool={pl}")
        for ln in out:
            logger.warning(ln)
        return out
    except Exception as exc:  # noqa: BLE001
        logger.warning("%s growth diff failed: %s: %s", MARK, type(exc).__name__, exc)
        return []


# -- §26 (2a) FORMHP-CACHE-PINS ---------------------------------------------------------------------------------------------
#: 230dk FORMHP-CHUNK-FIT STREAMS: other_free 1524 MiB = whole 406 + SPLIT 1118 (one stream 625 MiB free / 0 whole); the give-back's
#: empty_cache leaves "general cache left 1109 MiB": free bytes inside segments a LIVE block still holds -- no empty_cache returns them, on any
#: stream. Which blocks hold them is what (2b) must move. One census per PINS_EVERY_S while an owed rest is settled (no prefill for
#: SETTLE_S), on its own short-lived thread (memory_snapshot with frames is 5-200 ms -- never on the round path).
PINS_EVERY_S = 60.0
#: segments with less split-free than this are not listed
PINS_MIN_FREE_MIB = 16
PINS_TOP = 8
_PINS: Dict[str, Any] = {"t": -1e18, "busy": False, "runs": 0, "errors": 0}


def pins_on() -> bool:
    raw = str(os.environ.get("FLLIPER_FORMHP_CACHE_PINS", "") or "").strip().lower()
    return not raw or raw not in ("0", "false", "off", "no")


def pins_census(snapshot: Any, top: int = PINS_TOP, min_free: int = PINS_MIN_FREE_MIB * MIB) -> List[str]:
    """The census lines of one snapshot (pure): the default pool's segments that hold split-free bytes beside live blocks, the largest
    first, each with its live blocks' sites; the split-free summed by the site of each segment's largest live block (the holder); the
    whole-free (returnable by empty_cache) and the private pools' free bytes as context."""
    segs = []
    whole = 0
    priv: Dict[Any, List[int]] = {}
    for seg in _segments(snapshot):
        pool = tuple(seg.get("segment_pool_id", (0, 0)) or (0, 0))
        blocks = seg.get("blocks", ()) or ()
        free = sum(int(b.get("size", 0) or 0) for b in blocks if b.get("state") != "active_allocated")
        live = [b for b in blocks if b.get("state") == "active_allocated"]
        if pool != (0, 0):
            p = priv.setdefault(pool, [0, 0])
            p[0] += free
            p[1] += 1
            continue
        if not live:
            whole += free
            continue
        if free >= min_free:
            segs.append((free, seg, live))
    segs.sort(key=lambda r: -r[0])
    split = sum(r[0] for r in segs)
    by_site: Dict[str, List[int]] = {}
    out_seg: List[str] = []
    for free, seg, live in segs:
        big = max(live, key=lambda b: int(b.get("size", 0) or 0))
        holder = _site(big.get("frames", ()) or ()).replace(" ", "@")  # one token per site (key=value lines)
        h = by_site.setdefault(holder, [0, 0])
        h[0] += free
        h[1] += 1
        if len(out_seg) < top:
            sites: Dict[str, int] = {}
            for b in live:
                s = _site(b.get("frames", ()) or ()).replace(" ", "@")
                sites[s] = sites.get(s, 0) + int(b.get("size", 0) or 0)
            lst = ",".join(f"{s}:{n / MIB:.1f}" for s, n in sorted(sites.items(), key=lambda kv: -kv[1])[:4])
            out_seg.append(f"FORMHP-CACHE-PINS seg=0x{int(seg.get('address', 0) or 0):x} stream={seg.get('stream')} "
                           f"size_mib={int(seg.get('total_size', 0) or 0) / MIB:.0f} split_free_mib={free / MIB:.0f} live={len(live)} "
                           f"live_mib={sum(int(b.get('size', 0) or 0) for b in live) / MIB:.1f} holders={lst}")
    hold = ",".join(f"{s}:{v[0] / MIB:.0f}/{v[1]}" for s, v in sorted(by_site.items(), key=lambda kv: -kv[1][0])[:6]) or "-"
    pv = ",".join(f"{k}:{v[0] / MIB:.0f}/{v[1]}" for k, v in sorted(priv.items(), key=lambda kv: -kv[1][0])[:6]) or "-"
    head = (f"FORMHP-CACHE-PINS split_free_mib={split / MIB:.0f} in {len(segs)} segment(s) whole_free_mib={whole / MIB:.0f} "
            f"held_by(site:split_mib/segments)={hold} private_pools_free(pool:mib/segments)={pv} (§26 2a: free bytes inside default-pool "
            f"segments a live block still holds -- no empty_cache returns them; the holder = the segment's largest live block; whole_free "
            f"= what empty_cache returns; FLLIPER_FORMHP_CACHE_PINS)")
    return [head] + out_seg


def _pins_run(torch_mod: Any) -> None:
    try:
        t = torch_mod if torch_mod is not None else _torch()
        for ln in pins_census(t.cuda.memory_snapshot()):
            logger.info(ln)
        _PINS["runs"] += 1
    except Exception as exc:  # noqa: BLE001 -- an instrument
        _PINS["errors"] += 1
        logger.debug("%s pins census failed: %s", MARK, exc)
    finally:
        _PINS["busy"] = False


def maybe_pins(now: float, torch_mod: Any = None, *, sync: bool = False) -> bool:
    """Starts one census when due (``sync`` = on this thread: tests). True = started."""
    if not pins_on() or _PINS["busy"] or now - float(_PINS["t"]) < PINS_EVERY_S:
        return False
    _PINS["t"] = now
    _PINS["busy"] = True
    if sync:
        _pins_run(torch_mod)
        return True
    import threading

    try:
        threading.Thread(target=_pins_run, args=(torch_mod,), name="formhp-cache-pins", daemon=True).start()
    except Exception:  # noqa: BLE001 -- no thread: no census
        _PINS["busy"] = False
        return False
    return True


# -- formhp-holder2-1029 STAGE DROP ----------------------------------------------------------------------------------------
#: owners of a grow-only prefill stage, registered at construction (weak: never keeps one alive): PLE layers
#: (``_eager_prefetch_buffer``)
_STAGES: "weakref.WeakSet[Any]" = weakref.WeakSet()
#: drops at the give-back (count, MiB summed, buffers)
STAGE_DROP: Dict[str, float] = {"drops": 0, "mib": 0.0, "buffers": 0}


def register_stage_owner(owner: Any) -> None:
    try:
        _STAGES.add(owner)
    except TypeError:
        pass


def stage_drop_on() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_PF_STAGE_DROP.get())
    except Exception:  # noqa: BLE001 -- env layer not up: the variable itself
        raw = str(os.environ.get("FLLIPER_FORMHP_PF_STAGE_DROP", "") or "").strip().lower()
        return not raw or raw not in ("0", "false", "off", "no")


def _side_read_inflight() -> bool:
    """formhp-restore-1030 (port onto pdconc1b-ts-1029): a read forwards on the prefill side thread -- its PLE layers use these
    stages, so none is dropped (nor counted as payable) under it; the next give-back drops them. Side reads launch from the
    scheduler thread that runs the give-back, so none starts between this check and the drop."""
    try:
        from flliper.srt import formhp_pdconc_tsafe as _ts

        return bool(_ts.side_inflight())
    except Exception:  # noqa: BLE001 -- no pdconc module: no side thread
        return False


def stage_bytes() -> int:
    """Bytes :func:`drop_prefill_stages` would drop now (0 = off / none) -- the give-back's estimate counts them as payable,
    else an owed rest at the physical floor never reaches the sync + drop (it skips the empty_cache when nothing pays)."""
    if not stage_drop_on() or _side_read_inflight():
        return 0
    tot = 0
    for m in list(_STAGES):
        try:
            buf = getattr(m, "_eager_prefetch_buffer", None)
            if buf is not None and getattr(m, "_prefetch_state", None) is None:
                tot += int(buf.numel()) * int(buf.element_size())
        except Exception:  # noqa: BLE001
            continue
    return tot


def drop_prefill_stages(stream: Any = None) -> Tuple[float, int]:
    """formhp-handbackside-1105: with ``stream`` (the round's stream) the drop is EVENT-ORDERED instead of after a device sync: each buffer
    is ``record_stream``-ed on it before its reference goes -- the caching allocator reuses / releases the block only after the work queued
    on that stream until now (its consumers, which wait for the buffer's copy) has run; the side thread's ``empty_cache`` waits for those
    events (``synchronize_and_free_events``) before it hands the bytes to the driver.

    The room's give-back after the last long prefill, AFTER its device sync (no queued copy reads a stage): every registered
    PLE layer's eager prefetch buffer goes (grow-only, sized by the largest sequential prefill's lookup rows; the next prefill
    allocates it again) -- pdflip/sleep_staging.free_staging's PLE stage, at Form B's give-back instead of a sleep. A layer
    with a prefetch in flight (``_prefetch_state``) keeps its buffer. Returns (MiB dropped, buffers). Never raises."""
    if not stage_drop_on():
        return 0.0, 0
    if _side_read_inflight():
        STAGE_DROP["side_skips"] = STAGE_DROP.get("side_skips", 0) + 1
        return 0.0, 0
    tot = 0
    n = 0
    for m in list(_STAGES):
        try:
            if getattr(m, "_prefetch_state", None) is not None:
                continue
            buf = getattr(m, "_eager_prefetch_buffer", None)
            if buf is None:
                continue
            tot += int(buf.numel()) * int(buf.element_size())
            if stream is not None and getattr(buf, "is_cuda", False):
                buf.record_stream(stream)
            m._eager_prefetch_buffer = None
            n += 1
        except Exception as _gone:  # noqa: BLE001 -- one owner never stops the others
            from flliper.srt.distributed.device_communicators.barlink_abort_gate import note_poison

            note_poison("formhp_arena_regrow.drop_prefill_stages", _gone)
            continue
    if n:
        STAGE_DROP["drops"] += 1
        STAGE_DROP["mib"] += tot / MIB
        STAGE_DROP["buffers"] += n
    return tot / MIB, n


def reset_for_tests() -> None:
    _STATE.update({"alloc0": None, "reserved0": None, "base": None, "t_lend": None, "t_prefill": None, "line_t": -1e9,
                   "growth_done": False, "lends": 0})
    _PINS.update({"t": -1e18, "busy": False, "runs": 0, "errors": 0})
