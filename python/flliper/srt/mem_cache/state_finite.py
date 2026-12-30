"""K2B-1102 / formhp-l3finite-1102 (device form): a GDN/mamba state is checked for non-finite values ON THE DEVICE, on the
stream that copies it, right before the D2H -- the L2 slot carries the answer as a bit, and the L3 writers read only
that bit.

THE METAL (02.11.): 83 GDN states in the persistent L3 store held NaN (written inside a boot that produced
NaN); L3-CSUM computed its CRC over the poisoned bytes and every later boot restored them as valid (NaN from layer 4 on).
Strand 1's first form (/tmp/k1_finite_1102.diff) scanned each ~115 MB blob on the CPU in the writer thread; the
decision (02.11.): the reduction runs on the device, on the copy stream, per layer, result into pinned
memory, the slot carries a finite bit, writers read only the bit; the same reduction on load after the H2D.

THE FORM.
* ``check_before_d2h(pool, temporal, conv, slots, didx)`` -- called by ``ArenaMambaPoolHost.backup_from_device_all_layer``
  inside the write stream's context (inline ``start_writing`` and the S108 copier alike; with N2 staging the shim's
  staged copy is what is reduced, i.e. exactly the bytes persisted). Per layer l: the non-finite count of the rows the
  D2H reads (temporal + conv), one ``[L, n]`` int32 tensor, copied ``non_blocking`` into a pinned host buffer, then an
  event on the same stream. Transient device memory: one layer's rows (bool) at a time -- no slot, pool, cache or
  reserve row is added. The slots' bits are set UNKNOWN at issue.
* ``settle(pool)`` (any thread, host memory only): entries whose event completed write their bits -- FINITE, or
  NON-FINITE with the first bad layer and the count. Never waits (``query``), except ``settle(pool, wait=True)`` (the
  SIGTERM / flush drains).
* ``verdict(arena, slot)`` -> (1 finite | 0 non-finite | -1 unknown, first_bad_layer, bad_values): what the L3 writers
  (``HiCacheFile._l3_state_gate``: write-behind and claim-room sink) read. UNKNOWN = no device check on record in this
  process (a slot another process wrote, a pre-K2B build): the writer falls back to strand 1's host check, counted and
  named (``unverified``) -- never persisted unchecked.
* ``check_after_h2d(pool, temporal, conv, didx, slots)`` -- the load side, on the load stream after the H2D of a state
  into device rows: the same reduction; a NON-FINITE load is named (``L3-STATE-NONFINITE load-device``), its stem
  struck from the L3 index / evictor and its file moved aside only if inode and mtime still match what the fill read.
"""
from __future__ import annotations

from flliper.srt.formhp_capture_gate import gated_pin as _gated_pin, gated_pin_if as _gated_pin_if  # capgate-1103: capture-unsafe pinned alloc under the gate
import logging
import os
import threading
from collections import deque
from typing import Any, Optional, Tuple

logger = logging.getLogger(__name__)

UNKNOWN, NONFINITE, FINITE = -1, 0, 1
_REG: "dict[int, Any]" = {}          # id(arena) -> pool (the pool that owns the bits of that arena's slots)
_SAID = {"write": 0, "load": 0}
_lock = threading.Lock()             # entries list / bits arrays: issuer thread vs settling thread


def on() -> bool:
    return (os.environ.get("FLLIPER_FORMHP_L3_STATE_FINITE", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _bits(pool, n_slots: Optional[int] = None):
    """The pool's per-slot bit arrays, created on first use and GROWN to ``n_slots`` when a higher slot appears.

    230ad (26a8d4108): 8x ``L3-STATE-FINITE unverified`` on slots the device check HAD armed
    (``PDFLIP-PLE-SIDE write slots=[4]`` comes from the same branch right after it): ``ArenaMambaPoolHost.bind`` calls
    ``register`` before it sets ``self.arena`` / ``self.arena_slots``, so the arrays were sized 0 and every slot read
    UNKNOWN. The size now comes from the registered arena, and an array never stays shorter than a slot it is asked for."""
    import numpy as np

    st = pool.__dict__.get("_finite_state")
    want = int(n_slots or 0)
    if st is None:
        n = max(want, int(getattr(getattr(pool, "arena", None), "slots", 0) or getattr(pool, "arena_slots", 0) or 0))
        st = pool.__dict__["_finite_state"] = {
            "bit": np.full(n, UNKNOWN, dtype=np.int8), "first": np.full(n, -1, dtype=np.int16),
            "bad": np.zeros(n, dtype=np.int64), "pending": deque(), "loads": deque()}
    elif want > st["bit"].shape[0]:
        k = want - st["bit"].shape[0]
        st["bit"] = np.concatenate([st["bit"], np.full(k, UNKNOWN, dtype=np.int8)])
        st["first"] = np.concatenate([st["first"], np.full(k, -1, dtype=np.int16)])
        st["bad"] = np.concatenate([st["bad"], np.zeros(k, dtype=np.int64)])
    return st


def register(arena: Any, pool: Any) -> None:
    """``ArenaMambaPoolHost.bind``: the L3 writers find this pool's bits by the arena they read."""
    if arena is not None:
        _REG[id(arena)] = pool
        with _lock:   # review 38: every create / grow / write of the arrays under the one lock
            _bits(pool, int(getattr(arena, "slots", 0) or 0))   # sized by THIS arena (bind registers before self.arena is set)
            if not _SAID.get("ring_on"):
                _SAID["ring_on"] = 1
                logger.info("STATE-FINITE-RING ON ring_cap=%d inputs: ring=%d cols=%d layers=%d group_mib=%s env=%s/%s "
                            "(pairs reused per pool; BASE buffers keep capacity; ledger post state_finite_ring_gib)",
                            _RING_CAP_DEFAULT, _RING_CAP_DEFAULT, _RING_PLAN_COLS, _RING_PLAN_LAYERS,
                            os.environ.get(_GROUP_ENV, "") or str(_GROUP_MIB), _RING_ENV, _GROUP_ENV)


#: P0F (stallcatch, py-spy stall_214023: MainThread 6 s in ``_counts:90`` <- check_before_d2h <- the K15 anchor save of a
#: mamba eviction on the scheduler thread): the per-layer loop issued 6 device ops x 2 tensors x L layers per save. Layers are now
#: taken in groups whose gathered rows stay below FLLIPER_FORMHP_FINITE_GROUP_MIB (default 16, was 64) -- the same exact counts, ~L/group
#: times fewer launches, the same bounded transient. 0 = the per-layer loop as before.
_GROUP_ENV = "FLLIPER_FORMHP_FINITE_GROUP_MIB"
#: qwen-ruecknahme-1223: a group is on the card three times (:data:`_SCRATCH`), and the card keeps it cached on the write stream until the next empty_cache. With 64 MiB that was 184 MiB behind EVERY
#: request's end, in nobody's booking: 541 -> 361 and 557 -> 373 MiB free on the 5090 right behind two 72k prompts (start 9 of 23.12., read every 100 ms), the same step at
#: each of 90 ends. 16 MiB = eight groups a state instead of two, a few launches more on the write stream
_GROUP_MIB = 16
#: what one group holds at the same time, in quarters of its bytes: the gathered rows (4), isfinite's copy of them without the sign (4), its masks (two of a byte a value, their product and its inverse: 4)
_SCRATCH = 12

#: F1 v2 (anker-stall-3a-1104 review): the per-pool PAIR RING. ``_borrow_pair`` reuses a settled (buffer, event) pair whose
#: BASE buffer fits the counts (BEST FIT: the smallest fitting buffer); ``settle`` / ``settle_loads`` put the BASE pair back so
#: a wide check never shrinks the ring to the narrowest view (review SOLL F1-a). Host RAM is never refused by this: the cap
#: bounds only the freelist, never the pending checks; on a miss the old per-check allocation runs unchanged. Ring bytes are
#: booked once per pool in the host ledger (``formhp_plan.host_ram_ledger`` item ``state_finite_ring_gib``, class shmem).
_RING_ENV = "FLLIPER_FORMHP_FINITE_RING_CAP"
_RING_CAP_DEFAULT = 32
_RING_PLAN_COLS = 8
_RING_PLAN_LAYERS = 36
#: census for the ring's own effect line + the walk counter: armed checks, op groups, ring hits/misses (two int adds per check)
_OPS = {"checks": 0, "groups": 0, "hit": 0, "miss": 0}


def ring_host_gib(ring=None, cols=None, layers=None) -> float:
    """Planned bytes of ONE pool's pinned ring, GiB: ring x layers x cols x int32 (the plan shape; live buffers follow the
    real cnt shape and are at most this wide). Reporting only: host RAM warns, never refuses."""
    return int(ring or _RING_CAP_DEFAULT) * int(cols or _RING_PLAN_COLS) * int(layers or _RING_PLAN_LAYERS) * 4 / (1 << 30)


def _ring_cap() -> int:
    try:
        return max(1, int(os.environ.get(_RING_ENV, "") or _RING_CAP_DEFAULT))
    except ValueError:
        return _RING_CAP_DEFAULT


def _group_layers(temporal, conv, n: int) -> int:
    try:
        mib = float(os.environ.get(_GROUP_ENV, "") or _GROUP_MIB)
    except ValueError:
        mib = float(_GROUP_MIB)
    if mib <= 0:
        return 1
    L = int(temporal.shape[0])
    per_layer = n * (int(temporal[0:1].numel()) // max(1, int(temporal.shape[1])) * int(temporal.element_size())
                     + int(conv[0:1].numel()) // max(1, int(conv.shape[1])) * int(conv.element_size()))
    return max(1, min(L, int(mib * (1 << 20)) // max(1, per_layer)))


def _counts(temporal, conv, didx):
    """[L, n] int32 non-finite counts of rows ``didx`` per layer (temporal + conv), on the current stream."""
    import torch

    L = int(temporal.shape[0])
    n = int(didx.numel())
    out = torch.zeros((L, n), dtype=torch.int32, device=temporal.device)
    gl = _group_layers(temporal, conv, n) if L > 1 else 1
    _OPS["checks"] += 1
    _OPS["groups"] += (L + gl - 1) // gl
    if gl > 1:
        for a in range(0, L, gl):
            b = min(L, a + gl)
            t = temporal[a:b].index_select(1, didx).reshape(b - a, n, -1)
            out[a:b] += (~torch.isfinite(t)).sum(dim=2, dtype=torch.int32)
            del t
            c = conv[a:b].index_select(1, didx).reshape(b - a, n, -1)
            out[a:b] += (~torch.isfinite(c)).sum(dim=2, dtype=torch.int32)
            del c
        return out
    for l in range(L):
        t = temporal[l].index_select(0, didx).reshape(n, -1)
        out[l] += (~torch.isfinite(t)).sum(dim=1, dtype=torch.int32)
        del t
        c = conv[l].index_select(0, didx).reshape(n, -1)
        out[l] += (~torch.isfinite(c)).sum(dim=1, dtype=torch.int32)
        del c
    return out


def _event_factory():
    from flliper.srt.utils import get_device_module

    return get_device_module().Event


def _pinned_like(t):
    import torch

    try:
        return _gated_pin_if(t.device.type == "cuda", torch.empty, tuple(t.shape), dtype=t.dtype, what="state_finite._pinned_like")
    except RuntimeError:  # noqa: BLE001 - no pinning available: a plain host buffer (the copy is then synchronous)
        return torch.empty(tuple(t.shape), dtype=t.dtype)


def _borrow_pair(pool, cnt):
    """(host view, event, base) for ONE check: BEST FIT among the pool's settled pairs whose BASE fits ``cnt`` -- the base
    keeps its full width (review SOLL F1-a). Miss = fresh pair, exactly the old path."""
    n = int(cnt.numel())
    with _lock:
        st = _bits(pool)
        free = st.setdefault("free", [])
        best = -1
        for i, (buf, ev) in enumerate(free):
            if buf.dtype == cnt.dtype and int(buf.numel()) >= n and (best < 0 or int(buf.numel()) < int(free[best][0].numel())):
                best = i
        if best >= 0:
            buf, ev = free.pop(best)
            _OPS["hit"] += 1
            host = buf.reshape(-1)[:n].reshape(tuple(cnt.shape))
            return host, ev, buf
        _OPS["miss"] += 1
    host, ev = _pinned_like(cnt), _event_factory()()
    return host, ev, host.reshape(-1) if host.dim() > 1 else host


def _release_pair(st, base, ev) -> None:
    """Put a settled pair back on the ring as its BASE buffer (capacity never shrinks); over the cap the pair is dropped."""
    free = st.setdefault("free", [])
    if len(free) < _ring_cap() and base is not None and ev is not None:
        try:
            free.append((base.reshape(-1), ev))
        except Exception:  # noqa: BLE001 -- a view that will not flatten rides on with the entry, not on the ring
            pass


def _ring_stats_line() -> None:
    """The effect of the ring in one named line (review SOLL F1-b): hits vs misses of the pair reuse, rate-limited."""
    c = _OPS["hit"] + _OPS["miss"]
    if c and (c <= 16 or c % 64 == 0):
        logger.info("STATE-FINITE-RING checks=%d groups=%d hit=%d miss=%d cap=%d (pairs reused per pool; miss = fresh "
                    "pinned alloc as before)", _OPS["checks"], _OPS["groups"], _OPS["hit"], _OPS["miss"], _ring_cap())


_GUARD_ENV = "FLLIPER_FORMHP_STATE_FINITE_VRAM_GUARD"
#: the hard physical line (== formhp_vram_haus.NEAR_OOM_MIB): the optional check never takes the card below it
_NEAR_OOM_MIB = 400


def scratch_ok(free_bytes: int, need_bytes: int, floor_mib: int = _NEAR_OOM_MIB) -> bool:
    """formhp-roomoom-1110 (c) (7xc4d d15fc67a6: "L3-STATE-FINITE device check not armed (OutOfMemoryError ... Tried to allocate 60.00 MiB ... 27.75 MiB is free"; the
    next forward died of the same card): the device check is an OPTIONAL scratch (a gather slab of ``FLLIPER_FORMHP_STATE_FINITE_GROUP_MIB``); it arms only when the driver
    keeps the near-OOM floor beside it. Pure: free_bytes - need_bytes >= floor."""
    return int(free_bytes) - int(need_bytes) >= int(floor_mib) * (1 << 20)


def book_bytes() -> int:
    """What a check takes on the card beside its copy, for the card's books (``formhp_chunk_fit.side_transient_bytes``); 0 before the first one (the warm-up runs several). ONE check's, however
    many requests end together: one thread launches them, on one stream, and the allocator gives the next check the blocks of the one before."""
    return int(_OPS.get("slab", 0)) if on() else 0


def _vram_guard_ok(temporal, conv, didx) -> bool:
    """True = arm (the card keeps the floor beside the slab, or the guard is off / not a CUDA tensor / unreadable); False = do not arm: the bits stay UNKNOWN, the writer's host
    check decides (never unchecked). One ``mem_get_info`` per armed check (no sync)."""
    try:
        if str(os.environ.get(_GUARD_ENV, "1")).strip().lower() in ("0", "false", "off", "no"):
            return True
        if getattr(temporal.device, "type", "") != "cuda":
            return True
        import torch

        n = int(didx.numel())
        gl = _group_layers(temporal, conv, n) if int(temporal.shape[0]) > 1 else 1
        per_layer = n * (int(temporal[0:1].numel()) // max(1, int(temporal.shape[1])) * int(temporal.element_size())
                         + int(conv[0:1].numel()) // max(1, int(conv.shape[1])) * int(conv.element_size()))
        slab = int(gl) * int(per_layer) * _SCRATCH // 4   # the gathered rows and what isfinite makes of them (was: x2, a third short -- the check passed at 541 MiB and left 357)
        _OPS["slab"] = max(int(_OPS.get("slab", 0)), int(slab))
        free = int(torch.cuda.mem_get_info(temporal.device)[0])
        return scratch_ok(free, slab)
    except Exception:  # noqa: BLE001 -- unreadable: the check runs as before
        return True


def check_before_d2h(pool: Any, temporal, conv, slots, didx) -> bool:
    """Arm the device check for ``slots`` (arena slots of ``pool``) whose state rows ``didx`` the D2H issued next on
    the CURRENT stream reads. Returns True when armed. Never reads a device value on the calling thread."""
    if not on() or slots is None or didx is None or int(didx.numel()) == 0:
        return False
    if not _vram_guard_ok(temporal, conv, didx):
        _OPS["guard_skips"] = _OPS.get("guard_skips", 0) + 1
        return False   # formhp-roomoom-1110 (c): the card keeps no near-OOM floor beside the slab -- the bits stay UNKNOWN (host check)
    try:
        cnt = _counts(temporal, conv, didx)
        host, ev, base = _borrow_pair(pool, cnt)   # F1: settled pairs reused; fresh pairs only on first use / growth
        host.copy_(cnt, non_blocking=True)
        ev.record()
        sl = [int(s) for s in (slots.tolist() if hasattr(slots, "tolist") else slots)]   # host slots (CPU tensor)
        with _lock:
            st = _bits(pool, (max(sl) + 1) if sl else 0)
            for s in sl:
                if 0 <= s < st["bit"].shape[0]:
                    st["bit"][s] = UNKNOWN
            st["pending"].append((ev, host, sl, cnt, base))   # cnt + the BASE pair kept alive until the copy is done
        _ring_stats_line()
        return True
    except Exception as exc:  # noqa: BLE001 - the bits stay UNKNOWN: the writer's host check decides (never unchecked)
        logger.warning("L3-STATE-FINITE device check not armed (%s: %s): the writer checks these slots on the host",
                       type(exc).__name__, exc)
        return False


def settle(pool: Any, wait: bool = False) -> int:
    """Write the bits of every completed check of ``pool`` (host memory only unless ``wait``). Returns how many."""
    st = pool.__dict__.get("_finite_state")
    if not st or not st["pending"]:
        return 0
    n = 0
    with _lock:
        while st["pending"]:
            ev, host, sl, _cnt, base = st["pending"][0]
            if not ev.query():
                if not wait:
                    break
                ev.synchronize()
            st["pending"].popleft()
            per_slot = host.sum(dim=0).tolist()
            for j, s in enumerate(sl):
                if not (0 <= s < st["bit"].shape[0]):
                    continue
                bad = int(per_slot[j])
                st["bad"][s] = bad
                if bad == 0:
                    st["bit"][s] = FINITE
                    st["first"][s] = -1
                else:
                    col = host[:, j]
                    st["bit"][s] = NONFINITE
                    st["first"][s] = int((col > 0).nonzero()[0, 0])
            _release_pair(st, base, ev)   # F1: values READ -- the BASE pair rides back onto the ring
            n += 1
    return n


def verdict(arena: Any, slot: int) -> Tuple[int, int, int]:
    """(bit, first_bad_layer, bad_values) of an arena slot as the device check left it; (-1, -1, 0) if none."""
    pool = _REG.get(id(arena))
    if pool is None:
        return UNKNOWN, -1, 0
    settle(pool)
    st = pool.__dict__.get("_finite_state")
    s = int(slot)
    if not st or not (0 <= s < st["bit"].shape[0]):
        return UNKNOWN, -1, 0
    return int(st["bit"][s]), int(st["first"][s]), int(st["bad"][s])


def forget_slot(arena: Any, slot: int) -> None:
    """A slot freed / re-claimed for another key: its bit no longer describes its bytes."""
    pool = _REG.get(id(arena))
    if pool is None:
        return
    # review 38 (dangerous direction): a growth in check_before_d2h copies the arrays and swaps them in under _lock; an
    # UNKNOWN written into the OLD array in between would be lost and the re-claimed slot keep its old FINITE bit
    with _lock:
        st = pool.__dict__.get("_finite_state")
        if st is not None and 0 <= int(slot) < st["bit"].shape[0]:
            st["bit"][int(slot)] = UNKNOWN


def check_after_h2d(pool: Any, temporal, conv, didx, slots) -> bool:
    """The load side: arm the same reduction over the device rows ``didx`` just filled from arena ``slots`` by the H2D
    on the CURRENT (load) stream. ``settle_loads`` names a non-finite load and strikes its stem."""
    if not on() or didx is None or int(didx.numel()) == 0:
        return False
    if not _vram_guard_ok(temporal, conv, didx):
        _OPS["guard_skips"] = _OPS.get("guard_skips", 0) + 1
        return False
    try:
        cnt = _counts(temporal, conv, didx)
        host, ev, base = _borrow_pair(pool, cnt)   # F1: same ring as the write side
        host.copy_(cnt, non_blocking=True)
        ev.record()
        sl = [int(s) for s in (slots.tolist() if hasattr(slots, "tolist") else slots)]
        with _lock:
            _bits(pool)["loads"].append((ev, host, sl, cnt, base))
        _ring_stats_line()
        return True
    except Exception as exc:  # noqa: BLE001 - the host check of the L3 fill stays the gate
        logger.warning("L3-STATE-FINITE load check not armed (%s: %s)", type(exc).__name__, exc)
        return False


def settle_loads(pool: Any, backend: Any = None, wait: bool = False) -> list:
    """Completed load checks: every NON-FINITE one is named, its stem struck from the L3 index and evictor, and its file
    moved aside (``.nonfinite706``) only when inode and mtime still match the fill's record (``backend._l3_fill_stat``)
    -- a file rewritten since is never moved. Returns the stems struck."""
    st = pool.__dict__.get("_finite_state")
    if not st or not st["loads"]:
        return []
    struck = []
    arena = getattr(pool, "arena", None)
    with _lock:
        done = []
        while st["loads"]:
            ev, host, sl, _cnt, base = st["loads"][0]
            if not ev.query():
                if not wait:
                    break
                ev.synchronize()
            done.append(st["loads"].popleft())
    for _ev, host, sl, _cnt, _base in done:
        per_slot = host.sum(dim=0).tolist()
        for j, s in enumerate(sl):
            if int(per_slot[j]) == 0:
                continue
            first = int((host[:, j] > 0).nonzero()[0, 0])
            stem = arena.slot_stem(int(s)) if arena is not None and hasattr(arena, "slot_stem") else None
            moved = _strike(backend, stem) if stem else False
            _SAID["load"] += 1
            if _SAID["load"] <= 32 or _SAID["load"] % 256 == 0:
                logger.error("L3-STATE-NONFINITE load-device n=%d slot=%d stem=%s first_bad_layer=%d bad_values=%d "
                             "struck=%s moved_aside=%s (the device check after the H2D found a non-finite state)",
                             _SAID["load"], int(s), str(stem)[:48], first, int(per_slot[j]), bool(stem), moved)
            if stem:
                struck.append(stem)
            forget_slot(arena, int(s))
    with _lock:   # F1: values read above -- under the borrow lock the BASE pairs return to the ring
        for _ev, _host, _sl, _cnt, base in done:
            _release_pair(st, base, _ev)
    return struck


def _strike(backend: Any, stem: str) -> bool:
    if backend is None:
        return False
    moved = False
    try:
        from flliper.srt.mem_cache.hicache_storage import L3_CSUM_SUFFIX, L3_STATE_BAD_SUFFIX

        path = backend._sharded_path(stem) if hasattr(backend, "_sharded_path") else None
        rec = (getattr(backend, "_l3_fill_stat", None) or {}).get(stem)
        if path and rec is not None and os.path.exists(path):
            s = os.stat(path)
            if (int(s.st_ino), int(s.st_mtime_ns)) == tuple(rec):   # the very file the fill read, never a newer one
                os.replace(path, path + L3_STATE_BAD_SUFFIX)
                if os.path.exists(path + L3_CSUM_SUFFIX):
                    os.replace(path + L3_CSUM_SUFFIX, path + L3_STATE_BAD_SUFFIX + L3_CSUM_SUFFIX)
                moved = True
        ev = getattr(backend, "_evictor", None)
        idx = getattr(ev, "l3_index", None)
        if idx is not None:
            idx.remove([stem])
        fg = getattr(ev, "forget", None)
        if callable(fg):
            fg([stem])
    except Exception:  # noqa: BLE001 - the strike is best effort; the miss stands
        pass
    return moved
