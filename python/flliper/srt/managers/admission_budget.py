"""ADMISSION BUDGET -- the stable, public reading of "the adder's budget for request X" (formhp-admission-giants-1107).

WHY THIS MODULE EXISTS (boot 230v7d, D log ``boot_weg2_dkrnfnvfp4bbar1sw311071643_36c5913ee9_1107_164333.D.log``, rids a7a852a0 /
1df59d86, 761481-token contexts, pool 1048576 rows). ``PrefillAdder.add_one_req`` has TWO lifetime gates against ``rem_total_tokens``
(allocator free + the tree's evictable rows - the running requests' decode reserve):

  * ``lifetime``        -- BEFORE ``with self._lock_node(req.last_node)``;
  * ``lifetime_locked`` -- after it.

The lock protects the request's own matched device prefix, so those rows leave the evictable count (``FullComponent.
acquire_component_lock``: ``component_evictable_size_ -= len(value)``). The first gate read the count WITH the prefix still counted
as room, while the price (``extend + max_new + page``) never contains the prefix: the first gate was too generous by exactly the
request's own unlocked prefix. Measured on the metal: ``lifetime_locked budget=392016.7`` against ``parts rem_total=601616.7``
(difference 209600 = ``prefix=209600``); ``budget=397224.8`` against ``rem_total=594280.8`` (difference 197056 = ``prefix=197056``).
A request the budget could never carry therefore passed the first gate, took the expensive way (chunk room lent / grown by the
room gate, load-back eviction, the lock) and was refused at the second -- ``lifetime_locked`` entsteht NACH dem Room-Grow.

THE FIX lives in ``schedule_policy.add_one_req`` (the first gate subtracts :func:`own_lock_rows`); THE INTERFACE below is what the room
gate (``formhp_room_gate``) and any other pre-admission reader must use, so that they agree with the adder to the row:

  * :func:`own_lock_rows`  -- rows the admission lock of ``node`` takes out of the evictable count (read-only peek);
  * :func:`budget_for_req` -- the budget the adder's lifetime gate holds ``req``'s price against (pre-lock reading by default);
  * :func:`rem_total_tokens` -- the adder's ``rem_total_tokens`` for an adder, the same reading estimated from the scheduler otherwise;
  * :func:`pool_rows`      -- the KV rows of the pool (what a request can at most hold when it runs alone);
  * :func:`footprint_rows` -- ``(context rows, + decode reserve)`` of a request: its whole device footprint at its end.

SIGNATURES ARE STABLE (the grow-lane seat reads them): ``budget_for_req(src, req, *, locked=False) -> Optional[float]``,
``rem_total_tokens(src) -> Optional[float]``, ``own_lock_rows(tree, node) -> int``. ``src`` = a ``PrefillAdder`` (has ``rem_total_tokens``)
or the scheduler. Every function returns None / 0 instead of raising (an instrument never stops the admission).
"""
from __future__ import annotations

import os
from typing import Any, Optional, Tuple

ENV_OWN_LOCK = "FLLIPER_ADMIT_OWNLOCK"
_OFF = ("0", "off", "false", "no")


def own_lock_enabled(env=None) -> bool:
    """The first lifetime gate subtracts the request's own lock rows (default ON; ``0`` = the old, too generous reading)."""
    e = os.environ if env is None else env
    return str(e.get(ENV_OWN_LOCK, "1") or "1").strip().lower() not in _OFF


def own_lock_rows(tree: Any, node: Any) -> int:
    """Rows ``tree.inc_lock_ref(node)`` would move from evictable to protected (the device-on, still unlocked path of ``node``).
    Read-only. 0 for a tree without the peek (radix / chunk cache), the root, or any failure."""
    try:
        if node is None:
            return 0
        comps = getattr(tree, "components", None)
        if not comps:
            return _room_gate_drop(tree, node)   # not the unified tree (the (hi-)mamba radix tree): the room gate's walk, if it has one
        from flliper.srt.mem_cache.unified_cache_components import ComponentType

        base = comps.get(ComponentType.FULL) if hasattr(comps, "get") else None
        if base is None:
            from flliper.srt.mem_cache.unified_radix_cache import BASE_COMPONENT_TYPE

            base = comps[BASE_COMPONENT_TYPE]
        peek = getattr(base, "peek_lock_delta", None)
        if peek is None:
            return 0
        v = peek(node)
        if isinstance(v, bool) or not isinstance(v, int):
            return 0   # a duck-typed tree (a mock answers with a mock): no reading, the old gate
        return max(0, v)
    except Exception:  # noqa: BLE001 -- no peek: the old reading
        return 0


def _room_gate_drop(tree: Any, node: Any) -> int:
    """``formhp_room_gate.own_lock_drop`` (formhp-dstall-1107, covers the (hi-)mamba radix tree too) when that module has it -- the
    one walk for the trees whose lock the unified-tree peek does not know. 0 otherwise. Never double-counted: this is the ONLY reading
    of the own lock for such a tree, :func:`own_lock_rows` returns either the peek or this, not both."""
    try:
        from flliper.srt import formhp_room_gate as RG

        fn = getattr(RG, "own_lock_drop", None)
        if fn is None:
            return 0
        v = fn(type("_S", (), {"tree_cache": tree})(), type("_R", (), {"last_node": node})())
        return max(0, int(v)) if isinstance(v, int) and not isinstance(v, bool) else 0
    except Exception:  # noqa: BLE001
        return 0


def _tree_of(src: Any) -> Any:
    return getattr(src, "tree_cache", None)


def pool_rows(src: Any) -> Optional[int]:
    """KV rows of the pool: the allocator's ``size``; else free + evictable + protected of the tree. None = unreadable."""
    try:
        alloc = getattr(src, "token_to_kv_pool_allocator", None)
        size = int(getattr(alloc, "size", 0) or 0)
        if size > 0:
            return size
        tree = _tree_of(src)
        total = int(alloc.available_size()) + int(tree.evictable_size())
        prot = getattr(tree, "protected_size", None)
        return total + (int(prot()) if callable(prot) else 0)
    except Exception:  # noqa: BLE001
        return None


def rem_total_tokens(src: Any) -> Optional[float]:
    """The adder's ``rem_total_tokens`` (``src`` is an adder), or -- for the scheduler, before an adder exists -- the same quantity
    estimated toward ADMIT (allocator free + the tree's evictable rows - the running requests' decode reserve:
    ``formhp_room_gate.kv_budget``)."""
    try:
        if hasattr(src, "rem_total_tokens"):
            return float(src.rem_total_tokens)
    except Exception:  # noqa: BLE001 -- fall through to the estimate
        pass
    try:
        from flliper.srt import formhp_room_gate as RG

        v, _gap = RG.kv_budget(src)
        return None if v is None else float(v)
    except Exception:  # noqa: BLE001
        return None


def budget_for_req(src: Any, req: Any, *, locked: bool = False) -> Optional[float]:
    """The budget ``add_one_req``'s lifetime gate holds ``req``'s price against. ``locked=False`` (default) = the pre-lock reading,
    i.e. :func:`rem_total_tokens` minus the rows the request's own lock will take (the number the ``lifetime`` gate compares since
    this module; before it the gate compared against the bare ``rem_total_tokens``). ``locked=True`` = the reading after the lock
    (``lifetime_locked``: the bare ``rem_total_tokens`` -- the lock is already in it). None = unreadable."""
    base = rem_total_tokens(src)
    if base is None:
        return None
    if locked or not own_lock_enabled():
        return base
    return base - own_lock_rows(_tree_of(src), getattr(req, "last_node", None))


def footprint_rows(req: Any, clip: Optional[int] = None) -> Tuple[int, int]:
    """``(context rows, context rows + remaining decode reserve)`` of ``req``: what it holds on the device when it ends. The context
    is ``full_untruncated_fill_ids`` (a waiting request, host hit included) else ``origin_input_ids + output_ids``; the reserve is
    ``min(max_new - out, CLIP)`` as the adder prices it."""
    try:
        from flliper.srt.pdflip.d_seat_vram import _clip_max_new, _req_max_new

        fill = getattr(req, "full_untruncated_fill_ids", None)
        n = len(fill) if fill is not None else (len(getattr(req, "origin_input_ids", None) or ())
                                                + len(getattr(req, "output_ids", None) or ()))
        c = _clip_max_new() if clip is None else int(clip)
        return int(n), int(n) + int(_req_max_new(req, c))
    except Exception:  # noqa: BLE001
        return 0, 0
