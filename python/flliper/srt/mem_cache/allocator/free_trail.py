# SPDX-License-Identifier: Apache-2.0
"""KV-FREE-TRAIL: which free() put a slot id into the allocator's free lists twice.

(a9024c2749, the base without the lend): EVERY idle pass of the invariant checker disagreed (``IDLE-POOL-CENSUS
... enumerated=33 of 4925 disagreeing pass(es) in 13671 idle pass(es) [agreed=8746]``, 70-144 ms a census on the scheduler thread): the O(1) ledger
read a SURPLUS -- ``len(free_pages) + len(release_pages)`` above the union the census counts, i.e. ids sitting in the free lists TWICE (a double
free: the next two allocations can hand the same K/V slot to two requests). The first disagreeing pass followed the finish of ONE request
(``annahme-6f237add3cdc422d``: an L3D restore of 52 709 rows, a branch at 59 968, PATH-CAP-TAKE shared=dev, REPREFILL lost=6683) -- which free path
returned a slot that was free already is not in the log.

The trail keeps the last ``FLLIPER_KV_FREE_TRAIL`` (default 256, 0 = off) free() calls of the token allocator: the freed index tensor (a reference,
no copy, no sync) and a short Python stack. ``diagnose(alloc)`` -- called by the idle check when its O(1) ledger disagrees -- finds the duplicated
ids (one torch.unique over the free lists: only then, never on the hot path) and names every trail entry that freed one of them, its stack and age.
The second entry of an id is the double free; an id with ONE entry entered the lists a second time by a path that is not free() (named too).

nemochonk-1222 (9daa13d28b ``PDFLIP-POOL-LEAK overshoot_pages=+52709 ... census=enumerated:1797959``, the union = the sum): the surplus
was NOT ids twice in the lists but 52709 rows the TREE holds sitting in the free list too (the L3D restore's insert without prev_prefix_len,
fixed in formhp_l3d). ``diagnose(alloc, tree=...)`` finds that population as well -- the tree's live rows against the free lists -- names the
free() calls that returned them and takes them out of the free lists (the tree keeps them).

experts-1225: the paged allocator has the trail, too (it keeps the page ids of a call, a tensor of its own: the caller's may be a view of a row another request has by now), and the tree's rows are held
against its lists by their pages. Where there is no trail the line claims nothing: it used to say that no free() had brought a page there.
"""

from __future__ import annotations

import collections
import logging
import os
import sys
import time
from typing import Any, Deque, List, Optional, Tuple

from flliper.srt.mem_cache.home_stream import FRAME

logger = logging.getLogger(__name__)

MARK = "KV-FREE-TRAIL"
ENV = "FLLIPER_KV_FREE_TRAIL"
_SAID = {"n": 0}


def trail_len(env=None) -> int:
    src = os.environ if env is None else env
    try:
        return max(0, int(str(src.get(ENV, "256") or "256").strip()))
    except ValueError:
        return 256


#: the frames kept per free() call (the innermost above the allocator)
DEPTH = 12


class FreeTrail:
    def __init__(self, maxlen: int = 256):
        self.entries: Deque[Tuple[Any, Tuple[Tuple[str, int, str], ...], float, int]] = collections.deque(maxlen=max(1, int(maxlen)))
        self.n = 0

    def note(self, free_index: Any) -> None:
        """One free() call: the index tensor (by reference) and the stack above the allocator -- raw (file, line, function) of the
        DEPTH innermost frames, outermost first. Cheap: no device work, no sync, no source line and no os.stat
        (CPython at depth ~27: traceback.extract_stack(limit=18) 26 us a call -- linecache's checkcache stats each file and reads the
        lines --, this frame walk 2.2 us); the formatting happens in :meth:`find`, at a disagreement only."""
        self.n += 1
        try:
            f = sys._getframe(2)                    # 0 = note, 1 = the allocator's free(): the walk starts at free()'s caller
            raw = []
            while f is not None and len(raw) < DEPTH:
                co = f.f_code
                if co is not FRAME:                 # (home_stream's own, between free() and who called it)
                    raw.append((co.co_filename, f.f_lineno, co.co_name))
                f = f.f_back
            frames = tuple(reversed(raw))
        except Exception:  # noqa: BLE001
            frames = ()
        self.entries.append((free_index, frames, time.monotonic(), self.n))

    def find(self, dup_ids: Any) -> List[Tuple[int, float, List[str], int]]:
        """The trail entries that freed any of ``dup_ids``: (call number, age s, stack as "file:line function", outermost first, how many
        of the ids). Device work and the formatting here only."""
        import torch

        out = []
        now = time.monotonic()
        for idx, frames, t, n in self.entries:
            try:
                hit = int(torch.isin(idx.to(dup_ids.device), dup_ids).sum())
            except Exception:  # noqa: BLE001
                continue
            if hit:
                out.append((n, now - t, [f"{os.path.basename(fn)}:{ln} {nm}" for fn, ln, nm in frames], hit))
        return out


def attach(alloc: Any) -> Optional[FreeTrail]:
    """The trail on ``alloc`` (``_free_trail``), once; None when switched off."""
    n = trail_len()
    if n <= 0 or alloc is None:
        return None
    tr = getattr(alloc, "_free_trail", None)
    if tr is None:
        tr = FreeTrail(n)
        try:
            alloc._free_trail = tr
        except Exception:  # noqa: BLE001
            return None
        logger.info("%s ON: the last %d free() calls of the K/V's free lists are on record (pages of %d token(s)); an id that stands there twice is named with both of them", MARK, n,
                    int(getattr(alloc, "page_size", 1) or 1))
    return tr


def duplicated_ids(alloc: Any) -> Any:
    """The ids the free lists hold more than once (a tensor, possibly empty)."""
    import torch

    parts = [t for t in (getattr(alloc, "free_pages", None), getattr(alloc, "release_pages", None)) if t is not None and t.numel()]
    if not parts:
        return torch.empty((0,), dtype=torch.int64)
    ids = torch.cat(parts)
    u, c = torch.unique(ids, return_counts=True)
    return u[c > 1]


def dedup(alloc: Any, dup: Any) -> int:
    """Every id of ``dup`` out of both free lists, then once back into ``free_pages``. -> the entries removed (the surplus). Only at idle: the
    idle check calls it, nothing allocates meanwhile."""
    import torch

    removed = 0
    fp = getattr(alloc, "free_pages", None)
    rp = getattr(alloc, "release_pages", None)
    d = dup.to(fp.device) if fp is not None else dup
    n0 = (int(fp.numel()) if fp is not None else 0) + (int(rp.numel()) if rp is not None else 0)
    if fp is not None and fp.numel():
        fp = fp[~torch.isin(fp, d)]
    if rp is not None and rp.numel():
        alloc.release_pages = rp[~torch.isin(rp, d.to(rp.device))]
    alloc.free_pages = torch.cat((fp, d.to(fp.dtype))) if fp is not None else d
    n1 = int(alloc.free_pages.numel()) + (int(alloc.release_pages.numel()) if getattr(alloc, "release_pages", None) is not None else 0)
    removed = n0 - n1
    return removed


def tree_rows(tree: Any) -> Any:
    """Every K/V row a live (not evicted) node of ``tree`` holds -- its FULL component's value (a plain radix node: ``value``); None without a
    tree. A walk over the nodes and one cat: only at a disagreement, never on the hot path."""
    import torch

    root = getattr(tree, "root_node", None)
    if root is None:
        return None
    try:
        from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType

        full = ComponentType.FULL
    except Exception:  # noqa: BLE001
        full = None
    out = []
    stack = [root]
    while stack:
        node = stack.pop()
        for ch in list(getattr(node, "children", {}).values()):
            stack.append(ch)
            if getattr(ch, "evicted", False):
                continue
            cd = getattr(ch, "component_data", None)
            v = None
            if cd is not None and full is not None:
                try:
                    v = cd[full].value
                except Exception:  # noqa: BLE001
                    v = None
            elif cd is None:
                v = getattr(ch, "value", None)
            if v is not None and hasattr(v, "numel") and v.numel():
                out.append(v.reshape(-1).to(torch.int64))
    if not out:
        return torch.empty((0,), dtype=torch.int64)
    dev = out[0].device
    return torch.cat([x.to(dev) for x in out])


def tree_ids(alloc: Any, tree: Any) -> Any:
    """What the tree's nodes hold, in the unit of the allocator's lists: rows, or the ids of its pages (a node holds whole ones: the
    page of every row that begins one). An id once for every node that has it; None without a tree."""
    held = None if tree is None else tree_rows(tree)
    ps = int(getattr(alloc, "page_size", 1) or 1)
    return held if held is None or ps == 1 else held[held % ps == 0] // ps


def tree_twice(alloc: Any, tree: Any) -> Any:
    """The ids two nodes of the tree hold (unique): one of them was written over by the other's owner. A list is not wrong any more by
    then -- both have taken it from there -- and which node reads its own K/V nobody can say."""
    import torch

    held = tree_ids(alloc, tree)
    if held is None or not held.numel():
        return torch.empty((0,), dtype=torch.int64)
    u, c = torch.unique(held, return_counts=True)
    return u[c > 1]


def tree_owned_free(alloc: Any, tree: Any) -> Any:
    """The ids the tree holds that sit in the free lists too (unique): rows, or the pages of a paged allocator (its lists hold pages, the tree rows; a node holds whole pages). Empty without a tree."""
    import torch

    empty = torch.empty((0,), dtype=torch.int64)
    if tree is None:
        return empty
    held = tree_rows(tree)
    if held is None or not held.numel():
        return empty
    page = int(getattr(alloc, "page_size", 1) or 1)
    if page > 1:
        held = torch.unique(held // page)
    parts = [t for t in (getattr(alloc, "free_pages", None), getattr(alloc, "release_pages", None)) if t is not None and t.numel()]
    if not parts:
        return empty
    free = torch.cat([p.to(held.device) for p in parts])
    return torch.unique(held[torch.isin(held, free)])


def take_out(alloc: Any, ids: Any) -> int:
    """Every entry of ``ids`` out of both free lists -- their owner keeps them. -> the entries removed. Only at idle (the idle check)."""
    import torch

    n = 0
    for name in ("free_pages", "release_pages"):
        t = getattr(alloc, name, None)
        if t is None or not t.numel():
            continue
        keep = ~torch.isin(t, ids.to(t.device))
        n += int(t.numel()) - int(keep.sum())
        setattr(alloc, name, t[keep])
    from flliper.srt.mem_cache.allocator.base import note_drawn

    note_drawn(alloc, ids)
    return n


def _calls(tr: Any, ids: Any) -> Tuple[List[Tuple[int, float, List[str], int]], List[str]]:
    hits = tr.find(ids) if tr is not None else []
    return hits, [f" | call #{n} {age:.1f} s ago freed {hit} of them: " + " <- ".join(reversed(frames[-8:])) for n, age, frames, hit in hits[-4:]]


def diagnose(alloc: Any, max_lines: int = 3, tree: Any = None) -> Optional[str]:
    """When the idle ledger disagrees: the rows owned twice and the free() calls that put them there -- ids the free lists hold TWICE, ids two
    nodes of the tree hold (qwen-1225: an id that stood twice in a list and was handed out twice since) and (``tree`` given) ids the TREE holds that sit in the free lists too (nemochonk-1222: the L3D restore's insert put the card's own 52709 rows
    there -- census=enumerated = the sum, so no duplicate in the lists, the 52709 owned by the tree AND free). One line per kind, the first
    ``max_lines`` findings of the process (a repeated disagreement is the same defect); every finding is repaired, named: a tree row leaves
    the free lists (the tree keeps it -- a later allocation would overwrite its cached K/V), a duplicated id stays free once. -> the line(s)
    or None."""
    try:
        both = tree_owned_free(alloc, tree)
        nb = int(both.numel())
        removed_t = take_out(alloc, both) if nb else 0       # first: every free entry of a tree row goes (a twice-listed one too)
        dup = duplicated_ids(alloc)
        nd = int(dup.numel())
        two = tree_twice(alloc, tree)
        nt = int(two.numel())
        if nb == 0 and nd == 0 and nt == 0:
            return None
        from flliper.srt import formhp_pool_rebuild as _rebuild   # qwen-1224: whoever wrote through the second entry is not in any list -- nobody new gets a place until everything is made anew

        _rebuild.lost(f"{nd} number(s) twice on the K/V free list, {nb} of the tree's on it, {nt} in two of its nodes (first {[int(x) for x in (dup if nd else both if nb else two)[:4].tolist()]})")
        # The damage limited at once -- every duplicated id stays free exactly ONCE (no owner holds it, the lists only
        # hold it twice), so no slot goes to two requests until the cause is fixed. Named; the WARNING below stays.
        removed_d = dedup(alloc, dup) if nd else 0
        if _SAID["n"] >= max_lines:                    # the lines are bounded, the damage limit is not: a later finding is repaired, counted
            _SAID["quiet"] = _SAID.get("quiet", 0) + 1
            if _SAID["quiet"] in (1, 10, 100) or _SAID["quiet"] % 1000 == 0:
                logger.warning("%s %d more finding(s) after the first %d lines: this one took %d entr(y/ies) of %d tree-held row(s) %s out of "
                               "the free lists and removed %d duplicate entr(y/ies) of %d id(s) %s", MARK, _SAID["quiet"], max_lines,
                               removed_t, nb, [int(x) for x in both[:8].tolist()], removed_d, nd, [int(x) for x in dup[:8].tolist()])
            return None
        _SAID["n"] += 1
        tr = getattr(alloc, "_free_trail", None)
        n_tr = len(tr.entries) if tr is not None else 0
        lines = []
        kind = "row" if int(getattr(alloc, "page_size", 1) or 1) == 1 else "page"
        if nb:
            hits, calls = _calls(tr, both)
            parts = [f"{MARK} {nb} {kind} id(s) the TREE holds sit in the free lists too (first {[int(x) for x in both[:8].tolist()]}); "
                     f"the trail's free() calls that returned them ({len(hits)} of the last {n_tr}):"] + calls
            if not hits:
                parts.append(" | no free() call of the trail holds them: they came by a path that is not free() or before the trail's window")
            parts.append(f" | REMOVED {removed_t} entr(y/ies) of them from the free lists (the tree keeps its {nb} {kind}(s))")
            lines.append("".join(parts))
        if nd:
            hits, calls = _calls(tr, dup)
            parts = [f"{MARK} {nd} slot id(s) sit in the free lists TWICE (first {[int(x) for x in dup[:8].tolist()]}); the trail's free() "
                     f"calls that returned them ({len(hits)} of the last {n_tr}):"] + calls
            if not n_tr:
                parts.append(" | no free() call is on record here: who gave them back is not known")
            elif len(hits) < 2:
                parts.append(" | fewer than two free() calls hold them: the second entry came by a path that is not free() (a list written directly)")
            parts.append(f" | REMOVED {removed_d} duplicate entr(y/ies) from the free lists (each of the {nd} id(s) stays free once)")
            lines.append("".join(parts))
        if nt:
            lines.append(f"{MARK} {nt} id(s) in TWO nodes of the tree (first {[int(x) for x in two[:8].tolist()]}): handed out twice, one node's K/V was written over by the other's owner, and which one's "
                         "the lists do not say -- only a tree made anew mends that (FORMHP-POOL-REBUILD)")
        for line in lines:
            logger.warning("%s", line)
        return "\n".join(lines)
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.warning("%s diagnose failed: %s: %s", MARK, type(exc).__name__, exc)
        return None


def reset_for_tests() -> None:
    _SAID["n"] = 0
    _SAID["quiet"] = 0
