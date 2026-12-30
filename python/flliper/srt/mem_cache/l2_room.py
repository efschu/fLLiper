# SPDX-License-Identifier: Apache-2.0
"""FORMHP-L2-ROOM (qwen-1226): a page that lies on the disk makes room in host RAM for one that does not.

WHAT WAS WRONG. The way from the card to the disk leads through host RAM, and host RAM holds 169 000 tokens of K/V where a conversation may have a million. On bea1fae7ff the way was shut: 1 276 of 2 748 chunks of prompts
could save nothing at all, although the write-behind had a copy of every page in there (``pending=0``). Whoever needed room could not have it from them:

* a chunk of a prompt took free places only;
* the end of a turn asked the pages that still lie on the card, and two thirds to nine tenths had left it;
* of a conversation whose request runs, the last node alone could be asked (W3-KEEP-PAYABLE: the others are in use on the card, and what is in use counted as what can never go);
* a node with a single page that was read past host RAM (KV-DURCHLAUF) never counted as complete on the disk, although that page lies there and nowhere else.

So most of a conversation that was read in one go, or that is longer than host RAM, was gone as soon as the next long one needed the card, and was computed again.

THE RULE (``FLLIPER_FORMHP_L2_ROOM``, live from the switch file; 0 = as before; for a host that is alone with its tree). Whoever needs places -- a chunk, a turn's end, the idle pump, a node that leaves the card -- asks
all who have some, in one order: who has rested longest first, a conversation from its end forwards; behind all of them those whose request runs, and last what a waiting request just had read back (``landed_hold``). A node
gives its places up when the disk holds every page of it. Is it still on the card, it stays in the tree, and when the card needs its rows it goes without being copied once more, whatever room there is by then
(``UnifiedRadixCache._pdflip_l3_drop``); has it left the card, it leaves the tree too. Both are read back from the disk, as after a restart. Nothing is written here and nothing waited for.

WHEN THE WRITE-BEHIND WORKS BESIDE A PROMPT (:func:`others_first`). Only when something without a copy has to leave the card for the rest of it, or for the first three passes of whoever comes next (:data:`AHEAD`): the free rows do
not do, nor those of the nodes that have a copy. The places in host RAM are for what leaves then; the prompt's own chunks wait, for the card keeps what a request that runs has read. Otherwise what found no place gets its copy at the
turn's end and in the pauses, and the write-behind writes while the answer is written. Is a node lost all the same, it calls for the next one. It is the K/V that is looked at: a recurrent state without a copy calls nobody.

WHO KEEPS THEM. Pages that are being written or read. And a node with something below it that somebody holds in host RAM. Without a copy of its own a node leaves the card only together with all that lies below it, and that
could not go: 206 848 tokens stayed on the card for one held node of 231, and the prompt that needed the room died of "Prefill out of memory" (ARENAFULL-1015, the reason for W3-KEEP-PAYABLE). Besides, who reads a whole
chain back holds its last node alone. A copy that is being made below counts as held, too, unless the node's own request runs: then nobody wants the node off the card, and the copy is through within milliseconds.

WHO GOES RELUCTANTLY. A node of a conversation at rest that lies above pages without a copy on the disk: on its way off the card it would take them with it, or be copied once more. It is asked behind the others at rest, the
first of the conversation first, for it leaves the card last.

ON THE DISK means (``l3_secured``): the file is there under its own name, so it was written to its end; a read of it can tell whether it is what was written (``PageIO.sum_files``); the store's index lists it; and the
store's cap does not take it in the moment in which the place is given away (``l3_secured.relied_on``). It is asked once more when the node leaves the card, which has the last copy by then (:func:`missed`)."""
from __future__ import annotations

import functools
import logging
import time
from collections import Counter
from typing import Any, Callable, Container, List, NamedTuple, Optional, Tuple

from flliper.srt.mem_cache import l3_own_requests, l3_pass_first

logger = logging.getLogger(__name__)

MARK = "FORMHP-L2-ROOM"
#: what a chunk of a prompt says to the write-behind holds for so many seconds: longer than a long prompt's pass (1.7), whose chunk then looks again. Beside it the write-behind has to keep up with what leaves the card. A pass's
#: 16 384 tokens and their recurrent state are 336 MB, 0.7 s of its time at the 446 and 598 MB/s it writes them with.
NEED_S = 2.5
#: rows of the card that are to be had without a loss when the prompt is through: three passes, 4.4 s. The prompt that comes next may be a long one, and from its call on the write-behind takes about 4 s to make the first place (reckoned
#: from the two speeds: up to 16 recurrent states go first, then the 256 pages of a pass).
AHEAD = 3 * 16384
SAY_EVERY_S = 60.0

clock = time.monotonic
#: what happened since the last line, in places of host RAM where nothing else is said; written by the scheduler's thread, ``cap_stood`` and ``rewritten`` by the store's
STATS: "Counter[str]" = Counter()
_said = [clock()]
_called: List[Any] = [None]                                    # the last prompt the write-behind was called to


def on() -> bool:
    from flliper.srt.environ import envs

    return envs.FLLIPER_FORMHP_L2_ROOM.get()


def here(cache: Any) -> bool:
    """Is this a host that is alone with its tree (Form B)? Nobody else refers to its places, nobody else has to let go of the same nodes."""
    from flliper.srt.pdflip import pp_slot_fidelity as _sf

    return on() and _sf.formhp_host_alone(cache)


def _places(pool: Any, rows: List[Any]) -> Tuple[List[int], List[int]]:
    """-> of each of these nodes: how many places of the arena it has; has it rows of the staging area in front of it. (A page's rows follow one another: its first says it for all.)"""
    import numpy as np

    from flliper.srt.mem_cache.pool_host.arena_pool import _atok, _psz

    page, front = _psz(pool), int(pool.staging_rows)
    first = [np.asarray(r)[::page] for r in rows]
    owner, ids = np.repeat(np.arange(len(rows)), [len(f) for f in first]), np.concatenate(first)
    return (np.bincount(owner[(ids >= front) & (ids < front + _atok(pool))], minlength=len(rows)).tolist(), np.bincount(owner[ids < front], minlength=len(rows)).tolist())


class Row(NamedTuple):
    """A node with pages in host RAM that can be asked for their places."""

    turn: int                                                  # RESTS, RUNS, LANDED
    last: float                                                # when it, or something below it, was used last
    depth: int
    node: Any
    places: int
    card: bool                                                 # it lies on the card as well


RESTS, RUNS, LANDED = 0, 1, 2


def order(cache: Any, pool: Any, kept: "Counter[str]") -> List[Row]:
    """Who can be asked, in the order in which they are. ``kept``: the places of the others, by the reason."""
    from flliper.srt.mem_cache.unified_cache_components.tree_component import BASE_COMPONENT_TYPE as KV
    from flliper.srt.pdflip import landed_hold

    # once through the tree, all that is asked of a node at once: its data lies far from the next one's, and that is what the walk costs (3 200 nodes: 8 ms against 16 in passes of their own, on a busy host)
    writes, todo = cache.ongoing_write_through, [(cache.root_node, 0)]
    nodes, up, last, rows, held, being_written = [], [], [], [], set(), set()      # ``up``: the place of each one's parent, in front of it; ``last``: when it was used last
    while todo:
        n, parent = todo.pop()
        k = len(nodes)
        nodes.append(n), up.append(parent), last.append(n.last_access_time)
        for child in n.children.values() if n.children else ():
            todo.append((child, k))
        if n.write_through_pending_id is not None or n.id in writes:
            being_written.add(k)
        for cd in n.component_data:
            if cd.host_lock_ref > 0:
                held.add(k)
        rows_of = n.component_data[KV].host_value
        if rows_of is not None and k and len(rows_of):
            rows.append(k)
    if not rows:
        return []
    depth = [0] * len(nodes)
    for k in range(len(nodes) - 1, 0, -1):                     # ... or what hangs below it
        if last[k] > last[up[k]]:
            last[up[k]] = last[k]
    for k in range(1, len(nodes)):
        depth[k] = depth[up[k]] + 1

    def above(some: set) -> set:
        found: set = set()
        for k in some:
            while (k := up[k]) and k not in found:
                found.add(k)
        return found

    above_held, above_written = above(held), above(being_written)
    told, landed, on_the_way, out = cache._told_head_ids(), landed_hold.held_ids(cache), set(), []
    for k, places, staged in zip(rows, *_places(pool, [nodes[k].component_data[KV].host_value for k in rows])):
        n = nodes[k]
        i, card, runs = id(n), n.component_data[KV].value is not None, any(cd.lock_ref > 0 for cd in n.component_data)
        if not card and (places or up[k] in on_the_way):
            on_the_way.add(k)                                  # (one that has left the card goes only when nothing hangs below it: who stands in front of places goes, too)
        why = ("staging" if staged else "being_written" if k in being_written else "held" if k in held or i in told else
               "held_below" if k in above_held or (k in above_written and not runs) else None if n.hash_value else "no_names")
        if why is not None:
            kept[why] += places
        elif places or k in on_the_way:
            out.append(Row(LANDED if i in landed else RUNS if runs else RESTS, last[k], depth[k], n, places, card))
    out.sort(key=lambda r: (r.turn, r.last, -r.depth))
    return out


def _ask(cache: Any, pool: Any, copies: Any, rows: List[Row], want: int, kept: "Counter[str]", later: Optional[List[Row]], slots_out: Optional[list]) -> int:
    """These nodes, one after the other, until ``want`` places are let go of. ``later``: takes those of a conversation at rest that lie above a page without a copy; None = they are asked, too. -> how many"""
    from flliper.srt.mem_cache.pool_host.arena_pool import arena_ref_slots
    from flliper.srt.mem_cache.unified_cache_components.tree_component import BASE_COMPONENT_TYPE as KV, ComponentType, EvictLayer
    from flliper.srt.pdflip import host_only_spill as _hos
    from flliper.srt.pdflip.read_room import l3_complete

    got, at, waits, least = 0, 0, set(), max(1, int(getattr(pool.arena, "slots", 0) or 0) // 16)
    while got < want and at < len(rows):
        part, n = [], 0
        while at < len(rows) and n < max(want - got, least):   # (as many as it takes, not all: each is looked up in the index; twice as many where these could not)
            part.append(rows[at])
            n += rows[at].places
            at += 1
        least *= 2
        for r, said in zip(part, copies([r.node.component_data[KV].host_value for r in part])):
            if got >= want:
                break
            node = r.node
            state = _hos._aux_host_only_kinds(cache, node)     # (the recurrent state of a node, where host RAM alone has it)
            if r.card:
                why = "other_state" if any(k != ComponentType.MAMBA for k in state) else None
            else:
                why = _hos._reason(cache, node, pool, (), True, check_staging=False)
            if why is None and not _hos._is_ready(node, said, l3_complete):
                why = "no_copy"
            if why is None and state and _hos._secure_anchor(cache, node, [0]) is not None:
                why = "state_without_copy"
            above = id(node) in waits
            if later is not None and r.turn == RESTS and (above or why == "no_copy" and int(said.get("pending_l3", 0))):
                waits.add(id(node.parent))                     # (children are asked in front of their parents; what can never get a copy holds nobody up)
            if why is None and above:
                later.append(r)
                continue
            if why is not None:
                kept[why] += r.places
                continue
            if slots_out is not None:
                slots_out.extend(int(x) for x in arena_ref_slots(pool, node.component_data[KV].host_value).tolist())
            if said.get("slots_ok") is not None:
                pool.promote_secured_slots(said["slots_ok"])
            if r.card:
                cache._evict_component_and_detach_lru(node, cache.components[KV], target=EvictLayer.HOST, tracker=None)
                cache.evictable_host_leaves.discard(node)
                node.l3_present = True
            else:
                cache._evict_host_leaf(node, {ct: 0 for ct in cache.tree_components})
            got += r.places
            STATS["runs" if r.turn == RUNS else "rests" if r.card else "left"] += r.places
    return got


def release(cache: Any, pool: Any, want: int, slots_out: Optional[list] = None, who: Optional[Callable[[Row], bool]] = None) -> int:
    """``want`` places are let go of, or as many as can be (``who``: by these alone). The arena's clock takes them behind this call (``make_secured_room``) and looks once more whether the disk has each of them. -> how many"""
    from flliper.srt.mem_cache.pool_host.arena_pool import batch_secure_fn

    copies = batch_secure_fn(pool)
    if copies is None or want <= 0:
        return 0
    t0, kept, got = time.perf_counter(), Counter(), 0
    rows = order(cache, pool, kept)
    if who is not None:
        rows = [r for r in rows if who(r)]
    for turn in (RESTS, RUNS, LANDED):
        later: List[Row] = []
        got += _ask(cache, pool, copies, [r for r in rows if r.turn == turn], want - got, kept, later, slots_out)
        got += _ask(cache, pool, copies, sorted(later, key=lambda r: (r.last, r.depth)), want - got, kept, None, slots_out)
    ms = (time.perf_counter() - t0) * 1e3
    STATS.update({"asked": 1, "us": int(ms * 1e3), "want": want, "got": got, "in_vain": int(not got)})
    STATS["longest_us"] = max(STATS["longest_us"], int(ms * 1e3))
    say(kept)
    return got


def _room(pool: Any) -> int:
    """The places a claim can have without asking anybody: the free ones, and those with a page that nobody refers to and the disk has. (A page that is still there although its node gave the place up is one of these: whoever
    counts it as there needs no place for it, and may not count its place a second time. So all pages of a claim are held against this, ``claim_would_refuse`` asks for the absent ones alone.)"""
    from flliper.srt.mem_cache import l3_secured
    from flliper.srt.mem_cache.pool_host.arena_pool import _arena_free_slots

    referenced, _refs, complete = pool.arena.ref_census()
    return _arena_free_slots(pool.arena) + int(complete) - int(referenced) - int(l3_secured.unsecured_unreferenced_count(pool.arena, pool._backend) or 0)


def _under(node: Any) -> List[Any]:
    """``node`` and all that hangs below it."""
    found = [node]
    for n in found:
        found.extend(n.children.values())
    return found


def keep(cache: Any, path: List[Any], leaving: Container[int]) -> bool:
    """``path[0]`` rests and leaves the card, not because somebody needs its rows, and the disk alone has its pages. Is it on its way into host RAM first? From there its conversation is back at once, from the disk it takes
    about a second for every 100 000 tokens. ``path``: what goes of that conversation and has no copy, from its end upwards. All of it has to find a place: under a node that leaves the card without a copy nothing can stay
    in host RAM, so of a conversation that is longer the end goes without one, until the rest fits. What was begun for another one that leaves now counts as taken.

    The places: the free ones, then those of whoever rests and stays on the card, where a copy is one too many, then of whoever has rested longer. Not those of ``leaving`` (ids: what goes now as well), nor of a conversation
    that was begun, its own included: the end copied a moment ago would make room for the middle. Scheduler thread, while nobody asks."""
    from flliper.srt.mem_cache.unified_cache_components.tree_component import BASE_COMPONENT_TYPE as KV

    pool = cache._pdflip_direct_pool() if here(cache) else None
    if getattr(pool, "arena", None) is None or not all(n.hash_value for n in path):
        return False
    begun = {k: n for k, n in cache.__dict__.get("_l2_room_begun", {}).items() if k in leaving and not n.backuped and n.component_data[KV].value is not None}
    names = [h for n in {**begun, **{id(n): n for n in path}}.values() for h in n.hash_value]
    if len(names) > int(pool.arena.slots):
        return False
    short = len(names) - _room(pool)
    if short > 0:
        last, taken = max(n.last_access_time for n in _under(path[0])), {id(n) for top in (path[0], *begun.values()) for n in _under(top)}
        n = path[0]
        while (n := n.parent) is not None:
            taken.add(id(n))
        release(cache, pool, short, who=lambda r: r.turn == RESTS and id(r.node) not in taken and id(r.node) not in leaving and (r.card or r.last < last))
        if len(names) > _room(pool):
            STATS["no_place"] += 1
            return False
    before = getattr(cache, "_pdflip_bg_publish", False)
    cache._pdflip_bg_publish = True                            # (whom it may ask it has asked: the claim takes what there is)
    try:
        got = cache.write_backup(path[0], kv_only_if_mamba_refused=True)
    finally:
        cache._pdflip_bg_publish = before
    if got <= 0:
        return False
    STATS["into_ram"] += len(path[0].hash_value)
    begun.update((id(n), n) for n in path[1:])
    cache._l2_room_begun = begun
    return True


def _unpaid(cache: Any, rows: int) -> int:
    """``rows`` more are wanted on the card, and something rests there that has no copy. So many of them neither the free ones pay nor nodes that have one: for them it has to go. As the eviction does it (``FullComponent._peel``): from
    the leaves on, and what has no copy only when nobody else can pay (``ud_last``); in which order the others go makes no difference here. It goes through as many nodes as would have to leave, not through the tree."""
    from flliper.srt.mem_cache.unified_cache_components.tree_component import BASE_COMPONENT_TYPE as KV

    rows -= cache.token_to_kv_pool_allocator.available_size()
    if rows <= 0:
        return 0
    todo, below, bare = list(cache.evictable_device_leaves), {}, False
    while todo:
        n = todo.pop()
        kv = n.component_data[KV]
        if kv.host_value is None and not n.l3_present and n.write_through_pending_id is None and not (n.hash_value and l3_own_requests.unwanted(n.hash_value[-1])):
            bare = True                                        # (what nobody wants on the disk needs no writer: its place in host RAM can be given away as it is)
            continue
        rows -= len(kv.value)
        if rows <= 0:
            return 0
        p = n.parent
        if p is cache.root_node:
            continue
        if len(p.children) > 1:                                # (nearly all have one)
            left = below[p.id] = below.get(p.id, sum(c.component_data[KV].value is not None for c in p.children.values())) - 1
            if left:
                continue
        for cd in p.component_data:
            if cd.lock_ref > 0 or cd.host_lock_ref > 0 and p.component_data[KV].host_value is None:
                break
        else:
            todo.append(p)                                     # its last child on the card has gone: now it is a leaf
    return rows if bare else 0


def others_first(cache: Any, req: Any) -> bool:
    """Asked by every chunk of a prompt, the last one too: does something without a copy have to leave the card for what is still to be read? Then the chunk's own pages wait, and the write-behind works beside the prompt
    (``l3_pass_first.need``). If not, it has time until the answer is written (``l3_pass_first.fits``), for two passes from here: the last chunk speaks when all is over."""
    rows = len(req.full_untruncated_fill_ids) - req.extend_range.end + AHEAD
    missing = _unpaid(cache, rows)
    if not missing:
        l3_pass_first.fits(2 * NEED_S)
        return False
    l3_pass_first.need(NEED_S)
    if _called[0] != req.rid:
        _called[0] = req.rid
        logger.info("%s rid=%s %d more rows of the card are wanted (%d of them for whoever comes next); %d are free, and nodes with a copy cannot pay %d: the write-behind works beside the prompt until what has to leave is safe, "
                    "the prompt's own chunks wait", MARK, req.rid, rows, AHEAD, cache.token_to_kv_pool_allocator.available_size(), missing)
    return True


def quietly(make_room: Callable[..., Any], cache: Any) -> Callable[..., Any]:
    """``pool.make_secured_room`` for a chunk or a turn's end: their rows stay on the card, so nobody is called when there is no place (:func:`others_first` has the word)."""
    return functools.partial(make_room, call=False) if here(cache) else make_room


def missed(cache: Any, node: Any) -> bool:
    """A node on the card that gave its copy in host RAM up leaves the card, too: does the disk not have one of its pages any more? The cap may have taken it since; then the card has the last copy. Pages nobody wants on the disk
    (``l3_own_requests``) are not missed. Named first, judged after it, as everywhere."""
    from flliper.srt.mem_cache import l3_secured

    store = cache.cache_controller.storage_backend
    if getattr(store, "_l3idx", None) is None:
        return False                                           # (nobody to ask)
    names = [store._get_suffixed_key(h) for h in node.hash_value or () if not l3_own_requests.unwanted(h)]
    l3_secured.rely_on(store, names)
    if all(store.l3_listed(names)):
        return False
    STATS["missed"] += 1
    return True


def say(kept: "Counter[str]") -> Optional[str]:
    """At most once a minute, when somebody asked: what was let go of since, and who kept his places this time."""
    now = clock()
    if now - _said[0] < SAY_EVERY_S:
        return None
    _said[0], s = now, dict(STATS)
    STATS.clear()
    line = ("%s asked %d times for %d places of host RAM, %d let go of: %d of nodes that rest on the card, %d of nodes that had left it, %d of conversations that run; %d times in vain; %.1f ms together, %.1f at the longest; "
            "%d times the disk's cap left a file alone for it, %d nodes were copied again for one it had taken, %d pages are written again for want of a checksum; %d pages of what left the card at rest were copied into host RAM "
            "first, %d nodes found no place there. Kept now, in places: %s" % (
                MARK, s.get("asked", 0), s.get("want", 0), s.get("got", 0), s.get("rests", 0), s.get("left", 0), s.get("runs", 0), s.get("in_vain", 0), s.get("us", 0) / 1e3, s.get("longest_us", 0) / 1e3, s.get("cap_stood", 0), s.get("missed", 0), s.get("rewritten", 0), s.get("into_ram", 0), s.get("no_place", 0),
                ", ".join(f"{k} {v}" for k, v in kept.most_common() if v) or "none"))
    logger.info(line)
    return line
