# SPDX-License-Identifier: Apache-2.0
"""FORMHP-KV-DOWN: the Form B host's KV stage comes down again when the running and waiting requests no longer need it --
the cached tree pages that hold the stage up are demoted to the host tiers (L2, or the L3 copy they already have) first.

THE DEFECT (formb139, boot_weg2_dkrnfnvfp4bbar1sw310280931_c0f947cf77_1028_093131.D.log, line wip/formhp-hotfix-1027
2e4e3799d). Six agents at 166k-223k context grew the stage 73536->262144->524288 (``FORMHP-KVELASTIC
grow ... slots_per_layer=165->131`` / ``131->88``). At they were replaced by six short-context agents: ``KVPLATZ
census used=31064 queued=3118 raw_used=105816``... ``used=95791 queued=0 raw_used=229871`` -- a
need of at most ~130k distinct tokens (+ air 16432), i.e. stage 131072/196608. The stage stayed at 524288 for the rest of
the boot: every later ``FORMHP-KVELASTIC grow/shrink`` line reads ``kv_tokens=524288->524288``, only the chunk room swung
the host expert slots 66<->47 per layer (bestwert boots: 147 at KV <= 196608). No ``DEADBAND <a>-><b>`` line and no
``deferred <a>-><b>`` line for the KV ever appeared: the shrink never reached the executor.

WHY. ``MemSched.step`` (pdflip/d_mem_sched.py) decides the shrink (no-event hysteresis or end event) and ``_shrink_to``
clamps it to the live floor ``max_live_page(alloc) * page`` (pdflip/d_seat_vram.py): EVERY page id that is in no free list --
including the tree's cached pages of FINISHED requests (the stopped agents' prompt prefixes, evictable, but still holding
their ids). The census does not count them as "used" (``census`` sums only running + queue head), the floor does. The blocked
shrink stays ``pending`` and waits for those pages to be freed -- which only the LRU peel does, under allocation pressure,
and at 524288 tokens mapped for a ~130k need there is no pressure. Form A gives ``MemSched`` a ``compactor`` (S77-A
KV-COMPACT, ``d_seat_vram`` ~4921) for exactly this blocked shrink; Form B's tick (``formhp_kv_elastic.scheduler_tick``)
gave it none.

THE RULE (this module = Form B's ``MemSched.compactor``). When the machine has decided a shrink to stage ``S`` and the live
floor blocks it, and the KV deadband / sustained-low-use window would let it go now:

* every cached tree leaf (unlocked = no running request holds it) whose device pages lie above ``S`` -- or below a node
  whose pages do (a node leaves the device only after its device children) -- is DEMOTED, coldest first (the tree's own
  eviction priority), through the tree's own per-leaf call ``_evict_device_leaf``: KV backed in L2 (``backuped``) ->
  ``_evict_to_host`` (the node stays in the tree, host copy kept, a later match loads it back); KV only in L3
  (``l3_present``, childless) -> the store-backed drop ``_pdflip_l3_drop`` (no new arena claim; the KV comes back from L3);
* NOTHING that is not secured leaves: an un-backed leaf (no L2 copy, no L3 copy) is KEPT and named (``kept_unsecured``) --
  never the UD drop the LRU peel falls back to; a leaf whose device GDN anchor has neither a host copy nor an L3-secured
  mark is kept as well (``kept_anchor``). Their chains are handed, root first, to the tree's own
  ``publish_unbacked_sweep(first=, chain_only=True)`` (the L3-keep interface, ``pdflip/d_kv_evict.py`` DKvEvictor; at most
  ``FLLIPER_FORMHP_KV_DOWN_PUBLISH_MAX`` = 32 per pass); a full L2 arena answers ``refused=arena_claim`` and the leaf simply
  stays. The turn-end L2 write / the idle sweep / the L3 write-behind secure them as well (S108, W3, wip/formhp-l3keep-1028):
  once secured, the next pass demotes them;
* the free list is merge-sorted afterwards, so new pages come from the low ids (the pages the shrink keeps);
* the pass works in time slices (``FLLIPER_FORMHP_KV_DOWN_SLICE_MS``, default 20 ms; a cut pass continues at the next
  tick) and at most every ``FLLIPER_FORMHP_KV_DOWN_EVERY_S`` (default 1 s; an end event and a cut pass go at once);
* P0C-PUBLISH-BUDGET (03.11., boot A: the publish ran AFTER the slice with no bound, 830-970 ms a pass, once a second,
  the effective decode round 31 -> 211 ms): the publish is part of the slice -- it gets what the demotion left of the slice, at least
  ``FLLIPER_FORMHP_KV_DOWN_PUBLISH_MIN_MS`` (default 4 ms), through the sweep's own wall clock (``publish_unbacked_sweep(clock=)``,
  ``pdflip/retain_publish.SweepClock``, xsn342). What does not fit stays un-backed and is the NEXT pass's: the chains are handed in
  rotation (the pass resumes at the first chain the cut one did not reach), so no chain is starved by the ones in front of it.
  Nothing leaves the card because of the budget: a node the budget did not reach is a ``kept_unsecured`` node exactly as before.
  Switch ``FLLIPER_FORMHP_KV_DOWN_PUBLISH_BUDGET`` (default ON; 0 = the unbounded publish of before). Live lines: ``P0C-PUBLISH ON /
  BLOCKED`` with the inputs, ``FEATURE-EFFECT name=kvdown-publish`` and, every ``FLLIPER_FORMHP_KV_DOWN_MINUTE_S`` (60 s), the minute
  line ``FORMHP-KV-DOWN minute`` (passes, the ms the passes cost the scheduler thread, publish ms, cuts, deferred nodes, refused) --
  the pass line alone shows only a changed key and hid the storm of boot A;
* it returns the new live floor; ``MemSched`` then shrinks as far as the floor allows (a running request's own pages above
  ``S`` keep the rest PENDING until it ends -- its next turn's prefix is then a cached leaf and goes the same way), and the
  tick's shrink path (deadband, KV-AHEAD stop, cap, ``HostKvElastic.shrink``, the fill into the freed slots) runs unchanged.

HYSTERESIS. Nothing is demoted while the shrink would be held anyway (``shrink_held``: no shrink within
``FLLIPER_FORMHP_KV_SHRINK_HOLD_S`` of the last grow; ``shrink_sustained``: the need was above ``S`` within that window, or
a grow above ``S`` is predicted) -- the pages stay on the card as long as the stage stays; MemSched's own 32-round
hysteresis decides the shrink before this runs at all.

Switch ``FLLIPER_FORMHP_KV_DOWN`` (default ON; 0 = no compactor, the pre-1028 form: the stage stays up).

Fremdprojekte: none imported -- the eviction is the tree's own (sglang HiRadixCache lineage: write_back demotion to the host
pool, ``_evict_device_leaf``), the stage machine is D-MEM-SCHED's ``compactor`` hook; this module only selects WHICH leaves.
"""

from __future__ import annotations

import heapq
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-KV-DOWN"
_LOG_FIRST = 16


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return float(default)


def on() -> bool:
    """``FLLIPER_FORMHP_KV_DOWN`` (default on)."""
    return (os.environ.get("FLLIPER_FORMHP_KV_DOWN", "1") or "").strip().lower() not in ("0", "false", "no", "off")


def steer_on() -> bool:
    """``FLLIPER_FORMHP_KV_DOWN_STEER`` (default on): while a shrink is blocked, new KV pages come from below the wanted
    stage (formhp-kvsteer-1028)."""
    return (os.environ.get("FLLIPER_FORMHP_KV_DOWN_STEER", "1") or "").strip().lower() not in ("0", "false", "no", "off")


def steer_yield_on() -> bool:
    """``FLLIPER_FORMHP_KV_DOWN_STEER_YIELD`` (default on, formhp-prefilloop-1030): an extend allocation that finds no
    pages while the steer holds the MAPPED ids above the wanted stage gets them back (the steer's cap goes to the mapped
    stage) instead of the prefill dying on a cap that is a preference, not a wall."""
    return (os.environ.get("FLLIPER_FORMHP_KV_DOWN_STEER_YIELD", "1") or "").strip().lower() not in ("0", "false", "no",
                                                                                                    "off")


def steer_yield_hold_s() -> float:
    """``FLLIPER_FORMHP_KV_DOWN_STEER_YIELD_HOLD_S``: after a yield no new steer for this long (default 5 s), so a pool
    short below the wanted stage does not flap cap/uncap every pass."""
    return max(0.0, _env_float("FLLIPER_FORMHP_KV_DOWN_STEER_YIELD_HOLD_S", 5.0))


def free_below_pages(alloc: Any, limit_page: int) -> int:
    """Free page ids 1 .. ``limit_page`` in the allocator's free lists (the pages a stage of ``limit_page`` pages keeps)."""
    import torch

    n = 0
    for name in ("free_pages", "release_pages"):
        ids = getattr(alloc, name, None)
        if ids is None or not hasattr(ids, "numel") or not ids.numel():
            continue
        v = ids.detach().to("cpu", torch.int64)
        n += int(((v >= 1) & (v <= int(limit_page))).sum())
    return n


def _free_list_pages(alloc: Any) -> int:
    """Length of the allocator's free lists (metadata only, no device read)."""
    n = 0
    for name in ("free_pages", "release_pages"):
        ids = getattr(alloc, name, None)
        if ids is not None and hasattr(ids, "numel"):
            n += int(ids.numel())
    return n


def _capped_at(alloc: Any, limit_page: int) -> bool:
    """formhp-kvsync-1028: the allocator's stage cap (``KvRowCap``) is engaged at or below ``limit_page`` AND its free listener
    is armed -- then no id above the cap sits in a free list (``KvRowCap._apply`` moves every freed one out), so the lists'
    LENGTH is the room below and needs no device read."""
    cap = getattr(alloc, "_pdflip_kv_stage_cap", None)
    if cap is None or not getattr(cap, "engaged", False) or not getattr(cap, "_subscribed", False):
        return False
    c = getattr(cap, "cap", None)
    return c is not None and int(c) <= int(limit_page)


def every_s() -> float:
    """``FLLIPER_FORMHP_KV_DOWN_EVERY_S``: the shortest gap between two passes without an end event (default 1 s)."""
    return max(0.0, _env_float("FLLIPER_FORMHP_KV_DOWN_EVERY_S", 1.0))


def publish_max() -> int:
    """``FLLIPER_FORMHP_KV_DOWN_PUBLISH_MAX``: per pass, at most this many un-secured chain nodes are handed to the tree's
    ``publish_unbacked_sweep`` (default 32; 0 = no publish, the kept leaves wait for the turn-end / idle sweeps)."""
    return max(0, int(_env_float("FLLIPER_FORMHP_KV_DOWN_PUBLISH_MAX", 32)))


def slice_ms() -> float:
    """``FLLIPER_FORMHP_KV_DOWN_SLICE_MS``: one pass demotes for at most this long; the rest goes at the next tick
    (default 20 ms; 0 = no slice)."""
    return max(0.0, _env_float("FLLIPER_FORMHP_KV_DOWN_SLICE_MS", 20.0))


def publish_budget_on() -> bool:
    """``FLLIPER_FORMHP_KV_DOWN_PUBLISH_BUDGET`` (default ON, P0C): the publish of the kept chains runs inside the slice."""
    return (os.environ.get("FLLIPER_FORMHP_KV_DOWN_PUBLISH_BUDGET", "1") or "").strip().lower() not in ("0", "false", "no", "off")


def publish_min_ms() -> float:
    """``FLLIPER_FORMHP_KV_DOWN_PUBLISH_MIN_MS``: the publish gets at least this long even when the demotion used the slice up (default
    4 ms) -- without a floor a busy demotion would starve the publish for good."""
    return max(0.1, _env_float("FLLIPER_FORMHP_KV_DOWN_PUBLISH_MIN_MS", 4.0))


def minute_s() -> float:
    """``FLLIPER_FORMHP_KV_DOWN_MINUTE_S``: the window of the ``FORMHP-KV-DOWN minute`` line (default 60 s; 0 = no line)."""
    return max(0.0, _env_float("FLLIPER_FORMHP_KV_DOWN_MINUTE_S", 60.0))


def publish_budget_ms(slice_budget_ms: Optional[float], spent_ms: float) -> Optional[float]:
    """The publish's wall budget of one pass: what the demotion left of the slice, never less than ``publish_min_ms()``; a pass without a
    slice (``FLLIPER_FORMHP_KV_DOWN_SLICE_MS=0``) books the default slice (20 ms) for the publish. None = no budget (switch off)."""
    if not publish_budget_on():
        return None
    base = float(slice_budget_ms) if slice_budget_ms else 20.0
    return max(publish_min_ms(), base - max(0.0, float(spent_ms)))


# ---------------------------------------------------------------------------------------------------------------------
# the tree side: which leaves may leave, and the demotion
# ---------------------------------------------------------------------------------------------------------------------
def _ct():
    from flliper.srt.mem_cache.unified_cache_components.tree_component import BASE_COMPONENT_TYPE, ComponentType

    return BASE_COMPONENT_TYPE, getattr(ComponentType, "MAMBA", None)


def _cd(node: Any, ct: Any) -> Any:
    try:
        return node.component_data[ct]
    except (KeyError, IndexError, TypeError):
        return None


def anchor_state(tree: Any, node: Any, *, l3_path: bool = False) -> str:
    """'none' (no device anchor), 'secured' (host copy or L3-secured mark) or 'unsecured'. ``l3_path``: the leaf leaves
    through the store-backed drop (``_ud_drop_unbacked_leaf``, EvictLayer.ALL), which deletes the anchor's HOST copy too
    (mamba_component release) -- there only the L3-secured mark (``_pdflip_anchor_secured_holds``) secures it (review B4)."""
    _base, mamba = _ct()
    if mamba is None:
        return "none"
    cd = _cd(node, mamba)
    if cd is None or getattr(cd, "value", None) is None:
        return "none"
    if not l3_path and getattr(cd, "host_value", None) is not None:
        return "secured"
    holds = getattr(tree, "_pdflip_anchor_secured_holds", None)
    try:
        if callable(holds) and holds(node):
            return "secured"
    except Exception:  # noqa: BLE001 -- unreadable mark: not secured
        pass
    return "unsecured"


def kv_state(node: Any) -> str:
    """'l2' (host copy), 'l3' (store-backed, no host copy) or 'unsecured'."""
    if bool(getattr(node, "backuped", False)):
        return "l2"
    if bool(getattr(node, "l3_present", False)):
        return "l3"
    return "unsecured"


def _device_nodes(tree: Any) -> List[Any]:
    base, _m = _ct()
    root = tree.root_node
    out, stack = [], list(getattr(root, "children", {}).values())
    while stack:
        n = stack.pop()
        stack.extend(getattr(n, "children", {}).values())
        cd = _cd(n, base)
        if cd is None or getattr(cd, "value", None) is None or getattr(n, "evicted", False):
            continue
        if len(cd.value) == 0:
            continue
        out.append(n)
    return out


def host_cache_on() -> bool:
    """``FLLIPER_FORMHP_KV_DOWN_HOSTCACHE`` (default on, GIL inventory 1102): the device pages of a tree node are read
    to the host ONCE per node value, not once per pass (the old pass concatenated every node's device value and waited for
    the card to read the mask back: ``above_nodes`` line 233, 10 py-spy samples on boot 230t)."""
    return (os.environ.get("FLLIPER_FORMHP_KV_DOWN_HOSTCACHE", "1") or "").strip().lower() not in ("0", "false", "no", "off")


def _is_card(v: Any) -> bool:
    import torch

    return isinstance(v, torch.Tensor) and v.device.type != "cpu"


def _host_read(flat: Any) -> Any:
    """One door for the card -> host read of the uncached values (the one wait of a pass), so the desk can count it."""
    return flat.to("cpu")


def _host_vals(tree: Any, nodes: List[Any], vals: List[Any]) -> List[Any]:
    """``(host array, min, max)`` per node value. A card tensor is read once and kept (weakly) with the tensor's version
    counter: a replaced value (new tensor object) or an in-place write (``_version`` moved) is read again; entries of
    nodes no longer in the tree are dropped every pass."""
    import weakref

    import numpy as np
    import torch

    old = getattr(tree, "_kvdown_host_vals", None)
    if not isinstance(old, dict):
        old = {}
    new: Dict[int, Any] = {}
    out: List[Any] = [None] * len(nodes)
    miss: List[int] = []
    for i, (n, v) in enumerate(zip(nodes, vals)):
        if not _is_card(v):
            t = v if isinstance(v, torch.Tensor) else torch.as_tensor(v, dtype=torch.int64)
            a = t.numpy() if t.device.type == "cpu" else np.asarray(t.tolist())
            out[i] = (a, int(a.min()), int(a.max())) if a.shape[0] else (a, 0, 0)
            continue
        e = old.get(id(n))
        try:
            ver = int(v._version)
        except Exception:  # noqa: BLE001 -- an inference tensor has no version: never cached
            ver = None
        if e is not None and ver is not None and e[0]() is v and e[1] == ver:
            new[id(n)] = e
            out[i] = e[2:]
        else:
            miss.append(i)
    if miss:
        flat = _host_read(torch.cat([vals[i] for i in miss])).numpy()
        pos = 0
        for i in miss:
            k = len(vals[i])
            arr = flat[pos:pos + k].copy()
            pos += k
            ent = (arr, int(arr.min()) if k else 0, int(arr.max()) if k else 0)
            out[i] = ent
            try:
                new[id(nodes[i])] = (weakref.ref(vals[i]), int(vals[i]._version)) + ent
            except Exception:  # noqa: BLE001 -- not weak-referenceable / no version: read again next pass
                pass
    try:
        tree._kvdown_host_vals = new
    except Exception:  # noqa: BLE001 -- a tree that takes no attribute: no cache
        pass
    return out


def above_nodes(tree: Any, limit_slot: int, *, below: bool = False) -> Dict[int, int]:
    """{id(node): device tokens of the node at slot >= ``limit_slot``} for every device node with any (one device read);
    ``below``: the tokens at slot < ``limit_slot`` instead (formhp-kvsteer-1028).

    GIL inventory 1102: the node values are read to the host once per value (:func:`_host_vals`); a pass then only
    compares host arrays (and skips a node whose min/max already decides it) -- the same dict as the one-read-per-pass form
    (``FLLIPER_FORMHP_KV_DOWN_HOSTCACHE=0``)."""
    import torch

    base, _m = _ct()
    nodes = _device_nodes(tree)
    if not nodes:
        return {}
    vals = [_cd(n, base).value for n in nodes]
    if host_cache_on():
        lim = int(limit_slot)
        out: Dict[int, int] = {}
        for n, (a, lo, hi) in zip(nodes, _host_vals(tree, nodes, vals)):
            k = int(a.shape[0])
            if k == 0:
                continue
            if below:
                c = k if hi < lim else (0 if lo >= lim else int((a < lim).sum()))
            else:
                c = k if lo >= lim else (0 if hi < lim else int((a >= lim).sum()))
            if c:
                out[id(n)] = c
        return out
    flat = torch.cat([v if isinstance(v, torch.Tensor) else torch.as_tensor(v, dtype=torch.int64) for v in vals])
    mask = ((flat < int(limit_slot)) if below else (flat >= int(limit_slot))).to("cpu")
    out = {}
    pos = 0
    for n, v in zip(nodes, vals):
        k = len(v)
        c = int(mask[pos:pos + k].sum())
        pos += k
        if c:
            out[id(n)] = c
    return out


def l3_drop_now(tree: Any, node: Any) -> bool:
    """May this store-backed leaf leave through ``_pdflip_l3_drop`` NOW? Only a childless one (the drop's UD-H would delete
    host-only children's L2 copies -- not secured by L3) and only where the tree's own E1 rule lets the drop pass (the L2
    arena would refuse its claim). Otherwise the leaf goes the L2 way: its chain is published (``_publish_chains``) and the
    next pass demotes it with ``_evict_to_host`` -- the L2 hit stays, nothing is dropped (review B3: E1 refused the drop with
    room in the arena and the leaf held the stage for good)."""
    if getattr(node, "children", None):
        return False
    gate = getattr(type(tree), "_pdflip_l3_drop_under_pressure", None)
    if gate is None:
        return True  # a tree without the E1 rule: the drop decides itself
    try:
        return bool(gate(tree, node))
    except Exception:  # noqa: BLE001 -- unreadable room: the L2 way (nothing dropped)
        return False


def who_holds(tree: Any, limit_slot: int) -> str:
    """formhp-leanwho-1202 (465): WHO keeps device pages at slot >= ``limit_slot`` -- every device node with a page above the line by the reason it cannot
    leave now, ``class=nodes/tokens`` largest first with one named example a class. One tree walk + the cached host values; called once when an idle shrink
    episode ends STALLED (the server is idle), never per slice. Classes: ``locked`` (a running / kept request), ``inner`` (a device child stands behind it: it
    leaves after that child), ``not_listed`` (no device child, yet the tree does not list it evictable), then what the walk says of an evictable leaf:
    ``kv_unsecured``, ``l3_children`` (store-backed with children: the passage first), ``l3_no_pressure`` (store-backed, childless, E1 holds it),
    ``anchor_unsecured``, ``ready`` (leaves at the next slice). Never raises."""
    try:
        base, _m = _ct()
        above = above_nodes(tree, limit_slot)
        if not above:
            return "no tree node has a page above the line (the floor is another owner's: a request's pages or a reservation)"
        ev = getattr(tree, "evictable_device_leaves", None) or ()
        by: Dict[str, List[int]] = {}
        ex: Dict[str, str] = {}
        for n in _device_nodes(tree):
            tok = int(above.get(id(n), 0))
            if not tok:
                continue
            kids = list((getattr(n, "children", None) or {}).values())
            dev = sum(1 for c in kids if getattr(_cd(c, base), "value", None) is not None and not getattr(c, "evicted", False))
            host = sum(1 for c in kids if getattr(_cd(c, base), "host_value", None) is not None)
            lock = int(getattr(_cd(n, base), "lock_ref", 0) or 0)
            kv = kv_state(n)
            if lock > 0:
                cls = "locked"
            elif dev:
                cls = "inner"
            elif n not in ev:
                cls = "not_listed"
            elif kv == "unsecured":
                cls = "kv_unsecured"
            elif kv == "l3" and kids:
                cls = "l3_children"
            elif kv == "l3" and not l3_drop_now(tree, n):
                cls = "l3_no_pressure"
            elif anchor_state(tree, n, l3_path=(kv == "l3")) == "unsecured":
                cls = "anchor_unsecured"
            else:
                cls = "ready"
            c = by.setdefault(cls, [0, 0])
            c[0] += 1
            c[1] += tok
            if cls not in ex:
                ex[cls] = f"node={getattr(n, 'id', '?')} above={tok} kv={kv} children={len(kids)} (device {dev}, host copy {host}) lock_ref={lock}"
        order = sorted(by.items(), key=lambda it: -it[1][1])
        return "; ".join(f"{k}={v[0]} node(s) / {v[1]} token(s) [{ex[k]}]" for k, v in order)
    except Exception as exc:  # noqa: BLE001 -- an instrument
        return f"unreadable ({type(exc).__name__}: {exc})"


#: formhp-kvdowntag-1102: nodes tagged for FORMHP-REPREFILL per demotion pass (each tag walks the node's chain once); the rest are counted only
KVD_TAG_CAP = 4


def node_chain_samples(node: Any, root: Any, sample: int = 64) -> Optional[Tuple[List[int], int]]:
    """``(samples, total)`` of the node's token chain from the root: the tokens at the GLOBAL positions 0, ``sample``, 2 x ``sample`` ... and the chain's
    length -- collected segment by segment (each node's ``key.token_ids[:len(key)]``; a bigram key shares its last token with the next node and
    drops it) with the segment's global offset, so only 1/``sample`` of the tokens is ever read and the chain is never built (a 1M-token chain would
    be 10-30 ms of Python ints on the scheduler thread). None when a key is unreadable. ``formhp_reprefill.block_chain_sampled`` turns it into the
    block chain, bit-identical to ``block_chain`` of the whole chain."""
    segs = []
    n = node
    while n is not None and n is not root:
        k = getattr(n, "key", None)
        if k is None:
            return None
        segs.append((k.token_ids, len(k)))
        n = getattr(n, "parent", None)
    samples: List[int] = []
    off = 0
    for ids, ln in reversed(segs):
        samples.extend(ids[(-off) % sample:ln:sample])
        off += ln
    return samples, off


def node_prefix_ids(node: Any, root: Any) -> Optional[List[int]]:
    """The node's whole token chain from the root as a list (tests / diagnostics; the KV-DOWN pass uses :func:`node_chain_samples`)."""
    segs = []
    n = node
    while n is not None and n is not root:
        k = getattr(n, "key", None)
        if k is None:
            return None
        segs.append((k.token_ids, len(k)))
        n = getattr(n, "parent", None)
    out: List[int] = []
    for ids, ln in reversed(segs):
        out.extend(ids[:ln])
    return out


@dataclass
class DownResult:
    demoted_l2: int = 0
    demoted_l3: int = 0
    l3_direct: int = 0  # formhp-leandirect-1202 (465): of demoted_l3, the store-backed childless leaves the idle walk dropped with E1 lifted
    into_ram: List[Any] = field(default_factory=list)  # qwen-1228 FORMHP-KV-REST: store-backed nodes whose copy into host RAM was ordered: they leave when it is there
    freed_tokens: int = 0
    kept_unsecured: int = 0
    kept_unsecured_tokens: int = 0
    kept_anchor: int = 0
    kept_refused: int = 0
    to_l2: int = 0
    above_tokens: int = 0
    above_locked_tokens: int = 0
    published: int = 0
    publish_why: str = ""
    # P0C-PUBLISH-BUDGET: what the publish cost and what it left for the next pass
    publish_ms: float = 0.0
    publish_budget_ms: Optional[float] = None  # None = no budget (switch off / no publish)
    publish_nodes: int = 0  # chain nodes handed to the sweep
    publish_walked: int = 0  # ... of which the sweep reached before its budget ended it
    publish_deferred: int = 0  # ... left for the next pass (budget)
    publish_refused: int = 0  # the sweep's refusals (all causes)
    publish_arena_refused: int = 0
    publish_cut: bool = False  # the budget ended the sweep
    cut: bool = False
    ms: float = 0.0
    region_freed_tokens: int = 0  # formhp-kvsteer-1028: of the freed tokens, those in the selected region
    kept_ids: List[Any] = field(default_factory=list)
    kvd_reads: int = 0  # formhp-kvdowntag-1102: chain reads this pass (every attempt counts, an evicted node or not, a tag or not)
    kvd_tagged: int = 0  # formhp-kvdowntag-1102: nodes handed to FORMHP-REPREFILL as KV-DOWN victims (chain tags)
    kvd_untagged: int = 0  # ... taken off the card beyond the per-pass cap / with an unreadable chain (counted only)


def demote_above(tree: Any, limit_slot: int, *, budget_ms: Optional[float] = None,
                 clock: Callable[[], float] = time.perf_counter) -> DownResult:
    """Demote every SECURED cached leaf whose device pages (or whose ancestors' pages) lie at slot >= ``limit_slot`` --
    coldest first, through the tree's own ``_evict_device_leaf`` / ``_pdflip_l3_drop``. Nothing un-secured leaves."""
    return _demote(tree, above_nodes(tree, limit_slot), budget_ms=budget_ms, clock=clock)


def demote_below(tree: Any, limit_slot: int, need_tokens: int, *, budget_ms: Optional[float] = None,
                 clock: Callable[[], float] = time.perf_counter, spent_before_ms: float = 0.0) -> DownResult:
    """formhp-kvsteer-1028: the same secured demotion for the cached leaves with device pages BELOW ``limit_slot``, coldest
    first, until ``need_tokens`` of those pages are free (``DownResult.region_freed_tokens``) -- room below the wanted stage
    for the pages new requests take while a blocked shrink waits. Nothing un-secured leaves, nothing locked is touched."""
    return _demote(tree, above_nodes(tree, limit_slot, below=True), budget_ms=budget_ms, clock=clock,
                   stop_tokens=int(need_tokens), spent_before_ms=spent_before_ms, site="below")


def _into_ram(tree: Any, x: Any, above: Dict[int, int], root: Any) -> bool:
    """Is a copy of ``x`` in host RAM on its way (``l2_room.keep``)? With it goes what lies above it in the tree, has to leave as well and is on the disk alone."""
    from flliper.srt.mem_cache import l2_room

    path, n = [], x
    while n is not None and n is not root:
        if id(n) in above and kv_state(n) == "l3":
            path.append(n)
        n = getattr(n, "parent", None)
    try:
        return bool(l2_room.keep(tree, path, above))
    except Exception as exc:  # noqa: BLE001 -- the disk has it: it goes as before
        from flliper.srt import formhp_swallowed as _sw

        _sw.note("kv_rest_into_ram", exc, "the node leaves the card without a copy in host RAM, the disk has it")
        return False


def _demote(tree: Any, above: Dict[int, int], *, budget_ms: Optional[float] = None,
            clock: Callable[[], float] = time.perf_counter, stop_tokens: Optional[int] = None,
            spent_before_ms: float = 0.0, site: str = "above", l3_direct: bool = False, to_ram: bool = False) -> DownResult:
    """``l3_direct`` (formhp-leandirect-1202 (465), the IDLE lean shrink only): a CHILDLESS store-backed leaf (``l3_present``, no host copy) leaves through the
    tree's own L3 drop also where E1 says "room in the arena". The L2 way of review B3 -- publish the chain, demote at the next pass -- does nothing for such a
    node on the real tree: ``publish_unbacked_sweep`` skips ``l3_present`` (C2/R-5), measured Z1E89 02.12. (~60 passes a minute, issued=0 refused=0; after 120 s
    of idle 964 608 of 1 008 556 tokens still stood above a line of 73 216). A leaf WITH children stays (its host-only children's L2 copies are not all secured by
    L3; the caller hands the secured ones back -- ``pdflip_idle_passage`` -- and the leaf is childless at the next slice). Nothing un-secured leaves.

    ``to_ram`` (qwen-1228 FORMHP-KV-REST): nobody waits for these rows, so a store-backed leaf is copied into host RAM first where it finds a place (``l2_room.keep``), and leaves the L2 way when the copy is there. With no
    place it goes as above."""
    base, _m = _ct()
    t_build = clock()
    res = DownResult()
    res.above_tokens = sum(above.values())
    if not above:
        res.ms = (clock() - t_build) * 1e3
        return res
    root = tree.root_node

    def wanted(n: Any) -> bool:
        while n is not None and n is not root:
            if id(n) in above:
                return True
            n = getattr(n, "parent", None)
        return False

    leaves = getattr(tree, "evictable_device_leaves", None) or ()
    prio = tree.eviction_strategy.get_priority
    heap = [(prio(n), i, n) for i, n in enumerate(leaves) if wanted(n)]
    heapq.heapify(heap)
    seq = len(heap)
    # every component's key, as ``UnifiedRadixCache.evict`` builds it (``_evict_component_and_detach_lru`` adds per component)
    tracker = {ct: 0 for ct in (getattr(tree, "tree_components", None) or (base,))}
    tracker.setdefault(base, 0)
    seen = set()
    unsecured: List[Any] = []
    # review B2: the slice counts from HERE (the build -- tree walk, one device read -- is not the slice's), and every pass
    # tries at least one leaf: a cut without progress can no longer re-run the walk + sync at every tick
    t0 = clock()
    tried = 0
    while heap:
        if stop_tokens is not None and res.region_freed_tokens >= int(stop_tokens):
            break
        if tried and budget_ms and (clock() - t0) * 1e3 >= float(budget_ms):
            res.cut = True
            break
        _p, _i, x = heapq.heappop(heap)
        if id(x) in seen or x not in tree.evictable_device_leaves:
            continue
        seen.add(id(x))
        tried += 1
        kv = kv_state(x)
        if kv == "l3" and to_ram and _into_ram(tree, x, above, root):
            res.into_ram.append(x)
            res.kept_ids.append(getattr(x, "id", None))
            continue
        via_l3 = kv == "l3" and l3_drop_now(tree, x)
        direct = False
        if kv == "l3" and not via_l3 and l3_direct and not getattr(x, "children", None):
            via_l3 = direct = True  # (465) childless + store-backed, held by E1 only: the idle walk has no L2 way for it -- the drop, E1 lifted for this call
        if kv == "l3" and not via_l3:
            res.to_l2 += 1  # E1 room / host-only children: the L2 way (published below, demoted next pass)
            res.kept_ids.append(getattr(x, "id", None))
            unsecured.append(x)
            continue
        anc = anchor_state(tree, x, l3_path=via_l3)
        _v = getattr(_cd(x, base), "value", None)
        ntok = 0 if _v is None else len(_v)
        if kv == "unsecured":
            res.kept_unsecured += 1
            res.kept_unsecured_tokens += ntok
            res.kept_ids.append(getattr(x, "id", None))
            unsecured.append(x)
            continue
        if anc == "unsecured":
            res.kept_anchor += 1
            res.kept_ids.append(getattr(x, "id", None))
            unsecured.append(x)
            continue
        before = int(tracker.get(base, 0))
        # formhp-kvdowntag-1102: the chain is read BEFORE the eviction (an L3 drop detaches the node), for at most KVD_TAG_CAP nodes a pass
        kvd_smp = None
        if res.kvd_reads < KVD_TAG_CAP:
            try:
                from flliper.srt import formhp_reprefill as _rp

                if _rp.enabled():
                    res.kvd_reads += 1
                    kvd_smp = node_chain_samples(x, root, _rp.SAMPLE)
            except Exception:  # noqa: BLE001 -- an instrument
                kvd_smp = None
        if kv == "l2":
            tree._evict_device_leaf(x, tracker)
            ok = int(tracker.get(base, 0)) > before or bool(getattr(x, "evicted", False))
            res.demoted_l2 += int(ok)
        else:
            # store-backed (L3 copy, no host copy), childless, E1 lets it pass (l3_drop_now)
            if direct:
                tree._formhp_lean_direct = True  # read by the tree's E1 gate (_pdflip_l3_drop_under_pressure) for this one call
            try:
                ok = bool(tree._pdflip_l3_drop(x, tracker))
            finally:
                if direct:
                    tree._formhp_lean_direct = False
            res.demoted_l3 += int(ok)
            res.l3_direct += int(ok and direct)
        if not ok:
            res.kept_refused += 1
            res.kept_ids.append(getattr(x, "id", None))
            continue
        # what KV-DOWN did to the node: l2 = host copy kept; l3drop = store copy only; nocopy = neither copy stands after it
        if kv == "l2":
            tag = "l2" if (bool(getattr(x, "backuped", True)) or bool(getattr(x, "l3_present", False))) else "nocopy"
        else:
            tag = "l3drop" if via_l3 else "nocopy"
        try:
            from flliper.srt import formhp_reprefill as _rp2

            if kvd_smp is not None and _rp2.note_kvdown(None, tag, ntok, samples=kvd_smp[0], total=kvd_smp[1]):
                res.kvd_tagged += 1
            else:
                res.kvd_untagged += 1
        except Exception:  # noqa: BLE001 -- an instrument
            res.kvd_untagged += 1
        res.region_freed_tokens += int(above.get(id(x), 0))
        # formhp-hotfix-1111 (review R9 Lücke B): the caller may reuse ``above`` (lean shrink, LEAN_ABOVE_TTL_S) -- a demoted node leaves it now (after
        # its tokens are counted), so a prefix the preload brings back into the same node object within the TTL is not demoted again.
        above.pop(id(x), None)
        par = getattr(x, "parent", None)
        if par is not None and par is not root and par in tree.evictable_device_leaves and wanted(par):
            seq += 1
            heapq.heappush(heap, (prio(par), seq, par))
    if unsecured and publish_max() > 0:
        # P0C-PUBLISH-BUDGET: the publish is part of the slice -- what the demotion (and, for the steer's second demotion in one pass, the
        # first one: ``spent_before_ms``) left of it, at least publish_min_ms (None = unbounded)
        pub_budget = publish_budget_ms(budget_ms, (clock() - t0) * 1e3 + float(spent_before_ms))
        res.published, res.publish_why = _publish_chains(tree, unsecured, publish_max(), budget_ms=pub_budget, res=res, clock=clock, site=site)
    elif unsecured:
        _pub_blocked("publish_max", "FLLIPER_FORMHP_KV_DOWN_PUBLISH_MAX=0: the kept leaves wait for the turn-end / idle sweeps", len(unsecured))
    res.freed_tokens = int(tracker.get(base, 0))
    # what stays above: locked (a running request) or kept by name
    res.above_locked_tokens = max(0, res.above_tokens - res.freed_tokens)
    # review B5: no writing_check here -- _evict_device_leaf drains its own node's ack (_s108_drain_own); a blocking drain of
    # every write in flight (the 32 just published included) would sit outside the slice
    res.ms = (clock() - t_build) * 1e3
    return res


#: P0C-PUBLISH-BUDGET: the publish's state across passes (one tree per process on the Form B host), PER CALL SITE -- the pass's demotion above the
#: wanted stage ("above") and the steer's second demotion below it ("below") hand different leaf sets to the sweep, and a shared cursor / age table
#: was overwritten by whichever ran last (review 03.11. P2). Per site: ``cursor`` = the leaf of the chain the next pass of THAT site starts in,
#: ``age`` = per chain leaf the passes it waited without one node reached.
SITES = ("above", "below")
_PUB: Dict[str, Dict[str, Any]] = {k: {"cursor": None, "age": {}} for k in SITES}
_SAID: Dict[str, Any] = {}
FE_NAME = "kvdown-publish"
#: hypothesis (the plan's R2 target, 03.11.): the publish costs the slice's rest (>= the floor) + at most one node's claim, and with package 0 the room census
#: of the sweep's first node (review P7: 3.7 ms at 16384 secured slots, up to ~15 ms at 65536) -- the excess per pass is at most ONE node plus ONE census; boot A paid 830-970 ms
PUBLISH_TARGET_MS = 20.0
#: a chain unreached for more passes than this is named (starvation = the danger direction of a budget)
STARVE_PASSES = 8


def _reset_publish_state_for_tests() -> None:
    for k in SITES:
        _PUB[k] = {"cursor": None, "age": {}}
    _SAID.clear()


def _max_age() -> int:
    return max([max(v["age"].values()) for v in _PUB.values() if v["age"]] or [0])


def _pub_on(key: str, state: Any, msg: str, *args: Any) -> None:
    """One line per change of ``state`` of ``key`` (the first call included): ON / BLOCKED lines carry their inputs."""
    if _SAID.get(key) == state:
        return
    _SAID[key] = state
    logger.info(msg, *args)


def _pub_blocked(why: str, text: str, nodes: int) -> None:
    try:
        _pub_on("blocked", why, "P0C-PUBLISH BLOCKED reason=%s (%s) kept_nodes=%d", why, text, nodes)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _fe() -> Any:
    try:
        from flliper.srt import feature_effect as fe

        if FE_NAME not in fe._FEATURES:
            fe.register(FE_NAME, "publish_ms", PUBLISH_TARGET_MS, None, cost="one_clock_read_per_visited_node",
                        lower_is_better=True, physics_src="unknown(no_measured_floor_of_one_claim)", verdict_fn=_fe_verdict)
        return fe
    except Exception:  # noqa: BLE001 -- an instrument
        return None


def _fe_verdict(f: Any, win_s: float) -> Any:
    from flliper.srt import feature_effect as fe

    c = f.counters
    starve = int(c.get("starve_max", 0))
    passes = int(f.seen.get("metric", 0))
    extra = (f"passes={passes} cuts={int(c.get('cuts', 0))} nodes={int(c.get('nodes', 0))} walked={int(c.get('walked', 0))} "
             f"deferred={int(c.get('deferred', 0))} issued={int(c.get('issued', 0))} refused={int(c.get('refused', 0))} "
             f"arena_refused={int(c.get('arena_refused', 0))} starve_max_passes={starve} boot_said={int(c.get('boot_status', 0))}")
    if passes == 0:
        # formhp-fewirkung-1108: a window without a KV-DOWN pass still reads -- inactive with the boot's reason, idle when armed
        why0 = _BOOT_REASON.get(FE_NAME, "")
        if why0:
            return "inactive", f"inactive: {why0}", extra
        return "idle", "idle: armed, no publish pass in this window (a KV-DOWN pass without unsecured chain nodes publishes nothing)", extra
    v, why = fe.default_verdict(f, win_s)
    if starve > STARVE_PASSES:
        return "IMPL_GAP", f"a kept chain waited {starve} passes without one node reached (the rotation must serve every chain)", extra
    return v, why, extra


def _rotate_chains(chains: List[Tuple[int, List[Any]]], cursor: Optional[int]) -> List[Tuple[int, List[Any]]]:
    """The chains starting at the one the last cut pass stopped in (``cursor`` = its leaf's identity); an unknown cursor = the order as given."""
    if cursor is None:
        return chains
    for i, (lid, _nodes) in enumerate(chains):
        if lid == cursor:
            return chains[i:] + chains[:i]
    return chains


def _next_cursor(starts: List[Tuple[int, int]], walked: int) -> Optional[int]:
    """The leaf of the chain the next pass of this site starts in after a sweep cut at ``walked`` (the number of ``first`` nodes it reached).

    The chain that holds the first unreached node -- except when that is the chain this pass BEGAN with (``starts[0]``): its tail is unreached
    because the budget was too small for it, and starting there again would repeat the same prefix of the same chain for ever (a refused head chain of
    several nodes: review 03.11. P1, ten passes, always U0, the chains behind it never reached). The pass then moves on to the next chain with nodes of
    its own -- a real round robin: every cut advances at least one chain, a head chain that makes progress comes round again."""
    cur, st_cur = starts[0]
    for lid, st in starts:
        if st <= walked:
            cur, st_cur = lid, st
        else:
            break
    if st_cur == starts[0][1]:  # the first chain WITH nodes (a chain without any shares its start with the next one)
        for lid, st in starts:
            if st > st_cur:  # the next chain with nodes of its own
                return lid
    return cur


def _note_publish(res: Optional[DownResult], chains: List[Tuple[int, List[Any]]], starts: List[Tuple[int, int]], first_n: int, out: Dict[str, Any],
                  stopped: Optional[str], budget_ms: Optional[float], ms: float, issued: int, max_issue: int, site: str = "above") -> None:
    """Cursor, ages, the result fields, the ON line and FEATURE-EFFECT of one budgeted publish. Reads only; never raises."""
    try:
        walked = int(out.get("walked", 0) or 0)
        cut = stopped == "budget"
        st_site = _PUB[site]
        if cut and walked < first_n:
            # the first node the sweep did not reach: its chain is where the next pass of this site starts (not the one it began with, see _next_cursor)
            st_site["cursor"] = _next_cursor(starts, walked)
        else:
            st_site["cursor"] = None
        age = st_site["age"]
        live = {lid for lid, _ in starts}
        for lid in list(age):
            if lid not in live:
                del age[lid]
        for k, (lid, st) in enumerate(starts):
            nxt = starts[k + 1][1] if k + 1 < len(starts) else first_n
            if nxt <= st or st < walked:  # a chain with no node of its own, or one the sweep reached
                age.pop(lid, None)
            else:
                age[lid] = age.get(lid, 0) + 1
        starve = max(age.values()) if age else 0
        deferred = max(0, first_n - walked) if cut else 0
        refused = int(out.get("refused", 0) or 0)
        arena_refused = int(out.get("arena_refused", 0) or 0)
        if res is not None:
            res.publish_ms = ms
            res.publish_budget_ms = budget_ms
            res.publish_nodes = first_n
            res.publish_walked = walked
            res.publish_deferred = deferred
            res.publish_refused = refused
            res.publish_arena_refused = arena_refused
            res.publish_cut = cut
        if budget_ms is None:
            _pub_on("state", "off", "P0C-PUBLISH BLOCKED reason=switch_off (FLLIPER_FORMHP_KV_DOWN_PUBLISH_BUDGET=0: the publish is unbounded, "
                    "after the slice, as before) nodes=%d chains=%d", first_n, len(chains))
        else:
            _pub_on("state", "on", "P0C-PUBLISH ON the publish of the kept chains runs inside the slice (rotation: the next pass resumes at the first "
                    "unreached chain) inputs: budget_ms=%.1f slice_ms=%.1f min_ms=%.1f max_issue=%d chains=%d nodes=%d",
                    budget_ms, slice_ms(), publish_min_ms(), max_issue, len(chains), first_n)
        fe = _fe()
        if fe is not None:
            fe.observe(FE_NAME, float(ms))
            fe.count(FE_NAME, "nodes", first_n)
            fe.count(FE_NAME, "walked", walked)
            fe.count(FE_NAME, "deferred", deferred)
            fe.count(FE_NAME, "issued", issued)
            fe.count(FE_NAME, "refused", refused)
            fe.count(FE_NAME, "arena_refused", arena_refused)
            if cut:
                fe.count(FE_NAME, "cuts", 1)
            f = fe._FEATURES.get(FE_NAME)
            if f is not None and fe.on():
                with fe._LOCK:  # a max, not a sum: the longest wait of the window
                    f.counters["starve_max"] = max(float(f.counters.get("starve_max", 0)), float(starve))
        if starve > STARVE_PASSES:
            _pub_on("starve", starve // STARVE_PASSES, "P0C-PUBLISH STARVED a kept chain has waited %d passes without a node reached "
                    "(budget_ms=%s chains=%d nodes=%d walked=%d)", starve, "-" if budget_ms is None else "%.1f" % budget_ms, len(chains), first_n, walked)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _publish_chains(tree: Any, nodes: List[Any], max_issue: int, *, budget_ms: Optional[float] = None, res: Optional[DownResult] = None,
                    clock: Callable[[], float] = time.perf_counter, site: str = "above"):
    """The kept (un-secured) leaves' chains go to the tree's own publish, root first -- the L3-keep interface
    (wip/formhp-l3keep-1028, ``pdflip/d_kv_evict.py`` DKvEvictor: ``chain_root_first`` -> ``publish_unbacked_sweep(first=,
    chain_only=True)``; ``_evict_to_host`` only once ``host_value`` is set = the next pass here). A full L2 arena answers
    ``refused=arena_claim``: nothing is lost, the leaf stays on the card and the next pass asks again.

    P0C-PUBLISH-BUDGET: with ``budget_ms`` the sweep runs on its own wall clock (``publish_unbacked_sweep(clock=SweepClock)``: the sweep asks
    ``expired()`` before every node and ends with ``stopped=budget``), and the chains go in rotation -- the pass resumes at the chain the last cut
    pass did not reach, so what does not fit is the NEXT pass's and no chain stays behind the ones in front of it. ``budget_ms=None`` = the
    unbounded publish of before (chains in the order given)."""
    sweep = getattr(tree, "publish_unbacked_sweep", None)
    if not callable(sweep):
        return 0, "no publish_unbacked_sweep"
    from flliper.srt.pdflip.d_kv_evict import chain_root_first

    chains = [(id(n), [c for c in chain_root_first(tree, n) if not bool(getattr(c, "backuped", False))]) for n in nodes]
    if budget_ms is not None:
        chains = _rotate_chains(chains, _PUB[site]["cursor"])
    first, seen, starts = [], set(), []
    for lid, ch in chains:
        starts.append((lid, len(first)))
        for c in ch:
            if id(c) not in seen:
                seen.add(id(c))
                first.append(c)
    if not first:
        return 0, "chains backed (anchor only)"
    kw: Dict[str, Any] = {}
    if budget_ms is not None:
        from flliper.srt.pdflip.retain_publish import SweepClock

        kw["clock"] = SweepClock(float(budget_ms) / 1000.0, now=clock)
    t_pub = clock()
    try:
        out = sweep(max_issue=int(max_issue), first=first, chain_only=True, **kw) or {}
    except Exception as exc:  # noqa: BLE001 -- a publisher never takes the scheduler down; the leaves stay
        logger.warning("%s publish of %d chain node(s) raised %s: %s", MARK, len(first), type(exc).__name__, exc)
        return 0, f"raised {type(exc).__name__}"
    ms = (clock() - t_pub) * 1e3
    issued = int(out.get("issued", 0) or 0)
    _note_publish(res, chains, starts, len(first), out, out.get("stopped"), budget_ms, ms, issued, int(max_issue), site)
    why = ",".join(f"{k}={v}" for k, v in sorted(out.items()) if k != "issued" and isinstance(v, (int, str)))[:120]
    return issued, why


# ---------------------------------------------------------------------------------------------------------------------
# formhp-kvback-1030 Hebel 1 (b): the page move's guards and the draft mirror's carry
# ---------------------------------------------------------------------------------------------------------------------
BACK_MARK = "FORMHP-KV-BACK"


def _kv_back_on() -> bool:
    from flliper.srt.formhp_kv_elastic import kv_back_on

    return kv_back_on()


def _kv_back_retry_s() -> float:
    from flliper.srt.formhp_kv_elastic import kv_back_retry_s

    return kv_back_retry_s()


def _why_class(why: str) -> str:
    """A refusal's class for the counters: the text before the first ':' / '(' with the digits folded."""
    import re

    head = re.split(r"[:(]", str(why), maxsplit=1)[0]
    return re.sub(r"\d+", "N", head).strip()[:60] or "-"


def _move_blocker(sched: Any) -> Optional[str]:
    """Why no page may move NOW (a forward that reads pages the move does not fence), or None."""
    try:
        from flliper.srt import formhp_pdconc as _pdc

        if _pdc.side_read_active():
            return "a side read is live (its chunk forward runs on thread B)"
    except Exception:  # noqa: BLE001 -- no pdconc: no side read
        pass
    if getattr(sched, "chunked_req", None) is not None:
        return "a chunked prefill holds its prefix"
    lb = getattr(sched, "last_batch", None)
    fm = getattr(lb, "forward_mode", None)
    try:
        if fm is not None and bool(fm.is_extend()):
            return "an extend batch is in flight (its requests are not in the running batch yet)"
    except Exception:  # noqa: BLE001 -- unreadable mode: refuse
        return "the last batch's forward mode is unreadable"
    return None


# -- FEATURE-EFFECT kv-back-move (kvback-coalesce-1102): what one page move costs on the scheduler thread -------------------------------
#: boot 205826: ``move 589824->327680 moved_pages=3373 mib=2688 ms=4524`` (1.34 ms/page), boot 193243: 518 pages 865 ms (1.67 ms/page) --
#: steady per page, 0.6 GB/s: bookkeeping or a copy far below the card. Hypothesis: a move costs <= 0.05 ms per moved page (3373 pages
#: <= 170 ms, inside one decode round's slack). Physics per window: the index bookkeeping (``P`` token ids x 8 B x 4 passes: tree value
#: remap read+write, req_to_token remap, the lut) over a ~10 GB/s host memcpy plus the KV bytes of a page over the device copy rate
#: ``FLLIPER_KV_BACK_COPY_GBPS`` (default 800 GB/s: a 5090 copy reads and writes, ~half its 1.8 TB/s).
KV_BACK_MOVE_FEATURE = "kv-back-move"
KV_BACK_MOVE_TARGET_MS_PER_PAGE = 0.05
KV_BACK_MOVE_PHASES = ("survey", "plan", "evict", "counts", "exec", "carry", "sort", "floor")
_KV_BACK_INDEX_HOST_GBPS = 10.0


def _kv_back_copy_gbps() -> float:
    try:
        return max(1.0, float(os.environ.get("FLLIPER_KV_BACK_COPY_GBPS", "") or 800.0))
    except ValueError:
        return 800.0


def _kv_back_move_physics(f: Any, win_s: float):
    pages = float(f.counters.get("pages", 0.0))
    if pages <= 0:
        return None, "no_move_in_window"
    P = float(f.counters.get("page_size", 0.0)) / max(1.0, float(f.counters.get("moves", 1.0)))
    kv_b = float(f.counters.get("bytes", 0.0)) / pages
    idx_ms = P * 8.0 * 4.0 / (_KV_BACK_INDEX_HOST_GBPS * 1e9) * 1e3
    copy_ms = kv_b / (_kv_back_copy_gbps() * 1e9) * 1e3
    return idx_ms + copy_ms, (f"index {P:.0f} ids x 8 B x 4 / {_KV_BACK_INDEX_HOST_GBPS:.0f} GB/s ({idx_ms:.5f} ms) + kv {kv_b / 2**20:.2f} "
                              f"MiB/page / {_kv_back_copy_gbps():.0f} GB/s ({copy_ms:.5f} ms)")


def _kv_back_move_verdict(f: Any, win_s: float):
    from flliper.srt import feature_effect as fe

    c = f.counters
    parts = []
    for ph in KV_BACK_MOVE_PHASES:
        v = f.samples.get(ph + "_ms", [])
        if v:
            parts.append(f"{ph}={fe.fmt(fe.pct(v, 0.5))}/{fe.fmt(fe.pct(v, 0.9))}/{fe.fmt(max(v))}")
    mv = f.samples.get("move_ms", [])
    phys, _src = _kv_back_move_physics(f, win_s)
    extra = (f"physics_ms_per_page={'-' if phys is None else f'{phys:.5f}'} moves={int(c.get('moves', 0))} pages={int(c.get('pages', 0))} mib={c.get('bytes', 0.0) / 2**20:.0f} "
             f"move_ms_p50={fe.fmt(fe.pct(mv, 0.5))} move_ms_max={fe.fmt(max(mv) if mv else 0.0)} phases_ms={','.join(parts) or '-'}")
    if int(c.get("moves", 0)) == 0:
        # formhp-fewirkung-1108: a window without moves still reads -- inactive with the boot's reason, idle when the path could act
        why0 = _BOOT_REASON.get(KV_BACK_MOVE_FEATURE, "")
        if why0:
            return "inactive", f"inactive: {why0}", extra
        return "idle", "idle: armed, no page move was needed in this window", extra
    verdict, why = fe.default_verdict(f, win_s)
    return verdict, why, extra


def _kv_back_fe():
    try:
        from flliper.srt import feature_effect as fe

        if not fe.on():
            return None
        if KV_BACK_MOVE_FEATURE not in fe._FEATURES:
            fe.register(KV_BACK_MOVE_FEATURE, "ms_per_moved_page", KV_BACK_MOVE_TARGET_MS_PER_PAGE, None,
                        cost="instrument_only(phase_clocks)", lower_is_better=True,
                        physics_src="index_bookkeeping_memcpy+kv_bytes_at_device_copy_rate",
                        verdict_fn=_kv_back_move_verdict, physics_fn=_kv_back_move_physics)
        return fe
    except Exception:  # noqa: BLE001 -- an instrument
        return None


#: formhp-fewirkung-1108: why the stage path cannot act in THIS boot profile ("" = armed). Set once by ``note_boot_status``
#: at the machine's boot line; read by the verdicts of ``kv-back-move`` / ``kvdown-publish`` for their window lines.
_BOOT_REASON: Dict[str, str] = {}


def _publish_boot_reason(reason: str) -> str:
    """Why the budgeted publish cannot act in this boot profile. Only what really gates the pass counts: KVSTREAM (``install``
    refuses the compactor there) and the feature's own switches. ``FLLIPER_FORMHP_KV_BACK=0`` does NOT gate the publish
    (``install`` checks it nowhere -- only ``on()`` / ``formhp_kvstream_stage.active()``) -- there the record reads idle,
    not inactive. "" = armed."""
    if "KVSTREAM" in reason:
        return reason
    if not on():
        return "FLLIPER_FORMHP_KV_DOWN=0 (no compactor pass: nothing to publish inside)"
    if publish_max() <= 0:
        return "FLLIPER_FORMHP_KV_DOWN_PUBLISH_MAX=0 (the kept leaves wait for the turn-end / idle sweeps)"
    return ""


def note_boot_status(reason: str) -> None:
    """Once per boot, from the FORMHP-KV-BACK status line of ``formhp_kv_elastic.scheduler_tick``: book the stage path's
    state into the FEATURE-EFFECT records so EVERY boot profile closes with its own effect line -- a KVSTREAM boot that
    reports the paths off showed no feature reading at all, and the OFF status line is no measure of effect. With moves
    later on the record reads normally; with none, the window line says ``inactive: <reason>`` (or ``idle`` when the path
    could act but nothing was needed). Never raises."""
    try:
        _BOOT_REASON[KV_BACK_MOVE_FEATURE] = str(reason or "")
        fe = _kv_back_fe()
        if fe is not None:
            fe.count(KV_BACK_MOVE_FEATURE, "boot_status")
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    try:  # kvdown-publish (formhp-fewirkung-1108): the same reading for the budgeted publish of the kept chains
        _BOOT_REASON[FE_NAME] = _publish_boot_reason(str(reason or ""))
        fe = _fe()
        if fe is not None:
            fe.count(FE_NAME, "boot_status")
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def observe_kv_back_move(move_ms: float, pages: int, nbytes: int, page_size: int, phases: Dict[str, float]) -> None:
    """One completed page move: its scheduler-thread ms, pages, KV bytes and the phase clocks. Never raises."""
    fe = _kv_back_fe()
    if fe is None or pages <= 0:
        return
    try:
        for ph, v in phases.items():
            fe.observe(KV_BACK_MOVE_FEATURE, float(v), ph + "_ms")
        fe.observe(KV_BACK_MOVE_FEATURE, float(move_ms), "move_ms")
        fe.count(KV_BACK_MOVE_FEATURE, "moves")
        fe.count(KV_BACK_MOVE_FEATURE, "pages", int(pages))
        fe.count(KV_BACK_MOVE_FEATURE, "bytes", int(nbytes))
        fe.count(KV_BACK_MOVE_FEATURE, "page_size", int(page_size))
        fe.observe(KV_BACK_MOVE_FEATURE, float(move_ms) / float(pages))
    except Exception:  # noqa: BLE001
        pass


def _carry_mirrors(alloc: Any, src_pages: List[int], dst_pages: List[int], page: int) -> int:
    """The slot mirrors (DFlash window pool mapper) follow the move: free(dst) (a free page's stale key, harmless), then
    alias(src -> dst) and free(src) -- the mapper drains them in this order before its next translate. Returns how many."""
    if not src_pages:
        return 0
    from flliper.srt.pdflip import d_seat_vram as V

    owners = V.mirror_owners(alloc)
    if not owners:
        return 0
    import torch

    P = int(page)
    off = torch.arange(P, dtype=torch.int64)
    s = (torch.tensor([int(p) for p in src_pages], dtype=torch.int64)[:, None] * P + off).reshape(-1)
    d = (torch.tensor([int(p) for p in dst_pages], dtype=torch.int64)[:, None] * P + off).reshape(-1)
    n = 0
    for o in owners:
        dev = getattr(o, "device", None) or "cpu"
        ss, dd = s.to(dev), d.to(dev)
        o.on_global_free(dd)
        o.on_global_alias(ss, dd)
        o.on_global_free(ss)
        n += 1
    return n


# ---------------------------------------------------------------------------------------------------------------------
# the D-MEM-SCHED compactor of the Form B host
# ---------------------------------------------------------------------------------------------------------------------
class KvDown:
    """``MemSched.compactor`` for the Form B host: ``(want_stage_index, end, floor_tokens) -> new floor tokens | None``."""

    def __init__(self, sched: Any, ex: Any, ms: Any, clock: Optional[Callable[[], float]] = None):
        self.sched, self.ex, self.ms = sched, ex, ms
        self.clock = clock or getattr(ex, "clock", None) or time.monotonic  # the executor's clock (its hold windows)
        self.last_t: Optional[float] = None
        self.cut = False
        self.broken: Optional[str] = None
        self.counters = {"passes": 0, "held": 0, "demoted": 0, "freed_tokens": 0, "kept_unsecured": 0, "lowered": 0,
                         "steered": 0, "steer_skipped": 0, "steer_off": 0, "demoted_below": 0,
                         "room_len": 0, "room_read": 0}
        self._n_log = 0
        self._last_key = None
        # formhp-kvsteer-1028: the blocked shrink this pass steers new pages for -- {want, ex_tokens, page, limit_page}
        self.steer: Optional[Dict[str, int]] = None
        self._n_steer_log = 0
        # formhp-kvback-1030 Hebel 1 (b): page-move counters, refusals by class, the last refusal (key, class, time)
        self.counters.update({"moves": 0, "moved_pages": 0, "move_refused": 0, "move_skipped": 0})
        self.move_reasons: Dict[str, int] = {}
        self._move_refused_at: Optional[Tuple[Tuple[int, int], str, float]] = None
        # formhp-prefilloop-1030: steer yields to a starving extend allocation (the cap gives the mapped ids back)
        self.counters.update({"steer_yield": 0, "steer_yield_held": 0})
        self._yield_t: Optional[float] = None
        #: the wall clock of the pass's own measurements (the slice, the publish budget, the minute line's ms); tests replace it
        self.perf: Callable[[], float] = time.perf_counter
        self._pass_t0: Optional[float] = None  # the running pass's start on ``perf`` (the steer's demotion in the same pass books the slice's rest)
        # P0C-PUBLISH-BUDGET: the minute line's window (what the passes cost the scheduler thread, what the publish did)
        self._min_t0: Optional[float] = None
        self._min: Dict[str, float] = {}

    def _held(self, want_tokens: int) -> Optional[str]:
        ex = self.ex
        try:
            return ex.shrink_held() or ex.shrink_sustained(self.ms.stage_tokens, int(want_tokens))
        except Exception as exc:  # noqa: BLE001 -- no reading: hold (the pages stay, nothing is lost)
            return f"hold check failed: {type(exc).__name__}: {exc}"

    def __call__(self, want: int, end: bool, floor_tokens: int) -> Optional[int]:
        if not on() or self.broken:
            return None
        from flliper.srt import formhp_kvstream_stage as _kss

        if _kss.active():
            return None  # formhp-kvstreamstage-1105: under KVSTREAM no pass / steer / move (the stage stands at the top)
        from flliper.srt.pdflip.d_seat_vram import KvCopyCorruption

        try:
            return self._pass(want, end, floor_tokens)
        except KvCopyCorruption:
            raise   # P0F v3 (review B2): corrupted live KV is the scheduler's death path, never "KV-DOWN OFF for this boot"
        except Exception as exc:  # noqa: BLE001 -- review B1: never through MemSched into the executor's BROKEN path
            self.broken = f"{type(exc).__name__}: {exc}"
            self.ms.compactor = None
            logger.error("%s OFF for this boot (%s): the KV stage shrinks only as far as the live floor allows (the "
                         "pre-1028 form); the KV elastic itself stays on", MARK, self.broken, exc_info=True)
            return None

    def _pass(self, want: int, end: bool, floor_tokens: int) -> Optional[int]:
        from flliper.srt.pdflip import d_seat_vram as V

        want_tokens = int(self.ms.stage_tokens[int(want)])
        if want_tokens >= int(self.ex.tokens):
            return None
        now = float(self.clock())
        if not end and not self.cut and self.last_t is not None and now - self.last_t < every_s():
            return None
        held = self._held(want_tokens)
        if held:
            self.counters["held"] += 1
            n = self.counters["held"]
            if n <= 4 or (n & (n - 1)) == 0:
                logger.info("%s held %d->%d: %s (held=%d) -- the cached pages stay on the card while the stage stays",
                            MARK, int(self.ex.tokens), want_tokens, held, n)
            return None
        tree = getattr(self.sched, "tree_cache", None)
        alloc = V._kv_allocator(self.sched)
        if tree is None or alloc is None or getattr(tree, "root_node", None) is None:
            return None
        stop = getattr(self.ex, "ahead_stop", None)
        why = stop() if callable(stop) else None
        if why:
            # review B6: the shrink after this pass would be refused (the copy-down is finishing a batch) -- demote nothing
            self.last_t = now
            return None
        page = max(1, V._page_size(self.sched))
        # page ids are 1-based; page p holds slots [p * page, (p + 1) * page); the stage keeps pages 1 .. want/page
        limit_slot = (want_tokens // page + 1) * page
        self.last_t = now
        self.counters["passes"] += 1
        t_pass0 = self._pass_t0 = self.perf()
        res = demote_above(tree, limit_slot, budget_ms=slice_ms() or None, clock=self.perf)
        self.cut = bool(res.cut) and (res.demoted_l2 + res.demoted_l3) > 0  # B2: only a cut WITH progress skips the gap
        self.counters["demoted"] += res.demoted_l2 + res.demoted_l3
        self.counters["freed_tokens"] += res.freed_tokens
        self.counters["kept_unsecured"] += res.kept_unsecured
        if res.freed_tokens:
            sort = getattr(alloc, "merge_and_sort_free", None)
            if callable(sort):
                sort()  # new pages from the low ids: the ones the shrink keeps
        floor = int(V.max_live_page(alloc)) * page
        if floor > want_tokens and _kv_back_on():
            # formhp-kvback-1030 Hebel 1 (b): what still holds the floor after the demotion is locked -- a running request's
            # pages (formb204pd: "above=17472 (locked/kept 17472)", the agents' shared prompt, re-locked by
            # every turn and never drained): those pages MOVE down (copy + re-point), the shrink follows the new floor
            mv = self._move_locked(tree, alloc, want_tokens, page, int(floor), bool(end))
            if mv is not None:
                floor = int(mv)
        if floor < int(floor_tokens):
            self.counters["lowered"] += 1
        if floor > want_tokens:
            self._steer(tree, alloc, want_tokens, page, limit_slot)
        self._pass_t0 = None
        self._minute(now, res, (self.perf() - t_pass0) * 1e3)
        key = (want_tokens, floor, res.demoted_l2 + res.demoted_l3, res.kept_unsecured, res.kept_anchor, res.published)
        if key != self._last_key:
            self._last_key = key
            self._n_log += 1
            if self._n_log <= _LOG_FIRST or (self._n_log & (self._n_log - 1)) == 0 or res.freed_tokens:
                logger.info(
                    "%s pass %d->%d floor %d->%d end=%d demoted l2=%d l3=%d freed=%d above=%d (locked/kept %d) "
                    "kept_unsecured=%d/%d tokens kept_anchor=%d refused=%d to_l2=%d published=%d (%s) cut=%d ms=%.1f "
                    "publish_ms=%.1f/%s deferred=%d/%d ids=%s reprefill_tags=%d/%d -- "
                    "cached tree pages "
                    "above the wanted stage go to L2/L3 (nothing un-secured leaves); the shrink follows the new floor",
                    MARK, int(self.ex.tokens), want_tokens, int(floor_tokens), floor, int(bool(end)), res.demoted_l2,
                    res.demoted_l3, res.freed_tokens, res.above_tokens, res.above_locked_tokens, res.kept_unsecured,
                    res.kept_unsecured_tokens, res.kept_anchor, res.kept_refused, res.to_l2, res.published, res.publish_why or "-",
                    int(res.cut), res.ms, res.publish_ms,
                    "-" if res.publish_budget_ms is None else "%.1f" % res.publish_budget_ms, res.publish_deferred, res.publish_nodes,
                    res.kept_ids[:8], res.kvd_tagged, res.kvd_tagged + res.kvd_untagged)
        return floor

    def _acc_publish(self, res: DownResult) -> None:
        """The publish side of one demotion (the pass's own and the steer's second one) into the minute window."""
        m = self._min
        m["publish_ms"] = m.get("publish_ms", 0.0) + res.publish_ms
        m["cuts"] = m.get("cuts", 0) + int(res.publish_cut)
        m["nodes"] = m.get("nodes", 0) + res.publish_nodes
        m["deferred"] = m.get("deferred", 0) + res.publish_deferred
        m["issued"] = m.get("issued", 0) + res.published
        m["refused"] = m.get("refused", 0) + res.publish_refused
        m["arena_refused"] = m.get("arena_refused", 0) + res.publish_arena_refused

    def _minute(self, now: float, res: DownResult, pass_ms: float) -> None:
        """P0C-PUBLISH-BUDGET: the pass line above prints only on a changed key (boot A: the last one, ``ms=281.6``, the storm after
        it in no KV-DOWN line); this sums EVERY pass into one line per ``minute_s()`` -- passes, the ms they cost the scheduler thread, the
        publish's share, cuts, deferred nodes, refused. Never raises."""
        try:
            w = minute_s()
            if w <= 0:
                return
            m = self._min
            if self._min_t0 is None:
                self._min_t0 = now
            m["passes"] = m.get("passes", 0) + 1
            m["ms"] = m.get("ms", 0.0) + pass_ms
            m["ms_max"] = max(m.get("ms_max", 0.0), pass_ms)
            self._acc_publish(res)
            m["refused"] = m.get("refused", 0) + res.kept_refused
            m["kept_unsecured"] = m.get("kept_unsecured", 0) + res.kept_unsecured
            m["demoted"] = m.get("demoted", 0) + res.demoted_l2 + res.demoted_l3
            if now - self._min_t0 < w:
                return
            win = now - self._min_t0
            logger.info(
                "%s minute window_s=%.0f passes=%d pass_ms_sum=%.1f pass_ms_max=%.1f (%.2f%% of the window) publish_ms_sum=%.1f publish_cuts=%d "
                "publish_nodes=%d deferred=%d published=%d refused=%d arena_refused=%d kept_unsecured=%d demoted=%d budget=%s "
                "(slice_ms=%.1f min_ms=%.1f) starve_max_passes=%d -- every pass of the window, not only a changed key",
                MARK, win, int(m["passes"]), m["ms"], m["ms_max"], 100.0 * m["ms"] / max(1e-9, win * 1e3), m["publish_ms"], int(m["cuts"]),
                int(m["nodes"]), int(m["deferred"]), int(m["issued"]), int(m["refused"]), int(m["arena_refused"]), int(m["kept_unsecured"]),
                int(m["demoted"]), "ON" if publish_budget_on() else "OFF", slice_ms(), publish_min_ms(),
                _max_age())
            self._min_t0 = now
            self._min = {}
        except Exception:  # noqa: BLE001 -- an instrument
            pass


    # -- formhp-kvback-1030 Hebel 1 (b): the locked pages above the wanted stage move down ----------------------------------
    def _move_refused(self, key: Tuple[int, int], why: str, end: bool) -> None:
        cls = _why_class(why)
        n = self.move_reasons[cls] = self.move_reasons.get(cls, 0) + 1
        self.counters["move_refused"] += 1
        self._move_refused_at = (key, cls, float(self.clock()))
        if n <= 4 or (n & (n - 1)) == 0:
            logger.info("%s move-refused %d->%d: %s (class=%s n=%d refused=%d end=%d) -- nothing moved, the shrink waits "
                        "on the live floor (FORMHP-KV-DOWN steer)", BACK_MARK, key[0], key[1], why, cls, n,
                        self.counters["move_refused"], int(end))

    def _move_locked(self, tree: Any, alloc: Any, want_tokens: int, page: int, floor: int, end: bool) -> Optional[int]:
        """The pages above ``want_tokens`` that only RUNNING decode requests (their tree locks) and in-flight write-throughs
        hold go to free pages below, in every token-indexed KV buffer of this rank -- the target pool and any draft pool at
        global page ids (``d_seat_vram.kv_page_buffers``); the DFlash window pool's rows stay where they are and its mapper
        re-keys them (free(dst), alias(src -> dst), free(src): one ordered queue). The tree nodes' values, the requests'
        ``req_to_token`` rows and ``prefix_indices`` are re-pointed; the sources go back to the allocator. Prior art taken
        whole: S77-A/S112 KV-COMPACT (``pdflip/d_kv_compact``: survey, ``plan_for``, ``execute_evicts``/``execute_moves``,
        fenced against the KV streams), single rank -- the Form B host owns the KV alone, no group vote.

        Fail-closed, named (``FORMHP-KV-BACK move-refused``): a side read live, a chunked prefill or an extend batch in
        flight, any page above held outside the tree or by a lock the running decode batch does not explain (a pin), a
        buffer the move cannot follow, a store hand-off, no room below. Returns the new floor (tokens) or None."""
        from flliper.srt.pdflip import d_kv_compact as KC
        from flliper.srt.pdflip import d_seat_vram as V

        key = (int(self.ex.tokens), int(want_tokens))
        last = self._move_refused_at
        if (not end and last is not None and last[0] == key
                and float(self.clock()) - last[2] < _kv_back_retry_s()):
            self.counters["move_skipped"] += 1
            return None
        sched = self.sched
        why = _move_blocker(sched)
        if why:
            self._move_refused(key, why, end)
            return None
        t0 = time.perf_counter()
        bufs, why = V.kv_page_buffers(sched, mirror_carry=True)
        if why is not None:
            self._move_refused(key, f"buffers: {why}", end)
            return None
        try:
            copier = V.KvPageCopier.from_buffers(bufs, page)
        except V.KvCopyRefused as exc:
            self._move_refused(key, f"copier: {exc}", end)
            return None
        B = int(want_tokens) // int(page)
        ph: Dict[str, float] = {}  # kv-back-move phase clocks (FEATURE-EFFECT kv-back-move, kvback-coalesce-1102)
        tp = time.perf_counter()
        rtt = getattr(V._req_pool(sched), "req_to_token", None)
        run = V._kv_compact_running(sched) if rtt is not None else ()
        sv = KC.survey(tree, alloc, page, B, running=run, req_to_token=rtt, snap=None, store_ok=False)
        tq = time.perf_counter()
        ph["survey"] = (tq - tp) * 1e3
        plan, pwhy = KC.plan_for(sv, B)
        tp = time.perf_counter()
        ph["plan"] = (tp - tq) * 1e3
        if plan is None:
            self._move_refused(key, pwhy or "no plan", end)
            return None
        if plan.staged:
            self._move_refused(key, "the room needs a store hand-off (Form A's S39 drop) -- not on the Form B host", end)
            return None
        if not plan.moves and not plan.evicts:
            return int(V.max_live_page(alloc)) * page
        evicted = (0, 0)
        try:
            tp = time.perf_counter()
            if plan.evict_first:
                evicted = KC.execute_evicts(tree, plan)  # backed idle device leaves (host copy kept), leaf first
            tq = time.perf_counter()
            ph["evict"] = (tq - tp) * 1e3
            src = [p for _m, sp, _d in plan.moves for p in sp]
            dst = [p for _m, _s, dp in plan.moves for p in dp]
            counts = KC._take_counts(None, alloc, dst, ())  # the live lists after the evictions (host-known lengths)
            tp = time.perf_counter()
            ph["counts"] = (tp - tq) * 1e3
            res = KC.execute_moves(tree, alloc, plan, copier, remap_refs=V._kv_compact_remap_requests(sched, page, sv),
                                   streams=V._kv_streams(sched), counts=counts)
            ph["exec"] = (time.perf_counter() - tp) * 1e3
        except KC.CompactRefused as exc:
            self._move_refused(key, f"execute: {exc}", end)
            return int(V.max_live_page(alloc)) * page if evicted[0] else None
        tp = time.perf_counter()
        carried = _carry_mirrors(alloc, src, dst, page)
        tq = time.perf_counter()
        ph["carry"] = (tq - tp) * 1e3
        sort = getattr(alloc, "merge_and_sort_free", None)
        if callable(sort):
            sort()  # the sources are free again: new pages from the low ids (the ones the shrink keeps)
        tp = time.perf_counter()
        ph["sort"] = (tp - tq) * 1e3
        new_floor = int(V.max_live_page(alloc)) * page
        ph["floor"] = (time.perf_counter() - tp) * 1e3
        move_ms = (time.perf_counter() - t0) * 1e3
        observe_kv_back_move(move_ms, int(res.moved_pages), int(res.bytes), int(page), ph)
        self.counters["moves"] += 1
        self.counters["moved_pages"] += int(res.moved_pages)
        self._move_refused_at = None
        logger.info("%s move %d->%d floor %d->%d moved_pages=%d (%d tokens) nodes=%d req_rows=%d evicted=%d/%d tokens "
                    "draft_mirrors=%d mib=%.1f ms=%.1f (moves=%d) phases_ms=%s -- the locked pages above the wanted stage went "
                    "below it; the shrink follows the new floor", BACK_MARK, key[0], key[1], int(floor), new_floor,
                    int(res.moved_pages), int(res.moved_pages) * int(page), int(res.moved_nodes), int(res.remapped_rows),
                    int(evicted[0]), int(evicted[1]), carried, int(res.bytes) / 2**20, move_ms,
                    self.counters["moves"], ",".join(f"{k}:{v:.1f}" for k, v in ph.items()))
        return new_floor

    # -- formhp-kvsteer-1028: new pages below the wanted stage while its shrink is blocked ---------------------------------
    def _steer_log(self, msg: str, *args: Any) -> None:
        self._n_steer_log += 1
        n = self._n_steer_log
        if n <= _LOG_FIRST or (n & (n - 1)) == 0:
            logger.info(msg, *args)

    def _room_below(self, tree: Any, alloc: Any, page: int, limit_page: int, limit_slot: int) -> Tuple[int, int]:
        """(free tokens below the wanted stage after freeing what it takes, tokens demoted below for it): the free pages
        there first; short of one reaction's growth (``air``), secured cached leaves with pages there go (coldest first)."""
        air = max(1, int(getattr(self.ms, "air_tokens", 0) or 0))
        # formhp-kvsync-1028 (review of 311500633): the guard comes here every round while the room below is short --
        # free_below_pages copies both free lists to the host (a device -> host sync on the scheduler thread). Under the
        # steer's own armed cap the lists' length is the same number without a read; the first steer (cap still at the
        # mapped stage, ids above in the lists) reads as before.
        if _capped_at(alloc, limit_page):
            self.counters["room_len"] += 1
            free = _free_list_pages(alloc) * page
        else:
            self.counters["room_read"] += 1
            free = free_below_pages(alloc, limit_page) * page
        if free >= air:
            return free, 0
        t_pass0 = self._pass_t0
        res = demote_below(tree, limit_slot, air - free, budget_ms=slice_ms() or None, clock=self.perf,
                           spent_before_ms=0.0 if t_pass0 is None else (self.perf() - t_pass0) * 1e3)
        try:
            self._acc_publish(res)  # the steer's demotion publishes inside the same slice (``spent_before_ms``)
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        if res.freed_tokens:
            self.counters["demoted_below"] += res.demoted_l2 + res.demoted_l3
            sort = getattr(alloc, "merge_and_sort_free", None)
            if callable(sort):
                sort()
        return free + int(res.region_freed_tokens), int(res.region_freed_tokens)

    def _steer(self, tree: Any, alloc: Any, want_tokens: int, page: int, limit_slot: int) -> None:
        """A shrink to ``want_tokens`` stays blocked by pages above it that requests still hold (formb154:
        ``KV-DOWN pass 131072->72768 floor 131072->131072 ... locked/kept 15616``, 18 passes). MemSched's contract for a
        PENDING shrink is that the caller caps new pages below the wanted stage (``MemSched.step``); Form B's tick kept the
        cap at the mapped stage, so every new turn's pages came from the free ids above again and the locked set above never
        ran out (the agents' prefixes, re-locked turn after turn): the stage held 131072 for a ~26k need and the 5090 kept
        ~528 expert slots fewer (bs6 53.7 ms/round against 36.1 fresh). Here the allocator cap goes to the wanted stage
        while there is room below for one reaction (``air``: a chunk + a decode round of every seat) -- free pages there,
        else secured cached leaves demoted there first; the pages above drain as their holders end, and the next pass
        gets through. No room below even then: the cap stays at the mapped stage (new pages may land above), named."""
        if not steer_on():
            return
        if not any(hasattr(getattr(alloc, n, None), "numel") for n in ("free_pages", "release_pages")):
            return  # an allocator without free lists: the room below is unknown -- nothing is steered, nothing demoted
        from flliper.srt.pdflip import d_seat_vram as V

        if self._yield_t is not None and self.steer is None:
            since = float(self.clock()) - float(self._yield_t)
            if since < steer_yield_hold_s():
                # formhp-prefilloop-1030: an extend allocation starved under this steer a moment ago -- the room below
                # is the binding term now; the pages stay where the mapped stage allows them until the hold ends
                self.counters["steer_yield_held"] += 1
                self._steer_log("%s steer held %d->%d: an extend allocation found no pages below the wanted stage "
                                "%.1f s ago (yield hold %.1f s, held=%d)", MARK, int(self.ex.tokens), int(want_tokens),
                                since, steer_yield_hold_s(), self.counters["steer_yield_held"])
                return

        limit_page = int(want_tokens) // page
        free, demoted = self._room_below(tree, alloc, page, limit_page, limit_slot)
        air = max(1, int(getattr(self.ms, "air_tokens", 0) or 0))
        if free >= air:
            if (self.steer is None or self.steer["want"] != int(want_tokens)
                    or self.steer["ex_tokens"] != int(self.ex.tokens)):  # a new steer, or the stage moved under it
                self.counters["steered"] += 1
                self._steer_log("%s steer %d->%d: new pages below the wanted stage (cap %d pages; free below %d tokens, "
                                "demoted below %d, air %d) -- the pages above drain as their requests end (steered=%d)",
                                MARK, int(self.ex.tokens), int(want_tokens), limit_page, free, demoted, air,
                                self.counters["steered"])
            V._engage_kv_cap(alloc, int(want_tokens), page)
            self.steer = {"want": int(want_tokens), "ex_tokens": int(self.ex.tokens), "page": int(page),
                          "limit_page": limit_page}
            return
        self.counters["steer_skipped"] += 1
        self._steer_log("%s steer-skip %d->%d: free below %d tokens < air %d and nothing secured left to demote there -- "
                        "new pages may land above the wanted stage (cap stays at the mapped stage; skipped=%d)",
                        MARK, int(self.ex.tokens), int(want_tokens), free, air, self.counters["steer_skipped"])
        self._unsteer("no room below", V, alloc)

    def _unsteer(self, why: str, V: Any, alloc: Any) -> None:
        st, self.steer = self.steer, None
        if st is None:
            return
        self.counters["steer_off"] += 1
        if int(self.ex.tokens) == int(st["ex_tokens"]):
            V._engage_kv_cap(alloc, int(self.ex.tokens), int(st["page"]))  # back to the mapped stage
        self._steer_log("%s steer off %d->%d: %s -- new pages may come from the whole mapped stage again (off=%d; room below "
                        "counted len=%d read=%d)", MARK, int(self.ex.tokens), int(st["want"]), why, self.counters["steer_off"],
                        self.counters["room_len"], self.counters["room_read"])

    def extend_relief(self, num_tokens: int) -> int:
        """formhp-prefilloop-1030: the rank-local extend relief (``mem_cache.common._attempt_extend_relief``) of the steer.

        formb205 TP0: the steer had the allocator cap at the wanted stage 458752 (page 7168) while the stage
        524288 was MAPPED; 60288 free, mapped token ids above it were withheld, the room below was 0 after a same-pass
        load-back (25024 rows) -- the guard runs once per tick and ``air`` (24..72 tokens) counts neither the load-back
        nor the extend -- and the 178-token prefill raised PrefillOutOfPages. The steer's own contract ("never starves a
        round ... never a refusal or a stall", :meth:`guard`) is kept HERE, at the allocation that starves: the cap goes
        back to the mapped stage (``_unsteer``), the withheld ids return to the free lists, the caller retries. Returns
        the tokens the pool gained (0 = nothing steered, or the stage moved under the steer: its cap is the tick's)."""
        st = self.steer
        if st is None or not steer_yield_on():
            return 0
        from flliper.srt.mem_cache.common import payable_size
        from flliper.srt.pdflip import d_seat_vram as V

        alloc = V._kv_allocator(self.sched)
        if alloc is None:
            return 0
        if int(self.ex.tokens) != int(st["ex_tokens"]):
            self.steer = None  # the stage moved: the tick engaged its own cap (ids above it are not mapped)
            return 0
        before = payable_size(alloc)
        withheld = int(getattr(alloc, "residency_withheld_slots", 0) or 0)
        self._unsteer(f"an extend allocation of {int(num_tokens)} tokens found no pages below the wanted stage", V,
                      alloc)
        gained = max(0, payable_size(alloc) - before)
        self._yield_t = float(self.clock())
        self.counters["steer_yield"] += 1
        n = self.counters["steer_yield"]
        if n <= _LOG_FIRST or (n & (n - 1)) == 0:
            logger.warning(
                "%s steer-yield %d->%d need=%d withheld=%d gained=%d (n=%d): an extend allocation found no pages below "
                "the wanted stage, so the steer's cap went back to the mapped stage and the mapped ids above came back "
                "to the free lists -- the steer is a preference, never a wall (no new steer for %.1f s)",
                MARK, int(self.ex.tokens), int(st["want"]), int(num_tokens), withheld, gained, n, steer_yield_hold_s())
        return gained

    def guard(self) -> None:
        """Every tick after ``MemSched.step``: the steer ends with its shrink (done, or no longer wanted -- the tick's own
        grow / shrink sets the cap then) and never starves a round: short of ``air`` free below, secured leaves there go
        first; none left, the cap goes back to the mapped stage (named) -- never a refusal or a stall."""
        st = self.steer
        if st is None:
            return
        from flliper.srt.pdflip import d_seat_vram as V

        alloc = V._kv_allocator(self.sched)
        if alloc is None:
            self.steer = None
            return
        if int(self.ex.tokens) != int(st["ex_tokens"]):
            self.steer = None  # the stage moved: the tick engaged its own cap
            return
        pend = getattr(self.ms, "pending", None)
        if pend is None or int(self.ms.stage_tokens[int(pend)]) != int(st["want"]):
            self._unsteer("the shrink is no longer pending", V, alloc)
            return
        page = int(st["page"])
        air = max(1, int(getattr(self.ms, "air_tokens", 0) or 0))
        if _free_list_pages(alloc) * page >= air:
            # under the cap every id above the wanted stage is withheld: the free lists' LENGTH is the room below (no
            # device read per tick -- NF y6k: a floor read every round was 32 % of the D-TP0 scheduler)
            return
        tree = getattr(self.sched, "tree_cache", None)
        free = 0
        if tree is not None and getattr(tree, "root_node", None) is not None:
            free, _d = self._room_below(tree, alloc, page, int(st["limit_page"]), (int(st["limit_page"]) + 1) * page)
        if free < air:
            self._unsteer(f"free below {free} tokens < air {air}, nothing secured left to demote there", V, alloc)


def install(sched: Any, ex: Any, ms: Any) -> Optional[KvDown]:
    """Give the Form B host's MemSched its compactor (idempotent). None when switched off -- and under KVSTREAM
    (formhp-kvstreamstage-1105: the stage is fixed at the top, FORMHP-KV-DOWN/BACK OFF)."""
    from flliper.srt import formhp_kvstream_stage as _kss

    if not on() or _kss.active():
        ms.compactor = None
        return None
    kd = getattr(ms, "_formhp_kv_down", None)
    if kd is None or kd.ex is not ex or kd.sched is not sched:
        kd = KvDown(sched, ex, ms)
        ms._formhp_kv_down = kd
    ms.compactor = kd
    _register_steer_yield(kd)
    return kd


#: formhp-prefilloop-1030: the KvDown whose steer the extend relief may lift (the last one installed; the Form B host has
#: one MemSched). The provider is a module function, so the registry holds ONE entry and never a stale KvDown.
_ACTIVE: List[KvDown] = []


def _steer_yield_relief(num_tokens: int) -> int:
    kd = _ACTIVE[0] if _ACTIVE else None
    if kd is None or kd.broken or getattr(kd.ms, "compactor", None) is not kd:
        return 0
    return kd.extend_relief(int(num_tokens))


def _register_steer_yield(kd: KvDown) -> None:
    _ACTIVE[:] = [kd]
    if not steer_yield_on():
        return
    try:
        from flliper.srt.mem_cache.common import register_extend_relief_provider

        register_extend_relief_provider(_steer_yield_relief)  # idempotent (same function object)
    except Exception:  # noqa: BLE001 -- without the provider the steer behaves as before (the paged #790 rung still peels)
        logger.warning("%s steer-yield provider not registered", MARK, exc_info=True)
