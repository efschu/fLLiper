"""MAMBA-EVICT-PROBE-1024 (#228b): every device Mamba state that leaves the tree, named.

THE GAP. #224 (done/reprice-rest-1024.md, case pdflip-22-194, 27B nvfp4duo 93eae72472, boot 1024_012625, D TP0):
the front's D-PROBE saw ``device=124928`` (the turn-end state of pdflip-22-176, ``#59 FINISH-TRACK
cache_len=124928``); one second later the admission read ``PDFLIP ANCHOR-ONLY-READ depth=124928
anchor_was=119552 how=store_miss_unsecured`` -- the state was gone from the device and no tier held a copy (mamba
arena 112/112). u became 6259, the request went RESUME-VIA-P, P computed 2163 tokens where D would have computed 883.
WHO dropped the state is not in the log: the D log has second resolution, the #1469 notes stop after 600 lines per
process, ``PDFLIP-ANCHOR-LOST at=evict`` (K15) covers only the internal-tombstone branch and stops after 32, and the
leaf branch (``_evict_device_leaf`` -> ``_evict_to_host`` of an already KV-backed leaf) names nothing at all. A fix
from that log would be a guess.

THE MEASUREMENT. One funnel sees every node-level device Mamba free of the unified tree:
``UnifiedRadixCache._evict_component_and_detach_lru`` (``MambaComponent.evict_component`` is only reached through it
for the DEVICE layer). Two side doors null a node's device value without it and call :func:`note` with an explicit
site: the #1055 reclaim pass (``_disown_reclaimed_value``) and the L1.5 sleep remap (``l15_bind``). A tree reset
(``_reset_full`` / ``reset_keep``) is one :func:`note_reset` line.

Per event (cheap, every event): the site, classified from the caller chain (frame names, no I/O), and whether a copy
of the state survives -- the node's Mamba host value, or the store's own answer for its last page hash
(``ArenaMambaPoolHost.anchor_held``: a COMPLETE arena slot or the #1459 L3 index, memory only), or the
``pdflip_anchor_secured`` mark where the store cannot answer. Counted per site.

Lines, volume bounded:
  * ``MAMBA-EVICT-UNSECURED`` -- one line per eviction WITHOUT a surviving copy (the event that costs tokens), with
    an absolute ms timestamp (``t_ms``, epoch, joinable with the front's ms clock), node, token depth, site + caller
    chain, the anchor's rid, the turn-end/park/S108 marks, the arena fill (complete/pinned/slots) and the device pool,
    and ``alt_secured`` = how many OTHER unlocked device Mamba states on the LRU did have a copy (a loss-free victim
    existed). Token bucket (sustained :data:`UNSECURED_RATE_PER_S`, burst :data:`UNSECURED_BURST`); a suppressed line
    is counted, never its event.
  * ``MAMBA-EVICT-SUMMARY`` -- at most one line per :data:`WINDOW_S` with evictions: n / secured / unsecured /
    suppressed per site, plus cumulative totals. Emitted by the first eviction after the window closed (no timer
    thread: a quiet tree prints nothing; the cumulative totals on the next line include everything).
  * ``MAMBA-EVICT-BULK site=reset|reset_keep|...`` -- one line per tree reset with device states, LRU-listed
    secured/unsecured and locked counts.

Rank: every rank logs its own events (the logger prefix names the rank); no collective, no cross-rank agreement is
asked for -- an instrument (RULES R11: the front decides; this decides nothing).

Switch: ``FLLIPER_MAMBA_EVICT_PROBE`` (default ON); ``0`` = silent.
Behaviour: none. Every entry point swallows its own exceptions (an instrument never breaks an eviction).
"""

from __future__ import annotations

import logging
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from flliper.srt.mem_cache.home_stream import FRAME

logger = logging.getLogger(__name__)

LOG_UNSECURED = "MAMBA-EVICT-UNSECURED"
LOG_SUMMARY = "MAMBA-EVICT-SUMMARY"
LOG_BULK = "MAMBA-EVICT-BULK"
LOG_CAP_TAKE = "PATH-CAP-TAKE"

#: one summary line per window at most (seconds)
WINDOW_S = 10.0
#: single UNSECURED lines: sustained rate and burst of the token bucket
UNSECURED_RATE_PER_S = 4.0
UNSECURED_BURST = 16.0
#: caller frames walked for the site / printed in ``via=``
CHAIN_DEPTH = 18
VIA_NAMES = 7
#: LRU nodes walked for ``alt_secured`` (only on a printed UNSECURED line)
ALT_WALK_CAP = 4096

#: frames that are the eviction MECHANISM, never its reason: skipped when the site is named
MECHANISM = frozenset({
    "note_device_evict", "_evict_component_and_detach_lru", "evict_component", "_cascade_evict",
    "_evict_to_host", "_evict_device_leaf", "drive_eviction", "evict", "_evict_impl",
    # END-ANCHOR-GUARD-1024 (#231): the two-pass drives' own frames (mamba drive pass / interior tombstone, full peel)
    "_drive_eviction_pass", "_tombstone_interior", "_peel", "_peel_heap",
    # fLLiper line: mamba_component.py drives its LRU walk in _drive_eviction_walk -- same family, same reason
    "_drive_eviction_walk",
    "_iteratively_delete_tombstone_leaf", "_evict_host_leaf", "_for_each_component_lru", "wrapper",
    "inner", "_wrapped", "timed", "__call__", "<lambda>", "<listcomp>", "<genexpr>",
})

#: (substring of a frame name, site) -- the FIRST non-mechanism frame (inner -> outer) that matches names the site.
#: Order matters inside one frame name only (first rule that matches it).
SITE_RULES: Tuple[Tuple[str, str], ...] = (
    ("reset", "reset"),
    ("l15", "sleep"),
    ("sleep", "sleep"),
    ("park", "park"),
    ("flush", "flush"),
    ("spill", "spill"),
    ("compact", "compact"),
    ("cap_release", "cap"),
    ("reclaim", "reclaim"),
    ("disown", "reclaim"),
    ("ud_drop", "ud_drop"),
    ("ud_dual", "ud_drop"),
    ("l3_drop", "l3_drop"),
    ("loadback", "loadback"),
    ("load_back", "loadback"),
    ("prefetch", "prefetch"),
    ("alloc", "alloc"),
    ("fund", "alloc"),
    ("admi", "alloc"),
    ("prepare_for", "alloc"),
    ("cache_unfinished", "alloc"),
    ("cache_finished", "alloc"),
    ("extend", "alloc"),
    ("chunk", "alloc"),
    ("evict_for", "alloc"),
    ("insert", "insert"),
)


def enabled() -> bool:
    return os.environ.get("FLLIPER_MAMBA_EVICT_PROBE", "1").strip().lower() not in ("0", "false", "no", "off", "")


def caller_names(frame, limit: int = CHAIN_DEPTH) -> List[str]:
    """Function names of ``frame`` and its callers, inner -> outer (``co_name`` only: no source read, no I/O); home_stream's own frame is nobody's."""
    out: List[str] = []
    f = frame
    while f is not None and len(out) < limit:
        if f.f_code is not FRAME:
            out.append(f.f_code.co_name)
        f = f.f_back
    return out


def classify(names: Sequence[str]) -> Tuple[str, str]:
    """(site, at): ``at`` = the first frame that is not eviction mechanism (inner -> outer), ``site`` = the first
    :data:`SITE_RULES` match among those frames, ``other`` if none matches. A chain of mechanism frames only
    (no caller left) is ``site=other at=-``."""
    first = None
    for nm in names:
        if nm in MECHANISM:
            continue
        if first is None:
            first = nm
        low = nm.lower()
        for sub, site in SITE_RULES:
            if sub in low:
                return site, first
    return "other", first or "-"


def via(names: Sequence[str], n: int = VIA_NAMES) -> str:
    """The first ``n`` names after the probe's own frames, joined inner<outer."""
    skip = ("note_device_evict", "note")
    rest = [nm for nm in names if nm not in skip]
    return "<".join(rest[:n]) or "-"


#: formhp-kvfree-1112 (review A2 on V4): the per-path cap's takes, cumulative -- ``MAMBA-EVICT-UNSECURED site=cap`` alone counts every rule-conform take as "unsecured"
#: (the cap drops device, arena AND L3 on purpose), so the SUCCESS measure is not that counter: it is the take of an anchor on a SHARED path piece (another path -- a sibling
#: fork -- still runs through it) and the loss per session (REPREFILL lost). ``shared`` = ``dev`` (some node from the anchor down to the tail's parent has more than one DEVICE-backed child: a sibling on the card), ``off`` (shared only through host / L3-only children) or ``no``.
CAP: Dict[str, int] = {"takes": 0, "shared": 0, "shared_off": 0, "shared_unsecured": 0, "unshared": 0, "finishing": 0}


@dataclass
class EvictProbe:
    """Window, bucket and totals -- pure: every method takes ``now`` (seconds) and returns the lines to emit."""

    window_s: float = WINDOW_S
    rate_per_s: float = UNSECURED_RATE_PER_S
    burst: float = UNSECURED_BURST
    # cumulative
    n: int = 0
    n_unsecured: int = 0
    n_suppressed: int = 0
    # window
    _w_t0: Optional[float] = field(default=None, repr=False)
    _w_sites: Dict[str, List[int]] = field(default_factory=dict, repr=False)   # site -> [n, unsecured, suppressed]
    # bucket
    _tokens: float = field(default=-1.0, repr=False)
    _last: Optional[float] = field(default=None, repr=False)

    def _take(self, now: float) -> bool:
        if self.rate_per_s <= 0.0:
            return False
        if self._tokens < 0.0:
            self._tokens = float(self.burst)
            self._last = now
        else:
            dt = now - (self._last if self._last is not None else now)
            if dt > 0.0:
                self._tokens = min(float(self.burst), self._tokens + dt * self.rate_per_s)
            self._last = now
        if self._tokens >= 1.0:
            self._tokens -= 1.0
            return True
        return False

    def summary_line(self, now: float) -> Optional[str]:
        if not self._w_sites:
            return None
        wn = sum(v[0] for v in self._w_sites.values())
        wu = sum(v[1] for v in self._w_sites.values())
        ws = sum(v[2] for v in self._w_sites.values())
        span = 0.0 if self._w_t0 is None else max(0.0, now - self._w_t0)
        by = ",".join(f"{s}:{v[0]}/{v[1]}" for s, v in sorted(self._w_sites.items(), key=lambda kv: (-kv[1][0], kv[0])))
        return (f"{LOG_SUMMARY} t_ms={int(now * 1000)} window_s={span:.1f} n={wn} secured={wn - wu} unsecured={wu} "
                f"suppressed={ws} by_site={by} cum_n={self.n} cum_unsecured={self.n_unsecured} "
                f"cum_suppressed={self.n_suppressed} cap_takes={CAP['takes']} cap_takes_finishing={CAP['finishing']} cap_takes_shared_dev={CAP['shared']} "
                f"cap_takes_shared_off={CAP['shared_off']} cap_takes_shared_unsecured={CAP['shared_unsecured']} cap_takes_unshared={CAP['unshared']} (device mamba states that left the tree in this window, per site "
                f"n/unsecured; unsecured = no host value, no COMPLETE arena slot, no L3 copy -- each one is a "
                f"{LOG_UNSECURED} line unless suppressed)")

    def note(self, now: float, site: str, secured: bool) -> Tuple[bool, List[str]]:
        """Record one eviction. Returns (print the UNSECURED line now, lines to emit BEFORE it)."""
        lines: List[str] = []
        if self._w_t0 is None:
            self._w_t0 = now
        elif now - self._w_t0 >= self.window_s:
            sl = self.summary_line(now)
            if sl is not None:
                lines.append(sl)
            self._w_sites = {}
            self._w_t0 = now
        self.n += 1
        c = self._w_sites.setdefault(site, [0, 0, 0])
        c[0] += 1
        emit = False
        if not secured:
            self.n_unsecured += 1
            c[1] += 1
            if self._take(now):
                emit = True
            else:
                self.n_suppressed += 1
                c[2] += 1
        return emit, lines


_PROBE: Optional[EvictProbe] = None


def probe() -> EvictProbe:
    global _PROBE
    if _PROBE is None:
        _PROBE = EvictProbe()
    return _PROBE


def _mamba_ct():
    from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType

    return ComponentType.MAMBA


def _last_hash(node):
    try:
        return node.get_last_hash_value()
    except Exception:  # noqa: BLE001
        hv = getattr(node, "hash_value", None)
        return hv[-1] if hv else None


def secured_state(tree, node, cd, host_too: bool = False) -> Tuple[bool, str, Optional[bool], bool]:
    """(secured, by, held, written_here) for ``node``'s Mamba state at eviction time.

    by = ``host`` (the node keeps a Mamba host value: the state survives in the tree), ``store`` (the store answers
    held for the last page hash: COMPLETE arena slot or L3 index), ``mark`` (``pdflip_anchor_secured`` and the store
    cannot answer), ``none``. ``held`` None = the store could not tell. ``host_too``: the same call frees the host
    value as well (``EvictLayer.ALL``), so it is no surviving copy."""
    if not host_too and getattr(cd, "host_value", None) is not None:
        return True, "host", None, False
    lh = _last_hash(node)
    held = None
    if tree is not None and lh is not None:
        try:
            held = tree._s109r_anchor_held(lh)
        except Exception:  # noqa: BLE001
            held = None
    written = False
    try:
        written = bool(tree is not None and lh is not None and lh in (tree.__dict__.get("_s109r_written") or ()))
    except Exception:  # noqa: BLE001
        written = False
    if held is True:
        return True, "store", held, written
    if held is None and bool(getattr(node, "pdflip_anchor_secured", False)):
        return True, "mark", held, written
    return False, "none", held, written


def _alt_counts(tree, node) -> Tuple[int, int]:
    """(secured, unsecured) OTHER unlocked device Mamba states on the LRU (a loss-free victim existed when > 0)."""
    sec = uns = 0
    try:
        ct = _mamba_ct()
        lru = tree.lru_lists[ct]
        x = lru.get_lru_no_lock()
        k = 0
        while x is not None and k < ALT_WALK_CAP:
            k += 1
            if x is not node:
                xcd = x.component_data[ct]
                if xcd.value is not None:
                    if xcd.host_value is not None or bool(getattr(x, "pdflip_anchor_secured", False)):
                        sec += 1
                    else:
                        uns += 1
            x = lru.get_prev_no_lock(x)
    except Exception:  # noqa: BLE001
        return -1, -1
    return sec, uns


def _arena_fill(tree) -> str:
    try:
        mp = tree._pdflip_mamba_pool()
    except Exception:  # noqa: BLE001
        mp = None
    if mp is None or getattr(mp, "arena", None) is None:
        return "arena=-"
    try:
        pinned, _refs, complete = mp.arena.ref_census()
        return f"arena={int(complete)}/{int(getattr(mp, 'arena_slots', 0) or 0)} pinned={int(pinned)}"
    except Exception:  # noqa: BLE001
        return "arena=?"


def _device_pool(tree) -> str:
    try:
        ct = _mamba_ct()
        ev = int(tree.component_evictable_size_[ct])
        pr = int(tree.component_protected_size_[ct])
    except Exception:  # noqa: BLE001
        ev = pr = -1
    try:
        from flliper.srt.mem_cache.mamba_slot_observer import probe_available

        av = probe_available(getattr(tree.req_to_token_pool, "mamba_allocator", None))
    except Exception:  # noqa: BLE001
        av = None
    return f"dev_free={'?' if av is None else av} dev_evictable={ev} dev_locked={pr}"


def _depth(tree, node) -> int:
    try:
        return int(tree.pdflip_node_depth(node))
    except Exception:  # noqa: BLE001
        d, cur = 0, node
        while cur is not None and getattr(cur, "parent", None) is not None:
            d += len(getattr(cur, "key", None) or [])
            cur = cur.parent
        return d


def fast_secured(node, cd, host_too: bool = False) -> bool:
    """The counting tier of :func:`secured_state`: the two attribute reads that decide most events
    (host value survived the call, secured mark stands), WITHOUT the store lookup. Used BEFORE the
    token bucket so a suppressed event never pays for the anchor_held call or the LRU walk; the
    printed line always recomputes the full answer (only difference: a stale mark a COMPLETE-store
    answer contradicts counts secured in the summary, the line then stays out)."""
    if getattr(cd, "host_value", None) is not None and not host_too:
        return True
    if bool(getattr(node, "pdflip_anchor_secured", False)):
        return True
    return False


def _emit(lines: Sequence[str], level=logging.INFO) -> None:
    for ln in lines:
        logger.log(level, "%s", ln)


def note(tree, node, cd, site: Optional[str] = None, frame=None, now: Optional[float] = None,
         host_too: bool = False) -> None:
    """One device Mamba state leaves ``node`` (called BEFORE the value is nulled/freed). ``site`` given = a side
    door that names itself; else the site comes from the caller chain starting at ``frame``."""
    try:
        if not enabled() or cd is None or getattr(cd, "value", None) is None:
            return
        # COST ORDER (review 1103): the counting tier is fast_secured (two attribute reads) plus
        # the site rules (frame names / string matches only), the token bucket decides BEFORE the
        # expensive detail work (store lookup in secured_state, the alt-walk over the LRU, the
        # line). Only an event that wins a slot pays for those; the side doors (site given) skip
        # even the frame walk until then.
        named = site is not None
        names = caller_names(frame) if frame is not None else []
        cs, at = classify(names) if names else ("other", "-")
        if named:
            cs = site
            if len(names) > 1:
                at = names[1]
        site = cs
        t = time.time() if now is None else float(now)
        emit, pre = probe().note(t, site, fast_secured(node, cd, host_too=host_too))
        _emit(pre)
        if not emit:
            return
        secured, by, held, written = secured_state(tree, node, cd, host_too=host_too)
        if secured:
            return  # the full answer contradicts the counting tier: no line, the count stays
        rid = getattr(node, "pdflip_anchor_rid", None)
        deferred = 0
        try:
            deferred = int(getattr(node, "id", None) in (tree.__dict__.get("_s108_anchor_deferred") or {}))
        except Exception:  # noqa: BLE001
            deferred = 0
        asec, auns = _alt_counts(tree, node) if tree is not None else (-1, -1)
        line = (
            f"{LOG_UNSECURED} t_ms={int(t * 1000)} n={probe().n_unsecured} node={getattr(node, 'id', '?')} "
            f"depth={_depth(tree, node)} tokens={len(getattr(node, 'key', None) or [])} site={site} at={at} "
            f"via={via(names)} anchor_rid={rid if rid is not None else '-'} "
            f"end_anchor={int(bool(getattr(node, '_pdflip_end_anchor', False)))} "
            f"park_end={int(bool(getattr(node, 'pdflip_park_end', False)))} s108_deferred={deferred} "
            f"lock_ref={int(getattr(cd, 'lock_ref', 0) or 0)} backuped={int(bool(getattr(node, 'backuped', False)))} "
            f"l3_present={int(bool(getattr(node, 'l3_present', False)))} "
            f"secured_mark={int(bool(getattr(node, 'pdflip_anchor_secured', False)))} "
            f"held={'-' if held is None else int(bool(held))} written_here={int(bool(written))} "
            f"host_too={int(bool(host_too))} "
            f"{_arena_fill(tree) if tree is not None else 'arena=-'} "
            f"{_device_pool(tree) if tree is not None else ''} alt_secured={asec} alt_unsecured={auns} "
            f"(a device mamba state leaves the tree with no copy on any tier: a later match of this prefix resumes at "
            f"a shallower anchor and recomputes the gap; alt_secured = other unlocked device states that had a copy)"
        )
        logger.warning("%s", line)
    except Exception:  # noqa: BLE001 - an instrument never breaks an eviction
        pass


def note_device_evict(tree, node, cd, host_too: bool = False) -> None:
    """The funnel's entry point (``_evict_component_and_detach_lru``): the site from its callers; ``host_too`` =
    the call's target includes the host layer."""
    try:
        if not enabled():
            return
        note(tree, node, cd, site=None, frame=sys._getframe(2), host_too=host_too)
    except Exception:  # noqa: BLE001
        pass


def note_reset(tree, site: str = "reset", keep_ids: Optional[set] = None, now: Optional[float] = None) -> None:
    """One line per tree reset that drops device Mamba states: device states (evictable + locked), and over the
    unlocked LRU how many had a copy (secured) and how many did not; ``keep_ids`` (``id()`` of kept nodes,
    ``reset_keep``) are not dropped. Silent on an empty tree."""
    try:
        if not enabled() or tree is None:
            return
        ct = _mamba_ct()
        try:
            ev = int(tree.component_evictable_size_[ct])
            pr = int(tree.component_protected_size_[ct])
        except Exception:  # noqa: BLE001
            ev = pr = 0
        if ev + pr <= 0:
            return
        sec = uns = kept = 0
        lru = tree.lru_lists[ct]
        x = lru.get_lru_no_lock()
        k = 0
        while x is not None and k < ALT_WALK_CAP:
            k += 1
            xcd = x.component_data[ct]
            if xcd.value is not None:
                if keep_ids and id(x) in keep_ids:
                    kept += 1
                elif xcd.host_value is not None or bool(getattr(x, "pdflip_anchor_secured", False)):
                    sec += 1
                else:
                    uns += 1
            x = lru.get_prev_no_lock(x)
        t = time.time() if now is None else float(now)
        logger.info("%s t_ms=%d site=%s states=%d locked=%d listed_secured=%d listed_unsecured=%d kept=%d "
                    "(a tree reset drops the device mamba states it does not keep; secured = host value or arena "
                    "mark, unsecured = gone with the device)",
                    LOG_BULK, int(t * 1000), site, ev + pr, pr, sec, uns, kept)
    except Exception:  # noqa: BLE001
        pass


_KEPT_N = [0]


def is_kept(node) -> bool:
    """formhp-cacheback3-1111: an anchor the two-anchor rule KEEPS = anchored holder of its path that the cap has not taken
    (``_pdflip_anchored`` and not ``_pdflip_capped``)."""
    if bool(getattr(node, "_pdflip_capped", False)):
        return False
    # a FORK anchor (the branching track: two requests of one session diverge there) is kept by the cap too ("Forks stay") -- formhp-cacheback3-1111
    return bool(getattr(node, "_pdflip_anchored", False)) or bool(getattr(node, "_pdflip_fork", False))


def _state_secured_text(tree, node, cd) -> str:
    """Which copy of the STATE (not the KV) exists at the leave: ``host`` (a host value), ``held`` (the anchor store holds it: ``mp.anchor_held(last page hash)`` asked DIRECTLY -- the C lookup plus the L3 index, no stat, no side
    effect), ``mark_only`` (the node's secured flag is set but the store answers no: a stale mark), ``no`` (neither), ``?`` (the store cannot be asked). Never raises."""
    try:
        if cd.host_value is not None:
            return "host"
        held = None
        try:
            mp = tree._pdflip_mamba_pool() if callable(getattr(tree, "_pdflip_mamba_pool", None)) else None
            probe = getattr(mp, "anchor_held", None)
            hv = getattr(node, "hash_value", None)
            if callable(probe) and hv:
                held = probe(hv[-1])
        except Exception:  # noqa: BLE001
            held = None
        if held is True:
            return "held"
        if bool(getattr(node, "pdflip_anchor_secured", False)):
            return "mark_only" if held is False else "mark"
        return "no" if held is False else "?"
    except Exception:  # noqa: BLE001
        return "?"


def _k15_text(node) -> str:
    r = getattr(node, "_pdflip_k15_result", None)
    if not r:
        return "none k15_age_s=-"
    try:
        return "%s k15_age_s=%.1f" % (r[0], max(0.0, time.time() - float(r[1])))
    except Exception:  # noqa: BLE001
        return "%s k15_age_s=?" % (r[0],)


def node_role(node) -> str:
    """The role a state-holding node has in the 3+1 rule, one name: ``final`` (the round's end node), ``fork`` (branch-point anchor), ``round`` (the N-1 round anchor), ``end`` (group-P end anchor), ``capped`` (taken by the cap,
    release waiting), ``backup`` (anchored holder the cap keeps: the backup anchor or the running round's chunk anchor), ``extra`` (no role in the rule). Flags only: no lock, no device read, no side effect."""
    if getattr(node, "_pdflip_capped", False):
        return "capped"   # a node the cap TOOK is no holder any more, whatever role flags it still carries (final / round flags are never cleared: the next round's mark does not unset the old one)
    if getattr(node, "_pdflip_final_anchor", False):
        return "final"
    if getattr(node, "_pdflip_fork", False):
        return "fork"
    if getattr(node, "_pdflip_round_anchor", False):
        return "round"
    if getattr(node, "_pdflip_end_anchor", False):
        return "end"
    if getattr(node, "_pdflip_anchored", False):
        return "backup"
    return "extra"


ROLES = ("final", "fork", "round", "end", "backup", "capped", "extra")


def sec_text(pool, role_slots) -> str:
    """``sec[role=N ...]`` = how many of the arena slots each role holds are L3-SECURED now (``l3_secured.secured``: the write-behind's record AND the L3 index, memory reads only, no I/O), ``unsec`` = the rest of the held
    slots, ``l3evict[kind:l2/ref ...]`` = the L3 evictor's takes so far (cumulative) whose page was still COMPLETE in an arena of this slot size / of those: slots with ANY reader reference (the tree, but also a park, a store prefetch, a dormant hold). Never raises."""
    try:
        import numpy as np

        from flliper.srt.mem_cache import l3_secured as _l3s

        arena = pool.arena
        backend = getattr(pool, "_backend", None)
        parts, tot, sec_tot = [], 0, 0
        for r in ROLES:
            sl = role_slots.get(r) or []
            if not sl:
                parts.append(f"{r}=0")
                continue
            ok = int(_l3s.secured(arena, np.asarray(sl, dtype=np.int64), backend).sum())
            parts.append(f"{r}={ok}")
            tot += len(sl)
            sec_tot += ok
        return "sec[" + " ".join(parts) + f" | unsec={tot - sec_tot}/{tot}] l3evict[{_l3s.evict_held_text(int(arena.slot_bytes))}] "
    except Exception:  # noqa: BLE001 -- an instrument
        return ""


def holder_census(tree) -> Optional[dict]:
    """INSTRUMENT (read only, sampled by the FORMHP-STATECACHE line, never in a round): who holds the tree's device mamba states -- the ids of the state pool are a fixed supply (hf7d: 160 host-RAM ids, all taken at the end,
    strict_evicted 1036). One walk of the mamba LRU list (bounded by ``ALT_WALK_CAP``), counts by role, in this order: ``locked`` (a request / the write reads it: not in the LRU list, counted from the protected size), ``final`` (the round's end node), ``fork`` (branch-point
    anchor), ``round`` (the N-1 round anchor), ``end`` (group-P end anchor), ``backup`` (anchored holder the cap keeps: the backup anchor or the running round's chunk anchor), ``capped`` (taken by the cap, its release
    still waits), ``extra`` (a state with NO role in the rule: neither anchored nor taken -- an unthinned chunk anchor or a state of an unfinished path). No device read (ids are not looked at), no side effect.
    None = no tree / no list. Never raises."""
    try:
        ct = _mamba_ct()
        lru = tree.lru_lists[ct]
        out = {"locked": 0, "final": 0, "fork": 0, "round": 0, "end": 0, "backup": 0, "capped": 0, "extra": 0, "total": 0, "walked": 0}
        x = lru.get_lru_no_lock()
        k = 0
        while x is not None and k < ALT_WALK_CAP:
            k += 1
            xcd = x.component_data[ct]
            if xcd.value is not None:
                out["total"] += 1
                out[node_role(x)] += 1
            x = lru.get_prev_no_lock(x)
        out["walked"] = k
        try:   # a locked state leaves the evictable LRU list: its count is the protected size (mamba value = one id)
            out["locked"] = int(tree.component_protected_size_[ct])
            out["total"] += out["locked"]
        except Exception:  # noqa: BLE001
            pass
        return out
    except Exception:  # noqa: BLE001
        return None


def holder_text(tree, host_ids_used=None, hot_ids_used=None, active_reqs=None, pins_per_seat: int = 4) -> str:
    """The census as the tail of the FORMHP-STATECACHE line. ``host_ids_used`` / ``hot_ids_used`` = ids minus the lagged free census (None = not known), ``active_reqs`` = requests that hold an active state (each seat owns
    ``pins_per_seat`` track / donation / pin slots in the plan: ESTIMATED), ``rest_unknown`` = ids used - tree states - estimated pins (negative = the estimate is too high)."""
    c = holder_census(tree)
    if c is None:
        return "holders=?"
    pins = None if active_reqs is None else int(active_reqs) * int(pins_per_seat)
    used = None if host_ids_used is None or hot_ids_used is None else int(host_ids_used) + int(hot_ids_used)
    rest = None if used is None or pins is None else used - c["total"] - pins
    return ("holders[tree_states=%d locked=%d final=%d fork=%d round=%d end=%d backup=%d capped=%d extra=%d walked=%d | ids_used=%s active_reqs=%s pins_est=%s rest_unknown=%s] "
            "(tree device states by role, one LRU walk, no device read; ids_used = host-RAM + hot ids minus the lagged free census; pins_est = active requests x 4; rest_unknown = ids_used - tree_states - pins_est)"
            % (c["total"], c["locked"], c["final"], c["fork"], c["round"], c["end"], c["backup"], c["capped"], c["extra"], c["walked"],
               "?" if used is None else used, "?" if active_reqs is None else active_reqs, "?" if pins is None else pins, "?" if rest is None else rest))


def note_kept_leave(tree, node, cd, leave: str, frame=None) -> bool:
    """INSTRUMENT (log only): a Mamba anchor that the two-anchor rule KEEPS leaves a tier (``leave`` = ``host``: its host/arena value goes; ``device``:
    its device slot goes) -- by whom (the caller chain, ``site`` / ``at`` as MAMBA-EVICT-UNSECURED names them), at which depth, whether it is a round /
    end anchor, and what copy survives. hf6a 19:18: the kept N-1 anchor at depth 119872 was gone without a cap line; a kept anchor that
    another path takes is a defect, this line names that path. Never raises; returns True when a line was written."""
    try:
        if not enabled() or not is_kept(node):
            return False
        n = _KEPT_N[0] = _KEPT_N[0] + 1
        names = caller_names(frame if frame is not None else sys._getframe(1))
        site, at = classify(names)
        if n <= 64 or n % 8 == 0:
            logger.info(
                "ANCHOR-KEPT-LEAVES n=%d leave=%s site=%s at=%s via=%s node=%s depth=%d end=%d round=%d fork=%d final=%d l3_present=%d host_after=%d device=%d lock_ref=%d "
                "host_lock_ref=%d state_secured=%s k15=%s (a kept anchor of the two-anchor rule leaves a tier; only the rule itself, when a newer round anchor replaces it, may let it go. l3_present is the KV's flag; host_after=0 "
                "does not mean no copy -- state_secured = host (a host value) / held (the store holds the STATE, asked directly) / mark_only (the flag is set, the store says no) / mark (flag set, store not askable) / no / ?; k15 = what the K15 save before the tombstone answered for this node, k15_age_s = how long ago (the answer may be from a much earlier attempt): "
                "host / off / held / write_pending / capped / worker / saved / refused:<why>, none = the save was not asked on this path, e.g. a leaf eviction)",
                n, leave, site, at, via(names), getattr(node, "id", "?"), _depth(tree, node), int(bool(getattr(node, "_pdflip_end_anchor", False))),
                int(bool(getattr(node, "_pdflip_round_anchor", False))), int(bool(getattr(node, "_pdflip_fork", False))), int(bool(getattr(node, "_pdflip_final_anchor", False))), int(bool(getattr(node, "l3_present", False))),
                int(leave != "host" and cd.host_value is not None), int(cd.value is not None), int(getattr(cd, "lock_ref", 0) or 0),
                int(getattr(cd, "host_lock_ref", 0) or 0), _state_secured_text(tree, node, cd), _k15_text(node))
        return True
    except Exception:  # noqa: BLE001 -- an instrument
        return False


def note_cap_take(tree, node, tail, depth: int, shared, rid, finishing: bool, kept_depths: Sequence[int]) -> bool:
    """INSTRUMENT (log only, UNTHROTTLED -- one line per take, the per-path cap takes at most a handful per round): the per-path cap TOOK an anchor
    (``_pdflip_cap_path_states_d``): its depth (raw tokens), ``shared`` = ``dev`` / ``off`` / None (see :data:`CAP`: another path runs through the piece, on the card / only evicted),
    the taking path (``tail`` node id, ``rid`` of the request whose insert ran the cap; ``<rid>(retry)`` = the busy retry of that run), whether this was a finishing run, the depths the cap
    KEPT, and whether a copy of the STATE existed BEFORE the take (``secured_before``, by ``host`` / ``store`` = the anchor store's answer for the last page hash (arena slot or L3 index) /
    ``mark`` / ``none``) -- measured at the call, before the release frees anything, so it names what the take destroyed, not what survived it. ``kv_l3`` is the KV's own L3 flag, not the
    anchor's. Counted in :data:`CAP` and named in the MAMBA-EVICT-SUMMARY line. Never raises."""
    try:
        if not enabled():
            return False
        cd = node.component_data[_mamba_ct()]
        sec, by, _held, _wr = secured_state(tree, node, cd, host_too=False)
        CAP["takes"] += 1
        CAP["finishing"] += int(bool(finishing))
        if shared:
            CAP["shared" if shared == "dev" else "shared_off"] += 1
            if not sec:
                CAP["shared_unsecured"] += 1
        else:
            CAP["unshared"] += 1
        logger.info(
            "%s node=%s depth=%d shared=%s taker_tail=%s rid=%s finishing=%d kept_depths=%s end=%d round=%d final=%d secured_before=%d by=%s kv_l3=%d (cum takes=%d shared_dev=%d shared_off=%d "
            "shared_unsecured=%d finishing=%d; a take on a SHARED piece loses the anchor of every other path through it -- the sibling-fork case)",
            LOG_CAP_TAKE, getattr(node, "id", "?"), int(depth), shared or "no", getattr(tail, "id", "?"), rid if rid is not None else "-", int(bool(finishing)),
            ",".join(str(int(d)) for d in kept_depths), int(bool(getattr(node, "_pdflip_end_anchor", False))), int(bool(getattr(node, "_pdflip_round_anchor", False))),
            int(bool(getattr(node, "_pdflip_final_anchor", False))), int(sec), by, int(bool(getattr(node, "l3_present", False))), CAP["takes"], CAP["shared"], CAP["shared_off"],
            CAP["shared_unsecured"], CAP["finishing"])
        return True
    except Exception:  # noqa: BLE001 -- an instrument
        return False
