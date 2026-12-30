"""L2-LOST REREAD (formb145, 28.10.): a queued request whose host (L2) chain was spilled while it waited reads it
back from L3 before it is admitted -- instead of being admitted on the shorter match and recomputing the rest.

Metal (formb145, bd5bc7a8ae, D TP0, boot ..._1028_122123.D.log), rid 16587db5 (agent turn, 174744 tokens):

  Intake read: ``PDFLIP-LOAD-DEVICE ... tokens=114880`` (L3 -> L2), ``#1040 EXTENT STATE-ALIGN kv=173824
            anchor_depth=173824 class=aligned`` -- the whole context reachable
  ``D-ADMIT-REFUSED ... uncached=856`` (waits for KV room, 75 refusals, 53 s)
  ``W3-HOST-LEAF SPILL ... released_pages=2524 l3=on_disk:2524`` + ``W3-ARENA SPILL ... released_pages=2543``
            (room for another request's 178944-row load-back): its L2 chain leaves L2 -- correctly, every page is
            on L3 (``dropped_without_l3=0``) -- and the tree forgets the host-only leaf
  ``D-ADMIT-REFUSED ... uncached=155736`` -- the match fell to the 18944-token system prefix
  ``#988 LOADBACK ... prefix moved to 18944`` -> admitted -> 13 chunks of 12032 rows, 155736 tokens
            recomputed although L3 held every page.

The intake path reads the store ONCE (``_add_request_to_queue`` -> ``_prefetch_kvcache``); every later pass only
re-matches the tree (``calc_priority``), which no longer sees what L2 gave up. Counted over three D logs of 1028
(admitted prefix = the first ``#969 EXTENT`` start, against the deepest ``MATCH-CENSUS-DEEP prefix=`` /
``D-ADMIT-REFUSED`` reach before it, drops >= 4096): boot 112505 2 admissions / 164224 tokens, 120453 3 / 476032,
122123 11 / 1044032 tokens admitted below the depth they had reached in the queue -- and the cascade is visible
(16587db5's recompute spilled 9869a915's chain, which then waited on its twin's recompute).

Here, once per pass after the fresh match: a waiting request's reachable depth (``num_matched_prefix_tokens`` =
device + host, the writer's own sum) is held against its high-water mark; a drop of at least
``FLLIPER_PDFLIP_L2LOST_REREAD_MIN_TOKENS`` (default 2048) re-issues the store read through the intake path
(``Scheduler._prefetch_kvcache``, the same rematch + span + gate + deferral arm), and the admission loop skips the
request in THAT pass (its drained verdict predates the read). From the next pass on the ordinary in-flight wait
(``prefetch_pending``) and the deferral arm decide, exactly as at intake. One re-read per loss event (re-armed only
after the depth recovered), at most ``FLLIPER_PDFLIP_L2LOST_REREAD_MAX`` (default 4) per request: a store that
does not hold the span ends in the ordinary fallback, never a loop.

Scope (named, not silent): the read is rank-local only where it is no collective -- ``pp_size == 1`` and the tree's
attention reduce world is 1 (Form B D: ``attn_reduce_world=1``). Elsewhere the scan answers ``scope`` and changes
nothing (the group forms need a group-agreed trigger; their parked requests have ``#1456 HOLD-REFETCH``).
``FLLIPER_PDFLIP_L2LOST_REREAD=0``: off (default on).
"""

from __future__ import annotations

import logging
import os
import time

logger = logging.getLogger(__name__)

ENV = "FLLIPER_PDFLIP_L2LOST_REREAD"
MIN_TOKENS_ENV = "FLLIPER_PDFLIP_L2LOST_REREAD_MIN_TOKENS"
MAX_ENV = "FLLIPER_PDFLIP_L2LOST_REREAD_MAX"
DEFAULT_MIN_TOKENS = 2048
DEFAULT_MAX = 4

#: per-request fields (process-local; the request object lives on one rank)
HWM_ATTR = "_l2l_hwm"
ARMED_ATTR = "_l2l_armed"
N_ATTR = "_l2l_n"

#: formhp-reachrefresh-1101: the tree's running sum of the tokens of nodes REMOVED from it (``_remove_leaf_from_parent``), the request's last seen value
LOSS_ATTR = "_l2l_loss_tokens"
SEEN_ATTR = "_l2l_loss_seen"
REFRESH_T_ATTR = "_l2l_refresh_t"
REFRESH_ENV = "FLLIPER_PDFLIP_L2LOST_REFRESH"
#: formhp-lastlook-1129: the first-sight re-match and the admission loop's last look (default on)
LASTLOOK_ENV = "FLLIPER_PDFLIP_L2LOST_LASTLOOK"
#: formhp-statelook-1129: the last look's STATE half (default on) and the request's last seen (device states that left the tree, anchor releases)
STATELOOK_ENV = "FLLIPER_PDFLIP_L2LOST_STATELOOK"
STATE_SEEN_ATTR = "_l2l_state_seen"
_n_state = [0, 0, 0]   # looks that re-matched, reads started / held, attached at once
#: at most one fresh match per queued request per this many seconds
REFRESH_MIN_S = 1.0

#: admission-loop skip key (census ``loop_skips(...)``)
SKIP_KIND = "l2_lost_reread"

_n_lines = 0
_n_scope = 0


def enabled() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def _int_env(name: str, default: int) -> int:
    raw = str(os.environ.get(name, "") or "").strip()
    try:
        return int(raw) if raw else int(default)
    except ValueError:
        return int(default)


def min_tokens() -> int:
    return max(1, _int_env(MIN_TOKENS_ENV, DEFAULT_MIN_TOKENS))


def max_rereads() -> int:
    return max(0, _int_env(MAX_ENV, DEFAULT_MAX))


def reach_of(req) -> int:
    """The request's reachable prefix after the last match: device rows + host hit.

    L3SPILL (formb149 2927c84cc, 28.10.): read from ``prefix_indices`` + ``host_hit_length`` -- the two fields every
    match writes (``Req.init_next_round_input`` in the admission loop, ``schedule_policy.match_prefix_for_req``).
    ``num_matched_prefix_tokens`` is written by ``match_prefix_for_req`` only, which ``calc_priority`` reaches under
    a cache-aware policy alone; D runs ``schedule_policy='fcfs'`` and ``supports_fast_match_prefix()`` is False on
    every tree here, so the field stayed 0 and ``observe`` never saw a loss: 0 ``L2-LOST REREAD`` lines on formb148 /
    formb149 while rid a62ded91 fell 214528 -> 18944 (``W3-HOST-LEAF SPILL released_pages=3056``) and was
    recomputed whole (181056 tokens). The old field stays the fallback for a request without the match fields."""
    if hasattr(req, "prefix_indices") or hasattr(req, "host_hit_length"):
        pi = getattr(req, "prefix_indices", None)
        try:
            dev = 0 if pi is None else len(pi)   # a tensor: never ``pi or ()`` (ambiguous truth value)
        except TypeError:
            dev = 0
        return max(0, dev + int(getattr(req, "host_hit_length", 0) or 0))
    v = getattr(req, "num_matched_prefix_tokens", None)
    if isinstance(v, int) and not isinstance(v, bool):
        return max(0, int(v))
    return 0


def observe(req, threshold: int = None) -> int:
    """Hold ``req``'s reach against its high-water mark. Returns the tokens lost since the mark when a re-read is
    DUE (armed, drop >= threshold, budget left), else 0. Pure bookkeeping on the request; no side effect elsewhere."""
    thr = min_tokens() if threshold is None else max(1, int(threshold))
    reach = reach_of(req)
    hwm = int(getattr(req, HWM_ATTR, 0) or 0)
    if reach >= hwm:
        setattr(req, HWM_ATTR, reach)
        setattr(req, ARMED_ATTR, True)
        return 0
    lost = hwm - reach
    if lost < thr:
        # recovered to within one threshold of the mark: a later drop is a new loss event
        setattr(req, ARMED_ATTR, True)
        return 0
    if not getattr(req, ARMED_ATTR, False):
        return 0
    if int(getattr(req, N_ATTR, 0) or 0) >= max_rereads():
        return 0
    return lost


def scope_ok(sched) -> bool:
    """The re-read is the intake's own store read; it is rank-local only where that read is no collective."""
    ps = getattr(sched, "ps", None)
    if int(getattr(ps, "pp_size", 1) or 1) != 1:
        return False
    tree = getattr(sched, "tree_cache", None)
    arw = getattr(tree, "_attn_reduce_world", None)
    if not callable(arw):
        return False
    try:
        return int(arw()) == 1
    except Exception:  # noqa: BLE001 - an unanswerable world reads nothing
        return False


def _in_flight(tree, rid) -> bool:
    ongoing = getattr(tree, "ongoing_prefetch", None)
    if isinstance(ongoing, dict):
        return rid in ongoing or str(rid) in ongoing
    return False


def refresh_on() -> bool:
    return str(os.environ.get(REFRESH_ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def _match(tree, req) -> None:
    from flliper.srt.managers.schedule_policy import match_prefix_for_req

    match_prefix_for_req(tree, req)


def refresh(tree, req, thr: int, force: bool = False) -> bool:
    """formhp-reachrefresh-1101 (NF 230q, rid 06241861: a 346k-token prefix the request had reached at intake left the tree while it waited --
    ``UD-LAST DROP-AFTER dropped_nodes=1 held_tokens=344832`` -- and the request was admitted on match 0 and recomputed whole; no ``L2-LOST REREAD``).

    Why the scan above never saw it: D runs ``fcfs``, whose ``calc_priority`` does NOT re-match, so ``reach_of`` reads the fields of the LAST match -- the
    intake's, then the admission loop's own, which comes AFTER ``scan`` in the pass. A request that waits behind others is first re-matched by the loop that
    admits it: the loss shows up there, one step too late for the re-read. Here the scan re-matches a waiting request itself, but only when the tree
    has REMOVED at least ``thr`` tokens of nodes since the request's last match (the tree's ``_l2l_loss_tokens``) and at most once per ``REFRESH_MIN_S``;
    the fresh fields feed ``observe`` as before. Only a request whose LAST reach was >= ``thr`` is re-matched (one with less has nothing to lose). The first sight of a request takes the counter as its baseline (the intake match is the reference).
    Read-only on the tree (``match_prefix_for_req`` is what a cache-aware ``calc_priority`` runs every pass). Returns True when a fresh match ran.
    ``FLLIPER_PDFLIP_L2LOST_REFRESH=0``: off.

    formhp-lastlook-1129 (boot ..._e57d83bbba_1129_122356.D.log): ``force`` -- the admission loop's last look (``last_look``): no
    ``REFRESH_MIN_S`` wait, the counter's delta is the only bound (another admission of the SAME pass took the nodes after the scan). The
    baseline of a request the intake marked (``note_intake``) is the INTAKE's counter, not the first scan's."""
    if not refresh_on():
        return False
    cnt = getattr(tree, LOSS_ATTR, 0)   # a tree that never removed a node has no counter yet: 0
    if not hasattr(req, "prefix_indices"):
        return False
    if reach_of(req) < max(1, int(thr)):
        return False   # a request that had nothing reachable (< thr) has nothing to lose: no match under eviction load (review follow-up c)
    seen = getattr(req, SEEN_ATTR, None)
    if seen is None:
        setattr(req, SEEN_ATTR, int(cnt))
        return False
    if int(cnt) - int(seen) < max(1, int(thr)):
        return False
    now = time.monotonic()
    if not force and now - float(getattr(req, REFRESH_T_ATTR, 0.0) or 0.0) < REFRESH_MIN_S:
        return False
    setattr(req, SEEN_ATTR, int(cnt))
    setattr(req, REFRESH_T_ATTR, now)
    try:
        _match(tree, req)
    except Exception as exc:  # noqa: BLE001 -- a refresh that fails leaves the fields as they were (the old path)
        logger.info("PDFLIP L2-LOST REFRESH rid=%s failed: %r", getattr(req, "rid", "?"), exc)
        return False
    return True


def scan(sched) -> frozenset:
    """Once per pass, after ``calc_priority``: re-read the L2-lost waiting requests. Returns the rids whose read was
    issued in this pass (the admission loop skips them once)."""
    if not enabled() or not getattr(sched, "enable_hicache_storage", False):
        return frozenset()
    queue = list(getattr(sched, "waiting_queue", None) or ())
    if not queue:
        return frozenset()
    in_scope = scope_ok(sched)
    tree = getattr(sched, "tree_cache", None)
    chunked = getattr(sched, "chunked_req", None)
    thr = min_tokens()
    issued = set()
    for req in queue:
        if _one(sched, req, tree, chunked, in_scope, thr):
            issued.add(str(getattr(req, "rid", None)))
    return frozenset(issued)


def lastlook_on() -> bool:
    return str(os.environ.get(LASTLOOK_ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def _one(sched, req, tree, chunked, in_scope: bool, thr: int, force: bool = False) -> bool:
    """One waiting request: refresh its match where the tree lost nodes, hold the reach against its mark, re-issue the store read for a due
    loss. True when the read was issued in this pass (the admission loop skips the request once)."""
    quiet = in_scope and req is not chunked and getattr(req, "prefetch_deferred", None) is None \
        and not _in_flight(tree, getattr(req, "rid", None))
    if quiet:
        refresh(tree, req, thr, force=force)
    lost = observe(req, thr)
    if lost <= 0:
        return False
    rid = getattr(req, "rid", None)
    if not in_scope:
        _line("scope", req, lost, "-")
        setattr(req, ARMED_ATTR, False)
        return False
    if req is chunked or getattr(req, "prefetch_deferred", None) is not None or _in_flight(tree, rid):
        # the chunked request's match is live row accounting (#1317b); a marked or reading request already has
        # its read owed / running -- the loss is that read's business
        return False
    hwm = int(getattr(req, HWM_ATTR, 0) or 0)
    setattr(req, ARMED_ATTR, False)
    setattr(req, N_ATTR, int(getattr(req, N_ATTR, 0) or 0) + 1)
    try:
        verdict = sched._prefetch_kvcache(req)
    except Exception as exc:  # noqa: BLE001 - a failed re-read is the old path (recompute), named
        _line("error", req, lost, "%s:%s" % (type(exc).__name__, exc))
        return False
    try:
        req._969c_verdict = verdict
    except Exception:  # noqa: BLE001
        pass
    apply = getattr(sched, "_apply_prefetch_deferral", None)
    outcome = None
    if callable(apply):
        try:
            outcome = apply(req, verdict, site="l2_lost")
        except Exception as exc:  # noqa: BLE001
            outcome = "apply_error:%s" % type(exc).__name__
    _line("lastlook" if force else "reread", req, lost, "%s/%s" % (verdict, outcome), hwm=hwm)
    return bool(str(verdict).startswith("issued") or getattr(req, "prefetch_deferred", None) is not None)


def note_intake(tree, req) -> None:
    """formhp-lastlook-1129: the INTAKE match is the reference. Called once, right after the intake's store read matched the request: its reach
    becomes the high-water mark and the tree's loss counter of THIS moment the baseline. Before, both were taken at the request's first scan --
    a prefix that left the tree between the intake and that scan (another request's prefill pass lies between them) was never seen as lost.
    Bookkeeping on the request only; never raises."""
    if not enabled() or not lastlook_on():
        return
    try:
        if getattr(req, SEEN_ATTR, None) is None and hasattr(req, "prefix_indices"):
            setattr(req, SEEN_ATTR, int(getattr(tree, LOSS_ATTR, 0) or 0))
            observe(req)
        if getattr(req, STATE_SEEN_ATTR, None) is None and hasattr(req, "prefix_indices") and tree is not None:
            setattr(req, STATE_SEEN_ATTR, _state_gen(tree))   # formhp-statelook-1129: the states that left AFTER the intake match are the look's
    except Exception:  # noqa: BLE001 -- an intake never fails on this mark
        pass


def statelook_on() -> bool:
    return str(os.environ.get(STATELOOK_ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def _state_gen(tree) -> tuple:
    """(device recurrent states that left the tree so far, anchor releases from the host pool so far) -- two counters that exist already."""
    n = 0
    try:
        from flliper.srt.mem_cache import mamba_evict_probe as _mep

        n = int(getattr(_mep.probe(), "n", 0) or 0)
    except Exception:  # noqa: BLE001 -- no probe: the release generation alone
        n = 0
    return (n, int(getattr(tree, "__dict__", {}).get("_anchor_release_gen", 0) or 0))


def state_look(sched, req) -> bool:
    """formhp-statelook-1129: the last look's STATE half -- a waiting request whose resume STATE left the card is not seated on a KV match that
    has no state; its anchor is read from the store first.

    METAL (boot ..._dcabe1fb51_1129_130834.D.log, anchor arena 16 slots, rid 099db58d). ``MAMBA-ARENA DISPLACE ... node=270 depth=50816
    dropped=1 copy=L3`` (the turn end's anchor leaves L2, its copy is on L3); intake ``MATCH-CENSUS-DEEP ... prefix=50816`` (the state
    is still on the card); ``ANCHOR-KEPT-LEAVES leave=device ... at=_demote ... node=270 depth=50816 ... host_after=0 device=1`` (the KV
    stage comes down, the device state goes); ``[#904 match-census] verdict=refused reached=50816 accepted=0 ...
    why=MambaComponent:absent=32512,MambaComponent:path_cap=18304`` -> ``[#928 anchor] REFUSING resume ... next_state_point=NONE-ON-THIS-PATH``
    and 50989 tokens were prefilled again. The anchor-only read that brings such a state back (``pdflip_anchor_only_read`` through
    ``pdflip_aor_prestart``) asks ``key_match_depth > state_anchor_depth`` of the request's LAST match -- the intake's, where both were 50816 --
    so it never started; the loop's own fresh match came one step too late (the same gap ``last_look`` closes for the KV).

    THE RULE. Just before the loop would seat the request, when a device state left the tree or an anchor left the host pool since the
    request's last look (two existing counters: ``mamba_evict_probe.probe().n`` and the tree's ``_anchor_release_gen``): the match is read
    again; where the KV now reaches deeper than the deepest resumable state, the tree's own anchor flow is started (``pdflip_aor_prestart``:
    same memo per depth and release generation, same read budget per request). A read on the read thread holds the request in THIS pass
    (True; ``check_prefetch_progress`` holds it until it landed); a state that came back at once (uncap, arena slot in place) lets the loop
    seat it on the fresh match (False). No read possible = the old path. Same scope as the KV look. ``FLLIPER_PDFLIP_L2LOST_STATELOOK=0``: off."""
    if not enabled() or not statelook_on() or not getattr(sched, "enable_hicache_storage", False):
        return False
    try:
        tree = getattr(sched, "tree_cache", None)
        if tree is None or req is getattr(sched, "chunked_req", None) or not hasattr(req, "prefix_indices"):
            return False
        gen = _state_gen(tree)
        seen = getattr(req, STATE_SEEN_ATTR, None)
        setattr(req, STATE_SEEN_ATTR, gen)
        if seen is None or tuple(seen) == gen:
            return False        # first look = the baseline (``note_intake`` sets it at the intake match); nothing left since = nothing to read
        if getattr(req, "prefetch_deferred", None) is not None or _in_flight(tree, getattr(req, "rid", None)) or not scope_ok(sched):
            return False
        if int(getattr(req, "state_anchor_depth", 0) or 0) <= 0 and int(getattr(req, "key_match_depth", 0) or 0) <= 0:
            return False        # a request that matched nothing has no state to lose
        pre = getattr(tree, "pdflip_aor_prestart", None)
        if not callable(pre):
            return False
        _match(tree, req)
        _n_state[0] += 1
        kmd, sad = int(getattr(req, "key_match_depth", 0) or 0), int(getattr(req, "state_anchor_depth", 0) or 0)
        if kmd <= sad:
            return False        # the state at the KV's depth still stands (or the KV went with it: the KV look's business)
        got = int(pre(req) or 0)
        rid = getattr(req, "rid", None)
        held = bool(getattr(req, "__dict__", {}).get("_aor_flow") is not None or rid in (getattr(tree, "__dict__", {}).get("_aor_hold") or ()))
        _n_state[1 if held else 2] += 1 if (held or got > 0) else 0
        k = _n_state[0]
        if held or got > 0 or k <= 8 or (k & (k - 1)) == 0:
            logger.info("PDFLIP L2-LOST STATELOOK rid=%s kv=%d state=%d lost_state=%d verdict=%s n=%d held=%d attached=%d (a waiting request's "
                        "resume state left the card while it waited; its anchor is read from the store before it is seated instead of "
                        "prefilling the KV's whole prefix again)", rid, kmd, sad, kmd - sad,
                        "read_pending" if held else ("attached:%d" % got if got > 0 else "no_read"), k, _n_state[1], _n_state[2])
        if held:
            try:
                req._rp_l2lost = ("statelook", "read_pending")
            except Exception:  # noqa: BLE001
                pass
        return held
    except Exception as exc:  # noqa: BLE001 -- the look never breaks an admission: the old path (seat on the fresh match)
        logger.info("PDFLIP L2-LOST STATELOOK rid=%s failed: %r", getattr(req, "rid", "?"), exc)
        return False


def last_look(sched, req) -> bool:
    """formhp-lastlook-1129: the admission loop's LAST LOOK at a request it is about to seat.

    METAL (boot ..._e57d83bbba_1129_122356.D.log, 8 agent sessions, small L2). rid 467722af: ``MATCH-CENSUS-DEEP ... prefix=25344`` at the intake,
    admitted three seconds later on ``prefix=20928`` and 4416 tokens computed again (``FORMHP-REPREFILL ... lost=4416
    cause=kvdown_l3drop``); rid 785e2087: 23296 -> 18496 in eight seconds (``lost=4800 cause=kvdown_l2``); three more as
    ``lost_while_queued``. No ``L2-LOST REREAD`` line for any of them: the nodes left the tree AFTER the pass's scan -- the room another
    admission of the same pass made (``PDFLIP-LOADBACK-EVICT``), or the KV stage coming down -- and the loop then seated the request on its
    own fresh, shorter match. Every page was on L3 (``dropped_without_l3=0``).

    THE RULE. Just before the loop would seat the request: when the tree has removed at least the threshold of tokens since the request's
    last match, the match is read again (no once-a-second wait: the counter's delta is the bound) and held against the mark; a due loss
    re-issues the store read exactly as the scan does and the request is skipped in THIS pass (True). Same scope, same budget per request
    (``FLLIPER_PDFLIP_L2LOST_REREAD_MAX``), same deferral arm. ``FLLIPER_PDFLIP_L2LOST_LASTLOOK=0``: off (default on)."""
    if not enabled() or not lastlook_on() or not getattr(sched, "enable_hicache_storage", False):
        return False
    try:
        return _one(sched, req, getattr(sched, "tree_cache", None), getattr(sched, "chunked_req", None), scope_ok(sched), min_tokens(),
                    force=True)
    except Exception as exc:  # noqa: BLE001 -- the last look never breaks an admission: the old path (seat on the fresh match)
        logger.info("PDFLIP L2-LOST LASTLOOK rid=%s failed: %r", getattr(req, "rid", "?"), exc)
        return False


def _line(kind: str, req, lost: int, verdict: str, hwm: int = None) -> None:
    global _n_lines, _n_scope
    _n_lines += 1
    try:   # FORMHP-REPREFILL: the request carries the verdict to the line it prints at its prefill end
        req._rp_l2lost = (kind, str(verdict))
    except Exception:  # noqa: BLE001
        pass
    if kind == "scope":
        _n_scope += 1
        if _n_scope > 8 and _n_scope % 256:
            return
    logger.info(
        "PDFLIP L2-LOST REREAD kind=%s rid=%s hwm=%d reach=%d lost=%d n=%d verdict=%s (a queued request's L2 chain "
        "left L2 while it waited -- every spilled page is on L3; the store read is re-issued before admission "
        "instead of recomputing the lost span; kind=scope: group form, not read here)",
        kind, getattr(req, "rid", "?"), int(hwm if hwm is not None else getattr(req, HWM_ATTR, 0) or 0),
        reach_of(req), int(lost), int(getattr(req, N_ATTR, 0) or 0), verdict)
