"""FORMHP-REPREFILL (the complaint no. 1, 02.11.): one line per request at the end of its prefill that says how many
of the tokens it computed were tokens the server had ALREADY computed for the same session / prefix before (``lost``) and why they were not reused (``cause``),
plus a one-minute sum. Log only: nothing here decides, moves or blocks anything.

Sources of "known before" (nothing new is measured on the card):
  * ``matched``  -- ``req.cached_tokens`` (+ the device / host / store split the batch builder already books): what the admission found;
  * ``hwm``      -- ``req._l2l_hwm``, the deepest reach the request had while it waited (pdflip/l2_lost_reread.observe);
  * ``session``  -- a small memo of the block-hash chains (1024-token blocks) of the last ``MEMO_MAX`` prompts whose prefill ended here: the number of leading
                    blocks the new prompt shares with an earlier prompt is the prefix of the same session / system prompt the server computed once already
                    (it knows the PROMPT of the earlier turn, not its answer: a lower bound). l3 (21.12., Befund C): this memo hashes EVERY token of a block
                    (:func:`block_chain_exact`). It sampled 1/64 of the tokens before and called the error "at most one block of over-count" -- false for a
                    CUMULATIVE chain: a token that differs at an unsampled position never enters any later value, so every block after it passed for known
                    too. Device 21.12. (operation 160a929921): prompts of 59 533 / 65 660 tokens that differ from the previous ones at token 19
                    (the tree shows it: the new path's first node starts at depth 19 -- node 217 [19, 7232), node 219 [7232, 14642), none of the old path's
                    boundaries 7296 / 14746 split) read ``session_prefix_known=59392 ... lost=59392 cause=state_absent`` twenty times: 1.25 M of the boot's
                    1.40 M "lost" tokens were new prompts. The sampled chain stays for the KV-DOWN tags only (``formhp_kv_down`` hands samples, never the
                    chain); ``FLLIPER_FORMHP_REPREFILL_EXACT=0`` = the sampled memo as before;
  * the cause marks other modules leave on the request: ``_rp_l2lost`` (L2-LOST REREAD kind / verdict), ``_rp_anchor`` (ANCHOR-ONLY-READ site / miss class)
    and ``_rp_state`` (the match refused for a missing recurrent state, ``[#928 anchor] REFUSING resume``: cause ``state_absent``);
  * the KV-DOWN tags (formhp-kvdowntag-1102): ``formhp_kv_down`` carries no rid, so when it takes a node off the card it hands the node's token chain here
                    (``note_kvdown``: the block-chain value of the chain's last full block + its length + what KV-DOWN did: ``l2`` host copy kept, ``l3drop`` store copy
                    only, ``nocopy`` no copy left); a later prompt whose chain holds that value at that block and was computed beyond ``matched`` gets
                    ``cause=kvdown_<kind>`` -- the specific mark wins over the generic ones below.

``lost = min(computed, max(0, max(hwm, session) - matched))``. Switch ``FLLIPER_FORMHP_REPREFILL`` (default on; 0 = no line, no memo)."""
from __future__ import annotations

import logging
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

from flliper.srt import formhp_pass_profile as _pprof

logger = logging.getLogger(__name__)

MARK = "FORMHP-REPREFILL"
BLOCK = 1024
MEMO_MAX = 128
WINDOW_S = 60.0

_MEMO: "OrderedDict[int, List[int]]" = OrderedDict()   # prompt seq -> its chain values (oldest first)
_SET: Dict[int, int] = {}                                # chain value -> number of remembered prompts holding it
_STAGE: Dict[int, int] = {}                              # chain value -> bitmask of the YaRN stages (bit f = rope_stage f) some remembered prompt holding it was computed in
_SEQ = [0]
#: KV-DOWN tags: seq -> (kind, blocks, last chain value, tokens, t); bounded, newest last
_KVD: "OrderedDict[int, Tuple[str, int, int, int, float]]" = OrderedDict()
KVD_MAX = 512
_KVD_STAT: Dict[str, int] = {"tagged": 0, "matched": 0}
_AGG: Dict[str, Any] = {"t0": None, "reqs": 0, "computed": 0, "lost": 0, "lost_reqs": 0, "ms": 0.0, "by": {}}
#: every ``SAMPLE``-th token stands for its block (16 per 1024) in the KV-DOWN tags' chain (``formhp_kv_down`` collects only these samples, segment by segment)
SAMPLE = 64
_W: Dict[str, Any] = {}
#: l3 (21.12., Befund C): the session memo's chain reads EVERY token (:func:`block_chain_exact`); one einsum over a zero-copy view of the request's
#: array('q'), measured at 1M tokens: 0.30 ms (in the container), 0.39 ms (build machine) -- below the old sampled form's stated cost of < 2 ms. "0" = the sampled memo.
EXACT_ENV = "FLLIPER_FORMHP_REPREFILL_EXACT"
_WX: Dict[str, Any] = {}


def enabled() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_REPREFILL.get())
    except Exception:  # noqa: BLE001 -- the env layer is not up: the default
        import os

        return (os.environ.get("FLLIPER_FORMHP_REPREFILL", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _weights(nblocks: int):
    import numpy as np

    if "w" not in _W or len(_W["w"]) < nblocks:
        rng = np.random.default_rng(1102)
        _W["r"] = rng.integers(1, 2 ** 63, size=BLOCK // SAMPLE, dtype=np.uint64) | np.uint64(1)
        _W["w"] = rng.integers(1, 2 ** 63, size=max(nblocks, 4096), dtype=np.uint64) | np.uint64(1)
    return _W["r"], _W["w"]


def _chain_of_samples(samples, n: int) -> List[int]:
    import numpy as np

    r, w = _weights(n)
    a = np.asarray(samples[: n * (BLOCK // SAMPLE)], dtype=np.uint64).reshape(n, BLOCK // SAMPLE)
    h = (a * r).sum(axis=1, dtype=np.uint64)
    return np.cumsum(h * w[:n], dtype=np.uint64).tolist()


def block_chain(ids) -> List[int]:
    """Cumulative hash of the sampled tokens of every full ``BLOCK``-token block of ``ids`` (equal entries = equal sampled prefix, within this
    process). Vectorised on 1/``SAMPLE`` of the tokens: a stride slice of the list, one multiply-sum per block, one cumulative sum."""
    n = len(ids) // BLOCK
    if n <= 0:
        return []
    return _chain_of_samples(ids[: n * BLOCK : SAMPLE], n)


def exact_on() -> bool:
    import os

    return (os.environ.get(EXACT_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _weights_exact(nblocks: int):
    import numpy as np

    if "w" not in _WX or len(_WX["w"]) < nblocks:
        rng = np.random.default_rng(1221)
        _WX["r"] = rng.integers(1, 2 ** 63, size=BLOCK, dtype=np.uint64) | np.uint64(1)
        _WX["w"] = rng.integers(1, 2 ** 63, size=max(nblocks, 4096), dtype=np.uint64) | np.uint64(1)
    return _WX["r"], _WX["w"]


def block_chain_exact(ids) -> List[int]:
    """Cumulative hash of EVERY token of every full ``BLOCK``-token block of ``ids``: equal entries = equal prefix of whole blocks (within this
    process, up to a 64-bit collision). One multiply-sum per block over a zero-copy view of an 8-byte token array (``array('q')``, the request's
    ``origin_input_ids``); any other sequence is converted once."""
    import numpy as np

    n = len(ids) // BLOCK
    if n <= 0:
        return []
    r, w = _weights_exact(n)
    if getattr(ids, "itemsize", 0) == 8 and hasattr(ids, "buffer_info"):
        a = np.frombuffer(ids, dtype=np.int64, count=n * BLOCK)
    else:
        a = np.asarray(ids[: n * BLOCK], dtype=np.int64)
    h = np.einsum("ij,j->i", a.view(np.uint64).reshape(n, BLOCK), r)    # uint64, wrapping: no n x BLOCK temporary (0.3-0.4 ms at 1M tokens)
    return np.cumsum(h * w[:n], dtype=np.uint64).tolist()


def session_chain(ids) -> List[int]:
    """The chain the SESSION memo is keyed by: exact (:func:`block_chain_exact`) unless ``FLLIPER_FORMHP_REPREFILL_EXACT=0`` (the sampled chain)."""
    return block_chain_exact(ids) if exact_on() else block_chain(ids)


def block_chain_sampled(samples, total: int) -> List[int]:
    """:func:`block_chain` from the samples alone: ``samples`` = the tokens at the global positions 0, SAMPLE, 2 x SAMPLE ... of a chain of
    ``total`` tokens (bit-identical to ``block_chain`` of the whole chain; formhp_kv_down collects them segment by segment without ever
    materialising the chain)."""
    n = int(total) // BLOCK
    if n <= 0 or len(samples) < n * (BLOCK // SAMPLE):
        return []
    return _chain_of_samples(samples, n)


def session_known(chain: List[int]) -> int:
    """Tokens of the leading blocks ``chain`` shares with some remembered prompt: membership of ``chain[k]`` is monotone in k (a prompt that holds
    chain[k] holds every earlier entry too), so the longest shared prefix is found by bisection."""
    if not chain or not _SET:
        return 0
    lo, hi = 0, len(chain)            # chain[:lo] known, chain[hi:] unknown
    while lo < hi:
        mid = (lo + hi) // 2
        if chain[mid] in _SET:
            lo = mid + 1
        else:
            hi = mid
    return lo * BLOCK


def session_stages(chain: List[int], tokens: int) -> int:
    """Bitmask (bit f = stage f) of the YaRN stages in which the session's deepest known block (``tokens`` = ``session_known``) was ever computed (by any
    remembered prompt); 0 = unknown. A shared prefix computed in stage 2 by one agent and in stage 1 by another carries both bits."""
    k = int(tokens) // BLOCK
    if k <= 0 or k > len(chain):
        return 0
    return int(_STAGE.get(chain[k - 1], 0))


def remember(chain: List[int], stage: int = 1) -> None:
    if not chain:
        return
    _SEQ[0] += 1
    _MEMO[_SEQ[0]] = chain
    for v in chain:
        _SET[v] = _SET.get(v, 0) + 1
        _STAGE[v] = _STAGE.get(v, 0) | (1 << int(stage))
    while len(_MEMO) > MEMO_MAX:
        _k, old = _MEMO.popitem(last=False)
        for v in old:
            c = _SET.get(v, 0) - 1
            if c <= 0:
                _SET.pop(v, None)
                _STAGE.pop(v, None)
            else:
                _SET[v] = c


def note_kvdown(ids, kind: str, tokens: int = 0, now: Optional[float] = None, *, samples=None, total: int = 0) -> bool:
    """formhp-kvdowntag-1102: KV-DOWN took a node off the card; either ``ids`` (the node's whole token chain from the root) or, without ever
    building that chain, its ``samples`` (tokens at the global positions 0, SAMPLE, ... of a chain of ``total`` tokens). Stores the chain's last
    full-block value + block count so a later re-prefill of the same chain can name it (:func:`kvdown_match`). Log-only. Never raises."""
    if not enabled():
        return False
    try:
        if samples is not None:
            chain = block_chain_sampled(samples, total)
        else:
            if ids is None or len(ids) < BLOCK:
                return False
            chain = block_chain(ids)
        if not chain:
            return False
        _SEQ[0] += 1
        _KVD[_SEQ[0]] = (str(kind), len(chain), int(chain[-1]), int(tokens), time.monotonic() if now is None else float(now))
        while len(_KVD) > KVD_MAX:
            _KVD.popitem(last=False)
        _KVD_STAT["tagged"] += 1
        return True
    except Exception:  # noqa: BLE001 -- an instrument
        return False


def kvdown_match(chain: List[int], matched: int) -> Optional[Tuple[str, int, int]]:
    """The deepest KV-DOWN tag whose whole chain is a prefix of ``chain`` and reaches beyond ``matched`` (the tokens the new prompt had to compute
    again): ``(kind, tokens tagged, reach in tokens)`` or None. The reach is also evidence the server HAD those tokens (it held that chain): it
    counts as "known" like the session memo. Linear over at most ``KVD_MAX`` tags."""
    best: Optional[Tuple[str, int, int]] = None
    best_n = 0
    for kind, n, last, toks, _t in _KVD.values():
        if n > best_n and len(chain) >= n and int(chain[n - 1]) == last and n * BLOCK > int(matched):
            best, best_n = (kind, toks, n * BLOCK), n
    return best


def classify(lost: int, matched: int, hwm: int, session: int, anchor: Optional[Tuple], l2l: Optional[Tuple],
             kvd: Optional[Tuple[str, int, int]] = None, yarn: bool = False, rate_stalled: bool = False,
             state: Optional[Tuple] = None) -> str:
    """The reason the known tokens were computed again, from the marks the request carries. ``yarn``: the request crossed a YaRN stage boundary
    (retracted by ``retract_rope_crossings``, or born in a higher stage than the stage its session was computed in) -- the re-prefill is the
    WANTED one (another RoPE factor: every cached key is unusable), never a loss: named first, before any store / KV-DOWN cause."""
    if lost <= 0:
        return "-"
    if yarn:
        return "yarn_stage"
    if rate_stalled:
        # formhp-treemiss-1113: the scheduler admitted the request ``rate_stalled`` (``#1317k PREFETCH DEFER STALLED arm=rate``) -- its store read never started, so the known prefix was computed again
        # although the store held it: named here instead of the generic ``tree_miss_known_session`` (B4 rid daa75f5c: matched=0 lost=122880)
        return "prefetch_rate_stalled"
    if anchor and len(anchor) >= 4 and not anchor[3]:
        return "anchor_miss:%s" % (anchor[1],)
    if state:
        # formhp-statecause-1129 (boot ..._dcabe1fb51_1129_130834, rid 099db58d): the match was REFUSED for a missing recurrent state
        # (``[#928 anchor] REFUSING resume ... NONE-ON-THIS-PATH``, the KV stood) and the line read ``kvdown_l2`` -- an old KV-DOWN tag of
        # the same chain won. The refusal's own mark (``_rp_state``, mamba_component) names it; a named anchor miss above stays more specific.
        return "state_%s" % (state[0],)
    if l2l:
        kind, verdict = str(l2l[0]), str(l2l[1])
        if kind == "scope":
            return "l2lost_scope"
        if kind == "error":
            return "l2lost_error"
        if verdict.startswith("declined"):
            return "l2lost_declined:%s" % verdict.split(":", 1)[-1].split("/")[0]
        return "l2lost_read_short"
    if kvd:
        return "kvdown_%s" % (kvd[0],)
    if hwm > matched:
        return "lost_while_queued"
    if session > matched:
        return "tree_miss_known_session"
    return "other"


def _flush(now: float, log) -> None:
    a = _AGG
    if a["t0"] is None or a["reqs"] == 0:
        a["t0"] = now
        return
    by = ",".join("%s:%d" % (k, v) for k, v in sorted(a["by"].items(), key=lambda kv: -kv[1])) or "-"
    log("%s-MIN window=%.0fs reqs=%d computed=%d lost=%d lost_reqs=%d by_cause=%s census_ms=%.1f (lost = tokens computed again that the server had computed before for the same "
        "session / prefix; census_ms = this instrument's own time)%s", MARK, now - a["t0"], a["reqs"], a["computed"], a["lost"], a["lost_reqs"], by, a["ms"],
        _pprof.mark(now - a["t0"]))
    a.update(t0=now, reqs=0, computed=0, lost=0, lost_reqs=0, ms=0.0, by={})


def note_prefill_end(req, rank0: bool = True, now: Optional[float] = None, log=None) -> Optional[Dict[str, Any]]:
    """Called once per request when its prefill ends. Returns the record (tests); never raises into the scheduler."""
    if not rank0 or not enabled():   # only rank 0 prints: any other rank returns before any work
        return None
    log = log or logger.info
    try:
        t_in = time.perf_counter()
        now = time.monotonic() if now is None else now
        ids = req.origin_input_ids
        plen = len(ids)
        matched = max(0, min(plen, int(getattr(req, "cached_tokens", 0) or 0)))
        computed = max(0, plen - matched)
        hwm = int(getattr(req, "_l2l_hwm", 0) or 0)
        chain = block_chain(ids) if plen >= BLOCK else []          # sampled: the KV-DOWN tags' form (kvdown_match below)
        schain = session_chain(ids) if plen >= BLOCK else []       # l3 (Befund C): the session memo's own chain, every token
        session = session_known(schain)
        stage = int(getattr(req, "rope_stage", 1) or 1)
        mask = session_stages(schain, session)
        mark = getattr(req, "_rp_yarn", None)
        try:
            req._rp_yarn = None    # consumed: only the prefill that follows the crossing is the wanted one (a later memory retraction of the same request is a loss)
        except Exception:  # noqa: BLE001
            pass
        # a born-higher request is the wanted stage change only if the deepest known block was NEVER computed in this stage (a shared prefix some other agent
        # already computed in this stage should have been hit)
        rate_mark = bool(getattr(req, "_rp_rate_stalled", False))
        try:
            req._rp_rate_stalled = False    # consumed like _rp_yarn (review of 158ef732b7, 2): only the prefill that follows the stalled admission carries the cause; a later retraction / re-prefill of the request is its own
        except Exception:  # noqa: BLE001
            pass
        yarn = bool(mark) or (stage > 1 and mask != 0 and not ((mask >> stage) & 1))
        remember(schain, stage)
        kvd = kvdown_match(chain, matched) if (chain and _KVD) else None
        known = max(hwm, session, kvd[2] if kvd else 0)
        lost = min(computed, max(0, known - matched))
        if kvd and lost > 0:
            _KVD_STAT["matched"] += 1
        state_mark = getattr(req, "_rp_state", None)
        try:
            req._rp_state = None    # consumed like the other marks: only the prefill that follows the refusal carries the cause
        except Exception:  # noqa: BLE001
            pass
        cause = classify(lost, matched, hwm, session, getattr(req, "_rp_anchor", None), getattr(req, "_rp_l2lost", None), kvd, yarn, rate_mark,
                         state=state_mark)
        l3d = int(getattr(req, "_l3d_restored", 0) or 0)   # line l3: the rows of ``matched`` the disk tier read back for this request (FORMHP-L3D)
        rec = dict(rid=str(getattr(req, "rid", "?")), prompt=plen, matched=matched, computed=computed, session_prefix_known=known, hwm=hwm, session=session, lost=lost, cause=cause, rope_stage=stage, l3d=l3d)
        a = _AGG
        if a["t0"] is None:
            a["t0"] = now
        a["reqs"] += 1
        a["computed"] += computed
        if lost > 0:
            if cause != "yarn_stage":   # the wanted stage-change re-prefill is named in by_cause but is no loss: not in lost / lost_reqs (the watcher's count)
                a["lost"] += lost
                a["lost_reqs"] += 1
            a["by"][cause] = a["by"].get(cause, 0) + lost
        a["ms"] += (time.perf_counter() - t_in) * 1e3
        log("%s rid=%s prompt=%d session_prefix_known=%d matched=%d (device=%d host=%d store=%d) computed=%d lost=%d cause=%s hwm=%d session=%d retracted=%d rope_stage=%d l3d=%d",
            MARK, rec["rid"], plen, known, matched, int(getattr(req, "cached_tokens_device", 0) or 0), int(getattr(req, "cached_tokens_host", 0) or 0),
            int(getattr(req, "cached_tokens_storage", 0) or 0), computed, lost, cause, hwm, session, int(bool(getattr(req, "retracted_stain", False))), stage, l3d)
        if now - a["t0"] >= WINDOW_S:
            _flush(now, log)
        return rec
    except Exception as exc:  # noqa: BLE001 -- an instrument never breaks the result path
        try:
            logger.debug("%s skipped: %r", MARK, exc)
        except Exception:  # noqa: BLE001
            pass
        return None
