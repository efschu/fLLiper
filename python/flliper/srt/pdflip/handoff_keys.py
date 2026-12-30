"""xsn328/329 (18.09.2026): D's dormant re-reads of a held request answered
zero although P had completed the pages -- D's own page keys (hashed from
its ids) matched P's for the first 64 tokens only. P hands its page keys
over (handoff file); the dormant prefetch uses THOSE keys, so the
store is asked for exactly the pages P wrote. Pure helpers, desk-testable.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)


def keys_for_span(page_keys: Optional[Sequence[str]], matched_len: int, n_tokens: int,
                  page_size: int = 1) -> Optional[List[str]]:
    """The handed-over keys of the pages covering tokens
    [matched_len, matched_len + n_tokens), or None when the hand-off does not
    cover that span (then the caller hashes as before)."""
    if not page_keys or n_tokens <= 0 or page_size <= 0:
        return None
    if matched_len % page_size:
        return None
    p0 = matched_len // page_size
    n_pages = (n_tokens + page_size - 1) // page_size
    if p0 >= len(page_keys):
        return None
    # partial coverage is fine: P's list is one page short of the ids (the
    # last token has no cached page); the reader hashes the tail itself
    return [str(k) for k in page_keys[p0:p0 + n_pages]]


def fallback_page_offset(n_ids: Optional[int], prefetch_length: int, page_size: int,
                         span_base: Optional[int] = None) -> Optional[int]:
    """First page of the tree's fallback slice (operation.pdflip_page_keys).
    With ``span_base`` (the caller's matched length) the span starts there.
    Without it, ``n_ids - prefetch_length`` -- only right for an untrimmed
    tail read: a read trimmed or truncated at its END (fork/told trim, host
    pool truncation) shifts that start by the trimmed length and hands the
    store the keys of later pages (27B 01.10.: KV and Mamba shifted)."""
    page = int(page_size)
    if page <= 0:
        return None
    if span_base is not None:
        base = int(span_base)
        if base < 0 or base % page:
            return None
        return base // page
    if n_ids is None:
        return None
    return (int(n_ids) - int(prefetch_length)) // page
def span_key_offset(key_base: Optional[int], n_ids: Optional[int], span_len: int,
                    page_size: int = 1) -> Optional[int]:
    """Index of the first handed-over key of a store-read span (pages).

    The chain is indexed from the request start, so the span's keys start at
    the span's ABSOLUTE start ``key_base`` (the caller's matched prefix) --
    the same ``p0`` :func:`keys_for_span` slices at. Without it, the legacy
    derivation "ids minus span" (correct only when the span runs to the very
    end of the ids). It does not when P hands over all N ids of a request it
    trimmed (fork: 5 more, N-1 trim: 1 more), when the span is a bigram key
    (one unit short of its tokens) or when the host pool truncated it --
    measured offset=36870 for a span starting at 36864 (N3c 10012013), and
    D placed P's KV and end-anchor state 6 positions early."""
    if page_size <= 0:
        return None
    if key_base is not None:
        return int(key_base) // int(page_size)
    if n_ids is None:
        return None
    return (int(n_ids) - int(span_len)) // int(page_size)


def first_mismatch(a: Sequence[str], b: Sequence[str]) -> Optional[int]:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


#: reads whose keys were compared, and those whose were others
COMPARED: Dict[str, int] = {"reads": 0, "others": 0}


def own_keys(own: List[str], handed: Optional[Sequence[str]], rid: str, last_hash: Optional[str] = None) -> List[str]:
    """The keys a store read asks for: the reader's own. A page's key is the hash chain over every token up to it, so what lies under it is this text's.

    ``handed`` is group P's list for the same prefix, cut out of its chain by POSITION. It used to be taken in place of the own ones, from the time when the trees of the two groups built their keys in
    two forms; both take the same one now (``FLLIPER_HICACHE_BIGRAM_KEYS`` on both). A list that was cut at another place, or that a later registration of the same request has laid down while an earlier
    read of it is still under way, would bring K/V and state of other tokens, both shifted alike, and nobody would notice. So the two are compared at every read: where they are the same there is
    nothing to choose, where they are not it is an error, and the pages that are not found are computed anew."""
    k = min(len(handed), len(own)) if handed else 0
    if not k:
        return own
    COMPARED["reads"] += 1
    n, theirs = COMPARED["reads"], list(handed[:k])
    if theirs != own[:k]:
        COMPARED["others"] += 1
        at = first_mismatch(own[:k], theirs)
        logger.error("#1442 HANDOFF-KEYS ERROR rid=%s: of %d pages group P's keys are others than this rank's own from page %d on (%s, not %s; in front of them: %s; %d of %d reads so far): read with its own, "
                     "what is not there is computed anew", rid, k, at, str(theirs[at])[:12], str(own[at])[:12], (last_hash or "")[:12] or "nothing", COMPARED["others"], n)
    elif n <= 12 or n % 256 == 0:
        logger.info("#1442 HANDOFF-KEYS rid=%s pages=%d covered=%d first_mismatch=None last_hash=%s (own vs P's keys: the same; n=%d)", rid, len(own), k, (last_hash or "")[:12], n)
    return own


# ---------------------------------------------------------------------------
# TK (26.09.): PP0-AUTHORITATIVE KEY SOURCE on the carrierless P form.
#
# Every rank used to decide its own key source by reading the hand-off file
# at its OWN registration time: PP0 at intake, a follower one or more passes
# later at the told absorb. A file that appears (P's own leg-1 finish of a
# re-routed rid) or disappears (a hold release removes it) between the two
# reads splits the source: PP0 reads with its own hashes, the follower with
# the file's keys (or the reverse). Different keys, a shorter follower read,
# #1400 STORE-TOLD MISMATCH, rank exit, group death. PP0 now sends a digest of
# the chain it used with the told; the follower adopts that decision and never
# decides from its own file read. Pure helpers, desk-testable.
# ---------------------------------------------------------------------------

#: req attribute: PP0 used no hand-off chain -- this rank must not read one.
OFF_ATTR = "_pdflip_handoff_off"
CHAIN_ATTR = "_pdflip_handoff_page_keys"
#: P4b-fix (28.09.): sticky "this rank read P's hand-off record for this rid" -- the
#: record is removed at the wake (scheduler._pdflip_release_dormant_hold) and the chain
#: attribute can be cleared (adopt_pp0_decision), but P prefilled the rid either way;
#: pdflip/settle_writer.observe counts it as the chain (p-handoff, never "no writer").
SEEN_ATTR = "_pdflip_handoff_seen"
#: S75 (19.10.): WHICH group wrote the record(s) this rank read for the rid --
#: tri-state: None = never read a labelled record (a legacy record, or a chain from
#: elsewhere: counted as P, as before), True = a record P wrote (or an unlabelled
#: one) was read, False = only records D itself wrote were read (D's own
#: ``cache_finished_req`` record of a D-direct request: no P behind it).
P_SEEN_ATTR = "_pdflip_handoff_p_seen"
#: S75: the longest page-key chain of a record P wrote for the rid -- the most pages
#: P's write-through can ever put in the store for it (None = unknown)
P_PAGES_ATTR = "_pdflip_handoff_p_pages"
#: S75: the longest prompt (token ids) of a record P wrote for the rid -- the token
#: span behind those pages (a second, page-size-independent bound)
P_TOKENS_ATTR = "_pdflip_handoff_p_tokens"


def note_record_writer(req, rec, chain) -> None:
    """S75: remember who wrote the record ``chain`` came from (see
    :data:`P_SEEN_ATTR`). Never raises (a frozen double keeps the old view)."""
    from flliper.srt.pdflip import handoff as _ho

    try:
        if _ho.record_writer(rec) == "D":
            if getattr(req, P_SEEN_ATTR, None) is None:
                setattr(req, P_SEEN_ATTR, False)
            return
        setattr(req, P_SEEN_ATTR, True)
        if _ho.record_writer(rec) == "P" and chain:
            have = getattr(req, P_PAGES_ATTR, None)
            setattr(req, P_PAGES_ATTR, max(int(have or 0), len(chain)))
            ids = rec.get("input_ids") if isinstance(rec, dict) else None
            if ids:
                have_t = getattr(req, P_TOKENS_ATTR, None)
                setattr(req, P_TOKENS_ATTR, max(int(have_t or 0), len(ids)))
    except Exception:  # noqa: BLE001 - a frozen double
        pass


#: TITO review 22.10.: rid -> times a hand-off record's ids differed from the
#: reading request's ids (bounded; the instrument of :func:`note_ids_differ`)
IDS_DIFFER: "Dict[str, int]" = {}


def record_ids_differ(rec, req) -> bool:
    """True when the hand-off record ``rec`` and ``req`` both carry token ids
    and they differ over their common length.

    WHY (TITO review 22.10.): P's page keys are a hash chain over P's ids; the
    readers (controller ``_storage_hit_query``, which compares them with its own
    now: :func:`own_keys`; the tree's fallback slice) took them for the covered
    prefix WITHOUT comparing ids. As
    long as D tokenized the same text as P that held by construction. Since the
    front carries TITO ids (pdflip/front_tito.py) a leg that lost the carried
    ids (front book eviction, a future path) runs under the render's ids while
    P's record holds the TITO ids: same bytes, other ids, other KV. Unknown ids
    on either side = False (the legacy behaviour)."""
    rids = rec.get("input_ids") if isinstance(rec, dict) else None
    mine = getattr(req, "origin_input_ids", None)
    if not rids or mine is None:
        return False
    try:
        m = min(len(rids), len(mine))
        if m <= 0:
            return False
        import numpy as np

        a = np.asarray(rids[:m], dtype=np.int64)
        b = np.asarray(list(mine[:m]) if not hasattr(mine, "dtype") else mine[:m], dtype=np.int64)
        return not bool(np.array_equal(a, b))
    except Exception:  # noqa: BLE001 - an unreadable record: legacy behaviour
        return False


def note_ids_differ(req, rec) -> None:
    """One warning per rid (and a bounded count) for :func:`record_ids_differ`."""
    import logging

    rid = str(getattr(req, "rid", None))
    n = IDS_DIFFER.get(rid, 0) + 1
    IDS_DIFFER[rid] = n
    while len(IDS_DIFFER) > 4096:
        IDS_DIFFER.pop(next(iter(IDS_DIFFER)))
    if n > 1:
        return
    try:
        from flliper.srt.pdflip import handoff as _ho

        rids = list(rec.get("input_ids") or ())
        mine = list(getattr(req, "origin_input_ids", None) or ())
        fd = next((i for i, (x, y) in enumerate(zip(rids, mine)) if int(x) != int(y)), min(len(rids), len(mine)))
        writer = _ho.record_writer(rec)
    except Exception:  # noqa: BLE001 - the line is an instrument
        rids, mine, fd, writer = [], [], -1, "?"
    logging.getLogger(__name__).warning(
        "#1442 HANDOFF-IDS-DIFFER rid=%s rec_n=%d req_n=%d first_diff=%d writer=%s (the hand-off record's ids "
        "are not the ids this request runs under: its page keys would load another sequence's KV -- own "
        "hashes, chain off for the rid; TITO carrier lost on a leg?)",
        rid, len(rids), len(mine), fd, writer)


def chain_digest(chain: Optional[Sequence[str]]) -> str:
    """"" for no chain; else a short content digest plus the page count."""
    if not chain:
        return ""
    import hashlib

    h = hashlib.sha1("\x00".join(str(k) for k in chain).encode()).hexdigest()[:16]
    return f"{h}:{len(chain)}"


def resolve_chain(req, reader) -> Optional[List[str]]:
    """The hand-off chain this rank's registration reads with (the whole
    chain, indexed from token 0), or None = own hashes. ``reader(rid)`` returns
    the hand-off record (pdflip.handoff.read). A rank that adopted PP0's "no
    chain" decision never reads the file; a missing file is retried on every
    registration, never cached (xsn331: the first prefetch on D races P's
    hand-off write)."""
    if getattr(req, OFF_ATTR, False):
        return None
    chain = getattr(req, CHAIN_ATTR, None)
    if not chain:
        rec = reader(getattr(req, "rid", None))
        chain = list(rec.get("page_keys") or []) if rec else None
        if chain and record_ids_differ(rec, req):
            # TITO review 22.10.: the record's page keys belong to OTHER ids than
            # this request runs under -- used, they would load another sequence's
            # KV into this tree. Own hashes, and no rank reads the chain again
            # (OFF_ATTR: the scheduler marks PDFLIP_HANDOFF_OFF, so the tree's
            # fallback slice and a follower take none either).
            note_ids_differ(req, rec)
            try:
                setattr(req, OFF_ATTR, True)
                setattr(req, CHAIN_ATTR, None)
            except Exception:  # noqa: BLE001 - a frozen double
                pass
            return None
        if chain:
            setattr(req, CHAIN_ATTR, chain)
            note_record_writer(req, rec, chain)
    if chain:
        try:
            setattr(req, SEEN_ATTR, True)
        except Exception:  # noqa: BLE001 - a frozen double
            pass
    return list(chain) if chain else None


#: adopt verdicts
ADOPT_LEGACY = "legacy"      # no decision on the wire: this rank reads itself
ADOPT_NONE = "none"          # PP0 used own hashes: so does this rank
ADOPT_MATCH = "match"        # PP0's chain reproduced here
ADOPT_DISAGREE = "disagree"  # PP0 used a chain this rank cannot reproduce


def adopt_pp0_decision(req, digest: Optional[str], reader) -> str:
    """Follower: take PP0's key source for ``req`` before registering.
    ``digest`` None = an old sender (legacy, the rank decides itself)."""
    if digest is None:
        return ADOPT_LEGACY
    if digest == "":
        setattr(req, OFF_ATTR, True)
        setattr(req, CHAIN_ATTR, None)
        return ADOPT_NONE
    try:
        setattr(req, OFF_ATTR, False)
    except Exception:  # noqa: BLE001 - a frozen double
        pass
    chain = resolve_chain(req, reader)
    if chain_digest(chain) == digest:
        return ADOPT_MATCH
    # own hashes: on P they are the same content hashes P's chain was built
    # from, so a stale or missing file is the only way to disagree; the
    # admission's told comparison stays the authority on the outcome.
    setattr(req, OFF_ATTR, True)
    setattr(req, CHAIN_ATTR, None)
    return ADOPT_DISAGREE
