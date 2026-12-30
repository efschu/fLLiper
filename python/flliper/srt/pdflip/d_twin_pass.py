"""ZR-4 D-TWIN-PASS (01.10.): two requests in ONE D admission pass do not
compute the same tokens twice.

Metal y6h (D log ...dauer10011531, TP0): ``#969 EXTENT n=51 reqs=[
('pdflip-10-', 42880, 44402, 42880, 1522), ..., ('pdflip-10-', 42880, 44231,
42880, 1351)]`` -- two turns of one agent, both matched D's tree to 42880,
both extended from there in the same forward. Whatever their ids share
beyond 42880 was computed twice. P has TW (``p_twin_defer``: the later twin
waits at its intake until the first one published); D's admission had no
equivalent, its X-route and resume turns go straight into the adder.

THE RULE, inside ``PrefillAdder.add_one_req`` (D group only): a request whose
own extend would compute at least ``min_tokens`` tokens that a request
already in this pass computes too waits ONE pass (``AddReqResult.OTHER``).
The earlier one's forward inserts its pages into the tree; the next pass
matches the waiter deeper and it extends only what is its own. Nothing
waits on a decode, a flip or another group; the waiter loses at most one
forward and saves the shared span's compute.

Every term is a pure function of the requests' token ids, their matched
prefixes and the adder's order -- replicated identically on every rank of
the group, so the verdict is group-uniform without a collective.

qwen-1224: on the Qwen the
rule held the second of two prompts back (``shared=7799 ... waits one pass and
matches them from the tree``), and it computed all of its 7 995 tokens after
all. Two things were missing around the rule, both stand here now:

* THE RESULT FIRST (``result_first``). The overlapped loop plans a pass before
  it takes in the result of the one in front of it, and a prompt that ends in a
  pass enters the tree with its result (its states behind it: ``D-FORK-ANCHOR
  SET ... at=7744`` came after the plan). So the result of a pass somebody
  waits for is taken in before the next pass is planned. A long prompt's piece
  needs no wait: the plan of the next pass puts it into the tree itself.
* WHAT IT BROUGHT (``_after_wait``): one line for every request that waited --
  how deep it matches now, or that it waited for nothing.

* WHO COMES LATER (``running_first``, R2z of the scheduler's rules): the twin is
  not in the pass being planned but in the one the card computes already.

And ``put_back_for_sure``: the same verdict as ``waits``, asked before the pass
has a width -- the room of a pass is not lent for a prompt that is not in it.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from typing import Any, Iterable, List, Optional, Sequence, Tuple

from flliper.srt.pdflip.p_twin_defer import _same, shared_prefix_len

logger = logging.getLogger(__name__)

ENV = "FLLIPER_PDFLIP_D_TWIN_PASS"
ENV_MIN_TOKENS = "FLLIPER_PDFLIP_D_TWIN_PASS_MIN_TOKENS"
#: one KV page: below that the deeper match cannot take a page anyway
DEFAULT_MIN_TOKENS = 64
MARK = "PDFLIP-D-TWIN-PASS"

_N = [0]


def enabled(env=None) -> bool:
    e = os.environ if env is None else env
    if (e.get("FLLIPER_PDFLIP_GROUP", "") or "").strip().upper() != "D":
        return False
    return (e.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def min_tokens(env=None) -> int:
    e = os.environ if env is None else env
    try:
        return max(1, int(e.get(ENV_MIN_TOKENS, "") or DEFAULT_MIN_TOKENS))
    except ValueError:
        return DEFAULT_MIN_TOKENS


def _ids(req):
    ids = getattr(req, "full_untruncated_fill_ids", None)
    if ids is None:
        ids = getattr(req, "origin_input_ids", None)
    return ids if ids is not None else ()


def overlap(req, prefix_len: int, other) -> int:
    """Tokens ``req``'s extend from ``prefix_len`` shares with what ``other``
    computes in this pass (its admitted ``extend_range``)."""
    if getattr(req, "extra_key", None) != getattr(other, "extra_key", None):
        return 0
    rng = getattr(other, "extend_range", None)
    if rng is None:
        return 0
    o_start, o_end = int(rng.start), int(rng.end)
    lo = max(int(prefix_len), o_start)
    if o_end <= lo:
        return 0
    ia, ib = _ids(req), _ids(other)
    if len(ia) <= lo or len(ib) <= lo or ia[lo] != ib[lo]:
        return 0  # O(1): the two diverge at the first token both would compute
    shared = shared_prefix_len(ia, ib)
    return max(0, min(shared, o_end) - lo)


ENV_BRANCH = "FLLIPER_PDFLIP_D_TWIN_BRANCH"
_BR_N = [0]


def branch_on(env=None) -> bool:
    e = os.environ if env is None else env
    return (e.get(ENV_BRANCH, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


ENV_BRANCH_MIN = "FLLIPER_PDFLIP_D_TWIN_BRANCH_MIN_TOKENS"


def branch_min_tokens(env=None) -> int:
    """The smallest shared span worth a second track (its slot, gather row and the wavefront fallback of that chunk): in hf7a 10 of 12 twin waits shared only 100-1103 tokens (review). Default 2048."""
    e = os.environ if env is None else env
    try:
        return max(0, int(e.get(ENV_BRANCH_MIN, "") or 2048))
    except ValueError:
        return 2048


def _chunk() -> int:
    try:
        from flliper.srt.runtime_context import get_server_args

        return max(1, int(getattr(get_server_args(), "mamba_cache_chunk_size", 64) or 64))
    except Exception:  # noqa: BLE001 -- the FLA chunk of Form B
        return 64


def _page() -> int:
    """The tree's page: a key is whole pages."""
    try:
        from flliper.srt.runtime_context import get_server_args

        return max(1, int(getattr(get_server_args(), "page_size", None) or _chunk()))
    except Exception:  # noqa: BLE001 -- no server arguments: Form B's page is the chunk
        return _chunk()


def _reach(req) -> int:
    """How deep ``req`` can match its own text at most: its last token is computed (``Req._compute_max_prefix_len``), a tree keyed by pairs of tokens needs the one behind the place as well, and a page is
    matched whole or not at all. A state deeper than this is there for others, not for him. (Where the tree's keys are single tokens this is a page too careful, once in 64 lengths.)"""
    n = len(_ids(req))
    own = getattr(req, "_compute_max_prefix_len", None)
    most, page = min(int(own(n)) if callable(own) else n, n - 1), _page()
    return max(0, most - 1) // page * page


def _goes_on(req, shared: int) -> int:
    """How deep ``req`` can go on inside the ``shared`` tokens it has in common with another prompt: no deeper than it can match itself (:func:`_reach`), and not at their very end -- in a tree keyed by pairs
    of tokens the key of a place holds the token behind it, and there the two differ already."""
    return min(int(shared) - 1, _reach(req))


def plan_shared_end_state(req, other, n: int, prefix_len: int) -> int:
    """formhp-linec-1112 (hf7a 10:18-10:22: 29 ``branch_point_never_anchored`` + 18432-token matched=0 losses of a burst of ~20 requests sharing an 18.4k head; ``PDFLIP-D-TWIN-PASS rid=c67e4c4c twin=57729d8e
    prefix=3840 shared=14687``): the twin waits one pass to match what the earlier request computes -- but on a hybrid model the deeper KV match is useless WITHOUT a recurrent state at the shared end: the waiter
    resumed at 3840 and recomputed the 14.6k anyway. The earlier request's step is the one that computes the shared span, so ITS step gets the state at the span's end: ``other.mamba_branching_seqlen`` = the shared
    end rounded DOWN to the FLA grid of ITS step (the branch track of that step lays the state there through the second track, ``turn_anchor._note_branch_step``; the step's own track stays at its end). The waiter
    then matches the node WITH its state next pass and computes only its own tail. Every term is a pure function of the requests' token ids and the adder's order: replicated on every rank, so the second track is planned
    uniformly. Not touched when the earlier request already carries a branching point of its own. Returns the planned depth or 0. ``FLLIPER_PDFLIP_D_TWIN_BRANCH=0`` off."""
    try:
        if not branch_on() or getattr(other, "mamba_branching_seqlen", None) is not None or int(n) < branch_min_tokens():
            return 0
        # review (B): only where the branch track RIDES (turn_anchor.d_branch_rides: group D, the track form armed, page % chunk == 0, the earlier request has no output) -- otherwise
        # schedule_batch lets a branching point REPLACE the step's own track and the earlier request loses its end anchor
        from flliper.srt.pdflip import turn_anchor as _ta
        from flliper.srt.runtime_context import get_server_args

        sa = get_server_args()
        if not _ta.d_branch_rides(sa, getattr(sa, "page_size", None), _chunk(), len(getattr(other, "output_ids", None) or ()) > 0):
            return 0
        rng = getattr(other, "extend_range", None)
        if rng is None:
            return 0
        o_start, o_end = int(rng.start), int(rng.end)
        shared_end = max(int(prefix_len), o_start) + int(n)
        if running_on():   # (off = every decision as before R2z, this one, too)
            shared_end = _goes_on(req, shared_end)
        chunk = _chunk()
        t = o_start + ((shared_end - o_start) // chunk) * chunk
        if not (o_start < t < o_end):
            return 0
        other.mamba_branching_seqlen = other._d_twin_branch = int(t)   # (qwen-1224: planned here, not found by its match)
        _BR_N[0] += 1
        k = _BR_N[0]
        if k <= 20 or k % 200 == 0:
            logger.info("PDFLIP-D-TWIN-BRANCH n=%d twin=%s waiter=%s state_at=%d shared_end=%d step=[%d,%d) (the earlier request's step lays the recurrent state at the end of the span it shares "
                        "with the waiter: the waiter resumes THERE next pass instead of recomputing the shared span)",
                        k, str(getattr(other, "rid", "?")), str(getattr(req, "rid", "?")), int(t), int(shared_end), o_start, o_end)
        return int(t)
    except Exception:  # noqa: BLE001 -- an accelerator of the twin rule, never a gate
        return 0


def waits(req, prefix_len: int, admitted: Iterable, *, env=None) -> bool:
    if not enabled(env):
        _after_wait(req, int(prefix_len))       # (a host without a group: what a wait for the pass on the card brought, :func:`running_first`)
        return False
    need = min_tokens(env)
    for other in admitted:
        if other is req:
            continue
        n = overlap(req, prefix_len, other)
        if n >= need:
            at = plan_shared_end_state(req, other, n, prefix_len)
            _note_wait(req, other, int(prefix_len), n, at)
            _N[0] += 1
            k = _N[0]
            if k <= 20 or k % 200 == 0:
                logger.info(
                    "%s rid=%s twin=%s prefix=%d shared=%d n=%d -- the twin computes these tokens in "
                    "this pass; this one waits one pass and matches them from the tree",
                    MARK, str(getattr(req, "rid", "?")), str(getattr(other, "rid", "?")),
                    int(prefix_len), n, k)
            return True
    _after_wait(req, int(prefix_len))
    return False


# ---- qwen-1224: around the rule ---------------------------------------------------------------------------------------------------------------
#: on a request that was put back: {twin, prefix (its match before the first wait), shared (the end of the shared span), at (the state the twin's step lays for it, 0 = none), passes, t0 (since when)}
WAIT_ATTR = "_d_twin_wait"
ENV_RESULT_FIRST = "FLLIPER_PDFLIP_D_TWIN_RESULT_FIRST"
#: results taken in first / waits that brought tokens / waits for nothing / tokens not computed twice
AFTER = {"first": 0, "taken": 0, "missed": 0, "tokens": 0}


def result_first_on(env=None) -> bool:
    e = os.environ if env is None else env
    return (e.get(ENV_RESULT_FIRST, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _note_wait(req, other, prefix_len: int, n: int, at: int) -> None:
    old = getattr(req, WAIT_ATTR, None) or {}
    rng = getattr(other, "extend_range", None)
    start = max(prefix_len, int(rng.start)) if rng is not None else prefix_len
    try:
        setattr(req, WAIT_ATTR, {"twin": str(getattr(other, "rid", "?")), "prefix": int(old.get("prefix", prefix_len)), "shared": start + int(n), "at": int(at or 0),
                                 "passes": int(old.get("passes", 0)) + 1, "t0": old.get("t0") or time.monotonic()})
    except Exception:  # noqa: BLE001 -- a request that takes no attribute: the rule as before, without its line
        pass


def _after_wait(req, prefix_len: int) -> None:
    """The adder asks for ``req`` again and nobody in front of it computes its tokens any more: what did the wait bring? One line, a warning if nothing."""
    w = getattr(req, WAIT_ATTR, None)
    if not w:
        return
    try:
        setattr(req, WAIT_ATTR, None)
        gained, rest = prefix_len - int(w["prefix"]), max(0, len(_ids(req)) - prefix_len)
        ms = (time.monotonic() - w["t0"]) * 1e3 if w.get("t0") else 0.0
        if gained > 0 and prefix_len >= int(w["at"]):
            AFTER["taken"] += 1
            AFTER["tokens"] += gained
            k = AFTER["taken"]
            if k <= 20 or k % 200 == 0:
                logger.info("%s TAKEN n=%d rid=%s twin=%s matched=%d (before it waited %d; shared to %d; %d pass(es), %.0f ms): it computes %d tokens, %d are not computed twice; in all %d",
                            MARK, k, str(getattr(req, "rid", "?")), w["twin"], prefix_len, w["prefix"], w["shared"], w["passes"], ms, rest, gained, AFTER["tokens"])
            return
        AFTER["missed"] += 1
        k = AFTER["missed"]
        if k <= 64 or k % 64 == 0:
            logger.warning("%s MISSED n=%d rid=%s twin=%s matched=%d (before it waited %d; shared to %d; the twin's step laid a state for it at %s; %d pass(es), %.0f ms): it waited %s and computes "
                           "%d tokens itself -- the twin's pages or its state were not in the tree when this pass was planned (%d other waits brought what they were for)",
                           MARK, k, str(getattr(req, "rid", "?")), w["twin"], prefix_len, w["prefix"], w["shared"], w["at"] or "no place", w["passes"], ms,
                           "for nothing" if gained <= 0 else "for less than it was put back for", rest, AFTER["taken"])
    except Exception:  # noqa: BLE001 -- a line about the rule never stops the admission
        pass


def _ends_in(batch: Any, sched: Any) -> set:
    """The rids whose prompts END in ``batch``: they enter the tree with its result. A long prompt's piece does not wait for it (``stash_chunked_request`` in front of the next plan)."""
    open_ = [r for r in (getattr(batch, "chunked_req", None), getattr(sched, "chunked_req", None)) if r is not None]
    return {str(getattr(r, "rid", "?")) for r in (getattr(batch, "reqs", None) or ()) if not any(r is o for o in open_)}


def result_first(sched: Any, batch: Any) -> bool:
    """True = somebody in the queue was put back behind a prompt that ends in ``batch`` (a prefill pass, just launched or just come back from the side thread): its result is taken in before the
    next pass is planned. Nothing else waits: the card computes ``batch`` until then. Every input is the same on every rank of a group."""
    try:
        wq = getattr(sched, "waiting_queue", None)
        if batch is None or not wq or not result_first_on():
            return False
        twins = {w["twin"] for w in (getattr(r, WAIT_ATTR, None) for r in wq) if w}
        if not twins or not batch.forward_mode.is_extend():
            return False
        hit = twins & _ends_in(batch, sched)
        if not hit:
            return False
        AFTER["first"] += 1
        k = AFTER["first"]
        if k <= 20 or k % 200 == 0:
            logger.info("%s RESULT FIRST n=%d twin=%s: its result is taken in before the next pass is planned, somebody waits for what it computes (%s=0 = planned beside it, as before)",
                        MARK, k, ",".join(sorted(hit))[:80], ENV_RESULT_FIRST)
        return True
    except Exception as exc:  # noqa: BLE001 -- the loop as before, named once
        if not AFTER.get("said"):
            AFTER["said"] = 1
            logger.warning("%s RESULT FIRST could not be judged: %s: %s (the overlap as before; named once)", MARK, type(exc).__name__, exc)
        return False


ENV_RUNNING = "FLLIPER_PDFLIP_D_TWIN_RUNNING"
#: tokens a newcomer has to find more in the tree than it matches now: below that its own pass beside the running one is the shorter way
RUNNING_MIN = 1024
#: on the scheduler, for one plan: (the pass on the card, who steps aside behind it)
ASIDE_ATTR = "_d_twin_aside"


def running_on(env=None) -> bool:
    e = os.environ if env is None else env
    return (e.get(ENV_RUNNING, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def newcomers_wait() -> bool:
    """Does R2z hold on this host? In group D with ZR-4's rule, on a Form B host whose start names no group with FORMHP-TWINS (``formhp_twins.on``)."""
    from flliper.srt import formhp_twins

    return running_on() and (enabled() or formhp_twins.on())


def _states_of(req: Any) -> list:
    """Where the step of ``req`` that is on the card lays recurrent states somebody can go on from: its second tracks with a slot (``turn_anchor``), and its own track at the end -- unless that is behind the
    prompt's last token or inside a page: the tree has no key of that length (FORMHP-END-ANCHOR)."""
    from flliper.srt.pdflip import turn_anchor as ta

    out = [int(p[0]) for p in (getattr(req, a, None) for a in ta._ATTR_KIND) if isinstance(p, tuple) and p[1] is not None]
    end = getattr(req, "mamba_last_track_seqlen", None)
    return out + ([int(end)] if end is not None and int(end) < len(_ids(req)) and int(end) % _page() == 0 else [])


def _through(result: Any) -> bool:
    """The card is through with that pass already: its result lies on the host (asked, not waited for). Only a host that plans alone asks: the ranks of a group would each hear something else and plan
    different passes -- there it counts as computing."""
    ev, solo = getattr(result, "copy_done", None), sys.modules.get("flliper.srt.formhp_detach")
    try:
        return ev is not None and solo is not None and solo.host_is_detached() is True and bool(ev.query())
    except Exception:  # noqa: BLE001 -- cannot tell: it computes
        return False


def _newcomer(req: Any, batch: Any, ends: set) -> bool:
    """Does the pass on the card (``batch``, the prompts in ``ends`` end in it) compute the beginning of ``req`` and lay a state inside it, :data:`RUNNING_MIN` tokens deeper than ``req`` matches now?"""
    if getattr(req, WAIT_ATTR, None) or len(getattr(req, "output_ids", None) or ()) > 0:
        return False                                                            # it has waited once, or it goes on writing
    from flliper.srt.formhp_chunk_fit import uncached_rows

    start = max(0, len(_ids(req)) - int(uncached_rows(req)))
    for other in batch.reqs:
        if str(getattr(other, "rid", "?")) not in ends or getattr(other, "extend_range", None) is None:
            continue
        n = overlap(req, start, other)
        shared = max(start, int(other.extend_range.start)) + n
        deepest = _goes_on(req, shared)
        at = max((t for t in _states_of(other) if t <= deepest), default=0)
        if at - start < RUNNING_MIN:
            continue
        _note_wait(req, other, start, n, at)
        AFTER["running"] = k = int(AFTER.get("running", 0)) + 1
        if k <= 20 or k % 200 == 0:
            logger.info("%s RUNNING n=%d rid=%s twin=%s: came while the twin's pass computes their beginning (shared to %d, a state at %d, its own match %d): planned as soon as that pass is in the tree (R2z; %s=0 = "
                        "beside it, as before)", MARK, k, str(getattr(req, "rid", "?")), str(getattr(other, "rid", "?")), shared, at, start, ENV_RUNNING)
        return True
    return False


def running_first(sched: Any) -> bool:
    """R2z of the scheduler's rules: a request that shares its beginning with one whose prompt is being computed just now is planned when that pass is through and its result in
    the tree -- only with the same beginning, once, at the longest until the first one has read it, never when the card is free. For everybody else R2 stands as it was.

    The rule in the adder (``waits``) does not see such a request: the pass was planned before it came. A client that opens a conversation with two requests at once sends the second one some 14 ms
    behind the first: it was planned beside the running pass, from the tree of before, and computed all of its 7 615 tokens, 2.6 s to its first token. The card is busy with the first one's pass until
    then either way.

    True = the pass's result is taken in before the next one is planned: nobody but such newcomers waits, or the card is through with the pass and the result only has to be fetched. Somebody else in
    the queue is planned beside the pass as ever; the newcomers step aside for that one plan (:func:`step_aside`). A long prompt's piece is in the tree with the next plan and needs no wait."""
    try:
        q, wq = getattr(sched, "result_queue", None), getattr(sched, "waiting_queue", None)
        if not q or not wq or not newcomers_wait():
            return False
        batch, result = q[-1][0], q[-1][1]
        if not batch.forward_mode.is_extend():
            return False
        ends = _ends_in(batch, sched)
        behind = [r for r in wq if _newcomer(r, batch, ends)]
        if not behind:
            return False
        if len(behind) < len(wq) and not _through(result):
            setattr(sched, ASIDE_ATTR, (batch, behind))
            return False
        return True
    except Exception as exc:  # noqa: BLE001 -- the overlap as before, named once
        if not AFTER.get("said_running"):
            AFTER["said_running"] = 1
            logger.warning("%s RUNNING could not be judged: %s: %s (the overlap as before; named once)", MARK, type(exc).__name__, exc)
        return False


def step_aside(sched: Any) -> List[Tuple[int, Any]]:
    """In front of a plan: who :func:`running_first` said waits for the pass on the card leaves the queue -> [(its place, the request)] for :func:`step_back` right behind the plan. Whatever sizes the pass
    -- its width, the room lent for it, the forecasts -- sees a queue without them. Nobody, once that pass is not the last one under way any more."""
    batch, behind = vars(sched).pop(ASIDE_ATTR, None) or (None, ())
    q = getattr(sched, "result_queue", None)
    if not behind or not q or q[-1][0] is not batch:
        return []
    ids = {id(r) for r in behind}
    held = [(i, r) for i, r in enumerate(sched.waiting_queue) if id(r) in ids]
    sched.waiting_queue[:] = [r for r in sched.waiting_queue if id(r) not in ids]
    return held


def step_back(sched: Any, held: Sequence[Tuple[int, Any]]) -> None:
    wq = sched.waiting_queue
    for i, req in held:
        wq.insert(min(i, len(wq)), req)


def put_back_for_sure(req: Any, prefix_len: int, ahead: Sequence[Tuple[Any, int, int]], page: int) -> Optional[int]:
    """The index in ``ahead`` -- (request, the first token it computes, how many), in the adder's order -- of the request behind which the adder puts ``req`` back in this pass, WHATEVER width the
    pass gets; None = it may ride. ``waits`` asks with the width at hand; here the smallest piece a pass can take (one page) has to hold the shared tokens already, and ``req`` must not match
    deeper than the other starts. Only a prompt with nothing written yet. No side effect, no line."""
    if not ahead or not enabled() or len(getattr(req, "output_ids", None) or ()) > 0:
        return None
    need, ids = min_tokens(), _ids(req)
    if need > int(page):
        return None
    for i, (other, start, _rows) in enumerate(ahead):
        start, end = int(start), int(start) + need
        if other is req or int(prefix_len) > start or len(ids) < end:
            continue
        if getattr(req, "extra_key", None) != getattr(other, "extra_key", None):
            continue
        ib = _ids(other)
        if len(ib) >= end and ids[start] == ib[start] and _same(ids, ib, end):
            return i
    return None
