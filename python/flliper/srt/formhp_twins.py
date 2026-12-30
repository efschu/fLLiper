# SPDX-License-Identifier: Apache-2.0
"""FORMHP-TWINS: rule R2z of the scheduler (SCHEDULER_RULES.md, "Zwillinge") on a Form B host whose start names no pdflip group -- the 95B's and the 422B's.

R2z: a waiting request that shares its beginning with one whose prompt is being computed is planned when that pass is through and its result in the cache. Only with the same beginning, at the longest until the
first one has read it, never when the card is free. For everybody else R2 stands: no wait.

WHAT IT IS FOR. A client sends two requests in the same moment whose prompts differ in the last message only. Both match the tree to the same place and read the rest in ONE pass: of 7 874 rows 3 776 twice.

THE RULE HERE, in the admission loop, for two that are planned together. A request whose new tokens a request already in this pass reads too is left out of it, ONCE, when
  1. that request's step lays a recurrent state inside the shared part, above what this one has matched and no deeper than this one can match itself: its own end, the branching point its match asked for, or the
     start of its last message. K/V alone is no place to go on from (14 600 tokens read again behind a wait);
  2. the pass line this boot measured (``formhp_vram_haus.BOSS.pass_line``: F + p x rows) gives it an earlier first token too: pass without it + gap + a pass of its rest < pass with both. Who is in the pass
     gains anyway. No line measured yet: nobody is left out.
Who waits behind it is admitted as ever. The pass is marked, its result is taken in the iteration that launched it (the way of ``formhp_short_first.result_now``), so its tokens are in the tree at the next look, one
pass later; then the request is admitted whatever the tree says.

THE OTHER CASE, the first one's pass is on the card when the second one comes, is ``pdflip/d_twin_pass.running_first``, on every Form B host; without a group this module's switch turns it, too.

A host that is group D has ZR-4 (``pdflip/d_twin_pass``) for the first case. It asks neither 2. nor whether 1. is so: there the step is asked for a state at the shared end, which pages of one token do not always
allow."""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-TWINS"
ENV = "FLLIPER_FORMHP_TWINS"
#: ms from the end of the first pass to the launch of the next one (the plan of a pass with one request: 13 ms, the launch behind it)
GAP_MS = 20.0
#: on the request: the state it was left out for
WAITED = "_formhp_twin_waits_for"
STATS: Dict[str, int] = {"left_out": 0, "back": 0, "short": 0}


def on() -> bool:
    """``auto`` (nothing said) = on a Form B host that names no group; group D has a rule of its own for the same two requests. 1 = there as well, 0 = nobody waits. Read per call."""
    said = str(os.environ.get(ENV, "") or "auto").strip().lower()
    if said == "auto":
        from flliper.srt.pdflip import turn_anchor as ta

        return ta._solo()
    return said in ("1", "true", "on", "yes")


def _ids(req: Any) -> Any:
    ids = getattr(req, "full_untruncated_fill_ids", None)
    return ids if ids is not None else (getattr(req, "origin_input_ids", None) or ())


def shared_to(a: Any, b: Any, lo: int) -> int:
    """How many leading ids two prompts share, looked for from ``lo`` on (0 = they differ before it)."""
    n = min(len(a), len(b))
    if n <= lo or a[lo] != b[lo] or a[:lo] != b[:lo]:
        return 0
    i, step = lo, 256
    while i < n and a[i:i + step] == b[i:i + step]:
        i += step
    if i >= n:
        return n
    for j in range(i, min(n, i + step)):
        if a[j] != b[j]:
            return j
    return min(n, i + step)


def states_of(req: Any, page: int, slot: bool, tree: Any = None) -> Tuple[int, ...]:
    """Where the step of an admitted request lays a recurrent state for sure (``ScheduleBatch._mamba_radix_cache_v2_req_prepare_for_extend`` + ``turn_anchor.note_step``): the step's own track, which the match's branching
    point takes over where it does not ride, and the start of the prompt's last message. ``slot``: a free slot is to be had for the second kind."""
    from flliper.srt.pdflip import turn_anchor as ta
    from flliper.srt.runtime_context import get_server_args

    sa = get_server_args()
    chunk = int(getattr(sa, "mamba_cache_chunk_size", 0) or 0)
    a, b = int(req.extend_range.start), int(req.extend_range.end)
    if chunk <= 0 or getattr(sa, "mamba_checkpoint_interval", None) is not None:
        return ()
    from flliper.srt.managers.schedule_batch import _end_anchor_back

    back = chunk if _end_anchor_back(req, tree, a, b - a, chunk) else 0      # FORMHP-END-ANCHOR: the end of a prompt on the grid has no key of its own length, the state before it is kept
    if b - a < chunk + back:
        return ()
    out, main, br = [], a + (b - a) // chunk * chunk - back, getattr(req, "mamba_branching_seqlen", None)
    if br is not None and a < int(br) < b and (int(br) - a) % chunk == 0:
        if not ta.d_branch_rides(sa, page, chunk, len(getattr(req, "output_ids", None) or ()) > 0):
            main = int(br)
        elif slot:
            out.append(int(br))
    out.append(main)
    t = ta.turn_step_pos(req, ta.armed(sa), a, b, chunk, page, main) if slot else None
    if t is not None and t % max(1, page) == 0 and t > int(getattr(req, "cache_protected_len", 0) or 0):
        out.append(int(t))
    return tuple(out)


def _shared_end(rng: Any, shared: int) -> int:
    """The last place of a step's grid inside the shared part (0 = none strictly inside the step)."""
    from flliper.srt.runtime_context import get_server_args

    chunk = int(getattr(get_server_args(), "mamba_cache_chunk_size", 0) or 0)
    a, b = int(rng.start), int(rng.end)
    t = a + (shared - a) // chunk * chunk if chunk > 0 else 0
    return t if a < t < b else 0


def _slot_to_be_had(pool: Any) -> bool:
    al = getattr(pool, "mamba_allocator", None)
    if al is None:
        return False
    strict = getattr(al, "_cold_strict", None)          # the Form B host after the detach: a draw puts the tree's oldest state aside when no slot is free
    return int(al.available_size()) >= 2 or bool(callable(strict) and strict())


def earlier(line: Optional[Tuple[float, float]], rows_in: int, rows_own: int, rest: int, gap_ms: float = GAP_MS) -> Optional[Tuple[float, float, float]]:
    """(ms to the end of the pass with both, of the pass without it, of its own pass behind that) when the last is the earlier one, else None."""
    if line is None or rows_in <= 0:
        return None
    f, p = float(line[0]), float(line[1])
    both, first = f + p * (rows_in + rows_own), f + p * rows_in
    own = first + gap_ms + f + p * max(1, rest)
    return (both, first, own) if own < both else None


def left_out(sched: Any, adder: Any, req: Any) -> bool:
    """Is ``req`` left out of the pass the adder builds? At most once per request. Never raises (named once per kind: it is admitted as ever)."""
    try:
        n = len(req.prefix_indices)
        want = getattr(req, WAITED, None)
        if want is not None:
            if want >= 0:
                setattr(req, WAITED, -1)
                STATS["back"] += 1
                STATS["short"] += int(n < want)
                k = STATS["back"]
                if k <= 8 or k & (k - 1) == 0 or n < want:
                    (logger.warning if n < want else logger.info)("%s back n=%d rid=%s matched=%d, the state it waited for: %d%s (so far %d of them short)", MARK, k, getattr(req, "rid", "?"), n, want,
                                                                  "" if n >= want else " -- NOT THERE, the pass it waited gave it nothing", STATS["short"])
            return False
        if not adder.can_run_list or getattr(req, "grammar", None) is not None or getattr(req, "input_embeds", None) is not None:
            return False
        ids, page = _ids(req), int(getattr(sched, "page_size", None) or getattr(getattr(sched, "tree_cache", None), "page_size", 1) or 1)
        from flliper.srt.pdflip import d_twin_pass as _tp

        rows_own, slot, best, far = len(ids) - n, None, None, None
        for other in adder.can_run_list:
            rng = getattr(other, "extend_range", None)
            if other is req or rng is None or getattr(other, "grammar", None) is not None or getattr(other, "extra_key", None) != getattr(req, "extra_key", None):
                continue
            oids = _ids(other)
            lo = max(n, int(rng.start))
            if int(rng.end) != len(oids) or lo >= int(rng.end):       # (a prompt read in pieces: its end is passes away)
                continue
            s = shared_to(ids, oids, lo)
            if s <= lo:
                continue
            if slot is None:
                slot = _slot_to_be_had(getattr(sched, "req_to_token_pool", None))
            at = max((t for t in states_of(other, page, slot, getattr(sched, "tree_cache", None)) if n < t <= _tp._goes_on(req, s)), default=None)
            if at is not None and (best is None or at > best[0]):
                best = (at, s, other)
            elif at is None and slot and (far is None or s > far[1]):
                far = (_shared_end(rng, _tp._goes_on(req, s)), s, other, lo)
        plan = None
        if best is None and far is not None and far[0] > n:
            best, plan = far[:3], far[3]        # nothing lies there: the first one's step is asked to lay one, where the branch track rides (d_twin_pass.plan_shared_end_state)
        if best is None:
            return False
        from flliper.srt import formhp_vram_haus as _vh

        line = _vh.BOSS.pass_line()
        rows_in = sum(int(r.extend_range.end) - int(r.extend_range.start) for r in adder.can_run_list if getattr(r, "extend_range", None) is not None)
        ms = earlier(line, rows_in, rows_own, len(ids) - best[0])
        if ms is None:
            return False
        if plan is not None:
            if _tp.plan_shared_end_state(req, best[2], best[1] - plan, n) != best[0]:
                return False
        setattr(req, WAITED, int(best[0]))
        adder.formhp_twin_pass = True
        STATS["left_out"] += 1
        k = STATS["left_out"]
        if k <= 16 or k & (k - 1) == 0:
            logger.info("%s n=%d rid=%s waits for the pass of rid=%s: they share %d tokens, %d of them new, that one lays a state at %d; rows %d instead of %d in this pass, then %d of its own; first tokens by the "
                        "measured line (%.0f ms + %.1f ms a 1 000 rows): %.0f and %.0f ms behind the launch instead of %.0f for both (SCHEDULER_RULES R2z; %s=0 = both in one pass)", MARK, k, getattr(req, "rid", "?"),
                        getattr(best[2], "rid", "?"), best[1], best[1] - n, best[0], rows_in, rows_in + rows_own, len(ids) - best[0], line[0], 1e3 * line[1], ms[1], ms[2], ms[0], ENV)
        return True
    except Exception as exc:  # noqa: BLE001 -- named, the request is admitted as ever
        from flliper.srt import formhp_swallowed as _sw

        _sw.note("twins", exc, "the request is admitted in this pass as before")
        return False


def result_now(batch: Any, batch_result: Any) -> bool:
    """The first one's tokens are in the tree before the one that was left out is looked at again (and its own first token does not wait for that plan)."""
    if batch is None or batch_result is None or getattr(batch, "formhp_twin_pass", False) is not True:
        return False
    return getattr(batch_result, "delay_sample_func", None) is None
