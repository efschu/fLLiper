# Copyright 2025 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Boundary arithmetic for --mamba-checkpoint-interval.

With a fixed checkpoint interval G, every radix-cached mamba/GDN state must
sit at an absolute token position that is a multiple of G, so that the
checkpoint grid — and with it the prefix-resume point of identical requests —
is a pure function of the token history instead of the traffic-dependent
prefill split. These helpers are pure integer arithmetic so the invariants
can be unit-tested on CPU.
"""

from typing import Optional


def floor_to_interval(pos: int, interval: Optional[int]) -> int:
    """Round ``pos`` down to the checkpoint grid (identity when off)."""
    if interval is None:
        return pos
    return pos // interval * interval


def is_on_interval(pos: int, interval: Optional[int]) -> bool:
    """True when ``pos`` is a valid checkpoint position (always, when off)."""
    if interval is None:
        return True
    return pos % interval == 0


def is_resume_candidate(
    depth: int,
    interval: Optional[int],
    has_device_value: bool,
    has_host_value: bool = False,
    device_only: bool = True,
) -> bool:
    """Is a node at absolute token position ``depth`` a valid mamba resume
    anchor for the prefix match?

    The compound rule both match walks apply (``mamba_radix_cache.py``'s
    ``_match_prefix_helper`` and the unified component's match validators):
    the node must CARRY a state, and with ``--mamba-checkpoint-interval`` set
    it must SIT on the grid -- off-grid checkpoints (legacy entries, storage
    written by a non-interval run, unaligned edge paths) would re-introduce
    traffic-dependent resume points.

    ``device_only=False`` additionally accepts a host-backed state
    (``has_host_value``): under HiCache an evicted-but-backuped anchor is a
    valid match that triggers ``load_back``. The grid applies to those
    equally -- surviving on the host tier does not legalise an off-grid
    position.

    ``interval=None`` degenerates to the pure presence test, byte-identical
    to the pre-change behaviour of both walks.
    """
    return (
        resume_refusal_reason(
            depth,
            interval,
            has_device_value,
            has_host_value=has_host_value,
            device_only=device_only,
        )
        is None
    )


#: The two ways a node can fail to be a resume anchor. They are NOT variants of
#: one defect and their fixes point in opposite directions, which is the whole
#: reason they are named apart -- see ``resume_refusal_reason``.
RESUME_REFUSAL_ABSENT = "absent"
RESUME_REFUSAL_OFF_GRID = "off_grid"


def resume_refusal_reason(
    depth: int,
    interval: Optional[int],
    has_device_value: bool,
    has_host_value: bool = False,
    device_only: bool = True,
) -> Optional[str]:
    """Why this node is not a resume anchor, or ``None`` when it is one.

    THE COMPOUND RULE HAD ONE BIT OF OUTPUT AND TWO CAUSES, and W42
    measured what that costs. The match census named ``MambaComponent``
    as the refuser of 671 of 675 walks and could say nothing further, so the
    two readings below were indistinguishable in the only instrument that
    watches this path:

      ABSENT   the node carries no recurrent state at all. On the commit side
               that is the TOMBSTONE: ``commit_insert_component_data``
               declined the value (off-grid finish, or an exhausted int8
               checkpoint pool) and the node kept its KV without its state.
               The fix is on the WRITE side -- make the state exist.
      OFF_GRID the node HAS a state and sits at a position that is not a
               multiple of ``--mamba-checkpoint-interval``. Nothing is
               missing; the grid rule is declining a usable anchor to keep
               resume points from moving with traffic (determinism).
               The fix, if any, is a POLICY change on the read side, and it
               is the one that must never be made blindly: accepting an
               off-grid anchor is exactly the corruption direction when
               the state is not in fact the state at that depth.

    A single boolean forces whoever reads the census to guess which of those
    two it is looking at, and the guesses point at opposite files. This
    function is the one place the distinction is drawn; ``is_resume_candidate``
    is defined in terms of it so the predicate and the explanation cannot
    drift the way the two match lineages record doing.

    Presence is checked FIRST and reported alone. An absent state that also
    sits off-grid is an ABSENT node: the grid is a property of a checkpoint,
    and there is no checkpoint to be on or off it. Reporting the grid there
    would send a reader to the read-side policy for a write-side hole.
    """
    present = has_device_value or (not device_only and has_host_value)
    if not present:
        return RESUME_REFUSAL_ABSENT
    if not is_on_interval(depth, interval):
        return RESUME_REFUSAL_OFF_GRID
    return None


def protect_deepest_anchors(
    interval: Optional[int], host_tier_present: bool = False
) -> bool:
    """Should eviction spare the deepest checkpoint anchors of every path?

    ``MambaRadixCache`` protects them (``mamba_radix_cache.py:1092-1105``)
    because "losing the deepest one silently moves the resume point of
    identical requests and re-introduces run-to-run drift". The protection is
    not about capacity, it is about DETERMINISM.

    That premise holds only while an evicted anchor is a LOST anchor, which is
    true of a device-only pool. With a host tier the node stays a valid match
    after its device value is dropped and is loaded back on the next hit
    (``unified_cache_components/mamba_component.py:71-74`` and ``:139-144``),
    so the resume point does not move and there is nothing to protect against.

    Hence the branch, stated once here rather than diverging per lineage:

    * ``host_tier_present=False`` -> protect, exactly as today;
    * ``host_tier_present=True``  -> do not protect; spilling an anchor is
      allowed because it can be matched and reloaded.

    THE INTERVAL IS NOT A PRECONDITION, and treating it as one is what
    made identical requests drift. This read "no interval means no grid, so
    there are no anchors either way" and returned False. There ARE anchors: the
    ``no_buffer`` path donates a checkpoint for every finished request at
    ``cache_len = len(token_ids)``, grid or no grid, and the deepest one is the
    resume point whether or not an operator configured an interval. The
    interval only adds MORE anchors on top.

    Measured on one commit with the short-prompt determinism gate (identical
    temp-0 requests, which must return identical bytes): 48 slots idle over 10
    probes = 1 distinct, over 20 probes = 2, under 4-way load = 7 distinct with
    a degenerate one; 12 slots idle = 3. Divergence tracks slot pressure, which
    is exactly what eviction responds to -- so the protection has to hold
    whenever an evicted anchor is a LOST anchor, which is the device-only case
    and has nothing to do with the interval.

    THE CAPACITY TRADE IS REAL AND IS NOT THIS FUNCTION'S TO MAKE. Sparing
    anchors reduces the evictable set, so a pool that was only just large
    enough gets tighter. That is a SIZING answer (the slot count is a planner
    post), not a reason to hand back determinism.
    """
    return not host_tier_present


def checkpoint_truncation_align(
    existing_align: Optional[int],
    interval: Optional[int],
    chunked_prefill_size: Optional[int],
) -> tuple:
    """``(truncation_align_size, folded)`` after the checkpoint grid weighs in.

    The interval folds into the prefill truncation alignment ONLY
    while ``interval <= chunked_prefill_size`` (or chunked prefill is off).
    There the scheduler clips every step end onto the grid, which is what
    makes every cached snapshot position an absolute interval multiple.

    A SPARSE grid -- ``interval > chunked_prefill_size``, validated to be an
    exact multiple -- needs no clipping at all: full chunk ends land at
    ``n * chunked_prefill_size``, and every ``(interval // chunk)``-th one
    is ON the grid by divisibility, while the retention rule
    (``mamba_radix_cache.py``: an off-grid finish is not cached) drops the
    ends between. Folding 8192 into the alignment would inflate the
    truncation unit 16x past a 512 chunk budget, which is exactly the C30
    refusal that made the old coupling a hard limit.

    ``folded`` tells the caller whether the interval became part of the
    alignment (and so belongs in the C30 sources list).
    """
    if interval is None:
        return existing_align, False
    if (
        chunked_prefill_size is not None
        and chunked_prefill_size > 0
        and interval > chunked_prefill_size
    ):
        return existing_align, False
    if existing_align is None:
        return interval, True
    import math

    return math.lcm(existing_align, interval), True


def mamba_checkpoint_track_target(
    prefix_len: int,
    extend_len: int,
    interval: int,
    chunk_size: int,
) -> Optional[int]:
    """Deepest absolute multiple of ``interval`` whose GDN state can be
    snapshotted within this extend step, or None if no boundary is reachable.

    The prefill kernels expose intermediate states only at
    ``prefix_len + k * chunk_size`` (FLA chunk grid) plus the final position,
    so a target is reachable iff it lies inside ``(prefix_len, end]`` and its
    offset from ``prefix_len`` is chunk-aligned. Callers validate
    ``interval % chunk_size == 0``; prefill steps end on the interval grid
    while ``interval <= chunked_prefill_size`` (the fold arm of
    ``checkpoint_truncation_align``), and on a sparse grid
    (``interval`` a multiple of the chunk budget) a boundary inside a full
    step can only be the step's own end, so the final-position routing
    serves every anchor.
    """
    end = prefix_len + extend_len
    target = end // interval * interval
    if target <= prefix_len:
        return None
    if (target - prefix_len) % chunk_size != 0:
        return None
    return target


def retention_shrinks_protected(
    cache_len: Optional[int], protected_len: Optional[int]
) -> bool:
    """True when a proposed retention cap would truncate the protected prefix.

    ``cache_unfinished_req`` publishes ``req.cache_protected_len =
    len(new_indices)`` at its end (unified_radix_cache.py:1234,
    mamba_radix_cache.py:1013), so that length is COMMITTED: the tree owns the
    KV below it and the caller writes only ``[protected, len(new_indices))``
    back into the token pool. A later step that retains LESS leaves the range
    between the two claimed by nobody. Both lineages assert on exactly that,
    and the assert killed rank PP0 -- and with it the instance, PP1 and PP2
    following seconds later on gloo peer-close -- on 2026-08-23::

        req.cache_protected_len=16384, len(new_indices)=8192,
        page_aligned_len=8192

    Reachable rather than theoretical, because the caps are NOT monotone:
    ``mamba_last_track_seqlen`` is set from ``mamba_branching_seqlen``
    (schedule_batch.py:2660), which can sit below an earlier track, and it is
    reset to ``None`` outright in several places.

    A PREDICATE, NOT A CORRECTED LENGTH, and that is the whole design decision.
    Raising the cap back up to ``protected_len`` is not available: the donated
    mamba state sits at exactly the tracked position, and pairing a state with
    a key at a different position is the silent corruption
    mamba_component.py:684-687 already refuses in the other direction ("Never
    floor"). Handing back a number would invite precisely that. Callers
    instead route a True into the decline machinery they already have --
    ``_decline_retention``, whose answer correctly differs by caller (0 for an
    unfinished step, ``None`` for a finished one) -- so this helper never
    has to know which of those two is right.

    ``None`` cache_len is False: a component that already declined has nothing
    to shrink and must not be re-judged here.

    SHRINKAGE ONLY. Whether a position sits on the checkpoint grid is
    ``is_on_interval``'s decision and stays there; re-deciding it here would
    restart the two-lineage drift exists to end.
    """
    if cache_len is None or protected_len is None:
        return False
    return int(cache_len) < int(protected_len)


# ---------------------------------------------------------------------------
# 27B line, 2026-09-24: WHERE P'S MAMBA ANCHORS GO, AND HOW MANY A PATH KEEPS.
#
# The decision of 24.09. on the
# anchor question, points 2 and 3 (1 is part B's c255e10ddb, 4 -- the int8
# checkpoint pool -- is deferred):
#   2. inner anchors are deletable once the chain moved on; LRU like upstream;
#      an upper bound per path (~4); forks stay;
#   3. With
#      512-token chunks an anchor every ~4096 tokens (every 8th chunk) + at
#      forks + at the request end -- NO rigid 8192 grid.
# Point 3 is NOT the `--mamba-checkpoint-interval` grid: that grid is also
# a READ rule (`is_resume_candidate` refuses every off-grid anchor, the end
# anchor N-1 included), which is exactly what made every short prefix hit
# unservable, the per-node law of 27./28.08.. The spacing below is a
# WRITE-side thinning only: which chunk boundaries of an UNFINISHED request
# donate a state. Every anchor that exists stays matchable wherever it sits.
#
# Both switches are group-P-only (FLLIPER_PDFLIP_GROUP=P) and default OFF; the arm
# switches them on with the approved values (4096, 4). Unset / empty / <= 0 /
# unparsable = off, byte-identical to the per-node default.
# ---------------------------------------------------------------------------

import functools as _functools
import os as _os
from typing import Mapping as _Mapping

#: Token spacing of the anchors a group-P chunked prefill donates.
ANCHOR_INTERVAL_ENV = "FLLIPER_PDFLIP_MAMBA_ANCHOR_INTERVAL"
#: Upstream --mamba-max-states-per-path (1417345f5f, `_evict_excess_path_states`).
MAX_STATES_PER_PATH_ENV = "FLLIPER_PDFLIP_MAMBA_MAX_STATES_PER_PATH"

#: Why a chunk boundary carries an anchor (`pdflip_anchor_step`).
ANCHOR_STEP_END = "end"
ANCHOR_STEP_INTERVAL = "interval"

#: `resume_refusal_reason`'s third answer, given by the component for a node the
#: per-path cap took (see UnifiedRadixCache._pdflip_cap_path_states).
RESUME_REFUSAL_PATH_CAP = "path_cap"


def _pdflip_group_p(env: _Mapping[str, str]) -> bool:
    return str(env.get("FLLIPER_PDFLIP_GROUP", "")).strip().upper() == "P"


def _positive_int(env: _Mapping[str, str], name: str) -> int:
    raw = str(env.get(name, "") or "").strip()
    if not raw:
        return 0
    try:
        value = int(raw)
    except ValueError:
        return 0
    return value if value > 0 else 0


@_functools.lru_cache(maxsize=16)
def _profile_int_default(form_env: str, name: str) -> int:
    """UNIFY S7/S8: the published pdflip form's MODEL PROFILE default of ``name``
    (pdflip/form.py MAMBA_ANCHOR_SWITCHES: grid4096 = 4096 / 4 per path, the 27B
    line's arm values; deepest / none = 0 = off). Cached per form string: the
    readers sit on the scheduler's per-node path."""
    if not form_env:
        return 0
    from flliper.srt.pdflip.form import FORM_ENV, profile_switch_default

    return int(profile_switch_default(name, 0, {FORM_ENV: form_env}) or 0)


def _positive_int_or_profile(env: _Mapping[str, str], name: str, is_process_env: bool) -> int:
    """``name`` from ``env``; when unset in the PROCESS env, the profile default
    (an explicit mapping -- a desk caller -- keeps the plain read)."""
    if is_process_env and not str(env.get(name, "") or "").strip():
        # pdflip/form.py FORM_ENV, spelled here: no import on the per-node path
        v = _profile_int_default(str(env.get("FLLIPER_PDFLIP_FORM", "") or ""), name)
        return v if v > 0 else 0
    return _positive_int(env, name)


def pdflip_anchor_interval(env: Optional[_Mapping[str, str]] = None) -> int:
    """Token spacing of group P's inner mamba anchors; 0 = off (an anchor at
    every chunk boundary, the per-node law's default)."""
    env = _os.environ if env is None else env
    if not _pdflip_group_p(env):
        return 0
    return _positive_int_or_profile(env, ANCHOR_INTERVAL_ENV, env is _os.environ)


#: ankerlimit-1110:
#: group D (Form B) keeps per
#: root-to-tail path at most X round-end anchors -- the newest and, as the backup, the youngest earlier round-end anchor at least GAP tokens before it. No grid,
#: no new anchor at a distance: ANCHOR_INTERVAL is a WRITE-side spacing of group P; this is only what REMAINS.
MIN_ANCHOR_GAP_ENV = "FLLIPER_PDFLIP_MAMBA_MIN_ANCHOR_GAP"
#: Form B (FLLIPER_FORMHP, group D) defaults when the variables are unset
FORMB_MAX_STATES_PER_PATH = 2
FORMB_MIN_ANCHOR_GAP = 4096


def _pdflip_group_d(env: _Mapping[str, str]) -> bool:
    """Group D's anchor rules apply here: the launcher's group D, or (nemochonk-1219 k21) a Form B server without the pdflip groups,
    which plays group D in the cache hierarchy (``pdflip.d_turn_end_l2.plays_group_d`` -- ONE rule for the turn end and this cap). The
    readers below still ask for Form B themselves (``_formhp_on``), so the 27B dual layout's group D stays unbounded as before."""
    from flliper.srt.pdflip.d_turn_end_l2 import plays_group_d

    return plays_group_d(env)


def _formhp_on(env: _Mapping[str, str]) -> bool:
    return str(env.get("FLLIPER_FORMHP", "") or "").strip().lower() in ("1", "true", "yes", "on")


def pdflip_cap_group_d(env: Optional[_Mapping[str, str]] = None) -> bool:
    """Is the per-path cap armed on a group-D tree (Form B)? True when the bound is > 0 there (default 2 on Form B, 0 = off)."""
    env = _os.environ if env is None else env
    return _pdflip_group_d(env) and pdflip_max_states_per_path(env) > 0


def pdflip_max_states_per_path(env: Optional[_Mapping[str, str]] = None) -> int:
    """Upper bound of mamba anchors one root-to-tail path keeps; -1 = off
    (unbounded, upstream's default).

    Group P: ``FLLIPER_PDFLIP_MAMBA_MAX_STATES_PER_PATH``, else the profile default (27B grid4096: 4). Group D (ankerlimit-1110), FORM B ONLY
    (``FLLIPER_FORMHP``): the same variable when SET (``0`` = off), unset: 2. Group D without Form B (the 27B dual layout) and any other group: off."""
    env = _os.environ if env is None else env
    if _pdflip_group_p(env):
        value = _positive_int_or_profile(env, MAX_STATES_PER_PATH_ENV, env is _os.environ)
        return value if value > 0 else -1
    if _pdflip_group_d(env) and _formhp_on(env):
        # Form B only: the 27B line's group D (dual layout, no FLLIPER_FORMHP) stays unbounded even when its launcher exports the P value to every group
        if str(env.get(MAX_STATES_PER_PATH_ENV, "") or "").strip():
            value = _positive_int(env, MAX_STATES_PER_PATH_ENV)      # explicit: > 0 = the bound, 0 / unparsable = off
            return value if value > 0 else -1
        return FORMB_MAX_STATES_PER_PATH
    return -1


def pdflip_min_anchor_gap(env: Optional[_Mapping[str, str]] = None) -> int:
    """Group D: the least token distance between the two round-end anchors the cap keeps (the newest and its backup). ``FLLIPER_PDFLIP_MAMBA_MIN_ANCHOR_GAP``
    (``0`` = no distance); unset: 4096. Group D of Form B only, else 0."""
    env = _os.environ if env is None else env
    if not (_pdflip_group_d(env) and _formhp_on(env)):
        return 0
    raw = str(env.get(MIN_ANCHOR_GAP_ENV, "") or "").strip()
    if raw:
        try:
            return max(0, int(float(raw)))
        except ValueError:
            return FORMB_MIN_ANCHOR_GAP
    return FORMB_MIN_ANCHOR_GAP


#: formhp-turnkeep-1120: the newest round's TURN / CLOSE-FORK anchor stays beside the rule's anchors (default on; ``0`` = the selection of 12.11.)
TURN_KEEP_ENV = "FLLIPER_FORMHP_TURN_KEEP"
#: the fork kinds of ``pdflip/turn_anchor.py`` (``D_FORK_KIND_ATTR``) the cap keeps for the newest round
TURN_KEEP_KINDS = ("turn", "close")


def pdflip_turn_keep_on(env: Optional[_Mapping[str, str]] = None) -> bool:
    """formhp-turnkeep-1120 (first repair the returns, then slim the anchors): does the per-path cap keep the newest round's turn anchor?"""
    env = _os.environ if env is None else env
    return str(env.get(TURN_KEEP_ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def pdflip_pick_kept(entries, cap: int, gap: int, finishing: bool = False, round_end: int = 0) -> set:
    """Group D's selection, pure: EXACTLY ``cap`` states per path. ``entries`` = the anchored nodes of one
    root-to-tail path, NEWEST FIRST (index 0 = the tail), each ``(depth, is_end)``; ``is_end`` = the node carries the round's N-1 END anchor
    (``_pdflip_end_anchor`` on group P, or ``_pdflip_round_anchor`` -- the deepest anchor at or below the prompt end, marked by the finishing cap run of Form B). Returns the indices to KEEP:

    * the newest anchor: with ``finishing`` (a round just finished) AND an end anchor on the path, the NEWEST end anchor E1 -- the final node behind
      it (the round's tail, which a differently tokenised next input misses) is NOT kept; without one (no end anchor yet, FLLIPER_PDFLIP_END_ANCHOR off,
      or the request still prefilling) index 0, the newest anchor, as before; nothing beside it: no pair node, no end anchor of its own round.
      A RUNNING round with END anchors on the path (``cap >= 2``, index 0 not an END anchor) is the finished-round selection over those END anchors PLUS index 0
      (V4, formhp-kvfree-1112: the running chunk anchor is a throw-away extra, the previous round's N-1 / backup / end node stay -- the recursion below);
    * then ``cap - 1`` backups: the youngest END anchor of an EARLIER round at least ``gap`` tokens before the reference depth; none that far back:
      the OLDEST end anchor there. The reference is the newest kept anchor's depth when FINISHING, and the FUTURE round end N-1 (``round_end``, raw
      tokens) only in the remaining NON-FINISHING case where index 0 itself IS an END anchor or the path has no END anchor to recurse over (Auflage B1, 11.11.: the
      next round resumes from the round END, so the backup is measured against N-1, not the newest anchor; short rounds 9/17/20, gap 6 -> backup 8, not 16:
      19-16=3<6, 19-8=11>=6). The gap check is NEVER dropped; the deepest anchor whose KV is on the path is never taken, only older
      anchors go. A node that carries no end anchor (grid / chunk anchor) is never a backup. ``round_end <= 0`` (a pure caller that passes none) falls
      back to the newest anchor's depth.

    ``cap <= 1`` keeps the newest alone; no end anchor on the path: the newest alone.

    formhp-turnkeep-1120 -- ``entries[i][3]`` (optional) = the node's fork KIND (``"turn"`` / ``"close"``, ``pdflip/turn_anchor.py``): the state where the prompt's
    LAST message starts. Measured 20.11. (logs of 18.-20.11.): the next request of a session does not continue at the round end -- the client rewrites the last
    message (a ``<system-reminder>`` block) and its side requests ("Describe your most recent action ...") append to the message before it, so it leaves the tree
    300-3400 tokens BELOW N-1, where the rule kept nothing (97 of 139 anchor misses and 38 of 127 "tree_miss_known_session" of the day; with the chunk anchors taken
    by this cap the request fell back to the head anchor: 4 requests = 491 200 tokens). With ``cap >= 2`` the DEEPEST turn node and the deepest close node below the
    newest kept anchor are kept too: they are the newest round's (an older round's turn node is either a real fork by now -- ``_pdflip_fork``, exempt before this
    function is asked -- or no reader's resume point any more, and goes). Nothing else changes: a path without such a node selects exactly as before."""
    n = len(entries)
    if n == 0:
        return set()
    ends = [i for i in range(n) if entries[i][1]]
    if not finishing and ends and int(cap) >= 2 and not entries[0][1]:
        # formhp-kvfree-1112 (hf6v: rid b08acabf, a 526k prompt re-prefilled from 12096, 510 144 tokens, anchor_miss:store_miss_unsecured; MAMBA-EVICT-SUMMARY cum_unsecured=273,
        # ALL site=cap): a RUNNING round -- the newest anchor is a chunk anchor of the unfinished prefill, no END anchor -- must not push an anchor of the PREVIOUS
        # round out of the rule's list. The rule's anchors per path are the previous round's N-1, a backup >= gap of an earlier round and the round's end node; the running chunk
        # anchor is a throw-away EXTRA on top (at most three rule anchors plus the running chunk anchor). So the selection is the finished-round selection over the END anchors
        # (newest END, its backup, the end node) plus index 0; every other chunk anchor is taken first, as before. The next finishing run replaces the triple by the new round's.
        keep = pdflip_pick_kept(entries, cap, gap, finishing=True, round_end=0)
        keep.add(0)
        # the RUNNING round's own turn / close node (planned in the step that holds it, inserted in front of the step's node) is index 1.. -- kept like the chunk anchor
        # beside it, or the next non-finishing run would take it before the round ends (the turn node of the round before stays through the recursion above)
        _pdflip_keep_turn(entries, 0, keep)
        return keep
    newest = ends[0] if (finishing and ends) else 0
    keep = {newest}
    if int(cap) >= 2:
        _pdflip_keep_turn(entries, newest, keep)
    # formhp-cacheback3-1111: up to THREE per path -- the N-1 anchor at the prompt end, the backup >= gap
    # before it, and the END NODE of the round (the tail behind the answer, ``entries[i][2]`` = ``_pdflip_final_anchor``, noted by the finishing run): the
    # next input that repeats the answer word for word resumes THERE (hf6i: 51 of 53 kvdown_l2 re-prefills, 474k tokens, ended at a branching point whose
    # state was gone). The NEWEST end node is the only one kept: the next round's end node replaces it (it goes, unless it is also the new N-1 / backup).
    # Never more than three (cap + this one); ``cap <= 1`` keeps the newest alone as before.
    fin = [i for i in range(n) if len(entries[i]) > 2 and entries[i][2]]
    if fin and int(cap) >= 2:
        keep.add(fin[0])
    ref = int(round_end) if (not finishing and round_end > 0) else int(entries[newest][0])
    older = [i for i in ends if i > newest]
    for _ in range(max(0, int(cap) - 1)):
        near = far = None
        for i in older:
            if ref - int(entries[i][0]) >= gap:
                near = i
                break
            far = i
        pick = near if near is not None else far
        if pick is None:
            break
        keep.add(pick)
        ref = int(entries[pick][0])
        older = [i for i in older if i > pick]
    return keep


def _pdflip_keep_turn(entries, newest: int, keep: set) -> None:
    """formhp-turnkeep-1120: add the deepest ``turn`` and the deepest ``close`` node BELOW ``entries[newest]`` to ``keep`` (entries are newest first, so the first hit of
    a kind behind ``newest`` is its deepest). Pure; entries without a fourth field never match; the switch is :func:`pdflip_turn_keep_on`."""
    if not pdflip_turn_keep_on():
        return
    for kind in TURN_KEEP_KINDS:
        for i in range(int(newest) + 1, len(entries)):
            e = entries[i]
            if len(e) > 3 and e[3] == kind:
                keep.add(i)
                break


def pdflip_anchor_step(
    pos: int, prompt_len: int, last_anchor: int, interval: int
) -> Optional[str]:
    """Why the chunk boundary at RAW token position ``pos`` of an UNFINISHED
    request donates a mamba anchor -- or ``None``: this boundary stays
    anchorless and the request keeps its KV until the next anchor step.

    * ``end`` -- ``pos >= prompt_len - 1``: the hand-back anchor N-1 (the
      end-anchor split puts a chunk boundary exactly there) and everything
      after it. Never thinned: it is the one anchor D resumes from, and the
      one a repeat of the prompt, the next turn or a regeneration resumes
      from -- the forks real traffic makes.
    * ``interval`` -- ``pos - last_anchor >= interval``: at least ``interval``
      tokens since this request's previous anchor (its resume anchor or the
      last one it donated). A DISTANCE, not an absolute grid: after a prefix
      hit at 1234 the next anchor sits ~4096 further on, whatever the chunk
      size and the alignment.

    Every input is RANK-UNIFORM on a PP group: ``pos`` is the forwarded
    extent, ``last_anchor`` the tree-owned prefix after PP0's geometry
    (`cap_req_geometry` / `truncate_prefix_to`), ``prompt_len`` the request.
    That is why there is no third, "fork" reason fed by the admission's
    ``key_match_depth``: on group P only PP0 reads the store (one
    `#1423 INSERT-PLACED`, PP0 only, in xsn422 and xsn423), so a rank's own
    key match depth can differ from its peers', and an anchor decided on it
    would be inserted on one rank and not on the others (ranks-never-uneven).
    Forks keep their anchors under the per-path cap instead (a fork marked by
    the device insert that made it); an anchor exactly AT an arbitrary fork
    would need a chunk boundary there that PP0 decides and forwards.

    Everything else declines. ``interval <= 0`` means the switch is off; the
    caller does not ask then.
    """
    if pos >= prompt_len - 1:
        return ANCHOR_STEP_END
    if interval > 0 and pos - last_anchor >= interval:
        return ANCHOR_STEP_INTERVAL
    return None
