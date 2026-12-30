# SPDX-License-Identifier: Apache-2.0
"""formhp-yarnstage-run-1108: staged YaRN (yarn_staged) INSIDE the C++ round RUN (review ropelazy-1108 (1b), HOCH).

THE DEFECT. A request of YaRN stage f reads its rope rows at ``OFF[f] + position`` (yarn_staged). The offset was added host-side per verify
(forward_batch_info: ``request_offsets`` -> pinned H2D -> add). A RUN replays a RECORDED verify prep: the recording refuses a host -> device copy
(formhp_record_reads.HostInputFence), so a key that passed was recorded with a ZERO delta, its key (bs, block, graph key) knows no stage, and
offer / join refreshed no offset. A stage >= 2 row in a RUN read block-1 rows at unshifted positions (wrong rotation, no error). And the stage
CROSSING (``ScheduleBatch.retract_rope_crossings``) runs only in ``update_running_batch``, which the scheduler skips while a RUN owns the batch.
The emergency brake d6c1a99d7 refused stage >= 2 rows from every RUN (Python rounds for every context above ``original``).

THE FIX (this module + its call sites):

* OFFSET AS DATA -- the per-row offset lives in a DEVICE tensor of the batch (``batch.rope_stage_off``, int64 [bs], cached per batch by the
  host offset tuple: rebuilt by ONE pinned non-blocking H2D only when the composition's stages change, never per round). The verify prep
  adds it (``compute_spec_mrope_positions``); the prep recording takes it as one more STATIC of the key (``extra_items``: the recording
  swaps the attribute for the static, the recorded add reads the static's address). The key needs no stage: the stage is the static's VALUE.
* OFFER / JOIN -- the event that sets a composition copies its rows' offsets into the key's static: the offer by a stream-ordered ``copy_`` on
  the forward stream before ``driver.start`` (no RUN runs then), the join by a FIRST_ONLY D2D op at the head of the switched round (the
  running composition may share the key: the copy lands between its last round and the successor's first, in stream order) -- the pattern of
  ``mamba_track_indices`` / ``req_pool_indices``.
* CROSSING AS AN EVENT -- a row below the top stage keeps its PHYSICAL bound at its block end (``stage x original``, DfRun._lengths: every
  position a RUN round reads stays inside the row's block; the gate declines before a round could pass it). Its crossing threshold
  ``stage x original - cross_margin`` is set at the offer / join (host int on the request); the consumer's existing per-row finish loop
  compares the host length against it (one int compare per row of a consumed round, no device read). At the threshold the row LEAVES like a
  finished row (gate retire, successor program without it); its retract (KV release with retain=False, stage + 1, re-queue: exactly
  ``retract_rope_crossings``) waits in the RUN's release list until the card completed the row's last round, then runs as a list entry. A RUN
  that ends before the switch took the row hands it to ``update_running_batch`` by the request flag ``_rope_cross_due`` (``crossing_indices``
  honours it). ``cross_margin`` = lookahead + gate reserve + the rounds a switch needs (consume lag + 4) x block: the row leaves before the
  physical bound would end the RUN for every row.

The brake d6c1a99d7 stays switchable (``FLLIPER_FORMHP_CXXRUN_ROPE_STAGE_GUARD``) and only refuses a stage >= 2 row when the prep key carries no
offset static (``FLLIPER_FORMHP_YARN_OFF_STATIC=0``) -- with the fix it does not fire. ``FLLIPER_FORMHP_YARN_OFF_STATIC`` (default ON).

INSTRUMENT (default ON): ``FORMHP-YARN-RUN`` lines -- the stages / offsets of an offer / join with a staged row (the first 4, then every 256th, and
whenever the stage set changes), every in-RUN crossing (detected / retracted at its leave / handed to update_running_batch / finished meanwhile),
every refusal; ``counts()`` for the FE / tests.

Fremdprojekte (checked in /srv/flliper/shvllm = vLLM, /srv/flliper/htsglang = upstream sglang): vLLM ``YaRNScalingRotaryEmbedding`` / sglang ``yarn``
(Apache-2.0): ONE factor per process, no per-request stage. vLLM ``LinearScalingRotaryEmbedding`` (several scaling factors concatenated in ONE
cos/sin cache, ``scaling_factor_to_offset``, a per-token DEVICE ``offsets`` tensor added to the positions in ``forward``) -- the pattern taken
here: the offset is data on the device, the cache layout (yarn_staged) already followed it. vLLM ``Phi3LongRoPEScaledRotaryEmbedding`` (one
process-wide short/long choice + the same ``offsets`` add) and sglang ``rope_variant`` LongRoPE (``long_prompt_offset`` = any(positions > k) x k,
computed on the device for the whole batch): a batch-wide switch, not per request -- not applicable to a per-request stage that changes only at
a re-prefill. The RUN plumbing has no outside counterpart (in-house: the ``mamba_track_indices`` static pattern -- offer copy_, join FIRST_ONLY
D2D -- and the S-E1 release list, formhp_decodeown.ReleaseList).
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Sequence

import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-YARN-RUN"
#: the batch attribute AND the prep key's static name of the per-row stage offset
STATIC = "rope_stage_off"
_KEY = "_rope_stage_off_key"

_COUNTS: Dict[str, int] = {}
_SAID: Dict[str, int] = {}
_LAST: Dict[str, Any] = {}


def static_on() -> bool:
    """``FLLIPER_FORMHP_YARN_OFF_STATIC`` (default ON): the stage offset is a device tensor of the batch / a static of the prep key."""
    return str(os.environ.get("FLLIPER_FORMHP_YARN_OFF_STATIC", "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def geometry():
    """(original, stages) of the staged rotary this process built, or None."""
    try:
        from flliper.srt.layers.rotary_embedding.yarn_staged import active_geometry

        return active_geometry()
    except Exception:  # noqa: BLE001 -- no staged module
        return None


def static_active() -> bool:
    """A staged rotary is active and the offset is a device static (the fix's path)."""
    return static_on() and geometry() is not None


def counts() -> Dict[str, int]:
    return dict(_COUNTS)


def reset_for_tests() -> None:
    _COUNTS.clear()
    _SAID.clear()
    _LAST.clear()


def _count(name: str, n: int = 1) -> None:
    _COUNTS[name] = int(_COUNTS.get(name, 0)) + int(n)


def _say(key: str, level: int, msg: str, *args: Any, force: bool = False) -> None:
    n = int(_SAID.get(key, 0)) + 1
    _SAID[key] = n
    if force or n <= 4 or n % 256 == 0:
        logger.log(level, msg + " (n=%d)", *args, n)


# ---- the offset as data -------------------------------------------------------------------------------------------------------
def row_offsets(stages: Optional[Sequence[int]], bs: int) -> List[int]:
    """Per row the stage block's row offset (stage 1 / unknown = 0); ``bs`` zeros without stages."""
    geo = geometry()
    if geo is None:
        return [0] * int(bs)
    from flliper.srt.layers.rotary_embedding.yarn_staged import offsets_for

    st = list(stages) if stages else [1] * int(bs)
    return offsets_for(st, geo[0], geo[1])


def _h2d(offs: Sequence[int], device: Any) -> torch.Tensor:
    from flliper.srt.model_executor.forward_batch_info import _small_int64_to_device

    return _small_int64_to_device(list(offs), device)


def device_offsets(batch: Any, offs: Sequence[int], device: Any) -> torch.Tensor:
    """The batch's offset tensor (int64 [bs]) for ``offs``: the cached one when the host tuple matches, else ONE pinned non-blocking H2D (stream
    ordered, no host wait) cached on the batch. Inside a prep recording the attribute IS the key's static (the recording swapped it) and the
    tuple matches (the round's own prep built it just before), so nothing is copied from the host there."""
    key = tuple(int(o) for o in offs)
    t = getattr(batch, STATIC, None)
    if isinstance(t, torch.Tensor) and getattr(batch, _KEY, None) == key and int(t.numel()) == len(key) and _same_device(t.device, device):
        return t
    t = _h2d(key, device)
    try:
        setattr(batch, STATIC, t)
        setattr(batch, _KEY, key)
    except Exception:  # noqa: BLE001 -- a batch object without attribute room: the tensor of this call (correct values, rebuilt next time)
        _count("cache_unavailable")
    _count("h2d")
    return t


def _same_device(have: torch.device, want: Any) -> bool:
    """``model_runner.device`` is "cuda" (no index) while the tensor sits on "cuda:N": an index-less request matches any index of its type --
    a strict ``==`` would miss the cache every round (one H2D per verify) and, inside a prep recording, hand the fence a host copy (key dead)."""
    if want is None:
        return True
    w = torch.device(want)
    return have.type == w.type and (w.index is None or have.index is None or have.index == w.index)


def batch_offsets(batch: Any, device: Any) -> torch.Tensor:
    """The offset tensor of ``batch``'s CURRENT rows (``rope_stages``)."""
    reqs = list(getattr(batch, "reqs", None) or ())
    return device_offsets(batch, row_offsets(getattr(batch, "rope_stages", None), len(reqs)), device)


# ---- the key's static at the offer / join ---------------------------------------------------------------------------------------
def has_static(de: Any) -> bool:
    return STATIC in tuple(getattr(de, "static_names", None) or ())


def offer_copy(de: Any, batch: Any) -> Optional[str]:
    """The offer: the batch's offsets into the prep key's static (``copy_`` on the current = forward stream; no RUN runs). None or a refusal."""
    dn = dict(zip(getattr(de, "static_names", ()) or (), getattr(de, "statics", ()) or ()))
    dst = dn.get(STATIC)
    if dst is None:
        return None
    src = batch_offsets(batch, dst.device)
    if tuple(src.shape) != tuple(dst.shape) or src.dtype != dst.dtype:
        _count("refused_static")
        return f"{STATIC}: {tuple(src.shape)} {src.dtype} -> static {tuple(dst.shape)} {dst.dtype}"
    dst.copy_(src)
    _note_rows("offer", batch)
    return None


def join_op(de: Any, new: Any, rl: Any):
    """The join: a FIRST_ONLY D2D op (the successor batch's offsets -> the successor prep key's static) and the tensor to keep, or (None, None)
    without the static; raises ValueError on a shape clash (the caller refuses by name)."""
    dn = dict(zip(getattr(de, "static_names", ()) or (), getattr(de, "statics", ()) or ()))
    dst = dn.get(STATIC)
    if dst is None:
        return None, None
    src = batch_offsets(new, dst.device)
    if tuple(src.shape) != tuple(dst.shape) or src.dtype != dst.dtype or not src.is_contiguous() or not dst.is_contiguous():
        _count("refused_static")
        raise ValueError(f"{STATIC}: {tuple(src.shape)} {src.dtype} -> static {tuple(dst.shape)} {dst.dtype}")
    op = rl.Op(rl.OP_D2D, a=int(dst.data_ptr()), b=int(src.data_ptr()), n=int(src.numel()) * src.element_size(), flags=rl.F_FIRST_ONLY,
               name=f"switch.prep.{STATIC}")
    _note_rows("join", new)
    return op, src


def _note_rows(where: str, batch: Any) -> None:
    stages = getattr(batch, "rope_stages", None)
    if not stages:
        return
    top = max(int(s or 1) for s in stages)
    _count(f"{where}_copies")
    if top < 2:
        # review yarnstage-run-1108 (5): a staged boot whose compositions are all stage 1 named the path nowhere -- the static is armed (zeros),
        # with the host copies so far (Soll: one per stage change of a composition, never one per round)
        _say(f"armed_{where}", logging.INFO, "%s %s armed: %d rows, all stage 1 (offset static = zeros; h2d=%d %s_copies=%d)", MARK, where, len(stages),
             _COUNTS.get("h2d", 0), where, _COUNTS.get(f"{where}_copies", 0))
        return
    _count(f"{where}_copies_staged")
    for s in stages:
        _count(f"rows_stage{int(s or 1)}")
    sig = tuple(int(s or 1) for s in stages)
    changed = _LAST.get(where) != sig
    _LAST[where] = sig
    offs = row_offsets(stages, len(stages))
    _say(f"rows_{where}", logging.INFO, "%s %s stages=%s offsets=%s (the offset is the prep key's device static: the RUN rotates a stage >= 2 row "
         "like the Python round; %s_copies_staged=%d h2d=%d)", MARK, where, list(sig), offs, where, _COUNTS.get(f"{where}_copies_staged", 0),
         _COUNTS.get("h2d", 0), force=changed)


# ---- the crossing as an event -----------------------------------------------------------------------------------------------------
def cross_margin(block: int, lag: int) -> int:
    """Tokens before the block end at which a RUN row leaves for its crossing: the crossing lookahead + the gate reserve ((lag + 1) x block) +
    the rounds a switch needs ((lag + 4) x block: consume lag, compose, at_round = next + 2, one spare). ``FLLIPER_FORMHP_CXXRUN_ROPE_CROSS_EARLY``
    overrides the switch part (tokens)."""
    from flliper.srt.layers.rotary_embedding.yarn_staged import spec_lookahead

    raw = os.environ.get("FLLIPER_FORMHP_CXXRUN_ROPE_CROSS_EARLY")
    sw = int(block) * (int(lag) + 4)
    if raw is not None and str(raw).strip():
        try:
            sw = max(0, int(float(raw)))
        except (TypeError, ValueError):
            pass
    return int(spec_lookahead()) + int(block) * (int(lag) + 1) + sw


def host_len(req: Any) -> int:
    return len(getattr(req, "origin_input_ids", None) or ()) + len(getattr(req, "output_ids", None) or ())


def cross_at(req: Any, block: int, lag: int) -> Optional[int]:
    """The host length at which ``req`` crosses inside a RUN, None at the top stage / without a staged rotary."""
    geo = geometry()
    if geo is None:
        return None
    st = int(getattr(req, "rope_stage", 1) or 1)
    if st >= int(geo[1]):
        return None
    return st * int(geo[0]) - cross_margin(block, lag)


def arm_rows(reqs: Sequence[Any], block: int, lag: int) -> None:
    """At the offer / join: every row's crossing threshold (None = none) -- set for EVERY row, so no stale threshold survives into a RUN."""
    geo = geometry()
    for r in reqs:
        try:
            r._rope_cross_at = cross_at(r, block, lag) if geo is not None else None
        except Exception:  # noqa: BLE001 -- a request object without attribute room: no in-RUN crossing for it (its physical bound still ends the RUN)
            pass


def crossing_now(req: Any) -> bool:
    ca = getattr(req, "_rope_cross_at", None)
    return ca is not None and host_len(req) >= int(ca)


def mark_due(req: Any, why: str) -> None:
    """The request crosses at its next ``update_running_batch`` (``crossing_indices`` honours the flag)."""
    req._rope_cross_due = True
    req._rope_cross_at = None
    _count(f"due_{why}")


def note_offer_refusal(req: Any) -> None:
    _count("refused_at_threshold")
    _say("refuse_thr", logging.INFO, "%s offer: rid=%s length=%d stage=%d is at its crossing threshold -- no RUN; the Python rounds carry it to its "
         "crossing (n + lookahead >= stage x original), no forced re-prefill", MARK, str(getattr(req, "rid", "?")), host_len(req),
         int(getattr(req, "rope_stage", 1) or 1))


def note_brake(req: Any) -> None:
    _count("refused_brake")
    _say("brake", logging.WARNING, "%s brake: rid=%s stage=%d refused from the RUN -- the prep key carries no offset static "
         "(FLLIPER_FORMHP_YARN_OFF_STATIC=0 or a key recorded without it); FLLIPER_FORMHP_CXXRUN_ROPE_STAGE_GUARD", MARK,
         str(getattr(req, "rid", "?")), int(getattr(req, "rope_stage", 1) or 1))


def on_cross_in_run(sched: Any, st: Any, req: Any, row: int, round_no: int) -> None:
    """The consumer saw ``req`` reach its crossing threshold inside the RUN: it leaves (the caller retired its row); the retract waits in the release
    list until the card completed the row's last round (without leave-in-run: the RUN ends and update_running_batch crosses it)."""
    mark_due(req, "in_run")
    _count("cross_detected")
    _say("cross", logging.INFO, "%s cross detected rid=%s row=%d round=%d length=%d stage=%d -> %d (%s)", MARK, str(getattr(req, "rid", "?")), int(row),
         int(round_no), host_len(req), int(getattr(req, "rope_stage", 1) or 1), int(getattr(req, "rope_stage", 1) or 1) + 1,
         "leaves the RUN, retract at its release" if getattr(st, "rel", None) is not None else "the RUN ends, update_running_batch retracts")
    rel = getattr(st, "rel", None)
    if rel is not None:
        try:
            rel.add(req, cross_release(sched, st, req), gl5=False)
        except TypeError:
            rel.add(req, cross_release(sched, st, req))


def cross_release(sched: Any, st: Any, req: Any):
    """The release-list entry of a crossing row (runs when the card completed the row's last round, or at the RUN's end)."""

    def _fn() -> None:
        try:
            if req.finished():
                req._rope_cross_due = False
                _count("cross_finished")
                return
        except Exception:  # noqa: BLE001
            pass
        b = getattr(st, "batch", None)
        if b is not None and not getattr(st, "_rel_final", False):
            # the switch's entry is sealed at S - 1 (the row's last round); but a successor that never ISSUED round S is taken back at the RUN's end
            # (_end_unseen_switch: the batch becomes the previous composition -- the one still holding this row). Inside the RUN the retract therefore
            # waits until round S was consumed (the successor ran): re-sealed at S. The RUN-end flush (``_rel_final``) needs no wait -- the revert
            # has happened by then and the membership check below sees it.
            comps = getattr(st, "comps", None) or ()
            cons = getattr(getattr(getattr(st, "driver", None), "consumed", None), "value", None)
            if comps and cons is not None and int(cons) - 1 < int(comps[-1][0]):
                rel = getattr(st, "rel", None)
                if rel is not None:
                    rel.add(req, _fn, gl5=False)
                    rel.seal(int(comps[-1][0]), only=[req])
                    _count("cross_wait_successor")
                    return
        if b is not None and any(x is req for x in (getattr(b, "reqs", None) or ())):
            # the RUN ended (or the switch was refused) with the row still in the composition: the scheduler's running batch holds it, and
            # update_running_batch retracts it (flag) -- never twice
            _count("cross_handed")
            _say("handed", logging.INFO, "%s cross handed rid=%s to update_running_batch (the row was still in the composition)", MARK,
                 str(getattr(req, "rid", "?")))
            return
        retract(sched, b if b is not None else getattr(sched, "running_batch", None), req, st)

    return _fn


def retract(sched: Any, batch: Any, req: Any, st: Any = None) -> None:
    """``retract_rope_crossings`` for ONE request that already left the running composition: KV released WITHOUT keeping its span (its keys carry the
    old stage's rotation), stage + 1 under its new prefix-cache key, re-queued as a retract; the next RUN-loop iteration reads the seat (event)."""
    from flliper.srt.layers.rotary_embedding.yarn_staged import set_request_stage
    from flliper.srt.managers.schedule_batch import release_req

    old = int(getattr(req, "rope_stage", 1) or 1)
    n = host_len(req)
    _dead433 = getattr(req, "last_node", None)   # (433) the old path's deepest node, read BEFORE the release
    release_req(req=req, remaing_req_count=max(1, len(getattr(batch, "reqs", None) or ())), server_args=sched.server_args,
                req_to_token_pool=batch.req_to_token_pool, token_to_kv_pool_allocator=batch.token_to_kv_pool_allocator,
                tree_cache=batch.tree_cache, hisparse_coordinator=getattr(batch, "hisparse_coordinator", None), retain=False)
    from flliper.srt import formhp_rope_deadpath as _fdp433

    _fdp433.mark(batch.tree_cache, _dead433, getattr(req, "rid", "?"), old)
    set_request_stage(req, old + 1)
    req._rp_yarn = (old, old + 1)   # FORMHP-REPREFILL: the re-prefill that follows is the wanted stage change (cause=yarn_stage)
    note = getattr(sched, "_969ad_note_retract", None)
    if callable(note):
        note(req, "retract_rope_crossings")
    sched._add_request_to_queue(req, is_retracted=True)
    if st is not None:
        try:
            st.seat_ev = "rope_cross"
        except Exception:  # noqa: BLE001
            pass
    _count("cross_retracted")
    logger.info("FORMHP-YARN-STAGE rid=%s length=%d crosses stage %d -> %d: retracted, re-prefilled with factor %d (in RUN: leave event, %s "
                "cross_retracted=%d)", str(getattr(req, "rid", "?")), n, old, old + 1, old + 1, MARK, _COUNTS.get("cross_retracted", 0))


# ---- the fill bound per row ---------------------------------------------------------------------------------------------------
def staged_need(reqs: Sequence[Any], row_ends: Sequence[int]) -> Optional[int]:
    """The staged cache's HARD need of a composition: max over rows of (exclusive end - 1 + OFF[stage]) -- the last row a RUN round of that row can
    read (positions < max(max_len, max_phys), the gate's bound). None without a staged rotary."""
    geo = geometry()
    if geo is None or not reqs:
        return None
    offs = row_offsets([int(getattr(r, "rope_stage", 1) or 1) for r in reqs], len(reqs))
    return max(int(e) - 1 + int(o) for e, o in zip(row_ends, offs))
