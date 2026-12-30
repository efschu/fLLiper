# SPDX-License-Identifier: Apache-2.0
"""FORMHP-SEATCOMPACT (formhp-seatcompact-1110): the seat compaction of the dynamic seats (``formhp_seats``,
 "Verdichtung ``d_seat_compact``", stage 2a deferred it "until STRANDED
measurably hurts"; boot 7xc3c: 218 x STRANDED, one UNMAP in 45 min, at bs1 as many experts left the 5090 as at bs8).

THE PROBLEM. A seat shrink unmaps the top seat pairs. A live request that holds ANY id of such a pair keeps it mapped (STRANDED): its request
ROW above the new seat count (``req_pool_idx``: ``req_to_token`` page, spec ring page), its GDN SLOT in a hot pair (``mamba_pool_idx``) or one of
its ping-pong TRACK ids (host-RAM zone, drawn from the end of the free list, bound to no pair), or a tree anchor on such an id.

THE MOVE (at the request-end event, the scheduler thread, OUTSIDE a RUN -- never per round, never a clock). Everything a running request has
above the target moves DOWN into free low ids, then the existing shrink unmaps the pair and gives the ledger booking back. Order
(the shape of ``pdflip/dual_d_compact.run``: refuse by name -> sync -> plan -> reserve -> copy -> byte compare -> commit -> release):

  gates    no RUN (``_cxxrun.active()``, ``IN_RUN``), no chunked / waiting / parked / joining holder of a row, no release list, no streaming
           session, no open COW / clear, no decode ring (``replayssm_write_pos``), no DSPARK confidence relay, a world of one;
  sync     the device is idle (one named wait: the forward in flight finishes, its FutureMap publish lands in the OLD row);
  plan     ``plan_moves`` (pure): row > seats -> lowest free row <= seats; hot slot / ping-pong id in a doomed pair -> lowest free id of the same
           class outside every doomed range; a tree anchor on a doomed id -> ``pdflip/d_seat_compact`` (TreeView.anchors / execute: the move the
           elastic GDN shrink already uses); any other holder of a doomed id, a pinned anchor, too few free ids -> REFUSED (named);
  copy     per moved request (device copies on the idle device, then a sync and a byte compare of every copy):
             * ``req_to_token[row]`` (memory_pool.py ReqToTokenPool.req_to_token)
             * the spec ring ``replayssm_d/k/g/rawv/rawk[:, row]`` and its cursors ``replayssm_spec_write_pos / cache_base / is_flush[row]``
             * the GDN state of the slot: ``MambaPool.copy_from`` (conv, temporal, ``_slot_siblings`` PLE short conv / ngram) for the active
               slot and the valid ping-pong ids
             * the FutureMap rows (overlap_utils.FutureMap: ``output_tokens_buf new_seq_lens_buf topk_p_buf topk_index_buf hidden_states_buf
               draft_probs_buf dsa_topk_indices_buf``; ``new_seq_lens_cpu_pinned`` is refilled from ``new_seq_lens_buf`` every round)
             * the QSA pending ring of every KV pool that has one (``qsa_key_state_buffer_pool``, ``qsa_rope_position_buffer``: depth rows per row)
             * the MTP draft ring (``formhp_mtp_ring``: ``k / v`` cells ``row*cells..``, ``valid_from[row]``, ``_ACTIVE["rids"]``)
  commit   ``req.req_pool_idx`` / ``req.mamba_pool_idx`` (in place: aliases follow) / ping-pong ids (``set_mamba_ping_pong_slot``), the two
           mapping tensors, ``req_pool_indices`` (+ ``_cpu``) and ``spec_info.future_indices`` of every batch that holds the request, the DFlash
           chain mark (a stale mark is dropped; its gates would drop the block anyway);
  release  the old row (``free_slot``), the old ids (``MambaSlotAllocator.free``); the shrink that follows finds the pair free.

What is NOT moved (named REFUSED, FEATURE-EFFECT ``seat-compact`` counts every reason): chunked / waiting / session / spilled holders, a RUN in
progress, a decode-ring pool, DSPARK. The C++ round engine needs nothing: its statics (``req_pool_indices``, ``mamba_track_indices``) are
re-copied from the batch at every RUN offer (formhp_df_run.py), and the graph input buffers every replay.

Switch ``FLLIPER_FORMHP_SEAT_COMPACT`` (default ON; 0 = no compaction, STRANDED stays as before). Wirkung: the lines
``FORMHP-SEATCOMPACT DONE / REFUSED / ROLLBACK`` and FEATURE-EFFECT ``seat-compact`` (moves per minute, freed MiB, STRANDED before / after).

Fremdprojekte (Pflichttabelle).
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-SEATCOMPACT"
ENV = "FLLIPER_FORMHP_SEAT_COMPACT"
FE_NAME = "seat-compact"
_OFF = ("0", "false", "no", "off")

#: FutureMap buffers indexed by the request row (overlap_utils.FutureMap; ``new_seq_lens_cpu_pinned`` is refilled every round, ``confidence_relay`` = DSPARK: refused)
FUTURE_ROW_BUFS = ("output_tokens_buf", "new_seq_lens_buf", "topk_p_buf", "topk_index_buf", "hidden_states_buf", "draft_probs_buf", "dsa_topk_indices_buf")
#: the spec ring tensors of the GDN pool: axis 1 is the request ROW (not the slot)
SPEC_RING_ROW_AXIS1 = ("replayssm_d", "replayssm_k", "replayssm_g", "replayssm_rawv", "replayssm_rawk")
#: the spec ring cursors: axis 0 is the request ROW
SPEC_RING_CURSORS = ("replayssm_spec_write_pos", "replayssm_cache_base", "replayssm_is_flush")


def armed(env: Optional[Mapping[str, str]] = None) -> bool:
    env = os.environ if env is None else env
    return str(env.get(ENV, "1") or "1").strip().lower() not in _OFF


class Refused(Exception):
    """A named reason not to compact now (nothing changed)."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason} {detail}")
        self.reason, self.detail = reason, detail


class CompactBreach(RuntimeError):
    """A commit step failed after references started to change: stop by name, never run on a half-moved state."""


# ---------------------------------------------------------------------------------------------------------------------------------
# the pure planner
# ---------------------------------------------------------------------------------------------------------------------------------
@dataclass
class Live:
    """One running request as the planner sees it (host ints only)."""

    req: Any
    pos: int                      # position in the running batch
    row: int                      # req_pool_idx
    slot: Optional[int]           # mamba_pool_idx (active GDN state), None = none
    pp: Tuple[int, ...] = ()      # ping-pong track ids (-1 entries = unused lazy sentinel)
    open_why: str = ""            # formhp-compactopen-1111: "" or the open COW / clear this request still carries (its row and ids may stay, never move)
    cow_src: Optional[int] = None  # the slot id its open COW copies FROM (a move of that id would leave the copy reading a stale slot)


@dataclass
class Move:
    live: Live
    dst_row: Optional[int] = None
    dst_slot: Optional[int] = None
    dst_pp: Dict[int, int] = field(default_factory=dict)      # index in the ping-pong buffer -> new id

    @property
    def any(self) -> bool:
        return self.dst_row is not None or self.dst_slot is not None or bool(self.dst_pp)


@dataclass
class Plan:
    moves: List[Move] = field(default_factory=list)
    tree: List[Tuple[Any, int]] = field(default_factory=list)          # (Anchor, dst id)
    n_rows: int = 0
    n_slots: int = 0
    n_track: int = 0

    @property
    def n_total(self) -> int:
        return self.n_rows + self.n_slots + self.n_track + len(self.tree)


def _in_ranges(i: int, ranges: Sequence[Tuple[int, int]]) -> bool:
    return any(int(lo) <= i <= int(hi) for lo, hi in ranges)


def plan_moves(live: Sequence[Live], *, seats: int, doomed: Sequence[Tuple[int, int]], doomed_used: Sequence[int], free_rows: Sequence[int],
               free_ids: Sequence[int], hot_limit: int, anchors: Optional[Mapping[int, Any]] = None) -> Plan:
    """Moves that leave no request row above ``seats`` and no id inside the ``doomed`` ranges (inclusive id ranges of the pairs about to go) in use.
    ``doomed_used``: the ids in those ranges that are held now (``slot_used``); ``free_rows`` / ``free_ids``: the free request rows / allocator ids
    (any order); ``hot_limit``: ids <= it are VRAM ("hot"), above it host RAM ("cold"); ``anchors``: tree anchors by id. The highest source goes to
    the lowest destination. Raises Refused with a name -- never a guess."""
    anchors = anchors or {}
    moves: Dict[int, Move] = {}

    def mv(lv: Live) -> Move:
        return moves.setdefault(id(lv), Move(lv))

    # rows ---------------------------------------------------------------------------------------------------------------
    movers = sorted((lv for lv in live if int(lv.row) > int(seats)), key=lambda lv: -int(lv.row))
    for lv in movers:   # formhp-compactopen-1111: a request with an open COW / clear that IS above the target cannot move now (its first forward is still to come)
        if lv.open_why:
            raise Refused("open_cow_or_clear", f"{getattr(lv.req, 'rid', '?')} row {lv.row} above {seats} ({lv.open_why})")
    dst_rows = sorted(int(r) for r in free_rows if 0 < int(r) <= int(seats))
    if len(dst_rows) < len(movers):
        raise Refused("no_free_row", f"{len(movers)} request row(s) above {seats}, {len(dst_rows)} free row(s) at or below it")
    for lv, d in zip(movers, dst_rows):
        mv(lv).dst_row = d
    # ids ----------------------------------------------------------------------------------------------------------------
    holder: Dict[int, Tuple[Live, Optional[int]]] = {}     # id -> (live, ping-pong index | None for the active slot)
    for lv in live:
        if lv.slot is not None and int(lv.slot) > 0:
            holder[int(lv.slot)] = (lv, None)
        for k, p in enumerate(lv.pp):
            if int(p) > 0:
                holder[int(p)] = (lv, k)
    used = sorted({int(i) for i in doomed_used})
    free_hot = sorted(int(i) for i in free_ids if 0 < int(i) <= int(hot_limit) and not _in_ranges(int(i), doomed))
    free_cold = sorted(int(i) for i in free_ids if int(i) > int(hot_limit) and not _in_ranges(int(i), doomed))
    tree: List[Tuple[Any, int]] = []
    unknown = [i for i in used if i not in holder and i not in anchors]
    if unknown:
        raise Refused("foreign_holder", f"id(s) {unknown[:8]} of the pairs about to go are held by something that is neither a running request nor a tree anchor")
    n_slots = n_track = 0
    # the highest id first, so the highest sources get the lowest destinations of their class
    for i in sorted(used, reverse=True):
        hot = i <= int(hot_limit)
        if i in holder:
            lv, k = holder[i]
            if lv.open_why:   # formhp-compactopen-1111: its ids are inside a pair about to go while its open COW / clear is not done
                raise Refused("open_cow_or_clear", f"{getattr(lv.req, 'rid', '?')} id {i} in a doomed pair ({lv.open_why})")
            pool = free_hot if hot else free_cold
            if not pool:
                raise Refused("no_free_hot_id" if hot else "no_free_cold_id", f"id {i} of {lv.req!r} has no free {'hot' if hot else 'cold'} destination")
            d = pool.pop(0)
            if k is None:
                mv(lv).dst_slot = d
                n_slots += 1
            else:
                mv(lv).dst_pp[k] = d
                n_track += 1
        else:
            a = anchors[i]
            # formhp-sitze2z-1111: only the HARD sources refuse the move now. A lock is a running request's eviction protection for the tree state --
            # the compaction copies the state down and re-points the node value (copy + compare + repoint, rollback on a deviation), so the reader of a
            # locked node still finds its state on the new id; an in-flight write-through / load-back or a multi-slot value would keep reading the OLD
            # id, those still refuse. An anchor that names no sources (older stand-ins without hard_pin) keeps the old all-or-nothing bool.
            if hasattr(a, "hard_pin"):
                why_hard = str(a.hard_pin or "")
            else:
                why_hard = (getattr(a, "pin_why", "") or "unnamed") if bool(getattr(a, "pinned", False)) else ""
            if why_hard:
                raise Refused("anchor_pinned", f"tree state on id {i} is pinned ({why_hard}; lock / write-through / load-back)")
            pool = (free_cold or free_hot) if hot else free_cold   # a VRAM anchor goes to host RAM first (the elastic shrink's rule)
            if not pool:
                raise Refused("no_free_cold_id", f"tree state on id {i} has no free destination")
            tree.append((a, pool.pop(0)))
    moved_ids = {int(i) for i in used} | {int(a.slot) for a, _d in tree if getattr(a, "slot", None) is not None}
    for lv in live:   # formhp-compactopen-1111: an open COW copies from ``cow_src`` at its first forward: that id must not move (-1 = unreadable: nothing may)
        if lv.cow_src is not None and (int(lv.cow_src) < 0 and (moved_ids or movers) or int(lv.cow_src) in moved_ids):
            raise Refused("open_cow_or_clear", f"{getattr(lv.req, 'rid', '?')} copies from id {lv.cow_src}, which would move")
    out = [m for m in moves.values() if m.any]
    out.sort(key=lambda m: m.live.pos)
    return Plan(moves=out, tree=tree, n_rows=len(movers), n_slots=n_slots, n_track=n_track)


# ---------------------------------------------------------------------------------------------------------------------------------
# bindings: every tensor that hangs on the request row (name, tensor, axis, rows-per-row)
# ---------------------------------------------------------------------------------------------------------------------------------
@dataclass
class Bind:
    name: str
    t: Any
    axis: int = 0
    per: int = 1          # rows of the tensor per request row (a ring of ``depth`` / ``cells`` rows per request)

    def _sl(self, row: int) -> slice:
        return slice(int(row) * self.per, (int(row) + 1) * self.per)

    def copy(self, src: int, dst: int) -> None:
        a, b = self._sl(src), self._sl(dst)
        if self.axis == 0:
            self.t[b] = self.t[a].clone()
        else:
            self.t[:, b] = self.t[:, a].clone()

    def same(self, src: int, dst: int) -> bool:
        import torch

        x, y = self.pieces(src, dst)
        return bool(torch.equal(x, y))

    def pieces(self, src: int, dst: int) -> Tuple[Any, Any]:
        """formhp-sitze2w-1111: the two slices of one copy (host-side slicing only -- metadata, no device read); the bundled compare of ``execute`` gathers these."""
        a, b = self._sl(src), self._sl(dst)
        return (self.t[a], self.t[b]) if self.axis == 0 else (self.t[:, a], self.t[:, b])


#: formhp-sitze2w-1111: the bundled byte compare runs when ``Bind.same`` is the untouched original; a test that replaces it (the seat_compact suites patch it to
#: force a ``copy_failed``) keeps deciding per piece -- the old behavior, byte-equal, still reachable.
_BIND_SAME_ORIG = Bind.same


#: formhp-sitze2aa-1111 (review 3): the biggest block element count the chunked compare has used so far (host int; a test bounds it by the COW chunk).
_LAST: Dict[str, int] = {"block_items": 0}


def _cow_budget_bytes() -> int:
    """The compare's block budget = the mamba COW copy's OWN chunk post (formhp_plan.cow_chunk_mib, the intermediate ``memory_pool._cow_copy_chunked``
    keeps bounded). This compare books NOTHING at the Hauptverteiler of its own -- the block size IS the booking: the temps never exceed the COW chunk."""
    try:
        from flliper.srt import formhp_plan as _plan

        mib = int(_plan.cow_chunk_mib())
    except Exception:  # noqa: BLE001 -- env layer not up: the COW copy's own default
        mib = 8
    return max(0, mib) * (1 << 20)


def _int_view(t: Any):
    """formhp-sitze2aa-1111 (review 2): the BIT-exact view -- reinterpret the buffer as the equal-width int (the pattern of pdflip/dual_d_compact.py:462
    ``view(torch.uint8)``): fp32 -> int32, bf16/fp16 -> int16, fp8/int8 -> int8. NaN is then equal exactly when its bit pattern is equal (what ``torch.equal``
    measures); the float leniency (-0.0 == 0.0, the isnan match) is gone -- the isnan branch is removed with this. NONE = an unviewable layout.
    The view keeps the piece's strides (review 1: NO reshape -- the pieces are ``t[:, slot]`` slices of a [layers, slots, ...] state tensor; a reshape would
    COPY the whole piece, the very temporary this compare is meant to bound)."""
    import torch

    es = int(t.element_size())
    it = {1: torch.int8, 2: torch.int16, 4: torch.int32}.get(es, torch.int64)
    if t.dtype == it:
        return t
    try:
        return t.view(it)          # same-width reinterpretation: strides survive, nothing is copied
    except Exception:  # noqa: BLE001 -- a layout the int reinterpret refuses: the caller falls back to the element compare
        return None


def _bundled_equal(pieces: Sequence[Tuple[Any, Any]]) -> bool:
    """formhp-sitze2w-1111 + sitze2aa (reviews 2-4): ONE device read for the whole byte compare, BIT-exact. Every (src, dst) piece is compared through
    the int view in blocks of at most the COW chunk's bytes (review 3: one bool temporary per block, never four); the block verdicts OR into ONE device-side
    accumulator that lives on ONE device -- every block's byte is brought there with ``acc_device`` before it combines (review 4: the conv and the temporal
    can sit on different GPUs), so no ``torch.stack`` across devices is needed. Exactly one ``item()`` answers for the whole stage. On a mismatch the caller
    re-runs the named per-piece loop (single-pair calls of this same function), so the error text stays exactly ``byte compare of ... failed``."""
    import torch

    if not pieces:
        return True
    acc_device = pieces[0][0].device
    acc = None
    budget = _cow_budget_bytes()
    for x, y in pieces:
        xv, yv = _int_view(x), _int_view(y)
        diffs = []
        if xv is None or yv is None:                                   # unviewable layout: the element compare decides for the piece, ONE block
            diffs.append((~(x == y)).any().to(torch.int8))
        else:
            es = int(x.element_size()) or 1
            axis0 = int(xv.shape[0]) if xv.dim() >= 1 else 1           # block over axis 0 -- the layers (memory_pool._cow_copy_chunked's shape of work),
            per0 = int(xv[0].numel()) if xv.dim() >= 2 else 1          # on the STRIDED view, so no copy: slices along axis 0 stay views
            if budget > 0 and axis0 * per0 * es > budget:
                step = max(1, budget // max(1, per0 * es))
                # one axis-0 row bigger than the whole budget: the block IS one row (named per review 3) -- cutting a row would need a copying reshape,
                # the row is already the natural unit of the state tensor (one layer of one slot)
            else:
                step = max(axis0, 1)
            if step * per0 > _LAST["block_items"]:
                _LAST["block_items"] = step * per0                     # measurable bound on the biggest block's element count
            i0 = 0
            while i0 < axis0:
                i1 = min(axis0, i0 + step)
                diffs.append((xv[i0:i1] != yv[i0:i1]).any().to(torch.int8))   # ONE bool temporary per block
                i0 = i1
            if axis0 == 0:
                diffs.append(torch.zeros((), dtype=torch.int8, device=xv.device))   # an empty piece is equal by itself
        for d0 in diffs:
            acc = d0 if acc is None else acc | d0.to(acc_device)       # review 4 + review 2: combine on ONE device, OR (not sum): an int8 SUM wraps at
    return int(acc.to(acc_device).item()) == 0                         # 256 blocks and would go silently 'equal'; OR of 0/1 bytes cannot overflow
    # the ONE host read of the whole compare stage


def _bit_equal_one(x: Any, y: Any) -> bool:
    """One piece through the same bit-exact compare (the naming pass, and the tree copy check in ``pdflip/d_seat_compact.execute``)."""
    return _bundled_equal([(x, y)])


def _compare_named(pieces: Sequence[Tuple[str, Tuple[Any, Any]]]) -> None:
    """The naming pass (and the whole compare when ``Bind.same`` is patched): per piece a ``torch.equal``, the first mismatch raises with its name."""
    import torch

    for name, (x, y) in pieces:
        if not bool(torch.equal(x, y)):
            raise RuntimeError(f"byte compare of {name} failed")


def _kv_pools(sched: Any) -> List[Any]:
    pools: List[Any] = []
    try:
        p = sched.token_to_kv_pool_allocator.get_kvcache()
        if p is not None:
            pools.append(p)
    except Exception:  # noqa: BLE001
        pass
    try:
        dw = getattr(sched, "draft_worker", None)
        dp = getattr(getattr(dw, "draft_runner", None), "token_to_kv_pool", None) if dw is not None else None
        if dp is not None and all(dp is not x for x in pools):
            pools.append(dp)
    except Exception:  # noqa: BLE001
        pass
    return pools


def row_bindings(sched: Any, pool: Any) -> List[Bind]:
    """Every tensor the move copies by request row (alt -> neu). Names are the line's ``bound=`` list; a binding that is absent in this
    configuration is simply not there, one that is present and cannot be moved is a REFUSED (raised by the gates)."""
    out: List[Bind] = []
    r2t = getattr(pool, "req_to_token", None)
    if r2t is not None:
        out.append(Bind("req_to_token", r2t))
    mc = getattr(getattr(pool, "mamba_pool", None), "mamba_cache", None)
    mp = getattr(pool, "mamba_pool", None)
    for n in SPEC_RING_ROW_AXIS1:
        t = getattr(mc, n, None)
        if t is not None and getattr(t, "dim", lambda: 0)() >= 2:
            out.append(Bind(f"spec:{n}", t, axis=1))
    for n in SPEC_RING_CURSORS:
        t = getattr(mp, n, None)
        if t is not None:
            out.append(Bind(f"spec:{n}", t))
    fm = getattr(sched, "future_map", None)
    for n in FUTURE_ROW_BUFS:
        t = getattr(fm, n, None) if fm is not None else None
        if t is not None:
            out.append(Bind(f"future:{n}", t))
    for kp in _kv_pools(sched):
        depth = int(getattr(kp, "qsa_ring_depth", 0) or 0)
        bufs = getattr(kp, "qsa_key_state_buffer_pool", None)
        if bufs and depth > 0:
            for j, t in enumerate(bufs):
                out.append(Bind(f"qsa:ks{j}", t, per=depth))
            rp = getattr(kp, "qsa_rope_position_buffer", None)
            if rp is not None:
                out.append(Bind("qsa:rope", rp, per=depth))
    try:
        from flliper.srt.speculative import formhp_mtp_ring as _mr

        ring = _mr._ACTIVE.get("ring")
        if ring is not None:
            cells = int(ring.geo.cells)
            out.append(Bind("mtp:k", ring.k, per=cells))
            out.append(Bind("mtp:v", ring.v, per=cells))
            out.append(Bind("mtp:valid_from", ring.valid_from))
    except Exception:  # noqa: BLE001
        pass
    return out


# ---------------------------------------------------------------------------------------------------------------------------------
# the gates (named refusals) and the survey
# ---------------------------------------------------------------------------------------------------------------------------------
def _batches(sched: Any) -> List[Any]:
    out: List[Any] = []
    for n in ("running_batch", "last_batch", "cur_batch"):
        b = getattr(sched, n, None)
        if b is not None and all(b is not x for x in out):
            out.append(b)
    return out


def gates(sched: Any, pool: Any) -> None:
    """Raise Refused with a name for every state in which a row / slot must not move."""
    try:
        from flliper.srt import formhp_seats as _fs

        if _fs.IN_RUN[0]:
            raise Refused("in_run")
    except ImportError:
        pass
    st = sched.__dict__.get("_cxxrun") if hasattr(sched, "__dict__") else None
    if st is not None and getattr(st, "active", lambda: False)():
        raise Refused("run_active", "the C++ round engine owns the batch")
    q = sched.__dict__.get("_cxxrun_join_q") if hasattr(sched, "__dict__") else None
    if q:
        raise Refused("join_queue", f"{len(q)} prepared request(s) hold rows")
    try:
        from flliper.srt.speculative import formhp_decodeown as _fdo

        lst = _fdo.DEFER.get("list")
        if lst is not None and len(lst):
            raise Refused("release_list", f"{len(lst)} finished request(s) still hold rows in flight")
    except ImportError:
        pass
    if getattr(sched, "_formhp_solo", False) is not True and int(getattr(sched, "tp_size", 1) or 1) > 1:
        raise Refused("tp_group", "more than one rank: no group agreement on the plan")     # the Form B host after the detach (``_formhp_solo``) is a world of one
    if getattr(sched, "chunked_req", None) is not None:
        raise Refused("chunked_req")
    if getattr(sched, "pdflip_d_parked", None):
        raise Refused("parked")
    for w in list(getattr(sched, "waiting_queue", None) or ()):
        if getattr(w, "req_pool_idx", None) is not None:
            raise Refused("waiting_holds_row", str(getattr(w, "rid", "?")))
    mp = getattr(pool, "mamba_pool", None)
    if getattr(mp, "replayssm_write_pos", None) is not None:
        raise Refused("decode_ring", "the pool keeps a decode ring (replayssm_write_pos): copy_from would drop its entries")
    fm = getattr(sched, "future_map", None)
    if fm is not None and bool(getattr(fm, "needs_confidence_relay", False)):
        raise Refused("dspark", "the DSPARK confidence relay keeps a lagged row ring")
    for b in _batches(sched):
        if getattr(b, "mix_running_indices", None) is not None:
            raise Refused("mixed_batch")


def ready(sched: Any, seats: int) -> bool:
    """Would :func:`attempt` get past what can be seen without the card: the gates, and nobody above ``seats`` whose first pass is still to come? A few host ints, for who asks every round."""
    try:
        gates(sched, sched.req_to_token_pool)
    except Refused:
        return False
    for req in list(getattr(getattr(sched, "running_batch", None), "reqs", None) or ()):
        row = getattr(req, "req_pool_idx", None)
        if row is not None and int(row) > int(seats) and (getattr(req, "mamba_needs_clear", False) or getattr(req, "mamba_cow_src_index", None) is not None):
            return False
    return True


def survey(sched: Any, pool: Any) -> List[Live]:
    """The running requests (host ints; the device is idle, the reads are free). A request that holds a row but is finished, in a session, with an open
    COW / clear, or whose ids cannot be read is a named refusal."""
    rb = getattr(sched, "running_batch", None)
    reqs = list(getattr(rb, "reqs", None) or ())
    out: List[Live] = []
    for pos, req in enumerate(reqs):
        row = getattr(req, "req_pool_idx", None)
        if row is None:
            continue    # finished and released, still listed until the batch is filtered
        if req.finished():
            raise Refused("finished_unreleased", str(getattr(req, "rid", "?")))
        if getattr(req, "session", None) is not None:
            raise Refused("session", str(getattr(req, "rid", "?")))
        # formhp-compactopen-1111 (boot 093954: 71 of 72 compactions REFUSED reason=open_cow_or_clear, ZERO done -- with 5-7 agents running there is almost always one request
        # that was just admitted and has its first forward still to do): an open COW / clear no longer refuses the whole compaction. Such a request is only NOT MOVED: it stays
        # with its row and ids (``plan_moves`` refuses when it IS in the way: its row above the target, its ids inside a pair about to go, or its COW source id moving).
        # formhp-sitze2j-1111: the OPEN pp zero-clear is NOT even that -- memory_pool sets req.mamba_pingpong_clear_indices at the ping-pong alloc (~Z.2941) and at the
        # donate's fresh slot (~Z.2993) and ONLY ScheduleBatch.prepare_for_extend (~Z.4520) empties it, so a request that decode-onlys after its last extend carries it
        # through the whole decode (boot 115638: 11x REFUSED reason=open_cow_or_clear detail "…,row,8,above,6,(pp_clear)", 15x STRANDED). Such a request stays livable:
        # the commit rewrites the pending ids onto the moved ones (execute), the net below keeps only the case where a clear id belongs to another book.
        ow = []
        if getattr(req, "mamba_cow_src_index", None) is not None:
            ow.append("cow")
        if getattr(req, "mamba_needs_clear", False):
            ow.append("clear")
        if getattr(req, "mamba_slot_acquired_this_admission", False):
            ow.append("acquired")
        slot = getattr(req, "mamba_pool_idx", None)
        s = int(slot.reshape(-1)[0].item()) if slot is not None else None
        pp = getattr(req, "mamba_ping_pong_track_buffer", None)
        p = tuple(int(x) for x in pp.reshape(-1).tolist()) if pp is not None else ()
        cs = None
        if "cow" in ow:
            try:
                cv = getattr(req, "mamba_cow_src_index")
                cs = int(cv.reshape(-1)[0].item()) if hasattr(cv, "reshape") else int(cv)
            except Exception:  # noqa: BLE001 -- an unreadable source is "any id may be it": plan_moves refuses every move then
                cs = -1
        clr = getattr(req, "mamba_pingpong_clear_indices", None)     # formhp-sitze2j-1111: the open pp clear itself is no refusal -- the commit (execute) rewrites the
        if clr is not None:                                          # pending ids onto the moved ones; only a clear id outside this request's OWN track buffer is
            clr_ids = tuple(int(x) for x in (clr.reshape(-1).tolist() if hasattr(clr, "reshape") else clr))   # another book's state: a move would clear a slot nobody
            foreign = [x for x in clr_ids if x not in p]                                                          # handed to this request (plain lists: tests /
            if foreign:                                                                                           # host-side pools, memory_pool.py:2962-2969)
                raise Refused("pp_clear_foreign", f"{getattr(req, 'rid', '?')},{foreign[:8]},outside,{list(p)}")
        out.append(Live(req=req, pos=pos, row=int(row), slot=s, pp=p, open_why="+".join(ow), cow_src=cs))
    return out


# ---------------------------------------------------------------------------------------------------------------------------------
# the executor
# ---------------------------------------------------------------------------------------------------------------------------------
def _sync() -> None:
    try:
        from flliper.srt import formhp_seats as _fs

        cu = _fs._cuda()
        if cu is not None:
            cu.synchronize()
    except Exception:  # noqa: BLE001 -- CPU tests / no device
        pass


def _mib(binds: Sequence[Bind], rows: int) -> float:
    tot = 0
    for b in binds:
        try:
            tot += int(b.t[b._sl(0)].numel() if b.axis == 0 else b.t[:, b._sl(0)].numel()) * int(b.t.element_size())
        except Exception:  # noqa: BLE001
            pass
    return tot * rows / float(1 << 20)


def _id_tensor(ids: Sequence[int], like: Any):
    import torch

    return torch.tensor([int(i) for i in ids], dtype=torch.int64, device=like.device)


def execute(sched: Any, rt: Any, plan: Plan, ph: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """Carry the plan out. Transactional up to the commit: a failing reserve / copy / compare gives every destination back and changes no reference; a
    failing commit raises CompactBreach (the references are half-moved: stop by name). The tree anchors go first through ``d_seat_compact.execute``.
    formhp-sitze2w-1111: ``ph`` collects the per-phase seconds of this stage (the DONE line's ``phases_ms=``); without one it keeps its own."""
    import torch

    from flliper.srt import formhp_answer_guard as _answers

    pool = sched.req_to_token_pool
    alloc = rt.alloc
    mamba = pool.mamba_pool
    t0 = time.perf_counter()
    if ph is None:
        ph = {}
    tp = t0

    def _ph(name: str) -> None:      # closes the phase since the last mark (perf_counter only, no device read)
        nonlocal tp
        now = time.perf_counter()
        ph[name] = ph.get(name, 0.0) + (now - tp) * 1e3
        tp = now

    res: Dict[str, Any] = {"tree": 0, "reqs": 0}

    def _refused(reason: str, detail: str) -> Refused:      # formhp-sitze2aa-1111 (review 5): a refusal AFTER the tree part moved says how much moved
        r = Refused(reason, detail)
        r.tree_moved = int(res["tree"])
        return r

    if plan.tree:
        from flliper.srt.pdflip import d_seat_compact as C

        view = C.TreeView(sched.tree_cache)
        r = C.execute(sched.tree_cache, alloc, view, C.Plan(limit=int(alloc.hot_limit or 0), moves=[(a, int(d)) for a, d in plan.tree]))
        res["tree"] = int(r.moved)
    _ph("tree_exec")
    moves = plan.moves
    if not moves:
        res["ms"] = (time.perf_counter() - t0) * 1e3
        return res
    binds = row_bindings(sched, pool)
    # reserve ----------------------------------------------------------------------------------------------------------------
    dst_rows = [m.dst_row for m in moves if m.dst_row is not None]
    dst_ids = [d for m in moves for d in ([m.dst_slot] if m.dst_slot is not None else []) + list(m.dst_pp.values())]
    free_rows = pool.free_slots
    for d in dst_rows:
        if d not in free_rows:
            raise _refused("row_not_free", f"row {d} left the free list between plan and reserve")
    for d in dst_rows:
        free_rows.remove(d)
    claimed = False
    if dst_ids:
        if not alloc.claim_free_slots(_id_tensor(dst_ids, alloc.free_slots)):
            for d in dst_rows:
                free_rows.append(d)
            if getattr(pool, "_seat_lowest", False):
                free_rows.sort()
            raise _refused("claim_failed", f"ids {dst_ids} are not all free")
        claimed = True
    _ph("reserve")

    def rollback() -> None:
        for d in dst_rows:
            if d not in pool.free_slots:
                pool.free_slots.append(d)
        if getattr(pool, "_seat_lowest", False):
            pool.free_slots.sort()
        if claimed:
            alloc.free(_id_tensor(dst_ids, alloc.free_slots))

    # copy + compare ---------------------------------------------------------------------------------------------------------
    try:
        for m in moves:
            lv = m.live
            if m.dst_row is not None:
                for b in binds:
                    b.copy(lv.row, m.dst_row)
            srcs, dsts = [], []
            if m.dst_slot is not None:
                srcs.append(lv.slot)
                dsts.append(m.dst_slot)
            for k, d in m.dst_pp.items():
                srcs.append(lv.pp[k])
                dsts.append(d)
            if srcs:
                dev = mamba.mamba_cache.temporal.device
                mamba.copy_from(torch.tensor(srcs, dtype=torch.int64, device=dev), torch.tensor(dsts, dtype=torch.int64, device=dev))
        _ph("copy")
        _sync()
        _ph("sync")
        mc = mamba.mamba_cache
        if Bind.same is _BIND_SAME_ORIG:      # formhp-sitze2w-1111: the bundled compare -- ONE device read for the whole stage, the count no longer grows with the requests
            named: List[Tuple[str, Tuple[Any, Any]]] = []     # the pieces in the exact order of the old loop (the first mismatch keeps naming the same message)
            for m in moves:
                lv = m.live
                if m.dst_row is not None:
                    for b in binds:
                        named.append((f"{b.name} row {lv.row} -> {m.dst_row}", b.pieces(lv.row, int(m.dst_row))))
                pairs = ([(lv.slot, m.dst_slot)] if m.dst_slot is not None else []) + [(lv.pp[k], d) for k, d in m.dst_pp.items()]
                for s, d in pairs:
                    for t in list(mc.conv) + [mc.temporal]:
                        named.append((f"the GDN state id {s} -> {d}", (t[:, int(s)], t[:, int(d)])))
            if not _bundled_equal([(x, y) for _n, (x, y) in named]):
                _compare_named(named)         # names the deviation with the old text
        else:                                  # a patched Bind.same (the suites' copy_failed seam) keeps deciding per piece, exactly as before
            for m in moves:
                lv = m.live
                if m.dst_row is not None:
                    for b in binds:
                        if not b.same(lv.row, m.dst_row):
                            raise RuntimeError(f"byte compare of {b.name} row {lv.row} -> {m.dst_row} failed")
                pairs = ([(lv.slot, m.dst_slot)] if m.dst_slot is not None else []) + [(lv.pp[k], d) for k, d in m.dst_pp.items()]
                for s, d in pairs:
                    for t in list(mc.conv) + [mc.temporal]:
                        if not torch.equal(t[:, int(s)], t[:, int(d)]):
                            raise RuntimeError(f"byte compare of the GDN state id {s} -> {d} failed")
        _ph("compare")
    except Exception as exc:  # noqa: BLE001 -- nothing re-pointed yet: the destinations go back
        rollback()
        raise _refused("copy_failed", f"{type(exc).__name__}: {exc}") from exc
    # commit -------------------------------------------------------------------------------------------------------------------
    batches = _batches(sched)
    try:
        for m in moves:
            if m.dst_row is not None:
                for b in batches:
                    _check_batch(b, m.live.req, m.live.row, int(m.dst_row))
    except Refused as r2:     # formhp-sitze2aa-1111: the batch-check refusals name the tree state that already moved too
        rollback()
        r2.tree_moved = int(res["tree"])
        raise
    try:
        for m in moves:
            lv, req = m.live, m.live.req
            if m.dst_row is not None:
                req.req_pool_idx = int(m.dst_row)
                for b in batches:
                    _repoint_batch(b, req, lv.row, int(m.dst_row))
                _answers.moved(int(lv.row), int(m.dst_row))     # FORMHP-WRONG-READ: its word goes along
                try:
                    from flliper.srt.speculative import formhp_mtp_ring as _mr

                    rids = _mr._ACTIVE.get("rids")
                    if isinstance(rids, dict) and lv.row in rids:
                        rids[int(m.dst_row)] = rids.pop(lv.row)
                except Exception:  # noqa: BLE001
                    pass
            if m.dst_slot is not None:
                _set_scalar_tensor(req, "mamba_pool_idx", int(m.dst_slot))
            clr = getattr(req, "mamba_pingpong_clear_indices", None)     # formhp-sitze2j-1111: the pending pp zero-clear follows the moved state (device idle here):
            for k, d in m.dst_pp.items():                                 # the copied (still dirty) bytes now sit on dst -- the clear must hit dst, never the
                pool.set_mamba_ping_pong_slot(req, int(k), int(d))        # released old id. torch.where on the id tensor, one pass per moved slot.
                if clr is not None:
                    clr = torch.where(clr == int(lv.pp[k]), torch.tensor(int(d), dtype=clr.dtype, device=clr.device), clr)
            if clr is not None:
                req.mamba_pingpong_clear_indices = clr
            row = int(req.req_pool_idx)
            if req.mamba_pool_idx is not None:
                pool.req_index_to_mamba_index_mapping[row] = int(req.mamba_pool_idx.reshape(-1)[0].item())
            if getattr(req, "mamba_ping_pong_track_buffer", None) is not None:
                pool.req_index_to_mamba_ping_pong_track_buffer_mapping[row] = req.mamba_ping_pong_track_buffer
            res["reqs"] += 1
    except Exception as exc:  # noqa: BLE001
        raise CompactBreach(f"{MARK}: the commit failed after {res['reqs']} of {len(moves)} request(s): {type(exc).__name__}: {exc}") from exc
    _ph("commit")
    # release ------------------------------------------------------------------------------------------------------------------
    try:
        for m in moves:
            if m.dst_row is not None:
                pool.free_slot(int(m.live.row), owner="seat-compact")
        old = [m.live.slot for m in moves if m.dst_slot is not None] + [m.live.pp[k] for m in moves for k in m.dst_pp]
        if old:
            alloc.free(_id_tensor(old, alloc.free_slots))
    except Exception as exc:  # noqa: BLE001
        raise CompactBreach(f"{MARK}: the release of the old rows / ids failed after the references moved: {type(exc).__name__}: {exc}") from exc
    _ph("release")
    _sync()
    try:
        alloc._reset_bounds()      # claim_free_slots leaves the free-class lower bounds too high (an idle read, exact again)
    except Exception:  # noqa: BLE001
        pass
    _ph("fsync")
    res["bound"] = [b.name for b in binds]
    res["ms"] = (time.perf_counter() - t0) * 1e3
    return res


def _set_scalar_tensor(req: Any, name: str, value: int) -> None:
    import torch

    cur = getattr(req, name, None)
    if cur is None:
        return
    if torch.is_tensor(cur):
        cur.fill_(int(value))       # in place: every alias of this view (a streaming session's slot) follows
    else:
        setattr(req, name, int(value))


def _pos_in(batch: Any, req: Any) -> Optional[int]:
    return next((i for i, r in enumerate(list(getattr(batch, "reqs", None) or ())) if r is req), None)


def _check_batch(batch: Any, req: Any, old: int, new: int) -> None:
    """BEFORE the commit: every row tensor of a batch that holds the request names its old row at the request's position (a batch that disagrees is a
    refusal, never a repair)."""
    pos = _pos_in(batch, req)
    if pos is None:
        return
    for name in ("req_pool_indices", "req_pool_indices_cpu"):
        t = getattr(batch, name, None)
        if t is None or getattr(t, "numel", lambda: 0)() <= pos:
            raise Refused("batch_rows_unreadable", f"{name} of a batch holding {getattr(req, 'rid', '?')} has no entry {pos}")
        if int(t[pos].item()) != int(old):
            raise Refused("batch_row_mismatch", f"{name}[{pos}]={int(t[pos].item())} but the request holds row {old}")


def _repoint_batch(batch: Any, req: Any, old: int, new: int) -> None:
    """The batch's row tensors name the request by POSITION: rewrite that entry (device + host copy, ``spec_info.future_indices`` when it is its own tensor,
    a stale DFlash chain mark dropped)."""
    pos = _pos_in(batch, req)
    if pos is None:
        return
    for name in ("req_pool_indices", "req_pool_indices_cpu"):
        t = getattr(batch, name, None)
        if t is not None and getattr(t, "numel", lambda: 0)() > pos:
            t[pos] = int(new)
    si = getattr(batch, "spec_info", None)
    fi = getattr(si, "future_indices", None) if si is not None else None
    if fi is not None and getattr(fi, "numel", lambda: 0)() > pos and fi is not getattr(batch, "req_pool_indices", None):
        fi[pos] = int(new)
    if si is not None and getattr(si, "formhp_chain_mark", None) is not None:
        si.formhp_chain_mark = None


# ---------------------------------------------------------------------------------------------------------------------------------
# the attempt (called by SeatRuntime at the request-end event)
# ---------------------------------------------------------------------------------------------------------------------------------
#: formhp-sitze2w-1111: the phase order of the DONE line (the boot's 25-63 ms p50 sat in HOST work per the hf6p lines -- sync_ms was only ~0.2 ms;
#: this breakdown says WHERE). ``tree`` and ``nodes`` are the sub-time / the NUMBER OF ANCHORS of the TreeView.anchors pass inside survey
#: (formhp-sitze2z-1111: ``nodes=`` counts the anchors the list/walk yields -- one per held state id -- not every node of the tree).
PHASES = ("gates", "survey", "plan", "tree_exec", "reserve", "copy", "sync", "compare", "commit", "release", "fsync")


def _phases_line(ph: Dict[str, float]) -> str:
    parts = []
    for k in PHASES:
        if k == "survey":
            parts.append(f"survey:{ph.get('survey', 0.0):.1f}(tree:{ph.get('tree', 0.0):.1f} nodes={int(ph.get('nodes', 0))})")
        else:
            parts.append(f"{k}:{ph.get(k, 0.0):.1f}")
    return "phases_ms=" + ",".join(parts)


def attempt(sched: Any, rt: Any, m: int) -> Optional[Dict[str, Any]]:
    """One compaction toward ``m`` seat pairs. -> the result dict (moves done) or None (refused / nothing to move; named in a line and counted).
    formhp-sitze2w-1111: every phase gets its perf_counter slice in the DONE line (``phases_ms=``) and into stats[``compact_phase_ms``];
    a REFUSED line carries ``at_ms=`` -- how long the scheduler was already held when the plan gave up."""
    stats = rt.stats
    stats["compact_attempts"] = stats.get("compact_attempts", 0) + 1
    zp = rt.zp
    seats = zp.seats_for_pairs(m)
    t0 = time.perf_counter()
    tp = t0
    ph: Dict[str, float] = {}

    def _ph(name: str) -> None:      # closes the phase since the last mark (perf_counter only)
        nonlocal tp
        now = time.perf_counter()
        ph[name] = ph.get(name, 0.0) + (now - tp) * 1e3
        tp = now

    def _fold_phases() -> None:
        pms = stats.setdefault("compact_phase_ms", {})
        for k, v in ph.items():
            pms[k] = float(pms.get(k, 0.0)) + float(v)

    try:
        pool = sched.req_to_token_pool
        gates(sched, pool)
        _sync()                               # the gates bucket carries the opening device wait (the line's sync_ms stays the same measure)
        t_sync = time.perf_counter()
        _ph("gates")
        live = survey(sched, pool)
        from flliper.srt.formhp_seats import pair_ranges

        pairs = list(range(m, rt.mapped_pairs))
        doomed = pair_ranges(zp, pairs)
        alloc = rt.alloc
        import torch

        used = []
        for lo, hi in doomed:
            seg = alloc.slot_used[int(lo): int(hi) + 1]
            used.extend(int(lo) + int(i) for i in torch.nonzero(seg).reshape(-1).tolist())
        free_rows = [int(r) for r in pool.free_slots]
        # a row above the target held by something that is not a running request of the batch: nobody can move it
        held = {int(lv.row) for lv in live}
        free_set = set(free_rows)
        top = int(getattr(pool, "_alloc_size", 0) or (int(getattr(pool, "size", 0)) + 1))
        foreign = [r for r in range(seats + 1, top) if r not in free_set and r not in held]
        if foreign:
            raise Refused("foreign_row", f"row(s) {foreign[:8]} above {seats} are held by a request outside the running batch")
        anchors: Dict[int, Any] = {}
        known = {x for lv in live for x in ([lv.slot] if lv.slot else []) + [p for p in lv.pp if p > 0]}
        if any(int(i) not in known for i in used):
            from flliper.srt.pdflip import d_seat_compact as C

            view = C.TreeView(getattr(sched, "tree_cache", None))
            if view.kind is not None:
                t_tree = time.perf_counter()              # tree walk / LRU read + ONE D2H: the survey sub-time with its anchor count (nodes=)
                a_list = view.anchors()
                anchors = {int(a.slot): a for a in a_list}
                ph["tree"] = ph.get("tree", 0.0) + (time.perf_counter() - t_tree) * 1e3
                ph["nodes"] = ph.get("nodes", 0.0) + float(len(a_list))
        _ph("survey")
        plan = plan_moves(live, seats=seats, doomed=doomed, doomed_used=used, free_rows=free_rows,
                          free_ids=[int(i) for i in alloc.free_slots.tolist()], hot_limit=int(alloc.hot_limit or 0), anchors=anchors)
        _ph("plan")
        if not plan.n_total:
            _fold_phases()
            return None
        res = execute(sched, rt, plan, ph)
    except Refused as r:
        _fold_phases()                                      # whatever phases closed before the refusal are in the sums; the line carries the total as at_ms
        stats["compact_refused"] = stats.get("compact_refused", 0) + 1
        by = stats.setdefault("compact_refused_by", {})
        by[r.reason] = by.get(r.reason, 0) + 1
        if r.reason == "anchor_pinned":     # formhp-sitze2v-1111: count WHICH pin blocks (the detail carries the anchor's pin_why between '(' and ';')
            pb = stats.setdefault("compact_pinned_by", {})
            head = r.detail.partition("(")[2]
            why = head.partition(";")[0] or "unnamed"
            pb[why] = pb.get(why, 0) + 1
        tm = int(getattr(r, "tree_moved", 0) or 0)   # formhp-sitze2aa-1111 (review 5): the tree part CAN have moved before the request part refused
        tail = (f"tree={tm} already re-hung: the tree part moved ({tm}), the request part did not" if tm else
                "nothing moved, the seats stay mapped until it is asked again")
        logger.info("%s REFUSED reason=%s %starget_pairs=%d seats=%d stranded=%d: %s at_ms=%.1f", MARK, r.reason,
                    (f"detail={r.detail.replace(' ', ',')} " if r.detail else ""), m, seats, int(stats.get("stranded", 0)), tail, (time.perf_counter() - t0) * 1e3)
        return None
    n = plan.n_total
    stats["compact_moves"] = stats.get("compact_moves", 0) + n
    stats["compact_ms"] = stats.get("compact_ms", 0.0) + (time.perf_counter() - t0) * 1e3
    stats.setdefault("compact_t0", time.monotonic())
    _fold_phases()
    logger.info("%s DONE moved=%d rows=%d slots=%d track=%d tree=%d reqs=%d target_pairs=%d seats=%d ms=%.1f sync_ms=%.1f stranded_before=%d bound=%s %s -- "
                "the pairs above the target are free for the shrink of this tick", MARK, n, plan.n_rows, plan.n_slots, plan.n_track, len(plan.tree), len(plan.moves), m,
                seats, (time.perf_counter() - t0) * 1e3, (t_sync - t0) * 1e3, int(stats.get("stranded", 0)), ",".join(res.get("bound", [])), _phases_line(ph))
    return res
