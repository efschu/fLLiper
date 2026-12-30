"""Form B host: the prefill chunk is the largest one that fits the card's free VRAM now (Basalt ``--prefill auto``).

formb29/30/32 died on the first 16384-row chunk (CUDA OOM, the GDN extend and the chunk's other transients were never
booked and never measured, because every 16k chunk died first). The chunk is sized here instead of fixed: the need of a
chunk of ``rows`` rows is the plan's booking for those rows (transient + allocator cache + PLE conv + HC mix; formb31
measured 3574 MiB at 7158 rows against 3586 booked) until this boot measured a prefill, then the measurement
(peak reserved above the allocations at its start -- what the forward took from the card, fragmentation included).
Ceiling: ``--chunked-prefill-size``. Only the detached host decides (a world of one), so no rank can disagree.
"""

import collections
import contextlib
import logging
import os
import sys
import time as time  # formhp-ringback6-1108: the prefill chain start
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from flliper.srt import formhp_peak_watch as PW
from flliper.srt import formhp_pass_price as _PASS_PRICE
from flliper.srt import formhp_same_again as _SA
from flliper.srt import formhp_piece as _PIECE
from flliper.srt import formhp_price_memo as _PM
from flliper.srt import formhp_vram_rest as _rest

logger = logging.getLogger(__name__)

MIB = 1 << 20
NEAR_OOM_MIB = 400  # the one hard line; the 1-GB corridor is a plan target, not enforced here
#: formhp-outtrace-1101 PLAN LINE: the chunk width, the room's lend
#: cap / surplus and the virtual window plan to keep this much free; the runtime line stays soft (only near-OOM < 400 MiB is hard: the
#: give-back keeps, the empty-before-pool test and FORMHP-LAYERPF's hit test keep NEAR_OOM_MIB). FLLIPER_FORMHP_CHUNK_PLAN_LINE_MIB.
PLAN_LINE_MIB = 1024


def plan_line_mib() -> int:
    """formhp-outtrace-1101: the plan line (MiB, never below NEAR_OOM_MIB): ``FLLIPER_FORMHP_CHUNK_PLAN_LINE_MIB`` (default PLAN_LINE_MIB;
    400 = the old plan to the hard line). The pool price keeps no extra margin of its own (formhp-outtrace-1101: the outside seed is gone),
    so the distance above the hard line is booked once, here."""
    try:
        from flliper.srt.environ import envs

        v = int(envs.FLLIPER_FORMHP_CHUNK_PLAN_LINE_MIB.get())
    except Exception:  # noqa: BLE001 -- env layer not up: the variable itself
        try:
            v = int(os.environ.get("FLLIPER_FORMHP_CHUNK_PLAN_LINE_MIB", "") or PLAN_LINE_MIB)
        except ValueError:
            v = PLAN_LINE_MIB
    return max(NEAR_OOM_MIB, v)


def chunk_fit_soft_plan_on() -> bool:
    """``FLLIPER_FORMHP_CHUNK_FIT_SOFT_PLAN`` (formhp-vramnext-1111, default AN): the plan line is what the rule 24.10. says it is -- a plan
    target, SOFT at runtime; hard is the CALLER's hard budget. fit_rows widens its search to that budget when even ``page`` does not clear the plan
    line but clears it; above the plan line nothing changes. The caller (``ChunkFit.decide``) builds the hard budget from the allocator sum AND the
    VRAM ledger's physical room (:func:`hard_budget_bytes`) -- the user reserve and the OOM step are inside it, never cut a second time. Callers
    without a hard budget keep the old search. 0 = search against the plan line as before."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_CHUNK_FIT_SOFT_PLAN.get())
    except Exception:  # noqa: BLE001 -- the envs line is not in environ.py yet (by design): the fallback reads the variable itself
        return str(os.environ.get("FLLIPER_FORMHP_CHUNK_FIT_SOFT_PLAN", "1")).strip().lower() not in ("0", "false", "off", "no")


#: observation of the soft plan line (formhp-vramnext-1111): how often a fit actually widened from the plan line to the hard line
SOFT_PLAN_STATS = {"widened": 0}

#: observation of the pending-pass give-back cap (formhp-vramnext-1111 F): returns capped to the decided pass's price, bytes kept standing
PEND_RETURN = {"floored": 0, "kept_mib": 0}


#: nemochonk-1219 (p8): decisions whose book room was above 0 but below one page's price (``short``) and, of them, those the measured card then
#: overruled (``lifted``: named on the CHUNK-FIT line) -- ``ChunkFit.decide``
PAGE_ROOM: Dict[str, int] = {"short": 0, "lifted": 0}
#: nemochonk-1219 (p8c): ``cut`` = decisions whose width was cut so that the hold of an UNMEASURED pass stays inside the book's room
#: (ChunkFit._unmeasured_post_cap); ``carried`` = holds booked at the rows the pass carries instead of the decided width (ChunkFit._carried_hold)
UNMEASURED_POST: Dict[str, int] = {"cut": 0, "carried": 0}


def _page_room_note(hr_mib: float, page: int, page_need: int) -> str:
    PAGE_ROOM["lifted"] = int(PAGE_ROOM["lifted"]) + 1
    return (f" page-room n={int(PAGE_ROOM['lifted'])}: the book's room {hr_mib:.0f} MiB does not carry one page ({int(page)} row(s), {int(page_need) // MIB} MiB) -- "
            "no booked room, the measured card decides (nemochonk-1219 p8)")


def _hard_budget_parts(avail_alloc: int, reserve_in_books: bool, hr_bytes: Optional[int]) -> Tuple[int, Optional[int]]:
    """The two HARD limits of this pass separately: the allocator side (``avail_alloc`` -- driver-free + general cache less the books -- less the
    near-OOM line, less the OOM step, less the user reserve WHEN it is not already in the books) and the ledger side (``hard_room_mib`` bytes less
    the OOM step -- ``hard_room_mib`` already carries the reserve + near-OOM floor, never subtract those twice; None without a ledger). Pure."""
    oom = lend_keep_oom_step_mib() * MIB
    extra = 0 if reserve_in_books else int(user_reserve_bytes())
    hard_alloc = max(0, int(avail_alloc) - (NEAR_OOM_MIB * MIB + oom + extra))
    hard_ledger = None if hr_bytes is None else int(hr_bytes) - oom
    return hard_alloc, hard_ledger


def _arena_soft_bytes(left_bytes: int, hard_left_bytes: int) -> int:
    """What a pass's prompt arena may take below the plan line (the line is a target, a short need beside free VRAM goes on; device 23.12.: refused for
    25, 72 and 87 MiB beside a free GiB, the pass then read its prefix the slow way). Half of the corridor above the near-OOM line -- the other half stays for what nobody
    booked -- and never past the pass's hard budget (``hard_left_bytes`` = what that budget leaves beside the pass: near-OOM line, OOM step and user reserve are inside).
    ``FLLIPER_FORMHP_SOFT_LINE=0``: nothing -- the gigabyte stays free beside a running pass, for the arena as for the pass itself."""
    if not soft_line_on():
        return 0
    half = (plan_line_mib() - NEAR_OOM_MIB) * MIB // 2
    return max(0, min(half, int(hard_left_bytes) - int(left_bytes)))


def hard_budget_bytes(avail_alloc: int, reserve_in_books: bool, hr_bytes: Optional[int]) -> int:
    """The HARD budget fit_rows may widen to (formhp-vramnext-1111): the tighter of the two limits from :func:`_hard_budget_parts`, never below 0.
    The allocator side alone when no ledger answers; never the bare ``avail - near-OOM``, so the user reserve and the OOM step cannot be undercut."""
    hard_alloc, hard_ledger = _hard_budget_parts(avail_alloc, reserve_in_books, hr_bytes)
    if hard_ledger is None:
        return max(0, hard_alloc)
    return max(0, min(hard_alloc, hard_ledger))
# OOM step (OOM strategy): formb146 c56301739 died, torch OOM on the 5090 (88 MiB, 7 MiB
# free) in the eager forward right after a give-back that kept 1040 MiB (lend_keep_bytes); the pre-lend avail was a decode-time
# figure and does not cover the prefill forward's transient. Raised in 256-MiB steps, one boot under load per step, only here.
# formhp-lendpeak-1028: the cause (a give-back inside a pass priced the chunked rest, not the decided width) is fixed in room();
# the step goes back down by its one 256-MiB step to 0 (OOM strategy: lower again once the cause is gone); the env raises it
LEND_KEEP_OOM_STEP_MIB = int(os.environ.get("FLLIPER_FORMHP_LEND_KEEP_OOM_STEP_MIB", "0"))


def _ledger_room(held_bytes: int) -> None:
    """formhp-vramledger-1029: the chunk room's lent bytes (expert rows given to prefill, held between chunks / lingering) are a
    LENT booking of the host card's ledger -- free VRAM the room holds is named, never "brach" (formb192 free-vram-5090)."""
    try:
        from flliper.srt import formhp_vram_ledger as _fvl

        _fvl.hold("chunk room lent (held)", max(0, int(held_bytes)) / MIB, lent=True)
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    try:  # formhp-vramhaus-1108: what the room really holds is the household's ROOM owner (a measurement, never blocks)
        from flliper.srt import formhp_vram_haus as _vh

        _h = _vh.get(0)
        if _h is not None:
            _h.room_landed(max(0, int(held_bytes)) / MIB)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _pf2b_extra_running() -> bool:
    """pf5l3g-1114: is a PF2b episode's host extra standing? A plain read (``host_extra_mib``), NOT an ask's read: the counted one (``_pf2b_host_extra``) opens the episode's region."""
    try:
        from flliper.srt import formhp_pf2b_book as _pb

        return float(_pb.host_extra_mib()) > 0.0
    except Exception:  # noqa: BLE001
        return False


def _pf2b_host_extra() -> int:
    """formhp-pf2b-runner-1108 S1j: a running PF2b episode's extra demand on the 5090 (rows for the moved experts, hand-off inboxes, KV /
    state landing) -- part of THIS pass's need, asked of the household with it (never a second pass_start); 0 outside an episode."""
    try:
        from flliper.srt import formhp_pf2b_book as _pb

        return int(_pb.host_extra_bytes())
    except Exception:  # noqa: BLE001 -- no PF2b module: nothing extra
        return 0


_PF2B_FLOOR_SAID: Dict[str, Any] = {"ep": None}


def _pf2b_episode_floor(today: int, rows: int) -> int:
    """formhp-pf2b-epfloor-1125 (186): ``today`` (today's ask of this pass), raised to the layer-bound episode's peak while the gate has an
    episode open for this request and it is not READY yet (formhp_pf2b_hostroom.episode_floor_bytes: the only room decision that lends is
    the request's first). Said once per episode. No open episode / no measure / an error: ``today``."""
    try:
        gate_ep = PF2B_HAUS_EP.get("ep") or LONGREST_EP.get("pf2b")
        if gate_ep is None:
            return int(today)
        from flliper.srt import formhp_pf2b_hostroom as _hr
        from flliper.srt import formhp_pf2b_lbswap as _lbs

        floor = int(_hr.episode_floor_bytes(float(_lbs.host_stream_mib())))
        if floor <= int(today):
            return int(today)
        if _PF2B_FLOOR_SAID["ep"] is not gate_ep:
            _PF2B_FLOOR_SAID["ep"] = gate_ep
            logger.info("FORMHP-PF2B-HOSTROOM EPISODE-FLOOR: the request's room is asked at %d MiB instead of today's %d MiB (%d rows) -- the "
                        "layer-bound episode's peak: a wide call + the stream block + the region + what today's first pass leaves (block %s; "
                        "FLLIPER_FORMHP_PF2B_PHYS_ROOM=0 = today's ask; formhp-pf2b-epfloor-1125)", floor // MIB, int(today) // MIB, int(rows),
                        _hr.line_text())
        return floor
    except Exception:  # noqa: BLE001 -- unknown: today's ask
        return int(today)


def _pf2b_prep_cap() -> int:
    """formhp-pf2b-preproom-1125 (222a): bytes the 5090's room may stand at after THIS ask of today's path while a layer-bound attempt is being prepared
    (formhp_pf2b_hostroom.expected_room_bytes: the boot's last episode's sized need); 0 = no cap (no attempt in preparation, a READY episode -- (219)'s
    case --, no episode of this boot yet, PF2b not loaded, the switch off)."""
    try:
        import sys as _sys

        hr = _sys.modules.get("flliper.srt.formhp_pf2b_hostroom")
        ex = _sys.modules.get("flliper.srt.formhp_pf2b_exec")
        if hr is None or ex is None or int(hr.live_width()) > 0 or not ex.attempt_in_prep():
            return 0
        return max(0, int(hr.expected_room_bytes()))
    except Exception:  # noqa: BLE001 -- unknown: no cap, as before
        return 0


def _pf2b_covered() -> int:
    """formhp-pf2b-roomkeep-1125 (219): bytes of this ask's need that the READY layer-bound episode already holds (formhp_pf2b_hostroom.covered_bytes); 0 = none."""
    try:
        from flliper.srt import formhp_pf2b_hostroom as _hr

        return max(0, int(_hr.covered_bytes()))
    except Exception:  # noqa: BLE001 -- unknown: the whole need is asked, as before
        return 0


def _pf2b_extra_done() -> int:
    """formhp-pf2b-physroom-1125 (181): bytes of the READY episode's host extra that are allocated already (formhp_pf2b_hostroom); 0 = none / no module."""
    try:
        from flliper.srt import formhp_pf2b_hostroom as _hr

        return max(0, int(_hr.extra_allocated()))
    except Exception:  # noqa: BLE001 -- unknown: the whole extra is asked, as before
        return 0


#: formhp-pf2b-stagepass-nolearn-1202 (475): a pass decided while a layer-bound PF2b episode is READY is the 5090's BLOCK of a stage pass (its own
#: layers, many pieces wide) -- it is kept OUT of the sample, the floor and the demand hull, like a virtual window (formhp-layerpf2-1031: "its
#: per-row peak is lower by construction and would under-price every ordinary chunk after it"). Default ON; 0 = learned as before.
#: Device (Z1E96 5e9f29858e, 02.12.): the episode's last stage pass ("Prefill batch, #new-seq: 1, #new-token: 245760") became the
#: sample -- "CHUNK-FIT rows=16384 cap=16384 need=427 MiB ... source=measured 6800 MiB at 245760 rows" -- while a second request (9610 tokens, an
#: image) that had waited at the episode's gate was seated with the episode's 47-row tail ("rest for the sum: 9657 rows", "batch_reqs=2"). The
#: hand-back kept the pending pass's price in front of the give-back as it must -- at 427 MiB: "host expert slots give 286 MiB (was 12552)",
#: then "torch.OutOfMemoryError ... Tried to allocate 190.00 MiB ... 102.56 MiB is free", "VRAMLEDGER OOM ... open scopes={chunk room lent
#: (held) 286, prefill chunk (FORMHP-CHUNK-FIT need) 427}", the scheduler's exception, every rank down. The sample rule takes any pass with MORE
#: rows and a larger peak; a boot whose first large prefill is a PF2b episode has nothing larger in front of it.
STAGE_PASS_NO_LEARN_ENV = "FLLIPER_FORMHP_PF2B_STAGE_PASS_NO_LEARN"
STAGE_PASS_STATS: Dict[str, int] = {"kept_out": 0}


def stage_pass_no_learn_on() -> bool:
    return str(os.environ.get(STAGE_PASS_NO_LEARN_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


#: FORMHP-PD: passes kept out because their prompt was computed another way (:meth:`ChunkFit._keep_out`)
OTHER_PASS_STATS: Dict[str, int] = {"kept_out": 0}


def _other_passes() -> int:
    """How often a pass so far was one of a prompt that DeepSeek-V4.1 computes in wide pieces or through all cards (``deepseek_v41_pd.OTHER_PASSES``); 0 for every model without that. Never raises."""
    m = sys.modules.get("flliper.srt.models.deepseek_v41_pd")
    try:
        return 0 if m is None else int(m.OTHER_PASSES["n"])
    except Exception:  # noqa: BLE001 -- a stand-in without it: every pass is one of its own rows
        return 0


def _stage_pass_now() -> bool:
    """(475) A layer-bound PF2b episode is READY now: the pass a decision launches is the 5090's block of a stage pass (one dict read). Never raises."""
    try:
        from flliper.srt import formhp_pf2b_hostroom as _hr

        return int(_hr.live_width()) > 0
    except Exception:  # noqa: BLE001 -- no module: today's pass
        return False


def _pf2b_host_room(rows: int) -> Optional[Tuple[int, int]]:
    """formhp-pf2b-hostroom-1122: (bytes, rows priced) of the 5090's block while a layer-bound PF2b episode is READY and measured, else None (one dict read)."""
    try:
        from flliper.srt import formhp_pf2b_hostroom as _hr

        if _hr.live_width() <= 0:
            return None
        if not _pf2b_extra_running():
            # the second, independent condition: the episode's BOOKING stands (formhp_pf2b_book: its host extra, > 0 from the booking to its end -- layer-bound at
            # least the form-stream block). A sizing left standing without a booking is ended here, named: today's prefill is never asked at a block's need.
            _hr.force_end("no PF2b booking stands (host extra 0) at a chunk-room ask")
            return None
        return _hr.need_bytes(int(rows))
    except Exception:  # noqa: BLE001 -- no module: today's price
        return None


def _pf2b_host_room_said(need: int, rows: int, extra: int, fit: Any) -> None:
    """The sized ask beside what it would have been (formhp_pf2b_hostroom's ASK / END lines) -- an instrument, never the decision."""
    try:
        from flliper.srt import formhp_pf2b_hostroom as _hr

        today = max(0, int(_effective_raw(int(rows), fit.sample, plan_need_bytes, fit.demand_mib_per_row, ring_bytes, fit.demand_fit()))) \
            + int(_kv_staging(int(rows))) + int(extra)
        _hr.note_ask(int(need), int(today), int(extra))
    except Exception:  # noqa: BLE001
        pass


def _pf2b_room_reshape(held: int, extra: int = 0) -> Optional[int]:
    """formhp-pf2b-hostroom-1122 (52c): the room (bytes) a READY, measured layer-bound PF2b episode's 5090 block needs, while the standing room ``held`` is
    still above it and the episode's reshape has tries left; None = no reshape (one dict read outside an episode)."""
    try:
        from flliper.srt import formhp_pf2b_hostroom as _hr

        if _hr.live_width() <= 0 or not _pf2b_extra_running():
            return None
        return _hr.reshape_want(int(held), int(extra), int(ROOM_MIN_STEP_MIB * MIB))
    except Exception:  # noqa: BLE001 -- no module: no reshape
        return None


def _pf2b_pool_release() -> None:
    """The kept pass pool goes before the episode's reshape (formhp_pfpool.release: never during a pass; the next block cuts its own) -- named with the bytes."""
    try:
        from flliper.srt import formhp_pf2b_hostroom as _hr
        from flliper.srt import formhp_pfpool as _pp

        _hr.note_pool_release(int(_pp.release("pf2b-episode")))
    except Exception as _e:  # noqa: BLE001 -- the pool stays: the alias then returns what no live block holds
        _named_swallow("pf2b episode pool release", _e, "the kept pass pool stays")


_PF2B_STAYS_SAID: Dict[str, Any] = {"key": None}
#: formhp-pf2b-roomplan-1129 (330): the room of a READY layer-bound episode is sized at the card's PLAN line (1 GiB free), not at the hard
#: line (default on; 0 = the hard line, as before). Read at every room decision (the runtime switch file).
PF2B_ROOM_PLAN_LINE_ENV = "FLLIPER_FORMHP_PF2B_ROOM_PLAN_LINE"


def pf2b_room_plan_line_on() -> bool:
    return str(os.environ.get(PF2B_ROOM_PLAN_LINE_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _pf2b_room_line(snap: Any) -> Tuple[int, str]:
    """(330) -> (bytes, name) of the line a READY episode's room is sized at: the household's plan line where its snapshot carries one
    above the hard line and the switch is on, else the hard line (the form of (232)).

    The room decision is a PLAN decision -- how many expert slots the 5090 lends before a stage pass.
    The 400 MiB are the runtime's hard line. (232) sized it at the hard line with a need that is what the widest
    block of the boot TOOK, no margin: Z1D90 (3fdcde4214), chain g25w (5090 30 | v100b 1 | 3080a 7 | v100a 3 | 3080b 7), 29.11.,
    the boot's first request of 206k tokens: "host expert slots stay at 6912 MiB in the READY PF2b episode 6 ... the block's
    measured need 5080 MiB fits driver-free 5553 + kept pass pool 0 - floor 400 MiB" -- 73 MiB to spare by a measure learned on 125k
    requests ("outside 190"); that pass took "outside 726" "driver-free 67", "VRAMLEDGER NEAR-OOM ... CUDA free at the peak 47
    MiB < 400 (hard line) booked=33116 used=32560" (the first boot of that cut: 165 MiB; the cut keeps the dense weights of
    four more layers on the 5090, "DENSEFREE ... released=2334MiB" against 2854). In the cut 26 | 1 | 9 | 3 | 9 the same decision left
    49-305 MiB above the hard line in 11 of 14 episodes of one boot ("need 6238 ... driver-free + pool 6687-6943"); they ran at
    free_at_peak 800-1050 because the measure is the boot's WORST block. At the plan line the lack is one slot level (768 MiB) more."""
    hard = int(float(getattr(snap, "hard_floor_mib", NEAR_OOM_MIB) or NEAR_OOM_MIB) * MIB)
    if pf2b_room_plan_line_on():
        try:
            pl = getattr(snap, "plan_line_mib", None)
            if pl is not None and int(float(pl) * MIB) > hard:
                return int(float(pl) * MIB), "plan line"
        except (TypeError, ValueError):
            pass
    return hard, "floor"


def _pf2b_room_target(hh: Any, held: int, want: int, k: int = 0, slot: int = 0) -> Optional[int]:
    """formhp-pf2b-nowiden-1125 (232) / (232c): the room a READY layer-bound episode's stage pass gets -- ``held`` while its block fits the
    card as it stands, else ``held`` + the block's physical lack in whole slots (never above the ask's ``want``); never the room of the
    width the chunk fit wishes (a stage pass is the episode's pieces of whole blocks; the evidence is in
    formhp_pf2b_hostroom.block_fits). None = no such episode, the switch off, nothing measured, the driver's free bytes unknown: the room
    is decided as before (an episode is never refused for room -- a lack always grows it)."""
    try:
        from flliper.srt import formhp_pf2b_hostroom as _hr

        if not _hr.no_widen_on() or int(_hr.live_width()) <= 0:
            return None
        snap = hh.snapshot() if callable(getattr(hh, "snapshot", None)) else getattr(hh, "snapshot", None)
        live = getattr(snap, "live_free_mib", None)
        if live is None or float(live) < 0.0:
            _hr.NO_WIDEN_STATS["unknown"] += 1
            return None
        kept = 0
        try:
            from flliper.srt import formhp_pfpool as _pp

            kept = max(0, int(_pp.kept_bytes()))
        except Exception:  # noqa: BLE001 -- no pool module state: the driver's free bytes alone
            kept = 0
        floor, line_name = _pf2b_room_line(snap)      # (330) the plan line: the room is a plan decision
        free = int(float(live) * MIB) + kept
        v = _hr.block_room(int(held), free, floor, int(slot))
        if v is None:
            return None
        room, need = v
        room = min(int(room), max(int(held), int(want)))
        fits = room <= int(held)
        key = (int(_hr._LIVE["episode"]), bool(fits), int(held) >> 20)
        say = _PF2B_STAYS_SAID["key"] != key
        _PF2B_STAYS_SAID["key"] = key
        if not fits:
            _hr.NO_WIDEN_STATS["grew"] += 1
            if say:
                logger.info("FORMHP-CHUNK-ROOM PF2b episode=%d: the block does NOT fit the card as it stands (its measured need %d MiB > driver-free "
                            "%.0f + kept pass pool %d - %s %d MiB): the room grows by that lack in whole slots, %d -> %d MiB (the ask wished %d "
                            "MiB; formhp-pf2b-nowiden-1125)", key[0], need // MIB, float(live), kept // MIB, line_name, floor // MIB,
                            int(held) // MIB, room // MIB, int(want) // MIB)
            return int(room)
        _hr.NO_WIDEN_STATS["stayed"] += 1
        if say:
            logger.info("FORMHP-CHUNK-ROOM host expert slots stay at %d MiB in the READY PF2b episode %d (the ask wished %d MiB): a stage pass is the "
                        "episode's pieces of whole blocks, the room does not widen it -- the block's measured need %d MiB fits driver-free %.0f + "
                        "kept pass pool %d - %s %d MiB; no expert leaves the 5090 for it; slots/layer=%d (%s=0 = the room grows for the wished "
                        "width; formhp-pf2b-nowiden-1125)", int(held) // MIB, key[0], int(want) // MIB, need // MIB, float(live), kept // MIB,
                        line_name, floor // MIB, int(k), _hr.NO_WIDEN_ENV)
        return int(held)
    except Exception as exc:  # noqa: BLE001 -- unknown: the room is decided as before
        _named_swallow("pf2b no-widen", exc, "the room is decided as before")
        return None


def _pf2b_room_stays(hh: Any, held: int, want: int, k: int = 0) -> bool:
    """(232) True = the READY episode's block fits and the room stays (see :func:`_pf2b_room_target`)."""
    t = _pf2b_room_target(hh, int(held), int(want), int(k))
    return t is not None and int(t) <= int(held)


def _pf2b_note_grant(need_bytes: int, grant: Any) -> None:
    """formhp-pf2b-end2-1109 A12.8 B3: the grant of a household ask that CARRIED a running episode's extra -- O(1); the host's episode region opens
    only after such an ask covered its need (formhp_pf2b_book.note_extra_grant / extra_granted). Nothing outside an episode."""
    try:
        from flliper.srt import formhp_pf2b_book as _pb

        if _pb.host_extra_mib() > 0.0:
            _pb.note_extra_grant(int(need_bytes) / MIB, grant)
    except Exception:  # noqa: BLE001 -- an instrument of the PF2b region; the ask itself is unaffected
        pass


#: formhp-pf2b-runner-1108: the PF2b episode in household mode (LONGREST is off there) -- begun at a long rest, ended when the prefill is done
PF2B_HAUS_EP: Dict[str, Any] = {"ep": None}


def _pf2b_haus_episode(rest: int, done: bool) -> None:
    """Household mode's PF2b episode hook (scheduler thread, at the room decision -- an event): inactive gate -> one dict read."""
    try:
        from flliper.srt import formhp_pf2b_gate as _pf2bg

        _pf2bx = __import__("sys").modules.get("flliper.srt.formhp_pf2b_exec")   # PF2b regions per episode: a closing episode retries its END
        if _pf2bx is not None:
            _pf2bx.tick()

        if done:
            if PF2B_HAUS_EP["ep"] is not None:
                _pf2bg.episode_end(PF2B_HAUS_EP["ep"])
                PF2B_HAUS_EP["ep"] = None
            return
        if PF2B_HAUS_EP["ep"] is None and int(rest) >= longrest_min_rows() and not _pf2bg.below_pending_floor(int(rest)):   # (429) 100k PENDING tokens
            PF2B_HAUS_EP["ep"] = _pf2bg.episode_begin(int(rest))
        elif PF2B_HAUS_EP["ep"] is not None:
            if (not _pf2bg.roundpath_noop_on()) or _pf2bg.rows_late_pending(PF2B_HAUS_EP["ep"]):   # z1-basis17-1114: nothing to book = no call on the per-round path
                _pf2bg.rows_book_late(PF2B_HAUS_EP["ep"])   # pf5l3e-1113: the first room decision after a stages plan is published books the rows (before the lend of THIS decision)
    except Exception as exc:  # noqa: BLE001 -- the stage gate never breaks a decision
        _named_swallow("pf2b gate (household)", exc, "today's path")


def _haus() -> Optional[Any]:
    """formhp-vramhaus-1108: the host card's VRAM household -- armed on first use with the ledger's NVML
    total, the plan line of this module (the household's "frei" on the host is CHUNK-FIT's measured avail, which already leaves the user
    reserve and the booked side transients out: plan line = ``plan_line_mib()``, hard floor = near-OOM 400 + the card's OOM step) --, or None:
    switch FLLIPER_FORMHP_VRAMHAUS=0 -> the old deciders. Never raises."""
    try:
        from flliper.srt import formhp_vram_haus as _vh

        if not _vh.enabled():
            return None
        h = _vh._CARDS.get(0)
        if h is None:
            total = 0.0
            try:
                from flliper.srt import formhp_vram_ledger as _fvl

                led = _fvl.current()
                if led is not None:
                    total = float(led.nvml_total_mib)
            except Exception:  # noqa: BLE001 -- no ledger: the total is only named
                pass
            h = _vh.arm(0, total, plan_line_mib=float(plan_line_mib()), hard_floor_mib=float(NEAR_OOM_MIB + lend_keep_oom_step_mib()))
        return h
    except Exception:  # noqa: BLE001 -- the old path
        return None


def lend_keep_oom_step_mib() -> int:
    """formhp-vramledger-1029: the host card's OOM step -- the VRAM ledger's (raised by the OOM observer, lowered after clean
    boots, per card) when armed, else FLLIPER_FORMHP_LEND_KEEP_OOM_STEP_MIB; the larger of both (a hand-set step is a floor)."""
    try:
        from flliper.srt import formhp_vram_ledger as _fvl

        return max(int(LEND_KEEP_OOM_STEP_MIB), int(_fvl.oom_step_mib(0)))
    except Exception:  # noqa: BLE001
        return int(LEND_KEEP_OOM_STEP_MIB)


def general_cache_bytes(torch_mod: Any, device: Any = None) -> int:
    """formhp-vramnext-1111 (review A 1.3): the GENERAL allocator cache a prefill can actually take -- the whole reserved-less-allocated cache
    WITHOUT the graph-private share (formhp-handback-1027: those blocks no eager allocation of the chunk can take) and WITHOUT the kept free bytes
    of the held pass pools (formhp-pfpool-fix-1030 DOUBLE COUNT: they are neither general cache nor graph-private; the pools credit their own pass).
    This is exactly the figure ``ChunkFit.decide`` counts its avail from; the cold ring's room reading uses the same helper, so both read one rule."""
    try:
        from flliper.srt import formhp_side_mem as _sm

        raw = _sm.raw_counters(torch_mod) if device is None else None   # qwen-1224: one read for both figures (0.02 instead of 0.24 ms, asked by every booking)
        if raw is not None:
            cache = int(raw["reserved_bytes"]["all"]["current"]) - int(raw["allocated_bytes"]["all"]["current"])
        else:
            cache = int(torch_mod.cuda.memory_reserved(device) if device is not None else torch_mod.cuda.memory_reserved()) \
                - int(torch_mod.cuda.memory_allocated(device) if device is not None else torch_mod.cuda.memory_allocated())
    except Exception:  # noqa: BLE001 -- unreadable cache: count 0, never a phantom
        cache = 0
    priv = min(max(0, cache), int(graph_private_free_bytes()))
    kept = 0
    try:
        from flliper.srt import formhp_pfpool as _pp

        if _pp.on():
            kept = int(_pp.kept_free_bytes())
    except Exception:  # noqa: BLE001 -- no pool module: nothing kept
        kept = 0
    return max(0, cache - priv - kept)


def pool_book_bytes(torch_mod: Any, general: Optional[int] = None, device: Any = None) -> int:
    """The share of the GENERAL cache that the kept pass pools have booked (``ChunkFit.decide``: ``pool_book = min(max(0, cache - priv - kept),
    formhp_pfpool.pinned_general_bytes(torch))`` -- pinned segments a pass of another stream holds). formhp-vramnext-1111 (Auflage 2): the cold ring
    may not take these bytes either; one formula for both readers, decide's figures unchanged."""
    try:
        from flliper.srt import formhp_pfpool as _pp

        pinned = int(_pp.pinned_general_bytes(torch_mod))
    except Exception:  # noqa: BLE001 -- no pool module: nothing pinned
        pinned = 0
    if general is None:
        general = general_cache_bytes(torch_mod, device)
    return max(0, min(max(0, int(general)), pinned))
# formb42: a 44-row forward's peak (925 MiB, mostly the allocator cache already held) was booked "at 4928 rows" (the rows
# DECIDED, not run) -> need(16384) = 1756 MiB -> 16k chunks, the size that OOM'd formb29/30/32. A sample is taken only
# from a prefill forward that really ran this many rows; below it the fixed part dominates and scaling it up would
# shrink every chunk (the formb40 class).
MIN_SAMPLE_ROWS = 1024
SAMPLE_KEEP_FRAC = 0.75
# formb55: the reserved-peak measure reads the held cache (~5.9 GB) whatever the chunk, so the chunk crept 5504 -> 4928 -> 4352
# -> 4032 -> 3392 (each step inside SAMPLE_KEEP_FRAC). A chunk that RAN with this much room fits again with as much room: the
# largest such chunk is a floor while the room has not shrunk by more than GOOD_SLACK_MIB.
GOOD_SLACK_MIB = 256
# formb45: a 93k prompt ran in 64-row chunks (5090 free 147 MiB beside 5 decoding requests' KV) at 160 tok/s. Experts are
# elastic VRAM: a long prefill takes room from the host expert slots (formhp_kv_elastic.set_transient),
# at most this share of the expert arena, and gives it back when no long prefill is left.
ROOM_MIN_ROWS = 1024
#: formhp-image-phase-1129 (389): how often ``ChunkFit.lend_extern`` asks the arena for the same room while each call still lands more
EXTERN_LEND_TRIES = 6
ROOM_MAX_ARENA_FRAC = 0.25
ROOM_RETRY_S = 30.0
ROOM_MIN_STEP_MIB = 256
#: formhp-exl3-1121 (place 7): the tail of the arena's refusals of a give-back whose rows stay owed (kv_elastic: "alias busy" / "the driver-room floor") --
#: a refused give-back of a room no prefill wants leaves an OWED rest, not a room in use
ROOM_OWED_REFUSAL = "the rows stay owed"
# formhp-absturz-1027: a give-back that does not fit the card's driver-free VRAM now waits this long (not ROOM_RETRY_S: the
# room is owed back to the decode, formb59) -- the idle path asks every round, and every ask costs a device sync
ROOM_WAIT_RETRY_S = 2.0
#: formhp-overbook-1107 EMERGENCY BRAKE (not the mechanism): a decided width still pending after this long without a launch, a refusal event or a non-extend
#: iteration is dropped by ``_pending_decision_rows`` with its own FORMHP-GIVEBACK-PASS BRAKE line (the events -- ``release_refused`` at the admission's
#: refusal, ``clear_pending`` at a non-extend iteration, ``note_forward`` at the launch -- end it long before; the brake exists to name an event that was missed)
PENDING_BRAKE_S = 2.0
#: formhp-ackroom-1028 OWED STEP: an OWED rest (no prefill wants the room any more) repays below the swap staging's floor
#: (``lend_keep_floor_bytes``, formhp-stageroom-1028) down to the physical line (near-OOM + user reserve + OOM step) in steps of
#: at most this many MiB, one per ROOM_WAIT_RETRY_S, and only while no swap job is in flight (its staging keeps the floor).
#: 0 = the floor holds every owed rest as before. formb155 c771eb0a5: 620-1032 MiB stayed lent for 135 s at
#: "card free 1297 MiB - keep 1408" -- the floor stood above the pre-lend card ("keep lowered 1944 -> 1408 MiB = the pre-lend
#: avail 1158 MiB - general cache 852")
try:
    ROOM_OWED_STEP_MIB = max(0, int(float(os.environ.get("FLLIPER_FORMHP_ROOM_OWED_STEP_MIB", "256"))))
except (TypeError, ValueError):
    ROOM_OWED_STEP_MIB = 256
#: formhp-roomgate-1028: at most one FORMHP-ROOM-PAIR line per this many seconds (the count rides in it)
PAIR_LINE_EVERY_S = 10.0
# formhp-prefill-1027 SMALL-CHUNK NEED (formb66 _205714: 103 chunks of 64 rows = 177.6 s of 357.9 s of prefill wall; formb69
# _215104 "CHUNK-FIT rows=64 ... need=2407 MiB avail=2747 MiB ... measured 3496 MiB at 6272 rows" for a 2407-row
# request): the measured need is the reserved peak above the allocations at the decision, i.e. it CONTAINS the allocator cache
# held at that moment -- which ``avail`` (free + cache) counts as well -- and ``need_bytes`` scales that sum by the plan's shape,
# whose parts are flat below 4096 rows (prefill growth, allocator-cache post, ring). A 64-row chunk was priced at 2407 MiB, so
# below ~3 GB of room NOTHING fit and every prefill crawled in 64-row passes (~350 ms each, 183 tok/s). What a small chunk really
# adds is its tensor demand: PDFLIP-VRAM-PEAK formb66 656 MiB for 1688 rows (0.39 MiB/row), formb-19:27
# 2237 MiB for 7424 rows (0.30 MiB/row). Up to SMALL_MAX_ROWS the need is therefore also priced as that demand -- the larger of
# the measured per-row allocation growth and SMALL_FLOOR_MIB_PER_ROW, times SMALL_SLACK for the allocator's block rounding, plus
# SMALL_FIXED_MIB and the whole stream-all ring of that chunk (it is allocated in the round, freed into the cache after it) --
# and the smaller of the two prices decides. Above SMALL_MAX_ROWS (the 16k-chunk OOM class of formb29/30/32/54) only the
# measured/plan need counts, unchanged.
SMALL_MAX_ROWS = 4096
SMALL_FLOOR_MIB_PER_ROW = 0.40
SMALL_SLACK = 1.25
SMALL_FIXED_MIB = 256.0


def small_floor_mib_per_row() -> float:
    """nemochonk-1219 (p8): the per-row floor of the small-chunk price for THIS boot's model. ``SMALL_FLOOR_MIB_PER_ROW`` (0.40) is the Qwen Form B
    boots' value (their passes measure 0.56-0.57 MiB/row tensor demand, the floor never bound there); a boot whose model plan profile names its
    own (``formhp_plan.model_profile()``, key ``small_floor_mib_per_row``, set by the boot plan before anything is priced) reads that. Mistral
    Large 5: the tensor demand measures 0.22-0.26 MiB/row ("FEATURE-EFFECT name=chunk-probe ... p50=0.22 p90=0.26", "LAYERPF ... basis=
    tensors-until-measured (0.25 MiB/row"), so every price of a small chunk stood on the floor -- "small=3120 MiB (demand 0.40 MiB/row x 1.25 + 256 +
    ring 816 ...)" for the 4096-row first chunk of a long prefill under the K/V ladder (20.12., launcher_boot_ncl11.D.log) whose pass then
    measured "source=measured 2596 MiB at 4081 rows" WITH the cold stream; the chunk room is sized by that first price and stays for the whole series
    (the kept pass pool lives in the lent rows). No profile / no such key / an unusable value: the constant, as before. The MEASURED small-pass line
    (``SMALL_MEASURED``, after SMALL_MEASURED_MIN passes) and the boot's sample replace the floor's price as before."""
    try:
        from flliper.srt import formhp_plan as _fp

        prof = getattr(_fp, "model_profile", None)
        v = float((prof() if callable(prof) else {}).get("small_floor_mib_per_row") or 0.0)
        if v > 0.0:
            return v
    except Exception:  # noqa: BLE001 -- no profile: the constant
        pass
    return SMALL_FLOOR_MIB_PER_ROW
# formhp-demandfit-1027 DEMAND HULL (back to the f8e2ad38e6 prefill, 16320-row chunks at 5813-6096 tok/s).
# Above SMALL_MAX_ROWS the need was the reserved peak above the allocations at the decision, scaled -- it CONTAINS the
# allocator cache held then, which ``avail`` counts as well: formb84 (7b5337f398) "rows=8768 ... need=5635 MiB" for a
# chunk whose real transient was 2276 MiB (PDFLIP-VRAM-PEAK), so 62927 pending tokens ran in 6656-row chunks; formb86
# (c0dc803df5) sat at exactly 4096 rows (small price 4339 MiB, above it 6602 MiB). The real transients of a boot lie on
# a line (formb84 3023:1182 ... 8768:2276 MiB; f8e2 16320:3917): every measured prefill forward >= MIN_SAMPLE_ROWS adds its
# allocation growth (peak allocated over the decision's watch - allocated at the decision); the upper hull a + b rows (least-
# squares slope, intercept raised over every point) priced like the small chunk (SMALL_SLACK x hull + SMALL_FIXED_MIB + ring)
# decides up to DEMAND_EXTRAPOLATE x the largest measured chunk -- the width grows stepwise (measured -> at most twice that),
# beyond it the old measured/plan need holds. The near-OOM line stays hard.
DEMAND_POINTS = 24
DEMAND_EXTRAPOLATE = 2
DEMAND_MIN_SLOPE_MIB_PER_ROW = 0.10


def demand_hull(points) -> Optional[Tuple[float, float, int]]:
    """(a MiB, b MiB per row, max rows it may price) of measured (rows, growth MiB) points, or None with fewer than two
    distinct sizes >= MIN_SAMPLE_ROWS. ``b`` = least-squares slope (at least DEMAND_MIN_SLOPE_MIB_PER_ROW); ``a`` raised so the
    line lies on or above every point (an upper hull: the price never undercuts a chunk this boot ran)."""
    pts = [(float(r), float(g)) for r, g in points if int(r) >= MIN_SAMPLE_ROWS and float(g) > 0]
    if len({int(r) for r, _g in pts}) < 2:
        return None
    n = len(pts)
    rm = sum(r for r, _g in pts) / n
    gm = sum(g for _r, g in pts) / n
    var = sum((r - rm) ** 2 for r, _g in pts)
    b = sum((r - rm) * (g - gm) for r, g in pts) / var if var > 0 else 0.0
    b = max(DEMAND_MIN_SLOPE_MIB_PER_ROW, b)
    a = max(0.0, max(g - b * r for r, g in pts))
    return a, b, int(DEMAND_EXTRAPOLATE * max(int(r) for r, _g in pts))


def graph_private_free_bytes() -> int:
    """formhp-oomab2-1027: the free bytes inside the CUDA-graph / tag private pools at the last PDFLIP-GRAPH-POOL record
    (``graph_pool_ledger.last_private_free_bytes``; the record runs ``memory_snapshot()`` post-capture and at every high-water,
    so this costs nothing here). 0 when no record exists yet.

    formhp-pfpool-fix-1030 DOUBLE COUNT: WITHOUT the kept prefill pass pools (``last_graph_private_free_bytes``). Their free bytes
    are what the next pass of the lend re-uses (:func:`decide` counts them live, inside ``cache``); subtracted here they were never
    avail (release boot c62f1add8: "avail=4000 MiB (free 1413 + cache 10232 - graph-private 7288)" with ~6.3 GiB of it
    free in the kept pools, the graph pools' own 962 MiB before the lend)."""
    try:
        from flliper.srt.planner import graph_pool_ledger as gpl

        if gpl.last_private_free_or_none() is None and _switch("FLLIPER_FORMHP_CHUNK_FIT_LIVE_GRAPH_PRIVATE"):
            _live_graph_private_record(gpl)
        rec = max(0, int(gpl.last_graph_private_free_bytes()))
    except Exception:  # noqa: BLE001
        rec = 0
    return max(rec, live_graph_private_free_bytes())


#: formhp-om1-1113: a live graph / tag census this young stands for the pools' free bytes now (two census periods)
LIVE_GRAPH_PRIVATE_MAX_AGE_S = 10.0


#: how often :func:`graph_private_refresh` put the figure right, by how many MiB in all
GRAPH_FRESH = {"n": 0, "mib": 0}


def graph_private_refresh(torch: Any) -> bool:
    """ds41-1227: is what :func:`graph_private_free_bytes` says still there? In front of a decision, and once more behind a trim in it.

    The figure is the larger of two readings, the last PDFLIP-GRAPH-POOL record and the last census of the streams, each as old as the segment list it was counted from. What went back to the driver since stands in
    them all the same: a pass pool nobody keeps any more, dropped with 3 000 MiB free, was taken off the next prompt's room as the graph pools' (start 43, 27.12.: a prompt of 11 970 tokens in three pieces instead of
    two), and 650 MiB of another one were taken off for 25 pieces, because no pass came high enough for a new record (100 962 tokens in pieces of 3 940 rows). While nothing has gone back since, nothing is read.
    A reading that has outlived such a return gives way to one that has not; when neither has stayed, the list is read now (3 to 5 ms). -> True = the figure is another one now. Never raises."""
    try:
        from flliper.srt import formhp_side_mem as sm
        from flliper.srt.planner import graph_pool_ledger as gpl

        now, last = sm.returned_bytes(torch), gpl._LAST_PRIVATE_FREE
        if now is None:
            return False
        was, c = graph_private_free_bytes(), STREAMS.get("last")
        census, rec = live_graph_private_free_bytes(), max(0, int(gpl.last_graph_private_free_bytes()))
        rec_now, census_now = last.get("returned") in (None, now), census <= 0 or c.get("returned") in (None, now)      # (None = nobody knows how old it is: it stands, as before)
        if was <= 0 or (rec_now if rec >= census else census_now):
            return False                                          # the larger one, which counts, is of now
        if rec >= census > 0 and census_now:
            last.update(bytes=census, excluded=0, graph_split=int(c.get("graph_split", 0) or 0), returned=now)
        elif census > rec and rec_now and last.get("bytes") is not None:
            c.update(graph_free=rec, returned=now)
        else:
            _live_graph_private_record(gpl)
            if last.get("returned") != now:                       # (unreadable: as it was)
                return False
            if census > 0 and not census_now:
                c.update(graph_free=int(gpl.last_graph_private_free_bytes()), returned=now)
        got = graph_private_free_bytes()
        if abs(got - was) >= 64 * MIB:
            GRAPH_FRESH["n"] += 1
            GRAPH_FRESH["mib"] += (was - got) // MIB
            if GRAPH_FRESH["n"] <= 8 or GRAPH_FRESH["n"] % 32 == 0:
                logger.info("FORMHP-CHUNK-FIT the graph pools hold %d MiB free, not %d: the rest went back to the driver since that was counted (no. %d, %d MiB of room in all)", got // MIB, was // MIB,
                            GRAPH_FRESH["n"], GRAPH_FRESH["mib"])
        return got != was
    except Exception as exc:  # noqa: BLE001 -- the figure as it was, named once
        _named_swallow("graph pools anew", exc, "the last record and census stand")
        return False


def live_graph_private_free_bytes() -> int:
    """formhp-om1-1113 (BC1B5 164531 and 161217, both died in the same ``FORMHP-PFGRAPH bucket 96`` replay at "1.06 MiB is free"): the free
    bytes inside the graph / tag private pools read LIVE from the sampled stream census (``FORMHP-CHUNK-FIT STREAMS ... private pools free live 986 MiB vs
    record 794``), the kept pass pools left out (they are counted inside ``cache`` by ``decide``). ``graph_private_free_bytes`` took the last
    PDFLIP-GRAPH-POOL RECORD alone: when the graph / tag pools grew after it (+192 MiB in both dying boots) the fit counted that growth as general cache --
    ``avail 489 MiB (free 575 + cache 1516 - graph-private 794)`` for a 462 MiB pass, 297 MiB with the live 986 -- and let the pass walk in without lending
    a row. The figure only ever RAISES the subtraction (``max`` with the record); 0 without a fresh census that named the kept pools, or with
    FLLIPER_FORMHP_CHUNK_FIT_LIVE_GRAPH_MAX=0. Never raises."""
    try:
        if not _switch("FLLIPER_FORMHP_CHUNK_FIT_LIVE_GRAPH_MAX"):
            return 0
        import time as _t

        c = STREAMS.get("last")
        if not c or c.get("graph_free") is None:
            return 0
        age = _t.monotonic() - float(c.get("t", -1e18))
        if age < 0.0 or age > float(_env_num("FLLIPER_FORMHP_CHUNK_FIT_LIVE_GRAPH_MAX_AGE_S", LIVE_GRAPH_PRIVATE_MAX_AGE_S)):
            return 0
        return max(0, int(c["graph_free"]))
    except Exception:  # noqa: BLE001 -- the record stands
        return 0


def _live_graph_private_record(gpl: Any) -> None:
    """formhp-k4-overbook-1102 (164649: every CHUNK-FIT decision of the boot's first wide prefill read "graph-private 0" -- the
    first PDFLIP-GRAPH-POOL record comes with the first extend's high-water, and this one died first; the 14:44 boot of the same image
    subtracted 2052 MiB there): no record yet -> take one NOW from the allocator's segments (one snapshot without traces, once: the record
    then exists), the kept prefill pools left out as the PDFLIP-GRAPH-POOL record leaves them out. Never raises."""
    try:
        import torch

        try:
            from flliper.srt.formhp_side_mem import returned_bytes

            back = returned_bytes(torch)                          # (in front of the list)
        except Exception:  # noqa: BLE001 -- the record's age is not known then
            back = None
        segs, _how = _segments_snapshot()
        free, total = torch.cuda.mem_get_info()
        try:
            from flliper.srt import formhp_pfpool as _pp

            ex = list(_pp.kept_pool_ids())
        except Exception:  # noqa: BLE001
            ex = []
        gpl.sample_from_stats(rank=0, phase="chunk-fit-live", free_bytes=int(free), total_bytes=int(total),
                              reserved_bytes=int(torch.cuda.memory_reserved()), allocated_bytes=int(torch.cuda.memory_allocated()),
                              peak_bytes=int(torch.cuda.max_memory_allocated()), segments=segs, exclude_pools=ex, returned=back)
    except Exception as e:  # noqa: BLE001 -- no snapshot: the old figure (named once)
        _named_swallow("live graph-private record", e, "graph-private 0 until the first PDFLIP-GRAPH-POOL record")


#: formhp-k4-overbook-1102: the CHUNK-FIT hold's name in the VRAM ledger (its own scope is left out of the physical room it is priced against)
CHUNK_HOLD_NAME = "prefill chunk (FORMHP-CHUNK-FIT need)"


def _exl3_boot() -> bool:
    try:
        from flliper.srt import formhp_expert_format as _ef

        return str(getattr(_ef.current(), "name", "")) == "exl3"
    except Exception:  # noqa: BLE001 -- no boot format: not EXL3
        return False


def saturating_model() -> bool:
    """True in a boot whose model says so in its plan profile (``pass_saturates``: the 422B, 8 MiB an expert, half of them in host RAM). Its long prompts get the allocator's cache back on the spot, readings of
    the card from before the last trim are no limit to them, a partner card gives its cache back in front of every round that begins under the line, and a prompt's next piece picks its streamed experts by
    what the pieces before it routed. All of that was measured on that model alone (nacht12 to nacht30); every other model keeps the side thread's trim, its period and its choice."""
    try:
        from flliper.srt import formhp_plan as _fp

        return bool(_fp.model_profile().get("pass_saturates"))
    except Exception:  # noqa: BLE001 -- no plan module (a bare unit test): the rules every model has
        return False


def _long_chunk_line(rows: int) -> int:
    """Driver-free bytes the next chunk of a prompt with ``rows`` rows left wants: its price (kept pool apart) + the plan line; 0 = a model without the
    saturating price (the near-OOM line decides, as before)."""
    need = _saturated_need(min(int(rows), LONG_CHUNK_ROWS))
    if need is None:
        return 0
    try:
        from flliper.srt import formhp_pfpool as _pp

        kept = int(_pp.kept_free_bytes()) if _pp.on() else 0
    except Exception:  # noqa: BLE001 -- no pool module
        kept = 0
    return _net_of_pool(int(need), min(int(rows), LONG_CHUNK_ROWS), lambda r: int(_saturated_need(r) or 0), lambda r: kept) + (NEAR_OOM_MIB + plan_line_mib()) * MIB      # what the chunk takes beside the pool stays in


#: nemochonk-422b-1224: chunks a freshly cut pass pool must save over the prompt's rest to be taken while its break-even is unmeasured (one cut costs about a tenth of a wide chunk)
DROP_SAVES_UNMEASURED = 2


def _kept_pass_pool() -> bool:
    """A pass pool is kept: the pass before this one was a wide one of a prefill still going on (formhp_pfpool; dropped when a decode runs). Never raises."""
    try:
        from flliper.srt import formhp_pfpool as _pp

        return bool(_pp.on()) and int(_pp.kept_free_bytes()) > 0
    except Exception:  # noqa: BLE001 -- no pool module
        return False


def forget_low_free(why: str) -> None:
    """nemochonk-422b-1223: the free readings of the last seconds are void -- what held the bytes is gone (the kept pass pool was dropped). nacht30: 818 MiB
    read beside the pool held 13 passes at ONE row with 5 388 MiB free."""
    if _CEIL_FREE_HIST:
        logger.debug("FORMHP-CHUNK-FIT free window cleared (%s): %d readings, the lowest %d MiB", why, len(_CEIL_FREE_HIST), min(v for _t, v in _CEIL_FREE_HIST) // MIB)
        _CEIL_FREE_HIST.clear()


def _lend_returnable() -> int:
    """Bytes of the expert lend (formhp_lend_rows, when loaded) that are back before the decided pass launches. Never raises."""
    try:
        import sys as _sys

        lr = _sys.modules.get("flliper.srt.formhp_lend_rows")
        return int(lr.returnable_bytes()) if lr is not None else 0
    except Exception:  # noqa: BLE001
        return 0


def _lend_net_for_hold(need_mib: float) -> None:
    """nemochonk-1222: before a decided pass books its chunk hold, the expert lend (formhp_lend_rows, when loaded) nets the lent levels it gives
    back for this pass (``ledger_net_for_pass``) -- the hold and the lend's levels are the same bytes until the give-back. Never raises."""
    try:
        import sys as _sys

        lr = _sys.modules.get("flliper.srt.formhp_lend_rows")
        if lr is not None:
            from flliper.srt import formhp_short_room as _sr

            a = _sr.decided(float(need_mib))      # nemochonk-422b-1225: a short pass takes back only what the card lacks for it
            lr.ledger_net_for_pass(float(need_mib), **({} if a is None else {"short": a}))
    except Exception:  # noqa: BLE001 -- an instrument
        pass
#: formhp-k4-overbook-1102 (review 56): the ceiling binds although the allocator shows more room than this beyond it -> named (a booking the plan
#: priced too high, e.g. a capture double booking, review 44) -- the ceiling still holds; the line makes the ledger entry visible and fixable
CEILING_PESSIMISTIC_GAP_MIB = 512
CEILING_PESSIMISTIC: Dict[str, Any] = {"n": 0, "t": -1e18}
CEILING_PESSIMISTIC_PERIOD_S = 60.0


#: formhp-ceiling-1112: how often the measured card overruled a pessimistic ledger ceiling (n) and when it was last said
CEILING_MEASURED: Dict[str, Any] = {"n": 0, "t": -1e18}


#: formhp-ceiling-a1-1112 (review of 84546fbd0a, A1): the driver-free readings of the last window -- the measured ceiling reads min(now, window minimum), the same MEASURED LOWER BOUND the
#: corridor admission calls ``#1028c BOUND`` (managers/corridor_admission._bounded_min: refresh 1 s, window 5 s; a measurement, no margin): a free that is momentarily high (a return's bytes
#: not yet re-mapped, a pass that just freed) must not widen a chunk the card cannot keep
CEILING_FREE_WINDOW_S = 5.0
_CEIL_FREE_HIST: List[Tuple[float, int]] = []


def _ceiling_free_window_min(free_now: int, now: Optional[float] = None, fresh: bool = False) -> int:
    """formhp-ceiling-a1-1112: min(``free_now``, the smallest driver-free reading of the last CEILING_FREE_WINDOW_S seconds); the reading is recorded. Never above ``free_now``."""
    import time as _t

    t = _t.monotonic() if now is None else float(now)
    if fresh:
        # nemochonk-422b-1223: the next chunk of a long prompt. The low readings of the last seconds are this prompt's OWN passes (their pool, the lent rows on
        # their way back), which are over: nacht14 one reading of 1 354 MiB held 19 passes at ONE row with 2 908 MiB free, 6 s of a 13-s prefill
        _CEIL_FREE_HIST.clear()
    _CEIL_FREE_HIST.append((t, int(free_now)))
    # nemochonk-422b-1222 (tausch4): a reading from BEFORE the last cache trim is no limit any more -- it was low because the allocator held whole-free
    # segments, and those are the driver's again. Kept, it held every pass at ONE row for 5 s after each wide chunk (6 828 tokens in 32 s instead of 8)
    cut = t - float(CEILING_FREE_WINDOW_S)
    if saturating_model():
        cut = max(cut, float(CACHE_TRIM["t"]))
    while len(_CEIL_FREE_HIST) > 1 and _CEIL_FREE_HIST[0][0] < cut:
        _CEIL_FREE_HIST.pop(0)
    del _CEIL_FREE_HIST[:-256]
    return min(int(free_now), min(v for _, v in _CEIL_FREE_HIST))


def _return_owed_bytes() -> int:
    """formhp-ceiling-a1-1112: the bytes the Hauptverteiler is giving back / still owes the experts while a hand-back or an owed-tail is open (``HostKvElastic.return_open``): the lent room
    (``transient``) not yet mapped back, less the alias cells that are mapped already (they cost the driver nothing, ``alias_held_bytes``). The driver's free still holds them -- they are
    not free for a chunk (a chunk that takes them gets the refill refused, the decode runs cold). 0 with no return open / no executor. Never raises."""
    try:
        import sys as _sys

        ke = _sys.modules.get("flliper.srt.formhp_kv_elastic")
        ex = ke.installed() if ke is not None and hasattr(ke, "installed") else None
        if ex is None or not ex.return_open():
            return 0
        held_alias = 0
        fn = getattr(getattr(ex, "arena", None), "alias_held_bytes", None)
        if fn is not None:
            held_alias = max(0, int(fn()))
        lent = int(getattr(ex, "transient", 0) or 0)
        mark = getattr(ex, "_stage_room", None)
        if mark is not None and int(mark[0]) == lent:
            # nemochonk-1225: a K/V stage grow has just booked the coming pass's room with its stage (stage_takes_pending_room), and nothing has moved since: only what stood before it is owed. Counted
            # as owed, the pass ran 1 536 rows wide beside 6 GiB free, gave the room back and borrowed it a second time
            lent = min(lent, int(mark[1]))
        return max(0, lent - held_alias)
    except Exception:  # noqa: BLE001 -- no executor / no reading: nothing owed
        return 0


def _ceiling_measured_note(book_cap_mib: int, meas_cap_mib: int, free_mib: int, floor_mib: int, parts: Optional[Dict[str, Any]]) -> str:
    """formhp-ceiling-1112: the note of a pessimistic ceiling that the MEASURED card overruled: the book's cap, the measured cap = (driver free - the card's floor) + the plan line,
    and WHERE the book's room went: entries / open scopes (the largest named) / lent uses / the lent room subtracted. Counted; the warning once, then every CEILING_PESSIMISTIC_PERIOD_S."""
    import time as _t

    CEILING_MEASURED["n"] = int(CEILING_MEASURED["n"]) + 1
    txt = (f" ceiling-measured n={int(CEILING_MEASURED['n'])}: the book's cap {int(book_cap_mib)} MiB is overruled by the card's measured cap {int(meas_cap_mib)} MiB "
           f"(driver free {int(free_mib)} - floor {int(floor_mib)} (reserve + near-OOM + OOM step) + the plan line)")
    if parts:
        un = ",".join(f"{n_}:{m_:.0f}" for n_, m_ in (parts.get("unlent_top") or ()))
        txt += (f" book parts entries={parts['entries']:.0f} + open scopes={parts['unlent']:.0f} [{un}] + lent uses={parts['uses']:.0f} - lent room={parts['room']:.0f}")
        if parts.get("pass_post"):   # nemochonk-1219 (p6): the plan's fixed pass post (in the entries) pays the lent uses first
            txt += f" - fixed pass post={parts['pass_post']:.0f}"
    now = _t.monotonic()
    if now - float(CEILING_MEASURED["t"]) >= CEILING_PESSIMISTIC_PERIOD_S:
        CEILING_MEASURED["t"] = now
        logger.warning("FORMHP-CHUNK-FIT%s (measured decides while the booking stands above the card's real use; the ask still goes through the Hauptverteiler; formhp-ceiling-1112)", txt)
    return txt


def _ceiling_pessimistic(gap_mib: int, top: Sequence[Tuple[str, float]]) -> str:
    """formhp-k4-overbook-1102 (review 56): the ledger ceiling bound a chunk although the allocator showed ``gap_mib`` MiB more room -- counted and
    named with the largest ledger entries (the line once, then at most every CEILING_PESSIMISTIC_PERIOD_S). Returns the CHUNK-FIT note."""
    import time as _t

    CEILING_PESSIMISTIC["n"] = int(CEILING_PESSIMISTIC["n"]) + 1
    tops = ",".join(f"{n}:{m:.0f}" for n, m in top)
    txt = f" ledger-ceiling-pessimistic n={int(CEILING_PESSIMISTIC['n'])} gap_mib={int(gap_mib)} top_entries={tops}"
    now = _t.monotonic()
    if now - float(CEILING_PESSIMISTIC["t"]) >= CEILING_PESSIMISTIC_PERIOD_S:
        CEILING_PESSIMISTIC["t"] = now
        logger.warning("FORMHP-CHUNK-FIT%s (the ledger's ceiling held a chunk below what the allocator shows: a booking above the real use "
                       "narrows every chunk -- the entries above are where to look; formhp-k4-overbook-1102)", txt)
    return txt


def unmeasured_anchor_rows() -> Optional[int]:
    """formhp-k4-overbook-1102: the widest chunk the plan's price is a MEASUREMENT for (formhp_plan.PREFILL_GROWTH_MEASURED_ROWS: the anchor
    and slope were measured up to it); None with FLLIPER_FORMHP_CHUNK_FIT_UNMEASURED_ANCHOR=0."""
    if not _switch("FLLIPER_FORMHP_CHUNK_FIT_UNMEASURED_ANCHOR"):
        return None
    try:
        from flliper.srt import formhp_plan as _P

        return int(_P.PREFILL_GROWTH_MEASURED_ROWS)
    except Exception:  # noqa: BLE001
        return None


def fill_transient_bytes() -> int:
    """formhp-pleconv-1028 (Paket-G review): the bytes the expert fill's own CUDA stream holds or is about to take
    (``HostKvElastic.fill_transient_bytes``: its measured pool, else an estimate while a fill is owed). The caching allocator
    pools per stream: the fill stream's cached batch transient counts as ``memory_reserved - memory_allocated`` yet no
    allocation of the prefill forward can take it, and a fill that starts beside a chunk (the hand-back of the last long
    chunk) takes its first batch from the driver-free VRAM. 0 without an executor."""
    try:
        from flliper.srt import formhp_kv_elastic as KE

        ex = KE.installed()
        fn = getattr(ex, "fill_transient_bytes", None) if ex is not None else None
        return max(0, int(fn())) if callable(fn) else 0
    except Exception:  # noqa: BLE001
        return 0


def _ahead_text(ahead: int) -> str:
    """The first side post as the log lines name it: the copy-down's bytes, the state check's, the tree's lists and the moves' buffer beside them."""
    chk = min(int(ahead), state_check_bytes())
    lists = min(int(ahead) - chk, tree_lists_bytes())
    moves = min(int(ahead) - chk - lists, moves_bytes())
    return (f"{(int(ahead) - chk - lists - moves) // MIB}" + (f" + state check {chk // MIB}" if chk > 0 else "") + (f" + tree lists {lists // MIB}" if lists > 0 else "")
            + (f" + moves {moves // MIB}" if moves > 0 else ""))


def tree_lists_bytes() -> int:
    """ds41-1227 (whatever is allocated on the card is booked, however small): the lists of places the prefix tree of a model that keeps its conversations itself copies on this card between two
    passes (``mem_cache/state_radix_cache.lists_bytes``); part of the first post of :func:`side_transient_bytes`. 0 for every other model: no other tree has the question."""
    tree = _TREE_CACHE["tc"]
    try:
        return max(0, int(tree.lists_bytes())) if hasattr(type(tree), "lists_bytes") else 0
    except Exception:  # noqa: BLE001 -- no reading: no post
        return 0


def moves_bytes() -> int:
    """The buffer the experts of the 5090 move through when the KV or a chunk room takes their places (``HostKvElastic.move_buffer_bytes``); part
    of the first post of :func:`side_transient_bytes`: behind a grow it lies in torch's pool of the scheduler's stream. 0 without an executor."""
    try:
        from flliper.srt import formhp_kv_elastic as KE

        fn = getattr(KE.installed(), "move_buffer_bytes", None)
        return max(0, int(fn())) if callable(fn) else 0
    except Exception:  # noqa: BLE001 -- no reading: no post
        return 0


def state_check_bytes() -> int:
    """qwen-ruecknahme-1223: what the finite check of a state takes on this card behind every request's end
    (``mem_cache/state_finite``); part of the first post of :func:`side_transient_bytes`. 0 where that module never ran."""
    try:
        import sys as _sys

        sf = _sys.modules.get("flliper.srt.mem_cache.state_finite")
        return max(0, int(sf.book_bytes())) if sf is not None else 0
    except Exception:  # noqa: BLE001 -- no reading: no post
        return 0


def side_transient_bytes() -> Tuple[int, int]:
    """formhp-sidebook-1029 (formb173 c4e6989e07, D.log line 27239: TP0 torch.OutOfMemoryError "Tried to allocate 90.00 MiB ...
    89.06 MiB is free" in the eager 3776-row pass, chunk_delta_h; its CHUNK-FIT "need=1862 MiB avail=2275 MiB (free 1065 + cache
    2377 - graph-private 1130) ... fill-booked 36 MiB" priced only the fill beside the chunk): what else runs on the host card
    beside a prefill pass on its own stream -> ``(kv_ahead + state check + tree lists + moves, swap_staging)`` bytes. The KV-AHEAD copy-down converts victims on
    the card (``HostKvElastic.ahead_transient_bytes``; it started between the two CHUNK-FIT lines of the dead pass), the swap
    cascade stages on its own threads -- a job can start in the middle of the pass -- up to its booked room below the
    corridor floor (``handback_stage_bytes``: the hand-back's keep books it, the chunk fit did not). A plan booking: the
    1-GB line stays a plan target, the pass is never refused (``fit_rows`` keeps one page). (0, 0) with
    FLLIPER_FORMHP_CHUNK_FIT_SIDE_BOOK=0."""
    if not _switch("FLLIPER_FORMHP_CHUNK_FIT_SIDE_BOOK"):
        return 0, 0
    ahead = 0
    try:
        from flliper.srt import formhp_kv_elastic as KE

        ex = KE.installed()
        fn = getattr(ex, "ahead_transient_bytes", None) if ex is not None else None
        ahead = max(0, int(fn())) if callable(fn) else 0
    except Exception:  # noqa: BLE001 -- no executor: no copy-down
        ahead = 0
    # formhp-stagedyn-1106: a pass being sized books the staging whatever the hand-back's keep released (a job may start in its middle)
    stage = stage_book_bytes() if _swap_installed() else 0  # the FLOOR book; decide() raises it to the pass's swap book
    return ahead + state_check_bytes() + tree_lists_bytes() + moves_bytes(), stage


def stage_use_note() -> str:
    """formhp-smallbook-1108 instrument: is the swap staging booked beside this pass IN USE -- ``in use: job`` (a job between plan and commit),
    ``pending: <sign>`` (planning / backlog / urgent / ahead), ``idle, booked: <hold or none>`` (no job: still booked, a job may start in the pass
    and not every cascade allocation honours the pass cap), ``no driver``. Host attribute reads only (``staging_pending``)."""
    import sys

    SC = sys.modules.get("flliper.srt.layers.moe.formhp_swap_cascade")
    if SC is None or getattr(SC, "_INSTALLED", None) is None:
        return "no driver"
    try:
        reason, _t = SC.staging_pending()
    except Exception:  # noqa: BLE001
        return "unreadable"
    if _stage_unused():
        return "never used, not booked"
    if reason == "job":
        return "in use: job"
    if reason:
        return f"pending: {reason}"
    d = stage_demand()
    return f"idle, booked: {d or 'no hold'}"


def pass_swap_book(flat: int, full: int, leftover: int) -> int:
    """formhp-swapbook-1102 (review 28 MUST, corridor rule: CHUNK-FIT decides): the swap staging's book beside a pass -- the
    MEASURED uncapped staging size ``full`` (formhp_swap_cascade.measured_uncapped_stage_bytes: what recent jobs took where no pass
    cap held them) as far as the room the chunk leaves allows (``leftover`` = avail - the chunk's need - the plan line), never below
    the booked room ``flat`` (a job may start in the middle of any pass). The chunk is sized first, with ``flat``; the swap gets the
    rest up to its full size, so a roomy card stages at full width beside the pass and only a tight card limits it -- by this
    booking, which is also its cap (formhp_swap_cascade.pass_stage_cap_bytes), never by a constant. Before: learned only from capped
    passes, the book could never grow past the cap (a fixed 256 MiB beside every pass)."""
    flat, full = max(0, int(flat)), max(0, int(full))
    return max(flat, min(full, flat + max(0, int(leftover))))


def _swap_installed() -> bool:
    """formhp-sidebook-1029: the swap cascade runs on this rank (its jobs stage on their own threads, beside any pass).

    v3.3: asks ``sys.modules``, never imports. A cascade that is installed has its module loaded (``_INSTALLED`` lives there), so the answer is the same in
    production; the import made the FIRST ``decide()`` of a CPU test load ``formhp_swap_cascade`` -> ``formhp_control`` while the test had a stub ``torch`` in
    ``sys.modules``, and both modules kept the stub for the whole process (the ``_Torch has no attribute from_numpy`` failures of 17 kv_elastic tests, found
    with an import hook: test_formhp_chunk_fit_1026.py::test_no_sample_without_a_forward)."""
    import sys

    SC = sys.modules.get("flliper.srt.layers.moe.formhp_swap_cascade")
    return SC is not None and getattr(SC, "_INSTALLED", None) is not None


def room_linger_s() -> float:
    """formhp-roomhold-1027: seconds a chunk-room give-back waits after the last prefill that wanted the room
    (FLLIPER_FORMHP_CHUNK_ROOM_LINGER_S, default 5; 0 = give back at once, the earlier behaviour)."""
    try:
        from flliper.srt.environ import envs

        return max(0.0, float(envs.FLLIPER_FORMHP_CHUNK_ROOM_LINGER_S.get()))
    except Exception:  # noqa: BLE001
        return 5.0


def room_min_saved_chunks() -> int:
    """formhp-kvdb-1026 DEADBAND (#255's band): the chunk room grows only when it saves this many prefill chunks."""
    try:
        from flliper.srt.environ import envs

        return max(0, int(envs.FLLIPER_FORMHP_KV_ROOM_MIN_SAVED_CHUNKS.get()))
    except Exception:  # noqa: BLE001
        return 2


def give_back_keep_bytes(general_cache: Optional[int]) -> Tuple[int, int, int]:
    """formhp-swapfast-1027: the driver-free bytes a chunk-room give-back leaves on the card -> ``(keep, line, regrow)``.

    formb94 (5e3fb5873b, boot_..._1027_092407) "FORMHP-CHUNK-ROOM host expert slots give 22 MiB (was 4115) ... ok
    (partial: card free 4839 MiB pays 4093 of 4115 MiB)": the budget was ``free - NEAR_OOM_MIB`` right after an
    ``empty_cache`` -- the rows were mapped into the decode's own allocator cache (part of the plan's 1.02 GiB) and down to the
    near-OOM line; the decode took its cache back (PDFLIP-GRAPH-POOL general_cache_mib=459 card_free_mib=461) and the
    swap cascade had no staging room for 2+ minutes (FORMHP-SWAP job=97..106 batch=1, gbps 0.33-0.58, bs6 119-160 tok/s).

    The give-back decides how many host expert slots the decode keeps -- a PLAN decision, so it plans to the corridor floor
    (the ~1 GB free is the planners' target) and books the cascade's staging room above its hard line:
    ``line = max(near-OOM, corridor floor, SWAP_HARD_MIB + swap_stage_book_mib())``, plus ``regrow`` = the general cache the
    preceding ``empty_cache`` handed the driver (``general_cache``: measured before it), at most the decode's reserve
    (SWAP_DECODE_RESERVE_MIB) -- the decode takes that back within a round. What the budget cannot pay stays lent and follows
    when the card has it (the existing partial give-back, named)."""
    line = NEAR_OOM_MIB * MIB
    regrow = 0
    try:
        from flliper.srt.layers.moe import formhp_swap_cascade as SC

        line = max(line, int(SC._corridor_floor_bytes()), 0 if SC.stage_unused() else (int(SC.SWAP_HARD_MIB) + int(SC.swap_stage_book_mib())) * MIB)
        if general_cache is not None:
            regrow = max(0, min(int(general_cache), int(SC.SWAP_DECODE_RESERVE_MIB) * MIB))
    except Exception:  # noqa: BLE001 -- no cascade module / no floor: the near-OOM line as before
        pass
    return line + regrow, line, regrow


def _peer_room_info() -> Optional[Dict[int, Dict[str, Any]]]:
    """formhp-vramboss-s4-1109 S4c: what the Hauptverteiler needs to weigh a room on a peer card -- ``{card: {"lend_ok", "ceiling_mib", "targets"}}`` from the
    peer-room mechanism (S4d: ``formhp_peer_rows.peer_room_info``). None while that mechanism is not there: no peer room is decided (S4a width only)."""
    try:
        from flliper.srt import formhp_peer_rows as _pr

        fn = getattr(_pr, "peer_room_info", None)
        return None if fn is None else fn()
    except Exception:  # noqa: BLE001 -- no mechanism: no peer room
        return None


def _switch(name: str, default: bool = True) -> bool:
    """A Form B env switch (environ.py EnvBool; the variable itself when the env layer is not up)."""
    try:
        from flliper.srt.environ import envs

        return bool(getattr(envs, name).get())
    except Exception:  # noqa: BLE001
        import os

        raw = str(os.environ.get(name, "") or "").strip().lower()
        return default if not raw else raw not in ("0", "false", "off", "no")


def books_bytes(fill: int, ahead: int, stage: int, reserve: int, side_round: int) -> int:
    """formhp-surplus-1109 (review R4): what CHUNK-FIT's ``avail`` takes off the free bytes for the side bookings -- the expert fill's stream pool / pending batch (``fill``), the kv-ahead
    pool (``ahead``), the swap staging when demanded (``stage``), the user reserve (``reserve``) and the decode round beside a side read (``side_round``). PURE: ``decide`` and the
    Hauptverteiler's surplus event (``measure_event_avail``) both call it -- one definition, nothing counted twice.

    THE RULE (24.12.2026): A PROMISE COUNTS FROM THE MOMENT IT IS GIVEN. Whoever will take bytes of the card later, on a thread of its own, has them booked when it is told to, and every other decision takes them off the
    driver's free figure or has the promise withdrawn first. The figure alone says only what nobody has touched yet: expert rows promised to a page thread and a pass of 3 883 MiB were both let in on the same 6 094 MiB
    (the 422B; the lend's thread is stopped in front of a pass, formhp_scheduler_hooks._lend_before_prefill). New work beside a pass comes in here, or into ``coming`` in ``decide``."""
    return int(fill) + int(ahead) + int(stage) + int(reserve) + int(side_round)


def avail_bytes(free: int, general: int, books: int, pool_book: int) -> int:
    """formhp-surplus-1109 (review R4): CHUNK-FIT's ``avail`` as a pure function -- driver-free + the general allocator cache a pass can take - the side bookings - the pool's booked split-free
    bytes, never below 0 (the ledger's physical ceiling is applied by ``decide`` after it)."""
    return max(0, int(free) + int(general) - int(books) - int(pool_book))


def _alias_free_bytes() -> int:
    """formhp-roomalias-1111 (B3): the bytes of arena rows currently LENT while their cells stay mapped (ROOM_ALIAS): the
    pass pool allocates straight into them, yet the driver's free does NOT rise when they are lent -- the cells were
    mapped before. So every 'driver-free is room for the pass' sum must add these alias bytes as usable room, while
    the real driver-free stays the figure for all threshold lines (near-OOM, cache trim).

    B3: the figure is the alias' USABLE room -- whole free gaps at least the largest single request wide
    (``formhp_room_alias.usable_bytes()``, ``free_bytes()`` on an older alias module) -- NOT total-minus-live: the first
    fit never splits a gap, so a field of small shards carries no new block and must not read as room.
    B2: the room counts only while the pass pool rides the alias -- a kept NORMAL (plain) pool does not see the alias
    cells, so with one kept ``formhp_pfpool.active_pool_is_alias()`` answers False and these bytes are NOT pass room."""
    try:
        from flliper.srt import formhp_room_alias as _ra

        if not _ra.enabled():
            return 0
        try:
            from flliper.srt import formhp_pfpool as _pp

            gate = getattr(_pp, "active_pool_is_alias", None)
            if callable(gate) and not gate():
                return 0  # a kept plain pool: the next pass does not ride the alias
        except Exception:  # noqa: BLE001 -- no gate layer: count what the alias reports
            pass
        fn = getattr(_ra, "usable_bytes", None)
        if callable(fn):
            return max(0, int(fn()))
        return max(0, int(_ra.free_bytes()))
    except Exception:  # noqa: BLE001 -- no alias ledger: the plain driver sum
        return 0


def _alias_returning_bytes(k: int) -> int:
    """formhp-roomalias-1111: bytes of already-mapped alias cells the arena hands back around ``k`` rows
    (``formhp_kv_elastic.installed().arena.alias_returning_bytes``). Such cells cost the driver NOTHING at the next
    map-up -- they are mapped already -- so the pending map-up term is shortened by exactly this much. 0 when no
    executor/arena/method is there."""
    try:
        import sys as _sys

        ke = _sys.modules.get("flliper.srt.formhp_kv_elastic")
        ex = ke.installed() if ke is not None and hasattr(ke, "installed") else None
        arena = getattr(ex, "arena", None) if ex is not None else None
        fn = getattr(arena, "alias_returning_bytes", None)
        if fn is None:
            return 0
        return max(0, int(fn(int(k))))
    except Exception:  # noqa: BLE001 -- no executor / no method: nothing returns
        return 0


def alias_latch_partial_on() -> bool:
    """formhp-latchpartial-1118 ``FLLIPER_FORMHP_ALIAS_LATCH_PARTIAL`` (default ON): under the alias latch ONE map-up ask per (latch epoch, cause class), so the
    partial give-back returns the rows no live pool block holds (0 = the latch skips every map-back until the epoch moves, as before)."""
    return os.environ.get("FLLIPER_FORMHP_ALIAS_LATCH_PARTIAL", "1").strip().lower() not in ("0", "false", "off", "no", "")


def _alias_return_blocked(ex: Any) -> bool:
    """formhp-roomalias-1111 B5: does the arena's hand-back currently sit on a busy latch (``ArenaRows.alias_return_blocked``:
    last quiesce hit EBUSY, the alias event epoch has not moved since)? Guarded by getattr: no executor / no arena / no method
    -> False. Read ONCE per give-back decision at the estimate -- never re-read per ladder step, so one decision answers once."""
    try:
        arena = getattr(ex, "arena", None)
        fn = getattr(arena, "alias_return_blocked", None) if arena is not None else None
        return bool(fn()) if callable(fn) else False
    except Exception:  # noqa: BLE001 -- no latch layer: the return counts as today
        return False


def _latch_episode_close(stat: Optional[dict]) -> None:
    """formhp-roomalias-latchlog-1112: ONE named line per latch EPISODE (the alias hand-back latch stood on one epoch), written when the
    episode ends -- the next decision found the latch open, or the epoch moved: how many give-back decisions met it, how many ran
    phase 1, how many were skipped inside the same epoch (``alias_latch_p1_skips``), how many repeated phase 1 beside a pass in
    flight (the release key stays unspent there, so those repeat until the pass ends), and the kept pools' free bytes at that
    moment (0 = NO kept pool but live alias blocks: the latch waits for a block of the pass pool to be freed). Event-driven, no
    timer. Never raises."""
    if not stat or int(stat.get("dec", 0)) <= 0:
        return
    try:
        kept = -1
        try:
            from flliper.srt import formhp_pfpool as _pp

            kept = int(_pp.kept_free_bytes())
        except Exception:  # noqa: BLE001
            kept = -1
        logger.info("FORMHP-ROOM-ALIAS-LATCH episode epoch=%s decisions=%d phase1_runs=%d same_epoch_skips=%d pass_in_flight_repeats=%d "
                    "kept_pool_free_mib=%s (0 = no kept pool, live alias blocks held the latch until a block was freed)",
                    stat.get("ep"), int(stat.get("dec", 0)), int(stat.get("p1", 0)), int(stat.get("skip", 0)),
                    int(stat.get("inpass", 0)), (kept >> 20) if kept >= 0 else "?")
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _latch_pool_release(cause: str) -> bool:
    """formhp-roomalias-hf7a-1112: the latched give-back's own pool release (``pfpool.release``), independent of the hand-back side
    thread's post / take state. False = it did NOT run (a pass is in flight: ``release`` would answer 0 without any event, so the
    caller must not spend the epoch's key); True = it ran (or nothing could be kept / no pool layer: nothing left to release).
    Never raises."""
    try:
        from flliper.srt import formhp_pfpool as _pp

        act = getattr(_pp, "active", None)
        if callable(act) and bool(act()):
            return False
        _pp.release("prefill-done")
    except Exception:  # noqa: BLE001 -- the pools stay until the next give-back; the key is spent (a failing layer will not recover by a retry)
        pass
    return True


def _alias_epoch() -> int:
    """formhp-roomalias-hf7a-1112: the alias event epoch (formhp_room_alias.epoch: fhpr_frees + note_event); 0 without the module."""
    try:
        from flliper.srt import formhp_room_alias as _ra

        return int(_ra.epoch())
    except Exception:  # noqa: BLE001 -- no alias layer: epoch 0 (the latch cannot stand without it either)
        return 0


def _alias_est_adjust(est: int, ex: Any) -> int:
    """formhp-roomalias-1111 B5: the give-back's cheap pre-estimate with the alias latch taken into account. While the arena's
    hand-back sits on its busy latch (``alias_return_blocked()``), the held cells do NOT come back THIS decision -- their
    already-mapped return (which ``give_back_fit`` counts costless inside) must not let the estimate believe the whole give-back
    fits: shorten it by the returning bytes so the comparison reads exactly like today's (alias not counted). The estimate's
    level proxy is the executor's current ``k``. Once per decision (the caller reads it at the est line, never per ladder step);
    no latch / no method -> the untouched estimate."""
    if not _alias_return_blocked(ex):
        return int(est)
    return max(0, int(est) - _alias_returning_bytes(int(getattr(ex, "k", 0) or 0)))


def ceiling_mapup_pending_bytes() -> int:
    """formhp-verein-1111 (condition A on bba5152884 + A' on 80d9adf338, the lendmapup-1108 class): the planned bytes
    of a RUNNING map-up. The map thread maps expert rows ASYNCHRONOUSLY -- the driver's free has not dropped yet, so
    decide / the surplus event would read the free too high and the next chunk would race torch against cuMemCreate (the
    lifted prefill_waits deferral made this the normal case in every chunk chain). Subtract the planned bytes from avail at
    BOTH books sites.

    A': the term is mapped(k_to) - a0, where a0 = arena.mapped(self.k) AT SUBMISSION (kv_elastic _mapup["a0"]). NOT
    mapped(ceiling_from): ceiling_from is the OLD CEILING (old_cap), but mapping runs from self.k, and k < k_cap (seat_hold,
    GDN anchor, KV above the peak) -- mapped(old_cap) - mapped(k) held levels would be missed (6 held levels + a 9-level
    map-up reported only 3). a0 covers EVERY map-up that takes driver-free, including a map-up during a return; it is
    subtracted once here (books), separate from the room hold (ledger scopes), so no double count. 0 when none runs."""
    try:
        import sys as _sys
        ke = _sys.modules.get("flliper.srt.formhp_kv_elastic")
        ex = ke.installed() if ke is not None and hasattr(ke, "installed") else None
        mu = getattr(ex, "_mapup", None) if ex is not None else None
        if not mu or mu.get("a0") is None or mu.get("k_to") is None:
            return 0
        # formhp-roomalias-1111: returning alias cells are mapped already -- the map-up does not take driver bytes
        # for them -- so the pending term shrinks by what the arena hands back, never below 0
        return max(0, int(ex.arena.mapped(int(mu["k_to"]))) - int(mu["a0"]) - _alias_returning_bytes(int(mu["k_to"])))
    except Exception:  # noqa: BLE001 -- no executor / no reading: no pending term
        return 0


def seat_map_pending_bytes() -> int:
    """qwen-sitzraum-1223: the seat pages a map job in flight lays in the next moment (``formhp_seats.map_pending_mib``) -- as ``ceiling_mapup_pending_bytes`` for the experts' rows: booked, the
    driver's free has not dropped yet. On a card: a pass was sized on 1822 MiB free, 702 of them a seat pair's; 251 MiB were left at its peak. 0 without a job. What the K/V tables of a prompt that
    is about to be read still have to get counts the same (``formhp_kv_index_vmm.owed_bytes``)."""
    import sys as _sys

    n = 0
    for name, of in (("formhp_seats", lambda m: float(m.map_pending_mib()) * MIB), ("formhp_kv_index_vmm", lambda m: m.owed_bytes())):
        try:
            m = _sys.modules.get(f"flliper.srt.{name}")
            n += int(of(m)) if m is not None else 0
        except Exception:  # noqa: BLE001 -- no seat runtime, no tables: nothing pending
            pass
    return n


def books_laid_bytes(torch: Any = None) -> int:
    """qwen-sitzraum-1223: the part of the books of :func:`measure_event_avail` (fill, copy-down, swap staging) that is on the card ALREADY: whole free segments torch keeps for other streams (the
    last staging's: the next one takes them again), or a staging a job holds right now. The driver's free has dropped for these bytes and the book still stands -- an event that is about to TAKE
    something for the books' sake asks here first. A census (~5 ms, one a second at most) or the last fresh one; 0 when neither can be read (the books count whole, as before)."""
    try:
        import sys as _sys
        import time as _t

        tc = torch if torch is not None else _sys.modules.get("torch")
        ahead, stage = side_transient_bytes()
        books = int(fill_transient_bytes()) + int(ahead) + int(stage)
        census = streams_sample(tc, general_cache_bytes(tc), int(graph_private_free_bytes()), force=True)
        if census is None:
            last = STREAMS.get("last")
            census = last if last is not None and _t.monotonic() - float(last.get("t", -1e18)) <= STREAMS_FRESH_S else {}
        laid = int(census.get("other_whole", 0) or 0)
        if stage_use_note().startswith("in use"):
            laid += int(stage)
        return max(0, min(books, laid))
    except Exception:  # noqa: BLE001 -- an instrument
        return 0


def measure_event_avail(torch: Any = None, with_startable: bool = True) -> Optional[Dict[str, Any]]:
    """formhp-surplus-1109 (review R3 / R4): the ONE measurement of a Hauptverteiler surplus event on the host card -- the driver's free bytes read NOW (``cudaMemGetInfo``; never a
    mirror, never an aged sample), less ``books_bytes`` (fill, kv-ahead, the swap staging when demanded, the user reserve: the same terms ``decide`` takes off), NO allocator cache
    (it is mappable only after ``empty_cache`` returned it). -> {avail_mib, free_mib, books_mib, line_mib (the driver-room floor line, ``_drvroom_line_bytes``), prefill_waits, note}
    or None without a driver. ``with_startable=False`` (the placer's worker thread): the registered startable fact belongs to the scheduler thread -- a foreign thread would consume the boot line
    ``FORMHP-SURPLUS startable_known=0`` and answer from the conservative queue flag, so ``prefill_waits`` / ``startable_known`` are left False. Never raises."""
    try:
        import sys as _sys

        tc = torch if torch is not None else _sys.modules.get("torch")
        if tc is None or not tc.cuda.is_available():
            return None
        # pd-v100 1223: asked FIRST -- the question opens a seat itself (prefill_can_start -> get_num_allocatable_reqs -> formhp_seats.want: the pair is booked, torch's cache handed back for it, its map
        # posted). Start 11 (8aff78c6f8), 23.12., asked LAST: "surplus_to_experts quelle=seat-served frei=759 ... surplus=359 ... gemappt=244 MiB" -- the event had read the card and the books,
        # then booked the last pair (702 MiB) in this very question and gave the experts 244 of the same bytes: 397 MiB free at the next pass's peak
        start, known = prefill_startable_now() if with_startable else (False, False)
        coming = ceiling_mapup_pending_bytes() + seat_map_pending_bytes()      # (before the card: a map that ends between the two reads is taken off twice, never not at all)
        free = int(tc.cuda.mem_get_info()[0])
        fill = int(fill_transient_bytes())
        ahead, stage = side_transient_bytes()
        reserve = user_reserve_bytes() if _switch("FLLIPER_FORMHP_CHUNK_FIT_SIDE_BOOK") else 0
        # formhp-pf2b-denseowed-surplus-1130 (410): the dense weights the 5090 released for a PF2b episode are OWED -- no surplus event may
        # hand their bytes to the experts / a seat. Z1E37 (5af8a94fea) 30.11., one second after "DENSEFREE PHYS episode=5
        # unmapped=2530MiB": "surplus_to_experts quelle=room_landed frei=2855 ... reserviert=0 ... k_cap=156->171 gemappt=1786 MiB" (the
        # episode's room on the 5090 was booked on paper only -- "rows=64 ... booked only" -- so the account fell to IDLE and the event
        # fired); at the episode's end "DRVROOM REFUSED a 28 MiB mapping beside 422 MiB", "RELOAD FAILED ... released=1448MiB ... 31
        # segment(s) could not be mapped back", 15 s later DenseReloadFailed ended the scheduler. (74) had booked this debt for the room's
        # give-back alone (Z1B99 23.11., the same class). An OOM is a booking error -- the unbooked item is booked.
        owed = int(pf2b_dense_owed_bytes()) if _switch("FLLIPER_FORMHP_PF2B_DENSE_OWED_SURPLUS") else 0
        books = books_bytes(fill, int(ahead), int(stage), int(reserve), 0) + coming + owed   # formhp-verein-1111 A: a running ceiling map-up's planned bytes are not free
        avail = avail_bytes(int(free) + _alias_free_bytes(), 0, books, 0)  # formhp-roomalias-1111: lent-and-still-mapped cells are pass room; free_mib/line stay the real driver value
        return {"avail_mib": avail / MIB, "free_mib": free / MIB, "books_mib": books / MIB, "reserve_mib": int(reserve) / MIB, "line_mib": _drvroom_line_bytes() / MIB,
                "prefill_waits": bool(start), "queue_waits": bool(_STAGE.get("pf_wait")), "startable_known": bool(known), "dense_owed_mib": owed / MIB,
                "note": f"driver-free {free // MIB} - books {books // MIB} (fill {fill // MIB} + kv-ahead {_ahead_text(ahead)} + swap staging {int(stage) // MIB} + user reserve {int(reserve) // MIB}"
                        + (f" + pf2b dense owed {owed // MIB}" if owed else "") + ")"}
    except Exception:  # noqa: BLE001
        return None


def _drvroom_line_bytes() -> int:
    """formhp-7xb5-1109 (g): the bytes the map thread's driver-room rule (``d_seat_vram._room_line_bytes``: the card's floor + the open prefill chunk need beyond the room) wants
    FREE after a mapping, as the give-back sees them; 0 without an armed ledger / when unreadable (the give-back's own keep alone)."""
    try:
        from flliper.srt import formhp_vram_ledger as _fvl

        floor = max(400, int(_fvl.card_floor_mib(400)))
        return int(floor) * MIB + int(float(_fvl.open_need_beyond_room_mib()) * MIB)
    except Exception:  # noqa: BLE001
        return 0


#: formhp-keepverify-1028: dense fp32 [rows, vocab] tensors the DFLASH sampling verify holds at once. dspark_accept.
#: _accept_sampling_core -> dflash_utils.build_dflash_verify_target_probs: the scaled logits (logits / temperature), the softmax
#: probs and -- top-k / top-p renorm on the dense path -- the renormed output beside them = 3; the sparse top-k path holds 2
#: (scaled logits + the zeros_like target probs: the 46 MiB allocation formb130 died on), the plain temperature path 1.
VERIFY_PROB_COPIES = 3
#: formhp-keepverify-1028: (seats, verify rows per seat, vocab, bytes per prob) -- set once by the host scheduler
#: (``formhp_scheduler_hooks.chunk_fit_width`` -> ``set_decode_verify_geometry``); all 0 = not known (nothing booked, named)
_VERIFY_GEOM = {"seats": 0, "rows": 0, "vocab": 0, "prob_bytes": 4}


def set_decode_verify_geometry(seats: int, rows_per_seat: int, vocab: int, prob_bytes: int = 4) -> None:
    """formhp-keepverify-1028: the decode's sampling-verify geometry (max running requests, verify rows per request = the DFLASH
    block / draft tokens, 1 without speculation; the target vocabulary; fp32)."""
    _VERIFY_GEOM.update(seats=max(0, int(seats)), rows=max(0, int(rows_per_seat)), vocab=max(0, int(vocab)),
                        prob_bytes=max(1, int(prob_bytes)))


def _cxxrec_keep_bytes() -> int:
    """formhp-cxxreckeep-1117: ``formhp_cxxrec.keep_bytes()`` (0 when the module is missing / the recording is not running)."""
    try:
        from flliper.srt import formhp_cxxrec as _cr

        return int(_cr.keep_bytes())
    except Exception:  # noqa: BLE001
        return 0


def decode_verify_bytes() -> int:
    """formhp-keepverify-1028: the PLAN booking of the decode's sampling-verify transient -- seats x verify rows x vocab x
    prob bytes x VERIFY_PROB_COPIES (formb130: 6 x 8 x 248320 x 4 B = 45.5 MiB per copy, 136 MiB booked). A transient of the
    T>0 rounds only: a greedy measurement never sees it (the decode cache ``regrow`` is the general cache read after a PREFILL,
    capped at SWAP_DECODE_RESERVE_MIB -- formb82's bs6 round transient 76-98 MiB, below 3 copies at bs6). 0 when the geometry
    is unknown or FLLIPER_FORMHP_HANDBACK_KEEP_VERIFY is 0."""
    g = _VERIFY_GEOM
    if not _switch("FLLIPER_FORMHP_HANDBACK_KEEP_VERIFY"):
        return 0
    return int(g["seats"]) * int(g["rows"]) * int(g["vocab"]) * int(g["prob_bytes"]) * VERIFY_PROB_COPIES


def stage_book_bytes() -> int:
    """formhp-stagedyn-1106: the swap staging's booked room, unconditionally (0 with FLLIPER_FORMHP_HANDBACK_KEEP_STAGE=0): what a PASS
    being sized books -- a swap job may start in the middle of any pass (``side_transient_bytes``)."""
    if not _switch("FLLIPER_FORMHP_HANDBACK_KEEP_STAGE"):
        return 0
    return int(_stage_book_mib()) * MIB


def handback_stage_bytes() -> int:
    """formhp-keepverify-1028: the swap staging's booked room (``swap_stage_book_mib``) the hand-back keeps free -- the cascade
    stages up to it below the corridor floor, down to SWAP_HARD_MIB driver-free (512 < near-OOM 400 + the decode cache 512):
    without it in the keep the staging took the decode's room (formb130 job 1468). 0 with
    FLLIPER_FORMHP_HANDBACK_KEEP_STAGE=0.

    formhp-stagedyn-1106 (plan-1106 item 2, 230ee: the room's rest 2.1-2.3 GiB = the floor of near-OOM + staging line + booked staging +
    OOM step): the booked room is held only while the staging can need it -- ``stage_demand()``: a swap job in flight / planned, a
    prefill waiting, or within the learned hold after the last swap activity; else 0 and the bytes are expert slots. ``force`` (a pass
    is being sized: CHUNK-FIT's side book -- a job may start in the middle of any pass) always books it. Without an installed
    cascade driver (unit tests, a rank without one) the booking is the old one, unconditionally."""
    book = stage_book_bytes()
    if book <= 0 or not stage_dynamic_on():
        return book
    return 0 if stage_demand() == "" else book


def stage_dynamic_on() -> bool:
    """formhp-stagedyn-1106: FLLIPER_FORMHP_STAGE_DYNAMIC (default ON; 0 = the booked room always)."""
    return _switch("FLLIPER_FORMHP_STAGE_DYNAMIC")


# formhp-stagedyn-1106 state of the dynamic staging room. ``released`` = the PHYSICAL state: the last give-back's keep (lend_keep_bytes)
# was computed without the booked room, so the card may sit that far lower; ``hold_s`` is the learned hold after the last swap activity
# (starts at FLLIPER_FORMHP_STAGE_HOLD_S, doubles when a swap job found less staging room than booked on a released stage -- the
# shortfall -- and halves after STAGE_CLEAN_STARTS clean starts).
STAGE_HOLD_MIN_S = 2.0
STAGE_HOLD_MAX_S = 120.0
STAGE_CLEAN_STARTS = 16
_STAGE: Dict[str, Any] = {
    "pf_wait": False, "released": False, "hold_s": None, "t0": None, "t_flip": None, "said_t": -1e18, "reason": "",
    "releases": 0, "holds": 0, "short_jobs": 0, "short_mib_max": 0, "clean_starts": 0, "starts": 0, "start_released": False,
    "start_t": 0.0, "last_busy": 0.0, "job_short": False, "released_s": 0.0, "held_s": 0.0, "t_acc": None, "grows": 0,
}


def stage_reset() -> None:
    """formhp-stagedyn-1106: back to the boot state (tests)."""
    _STAGE.update(pf_wait=False, released=False, hold_s=None, t0=None, t_flip=None, said_t=-1e18, reason="", releases=0, holds=0,
                  short_jobs=0, short_mib_max=0, clean_starts=0, starts=0, start_released=False, start_t=0.0, last_busy=0.0,
                  job_short=False, released_s=0.0, held_s=0.0, t_acc=None, grows=0)


def stage_hold_s() -> float:
    """formhp-stagedyn-1106: the hold (s) after the last swap activity during which the staging room stays booked -- learned: starts at
    FLLIPER_FORMHP_STAGE_HOLD_S, x2 per shortfall, /2 after STAGE_CLEAN_STARTS clean starts; within [2, 120] s."""
    h = _STAGE["hold_s"]
    if h is None:
        try:
            h = float(os.environ.get("FLLIPER_FORMHP_STAGE_HOLD_S", "") or 20.0)
        except ValueError:
            h = 20.0
        _STAGE["hold_s"] = h
    return max(STAGE_HOLD_MIN_S, min(STAGE_HOLD_MAX_S, float(h)))


#: formhp-ringback6-1108 (collect-stall-230v7p-1108): the PREFILL CHAIN -- open from the sizing of a pass until no prefill waits any more or a decode round ran
#: (the same end as formhp-lendack's ``chain_end``); its end is an EVENT for the listeners (the cascade's refill of the lend victims, once per chain)
#: formhp-peerrtt-1108: ``r0`` = the Form B decode RUN's consumed-round count when the chain opened (None = no RUN state / an older caller); ``ends_run`` =
#: chains ended because the RUN consumed rounds since then (the RUN sets ``last_batch = None`` at its end, so the scheduler's last batch never shows them)
_CHAIN: Dict[str, Any] = {"open": False, "t0": None, "chains": 0, "listeners": [], "r0": None, "ends_run": 0}


def note_prefill_chain_open(decode_rounds: Optional[int] = None) -> None:
    """A pass is being sized: the chain is open (or stays open). ``decode_rounds`` = the decode RUN's consumed rounds now (formhp-peerrtt-1108)."""
    if not _CHAIN["open"]:
        _CHAIN["open"], _CHAIN["t0"], _CHAIN["r0"] = True, time.monotonic(), decode_rounds


def decode_ran_in_chain(decode_rounds: Optional[int]) -> bool:
    """formhp-peerrtt-1108: True when the Form B decode RUN consumed rounds since the chain opened (its round count moved). 230v7t:
    bs6 decoded with a waiting queue the whole time, ``last_batch`` was None after every RUN -- the chain never ended at a decode round, the lend victims and
    the 3080 -> 5090 refill stayed out for 7 min (ring_back 456 -> 662 moves, chain_hold 49 -> 149), peer_wait bs6 13.3 ms against 8.6 after. Two int reads."""
    r0 = _CHAIN.get("r0")
    return bool(_CHAIN["open"]) and decode_rounds is not None and r0 is not None and int(decode_rounds) != int(r0)


def note_prefill_chain(prefill_waits: bool, decode_ran: bool, decode_rounds: Optional[int] = None) -> bool:
    """The scheduler's round tick (``handback_tick``): the chain ends when no prefill waits any more or a decode round ran -- then every listener is called
    ONCE (an event, no timer; never raises). -> True when the chain ended at this call. ``decode_rounds`` (formhp-peerrtt-1108): the decode RUN's consumed
    rounds; a change since the chain opened is a decode round that ran (the Form B RUN leaves no decode ``last_batch``)."""
    by_run = decode_ran_in_chain(decode_rounds)
    decode_ran = decode_ran or by_run
    if _CHAIN["open"] and _CHAIN.get("r0") is None and decode_rounds is not None:
        _CHAIN["r0"] = decode_rounds   # opened without a count (an older caller): the baseline starts now
    if prefill_waits and not decode_ran:
        note_prefill_chain_open(decode_rounds)
        return False
    if not _CHAIN["open"]:
        return False
    _CHAIN["open"], _CHAIN["t0"], _CHAIN["r0"] = False, None, None
    _CHAIN["chains"] += 1
    if by_run:
        _CHAIN["ends_run"] += 1   # formhp-peerrtt-1108: the fix's effect (chain_end_run on the swap summary)
    for fn in list(_CHAIN["listeners"]):
        try:
            fn()
        except Exception:  # noqa: BLE001 -- a listener never breaks the tick
            pass
    return True


def prefill_chain_open() -> bool:
    """True while a prefill chain runs (a pass was sized and the chain has not ended)."""
    return bool(_CHAIN["open"])


def add_chain_end_listener(fn: Any) -> None:
    if fn not in _CHAIN["listeners"]:
        _CHAIN["listeners"].append(fn)


def note_prefill_waiting(waiting: bool) -> None:
    """formhp-stagedyn-1106: the scheduler's fact -- a prefill waits (waiting queue / chunked request) or a pass is being sized. A pass
    may start a swap job in its middle and is sized WITH the staging booked; the flag only keeps the hand-back's keep honest."""
    _STAGE["pf_wait"] = bool(waiting)


def stage_demand(now: Optional[float] = None) -> str:
    """formhp-stagedyn-1106: why the staging room is booked NOW -- '' = nothing needs it (the bytes are expert slots). One of: 'prefill
    waits', the swap cascade's sign (``formhp_swap_cascade.staging_pending``: job / planning / backlog / urgent / ahead), 'hold N/M s'
    (within the learned hold after the last swap activity), 'no driver' (no cascade installed: the old unconditional booking)."""
    import sys
    import time as _t

    if _STAGE["pf_wait"]:
        return "prefill waits"
    SC = sys.modules.get("flliper.srt.layers.moe.formhp_swap_cascade")
    if SC is None or getattr(SC, "_INSTALLED", None) is None:
        return "no driver"
    try:
        reason, busy_t = SC.staging_pending()
    except Exception:  # noqa: BLE001 -- unreadable: booked
        return "unreadable"
    if reason:
        return reason
    now = _t.monotonic() if now is None else float(now)
    if _STAGE["t0"] is None:
        _STAGE["t0"] = now  # the boot's first decision: the hold counts from here when no job ever ran
    busy_t = max(float(busy_t), float(_STAGE["t0"]))
    hold = stage_hold_s()
    age = now - busy_t
    return f"hold {age:.0f}/{hold:.0f} s" if age < hold else ""


def note_swap_start(now: float, last_busy: float) -> None:
    """formhp-stagedyn-1106: a swap job is launched (formhp_swap_cascade._launch, scheduler thread, counters only): was the stage released
    when it started (-> its staging steps are checked for a shortfall), and the learning's clean-start count."""
    _STAGE["starts"] += 1
    _STAGE["start_t"] = float(now)
    _STAGE["last_busy"] = float(last_busy)
    _STAGE["start_released"] = bool(_STAGE["released"])
    _STAGE["job_short"] = False


def note_stage_room(free: int, hard: int, room: int, book: int) -> None:
    """formhp-stagedyn-1106: one swap staging step found ``room`` bytes (driver-free ``free``, hard line ``hard``). On a released stage
    a job whose steps find less than the booked room (``book``) beside the hard line met the RELEASED stage: a shortfall -- counted once
    per job, named (FORMHP-STAGE-ROOM), and the hold grows (x2, at least the gap the surprise came after). The booking is back from the
    next give-back / prefill pass on (the job in flight is a demand). Counters only: this runs on the staging thread."""
    if not (_STAGE["start_released"] and not _STAGE["job_short"]) or book <= 0:
        return
    got = int(free) - int(hard)
    if got >= book or int(room) >= book:
        return
    import time as _t

    _STAGE["job_short"] = True
    _STAGE["short_jobs"] += 1
    _STAGE["clean_starts"] = 0
    short = book - max(0, got)
    _STAGE["short_mib_max"] = max(int(_STAGE["short_mib_max"]), short // MIB)
    gap = _t.monotonic() - float(_STAGE["last_busy"] or _t.monotonic())
    old = stage_hold_s()
    _STAGE["hold_s"] = min(STAGE_HOLD_MAX_S, max(old * 2.0, 1.25 * gap))
    logger.info("FORMHP-STAGE-ROOM SHORTFALL: a swap job started %.1f s after the last swap activity found %d MiB of staging room beside "
                "the hard line (free %d MiB, hard %d MiB) against the booked %d MiB -- the stage was released (the job runs on what it "
                "finds, the OOM retry covers it; the booking is back from the next give-back / pass on); hold %.0f -> %.0f s "
                "(shortfalls=%d, worst %d MiB)", gap, max(0, got) // MIB, int(free) // MIB, int(hard) // MIB, book // MIB, old,
                float(_STAGE["hold_s"]), _STAGE["short_jobs"], _STAGE["short_mib_max"])


def _stage_commit(floor_stage: int, hard_mib: int) -> None:
    """formhp-stagedyn-1106: the give-back's keep was computed with ``floor_stage`` bytes of booked staging and ``hard_mib`` for the swap's
    line: the physical state (released / held) of the stage, the clean-start learning, the named line (§3b) and its FEATURE-EFFECT."""
    import time as _t

    now = _t.monotonic()
    unused = _stage_unused()
    book = int(_swap_stage_conf_mib() if unused else _stage_book_mib()) * MIB      # (main-1224: never used = released, whatever a job or a waiting prompt says)
    released = bool((unused or stage_dynamic_on()) and book > 0 and int(floor_stage) == 0)
    freed = (book + max(0, max(NEAR_OOM_MIB, _swap_hard_mib()) - int(hard_mib)) * MIB) if released else 0
    if _STAGE["t_acc"] is not None:
        _STAGE["released_s" if _STAGE["released"] else "held_s"] += now - float(_STAGE["t_acc"])
    _STAGE["t_acc"] = now
    flipped = released != bool(_STAGE["released"]) or _STAGE["t_flip"] is None
    if _STAGE["starts"] and not _STAGE["job_short"] and _STAGE["start_released"]:
        _STAGE["clean_starts"] += 1  # a job that started on a released stage and found its room: one clean start
        _STAGE["start_released"] = False
        if _STAGE["clean_starts"] >= STAGE_CLEAN_STARTS and stage_hold_s() > STAGE_HOLD_MIN_S:
            _STAGE["hold_s"] = max(STAGE_HOLD_MIN_S, stage_hold_s() / 2.0)
            _STAGE["clean_starts"] = 0
    _STAGE["released"] = released
    if flipped:
        _STAGE["t_flip"] = now
        _STAGE["releases" if released else "holds"] += 1
    try:
        from flliper.srt import feature_effect as fe

        fe.register("stage-dynamic", "freed_mib", float((book // MIB) + max(0, max(NEAR_OOM_MIB, _swap_hard_mib()) - NEAR_OOM_MIB)), 0.0,
                    cost="host attribute reads per give-back", lower_is_better=False,
                    physics_src="booked staging room + the swap hard line above near-OOM, expert slots while no swap job can start")
        fe.observe("stage-dynamic", float(freed // MIB))
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    if flipped or now - float(_STAGE["said_t"]) >= 60.0:
        _STAGE["said_t"] = now
        why = "the exchange has laid no packet on this card" if unused else (stage_demand(now) or "no swap job in flight or planned, no prefill waiting, past the hold")
        _STAGE["reason"] = why
        v = decode_verify_bytes()
        held_side = v + int(floor_stage) + max(0, int(hard_mib) - NEAR_OOM_MIB) * MIB
        logger.info("FORMHP-STAGE-ROOM %s: side held %d MiB (sampling verify %d + staging %d + swap hard line above near-OOM %d), %d MiB "
                    "to the expert slots (booked staging %d + hard line %d -> %d); why: %s; hold %.0f s (learned: %d shortfall(s), "
                    "%d clean start(s)); releases=%d holds=%d shortfalls=%d worst %d MiB; %.0f s released / %.0f s held",
                    "RELEASED" if released else "HELD", held_side // MIB, v // MIB, int(floor_stage) // MIB,
                    max(0, int(hard_mib) - NEAR_OOM_MIB), freed // MIB, book // MIB, max(NEAR_OOM_MIB, _swap_hard_mib()),
                    int(hard_mib), why, stage_hold_s(), _STAGE["short_jobs"], _STAGE["clean_starts"], _STAGE["releases"],
                    _STAGE["holds"], _STAGE["short_jobs"], _STAGE["short_mib_max"], _STAGE["released_s"], _STAGE["held_s"])


#: formhp-keepverify-1028: this card's user reserve (``--rank-user-reserve-mib`` of the host rank), set by the host scheduler
#: (``formhp_scheduler_hooks.register_decode_verify_geometry``); the plan deducts it from the slots it buys
#: ("FORMHP-PLAN note: user reserve [640, 0, 0] MiB deducted ... the reserve stays free on every card")
_USER_RESERVE = {"bytes": 0}


def set_user_reserve_mib(mib: int) -> None:
    _USER_RESERVE["bytes"] = max(0, int(mib)) * MIB


#: formhp-surplus3-1109 (delta review A5): "a prefill can START now" -- registered ONCE at the scheduler's boot (like ``set_user_reserve_mib``), asked only AT a surplus event, only from the
#: thread that registered it (the scheduler thread); no work per round, no hook between RUNs. Without it / from another thread: the old flag (a non-empty waiting queue), conservative.
_STARTABLE: Dict[str, Any] = {"fn": None, "tid": None}


def set_prefill_startable(fn: Any) -> None:
    import threading as _th

    _STARTABLE["fn"], _STARTABLE["tid"] = fn, (_th.get_ident() if fn is not None else None)
    _STARTABLE["said"] = _STARTABLE["said_old"] = False


def prefill_startable_now() -> Tuple[bool, bool]:
    """-> (a prefill can start now, known): the registered fact asked from the registering thread; else (the waiting-queue flag, False)."""
    import threading as _th

    fn = _STARTABLE["fn"]
    if fn is not None and _STARTABLE["tid"] == _th.get_ident():
        try:
            r = bool(fn())
            if not _STARTABLE.get("said"):
                _STARTABLE["said"] = True   # once per boot: the registered fact answers (startable_known), not the old waiting-queue flag
                logger.info("FORMHP-SURPLUS startable_known=1: the surplus event asks the scheduler's fact (chunked request, or a waiting request with a free seat; no room gate) first answer=%s", r)
            return r, True
        except Exception:  # noqa: BLE001
            pass
    if not _STARTABLE.get("said_old"):
        _STARTABLE["said_old"] = True
        logger.info("FORMHP-SURPLUS startable_known=0: no registered fact on this thread -- the old waiting-queue flag answers (conservative)")
    return bool(_STAGE.get("pf_wait")), False


#: formhp-nearoom-1102 CACHE TRIM: the general allocator cache the planner counts as available (free + cache - graph-private) is
#: returned to the driver when the driver-free bytes fall under the hard line + a headroom; counters + the once-per-trim line
CACHE_TRIM = {"n": 0, "mib": 0, "t": -1e9, "skipped_side": 0}
CACHE_TRIM_MIN_RETURN_MIB = 256
CACHE_TRIM_PERIOD_S = 5.0
#: nemochonk-422b-1222: a prompt with at least this many tokens left gets the trim on the spot (:func:`trim_general_cache` ``now_please``)
TRIM_NOW_ROWS = 256
#: the widest chunk such a prompt asks room for
LONG_CHUNK_ROWS = 4096
#: formhp-c1fix-1104: a forced trim (C1) at most this often; inside it the fit takes the other streams' whole-free cache out of avail instead
CACHE_TRIM_FORCE_MIN_S = 1.0


def room_hold_queued_gap_on() -> bool:
    """formhp-roundside-B1-1105 HYSTERESIS (default on): the hold beside decoding seats prices a prefill-done with a long request QUEUED against
    the measured gaps of exactly those decisions (230cq: grow / shrink pendulum every ~4 s, +-4458 MiB, each give-back with a device sync and a
    map-up of 120-140 ms on the round path). 0 = the mixed gap EMA (before)."""
    return _switch("FLLIPER_FORMHP_ROOM_HOLD_QUEUED_GAP")


def cache_trim_line_bytes() -> int:
    """The driver-free line under which the planner's cache is handed back: the hard near-OOM line + the user reserve + the headroom
    (FLLIPER_FORMHP_CHUNK_CACHE_TRIM_HEADROOM_MIB, default 512: the measured prefill transient of a 640-row chunk is 440-507 MiB)."""
    try:
        from flliper.srt.environ import envs

        head = int(envs.FLLIPER_FORMHP_CHUNK_CACHE_TRIM_HEADROOM_MIB.get())
    except Exception:  # noqa: BLE001 -- env layer not up: the default
        try:
            head = int(os.environ.get("FLLIPER_FORMHP_CHUNK_CACHE_TRIM_HEADROOM_MIB", "") or 512)
        except ValueError:
            head = 512
    return (NEAR_OOM_MIB + max(0, head)) * MIB + user_reserve_bytes()


def trim_general_cache(torch, free: int, cache: int, returnable: int, now: Optional[float] = None, force: bool = False,
                       min_return_mib: Optional[int] = None, now_please: bool = False,
                       line: Optional[int] = None) -> Tuple[int, int]:
    """formhp-nearoom-1102 (230t, host card, TP0 NEAR-OOM x6: "CUDA free at the peak 205/371/371/249/125/1 MiB"):
    CHUNK-FIT counts the general allocator cache as available (``free 1 + cache 3582 - graph-private 968`` = 1798 MiB, the same
    figure at free 945 and at free 1), so as the allocator's reserved set crept up (42066 -> 42676 MiB in 33 s with allocated flat at
    39110: +119 MiB steps) the driver-free bytes fell to 1 MiB while the planner saw nothing change -- its sum is constant. The ledger
    books cache by name (peak posts held 1044) and read +852..+1056 MiB over it. The cache is real memory the chunk can take, but
    only the driver can give it to the NEXT cudaMalloc / the VMM arena / the lanes at once: when driver-free is under the hard line +
    headroom and at least ``CACHE_TRIM_MIN_RETURN_MIB`` of the cache is whole-free general segments (``returnable`` = cache less
    graph-private, kept pools and the split-free bytes live blocks pin), ``empty_cache`` hands it back. The planner's sum stays;
    the card's free bytes rise by the returnable cache. No seed, no cap, no lower width: measured trigger, measured return.
    Returns the re-read ``(free, cache)``. Never raises. Not while a side read runs (empty_cache's cudaFree is a device sync)."""
    if not _switch("FLLIPER_FORMHP_CHUNK_CACHE_TRIM"):
        return free, cache
    try:
        import time as _t

        t = _t.monotonic() if now is None else float(now)
        # formhp-roundside-B1-1105: the trim leaves the round path -- the side thread runs empty_cache when it is still needed when it looks;
        # this decision keeps its figures (returned 0: CHUNK-FIT C1 takes the unreachable cache out of avail, its "no trim now" branch)
        _min_ret = CACHE_TRIM_MIN_RETURN_MIB if min_return_mib is None else int(min_return_mib)
        # ``now_please`` (nemochonk-422b-1222): a long prompt's next chunk waits for this very memory -- the 10 ms are spent here, not a chunk of one row
        if not now_please and (force or int(free) < cache_trim_line_bytes()) and int(returnable) >= _min_ret * MIB:
            try:
                from flliper.srt import formhp_side_mem as _sm

                if _sm.request_trim("chunk-fit c1" if force else "chunk-fit line", force=force, min_return_bytes=_min_ret * MIB):
                    return free, cache
            except Exception:  # noqa: BLE001 -- no side module: the trim here, as before
                pass
        # formhp-c1fix-1104: ``force`` (CHUNK-FIT C1: a general-pool pass whose width relies on cache that lies on OTHER streams) skips the
        # driver-free line and the period -- that cache serves the pass only as driver-free bytes -- at most once per CACHE_TRIM_FORCE_MIN_S
        min_ret = CACHE_TRIM_MIN_RETURN_MIB if min_return_mib is None else int(min_return_mib)
        if (not force and int(free) >= (cache_trim_line_bytes() if line is None else int(line))) or int(returnable) < min_ret * MIB:
            return free, cache
        if not now_please and t - float(CACHE_TRIM["t"]) < (CACHE_TRIM_FORCE_MIN_S if force else CACHE_TRIM_PERIOD_S):
            return free, cache
        try:
            from flliper.srt import formhp_pdconc as _pdc

            if _pdc.side_read_active():
                CACHE_TRIM["skipped_side"] += 1
                if t - float(CACHE_TRIM.get("t_said", -1e9)) >= 60.0:
                    CACHE_TRIM["t_said"] = t
                    logger.info("FORMHP-CACHE-TRIM skipped while a side read runs (empty_cache's cudaFree is a device sync beside "
                                "the decode): driver free %d MiB under the line %d MiB, returnable estimate %d MiB; skipped=%d",
                                int(free) // MIB, cache_trim_line_bytes() // MIB, int(returnable) // MIB, CACHE_TRIM["skipped_side"])
                return free, cache
        except Exception:  # noqa: BLE001 -- no side module: no side read
            pass
        from flliper.srt.formhp_blocking_sync import nothing_owed

        if not nothing_owed():                   # (a kernel on the card waits for a word of this process: the same device sync would wait for it)
            return free, cache
        CACHE_TRIM["t"] = t
        t0 = _t.perf_counter()
        torch.cuda.empty_cache()
        ms = (_t.perf_counter() - t0) * 1e3
        free2, _tot = torch.cuda.mem_get_info()
        cache2 = int(torch.cuda.memory_reserved()) - int(torch.cuda.memory_allocated())
        CACHE_TRIM["n"] += 1
        CACHE_TRIM["mib"] += max(0, int(free2) - int(free)) // MIB
        if force:
            CACHE_TRIM["forced"] = int(CACHE_TRIM.get("forced", 0)) + 1
        logger.info("FORMHP-CACHE-TRIM driver free %d -> %d MiB (line %d MiB = near-OOM %d + user reserve %d + headroom), cache "
                    "%d -> %d MiB, returnable estimate %d MiB, empty_cache %.1f ms; trims=%d returned=%d MiB (the planner's free + "
                    "cache is unchanged; the allocator regrows what the next chunk needs)%s", int(free) // MIB, int(free2) // MIB,
                    cache_trim_line_bytes() // MIB, NEAR_OOM_MIB, user_reserve_bytes() // MIB, int(cache) // MIB, int(cache2) // MIB,
                    int(returnable) // MIB, ms, CACHE_TRIM["n"], CACHE_TRIM["mib"],
                    f" FORCED by CHUNK-FIT C1 (other-stream whole-free cache in the pass's avail; forced={CACHE_TRIM['forced']}, formhp-c1fix-1104)"
                    if force else "")
        return int(free2), int(cache2)
    except Exception as exc:  # noqa: BLE001 -- a reclaim never stops a pass
        logger.warning("FORMHP-CACHE-TRIM failed: %s: %s", type(exc).__name__, exc)
        return free, cache


#: formhp-c1streams-1104 (D1 lever C1) STREAM CENSUS of the general allocator cache. CHUNK-FIT counts
#: ``general = cache - graph-private - kept_free`` as avail; the caching allocator hands a free block only to an allocation on the block's OWN stream
#: (a wholly free segment of another stream comes back only through empty_cache or a FAILED cudaMalloc -- i.e. after driver-free ran out).
#: 230bp: "CHUNK-FIT rows=448 need=1015 avail=2042 (free 887 + cache 4411 - graph-private 2365)" -> NEAR-OOM free 327, cache 4970:
#: the pass took 560 MiB from the driver and the cache GREW by 559 -- the 2046 MiB "general" did not serve it. Four
#: FORMHP-CACHE-TRIM returns of ~2 GB each, the cache regrown by ~1.5-2 GB within 1-2 s (trims=41 returned=61442 MiB in 25 min).
#: The census reads the segments once (no trace ring, no device sync) and names the cache per stream: the pass's own stream, the others
#: (whole-free / split-free), the streams whose reserve grew since the last sample, the private pools' live free against the record.
STREAMS: Dict[str, Any] = {"t": -1e18, "n": 0, "us_sum": 0.0, "us_last": 0.0, "last": None, "prev": {}, "same": 0, "idle_due": False, "idle_n": 0, "idle_key": None}
#: a census at most this often unless the caller forces one (the snapshot is a walk of every segment on the scheduler thread)
STREAMS_PERIOD_DEFAULT_S = 5.0
#: streams named on the line (largest free first)
STREAMS_TOP = 3
#: a kept census this young stands in for a forced one (the forced census is itself limited to one per second); its own constant -- the forced
#: TRIM's rate limit (CACHE_TRIM_FORCE_MIN_S) is a different cost bound (review c1-d2b1 mutant MA7 coupled the two)
STREAMS_FRESH_S = 1.0


def streams_period_s() -> float:
    """``FLLIPER_FORMHP_CHUNK_STREAMS_PERIOD_S`` (default 5 s): the sampled census's period; <= 0 = off. The census costs one segment walk
    (``stats_us`` on the line; CHUNK-ROOM's snapshot_ms 2-7 ms at the same walk), so it is sampled, never per decide."""
    if not _switch("FLLIPER_FORMHP_CHUNK_STREAMS"):
        return 0.0
    return float(_env_num("FLLIPER_FORMHP_CHUNK_STREAMS_PERIOD_S", STREAMS_PERIOD_DEFAULT_S))


def stream_census(segments: Sequence[Any], device: Optional[int], own_stream: int, kept_ids: Optional[Iterable[Any]] = None) -> Dict[str, Any]:
    """Pure: the default pool's free bytes per stream of ``device``, split into wholly free segments (``whole``: empty_cache returns them) and
    free blocks inside segments that hold a live block (``split``: only an allocation on that stream can take them), the own stream's share
    against the rest, and the private pools' (graph / tag / kept pass pools) inactive bytes.

    formhp-om1-1113: with ``kept_ids`` (the kept pass pools' ids) the private bytes are also split -- ``graph_free`` = the graph / tag pools' inactive
    bytes WITHOUT the kept pass pools (the figure ``graph_private_free_bytes`` carries, read live instead of from the last record); None = the kept
    pools were not named, ``graph_free`` is None (no live figure)."""
    per: Dict[int, List[int]] = {}
    private = 0
    private_kept = 0
    private_split = 0                                             # .. of the graph / tag pools', what lies beside a live block
    kept_set = None
    if kept_ids is not None:
        kept_set = set()
        for k in kept_ids:
            try:
                kept_set.add(tuple(int(x) for x in k))
            except (TypeError, ValueError):
                continue
    for seg in segments or ():
        if device is not None and int(seg.get("device", device)) != int(device):
            continue
        total = int(seg.get("total_size", 0) or 0)
        active = int(seg.get("active_size", 0) or 0)
        free = max(0, total - active)
        if tuple(seg.get("segment_pool_id", (0, 0)) or (0, 0)) != (0, 0):
            private += free
            is_kept = False
            if kept_set:
                try:
                    is_kept = tuple(int(x) for x in seg.get("segment_pool_id")) in kept_set
                except (TypeError, ValueError):
                    pass
            if is_kept:
                private_kept += free
            elif active > 0:
                private_split += free
            continue
        st = int(seg.get("stream", 0) or 0)
        v = per.setdefault(st, [0, 0, 0])  # whole, split, reserved
        v[2] += total
        if active <= 0:
            v[0] += free
        else:
            v[1] += free
    own = per.get(int(own_stream), [0, 0, 0])
    others = {k: v for k, v in per.items() if k != int(own_stream)}
    return {
        "own_stream": int(own_stream), "own_whole": own[0], "own_split": own[1],
        "other_whole": sum(v[0] for v in others.values()), "other_split": sum(v[1] for v in others.values()),
        "other_streams": sum(1 for v in others.values() if v[0] + v[1] > 0),
        "top": sorted(((k, v[0] + v[1], v[0]) for k, v in others.items() if v[0] + v[1] > 0), key=lambda x: -x[1])[:STREAMS_TOP],
        "reserved": {k: v[2] for k, v in per.items()}, "whole_by": {k: v[0] for k, v in per.items()}, "private_free": private,
        "graph_free": (max(0, private - private_kept) if kept_set is not None else None), "graph_split": private_split,
    }


def _hex(stream: int) -> str:
    return "default" if int(stream) == 0 else hex(int(stream))


def streams_text(c: Mapping[str, Any], prev: Mapping[int, int], general: int, priv_record: int) -> str:
    """The census as one line (MiB)."""
    grew = sorted(((k, int(r) - int(prev.get(k, 0))) for k, r in c["reserved"].items() if int(r) - int(prev.get(k, 0)) >= 64 * MIB),
                  key=lambda x: -x[1])[:STREAMS_TOP]
    top = " ".join(f"{_hex(k)}:{f // MIB}/{w // MIB}" for k, f, w in c["top"]) or "-"
    gtxt = " ".join(f"{_hex(k)}:+{d // MIB}" for k, d in grew) or "-"
    own_free = int(c["own_whole"]) + int(c["own_split"])
    return (f"own={_hex(c['own_stream'])} own_free {own_free // MIB} MiB (whole {int(c['own_whole']) // MIB} split {int(c['own_split']) // MIB}) "
            f"other_free {(int(c['other_whole']) + int(c['other_split'])) // MIB} MiB (whole {int(c['other_whole']) // MIB} split "
            f"{int(c['other_split']) // MIB}) in {int(c['other_streams'])} stream(s) top[free/whole] {top} grew {gtxt} | general counted "
            f"{int(general) // MIB} MiB, of it on other streams whole {min(int(general), int(c['other_whole'])) // MIB} (no reuse before an "
            f"empty_cache / a failed cudaMalloc) | private pools free live {int(c['private_free']) // MIB} MiB vs record {int(priv_record) // MIB}")


def _census_key(torch_mod: Any, kept: Optional[Sequence[Any]], own: int) -> Optional[Tuple[Any, ...]]:
    """nemochonk-1222: what a census is a function of -- the allocator's event counters (``formhp_side_mem.alloc_stamp``), the stream it is taken for,
    the kept pools it splits off. None = no counters: every census is a new one."""
    try:
        from flliper.srt import formhp_side_mem as _sm

        stamp = _sm.alloc_stamp(torch_mod)
        return None if stamp is None else (stamp, int(own), tuple(tuple(int(x) for x in k) for k in (kept or ())))
    except Exception:  # noqa: BLE001 -- no side module / an unreadable pool id: a new census
        return None


def streams_idle() -> bool:
    """nemochonk-1222: the server just went fully idle (``Scheduler.on_idle``) -- the walk the next pass would pay before its first token is made NOW, while
    nobody waits; as long as nothing runs the allocator stays as it is and that pass finds the census current (:func:`_census_key`). Once per busy
    stretch: a decision arms it. True = a walk was made. Never raises."""
    if not STREAMS["idle_due"]:
        return False
    STREAMS["idle_due"] = False
    try:
        import torch

        if streams_period_s() <= 0:
            return False
        cache = int(torch.cuda.memory_reserved()) - int(torch.cuda.memory_allocated())
        n = int(STREAMS["n"])
        streams_sample(torch, int(general_cache_bytes(torch)), min(max(0, cache), graph_private_free_bytes()), idle=True)
        STREAMS["idle_n"] = int(STREAMS["idle_n"]) + int(STREAMS["n"]) - n
        from flliper.srt import formhp_pfpool as _pp_i

        _pp_i.snapshots_idle()                                                 # the kept pass pool's own list: the decision's other walk
        return int(STREAMS["n"]) > n
    except Exception as exc:  # noqa: BLE001 -- the next pass walks itself, as before
        _named_swallow("idle stream census", exc, "the next pass takes it")
        return False


def streams_sample(torch_mod: Any, general: int, priv_record: int, *, force: bool = False, now: Optional[float] = None,
                   log: bool = True, idle: bool = False) -> Optional[Dict[str, Any]]:
    """formhp-c1streams-1104: the sampled census (period :func:`streams_period_s`; ``force`` = a caller that needs it now, at most once per
    second). Returns the census dict (also kept in ``STREAMS['last']``) or None when not due / off / unreadable. Logs
    ``FORMHP-CHUNK-FIT STREAMS ...`` with the census's own price ``stats_us``. Never raises, never syncs the device."""
    import time as _t

    period = streams_period_s()
    if period <= 0:
        return None
    t = _t.monotonic() if now is None else float(now)
    gap = t - float(STREAMS["t"])
    if gap < (1.0 if force else period) and not idle:
        return None
    try:
        t0 = _t.perf_counter()
        own = int(torch_mod.cuda.current_stream().cuda_stream)
        try:  # formhp-om1-1113: the kept pass pools' ids split the private bytes (the live graph / tag figure ``graph_private_free_bytes`` reads)
            from flliper.srt import formhp_pfpool as _pp_k

            _kept = list(_pp_k.kept_pool_ids())
        except Exception:  # noqa: BLE001 -- no pool module: no live graph figure (the record stands)
            _kept = None
        key = _census_key(torch_mod, _kept, own)
        try:
            from flliper.srt.formhp_side_mem import returned_bytes

            back = returned_bytes(torch_mod)                      # ds41-1227: how much had gone back to the driver when this list was read (:func:`graph_private_refresh`)
        except Exception:  # noqa: BLE001 -- the census's age is not known then
            back = None
        last = STREAMS.get("last")
        if key is not None and last is not None and last.get("key") == key:
            # nemochonk-1222 (22.12.: 404 censuses in one boot, 5.6 ms each, nearly all of them before the first token of a turn that came after a pause):
            # not one block moved since the last census -- a new walk would list the same blocks. It is current; no walk, no line.
            STREAMS["same"] = int(STREAMS["same"]) + 1
            STREAMS["t"] = last["t"] = t
            last["t_snap"] = _t.monotonic()
            last["returned"] = back
            return last
        try:  # formhp-roundside-B1-1105: the side snapshot, a forced census only a young one (0.5 s)
            # nemochonk-1222: the idle one is there to be CURRENT at the next pass -- never a young list (c11: it got the list of the pass that had just ended,
            # which nothing may be measured against, and every next pass walked)
            segs, _how = _segments_snapshot(max_age_s=-1.0) if idle else _segments_snapshot(max_age_s=0.5) if force else _segments_snapshot()
        except TypeError:  # a replaced snapshot reader without the keyword (tests)
            segs, _how = _segments_snapshot()
        t_snap = _t.monotonic()
        if _how in ("side", "kept"):  # review A4: a side snapshot's own time (it may be older than this census)
            key = None   # nemochonk-1222: a young list, not the list of this moment -- no later census is measured against it
            try:
                from flliper.srt import formhp_side_mem as _sm_t

                t_snap = _sm_t.last_snapshot_t(_how) or t_snap
            except Exception:  # noqa: BLE001
                pass
        dev = int(torch_mod.cuda.current_device()) if hasattr(torch_mod.cuda, "current_device") else None
        c = stream_census(segs, dev, own, _kept)
        c["t_snap"] = float(t_snap)
        c["key"] = key
        c["returned"] = back
        us = (_t.perf_counter() - t0) * 1e6
    except Exception as exc:  # noqa: BLE001 -- an instrument
        _named_swallow("stream census", exc, "no FORMHP-CHUNK-FIT STREAMS line")
        return None
    STREAMS["t"] = t
    STREAMS["n"] = int(STREAMS["n"]) + 1
    STREAMS["us_sum"] = float(STREAMS["us_sum"]) + us
    STREAMS["us_last"] = us
    prev = dict(STREAMS["prev"])
    STREAMS["prev"] = dict(c["reserved"])
    c["t"] = t
    moved = _moved_since(STREAMS.get("idle_key"), key) if not idle else ""
    if idle:
        STREAMS["idle_key"] = key
    STREAMS["last"] = c
    if log:
        try:  # §85 FORMHP-POOLS: the same segment list, split per pool (general / kept pass pool / graph pools); no snapshot of its own
            from flliper.srt import formhp_pfpool as _pp
            from flliper.srt import formhp_pool_census as _pc

            _pc.sample(segs, dev, _pp.kept_pool_ids(), now=t)
        except Exception as exc:  # noqa: BLE001 -- an instrument
            _named_swallow("pool census", exc, "no FORMHP-POOLS line")
        logger.info("FORMHP-CHUNK-FIT STREAMS %s stats_us=%.0f (census %d, mean %.0f us; every %.1f s%s%s; formhp-c1streams-1104)",
                    streams_text(c, prev, general, priv_record), us, STREAMS["n"], float(STREAMS["us_sum"]) / max(1, int(STREAMS["n"])),
                    period, ", forced" if force else "", f"; taken while idle {STREAMS['idle_n'] + int(idle)}, still current {STREAMS['same']}x{moved}" if key else "")
    return c


def _moved_since(before: Any, now: Any) -> str:
    """nemochonk-1222: why the census taken while idle was not current any more -- the counters of ``formhp_side_mem.alloc_stamp`` that moved, once each."""
    if not before or not now:
        return ""
    try:
        from flliper.srt import formhp_side_mem as _sm

        diff = [f"{k}/{pool} +{b[0] - a[0]} -{b[1] - a[1]}" for i, (k, pool) in enumerate(_sm.STAMP_OF)
                for a, b in [(before[0][3 * i:3 * i + 2], now[0][3 * i:3 * i + 2])] if a != b]
        diff += ["the stream"] * (before[1] != now[1]) + ["the kept pools"] * (before[2] != now[2])
        return f" (moved since the idle one: {', '.join(diff)})" if diff else ""
    except Exception:  # noqa: BLE001 -- a word in a log line
        return ""


def c1_unreachable_bytes(general: int, pool_book: int, census: Optional[Mapping[str, Any]]) -> int:
    """formhp-c1fix-1104: the part of the fit's counted general cache a general-pool pass cannot take without first exhausting the driver:
    wholly free segments of OTHER streams. ``general - pool_book`` is the whole-free cache of every stream (the split-free bytes are already
    booked by ``pool_book``); the own stream's whole-free and every split-free byte are untouched -- so the price rises by exactly the
    unreachable bytes, never more. 0 without a census.

    ds41-1227: whatever of the other streams' split-free bytes ``pool_book`` does NOT hold is unreachable just the same. (Start 44 of the DeepSeek-V4.1, 27.12.: ``pool_book`` 0, because a growing kept
    pool had been taken off torch's figure that never held it -- ``formhp_pfpool.kept_split_free_bytes`` --, and 420 of 448 MiB beside live blocks of six other streams counted as room.) Only what goes beyond all of
    ``pool_book``: nothing is taken twice, whichever bytes it holds."""
    if census is None:
        return 0
    split = max(0, int(census.get("other_split", 0) or 0) - max(0, int(pool_book)))
    return max(0, min(int(general) - int(pool_book), int(census.get("other_whole", 0) or 0) + split))


def c1_booked_stream_whole(census: Optional[Mapping[str, Any]], own_stream: int) -> int:
    """formhp-c1fix-1104 v2 F4 (review c1-d2b1-review-1104): whole-free cache on the expert fill lane's stream that ``books`` already holds
    (``fill_transient_bytes`` returns the lane's measured pool ``fill_pool_bytes`` when it holds one) -- taken out of ``unreach`` so the cut does not
    book it twice. Bounded by the census's whole-free bytes on that stream and by the booked pool. 0 without a census, an executor, a held pool
    or a lane stream. The swap-staging streams (``books``' stage part) are private poll streams without a handle here: named, not resolved."""
    if not census:
        return 0
    try:
        from flliper.srt import formhp_kv_elastic as KE

        ex = KE.installed()
        lane = getattr(ex, "_fill_lane", None) if ex is not None else None
        held = int(getattr(ex, "fill_pool_bytes", 0) or 0) if ex is not None else 0
        st = getattr(lane, "stream", None) if lane is not None else None
        if held <= 0 or st is None:
            return 0
        sid = int(getattr(st, "cuda_stream", 0) or 0)
        if sid == int(own_stream):
            return 0
        whole = int((census.get("whole_by") or {}).get(sid, 0) or 0)
        return max(0, min(whole, held))
    except Exception:  # noqa: BLE001 -- no executor: nothing booked twice
        return 0


def c1_on() -> bool:
    """``FLLIPER_FORMHP_CHUNK_STREAMS_FIX`` (default ON; 0 = the fit counts every stream's cache as before)."""
    return _switch("FLLIPER_FORMHP_CHUNK_STREAMS_FIX")


#: formhp-c1fix-1104 counters: passes that relied on other-stream cache, forced trims that made it driver-free, cuts of avail instead, MiB cut
C1 = {"relied": 0, "trimmed": 0, "cut": 0, "cut_mib": 0, "no_census": 0}
#: a whole-free other-stream part below this is left alone (the allocator's own rounding / one small segment)
C1_MIN_MIB = 64


def user_reserve_bytes() -> int:
    """formhp-keepverify-1028: the user reserve the runtime lines leave free too:
    the hand-back's keep, the async fill's line and the swap staging's soft line stand ABOVE it (formb130 boot with
    reserve 640: "keeps 912 = line 400 + decode cache 512", card free 15 MiB at the staging OOM -- the reserve was a plan
    deduction only). 0 when unset or FLLIPER_FORMHP_HANDBACK_KEEP_RESERVE=0.

    Everybody holds it against the driver's free bytes, and what another program has taken is not free any more: so this is what of the reserve is LEFT beside what others hold (``registry.others``)."""
    if not _switch("FLLIPER_FORMHP_HANDBACK_KEEP_RESERVE"):
        return 0
    return user_reserve_left(int(_USER_RESERVE["bytes"]))


def user_reserve_left(reserve_bytes: int) -> int:
    """What of a reserve on this process's card still has to stay free beside what other programs hold there."""
    if int(reserve_bytes) <= 0:
        return 0
    from flliper.srt.registry.others import left

    return left(int(reserve_bytes))


def _env_num(name: str, default: float) -> float:
    """A Form B numeric env knob (environ.py EnvFloat; the variable itself when the env layer is not up)."""
    try:
        from flliper.srt.environ import envs

        return float(getattr(envs, name).get())
    except Exception:  # noqa: BLE001
        try:
            return float(os.environ.get(name, "") or default)
        except ValueError:
            return float(default)


def handback_fill_line_bytes() -> int:
    """formhp-keepverify-1028: the driver-free line the async fill's batch stays above: near-OOM + the user reserve + the side
    bookings (sampling verify + swap staging) -- everything of the hand-back's keep but the decode's own cache."""
    return NEAR_OOM_MIB * MIB + user_reserve_bytes() + handback_side_bytes()


def fill_line_bytes() -> int:
    """formhp-latte-1029 FILL STAGE FREE: the driver-free line the async fill's batch stays above NOW -- near-OOM + the user
    reserve + the sampling verify, and the swap staging's booked room only while a swap job is between plan and commit
    (``_swap_job_active``). formb176: with the staging booked always the line (1432 MiB) stood above the
    hand-back's keep (1408 MiB = the pre-lend card), so the fill ran at one expert per batch (0.77-1.19 GB/s, hand-back 3.5 s).
    The fill holds the cascade while it runs; a job staging beside it re-sizes its units to the room it has NOW
    (FLLIPER_FORMHP_SWAP_UNIT_RESIZE). Off (FLLIPER_FORMHP_FILL_STAGE_FREE=0): ``handback_fill_line_bytes``."""
    if not _switch("FLLIPER_FORMHP_FILL_STAGE_FREE") or _swap_job_active():
        return handback_fill_line_bytes()
    return NEAR_OOM_MIB * MIB + user_reserve_bytes() + decode_verify_bytes()


def handback_side_bytes() -> int:
    """formhp-keepverify-1028: what runs beside the decode right after a hand-back and is booked on top of its cache: the
    sampling verify + the swap staging room (the async fill leaves these free too: ``HostKvElastic._fill_batch_fit``)."""
    return decode_verify_bytes() + handback_stage_bytes()


def handback_keep_parts(general_cache: Optional[int]) -> dict:
    """formhp-keepverify-1028: the hand-back's keep by part (bytes): ``line`` (near-OOM, hard), ``regrow`` (the decode's cache
    the empty_cache hands the driver, capped at SWAP_DECODE_RESERVE_MIB), ``verify`` (sampling verify, geometry), ``stage``
    (the swap staging's booked room), ``reserve`` (the user reserve) and ``keep`` = their sum."""
    line = NEAR_OOM_MIB * MIB
    regrow = 0
    if general_cache is not None:
        try:
            from flliper.srt.layers.moe import formhp_swap_cascade as SC

            cap = int(SC.SWAP_DECODE_RESERVE_MIB) * MIB
        except Exception:  # noqa: BLE001 -- no cascade module: the same 512 MiB the cascade names
            cap = 512 * MIB
        regrow = max(0, min(int(general_cache), cap))
    verify = decode_verify_bytes()
    stage = handback_stage_bytes()
    reserve = user_reserve_bytes()
    return {"keep": line + regrow + verify + stage + reserve, "line": line, "regrow": regrow, "verify": verify,
            "stage": stage, "reserve": reserve}


_DENSE_OWED_SAID = [-1]


def pf2b_dense_owed_bytes() -> int:
    """formhp-pf2b-denseowed-1123 (74): the bytes the 5090 OWES its own dense weights -- released for a layer-bound PF2b episode
    (``formhp_pf2b_densefree.DenseFree``: the fixed weights of the layers the stage cards compute, 1.8-2.3 GiB), mapped back at the
    episode's end. While they are out, a give-back of the chunk room must leave them free; 0 outside an episode (one dict read while
    PF2b is not loaded).

    WHY. ``DenseFree.posten()`` has named this item for the Hauptverteiler since 10.11. ("pf2b_dense_owed") -- and nobody read it.
    Z1B99 (376b31229e) 23.11.: the request's prefill was done, the episode's put-back still ran (9.5 s), and the room's
    hand-back refilled the card meanwhile: "FORMHP-CHUNK-ROOM ... card free 4129 MiB pays 9406 of 9984 MiB; keeps 768 = line 400 +
    decode cache 512", "KVELASTIC fill ... promoted=3312 ... mib=8732.8 ... gbps=19.54" (0.47 s -- the records lay in the pinned
    ring). Two seconds later: "PF2B-DENSEFREE RELOAD FAILED ... released=1794MiB ... set_spans rc=-12 ... 26 segment(s) could not be
    mapped back", then 509 x "Xid 13 ... MMU Fault" on the 5090, "Fatal Python error: Aborted". In the boots before, the fill took
    seconds and the reload happened to come first. An OOM is a booking error -- the unbooked item is found and
    booked, no reserve is raised."""
    mod = sys.modules.get("flliper.srt.formhp_pf2b_densefree")
    if mod is None:
        return 0
    try:
        df = mod.get()
        if df is None or getattr(df, "resident", True):
            _DENSE_OWED_SAID[0] = -1
            return 0
        owed = int(float(getattr(df, "owed_mib", 0.0) or 0.0) * MIB)
    except Exception:  # noqa: BLE001 -- unreadable: nothing is claimed
        return 0
    if owed > 0 and _DENSE_OWED_SAID[0] != owed:
        _DENSE_OWED_SAID[0] = owed
        logger.info("FORMHP-CHUNK-ROOM the give-back keeps +%d MiB free for the PF2b episode's dense reload (the 5090's own weights, released for the episode, "
                    "owed until they are mapped back; formhp-pf2b-denseowed-1123)", owed // MIB)
    return max(0, owed)


def handback_keep_bytes(general_cache: Optional[int]) -> Tuple[int, int, int]:
    """formhp-handback-1027: the driver-free bytes the CHUNK ROOM's give-back leaves on the card -> ``(keep, line, regrow)``..

    The room is a LOAN of
    exactly the rows the prefill took; it goes back whole. 122ccbc2f planned the give-back to the corridor floor / the swap
    staging's booked room (``give_back_keep_bytes``: line 768 + decode cache 512 MiB) -- a PLAN target the card did not have
    before the loan, so 494-904 MiB stayed lent for good (formb98 d04fcaf41 "give 494 MiB (was 710) ... keeps 983";
    formb99 7c4dad035 "give 904 MiB (was 4054) ... keeps 1280" 802 MiB, never back; formb101 626).
    The 1-GB corridor is a plan target, at runtime soft; hard is only near-OOM. So the room's give-back keeps
    ``line`` = NEAR_OOM_MIB plus ``regrow`` = the general cache the preceding ``empty_cache`` hands the driver (measured before
    it), at most the decode's own reserve (SWAP_DECODE_RESERVE_MIB) -- the decode allocates that again within a round, which is a
    physical need, not a plan target. The older ``give_back_keep_bytes`` keeps its own line (formhp-leasecut-1109: the per-card lease that shared it is gone).

    formhp-keepverify-1028 (formb130 e4be11ce3 TP0, log lines 34145-34196): "keeps 912 = line 400 + decode cache 512",
    then the swap staging (job 1468, down to SWAP_HARD_MIB = 512 driver-free) and the decode's sampling verify ran beside each
    other into those 912 MiB: "card free 360 MiB", staging OOM at 152 MiB, scheduler OOM at 46 MiB (target probs, 6 x 8 x 248320
    x 4 B). Not a corridor target: the keep now also books the two consumers that physically run beside the decode right after
    the hand-back -- the sampling verify (``decode_verify_bytes``, geometry) and the swap staging room (``handback_stage_bytes``)
    -- ``keep = line + regrow + verify + stage`` (``handback_keep_parts``; the corridor floor stays out). The line and regrow
    are returned as before; the log names every part."""
    p = handback_keep_parts(general_cache)
    return int(p["keep"]), int(p["line"]), int(p["regrow"])


def _swap_hard_mib() -> int:
    try:
        from flliper.srt.layers.moe import formhp_swap_cascade as SC

        return int(SC.SWAP_HARD_MIB)
    except Exception:  # noqa: BLE001
        return NEAR_OOM_MIB


def _swap_job_active() -> bool:
    """formhp-ackroom-1028: a swap job between its plan and its commit (its staging holds the booked room on the card)."""
    try:
        from flliper.srt.layers.moe import formhp_swap_cascade as SC

        d = getattr(SC, "_INSTALLED", None)
        return d is not None and str(getattr(d, "state", "idle")) != "idle"
    except Exception:  # noqa: BLE001 -- no cascade: no job
        return False


def _stage_book_mib() -> int:
    """What the books keep for the exchange's packets now (main-1224: nothing before the first one lies on the card, ``formhp_swap_cascade.stage_unused``)."""
    try:
        from flliper.srt.layers.moe import formhp_swap_cascade as SC

        return int(SC.swap_stage_booked_mib())
    except Exception:  # noqa: BLE001
        return 0


def _swap_stage_conf_mib() -> int:
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    return int(SC.swap_stage_book_mib())


def _stage_unused() -> bool:
    try:
        from flliper.srt.layers.moe import formhp_swap_cascade as SC

        return bool(SC.stage_unused())
    except Exception:  # noqa: BLE001 -- no cascade: nothing to keep either way, the lines as before
        return False


def _keep_side_text(keep: int, line: int, regrow: int, short: bool = False) -> str:
    """formhp-keepverify-1028: the hand-back keep's side parts for the log (sampling verify + swap staging), '' when the keep
    holds none (the legacy plan line, or both switches off)."""
    side = int(keep) - int(line) - int(regrow)
    if side <= 0:
        return ""
    v, st, r = decode_verify_bytes(), handback_stage_bytes(), user_reserve_bytes()
    if v + st + r != side:  # a keep computed under other switches: the sum only
        return f" + side {side // MIB}"
    g = _VERIFY_GEOM
    geo = (f" [{g['seats']} seats x {g['rows']} rows x {g['vocab']} vocab x {g['prob_bytes']} B x {VERIFY_PROB_COPIES}]"
           if v > 0 and not short else "")
    return (f" + sampling verify {v // MIB}{geo} + swap staging {st // MIB}" + (f" + user reserve {r // MIB}" if r else "")
            + ("" if short else " MiB"))


def drop_prefill_ring() -> float:
    """formhp-arenaregrow-1029 RING DROP (FLLIPER_FORMHP_PF_RING_DROP, default on): the host cold stream's persistent prefill
    ring (``ColdStream._ring``: ``ring_groups(T)`` groups of ``wave`` expert slots, the deep ring from deep_ring_tokens rows on --
    CHUNK-FIT "ring 675" vs "ring 168") lives until a call that does NOT stream all (``ColdStream.end_round``, a routed prefill
    window) -- decode rounds never make that call, so after the last long prefill the deep ring stayed allocated through the
    whole decode: memory the arena's give-back could not map back (formb183k: 156 -> 143 slots/layer with the card at the
    physical floor, torch allocated +777 MiB over the pre-prefill decode; 183 +1663). The room's give-back after the last long
    prefill (cause prefill-done, no pass in flight) drops it before its empty_cache; the next stream-all window allocates it
    again. Returns the MiB dropped (0 = none / off)."""
    if not _switch("FLLIPER_FORMHP_PF_RING_DROP"):
        return 0.0
    try:
        # formhp-restore-1030 (port onto pdconc1b-ts-1029): a read forwarding on the prefill side thread streams through the same
        # cold stream -- its ring is never dropped under it; the next give-back (or routed window) drops it. Side reads are
        # launched from the scheduler thread, which runs this give-back, so none starts between this check and end_round.
        from flliper.srt import formhp_pdconc_tsafe as _ts

        if _ts.side_inflight():
            RING_DROP["side_skips"] += 1
            return 0.0
    except Exception:  # noqa: BLE001 -- no pdconc module: no side thread
        pass
    try:
        from flliper.srt.formhp_worker_forward import get_formhp_host_runtime

        cs = getattr(get_formhp_host_runtime(), "cold_stream", None)
    except Exception:  # noqa: BLE001 -- no host runtime (a peer, a unit context): nothing held here
        return 0.0
    ring = [*(getattr(cs, "_ring", None) or ()), *(getattr(getattr(cs, "routed", None), "bufs", None) or ())] if cs is not None else None   # (FORMHP-ROUTED-RING: a short pass that was given up)
    if not ring:
        return 0.0
    try:
        mib = sum(int(a.numel()) * int(a.element_size()) + int(b.numel()) * int(b.element_size()) for a, b in ring) / MIB
    except Exception:  # noqa: BLE001
        mib = 0.0
    try:
        cs.end_round()
    except Exception as exc:  # noqa: BLE001 -- named; the ring stays until the next routed window
        _named_swallow("ring_drop", exc, "the prefill ring stays allocated through the decode")
        return 0.0
    RING_DROP["drops"] += 1
    RING_DROP["mib"] += float(mib)
    return float(mib)


#: formhp-arenaregrow-1029: prefill rings dropped at the give-back (count, MiB summed; side_skips = kept for a side read in flight)
RING_DROP: Dict[str, float] = {"drops": 0, "mib": 0.0, "side_skips": 0}


def _drop_prefill_stages(stream: Any = None) -> Tuple[float, int]:
    """formhp-holder2-1029 (``formhp_arena_regrow.drop_prefill_stages``): (MiB, buffers) dropped. Never raises. ``stream``
    (formhp-handbackside-1105): event-ordered (record_stream) instead of after a device sync."""
    try:
        from flliper.srt import formhp_arena_regrow as AR

        return AR.drop_prefill_stages(stream=stream) if stream is not None else AR.drop_prefill_stages()
    except Exception:  # noqa: BLE001 -- the stages stay until the next give-back
        return 0.0, 0


def _prefill_stage_bytes() -> int:
    try:
        from flliper.srt import formhp_arena_regrow as AR

        return int(AR.stage_bytes())
    except Exception:  # noqa: BLE001
        return 0


def _arena_regrow(what: str, **kw: Any) -> None:
    """formhp-arenaregrow-1029 (``formhp_arena_regrow``): the lend's baseline, the settle clock, the owed-rest line. Never
    raises."""
    try:
        from flliper.srt import formhp_arena_regrow as AR

        if what == "lend":
            AR.note_lend()
        elif what == "prefill":
            AR.note_prefill()
        else:
            AR.note_owed(kw["ex"], kw["owed"], kw["free"], kw["floor"], kw.get("cache_left"), floor_why=kw.get("floor_why"))
    except Exception as exc:  # noqa: BLE001 -- an instrument never breaks the room
        _named_swallow("arena_regrow", exc, "no FORMHP-ARENA-REGROW line")


def _owed_alloc(what: str, owed: int) -> None:
    """formhp-hostfill-1028 FORMHP-OWED-ALLOC (``formhp_owed_alloc``): the first lend arms the allocation history, the first
    owed rest >= OWED_MIN_MIB names the live allocation sites. Never raises."""
    try:
        from flliper.srt import formhp_owed_alloc as OA

        if what == "lend":
            OA.on_lend()
        elif what == "back":
            OA.on_back()  # formhp-handbacktick-1030: the window ends at a full give-back too
        else:
            OA.on_owed(owed)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _kept_release_bytes(resid: int) -> int:
    """formhp-outtrace-1101 KEPT RELEASE CREDIT (FLLIPER_FORMHP_ROOM_KEPT_RELEASE_CREDIT, default on): at the lend's end (cause
    prefill-done) the give-back releases the kept pass pools BEFORE its empty_cache (formhp_pfpool.release), so their wholly free segments
    reach the driver in that very call -- but the estimate that decides whether the give-back runs at all counted them only as the
    residue the last empty_cache could not return (``_cache_resid``: a live pool's segments never go back). The room then waited for VRAM
    the pool it would drop holds: INT4 formb230a (boot_..._1101_065302) "keep 2400 MiB for a 0-row chunk ... card free 749 MiB -
    keep 1664 ... pays no row back yet (waits 2 s) cause=prefill-done" beside {chunk room lent 2400, kept pass pool 2698} and NEAR-OOM
    305-333 MiB through the bs6 decode. Credited: the kept pools' wholly free bytes, at most the residue (never counted twice)."""
    if not _switch("FLLIPER_FORMHP_ROOM_KEPT_RELEASE_CREDIT"):
        return 0
    try:
        from flliper.srt import formhp_pfpool as _pp

        return max(0, min(int(_pp.kept_whole_free_bytes()), int(resid)))
    except Exception:  # noqa: BLE001 -- no pool module: no credit
        return 0


def _host_general_cache() -> Optional[int]:
    """The caching allocator's general (non-graph-pool) cache on the current card, None when it cannot be read."""
    try:
        import torch

        from flliper.srt.layers.moe import formhp_swap_cascade as SC

        return SC._general_cache_bytes(torch.device("cuda", torch.cuda.current_device()))
    except Exception as exc:  # noqa: BLE001
        _named_swallow("general_cache", exc, "the give-back keeps the plan line without the cache part")
        return None


# ---------------------------------------------------------------------------------------------------------------------------
# formhp-alloccache-1028: the cache the hand-back's empty_cache cannot return
# ---------------------------------------------------------------------------------------------------------------------------
#: free blocks of the default pool smaller than this are not credited (the decode's / the sampling verify's tensors need
#: them contiguous: 6 seats x 8 rows x 248320 vocab x 4 B = 45 MiB a copy)
CACHE_CREDIT_MIN_BLOCK_MIB = 64
#: the hand-back's synchronize + empty_cache, measured (the CHUNK-ROOM line names the call's ms and the running counters)
EMPTY_CACHE_STATS: Dict[str, float] = {"calls": 0, "sync_ms": 0.0, "empty_ms": 0.0, "snap_ms": 0.0, "max_ms": 0.0,
                                       "skipped": 0, "credit_mib": 0.0, "snap_fast": 0, "snap_full": 0, "snap_skipped": 0}


#: formhp-outofrun-1108: room() calls for a 0-row chunk with nothing lent (skipped at once) and 0-row grows refused (guard, Soll 0)
ZERO_ROW: Dict[str, int] = {"skips": 0, "grow_refused": 0}


def room_snapshot_fast_on() -> bool:
    """formhp-handbacktick-1030 FLLIPER_FORMHP_ROOM_SNAPSHOT_FAST (default on): ``resident_cache_free_bytes`` reads the segments
    without the allocation-history trace ring, capped by reserved - allocated. 0 = the full ``memory_snapshot()`` (Notaus)."""
    return _switch("FLLIPER_FORMHP_ROOM_SNAPSHOT_FAST")


def _driver_free(torch: Any) -> Tuple[int, int]:
    """formhp-roundside-B1-1105: ``(free, total)`` of the driver for a round-path decision -- ``formhp_side_mem.driver_free`` (the side
    sample less the allocator's reserved growth since; direct when stale or after a VMM change), the direct read without the module."""
    try:
        from flliper.srt import formhp_side_mem as _sm

        return _sm.driver_free(torch)
    except Exception:  # noqa: BLE001
        f, t = torch.cuda.mem_get_info()
        return int(f), int(t)


def _segments_snapshot(max_age_s: Optional[float] = None) -> Tuple[Any, str]:
    """formhp-roundside-B1-1105: the segment list for the round path -- the side thread's snapshot (``formhp_side_mem.segments``: young, no
    VMM change / trim since) when FLLIPER_FORMHP_SIDE_MEM is on, else the direct read below. ``max_age_s`` tightens the age bound."""
    try:
        from flliper.srt import formhp_side_mem as _sm

        if _sm.mem_on() and _sm.LAST.sample is not None:
            return _sm.segments(max_age_s=max_age_s)
    except Exception:  # noqa: BLE001 -- no side module: the direct read
        pass
    return _segments_snapshot_direct()


def _segments_snapshot_direct() -> Tuple[Any, str]:
    """formhp-handbacktick-1030: the allocator's segment list for ``resident_cache_free_bytes``. The credit reads only the
    segments' blocks (state / size / pool / stream / device) -- never ``device_traces``, the ring FORMHP-OWED-ALLOC fills with
    python stacks once armed (200000 entries: the 218-492 ms of formb205/206). ``include_traces=False`` (torch >= 2.9,
    "lightweight/fast snapshot") drops exactly that ring; the segments and blocks are the same objects the full call lists.
    Returns (segments, "fast" | "full")."""
    import torch

    if room_snapshot_fast_on():
        try:
            return torch.cuda.memory_snapshot(include_traces=False), "fast"
        except TypeError:  # a torch without the keyword: the full snapshot
            pass
    return torch.cuda.memory_snapshot(), "full"


def _cache_free_cap(device: Optional[int]) -> Optional[int]:
    """formhp-handbacktick-1030: reserved - allocated of ``device`` (one raw stats call) -- every free block of every pool and
    stream together; the credit can never exceed it. None when unreadable (no cap)."""
    try:
        import torch

        from flliper.srt.layers.moe import formhp_swap_cascade as SC

        dev = torch.device("cuda", int(device) if device is not None else torch.cuda.current_device())
        return max(0, int(SC.alloc_cache_bytes(dev)))
    except Exception:  # noqa: BLE001 -- unreadable: the snapshot's own sum
        return None


def resident_cache_free_bytes(snapshot: Optional[Sequence[Any]] = None, *, device: Optional[int] = None,
                              stream: Optional[int] = None, min_block: int = CACHE_CREDIT_MIN_BLOCK_MIB * MIB) -> int:
    """formhp-alloccache-1028: free blocks (>= ``min_block``) left inside DEFAULT-pool segments after ``empty_cache`` -- cache
    the driver cannot get back (a live block pins its segment: empty_cache "releases all unused cached memory", PyTorch CUDA
    notes) but that every eager allocation of ``stream`` takes first (the caching allocator reuses a block only on its own
    stream). Graph / tag PRIVATE pools (``segment_pool_id`` != (0, 0)) are never counted: no eager allocation can take them
    and nothing here touches them. 0 when the snapshot cannot be read.

    formhp-handbacktick-1030: without a given ``snapshot`` the segments come from ``_segments_snapshot`` (no trace ring with
    FLLIPER_FORMHP_ROOM_SNAPSHOT_FAST) and the sum is capped by reserved - allocated (``_cache_free_cap``): never more credit
    than the full snapshot's, never more than the allocator holds free."""
    try:
        cap = None
        if snapshot is None:
            snapshot, form = _segments_snapshot()
            EMPTY_CACHE_STATS["snap_" + form] = EMPTY_CACHE_STATS.get("snap_" + form, 0) + 1
            if form != "full":  # formhp-roundside-B1-1105: a side snapshot is capped by the allocator's free bytes NOW (nemochonk-1222: and a kept one)
                cap = _cache_free_cap(device)
        tot = 0
        for seg in snapshot:
            if device is not None and int(seg.get("device", device)) != int(device):
                continue
            if tuple(seg.get("segment_pool_id", (0, 0)) or (0, 0)) != (0, 0):
                continue
            if stream is not None and int(seg.get("stream", stream)) != int(stream):
                continue
            for b in seg.get("blocks", ()):
                if b.get("state") == "inactive" and int(b.get("size", 0)) >= int(min_block):
                    tot += int(b["size"])
        return int(tot) if cap is None else min(int(tot), int(cap))
    except Exception as exc:  # noqa: BLE001 -- no credit
        _named_swallow("resident_cache", exc, "no credit: the give-back keeps the decode cache in driver-free VRAM")
        return 0


#: formhp-roomstand-1028 (qwen_last_nf_1028_4.md (1)): a swallowed exception of a chunk-fit probe, by name -- counted per probe,
#: logged the first time and every 1024th (a silent 0 / None here makes the give-back keep more and the next chunk narrower)
SWALLOWED: Dict[str, int] = {}


def _named_swallow(what: str, exc: BaseException, effect: str) -> None:
    n = SWALLOWED.get(what, 0) + 1
    SWALLOWED[what] = n
    if n == 1 or n % 1024 == 0:
        logger.warning("FORMHP-CHUNK-FIT probe %s failed (%s: %s) n=%d -- %s", what, type(exc).__name__,
                       str(exc).strip().splitlines()[0][:200] if str(exc).strip() else "", n, effect)


def eager_keep_credit(regrow: int, verify: int, resident_free: int) -> int:
    """formhp-alloccache-1028: the part of the hand-back keep that the resident cache serves -- only the EAGER parts (the
    decode's own cache regrowth and the sampling verify), never the near-OOM line, the swap staging (it gates on driver-free
    VRAM itself, formb130) or the user reserve."""
    return max(0, min(int(regrow) + int(verify), int(resident_free)))


def saved_chunks(remaining: int, rows_fit: int, target: int, page: int) -> int:
    """Prefill chunks a room for ``target``-row chunks saves against ``rows_fit``-row chunks over ``remaining`` rows."""
    rem = max(0, int(remaining))
    fit, tgt = max(int(page), int(rows_fit)), max(int(page), int(target))
    return -(-rem // fit) - (-(-rem // tgt))


# formhp-basaltpf-1029 EVEN CHUNKS -- Basalt's prompt chunk rule (b9f9b125 src/program/multi_gpu_plan.cpp:322-336
# ``prompt_one_card_chunks``: parts = ceil(tokens / cap), width = ceil(tokens / parts) on the 256-token grid; generate.cpp lend():
# "the fewest equal parts of at most this size, never a small tail"). Here the cap is the chunk that FITS now (FORMHP-CHUNK-FIT),
# the grid is the page, and one exception is measured on this engine: a greedy tail of at most ``even_tiny_rows()`` rows runs in a
# captured prefill graph bucket (formb183l: 35-row tails 194-280 ms gpu) and is cheaper than widening every part (a 93-1123-row
# eager chunk costs 452-928 ms, the line's fixed part a = 577 ms) -- that tail is kept.
EVEN_TINY_ROWS_DEFAULT = 256


#: ds41-1227: how many of a prompt's last rows the running model's upper blocks compute (:func:`set_prompt_end`); 0 = no model said so: every part of a prompt goes through every block
PROMPT_END: Dict[str, int] = {"rows": 0}


def set_prompt_end(rows: int) -> None:
    """ds41-1227: the running model's upper blocks compute a prompt's last ``rows`` rows alone. The part of the prompt that holds all of them runs these blocks, the parts before it skip them; behind a shorter
    last part the one before it runs them as well. So such a model has no cheap small rest, whatever fits: DeepSeek-V4.1, start 37: 5985 rows were left, 5842 fitted, the 143 behind them took 1886 ms,
    and for their sake the 5842 loaded 1612 experts of the upper blocks out of the host's RAM."""
    PROMPT_END["rows"] = max(0, int(rows))


def prompt_end_rows() -> int:
    """:data:`PROMPT_END`; 0 as well where the threshold of the small tail was set by hand (:func:`even_tiny_rows`): the rule is the hand's then."""
    try:
        from flliper.srt.environ import envs

        if envs.FLLIPER_FORMHP_CHUNK_EVEN_TINY_ROWS.is_set():
            return 0
    except Exception:  # noqa: BLE001 -- no env layer: nothing was set
        pass
    return PROMPT_END["rows"]


def even_tiny_rows() -> int:
    """``FLLIPER_FORMHP_CHUNK_EVEN_TINY_ROWS`` (default 256): the largest greedy tail the even rule keeps; none for a model whose small rest is dear (:func:`set_prompt_end`)."""
    return 0 if prompt_end_rows() > 0 else max(0, int(_env_num("FLLIPER_FORMHP_CHUNK_EVEN_TINY_ROWS", float(EVEN_TINY_ROWS_DEFAULT))))


def prompt_width(rem: int, fit: int, page: int) -> Tuple[int, int, int, str]:
    """:func:`even_width` for the running model. ds41-1227, behind :func:`set_prompt_end` ("ahead"): as many parts, but not at the edge -- this one takes half of what fits beyond its equal share, so that the rest
    still fits when the card has a little less for it, and leaves the last part the rows it has to hold. Starts 35 to 37, the second prompt of 11 970 rows: 8192, 7679 and 6585 fitted, 5985 were taken, then 5572,
    5973 and 5842 fitted -- a third pass each time. It asks for no more room: a prompt's last part holds 0.65 to 0.79 MiB a row there, the first 0.54 to 0.65, and the last is the narrower one now."""
    w, n, last, rule = even_width(rem, fit, page, even_tiny_rows())
    end, page = prompt_end_rows(), max(1, int(page))
    if rule != "even" or end <= 0:
        return w, n, last, rule
    want = min(w + (int(fit) - w) // 2, (int(rem) - end) // (n - 1)) // page * page
    rest = int(rem) - (n - 1) * want
    return (want, n, rest, "ahead") if 0 < want != w and rest <= int(fit) else (w, n, last, rule)


def even_width(rem: int, fit: int, page: int, tiny: int) -> Tuple[int, int, int, str]:
    """``(width, parts, last, rule)`` for reading ``rem`` rows in chunks of at most ``fit`` rows: the fewest parts
    (ceil(rem / fit)), equal and page-ceiled ("even"); the greedy ``fit`` when its tail is at most ``tiny`` rows ("tiny-tail"),
    when ``rem`` fits whole ("one"), or when page rounding would leave a tail of at most ``tiny`` rows ("greedy"). ``last`` =
    the last part's rows; parts x width >= rem, (parts - 1) x width < rem, width <= fit. A part that is not the last is whole pages, whatever ``fit`` is (experts-1225: the width
    that is taken over from the end of another prompt is no number of pages)."""
    rem, fit, page, tiny = int(rem), max(1, int(fit)), max(1, int(page)), max(0, int(tiny))
    if rem <= fit:
        return fit, 1, max(0, rem), "one"
    fit = fit // page * page or fit
    parts = -(-rem // fit)
    tail = rem - (parts - 1) * fit
    if tail <= tiny:
        return fit, parts, tail, "tiny-tail"
    w = min(fit, -(-(-(-rem // parts)) // page) * page)
    n = -(-rem // w)
    last = rem - (n - 1) * w
    if n > parts or last <= tiny:  # page rounding ate the evenness (only at widths of a few pages): greedy
        return fit, parts, tail, "greedy"
    return w, n, last, "even"


def chunks_eff(rem: int, width: int, tiny: int) -> int:
    """Chunks of ``width`` rows over ``rem`` rows, a last one of at most ``tiny`` rows counted as none (it rides a prefill graph
    bucket, formhp-basaltpf-1029)."""
    rem, width = max(0, int(rem)), max(1, int(width))
    n = -(-rem // width)
    if n >= 2 and rem - (n - 1) * width <= int(tiny):
        n -= 1
    return n


def plan_text(width: int, parts: int, last: int) -> str:
    """``16384x2+35`` / ``8256+8163`` / ``16419``: a chunk plan for the log."""
    if parts <= 1:
        return f"{int(last)}"
    if int(last) == int(width):
        return f"{int(width)}x{int(parts)}"
    return (f"{int(width)}x{int(parts) - 1}" if parts > 2 else f"{int(width)}") + f"+{int(last)}"


#: formhp-basaltpf-1029: the boot self-test's table -- (rest, fit, page, tiny, expected (width, parts, last, rule)); the formb183l
#: cases first, then the P3 cap > 16384 shapes and the edge rows
EVEN_SELFTEST: Tuple[Tuple[int, int, int, int, Tuple[int, int, int, str]], ...] = (
    (32803, 16384, 64, 256, (16384, 3, 35, "tiny-tail")),   # rep1 chunk 1 (was 16384, then 15296 + 1123)
    (16419, 15296, 64, 256, (8256, 2, 8163, "even")),       # rep1 chunk 2 without the top-up (was 15296 + 1123)
    (32803, 12480, 64, 256, (10944, 3, 10915, "even")),     # rep0 chunk 1 (was 12480 + 9728 + 10560 + 35)
    (16419, 16384, 64, 256, (16384, 2, 35, "tiny-tail")),   # the 16k latte prompt under a 16384 cap
    (32803, 18944, 64, 256, (16448, 2, 16355, "even")),     # a 32k rest with a room past 16384 rows (P3 cap)
    (32803, 32768, 64, 256, (32768, 2, 35, "tiny-tail")),
    (8226, 16384, 64, 256, (16384, 1, 8226, "one")),
    (70000, 4096, 64, 256, (3904, 18, 3632, "even")),       # a long rest at a narrow fit: 18 equal parts, no 368-row tail
    (2000, 640, 64, 256, (640, 4, 80, "tiny-tail")),
    (10051, 9810, 64, 256, (5056, 2, 4995, "even")),        # experts-1225: a fit that is no number of pages (was 9810 + 241)
    (3393, 1697, 64, 256, (1664, 3, 65, "tiny-tail")),      # ... and by the even rule (was 1697 + 1696)
)


def even_selftest() -> Tuple[bool, str]:
    """formhp-basaltpf-1029: the even rule against its table AND its invariants (the parts cover the rest exactly, every part
    within the fit and of whole pages, the fewest parts, a kept tail never above ``tiny``); ``(ok, text)``."""
    bad = []
    for rem, fit, page, tiny, want in EVEN_SELFTEST:
        got = even_width(rem, fit, page, tiny)
        w, n, last, rule = got
        cover = (n - 1) * w + last == rem and 0 < last <= w and w <= max(fit, 1)
        fewest = n == -(-rem // (fit // page * page or fit)) if rem > fit else n == 1
        tail_ok = rule != "tiny-tail" or last <= tiny
        whole = n == 1 or fit < page or w % page == 0
        if got != want or not (cover and fewest and tail_ok and whole):
            bad.append(f"({rem},{fit})->{got} want {want}")
    ok = not bad
    text = ("cases=" + ",".join(f"{r}@{f}:{plan_text(*even_width(r, f, p, t)[:3])}" for r, f, p, t, _ in EVEN_SELFTEST[:6])
            + (" PASSED" if ok else " FAILED " + "; ".join(bad)))
    return ok, text


def cache_limit(req, n: int) -> int:
    """How many of a prompt's ``n`` tokens the admission takes from the cache at the most (``Req.init_next_round_input``), whatever the cache holds of it: who asks for the log probabilities of the prompt's own
    tokens has every one of them computed from the first he asks for (``_compute_max_prefix_len``), and one whose tokens carry embeddings of its own shares nothing. (A streaming session's request loses the wish
    there, and its last token is computed whatever is cached: neither is a limit here.)"""
    if getattr(req, "positional_embed_overrides", None) is not None:
        return 0
    first = getattr(req, "logprob_start_len", None)
    if getattr(req, "return_logprob", False) and first is not None and 0 <= int(first) < int(n) and not getattr(getattr(req, "session", None), "streaming", False):
        return int(first)
    return int(n)


def fill_rows(req) -> int:
    """How many tokens a request is read with from the first on: its question, and behind it what it has said if it was retracted (``formhp_kvstream.req_end_len``, the same figure the staging buffers are booked with). Whoever
    counts what is left of a prompt counts from here: by the question alone the piece in which it ends and the answer begins was priced as its last few rows."""
    from flliper.srt.formhp_kvstream import req_end_len

    return req_end_len(req)


def rest_rows(req) -> int:
    """The rows a prompt still has that is being read (``chunked_req``): behind what its passes have computed."""
    return fill_rows(req) - len(req.prefix_indices)


def uncached_rows(req) -> int:
    """formhp-hostslots-1026: rows a waiting request still has to PREFILL -- its prompt less what the radix / host cache
    already holds. formb69: an 86848-token prompt that came almost whole from L2/L3 (``#1433 L3->L2 fill``) was
    counted as 87126 rows to prefill, and the chunk room took 4.1 GiB of host slots for 16384-row chunks of it. The match
    of the last schedule pass is read (device prefix, host hit, matched count); without one the whole prompt counts.
    Never more than the prompt, never below 0. For a WAITING request: what one that is being read still has to read is its prompt less what it holds.

    ds41-1229: and never more cached than the admission takes (:func:`cache_limit`). A text of 4 097 tokens asked with the log probabilities of all of them, read once before: 4 096 of it are in the tree, so the pass
    was priced for 64 rows, 16 levels of lent experts stayed beside it -- and it read all 4 097. The card was full in its first block, and the server's end."""
    ids = getattr(req, "origin_input_ids", None)
    n = fill_rows(req) if ids is not None else 0
    try:
        dev = len(req.prefix_indices) if getattr(req, "prefix_indices", None) is not None else 0
    except TypeError:
        dev = 0
    host = int(getattr(req, "host_hit_length", 0) or 0)
    matched = int(getattr(req, "num_matched_prefix_tokens", 0) or 0)
    # nemochonk-1222: the disk tier brought the prompt's prefix back to this depth AFTER that match (formhp_l3d holds it in the tree until the request is seated).
    # c12: 208 862 of 208 896 tokens restored, the pass forecast as 208 896 rows without a prefix -- booked for 8192, ran 34, its picks (41 MiB) unbooked
    matched = max(matched, int(getattr(req, "_l3d_depth", 0) or 0))
    # max, not sum: after the load-back the device prefix already CONTAINS the host part (schedule_batch cache breakdown).
    # formhp-roomflap-1028 (formb143 6c27ba5a8 "give 3904 MiB (was 2284) for a 16384-row chunk (fits 3072, remaining
    # 19663)" for rid 32bb2765: prompt 132047, device prefix 18944 (the agents' shared system prefix), host extent 112384 ->
    # "Prefill batch #new-token: 719, #cached-token: 131328"; 24 of 37 room grows were lent for prefills of
    # 195-2498 rows that fit without the room, 5 more for requests the admission then refused): BEFORE the load-back the
    # device prefix and the host hit are DISJOINT (the X-GATE's ``total - len(prefix_indices) - host_hit_length``). A load-back
    # makes the device prefix cover the host part, so a device prefix SHORTER than the host hit can only be the disjoint state
    # -- summed. A device prefix at least as long as the host hit stays the max (ambiguous: the earlier count, never less).
    # ``num_matched_prefix_tokens`` (device + host at the policy's match) is written only by match_prefix_for_req, not by
    # init_next_round_input, so it can be stale -- it stays a floor, never the only term.
    cached = dev + host if host > dev else max(dev, host)
    # formhp-roomflap-1028 (formb143: "give 3904 MiB (was 1966) for a 16384-row chunk (fits 1664, remaining
    # 135978|132230)" -> "#988 LOADBACK rid=eef3922b prefix moved to 154752" and a 134-token prefill): a registered store read
    # (scheduler ``prefetch_from_storage``: ``_prefetch_registered_prefix_len`` = its start, ``_prefetch_span_tokens`` = its span)
    # brings the prompt to start + span before the request is admitted -- while it reads the adder skips the request
    # (prefetch_pending), once it is done the request's match is one pass stale. The read's target counts as cached; a short
    # read leaves a narrow first chunk, and the chunked request's exact rest takes the room from the next pass on.
    try:
        span = int(getattr(req, "_prefetch_span_tokens", 0) or 0)
        start = int(getattr(req, "_prefetch_registered_prefix_len", 0) or 0)
    except (TypeError, ValueError):
        span = start = 0
    if span > 0:
        # formhp-latte-1029 READ CREDIT BY PROBE: the read's target counts only as far as the store's probe says it holds
        span = _read_credit(req, span)
        cached = max(cached, min(n, start + span))
    # qwen-1224 (FORMHP-STATE-ONLY): the K/V stands in the tree and only its state is on the way from the disk (scheduler ``_prefetch_kvcache``; the store read waits behind it, so no span speaks for it). It counts as there: 47 new
    # tokens behind a text of 172 000 are no prompt that needs a room. Where no state comes, the exact rest takes the room from the next pass on, as behind a short store read.
    d = getattr(req, "__dict__", None) or {}
    if d.get("_prefetch_owed") and d.get("_aor_flow") is not None:
        cached = max(cached, min(n, int(d["_aor_flow"][0])))
    return max(0, n - min(max(cached, matched), cache_limit(req, n)))


#: formhp-latte-1029: the Form B host's tree cache (``register_tree_cache``, from the scheduler hook) -- where a request's
#: in-flight store read (``ongoing_prefetch[rid].operation``) and its outcome (``prefetch_loaded_tokens_by_reqid``) are read
_TREE_CACHE: Dict[str, Any] = {"tc": None}
#: formhp-latte-1029: reads whose probe decided the credit (``hit``), probe waits (``wait``) and their summed ms
READ_CREDIT = {"hit": 0, "zero": 0, "wait": 0, "wait_ms": 0.0, "unprobed": 0, "untracked": 0}


def register_tree_cache(tc: Any) -> None:
    _TREE_CACHE["tc"] = tc


def _probe_wait_ms() -> float:
    try:
        from flliper.srt.environ import envs

        return max(0.0, float(envs.FLLIPER_FORMHP_ROOM_PROBE_WAIT_MS.get()))
    except Exception:  # noqa: BLE001 -- env layer not up
        try:
            return max(0.0, float(os.environ.get("FLLIPER_FORMHP_ROOM_PROBE_WAIT_MS", "") or 30.0))
        except ValueError:
            return 30.0


def _read_credit(req, span: int) -> int:
    """formhp-latte-1029 READ CREDIT BY PROBE (FLLIPER_FORMHP_ROOM_READ_PROBE, default on): the tokens of a registered store
    read that count as cached for the chunk room -- the whole span (formb143) only until the store's probe answered; then
    at most its ``probed_hit_tokens`` (the group-MIN claim the read lands), after the read the tokens it loaded, and none once the
    read is neither tracked nor owed a re-issue (formhp-readcredit-1102, see the no-record branch).

    formb177 (3fb5fc7ba, ``boot_..._1029_012221``) rid f64795b4: every fresh prompt is read from the store (its
    host node is the root, ``locally_eligible``), ``#1472 READ-TRACE asked=64 readable=0 why=no-file`` / ``PDFLIP-CLAIM-SHORT
    claimed=0`` -- the probe answered 0 -- yet the span counted as cached, so the first pass lent no room ("CHUNK-FIT rows=256",
    no CHUNK-ROOM line) and ran 256 rows (466 ms), the room came one pass later ("give 2460 MiB ... fits 256, remaining
    3873"). Basalt sizes the lend before the first chunk (serve/loans.cpp plan_lend + request_chunk). A read whose probe has
    not answered yet is waited for at most FLLIPER_FORMHP_ROOM_PROBE_WAIT_MS once per request (a file-index lookup on the
    prefetch thread; with the timeout policy the adder runs the request only once the probe answered); still open: the
    span as before. No tree cache registered / switch off: the span as before."""
    if not _switch("FLLIPER_FORMHP_ROOM_READ_PROBE"):
        return int(span)
    tc = _TREE_CACHE["tc"]
    if tc is None:
        return int(span)
    rid = getattr(req, "rid", None)
    try:
        ent = (getattr(tc, "ongoing_prefetch", None) or {}).get(rid)
    except Exception:  # noqa: BLE001 -- unreadable: the span as before
        return int(span)
    if ent is None:
        rec = (getattr(tc, "prefetch_loaded_tokens_by_reqid", None) or {}).get(rid)
        if rec is None:
            # formhp-readcredit-1102: no read tracked = neither in flight nor finished-unpopped. A read that is DECLINED
            # (PREFETCH-DEFER-FALLBACK) or whose outcome the adder already TOOK (``pop_prefetch_loaded_tokens`` right before
            # ``init_next_round_input``: what it loaded is in the match now) brings no more rows; counting its stamped span
            # (``_prefetch_span_tokens`` / ``_prefetch_registered_prefix_len`` are never revised) as cached read a request that
            # still had 208573 rows to prefill as 0 (230t e250893e, 262k prompt). Only a read whose RE-ISSUE is owed (the
            # deferral mark stands) still comes: the span as before.
            if getattr(req, "prefetch_deferred", None) is not None:
                return int(span)
            READ_CREDIT["untracked"] += 1
            import time as _t

            now = _t.monotonic()
            if now - float(READ_CREDIT.get("_line_t2", -1e9)) >= 30.0:
                READ_CREDIT["_line_t2"] = now
                logger.info("FORMHP-ROOM-READ rid=%s store read span %d counts 0 cached for the chunk room (read not tracked: "
                            "taken by the admission or declined) -- untracked=%d (line every 30 s)", rid, int(span),
                            READ_CREDIT["untracked"])
            return 0
        try:
            loaded = int(getattr(rec, "materialized", rec) or 0)
        except (TypeError, ValueError):
            return int(span)
        return max(0, min(int(span), loaded))
    op = getattr(ent, "operation", None)
    if op is None:
        try:
            op = ent[3]
        except Exception:  # noqa: BLE001
            return int(span)
    hit = getattr(op, "probed_hit_tokens", None)
    if hit is None and not getattr(req, "_formhp_probe_waited", False):
        try:
            req._formhp_probe_waited = True
        except Exception:  # noqa: BLE001 -- a slotted stub: wait anyway, once per call
            pass
        import time as _t

        wait_s = _probe_wait_ms() / 1e3
        t0 = _t.monotonic()
        while hit is None and _t.monotonic() - t0 < wait_s:
            _t.sleep(0.001)  # the probe runs on the prefetch thread; the GIL is released here
            hit = getattr(op, "probed_hit_tokens", None)
        READ_CREDIT["wait"] += 1
        READ_CREDIT["wait_ms"] += (_t.monotonic() - t0) * 1e3
    if hit is None:
        READ_CREDIT["unprobed"] += 1
        return int(span)
    READ_CREDIT["hit" if int(hit) > 0 else "zero"] += 1
    got = max(0, min(int(span), int(hit)))
    if got < int(span):
        import time as _t

        now = _t.monotonic()
        if now - float(READ_CREDIT.get("_line_t", -1e9)) >= 30.0:
            READ_CREDIT["_line_t"] = now
            logger.info("FORMHP-ROOM-READ rid=%s store read span %d counts %d cached for the chunk room (probe claim %d) -- "
                        "counts hit=%d zero=%d unprobed=%d waits=%d wait_ms=%.1f (line every 30 s)", rid, int(span), got,
                        int(hit), READ_CREDIT["hit"], READ_CREDIT["zero"], READ_CREDIT["unprobed"], READ_CREDIT["wait"],
                        READ_CREDIT["wait_ms"])
    return got


# formhp-roomflap-1028 MEASURED ROOM BALANCE. A room grow saves prefill chunks; each saved chunk saves the per-chunk FIXED
# prefill cost (formb143 FORMHP-PREFILLCLOCK rank=0, 274 rounds: wall ~= 876 ms + 0.197 ms/token -- the cold expert
# streaming every chunk pays whatever its width). The lend costs the arena shrink + the give-back's map-back on the scheduler
# thread (the ``Change.ms`` of both ``set_transient`` calls: formb143 median 129 / 61 ms) and the decode rounds that run on the
# lent slots until every row is back (FORMHP-ROOM-HANDBACK ``ms`` = prefill end -> rows back, median 576 ms, p90 2470 ms; those
# rounds touched cold_total median 692 against 525 with the room given back = +32 %, priced as that share of the window).
# The room grows only when ``saved chunks x fixed ms > measured lend cost``; until both are measured the chunk deadband alone
# decides (FLLIPER_FORMHP_KV_ROOM_MIN_SAVED_CHUNKS stays the floor, the balance never grows a room the deadband refuses).
#: prefill rounds (tokens, wall ms) the fixed-cost fit reads (FORMHP-PREFILLCLOCK feeds ``note_prefill_round``)
PREFILL_ROUNDS: List[Tuple[int, float]] = []
PREFILL_ROUNDS_KEEP = 64
#: the fit needs this many rounds and this token spread (max / min) before its intercept is a measurement
PREFILL_FIT_MIN_ROUNDS = 8
PREFILL_FIT_MIN_SPREAD = 2.0
#: the decode's extra cold share while the room is lent (formb143: cold_total median 692 vs 525 per round = +32 %)
ROOM_DECODE_COLD_FRAC = 0.32
#: formhp-ackroom-1028 (review qwen_last_nf_1028_9.md (1)): the extra cold share is MEASURED -- an EWMA of the cold lookups per
#: decode round while the room is lent against while it is not (FORMHP-ROUND, ``note_round_cold``); ROOM_DECODE_COLD_FRAC is
#: the seed until each side has DECODE_COLD_MIN_ROUNDS rounds. formb154 ``boot_..._1028_173136``: 788 (no room, 115 rounds) vs
#: 937 (2079 MiB lent, 41 rounds) = +19 %, not +32 % -- the constant priced every lend under a decode ~1.7x too dear
DECODE_COLD_EWMA = 0.05
DECODE_COLD_MIN_ROUNDS = 32
DECODE_COLD_FRAC_MIN, DECODE_COLD_FRAC_MAX = 0.0, 1.0
#: per class ("lent" / "free" / "after"): [EWMA of cold lookups per decode round, rounds folded]. "after" is the
# hold-after-refill window of formhp-roomholdwin-1101 review 1102 (2): the rounds right after a hand-back filled the
# lent rows back -- there the missed experts are still dropped, and THAT is where the hold cost falls.
DECODE_COLD: Dict[str, List[float]] = {"lent": [0.0, 0], "free": [0.0, 0], "after": [0.0, 0], "held": [0.0, 0], "return": [0.0, 0]}
#: formhp-handback-nowait-1107 (review A1): "return" = the decode rounds that run while a RELEASED hand-back's lent experts are still out (the gate let the decode
#: start, ``room()``'s second phase already lowered the transient, so ``room_in_use`` is False): a class of their own, disjoint from "free" (their cold
#: lookups used to raise the room-free base, so ``decode_balance`` / the room price / the pass hold under-priced the lend and the gate's own difference went
#: to 0). RETURN_FIRST = the EXTRA cold lookups of the FIRST such round (all lent experts still out) PER restorable pending expert, at the reference width:
#: ``(cold - free EWMA) / restorable rows at the release`` -- the gate's price input (``HostKvElastic._gate_cold_inputs``).
RETURN_FIRST: Dict[str, Any] = {"per_row": None, "n": 0}
RETURN_FIRST_EWMA = 0.3
RETURN_FIRST_MIN_ROWS = 16
#: formhp-passhold-1106: the same classes for the decode rounds' door wait (ms per round, EWMA; only rounds that carry a door reading) -- "held" = rounds
#: while a pass hold stands (FORMHP-ROOM-PASSHOLD line: cold and door ms per round held against not held)
DECODE_DOOR: Dict[str, List[float]] = {"lent": [0.0, 0], "free": [0.0, 0], "after": [0.0, 0], "held": [0.0, 0]}
#: a pass hold stands (set by ``ChunkFit._pass_hold``; read by ``note_round_cold`` to book the round as "held")
PASSHOLD_ON: Dict[str, bool] = {"on": False}
#: rounds left of the current hold-after-refill window (opened by _fold_handback, spent by note_round_cold)
_HOLD_AFTER = {"left": 0}


#: §95 (plan-1106 item 3, 230ej "cold/round lent=366 free=128"): the decode classes compared cold lookups per ROUND over different batch widths (6 requests
#: while the agents prefill, 1-2 later): lent 366 against free 128 read +186 %, the long-rest episodes read -0.59..+0.01 -- the price of a lent room was noise, so the
#: ROOM-FLOOR (points) never bit and the lend stayed at the ceiling. A round's cold lookups grow with the requests in it (230ej: ~120-180 per request); the classes now
#: book them at the reference width DECODE_REF_BS (bs 6 reads as before), by the width of the round (HostIdle.round -> formhp_anlauf.CUR_BS).
#: FLLIPER_FORMHP_DECODE_COLD_PER_WIDTH=0 = raw cold per round as before.
DECODE_REF_BS = 6


def decode_cold_per_width(cold_total: float, bs: Optional[int] = None) -> float:
    """``cold_total`` of a decode round of width ``bs`` (default: the latest round's, ``formhp_anlauf.CUR_BS``) scaled to DECODE_REF_BS; unchanged when the width is
    unknown (0) or the switch is off."""
    if not _switch("FLLIPER_FORMHP_DECODE_COLD_PER_WIDTH"):
        return cold_total
    try:
        if bs is None:
            from flliper.srt import formhp_anlauf as _an

            bs = int(_an.CUR_BS.get("bs", 0))
    except Exception:  # noqa: BLE001 -- no width: the raw count
        return cold_total
    if not bs or bs <= 0:
        return cold_total
    return float(cold_total) * DECODE_REF_BS / float(bs)


def note_round_cold(cold_total: int, *, decode: bool) -> None:
    """formhp-ackroom-1028: one FORMHP-ROUND's cold lookups; decode rounds only, booked by whether the chunk room is lent now
    (``room_in_use``: a transient that a prefill uses, not an owed rest)."""
    if not decode:
        return
    cold_total = decode_cold_per_width(cold_total)
    ex = None
    try:
        from flliper.srt import formhp_kv_elastic as KE

        ex = KE.installed()
        if ex is not None:  # formhp-lendack-1108 (review 230v7q (3)): the held cascade's cost -- one float compare while nothing holds
            from flliper.srt import formhp_lendack as _lendack

            _lendack.note_round_cold(getattr(ex, "lendack_drv", None), cold_total)
        lent = ex is not None and KE.room_in_use(ex)
    except Exception:  # noqa: BLE001 -- no executor: nothing lent
        lent = False
    if ex is not None and getattr(ex, "_post_return", None) is not None:  # getattr: the executor is duck-typed here (the lend read below does the same)
        try:  # formhp-handback-gate-1107: the first decode rounds after a return (POST-RETURN line); one dict read while no window is open
            ex.note_post_return_round(cold_total)  # scaled to the reference width, as the base it is compared with
        except Exception:  # noqa: BLE001 -- an instrument
            pass
    # formhp-roomkeep-1103b (review of 6f994ed2e (2)): the classes are DISJOINT -- a round while the room is lent is "lent", a round of
    # the hold-after-refill window is "after" ONLY (it used to land in "free" too: the no-lend baseline then carried the miss-held
    # rounds, hold_cold_frac came out low), every other decode round is "free"
    if ex is not None:
        _hbo = getattr(ex, "_handback", None)
        if isinstance(_hbo, dict) and _hbo.get("t_end") is not None:
            # formhp-handbacknopause-1108: a decode round between the prefill end and the return's close -- counted, with its CPU-tier
            # lookups (the victims not back yet compute on the CPU); FORMHP-ROOM-HANDBACK dec_open_rounds / _cold_rounds / _cold. Three adds while one is open
            _hbo["dec_open_rounds"] = int(_hbo.get("dec_open_rounds", 0)) + 1
            if cold_total > 0:
                _hbo["dec_open_cold_rounds"] = int(_hbo.get("dec_open_cold_rounds", 0)) + 1
                _hbo["dec_open_cold"] = int(_hbo.get("dec_open_cold", 0)) + int(cold_total)
    ret_hb = None
    if ex is not None and not lent:
        _hb = getattr(ex, "_handback", None)  # duck-typed like the reads above; two dict reads
        if _hb is not None and _hb.get("gate_released") and _hb.get("t_lent_back") is None:
            ret_hb = _hb
    if lent and PASSHOLD_ON["on"]:
        cls = "held"   # formhp-passhold-1106: a round beside a held pass room (disjoint from "lent": the passes' own rounds)
    elif lent:
        cls = "lent"
    elif ret_hb is not None:
        cls = "return"  # formhp-handback-nowait-1107 (review A1): a released return's rounds are neither "free" nor "after"
        n_r = int(ret_hb.get("ret_rounds", 0))
        ret_hb["ret_rounds"] = n_r + 1
        rows0 = int(ret_hb.get("gate_pend_restorable", 0) or 0)
        fr = DECODE_COLD["free"]
        if n_r == 0 and int(ret_hb.get("lent_back", 0) or 0) == 0 and rows0 >= RETURN_FIRST_MIN_ROWS and fr[1] > 0:
            x = max(0.0, float(cold_total) - float(fr[0])) / rows0  # the first round: every restorable lent expert is still out
            old = RETURN_FIRST["per_row"]
            RETURN_FIRST["per_row"] = x if old is None else (1.0 - RETURN_FIRST_EWMA) * float(old) + RETURN_FIRST_EWMA * x
            RETURN_FIRST["n"] = int(RETURN_FIRST["n"]) + 1
    elif _HOLD_AFTER["left"] > 0:
        _HOLD_AFTER["left"] -= 1
        cls = "after"
    else:
        cls = "free"
    c = DECODE_COLD[cls]
    c[0] = float(cold_total) if c[1] == 0 else (1.0 - DECODE_COLD_EWMA) * c[0] + DECODE_COLD_EWMA * float(cold_total)
    c[1] += 1
    ep = LONGREST_EP
    if ep.get("on"):  # formhp-paket-p-1104: the decode's cold lookups while a long-rest room stands (the price, measured, never a gate)
        ep["dec_rounds"] = int(ep.get("dec_rounds", 0)) + 1
        ep["dec_cold"] = int(ep.get("dec_cold", 0)) + int(cold_total)
        try:  # §83 (formhp_room_floor): the lend each decode round saw -- the price point is booked at the MEAN lend, not at the peak
            ep["dec_lent_sum"] = int(ep.get("dec_lent_sum", 0)) + int(getattr(ex, "transient", 0) or 0)
        except Exception:  # noqa: BLE001 -- an instrument feed
            pass


def note_round_door(door_ms: Optional[float]) -> None:
    """formhp-passhold-1106: the decode window's door wait (ms per round, the GRAPHCLOCK interval median of door_wait) booked by the room state now --
    held (a pass hold stands) / lent (a prefill uses the room) / free. Read by the FORMHP-ROOM-PASSHOLD line next to the cold lookups."""
    if door_ms is None:
        return
    try:
        from flliper.srt import formhp_kv_elastic as KE

        ex = KE.installed()
        lent = ex is not None and KE.room_in_use(ex)
    except Exception:  # noqa: BLE001 -- no executor: nothing lent
        lent = False
    cls = "held" if (lent and PASSHOLD_ON["on"]) else ("lent" if lent else "free")
    d = DECODE_DOOR[cls]
    d[0] = float(door_ms) if d[1] == 0 else (1.0 - DECODE_COLD_EWMA) * d[0] + DECODE_COLD_EWMA * float(door_ms)
    d[1] += 1


def room_hold_seed_on() -> bool:
    """formhp-pbmin-1104 review S1 ``FLLIPER_FORMHP_ROOM_HOLD_SEED`` (default ON): the Paket-S hold prices an unmeasured decode cold share with the seed
    and a measured 0 cold per round counts; 0 = the hold waits for both classes measured and a 0 "free" class is unmeasured (bisect only)."""
    return _switch("FLLIPER_FORMHP_ROOM_HOLD_SEED")


def decode_cold_frac() -> float:
    """The decode's extra cold share while the room is lent: measured (lent / free - 1, within its bounds) once both classes
    have DECODE_COLD_MIN_ROUNDS rounds, else the seed ROOM_DECODE_COLD_FRAC. formhp-pbmin-1104: a "free" class of 0 cold lookups per round
    (every expert resident) is a measurement too -- the share is then 0 (nothing colder while lent) or the bound (cold only while lent)."""
    lent, free = DECODE_COLD["lent"], DECODE_COLD["free"]
    if lent[1] < DECODE_COLD_MIN_ROUNDS or free[1] < DECODE_COLD_MIN_ROUNDS:
        return ROOM_DECODE_COLD_FRAC
    if free[0] <= 0 and not room_hold_seed_on():
        return ROOM_DECODE_COLD_FRAC
    if free[0] <= 0:
        return DECODE_COLD_FRAC_MIN if lent[0] <= 0 else DECODE_COLD_FRAC_MAX
    return max(DECODE_COLD_FRAC_MIN, min(DECODE_COLD_FRAC_MAX, lent[0] / free[0] - 1.0))


def decode_cold_measured() -> bool:
    """formhp-paket-s-1103: both decode-cold classes (lent / free) measured -- ``decode_cold_frac`` is a measurement, not the seed (formhp-pbmin-1104:
    by the round counts alone; a measured 0 cold per round counts)."""
    lent, free = DECODE_COLD["lent"], DECODE_COLD["free"]
    if not room_hold_seed_on() and free[0] <= 0:
        return False
    return not (lent[1] < DECODE_COLD_MIN_ROUNDS or free[1] < DECODE_COLD_MIN_ROUNDS)


def room_hold_beside_on() -> bool:
    """formhp-paket-s-1103 ``FLLIPER_FORMHP_ROOM_HOLD_BESIDE`` (default ON; 0 = beside a decode the room goes back after every prefill as before)."""
    return _switch("FLLIPER_FORMHP_ROOM_HOLD_BESIDE")


#: formhp-paket-s-1103: EMA weight of a new measured gap (prefill-done -> next room need) and the gaps measured before the hold may decide
ROOM_GAP_EMA = 0.3
ROOM_GAP_MIN_SAMPLES = 3
#: the hold's state and counters (FEATURE-EFFECT room-hold and the HOLD line read them)
ROOM_HOLD: Dict[str, Any] = {"holds": 0, "kept_mib": 0.0, "released": 0, "hold_ms": 0.0, "decide_us": 0.0, "decides": 0, "said_t": -1e9}


# formhp-passhold-1106 (06.11.; finding: a small agent pass (median 211 tokens on an 85k cached
# prefix) paid grow 91 ms (+ a give-back after it) on the scheduler thread, FORMHP-KV-WAIT why=room 34.5 s in 12 min, because the Paket-S break-even
# (gap EMA 5-12 s against a 0.5-0.7 s window) gave the room back after every pass): the room the SMALL passes lent stays held over consecutive passes
# beside decoding seats. Its size is what the recent small passes themselves lent (a surplus from a long prefill still goes back); it is given back
# only when the decode needs the space -- the named releases below, each counted. No grow and no hand-back is paid per pass.
ROOM_PASSHOLD: Dict[str, Any] = {"holds": 0, "kept_decisions": 0, "passes_served": 0, "passes_regrow": 0, "kept_mib": 0.0, "hold_ms": 0.0,
                                 "released": {}, "partial_mib": 0.0, "said_t": -1e9, "decides": 0, "decide_us": 0.0, "grow_ms_served": 0.0,
                                 "grow_ms_regrow": 0.0}
#: the idle bound of a hold is this many times the MEDIAN of the measured gaps between a prefill-done decision and the next pass (a median: one idle
#: night does not stretch it); fewer than ROOM_GAP_MIN_SAMPLES gaps measured = no hold (the cadence is not known yet)
PASSHOLD_GAP_MULT = 3.0
PASSHOLD_GAPS_KEEP = 16
PASSHOLD_SMALL_KEEP = 16
#: the near-OOM probe of a running hold reads the driver at most this often (seconds)
PASSHOLD_PROBE_S = 1.0
PASSHOLD_LINE_S = 30.0


def room_passhold_on() -> bool:
    """formhp-passhold-1106 ``FLLIPER_FORMHP_ROOM_PASSHOLD`` (default ON; 0 = the Paket-S break-even alone decides the hold, as before)."""
    return _switch("FLLIPER_FORMHP_ROOM_PASSHOLD")


def hold_window_ms(relend_ms: Optional[float], cold_frac: Optional[float]) -> Optional[float]:
    """formhp-paket-s-1103: the break-even hold of a lent room beside decoding seats -- holding T ms costs the decode its measured extra cold share x T
    (``decode_balance``'s model); giving back and lending again costs the measured one-shot ``relend_ms`` (``room_cost_ms``: grow + hand-back shrink /
    fill + the cold share of the hand-back window). Holding pays while T < relend_ms / cold_frac: that is the window, from measurement only (None
    when either side is unmeasured: no hold)."""
    if relend_ms is None or cold_frac is None or float(cold_frac) <= 0.0 or float(relend_ms) <= 0.0:
        return None
    return float(relend_ms) / float(cold_frac)


def _room_churn(kind: str, ms: float, ok: bool) -> None:
    """formhp-roomkeep-1103: one ``set_transient`` call of the room on the scheduler thread -> FEATURE-EFFECT room-churn."""
    try:
        from flliper.srt import formhp_room_churn_effect as _rcfx

        _rcfx.note_change(kind, ms, ok)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def hold_cold_frac() -> float:
    """The extra cold share of the hold-after-refill rounds (review 1102 (2)): measured as the "after" class against
    the no-lend rounds of the SAME instrument; until that class has DECODE_COLD_MIN_ROUNDS rounds it falls back to
    ``decode_cold_frac()`` (and through it to the seed), so the hold term is never priced from nothing new."""
    after, free = DECODE_COLD["after"], DECODE_COLD["free"]
    if after[1] < DECODE_COLD_MIN_ROUNDS or free[1] < DECODE_COLD_MIN_ROUNDS or free[0] <= 0:
        return decode_cold_frac()
    return max(DECODE_COLD_FRAC_MIN, min(DECODE_COLD_FRAC_MAX, after[0] / free[0] - 1.0))


def decode_cold_text() -> str:
    lent, free = DECODE_COLD["lent"], DECODE_COLD["free"]
    measured = lent[1] >= DECODE_COLD_MIN_ROUNDS and free[1] >= DECODE_COLD_MIN_ROUNDS and free[0] > 0
    aft = DECODE_COLD["after"]
    return (f"decode_cold_frac={decode_cold_frac():.2f}("
            + (f"measured lent {lent[0]:.0f}/free {free[0]:.0f} cold per round, n={int(lent[1])}/{int(free[1])}" if measured
               else f"seed, n={int(lent[1])}/{int(free[1])}") + ")"
            + f" hold_cold_frac={hold_cold_frac():.2f}("
            + (f"after {aft[0]:.0f} cold per round, n={int(aft[1])}" if aft[1] >= DECODE_COLD_MIN_ROUNDS and free[1] >= DECODE_COLD_MIN_ROUNDS
               and free[0] > 0 else f"fallback decode_cold_frac: after n={int(aft[1])} < {DECODE_COLD_MIN_ROUNDS}, ~{DECODE_COLD_MIN_ROUNDS // max(1, miss_hold_rounds())} lends")
            + ")")


def room_hold_on() -> bool:
    """formhp-roomholdwin-1101 (``FLLIPER_FORMHP_ROOM_HOLD_COST``, default on): the lend balance counts the extra cold share over
    the whole hold window instead of once per chunk -- the two terms cover DISJOINT stretches, no double count: the one-shot
    cost prices the hand-back window (its own cold share), the hold term prices the miss-held rounds AFTER the refill with
    their own measured class (``hold_cold_frac``). (formhp-roomkeep-1103: the review-1102 decode branch and the width gain on the
    savings side were dropped -- the first only ran in tests, the second counted the fixed part twice.) formb230o
    19:14-20:23: 53 lends each passed its one-shot gate while the arena's cold share (FORMHP-ROUND cold_mean) held ~4.6x the
    no-lend level across the boot -- the costs of the repeated lends summed while every gate saw only its own chunk."""
    return _switch("FLLIPER_FORMHP_ROOM_HOLD_COST")


def miss_hold_rounds() -> int:
    """Rounds a missed expert stays dropped after a refill -- the arena's hold window. One source with the cascade: the SAME env
    the pfhyb hybrid reads (``FLLIPER_FORMHP_PFHYB_MISS_HOLD_ROUNDS``, seed MISS_HOLD_ROUNDS = 8 there), no second constant."""
    return int(_env_num("FLLIPER_FORMHP_PFHYB_MISS_HOLD_ROUNDS", 8.0))
#: EMA weight of a new lend's measured cost
ROOM_COST_EMA = 0.3
#: formhp-roomflap2-1028 (review R1 of da849016b): a lend cost not re-measured for this long is no measurement any more -- a
#: balance refusal produces no new lend, so an expensive value would otherwise refuse small grows for good; past it the deadband
#: alone decides, the next lend measures afresh
ROOM_COST_TTL_S = 120.0
#: formhp-holdprice-1108: the lend window's own round figure (span / decode rounds) is only a FALLBACK of the hold round price and
#: needs this many decode rounds in the window -- 230v7n: windows with 1-2 decode rounds (prefill-first: the decode pauses
#: while the room is lent) read 5524 / 6971 / 625 ms "per round" against 20-50 ms real rounds (FORMHP-DSTEP wall_mean 22-27 ms)
HOLD_FOLD_MIN_ROUNDS = 8


def hold_round_eff_on() -> bool:
    """formhp-holdprice-1108 (``FLLIPER_FORMHP_ROOM_HOLD_ROUND_EFF``, default ON): the hold round price is FORMHP-DSTEP's effective
    decode round (``formhp_dstep.EFF_ROUND``, merge_tor's eff: idle and prefill out), refreshed by every 64 decode rounds whether a
    lend runs or not -- no self-lock; the window figure is the fallback (>= HOLD_FOLD_MIN_ROUNDS rounds, expires after
    ROOM_COST_TTL_S on its own clock). 0 = the window figure as before (bisect only)."""
    return _switch("FLLIPER_FORMHP_ROOM_HOLD_ROUND_EFF")


#: review holdprice-1108 M1: the round length the one-shot's cold bound uses while no price is measured (boot start, DSTEP / PFPAUSE
#: off, window-stale) -- the top of the measured Form B decode rounds (merge_tor eff bs1-6: 20-50 ms), never the hand-back's wall
HOLD_ROUND_SEED_MS = 50.0


def _decode_rounds_total() -> Tuple[int, int]:
    """formhp-holdprice-1108: ``(DECODE_COLD rounds, DSTEP rounds)`` booked so far. Review A1: the graph-window path feeds
    ``note_round_cold`` (DECODE_COLD), the C++ RUN engine only FORMHP-DSTEP -- a window's rounds are the larger of both deltas
    (``_rounds_since``). Two int reads + one sum over five lists; no work per round."""
    try:
        from flliper.srt import formhp_dstep as _ds

        dst = int(_ds.decode_rounds_total())
    except Exception:  # noqa: BLE001 -- no DSTEP: the DECODE_COLD count alone
        dst = 0
    return int(sum(int(v[1]) for v in DECODE_COLD.values())), dst


def _rounds_since(snap: Any) -> int:
    """Decode rounds since the ``_decode_rounds_total()`` snapshot ``snap`` -- the larger of the two sources' deltas."""
    now = _decode_rounds_total()
    try:
        a, b = snap
    except (TypeError, ValueError):
        a, b = int(snap or 0), now[1]
    return max(0, now[0] - int(a), now[1] - int(b))


#: formhp-roomkeep-1103b: the summed wall ms of every prefill round of this process (FORMHP-PREFILLCLOCK's own figures)
PREFILL_WALL_SUM = [0.0]


def note_prefill_round(tokens: int, wall_ms: float) -> None:
    """formhp-roomflap-1028: one prefill round's (tokens, wall ms) -- FORMHP-PREFILLCLOCK's own figures."""
    try:
        t, w = int(tokens), float(wall_ms)
    except (TypeError, ValueError):
        return
    if t > 0 and w > 0.0:
        PREFILL_ROUNDS.append((t, w))
        del PREFILL_ROUNDS[:-PREFILL_ROUNDS_KEEP]
        PREFILL_WALL_SUM[0] += w   # formhp-roomkeep-1103b: the running prefill wall, so a lend's span can drop its prefill forwards
        _longrest_note_pass(t, w)  # formhp-paket-p-1104: the wide-pass line and the running long-rest episode
        try:  # formhp-layerpf-fit-1106 (item 13b): the layer prefill's knee T* is fitted from this boot's own rounds
            from flliper.srt import formhp_layerpf as _lp_fit

            _lp_fit.note_round(t, w)
        except Exception:  # noqa: BLE001 -- an instrument feed
            pass


def chunk_fixed_ms(points: Optional[Sequence[Tuple[int, float]]] = None) -> Optional[float]:
    """formhp-roomflap-1028: the per-chunk fixed prefill cost -- the intercept of a least-squares line wall_ms = a + b x tokens
    over the last prefill rounds. None while it is not a measurement (too few rounds, too narrow a token range, a slope <= 0)."""
    line = chunk_line(points)
    return None if line is None else line[0]


def chunk_line(points: Optional[Sequence[Tuple[int, float]]] = None) -> Optional[Tuple[float, float]]:
    """formhp-roomstand-1028: ``(a, b)`` of the prefill line wall_ms = a + b x tokens (``chunk_fixed_ms`` is its a); None while
    it is not a measurement."""
    pts = list(PREFILL_ROUNDS if points is None else points)
    if len(pts) < PREFILL_FIT_MIN_ROUNDS:
        return None
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]
    if min(xs) <= 0 or max(xs) / min(xs) < PREFILL_FIT_MIN_SPREAD:
        return None
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return None
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    if b <= 0:
        return None
    return max(0.0, my - b * mx), float(b)


#: formhp-chunk64-1029: the prefill line (a ms, b ms/row) the copy-wait price uses while ``chunk_line`` is not measured -- formb196
#: TP0: 64-row chunks p50 0.31 s, the room's own fit "a 394 ms, b 168.2 ms/1k rows"; a lower a than
#: measured (a narrow chunk priced cheaper) leans toward the narrow chunk, never toward a wait the line would not pay
COPY_WAIT_SEED_LINE = (290.0, 0.15)


def copy_wait_price(conv: int, rows_fit: int, remaining: int, target: int, page: int, *,
                    line: Optional[Tuple[float, float]] = None, conv_ms: Optional[float] = None,
                    bg_ms: Optional[float] = None) -> Tuple[bool, str]:
    """formhp-chunk64-1029: is converting ``conv`` victims on the scheduler thread NOW cheaper than the narrow chunks the prefill
    runs while the copy-down writes them beside the rounds? ``(ok, why)`` -- ``why`` carries the arithmetic for the log line.

    Both paths hold the round (a chunked request's next chunk has priority over the decode; formb196: ten 64-row
    chunks back to back beside a running decode), so the price is wall time on the scheduler thread:

    * wait   = conv x conv_ms (measured slope of grow ms over conversions) + the rest at the room's width
               (ceil(rem / target) x a + b x rem);
    * narrow = k chunks of ``rows_fit`` rows (a + b x rows_fit each) while the copy-down runs, k = min(ceil(eta / narrow chunk),
               ceil(rem / rows_fit)), eta = conv x bg_ms (the copy-down's measured ms per victim) -- then the rest at the
               room's width.

    ``line`` / ``conv_ms`` / ``bg_ms`` None = the measured values (``chunk_line``, kv_elastic's fits), each a named seed while
    it is not measured."""
    from flliper.srt import formhp_kv_elastic as KE

    src = []
    if line is None:
        line = chunk_line()
        if line is None:
            line = COPY_WAIT_SEED_LINE
            src.append("line seed")
    if conv_ms is None:
        conv_ms, s1 = KE.convert_ms_per_victim()
        if s1 == "seed":
            src.append("convert seed")
    bg_from = "copy-down"
    if bg_ms is None:
        bg_ms, s2 = KE.copydown_ms_per_victim()
        if s2 == "seed":
            src.append("copy-down seed")
        # formhp-lendcopy2-1030: with the room RAM copy the missing copies come from host storage on its own thread (no card, no
        # standing pause beside the decode) -- the narrow side's eta runs at its measured rate when that is the faster one
        try:
            if room_copy_of(KE.installed()) is not None:
                from flliper.srt import formhp_room_copy as _frc

                rms, s3 = _frc.ms_per_expert()
                # formhp-chunkfit-1031 SEED ETA: an unmeasured copy-down's SEED is no rate the missing copies arrive at -- formb225
                # AWQ priced "copy-down eta 981 ms at 2.20 ms/victim" (seed; its jobs were all < COPYDOWN_MIN_ROWS rows) while the
                # room RAM copy that wrote the band ran measured 165 ms/expert: the narrow side won by an eta 75x too short at every
                # PF58 chunk. A measured room RAM copy rate beats the copy-down's seed, faster or not.
                if float(rms) < float(bg_ms) or (s2 == "seed" and s3 != "seed"):
                    bg_ms, bg_from = float(rms), "room RAM copy"
                    if "copy-down seed" in src:
                        src.remove("copy-down seed")  # not the rate the price uses any more
                    if s3 == "seed":
                        src.append("room RAM copy seed")
        except Exception:  # noqa: BLE001 -- the copy-down's rate as before
            pass
    a, b = float(line[0]), float(line[1])
    pg = max(1, int(page))
    rem = max(0, int(remaining))
    rf = max(pg, int(rows_fit))
    tgt = max(rf, int(target))
    n = max(0, int(conv))

    def wide(rows: int) -> float:
        return (-(-rows // tgt)) * a + b * rows if rows > 0 else 0.0

    # formhp-pdconc-1029 (Q1 pdconc1b S4): while seats decode beside a long read (formhp_pdconc.beside_live: the gate is proven),
    # a decode turn of share x the chunk follows every narrow chunk and the copy-down keeps writing during it, so one narrow chunk
    # covers (1 + share) x its time of copy-down; the synchronous wait runs on the scheduler thread with NO decode turn, so it
    # also costs the turns the seats would have had (share x wait). share = 0 (the old prices) when no read runs beside seats.
    share = 0.0
    try:
        from flliper.srt import formhp_pdconc as _pdc

        if _pdc.beside_live():
            share = float(_pdc.decode_share())
    except Exception:  # noqa: BLE001 -- the old prices
        share = 0.0
    wait_ms = n * float(conv_ms)
    cost_wait = wait_ms * (1.0 + share) + wide(rem)
    eta = n * float(bg_ms)
    narrow_ms = a + b * rf
    k = max(1, min(-(-rem // rf) if rem else 1, int(-(-eta // max(narrow_ms * (1.0 + share), 1e-6)))))
    rows_narrow = min(rem, k * rf)
    cost_narrow = k * narrow_ms + wide(rem - rows_narrow)
    ok = cost_wait < cost_narrow
    why = (f"{'wait' if ok else 'narrow'}: convert {n} x {float(conv_ms):.2f} ms = {wait_ms:.0f} ms + {wide(rem):.0f} ms at "
           f"{tgt} rows = {cost_wait:.0f} ms {'<' if ok else '>='} {k} narrow chunk(s) of {rf} rows x {narrow_ms:.0f} ms "
           f"({bg_from} eta {eta:.0f} ms at {float(bg_ms):.2f} ms/victim) + {wide(rem - rows_narrow):.0f} ms = "
           f"{cost_narrow:.0f} ms (remaining {rem}; line a {a:.0f} ms, b {b * 1e3:.1f} ms/1k rows"
           + (f"; {', '.join(src)}" if src else "") + (f"; beside decoding seats, share {share:.2f}" if share else "") + ")")
    return ok, why


def note_lane_pass(ex: Any, remaining: int, idle: bool = False) -> None:
    """formhp-growlane-price-1107: the lane's room refusal is bound to the PREFILL BATCH, not to the chunk's lend. Boot 230v7b: every chunk gave its room
    back and asked again, so ``set_transient`` saw a NEW lend per chunk and the refusal-once flag re-armed 208 times in 12 s. The flag is cleared here only
    on a real event: the prefill is done (``remaining`` reached 0) or ChunkFit is giving the room back because no prefill wants it any more (``idle``).
    NOT on a rising ``remaining`` (230v7b: it swings 192 <-> 256 within one batch); chunks of one batch share ONE refusal."""
    rem = max(0, int(remaining))
    if rem <= 0 or idle:
        ex._lane_room_refused = False
        gate = getattr(ex, "__dict__", {}).pop("_room_gate", None)  # the open room-gate window ends with the prefill: not the pause between two prefills
        if gate is not None:
            try:
                from flliper.srt import formhp_lend_victims as _lv

                _lv.note_room_gate(abandoned=True)
            except Exception:  # noqa: BLE001 -- an instrument
                pass
    ex._lane_rem_seen = rem


def lane_hold_price(lane_ms: float, rows_fit: int, remaining: int, target: int, page: int, *,
                    line: Optional[Tuple[float, float]] = None) -> Tuple[bool, str]:
    """formhp-growlane-price-1107: may a chunk ROOM grow be HELD for the lane (its victims move to partner places before the grow) without costing
    the prefill? ``(ok, why)``. The prefill never waits, and gets a large room for wide chunks (04.11.).

    The rule is ``ok = rows_fit >= min(target, remaining)`` -- holding must not make the chunk narrower than the room would
    (review A2: the old ``extra <= 0`` was reachable only as a tie, decided by the last bit of a float). A ``rows_fit`` below one page never holds
    (the page clamp of the arithmetic below would hide a chunk that cannot run). The text still carries the arithmetic: while the grow is held the
    prefill runs k = min(ceil(lane_ms / narrow chunk ms), ceil(remaining / rows_fit)) narrow chunks of ``rows_fit`` rows (a + b x rows each), then the
    rest at ``target``; against everything at ``target`` at once. ``line`` None = the measured ``chunk_line`` (seed named)."""
    seed = False
    if line is None:
        line = chunk_line()
        if line is None:
            line, seed = COPY_WAIT_SEED_LINE, True
    a, b = float(line[0]), float(line[1])
    pg = max(1, int(page))
    rem = max(0, int(remaining))
    below_page = int(rows_fit) < pg
    rf = max(pg, int(rows_fit))
    tg = max(rf, int(target))
    narrow_ms = a + b * rf

    def wide(rows: int) -> float:
        return (-(-rows // tg)) * a + b * rows if rows > 0 else 0.0

    k = max(1, min(-(-rem // rf) if rem else 1, int(-(-float(lane_ms) // max(narrow_ms, 1e-6)))))
    rows_n = min(rem, k * rf) if rem else k * rf
    hold = k * narrow_ms + wide(rem - rows_n)          # k narrow chunks while the lane works, then the rest at the room's width
    now = wide(rem) if rem else narrow_ms              # the grow runs NOW (victims over the CPU tier): the whole remaining at the room's width
    extra = hold - now
    ok = (not below_page) and (rf >= min(tg, rem) if rem > 0 else True)
    why = (f"{'hold' if ok else 'no hold'}: rows_fit {int(rows_fit)} {'>=' if ok else '<'} min(target {tg}, remaining {rem}) "
           f"[the lane needs {float(lane_ms):.0f} ms = {k} chunk(s) of {rf} rows x {narrow_ms:.0f} ms + {wide(rem - rows_n):.0f} ms for the rest at {tg} rows = "
           f"{hold:.0f} ms against {now:.0f} ms at {tg} rows at once (extra {extra:.0f} ms; line a {a:.0f} ms, b {b * 1e3:.1f} ms/1k rows"
           + ("; line seed" if seed else "") + (f"; rows_fit below one page ({pg})" if below_page else "") + ")]")
    return ok, why


def room_ceiling_bytes(ex: Any) -> int:
    """formhp-latte-1029 ADAPTIVE LEND's ceiling (Basalt ``kAutoLendPct``): the most host expert slot bytes a chunk room may
    take -- FLLIPER_FORMHP_ROOM_LEND_PCT % of the boot arena, keeping FLLIPER_FORMHP_ROOM_KEEP_SLOTS slots per layer, never below
    the old ROOM_MAX_ARENA_FRAC cap (that cap alone with FLLIPER_FORMHP_ROOM_ADAPTIVE_CAP=0). formhp-lendcopy2-1030: the room RAM
    copy keeps the victims of exactly this room in host RAM (formhp_room_copy). 0 = no arena geometry."""
    try:
        mapped = int(ex.arena.mapped(int(ex.arena.slots_boot)))
    except Exception:  # noqa: BLE001 -- no arena geometry: no room
        return 0
    old = int(ROOM_MAX_ARENA_FRAC * mapped)
    if not _switch("FLLIPER_FORMHP_ROOM_ADAPTIVE_CAP"):
        return old
    pct = _env_num("FLLIPER_FORMHP_ROOM_LEND_PCT", 85.0)
    keep_k = int(_env_num("FLLIPER_FORMHP_ROOM_KEEP_SLOTS", 8.0))
    try:
        keep = int(ex.arena.mapped(max(0, keep_k)))
    except Exception:  # noqa: BLE001
        keep = 0
    return max(old, min(int(max(0.0, min(100.0, pct)) / 100.0 * mapped), mapped - keep))


#: formhp-image-phase-1129 (391): a consumer that PAUSES the text server (the image phase) may take every expert row the arena can free
#: beside the KV stage -- no decode runs beside it, so the ceiling of a prefill pass (85 % of the arena, slots kept per layer for the
#: decoding seats) does not apply (default ON; 0 = the pass ceiling for this consumer too)
EXTERN_FULL_ARENA_ENV = "FLLIPER_FORMHP_IMAGE_PHASE_FULL_ARENA"


def extern_full_arena_on() -> bool:
    return str(os.environ.get(EXTERN_FULL_ARENA_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def extern_room_ceiling_bytes(ex: Any) -> int:
    """The most a paused server can lend: what the arena's lowest slot count frees less what it pays before any room (``need_bytes``: KV
    stage, GDN anchors, the seats' hold), confirmed by the arithmetic the lend itself runs (``HostKvElastic.k_at``; None = not payable ->
    one slot less). Never below the pass ceiling (``room_ceiling_bytes``); the pass ceiling when the switch is off or the arena cannot say.

    Device Z1E27 30.11., 2048 x 2048: "PLAN need=19562 MiB + line 400 against free 497: gives dense-mirrored 2482 + experts-room
    11650 + dense-rest 3561 = 17693 MiB ... SHORT by 1772 MiB" -- while 2.6 GiB of expert rows stand on the card above a pass's ceiling
    (account: experts 15180 MiB, ceiling 12569) for seats that do not decode during the phase."""
    base = int(room_ceiling_bytes(ex))
    if not extern_full_arena_on():
        return base
    try:
        from flliper.srt import formhp_kv_elastic as _ke

        slot = max(1, int(ex.arena.mapped(1)))
        # what the lowest slot count frees, less what the arena pays before any room (KV stage, GDN anchors, the seats' hold)
        x = int(ex.arena.freed(int(_ke.MIN_HOST_SLOTS))) - int(ex.need_bytes())
        gt = None if getattr(ex, "gdn", None) is None else ex.gdn.tokens
        while x > base:
            if ex.k_at(ex.tokens, gt, int(x)) is not None:
                return int(x)
            x -= slot
    except Exception:  # noqa: BLE001 -- an arena that cannot say: the pass ceiling
        pass
    return base


def room_copy_of(ex: Any) -> Any:
    """formhp-lendcopy2-1030: the executor's live room RAM copy (``ex.room_copy``), None when absent / off / broken."""
    rc = getattr(ex, "room_copy", None) if ex is not None else None
    try:
        return rc if rc is not None and rc.alive() else None
    except Exception:  # noqa: BLE001
        return None


def lend_conversion_ms(ex: Any, nbytes: int) -> Optional[float]:
    """formhp-lendcopy2-1030: the scheduler-thread ms a lend of ``nbytes`` spends converting victims that have no copy -- the
    room RAM copy's uncovered share of its victims x the measured conversion slope (``convert_ms_per_victim``). None = no room
    RAM copy: the lend is priced as before (the measured cost per MiB, conversions included)."""
    rc = room_copy_of(ex)
    if rc is None:
        return None
    try:
        n = rc.uncovered_victims(int(nbytes))
    except Exception:  # noqa: BLE001
        return None
    if n is None:
        return None
    from flliper.srt import formhp_kv_elastic as KE

    cms, _src = KE.convert_ms_per_victim()
    return float(n) * float(cms)


def room_small_rest_on() -> bool:
    """formhp-chunk64-1029 ``FLLIPER_FORMHP_ROOM_SMALL_REST`` (default on): a rest below ROOM_MIN_ROWS that does not fit is lent
    its room like a long one -- the same deadband (saves >= FLLIPER_FORMHP_KV_ROOM_MIN_SAVED_CHUNKS chunks), measured balance and
    decode balance decide (cause=prefill-small). formb196: agent turns with 13-50k cached tokens and a 100-1000-row
    rest ran as 4-15 chunks of 64 rows (463 chunks, 145 s of the boot), the card 90-630 MiB avail beside the experts, because
    ``target < ROOM_MIN_ROWS`` lent nothing. 0 = no room below ROOM_MIN_ROWS, as before."""
    return _switch("FLLIPER_FORMHP_ROOM_SMALL_REST")


# ---- formhp-paket-p-1104 PREFILL ROOM BY THE REST ------------------------------------------------------------------------------------------
# A slow prefill comes from too little room for wide chunks: the whole prompt then goes on for minutes
# in narrow ones, and within minutes more VRAM can be
# freed for them. 230bj: a 22988-row rest beside 4-5 decoding seats ran as 9 passes of 2560 rows (1351-1523 ms each, 1635-1895
# tok/s) because three gates kept the room at ~3 GiB while 12.5 GiB of experts sat on the 5090:
#   * formhp_pdconc.room_cap_bytes (Basalt kLendCapDecoding 1216 rows = 3072 MiB) -- "pdconc cap: seats decode beside a 22988-row read";
#   * decode_balance -- "saves 4 chunk(s) = 2083 ms <= its extra cold share 100 % over the lend = 6761 ms" with decode_cold_frac clamped at 1.00
#     (the "lent" class carried the PREFILL passes' own 6000-8000 cold lookups: formhp_instruments.mark_prefill fixes that instrument);
#   * room_cap_bytes' price ("priced: 6 chunk(s)") on the all-pass line a 546 ms + b 0.389 ms/row -- the wide passes' own line is a 1288 ms +
#     b 0.100 ms/row (160 passes >= 2000 rows), so the narrow price saw no saving in a wide chunk;
# and the room went back after every request (1348 prefill-done give-backs, 559 re-lends in 230bj).
# The long-rest room: once the uncached rest (chunked rest + the seatable queue) is >= FLLIPER_FORMHP_ROOM_LONGREST_MIN_ROWS and does not fit, the
# room grows ONCE to the lack of the widest priced chunk (the WIDEN ratchet and the card's own fit stay: the chunk is still fit against the card,
# near-OOM, the user reserve and the peer cards), bounded only by Basalt's plan_lend ceiling (room_ceiling_bytes: 85 % of the arena, 8 slots per
# layer kept). It stands over the whole prefill -- no measured-surplus / saves-few shrink per pass, no give-back between the queued long requests --
# and goes back through the normal prefill-done hand-back; the experts return through the normal fill. The decode keeps its deadline turns; its
# extra cold share during the episode is MEASURED and reported on FEATURE-EFFECT name=prefill-room-longrest, never a gate.
# FLLIPER_FORMHP_ROOM_LONGREST (default ON; 0 = the old gates, for a bisect only).
LONGREST_MIN_ROWS_DEFAULT = 6144
#: passes at least this wide feed the wide-pass line (the cold expert stream saturates per pass: the narrow passes' slope is 4x the wide ones')
WIDE_PASS_MIN_ROWS = 2048
WIDE_PASSES_KEEP = 64
WIDE_FIT_MIN_POINTS = 6
WIDE_FIT_MIN_SPREAD = 1.5
WIDE_PASSES: List[Tuple[int, float]] = []
#: the running long-rest episode (module level: note_prefill_round / note_round_cold feed it); {"on": False} between episodes
LONGREST_EP: Dict[str, Any] = {"on": False}
LONGREST_STATS: Dict[str, Any] = {"episodes": 0, "grows": 0, "held_shrinks": 0, "pdconc_bypassed": 0, "balance_bypassed": 0,
                                  "decode_balance_bypassed": 0, "deadband_bypassed": 0, "decide_us": 0.0, "decides": 0,
                                  "release_deferred": 0, "empty": 0, "empty_ms": 0.0, "empty_by": {}}
#: the uplink the refill of the lent rows crosses: FLLIPER_FORMHP_UPLINK_GBPS (environ.py, 31.5 = x16 PCIe 4.0; the host and the three cards share ONE
#: switch uplink). The fallback when the env layer is not up: 25 GB/s
LONGREST_UPLINK_GBPS_DEFAULT = 25.0


def longrest_on() -> bool:
    """formhp-paket-p-1104 ``FLLIPER_FORMHP_ROOM_LONGREST`` (default ON; 0 = the room as before, for a bisect only)."""
    return _switch("FLLIPER_FORMHP_ROOM_LONGREST")


def longrest_min_rows() -> int:
    """formhp-paket-p-1104 ``FLLIPER_FORMHP_ROOM_LONGREST_MIN_ROWS``: the uncached rest from which the long-rest room stands (default 6144 rows =
    three passes at the ~2.5k width the pdconc cap left in 230bj; a shorter rest gains at most one pass's fixed ~0.5-1.3 s)."""
    return max(int(ROOM_MIN_ROWS), int(_env_num("FLLIPER_FORMHP_ROOM_LONGREST_MIN_ROWS", float(LONGREST_MIN_ROWS_DEFAULT))))


def longrest_uplink_gbps() -> float:
    return max(0.1, float(_env_num("FLLIPER_FORMHP_UPLINK_GBPS", LONGREST_UPLINK_GBPS_DEFAULT)))


def wide_pass_line(points: Optional[Sequence[Tuple[int, float]]] = None) -> Optional[Tuple[float, float]]:
    """``(a ms, b ms/row)`` of the least-squares line over the passes >= WIDE_PASS_MIN_ROWS (230bj: a 1288 ms, b 0.100 ms/row over 160 passes),
    None while it is no measurement (fewer than WIDE_FIT_MIN_POINTS passes, a row spread below WIDE_FIT_MIN_SPREAD, a slope <= 0)."""
    pts = [(float(r), float(w)) for r, w in (WIDE_PASSES if points is None else points) if int(r) >= WIDE_PASS_MIN_ROWS and float(w) > 0.0]
    if len(pts) < WIDE_FIT_MIN_POINTS:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if max(xs) / min(xs) < WIDE_FIT_MIN_SPREAD:
        return None
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return None
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    if b <= 0:
        return None
    return max(0.0, my - b * mx), float(b)


def longrest_pass_tok_s(rows: int) -> Optional[float]:
    """The predicted tok/s of one pass of ``rows`` rows on the measured wide-pass line (the all-pass ``chunk_line`` while it is unmeasured;
    None when neither is a measurement)."""
    if int(rows) <= 0:
        return None
    ln = wide_pass_line() if int(rows) >= WIDE_PASS_MIN_ROWS else None
    if ln is None:
        ln = chunk_line()
    if ln is None:
        return None
    ms = float(ln[0]) + float(ln[1]) * float(rows)
    return None if ms <= 0.0 else float(rows) * 1000.0 / ms


def _longrest_note_pass(tokens: int, wall_ms: float) -> None:
    """One prefill pass (FORMHP-PREFILLCLOCK's own figures): the wide-pass line, the running episode's tokens and wall, and the FEATURE-EFFECT
    samples (a pass inside an episode = the metric, a pass >= ROOM_MIN_ROWS outside = the base). Never raises."""
    try:
        t, w = int(tokens), float(wall_ms)
        if t >= WIDE_PASS_MIN_ROWS:
            WIDE_PASSES.append((t, w))
            del WIDE_PASSES[:-WIDE_PASSES_KEEP]
        ep = LONGREST_EP
        from flliper.srt import feature_effect_lines as _fel

        if ep.get("on"):
            ep["passes"] = int(ep.get("passes", 0)) + 1
            ep["tokens"] = int(ep.get("tokens", 0)) + t
            ep["wall_ms"] = float(ep.get("wall_ms", 0.0)) + w
            # formhp-promptsplit-1104 (W2-1): the episode's pass widths -- the would-cost line prices exactly these passes
            rows = ep.setdefault("rows", [])
            if len(rows) < 4096:
                rows.append(t)
            _fel.longrest_pass(t, w, True)
        elif t >= ROOM_MIN_ROWS:
            _fel.longrest_pass(t, w, False)
    except Exception:  # noqa: BLE001 -- an instrument never breaks the round
        pass


def longrest_want(held: int, lack: int, ceiling: int) -> int:
    """formhp-paket-p-1104: the long-rest room -- the held room topped up by the priced chunk's lack, never above Basalt's plan_lend ceiling
    (danger direction: a room larger than the chunk needs, or than the arena may give), never below what is held (no shrink inside an episode)."""
    return max(int(held), min(int(ceiling), int(held) + max(0, int(lack))))


def longrest_keeps(p: bool, want: int, held: int) -> bool:
    """formhp-paket-p-1104: True = a give-back decided inside a running long-rest need is skipped (the room stands over the whole prefill). Only a
    long need keeps (``p``); prefill-done / decode-protect / a small tail end the episode and give back (danger direction: a room never released)."""
    return bool(p) and int(want) < int(held)


def release_beside_side() -> bool:
    """formhp-paket-p-1104 EVENT-ORDERED RELEASE (230bm 18 x SCALE-NONFINITE at the DOWN landing on the 3080s with the chunk hold's
    pass-end drop, suspected cross-stream reuse): a room give-back runs only when no forward is in flight on the PDCONC side thread. The give-back
    itself orders the main stream (``formhp_pdconc_tsafe.stream_sync``: the device-wide synchronize while no side forward runs) before its
    empty_cache and the map-back -- but beside a side forward it waited for the CURRENT stream only, and the side forward may still read rows of
    the pool / the lend. True = defer (the hand-back tick asks again next round, the room stays lent and booked). Never a blocking wait on the
    scheduler thread. ``FLLIPER_FORMHP_ROOM_RELEASE_ORDERED`` (default ON; 0 = the give-back beside a side forward as before)."""
    if not _switch("FLLIPER_FORMHP_ROOM_RELEASE_ORDERED"):
        return False
    try:
        from flliper.srt import formhp_pdconc_tsafe as _ts

        return int(_ts.side_inflight()) > 0
    except Exception:  # noqa: BLE001 -- no side thread: nothing in flight beside the main stream
        return False


def longrest_end_orphan(why: str) -> bool:
    """formhp-paket-p-1104 review P-F1: end a running long-rest episode whose room is gone (the hand-back tick calls it while nothing is lent and no
    long request waits). True when one ended."""
    if not LONGREST_EP.get("on"):
        return False
    import time as _t

    _longrest_end(_t.monotonic(), why)
    return True


def longrest_active() -> bool:
    """A long-rest episode stands (the scheduler's hand-back tick keeps the room between the queued long requests)."""
    return bool(LONGREST_EP.get("on"))


def _longrest_begin(now: float, rest: int, rows_fit: int, held: int, w_base: int, w_p: int, cap_np: int, ceiling: int, owner: int = 0) -> None:
    LONGREST_STATS["episodes"] = int(LONGREST_STATS["episodes"]) + 1
    LONGREST_EP.clear()
    LONGREST_EP.update({"on": True, "owner": int(owner), "t0": float(now), "rest0": int(rest), "fit0": int(rows_fit), "held0": int(held), "w_base": int(w_base),
                        "w_p": int(w_p), "cap_np": int(cap_np), "ceiling": int(ceiling), "lent_max": int(held), "passes": 0, "tokens": 0,
                        "wall_ms": 0.0, "dec_rounds": 0, "dec_cold": 0, "free0": float(DECODE_COLD["free"][0]),
                        "lent0": float(DECODE_COLD["lent"][0])})
    try:  # formhp-pf2b-runner-1108: the stage runner's gate -- inactive until its selftest passed (then None at once: today's path)
        from flliper.srt import formhp_pf2b_gate as _pf2bg

        from flliper.srt import formhp_pf2b_qsa as _pf2bq

        LONGREST_EP["pf2b_facts"] = _pf2bq.peek()   # formhp-pf2b-qsarunner-1109 R2: the facts of this episode's begin, for the price line at its end
        LONGREST_EP["pf2b"] = None if _pf2bg.below_pending_floor(int(rest)) else _pf2bg.episode_begin(int(rest))   # (429) 100k PENDING tokens
    except Exception as exc:  # noqa: BLE001 -- the stage gate never breaks an episode
        _named_swallow("pf2b gate", exc, "today's path")
    sb, sp = longrest_pass_tok_s(w_base), longrest_pass_tok_s(w_p)
    logger.info("FORMHP-CHUNK-ROOM LONGREST BEGIN rest %d rows (fits %d as it is): the room stands for the whole prefill -- width %d rows "
                "(predicted %s tok/s per pass) instead of %d rows (%s tok/s) under the old gates (lend cap %d MiB = min(priced, pdconc)); ceiling %d "
                "MiB (Basalt plan_lend); held %d MiB; line %s (episodes=%d; FLLIPER_FORMHP_ROOM_LONGREST=0 = the old gates, formhp-paket-p-1104)",
                int(rest), int(rows_fit), int(w_p), "?" if sp is None else f"{sp:.0f}", int(w_base), "?" if sb is None else f"{sb:.0f}",
                int(cap_np) // MIB, int(ceiling) // MIB, int(held) // MIB, _line_text(), int(LONGREST_STATS["episodes"]))


def _line_text() -> str:
    wl = wide_pass_line()
    if wl is not None:
        return f"wide a {wl[0]:.0f} ms + b {wl[1]:.3f} ms/row (n={len(WIDE_PASSES)})"
    cl = chunk_line()
    return "unmeasured" if cl is None else f"all-pass a {cl[0]:.0f} ms + b {cl[1]:.3f} ms/row (wide line not measured yet)"


#: §83 (formhp_room_floor): the last floor decision of this process ({"key": arena key, "choice": formhp_room_floor.Choice}); the episode's END line compares
#: its predicted decode price with the measured one and the measurement becomes a price point
_FLOOR_LAST: Dict[str, Any] = {}


def _pass_line_for_width(w: int) -> Optional[Tuple[float, float]]:
    """The measured pass line a chunk of ``w`` rows runs on: the wide-pass line from WIDE_PASS_MIN_ROWS (when measured), else the all-pass line
    (the same choice ``longrest_pass_tok_s`` makes)."""
    if int(w) >= WIDE_PASS_MIN_ROWS:
        wl = wide_pass_line()
        if wl is not None:
            return wl
    return chunk_line()


def _floor_key(ex: Any) -> Optional[str]:
    try:
        from flliper.srt import formhp_room_floor as _rf

        return _rf.key_of(int(ex.arena.mapped(int(ex.arena.slots_boot))) // MIB)
    except Exception:  # noqa: BLE001 -- no arena geometry
        return None


def _floor_episode_end(ep: Dict[str, Any], dec_rounds: int, extra: Optional[float]) -> str:
    """§83: at the end of a long-rest episode book its measured (mean lent MiB, extra cold share) as a price point of the arena (stored for the next boots)
    and return the text for the END line: the floor decision in force and its predicted extra against the measured one. Never raises."""
    try:
        from flliper.srt import formhp_room_floor as _rf

        key = _FLOOR_LAST.get("key")
        if key is None:
            try:
                from flliper.srt import formhp_kv_elastic as KE

                key = _floor_key(KE.installed())
            except Exception:  # noqa: BLE001
                key = None
        learned = "no point (no decode window / free cold unmeasured)"
        mean_mib = (int(ep.get("dec_lent_sum", 0)) / max(1, int(dec_rounds))) / MIB if dec_rounds > 0 else 0.0
        if key is not None and extra is not None and _rf.floor_on():
            if _rf.record(key, mean_mib, min(_rf.EXTRA_MAX, max(0.0, float(extra))), int(dec_rounds)):
                learned = f"point kept (mean lent {mean_mib:.0f} MiB, extra {max(0.0, float(extra)):.2f}, {int(dec_rounds)} rounds; store {_rf.store_path()})"
            elif int(dec_rounds) < _rf.MIN_EPISODE_ROUNDS:
                learned = f"no point ({int(dec_rounds)} decode rounds < {_rf.MIN_EPISODE_ROUNDS})"
        ch = _FLOOR_LAST.get("choice")
        pred = ("-" if ch is None or not ch.decided or ch.extra is None else f"{ch.extra:.2f}")
        return (f"; floor {_rf.MARK}: slots/layer floor {'-' if ch is None or ch.slots is None else ch.slots} cap "
                f"{'-' if ch is None else ch.cap // MIB} MiB predicted extra {pred} measured {'?' if extra is None else f'{extra:.2f}'}; {learned}")
    except Exception as exc:  # noqa: BLE001 -- an instrument never breaks the give-back
        _named_swallow("room floor episode end", exc, "no floor text")
        return ""


def _longrest_end(now: float, why: str) -> None:
    """The episode ends (prefill-done / decode-protect): its line and its FEATURE-EFFECT sample. Never raises."""
    ep = LONGREST_EP
    if not ep.get("on"):
        return
    try:
        dur_ms = max(1.0, (float(now) - float(ep.get("t0", now))) * 1000.0)
        toks, wall, passes = int(ep.get("tokens", 0)), float(ep.get("wall_ms", 0.0)), int(ep.get("passes", 0))
        if passes == 0:  # formhp-roomgate-lb-1107 instrument: a room lent for a prefill that never ran (230v7d: 202 of 283)
            LONGREST_STATS["empty"] = int(LONGREST_STATS["empty"]) + 1
            LONGREST_STATS["empty_ms"] = float(LONGREST_STATS["empty_ms"]) + dur_ms
            try:  # booked to the gate of the admission's last refusal (review 230v7d follow-up 3)
                from flliper.srt import formhp_room_gate as _rgk

                _gk = _rgk.take_last_refusal_gate()
            except Exception:  # noqa: BLE001
                _gk = "other"
            if not isinstance(LONGREST_STATS.get("empty_by"), dict):  # a test reset zeroes every key
                LONGREST_STATS["empty_by"] = {}
            _eb = LONGREST_STATS["empty_by"].setdefault(_gk, [0, 0.0])
            _eb[0] += 1
            _eb[1] += dur_ms
        pass_tps = toks * 1000.0 / wall if wall > 0 else 0.0
        cyc_tps = toks * 1000.0 / dur_ms
        dr, dc = int(ep.get("dec_rounds", 0)), int(ep.get("dec_cold", 0))
        cold_p = dc / dr if dr > 0 else 0.0
        free0 = float(ep.get("free0", 0.0))
        extra = (cold_p / free0 - 1.0) if (dr > 0 and free0 > 0) else None
        lent = int(ep.get("lent_max", 0))
        floor_txt = _floor_episode_end(ep, dr, extra)   # §83: the price point is learned, the prediction is compared with it
        refill_ms = lent / MIB / (longrest_uplink_gbps() * 1000.0 / 1024.0)
        soll = longrest_pass_tok_s(int(ep.get("w_p", 0)))
        base = longrest_pass_tok_s(int(ep.get("w_base", 0)))
        logger.info("FORMHP-CHUNK-ROOM LONGREST END (%s): %d pass(es), %d tokens in %.0f ms forward = %.0f tok/s per pass (soll %s, old gates %s), "
                    "%.0f ms episode = %.0f tok/s over the cycle; lent max %d MiB (demoted without D2H where the room RAM copy covers it; refill "
                    "PREDICTED %.0f ms at %.0f GB/s uplink, measured = FORMHP-ROOM-HANDBACK return_ms / back_frac); decode beside it %d round(s) at %.0f cold/round (free %.0f, lent %.0f before the episode) = "
                    "extra cold share %s (the price, formhp-paket-p-1104)%s; empty episodes (a room lent, 0 passes) %d of %d, %.0f ms in all (target 0), by the gate of the last refusal: %s", why, passes, toks, wall, pass_tps,
                    "?" if soll is None else f"{soll:.0f}", "?" if base is None else f"{base:.0f}", dur_ms, cyc_tps, lent // MIB, refill_ms,
                    longrest_uplink_gbps(), dr, cold_p, free0, float(ep.get("lent0", 0.0)), "?" if extra is None else f"{extra:.2f}", floor_txt,
                    int(LONGREST_STATS["empty"]), int(LONGREST_STATS["episodes"]), float(LONGREST_STATS["empty_ms"]),
                    " ".join(f"{k}={v[0]}/{v[1]:.0f}ms" for k, v in sorted(LONGREST_STATS["empty_by"].items())) or "-")
        from flliper.srt import feature_effect_lines as _fel

        _fch = _FLOOR_LAST.get("choice")
        _fel.longrest_episode(passes, toks, wall, dur_ms, lent // MIB, refill_ms, dr, cold_p, free0, soll, base, int(ep.get("w_p", 0)),
                              int(ep.get("w_base", 0)), floor_slots=None if _fch is None else _fch.slots,
                              floor_pred_extra=None if (_fch is None or not _fch.decided) else _fch.extra)
    except Exception as exc:  # noqa: BLE001 -- an instrument never breaks the give-back
        _named_swallow("longrest end line", exc, "no END line")
    finally:
        try:  # formhp-promptsplit-1104 (W2-1, FLLIPER_FORMHP_PROMPT_SPLIT=price): FORMHP-PROMPT-SPLIT would_cost -- this episode today against
            # Basalt's prompt split per stage count; snapshot here, priced and logged on its own worker thread (never on this one)
            from flliper.srt import formhp_prompt_split as _psplit

            _psplit.note_episode_end(dict(ep, n=int(LONGREST_STATS["episodes"])), why, wide_pass_line())
        except Exception as exc:  # noqa: BLE001 -- an instrument never breaks the give-back
            _named_swallow("prompt split would_cost", exc, "no would_cost line")
        try:  # formhp-pf2b-runner-1108 S1a: FORMHP-PF2B-STAGES -- this episode priced as a stage pipeline (cut, width, VRAM); copies here, the
            # flow-shop price runs on its own worker thread (never on this one)
            from flliper.srt import formhp_pf2b_stages as _pf2bs

            from flliper.srt import formhp_pf2b_qsa as _pf2bq

            _p0, _rq, _x = _pf2bq.episode_facts(ep)   # formhp-pf2b-qsarunner-1109 R2 (review B8): the price line knows the prefix, the requests, X
            _pf2bs.note_episode(list(ep.get("rows", [])), float(ep.get("wall_ms", 0.0)), episode=int(LONGREST_STATS["episodes"]), prefix0=_p0,
                                requests=_rq, v100_qsa=_x)
        except Exception as exc:  # noqa: BLE001 -- an instrument never breaks the give-back
            _named_swallow("pf2b stage price", exc, "no FORMHP-PF2B-STAGES line")
        LONGREST_EP.clear()
        LONGREST_EP["on"] = False
        _FLOOR_LAST.pop("choice", None)   # §83: the next episode's decision is its own


def decode_balance(saves: int, target: int, remaining: int,
                   line: Optional[Tuple[float, float]] = None) -> Optional[Tuple[float, float]]:
    """formhp-roomstand-1028: ``(saved ms, decode cost ms)`` of a room lent while other requests DECODE -- the saved chunks'
    fixed prefill ms against the decode's extra cold share (ROOM_DECODE_COLD_FRAC) over the lend's prefill time (the rest at
    the room's width on the measured line, a pessimistic bound: the decode runs only between the chunks). None = the line is
    not measured yet (the lend goes as before).

    formb154 under agent load (``boot_..._b9ac7eed6d_1028_173136``, 5 running): decode rounds 788 cold lookups (no room,
    115 rounds) vs 937 (2079 MiB lent, 41 rounds) = +19 %; line a = 744 ms, b = 120.9 ms per
    1k tokens. A 15442-row rest: 9 chunks of 1728 rows 8.6 s vs 4 of 5056 rows 4.8 s -- saves 3.7 s, costs 0.32 x 4.8 = 1.6 s:
    lent. A rest the deadband passes (>= 2 chunks saved) and the line refuses: saved <= cost."""
    ln = chunk_line() if line is None else line
    if ln is None or int(target) <= 0:
        return None
    a, b = ln
    chunks_with = -(-int(remaining) // int(target))
    lend_ms = chunks_with * a + b * float(remaining)
    # formhp-pdconc-1029 (Q1 review SOLL d): beside decoding seats the room stays lent across the decode turns, ~(1 + share) x
    # the prefill time -- the decode pays its cold share over that whole span (1.0 while no turn runs)
    try:
        from flliper.srt import formhp_pdconc as _pdc

        lend_ms *= float(_pdc.lend_time_factor(int(remaining)))
    except Exception:  # noqa: BLE001 -- the prefill-time price as before
        pass
    return float(saves) * a, decode_cold_frac() * lend_ms


@_PM.once()
def plan_need_bytes(rows: int) -> int:
    """Bytes the Form B plan books on the host for a prefill chunk of ``rows`` rows (0 when it cannot price it)."""
    try:
        from flliper.srt import formhp_plan as P

        mib = (P.prefill_chunk_growth_mib(rows) + P.allocator_cache_post_mib(rows)[0]
               + P.ple_short_conv_transient_mib(rows) + P.hc_mix_transient_mib(rows)
               + P.cold_ring_extra_mib(rows)  # formhp-pfbw-1026: the cross-layer stream-all ring beyond the two-wave one
               # formhp-ggufroom-1031: the boot format's tier call beyond the Marlin chain the measured posts carry (0 for NVFP4)
               + P.tier_transient_excess_mib(rows)
               + P.cold_group_batch_mib(rows))  # §40: the grouped cold layer's gathered + converted batch, a fixed term of the pass
        return int(mib * MIB)
    except Exception as exc:  # noqa: BLE001 -- named; the measurement takes over after the first chunk
        logger.warning("FORMHP-CHUNK-FIT plan need not priced (%s: %s)", type(exc).__name__, exc)
        return 0


#: formhp-schedcpu-1028: the plan price ``fit_rows`` / ``effective_need_bytes`` default to (bound at definition, as their defaults)
_PLAN_DEFAULT = plan_need_bytes
#: the env values the prices read (plan_need_bytes, ring_bytes): part of the need memo's key
_PRICE_ENVS = ("FLLIPER_FORMHP_COLD_STREAM", "FLLIPER_FORMHP_COLD_STREAM_WAVE", "FLLIPER_FORMHP_COLD_STREAM_RING",
               "FLLIPER_FORMHP_COLD_STREAM_RING_DEEP", "FLLIPER_FORMHP_HC_MIX_BLOCK_MIB", "FLLIPER_FORMHP_ALLOC_CACHE_LOGS")


@_PM.once()
def _price_env_sig() -> Tuple[Any, ...]:
    try:
        from flliper.srt.environ import envs

        return tuple(getattr(envs, n).get() for n in _PRICE_ENVS)
    except Exception:  # noqa: BLE001 -- no registry (unit context): the prices read none either
        return ()


def _kv_staging(rows: int) -> int:
    """formhp-kvstage-price-1102: the card bytes a streamed pool's prefill staging takes in a pass of ``rows`` rows (one layer at a time: the first
    request's whole sequence x K and V, ``formhp_kvstream.staging_need_bytes``) -- a function of the context (the pass prefix CHUNK-FIT was handed),
    not of the rows alone, so it is added AFTER the measured/plan price and its memo, and taken out of every measured peak (``_collect``). 0 when
    nothing is streamed."""
    try:
        from flliper.srt import formhp_kvstream as _ks
        from flliper.srt import formhp_pfpool as _pp

        return int(_ks.staging_need_bytes(int(rows), int(_pp.pass_prefix())))
    except Exception:  # noqa: BLE001 -- no streaming module / pool module: no staging price
        return 0


def _pp_prefix_now() -> int:
    try:
        from flliper.srt import formhp_pfpool as _pp

        return int(_pp.pass_prefix())
    except Exception:  # noqa: BLE001
        return 0


def _staging_cell() -> int:
    try:
        from flliper.srt import formhp_kvstream as _ks

        return int(_ks.staging_cell_bytes())
    except Exception:  # noqa: BLE001
        return 0


def _staged_ran() -> int:
    """formhp-kvstage-price-1102: the largest staging the pass that just ran took (the tensors' own bytes), reset for the next pass."""
    try:
        from flliper.srt import formhp_kvstream as _ks

        return int(_ks.take_staged_peak())
    except Exception:  # noqa: BLE001
        return 0


def _staged_booked(staged: int) -> int:
    """.. as much of it as was booked for that pass, on top of what its width costs (``formhp_kvstream.priced``: the staging and the prompt's arena). What ran beyond is in no book: it stays in what the pass took, or the next
    one would not pay for it either (50 MiB with 1 booked on the 422B, 107 with none on the Qwen). Read in front of the next decision, which writes its own."""
    try:
        from flliper.srt import formhp_kvstream as _ks

        return min(max(0, int(staged)), max(0, int(_ks.priced())))
    except Exception:  # noqa: BLE001 -- nobody can say what was booked: all of it stays in the price
        return 0


def probe_clean_on() -> bool:
    """formhp-paketr-1103 ``FLLIPER_FORMHP_CHUNK_PROBE_CLEAN`` (default ON; 0 = the sample's old basis peak_reserved - allocated_at_decision)."""
    return _switch("FLLIPER_FORMHP_CHUNK_PROBE_CLEAN")


def clean_probe_bytes(peak_alloc: int, a0: int, peak_res: int, res0: Optional[int],
                      pool_own_peak: Optional[int] = None, pool_res_start: Optional[int] = None) -> Tuple[Optional[int], int, int]:
    """formhp-paketr-1103 (package R, 5a "Probe ohne Artefakt"): what a pass took from the card, as ``(probe, tensors, reserved_growth)`` bytes.

    The old sample was ``peak_reserved - allocated_at_decision`` (``cf:3109``): it holds the WHOLE allocator cache the pass started with (graph
    pools' free blocks, the kept pass pool's free bytes, the general cache) -- 7391 MiB "at 4096 rows" in boot ..._1103_124411 for a pass whose
    reserved grew 3670 MiB (FORMHP-PFPOOL WIDEN-PEAK id=1) and whose start cache was 3705 MiB; the sample then priced every width at 1.8 MiB/row.

    Now: the larger of
    * ``tensors`` = allocated peak - allocated at the decision (what the pass's tensors held at once), and
    * ``reserved_growth`` = reserved peak - reserved when the decision's watch opened, and for a pool pass also the pass's own reserved peak -
      reserved at its start (``formhp_pfpool`` PASS: after a WIDEN / SHRINK-DROP / empty_cache the pass re-takes from the driver what the drop
      returned; the decision's window alone would miss it).
    The reserved growth carries the allocator's own surcharge (rounding, splitting, a fresh pool's fragmentation: 0.78-0.9 MiB/row against
    0.24-0.36 MiB/row of tensors), measured, never a lump. DANGER DIRECTION (formb54, review W10, ``cf`` formb54 comment below): the
    tensors alone (``max_memory_allocated``) saw 1323 MiB for a 15616-row chunk whose pool took ~6 GB -> 16k rows -> OOM; the reserved growth
    keeps that surcharge in the price (test ``test_formhp_paketr_1103``: the tensors-only mutant goes red).

    ``probe`` is None when the decision's reserved base is unknown (the caller keeps the old basis: the over-booking side)."""
    tensors = max(0, int(peak_alloc) - int(a0))
    if res0 is None or int(res0) <= 0:
        return None, tensors, 0
    grown = max(0, int(peak_res) - int(res0))
    if pool_own_peak is not None and pool_res_start is not None and int(pool_own_peak) > 0 and int(pool_res_start) > 0:
        grown = max(grown, int(pool_own_peak) - int(pool_res_start))
    return max(tensors, grown), tensors, grown


#: formhp-paketr-1103: the FORMHP-CHUNK-PROBE line's throttle (one line per pass at most this often; a changed source is always said)
PROBE_LINE_EVERY_S = 10.0
PROBE_SAID: Dict[str, Any] = {"t": -1e9, "src": None, "n": 0, "blocked": 0}


def _probe_line(rows: int, src: str, probe: int, old: int, tensors: int, grown: int, start_cache: int, staged: int, why: str = "") -> None:
    """formhp-paketr-1103 FORMHP-CHUNK-PROBE ON / BLOCKED (one line per pass, throttled) + FEATURE-EFFECT name=chunk-probe."""
    import time as _t

    try:
        now = _t.monotonic()
        PROBE_SAID["n"] = int(PROBE_SAID["n"]) + 1
        r = max(1, int(rows))
        if src == "blocked":
            PROBE_SAID["blocked"] = int(PROBE_SAID["blocked"]) + 1
        if src != PROBE_SAID["src"] or now - float(PROBE_SAID["t"]) >= PROBE_LINE_EVERY_S:
            PROBE_SAID["t"], PROBE_SAID["src"] = now, src
            if src == "blocked":
                logger.info("FORMHP-CHUNK-PROBE BLOCKED rows=%d reason=%s -- the sample keeps the old basis peak_reserved - allocated_at_decision "
                            "= %d MiB (%.3f MiB/row, start cache %d MiB inside; passes=%d blocked=%d; formhp-paketr-1103)",
                            int(rows), why, old // MIB, old / MIB / r, start_cache // MIB, PROBE_SAID["n"], PROBE_SAID["blocked"])
            else:
                logger.info("FORMHP-CHUNK-PROBE ON rows=%d probe=%d MiB (%.3f MiB/row, %s) tensors=%d MiB (%.3f MiB/row) reserved_growth=%d MiB "
                            "(%.3f MiB/row) old_basis=%d MiB (%.3f MiB/row = probe + start cache %d MiB) staged=%d MiB (priced apart) "
                            "(the sample is what the pass took: max(tensors, reserved growth), never the cache it started with; passes=%d "
                            "blocked=%d; FLLIPER_FORMHP_CHUNK_PROBE_CLEAN=0 = old basis; formhp-paketr-1103)",
                            int(rows), probe // MIB, probe / MIB / r, src, tensors // MIB, tensors / MIB / r, grown // MIB, grown / MIB / r,
                            old // MIB, old / MIB / r, start_cache // MIB, staged // MIB, PROBE_SAID["n"], PROBE_SAID["blocked"])
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    try:
        from flliper.srt import feature_effect_lines as _fel

        _fel.chunk_probe(int(rows), int(probe), int(old), int(tensors), int(grown), src == "blocked")
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _credit_price(fit: Any, rows: int, avail: int, hull: Any) -> None:
    """formhp-paketr-1103 (review SOLL 3): FEATURE-EFFECT pool-credit-usable ``narrowed`` / ``rows_lost`` -- the width this decision's search found
    against the width HEAD's credit (every free byte of the kept pool, ``formhp_pfpool.kept_credit_old``) gives at the same price and avail. A second
    search only when the two credits differ at the decided width (memoised raw price: ~9 price calls). An instrument; never raises."""
    try:
        from flliper.srt import formhp_pfpool as _pp

        if not (_pp.on() and _pp.credit_usable_on()) or int(_pp._LEND["rows_max"]) <= 0:
            return
        rh = int(rows)
        nxt = min(int(fit.cap), int(rows) + int(fit.page))
        if any(int(_pp.kept_credit_old(r)) > int(_pool_credit(r)) for r in (int(rows), nxt)):
            need = fit._need_fn(hull)

            def head(r: int) -> int:
                return _net_of_pool(need.raw(r), r, need.raw, _pp.kept_credit_old) + _kv_staging(r)

            rh = fit_rows(fit.cap, int(avail), fit.page, fit.sample, need=head)
        from flliper.srt import feature_effect_lines as _fel

        _fel.pool_credit_decision(int(rows), int(rh))
    except Exception:  # noqa: BLE001 -- an instrument
        pass


SMALL_SAID: Dict[str, Any] = {"t": -1e9, "n": 0}


def _small_counts(fit_obj: Any) -> str:
    """roomsmall review RS-2b: fresh / cache-served lifted / cache-served not taken, and the surcharge EMA (for the ON / BLOCKED / GATE lines)."""
    sur = getattr(fit_obj, "small_surcharge", None) or {}
    ema = sur.get("ema")
    return (f"fresh {len(getattr(fit_obj, 'small_points', []) or [])} (taught {int(sur.get('n', 0))}), cache-served lifted "
            f"{int(sur.get('lifted', 0))} / not taken {int(sur.get('cache_served', 0))}, graph/nested not taken {int(sur.get('no_watch', 0))}, "
            "surcharge "
            + (f"{float(ema):.2f}" if ema is not None else "unmeasured") + f" (from {SMALL_SURCHARGE_MIN} fresh passes on)")


def _small_line(fit_obj: Any, rows: int, got: int, tens: int, grown: int, hull: Optional[int] = None) -> None:
    """formhp-roomsmall-1104: FORMHP-CHUNK-SMALL ON / BLOCKED (throttled 10 s) -- the measured small pass against the old small price at its width,
    and FEATURE-EFFECT name=room-small. review RS-2b: FORMHP-CHUNK-SMALL GATE (WARN, once) when no measured price stands SMALL_GATE_S after the
    first small pass -- it names the counts (fresh / cache-served) and the surcharge. review RS-5: "in force" is the EFFECTIVE price
    ``min(old, hull)``, and it is only in force when the hull lies BELOW the old price -- ON counts those decisions only and names their share;
    a hull at or above the old price keeps the old price and says so (BLOCKED reason / GATE)."""
    import time as _t

    try:
        old = _small_old_price(fit_obj, rows)
        fitm = SMALL_MEASURED.get("fit")
        # RS-5: the price this pass ran under. The hull only displaces the old price when it lies below it (min(old, hull)); at hull >= old the
        # old price stands and NOTHING of the measured line is in force for this decision.
        new = int(hull) if hull is not None and int(hull) < int(old) else None
        SMALL_SAID["n"] = int(SMALL_SAID["n"]) + 1
        now = _t.monotonic()
        sur = getattr(fit_obj, "small_surcharge", None)
        if isinstance(sur, dict):
            if sur.get("t0") is None:
                sur["t0"] = now
            if hull is not None:
                sur["dec"] = int(sur.get("dec", 0)) + 1
                if new is not None:
                    sur["low"] = int(sur.get("low", 0)) + 1
            share = f"{int(sur.get('low', 0))}/{int(sur.get('dec', 0))}" if int(sur.get("dec", 0) or 0) > 0 else "0/0"
            # RS-2b: no measured price at all yet -- RS-5: or a measured hull that never once fell below the old price
            late = (fitm is None) or (fitm is not None and int(sur.get("dec", 0)) >= SMALL_SURCHARGE_MIN and int(sur.get("low", 0)) == 0)
            if late and small_measured_on() and not sur.get("gate_said") and now - float(sur["t0"]) >= SMALL_GATE_S:
                sur["gate_said"] = True
                logger.warning("FORMHP-CHUNK-SMALL GATE not ON %.0f s after the first small pass (%s below old %s): %s -- the old small price stands "
                               "(formhp-roomsmall-1104 review RS-2b / RS-5)", now - float(sur["t0"]),
                               "no hull" if fitm is None else "hull", share, _small_counts(fit_obj))
        if now - float(SMALL_SAID["t"]) >= 10.0:
            SMALL_SAID["t"] = now
            share = _small_share(fit_obj)
            if new is not None:
                logger.info("FORMHP-CHUNK-SMALL ON rows=%d measured=%d MiB (tensors %d, reserved growth %d) price old=%d MiB new=%d MiB (line %.0f + %.3f "
                            "MiB/row over %d..%d rows; hull below old in %s decisions; %s; old = %.2f x demand x rows + %.0f + ring) (formhp-roomsmall-1104, "
                            "FLLIPER_FORMHP_CHUNK_SMALL_MEASURED=0 = the old price)", rows, got // MIB, tens // MIB, grown // MIB, old // MIB,
                            new // MIB, fitm[0], fitm[1], fitm[3] if len(fitm) > 3 else fitm[2], fitm[2], share, _small_counts(fit_obj), SMALL_SLACK,
                            SMALL_FIXED_MIB)
            else:
                logger.info("FORMHP-CHUNK-SMALL BLOCKED rows=%d measured=%d MiB, reason=%s -- the old small price %d MiB stands (formhp-roomsmall-1104)",
                            rows, got // MIB, "switch off" if not small_measured_on() else
                            f"{len(getattr(fit_obj, 'small_points', []) or []) + len(getattr(fit_obj, 'small_lifted_points', []) or [])} of "
                            f"{SMALL_MEASURED_MIN} small points ({_small_counts(fit_obj)})" if fitm is None
                            else "beyond the widest measured small pass" if small_measured_bytes(rows) is None
                            else f"hull not below the old price (share below old: {share})", old // MIB)
        from flliper.srt import feature_effect_lines as _fel

        _fel.room_small(int(rows), int(got), int(old), None if new is None else int(new))
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _small_share(fit_obj: Any) -> str:
    """formhp-roomsmall-1104 RS-5: the share of decisions whose measured hull lay below the old price (``low/dec``, the ON line's figure)."""
    sur = getattr(fit_obj, "small_surcharge", None) or {}
    return f"{int(sur.get('low', 0))}/{int(sur.get('dec', 0))}"


#: §29: chunks at least this wide count for FORMHP-CHUNK-FIT FIRST-CHUNK; that many of them are named per boot
FIRST_CHUNK_MIN_ROWS = 512
FIRST_CHUNK_LINES = 4


def _first_chunk_line(fit: Any, rows: int, grow: int) -> Optional[str]:
    """§29 (230dl: the boot's first long chunk, 3584 rows priced 3329 MiB, took +3428 MiB of torch allocated and OOMed; 230dk's steady
    chunks measured 0.6-0.7 MiB / row): the first FIRST_CHUNK_LINES chunks of >= FIRST_CHUNK_MIN_ROWS rows of a boot, each with its allocated
    growth against the plan's price and per row, and against the boot's steady per-row value so far (the median of the later chunks): the
    first-use transient (Triton cold loads, autotune, workspaces) shows as the first chunk's excess. With CXXWARM's prewarm (default on) the
    prewarm pass carries it and the grow phase's first wide chunk sits at the steady value; if not (> ~10 % over the plan), it is booked."""
    if int(rows) < FIRST_CHUNK_MIN_ROWS:
        return None
    seen = fit.__dict__.setdefault("_first_chunks", [])
    if len(seen) >= FIRST_CHUNK_LINES:
        return None
    plan = int(plan_need_bytes(int(rows)))
    per = grow / float(MIB) / float(rows)
    seen.append((int(rows), int(grow), per))
    later = sorted(p for _r, _g, p in seen[1:])
    steady = later[len(later) // 2] if later else None
    first_rows, first_grow, _p = seen[0]
    excess = (first_grow - first_rows * steady * MIB) / MIB if steady is not None else None
    line = (f"FORMHP-CHUNK-FIT FIRST-CHUNK i={len(seen)} rows={int(rows)} grown_mib={grow / MIB:.0f} plan_mib={plan / MIB:.0f} "
            f"ratio={(grow / plan) if plan > 0 else 0.0:.2f} mib_per_row={per:.3f} steady_mib_per_row={'-' if steady is None else f'{steady:.3f}'} "
            f"first_excess_mib={'-' if excess is None else f'{excess:.0f}'} (§29: allocated growth of this boot's first wide chunks against the "
            f"plan price; first_excess = the first chunk's growth over its rows at the later chunks' median per row -- the first-use transient; "
            f"CXXWARM prewarm FLLIPER_FORMHP_CXXWARM_PREWARM)")
    logger.info(line)
    return line


def need_bytes(rows: int, sample: Optional[Tuple[int, int]], plan: Callable[[int], int] = plan_need_bytes) -> int:
    """Need of a ``rows``-row chunk: never below the plan; with a sample (rows_s, peak_s) never below the sample for
    rows <= rows_s, and scaled linearly above it (a fixed part makes the linear scale an overestimate there)."""
    if sample is None:
        return plan(rows)
    # formb33: the plan's floor (3049 MiB at 4928 rows) held the chunk at 4928 while the card had room for 16384 --
    # once this boot measured a prefill, the measurement is the need
    # formb40: "ps for every rows <= rs" made a 64-row chunk cost the whole 4928-row peak (2840 MiB) -> nothing fit -> 64-row
    # chunks, 150 tok/s. The measurement scales the plan's SHAPE (fixed part + per row) instead of replacing it by a flat sum.
    rs, ps = sample
    base = plan(rs)
    if base > 0:
        if int(rows) > int(rs) and ps - base > 1024 * MIB and 2 * ps > 3 * base and _switch("FLLIPER_FORMHP_CHUNK_NEED_FIXED_PART"):
            # nemochonk-422b-1222 (tausch7: 3 682 MiB measured at 1 024 rows against a plan of 1 146, the 2 048 rows of stabil1 took 3 021): what a pass takes
            # beyond the plan is a FIXED part (the pool's first segments, rings of another width) -- it does not grow with the rows; the plan's own slope
            # (rings + rows) prices the wider pass. Scaled by ps / base every width beyond the first one cost three times its bytes and was never tried
            return int(plan(rows) + (ps - base))
        return int(plan(rows) * ps / base)
    return int(ps * rows / max(1, rs))


#: formhp-smallbook-1108: margin on the measured cold rows of a routed call (the §47 GROUP_MARGIN of the grouped batch)
ROUTED_RING_MARGIN = 1.25


def routed_ring_on() -> bool:
    """formhp-smallbook-1108 ``FLLIPER_FORMHP_RING_ROUTED_MEASURED`` (default ON): a pass below the stream-all threshold books the routed
    buffers its calls really allocate -- min(wave, R) x (2 if R > wave else 1) slots, R = the p99 cold rows of one routed call over the last
    480 calls of its width bucket (a bucket not measured yet: the widest measured lower bucket's p99 x T / its upper edge) x ROUTED_RING_MARGIN
    (``formhp_cold_stream.routed_booked_rows``) -- instead of the 2 x wave stream-all ring;
    a call above every measured one takes a narrower wave (ROUTED SHORT), never an OOM. 0 = the geometry ring (bisect only)."""
    return _switch("FLLIPER_FORMHP_RING_ROUTED_MEASURED")


def ring_parts(rows: int) -> Tuple[int, str]:
    """``(bytes, source)`` of the ring term for a ``rows``-row chunk: ``geometry`` (the stream-all ring, below), ``routed-measured R/N``
    (formhp-smallbook-1108: the routed buffers at the measured rows R of N calls) or ``routed-unmeasured`` (geometry until the width
    bucket saw ROUTED_MIN_CALLS routed calls)."""
    geo = ring_bytes_geometry(rows)
    if geo <= 0 or not routed_ring_on():
        return geo, "geometry"
    try:
        import sys

        from flliper.srt import formhp_plan as P
        from flliper.srt.environ import envs

        # asks sys.modules, never imports (the _swap_installed rule: a first import under a CPU test's stub torch keeps the stub); the boot's
        # cold stream has the module loaded, without it there is no routed measurement anyway
        CS = sys.modules.get("flliper.srt.layers.moe.formhp_cold_stream")
        if CS is None:
            return geo, "geometry"
        if CS.mode_for_rows(int(rows)) != "routed":
            return geo, "geometry"
        from flliper.srt.layers.moe.formhp_routed_ring import groups     # (the cold stream has it loaded) FORMHP-ROUTED-RING: what is booked is what the pass allocates and keeps

        nbuf, w, got = groups(int(rows), _routed_wave(max(1, int(envs.FLLIPER_FORMHP_COLD_STREAM_WAVE.get()))))
        own = int(nbuf * w * P.expert_layer_bytes())
        if CS.routed_ring_kept():           # (the pass makes these groups and keeps them, whatever the wide windows' ring would be)
            geo = max(geo, own)
        if got is None:  # review eab5ff6e0 B1/B2: windowed p99, inherited from lower buckets
            return geo, "routed-unmeasured"
        r, how = got
        return min(geo, own), f"routed-measured {r} rows = ceil({how} x {ROUTED_RING_MARGIN:g})"
    except Exception:  # noqa: BLE001 -- unreadable: the geometry
        return geo, "geometry"


def ring_second_bytes(rows: int) -> int:
    """ds41-1229 FORMHP-HEAT-AHEAD: what the ring of a routed pass of ``rows`` rows has for a window to come beyond ONE group (above 1 024 rows two go ahead); 0 = it has none, or nobody can say. In the ring's price with the
    rest of it (:func:`ring_parts`). What passes TOOK is written down without it (:func:`note_took`) and a pass that will have it pays it: a figure from passes with one group is right for both, and where there is no second
    group a price is to the byte what it was."""
    try:
        CS = sys.modules.get("flliper.srt.layers.moe.formhp_cold_stream")          # (asked, never imported: as in ``ring_parts``)
        return 0 if CS is None or CS.mode_for_rows(int(rows)) != "routed" else second_group_bytes(int(rows))
    except Exception:  # noqa: BLE001 -- unreadable: the price as it was
        return 0


def second_group_bytes(*rows: int) -> int:
    """.. were it to ask for its experts row by row, whatever the threshold says of it; the most of several widths. What an expert takes is asked once (a format whose layers differ looks at all of them for it)."""
    try:
        if "flliper.srt.layers.moe.formhp_cold_stream" not in sys.modules:
            return 0
        from flliper.srt import formhp_plan as P
        from flliper.srt.environ import envs
        from flliper.srt.layers.moe.formhp_routed_ring import front, groups

        wave = _routed_wave(max(1, int(envs.FLLIPER_FORMHP_COLD_STREAM_WAVE.get())))
        most = max((front(int(r)) - 1) * int(groups(int(r), wave)[1]) for r in rows)
        return most * int(P.expert_layer_bytes()) if most > 0 else 0
    except Exception:  # noqa: BLE001 -- unreadable: the price as it was
        return 0


def second_group_upto(rows: int) -> int:
    """.. and the most of any pass of up to ``rows`` rows. How many experts a group has is measured by classes of widths, each up to a power of two (formhp_cold_stream.ROUTED_MEASURED), and a wider class may have had fewer."""
    r = int(rows)
    return second_group_bytes(r, *(1 << k for k in range(SECOND_FROM.bit_length(), max(0, r - 1).bit_length())))


def ring_second_made(pool_pass: int) -> int:
    """The bytes of :func:`ring_second_bytes` the pool pass of this number (``formhp_pfpool.last_pass``) REALLY had: its ring's groups may be smaller than the rule's by now. 0 = it made no ring (none was needed, there was
    no room, or the last one is another pass's), or nobody can say."""
    try:
        wf = sys.modules.get("flliper.srt.formhp_worker_forward")
        ring = wf.get_formhp_host_runtime().cold_stream.routed if wf is not None else None
        if ring is None or not 0 < int(pool_pass) == int(ring.made_in):
            return 0
        from flliper.srt import formhp_plan as P

        return int(ring.second) * int(P.expert_layer_bytes())
    except Exception:  # noqa: BLE001 -- unreadable: nothing is taken off
        return 0


def _routed_wave(wave: int) -> int:
    """nemochonk-422b-1225 (FORMHP-PFLEVEL): the experts of one buffer in a routed window -- the size the cold stream allocates (``formhp_pflevel.wave_slots``)."""
    from flliper.srt.layers.moe import formhp_pflevel as _pfl

    return int(_pfl.wave_slots(int(wave)))


def ring_bytes(rows: int) -> int:
    """The ring term of a ``rows``-row chunk's price (``ring_parts``): the measured routed buffers below the stream-all threshold
    (formhp-smallbook-1108), else the whole stream-all ring (``ring_bytes_geometry``)."""
    return ring_parts(rows)[0]


@_PM.once()
def _ring_sig() -> Tuple[Any, ...]:
    """formhp-smallbook-1108: the routed measurement's version and the stream-all threshold -- the need memo's key (ring_bytes reads both)."""
    try:
        import sys

        CS = sys.modules.get("flliper.srt.layers.moe.formhp_cold_stream")  # never imports (see ring_parts)
        if CS is None:
            return ()
        pol = CS.ACTIVE_POLICY[0]
        from flliper.srt.layers.moe.formhp_routed_ring import state

        return (int(CS.ROUTED_VER[0]), None if pol is None else getattr(pol, "threshold", None), routed_ring_on(), stream_cap_bytes(), _routed_wave(0), state())
    except Exception:  # noqa: BLE001
        return ()


#: nemochonk-1219 (p8): ring prices that were bounded by what the boot can stream at all (``stream_cap_bytes``), counted
RING_CAP: Dict[str, int] = {"capped": 0}


def stream_cap_bytes() -> Optional[int]:
    """nemochonk-1219 (p8): the most the host's cold stream can hold on the card -- every cold expert-layer of the CPU tier once -- in a boot where
    their number cannot grow: no K/V-elastic executor is installed (nobody lends expert rows, nobody demotes). None = not bounded (a lender is armed:
    a room lend makes cold experts while the chunk it was priced for runs -- the ring's geometry as before) or not readable. The ring's geometry
    (``ring_groups_for``: up to ``ring_slots`` expert-layers) is the size of a FULL ring; a boot with fewer cold experts than that never fills it, and
    one without any streams nothing. Device 20.12.: the operation boots (cpu=0) price "ring 204" into every unmeasured chunk and "ring 816" at 4096
    rows; the experts line's boot (56 cold experts = 179 MiB; karte/experten/fenster_e17A_f6f5d97a66_1220_025541) held "small=2301 MiB
    (demand 0.40 MiB/row x 1.25 + 256 + ring 510 ...)" for its first chunk -> "OVERBOOKED ... by 432 MiB ... {'prefill chunk ...': 2301}".
    Asks ``sys.modules`` only (the rule of ``ring_parts``: a first import under a CPU test's stub torch keeps the stub). Never raises."""
    try:
        ke = sys.modules.get("flliper.srt.formhp_kv_elastic")
        wf = sys.modules.get("flliper.srt.formhp_worker_forward")
        if ke is None or wf is None or ke.installed() is not None:
            return None
        rt = wf.get_formhp_host_runtime()
        arenas = getattr(getattr(rt, "cold_stream", None), "arenas", None) if rt is not None else None
        if arenas is None:
            return None
        from flliper.srt import formhp_plan as P

        return int(sum(len(v) for v in arenas.values())) * int(P.expert_layer_bytes())
    except Exception:  # noqa: BLE001 -- unreadable: the geometry as before
        return None


def ring_bytes_geometry(rows: int) -> int:
    """Bytes of the host card's whole stream-all ring for a ``rows``-row chunk (``formhp_cold_stream.ring_groups_for`` groups of
    ``FLLIPER_FORMHP_COLD_STREAM_WAVE`` expert-layers); 0 with the cold stream off or no env registry (unit context). nemochonk-1219 (p8): never
    more than the boot can stream at all (``stream_cap_bytes``)."""
    geo = _ring_geometry_uncapped(rows)
    if geo <= 0:
        return geo
    cap = stream_cap_bytes()
    if cap is not None and int(cap) < int(geo):
        RING_CAP["capped"] = int(RING_CAP["capped"]) + 1
        return max(0, int(cap))
    return geo


def _ring_geometry_uncapped(rows: int) -> int:
    """The full ring's bytes for ``rows`` rows (the body ``ring_bytes_geometry`` had)."""
    try:
        from flliper.srt import formhp_plan as P
        from flliper.srt.environ import envs
        from flliper.srt.layers.moe.formhp_cold_stream import ring_groups_for

        if not bool(envs.FLLIPER_FORMHP_COLD_STREAM.get()):
            return 0
        wave = max(1, int(envs.FLLIPER_FORMHP_COLD_STREAM_WAVE.get()))
        ring = int(envs.FLLIPER_FORMHP_COLD_STREAM_RING.get())
        deep = int(envs.FLLIPER_FORMHP_COLD_STREAM_RING_DEEP.get()) or ring
        g = ring_groups_for(int(rows), wave, ring, deep) if ring > 0 else 2
        return int(g * wave * P.expert_layer_bytes())  # formhp-expfmt-1030: the boot's expert format
    except Exception:  # noqa: BLE001 -- unit context: no ring term
        return 0


def demand_line_on() -> bool:
    """formhp-chunkfit-1031 ``FLLIPER_FORMHP_CHUNK_DEMAND_LINE`` (default ON; Notaus 0 = the per-row demand is max(growth/rows))."""
    return _switch("FLLIPER_FORMHP_CHUNK_DEMAND_LINE")


def small_demand_mib_per_row(rows: int, mib_per_row: Optional[float] = None,
                             line: Optional[Tuple[float, ...]] = None) -> float:
    """The per-row demand the small-chunk price multiplies by ``rows``.

    Old form: max(measured per-row allocation growth, SMALL_FLOOR_MIB_PER_ROW), the measured value being ``max(growth / rows)`` over
    every forward of the boot (``ChunkFit._collect``). formhp-chunkfit-1031 RATCHET (formb225 AWQ, boot_..._dkrnfawq..._133928):
    growth = a + b x rows (a fixed part: allocator rounding, the ring, the format's tier-call buffers) -- a narrow chunk's growth/rows
    carries a/rows, so every narrow chunk RAISED the per-row price of every width ("demand 0.40" -> "demand 0.56 MiB/row" between
    13:49 and 13:55), the price shrank the next chunk, which measured a still higher ratio. With the boot's measured line
    (``line`` = the demand hull's (a, b): least-squares slope, intercept raised over every point, so the line is never below a
    measured forward) the per-row demand AT THIS WIDTH is (a + b x rows) / rows -- capped by the old value (never a higher price than
    before: no width gets narrower, NVFP4 included) and floored as before (SMALL_FLOOR_MIB_PER_ROW)."""
    floor = small_floor_mib_per_row()   # nemochonk-1219 (p8): the boot model's own floor when its plan profile names one
    u_old = max(float(mib_per_row or 0.0), floor)
    r = int(rows)
    if line is None or r <= 0 or not demand_line_on():
        return u_old
    a, b = float(line[0]), float(line[1])
    # formhp-review6-1031 (review of f837fa645): beyond the widest measured forward the fitted slope is NOT extrapolated -- with
    # a >= 0 the widest forward bounds every wider one by its own per-row demand, and the hull is on or above it there: the line is
    # evaluated AT the widest forward (rmax / DEMAND_EXTRAPOLATE), never at a width the boot did not run. Inside the hull's range
    # (rows <= rmax) this price never decided anyway (min(small, hull) is the same with or without the line); beyond it the old
    # form extrapolated a slope the noise may have flattened (points 1024 / 900 MiB, 1200 / 950 MiB: 0.436 MiB/row at 4000 rows
    # for forwards that ran at 0.79).
    if len(line) > 2 and int(line[2]) > 0:
        r = min(r, max(1, int(line[2]) // int(DEMAND_EXTRAPOLATE)))
    return max(floor, min(u_old, a / float(r) + b))


def small_need_bytes(rows: int, mib_per_row: Optional[float] = None, ring: Callable[[int], int] = ring_bytes,
                     line: Optional[Tuple[float, ...]] = None) -> int:
    """formhp-prefill-1027: the tensor demand of a SMALL chunk (module note SMALL-CHUNK NEED): SMALL_SLACK x the per-row demand
    (:func:`small_demand_mib_per_row`: with a measured line (a, b) its value at this width, never above the old
    max(measured growth/rows, SMALL_FLOOR_MIB_PER_ROW)) x rows + SMALL_FIXED_MIB + the chunk's whole ring."""
    u = small_demand_mib_per_row(rows, mib_per_row, line)
    return int((SMALL_SLACK * u * max(0, int(rows)) + SMALL_FIXED_MIB) * MIB) + int(ring(int(rows)))


def hull_need_bytes(rows: int, fit: Tuple[float, float, int], ring: Callable[[int], int] = ring_bytes) -> int:
    """formhp-demandfit-1027: SMALL_SLACK x (a + b rows) + SMALL_FIXED_MIB.

    formhp-pfregress-1027 HULL-RING: no ring term. The hull's points are the allocation growth of whole prefill forwards and the
    stream-all ring is allocated INSIDE the round (``formhp_cold_stream._ring_for``) and dropped at its last window
    (``formhp_worker_forward``: ``end_round``), so every point already contains it; the extra ``+ ring`` counted it twice
    (formb98 d04fcaf411: hull=4841 MiB = 1.25 x (644 + 0.279 x 8896) + 256 + ring 675 for a chunk whose
    PDFLIP-VRAM-PEAK transient was 2234 MiB -- 8896-row chunks where 10880 fit). ``ring`` stays in the signature (callers)."""
    a, b, _rmax = fit
    return int((SMALL_SLACK * (a + b * max(0, int(rows))) + SMALL_FIXED_MIB) * MIB)


def effective_need_bytes(rows: int, sample: Optional[Tuple[int, int]], plan: Callable[[int], int] = plan_need_bytes,
                         mib_per_row: Optional[float] = None, ring: Callable[[int], int] = ring_bytes,
                         fit: Optional[Tuple[float, float, int]] = None) -> int:
    """The need ``fit_rows`` compares: up to SMALL_MAX_ROWS the smaller of the measured/plan need and the small-chunk demand,
    above it the measured/plan need alone (monotone in ``rows`` because the small price is never above the other one).
    formhp-demandfit-1027: with a measured demand hull (``fit``) every width up to its max rows is ALSO priced by the hull,
    the smaller price decides.

    formhp-pfpool-fix-1030: less the bytes a lend's kept pass pool already holds free for a pass of this width
    (:func:`_pool_credit`) -- the need is what the pass takes from the card, and ``avail`` no longer counts those bytes."""
    def price_of(r: int) -> int:
        return int(_effective_raw(r, sample, plan, mib_per_row, ring, fit))

    return _net_of_pool(price_of(int(rows)), int(rows), price_of) + _kv_staging(rows)


def _outside_bytes(rows: int) -> int:
    """What a pass of ``rows`` rows inside the kept pass pool takes BESIDE it, as the pool module learned it per form of the pass (the figure of the pool's own price); 0 for a pass that runs in
    no pool -- and for one priced by what passes of its width took: that price knows its own pool part, the credit stops there (:func:`_pool_credit`).
    qwen-1229 (FORMHP-PRICE-LEAST): never less than the model's table says of such passes. The pool module's figure is what the last eight passes of the form took, and they had found their buffers in torch's cache. Then one runs
    in two ranges where three were planned: of 3 412 passes of the 95B in a kept pool two took more than everything that was booked, 652 MiB for 90 and 672 for 239, with 256 beside either."""
    least = int(_least_mib("beside", rows) * MIB)
    if took_pool_bytes(rows) is not None:
        return least
    try:
        from flliper.srt import formhp_pfpool as _pp

        return max(least, int(_pp.outside_price_bytes(int(rows), fresh=False))) if _pp.on() and _pp.pool_pass_rows(int(rows)) else least
    except Exception:  # noqa: BLE001 -- no pool module: the credit's own caps
        return least


def _kept_rows() -> int:
    """The widest pass the kept pass pool was cut for: up to here a pass runs inside it. 0 = no pool is kept, or the price is one behind its drop."""
    try:
        from flliper.srt import formhp_pfpool as _pp

        w = int(_pp._LEND["rows_max"])
        return w if w > 0 and _pp.on() and not _pp.fresh_pool_pass(w) else 0
    except Exception:  # noqa: BLE001 -- no pool module
        return 0


def _net_of_pool(price: int, rows: int, price_of: Callable[[int], int], credit: Optional[Callable[[int], int]] = None) -> int:
    """What a pass of ``rows`` rows and ``price`` (its K/V staging apart) takes from the CARD while a pass pool is kept. ``price_of``: the price of another width, ``credit``: the pool's credit.

    The ONE place that asks whether a pass runs in the kept pool or in a new one -- for the width search (``ChunkFit._need_fn``), for what the decision books and prints as ``need=``
    (:func:`effective_need_bytes`), for the room asked of the expert rows (``ChunkFit._haus_ask``) and for a join's eager price (``formhp_scheduler_hooks``):

    * up to the width the kept pool was cut for the pass runs INSIDE it: the pool pays the pass's pool part, never what the pass takes beside it. The pool's own price keeps the two apart
      (formhp-oom229d-1101); a MEASURED price is one figure for both, and a pool larger than that figure paid all of it: booked 112 MiB, taken 1 158 (nacht37).
    * wider, the kept pool goes back to the card first and its bytes pay for anything.
    * a decision for a wider width does not know which of the two it ends in: the prompt's even pieces, a partner card or the door make the pass narrower than asked. nacht38: the pool was cut for
      4 038 rows, 4 096 were asked for, 4 037 ran, inside the pool -- taken for a new pool, 112 MiB booked, 1 322 taken, 327 left on the card. Both are priced, the dearer one counts.

    ds41-1229: so it is the place, too, of what a model's passes have taken beyond that price, by their kind (:func:`_missed_bytes`; formhp_vram_rest.missed: 0 for every model without the table)."""
    cred = _pool_credit if credit is None else credit

    def inside(p: int, r: int) -> int:
        cr = int(cred(r))
        return max(0, p - (min(cr, max(0, p - _outside_bytes(r))) if cr > 0 else 0))

    rows, kept = int(rows), _kept_rows()
    more = asked_bytes(rows)                                 # (beside the pool, or in it: a kept one was cut for a pass without it)
    if kept <= 0:
        return inside(int(price), rows) + _missed_bytes(rows, int(price)) + more
    if rows <= kept:
        return max(inside(int(price), rows), int(_rest.took_mib(rows, False) * MIB)) + more
    return max(0, int(price) + _missed_bytes(rows, int(price)) - max(0, int(cred(rows))), inside(int(price_of(kept)), kept)) + more


def _missed_bytes(rows: int, price: int) -> int:
    """ds41-1229: what a pass of ``rows`` rows that begins a pool of its own may take beyond ``price``: the item of its kind (formhp_vram_rest.missed_mib), and at least what lacks to the most such a pass has taken in this run
    where one went over its booking."""
    return max(0, int(_rest.missed_mib(rows, True) * MIB), int(_rest.took_mib(rows, True) * MIB) - int(price))


def _pool_credit(rows: int) -> int:
    """formhp-pfpool-fix-1030 DOUBLE COUNT: the kept shared pass pool's free bytes, for a pass it was already sized for
    (``formhp_pfpool.kept_credit``); 0 with the pool off / no lend / a wider pass / no pool module."""
    try:
        from flliper.srt import formhp_pfpool as _pp

        got, part = int(_pp.kept_credit(rows)), took_pool_bytes(rows)
        return got if part is None else min(got, part)                            # qwen-1224: a price by what passes took is smaller than the credit's own cap; what a pass takes beside its pool is never paid by it
    except Exception:  # noqa: BLE001
        return 0


#: formhp-roomsmall-1104: the small-pass price from MEASURED small passes -- (a MiB, b MiB/row, widest, smallest measured rows) of the upper hull over
#: the recent small passes' card growth (max(tensors, reserved growth) - staging, the clean probe of package R), or None while fewer than
#: SMALL_MEASURED_MIN were measured. Read by ``_effective_raw``; its version is in the price memo's key (``ChunkFit._need_fn``).
SMALL_MEASURED: Dict[str, Any] = {"fit": None, "ver": 0}
SMALL_MEASURED_MIN = 8
SMALL_MEASURED_KEEP = 24
SMALL_MEASURED_MIN_ROWS = 64
#: roomsmall review RS-2a: the allocator surcharge of a fresh small pass (reserved growth / tensors), an EMA over the fresh small passes; a
#: cache-served pass is lifted by it once SMALL_SURCHARGE_MIN fresh ones were measured (230bh replay: fresh p50 1.69, 230bj 1.24)
SMALL_SURCHARGE_ALPHA = 0.25
SMALL_SURCHARGE_MIN = 3
#: formhp-smallgraph-1108: the surcharge a cache-served point is lifted by before SMALL_SURCHARGE_MIN fresh passes taught one. Review A5 (upper quantile,
#: not a p50): the 50 fresh small passes of the recent boots (FORMHP-CHUNK-SMALL "tensors X, reserved growth Y", growth >= tensors) read p50 1.05,
#: p90 1.26, max 1.45; the boots' learned EMAs 1.11-1.47 -- 1.69 (the old 230bh replay p50) lies above the max of both and stays the seed
SMALL_SURCHARGE_SEED = 1.69


def small_cache_seed_on() -> bool:
    """formhp-smallgraph-1108 ``FLLIPER_FORMHP_CHUNK_GRAPH_PRICE`` (the same switch): cache-served small passes are points from the first one."""
    return graph_price_on()
#: roomsmall review RS-2b: the boot gate -- FORMHP-CHUNK-SMALL ON within this many seconds of the first small pass, else one WARN line names
#: the counts (fresh / cache-served lifted / cache-served not taken) and the surcharge
SMALL_GATE_S = 900.0


#: qwen-1223 FORMHP-CHUNK-SHORT: the widest pass that runs in the DECODE window (formhp_pfgraph: "not above the 64-row door window"), in buffers that stand since the boot; what the last ones took above
#: what was allocated at their start (:func:`note_short_pass`, the pass's own peak window), how many are kept, from how many on they price the next
SHORT_ROWS = 64
SHORT_KEEP, SHORT_SURE = 8, 3
SHORT_TOOK: "collections.deque[int]" = collections.deque(maxlen=SHORT_KEEP)
#: on top of twice the dearest of them: three segments of the allocator (20 MiB each) it may have to open for a few small tensors
SHORT_ROOM = 64 * (1 << 20)


def note_short_pass(rows: int, took: int) -> None:
    """``model_executor.vram_peak_window``: a prompt pass of ``rows`` rows ended; ``took`` bytes = its peak less what was allocated at its start. What it had experts of host RAM in is no part of the price: :func:`short_stage`."""
    if 0 < int(rows) <= SHORT_ROWS:
        from flliper.srt import formhp_pfpool as _pp

        staged, ring = _pp.take_staged()
        took, kind = max(0, int(took) - staged), "ring" if ring else "calls"
        SHORT_STAGES["passes"] += 1
        if staged:
            SHORT_STAGES[kind] += 1
            if staged > SHORT_STAGES[f"{kind}_most"]:
                SHORT_STAGES[f"{kind}_most"] = staged
                SMALL_MEASURED["ver"] = int(SMALL_MEASURED.get("ver", 0)) + 1      # (:func:`short_most` moves: the price memo's key)
        priced = short_pass_bytes(rows)
        if priced is not None and int(took) > priced:
            # qwen-1224: once in 587 passes of four logs of 24.12., 147 MiB for the 86 it was priced at -- the hard line stands 400 MiB below, but nobody would have known
            logger.warning("FORMHP-CHUNK-SHORT a pass of %d rows took %.0f MiB, %.0f more than the %.0f it was priced at (twice the dearest of the last %d and %d MiB); the next ones are priced by this one",
                           int(rows), int(took) / MIB, (int(took) - priced) / MIB, priced / MIB, len(SHORT_TOOK), SHORT_ROOM // MIB)
        if asked_of_the_last(rows) > 0:
            return                                           # (ds41-1229: its item is no part of the next ones' price, and twice the dearest of the last eight is)
        before = (len(SHORT_TOOK) >= SHORT_SURE, max(SHORT_TOOK, default=0))
        SHORT_TOOK.append(max(0, int(took)))
        if before != (len(SHORT_TOOK) >= SHORT_SURE, max(SHORT_TOOK)):
            SMALL_MEASURED["ver"] = int(SMALL_MEASURED.get("ver", 0)) + 1          # the price memo's key


def short_most() -> int:
    """The most the last short passes took, with the most any of this run had experts of host RAM in; 0 = none has run."""
    return max(SHORT_TOOK) + max(SHORT_STAGES["ring_most"], SHORT_STAGES["calls_most"]) if SHORT_TOOK else 0


def short_pass_bytes(rows: int) -> Optional[int]:
    """What a pass of ``rows`` rows takes when it runs in the decode window; None = it does not, or fewer than :data:`SHORT_SURE` were measured.

    WHY (start 12b, 73bcc007f2, 23.12.). A question of 46 tokens, the server at rest: priced 465 MiB (demand x 1.25 + 256 + ring 168; ``small_measured_bytes`` never had a point, a pass below 64 rows
    is none), taken 10 MiB (PDFLIP-VRAM-PEAK phase=chunk rows=46 transient_mib=10, no reserved byte more). For the 465 the card stood 506 MiB under its line, so the 5090 gave 144 experts to the CPU, 106 ms in
    front of the pass, and 48 more at the second look. 20 of the 64 short passes of that run waited so (119 ms on average)."""
    if not 0 < int(rows) <= SHORT_ROWS or len(SHORT_TOOK) < SHORT_SURE or not _switch("FLLIPER_FORMHP_CHUNK_SHORT"):
        return None
    return 2 * max(SHORT_TOOK) + SHORT_ROOM


#: FORMHP-SHORT-STAGE: what a short pass may have experts of host RAM in however little the card has: half of what :data:`SHORT_ROOM` adds to its price
SHORT_STAGE_LEAST = SHORT_ROOM // 2


def short_stage() -> Optional[int]:
    """Bytes the pass under way may have experts of host RAM in on this card, all its buffers together; None = as many as it likes: it has more than :data:`SHORT_ROWS` rows, or was priced by the formula, and they are in its price.

    WHY. A short pass is priced by what the last ones took, and most of them bring this card nobody: 3 to 12 MiB. The next one had two experts to bring, and FORMHP-ROUTED-RING made room for 42: a pass of 31 rows priced at 96 MiB
    took 320, and an RTX 5090 stood at 245 MiB, below the hard line (DeepSeek-V4.1). With such a pass among the last eight every short one was priced at 620 to 845 MiB instead, and expert rows were given back in front of questions
    that took 12.

    WHAT HOLDS NOW. Their buffers stand beside the price and never in it (:func:`note_short_pass`), and are as large as what the card has over the price and its hard line at this moment: groups of fewer experts, more waves for a
    window that has many."""
    from flliper.srt import formhp_pfpool as _pp

    rows = _pp.rows_now()
    price = short_pass_bytes(rows) if 0 < rows <= SHORT_ROWS else None
    return None if price is None else max(SHORT_STAGE_LEAST, short_rest_room() - price)


#: the short passes of this run: how many, and how many had experts of host RAM on this card in the ring / in buffers a call, with the most bytes of either
SHORT_STAGES: Dict[str, int] = {"passes": 0, "ring": 0, "ring_most": 0, "calls": 0, "calls_most": 0}


#: their post in the card's book, as large as they are and as long as they stand
SHORT_STAGE_POST = "experts of host RAM in a short pass (FORMHP-SHORT-STAGE)"


def note_short_stage(n: int, ring: bool, drawn: Optional[int] = None) -> None:
    """``n`` bytes of buffers for experts of host RAM stand in the pass under way: FORMHP-ROUTED-RING's, or a call's own. ``drawn`` = what torch has asked the driver for them (None = nobody has looked)."""
    from flliper.srt import formhp_pfpool as _pp
    from flliper.srt import formhp_vram_ledger as led

    if 0 < _pp.rows_now() <= SHORT_ROWS:
        _pp.note_staged(int(n), ring, drawn)
        led.post(SHORT_STAGE_POST, int(n) / MIB)


def short_stage_over() -> None:
    """They have gone back: the ring at the pass's last window or for one of another size, a call's own with the pass."""
    from flliper.srt import formhp_vram_ledger as led

    if led.held_mib(SHORT_STAGE_POST) is not None:
        led.post(SHORT_STAGE_POST, 0.0)


def short_stages_text() -> str:
    s = SHORT_STAGES
    return f"{s['passes']} short passes: experts of host RAM in the ring in {s['ring']} (at most {s['ring_most'] >> 20} MiB), in buffers a call in {s['calls']} (at most {s['calls_most'] >> 20} MiB)"


#: qwen-1224 FORMHP-TOOK-PRICE: what a pass of 65 to 4 096 rows takes, by what the passes of THIS run took. Per class of rows (its upper edge): how many passes told all of it, the largest pool a
#: pass made anew with cold experts in it and without any, the most a pass took beside its pool, the most one took in all (the first and the last without the ring's second group: :func:`ring_second_bytes`). ``TOOK_SURE``
#: passes price a width; on top ``TOOK_ROOM``: by so much passes of one width differ
#: (start 16h, 112 passes, each priced by the ones before it: none took more; without it one did, by 39 MiB)
TOOK_ENV, TOOK_SURE, TOOK_ROOM = "FLLIPER_FORMHP_TOOK_PRICE", 3, 64 * (1 << 20)
TOOK_EDGES = (128, 256, 512, 768, 1024, 1280, 1536, 1792, 2048, 2304, 2560, 2816, 3072, 3584, 4096)
TOOK: Dict[int, List[int]] = {}
TOOK_STATS: Dict[str, int] = {"passes": 0, "over": 0}
#: .. and what they took in the last boots of this model on this card (:func:`arm_took`), by so much more dear: it prices a width until this boot's own passes do, and is forgotten at the first pass that takes more
TOOK_SEED: Dict[int, List[int]] = {}
TOOK_SEED_MARGIN = 1.1


#: qwen-1226 FORMHP-PASS-WAYS: 1 = the passes run other ways than this server's first ones (:meth:`ChunkFit._ways_look`): nothing they take is written down for the next start
WAYS_AWAY: Dict[str, int] = {"away": 0}


def took_price_on() -> bool:
    """``FLLIPER_FORMHP_TOOK_PRICE`` (default 1; 0 = the prices of before; read at every price, so it acts in the running server: formhp_pf2b_switches)."""
    return str(os.environ.get(TOOK_ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def took_parts(rows: int) -> Optional[Dict[str, int]]:
    """What the passes of this run say about one of ``rows`` rows (bytes), None = nothing (switched off, another width, no pass yet).

    ``low``: the most a pass of this class or a narrower one took: no price is ever under it. ``n``: passes of this class and the wider ones that had to be asked until there were ``TOOK_SURE`` (a wider pass takes
    no less); ``pool`` / ``beside``: the largest of those and the narrower ones, each by itself; ``upto``: the widest class asked. A pass that streamed no cold expert says nothing about the ring: its pool counts with
    the ring of ``rows`` rows on top (three passes of 3 045 rows without a cold expert had made 702 to 738 MiB, the fourth streamed 78 and made 1 124).

    WHY (start 16h, d31ce7837c, 24.12.2026). 25 passes of 1 000 to 2 300 rows: priced at 1 497 MiB on average, taken 643, none more than its price. The pool's line lies over every pass up to
    27 000 rows (1 038 MiB + 0.17 a row), the hull adds a quarter, 256 MiB and the ring. So nine questions of nine borrowed 762 to 1 524 MiB of expert rows although 1 066 to 1 552 lay free over the hard line,
    their 243 to 536 experts went to host RAM, and the same pass fetched them from there again: 110 to 190 ms of its 450, the loan's 85 to 130 not counted. The place kept free for the next question (1 534 MiB)
    was there, too: for 1 024 rows at that price."""
    r = int(rows)
    if not SHORT_ROWS < r <= TOOK_EDGES[-1] or not (TOOK or TOOK_SEED) or not took_price_on():
        return None
    got = _took_walk(r, TOOK)
    if not got["sure"] and TOOK_SEED:
        both = _took_walk(r, _took_with_seed())
        if both["sure"]:
            got = {**both, "low": got["low"], "seed": 1}
    return got


def seen_took() -> Tuple[Tuple[int, float], ...]:
    """ds41-1229: what passes of up to 4 096 rows took at the most in the starts behind the model's plan profile (formhp_vram_rest.seen, ``took``: (up to so many rows, MiB) .., rising); () = the profile has no such table, or this start is
    set up otherwise (formhp_pass_price.as_seen)."""
    return tuple(_rest.seen().get("took") or ()) if _PASS_PRICE.as_seen() else ()


#: ds41-1229: does somebody whose prompt the next pass may read want every row of it computed (:func:`note_asked`)? And what its item is called in the card's book
ASKED: Dict[str, bool] = {"rows": False}
ASKED_NAME = "every row of the prompt is asked for (log probabilities, or no answer at all)"


def wants_all_rows(req: Any) -> bool:
    """Log probabilities are worked out of every row; a request without an answer (``max_new_tokens`` 0) has no last row the others could be left out for; and who asks for the hidden states gets them all
    (models/deepseek_v41_server.forward: ``whole``)."""
    return any(bool(getattr(req, what, False)) for what in ("return_logprob", "is_prefill_only", "return_hidden_states"))


def note_asked(reqs: Iterable[Any]) -> bool:
    """The scheduler in front of every pass that is sized: ``reqs`` = whose prompts it may read. Where one of them wants them all (:func:`wants_all_rows`) the model computes EVERY row of the piece through its upper blocks, not those
    the last one depends on, and the prompt's log probabilities are worked out of them (:func:`asked_bytes`)."""
    ASKED["rows"] = any(wants_all_rows(r) for r in reqs if r is not None)
    return ASKED["rows"]


def asked_bytes(rows: int, asked: Optional[bool] = None) -> int:
    """What a pass of ``rows`` rows takes more for that, by the sizes of what is made (plan profile ``all_rows``: ``row_bytes``, ``mib``); 0 where nobody asks, and for a model without the figures."""
    if not (ASKED["rows"] if asked is None else asked):
        return 0
    more = _rest.all_rows()
    return 0 if not more else int(max(0, int(rows)) * float(more["row_bytes"]) + float(more["mib"]) * MIB)


def asked_of_the_last(rows: int) -> int:
    """.. of the pass of ``rows`` rows that has just ended: booked as an item, so no line and no table of prices learns it."""
    return asked_bytes(rows, True) if _ACTIVE_FIT and bool(getattr(_ACTIVE_FIT[-1], "_asked_ran", False)) else 0


def _up_to(table: Sequence[Tuple[int, float]], rows: int) -> float:
    return float(next((m for e, m in table if rows <= e), table[-1][1])) if table else 0.0


def measured_price_bytes(rows: int) -> Optional[int]:
    """ds41-1229: the price of a pass of ``rows`` rows by what passes of its class and the narrower ones took and by nothing else: the most in the starts behind the profile's table, in the last boots and in this run, and
    :data:`TOOK_ROOM`. A pass above the widest class costs at least what that class does, one of the decode window at the most what the narrowest does. None = a model without the table, or the switch is off.
    A pass that streams every cold expert takes more than one that streams what its rows ask for, and from how many rows on it does is learned as the server runs: it has figures of its own (``streamed``), and none streams all
    that was not booked for it (:meth:`ChunkFit._book_way`).

    WHY: :func:`took_price_bytes` lets what was measured only LOWER the price of before. That one follows the passes this server happened to begin with. A run that began with a prompt of 126 000 tokens had 3 136 rows at 1 187
    MiB, by a pass of 2 549 rows through the upper half of the blocks and passes that found their tokens computed; eight boots before it had seen such a pass take 1 860. 24 levels of expert rows stayed lent beside it, it took
    1 658 MiB and died. The next run had 733 rows at 348 (they took 1 075) and 2 891 at 1 371 (1 728). A maximum does not ask which pass came first, never falls with the rows, and what one takes beyond it is in it at once."""
    table = seen_took()
    if not table or not took_price_on():
        return None
    r = min(max(int(rows), SHORT_ROWS + 1), TOOK_EDGES[-1])
    mine = next(e for e in TOOK_EDGES if r <= e)
    ours = max([short_most()] + [t[4] for by in (TOOK, TOOK_SEED) for e, t in by.items() if e <= mine])      # (the short ones of the decode window are in no class: what they took is the least of every width)
    # the table's starts had one group, and this run's passes are written down without the other. One that streams them all has none, but costs no less than one that has: it may launch with fewer rows than it was decided for, or its
    # windows have it ask for its experts after all, and what is booked is this price
    asks = max(int(_up_to(table, r) * MIB), ours) + second_group_upto(int(rows))
    return max(asks, int(_up_to(_rest.seen().get("streamed") or (), r) * MIB) if _PASS_PRICE.streams_all(int(rows)) else 0) + TOOK_ROOM


def _as_measured(rows: int, price: int) -> int:
    """``price``, the one of all the lines and passes of this run, as :func:`measured_price_bytes` has it. A pass above the widest class keeps it, but costs no less than a narrower one took."""
    m, r = measured_price_bytes(int(rows)), int(rows)
    if m is None:
        return int(price)
    if r <= SHORT_ROWS:
        return min(int(price), m)
    return m if r <= TOOK_EDGES[-1] else max(int(price), m, int(_PASS_PRICE.narrower_mib(r) * MIB))


#: qwen-1229 (FORMHP-PRICE-LEAST, :func:`least_price_bytes`): 0 = a price may fall as low as the passes of this run say; read at every price
LEAST_ENV = "FLLIPER_FORMHP_PRICE_LEAST"
#: the narrowest pass whose ring has a second group, if it asks for its experts at all (formhp_routed_ring.front)
SECOND_FROM = 1025


def price_least_on() -> bool:
    return str(os.environ.get(LEAST_ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def _least_mib(what: str, rows: int) -> float:
    """What the model's table (formhp_vram_rest.least) says a pass of ``rows`` rows took at the most, less what stays free beside a pass for one that goes over its price; 0.0 = nothing."""
    table = _rest.least(what) if int(rows) > SHORT_ROWS and price_least_on() else ()
    return max(0.0, _up_to(table, int(rows)) - _rest.carried_mib())


def least_price_bytes(rows: int) -> int:
    """qwen-1229 FORMHP-PRICE-LEAST: no pass of ``rows`` rows is priced under this, whatever the passes of this run were like: what one of its width or a narrower one took at the most in the starts behind the model's table
    (formhp_construct.passes_least), in the last boots and in this run, less what stays free beside a pass for one that goes over its price (formhp_vram_rest.carried_mib). It never falls with the rows. A pass above the widest
    class costs at least what that class does: the rule of what passes took ends there (:func:`took_parts`), and behind cheap ones 4 097 rows could cost a sixth of what 4 096 do. 0 = the model has no table, the pass runs in
    the decode window, or the switch is off.

    WHY. The lines of the pool and of the tensors learn from what a server happens to begin with, and what was measured before it may only lower a price (:func:`took_price_bytes`). A server whose first pass had 2 112 rows
    and no cold expert (486 MiB) priced 3 008 rows at 1 169 MiB: one pass of 0.7 times the width lifts the careful figure for a pool nobody has measured (formhp_pfpool.calibrated_row_mib, fresh_floor_mib). 2 752 rows ran and
    took 1 454. Behind passes without a cold expert 175 rows were priced at 291 MiB, streamed 960 of them and took 817. Of 11 499 passes in 28 starts 54 took more than their price, two of them by more than what stays free
    beside a pass: on a card that is full, with everything in use that is booked beside it, those two would have found nothing.

    WHY LESS THAT REST. It stands over every price and is there for the pass that misses it: price and rest TOGETHER hold the dearest pass that was seen, and neither the rest nor any line moves. Priced in full, the dearest of
    some hundred passes would send 29 of a hundred follow-up questions of up to 1 024 rows for a loan of expert rows first, 200 ms each in the middle and 340 for one in ten (13 591 decisions of those starts without a kept
    pool); so it is nine, in the last starts four. A kept pool pays no more of it than of the price before: 34 decisions of 9 555 beside one become too dear for the card, none in the last starts, and in 21 of them the pool
    had too little left to give.

    Each of the 28 starts against a table of the other 27: none of its passes takes more than price and rest."""
    r = int(rows)
    if r <= SHORT_ROWS or not _rest.least("took") or not price_least_on():
        return 0
    mine = next((e for e in TOOK_EDGES if r <= e), TOOK_EDGES[-1])
    last = max((t[4] for by in (TOOK, TOOK_SEED) for e, t in by.items() if e <= mine), default=0) - int(_rest.carried_mib() * MIB)
    # the table's passes, and those of the last boots, are written down without the ring's second group (:func:`note_took`). One that streams every cold expert has none, and costs no less than one that has (:func:`measured_price_bytes`)
    return max(int(_least_mib("took", r) * MIB), last) + second_group_upto(r)


def short_rest_bytes(rows: int) -> Optional[int]:
    """FORMHP-SHORT-REST: what a pass of ``rows`` rows takes at the most, by what such passes took -- up to :data:`SHORT_ROWS` in this run, above that in this run and the last boots. None = not enough of them yet.
    qwen-1229 (FORMHP-PRICE-LEAST): and no less than any price of that width (:func:`least_price_bytes`), or the way without a decision lets in what a decision would not. Behind three passes that streamed no expert (10 MiB
    each) 100 rows were let in at 158 MiB; the dearest pass of up to 128 rows took 550."""
    if int(rows) <= SHORT_ROWS:
        return short_pass_bytes(rows)
    t = took_parts(rows)
    return max(max(t["low"], t["pool"] + t["beside"]) + TOOK_ROOM, measured_price_bytes(rows) or 0, least_price_bytes(rows)) if t and t["sure"] else None


def short_rest_room() -> int:
    """.. and what the card has for it over its hard line (the user's reserve and the near-OOM line): the driver's free bytes less all that is on its way to the card on another thread -- a map-up, a seat pair, an owed
    return, the experts' fill, the exchange's staging. The allocator's cache is not counted."""
    import torch
    from flliper.srt import formhp_vram_ledger as led

    coming = ceiling_mapup_pending_bytes() + seat_map_pending_bytes()          # (read in front of the card, as in ``ChunkFit.decide``: taken off twice at the worst)
    free, _total = _driver_free(torch)
    ahead, stage = side_transient_bytes()
    floor = max(int(NEAR_OOM_MIB), int(led.card_floor_mib(NEAR_OOM_MIB))) * MIB
    return max(0, int(free) - coming - _return_owed_bytes() - books_bytes(fill_transient_bytes(), ahead, stage, 0, 0) - floor)


def _took_with_seed() -> Dict[int, List[int]]:
    """This boot's table and the last boots' as one: the passes counted together, of every other figure the largest."""
    out = {e: [t[0], *(int(x * TOOK_SEED_MARGIN) for x in t[1:])] for e, t in TOOK_SEED.items()}
    for e, t in TOOK.items():
        o = out.get(e)
        out[e] = list(t) if o is None else [o[0] + t[0], *(max(a, b) for a, b in zip(o[1:], t[1:]))]
    return out


def _took_walk(r: int, table: Mapping[int, Sequence[int]]) -> Dict[str, int]:
    low, cold, bare, beside, n, upto = 0, 0, 0, 0, 0, 0
    for e in TOOK_EDGES:
        mine = e < r or upto == 0                                               # this class or a narrower one (upto = 0: the class of ``r`` has not been passed yet)
        if not mine and n >= TOOK_SURE:
            break
        t = table.get(e)
        if t is not None:
            cold, bare, beside = max(cold, t[1]), max(bare, t[2]), max(beside, t[3])
            low = max(low, t[4]) if mine else low
            n += t[0] if e >= r else 0
        if e >= r:
            upto = e
    second = ring_second_bytes(r)
    pool = max(cold + second if cold > 0 else 0, bare + int(ring_bytes(r)) if bare > 0 else 0)
    return {"low": low + second if low > 0 else 0, "pool": pool, "beside": beside, "n": n, "upto": upto, "sure": int(n >= TOOK_SURE)}


def arm_took(key: Optional[str], path: Optional[str] = None) -> str:
    """At the boot (host rank, behind ``formhp_pfpool.arm_seed``): what short passes took in the last boots of this model on this card, so that the first question behind a start is priced like the hundredth.
    ``FLLIPER_FORMHP_PFPOOL_BOOT_SEED=0``: nothing is taken over, as there. -> the line said. Never raises."""
    TOOK_SEED.clear()
    said = "nothing is taken over from the last boots"
    try:
        if key and _switch("FLLIPER_FORMHP_PFPOOL_BOOT_SEED"):
            from flliper.srt import formhp_boot_measure as BM

            got, boots = BM.took_table(key, 5, path)
            TOOK_SEED.update({e: t for e, t in got.items() if e in TOOK_EDGES})
            sure = [e for e in TOOK_EDGES if TOOK_SEED and _took_walk(e, TOOK_SEED)["sure"]]
            said = (f"{sum(t[0] for t in TOOK_SEED.values())} passes of {boots} boot(s) price widths up to {sure[-1]} rows from the first question on, by {TOOK_SEED_MARGIN} times what they took" if sure
                    else f"no boot of this model has measured enough short passes on this card (key {key})")
    except Exception as exc:  # noqa: BLE001 -- the store is a help, never in the boot's way
        TOOK_SEED.clear()
        said = f"the last boots' figures could not be read ({type(exc).__name__}: {str(exc)[:120]})"
    SMALL_MEASURED["ver"] = int(SMALL_MEASURED.get("ver", 0)) + 1
    logger.info("FORMHP-TOOK-PRICE SEED %s; this boot's own passes take over, three of a width", said)
    return said


def took_price_bytes(rows: int, old: int) -> int:
    """The price of a pass of ``rows`` rows; ``old`` = what it costs by the rules of before. Once ``TOOK_SURE`` passes were seen it is what they took (and :data:`TOOK_ROOM`), never above ``old`` -- but never below
    the most a pass of this width or a narrower one ever took in this run either: a pass that takes more than any before it prices the next. Where there is a hull over this run's own small passes
    (:func:`small_measured_bytes`: above every one of them, at each width by itself) that is the bound, not the class of widths."""
    t = took_parts(rows)
    if t is None:
        return int(old)
    price = int(old)
    if t["sure"]:
        price = min(price, t["pool"] + t["beside"] + TOOK_ROOM + _took_context(rows))
    hull = small_measured_bytes(int(rows))
    return max(price, hull if hull is not None else t["low"] + TOOK_ROOM if t["low"] > 0 else 0)


def _took_context(rows: int) -> int:
    """The index's logits of a pass at this context beyond those of the passes that were measured (formhp-oom229d-1101: at most one budget class, they stop growing at some 17 000 tokens)."""
    try:
        from flliper.srt import formhp_pfpool as _pp

        return max(0, int(_pp.context_term_bytes(int(rows))))
    except Exception:  # noqa: BLE001 -- no pool module: no such term in the old price either
        return 0


def took_pool_bytes(rows: int) -> Optional[int]:
    """The pool's part of that price: a kept pool pays this much of a pass, never what the pass takes beside it. None = the width is not priced by what passes took."""
    t = took_parts(rows)
    if t is None or not t["sure"]:
        return None
    m = measured_price_bytes(rows)
    return t["pool"] + _took_context(rows) if m is None else max(0, min(t["pool"], m - TOOK_ROOM - t["beside"]))        # (ds41-1229: that price is what ONE pass took, not the most of either part)


def cold_streamed() -> Optional[int]:
    """Experts the 5090 has streamed from host RAM since the boot (its cold stream's own count); None = there is no such stream, or it does not say. Asks ``sys.modules`` only (the rule of :func:`ring_parts`)."""
    try:
        wf = sys.modules.get("flliper.srt.formhp_worker_forward")
        cs = getattr(wf.get_formhp_host_runtime(), "cold_stream", None) if wf is not None else None
        return int(cs.stats["experts"]) if cs is not None else None
    except Exception:  # noqa: BLE001 -- unreadable: the pass counts as one with cold experts, as it was measured
        return None


def note_took(rows: int, pool: Optional[int], beside: int, priced: Optional[Tuple[int, int]] = None, cold: bool = True, second: int = 0, kv: int = 0) -> None:
    """A prompt pass of ``rows`` rows ended: ``pool`` = the pass pool it made anew (None = it ran in a kept one, which says nothing about its need), ``beside`` = what else it took from the card; ``priced`` =
    (rows, bytes) of the decision it ran under; ``cold`` = it streamed cold experts; ``second`` = the bytes of its pool the table is kept without (:func:`ring_second_bytes`; what its ring had, 0 where nobody knows: a
    price is too high then, never too low); ``kv`` = the prompt's keys and values it had on the card, in none of the figures (for the line). One line a pass; one that took more than its price is a warning, and the next ones are priced by it."""
    r = int(rows)
    if not SHORT_ROWS < r <= TOOK_EDGES[-1]:
        return
    e = next(x for x in TOOK_EDGES if x >= r)
    t = TOOK.setdefault(e, [0, 0, 0, 0, 0])
    before, took, i = list(t), max(0, int(pool or 0)) + max(0, int(beside)), 1 if cold else 2
    less = min(max(0, int(second)), max(0, int(pool or 0))) if cold else 0
    t[0] += int(pool is not None)
    t[i], t[3], t[4] = max(t[i], max(0, int(pool or 0)) - less), max(t[3], int(beside)), max(t[4], took - less)
    if before != t:
        SMALL_MEASURED["ver"] = int(SMALL_MEASURED.get("ver", 0)) + 1              # the price memo's key
    if before[1:] != t[1:] or t[0] == TOOK_SURE:
        try:                                                                       # for the next boot (the side thread writes it)
            from flliper.srt import formhp_boot_measure as BM

            if not WAYS_AWAY["away"]:                                             # (FORMHP-PASS-WAYS: not what passes take another way than the start's)
                BM.note_took(TOOK)
        except Exception as exc:  # noqa: BLE001 -- the store is for the next boot, never in this one's way
            _named_swallow("took table", exc, "the next boot starts without this one's figures")
    over = priced is not None and took > int(priced[1])
    if over and TOOK_SEED and not seen_took():               # (ds41-1229: without them the price would fall behind a pass that took more)
        TOOK_SEED.clear()
        SMALL_MEASURED["ver"] = int(SMALL_MEASURED.get("ver", 0)) + 1              # (the price memo's key: it was filled with them)
        logger.warning("FORMHP-TOOK-PRICE SEED forgotten: a pass of %d rows took more than its price: this boot's passes are not the last boots'", r)
    TOOK_STATS["passes"] += 1
    TOOK_STATS["over"] += int(over)
    p = took_parts(r)
    text = "off (%s=0)" % TOOK_ENV if p is None else "%d MiB for up to %d rows (%s)" % (
        (p["pool"] + p["beside"] + TOOK_ROOM) // MIB, e, "pool %d + beside %d + %d, by %d passes up to %d rows%s" % (p["pool"] // MIB, p["beside"] // MIB, TOOK_ROOM // MIB, p["n"], p["upto"], ", the last boots' with them" if p.get("seed") else "")
        if p["sure"] else "not in force: %d of %d passes" % (p["n"], TOOK_SURE))
    (logger.warning if over else logger.info)(
        "FORMHP-TOOK-PRICE a pass of %d rows took %d MiB (pool %s + beside %d%s), priced at %s%s; what passes took prices the next at %s; passes=%d over=%d", r, took // MIB,
        "%d anew" % (int(pool) // MIB) if pool is not None else "kept", int(beside) // MIB, ("" if cold else ", no cold expert") + (f", the prompt's keys and values {int(kv) // MIB} apart" if kv > 0 else ""), "%d for %d rows" % (int(priced[1]) // MIB, int(priced[0])) if priced is not None else "?",
        ": MORE than its price, the next ones are priced by this one" if over else "", text, TOOK_STATS["passes"], TOOK_STATS["over"])


#: qwen-1224 FORMHP-SMALL-PASS-ROOM: rows of the pass whose room stays free, the most MiB it may ask for, and the switch ("auto" = the price below, 0 = nothing is kept, a number = MiB)
SMALL_PASS_ROOM_ENV, SMALL_PASS_ROWS, SMALL_PASS_ROOM_MAX_MIB = "FLLIPER_FORMHP_SMALL_PASS_ROOM", 1024, 1536.0
#: qwen-1224: the rows themselves (read every time, so sizes can be compared in one running server). 1 024 cover three quarters of an agent's follow-ups; the ones above them borrow (138 to 250 ms) or are read in two
#: passes (190 to 650 ms between them and a second pass's fixed 300): start 16g2, 24.12.2026, 9 of 11 questions of 940 to 2 280 new tokens did one or the other. The price of the wider place are the 5090's
#: coldest expert rows, about a level (126.6 MiB, one expert a layer) for every 450 rows.
SMALL_PASS_ROWS_ENV = "FLLIPER_FORMHP_SMALL_PASS_ROWS"
#: qwen-1224: ... and the rows it is kept for as soon as such a pass is priced by what passes took: the widest of these that was measured (2 816: all but one of the agent set's follow-ups)
SMALL_PASS_WIDE = (2816, 2560, 2304, 2048)


def small_pass_rows() -> int:
    """Rows of the question whose pass finds its place without a loan."""
    try:
        return max(64, int(float(os.environ.get(SMALL_PASS_ROWS_ENV, "") or SMALL_PASS_ROWS)))
    except ValueError:
        return SMALL_PASS_ROWS


#: ``ChunkFit._pass_less``: widths the plan line gave way for, and what a pass left free at its lowest (MiB, ``ChunkFit._note_low``)
PASS_LESS: Dict[str, Any] = {"n": 0, "low_mib": None}
#: qwen-1224: the plan line is where the card stands at REST; a pass whose price is known may go down to the hard line. The five places that kept the gigabyte beside a running pass ask
#: this switch: the width (``ChunkFit._pass_less``), a short request's place in another one's pass (formhp_scheduler_hooks), what is lent in front of a pass (``_haus_ask``), the kept pool (``_drop_option``) and
#: the prompt's arena beside it (:func:`_arena_soft_bytes`)
SOFT_LINE_ENV = "FLLIPER_FORMHP_SOFT_LINE"
SEVERAL_PRICE = 1.2


def soft_line_on() -> bool:
    return str(os.environ.get(SOFT_LINE_ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


#: main-1224 (FORMHP-SOFT-LINE-REST): beside a WIDE pass stays what one has taken over its booking (formhp_vram_rest.pass_rest_mib), it is held against the card's own reading, and no width is too wide to be asked.
#: 0 = near-OOM and the OOM step, the book's room, and only widths up to the widest pass that was measured
SOFT_REST_ENV = "FLLIPER_FORMHP_SOFT_LINE_REST"


def soft_rest_on() -> bool:
    return str(os.environ.get(SOFT_REST_ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def hard_line_mib() -> int:
    """What has to stay free whatever runs: near-OOM and the card's OOM step (the user reserve is a book of its own)."""
    return int(NEAR_OOM_MIB) + int(lend_keep_oom_step_mib())


def small_pass_room_mib() -> float:
    """What the 5090 keeps free when it hands its spare VRAM to expert rows (``formhp_vram_haus._grow_experts``): the price of the next follow-up's pass, at most :func:`small_pass_rows` rows.

    WHY (start 15c, 667a93d5be, 24.12.2026, one agent's conversation, 24 questions of 57 to 3 487 new tokens): at rest the experts took every byte over the near-OOM line (5 to 7 levels, 240 to
    336 experts), so the next question stood under it and they were taken back in front of its pass, on the scheduler thread: 37 gives in 45 s, 45 to 280 ms each -- the whole spread of the planning (20 to 40 ms
    without one, 94 to 363 with) -- and where the width was chosen for what was left a question was cut in two passes (89 rows: 64 + 25; 474: 448 + 52; 466: 256 + 210), each a whole pass of 320 to 430 ms. Half of
    the agents' follow-ups have up to 282 new tokens, three quarters up to 1 024. 0.0 = switched off, or no width was decided yet."""
    w = str(os.environ.get(SMALL_PASS_ROOM_ENV, "") or "auto").strip().lower()
    if w in ("0", "false", "off", "no"):
        return 0.0
    if w not in ("auto", "1", "on", "true", "yes"):
        try:
            return max(0.0, float(w))
        except ValueError:
            pass
    fit = _ACTIVE_FIT[-1] if _ACTIVE_FIT else None
    if fit is None:
        return 0.0
    try:
        rows, price = small_pass_rows(), lambda r: max(0, int(fit._need_fn(fit.demand_fit(), live=False)(int(r)))) / MIB
        if not str(os.environ.get(SMALL_PASS_ROWS_ENV, "") or "").strip():
            # qwen-1224 (FORMHP-TOOK-PRICE): start 16h kept 1 534 MiB, the price of 1 024 rows, and nine questions of nine borrowed: 1 636 rows were priced at 1 690 MiB, 1 553 lay there, they take some 640
            # (24.12.2026). At what passes really take, one of the wide follow-ups finds its place in those bytes: the item is for the widest that was measured, and never larger than it was
            known = next((r for r in SMALL_PASS_WIDE if (took_parts(r) or {}).get("sure")), None)
            if known is not None:
                return min(SMALL_PASS_ROOM_MAX_MIB, price(known))
            if (took_parts(rows) or {}).get("sure"):                            # until three wide ones have been seen the item is what it was before: at the measured price of 1 024 rows alone the experts took levels that the first wider question borrowed again
                raw = lambda r: int(_effective_raw(int(r), fit.sample, plan_need_bytes, fit.demand_mib_per_row, ring_bytes, fit.demand_fit(), took=False))      # noqa: E731
                return min(SMALL_PASS_ROOM_MAX_MIB, (_net_of_pool(raw(rows), rows, raw) + _kv_staging(rows)) / MIB)
        return min(SMALL_PASS_ROOM_MAX_MIB * max(1.0, rows / SMALL_PASS_ROWS), price(rows))
    except Exception:  # noqa: BLE001 -- no price: the surplus as before
        return 0.0


def page_pass_mib() -> float:
    """What the smallest prompt pass is priced at (one page of rows): it runs whatever the card has ("the prefill always advances"), so whoever takes VRAM in front of one leaves it that much. 0.0 = no width was
    decided in this process yet."""
    fit = _ACTIVE_FIT[-1] if _ACTIVE_FIT else None
    try:
        return max(0, int(fit._need_fn(fit.demand_fit(), live=False)(int(fit.page)))) / MIB if fit is not None else 0.0
    except Exception:  # noqa: BLE001 -- no price: the hard line alone, as before
        return 0.0


def pend_short() -> bool:
    """The decided-not-yet-run pass is one of the decode window, and its price is a measured one (``formhp_vram_haus``: the line is mended behind it)."""
    try:
        fit = _ACTIVE_FIT[-1] if _ACTIVE_FIT else None
        rows = int(getattr(fit, "_pend", None) or 0)
        return fit._pend_price_floor() > 0 and short_pass_bytes(rows) is not None if fit is not None else False
    except Exception:  # noqa: BLE001 -- unreadable: not short
        return False


def small_hull(points) -> Optional[Tuple[float, float, int, int]]:
    """formhp-roomsmall-1104: ``demand_hull``'s upper hull (least-squares slope >= DEMAND_MIN_SLOPE_MIB_PER_ROW, intercept raised over every point)
    for small passes (>= SMALL_MEASURED_MIN_ROWS rows, MiB) as ``(a, b, widest rows, smallest rows)``: its range ends at the widest measured pass (no
    extrapolation upward), below the smallest one ``small_measured_bytes`` reads it at that pass (no extrapolation downward, review RS-1). None
    with fewer than two distinct sizes."""
    pts = [(float(r), float(g)) for r, g in points if int(r) >= SMALL_MEASURED_MIN_ROWS and float(g) > 0]
    if len({int(r) for r, _g in pts}) < 2:
        return None
    n = len(pts)
    rm = sum(r for r, _g in pts) / n
    gm = sum(g for _r, g in pts) / n
    var = sum((r - rm) ** 2 for r, _g in pts)
    b = sum((r - rm) * (g - gm) for r, g in pts) / var if var > 0 else 0.0
    b = max(DEMAND_MIN_SLOPE_MIB_PER_ROW, b)
    a = max(0.0, max(g - b * r for r, g in pts))
    return a, b, int(max(int(r) for r, _g in pts)), int(min(int(r) for r, _g in pts))


def small_measured_on() -> bool:
    """formhp-roomsmall-1104 ``FLLIPER_FORMHP_CHUNK_SMALL_MEASURED`` (default ON; 0 = small chunks keep the SMALL_SLACK / SMALL_FIXED_MIB price)."""
    return _switch("FLLIPER_FORMHP_CHUNK_SMALL_MEASURED")


def small_measured_bytes(rows: int) -> Optional[int]:
    """formhp-roomsmall-1104 (230bh ..._1104_055626: 99 of 191 room lends served chunks < 1024 rows, p50 320 rows lending p50 1513 MiB; 72597 experts
    demoted by 198 lends): the small-pass price was SMALL_SLACK x demand x rows + SMALL_FIXED_MIB + ring (464 MiB for 64 rows, 424 of them
    the two lumps), and every room top-up of a short agent turn lent that against avail - plan line. Here the price is the MEASURED card growth of
    this boot's small passes: the upper hull (``demand_hull``: least-squares slope, intercept raised over every point -- never below a measured pass)
    evaluated at ``rows``, never beyond the widest measured small pass (no extrapolation). The points carry the ring and the allocator's own surcharge
    (reserved growth), so nothing is added. None = not measured enough / switch off / beyond the measured range."""
    fit = SMALL_MEASURED.get("fit")
    if fit is None or not small_measured_on():
        return None
    a, b, rmax = float(fit[0]), float(fit[1]), int(fit[2])
    rmin = int(fit[3]) if len(fit) > 3 else rmax
    if int(rows) > rmax or int(rows) <= 0:
        return None
    # roomsmall review RS-1 (Repro K: 64 rows -> 418 MiB under the 450 MiB the smallest measured pass, 384 rows, took): below the smallest measured
    # small pass the line is NOT extrapolated downward -- the hull is read at rmin (a pass's need grows with its rows, so the smallest measured
    # pass bounds every narrower one from above)
    return int(max(0.0, a + b * float(max(int(rows), rmin))) * MIB)


def _small_old_price(fit_obj: Any, rows: int) -> int:
    """formhp-roomsmall-1104 RS-5: the old small price at ``rows`` -- the one call both the ON/BLOCKED line (:func:`_small_line`) and the effective
    check (:func:`small_effective`) share, so the two never diverge about what "old" is."""
    return small_need_bytes(int(rows), getattr(fit_obj, "demand_mib_per_row", None), ring_bytes,
                            (lambda h: (float(h[0]), float(h[1]), int(h[2])) if h is not None else None)(fit_obj.demand_fit()))


def small_effective(fit_obj: Any, rows: int) -> bool:
    """formhp-roomsmall-1104 RS-5: the measured hull is IN FORCE at width ``rows`` only when it lies BELOW the old price -- ``min(old, hull)`` is the
    effective price, and a hull at or above the old price means the old price stands. Read by formhp_pfgap.emit (the grow-share / room-share tag of
    FEATURE-EFFECT room-small) so "priced" counts passes the measured line actually decided, not passes that merely ran while a hull existed."""
    hull = small_measured_bytes(int(rows))
    if hull is None or fit_obj is None:
        return False
    try:
        return int(hull) < int(_small_old_price(fit_obj, rows))
    except Exception:  # noqa: BLE001 -- old price unreadable: count the pass as before (the old price is in force there anyway)
        return False


#: formhp-smallgraph-1108: margin on a bucket's measured replay growth (the routed buffers' / §47 margin), replays a bucket needs before its own
#: measurement prices it (else the widest measured lower bucket's, scaled linearly by the bucket ratio -- the B1 lesson of formhp-smallbook-1108:
#: a width priced at the old price never runs and is never measured)
GRAPH_PRICE_MARGIN = 1.25
GRAPH_MIN_REPLAYS = 2


def graph_price_on() -> bool:
    """formhp-smallgraph-1108 ``FLLIPER_FORMHP_CHUNK_GRAPH_PRICE`` (default ON): a pass that will REPLAY a Form B host prefill graph (one request:
    the width within the first request's rest; within the captured buckets) is priced at the measured growth of that bucket's replays
    (formhp_pfpool.GRAPH_MEASURED) instead of SMALL_SLACK x demand + SMALL_FIXED_MIB + ring -- never above the old price; without a measurement
    the old price stands. 0 = the old price (bisect only)."""
    return _switch("FLLIPER_FORMHP_CHUNK_GRAPH_PRICE")


def graph_buckets() -> Tuple[int, ...]:
    """The captured prefill graph buckets (formhp_pfgraph, read via sys.modules: never imported here -- it imports torch at load); () without it."""
    import sys

    G = sys.modules.get("flliper.srt.formhp_pfgraph")
    if G is None:
        return ()
    got = _GRAPH_BUCKETS_CACHE.get(id(G))  # review A2: the env parse once per process (4.5 us per call), not per decide
    if got is not None:
        return got
    try:
        got = tuple(sorted(int(b) for b in G.configured_buckets()))
    except Exception:  # noqa: BLE001
        return ()
    _GRAPH_BUCKETS_CACHE[id(G)] = got
    return got


_GRAPH_BUCKETS_CACHE: Dict[int, Tuple[int, ...]] = {}


def graph_price_bytes(rows: int, first_rem: Optional[int], buckets: Optional[Tuple[int, ...]] = None) -> Optional[Tuple[int, str]]:
    """formhp-smallgraph-1108: ``(bytes, source)`` of a ``rows``-row pass that replays a prefill graph, or None (not a replay / not measured).
    A replay needs bs=1 (formhp_pfgraph._pf_eager_reason): the width must lie within the first request's rest (``first_rem``; wider, the adder
    seats more requests and the pass runs eager) and within the largest bucket. Price = the largest growth of the bucket's last replays x
    GRAPH_PRICE_MARGIN; a bucket with fewer than GRAPH_MIN_REPLAYS replays inherits the widest measured lower bucket's, x bucket / that bucket."""
    if not graph_price_on() or first_rem is None or int(rows) <= 0 or int(rows) > int(first_rem):
        return None
    bks = graph_buckets() if buckets is None else tuple(buckets)
    up = [b for b in bks if b >= int(rows)]
    if not up:
        return None
    b = min(up)
    try:
        from flliper.srt import formhp_pfpool as _pp

        # formhp-smallgraph-fix-1108 F1/F4: only a bucket the runner REALLY replays (published live set) and none whose replay just raised
        if not _pp.graph_bucket_live(b) or _pp.graph_bucket_failed(b):
            return None
        own = _pp.graph_measured_bytes(b)
        if own is not None and own[1] >= GRAPH_MIN_REPLAYS:
            ctx, ctx_txt = _graph_ctx_delta(b, b)
            return (int(own[0] * GRAPH_PRICE_MARGIN) + ctx,
                    f"measured-graph bucket {b}: max {own[0] // MIB} MiB of last {min(int(own[1]), _pp.GRAPH_WINDOW)} replays x "
                    f"{GRAPH_PRICE_MARGIN:g}{ctx_txt}")
        lower = [(k, _pp.graph_measured_bytes(k)) for k in bks if k < b]
        lower = [(k, m) for k, m in lower if m is not None and m[1] >= GRAPH_MIN_REPLAYS]
        if not lower:
            return None
        k, m = max(lower, key=lambda x: x[0])
        ctx, ctx_txt = _graph_ctx_delta(b, k)
        return (int(m[0] * GRAPH_PRICE_MARGIN * b / k) + ctx,
                f"measured-graph bucket {b} inherited from {k}: {m[0] // MIB} MiB x {b}/{k} x {GRAPH_PRICE_MARGIN:g}{ctx_txt}")
    except Exception:  # noqa: BLE001 -- no measurement: the old price
        return None


def _graph_ctx_delta(bucket: int, measured_bucket: int) -> Tuple[int, str]:
    """formhp-smallgraph-fix-1108 F3: the QSA indexer's fp32 logits [rows, context // ratio] (the one context-sized allocation of a pass, in a break,
    at most one 128-MiB budget class -- formhp_pfpool.qsa_logits_bytes) of THIS pass at the decided prefix beyond the logits of the shallowest kept
    replay of the measured bucket: a bucket measured on short prompts must not price a pass on a deep cached prefix. 0 without a QSA geometry."""
    from flliper.srt import formhp_pfpool as _pp

    cur = int(_pp.qsa_logits_bytes(int(bucket), _pp.pass_prefix() + int(bucket)))
    if cur <= 0:
        return 0, ""
    p0 = _pp.graph_measured_prefix_min(int(measured_bucket))
    ref = int(_pp.qsa_logits_bytes(int(bucket), int(p0) + int(bucket)))
    d = max(0, cur - ref)
    return d, (f" + ctx {d // MIB} MiB (prefix {_pp.pass_prefix()} vs measured {p0})" if d > 0 else "")


def graph_price_reason(bucket: int) -> str:
    """formhp-smallgraph-1108 review A6: why bucket ``bucket`` prices nothing -- ``not-live`` (the runner does not replay it), ``failed`` (its replay
    raised, not yet re-measured), ``unmeasured`` (no own points and no measured lower bucket)."""
    try:
        from flliper.srt import formhp_pfpool as _pp

        if not _pp.graph_bucket_live(int(bucket)):
            return "not-live"
        if _pp.graph_bucket_failed(int(bucket)):
            return "failed"
    except Exception:  # noqa: BLE001
        return "unmeasured"
    return "unmeasured"


#: review A2: the per-bucket replay prices, memoised across decisions while (GRAPH_VER, pass prefix, switch) stand -- every point / live publish /
#: failure bumps GRAPH_VER, the QSA context term reads the prefix
_GRAPH_TABLE: Dict[str, Any] = {"key": None, "tab": {}}


#: formhp-hotfix-1111:
#: the prefill's kept pass pool and stage buffers go back with EVERY give-back that hands the room to a decode round, not only at
#: the end of the whole prefill -- before, a give-back with cause "decode-protect" (return after each pass) kept them over the decode.
_PFREL_CAUSES = ("prefill-done", "decode-protect")

class PassPriceCtx:
    """formhp-smallgraph-1108 review A2/A1/A3: everything the live price terms of ONE decision need, read once -- the probes of ``fit_rows`` /
    ``_scan_rows`` / the room then cost a bisect and two compares (the review measured 5-7 us per probe before: 0.1-0.5 ms per decide on the
    scheduler thread between RUNs). ``off`` = why no replay price this decision (switch / mapup / side / mm); the split credit is one census read."""

    __slots__ = ("first_rem", "bks", "maxb", "off", "tab", "sc", "sc_txt", "pool_on", "pool_min", "kept", "pool_book", "mapup")

    def __init__(self, first_rem: Optional[int], pool_book: int, mapup: bool, side: bool = False, mm: bool = False) -> None:
        self.first_rem = None if first_rem is None else int(first_rem)
        self.pool_book = int(pool_book)
        self.mapup = bool(mapup)
        self.off = ("switch" if not graph_price_on() else "mapup" if mapup else "side" if side else "mm" if mm else None)
        self.bks = graph_buckets()
        self.maxb = self.bks[-1] if self.bks else 0
        self.tab: Dict[int, Tuple[Optional[int], str]] = {}
        if self.off is None:
            try:
                from flliper.srt import formhp_pfpool as _pp

                key = (int(_pp.GRAPH_VER[0]), len(_pp.GRAPH_MEASURED), int(_pp.pass_prefix()), self.bks)  # + the bucket count: a cleared table
            except Exception:  # noqa: BLE001
                key = None
            if key is not None and _GRAPH_TABLE["key"] == key:
                self.tab = _GRAPH_TABLE["tab"]
            else:
                _GRAPH_TABLE["key"], _GRAPH_TABLE["tab"] = key, self.tab
        self.sc, self.sc_txt = (0, "")
        self.pool_on, self.pool_min, self.kept = False, 0, False
        if not mapup:
            try:
                from flliper.srt import formhp_pfpool as _pp

                self.pool_on, self.pool_min, self.kept = bool(_pp.on()), int(_pp.min_rows()), bool(getattr(_pp, "_KEPT", None))
            except Exception:  # noqa: BLE001
                pass
            # one census read: the credit an UNPOOLED width gets (pool eligibility is checked per width below, without the module call)
            self.sc, self.sc_txt = _split_credit_value(int(pool_book))

    @classmethod
    def of(cls, ctx: Any) -> Optional["PassPriceCtx"]:
        """A PassPriceCtx from ``ctx`` (itself, or the dict form {first_rem, buckets, pool_book, mapup[, side, mm]}); None for none."""
        if ctx is None or isinstance(ctx, cls):
            return ctx
        if not ctx:
            return None
        c = cls(ctx.get("first_rem"), int(ctx.get("pool_book", 0) or 0), bool(ctx.get("mapup")), bool(ctx.get("side")), bool(ctx.get("mm")))
        if ctx.get("buckets") is not None:
            c.bks = tuple(sorted(int(b) for b in ctx["buckets"]))
            c.maxb = c.bks[-1] if c.bks else 0
        return c

    def bucket_of(self, rows: int) -> Optional[int]:
        import bisect

        i = bisect.bisect_left(self.bks, int(rows))
        return self.bks[i] if i < len(self.bks) else None

    def graph(self, rows: int) -> Tuple[Optional[int], str]:
        """``(replay price or None, source or reason)`` of a ``rows``-row pass this decision."""
        if self.off is not None:
            return None, f"off:{self.off}"
        if self.first_rem is None or int(rows) > self.first_rem:
            return None, "wider"
        b = self.bucket_of(int(rows))
        if b is None:
            return None, "beyond-buckets"
        e = self.tab.get(b)
        if e is None:
            g = graph_price_bytes(int(b), int(b), self.bks)
            e = self.tab[b] = (int(g[0]), g[1]) if g is not None else (None, graph_price_reason(b))
        return e

    def credit(self, rows: int) -> int:
        if self.sc <= 0:
            return 0
        if self.pool_on and (int(rows) >= self.pool_min or self.kept):
            return 0  # a pooled pass: the pool never takes split-free bytes
        return self.sc


def _split_credit_value(pool_book: int, now: Optional[float] = None) -> Tuple[int, str]:
    """formhp-smallgraph-1108: the own-stream split credit of an UNPOOLED pass from the stream census (see :func:`split_credit_bytes`); review A4: the
    age is the SNAPSHOT's (``t_snap``: a side snapshot can be older than the census that read it)."""
    import time as _t

    if int(pool_book) <= 0 or not _switch("FLLIPER_FORMHP_CHUNK_SPLIT_CREDIT"):
        return 0, ""
    c = STREAMS.get("last")
    if not c:
        return 0, ""
    per = streams_period_s()
    t = _t.monotonic() if now is None else float(now)
    t_snap = float(c.get("t_snap", c.get("t", 0.0)) or 0.0)
    if per <= 0 or t - t_snap > 2.0 * per:
        return 0, ""
    own = max(0, int(c.get("own_split", 0) or 0))
    v = min(int(pool_book), own)
    return v, (f"split-credit {v // MIB} MiB (own-stream split-free {own // MIB} of booked {int(pool_book) // MIB}, snapshot <= 2 periods old)"
               if v > 0 else "")


#: formhp-smallgraph-1108 review A6: the replay price's effect, counted per decided width -- taken / old with the reason -- and named on
#: FORMHP-CHUNK-GRAPH-PRICE whenever the set of reasons or a bucket's points change (once per change, never per decide)
GRAPH_EFFECT: Dict[str, Any] = {"n": 0, "taken": 0, "old": {}, "key": None}


def graph_effect_note(rows: int, ctx: Optional["PassPriceCtx"], taken: bool, reason: str) -> Optional[str]:
    """Count one decision; returns the line when its key changed (and logs it). Never raises."""
    try:
        e = GRAPH_EFFECT
        e["n"] = int(e["n"]) + 1
        if taken:
            e["taken"] = int(e["taken"]) + 1
        else:
            r = reason.split(":", 1)[0] if reason.startswith("measured-graph") else reason
            e["old"][r] = int(e["old"].get(r, 0)) + 1
        from flliper.srt import formhp_pfpool as _pp

        pts = []
        for b in (ctx.bks if ctx is not None else graph_buckets()):
            m = _pp.graph_measured_bytes(int(b))
            pts.append((int(b), None if m is None else int(m[0]) // MIB, 0 if m is None else min(int(m[1]), int(_pp.GRAPH_WINDOW))))
        key = (frozenset(e["old"]), bool(e["taken"]), tuple(pts))
        if key == e["key"]:
            return None
        e["key"] = key
        old = " ".join(f"{k}:{v}" for k, v in sorted(e["old"].items())) or "-"
        ptxt = " ".join(f"{b}:{'-' if mx is None else f'{mx}MiB'}/{n}" for b, mx, n in pts) or "-"
        live = _pp.GRAPH_LIVE.get("set")
        line = (f"FORMHP-CHUNK-GRAPH-PRICE decided={e['n']} taken={e['taken']} old={e['n'] - e['taken']} [{old}] points(bucket:max/replays) {ptxt} "
                f"live={'-' if live is None else ','.join(str(x) for x in sorted(live))} (formhp-smallgraph-1108: a pass that replays a prefill graph "
                f"is priced at its bucket's measured replay growth x {GRAPH_PRICE_MARGIN:g}; old = wider than the first request / beyond the buckets / "
                f"not-live / failed / unmeasured / dearer / off:switch|mapup|side|mm; one line per change)")
        logger.info("%s", line)
        return line
    except Exception:  # noqa: BLE001 -- an instrument
        return None


def split_credit_bytes(rows: int, pool_book: int, now: Optional[float] = None) -> Tuple[int, str]:
    """formhp-smallgraph-1108 ``(bytes, note)``: the booked split-free general bytes (``pool_book``, "no pool allocation takes it") a pass of
    ``rows`` rows CAN take -- only an UNPOOLED pass (below formhp_pfpool's min rows, no kept pool: it runs in the general pool) and only the
    split-free bytes on its OWN stream (the caching allocator reuses a free block only on the stream that freed it; 230v7s census: own_free 1 MiB,
    other_free 531 MiB in 29 streams), read from a fresh stream census (formhp-c1streams-1104, at most 2 periods old). 0 otherwise."""
    import time as _t

    if int(pool_book) <= 0 or not _switch("FLLIPER_FORMHP_CHUNK_SPLIT_CREDIT"):
        return 0, ""
    try:
        from flliper.srt import formhp_pfpool as _pp

        if _pp._eligible_rows(int(rows)) and _pp.on():
            return 0, ""
    except Exception:  # noqa: BLE001 -- no pool module: every pass is a general-pool pass
        pass
    c = STREAMS.get("last")
    if not c:
        return 0, ""
    per = streams_period_s()
    t = _t.monotonic() if now is None else float(now)
    if per <= 0 or t - float(c.get("t_snap", c.get("t", 0.0)) or 0.0) > 2.0 * per:  # review A4: the snapshot's age
        return 0, ""
    own = max(0, int(c.get("own_split", 0) or 0))
    v = min(int(pool_book), own)
    # formhp-smallgraph-fix-1108 F6: no census age in the text -- it is part of CHUNK-FIT's once-per-change key (an age changes every decide)
    return v, (f"split-credit {v // MIB} MiB (own-stream split-free {own // MIB} of booked {int(pool_book) // MIB}, census <= 2 periods old)"
               if v > 0 else "")


def _mapup_in_flight() -> bool:
    """formhp-smallgraph-1108: the host executor's give-back map-up is still on the map thread (formhp-lendmapup-1108: it keeps taking free VRAM)
    -- then no credit and no graph price widens a pass."""
    try:
        from flliper.srt import formhp_kv_elastic as KE

        ex = KE.installed()
        return ex is not None and ex.__dict__.get("_mapup") is not None
    except Exception:  # noqa: BLE001
        return False


def _saturated_need(rows: int) -> Optional[int]:
    """Bytes of a pass of a model whose pass is its distinct cold experts (formhp_pfpool.saturating_pool_mib) + what such passes took outside the pool;
    None = another model / nothing measured. Never raises."""
    try:
        from flliper.srt import formhp_pfpool as _pp

        mib = _pp.saturating_pool_mib(int(rows))
        return None if mib is None else int(mib * MIB) + max(int(_pp.outside_bytes()), int(_pp.TEXT_OUTSIDE_MIB * MIB))
    except Exception:  # noqa: BLE001 -- the price as before
        return None


def _effective_raw(rows: int, sample: Optional[Tuple[int, int]], plan: Callable[[int], int] = plan_need_bytes,
                   mib_per_row: Optional[float] = None, ring: Callable[[int], int] = ring_bytes,
                    fit: Optional[Tuple[float, float, int]] = None, took: bool = True) -> int:
    """:func:`effective_need_bytes` before the kept pool's credit: what the pass needs in all (the price memo holds this). v100-1225: for a model whose pass costs its distinct experts the
    passes of the run that began a pool of their own say it (formhp_pass_price). ``took`` False = without what passes of this run took (neither that nor :func:`took_price_bytes`). ds41-1229: where the model's profile
    says what passes took, that is the price (:func:`_as_measured`). qwen-1229: where a model has a table of the least instead, the price is never under it (:func:`least_price_bytes`)."""
    before = _effective_before(rows, sample, plan, mib_per_row, ring, fit, took)
    return max(_as_measured(int(rows), _PASS_PRICE.price(int(rows), before)), least_price_bytes(int(rows))) if took else before


def _effective_before(rows: int, sample: Optional[Tuple[int, int]], plan: Callable[[int], int] = plan_need_bytes,
                      mib_per_row: Optional[float] = None, ring: Callable[[int], int] = ring_bytes,
                      fit: Optional[Tuple[float, float, int]] = None, took: bool = True) -> int:
    """The price without :mod:`formhp_pass_price`: what the last passes, the plan and the pool's own lines make of a width. The layer window (:meth:`ChunkFit._virtual_window`) reads this one."""
    if _PIECE.over(int(rows)):  # qwen-1224 (FORMHP-PIECE): wider than the scheduler's piece -- priced as one of that size and the further rows, by its own measure as soon as one ran
        at_base = _effective_before(_PIECE.over(int(rows)), sample, plan, mib_per_row, ring, fit, took)
        return _PIECE.price(int(rows), max(at_base, _fresh_pool_need(int(rows), _PIECE.over(int(rows)))))
    full = need_bytes(rows, sample, plan)
    # formhp-chunkfit-1031 RATCHET: the demand hull's (a, b) is the measured line the small price evaluates at this width
    line = (float(fit[0]), float(fit[1]), int(fit[2])) if fit is not None else None  # review6: + rmax (no slope beyond it)
    best = full if int(rows) > SMALL_MAX_ROWS else min(full, small_need_bytes(rows, mib_per_row, ring, line))
    if fit is not None and int(rows) <= int(fit[2]):
        best = min(best, hull_need_bytes(rows, fit, ring))
    # triage 1105 (M7, danger direction): the measured small hull prices ONLY widths below MIN_SAMPLE_ROWS. The former
    # ``small_measured_bytes(min(rows, 1023))`` read the hull at 1023 for EVERY wider pass, so a hull measured up to 1023 rows
    # (rmax = 1023) priced a 16k-row chunk at a 1023-row pass -- an under-booking; >= 1024 stays with the demand hull / package R line
    sm = small_measured_bytes(int(rows)) if int(rows) < MIN_SAMPLE_ROWS else None
    if sm is not None:
        best = min(best, sm)  # formhp-roomsmall-1104: never above the old price, measured where small passes were measured
    sh = short_pass_bytes(int(rows))
    if sh is not None:
        best = min(best, sh)  # qwen-1223 FORMHP-CHUNK-SHORT: it runs in the decode window
    best = max(best, _pool_need(rows))
    sat = _saturated_need(rows)      # nemochonk-422b-1222 (nacht6: "rows=512 need=2783" -- the warm-up sample scaled down the plan's shape)
    best = best if sat is None else min(best, sat)
    return took_price_bytes(int(rows), best) if took else best  # qwen-1224 FORMHP-TOOK-PRICE: 65 to 4 096 rows by what the passes of this run took


@_PM.once()
def _tier_sig() -> int:
    """formhp-review6-1031 (review of the merged ggufpf + chunkfit state): the expert format's tier-call excess at one sub-chunk
    (``formhp_plan.tier_transient_excess_bytes``) -- the plan price and the pool price (``formhp_pfpool.fmt_fixed_bytes``) add it,
    and since formhp-ggufpf-1031 it follows the GGUF fused-chain verdict. Without it in the price memo's key a verdict that FAILS
    after the memo was filled kept serving the fused chain's smaller price (GGUF IQ4_XS: 535 MiB less per 2048-row sub-chunk) until
    some other input changed -- an under-booking. 0 for NVFP4 / every Marlin entry (the key is constant there)."""
    try:
        from flliper.srt import formhp_plan as P
        from flliper.srt.layers.moe.formhp_exchange import DEFAULT_PREFILL_SUB_CHUNK_ROWS

        # §40: the cold-group term moves with the cold stream's state (grouped on / off, ring) -- it keys the price memo as well
        return int(P.tier_transient_excess_bytes(int(DEFAULT_PREFILL_SUB_CHUNK_ROWS))) * 131 + int(P.cold_group_batch_bytes(1 << 14))
    except Exception:  # noqa: BLE001 -- unreadable: the prices read 0 then as well
        return 0


def _pool_sig() -> Any:
    """formhp-pfpool-fix-1030: what the pool price reads besides ``rows`` (``formhp_pfpool.price_sig``: switch, rows, MiB/row, a
    lend's pools kept) -- the price memo's key."""
    try:
        from flliper.srt import formhp_pfpool as _pp

        return _pp.price_sig()
    except Exception:  # noqa: BLE001 -- no pool module: no pool price
        return None


def _fresh_pool_need(rows: int, base: int) -> int:
    """qwen-1224 (FORMHP-PIECE): a pass of ``rows`` rows that starts a pool of its own -> what one of ``base`` rows that starts one takes; 0 = it runs in the pool that stands."""
    try:
        from flliper.srt import formhp_pfpool as _pp

        if not _pp.fresh_pool_pass(int(rows)):
            return 0
        with _pp.assume_drop():
            return int(_pp.need_bytes(int(base)))
    except Exception:  # noqa: BLE001 -- no pool module: the price of the old size alone
        return 0


def _pool_need(rows: int) -> int:
    """formhp-pfpool2-1029 BOOKING: a pass that runs in its own pool needs its pool bytes (formhp_pfpool.need_bytes)."""
    try:
        from flliper.srt import formhp_pfpool as _pp

        return int(_pp.need_bytes(rows))
    except Exception:  # noqa: BLE001 -- no pool module: the allocated price
        return 0


#: nemochonk-422b-1225 (:func:`whole_rest`): passes that took a whole rest between the plan line and the hard budget; 0 = a rest is cut at the plan line, as before
WHOLE_REST_ENV = "FLLIPER_FORMHP_CHUNK_WHOLE_REST"
WHOLE_REST = {"n": 0}


def whole_rest(rows: int, first_rem: Optional[int], cap: int, page: int, need: Callable[[int], int], hard_budget: Optional[int]) -> int:
    """nemochonk-422b-1225: the width of a pass whose first request's rest is longer than ``rows`` -- the whole rest, where the cap allows it and its price clears the HARD budget (the caller's: allocator
    and card, user reserve and near-OOM inside). The plan line is a target, soft at runtime; a rest cut for its sake takes two passes, and a pass of the 422B costs 1.0 s before its first
    row (5 124 rows: 2 x 2 562 in 3.9 s). Everything else stays as :func:`fit_rows` found it."""
    if first_rem is None or hard_budget is None or not chunk_fit_soft_plan_on() or str(os.environ.get(WHOLE_REST_ENV, "1") or "1").strip().lower() in ("0", "false", "off", "no"):
        return int(rows)
    whole = -(-int(first_rem) // max(1, int(page))) * max(1, int(page))
    if not int(rows) < whole <= int(cap) or int(need(whole)) > int(hard_budget):
        return int(rows)
    WHOLE_REST["n"] += 1
    if WHOLE_REST["n"] <= 3 or WHOLE_REST["n"] % 64 == 0:
        logger.info("FORMHP-CHUNK-WHOLE-REST n=%d: a rest of %d rows in one pass (need %d of %d MiB above the hard line; the plan line %d MiB would have cut it at %d rows; %s=0 = cut)", WHOLE_REST["n"],
                    int(first_rem), int(need(whole)) // MIB, int(hard_budget) // MIB, plan_line_mib(), int(rows), WHOLE_REST_ENV)
    return whole


def _widest(fits: Callable[[int], bool], lo: int, hi: int, near: int) -> int:
    """The largest m in [lo, hi] that ``fits`` where what fits ends somewhere; lo - 1 = none does. ``near`` = where the last search of its kind ended: asked first, and from there in growing steps -- one price is
    some 0.6 ms of the scheduler's thread while every card stands, and the answer is seldom far from the last one (two prices instead of eight)."""
    if hi < lo:
        return lo - 1
    m, step = min(hi, max(lo, int(near))), 1
    if fits(m):
        good, bad = m, hi + 1
        while good < hi:
            m = min(hi, good + step)
            if not fits(m):
                bad = m
                break
            good, step = m, step * 4
    else:
        good, bad = lo - 1, m
        while bad > lo:
            m = max(lo, bad - step)
            if fits(m):
                good = m
                break
            bad, step = m, step * 4
    while bad - good > 1:
        m = (good + bad) // 2
        good, bad = (m, bad) if fits(m) else (good, m)
    return good


def fit_rows(cap: int, avail: int, page: int, sample: Optional[Tuple[int, int]],
             plan: Callable[[int], int] = plan_need_bytes, mib_per_row: Optional[float] = None,
             ring: Optional[Callable[[int], int]] = None, fit: Optional[Tuple[float, float, int]] = None,
             need: Optional[Callable[[int], int]] = None, hard_budget: Optional[int] = None, near: Optional[int] = None) -> int:
    """Largest multiple of ``page`` in [page, cap] whose need fits ``avail`` bytes above the plan line; ``page``
    when even that does not fit (the prefill always advances -- never a refusal for the soft line). formhp-prefill-1027: the
    need is :func:`effective_need_bytes` (small chunks priced by their demand, not by the held cache). formhp-schedcpu-1028:
    ``need`` = that same price precomposed (``ChunkFit._need_fn``: memoised across passes; ``sample`` .. ``fit`` unused then).
    ``hard_budget`` (bytes, optional): the CALLER's hard limit -- built by ``ChunkFit.decide`` from the allocator sum and the VRAM
    ledger's physical room through :func:`hard_budget_bytes`, the user reserve and the OOM step already inside it. When the switch is on and even
    ``page`` misses the plan-line budget but clears ``hard_budget``, the same search runs against ``hard_budget`` (soft plan line).
    Without it every search stays exactly on the plan-line budget as before. ``near`` = the rows the last such search ended at (:func:`_widest`), None = halving, as before."""
    budget = avail - plan_line_mib() * MIB  # formhp-outtrace-1101: the plan line (was the hard line)
    if need is None:
        rg = ring if ring is not None else ring_bytes

        def need(r: int) -> int:
            return effective_need_bytes(r, sample, plan, mib_per_row, rg, fit)

    if hard_budget is not None and chunk_fit_soft_plan_on() and hard_budget > budget and need(page) > budget and need(page) <= hard_budget:
        # formhp-vramnext-1111: the plan line is a plan target, SOFT at runtime -- when the page itself still clears the caller's
        # HARD budget (allocator + ledger, reserve and OOM step inside), that is what the pass needs: search against it (same search, wider budget).
        budget = hard_budget
        SOFT_PLAN_STATS["widened"] += 1
    lo, hi = 1, max(1, cap // page)
    if need(hi * page) <= budget:
        return hi * page
    if near is not None:
        fits, at = (lambda m: need(m * page) <= budget), int(near) // page
        top = 0 if fit is None else min(hi, max(1, int(fit[2]) // page))             # (the price is cheaper again behind the hull's range: the two are searched each for itself, as below)
        over = _widest(fits, top + 1, hi, at if at > top else top + 1)
        return max(1, over if over > top else _widest(fits, 1, top, min(at, top))) * page
    if fit is not None:
        # formhp-demandfit-1027: the price drops back to the old one beyond the hull's range (not monotone there):
        # the largest page multiple that fits, searched within the hull's range, then above it as before
        top = min(hi, max(1, int(fit[2]) // page))
        best_h = 0
        lo_h, hi_h = 1, top
        while lo_h <= hi_h:
            mid = (lo_h + hi_h) // 2
            if need(mid * page) <= budget:
                best_h, lo_h = mid, mid + 1
            else:
                hi_h = mid - 1
        best_o = 0
        lo_o, hi_o = top + 1, hi
        while lo_o <= hi_o:
            mid = (lo_o + hi_o) // 2
            if need(mid * page) <= budget:
                best_o, lo_o = mid, mid + 1
            else:
                hi_o = mid - 1
        return max(1, best_h, best_o) * page
    best = 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if need(mid * page) <= budget:
            best, lo = mid, mid + 1
        else:
            hi = mid - 1
    return best * page


def measured_fixed_ms() -> Tuple[Optional[float], str]:
    """formhp-pfpool-drop-1102 (reviews 47 / 47b): the MEASURED per-chunk fixed prefill cost ``a`` (ms) and which line gave it:

    * ``prefillclock-robust`` -- the robust fit (``formhp_pdconc.robust_line``: Theil-Sen slope, median intercept) over every PREFILLCLOCK
      round that passed the plain-round exclusions (layer-prefill windows, graph replays, swap / fill / room in flight), serial and side
      lane -- FIRST (review 52): the drop break-even prices the chunk's OWN fixed cost, and since formhp-k5-line-1102 the deadline's
      serial line also carries swap / fill rounds (a pass under expert streaming, a ~0.85 s on boot 145213), whose a would make a
      SHRINK-DROP look cheaper than it is (churn);
    * ``pdconc-serial`` -- else the robust serial prefill line of formhp_pdconc (FORMHP-PDCONC-DEADLINE), when it is a measurement;
    * ``unmeasured`` -- (None) while neither is a measurement. Never a seed, and never ChunkFit's least-squares ``chunk_line``: stalled rounds
      lift its intercept about threefold (review 27c: 524 -> 1614 ms), and an inflated a favours a SHRINK-DROP (churn)."""
    try:
        from flliper.srt import formhp_pdconc as _pdc
    except Exception:  # noqa: BLE001 -- no pdconc module: nothing measured here
        return None, "unmeasured"
    try:
        ln = _pdc.robust_line(_pdc.plain_rounds())
        if ln is not None:
            return float(ln[0]), "prefillclock-robust"
        a, _b, src = _pdc.serial_line()
        if str(src).startswith("measured"):
            return float(a), "pdconc-serial"
    except Exception:  # noqa: BLE001 -- unreadable: unmeasured
        pass
    return None, "unmeasured"


#: formhp-pbmin-1104: the geometry's one-layer activation transient per row (Qwen3.8-Flash-Next config.json, bf16, one layer live: residual/norm
#: 15 KB + GDN 70-100 KB or attention 40 KB + MoE gate/up/act/permuted 50-100 KB + router/shared 5 KB = 0.05-0.15 MiB) -- the floor of a window's
#: transient per range row until a window was measured (never the doubled sequential pool price)
PHYS_TRANSIENT_MIB_PER_ROW = 0.15


def _measured_at(chunk_price: Callable[[int], int], rows: int, measured: int) -> Callable[[int], int]:
    """formhp-pbmin-1104 (B1): the price LAYERPF reads its transient from -- ``measured`` at its own rows, the chunk price elsewhere."""

    def raw(r: int) -> int:
        return int(measured) if int(r) == int(rows) else int(chunk_price(r))

    return raw


def window_peak_bytes(peak_alloc: int, a0: int, peak_res: int, res_base: Optional[int], staged: int, free0: int) -> Tuple[int, Optional[bool]]:
    """formhp-pbmin-1104 (B1): ``(gross peak bytes, into the near-OOM line?)`` of a LAYERPF window pass -- the larger of its allocated growth (tensors,
    inside or outside the kept pool) and its reserved growth (a fresh pool's segments, pending frees and splits: what the card really gave), less
    its own K/V staging (priced apart). ``into`` = the reserved growth reached the driver-free bytes the pass started with less the near-OOM line
    (None without a reserved base). Danger direction: the allocated growth alone under-books a fresh pool."""
    grown = max(0, int(peak_alloc) - int(a0))
    res_grown = max(0, int(peak_res) - int(res_base)) if res_base else 0
    gross = max(grown, res_grown)
    into = None
    if res_base and int(free0) > 0:
        into = res_grown > int(free0) - NEAR_OOM_MIB * MIB
    return max(0, gross - min(int(staged), gross)), into


def window_measured_floor_bytes(rows: int, k: int, sub_rows: int, depth: int, sample: Optional[Tuple[int, int]],
                                fresh_window_measured: bool = False) -> int:
    """formhp-pbmin-1104 v3 (230bn OOM, ``Tried to allocate 72.00 MiB ... 1.06 MiB is free``): a LAYERPF window is never priced below
    the boot's MEASURED chunk peak at a comparable width -- the CHUNK-FIT sample's bytes per row x the rows a wavefront holds live at once:
    BOOT_TRANSIENT_MULT (2) x its largest range, at most the window, for a window that starts a fresh pool. 230bn: "sample=4754 MiB at 5257 rows" and a
    12288-row window of 3 x 4096 priced "peak_mib=662" (net of the WIDEN credit 3498 MiB; gross ~4.2 GiB from the range floor 0.9 x 4096 + persistent
    and the tensor basis 0.38 MiB/row without the doubling) -- the fresh pool it started took the card to 1 MiB. Here: 4754 / 5257 x 8192 = 7408 MiB
    gross, refused at avail 2287. The same measured peak per width that prices the chunk (and sizes the room) bounds the window: one truth.
    0 without a sample. ``FLLIPER_FORMHP_LAYERPF_MEASURED_FLOOR`` (default ON; 0 = no such floor, bisect only).

    v4 (review of v3, V3-1 / V3-2 / SOLL depth):
    * the rows NOT held live keep their persistent bytes (``LP.PERSIST_MIB_PER_ROW`` x (rows - live)): 8192 rows / K=4 at 230bn +246 MiB;
    * the ranges held live are ``max(BOOT_TRANSIENT_MULT, the exchange's buffer_depth)`` -- a deeper range pipeline holds more, never fewer than 2;
    * until a fresh-pool window of this boot is measured (``fresh_window_measured``: learn without a trip, a reserved-growth reading), a window at
      least as wide as the sample pass costs gross at least the sample's measured peak -- "2 ranges live in a fresh pool" is an unmeasured
      assumption (230bn under v3: 8192 rows / K=4 priced 4103 MiB gross, under the 4754 MiB a NARROWER pass measured; the OOM showed 3.01 GiB
      reserved-but-unallocated). ``FLLIPER_FORMHP_LAYERPF_SAMPLE_PEAK_FLOOR`` (default ON; 0 = no such floor, bisect only)."""
    from flliper.srt import formhp_layerpf as LP
    from flliper.srt import formhp_pfpool as _ppf

    if sample is None or int(sample[0]) <= 0 or int(sample[1]) <= 0 or int(rows) <= 0:
        return 0
    # only a window that starts a FRESH pool (the 230bn case: WIDEN dropped the kept pool); inside the kept pool the measured windows of 230bl
    # (1548 MiB tensors at 5517 rows, reserved +48) ran within the gross price and the credit pays the pool's bytes
    if not _ppf.on() or not _ppf.fresh_pool_pass(int(rows)):
        return 0
    rs, peak = int(sample[0]), int(sample[1])
    rmax = LP.largest_range_rows(int(rows), int(k), int(sub_rows), int(depth))
    live_ranges = max(float(LP.BOOT_TRANSIENT_MULT), float(max(1, int(depth))))  # v4 SOLL: the pipeline's depth, never below 2
    live = min(int(rows), int(live_ranges * int(rmax)))
    floor = int(float(peak) * float(live) / float(rs))
    floor += int(LP.PERSIST_MIB_PER_ROW * MIB) * max(0, int(rows) - live)  # v4 V3-2: the persistent bytes of the rows not held live
    if not bool(fresh_window_measured) and int(rows) >= rs and _switch("FLLIPER_FORMHP_LAYERPF_SAMPLE_PEAK_FLOOR"):
        floor = max(floor, int(peak))  # v4 V3-1: never under the measured peak of a narrower (or equal) pass until a fresh window is measured
    return floor


def _window_credit(rows: int) -> int:
    """formhp-pbmin-1104 v4 (review SOLL): the kept pool's credit of a LAYERPF window -- ``_pool_credit``, and for a window that starts a fresh pool
    (its credit is the WIDEN give-back) scaled by ``formhp_pfpool.widen_credit_window_scale`` (at most 0.8 of the wholly free bytes until 2 drops
    were measured). The price and ``learn`` (``_vw["credit"]``) use this one figure."""
    cr = int(_pool_credit(int(rows)))
    if cr <= 0 or not _vw_fresh_pool(int(rows)):
        return cr
    try:
        from flliper.srt import formhp_pfpool as _ppf

        return int(cr * float(_ppf.widen_credit_window_scale()))
    except Exception:  # noqa: BLE001 -- no pool module: the credit as is
        return cr


def _vw_fresh_pool(rows: int) -> bool:
    """formhp-pbmin-1104 v4: the window of ``rows`` rows starts a fresh pass pool (pool on and wider than the kept pool's lend / no kept pool)."""
    try:
        from flliper.srt import formhp_pfpool as _ppf

        return bool(_ppf.on() and _ppf.fresh_pool_pass(int(rows)))
    except Exception:  # noqa: BLE001 -- no pool module: no fresh pool
        return False


def window_res_net_bytes(peak_res: int, res_base: Optional[int], staged: int) -> int:
    """formhp-pbmin-1104 review F1: the reserved growth of a window pass less its staging -- the card's NEW segments beyond what the kept pool held
    (pending frees and splits included). ``learn`` compares it plus the kept pool's credit with the gross price, so a pool that had to grow inside the
    kept-pool credit is an overshoot even when the tensors fit the pool (0 without a reserved base)."""
    res_grown = max(0, int(peak_res) - int(res_base)) if res_base else 0
    return max(0, res_grown - min(int(staged), res_grown))


def window_fresh_floor_bytes(rows: int, k: int, sub_rows: int, depth: int = 2) -> int:
    """formhp-pbmin-1104 (B2): the fresh-pool floor of a LAYERPF window of ``rows`` rows in ``k`` ranges -- the boot's fresh-pool peak at the window's
    LARGEST RANGE (the wavefront holds one range's transient, LAYERPF's construction) plus the persistent bytes of its other rows. The window-wide
    floor priced every row's transient at the sequential pool's 0.78-0.93 MiB/row. 0 when the window runs inside the kept pool or the pool is off."""
    from flliper.srt import formhp_layerpf as LP
    from flliper.srt import formhp_pfpool as _ppf

    if int(rows) <= 0 or not _ppf.on() or not _ppf.fresh_pool_pass(int(rows)):
        return 0
    rmax = LP.largest_range_rows(int(rows), int(k), int(sub_rows), int(depth))
    floor = int(_ppf.fresh_floor_bytes_at(int(rmax)))
    if floor >= int(_ppf._UNAFFORDABLE_BYTES) >> 1:
        return floor
    return floor + int(LP.PERSIST_MIB_PER_ROW * MIB) * max(0, int(rows) - int(rmax))


def _room_batch_close(fn):
    """Wraps ``ChunkFit.room``: a prefill batch is OPEN while a decision has rows left, and a call with none left closes it whatever the decision does
    -- give back, linger, Paket-S hold, nothing to do (``want == held``), any early return -- else two batches merge and the returns per batch read
    too high (FE ``room-batch``, review 230v7d follow-up 3). ``functools.wraps``: ``inspect.getsource(ChunkFit.room)`` still reads the decision."""
    import functools

    @functools.wraps(fn)
    def wrapper(self, rows_fit, remaining, *a, **k):
        try:
            if int(remaining) > 0:
                from flliper.srt import formhp_lend_victims as _lvo

                _lvo.batch_open()
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        try:
            return fn(self, rows_fit, remaining, *a, **k)
        finally:
            try:
                if int(remaining) <= 0:
                    from flliper.srt import formhp_lend_victims as _lvb

                    _lvb.batch_end()
            except Exception:  # noqa: BLE001 -- an instrument
                pass

    return wrapper


#: formhp-qmvram-refill-1111 (review BLOCK on da4c738bab): the host's active ChunkFit, so the Hauptverteiler's surplus
#: event can reserve the decided-not-yet-run pass's price (_pend_price_floor) before it grows experts into the free
#: bytes. One host scheduler -> one fit; the last constructed wins (a weakref would drop it while the scheduler holds it).
_ACTIVE_FIT: List[Any] = []


#: formhp-refillfix-1112: the number of decode starts so far (a decode batch at the gate, a non-extend batch at handback_pre_run, a C++ RUN start). A decision (``ChunkFit._pend``) stores the
#: value at its ``decide``; a later value means a decode began after the decision -- the pass it priced has not run and the decode does not wait for it: the decision is EXPIRED (its price is
#: no reservation of the refill, its hold is released). Bound to the single decision, not a chain flag.
DECODE_SEQ = [0]


def pend_expiry_on() -> bool:
    """``FLLIPER_FORMHP_PEND_EXPIRY`` (formhp-refillfix-1112, default ON): a decode start expires the decision the pass it priced has not run under (``decode_started``); 0 = the decision lives until
    note_forward / clear_pending / release_refused / the brake, as before."""
    return _switch("FLLIPER_FORMHP_PEND_EXPIRY")


#: formhp-seathold-1112 A1: decode starts that found a side read in flight (nothing released, sequence not bumped)
DECODE_START_SIDE_READ: List[int] = [0]


def note_decode_start(why: str = "") -> None:
    """formhp-refillfix-1112 (review of 7273e7aa5c, condition 1): a decode (batch at the gate / non-extend batch at handback_pre_run / a C++ RUN start) begins. Bumps ``DECODE_SEQ`` and lets the
    active fit expire its unrun decision (``ChunkFit.decode_started``). Never raises."""
    try:
        # formhp-seathold-1112 condition A1 (Q1 review): with PREFILL_FIRST=0 a prompt read runs on the side thread BESIDE the seats (``formhp_pdconc.side_read_active()``): the pass IS in flight at
        # a decode start, so nothing is released and the sequence stays (its decision keeps its price, its chunk hold keeps the ledger's open need). Counted ``DECODE_START_SIDE_READ``.
        try:
            from flliper.srt import formhp_pdconc as _pdc_a1

            if bool(_pdc_a1.side_read_active()):
                DECODE_START_SIDE_READ[0] += 1
                return
        except Exception:  # noqa: BLE001 -- no side-read module / unreadable: the plain rule (no pass in flight at a decode start)
            pass
        DECODE_SEQ[0] += 1
        fit = _ACTIVE_FIT[-1] if _ACTIVE_FIT else None
        if fit is not None and pend_expiry_on():
            fit.decode_started(why)
    except Exception:  # noqa: BLE001 -- an instrument on the decode path
        pass


def pend_price_floor_mib(raw: bool = False) -> float:
    """The decided-not-yet-run pass's price in MiB (0 without a fit / without a pending decision). Read by the surplus
    event so the refill never grows into the price of a pass that is about to run. Never raises."""
    try:
        fit = _ACTIVE_FIT[-1] if _ACTIVE_FIT else None
        if fit is None:
            return 0.0
        return float(fit._pend_price_floor(raw=True) if raw else fit._pend_price_floor()) / MIB   # (a stand-in fit without ``raw`` is read as before)
    except Exception:  # noqa: BLE001 -- an instrument on the surplus path
        return 0.0


class ChunkFit:
    """Per host scheduler: decides each prefill pass's chunk and measures the pass before it."""

    def __init__(self, cap: int, page: int):
        self.cap, self.page = int(cap), max(1, int(page))
        self.cap_max = int(cap)   # (476) the scheduler's chunk: the widest pass this fit can ever decide (``cap`` itself is lowered to the plan's anchor until the first sample)
        _ACTIVE_FIT.append(self)   # formhp-qmvram-refill-1111: the surplus event reserves this fit's pending pass price
        del _ACTIVE_FIT[:-1]
        self.sample: Optional[Tuple[int, int]] = None
        #: qwen-uebertrag-1223 FORMHP-CHUNK-NEED: where ``sample`` comes from (formhp_chunk_need: the last passes with their cold experts, begun with the boot before's), None = the worst of the boot
        self.need_mem: Any = None
        self._need_key_boot: Optional[str] = None
        self._cpu_tier_n = 0                       # experts in host RAM when the last pass was decided
        #: formhp-chainpark-1110: the width the last ``chunk_fit_width`` ended at (0 = none decided yet) -- a PARKED pass reports it instead of the raw cap
        self.last_width = 0
        self._last: Optional[Tuple[int, int, int]] = None  # (rows decided, allocated at the start, forward count)
        #: formhp-layerpf2-1031: (largest range rows, ranges) of the pass that set ``sample`` (formhp_layerpf.note_pass; None = not reported:
        #: no virtual window is priced without it) and the decided virtual window of the pending pass {rows, k, pred}
        self.sample_ref: Optional[Tuple[int, int]] = None
        self._vw: Optional[Dict[str, Any]] = None
        self.logged = 0
        self._said: Optional[Tuple[int, str]] = None
        self._ran: Optional[Tuple[int, int]] = None  # (forward count, rows) of the last prefill forward
        #: formhp-overbook-1107: the rows of the extend batch the scheduler is about to launch RIGHT AFTER the current hand-back step
        #: (``formhp_scheduler_hooks.handback_pre_run`` sets it around ``handback_advance``; 0 = no pass is about to launch)
        self._launch_rows = 0
        #: formhp-overbook-1107 (review A1): the rows of the width decided in THIS scheduler iteration whose pass has not launched (``decide`` sets it,
        #: ``note_forward`` -- an extend launched -- and ``clear_pending`` -- the built batch is no extend / the adder refused -- end it). Bound to the
        #: iteration, not to a clock: a decode forward between two decisions must not keep a refused request's price (up to ~5 GB) out of a give-back
        self._pend: Optional[int] = None
        self._pend_t: Optional[float] = None
        #: formhp-vramhaus-1108 EVEN-PEND (230v7x2): (decided rows, the width the pass RUNS at after CHUNK-EVEN) of the
        #: decision ``_pend`` holds -- the give-back keeps the running width's price free, not the fit's before EVEN narrowed it
        self._pend_run: Optional[Tuple[int, int]] = None
        #: formhp-a3width-1110 (ii-B): the last ``_peer_cap`` pair (requested rows, peer-cut rows); None = peer-cap switch off / no decision yet
        #: (``ChunkFit._peer_cap`` sets it beside ``cap_rows``; predict_room reads it through getattr with the None default)
        self._peer_cap_last: Optional[Tuple[int, int]] = None
        self.pend_brakes = 0          # the emergency brake fired (an event was missed)
        self.pend_refusal_releases = 0  # released by the admission's refusal event
        #: the decision counter, and the decision the room was last grown under (a pair releases only that decision's hold, review H3)
        self._decide_seq = 0
        self._grow_seq: Optional[int] = None
        self._avail = 0
        #: formhp-sideread-1102: the decode round's measured transient booked for THIS pass (set by chunk_fit_width while a read
        #: runs or is about to run beside the seats on the side thread; 0 otherwise)
        self.side_book_bytes = 0
        self._room_said: Optional[Tuple[int, str]] = None
        self._room_retry_t = 0.0
        #: formhp-alloccache-1028: general cache measured right after the last hand-back empty_cache (what it could NOT return)
        #: and the credit taken then -- the pre-check counts only cache above that residue as returnable
        self._cache_resid = 0
        self._cache_credit = 0
        self._gb_keep = None  # §26: (keep bytes, source) of the last give-back decision that paid nothing (FORMHP-ARENA-REGROW)
        #: (rows that ran, ROOM bytes when they were decided). formhp-pfpartial-1031: room = ``avail`` + the kept shared pass pool's
        #: credit for that width (:func:`_pool_credit`) -- the bytes the pass really had; ``avail`` alone leaves the credit out
        self._good: Optional[Tuple[int, int]] = None
        #: qwen-1226 FORMHP-PASS-WAYS (:meth:`_ways_look`): the dearer ways in force at the last decision and at the first; what was measured under others; the widest pass measured since a turn to ways nobody ran (None = no such turn)
        self._ways: Optional[Tuple[str, ...]] = None
        self._ways_boot: Optional[Tuple[str, ...]] = None
        self._ways_kept: Dict[Tuple[str, ...], Dict[str, Any]] = {}
        self._ways_told: Optional[int] = None
        #: formhp-pleconv-1028: requests in the forward that set ``_good`` (1 = a single-request pass)
        self._good_reqs = 1
        #: formhp-pleconv-1028: requests of the last prefill forward (``note_forward``; None = not reported)
        self._ran_reqs: Optional[int] = None
        self._decided_avail = 0
        #: where the last search of each kind ended (:func:`_widest`)
        self._near: Dict[Tuple[str, Any], int] = {}
        #: ds41-1227 (:meth:`_note_refused`): what the card had refused when the pass was decided; (whose prompt, the widest pass from there on), None = nothing was refused; the half-read prompt the coming pass
        #: goes on with (``chunk_fit_width``), None = a new one
        self._refused0, self._refused_cap, self.half_read = 0, None, None
        #: FORMHP-SAME-AGAIN: the decided pass's need, whether it runs in a fresh pool, how it was booked and with what it asked for its K/V's place
        self._decided_need, self._decided_drop, self._booked_as, self._arena_ask = 0, False, None, (0, 0)
        #: formhp-pfpartial-1031: ``_decided_avail`` + the kept pool's credit for the decided width (what ``_good`` records)
        self._decided_room = 0
        #: formhp-pfpartial-1031: the credit part of ``_decided_room`` / of ``_good[1]`` (named in the FORMHP-CHUNK-FIT line only)
        self._decided_credit = 0
        self._good_credit = 0
        #: formhp-prefill-1027: the largest measured allocation growth per row (MiB) of a prefill forward >= MIN_SAMPLE_ROWS
        #: (the small-chunk demand; None until one ran -- SMALL_FLOOR_MIB_PER_ROW prices it)
        self.demand_mib_per_row: Optional[float] = None
        #: formhp-demandfit-1027: (rows, allocation growth bytes) of measured prefill forwards >= MIN_SAMPLE_ROWS
        self.demand_points: List[Tuple[int, int]] = []
        TOOK.clear()                                                            # qwen-1224 (FORMHP-TOOK-PRICE): a new planner knows nothing of what another one's passes took
        self._priced_at: Optional[Tuple[int, int]] = None
        self._priced_kv = 0                                       # .. and what of it is the staging of the prompt's keys and values
        # formhp-schedcpu-1028 (qwen_nf_10_1028: with a queue decide()+room() run every decode pass; fit_rows ~0.28 ms = ~10
        # price probes of ~28 us, twice per pass, and the hull 2-3x): the hull per demand-point tuple, the price per row count
        # while its inputs (sample, per-row demand, hull, the price envs, the module's price functions) stay the same
        self._hull_key: Any = None
        self._hull: Optional[Tuple[float, float, int]] = None
        self._need_key: Any = None
        self._need_memo: Dict[int, int] = {}
        #: formhp-oomab2-1027: the peak watch of the pending decision (formhp_peak_watch)
        self._watch: Optional[Any] = None
        #: formhp-roomhold-1027: monotonic time of the last decision whose prefill wanted the room (a long chunk ahead)
        self._room_need_t: Optional[float] = None
        self._s_done_t: Optional[float] = None    # formhp-paket-s-1103: the first prefill-done decision after a room need (gap start)
        self._s_gap_ms: Optional[float] = None    # EMA of the measured gaps prefill-done -> next room need
        self._s_gaps = 0
        # formhp-roundside-B1-1105 HYSTERESIS: the same gaps for the prefill-done decisions taken while ANOTHER long prefill was queued
        # (230cq: give back 4568 MiB at prefill-done, the queued long request lent 4458 MiB again 1 s later, back 4 s
        # later -- the mixed EMA 2469 ms > break-even 2088 ms said "give back" although a queued request's gap is ~1 s)
        self._s_done_q = False
        self._s_gapq_ms: Optional[float] = None
        self._s_gapsq = 0
        self._s_hold_t0: Optional[float] = None   # a running hold's start (its decode cold cost is accounted at its end)
        self._ph_t0: Optional[float] = None       # formhp-passhold-1106: a running pass hold's start
        self._ph_idle_t0: Optional[float] = None  # the first prefill-done decision since the last pass (the gap clock)
        self._ph_gaps: List[float] = []           # measured gaps (ms) between a prefill-done decision and the next pass
        self._ph_small: List[int] = []            # bytes the recent SMALL passes' lends held
        self._ph_probe_t = -1e9
        self._ph_line_t = -1e9
        self._ph_grew_pass = False
        self._ph_pass_held = False
        self._ph_kv_seen = 0
        self._ph_kv_init = False
        self._ph_probe_err = 0
        self._ph_served0 = 0
        self._ph_blocked = False   # a cost / near-OOM / KV release: no new hold until the next pass arrives
        self._ph_nm = ""
        self._ph_last_trade = None
        #: the clock (tests inject one)
        self.clock: Callable[[], float] = __import__("time").monotonic
        #: formhp-roomnow-1027: the last room() call lent MORE than was held (the scheduler re-decides that pass's width)
        self.last_room_grow = False
        #: formhp-handback-1027: the last prefill pass's chunk was the last long chunk (its surplus went back before it ran)
        self.last_chunk_trim = False
        #: formhp-roomgate-1028: forward count of the last ``decide`` (None until one ran) and of the last room grow (None = no
        #: grow outstanding); a shrink with no extend forward since that grow is a FORMHP-ROOM-PAIR (a defect, counted)
        self._decide_ct: Optional[int] = None
        self._grow_ct: Optional[int] = None
        self.room_pairs = 0
        #: formhp-roomgate-1028: the last room() call closed such a pair (formhp_room_gate.after_room reads and clears it)
        self.last_room_pair = False
        self._pair_line_t = 0.0
        #: formhp-roomflap-1028: the held bytes when the residue's give-back last waited ROOM_WAIT_RETRY_S (``_room_wait``).
        #: A room grown above it since is a NEW lend: that wait does not hold its give-back (formb143: the 2 s wait
        #: of a 2284 MiB residue held a fresh 1620 MiB lend through 24 decode rounds). None = the gate is a map failure's
        #: ROOM_RETRY_S, which holds every give-back.
        self._room_wait_held: Optional[int] = None
        #: formhp-roomflap-1028 measured lend cost: the open lend's grow ms (``Change.ms``), whether a lend is open, the EMA
        #: of closed lends' cost (None until one closed), the hand-back record last folded in, the grows the balance refused
        self._lend_ms = 0.0
        #: formhp-roomholdwin-1101: rounds the DECODE_COLD "lent" bucket counted when this lend opened (baseline for the rounds
        #: held), and the measured round length during a hold window (ms_total / held rounds, EMA), None until one closed
        self._lend_rounds0 = 0
        #: formhp-roomholdwin-1101 review (1): monotonic time the lend opened -- the hold window's START, so the round
        #: count and the measured span cover the SAME interval (lend open -> hand-back close). None = not open / old record.
        self._lend_t0: Optional[float] = None
        #: review 1102 (3): the stale-cost return-path line names itself once per stale episode (re-armed by _fold_handback)
        self._ttl_said = False
        self.hold_round_ms: Optional[float] = None
        #: formhp-holdprice-1108: when the window figure above was last measured (its own expiry; a zero-round fold never refreshes
        #: it), the last window figure seen (instrument, also when rejected), the source of the last price, the decode rounds
        #: booked when the lend opened (the one-shot's hand-back cold term is bounded by the rounds that really ran x the price)
        self._hold_round_t: Optional[float] = None
        self.hold_round_fold: Optional[float] = None
        self.hold_round_src = "-"
        self._lend_dec0: Any = (0, 0)
        #: formhp-lendcopy2-1030: the open lend's victims converted on the card (``Change.converted`` of its grows), and whether
        #: the measured cost (room_cost_ms / room_cost_ms_per_mib) is the FLIP cost without them (the room RAM copy is alive:
        #: each lend then adds the conversions its band coverage predicts, ``lend_conversion_ms``)
        self._lend_conv = 0
        self.room_cost_split = False
        #: formhp-latte-1029 ADAPTIVE LEND: measured lend cost per lent MiB (EMA), the last adaptive cap and its reason
        self.room_cost_ms_per_mib: Optional[float] = None
        self.last_room_cap: Optional[Tuple[int, str]] = None
        self._lend_open = False
        self.room_cost_ms: Optional[float] = None
        self._hb_seen: Optional[int] = None
        self.room_balance_refusals = 0
        self.room_decode_refusals = 0  # formhp-roomstand-1028: grows the decode balance refused
        #: formhp-roomflap2-1028 (review R1/R2): when the cost was last measured, and the lends bundled into the open record
        #: (an interrupted hand-back closes nothing: its lend and the interrupting one are priced together, divided per lend)
        self._cost_t: Optional[float] = None
        self._lend_parts = 1
        #: formhp-roomflap2-1028: the card's chunk-fit ``avail`` (driver-free + general cache - fill) at the decision that opened
        #: the lend (no room held then); the give-back repays down to it (``lend_keep_bytes``). Kept while a rest is owed (the
        #: oldest baseline, so an owed residue is repaid too), cleared once nothing is lent. None = no baseline (the keep alone).
        self._lend_avail0: Optional[int] = None
        #: formhp-roomflap2-1028: give-backs whose keep the pre-lend baseline lowered, and the MiB that freed for rows
        self.lend_keep_lowered = 0
        #: formhp-ackroom-1028 OWED STEP: owed give-backs that paid below the staging floor, the MiB they paid there, and the
        #: decisions a swap job in flight kept at the floor
        self.owed_steps = 0
        self.owed_step_mib = 0
        self.owed_step_swap_held = 0
        #: formhp-latte-1029 OWED STEP AFTER FILL: decisions an in-flight hand-back fill kept at the floor, and the monotonic
        #: time of the first such deferral (the wait is bounded by FLLIPER_FORMHP_OWED_STEP_FILL_WAIT_S)
        self.owed_step_fill_held = 0
        self._owed_fill_wait_t: Optional[float] = None
        #: formhp-basaltpf-1029 EVEN CHUNKS: the rule's boot self-test (a failed table turns the rule off, named), the last
        #: logged plan, the passes it narrowed, and the room top-ups it took
        # formhp-paket-p-1104: the long-rest room's ON line (once per scheduler); a new scheduler's chunk fit runs no episode yet
        if LONGREST_EP.get("on"):
            LONGREST_EP.clear()
            LONGREST_EP["on"] = False
        logger.info("FORMHP-CHUNK-ROOM LONGREST %s: an uncached rest >= %d rows that does not fit gets the room of its widest priced chunk at once "
                    "(Basalt plan_lend ceiling %.0f %% of the arena, %d slots/layer kept) and keeps it until prefill-done; the decode's extra cold "
                    "share is the measured price (FEATURE-EFFECT prefill-room-longrest), not a gate (FLLIPER_FORMHP_ROOM_LONGREST=0 = the old gates, "
                    "bisect only; FLLIPER_FORMHP_ROOM_LONGREST_MIN_ROWS)", "ON" if longrest_on() else "OFF", longrest_min_rows(),
                    _env_num("FLLIPER_FORMHP_ROOM_LEND_PCT", 85.0), int(_env_num("FLLIPER_FORMHP_ROOM_KEEP_SLOTS", 8.0)))
        self.even_on = _switch("FLLIPER_FORMHP_CHUNK_EVEN")
        self._even_said: Optional[Tuple[int, int, int]] = None
        self.even_passes = 0
        self.room_topups = 0
        self.last_even: Optional[Tuple[int, int, int, str]] = None
        if self.even_on:
            ok, text = even_selftest()
            if ok:
                logger.info("FORMHP-CHUNK-EVEN selftest %s (tiny tail <= %d rows; Basalt prompt_one_card_chunks)", text,
                            even_tiny_rows())
            else:
                self.even_on = False
                logger.error("FORMHP-CHUNK-EVEN selftest %s -- the even rule is OFF for this boot (greedy widths)", text)

    def _fold_handback(self, ex: Any) -> None:
        """formhp-roomflap-1028: a FORMHP-ROOM-HANDBACK record closed since the last look ends the open lend -- its cost = the
        grow ms + the hand-back's shrink and fill ms (scheduler thread) + ROOM_DECODE_COLD_FRAC x its ms (prefill end -> rows
        back: decode rounds on the lent slots). An interrupted record (a new lend took over) closes nothing."""
        hb = getattr(ex, "last_handback", None)
        if not isinstance(hb, dict) or id(hb) == self._hb_seen:
            return
        self._hb_seen = id(hb)
        if not self._lend_open:
            return
        if hb.get("interrupted"):
            self._lend_parts += 1  # review R2: the grows of both lends stay in the bundle, priced per lend at the close
            return
        # formhp-roomholdwin-1101: the measured length of a held round -- this hold window's whole span (lend open -> every lent
        # row back, ``ms_total``) over the rounds its hold counted; the hold term itself is priced per decision
        # (``hold_cost_ms``) and stays OUT of the one-shot EMA, so the decision line can name both figures
        try:
            held_rounds = int(DECODE_COLD["lent"][1]) - int(self._lend_rounds0)
            span_ms = float(hb.get("ms_total", 0.0) or 0.0)
            # review 1102 (1): hb["ms_total"] is the HAND-BACK window (kv_elastic stamps hb t0 at handback_start); the
            # rounds counted above run from the lend OPEN. Extend the span to the same interval when both stamps exist;
            # without them the old figure stands (records from before this fix, stubs in the CPU tests).
            hb_t0 = hb.get("t0")
            if self._lend_t0 is not None and hb_t0 is not None and held_rounds > 0:
                span_ms = max(span_ms, (float(hb_t0) + span_ms * 1e-3 - float(self._lend_t0)) * 1e3)
            # formhp-roomkeep-1103b (review of 6f994ed2e (1)): the span also holds the prefill forwards that ran while the room was
            # lent -- a held DECODE round's length is the span less those forwards over the decode rounds counted (was: the whole
            # span over the decode rounds -> too long with interleaved prefill / decode, the hold cost too high)
            pf_ms = max(0.0, float(PREFILL_WALL_SUM[0]) - float(getattr(self, "_lend_pf0", PREFILL_WALL_SUM[0])))
            span_ms = max(0.0, span_ms - pf_ms)
        except (TypeError, ValueError):
            held_rounds, span_ms = 0, 0.0
        eff_on = hold_round_eff_on()
        if held_rounds > 0 and span_ms > 0.0:
            r = span_ms / held_rounds
            self.hold_round_fold = r  # formhp-holdprice-1108: the window figure, named on the decision line beside the price
            # formhp-holdprice-1108: the window's wall over its few decode rounds is no round length (it holds the idle, the ack
            # wait, the planning between the prefill forwards) -- a fallback only, from HOLD_FOLD_MIN_ROUNDS rounds on, with its own
            # measurement time (the price expires after ROOM_COST_TTL_S even while zero-round lends keep closing)
            if not eff_on or held_rounds >= HOLD_FOLD_MIN_ROUNDS:
                self.hold_round_ms = r if self.hold_round_ms is None else (
                    (1.0 - ROOM_COST_EMA) * self.hold_round_ms + ROOM_COST_EMA * r)
                self._hold_round_t = self.clock()
        try:
            win_ms = float(hb.get("ms", 0.0) or 0.0)
            if eff_on:
                # formhp-holdprice-1108: the decode's extra cold share costs only in the decode rounds that RAN in the window -- the
                # hand-back's wall (an ack wait of seconds, a decode-free stretch) bounded by those rounds x the measured round.
                # Review A1: rounds from DECODE_COLD OR DSTEP (the RUN engine feeds DSTEP only); M1: without a price the seed
                # round, never the wall (0 rounds -> 0)
                price, _src = self.hold_round_price()
                win_ms = min(win_ms, _rounds_since(self._lend_dec0) * (HOLD_ROUND_SEED_MS if price is None else float(price)))
            cost = (float(self._lend_ms) / max(1, int(self._lend_parts)) + float(hb.get("shrink_ms", 0.0) or 0.0)
                    + float(hb.get("fill_ms", 0.0) or 0.0) + decode_cold_frac() * win_ms)
        except (TypeError, ValueError):
            return
        # formhp-lendcopy2-1030: with the room RAM copy alive the EMA learns the FLIP cost -- the grows' conversions (victims
        # without a copy x the measured slope) come out here and are predicted per lend from the band coverage instead, so a
        # covered band prices the lend cheap at once (not after several EMA steps of old conversion-laden lends)
        split = room_copy_of(ex) is not None
        if split:
            from flliper.srt import formhp_kv_elastic as KE

            cms, _src = KE.convert_ms_per_victim()
            cost = max(0.0, cost - float(getattr(self, "_lend_conv", 0) or 0) / max(1, int(self._lend_parts)) * float(cms))
        if split != bool(getattr(self, "room_cost_split", False)):
            # the two models never mix in one EMA: the first closed lend of the other form starts it afresh
            self.room_cost_split = split
            self.room_cost_ms = None
            self.room_cost_ms_per_mib = None
        self.room_cost_ms = cost if self.room_cost_ms is None else (
            (1.0 - ROOM_COST_EMA) * self.room_cost_ms + ROOM_COST_EMA * cost)
        try:  # formhp-latte-1029 ADAPTIVE LEND: the same cost per lent MiB prices a wider room
            lent_mib = float(hb.get("lent_mib", 0.0) or 0.0)
        except (TypeError, ValueError):
            lent_mib = 0.0
        if lent_mib >= 64.0:
            per = cost / lent_mib
            self.room_cost_ms_per_mib = per if self.room_cost_ms_per_mib is None else (
                (1.0 - ROOM_COST_EMA) * self.room_cost_ms_per_mib + ROOM_COST_EMA * per)
        self._cost_t = self.clock()
        self._ttl_said = False  # review 1102 (3): the stale-return-path line may name itself once again
        # review 1102 (2): the hold-after-refill window starts HERE -- the rounds from now on (the refill is done, the
        # missed experts stay dropped for miss_hold_rounds rounds) get their OWN measured cold class, applied where the
        # cost actually falls instead of the beside-the-lend share of the one-shot term.
        _HOLD_AFTER["left"] = max(0, miss_hold_rounds())
        self._lend_ms, self._lend_open, self._lend_parts = 0.0, False, 1
        self._lend_conv = 0
        self._lend_t0 = None

    def hold_cost_ms(self) -> Tuple[float, int, float]:
        """formhp-roomholdwin-1101: ``(hold ms, rounds, round ms)`` -- what the extra cold share (``decode_cold_frac``, measured)
        still costs over the hold window AFTER the refill: the missed experts stay dropped for ``miss_hold_rounds`` rounds, every
        following decode round reads them off-card until the arena re-warms. One-shot pricing (the old shape) saw one hand-back
        window per chunk and passed every lend while these rounds accumulated across the boot (formb230o: cold_mean 1.15 vs the
        no-lend 0.25, 53 lends in ~70 min). ``(0, 0, 0)`` while the switch is off or no hold window was measured yet."""
        if not room_hold_on():
            return 0.0, 0, 0.0
        price, self.hold_round_src = self.hold_round_price()
        if price is None:
            return 0.0, 0, 0.0
        rounds = miss_hold_rounds()
        if rounds <= 0:
            return 0.0, 0, 0.0
        return hold_cold_frac() * price * rounds, rounds, float(price)

    def hold_round_price(self) -> Tuple[Optional[float], str]:
        """formhp-holdprice-1108: ``(ms of one decode round, source)`` for the hold term and the one-shot's cold bound. Source
        ``dstep-eff``: FORMHP-DSTEP's effective decode round (merge_tor's eff, EMA over its 64-round windows) -- measured by the decode
        itself, refreshed whether a lend runs or not, so a refused lend never freezes it. Fallback ``window``: the lend window's
        span / decode rounds (>= HOLD_FOLD_MIN_ROUNDS), expiring ROOM_COST_TTL_S after its own measurement (``stale``: priced 0, the
        deadband and the one-shot decide). Switch off: the window figure as before (``window-legacy``). None = nothing measured."""
        if not hold_round_eff_on():
            return (None, "none") if self.hold_round_ms is None else (float(self.hold_round_ms), "window-legacy")
        try:
            from flliper.srt import formhp_dstep as _ds

            ms = _ds.EFF_ROUND.get("ms")
            if ms is not None and float(ms) > 0.0:
                return float(ms), f"dstep-eff/{int(_ds.EFF_ROUND.get('windows', 0) or 0)}w"
        except Exception:  # noqa: BLE001 -- no DSTEP in this process: the fallback
            pass
        r = self.hold_round_ms
        if r is None:
            return None, "none"
        t = self._hold_round_t
        if t is not None and self.clock() - float(t) > ROOM_COST_TTL_S:
            return None, f"window-stale({float(r):.0f}ms)"
        return float(r), "window"

    def hold_round_note(self) -> str:
        """formhp-holdprice-1108: the price's source for the CHUNK-ROOM lines -- ``src=<source> window=<last window figure>``."""
        fold = "-" if self.hold_round_fold is None else f"{float(self.hold_round_fold):.0f}"
        return f"src={self.hold_round_src} window={fold}"

    def _room_floor_cap(self, ex: Any, held: int, target: int, rest: int, ceil_b: int) -> Optional[int]:
        """§83 FORMHP-ROOM-FLOOR (formhp_room_floor): the lend cap a long rest beside decoding seats may take -- the lend whose prefill gain still outweighs
        the decode's measured price (None = no floor decided: the ceiling stands, as before). Decided once per (arena, ceiling, price points, rest bucket)
        and logged with ``floor_slots_per_layer``, the reason and the gain / price in ms."""
        try:
            from flliper.srt import formhp_room_floor as _rf

            if not _rf.floor_on():
                return None
            key = _floor_key(ex)
            if key is None:
                return None
            pts = _rf.points(key)
            memo_key = (key, int(ceil_b), len(pts), int(rest) >> 11, int(LONGREST_STATS.get("episodes", 0)))
            memo = getattr(self, "_floor_memo", None)
            if memo is not None and memo[0] == memo_key:
                ch = memo[1]
            else:
                mapped = int(ex.arena.mapped(int(ex.arena.slots_boot)))
                old = int(ROOM_MAX_ARENA_FRAC * mapped)
                try:
                    from flliper.srt import formhp_pdconc as _pdc

                    tf = float(_pdc.lend_time_factor(int(rest)))
                except Exception:  # noqa: BLE001 -- the prefill-time price as in decode_balance
                    tf = 1.0
                tgt = int(target)
                ch = _rf.choose_cap(held=int(held), ceiling=int(ceil_b), old=old, rem=int(rest),
                                    width_for_lend=lambda lend: self._rows_for_extra(max(0, int(lend) - int(held)), tgt),
                                    line_for_width=_pass_line_for_width, pts=pts, time_factor=tf)
                ch.slots = _rf.slots_for_lend(ex.arena, ch.cap)
                ch.slots_ceiling = _rf.slots_for_lend(ex.arena, int(ceil_b))
                self._floor_memo = (memo_key, ch)
                _FLOOR_LAST["key"], _FLOOR_LAST["choice"] = key, ch
                logger.info("%s floor_slots_per_layer=%s (ceiling would leave %s) lend_cap=%d MiB of ceiling %d MiB decided=%d held=%d MiB rest=%d rows "
                            "reason=%s | gain=%.0f ms price=%.0f ms (ceiling: prefill %.0f ms + price %.0f ms) points=%d "
                            "(formhp-room-floor §83: the lend a long rest takes is the one whose prefill gain outweighs the decode's measured extra cold price; "
                            "FLLIPER_FORMHP_ROOM_FLOOR=0 = the plan_lend ceiling)", _rf.MARK, "?" if ch.slots is None else ch.slots,
                            "?" if ch.slots_ceiling is None else ch.slots_ceiling, ch.cap // MIB, int(ceil_b) // MIB, int(ch.decided), int(held) // MIB, int(rest),
                            ch.reason, ch.gain_ms, ch.price_ms, ch.prefill_ceiling_ms, ch.price_ceiling_ms, ch.n_points)
            return int(ch.cap) if ch.decided else None
        except Exception as exc:  # noqa: BLE001 -- a floor is a limit: its failure is named and leaves the ceiling
            _named_swallow("room floor", exc, "ceiling stands")
            return None

    def room_cap_bytes(self, ex: Any, held: int, target: int, remaining: int) -> int:
        """formhp-latte-1029 ADAPTIVE LEND (FLLIPER_FORMHP_ROOM_ADAPTIVE_CAP, default on): the most host expert slot bytes a chunk
        room may take. Was ROOM_MAX_ARENA_FRAC (0.25) of the boot arena: formb176 every 8k/16k/32k rest was lent
        3897 MiB = exactly that cap ("give 3897 MiB ... for a 16384-row chunk"), the widths stayed 6.4k-8.8k rows, a 32k prompt
        ran 6 passes (TTFT 7.9 s against Basalt 5.0 s).

        Basalt (serve/loans.cpp ``plan_lend``, prefill auto) lends the largest chunk whose slots leave >= 128 slots and at most
        ``kAutoLendPct`` = 85 % (90 % with a pinned share >= 0.9) of the expert cache. Here: the ceiling is
        FLLIPER_FORMHP_ROOM_LEND_PCT % of the boot arena, keeping FLLIPER_FORMHP_ROOM_KEEP_SLOTS slots per layer; inside it the
        lend is chosen by its PRICE -- every chunk count c of the rest (page-ceiled widths <= the cap rows) costs
        ``c x a + rows x b`` (the measured prefill line, FORMHP-PREFILLCLOCK) + ``lent MiB x cost per MiB`` (the measured lend:
        grow + hand-back shrink/fill + the decode's extra cold share over the hand-back window, ``_fold_handback``; seed
        FLLIPER_FORMHP_ROOM_COST_MS_PER_MIB) -- the cheapest c whose lend stays under the ceiling sets the cap. The decode rounds
        right after the prefill pay the wider lend through that per-MiB price. Without a measured line: the ceiling (Basalt's
        "largest that fits"). Never below the old 0.25 cap. Off: ROOM_MAX_ARENA_FRAC."""
        try:
            mapped = int(ex.arena.mapped(int(ex.arena.slots_boot)))
        except Exception:  # noqa: BLE001 -- no arena geometry: no room
            return 0
        old = int(ROOM_MAX_ARENA_FRAC * mapped)
        if not _switch("FLLIPER_FORMHP_ROOM_ADAPTIVE_CAP"):
            return old
        hi = room_ceiling_bytes(ex)
        rem = max(0, int(remaining))
        line = chunk_line()
        if line is None or rem <= 0:
            self.last_room_cap = (hi, "ceiling (prefill line not measured)" if line is None else "ceiling")
            return hi
        a, b = line
        per_mib = self.room_cost_ms_per_mib
        if per_mib is None:
            per_mib = _env_num("FLLIPER_FORMHP_ROOM_COST_MS_PER_MIB", 0.15)
        budget = int(self._avail) - plan_line_mib() * MIB  # formhp-outtrace-1101
        hull = self.demand_fit()
        best: Optional[Tuple[float, int, int]] = None
        page = max(int(self.page), 1)
        n_max = -(-rem // page)
        # formhp-w64-1103 ROOM-CAP SEARCH (230at: FORMHP-PFGAP room_ms 915-1366 ms per pass with grow_ms 0 and room-churn 0 changes --
        # the room held 11616 MiB > ``old``, so ``lend <= old`` never ended the scan, and it priced EVERY chunk count c up to rem/page: a 255k-725k
        # row rest = 4k-11k effective_need_bytes calls per pass, the time falling with the rest). Same result, a bounded search:
        # * c = 1 is priced as before (price rows + drift);
        # * from c = 2 a count is priced by its width alone, lend(w) = held + max(0, need(w) - budget), and need is monotone in the rows
        #   (effective_need_bytes' contract -- fit_rows bisects the decision's width on it), so the counts whose lend fits the ceiling are a
        #   tail c >= t1: t1 by bisection (memo per width), and a count before t1 whose lend is under ``old`` ends the old scan first;
        # * from t1 on, a run of counts with the same page-ceiled width is one evaluation (the repeats never beat ``best``: strict <, same cost),
        #   and the scan ends once even the cheapest conceivable later count (its chunks x a + b x rem + the held lend's ms: every lend >= held,
        #   conversions >= 0) cannot beat ``best``.
        bound_ok = a > 0.0 and per_mib >= 0.0
        held_ms = b * rem + per_mib * (int(held) / MIB)
        lend_memo: Dict[int, int] = {}

        def _width(cc: int) -> int:
            return min(int(self.cap), -(-(-(-rem // cc)) // page) * page)

        def _lend(ww: int) -> int:
            v = lend_memo.get(ww)
            if v is None:
                nd = effective_need_bytes(ww, self.sample, mib_per_row=self.demand_mib_per_row, fit=hull)
                v = lend_memo[ww] = int(held) + max(0, int(nd) - budget)
            return v

        def _take(ww: int, ld: int) -> int:
            nonlocal best
            ch = -(-rem // max(ww, 1))
            if ld <= hi:
                # formhp-lendcopy2-1030: + the conversions this lend's victims without a copy predict (0 with a covered band)
                cost = ch * a + b * rem + per_mib * (ld / MIB) + self._lend_conv_ms(ex, int(ld) - int(held))
                if best is None or cost < best[0]:
                    best = (cost, ld, ch)
            return ch

        w = _width(1)
        need = effective_need_bytes(self._room_price_rows(w, rem), self.sample, mib_per_row=self.demand_mib_per_row, fit=hull)
        lend = int(held) + max(0, int(need) - budget) + self._room_drift_bytes(w, rem)
        chunks = _take(w, lend)
        c0 = max(2, chunks + 1)
        if lend > old and c0 <= n_max:  # lend <= old: narrower chunks only lend less than the old cap allows anyway: priced, not needed
            lo_c, hi_c = c0, n_max + 1
            while lo_c < hi_c:  # t1 = the first count >= c0 whose lend fits the ceiling (n_max + 1 = none)
                mid = (lo_c + hi_c) // 2
                if _lend(_width(mid)) <= hi:
                    hi_c = mid
                else:
                    lo_c = mid + 1
            c = lo_c
            if c0 < c <= n_max and _lend(_width(c - 1)) <= old:
                c = n_max + 1  # the old scan stopped at a count before t1 (its lend under ``old``, above the ceiling): nothing priced
            while c <= n_max:
                w = _width(c)
                lend = _lend(w)
                chunks = _take(w, lend)
                if lend <= old:
                    break
                nxt = max(c + 1, chunks + 1, -(-rem // (w - page)) if w > page else n_max + 1)
                if bound_ok and best is not None and nxt <= n_max and (-(-rem // _width(nxt))) * a + held_ms >= best[0]:
                    break
                c = nxt
        if best is None:
            self.last_room_cap = (hi, "ceiling (no chunk count fits it)")
            return hi
        cap = max(old, int(best[1]))
        self.last_room_cap = (cap, f"priced: {best[2]} chunk(s), lend {best[1] // MIB} MiB, {best[0]:.0f} ms "
                                   f"(a {a:.0f} ms, b {b * 1e3:.1f} ms/1k rows, {per_mib:.2f} ms/MiB lent)")
        return cap

    def room_balance(self, saves: int, conv_ms: float = 0.0) -> Optional[Tuple[float, float, float, float, int, float]]:
        """formhp-roomflap-1028: ``(saved ms, cost ms, fixed ms per chunk, one-shot ms, hold rounds, hold round ms)`` of a grow
        that saves ``saves`` chunks, or None while either side is not measured yet (then the deadband alone decides, as before).
        formhp-lendcopy2-1030: ``conv_ms`` = this lend's predicted conversions (``_lend_conv_ms``) on top of the measured FLIP
        cost (``room_cost_split``). formhp-roomholdwin-1101: the deciding ``cost ms`` carries the hold-window cold term
        (``hold_cost_ms``) on top of the one-shot figure; the one-shot stays visible beside it for the decision line.
        A stale cost names its return path once. (formhp-roomkeep-1103b: the review-1102 width gain is gone -- it counted the chunk's
        fixed part a second time on the savings side.)"""
        fixed = chunk_fixed_ms()
        if fixed is None or self.room_cost_ms is None:
            return None
        if self._cost_t is not None and self.clock() - self._cost_t > ROOM_COST_TTL_S:
            # review R1: a stale cost decides nothing -- review 1102 (3): name the return path once per stale episode
            if not self._ttl_said:
                self._ttl_said = True
                logger.info("FORMHP-CHUNK-ROOM hold-cost stale for more than %.0f s: the deadband decides until the next "
                            "closed lend measures afresh (return path)", ROOM_COST_TTL_S)
            return None
        one_shot = float(self.room_cost_ms) + max(0.0, float(conv_ms))
        hold, rounds, round_ms = self.hold_cost_ms()
        return float(saves) * fixed, one_shot + hold, fixed, one_shot, rounds, round_ms

    def room_worth(self, saves: int, conv_ms: float = 0.0) -> bool:
        """qwen-uebertrag-1223 (no minimum gain of our own, a measured one counts however small): is a room taken for ``saves`` passes fewer. As many as the deadband asks
        (room_min_saved_chunks): always, as before. Fewer, but one at least: when the passes' own fixed ms, fitted over this server's rounds, are more than a lend has cost it lately -- both
        measured (room_balance), else the deadband stands."""
        if int(saves) >= room_min_saved_chunks():
            return True
        bal = self.room_balance(int(saves), conv_ms) if int(saves) >= 1 else None
        return bal is not None and bal[0] > bal[1]

    def _worth_note(self, saves: int) -> str:
        """What :meth:`room_worth` had to go by, for the line that says a room is not taken."""
        bal = self.room_balance(int(saves)) if int(saves) >= 1 else None
        return "" if int(saves) < 1 else (f"; one pass is {bal[2]:.0f} ms by itself, a lend cost {bal[1]:.0f} ms, both measured" if bal is not None else "; not yet measured in ms")

    def _lend_conv_ms(self, ex: Any, nbytes: int) -> float:
        """formhp-lendcopy2-1030: the predicted conversion ms of a lend of ``nbytes`` -- only while the measured cost is the
        flip cost (``room_cost_split``); 0 otherwise (the measured cost then already holds the conversions)."""
        if not bool(getattr(self, "room_cost_split", False)) or int(nbytes) <= 0:
            return 0.0
        v = lend_conversion_ms(ex, int(nbytes))
        return 0.0 if v is None else float(v)

    @staticmethod
    def _peaks(torch, watch) -> Tuple[int, int]:
        """(peak allocated, peak reserved) since the decision: the watch's (every re-base folded), else the bare counter."""
        if watch is not None:
            try:
                got = PW.read(watch, torch.cuda)
                PW.close(watch)
                return got
            except Exception:  # noqa: BLE001 -- the bare counter below
                pass
        return int(torch.cuda.max_memory_allocated()), int(torch.cuda.max_memory_reserved())

    def _hold_note_need(self, now: float, ex: Any = None) -> None:
        """formhp-paket-s-1103: a room need -- the gap since the last prefill-done decision is measured (EMA), a running hold ends (its decode cold
        cost = measured cold share x its length is accounted for the FEATURE-EFFECT line)."""
        if self._s_hold_t0 is not None and not self._hold_part_counted_by_record(ex):
            # review S v2 F1b (repro F): a KEPT hold ends without the INTERRUPTED close of a hand-back record (F1 drops it), which used to count
            # ``_lend_parts += 1`` -- the top-up grows of a chain of kept holds summed into ONE lend and room_cost_ms rose with the chain (555 ->
            # 1396 ms, window 1737 -> 4361 ms after 40 kept turns). Each kept turn is one lend of the bundle, priced per lend at the close
            self._lend_parts = int(self._lend_parts) + 1
        if self._s_done_t is not None:
            gap = max(0.0, (float(now) - float(self._s_done_t)) * 1000.0)
            self._s_gap_ms = gap if self._s_gap_ms is None else (1.0 - ROOM_GAP_EMA) * float(self._s_gap_ms) + ROOM_GAP_EMA * gap
            self._s_gaps += 1
            if getattr(self, "_s_done_q", False):  # formhp-roundside-B1-1105: a gap that began with a long request queued
                self._s_gapq_ms = gap if self._s_gapq_ms is None else (1.0 - ROOM_GAP_EMA) * float(self._s_gapq_ms) + ROOM_GAP_EMA * gap
                self._s_gapsq += 1
            self._s_done_t = None
            self._s_done_q = False
        self._hold_end(now, released=False)

    def _hold_part_counted_by_record(self, ex: Any) -> bool:
        """formhp-paket-s-follow-1104 K1 (review S v3 repro H): a hold whose hand-back record did real work is RE-STAMPED, not dropped; the need then
        closes that record INTERRUPTED (``handback_reuse``) and ``_fold_handback`` counts the lend part -- the kept hold must not count a second one.
        With ``ex``: the last closed record is an INTERRUPTED one not folded yet (an open record counts nothing: a small-rest need closes none).
        Without ``ex`` (a caller that has none): this hold re-stamped a record."""
        if ex is not None:
            # review S follow F (Nachtrag 3, repro I): an OPEN record is no count -- handback_reuse (the INTERRUPTED close) runs only on a long
            # need (target >= ROOM_MIN_ROWS); on a small-rest need the record stays open and nobody else counts the part
            lh = getattr(ex, "last_handback", None)
            return bool(isinstance(lh, dict) and lh.get("interrupted") and id(lh) != self._hb_seen)
        return bool(getattr(self, "_s_hold_rec", False))

    @staticmethod
    def _hold_discard_handback(ex: Any) -> None:
        """formhp-paket-s-1103 review F1 (Paket-S review repro A/B): ``handback_tick`` opens a FORMHP-ROOM-HANDBACK record (handback_start +
        handback_mark_end) BEFORE it asks ``room()``; a hold gives nothing back, so the record stayed open with t_end = the hold's start and the
        aged release closed it with ms = hold + hand-back -- ``_fold_handback`` priced decode_cold x the hold into ``room_cost_ms`` and the window
        grew without bound (1988 -> 11992 ms after 30 releases). A record without any work yet (no row back, no fill, nothing lent back) is
        dropped silently here; one that already worked keeps it and is re-stamped (t0 now, t_end open), so only the real give-back is timed."""
        hb = getattr(ex, "_handback", None)
        if not isinstance(hb, dict):
            return
        # review S v2 F1a (repro E): rows count only at a fill's landing -- a record whose shrink already ran or whose fill was issued (not landed)
        # did real give-back work; it is only re-stamped, never dropped
        idle = (int(hb.get("rows", 0) or 0) == 0 and int(hb.get("fills", 0) or 0) == 0 and int(hb.get("lent_back", 0) or 0) == 0
                and float(hb.get("shrink_ms", 0.0) or 0.0) == 0.0 and float(hb.get("arena_mib", 0.0) or 0.0) == 0.0
                and hb.get("t_back") is None and hb.get("t_issue") is None and getattr(ex, "_fill_job", None) is None)
        if idle:
            ex._handback = None
            ROOM_HOLD["hb_dropped"] = int(ROOM_HOLD.get("hb_dropped", 0)) + 1
        else:
            import time as _tt

            hb["t0"], hb["t_end"] = _tt.monotonic(), None
            ROOM_HOLD["hb_restamped"] = int(ROOM_HOLD.get("hb_restamped", 0)) + 1
            return True  # formhp-paket-s-follow-1104 K1: re-stamped (its INTERRUPTED close counts the lend part)
        return False

    def _hold_long_queued(self, long_queued: Optional[bool]) -> bool:
        """formhp-roundside-B1-1105: remember for ``_hold_beside`` whether another long prefill is queued at this decision. Always True."""
        self._room_long_queued = bool(long_queued)
        return True

    def _hold_end(self, now: float, released: bool) -> None:
        self._s_hold_rec = False  # formhp-paket-s-follow-1104 K1: the next hold starts without a re-stamped record
        if self._s_hold_t0 is None:
            return
        ms = max(0.0, (float(now) - float(self._s_hold_t0)) * 1000.0)
        ROOM_HOLD["hold_ms"] = float(ROOM_HOLD["hold_ms"]) + ms
        if released:
            ROOM_HOLD["released"] = int(ROOM_HOLD["released"]) + 1
        self._s_hold_t0 = None
        try:
            from flliper.srt import feature_effect_lines as _fel

            _fel.room_hold_end(ms, decode_cold_frac(), released, float(self.room_cost_ms or 0.0))
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    def _hold_beside(self, now: float, held: int, want: int, ex: Any, long_queued: Optional[bool] = None) -> bool:
        """formhp-paket-s-1103 S1: hold the lent room beside decoding seats? True while (a) the switch is on, (b) the re-lend cost, the decode's cold
        share and >= ROOM_GAP_MIN_SAMPLES gaps are MEASURED, (c) the measured gap EMA is below the break-even window ``hold_window_ms`` and (d) this
        hold has not outlived that window. Else the give-back runs as before (and a running hold is accounted). Host arithmetic only (us, counted)."""
        import time as _tt

        t0 = _tt.perf_counter()
        if long_queued is None:  # formhp-roundside-B1-1105: room() leaves it on the instance (the signature stays the one callers patch)
            long_queued = bool(getattr(self, "_room_long_queued", False))
        try:
            if self._s_done_t is None:
                self._s_done_t = float(now)  # the gap to the next room need starts with the first prefill-done decision
                self._s_done_q = bool(long_queued)
            # formhp-roundside-B1-1105 HYSTERESIS: with a long request queued the gap that decides is the queued gaps' own EMA (measured, >= the
            # minimum samples); without enough of them the mixed EMA as before. FLLIPER_FORMHP_ROOM_HOLD_QUEUED_GAP=0 = the mixed EMA always.
            gap_ms = self._s_gap_ms
            gap_src = "mixed"
            if (long_queued and room_hold_queued_gap_on() and self._s_gapsq >= ROOM_GAP_MIN_SAMPLES and self._s_gapq_ms is not None):
                gap_ms, gap_src = self._s_gapq_ms, "queued"
            win = None
            # review S F3: a stale re-lend cost decides nothing (as room_balance) -- holding suppresses closed lends, so it ages exactly then
            stale = self._cost_t is not None and float(self.clock()) - float(self._cost_t) > ROOM_COST_TTL_S
            # formhp-pbmin-1104 (230bl "HOLD BLOCKED ... give back 1859 -> 0 MiB, reason=decode cold share not measured"): measure instead
            # of block -- while the classes are short of DECODE_COLD_MIN_ROUNDS the window is priced with the seed ROOM_DECODE_COLD_FRAC (named "seed");
            # a hold is exactly what fills the "lent" class with decode rounds
            if (room_hold_beside_on() and (room_hold_seed_on() or decode_cold_measured()) and self._s_gaps >= ROOM_GAP_MIN_SAMPLES
                    and self._s_gap_ms is not None and not stale):
                win = hold_window_ms(self.room_cost_ms, decode_cold_frac())
            held_for = (float(now) - float(self._s_done_t)) * 1000.0
            hold = bool(win is not None and gap_ms is not None and float(gap_ms) < win and held_for < win)
            if gap_src == "queued":
                ROOM_HOLD["queued_decides"] = int(ROOM_HOLD.get("queued_decides", 0)) + 1
                if hold and not (self._s_gap_ms is not None and float(self._s_gap_ms) < win):
                    ROOM_HOLD["queued_holds"] = int(ROOM_HOLD.get("queued_holds", 0)) + 1  # a hold only the queued gap gives
            if hold:
                if self._s_hold_t0 is None:
                    self._s_hold_t0 = float(now)
                    ROOM_HOLD["holds"] = int(ROOM_HOLD["holds"]) + 1
                    # review S F6: held - want with want = 0 before the keep arithmetic -- an UPPER bound of the rows a give-back would hand FILL
                    ROOM_HOLD["kept_mib"] = float(ROOM_HOLD["kept_mib"]) + max(0, int(held) - int(want)) / MIB
                    try:
                        from flliper.srt import feature_effect_lines as _fel

                        _fel.room_hold_start(max(0, int(held) - int(want)))
                    except Exception:  # noqa: BLE001 -- an instrument
                        pass
                if now - float(ROOM_HOLD["said_t"]) >= 10.0:
                    ROOM_HOLD["said_t"] = float(now)
                    try:  # review S F7: driver-free on the line (mem_get_info, no sync), a near-OOM during a hold is attributable
                        import torch as _tch

                        _free_mib = int(_driver_free(_tch)[0]) // MIB if _tch.cuda.is_available() else -1
                    except Exception:  # noqa: BLE001
                        _free_mib = -1
                    logger.info("FORMHP-CHUNK-ROOM HOLD ON beside decoding seats: keep %d MiB (would give back to %d; free=%d MiB) -- gap EMA %.0f ms ("
                                + gap_src + ", queued holds " + str(int(ROOM_HOLD.get("queued_holds", 0))) + ") < break-even "
                                "%.0f ms = re-lend %.0f ms / decode cold share %.2f (%s), held %.0f ms; holds=%d released=%d hand-back records dropped=%d "
                                "re-stamped=%d decide %.1f us "
                                "(formhp-paket-s-1103, FLLIPER_FORMHP_ROOM_HOLD_BESIDE=0 = give back after every prefill); slots/layer=%d",
                                held // MIB, want // MIB, _free_mib, float(gap_ms), win, float(self.room_cost_ms or 0.0), decode_cold_frac(),
                                "measured" if decode_cold_measured() else "seed until measured, formhp-pbmin-1104", held_for,
                                int(ROOM_HOLD["holds"]), int(ROOM_HOLD["released"]), int(ROOM_HOLD.get("hb_dropped", 0)),
                                int(ROOM_HOLD.get("hb_restamped", 0)), float(ROOM_HOLD["decide_us"]) / max(1, int(ROOM_HOLD["decides"])), int(ex.k))
            else:
                if self._s_hold_t0 is not None:
                    self._hold_end(now, released=True)
                try:  # formhp-growlane-batch-1107: a hold decision that went to "give back" (counted per prefill batch, room-batch FE)
                    from flliper.srt import formhp_lend_victims as _lvb

                    if int(getattr(self, "_room_rem_now", 0) or 0) > 0:  # only INSIDE a batch (rows remain): at its end the give-back is the plan
                        _lvb.batch_note("blocked")
                except Exception:  # noqa: BLE001 -- an instrument
                    pass
                if now - float(ROOM_HOLD["said_t"]) >= 10.0:
                    ROOM_HOLD["said_t"] = float(now)
                    reason = ("switch off" if not room_hold_beside_on()
                              else "decode cold share not measured (FLLIPER_FORMHP_ROOM_HOLD_SEED=0)" if not (room_hold_seed_on() or decode_cold_measured())
                              else f"{self._s_gaps} gap(s) measured (< {ROOM_GAP_MIN_SAMPLES})" if self._s_gaps < ROOM_GAP_MIN_SAMPLES
                              else f"re-lend cost stale (> {ROOM_COST_TTL_S:.0f} s)" if stale
                              else "re-lend cost not measured" if win is None
                              else f"gap EMA {float(gap_ms):.0f} ms ({gap_src}) or held {held_for:.0f} ms >= break-even {win:.0f} ms (decode cold share "
                                   f"{decode_cold_frac():.2f} {'measured' if decode_cold_measured() else 'seed'})")
                    logger.info("FORMHP-CHUNK-ROOM HOLD BLOCKED beside decoding seats: give back %d -> %d MiB, reason=%s (formhp-paket-s-1103)",
                                held // MIB, want // MIB, reason)
            return hold
        finally:
            ROOM_HOLD["decide_us"] = float(ROOM_HOLD["decide_us"]) + (_tt.perf_counter() - t0) * 1e6
            ROOM_HOLD["decides"] = int(ROOM_HOLD["decides"]) + 1

    # -- formhp-passhold-1106: the small passes' room stays held over consecutive passes ----------------------------------------------------
    def _ph_pass(self, now: float, held: int) -> None:
        """``room()`` entered for a prefill pass (rest > 0): the gap since the last prefill-done decision is measured (the cadence the idle bound
        reads) and the pass is booked against a running hold."""
        t = self._ph_idle_t0
        if t is not None:
            self._ph_gaps.append(max(0.0, (float(now) - float(t)) * 1000.0))
            del self._ph_gaps[:-PASSHOLD_GAPS_KEEP]
            self._ph_idle_t0 = None
        self._ph_grew_pass = False
        self._ph_pass_held = bool(self._ph_t0 is not None and int(held) > 0)
        self._ph_blocked = False

    def _ph_note_small_lend(self, nbytes: int) -> None:
        """A grow for a pass below ROOM_MIN_ROWS landed with ``nbytes`` held: what a hold of this room keeps (the recent small passes' own size)."""
        self._ph_small.append(int(nbytes))
        del self._ph_small[:-PASSHOLD_SMALL_KEEP]

    def _ph_end(self, now: float, reason: str) -> None:
        """A running pass hold ends: ``reason`` is the named release (counted)."""
        if self._ph_t0 is None:
            return
        ROOM_PASSHOLD["hold_ms"] = float(ROOM_PASSHOLD["hold_ms"]) + max(0.0, (float(now) - float(self._ph_t0)) * 1000.0)
        rel = ROOM_PASSHOLD["released"]
        rel[reason] = int(rel.get(reason, 0)) + 1
        self._ph_t0 = None
        PASSHOLD_ON["on"] = False
        if reason in ("decode-cost", "near-oom", "kv-stage"):
            self._ph_blocked = True
        self._ph_say(now, force=True, note=f"RELEASED reason={reason}")

    def _ph_gap_median(self) -> Optional[float]:
        g = sorted(self._ph_gaps)
        return g[len(g) // 2] if len(g) >= ROOM_GAP_MIN_SAMPLES else None

    def _ph_say(self, now: float, force: bool = False, note: str = "", held: int = 0, keep: int = 0) -> None:
        """The standing FORMHP-ROOM-PASSHOLD line (every PASSHOLD_LINE_S seconds while decisions run, and at every release): counters, not a verdict."""
        if not force and float(now) - float(self._ph_line_t) < PASSHOLD_LINE_S:
            return
        self._ph_line_t = float(now)
        st = ROOM_PASSHOLD
        med = self._ph_gap_median()
        un_n = int(st.get("passes_unheld", 0))
        logger.info("FORMHP-ROOM-PASSHOLD %s active=%d held=%d MiB keep=%d MiB holds=%d kept_decisions=%d passes_served=%d (no grow, no hand-back) "
                    "passes_regrow=%d (grew inside a hold: %.0f ms) passes_unheld=%d (grow %.1f ms/pass on the scheduler thread) released=%s "
                    "partial_give_back=%.0f MiB hold_s=%.1f gap_median_ms=%s bound_ms=%s small_lend_mib=%s decide_us=%.1f declined_cost=%d probe_err=%d "
                    "decode_cost: cold/round held=%s(n=%d) lent=%s free=%s, door_wait ms/round held=%s lent=%s free=%s, extra_cold_frac=%s trade gain=%s ms price=%s ms "
                    "(formhp-passhold-1106, the rule A: the small passes' room stays lent over consecutive passes beside decoding seats; "
                    "back only when the decode needs the space: kv-stage / near-oom / no-passes / decode-cost / decode-idle / other:<cause> / switch-off / no-cadence / not-measured / nothing-to-keep; starts only with both sides measured; FLLIPER_FORMHP_ROOM_PASSHOLD=0 = off)",
                    note or "STATE", int(self._ph_t0 is not None), int(held) // MIB, int(keep) // MIB, int(st["holds"]), int(st["kept_decisions"]),
                    int(st["passes_served"]), int(st["passes_regrow"]), float(st["grow_ms_regrow"]), un_n,
                    float(st.get("grow_ms_unheld", 0.0)) / max(1, un_n), dict(st["released"]), float(st["partial_mib"]),
                    float(st["hold_ms"]) / 1000.0, "-" if med is None else f"{med:.0f}", "-" if med is None else f"{PASSHOLD_GAP_MULT * med:.0f}",
                    max(self._ph_small) // MIB if self._ph_small else "-", float(st["decide_us"]) / max(1, int(st["decides"])), int(st.get("declined_cost", 0)),
                    int(st.get("probe_err", 0)), *self._ph_cost_fields(now))

    @staticmethod
    def _ph_measured() -> Tuple[bool, str]:
        """Both sides of the hold's trade measured (no assumption in favour of holding): the decode's cold lookups with the room lent / not lent
        (DECODE_COLD_MIN_ROUNDS rounds each) and the grow ms of passes WITHOUT a hold (>= ROOM_GAP_MIN_SAMPLES passes)."""
        lent, free = DECODE_COLD["lent"], DECODE_COLD["free"]
        if lent[1] < DECODE_COLD_MIN_ROUNDS or free[1] < DECODE_COLD_MIN_ROUNDS or free[0] <= 0:
            return False, f"decode cold not measured (lent n={int(lent[1])}, free n={int(free[1])} < {DECODE_COLD_MIN_ROUNDS})"
        n = int(ROOM_PASSHOLD.get("passes_unheld", 0))
        if n < ROOM_GAP_MIN_SAMPLES:
            return False, f"grow ms per pass not measured ({n} unheld passes < {ROOM_GAP_MIN_SAMPLES})"
        return True, ""

    @staticmethod
    def _ph_cold_frac() -> Tuple[float, str]:
        """The decode's extra cold share beside a held room: measured on the rounds of THIS hold ("held" class against "free") once it has
        DECODE_COLD_MIN_ROUNDS rounds, else the lent / free measurement (``decode_cold_frac``)."""
        held, free = DECODE_COLD["held"], DECODE_COLD["free"]
        if held[1] >= DECODE_COLD_MIN_ROUNDS and free[1] >= DECODE_COLD_MIN_ROUNDS and free[0] > 0:
            return max(DECODE_COLD_FRAC_MIN, min(DECODE_COLD_FRAC_MAX, held[0] / free[0] - 1.0)), "held"
        return decode_cold_frac(), "lent"

    def _ph_trade(self, now: float) -> Tuple[float, float, float, str]:
        """``(gain_ms, price_ms, cold_frac, src)`` of the running hold: gain = passes served since it began x the measured grow ms per pass without a
        hold (scheduler-thread ms not paid); price = the decode's measured extra cold share x the time held (the decode_balance model: the cold share
        is the share of decode time lost)."""
        un_n = max(1, int(ROOM_PASSHOLD.get("passes_unheld", 0)))
        grow_mean = float(ROOM_PASSHOLD.get("grow_ms_unheld", 0.0)) / un_n
        served = int(ROOM_PASSHOLD["passes_served"]) - int(self._ph_served0)
        frac, src = self._ph_cold_frac()
        held_ms = 0.0 if self._ph_t0 is None else max(0.0, (float(now) - float(self._ph_t0)) * 1000.0)
        # the pass the current gap is waiting for accrues its gain pro rata over the median gap (a hold is not judged a loss before its next pass could come)
        med = self._ph_gap_median()
        since = 0.0 if (self._ph_idle_t0 is None or med is None or med <= 0) else min(1.0, max(0.0, (float(now) - float(self._ph_idle_t0)) * 1000.0) / med)
        return (served + since) * grow_mean, frac * held_ms, frac, src

    def _ph_cost_fields(self, now: float) -> Tuple[Any, ...]:
        """The decode-cost part of the standing line: cold lookups and door wait per decode round held / lent / free, the extra cold share in force and the
        trade of the running hold (or the last declined one)."""
        def cold(c: str) -> str:
            v = DECODE_COLD[c]
            return f"{v[0]:.0f}" if v[1] else "-"

        def door(c: str) -> str:
            v = DECODE_DOOR[c]
            return f"{v[0]:.2f}" if v[1] else "-"

        tr = None
        if self._ph_t0 is not None:
            tr = self._ph_trade(now)
        elif self._ph_last_trade is not None:
            tr = self._ph_last_trade
        frac = f"{tr[2]:.3f}({tr[3]})" if tr else "-"
        return (cold("held"), int(DECODE_COLD["held"][1]), cold("lent"), cold("free"), door("held"), door("lent"), door("free"), frac,
                f"{tr[0]:.0f}" if tr else "-", f"{tr[1]:.0f}" if tr else "-")

    def _pass_hold(self, now: float, held: int, want: int, ex: Any) -> Tuple[bool, int]:
        """formhp-passhold-1106: the give-back after a prefill-done decision beside decoding seats -- ``(hold_all, keep_bytes)``. ``hold_all``: the whole
        room stays (no give-back, no later re-lend). ``keep_bytes`` > ``want`` with hold_all False: only the surplus above what the recent small passes
        lent goes back (the caller raises ``want`` to it). Releases (``(False, 0)``, counted by reason): ``no-passes`` (no pass for longer than
        PASSHOLD_GAP_MULT x the median gap measured between prefill-done decisions and the next pass: the passes are no longer consecutive),
        ``kv-stage`` (a KV grow was refused while the room was lent: the decode needs those slots), ``near-oom`` (driver free VRAM under the near-OOM
        line + the user reserve). Host arithmetic, microseconds, counted."""
        import time as _tt

        t0 = _tt.perf_counter()
        try:
            if not room_passhold_on():
                self._ph_end(now, "switch-off")
                return False, 0
            if self._ph_idle_t0 is None:
                self._ph_idle_t0 = float(now)
            if self._ph_blocked:
                return False, 0
            med = self._ph_gap_median()
            if med is None or not self._ph_small:
                self._ph_end(now, "no-cadence")
                return False, 0
            ok_m, why_m = self._ph_measured()
            if not ok_m:
                self._ph_end(now, "not-measured")
                self._ph_nm = why_m
                return False, 0
            held_for = (float(now) - float(self._ph_idle_t0)) * 1000.0
            counters = getattr(ex, "counters", None) or {}
            kv_n = int(counters.get("kv_blocked_by_room", 0))
            if not self._ph_kv_init:
                # review s51-s54 M4: the counter is cumulative over the boot -- a refusal that came BEFORE the first hold is no need of the decode beside THIS
                # hold; the baseline is the count at the first look (the first hold used to be lost at once as "kv-stage" in a boot with history)
                self._ph_kv_init, self._ph_kv_seen = True, kv_n
            reason = None
            if held_for > PASSHOLD_GAP_MULT * med:
                reason = "no-passes"
            elif kv_n > int(self._ph_kv_seen):
                reason = "kv-stage"
                self._ph_kv_seen = kv_n
            elif float(now) - float(self._ph_probe_t) >= PASSHOLD_PROBE_S:
                self._ph_probe_t = float(now)
                try:
                    import torch as _tch

                    if _tch.cuda.is_available():
                        free = int(_driver_free(_tch)[0])
                        if free < (NEAR_OOM_MIB * MIB + user_reserve_bytes()):
                            reason = "near-oom"
                except Exception as _pe:  # noqa: BLE001 -- unreadable: no release for it, but never silently (review s51-s54 L1)
                    self._ph_probe_err += 1
                    ROOM_PASSHOLD["probe_err"] = int(ROOM_PASSHOLD.get("probe_err", 0)) + 1
                    if self._ph_probe_err == 1:
                        logger.warning("FORMHP-ROOM-PASSHOLD the near-OOM probe could not read the driver (%s: %s) -- the hold has no near-OOM release while it fails "
                                       "(counted: probe_err in the standing line)", type(_pe).__name__, _pe)
            if reason is None and self._ph_t0 is not None:
                g_ms, p_ms, _fr, _sr = self._ph_trade(now)
                if p_ms > g_ms:
                    reason = "decode-cost"   # the decode's measured extra cold time over the hold exceeds the grow ms the passes saved (served + expected)
            if reason is not None:
                self._ph_end(now, reason)
                return False, 0
            keep = min(int(held), max(self._ph_small))
            if keep <= int(want):
                self._ph_end(now, "nothing-to-keep")
                return False, 0
            if self._ph_t0 is None:
                # the start asks the measured trade for ONE gap: the decode's extra cold time over a median gap against the grow ms one served pass saves
                frac0, _src0 = self._ph_cold_frac()
                un_n0 = max(1, int(ROOM_PASSHOLD.get("passes_unheld", 0)))
                gain0 = float(ROOM_PASSHOLD.get("grow_ms_unheld", 0.0)) / un_n0
                if frac0 * med > gain0:
                    ROOM_PASSHOLD["declined_cost"] = int(ROOM_PASSHOLD.get("declined_cost", 0)) + 1
                    self._ph_last_trade = (gain0, frac0 * med, frac0, _src0)
                    self._ph_say(now, held=held, keep=keep, note="HOLD DECLINED (decode cost)")
                    return False, 0
                self._ph_t0 = float(now)
                self._ph_served0 = int(ROOM_PASSHOLD["passes_served"])
                PASSHOLD_ON["on"] = True
                ROOM_PASSHOLD["holds"] = int(ROOM_PASSHOLD["holds"]) + 1
                ROOM_PASSHOLD["kept_mib"] = float(ROOM_PASSHOLD["kept_mib"]) + keep / MIB
                self._ph_say(now, force=True, note="HOLD ON", held=held, keep=keep)
            else:
                self._ph_say(now, held=held, keep=keep)
            ROOM_PASSHOLD["kept_decisions"] = int(ROOM_PASSHOLD["kept_decisions"]) + 1
            if keep < int(held):
                ROOM_PASSHOLD["partial_mib"] = float(ROOM_PASSHOLD["partial_mib"]) + (int(held) - keep) / MIB
                return False, keep
            return True, keep
        finally:
            ROOM_PASSHOLD["decide_us"] = float(ROOM_PASSHOLD["decide_us"]) + (_tt.perf_counter() - t0) * 1e6
            ROOM_PASSHOLD["decides"] = int(ROOM_PASSHOLD["decides"]) + 1

    def passhold_pass_done(self, rows: int, grow_ms: float) -> None:
        """The scheduler hook after a prefill pass's room decision (``formhp_scheduler_hooks``): a pass that ran inside a hold and grew nothing was
        SERVED (its room cost the scheduler thread 0 ms), one that grew inside a hold is counted apart, a pass without a hold gives the unheld
        baseline (grow ms per pass on the scheduler thread). FEATURE-EFFECT room-passhold: that grow ms per small pass, Soll <= 5."""
        st = ROOM_PASSHOLD
        grew = bool(getattr(self, "last_room_grow", False)) or float(grow_ms) > 0.0
        if getattr(self, "_ph_pass_held", False):
            if grew:
                st["passes_regrow"] = int(st["passes_regrow"]) + 1
                st["grow_ms_regrow"] = float(st["grow_ms_regrow"]) + float(grow_ms)
            else:
                st["passes_served"] = int(st["passes_served"]) + 1
        else:
            st["passes_unheld"] = int(st.get("passes_unheld", 0)) + 1
            st["grow_ms_unheld"] = float(st.get("grow_ms_unheld", 0.0)) + float(grow_ms)
        self._ph_pass_held = False
        if int(rows) < ROOM_MIN_ROWS:
            try:
                from flliper.srt import feature_effect as _fe

                _fe.register("room-passhold", "grow_ms_per_small_pass_on_scheduler_thread", 5.0, 0.0,
                             cost="the room the small passes lent stays held beside the decode (its measured cold share is the price)",
                             physics_src="a held room needs no grow: 0 ms")
                _fe.observe("room-passhold", float(grow_ms))
            except Exception:  # noqa: BLE001 -- an instrument
                pass
        self._ph_say(self.clock())

    @_room_batch_close
    def room(self, rows_fit: int, remaining: int, decoding: bool = False, *, decode_live: Optional[bool] = None,
             long_queued: Optional[bool] = None, pass_width: Optional[int] = None, long_rest: Optional[int] = None,
             haus_keep_bytes: Optional[int] = None, first_rem: Optional[int] = None) -> None:
        """Ask the host expert slots for the bytes a chunk of min(cap, remaining) rows lacks; give them back once no long
        prefill is left. Never a refusal of the prefill: on any failure the chunk simply stays at what fits (named).

        formhp-kvdb2-1026 (formb69: the room took 124->91 slots/layer for a prefill and the KV deadband
        held it 34 s -> door_wait 48 ms, cold 7248/round for the decoding requests):
        * ``decoding`` (another request decodes now): the room is 0 -- a running decode never loses 5090 experts because
          another request prefills; that prefill takes the smaller chunk that fits instead (planner instruction 26.10.,
          not the rule; the scheduler passes decoding=False since formhp-int2-1027 -- 64-row chunks cost ~100x prefill);
        * the room is never larger than the MEASURED transient of the chunk it is for: once this boot measured a chunk
          (``sample``), a surplus of >= ROOM_MIN_STEP_MIB is given back at once;
        * the give-back is never held by the KV stage's deadband (that one is for the KV stage only).

        formhp-handback-1027 (experts and the chunk room never run at the same time, each is released for
        the other): ``decode_live`` (a request decodes now or right after this pass) and ``long_queued`` (ANOTHER long prefill
        waits) are the scheduler's facts. Given (not None): the room lingers ONLY when nothing decodes and another long prefill is
        queued; the last long chunk's surplus goes back BEFORE that chunk runs (the hand-back starts with the last chunk); the
        give-back keeps only the near-OOM line + the decode's own cache (``handback_keep_bytes``) -- no permanent residue. None
        (unit tests of the earlier behaviour): the time-based linger as before."""
        try:
            from flliper.srt import formhp_kv_elastic as KE

            ex = KE.installed()
        except Exception:  # noqa: BLE001
            return
        self.last_room_grow = False
        self.last_room_cap = None
        self._deadband_rows = None   # B11 (s4-restbefunde): the width the household priced the lend at (set below); None = the target as before
        if int(remaining) > 0:
            self._s4a_cut = None   # review-vramboss-s4-1109 B3: a pass's room decision (the hand-back tick's room(cap, 0) keeps the last pass's cut)
        if ex is None:
            return
        try:  # formhp-lendack-1108 ROOM-WANT: the previous refusal's hold on the cascade's long-ack records ends with this decision
            from flliper.srt import formhp_lendack as _lendack

            _lendack.next_decision(getattr(ex, "lendack_drv", None))
        except Exception:  # noqa: BLE001 -- the lapse bound frees the cascade anyway
            pass
        self._fold_handback(ex)  # formhp-roomflap-1028: a closed hand-back prices the lend it ends
        # formhp-pfsmall-1028: the room is for the WHOLE rest (page-CEILED; formb138 a 9720-row rest was priced as a
        # 9664-row chunk + a 56-row tail -> "saves 1 chunk(s) < 2", three 3.2k chunks each paying ~1.1 s of cold streaming)
        target = min(self.cap, -(-int(remaining) // self.page) * self.page)
        held = int(getattr(ex, "transient", 0) or 0)
        pend_note = ""   # formhp-vramnext-1111 F: named by the give branch; empty on every other path
        if int(remaining) <= 0 and held <= 0:
            ZERO_ROW["skips"] += 1   # formhp-outofrun-1108: a 0-row chunk with nothing lent -- nothing to lend (counted; the call runs on as before)
        now = self.clock()
        if not decoding and int(remaining) > 0:
            self._ph_pass(now, held)  # formhp-passhold-1106: a prefill pass: the gap since the last prefill-done decision, the pass against a hold
        if not decoding and target >= ROOM_MIN_ROWS:
            self._room_need_t = now  # long prefill work is (still) pending: the room is held for it (and lingers after it)
            _arena_regrow("prefill")
            if hasattr(ex, "handback_reuse") and (held > 0 or getattr(ex, "_handback", None) is not None):
                ex.handback_reuse()  # formhp-roomstand-1028: a hand-back opened by an earlier last chunk ends: the room is in use
        cause = "prefill"
        # formhp-chunk64-1029: a small rest that does not fit is priced like a long one (deadband / balance below)
        small = (not decoding and 0 < target < ROOM_MIN_ROWS and int(rows_fit) < target and room_small_rest_on()
                 and self.room_worth(saved_chunks(remaining, rows_fit, target, self.page)))
        # formhp-roomkeep-1103 (review delta review (A)): a caller that says ``decoding`` gets the blanket give-back as before. The
        # production callers pass decoding=False and the decode facts through ``decode_live`` -- beside a decode the room is then
        # sized like any prefill's and a GROW passes the measured DECODE BALANCE below; a held room goes back through
        # handback_tick -> room(cap, 0, decode_live=True) -> prefill-done. No second decode rule (the roomholdwin "decode-priced"
        # branch only ran in tests and is gone).
        if not decoding and (target >= ROOM_MIN_ROWS or small):
            self._hold_note_need(now, ex)  # formhp-paket-s-1103: a room need ends a gap (measured) and a running hold
        dnote = ""
        # formhp-widenfit-1103 v5 (review A2): a fresh width beyond the WIDEN ratchet (formhp_pfpool.widen_floor: > 2 x the widest
        # measured fresh pass) is priced unaffordable -- the room priced its lack at the full target (16384) as ~2^60, want = cap and it
        # lent the ceiling (85 % of the arena on the first long prompt) for a width the price refuses; the deadband / saves compared
        # against that target too. The room is priced at min(target, the ratchet's widest width); the over-lend trim and the
        # prefill-done / small-rest gates keep the full target.
        full_target = target
        if not decoding and (target >= ROOM_MIN_ROWS or small):
            target = self._room_ratchet_target(target, remaining)
        # formhp-vramhaus-1108: the household decides the room and its return (None = switch off: the old deciders below decide as before)
        _hh = _haus() if not decoding else None
        # formhp-paket-p-1104 LONG-REST ROOM (module block above ``decode_balance``): a long uncached rest that does not fit gets the room of its
        # widest priced chunk at once and keeps it over the whole prefill. ``long_rest`` = the scheduler's uncached sum (chunked rest + the seatable,
        # ungated queue), else ``remaining``. A running episode continues on every need (no per-pass re-decision); it ends at prefill-done.
        _p_t0 = __import__("time").perf_counter()
        p_live = longrest_active() and int(LONGREST_EP.get("owner", 0)) == id(self)
        if p_live and int(held) <= 0:
            # review P-F1: the room was emptied outside room() (SHRINK-DROP / owed close / kv-elastic reclaim) -- the episode is over; the begin test
            # below decides afresh (minimum rest 6144), never a continuation that lifts the gates for a short rest
            _longrest_end(now, "room emptied elsewhere")
            p_live = False
        p = False
        if _hh is not None and not decoding and haus_keep_bytes is None:
            # review-vramboss-1109 R1: never at the F3 trim -- its room(cap, 0) is no prefill-done (the episode STANDS, only the surplus goes back); with
            # done = 0 rows < ROOM_MIN_ROWS it ended the PF2b stage episode at every trim and the next pass booked every stage card again
            _pf2b_haus_episode(max(int(remaining), int(long_rest or 0)), done=full_target < ROOM_MIN_ROWS)
        if longrest_on() and _hh is None and not decoding and full_target >= ROOM_MIN_ROWS:
            if p_live:
                p = True
            else:
                rest_all = max(int(remaining), int(long_rest or 0))
                p = (rest_all >= longrest_min_rows() and int(rows_fit) < min(int(self.cap), rest_all)
                     and saved_chunks(int(remaining), int(rows_fit), int(target), self.page) >= max(1, room_min_saved_chunks()))
        # formhp-pf2b-hostroom-1122 (52c): the room's one RESHAPE at the start of a layer-bound PF2b episode (None outside one / unmeasured / done) -- see the branch below
        _pf2b_want = (_pf2b_room_reshape(int(held))
                      if (_hh is not None and not decoding and haus_keep_bytes is None and int(held) > 0 and full_target >= ROOM_MIN_ROWS) else None)
        if haus_keep_bytes is not None and _hh is not None:
            # formhp-vramboss-1109 F3: the Hauptverteiler trims an episode's standing room to the bytes it keeps (only the surplus above the last grant
            # goes back beside a decode batch; the grant stands for the next pass of the episode) -- the give-back path below, never a grow
            want, cause = min(int(held), max(0, int(haus_keep_bytes))), "vramhaus-surplus"
        elif decoding:
            want, cause = 0, "decode-protect"
        elif full_target < ROOM_MIN_ROWS and not small:
            want, cause = 0, "prefill-done"
        elif _pf2b_want is not None:
            # formhp-pf2b-hostroom-1122 (52c). Z1B79 (7e88bd36bd): the household decided "grant room 8732->0 (-8732)" at every second pass start of the
            # episode and the room stood at 8086-8732 MiB to its end -- "CHUNK-ROOM ... give 8430 MiB (was 8732) ... (partial: card free 3657 MiB pays 302 of 8732
            # MiB ...; return capped: pending pass needs 2423 MiB" (twice in 5 min), "ROOM-ALIAS lend held_mib=5826.0" and its "giveback ...
            # removed_mib=5826.0" only, after the prefill. The lend of the passes BEFORE the READY is 5826 MiB of held (still mapped) cells -- the
            # lowest levels of the first lend (``_alias_hold_by_level``) -- above 2906 MiB of plain unmaps of the later lends; a give-back pays the plain levels
            # first, out of the driver's free less the keep less the PENDING PASS'S PRICE -- today's price of a 5952-row chunk on the whole model (2423 MiB), not
            # the 5090 block's (988 MiB measured) --, and the block's kept pass pool lives in the held cells (the cause "prefill vramhaus" releases no pool).
            # So ONCE per episode (at most RESHAPE_TRIES decisions, each named): the room goes to the block's measured need the way a finished prefill's room goes
            # to 0 -- the kept pass pool is released first (the next block cuts its own inside what stays), nothing is kept back for the pending pass beside
            # the room that stays for it (``chunk_need`` 0 below), the cause is its own.
            want, cause = min(int(held), int(_pf2b_want)), "pf2b-episode"
            _pf2b_pool_release()
        # formhp-hostslots3-1027 (formb77b: 56 MiB left from a partial give-back made every decision 'saves-few' --
        # rows_fit (2304) was itself the chunk WITHOUT a room, so the room never grew for a 70k prompt): the room's worth is
        # the TARGET chunk it is for against the chunk without it -- the same arithmetic the grow band uses
        elif _hh is None and held > 0 and not p and self._room_saves(held, target, remaining) < room_min_saved_chunks():
            # formhp-hostslots2-1027 (formb74: 2158 MiB held for a 1280-row chunk; formb75 1392 MiB for a 1792-row
            # rest): the room is kept only while it saves the same >= 2 chunks it was taken for (the grow band, symmetric);
            # the tail of a prompt runs without it and the 5090 gets its experts back after the big chunk
            # (the give-back below still keeps what THIS pass's already decided chunk needs: partial, named)
            want, cause = 0, "saves-few"
        elif rows_fit >= target:
            if held <= 0 or self.sample is None:
                return  # it fits as it is (with whatever is held)
            if longrest_keeps(p, 0, held):  # formhp-paket-p-1104: the long-rest room stands over the whole prefill -- no measured-surplus shrink
                if p_live:
                    LONGREST_STATS["held_shrinks"] = int(LONGREST_STATS["held_shrinks"]) + 1
                _ledger_room(held)
                return
            if _hh is not None:
                # formhp-vramhaus-1108: the surplus is what the household's room target (measured need - free - pool) leaves of the room
                # formhp-roomalias-1111 (a): price and credit at the CHUNK-EVEN width the pass RUNS (the decided width above the lend
                # pool's rows_max reads as WIDEN although the pass is narrower). Switch off: the decided width as before.
                if _switch("FLLIPER_FORMHP_ROOM_EVENWIDTH"):
                    _run = min(int(target), self._haus_even_rows(int(target), first_rem))
                    _pr = self._room_price_rows(_run, remaining)
                    _g = self._haus_ask(_hh, ex, int(held), self._haus_need_bytes(_pr), _run, credit_rows=_run)
                else:
                    _g = self._haus_ask(_hh, ex, int(held), self._haus_need_bytes(int(target)), int(target))
                surplus = int(held) - int(_g.room_target_mib * MIB)
            else:
                surplus = (self._avail - plan_line_mib() * MIB) - effective_need_bytes(target, self.sample,
                                                                                    mib_per_row=self.demand_mib_per_row,
                                                                                    fit=self.demand_fit())
            if surplus < ROOM_MIN_STEP_MIB * MIB:
                if _hh is not None:
                    _ledger_room(held)  # the household's ROOM owner back to what is held (its ask named the target)
                return
            want, cause = max(0, held - int(surplus)), "measured-surplus"
        elif _hh is not None:
            # formhp-vramhaus-1108: room = measured need - free above the plan line - the held pass pool's credit (the width decision's own,
            # review-vramhaus-s1-1108 B1), in whole slots, at most the Basalt ceiling (``room_ceiling_bytes``) -- no LONGREST ceiling lend, no priced lend cap
            # formhp-vramboss-s4-1109 S4a: a pass must fit on EVERY card -- the host card is priced for min(target, the narrowest peer's width), not for
            # a width ``decide`` cuts to the peer's anyway (the Hauptverteiler's verdict; None = the target as before)
            _wp = self._haus_width(int(target), int(remaining), int(rows_fit), int(held))
            _wrows = int(_wp.w) if _wp is not None else int(target)
            # formhp-roomneed-1110 (7xc4e 184343: every follow-up chunk asked "need=16290 rows=16384" while the pass ran 5568-9984 rows; room 6738 -> 9243 -> 11749 beside a
            # need of ~6200, slots/layer 123 -> 35-45, recovery 1-3 min; the kept pool (PFPOOL 2872 MiB) counted only ~307 MiB because kept_credit() of a width above the lend's widest
            # is the WIDEN credit): the room is priced for the width the pass can really RUN -- the wish width cut to what the room ceiling can pay -- not for the wish.
            _rrows = self._haus_run_rows(int(_wrows), ex, int(held), int(rows_fit), _hh)
            # formhp-roomalias-1111 (a): the even width caps the priced run width too -- the pass runs narrower than the ceiling lets
            if _switch("FLLIPER_FORMHP_ROOM_EVENWIDTH"):
                _rrows = min(int(_rrows), self._haus_even_rows(int(_rrows), first_rem))
            self._deadband_rows = int(_rrows)
            _prows_s4a = self._room_price_rows(_wrows, remaining)
            _prows = self._room_price_rows(_rrows, remaining)
            _g = self._haus_ask(_hh, ex, int(held), self._haus_need_bytes(_prows) + self._room_drift_bytes(_rrows, remaining), int(_rrows),
                                credit_rows=int(_rrows), rows_fit=int(rows_fit))   # formhp-roomneed-1110: the kept pool's credit is looked up for the width the pass RUNS (the tail-slack page of the price is no WIDEN)
            want = max(0, int(_g.room_target_mib * MIB))
            _s4a = _wp is not None and _wp.binding is not None and _wrows < int(target)
            self._s4a_cut = (int(_wrows), int(target)) if _s4a else None   # review-vramboss-s4-1109 B3: the decide's look whether the cut narrowed the pass
            if _s4a and want < int(held):
                # review-vramboss-s4-1109 B2: S4a caps a LEND at the peer's width; it never SHRINKS a room the episode already holds (the peer's width moves
                # with its free / trimmable MiB from pass to pass -- a give-back at a narrow peer + a re-lend at the next wider one is the per-pass churn the
                # episode rule removed). The room keeps at most what the target's own price would have kept (the target's tail shrink stays as before).
                try:
                    _full = self._room_price_rows(int(target), remaining)
                    _extra = max(0, self._haus_need_raw(_full) + self._room_drift_bytes(int(target), remaining)
                                 - self._haus_need_raw(_prows_s4a) - self._room_drift_bytes(_wrows, remaining))   # (S4a's own width, not the run-width cut of formhp-roomneed-1110)
                    _kept = min(int(held), int(want) + int(_extra))
                    if _kept > want:
                        want = _kept
                        from flliper.srt import formhp_vram_haus as _vhk

                        _vhk.BOSS._count("width_held_kept")
                except Exception as _e:  # noqa: BLE001 -- named; the S4a target stands
                    _named_swallow("S4a held room", _e, "the S4a room target")
            try:  # the pdconc cap (Basalt kLendCapDecoding beside a concurrent decode read) stays a structural limit
                from flliper.srt import formhp_pdconc as _pdc

                _pcap = _pdc.room_cap_bytes(ex, decode_live, int(remaining), int(held))
                if _pcap is not None and want > max(int(held), int(_pcap)):
                    want = max(int(held), int(_pcap))
                    self.room_pdconc_caps = int(getattr(self, "room_pdconc_caps", 0) or 0) + 1
            except Exception as _e:  # noqa: BLE001 -- named, the household's target stands
                logger.warning("FORMHP-CHUNK-ROOM pdconc cap failed: %s: %s", type(_e).__name__, _e)
            if int(held) > want > int(held) - ROOM_MIN_STEP_MIB * MIB:
                want = int(held)  # a surplus below one step stays (no per-pass shrink / re-grow churn; the pass end returns it)
            self.last_room_cap = (int(room_ceiling_bytes(ex)), f"vramhaus: room = measured need - free - pool ({_g.reason})")
            cause = "prefill vramhaus"
            if small:
                cause = "prefill-small vramhaus"
        else:
            lack = (effective_need_bytes(self._room_price_rows(target, remaining), self.sample,
                                         mib_per_row=self.demand_mib_per_row, fit=self.demand_fit())
                    - (self._avail - plan_line_mib() * MIB)) + self._room_drift_bytes(target, remaining)
            _p_cont = p and p_live  # formhp-paket-p-1104: a standing long-rest room asks neither the narrow price nor the pdconc cap again
            cap = 0 if _p_cont else self.room_cap_bytes(ex, int(held), int(target), int(remaining))
            # formhp-pdconc-1029 (Basalt generate.cpp:4962 kLendCapDecoding, 8935-8946): while seats decode beside a read longer
            # than kReadAlone the room GROWS to at most 1216 lent expert-layer rows (an existing loan is kept)
            _pcap = None
            if not _p_cont:
                try:
                    from flliper.srt import formhp_pdconc as _pdc

                    _pcap = _pdc.room_cap_bytes(ex, decode_live, int(remaining), int(held))
                except Exception as _e:  # noqa: BLE001 -- the cap is a limit, its failure is named and leaves the old cap
                    _pcap = None
                    logger.warning("FORMHP-CHUNK-ROOM pdconc cap failed: %s: %s", type(_e).__name__, _e)
            if p:
                # formhp-paket-p-1104: the long-rest room is bounded by Basalt's plan_lend ceiling alone (room_ceiling_bytes: 85 % of the arena,
                # 8 slots per layer kept) -- not by the narrow price, not by kLendCapDecoding (the decode keeps its deadline turns, its cold share
                # is measured as the price). The lack itself is the priced chunk's (WIDEN ratchet target): the room never exceeds the chunk's need.
                ceil_b = int(room_ceiling_bytes(ex))
                if _p_cont:
                    cap = ceil_b
                cap_np = int(cap) if _pcap is None else min(int(cap), int(_pcap))
                if _pcap is not None and int(_pcap) < ceil_b and held + max(0, int(lack)) > int(_pcap):
                    LONGREST_STATS["pdconc_bypassed"] = int(LONGREST_STATS["pdconc_bypassed"]) + 1
                cap = ceil_b
                _floor_cut = False
                if decode_live:  # §83 FORMHP-ROOM-FLOOR: beside decoding seats the lend stops where the measured decode price outweighs the prefill gain
                    _fl = self._room_floor_cap(ex, int(held), int(target), max(int(remaining), int(long_rest or 0)), ceil_b)
                    if _fl is not None:
                        cap = min(cap, max(int(held), int(_fl)))
                        _floor_cut = cap < ceil_b
                # review longrest-leihgrenze F5 / F4: the byte ceiling (85 % of the arena) knows nothing of the CPU rows -- in 230dx's episode it was never reachable
                # (CPU tier 341 of 353 rows used). Once a grow of THIS episode was refused and a ladder landed lower, that reached level is the ceiling for the rest of
                # the episode: the lend stops asking above what the rows allow (the refusal storm and the floor pressure lose their fuel); the width is unchanged
                _reached = int(LONGREST_EP.get("reached", 0) or 0)
                if _reached > 0:
                    cap = min(cap, max(int(held), _reached))
                want = longrest_want(int(held), int(lack), int(cap))
                self.last_room_cap = (cap, ("longrest: decode-price floor (formhp-room-floor §83)" if _floor_cut else "longrest: Basalt plan_lend ceiling")
                                      + ("" if _p_cont else f" (old gates {cap_np // MIB} MiB)") + ", formhp-paket-p-1104")
                if not p_live:
                    w_base = self._rows_for_extra(max(0, min(cap_np, held + max(0, int(lack))) - held), int(target))
                    w_p = self._rows_for_extra(max(0, int(want) - held), int(target))
                    _longrest_begin(now, max(int(remaining), int(long_rest or 0)), int(rows_fit), int(held), int(w_base), int(w_p), cap_np, ceil_b,
                                    owner=id(self))
                    p_live = True
                cause = "prefill longrest"
            else:
                if _pcap is not None and _pcap < cap:
                    cap = int(_pcap)
                    self.room_pdconc_caps = int(getattr(self, "room_pdconc_caps", 0) or 0) + 1
                want = min(cap, held + max(0, int(lack)))
            if small:
                cause = "prefill-small"
        if p_live and not p:
            # formhp-paket-p-1104: no long need any more (prefill-done, a small tail, decode-protect, switch off) -- the episode ends and the normal
            # hand-back below returns the room, the fill the experts
            _longrest_end(now, cause)
            p_live = False
        if longrest_keeps(p, int(want), int(held)):  # formhp-paket-p-1104: no shrink inside a long-rest episode (the room stands until prefill-done)
            LONGREST_STATS["held_shrinks"] = int(LONGREST_STATS["held_shrinks"]) + 1
            _ledger_room(held)
            return
        if p:
            LONGREST_STATS["decide_us"] = float(LONGREST_STATS["decide_us"]) + (__import__("time").perf_counter() - _p_t0) * 1e6
            LONGREST_STATS["decides"] = int(LONGREST_STATS["decides"]) + 1
        _pcb = getattr(self, "pipeline_cap_bytes", None)
        if _pcb is not None and want > held:
            # formhp-pf2-1107 PF2a (3): a pipelined prefill takes a FIXED room (~2 GiB) -- the micro-batches of the wavefront carry the rest, nothing is leased
            _capped = max(int(held), min(int(want), int(_pcb)))
            if _capped < int(want):
                self.pipeline_capped = int(getattr(self, "pipeline_capped", 0) or 0) + 1
                cause = f"{cause}; PF2 fixed room {int(_pcb) // MIB} MiB (the lease would have asked {int(want) // MIB} MiB)"
                want = _capped
        if want == held:
            if _hh is not None:
                _ledger_room(held)
            return
        topup = 0
        _pf2b_lack = False
        if want > held and int(held) > 0 and _hh is not None and haus_keep_bytes is None:
            # formhp-pf2b-nowiden-1125 (232) / (232c): in a READY PF2b episode the room is not grown for a width no stage pass runs -- it stays
            # while the block fits the card as it stands, and grows by the block's physical lack (whole slots) when it does not
            try:
                _slot_b = int(ex.arena.mapped(1))
            except Exception:  # noqa: BLE001 -- no arena geometry: the lack to the byte
                _slot_b = 0
            _pt = _pf2b_room_target(_hh, int(held), int(want), int(ex.k), _slot_b)
            if _pt is not None and int(_pt) <= int(held):
                _ledger_room(held)  # the household's ROOM owner back to what is held (its ask named the target)
                return
            if _pt is not None:
                want, cause, _pf2b_lack = int(_pt), "pf2b-episode block lack", True
        if want > held and not _pf2b_lack:
            # formhp-kvdb-1026 DEADBAND: a short need is not grown for (formb66: a room taken and given back per prefill)
            # B11 (s4-restbefunde-1109): the chunks a lend SAVES are those of the width it is priced for (S4a: min(target, the narrowest peer's width)), not of the target a peer cuts anyway
            sv = saved_chunks(remaining, rows_fit, int(self._deadband_rows) if self._deadband_rows else target, self.page)
            # formhp-basaltpf-1029 ROOM TOP-UP: a room already lent keeps its width -- past the deadband and the full-lend balance
            topup = self._room_topup(held, want, rows_fit, target, remaining)
            if topup > 0:
                sv = max(sv, topup)
                cause = (f"prefill top-up +{(want - held) // MIB} MiB (saves {topup} chunk(s), a tail <= {even_tiny_rows()} "
                         "rows counted as none; a lent room keeps its width: no 2-chunk deadband, no full-lend balance)")
            _worth = topup > 0 or self.room_worth(sv, self._lend_conv_ms(ex, int(want) - int(held)))
            if not _worth and p:
                LONGREST_STATS["deadband_bypassed"] = int(LONGREST_STATS["deadband_bypassed"]) + 1  # formhp-paket-p-1104: a standing room tops up
            elif not _worth:
                said = (held, f"deadband: saves {sv} chunk(s)")
                _wb = int(self._deadband_rows) if self._deadband_rows else target
                if _wb != target and self.room_worth(saved_chunks(remaining, rows_fit, target, self.page)):
                    # B11 (delta review): a pass ONLY the S4a-priced width refuses (the target's own saving would have grown the room) -- counted, named below
                    try:
                        from flliper.srt import formhp_vram_haus as _vhb

                        _vhb.BOSS._count("deadband_b11_refused")
                    except Exception:  # noqa: BLE001 -- an instrument
                        pass
                if self._room_said != said:
                    self._room_said = said
                    logger.info("FORMHP-CHUNK-ROOM host expert slots stay at %d MiB for a %d-row chunk, priced at %d rows (fits %d, remaining "
                                "%d); pre-room fit, the room widens the pass: saves %d chunk(s) < %d (deadband%s); slots/layer=%d", held // MIB, target, _wb, rows_fit,
                                remaining, sv, room_min_saved_chunks(), self._worth_note(sv), int(ex.k))
                if _hh is not None:
                    _ledger_room(held)  # the household's ROOM owner back to what is held (its ask named the target)
                return
            # formhp-roomflap-1028 MEASURED BALANCE: the saved chunks' fixed prefill ms must exceed the measured lend cost
            # formhp-basaltpf-1029 ROOM TOP-UP: a top-up of a lent room skips the full-lend balance
            # formhp-roomkeep-1103 (review delta review (C)): no width gain on the savings side -- the narrow width's ms per row
            # (the removed width_gain_ms) already carried its share of the chunk's fixed part, which ``saves x fixed`` counts: the sum counted
            # it twice and the balance refused nothing any more (more lends, against the churn goal; roomflap_1028 red)
            bal = self.room_balance(sv) if topup <= 0 and _hh is None else None  # formhp-vramhaus-1108: no lend price in the household
            if bal is not None:
                # formhp-lendcopy2-1030: + this lend's predicted conversions on top of the measured flip cost (0 without the copy)
                bal = (bal[0], bal[1] + self._lend_conv_ms(ex, int(want) - int(held)), bal[2], bal[3], bal[4], bal[5])
            if bal is not None and bal[0] <= bal[1] and p:
                # formhp-paket-p-1104: the one-shot balance prices saved chunks at the all-pass line's fixed part; the long-rest room is paid once
                # per prefill and judged on the measured pass rate (FEATURE-EFFECT prefill-room-longrest) -- counted, not refused
                LONGREST_STATS["balance_bypassed"] = int(LONGREST_STATS["balance_bypassed"]) + 1
            elif bal is not None and bal[0] <= bal[1]:
                self.room_balance_refusals += 1
                said = (held, f"balance: saves {sv}")
                if self._room_said != said:
                    self._room_said = said
                    logger.info("FORMHP-CHUNK-ROOM host expert slots stay at %d MiB for a %d-row chunk (fits %d, remaining "
                                "%d); pre-room fit, the room widens the pass: saves %d chunk(s) x %.0f ms fixed = %.0f ms <= lend cost %.0f ms = one-shot %.0f ms "
                                "(measured: grow + hand-back shrink/fill + %.0f %% of the hand-back window) + hold %.0f ms "
                                "(%d miss-held rounds x %.0f ms, round %s); refusals=%d); slots/layer=%d",
                                held // MIB, target, rows_fit, remaining, sv, bal[2], bal[0], bal[1], bal[3],
                                100.0 * decode_cold_frac(), bal[1] - bal[3], bal[4], bal[5], self.hold_round_note(),
                                self.room_balance_refusals, int(ex.k))
                return
            # formhp-roomstand-1028 DECODE BALANCE: while other requests decode, the room takes their 5090 experts for the
            # whole lend -- lent only when the saved fixed prefill ms exceed the decode's extra cold share over the lend
            dbal = decode_balance(sv, target, remaining) if decode_live and _hh is None else None
            if dbal is not None and dbal[0] <= dbal[1] and p:
                # formhp-paket-p-1104: the decode's extra cold share is the long-rest room's PRICE, measured over the episode (LONGREST END line,
                # FEATURE-EFFECT), never its gate -- the decode keeps its Basalt deadline turns
                LONGREST_STATS["decode_balance_bypassed"] = int(LONGREST_STATS["decode_balance_bypassed"]) + 1
                LONGREST_EP["dbal_ms"] = (float(dbal[0]), float(dbal[1]))
            elif dbal is not None and dbal[0] <= dbal[1]:
                self.room_decode_refusals += 1
                said = (held, f"decode-balance: saves {sv}")
                if self._room_said != said:
                    self._room_said = said
                    logger.info("FORMHP-CHUNK-ROOM host expert slots stay at %d MiB for a %d-row chunk (fits %d, remaining "
                                "%d); pre-room fit, the room widens the pass: a decode runs -- saves %d chunk(s) = %.0f ms <= its extra cold share %.0f %% over the "
                                "lend = %.0f ms (refusals=%d, %s); slots/layer=%d", held // MIB, target, rows_fit, remaining,
                                sv, dbal[0], 100.0 * decode_cold_frac(), dbal[1], self.room_decode_refusals,
                                decode_cold_text(), int(ex.k))
                return
        import time as _t

        linger = room_linger_s()
        # a surplus over a FULL-cap chunk (measured, or a room that no longer saves chunks there) is a real over-lend and is
        # trimmed at once, and the explicit decode-protect never waits; a tail's surplus is held (the next long prompt needs it)
        over_lend = (cause in ("measured-surplus", "saves-few") and full_target >= self.cap) or cause == "decode-protect"
        explicit = decode_live is not None or long_queued is not None
        may_linger = (bool(long_queued) and not bool(decode_live)) if explicit else True
        # formhp-paket-s-follow-1104 K2 (review S v3): an OWED rest (the card could not pay it back: ``room_owed``) is never held -- holding it would
        # pause the stepped repayment, and its rounds would count as "free" (room_in_use False) and water the measured cold base
        # formhp-vramhaus-1108: no Paket-S hold / Pass-Hold in the household -- the return at the pass end is the household's (handback_tick)
        _hold_gate = (_hh is None and explicit and want < held and not over_lend and cause == "prefill-done" and bool(decode_live)
                      and not bool(getattr(ex, "room_owed", False)) and self._hold_long_queued(long_queued))
        self._room_rem_now = int(remaining)  # formhp-growlane-batch-1107: rows still to prefill at THIS decision (a blocked hold with rows left = inside a batch)
        _hold_it = bool(_hold_gate and self._hold_beside(now, held, want, ex))
        if _hold_gate and not _hold_it:
            # formhp-passhold-1106 (the rule A): the break-even said give back -- the small passes' room stays anyway until the decode needs the space
            _ph_all, _ph_keep = self._pass_hold(now, held, want, ex)
            if _ph_all:
                _hold_it = True
            elif _ph_keep > want:
                want = int(_ph_keep)  # only the surplus above the small passes' own lend goes back
        if _hold_it:
            # formhp-paket-s-1103 S1 (230bd bisect: 726 grows = 60 s on this thread, fill 22.6 GiB/min, 6380 demotions/min; the
            # linger above never ran beside a decode): the room stays lent while the measured break-even says holding is cheaper than giving back
            # and lending again -- no give-back, so no fill of these rows and no re-lend at the next turn
            self._s_hold_rec = bool(self._hold_discard_handback(ex)) or bool(getattr(self, "_s_hold_rec", False))  # review S F1 (+ K1 flag)
            _ledger_room(held)
            return
        if int(remaining) <= 0 and want > held:
            # formhp-outofrun-1108: a 0-row chunk never lends (230v7m: the 586 "0-row chunk" lines are the give-back's room(cap, 0), 0 grows); a guard, counted
            ZERO_ROW["grow_refused"] += 1
            want = held
        if want < held and self._ph_t0 is not None and not (_hold_gate and want > 0):
            self._ph_end(now, "decode-idle" if not bool(decode_live) else f"other:{cause}")  # formhp-passhold-1106: any other give-back ends it, named
        if want < held and self._s_hold_t0 is not None:
            # review S F2: a hold that ends through any other give-back (decode ended, decode-protect, saves-few, measured surplus) is accounted here
            self._hold_end(now, released=True)
        last_trim = False
        if explicit and want < held and cause in ("measured-surplus", "saves-few") and not long_queued:
            # formhp-handback-1027: no other long prefill is queued, so this pass's chunk is the last long one -- what it does
            # not need goes back NOW, before it runs (the hand-back starts with the last chunk); the rest right after it
            over_lend = last_trim = True
        self.last_chunk_trim = last_trim
        if (_hh is None and want < held and not over_lend and may_linger and linger > 0 and self._room_need_t is not None
                and now - self._room_need_t < linger):
            # formhp-roomhold-1027 (formb82, log lines 10146/10346: "give 0 MiB (was 1899|2308) for a 0-row
            # chunk ... cause=prefill-done", FILL refilled 1056/728+520 experts, the next queued long prompt then needed a
            # 1.1-1.9 s grow -- or was refused and ran 512-row chunks for 20 s): the room stays while prefill work came within
            # the linger; then it goes back (the idle path asks every round) and FILL may refill
            _ledger_room(held)
            said = (held, "linger")
            if self._room_said != said:
                self._room_said = said
                logger.info("FORMHP-CHUNK-ROOM host expert slots keep %d MiB for %.1f s after the last long prefill (would give "
                            "back to %d MiB, cause=%s); slots/layer=%d", held // MIB, linger - (now - self._room_need_t),
                            want // MIB, cause, int(ex.k))
            return
        if (want < held and _t.monotonic() < self._room_retry_t
                and not (self._room_wait_held is not None and held > self._room_wait_held)):
            # a failed give-back waits ROOM_RETRY_S (formb46: it failed on every decision while the cache held the bytes); a
            # residue that paid no row waits ROOM_WAIT_RETRY_S -- formhp-roomflap-1028: but not a room grown since that wait
            # (its lent rows are new; formb143 the old wait held them through 24 decode rounds)
            return
        if want < held and release_beside_side():
            # formhp-paket-p-1104 EVENT-ORDERED RELEASE: a side forward is in flight -- no row of the room goes back under it (deferred, counted)
            LONGREST_STATS["release_deferred"] = int(LONGREST_STATS.get("release_deferred", 0)) + 1
            _ledger_room(held)
            said = (held, "release-deferred")
            if self._room_said != said:
                self._room_said = said
                logger.info("FORMHP-CHUNK-ROOM give-back %d -> %d MiB deferred: a forward runs on the side thread (its stream may still use the pool / "
                            "the lent rows; event-ordered release, deferred=%d, formhp-paket-p-1104); cause=%s; slots/layer=%d", held // MIB,
                            want // MIB, int(LONGREST_STATS["release_deferred"]), cause, int(ex.k))
            return
        why = "ok"
        owed_rest = False
        # formhp-nearoom-1102: the bytes the room really HOLDS after this call (the ledger books these, never the asked amount): ``want``
        # once ``set_transient`` landed (or a partial grow did), else the unchanged ``held`` -- a REFUSED grow lent nothing. 230t:
        # every "give 9803 MiB (was 0) ... -> ElasticRefused" was booked as a held lend of 9803 MiB, so the ledger's
        # booked dropped by ~9 GiB (room is subtracted from the entries) and its NEAR-OOM / UNBOOKED lines read "+10267 MiB" that
        # were never lent; the true unbooked delta was +852..+1056 MiB.
        landed = True
        asked0 = int(want)  # formhp-lendrows-1102: what this decision asked for (the effect line's lent / asked)
        try:
            _latched = False
            _pool_released_here = False  # hf7a-1112: the latched give-back already ran pfpool.release (no second call below)
            if want < held:
                # formhp-roomalias-1111 B1 (review 1112 on A1): while the alias latch stands ONLY the map-back is skipped --
                # phase 1 still runs EXACTLY like before the A1 commit: the pfpool release of the lend's kept pools, the prefill
                # ring / stage drops and the cache trim (side post to the HANDBACK-SIDE ensemble / inline empty_cache). The trim
                # is what MOVES the epoch: a returned pool block bumps fhpr_frees and clears the latch by itself -- no timer,
                # no poll. Skipping phase 1 here too (A1's first form) stuck the held pool in the decode: the epoch never moved,
                # the room stayed lent. Counted once per decision.
                _latched = _alias_return_blocked(ex)
                if not _latched and self.__dict__.get("_latch_stat"):
                    _latch_episode_close(self._latch_stat)  # the latch is open again: the episode's one line
                    self._latch_stat = None
                if _latched:
                    EMPTY_CACHE_STATS["alias_busy_skips"] = EMPTY_CACHE_STATS.get("alias_busy_skips", 0) + 1
                    _lst = self.__dict__.get("_latch_stat")
                    if _lst is None or _lst.get("ep") != _alias_epoch():
                        _latch_episode_close(_lst)
                        _lst = self._latch_stat = {"ep": _alias_epoch(), "dec": 0, "p1": 0, "skip": 0, "inpass": 0}
                    _lst["dec"] += 1
                    # formhp-roomalias-hf7a-1112 (condition 1 on 13ba92e349/30dbb78cb5): phase 1 (pool release, ring / stage drops, cache
                    # trim post) runs AT MOST ONCE per latch epoch -- the epoch is the EVENT that moves it (a returned pool block, the fence's
                    # wake, a holder free); a second decision inside the same epoch would repeat the trim every round (a regular re-check,
                    # forbidden). The first decision of an epoch runs phase 1 and remembers the epoch.
                    # Gate KEY = (epoch, cause releases the pool): a phase 1 of another cause (vramhaus-surplus / saves-few /
                    # measured-surplus: no pfpool.release) must not eat the prefill-done / decode-protect phase 1 of the SAME epoch --
                    # only that one frees the kept pool, whose fhpr_free moves the epoch (review hf7a-1112: otherwise the epoch never
                    # moved and the room stayed lent). The real release moves the epoch itself: at most twice per epoch.
                    _ep = _alias_epoch()
                    _key = (_ep, cause in _PFREL_CAUSES)
                    _seen = getattr(self, "_latch_p1_seen", None)
                    if not isinstance(_seen, tuple) or _seen[0] != _ep:
                        _seen = (_ep, frozenset())
                    if _key in _seen[1]:
                        EMPTY_CACHE_STATS["alias_latch_p1_skips"] = EMPTY_CACHE_STATS.get("alias_latch_p1_skips", 0) + 1
                        _lst["skip"] += 1
                        if alias_latch_partial_on() and self.__dict__.get("_latch_partial_key") != _key and hasattr(ex, "set_transient"):
                            # formhp-latchpartial-1118 (after a prefill with vision; P2B45 66275b9434: the 12192-MiB room
                            # of the 11056-row pass stood beside a pure decode -- FORMHP-ROOM-ALIAS-LATCH epoch=42 decisions=4298 phase1_runs=1
                            # same_epoch_skips=4297 and NO map-up was asked in those 5 min, so the partial give-back (ArenaRows.alias_free_level,
                            # FLLIPER_FORMHP_ALIAS_PARTIAL) never ran; the first ask gave 6 of 7 owed rows back at once). ONE map-up ask per
                            # (latch epoch, cause class) -- no second pool release, no side trim: its quiesce refuses on the latch and the partial branch maps back
                            # the rows no live pool block holds, the rest stays owed for the pool-side event. Event-driven: once per epoch, no clock.
                            self._latch_partial_key = _key
                            EMPTY_CACHE_STATS["alias_latch_partial_tries"] = EMPTY_CACHE_STATS.get("alias_latch_partial_tries", 0) + 1
                            try:
                                ex.set_transient(int(want))
                                EMPTY_CACHE_STATS["alias_latch_partial_maps"] = EMPTY_CACHE_STATS.get("alias_latch_partial_maps", 0) + 1
                                held = int(getattr(ex, "transient", held) or 0)
                            except Exception:  # noqa: BLE001 -- KE.ElasticRefused (nothing free yet): the rest waits for the pool-side event as before
                                pass
                        _ledger_room(held)
                        return
                    _key_done = True
                    if cause in _PFREL_CAUSES:
                        # review hf7a-1112 (2nd BLOCK, side path): the pool release must NOT depend on the side / inline branches below
                        # (an open post -> pending(), a fresh result -> the take() branch: neither releases). The first releasing phase 1 of
                        # the epoch releases the kept pools HERE, straight before that logic; the key counts only when the release really
                        # ran -- not while a pass is in flight (pfpool.release answers 0 then, without an event).
                        _key_done = _latch_pool_release(cause)
                    if _key_done:
                        _pool_released_here = cause in _PFREL_CAUSES
                        self._latch_p1_seen = (_ep, _seen[1] | {_key})
                        _lst["p1"] += 1
                    else:  # a pass is in flight: the release key stays unspent, phase 1 repeats until the pass ends -- counted, named
                        EMPTY_CACHE_STATS["alias_latch_p1_in_pass"] = EMPTY_CACHE_STATS.get("alias_latch_p1_in_pass", 0) + 1
                        _lst["inpass"] += 1
                # formb46: mapping the arena rows back failed (tms_set_spans rc=2) -- the torch cache still held the
                # bytes the chunk transient had used; hand them back to the driver first
                import torch

                on_card = bool(torch.cuda.is_available())
                rows_next = min(int(rows_fit), int(remaining)) if int(remaining) > 0 else 0
                # formhp-lendpeak-1028 (formb146 c56301739: "give 3436 MiB (was 3907) for a 64-row chunk (fits 7552,
                # remaining 2) ... card free 2035 MiB pays 471", then "#969 EXTENT ... (9617a4cb, 2 rows), (6a53397a, 7488 rows)"
                # and torch OOM 88 MiB with 7 MiB free in the eager forward): the pass's width was decided WITH the room held,
                # and the adder fills that width with any request it admits -- 6a53397a was gated out of ``remaining`` (lifetime
                # refusals) and admitted in this same pass. A give-back inside the pass keeps the decided width's own price
                # free (the chunk fit's effective need, the price the width was decided against), not the chunked rest's.
                if pass_width is not None and int(pass_width) > rows_next:
                    rows_next = int(pass_width)
                # formhp-overbook-1107 (230v7d 36c5913ee, "give 52 MiB (was 6470) for a 0-row chunk (fits 16384, remaining 0)" and
                # "give 288 (was 2719) ..." issued by handback_pre_run RIGHT BEFORE the extend batch launched that the room was lent for): a give-back
                # step taken with the built batch in hand keeps that pass's own price free too, the same ``chunk_need`` a decided width gets above
                # (the budget is free - keep + credit - chunk_need). Before: rows_next = 0 -> chunk_need 0 -> the card was mapped back to ``keep``
                # (1024 MiB), the pass then took 650-2300 MiB from what was left (NEAR-OOM 291-345 MiB free, then torch OOM 44 MiB with 1 MiB free).
                if _switch("FLLIPER_FORMHP_GIVEBACK_PASS_NEED"):
                    if int(self._launch_rows) > 0:
                        # the batch is in hand: its rows are the pass (review H2: the pending decision does not count beside it)
                        rows_next = max(rows_next, int(self._launch_rows))
                    else:
                        # a caller without a batch in hand (handback_serve at the RUN boundary, the round tick, the side thread's result): the width decided in
                        # this scheduler iteration whose pass has not launched is the pass about to run
                        rows_next = max(rows_next, self._pending_decision_rows())
                chunk_need = (effective_need_bytes(rows_next, self.sample, mib_per_row=self.demand_mib_per_row,
                                                   fit=self.demand_fit()) if rows_next > 0 else 0)
                if cause == "pf2b-episode":
                    chunk_need = 0   # formhp-pf2b-hostroom-1122 (52c): the pending pass is the 5090's block, and the room that STAYS (``want``) is its memory
                # formhp-swapfast-1027: what the give-back leaves free -- the corridor floor / the swap staging's booked room
                # above its hard line, plus the decode cache the empty_cache below hands the driver (give_back_keep_bytes)
                gc0 = _host_general_cache() if on_card else None
                # formhp-handback-1027: with the scheduler's facts the room's give-back keeps only the near-OOM line + the
                # decode's own cache (handback_keep_bytes); the corridor / staging plan line stays for the legacy callers
                _keep_fn = handback_keep_bytes if explicit else give_back_keep_bytes
                keep, keep_line, keep_regrow = _keep_fn(gc0) if on_card else (NEAR_OOM_MIB * MIB, 0, 0)
                keep_plan = int(keep)
                # formhp-ackroom-1028 OWED STEP: no prefill wants the room -- the rest is owed back, not a lend in use
                owed_gb = bool(explicit and on_card and want == 0
                               and cause in ("prefill-done", "decode-protect", "saves-few"))
                if explicit and on_card:
                    # formhp-roomflap2-1028: before the empty_cache, the cache it will not return is the last measured residue
                    keep = self.lend_keep_bytes(keep, int(self._cache_resid))
                if explicit and (want == 0 or last_trim) and hasattr(ex, "handback_start"):
                    ex.handback_start("last-chunk" if last_trim else cause)
                # formhp-pleconv-1028 (Paket-G review): the async fill's batch transient is NOT kept free here -- a kept 84 MiB
                # leaves one more arena granule lent for good once the fill stream holds its pool (the formb98/99 residue class);
                # the fill sizes its batch to the driver-free VRAM above the near-OOM line itself (``_fill_batch_fit``) and
                # FORMHP-CHUNK-FIT books it for a chunk that runs beside it (``fill_transient_bytes``)
                if on_card and hasattr(ex, "give_back_fit") and not _latched:
                    # formhp-swapfast-1027: no device sync + empty_cache when not even the cache it would return pays a row
                    # (a residue that waits for the card asks every ROOM_WAIT_RETRY_S; vramfill-1027 formb86/88)
                    # formhp-alloccache-1028 (formb139: 2112-2246 MiB owed, "pays 68 of 2246"): only the cache above the
                    # residue the last empty_cache could not return counts, plus that residue's measured credit -- an owed room
                    # no longer syncs the device beside the decode every ROOM_WAIT_RETRY_S for nothing
                    est = (int(_driver_free(torch)[0]) + max(0, int(gc0 or 0) - int(self._cache_resid))
                           + int(self._cache_credit)
                           + (_prefill_stage_bytes() if cause in _PFREL_CAUSES else 0)  # formhp-holder2-1029
                           + (_kept_release_bytes(int(self._cache_resid)) if cause in _PFREL_CAUSES else 0))
                    # formhp-roomalias-1111 B5: while the arena's hand-back latch is BUSY, the held cells' already-mapped return
                    # must not make the cheap estimate believe the whole give-back fits -- shorten it once here by that return
                    # (behaves like today's sum); the ladder below reads the adjusted figure, no re-check per step.
                    est = _alias_est_adjust(est, ex)
                    b_est, _deep = self._giveback_budget(est, keep, keep_plan, int(self._cache_resid), 0, chunk_need, owed_gb)
                    if ex.give_back_fit(want, b_est) >= held:
                        EMPTY_CACHE_STATS["skipped"] += 1
                        self._gb_keep = (int(est) - max(0, int(b_est)), "est")  # §26: the keep this decision held (REGROW line)
                        self._room_wait(held, target, rows_fit, remaining, est, keep, keep_line, keep_regrow, chunk_need,
                                        cause, ex, want=want, pass_only=self._pays_without(ex, want, held, est, keep, keep_plan,
                                                                                int(self._cache_resid), 0, chunk_need,
                                                                                owed_gb))
                        return
                credit = 0
                ec_text = ""
                if on_card:
                    _hb_t0 = _t.perf_counter()
                    # formhp-handbackside-1105 (FORMHP-HANDBACK-SIDE, default on): phase 1 here (the prefill-done drops, the PLE stages
                    # event-ordered, one Event.record), empty_cache + the residency snapshot on the side thread, phase 2 (this block's
                    # results, then the map-back below) at a later round boundary. No side worker / switch off / three stale results: the
                    # block below on the round path as before.
                    from flliper.srt import formhp_handback_side as _hbs

                    _hb_side = _hbs.available() and hasattr(torch.cuda, "Event") and not _hbs.starved()
                    _hb_res = _hbs.take() if _hb_side else None
                    if _hb_side and _hb_res is None:
                        if not _hbs.pending():
                            _rd_p, _stg_p = 0.0, (0.0, 0)
                            _cur = torch.cuda.current_stream()
                            if cause in _PFREL_CAUSES:
                                try:  # formhp-pfpool2-1029: the lend is over -- its kept pools go to the driver with the side empty_cache
                                    from flliper.srt import formhp_pfpool as _pp

                                    if not _pool_released_here:  # hf7a-1112: the latched give-back released them above
                                        _pp.release("prefill-done")
                                except Exception:  # noqa: BLE001 -- the pools stay until the next give-back
                                    pass
                                _rd_p = drop_prefill_ring()
                                _stg_p = _drop_prefill_stages(stream=_cur)  # record_stream instead of the sync
                            _ev = torch.cuda.Event()
                            _ev.record(_cur)
                            try:
                                _dev_p, _stream_p = int(torch.cuda.current_device()), int(_cur.cuda_stream)
                            except Exception:  # noqa: BLE001
                                _dev_p, _stream_p = None, None
                            _hbs.post({"ev": _ev, "dev": _dev_p, "stream": _stream_p, "why": cause, "ring_mib": _rd_p, "stg": _stg_p,
                                       "need_resident": not (int(keep_regrow) + int(decode_verify_bytes() if explicit else 0) <= 0
                                                             and room_snapshot_fast_on())})
                        EMPTY_CACHE_STATS["side_wait"] = EMPTY_CACHE_STATS.get("side_wait", 0) + 1
                        _hbs.note_path_ms((_t.perf_counter() - _hb_t0) * 1000.0)
                        return  # the rows stay lent until the side empty_cache's result is here (a later boundary)
                    if _hb_res is not None:
                        verify = decode_verify_bytes() if explicit else 0
                        resident = _hb_res["resident"]
                        if resident is None:
                            # not measured (no eager keep part at the post): 0 -- the credit can only be lower, never above (corridor)
                            resident = 0
                            EMPTY_CACHE_STATS["snap_skipped"] += 1
                        credit = eager_keep_credit(keep_regrow, verify, resident)
                        gc1 = _hb_res["gc1"]
                        self._cache_resid = int(gc1 or 0)
                        self._cache_credit = int(credit)
                        st = EMPTY_CACHE_STATS
                        ms = float(_hb_res["sync_ms"]) + float(_hb_res["empty_ms"]) + float(_hb_res["snap_ms"])
                        st["calls"] += 1
                        st["side_calls"] = st.get("side_calls", 0) + 1
                        st["side_ms"] = st.get("side_ms", 0.0) + ms
                        st["credit_mib"] = credit / MIB
                        _hb = getattr(ex, "_handback", None)
                        if isinstance(_hb, dict):
                            _hb["snapshot_ms"] = float(_hb.get("snapshot_ms", 0.0)) + float(_hb_res["snap_ms"])
                        _rd = float(_hb_res.get("ring_mib") or 0.0)
                        _stg = _hb_res.get("stg") or (0.0, 0)
                        ec_text = ((f"; prefill ring dropped {_rd:.0f} MiB" if _rd > 0 else "")
                                   + (f"; prefill stages dropped {_stg[0]:.0f} MiB (PLE eager buffers {_stg[1]}, event-ordered)"
                                      if _stg[1] else "")
                                   + f"; empty_cache ON THE SIDE THREAD: wait {float(_hb_res['sync_ms']):.1f} + empty "
                                   f"{float(_hb_res['empty_ms']):.1f} + snapshot {float(_hb_res['snap_ms']):.1f} ms (round path "
                                   f"{(_t.perf_counter() - _hb_t0) * 1000.0:.2f} ms; side calls {int(st['side_calls'])}), general cache "
                                   f"left {int(gc1 or 0) // MIB} MiB, credit {credit // MIB} MiB of decode cache + verify from "
                                   f"{int(resident) // MIB} MiB resident free blocks")
                        _hbs.note_path_ms((_t.perf_counter() - _hb_t0) * 1000.0)
                    else:
                        if cause in _PFREL_CAUSES:
                            try:  # formhp-pfpool2-1029: the lend is over -- its kept pools go to the driver with this empty_cache
                                from flliper.srt import formhp_pfpool as _pp

                                if not _pool_released_here:  # hf7a-1112: the latched give-back released them above
                                    _pp.release("prefill-done")
                            except Exception:  # noqa: BLE001 -- the pools stay until the next give-back
                                pass
                            # formhp-arenaregrow-1029: the cold stream's deep ring (ring 675 MiB at >= 8k rows) goes with the lend
                            self._ring_mib_dropped = drop_prefill_ring()
                        _t0 = _t.perf_counter()
                        # formhp-pdconc1b-ts-1029: the current stream only (switch off: the device sync as before). empty_cache
                        # itself is NOT sync-free: its cudaFree synchronises the whole device (non-expandable segments, the Form B
                        # image; torch CUDACachingAllocator release_blocks) -- beside a forward on the prefill side thread it waits
                        # for that forward, named below
                        from flliper.srt import formhp_pdconc_tsafe as _ts

                        _ts.stream_sync()
                        if _ts.side_inflight():
                            _ts.note_device_sync_beside_side("chunk-room give-back empty_cache")
                        _t1 = _t.perf_counter()
                        _stg = (0.0, 0)
                        if cause in _PFREL_CAUSES:
                            # formhp-holder2-1029: the grow-only PLE eager buffers go with the lend (after the sync: no queued
                            # copy reads them); the next prefill allocates them again
                            _stg = _drop_prefill_stages()
                        torch.cuda.empty_cache()
                        try:  # formhp-roundside-B1-1105: the cache changed -- no earlier side sample / segment list is used after it
                            from flliper.srt import formhp_side_mem as _sm_ec

                            _sm_ec.invalidate("give-back empty_cache")
                        except Exception:  # noqa: BLE001
                            pass
                        _t2 = _t.perf_counter()
                        # formhp-alloccache-1028: what empty_cache could not return stays the eager allocations' cache -- the keep's
                        # eager parts (decode regrow + sampling verify) are served from it, not from driver-free VRAM
                        try:
                            _dev = int(torch.cuda.current_device())
                            _stream = int(torch.cuda.current_stream().cuda_stream)
                        except Exception:  # noqa: BLE001
                            _dev, _stream = None, None
                        verify = decode_verify_bytes() if explicit else 0
                        if int(keep_regrow) + int(verify) <= 0 and room_snapshot_fast_on():
                            # formhp-handbacktick-1030: no eager keep part the resident cache could serve -- credit 0 either way
                            resident = 0
                            EMPTY_CACHE_STATS["snap_skipped"] += 1
                        else:
                            resident = resident_cache_free_bytes(device=_dev, stream=_stream)
                        credit = eager_keep_credit(keep_regrow, verify, resident)
                        gc1 = _host_general_cache()
                        self._cache_resid = int(gc1 or 0)
                        self._cache_credit = int(credit)
                        _t3 = _t.perf_counter()
                        st = EMPTY_CACHE_STATS
                        ms = (_t3 - _t0) * 1000.0
                        st["calls"] += 1
                        st["sync_ms"] += (_t1 - _t0) * 1000.0
                        st["empty_ms"] += (_t2 - _t1) * 1000.0
                        st["snap_ms"] += (_t3 - _t2) * 1000.0
                        st["max_ms"] = max(st["max_ms"], ms)
                        _hb = getattr(ex, "_handback", None)
                        if isinstance(_hb, dict):  # formhp-handbacktick-1030: the open hand-back's snapshot_ms
                            _hb["snapshot_ms"] = float(_hb.get("snapshot_ms", 0.0)) + (_t3 - _t2) * 1000.0
                        st["credit_mib"] = credit / MIB
                        _rd = float(getattr(self, "_ring_mib_dropped", 0.0) or 0.0)
                        self._ring_mib_dropped = 0.0
                        ec_text = ((f"; prefill ring dropped {_rd:.0f} MiB" if _rd > 0 else "")
                                   + (f"; prefill stages dropped {_stg[0]:.0f} MiB (PLE eager buffers {_stg[1]})"
                                      if _stg[1] else "")
                                   + f"; empty_cache sync {(_t1 - _t0) * 1000.0:.1f} + empty {(_t2 - _t1) * 1000.0:.1f} + snapshot "
                                   f"{(_t3 - _t2) * 1000.0:.1f} ms (snapshot_ms={(_t3 - _t2) * 1000.0:.1f} fast="
                                   f"{int(room_snapshot_fast_on())}; calls {int(st['calls'])}, skipped {int(st['skipped'])}, max "
                                   f"{st['max_ms']:.1f} ms), general cache left {int(gc1 or 0) // MIB} MiB, credit {credit // MIB} "
                                   f"MiB of decode cache + verify from {resident // MIB} MiB resident free blocks")
                        _hbs.note_path_ms((_t.perf_counter() - _hb_t0) * 1000.0)
                if _latched:
                    # formhp-roomalias-1111 B1 (review 1112): phase 1 ran -- the lend's pools are released and the cache is
                    # trimmed; the map-back itself asks again once the epoch moved (the returned pool blocks' fhpr_free is that
                    # event, alias_return_blocked clears by itself). No budget, no fit, no shrink THIS decision.
                    _ledger_room(held)
                    said = (held, "alias-busy: pool trimmed, map-back waits for the epoch")
                    if self._room_said != said:
                        self._room_said = said
                        logger.info("FORMHP-CHUNK-ROOM host expert slots stay at %d MiB for a %d-row chunk: alias latch -- the lend's pools are released and the cache trimmed,"
                                    " the held cells map back at the next decision (cause=%s); slots/layer=%d", held // MIB, target, cause, int(ex.k))
                    return
                # formhp-absturz-1027 (formb60: free 4213 MiB, map-back 3492 MiB, cuMemCreate OOM; formb46:
                # free 1599 MiB beside a 4250 MiB cache empty_cache could not return): the rows come back only as far as the
                # driver-free VRAM pays them NOW, minus what the card keeps (formhp-swapfast-1027: ``keep``, was the near-OOM
                # line) and the next chunk's own need; the rest follows when the card has it (partial give-back, named) --
                # never a map-back the card cannot hold
                if want == 0 and cause == "prefill-done" and _hh is not None:
                    held, _kept_txt = self._leave_the_item(ex, held)
                    ec_text += _kept_txt
                free = int(torch.cuda.mem_get_info()[0]) if on_card else 1 << 62
                pend_note = ""
                pn = self._pend_price_floor() if (int(getattr(self, "_launch_rows", 0) or 0) <= 0 and cause != "pf2b-episode") else 0   # formhp-vramnext-1111 F ((52c): the episode's reshape keeps the block's room itself): the decided-not-yet-run pass keeps its price BEFORE the give-back is sized; a batch IN HAND already prices that pass (review H2 wins over the floor)
                if pn > 0:
                    if pn > int(chunk_need):
                        chunk_need = pn         # only the room ABOVE the decided pass's price goes back -- the rest follows at the next event
                        PEND_RETURN["kept_mib"] += int(pn) // MIB
                    PEND_RETURN["floored"] += 1
                    pend_note = f"; return capped: pending pass needs {int(pn) // MIB} MiB, keep measured {int(free) // MIB} MiB"
                if explicit and on_card:
                    # formhp-roomflap2-1028: after the empty_cache the cache it could not return is measured (gc1)
                    keep = self.lend_keep_bytes(keep_plan, int(gc1 or 0))
                    if keep < keep_plan:
                        self.lend_keep_lowered += 1
                        ec_text += (f"; keep lowered {keep_plan // MIB} -> {int(keep) // MIB} MiB = the pre-lend avail "
                                    f"{int(self._lend_avail0 or 0) // MIB} MiB - general cache {int(gc1 or 0) // MIB} MiB "
                                    f"(floor {self.lend_keep_floor_bytes() // MIB} MiB = swap hard line "
                                    f"{max(NEAR_OOM_MIB, _swap_hard_mib())} (near-OOM {NEAR_OOM_MIB}) + user reserve "
                                    f"{user_reserve_bytes() // MIB} + booked staging {handback_stage_bytes() // MIB} + OOM step "
                                    f"{lend_keep_oom_step_mib()} MiB; lowered {self.lend_keep_lowered}x)")
                cache_now = int(gc1 or 0) if (explicit and on_card) else 0
                budget, deep = self._giveback_budget(free, keep, keep_plan, cache_now, credit, chunk_need, owed_gb)
                fit = ex.give_back_fit(want, budget) if hasattr(ex, "give_back_fit") else want
                self._note_pass_hold(ex, bool(self._pays_without(ex, want, held, free, keep, keep_plan, cache_now, credit, chunk_need, owed_gb)))
                if fit >= held:
                    self._gb_keep = (int(free) - max(0, int(budget)), "owed-step" if deep is not None else "keep")  # §26
                    self._room_wait(held, target, rows_fit, remaining, free, keep, keep_line, keep_regrow, chunk_need,
                                    cause, ex, want=want, pass_only=self._pays_without(ex, want, held, free, keep, keep_plan,
                                                                            cache_now, credit, chunk_need, owed_gb))
                    return
                step_text = ""
                if deep is not None and hasattr(ex, "give_back_fit"):
                    fit_floor = ex.give_back_fit(want, free - int(keep) + int(credit) - int(chunk_need))
                    if fit < fit_floor:
                        # paid below the staging floor: the next step after ROOM_WAIT_RETRY_S (the fill refills these rows
                        # first; a swap job planned meanwhile finds the floor again)
                        self.owed_steps += 1
                        self.owed_step_mib += (int(fit_floor) - int(fit)) // MIB
                        self._room_retry_t = _t.monotonic() + ROOM_WAIT_RETRY_S
                        self._room_wait_held = int(fit)
                        step_text = (f"; owed step {(int(fit_floor) - int(fit)) // MIB} MiB below the staging floor "
                                     f"{int(keep) // MIB} MiB toward {int(deep) // MIB} MiB (near-OOM {NEAR_OOM_MIB} + user "
                                     f"reserve {user_reserve_bytes() // MIB} + OOM step {lend_keep_oom_step_mib()}; no swap job "
                                     f"in flight; step {ROOM_OWED_STEP_MIB} MiB per {ROOM_WAIT_RETRY_S:.0f} s; steps "
                                     f"{self.owed_steps}, {self.owed_step_mib} MiB)")
                if fit > want:
                    owed_rest = want == 0  # no prefill wants room any more: the rest is owed back, not in use
                    why = (f"ok (partial: card free {free // MIB} MiB pays {(held - fit) // MIB} of {(held - want) // MIB} "
                           f"MiB; keeps {int(keep) // MIB} = line {int(keep_line) // MIB} + decode cache "
                           f"{int(keep_regrow) // MIB} MiB" + (_keep_side_text(keep, keep_line, keep_regrow) if explicit else
                                                                f", swap staging booked {_stage_book_mib()} MiB") + ec_text
                           + step_text + ")")
                    want = fit
                elif ec_text or step_text:
                    why = "ok (" + (ec_text + step_text)[2:] + ")"
            # formhp-roomquiet-1028: a grow while no request decodes (now or right after this pass) may convert its victims on
            # the scheduler thread (kv_elastic.ahead_sync_max_room) instead of running the pass small
            ex.room_quiet = decode_live is False
            note_lane_pass(ex, int(remaining), idle=(int(want) == 0))
            # formhp-chunk64-1029: this grow's price for converting victims beyond the sync bound (kv_elastic._room_grow
            # asks it only when the copies are not ready); taken back right after, no other grow sees it
            if want > held:
                # Q1-1029 SOLL 3: the wide side is the width the (capped) want really buys, not the target; SOLL 2: the narrow
                # side is the partial room's width when kv_elastic has one ready (ready_bytes), else the bare fit
                _rem, _pg = int(remaining), int(self.page)
                _tg = max(int(rows_fit), min(int(target), self._rows_for_extra(int(want) - int(held), int(target))))
                _rf0 = int(rows_fit)

                def _price(conv: int, n_vic: int, ready_bytes: int = 0) -> Tuple[bool, str]:
                    rf = _rf0
                    if int(ready_bytes) > 0:
                        rf = max(_rf0, min(_tg, self._rows_for_extra(int(ready_bytes), _tg)))
                    return copy_wait_price(conv, rf, _rem, _tg, _pg)

                ex.room_wait = _price
                ex.room_ctx = (int(_rf0), int(_rem), int(_tg), int(_pg))  # formhp-growlane-price-1107: what the lane hold is priced against
            else:
                ex.room_wait = None
                ex.room_ctx = None
            _t_grow = _t.perf_counter()
            _rc_ok = False
            try:
                chg = ex.set_transient(want)
                _rc_ok = True
            finally:
                ex.room_wait = None
                ex.room_ctx = None
                ex.room_quiet = False  # set a few lines above for THIS ask only: a direct set_transient caller (no ask) must not see a stale True (review B1-rest)
                _room_churn("grow" if want > held else "giveback", (_t.perf_counter() - _t_grow) * 1e3, _rc_ok)
            try:  # formhp-growlane-batch-1107: room returns per prefill batch (target 1: at the batch end, before the decode), the batch ends when no rows remain
                from flliper.srt import formhp_lend_victims as _lvb

                if _rc_ok and int(want) < int(held):
                    _lvb.batch_note("return")
            except Exception:  # noqa: BLE001 -- an instrument
                pass
            if want > held and chg is not None and "layer floor" in (getattr(chg, "note", "") or ""):
                # formhp-lendrows-1102: the lend landed in full, but a layer without a CPU row kept its hosts -- named in the line
                why = f"{why} [{str(chg.note).strip()}]" if why != "ok" else f"ok [{str(chg.note).strip()}]"
            if want > held:
                try:  # formhp-pfgaps-1029 FORMHP-PFGAP: the KV-elastic grow of this pass (log only)
                    from flliper.srt import formhp_pfgap as _pfgap

                    _pfgap.span("grow", _t_grow)
                except Exception:  # noqa: BLE001 -- an instrument never breaks the room
                    pass
            # formhp-swapfast2-1027: a partial give-back's rest is OWED back (kv_elastic.room_in_use), a grow is room in use
            ex.room_owed = bool(owed_rest and want > 0)
            self._note_read(held, want, chg, remaining, decode_live)   # formhp-roomread-1102: the ops split by read (log only)
            if want > held:
                self.last_room_grow = True
                self._note_room_grow()
                self._note_lend(chg)
                self._lend_landed(p=p, topup=topup, held=held, want=want, full_target=full_target)
            else:
                if ex.room_owed:
                    _owed_alloc("owed", int(want))  # formhp-hostfill-1028: name what keeps the rest lent
                if int(want) <= 0:
                    self._lend_avail0 = None  # formhp-roomflap2-1028: repaid whole, the next lend measures afresh
                    if not ex.room_owed:
                        _owed_alloc("back", 0)  # formhp-handbacktick-1030: FORMHP-OWED-ALLOC's window check
                self._note_room_shrink(held, want, cause)
                if explicit and hasattr(ex, "handback_check"):
                    ex.handback_check()  # formhp-handback-1027: FORMHP-ROOM-HANDBACK once every lent row is back
        except Exception as exc:  # noqa: BLE001 -- KE.ElasticRefused or a busy cascade: retried next decision
            why = f"{type(exc).__name__}: {exc}"
            landed = False  # nothing changed hands: the room still holds ``held`` (a partial grow below sets it again)
            if want < held and isinstance(exc, KE.ElasticRefused) and (int(want) <= 0 or owed_rest) and ROOM_OWED_REFUSAL in str(exc):
                # formhp-exl3-1121 (place 7) -- FINDING boots X3A29 / X3A30 / X3A32 (22.11.): the give-back of the WHOLE room at the end of the warm phases
                # (FORMHP-VRAMHAUS ev=pass_end "kein Prefill wartet: alles zurück") was refused by the arena ("the map-up ... was refused (alias busy: live
                # pool blocks still sit on the held cells): the rows stay owed") and the room kept standing as a room IN USE -- ``room_in_use`` True with no
                # prefill anywhere. The decode's heat exchange leaves the 5090 out while a prefill holds a room (FORMHP-BUFSWAP xchg_nohost_room: 2735 scans in
                # the first two minutes after READY, loads_host standing still), so after every boot the 5090 took no hot expert until the next large prefill
                # happened to clear the room (X3A30: 7 min; 19 % of a session's lookups on the 5090, the 3080s binding). A partial give-back and the map
                # thread's refusal mark their rest OWED (``room_owed``: kv_elastic._shrink's partial, mapup_finish); the whole refusal did not. No prefill
                # wants this room: what stands is owed back, not in use.
                try:
                    ex.room_owed = True
                    self.owed_refused = int(getattr(self, "owed_refused", 0) or 0) + 1
                    _owed_alloc("owed", int(held))
                except Exception:  # noqa: BLE001 -- a test stub without attributes
                    pass
            if want < held and not isinstance(exc, KE.ElasticRefused):
                self._room_retry_t = _t.monotonic() + ROOM_RETRY_S  # the tms map failure (formb46); a refusal retries next
                self._room_wait_held = None  # formhp-roomflap-1028: a map failure holds every give-back for ROOM_RETRY_S
            elif "no CPU row" in why or "no host slot count" in why:
                # formb51: the whole 3.4 GB was refused because 6 experts of one layer had no CPU row -- all or nothing kept
                # the chunk at 4160 rows with 140k tokens queued. Take what the slots CAN give, halving the extra each try.
                step = (want - held) // 2
                tried: List[str] = []  # formhp-roompartial-1102: what each smaller try was refused for (named when none landed)
                while step >= ROOM_MIN_STEP_MIB * MIB:
                    _t_try, _rc_ok2 = _t.perf_counter(), False
                    try:
                        chg = ex.set_transient(held + step)
                        _rc_ok2 = True
                        ex.room_owed = False
                        why = f"ok (partial {(held + step) // MIB} MiB; full refused: {why})"
                        want = held + step
                        landed = True
                        self._note_read(held, want, chg, remaining, decode_live)
                        self.last_room_grow = True
                        self._note_room_grow()
                        self._note_lend(chg)
                        # review longrest-leihgrenze F2: the landing's bookkeeping ran only for a FULL grow -- a ladder landing (every ElasticUnpayable / no-CPU-row episode)
                        # left LONGREST lent_max, grows, room_topups, the lend's card baseline and the owed-alloc mark untouched (LONGREST END read "lent max 2082 MiB"
                        # while 11657 MiB were held)
                        self._lend_landed(p=p, topup=topup, held=held, want=want, full_target=full_target)
                        if p and LONGREST_EP.get("on"):
                            LONGREST_EP["reached"] = int(want)   # F5: the level the rows allowed after a refusal -- the episode's ceiling from now on
                            LONGREST_STATS["ceiling_reached"] = int(LONGREST_STATS.get("ceiling_reached", 0)) + 1
                        break
                    except Exception as pexc:  # noqa: BLE001 -- smaller next
                        tried.append(f"{(held + step) // MIB} MiB: {type(pexc).__name__}: {str(pexc)[:90]}")
                        step //= 2
                    finally:
                        _room_churn("grow", (_t.perf_counter() - _t_try) * 1e3, _rc_ok2)
                if not landed and tried:
                    # 230t (stage 917504, k=42, ~939 MiB of slots still lendable): 240 grows refused, not one
                    # partial landed, and the line carried only the FULL refusal -- the reason of every smaller try was swallowed
                    why = f"{why}; {len(tried)} smaller try(ies) refused too [{' | '.join(tried[-3:])}]"
        if want > held and landed:
            try:  # formhp-lendack-1108: a lend landing after ack refusals names its episode (refusals, span, boot totals)
                from flliper.srt import formhp_lendack as _lendack

                _g = _lendack.granted()
                if _g:
                    why = f"{why} [{_g}]"
            except Exception:  # noqa: BLE001 -- an instrument
                pass
        elif want <= held:
            try:  # formhp-vramnext-1111: a room decision that ended WITHOUT a refusal and WITHOUT a grant (the room stayed as it is) ends its episode here
                from flliper.srt import formhp_lendack as _lend2

                _lend2.decision_ok()
            except Exception:  # noqa: BLE001 -- an instrument
                pass
        if want > held and self.last_room_cap is not None:
            why = f"{why} (lend cap {self.last_room_cap[0] // MIB} MiB: {self.last_room_cap[1]})"
        # formhp-roomholdwin-1101: the give line names both computations -- the one-shot cost as before and the hold-window
        # cold term the new balance adds on top (0 rounds = not measured yet / switch off: nothing to name)
        hold_ms, hold_r, hold_round_ms = self.hold_cost_ms()
        if want > held and hold_r:
            one_shot = "?" if self.room_cost_ms is None else f"{float(self.room_cost_ms):.0f}"
            why = (f"{why} hold-cost {hold_ms:.0f} ms ({hold_r} miss-held rounds x {hold_round_ms:.0f} ms, round "
                   f"{self.hold_round_note()}) over the one-shot {one_shot} ms")
        why = f"{why}{pend_note} cause={cause}" + (f" ({dnote})" if dnote else "")
        # formhp-vramhaus-1108 S2: a grow that did not land names its refusal for the household's physical wait (formhp_scheduler_hooks.haus_room_wait)
        self.haus_refusal = why if (want > held and not landed) else None
        self.haus_refusal_rest = int(max(int(remaining), int(long_rest or 0)))
        if landed and int(want) < int(held):
            self._release_done_hold(int(remaining), cause)   # formhp-overbook-1109: the finished pass's priced need leaves BEFORE the room's hold shrinks
        _ledger_room(want if landed else held)
        said = (want, why)
        if self._room_said != said:
            self._room_said = said
            logger.info("FORMHP-CHUNK-ROOM host expert slots give %d MiB (was %d) for a %d-row chunk (fits %d, remaining %d); "
                        "pre-room fit, the room widens the pass -> %s; slots/layer=%d", want // MIB, held // MIB, target, rows_fit, remaining, why, int(ex.k))
            if asked0 > held:  # formhp-lendrows-1102: FEATURE-EFFECT chunk-room (one call per changed decision, never raises)
                try:
                    from flliper.srt import feature_effect_lines as _fel

                    _fel.chunk_room((asked0 - held) // MIB, ((want - held) // MIB) if landed else 0, "no CPU row" in why, int(rows_fit), decode_live)
                except Exception:  # noqa: BLE001 -- an instrument
                    pass

    def lend_keep_bytes(self, keep: int, cache_held: int) -> int:
        """formhp-roomflap2-1028: the driver-free bytes a give-back keeps -- the plan keep (``handback_keep_bytes``), but never
        more than the card had before the lend opened: the pre-lend chunk-fit ``avail`` (driver-free + general cache) less the
        general cache still held now (that part of the pre-lend state is still in the cache and needs no driver-free byte).
        Floor: the swap staging's hard line + user reserve + its booked room (near-OOM and user reserve respected always).

        formb145 bd5bc7a8a (boot_..._1028_122123.D.log): before the lend the card ran 79 slots/layer at driver-free
        515-1237 MiB (avail 1599 MiB at the decision); the give-back kept 1944 MiB driver-free ("card free 3663 MiB pays 1694 of
        3670"), so every lend left ~2 GB of rows unmapped for good -- 79 -> 60 -> 64 -> 61 -> 54 slots/layer, bs6 decode
        95.8 ms/round against 75.8 ms at 74-82 slots. The 1-GB line is a plan target, not a runtime gate: the
        room repays to the state it borrowed from; what the card physically lost meanwhile (formb145: +940 MiB allocated) stays
        owed and named."""
        # formhp-stagedyn-1106: the stage state this give-back's keep was computed under (named FORMHP-STAGE-ROOM, learning)
        _hard, _stage = self._floor_parts()
        _stage_commit(_stage, _hard)
        _owed = pf2b_dense_owed_bytes()     # (74) on top of every bound below: these bytes were OCCUPIED in the state the room borrowed from
        if self._lend_avail0 is None:
            return int(keep) + _owed
        # formhp-stageroom-1028: the floor is the swap staging's own line (SWAP_HARD_MIB above the user reserve) plus its BOOKED
        # room (``handback_stage_bytes``) -- a give-back down to near-OOM 400 + user reserve stood below the staging's hard line
        # (512 + user reserve), so after every give-back the cascade had 0 MiB to stage in (formb153 FORMHP-SWAPROOM "free
        # 1113-1449 MiB, room 0 MiB"; staging 1.2-4.4 GB/s in formb146-153, 43 mailbox chunks a job; formb141/145 10.5-11.3
        # GB/s, 4 chunks)
        floor = _hard * MIB + user_reserve_bytes() + _stage + lend_keep_oom_step_mib() * MIB
        # formhp-roomstand-1028 (review of c02ad0efe, qwen_last_nf_1028_2.md (1)): the floor bounds the RESULT -- with the cap
        # outside (min(keep, max(floor, ...))) a plan keep below the floor (verify geometry unknown, a small regrow, step 0:
        # ~floor - 112 MiB) came back as it was, and the staging's hard line + booked room did not hold in exactly the case
        # with the smallest staging rest
        return max(int(floor), min(int(keep), int(self._lend_avail0) - max(0, int(cache_held)))) + _owed

    @staticmethod
    def _floor_parts() -> Tuple[int, int]:
        """formhp-stagedyn-1106: ``(hard line MiB, booked staging bytes)`` of the give-back's floor, decided ONCE per floor (one
        ``stage_demand`` reading for both parts)."""
        stage = handback_stage_bytes()
        hard = max(NEAR_OOM_MIB, _swap_hard_mib())
        if stage == 0 and hard > NEAR_OOM_MIB and stage_dynamic_on() and _switch("FLLIPER_FORMHP_HANDBACK_KEEP_STAGE") \
                and (int(_stage_book_mib()) > 0 or _stage_unused()):
            hard = NEAR_OOM_MIB  # released, or never used: nothing stages, the swap's line above near-OOM is expert slots too
        return hard, stage

    @staticmethod
    def lend_keep_floor_bytes() -> int:
        """formhp-stageroom-1028: the give-back keeps at least the swap staging's hard line (SWAP_HARD_MIB, never below
        near-OOM) + the user reserve + the staging's booked room + the OOM step. formhp-stagedyn-1106: the line above near-OOM and
        the booked room only while ``stage_demand()`` says the staging can need them."""
        hard, stage = ChunkFit._floor_parts()
        return hard * MIB + user_reserve_bytes() + stage + lend_keep_oom_step_mib() * MIB

    def _note_read(self, held: int, want: int, chg: Any, remaining: int, decode_live: Optional[bool]) -> None:
        """formhp-roomread-1102: a landed room change into the read ledger (``formhp_room_read``): first lend / top-up / shrink
        inside a read / shrink at its end, with the KV-elastic op's ms. Log only -- no decision reads it; never raises."""
        try:
            from flliper.srt import formhp_room_read as RR

            RR.LEDGER.note(self.clock(), int(want) > int(held), float(getattr(chg, "ms", 0.0) or 0.0), int(remaining), decode_live)
        except Exception as exc:  # noqa: BLE001 -- an instrument never breaks the room
            _named_swallow("room_read", exc, "the FORMHP-ROOM-READ ledger misses this change")

    def _note_lend(self, chg: Any) -> None:
        """formhp-roomflap-1028: a grow opens (or extends) the lend whose cost the next closed hand-back completes."""
        try:
            self._lend_ms += float(getattr(chg, "ms", 0.0) or 0.0)
            self._lend_conv = int(getattr(self, "_lend_conv", 0) or 0) + int(getattr(chg, "converted", 0) or 0)  # lendcopy2-1030
        except (TypeError, ValueError):
            pass
        if not self._lend_open:
            # formhp-roomholdwin-1101: count the rounds of THIS hold window (the lent bucket of DECODE_COLD grows once per decode
            # round while the room is lent -- the same counter note_round_cold feeds, no second instrument)
            self._lend_rounds0 = int(DECODE_COLD["lent"][1])
            self._lend_dec0 = _decode_rounds_total()   # formhp-holdprice-1108
            self._lend_t0 = self.clock()
            self._lend_pf0 = float(PREFILL_WALL_SUM[0])   # formhp-roomkeep-1103b: the prefill wall before this lend
        self._lend_open = True

    def _lend_landed(self, *, p: bool, topup: int, held: int, want: int, full_target: int) -> None:
        """The bookkeeping of a lend that landed (the full grow and, since longrest-leihgrenze F2, a ladder's partial landing alike)."""
        if int(full_target) < ROOM_MIN_ROWS:
            self._ph_note_small_lend(int(want))  # formhp-passhold-1106: what a hold of the small passes' room keeps
        if p:  # formhp-paket-p-1104
            LONGREST_STATS["grows"] = int(LONGREST_STATS["grows"]) + 1
            LONGREST_EP["lent_max"] = max(int(LONGREST_EP.get("lent_max", 0)), int(want))
        if topup > 0:
            self.room_topups += 1  # formhp-basaltpf-1029: counted once the grow landed
        if held <= 0:
            try:  # F3 (hostslots-flach-1106): a FRESH lend's size is the next plan's lend assumption (FORMHP-TIER-COST store)
                from flliper.srt import formhp_tier_cost as _tc

                _tc.note_lend_to_recorder(int(want))
            except Exception:  # noqa: BLE001 -- an instrument feed never blocks a lend
                pass
        if held <= 0 or self._lend_avail0 is None:
            self._lend_avail0 = int(self._avail)  # formhp-roomflap2-1028: the card before this lend
            _arena_regrow("lend")  # formhp-arenaregrow-1029: the lend's baseline (allocated, live blocks)
        _owed_alloc("lend", 0)

    def _note_room_grow(self) -> None:
        """formhp-roomgate-1028: a room grow at the forward count of this pass's decision."""
        if self._decide_ct is not None:
            self._grow_ct = int(self._decide_ct)
            self._grow_seq = int(self._decide_seq)

    def _note_room_shrink(self, held: int, want: int, cause: str) -> None:
        """formhp-roomgate-1028 FORMHP-ROOM-PAIR: the room shrinks with no extend forward since its grow -- lent for a chunk
        that never ran (formb135: 121 grow / 124 shrink, each ~90 ms + the fill). A defect: counted, named
        (one line per PAIR_LINE_EVERY_S), and ``last_room_pair`` lets the scheduler memoize the requests it was lent for."""
        g, self._grow_ct = self._grow_ct, None
        if g is None or (self._ran is not None and int(self._ran[0]) > g):
            return
        if int(self._launch_rows) > 0:
            # formhp-overbook-1107: this give-back step ran in ``handback_pre_run`` with the extend batch the room was lent for in hand -- the
            # forward launches right after it (``note_forward`` counts it), so it is no pair and its chunk hold stays (rebooked to the rows that run)
            self._grow_ct = g
            return
        self._pend = None   # a pair: the chunk the room was lent for never ran -- no pending pass (review A1: the hold goes with it, below)
        if self._grow_seq is None or int(self._grow_seq) == int(self._decide_seq):
            self._release_unrun_hold()   # review H3: only the hold of the decision the room was grown under; a newer decision's hold is its own
        self.room_pairs += 1
        self.last_room_pair = True
        try:  # formhp-dstall-1107 FORMHP-DSTALL: the decode time this empty lend costs (its hand-back gate wait) is named
            from flliper.srt import formhp_room_gate as _RGd

            _RGd.note_empty_lend(int(held) // MIB, int(want) // MIB)
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        now = self.clock()
        if now - self._pair_line_t >= PAIR_LINE_EVERY_S:
            self._pair_line_t = now
            logger.warning("FORMHP-ROOM-PAIR chunk room grown at forward %d and given back (%d -> %d MiB, cause=%s) with no "
                           "prefill forward in between -- lent for a chunk that never ran (defect, pairs=%d; line every %.0f "
                           "s)", g, held // MIB, want // MIB, cause, self.room_pairs, PAIR_LINE_EVERY_S)

    def _release_done_hold(self, remaining: int, cause: str) -> None:
        """formhp-overbook-1109 (7xb2 rev 357242430, 14 x "OVERBOOKED card=0 booked 32679..37571 > NVML total 32607": the ledger's ENTRIES were the same 30068-30069 MiB in all
        14 lines, 2538 MiB under the card -- never over-booked; what crossed the card was ``lent uses - room`` + the cache rest: the pass was done ("pass_end ... zurück
        10514 MiB", "CHUNK-ROOM give 86 MiB (was 10514) for a 0-row chunk (fits 16384, remaining 0) ... cause=prefill-done") while the chunk fit's priced need of the pass,
        7049 MiB, still stood booked -- the room's hold dropped 10514 -> 86 under it: 30068 + 7049 - 86 = 37031). A LENT use is paid by the room's rows only up to their size
        (``CardLedger.booked_mib``): the room must not go back under the price of a chunk that is no longer there. Here the room goes back with NO chunk to run -- no rows left
        (``remaining`` 0), no extend batch in hand (``_launch_rows``), no decision pending launch (``_pend``), no pass in flight (the pool scope) -- so the pass's need hold is
        released first, in the same event (the room's own ``_release_unrun_hold`` covers the pair case, ``pass_scope`` the eligible pass). Switch
        ``FLLIPER_FORMHP_GIVEBACK_PASS_NEED`` (default ON, 0 = the hold stays as before). Never raises."""
        if not _switch("FLLIPER_FORMHP_GIVEBACK_PASS_NEED"):
            return
        try:
            if int(remaining) > 0 or int(getattr(self, "_launch_rows", 0) or 0) > 0 or self._pend is not None:
                return
            from flliper.srt import formhp_pfpool as _pp

            if bool(_pp._PASS.get("active")):
                return
            from flliper.srt import formhp_vram_ledger as _fvl

            if _fvl.held_mib(CHUNK_HOLD_NAME) is None:
                return
            _fvl.hold(CHUNK_HOLD_NAME, 0)
            self.done_holds_released = int(getattr(self, "done_holds_released", 0) or 0) + 1
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    def _release_unrun_hold(self) -> None:
        """formhp-overbook-1107 (230v7d 36c5913ee "OVERBOOKED booked 40446 MiB > NVML total 32607 by 7839 (open scopes={chunk room lent (held) 166,
        prefill chunk (FORMHP-CHUNK-FIT need) 8662})" and FORMHP-ROOM-PAIR "9060 -> 166 MiB with no prefill forward in between"): the chunk fit's hold is a
        LENT use -- paid by the expert rows the room unmapped, only up to the room's size (``CardLedger.booked_mib``). A room given back with no forward
        since its grow takes the funds of the chunk decided with it, and that chunk never ran: its hold is released here, at the give-back, not at the next
        decision (it stood booked over the card until then). ``FLLIPER_FORMHP_GIVEBACK_PASS_NEED=0`` = the hold stays as before. Never raises."""
        if not _switch("FLLIPER_FORMHP_GIVEBACK_PASS_NEED"):
            return
        try:
            from flliper.srt import formhp_vram_ledger as _fvl

            if _fvl.held_mib(CHUNK_HOLD_NAME) is None:
                return
            _fvl.hold(CHUNK_HOLD_NAME, 0)
            self.unrun_holds_released = int(getattr(self, "unrun_holds_released", 0) or 0) + 1
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    def owed_keep_bytes(self, keep_plan: int, cache_held: int) -> int:
        """formhp-ackroom-1028 OWED STEP: the keep an OWED rest repays down to -- ``lend_keep_bytes`` with the physical floor
        (near-OOM + user reserve + OOM step, the formhp-roomflap2-1028 floor) in place of the swap staging's
        (``lend_keep_floor_bytes``). The staging floor is for the swap job (its staging room), not a line the loan's rows wait
        behind: formb155 "keep lowered 1944 -> 1408 MiB = the pre-lend avail 1158 MiB - general cache 852 MiB" --
        the room could never repay to the card it borrowed from. Without a pre-lend baseline: the plan keep."""
        floor = NEAR_OOM_MIB * MIB + user_reserve_bytes() + lend_keep_oom_step_mib() * MIB
        if self._lend_avail0 is None:
            return max(int(floor), int(keep_plan))
        return max(int(floor), min(int(keep_plan), int(self._lend_avail0) - max(0, int(cache_held))))

    def _giveback_budget(self, free: int, keep: int, keep_plan: int, cache_held: int, credit: int, chunk_need: int,
                         owed: bool, count: bool = True) -> Tuple[int, Optional[int]]:
        """formhp-ackroom-1028: the driver-free bytes a give-back may map rows into -> ``(budget, deep_keep)``. ``deep_keep``
        (None = not stepped) is the owed rest's keep below the staging floor; the budget then reaches at most
        ROOM_OWED_STEP_MIB below the floor's (stepwise, never all at once), and not while a swap job is in flight."""
        base = int(free) - int(keep) + int(credit) - int(chunk_need)
        base -= _cxxrec_keep_bytes()   # formhp-cxxreckeep-1117: the boot recording's booked graph-pool need stays free while it runs
        # formhp-7xb5-1109 (g) (7xb5 live b3f5678528: the 12 GiB give-back's map-up was REFUSED by FORMHP-DRVROOM ~63 times, every retry the same size, the
        # return only booked, physically ~20 s later): the map thread refuses a mapping that leaves less than ``floor + the open prefill chunk need beyond the room``
        # (formhp_vram_ledger / d_seat_vram._room_line_bytes); the give-back's own keep (line + decode cache) did not know that need. The budget is capped at the SAME line, so the
        # first map-up is the size the floor accepts (smaller now, the rest owed and returned when the card has it) -- never all-or-nothing against a floor it will refuse.
        line = _drvroom_line_bytes() if _switch("FLLIPER_FORMHP_GIVEBACK_DRVLINE") else 0
        if line > 0 and base > int(free) - line:
            base = int(free) - line
            self.drvroom_capped = getattr(self, "drvroom_capped", 0) + int(bool(count))
        if not owed or ROOM_OWED_STEP_MIB <= 0:
            return base, None
        deep = self.owed_keep_bytes(keep_plan, cache_held)
        if deep >= int(keep):
            return base, None
        if _swap_job_active():
            self.owed_step_swap_held += int(bool(count))  # the swap job's staging keeps its floor; the step waits for its commit
            return base, None
        if self._owed_step_waits_for_fill():
            self.owed_step_fill_held += int(bool(count))  # formhp-latte-1029: the hand-back's fill lands first
            return base, None
        low = int(free) - int(deep) + int(credit) - int(chunk_need)
        if line > 0:
            low = min(low, int(free) - line)
        return max(base, min(low, max(0, base) + ROOM_OWED_STEP_MIB * MIB)), int(deep)

    def _room_tail_slack(self, target: int, remaining: int) -> bool:
        """formhp-latte-1029 ROOM TAIL SLACK: the room is lent for the WHOLE rest (its page-ceiled target covers ``remaining``;
        a rest beyond the cap leaves its next chunk anyway) -- then a width one page short leaves a tail pass of its own (formb176 "widens it: 64 ->
        4032 rows (remaining 4066)" 576 -> 3520 (remaining 3553); the 33/34-row rest ran as a separate graph pass,
        PDFLIP-VRAM-PEAK window 464 ms). Off: FLLIPER_FORMHP_ROOM_TAIL_SLACK=0."""
        return _switch("FLLIPER_FORMHP_ROOM_TAIL_SLACK") and int(remaining) > 0 and int(target) >= int(remaining)

    def _rows_for_extra(self, extra: int, upto: int) -> int:
        """Q1-1029: the widest page multiple in [page, upto] whose effective need fits the chunk fit's avail above the near-OOM
        line plus ``extra`` lent bytes (the width a room of ``extra`` bytes buys; page when none fits)."""
        pg = max(1, int(self.page))
        budget = (self._over_hard(rows=int(upto)) if self._soft_line(int(upto)) else int(self._avail) - plan_line_mib() * MIB) + max(0, int(extra))  # formhp-outtrace-1101; qwen-1224 (FORMHP-SOFT-LINE)
        fits = lambda m: effective_need_bytes(m * pg, self.sample, mib_per_row=self.demand_mib_per_row, fit=self.demand_fit()) <= budget  # noqa: E731
        hi = max(1, int(upto) // pg)
        if fits(hi):                                                                  # (a room mostly buys all of it)
            return hi * pg
        got = max(1, _widest(fits, 1, hi - 1, self._near.get(("extra", 0), hi) // pg))
        self._near["extra", 0] = got * pg
        return got * pg

    def _room_ratchet_target(self, target: int, remaining: int) -> int:
        """formhp-widenfit-1103 v5 (review A2): the rows the room is priced for -- ``target``, or the widest page multiple at or
        below the WIDEN ratchet (``formhp_pfpool.widen_ratchet_rows``) when the price at ``target`` is the ratchet's unaffordable one
        (a kept pool that covers ``target`` keeps it finite: no clamp). Named once per (target, clamp)."""
        t = int(target)
        try:
            from flliper.srt import formhp_pfpool as _pp

            lim = _pp.widen_ratchet_rows()
            if lim is None or t <= int(lim):
                return t
            unaff = int(_pp._UNAFFORDABLE_BYTES) >> 1
            hull = self.demand_fit()

            def refused(r: int) -> bool:
                return effective_need_bytes(self._room_price_rows(r, remaining), self.sample, mib_per_row=self.demand_mib_per_row,
                                            fit=hull) >= unaff

            if not refused(t):
                return t
            pg = max(1, int(self.page))
            # v6 (review of v5, 3): never below ROOM_MIN_ROWS -- the room's gates (prefill-done, saves, deadband) are for long chunks;
            # unreachable in practice (a fresh pool pass is >= the pool's min_rows 1024, the ratchet 2 x the widest >= 2048)
            lo = max(pg, -(-int(ROOM_MIN_ROWS) // pg) * pg)
            r = max(lo, (int(lim) // pg) * pg)
            for _ in range(4):   # the tail slack may price one page wider than ``r``: step down to a priced width
                if r <= lo or not refused(r):
                    break
                r -= pg
            self.room_ratchet_clamps = int(getattr(self, "room_ratchet_clamps", 0) or 0) + 1
            try:  # FEATURE-EFFECT chunk-width: room_ratchet_clamps
                from flliper.srt import formhp_chunkwidth_effect as _cwfx

                _cwfx.note_room_clamp()
            except Exception:  # noqa: BLE001 -- an instrument
                pass
            said = (t, r)
            if getattr(self, "_ratchet_said", None) != said:
                self._ratchet_said = said
                logger.info("FORMHP-CHUNK-ROOM priced for a %d-row chunk, not %d: wider is beyond the WIDEN ratchet (%d rows = %.0f x "
                            "the widest measured fresh pass, its price unaffordable until a wider pass measured it; clamps=%d, "
                            "formhp-widenfit-1103)", r, t, int(lim), float(_pp.WIDEN_RATCHET), self.room_ratchet_clamps)
            return int(r)
        except Exception:  # noqa: BLE001 -- no pool module / no price: the target as before
            return t

    def _haus_need_bytes(self, rows: int) -> int:
        """formhp-vramhaus-1108: the MEASURED need of a ``rows``-wide pass as the household takes it -- the raw price (sample / hull / small
        measured / pool price, as ``effective_need_bytes``) + the pass's K/V staging, before the pool credit; the household subtracts the
        held pool's credit itself (``_haus_ask``: the width decision's own ``_pool_credit``, review-vramhaus-s1-1108 B1)."""
        return self._haus_need_raw(int(rows))

    def _haus_need_raw(self, rows: int) -> int:
        """The arithmetic of ``_haus_need_bytes`` (also read, unasked, for the MiB a width cut did not lend -- formhp-vramboss-s4-1109).

        formhp-pf2b-hostroom-1122 (plan step 2): while a layer-bound PF2b episode is READY the pass is the 5090's BLOCK of a stage pass (its 30
        layers, the episode's width, one block at a time) -- its measured need is asked, not today's price of the chunk on the whole model (Z1B76:
        a block took <= 0.94 GiB, the asks were 9.9-11.7 GiB, 8.4-9.9 GiB of expert rows stood vacated; formhp_pf2b_hostroom). None = today's price."""
        ep = _pf2b_host_room(int(rows))
        if ep is None:
            today = max(0, int(_effective_raw(int(rows), self.sample, plan_need_bytes, self.demand_mib_per_row, ring_bytes, self.demand_fit()))) \
                + int(_kv_staging(int(rows))) + _pf2b_host_extra() + self._missed_now(int(rows))      # (ds41-1229: with what it is booked with beyond its price; :meth:`_haus_ask` takes it off its credit)
            return _pf2b_episode_floor(today, int(rows))     # (186) a request whose episode has begun asks at least the episode's peak
        extra = _pf2b_host_extra()
        # formhp-pf2b-physroom-1125 (181): what of the extra stands allocated (the stream block, measured at the stage's build) is no need
        # any more -- its bytes left the driver's free figure, an ask that still carries them is compared with a free figure that already lacks them
        need = int(ep[0]) + int(_kv_staging(int(ep[1]))) + max(0, int(extra) - _pf2b_extra_done())
        _pf2b_host_room_said(need, int(rows), int(extra), self)
        return need

    def _haus_width(self, target: int, remaining: int, rows_fit: int, held: int = 0) -> Optional[Any]:
        """formhp-vramboss-s4-1109 S4a: the Hauptverteiler's width verdict for this pass (``BOSS.plan_width``): the host room is priced at
        min(target, the width the narrowest peer carries). None = no verdict (switch ``FLLIPER_FORMHP_VRAMBOSS_WIDTH`` / the peer-fit switch off, no
        board, an error): the caller prices the target as before. Never raises."""
        try:
            from flliper.srt import formhp_vram_haus as _vh

            if not _vh.width_on() or not _switch("FLLIPER_FORMHP_PEER_VRAM_FIT"):
                return None
            from flliper.srt import formhp_peer_vram as _pv

            try:  # S4c: the decode rounds between two pass starts of one episode (the cold term of a peer room's price); one counter read
                from flliper.srt import formhp_dstep as _ds

                _vh.BOSS.note_episode_rounds(_ds.decode_rounds_total(), same_episode=int(held) > 0)
            except Exception:  # noqa: BLE001 -- the cold term stays unmeasured, named by the verdict
                pass
            plan = _vh.BOSS.plan_width(int(target), int(remaining), int(rows_fit), int(self.page), _pv.widths(int(target), int(self.page)),
                                       need_mib=lambda r: self._haus_need_raw(int(r)) / MIB, rooms=_peer_room_info(), held=int(held))
            try:   # the test switch (default 0 = off): a forced peer room on card 1 at the first long prefill
                _vh.BOSS.force_peer_room(int(remaining))
            except Exception as _fe:  # noqa: BLE001 -- a test aid
                _named_swallow("force_peer_room", _fe, "no forced room")
            for _c, _m in sorted(plan.room_mib.items()):   # S4d: the room on a peer card is an EVENT of the Hauptverteiler (the mechanism empties the tail, then lends); the pass runs
                if int(_c) > 0:                            # at the peer's width meanwhile and the next pass of the episode finds the pool on the board -- nothing waits for it
                    _vh.BOSS.peer_room_lend(int(_c), {}, float(_m), plan.why)
            return plan
        except Exception as e:  # noqa: BLE001 -- the target as before, named
            _named_swallow("plan_width", e, "the host prices the target")
            return None

    def _haus_run_rows(self, wrows: int, ex: Any, held: int, rows_fit: int, hh: Any = None) -> int:
        """formhp-roomneed-1110: the width the pass can really RUN with the most room the ceiling can lend -- ``wrows`` (the wish after S4a) cut to :meth:`_rows_for_extra` of
        ``room_ceiling_bytes - held`` (the widest page multiple whose effective need the chunk fit's avail above the plan line plus that room pays), never below the width that
        fits as it is (``rows_fit``) and never below one page. The household is then asked for THAT width's need: a wish of 16384 rows that only 9984 can be paid for sized the
        room at the ceiling (and priced the kept pool as a WIDEN: ``kept_credit`` of a width above the lend's widest = the measured return share, ~307 of 2872 MiB). ``wrows``
        unchanged with the switch ``FLLIPER_FORMHP_ROOM_RUNWIDTH`` off, without arena geometry or on an error. Never raises."""
        try:
            if not _switch("FLLIPER_FORMHP_ROOM_RUNWIDTH"):
                return int(wrows)
            ceil_b = int(room_ceiling_bytes(ex))
            if ceil_b <= 0:
                return int(wrows)
            # Review (roomneed BLOCK): with F5-1 a STANDING room is sized NET at the pass start (target = need - free above the plan line - pool: the household's free lacks the bytes the
            # standing room holds), so the grant can deliver the WHOLE ceiling on top of that free -- not ceiling - held. The additive form (avail already holds the room) is for a room that is
            # not standing (nothing held, in use, in return). Counting ``- held`` under net sizing took held twice (7xc4e numbers: held 6738 of ~13 GB = half the ceiling, the A3' width).
            net = False
            try:
                from flliper.srt import formhp_vram_haus as _vh

                net = (hh is not None and int(held) > 0 and _vh.room_net_on() and getattr(hh, "state", None) == _vh.STANDING and not getattr(hh, "_gave", False))
            except Exception:  # noqa: BLE001 -- the additive form
                net = False
            w = int(self._rows_for_extra(ceil_b if net else max(0, ceil_b - int(held)), int(wrows)))
            out = max(int(self.page), min(int(wrows), max(w, min(int(rows_fit), int(wrows)))))
            if out < int(wrows):
                self.run_width_cuts = int(getattr(self, "run_width_cuts", 0) or 0) + 1
            return int(out)
        except Exception as e:  # noqa: BLE001 -- the wish width as before, named
            _named_swallow("run width", e, "the wish width")
            return int(wrows)

    def _haus_even_rows(self, rows: int, first_rem: Optional[int]) -> int:
        """formhp-roomalias-1111 (a) + review 1112 EVEN: the width the pass really RUNS under CHUNK-EVEN -- the PURE sibling of
        :meth:`_even` (no logging, no counters, no ``last_even``): the household must price the room for THAT width, not for the
        decided one (a decided 16384 above the lend pool's rows_max reads as WIDEN although the pass runs at e.g. 14016 --
        kept_credit then credits ~250 MiB of the kept-but-unused pool and the room is never trimmed to what the pass uses).
        The size is the FIRST request's rest (``first_rem``, what :meth:`_even` and the decide use), NOT the summed rest of all
        seatable requests: with a sum the helper would narrow a pass the adder fills to the FULL width with several short
        requests (3 x 6000 over a 16384 cap: the pass runs 16384, a sum-priced 9024 lends too little and the pass allocates
        past the household -- OOM risk). Same rule as :meth:`_even`: narrow only when ``first_rem > rows``; ``first_rem`` None /
        rest inside one chunk / even off / switch off: ``rows`` unchanged. Never raises."""
        try:
            if not _switch("FLLIPER_FORMHP_ROOM_EVENWIDTH") or not self.even_on:
                return int(rows)
            if first_rem is None or int(first_rem) <= int(rows) or int(rows) <= 0:
                return int(rows)
            return int(prompt_width(int(first_rem), int(rows), self.page)[0])
        except Exception:  # noqa: BLE001 -- the decided width as before
            return int(rows)

    def _haus_ask(self, hh: Any, ex: Any, held: int, need_bytes: int, rows: int, credit_rows: Optional[int] = None, rows_fit: Optional[int] = None) -> Any:
        """formhp-vramhaus-1108: feed the household's mirror with what this decision measured (CHUNK-FIT's avail = the free a pass allocation
        gets, the room now, the held pool's free bytes less its measured creep, the arena slot, the Basalt ceiling) and ask it -- both O(1),
        neither waits (the household takes its lock non-blocking)."""
        from flliper.srt import formhp_vram_haus as _vh

        # review-vramhaus-s1-1108 B1: the pool term is the SAME credit CHUNK-FIT's width decision subtracts (``_pool_credit`` -> pfpool.kept_credit:
        # the shared pass pool only, capped at the pass's pool share, rows <= the lend's widest, package R packing / measured creep). With every kept
        # pool's measured free bytes here (``haus_usable_free_bytes``) and the packed credit in ``decide`` the room came out too small for the width:
        # decide's re-fit stayed narrow (230v7u numbers: 4210 vs 14 MiB = ~4.2 GiB less room than the width needs). Correcting the credit itself
        # (expandable segments) is the coldfree fix 11b60da13 -- it then moves room and width together.
        pool_free = 0
        pool_note = "= CHUNK-FIT width credit (pfpool.kept_credit)"
        try:
            _cr_rows = int(rows if credit_rows is None else credit_rows)
            pool_free = max(0, int(_pool_credit(_cr_rows)))
            if pool_free > 0 and not _pf2b_extra_running():      # (a PF2b block's need is no pass's price: its own arithmetic)
                hull, price = self.demand_fit(), max(0, int(need_bytes) - int(_kv_staging(int(rows))) - self._missed_now(int(rows)))
                pool_free = price + self._missed_now(_cr_rows) - _net_of_pool(price, _cr_rows, lambda r: int(_effective_raw(r, self.sample, plan_need_bytes, self.demand_mib_per_row, ring_bytes, hull)))
        except Exception:  # noqa: BLE001 -- no pool: nothing credited
            pool_free = 0
        slot = 0
        experts = None
        try:
            slot = int(ex.arena.mapped(1))
            experts = int(ex.arena.mapped(int(ex.k)))
        except Exception:  # noqa: BLE001 -- no arena geometry: whole-MiB room
            pass
        owners = {_vh.ROOM: int(held) / MIB, _vh.POOL: pool_free / MIB}
        if experts is not None:
            owners[_vh.EXPERTS] = experts / MIB
        move_mib = getattr(self, "_haus_move_mib", None)
        if move_mib is None:
            # formhp-haus3080-1109 LEIH-ETA: one victim = one expert on one layer (the cascade's move); read once (the boot's expert format)
            try:
                from flliper.srt.formhp_plan import expert_layer_bytes as _elb

                move_mib = float(_elb()) / MIB
            except Exception:  # noqa: BLE001 -- unknown: a slot counts as one move (the old arithmetic)
                move_mib = 0.0
            self._haus_move_mib = move_mib
        live_free = None
        try:   # formhp-roomoom-1110: the driver's free bytes AT THIS planning event (never a mirror) -- the grant never counts on more free VRAM than this less the floor.
            # formhp-vram-mapper-1110: the ONE reading place of the vram component; the same reading reconciles the book against the card (FORMHP-VRAM-ABGLEICH)
            from flliper.srt import formhp_vram_mapper as _vm

            live_free = _vm.frei(0, "chunk-room ask")
            if live_free is not None:
                # formhp-roomalias-1111 B4: an UNUSED alias hold is free room the pass may take -- counting only mem_get_info would
                # cap the Hauptverteiler's free_plan below what the cells really hold and lend the idle hold again at every pass
                # start (a ratchet); the alias share rides along into BOTH the household measure and the reconcile (an unused hold is
                # no "ungebucht" posting -- it stays mapped, and the abgleich's karte = total - free must see it as free).
                live_free = float(live_free) + _alias_free_bytes() / MIB
                _vm.abgleich(0, "chunk-room ask", free_mib=live_free)
        except Exception:  # noqa: BLE001 -- unreadable: no cap (the grant as before)
            live_free = None
        hh.measure(free_mib=float(self._avail) / MIB, live_free_mib=live_free, plan_line_mib=float(plan_line_mib()), move_mib=float(move_mib),
                   hard_floor_mib=float(NEAR_OOM_MIB + lend_keep_oom_step_mib()), pool_free_mib=pool_free / MIB, slot_mib=slot / MIB,
                   room_ceiling_mib=int(room_ceiling_bytes(ex)) / MIB, owners=owners,
                   src={_vh.ROOM: "arena transient", _vh.POOL: "pool credit " + pool_note,
                        "frei": "CHUNK-FIT avail"})
        _g = hh.pass_start(_vh.Ask("chunk-room", int(need_bytes) / MIB, need_src="measured" if self.sample is not None else "seed",
                                   rows=int(rows), fits_as_is=(rows_fit is not None and int(rows) <= int(rows_fit)),
                                   inside_room=_pf2b_extra_running(),    # pf5l3g-1114 (review #12): while an episode's extra rides in this ask the room in use is sized NET
                                   free_over_mib=(self._over_hard(rows=int(rows)) / MIB if self._soft_line(int(rows)) else None),    # qwen-1224 (FORMHP-SOFT-LINE): no expert leaves for the gigabyte beside the pass
                                   covered_mib=_pf2b_covered() / MIB,    # (219) what the READY episode's pass before this one ran with
                                   room_cap_mib=_pf2b_prep_cap() / MIB))  # (222a) an attempt is being prepared: the room grows to ITS need at most
        _pf2b_note_grant(int(need_bytes), _g)
        return _g

    def lend_extern(self, consumer: str, need_bytes: int, full_arena: bool = False) -> Tuple[int, str]:
        """formhp-image-phase-1129 (386): room for a consumer that is NO prefill pass (the image phase: the text server stands still, the 5090 is
        given to the image part). The memory distributor distributes the memory -- so the Hauptverteiler decides this room exactly
        as at a pass start (``pass_start``: room target = need - free above the plan line - pool, whole slots, at most the ceiling; a need the
        ceiling cuts may take the free VRAM down to the hard floor) from the readings of THIS event; the arena executes (``set_transient``); the
        ledger's LENT booking and the household's ROOM owner are told what landed (``_ledger_room``).

        What it leaves out of ``room()``, on purpose: every price of a prefill (width, saved chunks, decode balance, hold windows, the tier-cost
        recorder's "a fresh lend's size is the next plan's lend assumption") -- none of them is this consumer's; and ``_note_room_grow`` (the
        give-back of a room that saw no extend forward would count as a ROOM-PAIR defect: here no forward is meant to run).

        The GIVE-BACK is today's own: the scheduler's hand-back tick (``formhp_scheduler_hooks.handback_tick``: no prefill waits -> the
        household's pass_end -> ``handback_start("prefill-done")`` -> ``room(cap, 0)``) -- the caller runs it once at its end, the rows and the
        experts come back by the ticks that follow, as after any prefill.

        ``full_arena`` (391): the ceiling of this ask is the paused server's (``extern_room_ceiling_bytes``: every row the arena can free beside
        the KV stage) instead of a pass's -- the caller asks so only for what its other sources did not pay (the rows above a pass's ceiling are
        the decoding seats' hottest experts).

        -> (bytes the room holds now, note). Never raises: a refusal is named in the note; the caller reads the card and decides."""
        try:
            from flliper.srt import formhp_kv_elastic as KE

            ex = KE.installed()
        except Exception as exc:  # noqa: BLE001
            return 0, f"no KVELASTIC executor ({type(exc).__name__})"
        if ex is None:
            return 0, "no KVELASTIC executor installed"
        held = int(getattr(ex, "transient", 0) or 0)
        try:
            from flliper.srt import formhp_vram_haus as _vh

            hh = _vh.get(0) if _vh.enabled() else None
        except Exception:  # noqa: BLE001
            hh = None
        if hh is None:
            return held, "no VRAM household armed for card 0 -- the room is the Hauptverteiler's to decide, nothing is lent"
        need = max(0, int(need_bytes))
        slot, experts = 0, None
        try:
            slot = int(ex.arena.mapped(1))
            experts = int(ex.arena.mapped(int(ex.k)))
        except Exception:  # noqa: BLE001 -- no arena geometry: whole-MiB room
            pass
        owners = {_vh.ROOM: held / MIB, _vh.POOL: 0.0}
        if experts is not None:
            owners[_vh.EXPERTS] = experts / MIB
        live_free = None
        try:   # the driver's free bytes AT THIS event (the vram component's one reading place), as ``_haus_ask`` reads them
            from flliper.srt import formhp_vram_mapper as _vm

            live_free = _vm.frei(0, f"{consumer} ask")
        except Exception:  # noqa: BLE001
            live_free = None
        if live_free is None:
            return held, "the card's free bytes could not be read at this event -- unreadable is never 'fits', nothing is lent"
        try:
            from flliper.srt.formhp_plan import expert_layer_bytes as _elb

            move_mib = float(_elb()) / MIB
        except Exception:  # noqa: BLE001 -- unknown: a slot counts as one move
            move_mib = 0.0
        pass_ceiling = int(room_ceiling_bytes(ex))
        ceiling = int(extern_room_ceiling_bytes(ex)) if full_arena else pass_ceiling   # (391)
        hh.measure(free_mib=float(live_free), live_free_mib=float(live_free), plan_line_mib=float(plan_line_mib()), move_mib=float(move_mib),
                   hard_floor_mib=float(NEAR_OOM_MIB + lend_keep_oom_step_mib()), pool_free_mib=0.0, slot_mib=slot / MIB,
                   room_ceiling_mib=ceiling / MIB, owners=owners,
                   src={_vh.ROOM: "arena transient", _vh.POOL: f"none: {consumer} is no prefill pass", "frei": "driver free at the event"})
        # (388) min 0, not the need: device Z1E24 "refuse room 0->0 ... min 17576 MiB does not fit (covers 12505)" -- the consumer has
        # other sources beside the room (its dense release); the household lends what the room CAN give, the caller reads the card and decides.
        g = hh.pass_start(_vh.Ask(str(consumer), need / MIB, min_mib=0.0, need_src="measured", rows=0))
        want = max(held, min(ceiling, max(0, int(float(g.room_target_mib) * MIB))))   # this entry only lends; the give-back is the hand-back tick's
        note = f"vramhaus: {g.reason}"
        if want > held:
            if held <= 0:
                self._lend_avail0 = int(float(live_free) * MIB)   # the card before this lend: what the hand-back restores (formhp-roomflap2-1028)
            # (389) the arena may land a PART of the ask in one call -- device Z1E25: "grant room 0->12553", "KVELASTIC grow ...
            # slots_per_layer=143->110 ... demoted=1536", "room 0 -> 4226 MiB (the household's target 12552)" eight seconds after the
            # hand-back of the phase before; the same ask landed 12416 / 12000 MiB at other moments. It is asked again while it still
            # gives (at most EXTERN_LEND_TRIES calls; a call that adds less than one slot ends the walk).
            # (391) ... and the victims that have no CPU copy yet are converted BY THE GROW, on this thread: the arena's own priced wait
            # (``room_quiet`` + ``room_wait``, formhp-roomquiet-1028 / formhp-chunk64-1029 -- what ChunkFit.room sets for a prefill's
            # grow when converting is cheaper than narrow passes). For this consumer the price is always paid: the server is paused,
            # nothing runs beside the conversion, and a room that stops short refuses the whole phase. Device Z1E27 "landed in
            # 3 calls: 8726 -> 10858 -> 12088 MiB", then "ElasticRefused: KV-AHEAD: 124 of 225 victim(s) have no CPU copy yet (at most
            # 48 are copied on the scheduler thread)" -- 125 MiB short of the first real image; right after the boot "1622 of
            # 4389": nothing lent; after a PF2b episode "184 of 2613": 5724 of 12569 MiB. One grow converts at most
            # FLLIPER_FORMHP_ROOM_COPY_WAIT_MAX_MS of victims (a partial room, soft); the calls that follow take the rest.
            steps: List[int] = []
            refused = False

            def _paused(conv: int, n_vic: int, ready_bytes: int = 0, _c=str(consumer)) -> Tuple[bool, str]:
                return True, f"the server is paused for {_c}: {int(conv)} of {int(n_vic)} victim(s) are converted by the grow"

            try:
                ex.room_plain = True       # (388) this consumer allocates from the driver: no byte of the lend is held as alias cells
                ex.room_quiet, ex.room_wait, ex.room_ctx = True, _paused, None
                try:
                    for _try in range(EXTERN_LEND_TRIES):
                        before = int(getattr(ex, "transient", 0) or 0)
                        ex.set_transient(int(want))
                        now_t = int(getattr(ex, "transient", 0) or 0)
                        steps.append(now_t // MIB)
                        if now_t >= int(want) or now_t - before < max(1, slot):
                            break
                finally:
                    ex.room_plain = False
                    ex.room_quiet, ex.room_wait, ex.room_ctx = False, None, None   # for THESE asks only (as ChunkFit.room takes its price back)
                ex.room_owed = False
                _owed_alloc("lend", 0)
            except Exception as exc:  # noqa: BLE001 -- KE.ElasticRefused / a busy map-up: named, nothing more is lent
                refused = True
                note = f"{note}; the arena refused {int(want) // MIB} MiB: {type(exc).__name__}: {str(exc)[:200]}"
            if refused and int(want) > pass_ceiling > int(getattr(ex, "transient", 0) or 0):
                # (391) the room above a pass's ceiling was refused: the pass ceiling is what a prefill takes every day -- asked once
                try:
                    ex.room_plain = True
                    ex.room_quiet, ex.room_wait, ex.room_ctx = True, _paused, None
                    try:
                        ex.set_transient(int(pass_ceiling))
                    finally:
                        ex.room_plain = False
                        ex.room_quiet, ex.room_wait, ex.room_ctx = False, None, None
                    ex.room_owed = False
                    _owed_alloc("lend", 0)
                    steps.append(int(getattr(ex, "transient", 0) or 0) // MIB)
                    note = f"{note}; the pass ceiling {pass_ceiling // MIB} MiB landed instead"
                except Exception as exc2:  # noqa: BLE001 -- named
                    note = f"{note}; the pass ceiling {pass_ceiling // MIB} MiB was refused too: {type(exc2).__name__}: {str(exc2)[:120]}"
            if len(steps) > 1:
                note = f"{note}; landed in {len(steps)} calls: {' -> '.join(str(x) for x in steps)} MiB"
        now_held = int(getattr(ex, "transient", 0) or 0)
        _ledger_room(now_held)
        self.extern_lends = int(getattr(self, "extern_lends", 0) or 0) + 1
        logger.info("FORMHP-CHUNK-ROOM EXTERN consumer=%s need=%d MiB: room %d -> %d MiB (the household's target %d, ceiling %d; driver free at the "
                    "ask %.0f MiB; a pass's ceiling %d) -- %s (formhp-image-phase-1129; the give-back is the hand-back tick's)", consumer,
                    need // MIB, held // MIB, now_held // MIB, int(float(g.room_target_mib)), ceiling // MIB, float(live_free), pass_ceiling // MIB, note)
        return now_held, note

    def _room_price_rows(self, target: int, remaining: int) -> int:
        """The rows the room's lack is priced at: ``target``, one page wider when it is for the whole rest (the decided width is
        a page multiple whose price must fit the card AFTER the grow, which keeps less than lent)."""
        if self._room_tail_slack(target, remaining):
            return min(int(self.cap), int(target) + int(self.page))
        return int(target)

    def _room_drift_bytes(self, target: int, remaining: int) -> int:
        """formhp-latte-1029: what the card loses between the lend's price and the re-decided width (formb176: lent 2271 MiB,
        avail rose 2237 MiB; GDN slots +54 MiB in the same grow) -- FLLIPER_FORMHP_ROOM_TAIL_DRIFT_MIB, only for a whole-rest
        room."""
        if not self._room_tail_slack(target, remaining):
            return 0
        try:
            from flliper.srt.environ import envs

            mib = float(envs.FLLIPER_FORMHP_ROOM_TAIL_DRIFT_MIB.get())
        except Exception:  # noqa: BLE001 -- env layer not up
            mib = float(os.environ.get("FLLIPER_FORMHP_ROOM_TAIL_DRIFT_MIB", "") or 64.0)
        return max(0, int(mib * MIB))

    def _owed_step_waits_for_fill(self) -> bool:
        """formhp-latte-1029 OWED STEP AFTER FILL: True while the hand-back's fill is in flight or wanted with the hand-back
        still open -- the owed step maps MORE rows into the arena (rows the fill then has to fill too) and takes the driver-free
        bytes the fill's batch transient needs. Bisect formb156 (72410cec5, no owed step: fill batches 10-16/16, pool 52-84 MiB,
        FORMHP-ROOM-HANDBACK p50 581 ms) -> formb157/158 (7808f74c2 / 3ea0dfc4a, owed step: batches 1-6/16, p50 1400-1570 ms);
        formb176 "owed step 220 MiB below the staging floor 1408 MiB toward 1040 MiB" right after the shrink, then the
        fill at "batch=1/16" for 2.5 s. Bounded: at most FLLIPER_FORMHP_OWED_STEP_FILL_WAIT_S after the first deferral (an
        owed rest is never held for good -- formb155). Off (FLLIPER_FORMHP_OWED_STEP_AFTER_FILL=0): False."""
        if not _switch("FLLIPER_FORMHP_OWED_STEP_AFTER_FILL"):
            return False
        try:
            from flliper.srt import formhp_kv_elastic as KE

            ex = KE.installed()
        except Exception:  # noqa: BLE001 -- no executor: nothing to wait for
            ex = None
        busy = ex is not None and (getattr(ex, "_fill_job", None) is not None
                                   or (bool(getattr(ex, "_want_fill", False)) and getattr(ex, "_handback", None) is not None))
        if not busy:
            self._owed_fill_wait_t = None
            return False
        import time as _t

        now = _t.monotonic()
        if self._owed_fill_wait_t is None:
            self._owed_fill_wait_t = now
        try:
            from flliper.srt.environ import envs

            cap_s = float(envs.FLLIPER_FORMHP_OWED_STEP_FILL_WAIT_S.get())
        except Exception:  # noqa: BLE001 -- env layer not up
            cap_s = float(os.environ.get("FLLIPER_FORMHP_OWED_STEP_FILL_WAIT_S", "") or 3.0)
        return now - self._owed_fill_wait_t < max(0.0, cap_s)

    def _pays_without(self, ex: Any, want: int, held: int, free: int, keep: int, keep_plan: int, cache_held: int,
                      credit: int, chunk_need: int, owed: bool) -> bool:
        """formhp-ackroom-1028: True when ONLY the decided pass's chunk need (``pass_width``, formhp-lendpeak-1028) holds the
        rows -- the give-back is asked again at the next decision (the round tick after the pass), not after
        ROOM_WAIT_RETRY_S."""
        if int(chunk_need) <= 0 or not hasattr(ex, "give_back_fit"):
            return False
        b0, _deep = self._giveback_budget(free, keep, keep_plan, cache_held, credit, 0, owed, count=False)
        return ex.give_back_fit(want, b0) < int(held)

    def _room_wait(self, held: int, target: int, rows_fit: int, remaining: int, free: int, keep: int, keep_line: int,
                   keep_regrow: int, chunk_need: int, cause: str, ex: Any, pass_only: bool = False, want: Optional[int] = None) -> None:
        """A give-back that pays no row now: retried after ROOM_WAIT_RETRY_S, named once per held value. The rest is OWED
        back (formhp-swapfast2-1027: ``room_owed``) -- unless a prefill still wants room (a tail's surplus).

        ``pass_only`` (formhp-ackroom-1028): only the decided pass's chunk need holds it -- asked again at the next decision
        (with the last chunk's pass over, the rest goes back at once instead of ROOM_WAIT_RETRY_S later).

        ``want`` (formhp-exl3-1121 place 7b): what the decision wanted to keep. FINDING boot X3A37 (22.11.): the Hauptverteiler
        decides "zurück 1534 MiB ... kein Prefill wartet: alles zurück" at every pass end (cause ``vramhaus-surplus``, want 0), the card pays no
        row of it (1163 MiB free) -- and because that cause was not one of the three named below, the standing room read as a room IN USE:
        FORMHP-ROOM-HANDBACK "still open ... transient=1534 MiB owed=False ... restorable=0", FORMHP-BUFSWAP xchg_nohost_room 16750 scans in
        eleven minutes, loads_host standing at 3561, the 5090 at 25-27 % of the lookups and waiting 12.7 ms a round for the 3080s at eight
        seats (host_tier 12.2 ms). A give-back to NOTHING is a rest nobody uses, whatever named it: owed."""
        import time as _t

        owed = cause in ("prefill-done", "decode-protect", "saves-few") or (want is not None and int(want) <= 0 and _exl3_boot())      # (the K/V ladder over an EXL3 checkpoint; an NVFP4 boot's room as before)
        try:
            ex.room_owed = owed
        except Exception:  # noqa: BLE001 -- a test stub without attributes
            pass
        if owed:
            _owed_alloc("owed", int(held))  # formhp-hostfill-1028: a rest the card pays nothing of
            # formhp-arenaregrow-1029: FORMHP-ARENA-REGROW -- slots now / boot, the rest, card free vs the physical floor, holders
            # §26 (230dk 03:20-04:02: "payable_slots=5 ... the owed step maps them" for 40 min, slots/layer 119 unchanged): the line prices the
            # slots against the keep THIS give-back decision held (free - its budget: keep line + decode cache + side, the owed step below
            # it), not against the bare near-OOM line -- the card pays exactly what the give-back would map
            gk = getattr(self, "_gb_keep", None)
            self._gb_keep = None
            phys = NEAR_OOM_MIB * MIB + user_reserve_bytes() + LEND_KEEP_OOM_STEP_MIB * MIB
            _arena_regrow("owed", ex=ex, owed=int(held), free=int(free), floor=int(gk[0]) if gk else phys,
                          floor_why=(f"the give-back's keep ({gk[1]}; keep {int(keep) // MIB} MiB, physical line {phys // MIB} MiB)" if gk
                                     else "near-OOM + user reserve"),
                          cache_left=int(getattr(self, "_cache_resid", 0) or 0) or None)

        self._room_retry_t = 0.0 if pass_only else _t.monotonic() + ROOM_WAIT_RETRY_S
        self._room_wait_held = int(held)  # formhp-roomflap-1028: the wait is this residue's, not a later lend's
        _ledger_room(held)
        said = (held, "wait")
        if self._room_said != said:
            self._room_said = said
            logger.info("FORMHP-CHUNK-ROOM host expert slots keep %d MiB for a %d-row chunk (fits %d, remaining %d): card free "
                        "%d MiB - keep %d (line %d + decode cache %d%s; near-OOM %d, swap staging booked %d) - next chunk %d MiB "
                        "pays no row back yet (waits %s) cause=%s; slots/layer=%d", held // MIB, target, rows_fit,
                        remaining, int(free) // MIB, int(keep) // MIB, int(keep_line) // MIB, int(keep_regrow) // MIB,
                        _keep_side_text(keep, keep_line, keep_regrow, short=True), NEAR_OOM_MIB, _stage_book_mib(),
                        int(chunk_need) // MIB, "for the pass end" if pass_only else f"{ROOM_WAIT_RETRY_S:.0f} s", cause,
                        int(ex.k))

    def _note_small_pass(self, torch: Any, watch: Any, a0: int, rows: int, staged: int) -> None:
        """formhp-roomsmall-1104: one small pass (SMALL_MEASURED_MIN_ROWS <= rows < MIN_SAMPLE_ROWS) -- its card growth max(tensors, reserved growth)
        less its own staging (priced apart), the clean probe of package R. The upper hull of the recent points becomes SMALL_MEASURED once
        SMALL_MEASURED_MIN were measured. Never raises (an instrument of the price; the old price stands until then).

        review RS-2 / RS-2a (two kinds of point): a FRESH pass (reserved bytes grew by at least its tensors: they came from the driver and carry
        the allocator's own surcharge) is a point as measured and teaches the surcharge ``grown / tensors`` (EMA, SMALL_SURCHARGE_ALPHA). A
        CACHE-SERVED pass (tensors out of the general cache's free blocks, 230bh: general cache p50 906 MiB over 325 small decisions) is
        only its tensors; it becomes a point LIFTED by the measured surcharge (tensors x EMA) once SMALL_SURCHARGE_MIN fresh passes taught it,
        before that it is counted, not taken. The two kinds are kept apart (each the last SMALL_MEASURED_KEEP), so lifted points never push a
        fresh one out: the hull stays above every recent fresh pass."""
        try:
            pts = getattr(self, "small_points", None)
            if pts is None:
                pts = self.small_points = []
            lifted = getattr(self, "small_lifted_points", None)
            if lifted is None:
                lifted = self.small_lifted_points = []
            sur = getattr(self, "small_surcharge", None)
            if sur is None:
                sur = self.small_surcharge = {"n": 0, "ema": None, "cache_served": 0, "lifted": 0, "t0": None, "dec": 0, "low": 0}
            # review RS-4: the POINT is the pass itself. pfpool's pass_scope carries a peak watch over the extend forward alone (opened at the scope
            # entry, read when the forward ends) -- decode rounds, swap staging and KV-ahead that run AFTER the pass are each booked on their own
            # (CHUNK-FIT's side-booked line) and must not lift the point a second time. Only a reading of THIS decision's pass counts (its id grew
            # since the decision AND its rows are this pass's width, review RV-2). review RV-3: LIVE the rule is
            # NO reading, NO point -- a prefilled-graph replay (buckets 64-512, live 39-58 % of the small passes) runs no pass_scope, so its point
            # would come from the decide-to-decide window: exactly the contamination RS-4 removes, and a graph replay (which barely grows, the graph
            # pool is booked graph-private) must never sit in the hull of an eager run of the same width. The window fallback stays only where the
            # counter itself is missing (CPU tests: small_watch_armed() False). Skipped passes are counted and named on the line.
            # review RV-1: NOTHING is subtracted for side rounds here -- formhp_scheduler_hooks.chunk_fit_width sets fit.side_book_bytes for the
            # pass ABOUT TO BE DECIDED, before decide() runs _collect -> this reading; the subtraction cut the NEXT pass's booking out of THIS
            # pass's point (repro: 8 serial passes under one 700 MiB side decision all became 0 MiB). A point that still holds a round beside it is
            # an OVER-estimate -- the safe direction.
            tens = grown = 0
            cp: Optional[int] = None
            try:
                from flliper.srt import formhp_pfpool as _pp_rs

                rd = _pp_rs.small_pass_reading()
                if rd is not None and int(rd["id"]) > int(getattr(self, "_small_id0", 0) or 0) and int(rd["rows"]) == int(rows):
                    tens = max(0, int(rd["peak_alloc"]) - int(rd["base_alloc"]))
                    grown = max(0, int(rd["peak_res"]) - int(rd["base_res"]))
                    cp = max(tens, grown)
                elif _pp_rs.small_watch_armed():
                    sur["no_watch"] = int(sur.get("no_watch", 0)) + 1  # RV-3: graph replay / nested scope -- no pass-only reading: no point
                    return
            except Exception:  # noqa: BLE001 -- no pass_scope reading: the decision's window below
                cp = None
            if cp is None:
                peak_alloc, peak_res = self._peaks(torch, watch)
                res_base = getattr(self, "_watch_res0", None) or getattr(self, "_res0", None)
                cp, tens, grown = clean_probe_bytes(int(peak_alloc), int(a0), int(peak_res), res_base)
                if cp is None:
                    return
            self._note_low(int(rows), int(grown))
            got = max(0, int(cp) - min(int(staged), int(cp)))
            ema_t = float(sur["ema"]) if int(sur["n"]) >= SMALL_SURCHARGE_MIN and sur["ema"] is not None else SMALL_SURCHARGE_SEED
            took_ = max(int(float(tens) * max(1.0, ema_t)), int(grown))            # qwen-1224 FORMHP-TOOK-PRICE: tensors out of the cache at what fresh ones cost. No pool here: what it took stands where a pool's would, so
            # the prompt's keys and values are booked on top of a width here as well (:meth:`_note_took_pool`): left in, a question of a few rows behind a long conversation paid for them twice
            kv, at = min(max(0, int(staged)), took_), getattr(self, "_priced_at", None)
            at = None if at is None else (at[0], max(0, int(at[1]) - int(getattr(self, "_priced_kv", 0) or 0)))
            note_took(int(rows), took_ - kv, 0, at, cold=self._took_cold(), kv=kv)       # .. the ring is put on top of a pass without cold experts here, too
            hull_price = small_measured_bytes(int(rows))  # the hull at this width BEFORE this pass's own point joins it
            if int(grown) > 0 and int(grown) >= int(tens):
                pts.append((int(rows), int(got)))
                del pts[:-SMALL_MEASURED_KEEP]
                if int(tens) > 0:
                    r = float(grown) / float(tens)
                    sur["ema"] = r if sur["ema"] is None else float(sur["ema"]) + SMALL_SURCHARGE_ALPHA * (r - float(sur["ema"]))
                    sur["n"] = int(sur["n"]) + 1
            elif (int(sur["n"]) >= SMALL_SURCHARGE_MIN and sur["ema"] is not None) or small_cache_seed_on():
                # formhp-smallgraph-1108: a cache-served pass counts from the FIRST one -- lifted by the measured surcharge once taught, before that
                # by SMALL_SURCHARGE_SEED (the higher measured fresh p50; 230v7s: fresh 0 all boot, cache-served 42 not taken -> price BLOCKED)
                ema = float(sur["ema"]) if (int(sur["n"]) >= SMALL_SURCHARGE_MIN and sur["ema"] is not None) else SMALL_SURCHARGE_SEED
                up = max(int(float(tens) * max(1.0, ema)), int(grown))
                lifted.append((int(rows), max(0, up - min(int(staged), up))))
                del lifted[:-SMALL_MEASURED_KEEP]
                sur["lifted"] = int(sur["lifted"]) + 1
            else:
                sur["cache_served"] = int(sur["cache_served"]) + 1
            allp = list(pts) + list(lifted)
            if len(allp) >= SMALL_MEASURED_MIN:
                hull = small_hull([(r, g / MIB) for r, g in allp])
                if hull is not None:
                    SMALL_MEASURED["fit"] = hull
                    SMALL_MEASURED["ver"] = int(SMALL_MEASURED.get("ver", 0)) + 1
            _small_line(self, rows, got, tens, grown, hull_price)
        except Exception as e:  # noqa: BLE001 -- the old price stands
            _named_swallow("small pass probe", e, "small chunks keep the SMALL_SLACK / SMALL_FIXED_MIB price")

    def _missed_now(self, rows: int, new: bool = False) -> int:
        """ds41-1229: the bytes of :func:`_missed_bytes` in the need of a pass of ``rows`` rows as the pools stand now; 0 for one that runs in the kept pool (``new`` = it drops that one), and for a model without the table."""
        more = asked_bytes(int(rows))
        if _rest.missed() is None or (not new and 0 < int(rows) <= _kept_rows()):
            return more
        return more + _missed_bytes(int(rows), int(_effective_raw(int(rows), self.sample, mib_per_row=self.demand_mib_per_row, fit=self.demand_fit())))

    def _name_missed(self, rows: int, new: bool = False) -> None:
        """.. by its name in the card's book, beside the hold of a pass of ``rows`` rows that was just made. Never raises."""
        try:
            asked = asked_bytes(int(rows))
            n = self._missed_now(int(rows), new) - asked
            if n > 0 or asked > 0:
                from flliper.srt import formhp_vram_ledger as _fvl

                _fvl.name_parts(CHUNK_HOLD_NAME, {name: b / MIB for name, b in ((_rest.missed_name(), n), (ASKED_NAME, asked)) if b > 0})
        except Exception:  # noqa: BLE001 -- a word in a line: the hold stands
            pass

    def _note_missed(self, rows: int, grown: int, before: int) -> None:
        """ds41-1229: the pass that ended, of ``rows`` rows, against what was booked for the rows that ran (formhp_vram_rest.note_missed). ``grown`` = what the card had less at its highest point than at the decision,
        ``before`` = the number of the last pool pass at that time: one that ran in no pool has no kind. A decision to drop the kept pool books the whole price of a new one: there its own peak is what counts, not
        ``grown``, from which the dropped pool's bytes are off."""
        from flliper.srt import formhp_pfpool as _pp

        lp = _pp.last_pass()
        own, booked = int(lp.get("own_peak", 0) or 0), getattr(self, "_booked_as", None)
        if int(lp["id"]) <= int(before) or own <= 0 or booked is None:
            return
        side = int(getattr(self, "_side_booked", 0) or 0)
        held = int(booked[4]) if self._held_ran is None else int(self._held_ran)
        whole = max(0, own - int(lp.get("res_start", 0) or 0))
        took = whole if self._decided_drop else max(0, int(grown))
        _rest.note_missed(int(rows), int(lp.get("pool_start", 0) or 0) <= 0, (held + side) / MIB, took / MIB, max(0, whole - side) / MIB, _pp.beside_names(int(lp["id"])))

    #: was the pass that runs sized as one whose every row is asked for (:func:`note_asked`)?
    _asked_ran: bool = False

    def launches_with(self, reqs: Iterable[Any]) -> None:
        """The batch that launches reads the prompts of ``reqs``: its price was for whoever waited, and one who wants every row may wait still. What is taken off this pass before it is learned is taken off by who is in it."""
        self._asked_ran = any(wants_all_rows(r) for r in reqs if r is not None)

    #: from how many rows on the pass that was booked last would have streamed every cold expert, by its price; None = nobody has booked one, or no policy says
    _streams_from: Optional[int] = None

    def _book_way(self, anew: bool = True) -> None:
        """ds41-1229: tells the round that is to come from how many rows on it may stream every cold expert: its memory is booked by the threshold of this moment, and the round goes by the one of its own beginning. ``anew`` False =
        the price is an earlier decision's. Only where a pass is priced by the way it goes (:func:`measured_price_bytes`)."""
        _cs = sys.modules.get("flliper.srt.layers.moe.formhp_cold_stream")          # (asked for by its name, as :func:`ring_parts` does: a server that streams has it, and this is on the way of every decision)
        if _cs is None:
            return
        try:
            if anew:
                pol = _cs.ACTIVE_POLICY[0]
                self._streams_from = None if pol is None else int(pol.threshold)
            _cs.BOOKED["from"] = self._streams_from if seen_took() and took_price_on() else None
        except Exception as exc:  # noqa: BLE001 -- no cold stream: no way to choose
            _named_swallow("the way a pass is booked", exc, "a round goes by its own threshold")

    #: bytes the hold of the pass that runs was booked anew at when it launched with fewer rows than its decision had; None = the decision's hold stands
    _held_ran: Optional[int] = None

    def _took_cold(self) -> bool:
        """Did the pass that ended stream cold experts on the 5090? (True where nobody can say.)"""
        now, was = cold_streamed(), getattr(self, "_cold_n", None)
        self._cold_n = now
        return now is None or was is None or now != was

    def _note_took_pool(self, lp: Mapping[str, Any], peak_res: int, staged: int = 0) -> None:
        """qwen-1224 (FORMHP-TOOK-PRICE): what the pass that ended took from the card: its pool if it made one, and what its own peak shows beside it. What an ``empty_cache`` in front of it had handed back was
        counted as free by the decision, so it is no need of the pass.
        ``staged`` = the prompt's keys and values the pass had on the card (FORMHP-KVSTREAM, FORMHP-KVS-ARENA), as far as they were booked (:func:`_staged_booked`). They follow the prompt's length and are booked by it, on top of every price of a width (:func:`effective_need_bytes`,
        ``arena_admit``); they lie in the pool the pass made. No figure of a width has them in it: 2 039 rows behind 100 000 tokens of the 422B had 635 MiB of them, "took 2 240" where such passes take 1 605, and every
        pass of up to 4 096 rows was priced some 450 MiB too high from then on."""
        own, cold = int(lp.get("own_peak", 0) or 0), self._took_cold()
        start, after = int(lp.get("pool_start", 0) or 0), int(lp.get("pool_after", 0) or 0)
        top, res0 = (min(int(peak_res), own) if own > 0 else int(peak_res)), int(lp.get("res_start", 0) or 0)
        if res0 <= 0 or top <= 0:
            return
        fresh, grow = start <= 0, max(0, after - start)
        beside = max(0, top - res0 - grow - (int(lp.get("returned", 0) or 0) if int(lp.get("emptied", 0) or 0) else 0))
        more = asked_bytes(int(lp.get("rows", 0) or 0), self._asked_ran)            # (booked apart, and no price of a pass that nobody asks that of)
        beside, more = max(0, beside - more), max(0, more - beside)
        after = max(0, after - more) if fresh else after
        kv, at = (min(max(0, int(staged)), after) if fresh else 0), getattr(self, "_priced_at", None)
        after -= kv
        if at is not None and fresh:
            at = (at[0], max(0, int(at[1]) - int(getattr(self, "_priced_kv", 0) or 0)))      # (the price has the staging of one layer in it: like is held against like)
        from flliper.srt import formhp_room_va as _rva

        _rva.note_beside(int(lp.get("rows", 0) or 0), beside)                      # (at every width: what the driver must have while a room whose rows stay mapped pays the pool)
        note_took(int(lp.get("rows", 0) or 0), after if fresh else None, beside if fresh else beside + grow, at, cold=cold,
                  second=ring_second_made(int(lp.get("id", 0) or 0)), kv=kv)

    def note_demand(self, rows: int, growth_bytes: int) -> None:
        """formhp-demandfit-1027: one measured prefill forward's allocation growth (kept: the last DEMAND_POINTS)."""
        if int(rows) >= MIN_SAMPLE_ROWS and int(growth_bytes) > 0:
            self.demand_points.append((int(rows), int(growth_bytes)))
            self.demand_points = self.demand_points[-DEMAND_POINTS:]

    def demand_fit(self) -> Optional[Tuple[float, float, int]]:
        key = tuple(self.demand_points)  # formhp-schedcpu-1028: the hull of these points (recomputed when they change)
        if key != self._hull_key:
            self._hull = demand_hull([(r, g / MIB) for r, g in key])
            self._hull_key = key
        return self._hull

    def _need_fn(self, hull: Optional[Tuple[float, float, int]], live: bool = True) -> Callable[[int], int]:
        """formhp-schedcpu-1028: ``fit_rows``'s price, ``effective_need_bytes(r, sample, <fit_rows' default plan>, per-row demand,
        <the module's ring_bytes>, hull)``, memoised per row count; the memo is dropped whenever any input differs from the one
        it was filled under (bit-identical: the prices are functions of these inputs only)."""
        rg = ring_bytes
        key = (self.sample, self.demand_mib_per_row, hull, _price_env_sig(), rg, _PLAN_DEFAULT, _pool_sig(), demand_line_on(),
               _tier_sig(), int(SMALL_MEASURED.get("ver", 0)), small_measured_on(), took_price_on(), _ring_sig(), _PIECE.sig(), _PASS_PRICE.sig(), price_least_on())
        if key != self._need_key:
            kept = self.__dict__.setdefault("_need_kept", {})   # nemochonk-1223: _drop_option asks under another key and back -- the prices of both stay (the last three sets beside this one)
            kept[self._need_key] = self._need_memo
            self._need_key, self._need_memo = key, kept.pop(key, None) or {}
            while len(kept) > 3:
                del kept[next(iter(kept))]
        memo = self._need_memo
        sample, mib, plan = self.sample, self.demand_mib_per_row, _PLAN_DEFAULT

        credit = _pool_credit  # formhp-pfpool-fix-1030: live (the kept pool's free bytes change with every pass), outside the memo

        def raw(r: int) -> int:
            v = memo.get(r)
            if v is None:
                v = memo[r] = _effective_raw(r, sample, plan, mib, rg, hull)
            return v

        stg = _kv_staging  # formhp-kvstage-price-1102: live (the pass prefix changes every decision), outside the memo
        # formhp-smallgraph-1108: live per decision (decide() sets _pf_ctx): the graph replay price and the own-stream split credit.
        # Review A2: a PassPriceCtx read once per decision (bucket table memoised across decisions) -- a probe is a bisect and two compares.
        # Review A3: ``live=False`` (callers outside the pass chain: the pf2 lease, kv_elastic's per-tick room prediction) prices without them.
        ctx = PassPriceCtx.of(getattr(self, "_pf_ctx", None)) if live else None
        from flliper.srt.formhp_rows import priced_rows

        used = self._pf_used = {}
        g_on = ctx is not None and not ctx.mapup

        def need(r: int) -> int:
            r = priced_rows(r)                                  # (a window of a few rows is run at the next recorded width)
            v = raw(r)
            graphed = False
            if g_on:
                gb, gsrc = ctx.graph(r)
                if gb is not None and gb < v:
                    v = gb
                    used[r] = (gb, gsrc)
                    graphed = True
                v -= ctx.credit(r)
            # formhp-smallgraph-fix-1108 F2: a REPLAY runs no pass_scope -- its breaks allocate in the general pool, never in the kept pass pool, and
            # its measured growth is general-pool growth: the kept pool's free bytes (avail holds none of them) are no credit for it
            # nemochonk-422b-1224: the kept pool pays a pass's POOL, never what the pass takes beside it (``_net_of_pool``)
            return (max(0, v) if graphed else _net_of_pool(v, r, raw, credit)) + stg(r)

        # formhp-layerpf3-1101: the price BEFORE the kept pool's credit (what the pass takes in all). The virtual window's transient per
        # row is derived from a measured sample and must not be derived from the credited price (see _virtual_window)
        need.raw = raw  # type: ignore[attr-defined]
        # v100-1225: the layer window's own derivation (a transient a row, from one sample) stands on the price it was made for, not on the passes' line
        need.before = lambda r: _effective_before(r, sample, plan, mib, rg, hull)  # type: ignore[attr-defined]
        return need

    #: formhp-widenfit-1103 v5 (review A3): the chunk-width scan's coarse grid (points over [page, cap]) -- with the refine below
    #: at most SCAN_COARSE + cap / page / SCAN_COARSE price calls (40 at 16384 / 64) instead of 256 on the scheduler thread
    SCAN_COARSE = 32

    def _scan_rows(self, avail: int, hull: Optional[Tuple[float, float, int]], search: int = 0) -> int:
        """formhp-widenfit-1102: the widest page multiple in [page, cap] whose price (the same ``_need_fn`` and budget as ``fit_rows``)
        fits; the chunk-width line compares it with the search. v5 (review A3: 256 price calls every 5 s on the scheduler thread,
        ``widen_floor`` alone 22 ms): no scan when the search already returned the cap; else top-down over a coarse grid of
        SCAN_COARSE widths from the cap (stopping at the search's width -- nothing narrower changes the metric), then page by page in
        the grid step above the first coarse width that fits. Never below ``search`` (that width passed the same budget). A feasible
        island narrower than one grid step (512 rows at 16384 / 64) can be missed -- the line then under-reports a short search, never
        invents one."""
        pg = max(1, int(self.page))
        cap = int(self.cap)
        best = max(pg, int(search))
        if best >= cap:
            return best
        need = self._need_fn(hull)
        budget = int(avail) - plan_line_mib() * MIB
        n = cap // pg
        step = max(1, -(-n // int(self.SCAN_COARSE)))
        hit = None
        k = n
        while k >= 1 and k * pg > best:
            if need(k * pg) <= budget:
                hit = k * pg
                break
            k -= step
        if hit is None:
            return best
        best = max(best, hit)
        for r in range(hit + pg, min(cap, hit + (step - 1) * pg) + 1, pg):   # the grid point hit + step x page was refused above
            if need(r) <= budget:
                best = r
        return best

    def _fit_without(self, held: int) -> int:
        """Rows a chunk could take if the held room went back now (the card's avail less the room's bytes)."""
        hull = self.demand_fit()
        return fit_rows(self.cap, max(0, int(self._avail) - int(held)), self.page, self.sample,
                        mib_per_row=self.demand_mib_per_row, fit=hull, need=self._need_fn(hull))

    def _room_topup(self, held: int, want: int, rows_fit: int, target: int, remaining: int) -> int:
        """formhp-basaltpf-1029 ROOM TOP-UP: the chunks a grow of a room ALREADY LENT (``held`` > 0) saves -- counted with a
        greedy tail of at most ``even_tiny_rows()`` rows as none (it rides a prefill graph bucket) -- when the grow is at most
        FLLIPER_FORMHP_ROOM_TOPUP_MAX_MIB; 0 = not a top-up (a new lend, too large a grow, nothing saved, or the switch off).

        Why: Basalt lends a prompt's buffers ONCE (generate.cpp lend(): the layout is carved from the loan for the whole read), so
        its next chunk is as wide as its first. Here every chunk re-measures the card, which loses ~300 MiB per 16k chunk
        (formb183l avail 5873 -> 5586 -> 5231 MiB), and the 2-chunk deadband then refused the
        214 MiB that kept the width: 16384 + 15296 + 1123 rows, the tail 928 ms + 251 ms gap. The deadband and the full-lend
        balance price a NEW lend (formb66 flapping, formhp-roomflap-1028); a top-up of a held lend is neither."""
        if held <= 0 or want <= held or not _switch("FLLIPER_FORMHP_ROOM_TOPUP"):
            return 0
        cap_mib = _env_num("FLLIPER_FORMHP_ROOM_TOPUP_MAX_MIB", 2048.0)
        if (want - held) > cap_mib * MIB:
            return 0
        tiny = even_tiny_rows()
        rem = max(0, int(remaining))
        return max(0, chunks_eff(rem, max(int(rows_fit), self.page), tiny) - chunks_eff(rem, max(int(target), self.page), tiny))

    def _room_saves(self, held: int, target: int, remaining: int) -> int:
        """formhp-hostslots2-1027: prefill chunks a room for ``target``-row chunks saves over the ``remaining`` rows against
        the chunk the card takes without the held room."""
        return saved_chunks(remaining, self._fit_without(held), max(int(target), self.page), self.page)

    def note_forward(self, forward_ct: int, rows: int, reqs: Optional[int] = None) -> None:
        """The scheduler reports every extend forward's real row count (``batch.extend_num_tokens``) and, since
        formhp-pleconv-1028, its request count (``len(batch.reqs)``)."""
        self._ran = (int(forward_ct), int(rows))
        self._ran_reqs = None if reqs is None else max(1, int(reqs))
        self._rebook_hold_to_ran(int(rows))
        self._pend = None   # an extend launched: the pending decision is this pass (its price is the hold from here)
        try:  # formhp-roomkeep-1103: FEATURE-EFFECT room-churn -- the room ms / changes since the previous pass are this pass's price
            from flliper.srt import formhp_room_churn_effect as _rcfx

            _rcfx.note_pass(int(rows))
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    def _pending_decision_rows(self) -> int:
        """formhp-overbook-1107 (review A1): the rows of the width ``decide`` made in this scheduler iteration whose pass has not launched
        (``_pend``); 0 when switched off, when none is pending, or when the room is in the PAIR state (grown for a decision, no extend forward since,
        no batch in hand: the chunk it was lent for is not running -- the pair branch of ``_note_room_shrink`` releases that hold, so it cannot also be
        a pass to protect)."""
        try:
            if not _switch("FLLIPER_FORMHP_GIVEBACK_PASS_NEED") or self._pend is None:
                return 0
            g = self._grow_ct
            if g is not None and (self._ran is None or int(self._ran[0]) <= int(g)):
                return 0
            if self._pend_t is not None and float(self.clock()) - float(self._pend_t) > PENDING_BRAKE_S:
                self.pend_brakes += 1
                logger.warning("FORMHP-GIVEBACK-PASS BRAKE: the decided width of %d rows was pending %.1f s with no launch, no refusal event and no non-extend "
                               "iteration -- dropped by the %.0f s brake (an event was missed; brakes=%d, formhp-overbook-1107)", int(self._pend),
                               float(self.clock()) - float(self._pend_t), PENDING_BRAKE_S, self.pend_brakes)
                self._pend = None
                return 0
            # formhp-vramhaus-1108 EVEN-PEND (230v7x2: "keep 10578 MiB for a 16384-row chunk (fits 14912 ...) card free 6805 MiB
            # - keep 1024 - next chunk 5774 MiB pays no row back yet" for 31 s, 6.5 GiB driver-free beside it): CHUNK-EVEN ran the chain at 14912 rows
            # (rest 134129 = 9 equal parts) while this returned the decided 16384 -- wider than the kept pool's lend (rows_max 14912), so the price
            # was a WIDEN's (pool credit 171 MiB instead of the packed 3742 MiB). The pending pass is the width that runs.
            pr = self._pend_run
            if pr is not None and int(pr[0]) == int(self._pend) and 0 < int(pr[1]) < int(self._pend):
                return int(pr[1])
            return max(0, int(self._pend))
        except Exception:  # noqa: BLE001 -- unreadable: no pending pass
            return 0

    def decode_started(self, why: str = "") -> None:
        """formhp-refillfix-1112: a decode began. Prefill and decode never run at the same time, so no pass is in flight at a decode start: the decision a pass has not run under goes (``clear_pending``)
        AND the chunk hold goes (``_release_unrun_hold``) -- the hold of a decided pass that never ran and equally the hold of a pass that has finished (``decide`` holds it until the NEXT decide,
        nothing released it at a pass's end). Left standing it is the ledger's 'open prefill chunk need' and lifts the driver-room line of every mapping in the decode: boots E4b / V1
        (13.11.) 'FORMHP-DRVROOM REFUSED a 8 MiB mapping beside 925 MiB driver-free ... under the floor 656 MiB + the open prefill chunk need beyond the room 462 MiB = 1118 MiB' -> 'FORMHP-SEATS MAP
        FAILED ... tms_set_spans ... (rc=-12)' (rc -12 = d_seat_vram.ROOM_REFUSED_RC, not ENOMEM). Never raises."""
        had = self._pend is not None
        self.clear_pending(why)
        try:
            from flliper.srt import formhp_vram_ledger as _fvl_m

            held = _fvl_m.held_mib(CHUNK_HOLD_NAME)
        except Exception:  # noqa: BLE001 -- no ledger: nothing held
            held = None
        self._release_unrun_hold()
        if had:
            self.pend_expired = int(getattr(self, "pend_expired", 0) or 0) + 1
        if held is not None and held > 0.0:
            self.decode_holds_released = int(getattr(self, "decode_holds_released", 0) or 0) + 1

    def pend_live(self) -> bool:
        """formhp-handback-pending-1202 (477): a decided pass that has not run stands and is still valid -- the rules of ``_pend_price_floor`` (not
        expired by a decode that started after the decision, not older than the brake). The hand-back tick asks it: such a pass is a prefill in
        hand although no request waits in the queue any more. Never raises."""
        try:
            if self._pend is None or int(self._pend) <= 0:
                return False
            if pend_expiry_on() and getattr(self, "_pend_dseq", None) is not None and int(self._pend_dseq) != int(DECODE_SEQ[0]):
                return False
            if self._pend_t is not None and float(self.clock()) - float(self._pend_t) > PENDING_BRAKE_S:
                return False
            return True
        except Exception:  # noqa: BLE001 -- an instrument on the give path: no hold
            return False

    def _pend_price_floor(self, raw: bool = False) -> int:
        """formhp-vramnext-1111 F: the decided-not-yet-run pass keeps its price in front of ANY give-back -- also while the room is in the PAIR
        state (``_pending_decision_rows`` lets that case go unpriced until an extend forward ran; boot 024731 died on exactly that:
        CHUNK-FIT rows=15808 decided -- seconds later the 0-row give-back returned 8140 MiB of the standing room although the decided pass
        needed its price: "give 1740 MiB (was 9880) for a 0-row chunk (fits 15808, remaining -19)", 1-2 s later torch OOM 120 MiB with 3 MiB
        free). The pending decision's price (EVEN: the run width ``_pend_run`` pays, same rule as ``_pending_decision_rows``), bytes; the
        PENDING_BRAKE_S brake inside ``_pending_decision_rows`` stays the net -- when it drops the decision, this floor is 0 too. Never raises."""
        try:
            if self._pend is None:
                return 0
            if (not raw and pend_expiry_on() and getattr(self, "_pend_dseq", None) is not None and int(self._pend_dseq) != int(DECODE_SEQ[0])):
                return 0                          # formhp-refillfix-1112: a decode started after this decision: it is expired (the read filter of the single decision)
            if self._pend_t is not None and float(self.clock()) - float(self._pend_t) > PENDING_BRAKE_S:
                return 0                          # the brake's own net: an ancient decision without any event no longer holds the room
            pr = self._pend_run
            rows = int(pr[1]) if (pr is not None and int(pr[0]) == int(self._pend) and 0 < int(pr[1]) < int(self._pend)) else int(self._pend)
            if rows <= 0:
                return 0
            return int(effective_need_bytes(rows, self.sample, mib_per_row=self.demand_mib_per_row, fit=self.demand_fit()))
        except Exception:  # noqa: BLE001 -- an instrument on the give path
            return 0

    def _note_pass_hold(self, ex: Any, held_for_pass: bool) -> None:
        """formhp-overbook-1107 (review H4, instrument): rows the give-back keeps lent ONLY for the pass in front of it make the hand-back record's
        ``return_ms`` (prefill end -> the last lent row back) include that pass's run time. The record gets ``t_pass_held0`` at the first such step and
        ``pass_held_ms`` at the first step after it that is not held for a pass; FORMHP-ROOM-HANDBACK prints ``pass_held_ms`` and ``return_net_ms`` =
        return_ms less that hold, so the pass and the return are two numbers. Never raises."""
        try:
            hb = getattr(ex, "_handback", None)
            if not isinstance(hb, dict):
                return
            import time as _tm

            now = _tm.monotonic()
            if held_for_pass:
                hb.setdefault("t_pass_held0", now)
                hb["pass_held_open"] = True
            elif hb.get("t_pass_held0") is not None and hb.get("pass_held_open"):
                hb["pass_held_ms"] = (now - float(hb["t_pass_held0"])) * 1e3
                hb["pass_held_open"] = False
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    def release_refused(self, why: str = "") -> bool:
        """formhp-overbook-1107 (review of 8fdf956da: everything on the EVENT, never on a clock): the admission refused the request this iteration's
        width was decided for and nothing else was added (``Scheduler._get_new_batch_prefill_raw`` -> ``formhp_scheduler_hooks.note_admit_refused``). The pass
        price stops standing in front of the room's give-back NOW (same pass), and the hold of the chunk that will not run goes with it. True = a pending
        decision was released (the caller then asks the executor for a safe point so the return does not wait for a tick)."""
        if self._pend is None:
            return False
        self._pend = None
        self.pend_refusal_releases += 1
        self._release_unrun_hold()
        return True

    def clear_pending(self, why: str = "") -> None:
        """formhp-overbook-1107 (review A1): the iteration's batch is no extend (decode / empty) or the adder refused the decided request -- nothing launches
        under the decision, its price no longer stands in front of a give-back. Called by ``handback_pre_run`` (every solo iteration) and by the prefill path's
        refusal. Never raises."""
        self._pend = None

    def _rebook_hold_to_ran(self, rows: int) -> None:
        """formhp-overbook-1107 (230v7d: ``CHUNK-FIT rows=6848 need=5030`` held as the pass's booking, the pass that ran was 199 rows --
        "booked=36928 > NVML total 32607"): the hold names what THIS pass takes. It is priced for the decided width; a pass that carries fewer rows
        (the adder fills only the requests it admits) is booked at the price of the rows that run -- never above the decided hold. A pass of the
        decided width or more keeps its hold. ``FLLIPER_FORMHP_GIVEBACK_PASS_NEED=0`` = as before. Never raises."""
        if int(rows) <= 0 or not _switch("FLLIPER_FORMHP_GIVEBACK_PASS_NEED"):
            return
        try:
            from flliper.srt import formhp_vram_ledger as _fvl

            cur = _fvl.held_mib(CHUNK_HOLD_NAME)
            if cur is None:
                return
            decided = self._pend if self._pend is not None else (self._last[0] if self._last is not None else None)
            if decided is None or int(rows) >= int(decided):
                return   # review H1: compare ROWS (a pass of the decided width keeps its hold whatever the price function says now)
            # nemochonk-1219 (p8c): under a plan with a fixed pass post a replayed graph is priced at its BUCKET (the recorded width holds the
            # memory whatever rows it carries), as the decision booked it
            need = effective_need_bytes(self._hold_rows(int(decided), int(rows)) if self._pass_post_mib() > 0.0 else int(rows), self.sample,
                                        mib_per_row=self.demand_mib_per_row, fit=self.demand_fit())
            if 0 < need < float(cur) * MIB:
                try:  # nemochonk-1219 (p6): the net of the DECIDED width does not carry over to a pass that runs inside the kept pool -- its price is
                    # net of the pool's credit (additive beside the kept scope). One that still starts a fresh pool keeps the decision's net (p6b: the
                    # ledger caps it by the live scopes; the credit of the re-priced width is not known here)
                    from flliper.srt import formhp_pfpool as _pp_net

                    if _pp_net.ledger_fresh_net_bytes(int(rows), int(need)) <= 0:
                        _pp_net._ledger_net(0)
                except Exception:  # noqa: BLE001 -- an instrument
                    _fvl.pass_net(0.0)
                _fvl.hold(CHUNK_HOLD_NAME, need / MIB, lent=True)
                self._book_way()
                self._held_ran = int(need)
                self._name_missed(int(rows))
                self.rebooked_holds = int(getattr(self, "rebooked_holds", 0) or 0) + 1
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    #: launches that carried more rows than their pass was foreseen with
    wider_launches = 0

    def book_launch(self, rows: int) -> bool:
        """ds41-1229: the batch is built and carries ``rows`` rows; whatever was foreseen of it, the hold is what THIS pass takes, before anybody asks it how much room the pass needs (the lent rows go back for it a
        step later, ``formhp_scheduler_hooks._lend_before_prefill``). The hold of a decision is the price of the rows the first request was expected to read (:meth:`_carried_hold`): an expectation, from a match
        made before the admission's own. A pass that carries fewer is re-booked when it launches (:meth:`_rebook_hold_to_ran`); for one that carries more nobody did it, and the lent rows stood in its way.
        -> True = it was booked anew. Never raises."""
        try:
            b = self._booked_as
            if b is None or self._pend is None or int(rows) <= int(b[3]):
                return False
            ctx, width, eff, hold_rows, hold_b = b
            hull = self.demand_fit()
            need, at = (int(eff), int(width)) if int(rows) >= int(width) else self._carried_hold(int(width), int(eff), hull, int(rows), False, bool(self._decided_drop))
            if int(rows) > int(width):
                need, at = max(int(eff), int(effective_need_bytes(int(rows), self.sample, mib_per_row=self.demand_mib_per_row, fit=hull))), int(rows)
            need = max(int(need), int(hold_b))
            self._book_pass(ctx, int(width), int(eff), int(at), need)
            self._book_way()
            self._name_missed(int(at))
            self._booked_as = (ctx, int(width), int(eff), int(at), need)
            self.wider_launches += 1
            if self.wider_launches <= 8 or self.wider_launches % 64 == 0:
                logger.warning("FORMHP-CHUNK-FIT LAUNCH the pass reads %d rows, %d were foreseen: booked at %d MiB instead of %d before it launches, the lent rows go back for that (no. %d; the forecast took "
                               "something for cached that the admission does not)", int(rows), int(hold_rows), need // MIB, int(hold_b) // MIB, self.wider_launches)
            return True
        except Exception as exc:  # noqa: BLE001 -- the decision's hold stands, by name
            _named_swallow("the launch's booking", exc, "the decision's hold stands")
            return False

    def _note_refused(self, rows: int, n: int) -> None:
        """ds41-1227: in the pass of ``rows`` rows that just ended the card refused ``n`` allocations. Somebody caught them and the pass came through, but it took more than the card had, whatever its price says:
        this prompt's next one is narrower -- by the hard line's bytes at the price of a row, between an eighth and a half --, and no width counts as one that ran before. (Start 44, 27.12.: 30 of them in eight
        pieces of 7 767 rows, every piece as wide as the last, the thirty-first was the server's end.)"""
        page = max(1, int(self.page))
        price = self._need_fn(self.demand_fit())
        raw, lo = getattr(price, "raw", price), max(1, int(rows) // 2 // page)
        hi = max(lo, int(rows) * 7 // 8 // page)
        less = int(raw(int(rows))) - hard_line_mib() * MIB
        while lo < hi:
            m = (lo + hi + 1) // 2
            lo, hi = (m, hi) if int(raw(m * page)) <= less else (lo, m - 1)
        self._good, self._good_credit = None, 0
        self._refused_cap = (self.half_read, lo * page)
        logger.warning("FORMHP-CHUNK-FIT the card refused %d allocation(s) in the pass of %d rows: the next piece of this prompt is at most %d wide, and none counts as one that ran before", int(n), int(rows), lo * page)

    def _refused_width(self) -> Optional[int]:
        """The widest pass behind a refused allocation; None = none was refused in this prompt."""
        c = self._refused_cap
        if c is not None and c[0] != self.half_read:
            c = self._refused_cap = None
        return None if c is None else int(c[1])

    def measure_open(self, rows: int) -> bool:
        """FORMHP-SHORT-REST: a pass of more than ``rows`` rows has run since the last decision, and what it took has not been taken down."""
        return self._last is not None and self._ran is not None and int(self._ran[0]) > int(self._last[2]) and int(self._ran[1]) > int(rows)

    def measure_now(self, forward_ct: int) -> bool:
        """.. it is, now: the same step the next decision would begin with. True = taken down (or there was nothing to learn), False = its pass has not run."""
        import torch

        return self._collect(torch, int(forward_ct)) is not False

    def short_rest(self, rows: int, width: int) -> None:
        """FORMHP-SHORT-REST: a pass of ``rows`` rows goes without a decision. What a decision leaves behind for others is set here; the measurement of a short pass in front of it is closed unread (it teaches a
        decision nothing, and the next one opens its own)."""
        if self._last is not None and self._ran is not None and int(self._ran[0]) > int(self._last[2]):
            if self._watch is not None:
                PW.close(self._watch)
            self._last = self._watch = self._vw = None
            self.__dict__.pop("_last_stage", None)
        self.pass_rest, self.last_width = int(rows), int(width)
        self._pend = self.pipeline_cap_bytes = None
        self.last_room_grow = False
        self._book_way()                                         # (ds41-1229: its need was reckoned by the threshold of now, not by the last decision's)
        self._asked_ran = False                                  # (nobody who asks for log probabilities goes without a decision)

    def _keep_out(self, torch: Any, watch: Any, ran: Optional[Tuple[int, int]], ct0: int) -> bool:
        """Since the decision a prompt was computed in wide pieces or through all cards (:func:`_other_passes`): what was measured is that memory, whatever passes ran since -- or nothing, where a pass found its tokens
        computed. It teaches no price, no floor, and no rest beside the next passes; the readings are closed, so that the next pass has its own. What was booked for it is not touched: the pieces and the pipeline have said
        what they take themselves (``Middle._book``, the stage's room).

        WHY: 102 499 tokens through all cards were "a pass of 8038 rows took 3672 MiB, 559 over its booking", a piece of 43 156 tokens "5141 MiB at 8092 rows"; 1 178 MiB stayed free beside every pass to the end of that run
        instead of 372. And "8032 rows took 0 MiB" is a width that is known to fit wherever that one ran."""
        rows, n = 0 if ran is None or ran[0] <= ct0 else int(ran[1]), _SA.refused(torch) - int(self._refused0)
        if n > 0 and rows >= max(MIN_SAMPLE_ROWS, self.page):
            self._note_refused(rows, n)
        _alloc, peak_res = self._peaks(torch, watch)
        grown = max(0, int(peak_res) - int(getattr(self, "_watch_res0", None) or getattr(self, "_res0", None) or peak_res))
        if rows:
            self._note_low(rows, grown)
        self._took_cold()                                       # (its cold experts are counted off, or the next pass would have streamed them)
        self._vw_drop("the prompt was computed another way (FORMHP-PD)")
        try:
            from flliper.srt import formhp_pfpool as _pp

            _pp._pass_peak_close()                              # (what the upper blocks took of a pool is no pass of all blocks, either)
        except Exception:  # noqa: BLE001 -- no pool module: no reading of its own to close
            pass
        s = OTHER_PASS_STATS
        s["kept_out"] += 1
        if s["kept_out"] == 1 or s["kept_out"] % 256 == 0:
            logger.info("FORMHP-CHUNK-FIT a pass of %d rows is kept out of the prices (%d MiB taken; no. %d): its prompt goes in wide pieces or through all cards, and that memory is not this width's; sample stays %s, "
                        "%.0f MiB stay free beside the next passes", rows, grown // MIB, s["kept_out"], "none" if self.sample is None else f"{self.sample[1] // MIB} MiB at {self.sample[0]} rows", _rest.pass_rest_mib())
        return True

    def _collect(self, torch, forward_ct: int) -> bool:
        """Takes the pending sample only when a forward ran since the decision (formb33: decide() runs several times
        per pass, and a window without a forward measured 790 MiB 'at 4928 rows'). False = keep the pending window."""
        if self._last is None:
            _staged_ran()                                        # what passes without a decision staged (FORMHP-SHORT-REST) is no part of the next one's: 79 rows left 58 MiB here, and they came off its peak
            return True
        _decided, a0, ct0 = self._last
        if forward_ct <= ct0:
            return False
        staged = _staged_ran()  # formhp-kvstage-price-1102: the pass's own staging bytes (measured from the staged tensors), out of every peak below
        if staged > 0:
            try:
                from flliper.srt import formhp_kvstream as _ks_sl

                _pr = int(_ks_sl.priced())
                _key = (staged >> 20, _pr >> 20)
                if _key != getattr(self, "_staging_said", None) or staged > _pr:
                    self._staging_said = _key
                    (logger.error if staged > _pr else logger.info)(_ks_sl.staging_line(_pr, staged))
            except Exception:  # noqa: BLE001 -- an instrument
                pass
        self._last = None
        stage = bool(self.__dict__.pop("_last_stage", False))   # (475) the decision launched the 5090's block of a PF2b stage pass
        watch, self._watch = self._watch, None
        ran = self._ran
        other0 = self.__dict__.pop("_other0", None)
        if other0 is not None and _other_passes() != int(other0):
            return self._keep_out(torch, watch, ran, int(ct0))
        if (ran is not None and ran[0] > ct0 and SMALL_MEASURED_MIN_ROWS <= int(ran[1]) < MIN_SAMPLE_ROWS):
            self._note_small_pass(torch, watch, a0, int(ran[1]), _staged_booked(int(staged)))  # formhp-roomsmall-1104: the small pass's measured card growth
            watch = None  # read and closed there
        if ran is None or ran[0] <= ct0 or ran[1] < max(MIN_SAMPLE_ROWS, self.page):
            self._vw_drop("no prefill forward of a measurable size since the decision")
            return True  # no prefill forward of a measurable size since the decision: nothing to learn
        rows = ran[1]
        n = _SA.refused(torch) - int(self._refused0)
        if n > 0:
            self._note_refused(int(rows), n)
        # (476) the mark of the DECISION misses the episode's first stage pass: it is decided before the episode is READY ("READY IN THE SEAM ... the
        # pass that follows is the episode's first stage pass"). Z1E97 (40dc1758c2 = (475)) 02.12.: "source=measured 6844 MiB at 245760
        # rows" stood 39 s BEFORE the first "kept out" line (the second stage pass), and the crash came again
        # ("give 166 MiB (was 12588)", "VRAMLEDGER OOM ... tried 84 MiB with 3 MiB free ... (FORMHP-CHUNK-FIT need) 398"). So the pass that RAN decides
        # too: wider than any pass this fit can decide (the scheduler's chunk, ``cap_max``), or collected while an episode is READY (the first stage pass is collected by the
        # decision of the second).
        if not stage and stage_pass_no_learn_on() and (int(rows) > int(getattr(self, "cap_max", self.cap)) or _stage_pass_now()):
            stage = True
        vw, self._vw = self._vw, None
        if vw is not None:
            # formhp-layerpf2-1031: a virtual window ran. Its measured peak is compared with its price (the overshoot is learned) and the pass is
            # kept OUT of the sample, the floor and the demand hull: its per-row peak is lower by construction (K ranges) and would under-price
            # every ordinary chunk after it
            try:
                from flliper.srt import formhp_layerpf as _lpf

                peak_alloc, peak_res = self._peaks(torch, watch)
                if _switch("FLLIPER_FORMHP_LAYERPF_GROSS_PEAK"):
                    # formhp-pbmin-1104 B1 (230bl: all 35 window passes "FORMHP-LAYERPF measured pred=2976-4204 MiB peak=0 MiB
                    # ratio=0.00"; PDFLIP-VRAM-PEAK of the same passes: transient 1548 MiB at 5517 rows, reserved +48 MiB; the kept pool's credit 4367-4370
                    # MiB): the measurement took the kept pool's credit off the TENSOR growth -- allocations inside the kept pool are allocated bytes too,
                    # so growth - credit <= 0 for every window inside the pool and the basis never left "sequential-sample (transient x2)". Both sides
                    # GROSS now: the price with its credit added back, the peak = max(allocated, reserved growth) of the pass less its staging. The
                    # measured window is the wavefront basis of the next price (``self.wf_sample``). FLLIPER_FORMHP_LAYERPF_GROSS_PEAK=0 = the old reading.
                    measured, into = window_peak_bytes(int(peak_alloc), int(a0), int(peak_res), getattr(self, "_watch_res0", None) or getattr(self, "_res0", None),
                                                       int(staged), int(getattr(self, "_free0", 0) or 0))
                    cr = int(vw.get("credit", 0) or 0)
                    # review F1: the margin learns the card side too -- max(tensors, the reserved growth beyond the pool + the pool's credit) against the
                    # gross price (a pool that grew inside its credit is an overshoot); the basis below keeps the tensor-side ``measured``
                    res_net = window_res_net_bytes(int(peak_res), getattr(self, "_watch_res0", None) or getattr(self, "_res0", None), int(staged))
                    meas_learn = max(int(measured), int(res_net) + cr)
                    _lpf.learn(int(vw["pred"]) + cr, int(meas_learn), int(vw["avail"]) + cr, NEAR_OOM_MIB * MIB, into_line=into,
                               margin_at_plan=vw.get("margin"))
                    self._wf_note(int(rows), int(measured))
                    # v4 V3-1: a fresh-pool window measured on the card side (reserved growth) without a trip lifts the sample-peak floor
                    if bool(vw.get("fresh")) and not into and int(res_net) > 0 and int(_lpf.learn_state().get("trip", 0) or 0) == 0:
                        if not self._wf_fresh_measured:
                            logger.info("%s fresh-pool window measured: %d rows, K=%s, card side %d MiB (reserved growth %d + credit %d) -- the "
                                        "sample-peak floor lifts (formhp-pbmin-1104 v4)", _lpf.MARK, int(rows), vw.get("k"), int(meas_learn) // MIB,
                                        int(res_net) // MIB, cr // MIB)
                        self._wf_fresh_measured = True
                    return True
                # formhp-layerpf-seq-1102 v2 (review 3): the measured peak was ``reserved peak - allocated at the start`` -- it holds the
                # whole start cache (4292 MiB in 230w) while the price is net of the kept pool's credit and of the cache ``avail`` already
                # counts; the margin learned from it (6978 MiB) could never decay. Both on ONE basis now: the pass's tensor demand
                # (allocated peak - allocated at the start) against the price GROSS (its credit added back) -- ``learn`` gets both net of the
                # same credit, so the overshoot is the transient the price missed. FLLIPER_FORMHP_LAYERPF_LEARN_BASIS=0 = the old pair.
                if _switch("FLLIPER_FORMHP_LAYERPF_LEARN_BASIS") and int(peak_alloc) > int(a0):
                    cr = int(vw.get("credit", 0) or 0)
                    # Review 5 (SHOULD): the INTO-the-line trip is a question about the CARD -- the reserved growth of the pass (reserved
                    # peak - reserved at the decision) against the driver-free bytes it started with less the near-OOM line; the margin keeps
                    # the allocated basis
                    into = None
                    if int(getattr(self, "_res0", 0) or 0) > 0 and int(getattr(self, "_free0", 0) or 0) > 0:
                        into = (int(peak_res) - int(self._res0)) > int(self._free0) - NEAR_OOM_MIB * MIB
                    grown = max(0, int(peak_alloc) - int(a0))
                    _lpf.learn(int(vw["pred"]), max(0, grown - min(staged, grown) - cr), int(vw["avail"]), NEAR_OOM_MIB * MIB, into_line=into,
                               margin_at_plan=vw.get("margin"))
                else:
                    _lpf.learn(int(vw["pred"]), int(peak_res) - int(a0) - min(staged, max(0, int(peak_res) - int(a0))), int(vw["avail"]), NEAR_OOM_MIB * MIB)
            except Exception as exc:  # noqa: BLE001 -- an instrument of the price; the windows trip then
                logger.warning("FORMHP-LAYERPF measurement of the window failed: %s: %s", type(exc).__name__, exc)
                try:
                    from flliper.srt import formhp_layerpf as _lpf

                    _lpf.boot_release("measurement of the window failed")
                    _lpf.fallback("unmeasured window")
                except Exception:  # noqa: BLE001
                    pass
            return True
        # formhp-perf-1027 (formb80: "FORMHP-CHUNK-FIT rows=8129 cap=16384 need=3060 MiB avail=2021 MiB" -> CUDA
        # OOM, server dead): the 8129-row chunk was issued by a decision taken WITH the chunk room held (avail 3543 MiB);
        # a later decision without it (rows=2496, avail ~2272 MiB, not re-logged) replaced the record before that chunk ran,
        # so the floor became (8129 rows, 2272 MiB) and the next decision at 2021 MiB (>= 2272 - GOOD_SLACK) re-issued
        # 8129 rows. The floor is (rows, avail) of ONE decision: only rows that this recorded decision could issue
        # (rows <= its own rows) are paired with its avail; a larger chunk came from an earlier decision with more room
        # and teaches nothing about this avail.
        # formhp-pfpartial-1031 FLOOR ROOM: the floor keeps the ROOM of that decision (avail + the kept pass pool's credit),
        # never avail alone -- see decide()
        if stage and not _PIECE.over(int(rows)):
            STAGE_PASS_STATS["kept_out"] = int(STAGE_PASS_STATS["kept_out"]) + 1
            if int(STAGE_PASS_STATS["kept_out"]) == 1:
                logger.info("FORMHP-CHUNK-FIT a PF2b stage pass (%d rows) is kept out of the sample, the floor and the demand hull -- it is the 5090's block of the "
                            "episode, not a pass of today's path; sample stays %s (said once a boot, counted: formhp_chunk_fit.STAGE_PASS_STATS; %s=0 = learned as "
                            "before; formhp-pf2b-stagepass-nolearn-1202)", int(rows),
                            "none" if self.sample is None else f"{self.sample[1] // MIB} MiB at {self.sample[0]} rows", STAGE_PASS_NO_LEARN_ENV)
        if not stage and rows <= int(_decided) and n <= 0 and (self._good is None or rows > self._good[0]
                                                    or self._decided_room < self._good[1]):
            self._good = (rows, int(self._decided_room))
            self._good_credit = int(self._decided_credit)
            self._good_reqs = int(self._ran_reqs or 1)
        # formhp-oomab2-1027 (formb81 line 8257: "measured 2438 MiB at 16384 rows" for a chunk that peaked at 40490 MiB allocated,
        # line 8247): the global peak counter is re-based by PDFLIP-VRAM-PEAK at every extend start / window end and by the
        # DFlash draft producers mid-forward -- the peak is read from this decision's watch, which folds every such re-base
        peak_alloc, peak_res = self._peaks(torch, watch)
        grown = int(peak_res) - int(getattr(self, "_watch_res0", None) or getattr(self, "_res0", None) or peak_res)
        self._note_low(int(rows), grown)
        if not stage and _rest.missed() is None:      # main-1224: what a pass takes over its booking is what has to stay free beside the next one
            _rest.note_pass(int(rows), getattr(self, "_booked_mib", None), max(0, grown) / float(MIB))
        peak0 = int(peak_res) - int(a0)
        peak = peak0 - min(staged, max(0, peak0))  # formhp-kvstage-price-1102: the staging is priced on its own, never learned into the sample (review 9: at most the peak)
        try:  # formhp-pfpool-outside-1030: a pool pass ran under this decision -> its card bytes beyond the pool are learned
            from flliper.srt import formhp_pfpool as _pp

            if int(_pp.last_pass()["id"]) > int(getattr(self, "_pool_pass_id0", 0) or 0):
                # formhp-w64f1-1103: the RAW peak -- the staging sits in the pass pool's growth, note_outside takes it off there exactly once
                _pp.note_outside(int(peak_res), int(getattr(self, "_side_books0", 0) or 0), staged=int(staged),
                                 res_decision=getattr(self, "_watch_res0", None) or getattr(self, "_res0", None),
                                 swap_book=getattr(self, "_side_swap0", None))  # formhp-swapbook-1102
                if not stage:
                    self._note_took_pool(_pp.last_pass(), int(peak_res), _staged_booked(int(staged)))              # qwen-1224 FORMHP-TOOK-PRICE
                    if _rest.missed() is not None:                                    # (behind the reading above: it closes the pass's own watch, and its trace names who took what)
                        self._note_missed(int(rows), grown, int(getattr(self, "_pool_pass_id0", 0) or 0))
        except Exception:  # noqa: BLE001 -- an instrument of the price; the price keeps its last value
            pass
        # formhp-paketr-1103 (package R 5a): the sample is what the pass took (max(tensors, reserved growth)), not peak - allocated_at_decision
        # (that held the whole start cache: 7391 MiB "at 4096 rows" in ..._1103_124411 for a 3670-MiB pass). The pool pass's own peak / start come
        # from ``note_outside`` above (it reads and closes the pass's watch).
        try:
            res_base = getattr(self, "_watch_res0", None) or getattr(self, "_res0", None)
            if probe_clean_on():
                own = res_start = None
                try:
                    from flliper.srt import formhp_pfpool as _pp_pr

                    lp = _pp_pr.last_pass()
                    if int(lp.get("id", 0)) > int(getattr(self, "_pool_pass_id0", 0) or 0):
                        own, res_start = int(lp.get("own_peak", 0) or 0) or None, int(lp.get("res_start", 0) or 0) or None
                except Exception:  # noqa: BLE001 -- no pool module: the decision's window alone
                    pass
                cp, tens, grown = clean_probe_bytes(int(peak_alloc), int(a0), int(peak_res), res_base, own, res_start)
                if cp is None:
                    _probe_line(rows, "blocked", 0, peak0, tens, 0, max(0, int(peak0) - tens), int(staged), "no reserved base at the decision")
                else:
                    _probe_line(rows, "tensors" if tens >= grown else "reserved-growth", int(cp), int(peak0), tens, grown,
                                max(0, int(peak0) - int(cp)), int(staged))
                    peak0 = int(cp)
                    peak = peak0 - min(staged, max(0, peak0))
            else:
                _probe_line(rows, "blocked", 0, peak0, max(0, int(peak_alloc) - int(a0)), 0, 0, int(staged), "switch off (FLLIPER_FORMHP_CHUNK_PROBE_CLEAN=0)")
        except Exception as _e_pr:  # noqa: BLE001 -- the old basis (the over-booking side), named
            _named_swallow("clean probe", _e_pr, "the sample keeps the old basis")
        try:  # formhp-prefill-1027: the tensor demand of this chunk (allocation growth), the small-chunk price's per-row term
            grow0 = int(peak_alloc) - int(a0)
            grow = grow0 - min(staged, max(0, grow0))
            if grow > 0 and not stage:
                self.note_demand(rows, grow)  # formhp-demandfit-1027
                _first_chunk_line(self, int(rows), int(grow))  # §29
                u = grow / float(MIB) / float(rows)
                self.demand_mib_per_row = u if self.demand_mib_per_row is None else max(self.demand_mib_per_row, u)
        except Exception:  # noqa: BLE001 -- the floor prices it
            pass
        # formb53: tail chunks (2176/1984/1472 rows) each 'measured' ~6 GB -- the fixed part (allocator cache, ring) dominates
        # a small chunk, so its per-row ratio rose with every smaller chunk and the next decision shrank to 64 rows. Only a
        # chunk at least SAMPLE_KEEP_FRAC of the sampled rows may raise the per-row cost; a smaller one never sets the slope.
        # (formb54: max_memory_ALLOCATED instead saw 1323 MiB for a 15616-row chunk that needs ~6 GB -> 16k rows -> OOM.)
        learned = None
        if peak > 0 and not stage and self.need_mem is not None:
            learned = self._learn_need(int(rows), int(peak))
        if self._ways_told is not None and not stage:
            self._ways_told = max(int(self._ways_told), int(rows))                   # (FORMHP-PASS-WAYS: so wide a pass is known these ways)
        if learned if learned is not None else (peak > 0 and not stage and (
                self.sample is None or (rows >= SAMPLE_KEEP_FRAC * self.sample[0] and peak / rows > self.sample[1] / self.sample[0])
                or rows > self.sample[0] and peak > self.sample[1])):
            self.sample = (rows, peak) if learned is None else self.need_mem.price()
            try:  # formhp-layerpf2-1031: the largest range / ranges of the pass this sample came from
                from flliper.srt import formhp_layerpf as _lpf

                lp = _lpf.last_pass()
                self.sample_ref = (int(lp["rmax"]), int(lp["k"])) if int(lp["rows"]) == int(rows) else None
            except Exception:  # noqa: BLE001
                self.sample_ref = None

    # -- qwen-uebertrag-1223 FORMHP-CHUNK-NEED ------------------------------------------------------------------------------------------------
    @staticmethod
    def _cpu_tier_count() -> int:
        """Experts in host RAM now (the tier map's host mirror); 0 = not the Form B host."""
        try:
            from flliper.srt.formhp_placement import TIER_CPU
            from flliper.srt.formhp_worker_forward import get_formhp_host_runtime

            tabs = getattr(get_formhp_host_runtime().tier_map, "_host_tabs", None)
            tier_of = tabs[0].numpy() if hasattr(tabs[0], "numpy") else tabs[0]
            return int((tier_of == TIER_CPU).sum())
        except Exception:  # noqa: BLE001
            return 0

    # -- qwen-1226 FORMHP-PASS-WAYS -----------------------------------------------------------------------------------------------------------------
    #: what a pass's price stands on, in this object ..
    _WAYS_FIELDS = ("sample", "sample_ref", "demand_mib_per_row", "demand_points", "need_mem", "wf_sample", "_wf_trow", "_wf_fresh_measured", "_good", "_good_credit", "_good_reqs", "_ways_told")

    def _ways_take(self) -> Dict[str, Any]:
        """.. and in this module: copies of all of it."""
        import copy

        return {"fields": {n: copy.deepcopy(getattr(self, n)) for n in self._WAYS_FIELDS if hasattr(self, n)},
                "took": copy.deepcopy(TOOK), "seed": copy.deepcopy(TOOK_SEED), "short": list(SHORT_TOOK), "small": copy.deepcopy({k: v for k, v in SMALL_MEASURED.items() if k != "ver"})}

    def _ways_put(self, kept: Optional[Dict[str, Any]]) -> None:
        """What was measured these ways before; None = nothing: the last price dearer, nothing known about narrow passes, no pass that is known to fit."""
        from flliper.srt import formhp_pass_ways as W

        TOOK.clear()
        TOOK_SEED.clear()
        SHORT_TOOK.clear()
        ver = int(SMALL_MEASURED.get("ver", 0)) + 1                              # the price memo's key
        SMALL_MEASURED.clear()
        SMALL_MEASURED.update({"fit": None, **(kept["small"] if kept else {}), "ver": ver})
        if kept is not None:
            TOOK.update(kept["took"])
            TOOK_SEED.update(kept["seed"])
            SHORT_TOOK.extend(kept["short"])
            for n, v in kept["fields"].items():
                setattr(self, n, v)
            return
        dear = lambda b: int(b * W.DEAR)  # noqa: E731
        now = getattr(self.need_mem, "now", None)
        if now is not None:
            self.need_mem = type(self.need_mem)(now._replace(took=dear(now.took)))
        self.sample = self.need_mem.price() if now is not None else None if self.sample is None else (int(self.sample[0]), dear(self.sample[1]))
        self.demand_points = [(r, dear(g)) for r, g in self.demand_points]
        self.demand_mib_per_row = None if self.demand_mib_per_row is None else self.demand_mib_per_row * W.DEAR
        self.sample_ref, self.wf_sample, self._wf_trow, self._wf_fresh_measured = None, None, None, False
        self._good, self._good_credit, self._ways_told = None, 0, 0

    def _ways_look(self) -> None:
        """At a decision: were switches turned that change what a pass holds (formhp_pass_ways)?"""
        from flliper.srt import formhp_pass_ways as W

        now, was = W.heavier(), self._ways
        if now == was:
            return
        self._ways = now
        if was is None:
            self._ways_boot = now
            return
        before = self.sample
        self._ways_kept[was] = self._ways_take()
        kept = self._ways_kept.pop(now, None)
        if kept is None and set(now) < set(was):
            said = "by the last passes', which held more"
        else:
            self._ways_put(kept)
            said = "by what passes took these ways before" if kept is not None else f"{W.DEAR} times as dear as the last ones, and no wider than measured on the reserve, until one of them has said what it takes"
        WAYS_AWAY["away"] = int(now != self._ways_boot)
        f = lambda s: "-" if s is None else f"{int(s[1]) // MIB} MiB at {int(s[0])} rows"  # noqa: E731
        logger.info("%s turned in the running server: %s (before: %s): the next passes are priced %s: %s (before %s)", W.MARK, ", ".join(now) or "the start's own", ", ".join(was) or "the start's own", said,
                    f(self.sample), f(before))

    def _need_begin(self) -> None:
        """At a decision: the price's memory is made (once; with what the boot before paid), and the price follows the cold experts this pass is going to stream."""
        try:
            self._ways_look()
        except Exception as exc:  # noqa: BLE001 -- the prices as they stand
            _named_swallow("pass ways", exc, "the prices as they stand")
        try:
            from flliper.srt import formhp_chunk_need as CN

            if not CN.on():
                self.need_mem = None
                return
            if self.need_mem is None:
                from flliper.srt import formhp_boot_measure as BM

                self._need_key_boot = BM.armed_key()
                seed = CN.load_seed(self._need_key_boot) if self.sample is None else CN.Point(int(self.sample[0]), int(self.sample[1]), 0)
                self.need_mem = CN.NeedMemory(seed)
                if self.sample is None and seed is not None:
                    self.sample = self.need_mem.price()
                    logger.info("%s", self.need_mem.line())
            n = self._cpu_tier_count()
            now = self.need_mem.now
            if now is not None:
                cold = int(CN.LAST_COLD["cold"] * n / self._cpu_tier_n) if n > 0 and self._cpu_tier_n > 0 else None
                s = self.need_mem.price(cold)
                if s != self.sample:
                    self.sample = s
        except Exception as exc:  # noqa: BLE001 -- the sample as it stands
            _named_swallow("chunk need", exc, "the sample as it stands")

    def _learn_need(self, rows: int, peak: int) -> Optional[bool]:
        """One measured pass into the memory; True = the price changed, None = no memory (the old rule)."""
        try:
            from flliper.srt import formhp_chunk_need as CN
            from flliper.srt import formhp_pfpool as PP

            lp = PP.last_pass()
            whole = int(lp.get("id", 0)) > int(getattr(self, "_pool_pass_id0", 0) or 0) and int(lp.get("pool_start", 1)) == 0 and int(lp.get("rows", 0)) == int(rows)
            m = self.need_mem
            before = m.now
            m.note(rows, peak, CN.cold_of(rows), whole)
            if m.now == before:
                return False
            logger.info("%s | this pass: %d MiB at %d rows with %s cold experts, %s", m.line(), peak // MIB, rows, CN.cold_of(rows), "a pool of its own" if whole else "inside a kept pool")
            if whole and len(m.points) >= CN.SURE and not WAYS_AWAY["away"]:          # (what passes take another way is not the next start's price)
                CN.save(self._need_key_boot, m.now)
            return True
        except Exception as exc:  # noqa: BLE001
            _named_swallow("chunk need", exc, "the worst pass of the boot, as before")
            return None

    #: formhp-pf2-1107 PF2a: the fixed room (bytes) this pass's lease is capped to (None = no pipeline: the lease as before); set by
    #: :meth:`pipeline_decide` before the room, cleared by the scheduler hook after the pass's width is final
    pipeline_cap_bytes: Optional[int] = None
    pipeline_capped = 0
    #: formhp-pf2-1107: MiB the smallest wavefront window was short of the budget in the last plan (0 = it planned / another refusal)
    pf2_short_mib = 0.0

    def _pf2_lease_bytes(self, rows_lease: int) -> Optional[int]:
        """formhp-pf2-1107 A3: what the room WOULD take for a ``rows_lease``-row pass now (the priced need less the bytes already held), from the
        fit's own price -- None when unreadable (the 230v5k constants then)."""
        try:
            from flliper.srt import formhp_kv_elastic as KE

            ex = KE.installed()
            held = int(getattr(ex, "transient", 0) or 0) if ex is not None else 0
            need = self._need_fn(self.demand_fit(), live=False)  # review A3: no decide context outside the pass chain
            return max(0, int(need(int(rows_lease))) - held)
        except Exception:  # noqa: BLE001 -- no price: constants
            return None

    @staticmethod
    def _pf2_stream_facts() -> Tuple[Optional[int], Optional[float]]:
        """formhp-pf2-1107 A2: (stream_all_min, GiB one stream-all window moves) of the host runtime: every CPU-tier expert x its blob. (None, None)
        when there is no host runtime (the model's constants then)."""
        try:
            from flliper.srt.formhp_worker_forward import get_formhp_host_runtime
            from flliper.srt.formhp_placement import TIER_CPU

            rt = get_formhp_host_runtime()
            thr = int(getattr(rt.cold_stream, "stream_all_min", 0) or 0)
            pc = getattr(rt, "peer_cold", None)
            if pc is not None:
                thr = max(thr, int(getattr(pc, "stream_all_min", 0) or 0))
            tabs = getattr(rt.tier_map, "_host_tabs", None)
            tier_of = tabs[0].numpy() if hasattr(tabs[0], "numpy") else tabs[0]
            n_cpu = int((tier_of == TIER_CPU).sum())
            blob = float(getattr(getattr(pc, "bal", None), "blob_bytes", 0) or 0)
            if blob <= 0:
                from flliper.srt.formhp_plan import EXPERT_LAYER_BYTES

                blob = float(EXPERT_LAYER_BYTES)
            return (thr or None), n_cpu * blob / float(1 << 30)
        except Exception:  # noqa: BLE001
            return None, None

    def pipeline_regrow(self, cap_bytes: int) -> Optional[int]:
        """formhp-pf2-1107 PF2a: the fixed room sized by the window's own price -- the first give plus ``pf2_short_mib`` (+ margin, 128 MiB grid), once,
        within ``FLLIPER_FORMHP_PF2_GIVE_MAX_MIB``; None = it does not fit even then (the lease as before)."""
        from flliper.srt import formhp_layerpf as LP

        g = LP.regrown_give_mib(int(cap_bytes) // MIB, float(self.pf2_short_mib or 0.0))
        return None if g is None else int(g) * MIB
    _said_pf2: Optional[Tuple[Any, ...]] = None

    def pipeline_decide(self, rows: int, first_rem: Optional[int], more_waiting: bool = False, decode_live: bool = False) -> Any:
        """formhp-pf2-1107 PF2a (1)+(2)+(3): asked BEFORE the room, with ``rows`` = the width the card fits WITHOUT a lease. The cost model
        (formhp_layerpf.pipeline_decide) prices the lease (stream it causes, refill, regrow debt, cold decode) against the pipeline of micro-batches
        in a fixed room; when the pipeline wins, the lease is capped to ``FLLIPER_FORMHP_PF2_GIVE_MIB`` (the room takes at most that) and LAYERPF cuts
        the pass into 3-4 micro-batches afterwards (the wavefront). Returns the verdict (``use`` False = the lease as before). Plan target, never a refusal."""
        from flliper.srt import formhp_layerpf as LP

        self.pipeline_cap_bytes = None
        try:
            if first_rem is None or not LP.pf2_enabled():
                return None
            if more_waiting and int(first_rem) < int(self.cap):
                v = LP.PipelineVerdict(False, "several_requests", rows_nolease=int(rows))  # the cut is inside the FIRST request (single-request windows)
            else:
                lease_bytes = self._pf2_lease_bytes(min(int(self.cap), int(first_rem)))
                stream_min, stream_gib = self._pf2_stream_facts()
                v = LP.pipeline_decide(int(first_rem), int(rows), min(int(self.cap), int(first_rem)), window_cap=min(int(self.cap), int(self.cap_max)),
                                       decode_live=bool(decode_live), lease_bytes=lease_bytes, stream_min=stream_min, stream_gib_window=stream_gib)
            key = (v.use, v.reason, int(first_rem) // 4096)
            if self._said_pf2 != key:
                self._said_pf2 = key
                logger.info(v.line(int(first_rem)))
            if v.use:
                self.pipeline_cap_bytes = int(v.give_mib) * MIB
            try:
                from flliper.srt import formhp_pf2_effect as _pf2fx

                _pf2fx.note_decision(v)
            except Exception:  # noqa: BLE001 -- an instrument
                pass
            return v
        except Exception as exc:  # noqa: BLE001 -- never into the pass: the lease as before
            self.pipeline_cap_bytes = None
            logger.warning("FORMHP-PF2 not decided (%s: %s): the lease as before", type(exc).__name__, exc)
            return None

    def virtual_window(self, rows: int, first_rem: Optional[int], more_waiting: bool = False) -> int:
        """formhp-layerpf2-1031 FORMHP-LAYERPF (design): the pass's width, after ``decide`` / the room /
        the refit. Below the stream's threshold T* (~6k rows: the cold stream is longer than the compute, wall = stream) and with at least T*
        rows still to prefill of ONE request, the pass may run as a window of K <= 4 wavefront ranges priced as ``fixed + persistent x T +
        measured transient x the largest range`` (formhp_layerpf.ranged_price_bytes), against the same avail and near-OOM line the fit uses.
        Returns ``rows`` when no window is justified (every refusal named once per change). Plan target, never a refusal of the prefill."""
        try:
            return self._virtual_window(int(rows), first_rem, bool(more_waiting))
        except Exception as exc:  # noqa: BLE001 -- never into the pass
            logger.warning("FORMHP-LAYERPF window not planned (%s: %s)", type(exc).__name__, exc)
            return int(rows)

    def _vw_build_children(self, _pfo: Any, k: int) -> int:
        """formhp-layerpf-boot-1102: build the wavefront's child attention backends (``k`` = ranges - 1) now; returns the bytes the build took (0
        when it built nothing / failed: named by ``formhp_pf_overlap``, the plan then says ``children:no_children`` as before)."""
        before = None
        try:
            import torch

            if torch.cuda.is_available() and torch.cuda.is_initialized():
                before = int(torch.cuda.memory_allocated())
        except Exception:  # noqa: BLE001
            before = None
        try:
            _pfo.child_backends(max(2, int(k)))
        except Exception as exc:  # noqa: BLE001 -- never into the pass
            logger.warning("FORMHP-LAYERPF child backends not built (%s: %s)", type(exc).__name__, exc)
            return 0
        if before is None:
            return 0
        try:
            import torch

            return max(0, int(torch.cuda.memory_allocated()) - before)
        except Exception:  # noqa: BLE001
            return 0

    def _vw_say(self, line: str) -> None:
        key = line.split(" window_rows=")[0] if " window_rows=" in line else line
        if self._said_vw != key:
            self._said_vw = key
            logger.info(line)

    _said_vw: Optional[str] = None

    def _virtual_window(self, rows: int, first_rem: Optional[int], more_waiting: bool) -> int:
        from flliper.srt import formhp_layerpf as LP

        LP.pass_done()
        LP.clear_force()
        self.pf2_short_mib = 0.0
        if not LP.enabled() or first_rem is None:
            return rows
        if more_waiting and int(first_rem) < int(self.cap):
            return rows  # a pass forecast to carry several requests: the cut is inside the FIRST request only (single-request windows)
        boot_ref = False
        # formhp-layerpf-seq-1102 v2 (review of the 230w fix): a sample from a SEQUENTIAL pass is ``sample_ref`` (rows, 1) after
        # ``note_pass(T, 1, T)`` and ``_collect`` -- not None. 230w planned its first window on sample_ref (3479, 1): the plan line had
        # no "basis=sequential-sample" suffix, so the doubled transient and the one-window guard never ran. A sample of ONE range is a
        # bootstrap basis exactly like no sample_ref (``LP.sequential_sample``).
        seq_sample = LP.sequential_sample(self.sample_ref)
        gross_on = _switch("FLLIPER_FORMHP_LAYERPF_GROSS_PEAK")
        wf = self.wf_sample if (gross_on and self.wf_sample is not None) else None
        if wf is not None:
            seq_sample = False  # formhp-pbmin-1104 B1: a measured wavefront window is the basis (no doubled transient, no one-window guard)
        if self.sample is None or (seq_sample and not LP.bootstrap_on()):
            self._vw_say(f"{LP.MARK} plan use=0 reason=no_measured_pass chunk_rows={rows} (no pass of this boot ran as a measured wavefront yet)")
            return rows
        if seq_sample:
            # formhp-layerpf-boot-1102: a sequential pass IS a measured pass of ONE range -- its peak at its own rows is the price's base
            # (largest range = all rows, K = 1). It shows ONE transient; the wavefront holds two (attention of range i + the MoE buffers of
            # range i-1): until a wavefront pass measured it the transient part is priced TWICE (LP.BOOT_TRANSIENT_MULT), and only ONE such
            # window is in flight until learn() measured it (an unbooked peak is the 230n OOM)
            boot_ref = True
            if LP.boot_pending():
                self._vw_say(f"{LP.MARK} plan use=0 reason=boot_window_pending chunk_rows={rows} (the first window planned on a sequential "
                             "sample has not been measured yet)")
                return rows
        try:
            from flliper.srt import formhp_pf_overlap as _pfo
            from flliper.srt.formhp_worker_forward import get_formhp_host_runtime
            from flliper.srt.layers.moe.formhp_exchange import DEFAULT_PREFILL_SUB_CHUNK_ROWS

            rt = get_formhp_host_runtime()
            geo = rt.exchange.geometry
            sub, depth = int(geo.prefill_sub_chunk_rows), int(geo.buffer_depth)
            stream_min = int(getattr(rt.cold_stream, "stream_all_min", 6144))
            have = len(getattr(_pfo, "_CHILD_BACKENDS", None) or [])
            built = have + 1
            boot_children = LP.bootstrap_on()
            if built >= 2:
                why = _pfo.prepare_children(min(LP.max_k(), built))
            else:
                # nothing built yet (the first wavefront round builds them): with the bootstrap the plan decides how many it needs
                why = None if boot_children else "no_children"
        except Exception as exc:  # noqa: BLE001 -- not the Form B host / no runtime
            self._vw_say(f"{LP.MARK} plan use=0 reason=no_runtime ({type(exc).__name__}) chunk_rows={rows}")
            return rows
        if why is not None:
            self._vw_say(f"{LP.MARK} plan use=0 reason=children:{why} chunk_rows={rows}")
            return rows
        # (397) the wavefront itself said it cannot cut passes of this kind, and none ran since: no window is planned FOR it. Device Z1E31
        # 30.11.: "plan use=1 reason=virtual_window ... chunk_rows=64 window_rows=16384 ranges=3 range_rows=6144 peak_mib=3886",
        # "FALLBACK reason=wavefront refused ...: the decided window runs without its ranges", then "VRAMLEDGER OOM ... tried 12 MiB with
        # 3 MiB free ... open scopes={..., prefill chunk (FORMHP-CHUNK-FIT need) 84, chunk room lent (held) 4608}" -- the same 16384 rows as
        # ONE range had taken 6913 MiB three minutes earlier, and every wide pass of that boot ran ``reason=field:mamba_track_mask_cpu``.
        # Eight boots in a row not one pass ran as a wavefront; every "plan use=1" of them ended in this fallback.
        try:
            hard = _pfo.window_refusal()
        except Exception:  # noqa: BLE001 -- a stand-in without the memory: the plan as before
            hard = None
        if hard is not None:
            self._vw_say(f"{LP.MARK} plan use=0 reason=wavefront:{hard} chunk_rows={rows} (the wavefront refused a pass for this reason and "
                         "none ran since: a window priced for its ranges would run as ONE range)")
            return rows
        kcap = min(LP.max_k(), _pfo.max_ranges() or 0)
        kmax = kcap if boot_children else min(kcap, built)
        if kmax < 2:
            self._vw_say(f"{LP.MARK} plan use=0 reason=children<2 chunk_rows={rows}")
            return rows
        hull = self.demand_fit()
        need = self._need_fn(hull)
        # formhp-layerpf3-1101 (formb230n TP0, CUDA OOM in chunk_gated_delta_rule_fwd_h, 192 MiB wanted / 1 MiB free): the
        # window of 16384 rows (K=2, largest range 12288) was priced "peak_mib=1252" against avail 2885 MiB and ran; its real transient is
        # ~0.7-0.9 MiB per row of the largest range (~10 GiB). The sample's transient per row came from ``need(rs)`` -- the price LESS the
        # kept shared pass pool's credit (3744 MiB at that moment, ``_pool_credit``): need(rs) - fixed - persist x rs fell to <= 0 and
        # ``ranged_price_bytes`` clamped it to 0, so the largest range was priced at nothing. The sample is a measurement of what the
        # pass TOOK, the credit is what the pool already held for a pass it was sized for: the transient is derived from the price BEFORE
        # the credit, and the credit enters once, at the window's own width (``_pool_credit(t)``: 0 for a pass wider than the pool except
        # the wholly free segments a WIDEN gives back) -- exactly what ``decide`` does for a chunk (need = raw - credit).
        raw = getattr(need, "before", getattr(need, "raw", need))
        rs = int(self.sample[0])
        rmax_ref, k_ref = self.sample_ref if self.sample_ref is not None else (rs, 1)
        fixed = min(int(raw(self.page)), int(raw(rs)) // 2)
        basis_txt = ""
        boot_phys = False
        if wf is not None:
            # formhp-pbmin-1104 B1: the transient per range row comes from the measured window (gross: max(tensors, reserved growth))
            rs, k_ref, rmax_ref, wf_bytes = int(wf[0]), int(wf[1]), int(wf[2]), int(wf[3])
            # review F3: never below the geometry's 0.15 MiB per range row (as the bootstrap basis) -- ranged_price_bytes would clamp it to 0
            floor_b = int(fixed) + int(LP.PERSIST_MIB_PER_ROW * MIB) * rs + int(PHYS_TRANSIENT_MIB_PER_ROW * MIB) * rmax_ref
            raw = _measured_at(raw, rs, max(int(wf_bytes), floor_b))
            basis_txt = f" basis=wavefront-measured ({wf_bytes // MIB} MiB at {rs} rows, ranges {k_ref}, largest {rmax_ref})"
        elif boot_ref and gross_on:
            # formhp-pbmin-1104 B1: until a window is measured its transient per range row is the MEASURED tensor demand per row of the sequential
            # passes (``demand_mib_per_row``: allocated growth per row, 230bj 0.48-0.51), never below the geometry's 0.15 MiB -- not the sequential
            # fresh pool's reserved growth (0.78-0.93 MiB/row) doubled. The fresh-pool floor at the largest range (B2) and the near-OOM trip of
            # learn() stand; one bootstrap window in flight until it is measured.
            t_row = max(PHYS_TRANSIENT_MIB_PER_ROW, float(self.demand_mib_per_row or 0.0))
            pers_b = float(LP.PERSIST_MIB_PER_ROW * MIB)
            raw = _measured_at(raw, rs, int(fixed + pers_b * rs + t_row * MIB * rs))
            rmax_ref, k_ref, boot_phys = rs, 1, True
            basis_txt = (f" basis=tensors-until-measured ({t_row:.2f} MiB/row = max(measured tensor demand, geometry {PHYS_TRANSIENT_MIB_PER_ROW}), "
                         "one window in flight)")
        budget = int(self._avail) - plan_line_mib() * MIB  # formhp-outtrace-1101: the plan line (was the hard line)
        mult = LP.BOOT_TRANSIENT_MULT if boot_ref else 1.0
        if wf is not None or boot_phys:
            mult = 1.0  # formhp-pbmin-1104 B1: a measured basis, no doubling
        est_each = self._vw_child_each()
        side_have = self._vw_side_children(_pfo)

        def price_plain(t: int, k: int, tm: Optional[float] = None) -> int:
            gross = LP.ranged_price_bytes(t, k, need=raw, rs=rs, rmax_ref=int(rmax_ref), fixed=fixed, sub_rows=sub, depth=depth,
                                          transient_mult=mult if tm is None else float(tm))
            # formhp-sidepool-1102 v3 (review 5, MUST): a window whose pass starts a FRESH pool (no kept pool / wider than the lend's
            # widest) is never priced below the pool's own fresh / WIDEN floor at its width -- the fresh-pool peak per row the boot measured
            # (230w: 0.9169 MiB/row x 6144 rows = 5633 MiB gross; the doubled range price said 3320). FLLIPER_FORMHP_LAYERPF_FRESH_FLOOR=0 = off.
            if _switch("FLLIPER_FORMHP_LAYERPF_FRESH_FLOOR"):
                try:
                    from flliper.srt import formhp_pfpool as _ppf

                    if _switch("FLLIPER_FORMHP_LAYERPF_RANGE_FLOOR"):
                        gross = max(gross, int(window_fresh_floor_bytes(t, k, sub, depth)))  # formhp-pbmin-1104 B2: the floor at the largest range
                    else:
                        gross = max(gross, int(_ppf.fresh_pool_floor_bytes(t)))
                except Exception:  # noqa: BLE001 -- no pool module: the range price alone
                    pass
            if _switch("FLLIPER_FORMHP_LAYERPF_MEASURED_FLOOR"):
                # formhp-pbmin-1104 v3: never below the boot's measured chunk peak at the width the wavefront holds live (230bn OOM)
                gross = max(gross, int(window_measured_floor_bytes(t, k, sub, depth, self.sample, bool(self._wf_fresh_measured))))
            # formhp-stagewiden-1103 (review of the WIDEN credit): ``gross`` carries NO staging term (the range price is the pool / chunk transient). Since the WIDEN credit
            # counts the persistent staging buffer ``_widen`` frees, a window wider than the lend (``_pool_credit(t)`` > the pool's free bytes) was credited the OLD buffer
            # and booked no NEW one -- short by its capacity (586 MiB at 600k, ~1 GiB at 1M) beside a long prompt's decode (K2). ``decide`` books ``_kv_staging`` after the
            # credit: the window does the same (the full capacity at a WIDEN, 0 inside the lend while the holder stays: ``formhp_kvstream._held_credit``).
            return max(0, gross - _window_credit(t)) + _kv_staging(t)

        def children_bytes(k: int) -> int:
            """Bytes of the child backends a window of ``k`` ranges still has to build: the main set (built here, before the pass) and, with
            the PDCONC side thread armed, the side set the pass builds itself if it runs there (``side_have`` None = no side thread)."""
            miss = max(0, (int(k) - 1) - have)
            if side_have is not None:
                miss += max(0, (int(k) - 1) - int(side_have))
            return int(miss * est_each)

        # (397) a window planned on a SEQUENTIAL sample (``boot_ref``) in a boot in which NO pass ever ran as a wavefront is not known to be
        # cut at all: it must fit as ONE range too, so that a refusal at run time (which cannot be undone) runs inside its booking. Once a
        # wavefront ran in this boot the bootstrap prices its ranges as designed (formhp-layerpf-boot-1102 / formhp-pbmin-1104).
        try:
            unproven = bool(boot_ref) and int(_pfo.wave_ok_count()) == 0
        except Exception:  # noqa: BLE001 -- a stand-in without the memory: the price as before
            unproven = False

        def window_bytes(t: int, k: int) -> int:
            # ONE range is the sequential pass the sample measured: its own line, without the doubling the bootstrap adds for a wavefront's
            # second live transient (LP.BOOT_TRANSIENT_MULT)
            return max(price_plain(t, k), price_plain(t, 1, 1.0)) if unproven else price_plain(t, k)

        def price(t: int, k: int) -> int:
            return window_bytes(t, k) + children_bytes(k)

        pl = LP.plan_window(int(first_rem), int(rows), budget, price=price, cap=min(int(self.cap), int(self.cap_max)), sub_rows=sub, min_rows=stream_min, kmax=kmax)
        if not pl.use:
            if pl.reason == "no_window_fits":
                self.pf2_short_mib = float(getattr(pl, "short_mib", 0.0) or 0.0)  # formhp-pf2-1107: what the smallest window was short of the budget
            self._vw_say(pl.line(int(first_rem)) + f" avail={int(self._avail) // MIB} MiB budget={max(0, budget) // MIB} MiB"
                         + (basis_txt or (" basis=sequential-sample (transient x2)" if boot_ref else "")))
            return rows
        # the children the chosen K needs and the main set lacks: built NOW (the pass must not build them unbooked), only as many as that K
        # needs, only when the card has them beside the near-OOM line; the bytes taken are checked against the budget before the window goes
        miss_main = max(0, (int(pl.ranges) - 1) - have)
        if miss_main > 0:
            try:
                import torch

                free_now = int(torch.cuda.mem_get_info()[0]) if torch.cuda.is_available() else None
            except Exception:  # noqa: BLE001 -- no card reading: the budget's own check below stands
                free_now = None
            if free_now is not None and free_now < int(miss_main * est_each) + NEAR_OOM_MIB * MIB:
                self._vw_say(f"{LP.MARK} plan use=0 reason=children_no_room chunk_rows={rows} window_rows={pl.window_rows} ranges={pl.ranges} "
                             f"(free {free_now // MIB} MiB < {int(miss_main * est_each) // MIB} MiB for {miss_main} child backend(s) + "
                             f"the {NEAR_OOM_MIB} MiB line)")
                return rows
            taken = self._vw_build_children(_pfo, int(pl.ranges) - 1)
            have_now = len(getattr(_pfo, "_CHILD_BACKENDS", None) or [])
            if have_now < int(pl.ranges) - 1:
                self._vw_say(f"{LP.MARK} plan use=0 reason=children:no_children chunk_rows={rows} window_rows={pl.window_rows} "
                             f"ranges={pl.ranges} (built {have_now} of {int(pl.ranges) - 1})")
                return rows
            built_n = have_now - have
            if built_n > 0 and int(taken) > 0:
                self._child_each_bytes = max(int(self._child_each_bytes or 0), int(taken) // built_n)  # a larger measure raises the next estimate
            taken = max(int(taken), int(built_n * LP.CHILD_EST_MIB * MIB))  # the delta is device-wide (other threads): never below the floor
            if window_bytes(int(pl.window_rows), int(pl.ranges)) + int(taken) > budget:
                self._vw_say(f"{LP.MARK} plan use=0 reason=children_took_budget chunk_rows={rows} window_rows={pl.window_rows} ranges={pl.ranges} "
                             f"(children took {int(taken) // MIB} MiB; window {window_bytes(int(pl.window_rows), int(pl.ranges)) // MIB} MiB "
                             f"> budget {max(0, budget) // MIB} MiB)")
                return rows
            why = _pfo.prepare_children(min(LP.max_k(), have_now + 1))
            if why is not None:
                self._vw_say(f"{LP.MARK} plan use=0 reason=children:{why} chunk_rows={rows}")
                return rows
        # the window only when the wavefront will cut it: the runtime's own refusal list for this width (a refusal at run time cannot be undone)
        refuse = rt.split_refusal(int(pl.window_rows))
        if refuse is not None:
            self._vw_say(f"{LP.MARK} plan use=0 reason=split:{refuse} chunk_rows={rows} window_rows={pl.window_rows}")
            return rows
        LP.force(int(pl.window_rows), int(pl.ranges))
        if self._vw is not None:
            self._vw_drop("a later window plan replaced it")  # a planned window that no pass measured: counted failed, never left pending
        if boot_ref:
            LP.note_boot_window()
        # the pass runs at this width: the next collect pairs it with its price and keeps it out of the sample / floor / hull
        pred = price_plain(int(pl.window_rows), int(pl.ranges))
        # (397) ... and the Hauptverteiler's book holds THIS pass: the chunk's hold was booked for the width before the window (Z1E31: 84 MiB
        # for 64 rows under a window of 16384). What the window is planned to take at most -- as ONE range while no wavefront is measured.
        try:
            from flliper.srt import formhp_vram_ledger as _fvl

            # nemochonk-1219 (p6b): a LAYERPF window wider than the widest pass of the lend starts a FRESH pool exactly like a wider chunk -- the WIDEN
            # at its start drops the kept one. p6 cleared the net here ("the window's hold is its own price") and booked both. Device 20.12.:
            # "PFPOOL PASS id=1 rows=1367 ... pool_after_mib=414" -> "LAYERPF plan
            # use=1 reason=virtual_window prompt_rows=57505 chunk_rows=1438 window_rows=4096 ranges=2 ... sample=578 MiB at 1367 rows" -> "OVERBOOKED
            # ... booked 32888 MiB > NVML total 32607 MiB by 281 MiB ... {'kept pass pool (FORMHP-PFPOOL)': 414, 'prefill chunk (FORMHP-CHUNK-FIT
            # need)': 1731}" -> "LAYERPF fresh-pool window measured: 4096 rows, K=2, card side 950 MiB (reserved growth 950 + credit 0)". The window's
            # own credit of the kept pool (a WIDEN give-back, ``_window_credit``) is already off its price: only the rest is counted twice.
            _wb = int(window_bytes(int(pl.window_rows), int(pl.ranges)))
            try:
                from flliper.srt import formhp_pfpool as _pp_net

                _pp_net._ledger_net(_pp_net.ledger_fresh_net_bytes(int(pl.window_rows), _wb, int(_window_credit(int(pl.window_rows)))))
            except Exception:  # noqa: BLE001 -- an instrument
                _fvl.pass_net(0.0)
            _lend_net_for_hold(_wb / MIB)              # nemochonk-1222: the lent levels this window takes back are booked once (set BEFORE the hold)
            _fvl.hold(CHUNK_HOLD_NAME, _wb / MIB, lent=True)
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        # formhp-layerpf-seq-1102 v2: ``credit`` = the kept pool's bytes the price subtracted -- learn() compares the measured peak and the
        # price on one basis (the credit cancels: both gross)
        self._vw = {"rows": int(pl.window_rows), "k": int(pl.ranges), "pred": int(pred), "avail": int(self._avail), "rmax": int(pl.range_rows),
                    "credit": int(_window_credit(int(pl.window_rows))), "fresh": bool(_vw_fresh_pool(int(pl.window_rows))),
                    "margin": int(LP.learn_state()["margin_bytes"])}  # the margin ``pred`` holds (review 7: an overshoot needed it plus ``over``)
        if self._last is not None:
            self._last = (int(pl.window_rows), self._last[1], self._last[2])
        logger.info(pl.line(int(first_rem)) + (basis_txt or (" basis=sequential-sample (transient x2, one window in flight)" if boot_ref else ""))
                    + (" unproven-wavefront (no pass of this boot ran as a wavefront: the window also fits as ONE range)" if unproven else "")
                    + f" avail={int(self._avail) // MIB} MiB sample={self.sample[1] // MIB} MiB at {rs} rows (ranges {k_ref}, "
                    f"largest {rmax_ref}) margin={int(LP.learn_state()['margin_bytes']) // MIB} MiB")
        return int(pl.window_rows)

    def note_width_physics(self, final_rows: int, work_rows: Optional[int]) -> None:
        """formhp-paket-b-1104 B3: the pass's final width against its physics width -- avail less the fixed part (the demand hull's intercept, else
        SMALL_FIXED_MIB) over persistent + the measured tensor MiB per row (``demand_mib_per_row``: allocated growth per row) / K (LAYERPF's ranges
        when it is on). Host arithmetic, once per pass."""
        try:
            from flliper.srt import formhp_chunkwidth_effect as _cwfx
            from flliper.srt import formhp_layerpf as _lp

            hull = self.demand_fit()
            fixed = int((float(hull[0]) if hull is not None else SMALL_FIXED_MIB) * MIB)
            k = _lp.max_k() if _lp.enabled() else 1
            _cwfx.note_physics(int(final_rows), int(self._avail), fixed, self.demand_mib_per_row, int(k), int(self.cap), work_rows)
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    def _vw_drop(self, why: str) -> None:
        """formhp-layerpf-boot-1102 v3: a window that was planned (``self._vw``) and will not be measured: forgotten, and the bootstrap guard it holds
        is released (``formhp_layerpf.boot_release``)."""
        if self._vw is None:
            return
        self._vw = None
        try:
            from flliper.srt import formhp_layerpf as _lpf

            _lpf.boot_release(why)
        except Exception:  # noqa: BLE001 -- a guard release never fails the pass
            pass

    _child_each_bytes: Optional[int] = None
    #: formhp-pbmin-1104 review F3: the transient MiB per range row of the current ``wf_sample`` (the monotone key of the basis)
    _wf_trow: Optional[float] = None
    #: formhp-pbmin-1104 v4 (V3-1): a window that started a FRESH pool ran and was measured (learn without a trip, a reserved-growth reading) --
    #: from then on the measured window prices, the sample-peak floor of ``window_measured_floor_bytes`` lifts
    _wf_fresh_measured: bool = False

    def _wf_transient_per_range_row(self, rows: int, rmax: int, measured: int) -> float:
        """(measured - the chunk price's fixed part - persistent x rows) / the largest range, MiB per row (review F3's key; >= 0)."""
        from flliper.srt import formhp_layerpf as LP

        try:
            need = self._need_fn(self.demand_fit())
            raw = getattr(need, "before", getattr(need, "raw", need))
            fixed = min(int(raw(self.page)), int(raw(int(rows))) // 2)
        except Exception:  # noqa: BLE001 -- no price: no fixed part
            fixed = 0
        rest = int(measured) - int(fixed) - int(LP.PERSIST_MIB_PER_ROW * MIB) * int(rows)
        return max(0.0, float(rest) / MIB / max(1, int(rmax)))

    def _wf_note(self, rows: int, measured: int) -> None:
        """formhp-pbmin-1104 review F2/F3: the measured window becomes the price basis -- with the geometry of the pass that RAN (``rows`` = the
        forward's rows, K and the largest range from ``formhp_layerpf.last_pass``; a pass whose report does not match the rows is no basis), and only
        when its transient per range row is at least the current basis' (monotone within the boot; the learned margin's decay is the way down)."""
        from flliper.srt import formhp_layerpf as LP

        if int(measured) <= 0:
            return
        lp = LP.last_pass()
        if int(lp.get("rows", 0)) != int(rows) or int(lp.get("k", 1)) < 2:
            return
        k, rmax = int(lp["k"]), max(1, int(lp.get("rmax", 0) or rows))
        t = self._wf_transient_per_range_row(int(rows), rmax, int(measured))
        if self.wf_sample is not None and self._wf_trow is not None and t < float(self._wf_trow):
            return
        self.wf_sample = (int(rows), k, rmax, int(measured))
        self._wf_trow = t
    #: formhp-pbmin-1104 B1: (window rows, ranges, largest range rows, gross peak bytes) of the last MEASURED wavefront window -- the price's basis
    #: from then on (transient x1); None until one ran
    wf_sample: Optional[Tuple[int, int, int, int]] = None

    def _vw_child_each(self) -> int:
        """Bytes ONE child backend is assumed to take: the larger of the floor (``LP.CHILD_EST_MIB``) and what an earlier build here measured."""
        from flliper.srt import formhp_layerpf as LP

        return max(int(LP.CHILD_EST_MIB * MIB), int(self._child_each_bytes or 0))

    @staticmethod
    def _vw_side_children(_pfo: Any) -> Optional[int]:
        """Children the PDCONC side thread's set holds (None = the side lane cannot run a prefill: off / not ready -- nothing to book). A pass that
        runs on the side lane builds the missing ones itself (``formhp_pf_overlap._side_child_backends``) -- at pass time, so the plan books them."""
        try:
            from flliper.srt import formhp_pdconc as _pdc

            if not _pdc.side_on() or not _pdc.side_ready()[0]:
                return None
            side = getattr(_pfo, "_SIDE_CHILD", None)
            have = side[0] if side else None
            # the side lane can run a prefill beside a decode (lane D built, graph on lane D, thread-safe forwards): a pass there builds its own
            # children at its first wavefront chunk (~33 MiB each, in the pass), so the missing ones of the window's K are booked now
            return len(have or [])
        except Exception:  # noqa: BLE001 -- no pdconc: no side set
            return None

    def _over_hard(self, avail: Optional[int] = None, rows: Optional[int] = None) -> int:
        """Bytes the pass that runs now may take: what the card has over its HARD line (near-OOM, OOM step), never more than the decision's hard budget (the book's physical room; the user reserve is off both).

        qwen-1224 (FORMHP-TOOK-PRICE): a pass of ``rows`` rows that is priced by what passes of its width TOOK is held against the card's own reading instead of the book's room: the driver's free bytes, less what is
        given back to the experts just then, less the bookings that come in this step, less the card's floor with the user's reserve. The book also holds peaks that are not on the card and do not come in this pass
        (start 16h, 24.12.2026: 1 190 MiB by the book at every question, 1 285 to 1 553 there; 1 534 were asked for and a loan of 762 was the answer).

        main-1224 (FORMHP-SOFT-LINE-REST): every other pass may take what the book's room or the card's own reading gives, whichever is more -- the book counts what torch holds unused and the pass gets back, and peaks that
        do not come now; the reading counts neither. Beside it stays the measured rest instead of near-OOM: such a price is worked out and may miss, a kept pool grows once more at the same width (one of
        203 there: 316 MiB more than priced), a prompt has more distinct cold experts than any before it. The most a pass ever took over its booking stays free (formhp_vram_rest)."""
        left = int(self._avail if avail is None else avail) - hard_line_mib() * MIB
        mr = getattr(self, "_meas_room", None)
        if mr is not None and rows is not None and (took_parts(rows) or {}).get("sure"):
            return min(left, int(mr))
        if mr is not None and soft_rest_on():
            return max(self._over_hard_before(left), int(mr)) + int(NEAR_OOM_MIB) * MIB - int(_rest.pass_rest_mib() * MIB)      # (an OOM step that somebody switched on stays free on top)
        return self._over_hard_before(left)

    def _over_hard_before(self, left: int) -> int:
        """:meth:`_over_hard` of a wide pass without FORMHP-SOFT-LINE-REST: over near-OOM and the OOM step, never more than the book's room."""
        hb = getattr(self, "_hard_b", None)
        return left if hb is None else min(left, int(hb))

    def _soft_rows(self) -> int:
        """Up to which width the ~1 GB of the plan line gives way for a pass: where what it takes is KNOWN (the need has to be known and booked) -- the widest chunk that was measured, at least a
        short question's. A wider one kept the line, its price is worked out: since FORMHP-SOFT-LINE-REST what such a price ever missed stays free, and every width is asked. 0 = switched off."""
        if not soft_line_on():
            return 0
        if self._ways_told is not None:
            return int(self._ways_told)             # (FORMHP-PASS-WAYS: the ways were turned, the price is a guess for a wider one)
        return max(int(self.cap), self._known_rows()) if soft_rest_on() else self._known_rows()

    def _known_rows(self) -> int:
        """The widest pass that was measured, at least a short question's."""
        return max([SMALL_PASS_ROWS, _PIECE.known_rows()] + [int(r) for r, _g in self.demand_points] + ([int(self.sample[0])] if self.sample is not None else []))

    def _soft_line(self, rows: int) -> bool:
        return int(rows) <= self._soft_rows()

    def _pass_less(self, rows: int, rest: Optional[int], avail: int, hull: Any, note: str = "") -> Tuple[int, str]:
        """qwen-1224 (FORMHP-SOFT-LINE):
        the search keeps the plan line's 1 024 MiB free. Where the card's bytes over the HARD line read what waits (``rest``: the first request's rows, the seatable ones behind it with them) in a pass LESS, the
        width is the smallest that does so; where they save none it stays, and with it the gigabyte.
        Start 16 (74b8a40c1e), 24.12.2026, 34 questions of an agent's length with the next pass's bytes kept free for them (1 510 and 1 705 MiB there, 609 to 1 066 needed): 24 of them had the
        5090 lend 126 to 288 expert rows first, 200 ms on the scheduler's thread, for the gigabyte beside the pass. -> (rows, the line's note)"""
        try:
            first, page, known = int(rest or 0), int(self.page), min(int(self.cap), self._soft_rows())
            n = max(first, int(getattr(self, "pass_rest", 0) or 0))
            if first <= 0 or n <= int(rows) or known <= int(rows):
                return int(rows), note
            if -(-n // known) >= -(-n // int(rows)):      # not even the widest pass there is would read it in fewer: the first search's answer stands, and no price is asked for a second one
                return int(rows), note
            price, left = self._need_fn(hull), self._over_hard(avail, min(known, -(-n // page) * page))

            def need_(r: int) -> int:                                           # (a second request in the pass: dearer at the same rows, measured 2 698 against 2 279 MiB)
                return int(price(r) * (SEVERAL_PRICE if r - page >= first else 1.0))

            def widen(upto: int, room: int) -> Tuple[int, int, int]:                # (rows, passes, need): the smallest width that reads ``n`` in the fewest passes ``room`` allows; the searched width where none saves one
                widest = fit_rows(upto, room + plan_line_mib() * MIB, page, self.sample, fit=hull, need=need_, near=self._near.get(("less", upto == known)))
                self._near["less", upto == known] = int(widest)
                parts = -(-n // widest)
                want = min(widest, -(-(-(-n // parts)) // page) * page)
                need = need_(want)
                return (int(rows), -(-n // int(rows)), 0) if parts >= -(-n // int(rows)) or want <= int(rows) or need > room else (want, parts, need)

            want, parts, need = widen(known, left)
            if want <= int(rows):
                return int(rows), note
            PASS_LESS["n"] += 1
            line = "the hard line"
            if soft_rest_on() and getattr(self, "_meas_room", None) is not None and (PASS_LESS["n"] <= 8 or PASS_LESS["n"] % 64 == 0):      # (a third search for this line alone: every card stands meanwhile)
                upto = min(int(self.cap), self._known_rows())
                old = widen(upto, self._over_hard_before(int(avail) - hard_line_mib() * MIB)) if upto > int(rows) else (int(rows), -(-n // int(rows)), 0)
                PASS_LESS["passes"], PASS_LESS["before"] = PASS_LESS.get("passes", 0) + parts, PASS_LESS.get("before", 0) + old[1]
                line = f"what stays free ({_rest.text()}); by the line of before {old[0]} rows in {old[1]}, so far {PASS_LESS['passes']} passes instead of {PASS_LESS['before']}"
            return want, (f"{note} soft-line {int(rows)} -> {want} rows (reads {n} in {parts} pass(es) instead of {-(-n // int(rows))}; need {need // MIB} MiB of {left // MIB} over {line}, "
                          f"the plan line {plan_line_mib()} is a target)")
        except Exception as exc:  # noqa: BLE001 -- the width as the search found it
            _named_swallow("soft line", exc, "the searched width")
            return int(rows), note

    def _note_low(self, rows: int, grown: int) -> None:
        """What a pass left free at its lowest (the driver's free bytes at its decision less what it grew by): a line at every new lowest under the plan line."""
        try:
            free0 = int(getattr(self, "_free0", 0) or 0)
            low = (free0 - max(0, int(grown))) // MIB
            if free0 <= 0 or low >= plan_line_mib() or (PASS_LESS["low_mib"] is not None and low > PASS_LESS["low_mib"] - 16):
                return
            PASS_LESS["low_mib"] = low
            logger.info("FORMHP-SOFT-LINE a new lowest: %d MiB free inside a pass of %d rows (plan line %d, a target; hard line %d); widths it gave way for: %d", low, int(rows), plan_line_mib(), hard_line_mib(),
                        int(PASS_LESS["n"]))
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    def _leave_the_item(self, ex: Any, held: int) -> Tuple[int, str]:
        """qwen-1224 (FORMHP-SMALL-PASS-ROOM): a room that goes back leaves the next short question its bytes (``Hauptverteiler.room_back_keeps``). -> (bytes still on loan, the line's words)"""
        try:
            from flliper.srt import formhp_vram_haus as _vh

            kept = float(_vh.BOSS.room_back_keeps(ex))
            return (int(held), "") if kept <= 0.0 else (int(ex.transient), f"; {kept:.0f} MiB of it stay free for the next short question")
        except Exception as exc:  # noqa: BLE001 -- all of it goes back, as before
            _named_swallow("room back keeps", exc, "the whole room goes back")
            return int(held), ""

    def _c1_reach(self, torch_mod: Any, rows: int, avail: int, free: int, cache: int, priv: int, kept_free: int, general: int,
                  pool_book: int, books: int, hull: Any, avail_alloc: Optional[int] = None, hard_alloc: Optional[int] = None,
                  hard_ledger: Optional[int] = None) -> Tuple[int, int, int, int, int, int, str]:
        """formhp-c1fix-1104 (D1 C1; 230bp: rows=448 need=1015 avail=2042 with free 887 -> NEAR-OOM
        free 327, the cache GREW by 559 MiB): a GENERAL-pool pass (no pass pool: the pool passes get their empty_cache from ``request_empty``) whose
        price reaches past the driver-free bytes relies on the counted cache -- but a free block serves only an allocation on its own stream, and a
        wholly free segment of another stream comes back only through empty_cache or a failed cudaMalloc (driver-free exhausted: the NEAR-OOM).
        PREFILL FIRST: the width stays -- the other streams' whole-free cache is handed to the driver NOW (forced trim, the side-read
        guard kept). Only when that cannot run (a side read, a trim < 1 s ago) the unreachable bytes leave avail and the width is refit: the price
        rises by exactly the unreachable cache (:func:`c1_unreachable_bytes`), never by a flat margin. Returns (rows, avail, free, cache,
        general, pool_book, note).

        v2 (review c1-d2b1-review-1104): F1 a PARTIAL trim -- the driver gets back less than ``unreach`` (a block re-taken between census and trim,
        a block with open stream uses) -- leaves exactly the rest ``unreach - returned`` out of avail and refits; F2 the rest is taken off the
        ALLOCATOR sum (``avail_alloc``: free + general - books - pool_book, before the ledger ceiling) and only then bounded by the ceiling --
        ``min(avail_alloc - rest, avail)`` -- because the ceiling (NVML total - booked posts) never held that cache; F4 whole-free cache on a stream
        whose bytes ``books`` already holds (the expert fill lane, ``fill_transient_bytes``) is not taken twice (:func:`c1_booked_stream_whole`);
        F5 after a trim the kept census carries the rest only (the trim returned those segments)."""
        if not c1_on():
            return rows, avail, free, cache, general, pool_book, ""
        try:
            from flliper.srt import formhp_pfpool as _pp_c1

            if _pp_c1.pool_pass_rows(int(rows)):
                return rows, avail, free, cache, general, pool_book, ""
        except Exception:  # noqa: BLE001 -- no pool module: every pass is a general-pool pass
            pass
        need = int(self._need_fn(hull)(int(rows)))
        driver_part = int(free) - int(books) - plan_line_mib() * MIB
        if need <= driver_part:
            return rows, avail, free, cache, general, pool_book, ""
        C1["relied"] += 1
        census = streams_sample(torch_mod, int(general), int(priv), force=True)
        if census is None:
            last = STREAMS.get("last")
            import time as _t

            if last is not None and _t.monotonic() - float(last.get("t", -1e18)) <= STREAMS_FRESH_S:
                census = last
        if census is None:
            C1["no_census"] += 1
            return rows, avail, free, cache, general, pool_book, " c1: no stream census (the fit counts every stream's cache)"
        booked_whole = c1_booked_stream_whole(census, int(census.get("own_stream", 0) or 0))  # F4
        unreach = max(0, c1_unreachable_bytes(general, pool_book, census) - booked_whole)
        if unreach < C1_MIN_MIB * MIB:
            return rows, avail, free, cache, general, pool_book, ""
        returnable = max(0, int(cache) - int(priv) - int(kept_free) - int(pool_book))
        free2, cache2 = trim_general_cache(torch_mod, int(free), int(cache), returnable, force=True, min_return_mib=C1_MIN_MIB)
        returned = max(0, int(free2) - int(free))   # F1: what the driver really got back (0 when the trim did not run or raised)
        # the trim returns the OWN stream's whole-free segments too: only what exceeds them is credited to the unreachable part (conservative)
        rest = max(0, int(unreach) - max(0, returned - int(census.get("own_whole", 0) or 0)))
        note = ""
        if returned > 0:
            C1["trimmed"] += 1
            free, cache = int(free2), int(cache2)
            general = max(0, int(cache) - int(priv) - int(kept_free))
            pool_book = min(int(pool_book), general)
            last = STREAMS.get("last")
            if isinstance(last, dict):  # F5: the trim handed those segments back -- the kept census keeps the rest only
                last["other_whole"] = int(rest)
            note = (f" c1: forced trim returned {returned // MIB} of {unreach // MIB} MiB other-stream whole-free (driver free "
                    f"{(int(free2) - returned) // MIB} -> {int(free2) // MIB} MiB)")
        if rest < C1_MIN_MIB * MIB:
            return rows, avail, free, cache, general, pool_book, note + ("; width kept" if note else "")
        base = int(avail) if avail_alloc is None else int(avail_alloc)
        avail2 = min(int(avail), max(0, base - int(rest)))   # F2: the rest off the allocator sum, then the ceiling as before
        # formhp-vramnext-1111: the refit's hard budget follows the same cut -- the unreachable cache is lost on the allocator side too, the
        # ledger's physical room is not; the tuple form of the return is unchanged (None defaults keep every other caller on the old search).
        hard2 = None
        if hard_alloc is not None:
            ha = max(0, int(hard_alloc) - int(rest))
            hard2 = ha if hard_ledger is None else max(0, min(ha, int(hard_ledger)))
        rows2 = fit_rows(self.cap, avail2, self.page, self.sample, mib_per_row=self.demand_mib_per_row, fit=hull, need=self._need_fn(hull),
                         hard_budget=hard2)
        C1["cut"] += 1
        C1["cut_mib"] += int(rest) // MIB
        if booked_whole:
            note += f" (fill lane's {booked_whole // MIB} MiB booked already, not taken twice)"
        return (int(rows2), avail2, free, cache, general, pool_book,
                note + f" c1: avail {int(avail) // MIB} -> {avail2 // MIB} MiB (other-stream whole-free cache {rest // MIB} MiB unreachable"
                f"{'' if returned else ', no trim now'}; from the allocator sum {base // MIB} MiB, ceiling kept) -> rows {int(rows)} -> {int(rows2)}")

    def _open_measure(self, torch: Any, rows: int, forward_ct: int) -> None:
        """What the coming pass takes is measured from here on and read in front of the next one (:meth:`_collect`): the rows decided, the tensors and the reserved bytes of now, the last passes before it."""
        if self._watch is not None:
            PW.close(self._watch)
        self._watch = PW.open_watch(torch.cuda)  # re-bases the counter, survives every later re-base
        self._held_ran = None
        try:  # formhp-w64f2-1103: the reserved bytes when this watch opened (after a cache trim of this decide) -- prepass_growth's base
            self._watch_res0 = int(torch.cuda.memory_reserved())
        except Exception:  # noqa: BLE001
            self._watch_res0 = None
        self._last = (rows, int(torch.cuda.memory_allocated()), int(forward_ct))
        self._refused0 = _SA.refused(torch)
        if self.need_mem is not None:
            self._cpu_tier_n = self._cpu_tier_count()
        self._other0 = _other_passes()                                      # (FORMHP-PD: :meth:`_keep_out`)
        self._asked_ran = bool(ASKED["rows"])
        self._last_stage = stage_pass_no_learn_on() and _stage_pass_now()   # (475) a PF2b stage pass teaches today's price nothing
        try:
            from flliper.srt import formhp_pfpool as _ppl

            self._pool_pass_id0 = int(_ppl.last_pass()["id"])
            # formhp-roomsmall-1104 RS-4: the small-pass readings up to HERE belong to earlier passes; only a newer one is this decision's point
            _rd_rs = _ppl.small_pass_reading()
            self._small_id0 = int(_rd_rs["id"]) if _rd_rs else 0
        except Exception:  # noqa: BLE001
            self._pool_pass_id0 = 0
            self._small_id0 = 0

    #: FORMHP-RESERVE: what the pass sized last takes, what of the card's free and unused bytes is not for it, and what it was booked at; None = nothing is kept free, or it was not sized by its price.
    #: Not for it is what has been promised to somebody (``fill``, ``coming``) and what is kept free. What might start beside it (:func:`side_transient_bytes`) makes a pass narrower and holds nobody: that
    #: memory is free, and a prompt that has no page but for it would wait, or be refused, for a copy that may never come
    sized: Optional[Tuple[int, int, int]] = None
    #: the same of the pass that was let through last, until it is launched
    passed: Optional[Tuple[int, int, int]] = None

    def rows_priced(self) -> str:
        """The rows the last price was for."""
        return f"{int(self._booked_as[1])} rows" if getattr(self, "_booked_as", None) else "rows"

    @staticmethod
    def lacks(sized: Sequence[int]) -> int:
        """Bytes a pass sized like this would take of what the owner of the card keeps free, by what the card has at this moment: what is lent counts when it has come. 0 or less = none."""
        import torch

        try:
            has = int(torch.cuda.mem_get_info()[0]) + general_cache_bytes(torch)
        except Exception:  # noqa: BLE001 -- nobody can say: the pass runs, as before
            return 0
        return int(sized[0]) + int(sized[1]) - has

    @staticmethod
    def _book_pass(ctx: Any, rows: int, eff: int, hold_rows: int, hold_b: int) -> None:
        """The pass's need in the card's book, until the pass has ended (formhp_pfpool._ledger_pass_end)."""
        try:
            from flliper.srt import formhp_vram_ledger as _fvl

            try:  # nemochonk-1219 (p6): a fresh-priced pass beside the kept pool it replaces / re-uses is booked once (set BEFORE the hold names the sum)
                from flliper.srt import formhp_pfpool as _pp_net

                try:
                    _cr_net = int(ctx.credit(int(rows)))       # p6b: what the price took off for the kept pool is not counted twice
                except Exception:  # noqa: BLE001 -- no price context: no credit known
                    _cr_net = 0
                _pp_net._ledger_net(_pp_net.ledger_fresh_net_bytes(int(rows), int(eff), _cr_net))
            except Exception:  # noqa: BLE001 -- an instrument
                _fvl.pass_net(0.0)
            if hold_rows != int(rows):                # p8c: the net of the rows the hold is booked at
                try:
                    _pp_net._ledger_net(_pp_net.ledger_fresh_net_bytes(int(hold_rows), int(hold_b), int(ctx.credit(int(hold_rows)))))
                except Exception:  # noqa: BLE001 -- an instrument: the decided width's net stays (the ledger caps it by the live scopes)
                    pass
            from flliper.srt import formhp_short_room as _sr

            _sr.note_decided(int(hold_rows), hold_b / MIB)
            _lend_net_for_hold(hold_b / MIB)          # nemochonk-1222: the lent levels this pass takes back are booked once (set BEFORE the hold)
            _fvl.hold(CHUNK_HOLD_NAME, hold_b / MIB, lent=True)
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    @staticmethod
    def _lent_now() -> int:
        """Bytes of the experts' room on loan to the prompts."""
        ke = sys.modules.get("flliper.srt.formhp_kv_elastic")
        ex = ke.installed() if ke is not None else None
        return int(getattr(ex, "transient", 0) or 0)

    # -- FORMHP-SAME-AGAIN (formhp_same_again) --------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _have() -> int:
        """What the card has for a pass: the driver's free bytes, the allocator's cache and the lent rows that come back in front of it, less what is on its way to the card (read first, as a decision does).
        Free bytes inside the kept pass pool are in it: what a pass takes beside its pool is asked for itself (:meth:`again`)."""
        import torch

        coming = ceiling_mapup_pending_bytes() + seat_map_pending_bytes()
        return int(_driver_free(torch)[0]) + _lend_returnable() + int(torch.cuda.memory_reserved()) - int(torch.cuda.memory_allocated()) - int(coming)

    def again_note(self) -> Optional[Dict[str, Any]]:
        """What the decision just made leaves for a pass like it. None = no pass is like this one: a virtual window, a room that is only now being lent, a kept pool given back in front of it, a price that no
        pass has shown yet."""
        if self.sample is None or self._last is None or self._vw is not None or self._decided_drop or bool(getattr(self, "last_room_grow", False)):
            return None
        from flliper.srt import formhp_kvstream as KS

        return dict(rows=int(self._last[0]), sample=self.sample, have=self._have(), spare=max(0, int(self._decided_avail) - int(self._decided_need)), need=int(self._decided_need), took=0,
                    arena=bool(KS.arena_admitted()))

    def again(self, forward_ct: int, rec: Dict[str, Any], prefix: int, staged: Any, left: int) -> str:
        """The coming pass is the last one once more, for a prompt with ``left`` rows to read behind ``prefix`` cached ones. "" = it is, and everything is set that a decision sets anew for each pass; else why
        it has to be worked out (the decision then sets all of it itself). Width, room and price stand as decided.

        The pass before it is measured as ever. Its reserved bytes say what such a pass takes from the driver: is that free beside what others were promised, the allocator keeps its cache in front of the pass
        (a decision gives it back when its price reaches into it, and the pass takes the same bytes again)."""
        import torch

        from flliper.srt import formhp_kvstream as KS
        from flliper.srt import formhp_pfpool as PP

        rows, width = int(rec["rows"]), int(rec["width"])
        PP.set_pass_prefix(prefix)
        KS.set_pass(left)
        KS.set_pass_requests(staged)
        before = int(getattr(self, "_pool_pass_id0", 0) or 0)
        if self._collect(torch, forward_ct) is False:
            return "the pass before has not run"
        self._need_begin()
        most = self._refused_width()
        if most is not None and width > most:
            return "the card refused an allocation"
        if self.sample != rec["sample"]:
            return "another price"
        more = self._have() - int(rec["have"])
        if more < -int(rec["spare"]):
            return "the card has less"
        gross = self._priced_at
        if rows < int(rec["cap"]) and more > 0 and gross is not None and int(gross[1]) > 0:
            wider = min(int(rec["cap"]), rows + int(more * int(gross[0]) / int(gross[1])))
            if -(-left // wider) < -(-left // rows):
                return "the card has more"                                         # .. enough to read the rest in fewer passes
        if int(self._peer_cap(rows)[0]) < width:
            return "a partner card has less"
        staging = _kv_staging(rows)
        KS.note_priced(staging)
        extra = int(KS.arena_admit(rows, int(self._arena_ask[0]), int(staging), soft_bytes=int(self._arena_ask[1])))
        if extra > 0:
            KS.note_priced_arena(extra)
        if bool(KS.arena_admitted()) != rec["arena"]:
            return "another place for its K/V"
        last = PP.last_pass()
        if int(last["id"]) > before and int(last.get("own_peak", 0) or 0) > 0:
            rec["took"] = max(int(rec["took"]), int(last["own_peak"]) - int(last["res_start"]))
        ahead, stage = side_transient_bytes()
        reserve = user_reserve_bytes() if _switch("FLLIPER_FORMHP_CHUNK_FIT_SIDE_BOOK") else 0
        books = books_bytes(fill_transient_bytes(), ahead, stage, reserve, 0) + ceiling_mapup_pending_bytes() + seat_map_pending_bytes()
        free = int(_driver_free(torch)[0]) + _lend_returnable()
        takes = (int(rec["took"]) or int(rec["need"])) + int(PP.qsa_logits_bytes(width, int(prefix) + width))      # (its context buffer may be the next size up)
        # ds41-1227: what a pass takes from the DRIVER -- its pool's growth and all that lies beside the pool -- has to be there over the hard line, with what the cache gives back in front of it. The sum above
        # does not see it: the pool grew from 3 714 to 5 222 MiB over five passes (start 44), and every MiB the driver lost the allocator's cache had more
        loose = max(0, int(general_cache_bytes(torch)) - int(PP.pinned_general_bytes(torch)))
        if free + loose - books - takes < hard_line_mib() * MIB:
            return "the card has less beside the pool"
        self.sized = (takes, books - int(ahead) - int(stage) + int(PP.pinned_general_bytes(torch)) + (0 if reserve > 0 else user_reserve_bytes()), int(self._booked_as[4])) if user_reserve_bytes() > 0 else None
        PP.request_empty(PP.pool_pass_rows(width) and free - books - takes < NEAR_OOM_MIB * MIB, keep=True)
        self._res0, self._free0, self._decide_ct = int(torch.cuda.memory_reserved()), free, int(forward_ct)
        self._open_measure(torch, rows, forward_ct)
        self._book_pass(*self._booked_as)
        self._book_way(anew=False)
        self._name_missed(int(self._booked_as[3]), bool(self._decided_drop))
        self.cap, self.pass_rest, self.last_width, self.last_room_grow, self._room_need_t = int(rec["cap"]), int(left), width, False, self.clock()
        self._pend, self._pend_t, self._pend_dseq, self._pend_run = rows, self.clock(), int(DECODE_SEQ[0]), (rows, width)
        return ""

    @_PM.decision
    def decide(self, forward_ct: int, first_rem: Optional[int] = None, more_waiting: bool = False,
               first_prefix: Optional[int] = None) -> int:
        """The chunk width of this prefill pass. formhp-pleconv-1028: ``first_rem`` = the rows the pass's first request still
        has to prefill (the chunked request's rest, else the first waiting request's), ``more_waiting`` = another request
        can be seated behind it -- together the scheduler's forecast whether the pass will carry more than one request.
        formhp-oom229d-1101: ``first_prefix`` = the rows of that request already in the cache (its context before this pass) --
        the pool price's context term (``formhp_pfpool.context_term_bytes``) reads it (None = the value the scheduler hook set,
        formhp_scheduler_hooks.pass_prefix_forecast)."""
        import torch

        try:  # formhp-kvstage-price-1102: the rows the first request still has to prefill (the staging price's sequence end)
            from flliper.srt import formhp_kvstream as _ks_stage

            _ks_stage.set_pass(first_rem)
            if first_prefix is not None:
                _ks_stage.set_pass_requests(())  # an explicit first prefix: the first request alone
        except Exception:  # noqa: BLE001 -- no streaming module: no staging price
            pass
        if first_prefix is not None:
            try:
                from flliper.srt import formhp_pfpool as _pp_ctx

                _pp_ctx.set_pass_prefix(first_prefix)
            except Exception:  # noqa: BLE001 -- no pool module: no context term
                pass

        pending = self._collect(torch, forward_ct) is False
        self._need_begin()   # qwen-uebertrag-1223 FORMHP-CHUNK-NEED
        _PM.begin()   # nemochonk-1223: what the pass before taught is learned -- from here every price is worked out once
        self._decide_ct = int(forward_ct)  # formhp-roomgate-1028: a room grow of this pass is stamped with it
        self._pre_chunk_returns(torch, first_rem, more_waiting)   # formhp-pfroom-1113: every posten gives back what the chunk does not need BEFORE the card is read
        _PM.begin()   # ... and anew: what was to go back went back (a pool, a share it was measured to return)
        # pd-v100 1223: what is on its way to the card, read BEFORE the card -- the map thread ends a seat pair (702 MiB) whenever it is done: between the two reads the other way round, the pair was
        # neither on its way any more nor missing in the free figure; so it is taken off twice at the worst, for one pass
        coming = ceiling_mapup_pending_bytes() + seat_map_pending_bytes()
        free, _total = _driver_free(torch)  # formhp-roundside-B1-1105: the side sample less the reserved growth since (or direct)
        free = int(free) + _lend_returnable()   # nemochonk-422b-1222: the lent expert rows go back before this pass launches (Basalt: the prompt lends first)
        _res0 = int(torch.cuda.memory_reserved())
        cache = _res0 - int(torch.cuda.memory_allocated())
        self._res0, self._free0 = _res0, int(free)  # formhp-sidepool-1102 v3: a LAYERPF window's reserved growth is tested against this free
        graph_private_refresh(torch)
        try:  # formhp-nearoom-1102: hand the whole-free general cache back to the driver when driver-free is under the line
            import time as _tm

            _own = saturating_model()
            _long = _own and int(first_rem or 0) >= TRIM_NOW_ROWS
            # nemochonk-422b-1223: a long prompt asks for its cache back when its next chunk would be cut without it, not only at the near-OOM line
            _line_t = max(cache_trim_line_bytes(), _long_chunk_line(int(first_rem or 0))) if _long else cache_trim_line_bytes()
            # nemochonk-422b-1223 (device nacht30): the LAST piece of a long prompt is short (186 of 293 750 rows) and stands beside everything the wide passes
            # keep -- 818 MiB free, 1 135 MiB of returnable cache, the trim left to the side thread: 47 MiB at its peak. A kept pass pool says a wide prefill was just here
            _long = _long or (_own and int(free) < _line_t and _kept_pass_pool())
            if (int(free) < _line_t and _switch("FLLIPER_FORMHP_CHUNK_CACHE_TRIM")
                    and (_long or _tm.monotonic() - float(CACHE_TRIM["t"]) >= CACHE_TRIM_PERIOD_S)):
                from flliper.srt import formhp_pfpool as _pp_t

                _priv_t = min(max(0, cache), graph_private_free_bytes())
                _kept_t = int(_pp_t.kept_free_bytes()) if _pp_t.on() else 0
                _ret_t = max(0, cache - _priv_t - _kept_t - int(_pp_t.pinned_general_bytes(torch)))
                _n_t = CACHE_TRIM["n"]
                free, cache = trim_general_cache(torch, int(free), cache, _ret_t, now_please=_long, line=_line_t)
                if CACHE_TRIM["n"] != _n_t:
                    free = int(free) + _lend_returnable()      # (the trim reads the driver anew: the lent rows go back all the same)
        except Exception:  # noqa: BLE001 -- no pool module: the planner's figures as read
            pass
        # formhp-oomab2-1027 (formb81 line 8291 PDFLIP-GRAPH-POOL: allocator_cache_mib=894 = private_free_mib=600 + general 294;
        # line 8335 counted "cache 1054" whole): the free blocks of the graph/tag private pools are reserved-but-unallocated, yet
        # no eager allocation of the chunk can take them -- only the GENERAL cache is avail
        graph_private_refresh(torch)                                # (nothing is read where the trim above gave nothing back)
        priv = min(max(0, cache), graph_private_free_bytes())
        # formhp-pleconv-1028 (Paket-G review, formb126): the expert fill's stream pool / pending first batch is booked --
        # cached bytes the forward cannot take, or driver-free bytes the fill takes beside this chunk
        fill = fill_transient_bytes()
        ahead, stage = side_transient_bytes()
        # formhp-sidebook-1029 (formb174 db0068606f TP0 "#1028c BOUND driver_free ... 311.1 MiB" with the user
        # reserve at 896 MiB; COLDSTREAM OutOfMemoryError 7.12 MiB free): the pass planned down to the near-OOM line,
        # through the reserve the hand-back keep and the fill line leave free -- raising the reserve (the OOM rule's step)
        # bought nothing.
        reserve = user_reserve_bytes() if _switch("FLLIPER_FORMHP_CHUNK_FIT_SIDE_BOOK") else 0
        # formhp-pfpool-1029: the pass's transient lives in its own pool -- it takes driver-free bytes and every wholly free
        # general segment (the allocator releases them for it), never the general pool's split-free bytes (free blocks in
        # segments that hold live blocks): booked here, so the plan has no unbooked peak
        pool_book = 0
        kept_free = 0
        _pp = None
        try:
            from flliper.srt import formhp_pfpool as _pp

            # formhp-pfpool-fix-1030 DOUBLE COUNT: the kept pools' free bytes are neither graph-private (``priv`` leaves them out
            # since this fix) nor general cache: they are taken out of ``cache`` here, live, and a pass the kept shared pool was
            # sized for gets them as a credit on its price (effective_need_bytes -> _pool_credit). Before: subtracted as
            # graph-private from a stale record AND never credited (release boot avail 4000 MiB with cache 10232)
            if _pp.on():
                kept_free = int(_pp.kept_free_bytes())
            pool_book = min(max(0, cache - priv - kept_free), int(_pp.pinned_general_bytes(torch)))
        except Exception:  # noqa: BLE001 -- no pool module: nothing booked
            pool_book, kept_free, _pp = 0, 0, None
        general = general_cache_bytes(torch)   # formhp-vramnext-1111 (review A 1.3): same figure as ``max(0, cache - priv - kept_free)`` above -- one rule in one helper
        streams_sample(torch, int(general), int(priv))  # formhp-c1streams-1104: the sampled per-stream census (instrument; no sync)
        STREAMS["idle_due"] = True   # nemochonk-1222: this pass will move blocks -- the next census is taken when the server goes idle
        # formhp-sideread-1102: a chunk that runs beside the seats on the side thread (stage 1b-S) is live WITH a decode round: the
        # round's measured transient (rolling p90 of the phase=round windows, formhp_round_transient) is booked beside it.
        # ``side_book_bytes`` is set by the scheduler hook for this pass (0 = no side overlap / unmeasured / switch off).
        side_round = max(0, int(getattr(self, "side_book_bytes", 0) or 0))
        books = books_bytes(fill, ahead, stage, reserve, side_round) + coming   # formhp-verein-1111 A: subtract a running ceiling map-up's planned bytes (lendmapup-1108)
        avail = avail_bytes(int(free) + _alias_free_bytes(), general, books, pool_book)  # formhp-roomalias-1111: alias cells the pass can take directly; 'free' itself (self._free0, CACHE-TRIM, near-OOM) stays the real driver value
        self._meas_room = None
        may_start = int(ahead) + int(stage)                       # (FORMHP-RESERVE: as booked here. ``stage`` is raised further down, to what the exchange may take beside the pass)
        kept_off = int(books) - may_start + int(pool_book) - _alias_free_bytes() + (0 if reserve > 0 else user_reserve_bytes())      # (.. what of the free and the unused bytes is not the pass's, whatever line is asked)
        avail_alloc = int(avail)  # formhp-c1fix-1104 v2 F2: the allocator sum before the ledger ceiling (the C1 cut takes its rest off THIS)
        # formhp-k4-overbook-1102 PHYSICAL CEILING (164649: avail 7414 MiB = free 4395 + cache 3359 -- graph-private unknown, the decode
        # allocator cache the ledger books as an entry -- while the VRAM ledger's physical room was 32607 - (31310 - room 4861) - 400 = 5758 MiB;
        # it had logged OVERBOOKED 33428 > 32607, the chunk then took the card to 1 MiB free): avail never exceeds what the card has
        # unbooked. + the plan line, which fit_rows takes off again: the budget is min(avail - plan line, physical room).
        ceil_note = ""
        _hr_bytes: Optional[int] = None  # formhp-vramnext-1111: the ledger's physical room in bytes, the hard budget's ledger side
        _hr_book: Optional[float] = None  # nemochonk-1219 (p8c): the BOOK's room in MiB as the ledger gave it (``_hr_bytes`` becomes the measured room where the card overrules the book)
        _hr_page_short = False            # ... and whether it carries one page (p8 a: it does not -> the measured card decides, no cap)
        _fe_room, _fe_gap = None, 0  # formhp-feffect-1102 (strand 6): FEATURE-EFFECT name=chunk-fit-ceiling
        if _switch("FLLIPER_FORMHP_CHUNK_FIT_LEDGER_CEILING"):
            try:
                from flliper.srt import formhp_vram_ledger as _fvl_c

                hr = _fvl_c.hard_room_mib(CHUNK_HOLD_NAME)
                if hr is not None:
                    _free_m = _ceiling_free_window_min(int(free), fresh=int(first_rem or 0) >= TRIM_NOW_ROWS and _long_chunk_line(int(first_rem or 0)) > 0)   # formhp-ceiling-a1-1112: every decision records its reading (the window is the card's, not the pessimistic ticks')
                    _hr_bytes = int(float(hr) * MIB)
                    _hr_book = float(hr)
                    cap_b = max(0, int(float(hr) * MIB)) + plan_line_mib() * MIB
                    _fe_room = cap_b
                    # formhp-ceiling-a1-1112 (decision, qwen (78); review F1): a book room <= 0 (``hr``) makes ``cap_b`` EXACTLY the plan line, ``fit_rows`` takes the plan
                    # line off again (budget 0) and the hard budget floors at 0: 64 rows with 4249 MiB measured free (hf7d3-C1: ~44 % of the CHUNK-FIT lines at rows = page) -- also with an ``avail`` at or
                    # below the plan line (free 900, floor 400: ~500 MiB are usable, rows = 64). The 1-GB plan line is a plan TARGET, never a runtime gate (hard = near-OOM 400 + user
                    # reserve + the OOM step): with no booked room the MEASURED card decides whatever the gap's size and wherever ``avail`` stands against the plan line (evaluated BEFORE ``cap_b < avail``)
                    _no_room = float(hr) <= 0.0
                    # nemochonk-1219 (p8) A BOOK ROOM THAT DOES NOT CARRY ONE PAGE IS NO BOOKED ROOM. The rule above lets the MEASURED card decide at a room
                    # <= 0; a room of a few MiB above 0 starves the pass the same way and was left to the book. Under an armed K/V ladder the experts fill
                    # the card to the plan line, so the book's room IS about 0 at every small pass -- on one side of 0 the pass runs, on the other it buys
                    # a room. Device 20.12., Mistral Large 5, page 1: "CHUNK-FIT
                    # rows=1 cap=4096 need=460 MiB avail=1026 MiB (free 1682 + cache 1056 - graph-private 876) ... ledger-ceiling avail 1493 -> 1026 MiB
                    # (physical room 2 MiB ..." for a 32-row request -> "VRAMHAUS ... grant room 0->745 ... opfer KE (S2)" -> "KVELASTIC grow ...
                    # demoted=252 ... ms=676.3" -> "KV-WAIT kind=chunk ms=676.3 ... why=room", and back after the pass (four requests in a row);
                    #  with "physical room -4 MiB" the same boot ran "rows=192 need=557 MiB avail=1376 MiB" without a room. (Qwen's page is 64
                    # rows -- its compressed index addresses full//ratio -- and one page is never refused, fit_rows: a request of <= 64 rows never met
                    # this edge there; one of 65..1023 rows does.) "Does not carry one page" = the room is below the page's own price before any credit
                    # (the smallest pass by this fit's price); then the measured card decides exactly as at a room <= 0: the cap is never above the
                    # driver's free less the card's floor (user reserve + near-OOM 400 + OOM step), the plan line stays the budget unless the page misses
                    # it (soft plan line), the pass's hold is booked as before, and every such decision is a CHUNK-FIT line.
                    _page_short = 0
                    if not _no_room:
                        try:
                            _pg_raw = int(effective_need_bytes(int(self.page), self.sample, mib_per_row=self.demand_mib_per_row, fit=self.demand_fit()))
                        except Exception as _e_pg:  # noqa: BLE001 -- the book's room as before, named
                            _named_swallow("page room", _e_pg, "the book's room")
                            _pg_raw = 0
                        if int(_hr_bytes) < _pg_raw:
                            _no_room, _page_short = True, _pg_raw
                            _hr_page_short = True
                            PAGE_ROOM["short"] = int(PAGE_ROOM["short"]) + 1

                    def _measured_cap() -> Tuple[int, int, int, int, int]:
                        """formhp-ceiling-1112 / A1 / F2: (measured room, its cap = room + the plan line (fit_rows takes it off again), free window minimum, owed return, floor MiB). Room = min(now, window
                        minimum) of the driver's free - what the Hauptverteiler is giving back (A1) - the card's floor (user reserve + near-OOM + OOM step) - the side bookings that are NOT on the card
                        yet (``books`` less the user reserve, which the floor holds already: fill, kv-ahead, swap staging, the side round, a running map-up -- review F2: ``avail`` took them off, this figure
                        did not, and ``min(avail, ...)`` lets the allocator's general cache G cover them)."""
                        _floor = max(int(NEAR_OOM_MIB), int(_fvl_c.card_floor_mib(NEAR_OOM_MIB)))
                        _owed = _return_owed_bytes()
                        _books_nr = max(0, int(books) - int(reserve))
                        _room = max(0, int(_free_m) - _owed - _books_nr - _floor * MIB)
                        return _room, _room + plan_line_mib() * MIB, int(_free_m), _owed, _floor

                    # qwen-1224: a pass priced by measurement is held against this (:meth:`_over_hard`): the reading of NOW -- the window's minimum is the one in front of a loan that was made for this very pass
                    # (FLLIPER_FORMHP_CHUNK_FIT_CEILING_MEASURED=0: the book alone decides, here too)
                    self._meas_room = None if not _switch("FLLIPER_FORMHP_CHUNK_FIT_CEILING_MEASURED") else max(0, int(free) - _return_owed_bytes() - max(0, int(books) - int(reserve)) - max(int(NEAR_OOM_MIB), int(_fvl_c.card_floor_mib(NEAR_OOM_MIB))) * MIB)

                    if cap_b < avail:
                        ceil_note = (f" ledger-ceiling avail {avail // MIB} -> {cap_b // MIB} MiB (physical room {float(hr):.0f} MiB = NVML total - "
                                     f"booked without this chunk - user reserve - near-OOM; formhp-k4-overbook-1102)")
                        gap_mib = (int(avail) - int(cap_b)) // MIB  # what the allocator shows beyond the ledger's ceiling
                        _fe_gap = int(gap_mib)
                        if gap_mib > CEILING_PESSIMISTIC_GAP_MIB:
                            ceil_note += _ceiling_pessimistic(int(gap_mib), _fvl_c.top_entries(3))
                        if gap_mib > CEILING_PESSIMISTIC_GAP_MIB or _no_room:
                            # formhp-ceiling-1112 (hf7e: free 4249 MiB, ledger room -163 MiB, gap 3193: the chunk fell to 64 rows and the room widening lent 7958 MiB for 6720 rows,
                            # which then never came back): the booking stands ABOVE the card's real use by more than the pessimistic gap -- the MEASURED card decides. Its cap = the driver's
                            # free less the card's floor (user reserve + near-OOM + OOM step) + the plan line (fit_rows takes it off again): nothing the card has not physically free. The
                            # book's cap stays the floor of the cap (max), so the 164649 case (book looser than the measured free) is unchanged. The ask still runs through the Hauptverteiler.
                            if _switch("FLLIPER_FORMHP_CHUNK_FIT_CEILING_MEASURED"):
                                _meas_room_b, _meas_cap_b, _fm, _owed_b, _floor_mib = _measured_cap()
                                if _meas_cap_b > cap_b:
                                    ceil_note += _ceiling_measured_note(cap_b // MIB, min(int(avail), _meas_cap_b) // MIB, int(free) // MIB, _floor_mib, _fvl_c.booked_parts(CHUNK_HOLD_NAME, 3))
                                    ceil_note += (f" [measured free = min(now {int(free) // MIB}, window {int(_fm) // MIB}) - owed return {_owed_b // MIB} - side books "
                                                  f"{max(0, int(books) - int(reserve)) // MIB} MiB; formhp-ceiling-a1-1112]")
                                    if _page_short:
                                        ceil_note += _page_room_note(float(hr), int(self.page), int(_page_short))
                                    cap_b = min(int(avail), _meas_cap_b)
                                    _hr_bytes = max(int(_hr_bytes), _meas_room_b)
                                    _fe_room = cap_b
                        avail = min(int(avail), int(cap_b))
                    elif _no_room and _switch("FLLIPER_FORMHP_CHUNK_FIT_CEILING_MEASURED"):
                        # Review F1 (+ B1 of the re-review): ``avail`` is at or below the plan line (the book's cap IS the plan line). ``avail`` itself stays what the allocator shows -- it is what the
                        # Hauptverteiler is asked with (``_haus_ask``: free_mib; its soft path lets a request through that fits ``min(free_mib, live free) - (400 + OOM step)``), so raising it would
                        # let a page that does not fit the measured room through. What is lifted is the LEDGER side of the hard budget (``_hr_bytes``: the book's room <= 0 floored it at 0): fit_rows'
                        # soft plan line (chunk_fit_soft_plan_on) then widens from the plan line to min(allocator side, measured room) -- but only when the page clears that hard budget.
                        _meas_room_b, _meas_cap_b, _fm, _owed_b, _floor_mib = _measured_cap()
                        if _meas_room_b > int(_hr_bytes):
                            ceil_note += _ceiling_measured_note(int(avail) // MIB, _meas_cap_b // MIB, int(free) // MIB, _floor_mib, _fvl_c.booked_parts(CHUNK_HOLD_NAME, 3))
                            ceil_note += (f" [no booked room, avail {int(avail) // MIB} at/below the plan line {plan_line_mib()}: the hard budget's ledger side is the measured room "
                                          f"{_meas_room_b // MIB} MiB = min(now {int(free) // MIB}, window {int(_fm) // MIB}) - owed return {_owed_b // MIB} - side books "
                                          f"{max(0, int(books) - int(reserve)) // MIB} - floor {_floor_mib}; the plan line is a target; formhp-ceiling-a1-1112]")
                            if _page_short:
                                ceil_note += _page_room_note(float(hr), int(self.page), int(_page_short))
                            _hr_bytes = int(_meas_room_b)
            except Exception as _e_c:  # noqa: BLE001 -- no ledger: the allocator's figure as before
                _named_swallow("ledger ceiling", _e_c, "the allocator's avail")
        # formhp-k4-overbook-1102 UNMEASURED: before this boot's own first sample the plan's price is a measurement only up to its anchor width
        # (164649: 0.41 MiB/row priced, the image measures 0.55-0.74 -- the room converge widened 2880 -> 14912 on the plan's extrapolation)
        anchor_note = ""
        anc = unmeasured_anchor_rows() if self.sample is None else None
        if anc is not None and int(self.cap) > int(anc):
            anchor_note = (f" unmeasured: width <= {int(anc)} rows (the plan's measured anchor) until this boot's first sample "
                           f"(cap {int(self.cap)}; formhp-k4-overbook-1102)")
            self.cap = max(self.page, int(anc) // self.page * self.page)
        self._avail = avail
        try:  # formhp-feffect-1102 (strand 6)
            from flliper.srt import feature_effect_lines as _fel

            _fel.chunk_fit(int(avail), _fe_room, bool(ceil_note), int(_fe_gap), bool(anchor_note), int(self.cap))
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        hull = self.demand_fit()
        # formhp-smallgraph-1108: this decision's live price context (graph replay price, own-stream split credit; none while a map-up runs)
        # review A1: no replay price for a pass on the pdconc side thread or with mm inputs / input embeds (both run eager; set by the scheduler hook)
        self._pf_ctx = PassPriceCtx(first_rem, int(pool_book), _mapup_in_flight(), side=bool(getattr(self, "pf_side_expected", False)),
                                    mm=bool(getattr(self, "pf_first_mm", False)))
        # formhp-vramnext-1111: the caller builds the HARD budget (allocator + ledger, user reserve and OOM step inside); fit_rows only softens the
        # plan line up to THAT figure -- never to a bare avail - near-OOM, which would cut into the reserve and the floor.
        hard_b = hard_budget_bytes(avail_alloc, reserve > 0, _hr_bytes)
        hard_a, hard_l = _hard_budget_parts(avail_alloc, reserve > 0, _hr_bytes)
        lent = int(self._lent_now() > 0)                                               # (with the experts' room and without it: two answers far apart)
        rows = fit_rows(self.cap, avail, self.page, self.sample, mib_per_row=self.demand_mib_per_row, fit=hull,
                        need=self._need_fn(hull), hard_budget=hard_b, near=self._near.get(("fit", lent)))
        self._near["fit", lent] = int(rows)
        rows = whole_rest(int(rows), first_rem, int(self.cap), int(self.page), self._need_fn(hull), hard_b)
        try:  # review A6: the replay price's effect at the decided width (counted; FORMHP-CHUNK-GRAPH-PRICE once per change)
            _gctx = self._pf_ctx
            _gb, _gsrc = _gctx.graph(int(rows))
            _gtaken = int(rows) in (getattr(self, "_pf_used", None) or {})
            graph_effect_note(int(rows), _gctx, _gtaken, _gsrc if _gb is None else ("dearer" if not _gtaken else _gsrc))
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        c1_note = ""
        try:  # formhp-c1fix-1104 (D1 C1): the cache a general-pool pass counts must be cache ITS stream can take
            rows, avail, free, cache, general, pool_book, c1_note = self._c1_reach(
                torch, int(rows), int(avail), int(free), int(cache), int(priv), int(kept_free), int(general), int(pool_book), int(books), hull,
                avail_alloc=avail_alloc, hard_alloc=hard_a, hard_ledger=hard_l)
            # v2 F6: room() / widen / the floor / the VW plan read self._avail -- the reachable sum after C1 (the FEATURE-EFFECT chunk-fit-ceiling
            # observation above keeps the pre-C1 figure on purpose: it judges the ledger ceiling, not the stream reach)
            self._avail = avail
        except Exception as _e_c1:  # noqa: BLE001 -- the fit as decided before, named
            _named_swallow("C1 stream reach", _e_c1, "the fit counts every stream's cache")
        self._hard_b = int(hard_b)
        rows, c1_note = self._pass_less(int(rows), first_rem, int(avail), hull, c1_note)
        _credit_price(self, int(rows), int(avail), hull)  # formhp-paketr-1103 (review SOLL 3): the usable credit's measured price in rows
        _fx_search, _fx_avail, _fx_hull = int(rows), int(avail), hull   # formhp-widenfit-1102: FEATURE-EFFECT chunk-width
        _fx_peer = False   # formhp-widenfit-1103: the peer cards' cap (formhp-peervram-1102) decided the width -- named on the line
        priced_rows = int(rows)
        floor_note = ""
        # formhp-pfpartial-1031 FLOOR ROOM (formb213 8cefa4279, boot_..._1030_234416.D.log TP0): request 1 ran 10240 rows decided
        # at l.13005 "need=2953 MiB avail=3441 MiB ... pool-kept-free 6699 MiB" -- the price 9652 MiB less the kept shared pass
        # pool's credit 6699 MiB; the floor recorded (10240, avail 3441 MiB). The prefill-done hand-back released that pool, and
        # request 2 (l.13356, after a PARTIAL lend of 5188 MiB) saw avail 5713 >= 3441 - GOOD_SLACK: the floor lifted the width to
        # 10240 rows at "need=9652 MiB avail=5713 MiB" (no pool kept, no credit) -> CHUNK-EVEN 8960 rows -> CUDA OOM at the
        # wavefront's torch.cat (l.13412, 141 MiB free). Those rows ran with avail + credit = 10140 MiB of room: the floor compares
        # that room with avail + the credit the lifted width gets NOW. Without a kept pool on both sides nothing changes.
        good_room = self._good[1] - GOOD_SLACK_MIB * MIB if self._good is not None else 0
        room_now = avail + (_pool_credit(min(self.cap, self._good[0])) if self._good is not None else 0)
        if self._good is not None and room_now < good_room <= avail + int(self._good_credit):
            floor_note = (f" floor {min(self.cap, self._good[0])} rows not lifted (they ran with room {self._good[1] // MIB} MiB = "
                          f"avail {(self._good[1] - int(self._good_credit)) // MIB} + kept pass pool credit "
                          f"{int(self._good_credit) // MIB}; now avail {avail // MIB} + credit {(room_now - avail) // MIB} MiB)")
        if self._good is not None and room_now >= good_room:
            lifted = min(self.cap, self._good[0])
            # formhp-pleconv-1028 (formb126 ec9e5fddc: "CHUNK-FIT rows=9904 need=3954 MiB avail=4108 MiB" -- the
            # price did not fit avail - near-OOM (3708 MiB); the floor lifted it because 9904 rows had run at avail 4150 MiB as
            # ONE request, and the pass became #969 EXTENT 8795 rows of a request + 1024 of a new one -> CUDA OOM in the PLE):
            # a floor taken from a single-request pass does not lift a pass forecast to carry several requests (their extend
            # costs more at the same rows: PDFLIP-VRAM-PEAK 2590/2698 MiB vs 2216/2279 MiB, alloc_retries=2 each); that pass
            # takes the priced width. The floor of a multi-request run still lifts every pass.
            multi = bool(more_waiting) and first_rem is not None and int(first_rem) < lifted
            beside = int(self._good[1]) - int(self._good_credit)          # .. and of that room the card's own part
            if multi and int(self._good_reqs) <= 1 and lifted > rows:
                floor_note = (f" floor {lifted} rows not lifted (pass forecast bs>1: first request {int(first_rem)} rows + "
                              f"the next; the floor ran bs=1)")
            elif lifted > rows and avail < beside - GOOD_SLACK_MIB * MIB and int(self._need_fn(hull)(lifted)) > int(hard_b):
                # ds41-1227 (start 44, 27.12.: "rows=7767 need=770 MiB avail=981 MiB", 160 over the hard line; the pass before it had met OOMs, this one was the server's last): the kept pool had
                # grown from 3 714 to 5 222 MiB. What it holds free counted as room as before -- avail + credit 5 314 of 5 315 MiB --, but nothing a pass takes BESIDE its pool (another stream's) finds
                # room in there, and the card had 1 508 MiB less of its own. A width that ran is a floor where the card's own part is what it was; else its price has to fit.
                floor_note = (f" floor {lifted} rows not lifted (the card's own part of their room is {avail // MIB} MiB, was {beside // MIB}: the kept pool holds the rest, and what a pass takes beside it "
                              f"finds none there; need {int(self._need_fn(hull)(lifted)) // MIB} MiB of {int(hard_b) // MIB} over the hard line)")
            else:
                rows = max(rows, lifted)  # ran before with no more room than now
        _multi_s = bool(more_waiting) and first_rem is not None
        rows, series_note = self._series_width(int(rows), int(avail), hull, None if _multi_s else first_rem)
        floor_note += series_note
        rows, cap_note = self._price_guard(rows, priced_rows, avail, hull)
        floor_note += cap_note
        # formhp-pfpool-drop-1102: the kept pass pool pays only a pass's POOL allocations; when the pass's general part does not fit beside
        # it, a pass with the pool dropped (its wholly free bytes back on the card, priced as a fresh pool) may be the wider one
        drop_room = 0
        try:
            rows, drop_room, drop_note = self._drop_option(int(rows), int(avail), int(pool_book), hull, first_rem)
            floor_note += drop_note
        except Exception as _e_drop:  # noqa: BLE001 -- the kept-pool width as before, named
            _named_swallow("drop option", _e_drop, "the kept-pool width")
        if stage > 0:  # formhp-swapbook-1102 (review 28): the swap book of this pass, from the room the chunk leaves
            try:
                from flliper.srt.layers.moe import formhp_swap_cascade as _SCb

                left = int(avail) - int(self._need_fn(hull)(int(rows))) - plan_line_mib() * MIB
                stage = pass_swap_book(stage, _SCb.measured_uncapped_stage_bytes(), left)
                _SCb.set_pass_stage_book(stage)
            except Exception:  # noqa: BLE001 -- no cascade / no price: the floor book stays, and so does the cascade's
                pass
        # formhp-peervram-1102 (230ai / 230ag: the two 3080s at 3-13 MiB free, 152 peer NEAR-OOM lines in 230ag; this fit priced the host card only): the
        # peer cards' published free + trimmable cache at their MEASURED prefill price (MiB per row) bound the width too; the binding card is named
        _fx_pre_peer = int(rows)
        rows, peer_note = self._peer_cap(int(rows))
        _fx_peer = int(rows) < _fx_pre_peer
        floor_note += peer_note
        # nemochonk-1219 (p8c): an UNMEASURED pass holds no more than the book carries for it (behind every other bound: it only narrows)
        rows, unm_note = self._unmeasured_post_cap(int(rows), _hr_book, bool(_hr_page_short), hull, bool(drop_room), first_rem, more_waiting)
        floor_note += unm_note
        most = self._refused_width()
        if most is not None and int(rows) > most:
            floor_note += f" the card refused an allocation in the pass before: {int(rows)} -> {most} rows"
            rows = most
        if user_reserve_bytes() > 0 and not drop_room and int(rows) > int(self.page) and int(self._need_fn(hull)(int(rows))) > int(free) + int(general) - kept_off - may_start:
            # FORMHP-RESERVE: a width that ran before, or that a pool was cut for, is no reason to take what the owner of the card keeps free
            fits = fit_rows(int(rows), int(free) + int(general) - kept_off - may_start + plan_line_mib() * MIB, self.page, self.sample, mib_per_row=self.demand_mib_per_row, fit=hull, need=self._need_fn(hull))
            floor_note += f" beside the user's reserve: {int(rows)} -> {fits} rows"
            rows = fits
        if not pending:
            self._open_measure(torch, rows, forward_ct)
            self._decided_avail = avail
            # formhp-pfpartial-1031 FLOOR ROOM; formhp-pfpool-drop-1102: a dropped pool's room is the bytes the drop returns
            self._decided_credit = int(drop_room) if drop_room else _pool_credit(rows)
            self._decided_room = int(avail) + int(self._decided_credit)
            # formhp-pfpool-outside-1030: what _collect needs to tell a pool pass of this decision and its side books
            self._side_books0 = int(fill + ahead + stage)
            self._side_swap0 = int(stage)  # formhp-swapbook-1102: the swap part of the books = this pass's swap book (the trace only names it against what ran)
        else:
            # formhp-oomab-1027 (boot 1faa54d51 27.10., log lines 8818-8921): the 8129-row chunk was decided by a
            # PENDING decide at avail 3543 MiB (line 8834: the chunk room had just lent 1187 MiB of host expert slots), but the
            # floor kept the avail of the decide before the room (2272 MiB, line 8818). After the room went back and FILL refilled
            # the slots (lines 8882/8883, free_left=0) the next request saw avail 2021 >= 2272 - GOOD_SLACK_MIB, the floor lifted
            # its chunk to 8129 rows (line 8906: need=3060 MiB avail=2021 MiB) -- ~1.4 GiB the card did not have -> the PFFP4 A/B
            # and then the PLE gate hit a CUDA OOM, rank 0 died. A forward may come from ANY decide since the last un-pending one,
            # so the floor keeps the LARGEST avail among them (the strict side: the floor then holds only while that room holds).
            self._decided_avail = max(int(self._decided_avail), int(avail))
            _cr = int(drop_room) if drop_room else _pool_credit(rows)  # formhp-pfpartial-1031 (+ formhp-pfpool-drop-1102)
            if int(avail) + int(_cr) > int(self._decided_room):
                self._decided_room, self._decided_credit = int(avail) + int(_cr), int(_cr)
        src = "plan" if self.sample is None else f"measured {self.sample[1] // MIB} MiB at {self.sample[0]} rows"
        src += ceil_note + anchor_note  # formhp-k4-overbook-1102
        src += c1_note  # formhp-c1fix-1104
        if fill:
            src += f" fill-booked {fill // MIB} MiB"
        if ahead or stage or reserve or side_round:
            src += (f" side-booked {(ahead + stage + reserve + side_round) // MIB} MiB (kv-ahead {_ahead_text(ahead)} + swap staging "
                    f"{stage // MIB} [{stage_use_note()}] + user reserve {reserve // MIB}"
                    + (f" + decode round beside the side read {side_round // MIB} (measured p90)" if side_round else "") + ")")
        if pool_book:
            src += f" pool-booked {pool_book // MIB} MiB (general split-free, no pool allocation takes it)"
        if kept_free:
            src += f" pool-kept-free {kept_free // MIB} MiB (inside cache; the next pass of the lend re-uses it)"
        src += floor_note
        try:  # formhp-ggufroom-1031: named only for a format whose tier call holds more than the Marlin chain (never for NVFP4)
            from flliper.srt import formhp_plan as _P

            _fx = _P.tier_transient_excess_bytes(rows)
            if _fx > 0:
                src += f" fmt-fixed {_fx // MIB} MiB (the format's tier call beyond the Marlin chain, once per pass, not per row)"
            _cg = _P.cold_group_batch_bytes(rows)
            if _cg > 0:
                src += (f" cold-group {_cg // MIB} MiB (§40: the grouped cold layer's gathered + converted batch, once per pass, not per row;"
                        " in the plan price and the pool's fixed term)")
        except Exception:  # noqa: BLE001 -- a log note
            pass
        full = need_bytes(rows, self.sample)
        eff = effective_need_bytes(rows, self.sample, mib_per_row=self.demand_mib_per_row, fit=hull)
        if drop_room:  # formhp-pfpool-drop-1102: the pass runs in a fresh pool after the drop -- its need is the drop price, all from the card
            eff = int(getattr(self, "_drop_need", eff) or eff)
        eff, run_note = self.run_need(int(rows), int(eff), first_rem, hull, bool(drop_room))
        self._priced_at = (int(rows), int(eff) + (0 if drop_room else _pool_credit(rows)))   # qwen-1224 (FORMHP-TOOK-PRICE): beside what the pass takes, when it has ended
        src += run_note
        # nemochonk-1219 (p8c): under a plan with a fixed pass post the hold is what the pass CARRIES, known at the decision (the request's rest /
        # its even part; a replayed graph at its bucket) -- not the decided width's price that the launch re-books a few ms later
        _hold_b, _hold_rows = self._carried_hold(int(rows), int(eff), hull, first_rem, more_waiting, bool(drop_room))
        if _hold_rows != int(rows):
            src += (f" hold {_hold_b // MIB} MiB at {_hold_rows} rows (what the pass carries, not the width's {int(eff) // MIB} MiB; n="
                    f"{int(UNMEASURED_POST['carried'])}; nemochonk-1219 p8c)")
        stg_now = _kv_staging(rows)  # formhp-kvstage-price-1102: inside ``eff`` (above); named, and kept out of the credit arithmetic below
        self._priced_kv = int(stg_now)
        _miss = self._missed_now(int(rows), bool(drop_room))
        eff_base = eff - stg_now - _miss
        if _miss > 0:
            _of = asked_bytes(int(rows))
            src += "".join(f" + {b // MIB} MiB ({name})" for name, b in ((_rest.missed_name(), _miss - _of), (ASKED_NAME, _of)) if b > 0)
        try:
            from flliper.srt import formhp_kvstream as _ks_np

            _ks_np.note_priced(stg_now)
        except Exception:  # noqa: BLE001 -- no streaming module
            pass
        if stg_now > 0:
            src += (f" + kv staging {stg_now // MIB} MiB (FORMHP-KVSTREAM: one layer's K and V of the first request's whole sequence, prefix "
                    f"{_pp_prefix_now()} + its rows, x {_staging_cell()} B per cell; priced from the geometry, formhp-kvstage-price-1102)")
        # nemochonk-1222 (v100): the PROMPT ARENA (formhp_kvstream.arena_admit) -- admitted only BESIDE the width decided above (it never
        # costs a row: the room it needs is what this width leaves above the plan line, the swap book's rule), booked in this pass's need and hold
        try:
            from flliper.srt import formhp_kvstream as _ks_ar

            _ar_left = int(avail) - int(eff) - plan_line_mib() * MIB
            _ar_soft = _arena_soft_bytes(_ar_left, int(hard_b) - int(eff))
            _ar_extra = int(_ks_ar.arena_admit(int(rows), _ar_left, int(stg_now), pf2b=bool(_stage_pass_now()), soft_bytes=_ar_soft))
            self._arena_ask = (_ar_left, _ar_soft)                     # FORMHP-SAME-AGAIN: with what a pass like this one asks for its place again
            if _ar_extra > 0:
                eff = int(eff) + _ar_extra
                _hold_b = int(_hold_b) + _ar_extra
                _ks_ar.note_priced_arena(_ar_extra)
                src += (f" + kv arena {_ar_extra // MIB} MiB (FORMHP-KVS-ARENA: the prompt's cells per QSA layer on the card, end "
                        f"{int(_ks_ar._STAGE.get('arena_cap', 0))} cells, less the classic staging it replaces; beside this width"
                        + (f", {(_ar_extra - max(0, _ar_left)) // MIB} MiB of it below the plan line {plan_line_mib()}: a target" if _ar_extra > max(0, _ar_left) else "") + ")")
        except Exception as _e_ar:  # noqa: BLE001 -- no arena: the classic staging, named once
            _named_swallow("kv arena", _e_ar, "the classic staging")
        # formhp-pfpool-fix-1030 EMPTY BEFORE THE POOL PASS: torch 2.11's caching allocator releases the general pool's free
        # segments on a failed cudaMalloc only while NO pool routing is active (CUDACachingAllocator.cpp malloc:
        # "C10_LIKELY(captures_underway.empty()) && release_cached_blocks(...)"; torch main lifted it for user pools later) -- inside
        # a pool pass the general cache counted in ``avail`` is unreachable. A pool pass whose need reaches into it gets an
        # empty_cache right before its routing starts (formhp_pfpool.pass_scope); every other pass keeps the cache.
        try:
            if _pp is not None:
                short = int(eff) + NEAR_OOM_MIB * MIB > max(0, int(free) - books)
                _want, _why = _pp.empty_decision(int(rows), int(general), int(pool_book), bool(short), free_bytes=int(free), near_oom_bytes=NEAR_OOM_MIB * MIB)
                _pp.request_empty(_want, _why)
        except Exception:  # noqa: BLE001 -- no request: the pass keeps the general cache
            pass
        # formhp-chunkfit-1031 LABEL: the price that decided is named from the price BEFORE the kept pool's credit (``raw``) --
        # formb225 AWQ printed "small=26 MiB (demand 0.56 MiB/row ...)" for a width the POOL price minus its credit decided
        # (eff = raw - credit never equals the hull price, so every credited pass fell into the small branch)
        raw = _effective_raw(rows, self.sample, mib_per_row=self.demand_mib_per_row, fit=hull)
        pool_raw = _pool_need(rows)
        if _pp is not None:
            try:  # formhp-harmfloor-1104: the gross pool-side price this pass is booked for (the HARM comparison of a fresh pass)
                _pp.note_decided(int(rows), int(raw))
            except Exception:  # noqa: BLE001 -- an instrument
                pass
        line = (float(hull[0]), float(hull[1]), int(hull[2])) if hull is not None else None
        hull_p = hull_need_bytes(rows, hull) if hull is not None and int(rows) <= hull[2] else None
        small_p = small_need_bytes(rows, self.demand_mib_per_row, line=line) if int(rows) <= SMALL_MAX_ROWS else None
        credit_txt = f" less kept pass pool credit {(raw - eff_base) // MIB} MiB = {eff_base // MIB} MiB" if raw > eff_base else ""
        if pool_raw > 0 and raw == pool_raw and pool_raw > min(x for x in (full, hull_p, small_p) if x is not None):
            src += f" pool={pool_raw // MIB} MiB (the pass pool's price decided){credit_txt}"
            try:  # formhp-oom229d-1101: the terms of that price (context term, outside seed, fresh-width floor)
                src += _pp.price_text(rows) if _pp is not None else ""
            except Exception:  # noqa: BLE001 -- a log note
                pass
        elif hull_p is not None and raw == hull_p and raw < full:
            # formhp-demandfit-1027: the measured demand hull decided
            src += (f" hull={raw // MIB} MiB ({SMALL_SLACK:g} x ({hull[0]:.0f} + {hull[1]:.3f} MiB/row) + {SMALL_FIXED_MIB:.0f}, "
                    f"ring {ring_bytes(rows) // MIB} inside the hull; {len(self.demand_points)} points, up to {hull[2]} rows; measured/plan "
                    f"need {full // MIB} MiB){credit_txt}")
        elif small_p is not None and raw == small_p and raw < full:  # formhp-prefill-1027: the small-chunk demand decided
            u_now = small_demand_mib_per_row(rows, self.demand_mib_per_row, line)
            u_old = max(self.demand_mib_per_row or 0.0, small_floor_mib_per_row())
            ltxt = (f", line {hull[0]:.0f} + {hull[1]:.3f} MiB/row at min(this width, the widest forward {int(hull[2]) // int(DEMAND_EXTRAPOLATE)}) (max growth/rows {u_old:.2f})"
                    if line is not None and demand_line_on() and u_now < u_old else "")
            _rb, _rsrc = ring_parts(rows)  # formhp-smallbook-1108: the ring's source (geometry / routed measured)
            src += (f" small={raw // MIB} MiB (demand {u_now:.2f} MiB/row x {SMALL_SLACK:g} + {SMALL_FIXED_MIB:.0f} + ring "
                    f"{_rb // MIB}{ltxt}; fixed {SMALL_FIXED_MIB:.0f} = SMALL_FIXED_MIB, not the swap staging; ring src={_rsrc}; "
                    f"measured/plan need {full // MIB} MiB){credit_txt}")
        elif raw > eff_base:
            src += f" measured/plan={raw // MIB} MiB{credit_txt}"
        by_run = _effective_before(rows, self.sample, mib_per_row=self.demand_mib_per_row, fit=hull)
        src += _PASS_PRICE.words(int(rows), by_run)      # v100-1225: the passes' line, and the price without it
        if 0 < int(raw) == least_price_bytes(rows):
            src += f" least-price={raw // MIB} MiB (FORMHP-PRICE-LEAST: the most such passes took before, less {_rest.carried_mib():.0f} MiB of what stays free; by this run's passes {by_run // MIB} MiB; {LEAST_ENV}=0 = without it)"
        if seen_took():
            src += f" took-price={(measured_price_bytes(rows) or 0) // MIB} MiB (what passes up to {min(max(int(rows), SHORT_ROWS + 1), TOOK_EDGES[-1])} rows took at the most; {TOOK_ENV}=0 = without it)"
        _ctx = None
        try:  # formhp-smallgraph-1108 instrument: the small-pass price source and the split credit of THIS width
            _ctx = PassPriceCtx.of(getattr(self, "_pf_ctx", None))
            if _ctx is not None and _ctx.mapup:
                src += " price-src=old (a give-back map-up runs: no graph price, no split credit; formhp-smallgraph-1108)"
            elif _ctx is not None:
                _g = (getattr(self, "_pf_used", None) or {}).get(int(rows))
                if _g is not None:
                    src += f" price-src=measured-graph graph={_g[0] // MIB} MiB ({_g[1]})"
                else:  # review A6: the reason, not only "old"
                    _gb, _gr = _ctx.graph(int(rows))
                    src += f" price-src=old ({'dearer' if _gb is not None else _gr})"
                if _ctx.credit(int(rows)) > 0:
                    src += f" {_ctx.sc_txt}"
        except Exception:  # noqa: BLE001 -- a log note
            pass
        if self._said != (rows, src):
            self._said = (rows, src)
            logger.info("FORMHP-CHUNK-FIT rows=%d cap=%d need=%d MiB avail=%d MiB (free %d + cache %d - graph-private %d) "
                        "source=%s", rows, self.cap, eff // MIB, avail // MIB, int(free) // MIB, cache // MIB, priv // MIB, src)
        try:  # formhp-widenfit-1102: FEATURE-EFFECT chunk-width -- search vs a full scan of the same price, what binds the next width
            from flliper.srt import formhp_chunkwidth_effect as _cwfx
            from flliper.srt import formhp_pfpool as _pp_fx

            _why, _fsrc = _pp_fx.next_width_reason(rows, self.cap, self.page)
            if _fx_peer:
                _why = "peer_cap"   # formhp-widenfit-1103: the binding peer card capped this width below the host card's price
            _cwfx.note(_fx_search, rows, lambda: self._scan_rows(_fx_avail, _fx_hull, _fx_search), _why, _fsrc)
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        # formhp-vramledger-1029: the priced chunk is a booked transient of the host card until its pass has ended (formhp_pfpool._ledger_pass_end; the ledger's
        # watch counts it; what the pass takes beyond it is a named UNBOOKED line)
        self._booked_as = (_ctx, int(rows), int(eff), int(_hold_rows), int(_hold_b))
        self.sized = (int(_hold_b) - int(drop_room), kept_off, int(_hold_b)) if user_reserve_bytes() > 0 and not _stage_pass_now() else None
        self._decided_need, self._decided_drop = int(eff), bool(drop_room)
        self._book_pass(*self._booked_as)
        self._book_way()
        self._name_missed(int(_hold_rows), bool(drop_room))
        self._side_booked = int(fill + ahead + stage)
        self._booked_mib = (int(eff) + int(fill + ahead + stage)) / float(MIB)      # main-1224 (formhp_vram_rest): the pass's need and what may allocate beside it
        self._decide_seq += 1
        self._pend_dseq = int(DECODE_SEQ[0])   # formhp-refillfix-1112: the decode starts so far: a later value expires this decision
        self._pend = int(rows)   # formhp-overbook-1107: this iteration's width is the pass about to launch (until note_forward / clear_pending / release_refused)
        self._pend_t = self.clock()
        w = self._even(rows, first_rem)
        # formhp-vramhaus-1108 EVEN-PEND: the pass runs at ``w``; ``_pend`` keeps the decided rows (note_forward's rebook compares against them)
        self._pend_run = (int(rows), int(w))
        if self._narrow_rescue(torch, int(w), first_rem):
            try:
                self._rescuing = True
                return self.decide(forward_ct, first_rem, more_waiting, first_prefix)
            finally:
                self._rescuing = False
        return w

    #: rows below which a pass counts as narrow, and the MiB the driver must win for the width to be asked again
    NARROW_ROWS, NARROW_GAIN_MIB = 64, 128

    def _narrow_rescue(self, torch: Any, w: int, first_rem: Optional[int]) -> bool:
        """nemochonk-422b-1225 (the last 98 rows of a prompt ran one by one, 13 s; "avail=666 MiB (free 722 + cache 4519)", "pool-kept-free 2973 MiB", "less kept pass pool
        credit 1 MiB"; 167 passes of one row in that boot): a decision far narrower than what waits, beside a kept pool that holds what a wider pass would need. ``surplus_trim`` counts wholly free segments,
        and an expandable segment is none while one block lives in it. The kept pool goes, the driver takes its free pages, and the width is decided once more. -> True = ask again.
        ``FLLIPER_FORMHP_NARROW_RESCUE`` (default on). Never raises."""
        if getattr(self, "_rescuing", False) or not first_rem or int(w) >= min(int(first_rem), self.NARROW_ROWS):
            return False
        try:
            if str(os.environ.get("FLLIPER_FORMHP_NARROW_RESCUE", "1") or "1").strip().lower() in ("0", "false", "off", "no"):
                return False
            from flliper.srt import formhp_pfpool as _pp

            if not _pp.on():
                return False
            free0 = int(torch.cuda.mem_get_info()[0])
            held = int(_pp.release("a narrow pass beside a kept pool"))
            if held <= 0:
                return False
            torch.cuda.empty_cache()
            forget_low_free("the kept pass pool was dropped for a narrow pass")
            free1 = int(torch.cuda.mem_get_info()[0])
            n = self.narrow_rescues = int(getattr(self, "narrow_rescues", 0) or 0) + 1
            if n <= 8 or n % 64 == 0:
                logger.info("FORMHP-CHUNK-FIT NARROW-RESCUE #%d: %d row(s) decided with %d waiting beside a kept pass pool of %d MiB -- the pool goes, driver free %d -> %d MiB, the width is decided again", n,
                            int(w), int(first_rem), held // MIB, free0 // MIB, free1 // MIB)
            return free1 - free0 >= self.NARROW_GAIN_MIB * MIB
        except Exception as e:  # noqa: BLE001 -- the narrow pass runs, as before
            _named_swallow("narrow rescue", e, "the narrow pass runs")
            return False

    def _pre_chunk_returns(self, torch: Any, first_rem: Optional[int], more_waiting: bool) -> None:
        """formhp-pfroom-1113 (BASIS-3 6429a75613, 13.11. 08:54-09:28: 'FORMHP-CHUNK-FIT rows=960 avail=2022 MiB' with open scopes {chunk room lent 3288, cold MCP convert pool 248,
        room-alias outside cut 405, kept pass pool 1444}; 420 of 1313 CHUNK-FIT lines carry the ledger-ceiling clamp, 93 + 72 OVERBOOKED lines name the chunk and the cut): the VRAM
        consumers beside the prefill room give back what the chunk does not need BEFORE ``decide`` reads the card.
        Three postens, each its own switch (default ON, ``FLLIPER_FORMHP_PFROOM_RETURN`` for all):
          1. the room-alias outside cut's ledger booking (``formhp_kv_elastic.alias_outside_release``): the chunk's own need books its outside price from here;
          2. the cold MCP convert pool (``formhp_cold_stream.mcp_trim_for_chunk``): dropped when the card's budget no longer pays it, not at the next wave;
          3. the kept pass pool's surplus (``formhp_pfpool.surplus_trim``): only when the rest of the queue (``first_rem``, no other request waiting) cannot use the pool, then
             the pool is dropped and the allocator's empty_cache moves its segments to the driver before the free bytes are read.
        The prefill-room lend and its give-back (lend / return mechanic, ROOM_DISCARD, 'chunk room lent') are NOT touched. Never raises (a named line, the decision runs on)."""
        try:  # nemochonk-1223 (FORMHP-ROOM-VA): the driver has what this pass takes beside its pool -- a seat that opened while the room stood took of it: the room gives it back
            from flliper.srt import formhp_kv_elastic as _ke_y

            _ex_y = _ke_y.installed()
            if _ex_y is not None and callable(getattr(_ex_y, "room_yield_for", None)):
                _ex_y.room_yield_for(0.0, "pass")
        except Exception as e:  # noqa: BLE001 -- the decision runs on
            _named_swallow("room yield", e, "the pass is sized on what the card has")
        if not _switch("FLLIPER_FORMHP_PFROOM_RETURN"):
            return
        parts = []
        try:
            from flliper.srt import formhp_kv_elastic as _ke

            fn = getattr(_ke, "alias_outside_release", None)
            mib = float(fn("chunk-fit")) if callable(fn) else 0.0
            if mib > 0:
                parts.append(f"room-alias outside cut {mib:.0f} MiB (booking)")
        except Exception as e:  # noqa: BLE001 -- the decision runs on
            _named_swallow("pfroom alias outside release", e, "the booking stands")
        try:
            from flliper.srt.layers.moe import formhp_cold_stream as _cs

            fn = getattr(_cs, "mcp_trim_for_chunk", None)
            mib = float(fn("chunk-fit")) if callable(fn) else 0.0
            if mib > 0:
                parts.append(f"cold MCP convert pool {mib:.0f} MiB")
        except Exception as e:  # noqa: BLE001
            _named_swallow("pfroom cold mcp trim", e, "the pool stays until the next wave")
        try:
            from flliper.srt import formhp_pfpool as _pp_r

            if first_rem and int(first_rem) > 0 and not more_waiting and _pp_r.on():
                page = max(1, int(self.page))
                # main-1224: .. asked for the rows the even pieces run, as the booking is (:meth:`run_need`). nacht39: a pool of 4 394 MiB cut for 4 052 rows was priced against 4 096, two
                # ranges and cheaper: 866 MiB "beyond what the rest can use", dropped in the middle of the prompt and cut anew at once
                rows_needed = self._haus_even_rows(min(int(self.cap), -(-int(first_rem) // page) * page), first_rem)
                n = int(_pp_r.surplus_trim(int(rows_needed), "chunk-fit"))
                if n > 0:
                    try:
                        torch.cuda.empty_cache()   # the CUDA caching allocator's own path: the dropped pool's wholly free segments go to the driver
                    except Exception as e:  # noqa: BLE001
                        _named_swallow("pfroom empty_cache", e, "the segments go at the next empty_cache")
                    parts.append(f"kept pass pool {n // MIB} MiB")
        except Exception as e:  # noqa: BLE001
            _named_swallow("pfroom kept pool surplus", e, "the pool stays until the give-back")
        if parts:
            logger.info("FORMHP-CHUNK-FIT PFROOM-RETURN before the chunk is priced: %s given back (rest of the queue %s rows; formhp-pfroom-1113)",
                        " + ".join(parts), "-" if not first_rem else int(first_rem))

    @staticmethod
    def _pass_post_mib() -> float:
        """nemochonk-1219 (p8c): MiB of the fixed pass post this process's ledger books (line betrieb's reader, q7); 0.0 = none (no ledger, the
        Qwen rule: the room's lender pays the pass) -- then nothing of p8c applies. Never raises."""
        try:
            from flliper.srt import formhp_vram_ledger as _fvl_u

            return max(0.0, float(_fvl_u.pass_post_booked_mib()))
        except Exception as _e_u:  # noqa: BLE001 -- no reader: as without a post, named
            _named_swallow("pass post", _e_u, "no fixed pass post")
            return 0.0

    def run_need(self, rows: int, eff: int, first_rem: Optional[int], hull: Optional[Tuple[float, float, int]], dropped: bool = False) -> Tuple[int, str]:
        """nemochonk-422b-1224: what a pass decided at ``rows`` rows and ``eff`` bytes is BOOKED at -> (bytes, the line's words): the price of the rows the prompt's even pieces really run
        (:meth:`_haus_even_rows`) where that is the dearer one.

        A narrower pass can cost more than the width asked for: 4 096 rows run as two ranges, 4 052 as one, and each form is priced by its own measured passes. nacht39: a new pool asked for at
        4 096 rows was priced 3 541 MiB by the boot's only pass of two ranges (a warm-up with few cold experts), the 4 052 rows that ran took 4 958. The width stays what the search found: this is what the
        lent rows and the other users of the card leave free for the pass, no refusal. ``dropped``: the pass drops the kept pool, priced as a new one."""
        try:
            run = self._haus_even_rows(int(rows), first_rem)
            if run >= int(rows):
                return int(eff), ""
            from flliper.srt import formhp_pfpool as _pp

            with (_pp.assume_drop() if dropped else contextlib.nullcontext()):
                need = int(effective_need_bytes(run, self.sample, mib_per_row=self.demand_mib_per_row, fit=hull))
        except Exception as _e_r:  # noqa: BLE001 -- no price: the asked width's, named
            _named_swallow("run width's price", _e_r, "the asked width's price")
            return int(eff), ""
        if need <= int(eff):
            return int(eff), ""
        return need, f" run {run} rows: {need // MIB} MiB, dearer than the {int(rows)} asked for ({int(eff) // MIB})"

    def _carried_rows(self, rows: int, first_rem: Optional[int], more_waiting: bool) -> Optional[int]:
        """The rows the pass of this decision carries, when the decision knows them: the first request's rest when it fits the width, its even
        part (``even_width``, what ``_even`` returns after the booking) when it does not. None = up to the decided width (another request waits
        and may join the pass, or there is no forecast). Pure."""
        if more_waiting or first_rem is None or int(first_rem) <= 0 or int(rows) <= 0:
            return None
        if int(first_rem) <= int(rows):
            return int(first_rem)
        if not self.even_on:
            return int(rows)
        return min(int(rows), int(prompt_width(int(first_rem), int(rows), self.page)[0]))

    def _hold_rows(self, rows: int, carried: Optional[int]) -> int:
        """The rows a pass of ``carried`` rows is BOOKED at (never above the decided ``rows``): a pass that replays a prefill graph holds its
        memory at the recorded width whatever rows it carries -- its bucket; every other pass its own rows."""
        if carried is None or int(carried) >= int(rows):
            return int(rows)
        ctx = getattr(self, "_pf_ctx", None)
        try:
            b = ctx.bucket_of(int(carried)) if ctx is not None and not ctx.off else None
        except Exception:  # noqa: BLE001 -- no bucket table: the pass's own rows
            b = None
        return min(int(rows), int(b)) if b else int(carried)

    def _carried_hold(self, rows: int, eff: int, hull: Optional[Tuple[float, float, int]], first_rem: Optional[int], more_waiting: bool,
                      dropped: bool) -> Tuple[int, int]:
        """nemochonk-1219 (p8c, A) THE HOLD IS WHAT THE PASS CARRIES. -> (hold bytes, the rows it is priced at).

        The hold of a pass was booked at the price of the decided WIDTH and re-booked to the rows that ran when the pass launched
        (formhp-overbook-1107, ``_rebook_hold_to_ran``). Between the two the book stood above the card: ladder boot ncl12, a 29-token
        request, "CHUNK-FIT rows=1830 cap=4096 need=1248 MiB ... fixed pass post=560" -> "OVERBOOKED ... by 287 MiB ('prefill chunk
        (FORMHP-CHUNK-FIT need)': 1248)"; the twelve small requests after it each "need=1035 MiB" at "rows=1535" (74 MiB above NVML each, the
        line is printed once). The decision already knows what the pass carries (``first_rem``, nobody else waiting): the hold is that price
        from the start -- 484 MiB for the 29 tokens (their graph's bucket 64), inside the post. Never above the decided width's hold.

        Only under a plan with a fixed pass post (``pass_post_booked_mib`` > 0): without one (the Qwen boots) the booking is the decided width
        and the launch's rebook, exactly as before. Not for a pass that drops the kept pool (its need is the drop price)."""
        rows, eff = int(rows), int(eff)
        if dropped or not _switch("FLLIPER_FORMHP_CHUNK_FIT_UNMEASURED_POST") or self._pass_post_mib() <= 0.0:
            return eff, rows
        hrows = self._hold_rows(rows, self._carried_rows(rows, first_rem, more_waiting))
        if hrows >= rows:
            return eff, rows
        try:
            need = int(effective_need_bytes(hrows, self.sample, mib_per_row=self.demand_mib_per_row, fit=hull))
        except Exception as _e_h:  # noqa: BLE001 -- no price: the decided width's hold, named
            _named_swallow("carried hold", _e_h, "the decided width's hold")
            return eff, rows
        if not 0 < need < eff:
            return eff, rows
        UNMEASURED_POST["carried"] = int(UNMEASURED_POST["carried"]) + 1
        return need, hrows

    def _unmeasured_post_cap(self, rows: int, hr_mib: Optional[float], page_short: bool, hull: Optional[Tuple[float, float, int]],
                             dropped: bool, first_rem: Optional[int] = None, more_waiting: bool = False) -> Tuple[int, str]:
        """nemochonk-1219 (p8c, B) AN UNMEASURED PASS HOLDS NO MORE THAN THE BOOK CARRIES FOR IT -- ONCE. -> (rows, note for the decision line).

        Before this boot's first sample the price of a pass is the floor estimate, and the measured card may lift the width over the book
        (formhp-ceiling-a1-1112: a gap of more than 512 MiB between the allocator and the ledger's ceiling). Under a plan with a fixed pass
        post and nobody lending for the pass the hold then stands above the post:
          * line experts' boot: "rows=3071 need=2301 MiB ... source=plan" against "fixed pass post=1468" -> OVERBOOKED by 432 MiB;
          * the serving boot: 1 792 MiB at 4096 rows on a post of 1 468 -- inside the card only by the near-OOM floor, which is not booked for it.
        Raising the post to the estimate is no way (line betrieb's rank plan: 1 792 puts 3 experts a layer on the CPU and creates the cold
        stream the post then had to pay). So the WIDTH follows the book for the one unmeasured pass: the widest page multiple whose hold (the
        rows the pass carries, ``_carried_hold``) fits the book's room -- ``hard_room_mib`` of the pass's hold: the booked pass post + what
        is lent - the other uses, WITHOUT the card's floor. A lent room counts by itself (ncl12 "rows=4096 need=2608 ... physical
        room 2801" stays as it is).

        ONCE: the cut pass must leave this boot's first sample, so the pass that RUNS after the cut is never below MIN_SAMPLE_ROWS (a pass
        below it teaches the price nothing: under the ladder's post of 560 MiB the room carries 269 rows, and every request of 270..2047
        rows would run in 269-row graph passes until a long prompt happened to come). Where the room carries less, the width is
        MIN_SAMPLE_ROWS (the hold then stands in the card's floor for that one pass, named); a pass that carries fewer rows than that
        anyway, or whose even part of the cut width would fall below it, is not cut at all -- it runs as decided and, if it is wide
        enough, IS the sample.

        Not capped: a measured pass (the measurement prices, a1 as before); a plan without a pass post (``pass_post_booked_mib`` 0.0: the Qwen
        rule, the room's lender pays the pass); a room <= 0 or one that does not carry a page (p8 a: the measured card decides, named there);
        a pass that drops the kept pool (its need is the drop price). ``FLLIPER_FORMHP_CHUNK_FIT_UNMEASURED_POST=0`` = as before."""
        rows, page = int(rows), int(self.page)
        if self.sample is not None or hr_mib is None or float(hr_mib) <= 0.0 or page_short or dropped or rows <= page:
            return rows, ""
        if not _switch("FLLIPER_FORMHP_CHUNK_FIT_UNMEASURED_POST"):
            return rows, ""
        post = self._pass_post_mib()
        if post <= 0.0:
            return rows, ""
        room_b = int(float(hr_mib) * MIB)

        def price(r: int) -> int:
            return int(effective_need_bytes(int(r), None, mib_per_row=self.demand_mib_per_row, fit=hull))

        hrows = self._hold_rows(rows, self._carried_rows(rows, first_rem, more_waiting))   # what the pass would be booked at
        full = price(hrows)
        if full <= room_b:
            return rows, ""
        lo, hi = 1, max(1, hrows // page)              # pages; the price is monotone in the rows (effective_need_bytes)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if price(mid * page) <= room_b:
                lo = mid
            else:
                hi = mid - 1
        fits = lo * page                               # the widest pass the book's room carries
        least = -(-int(MIN_SAMPLE_ROWS) // page) * page  # ... and the narrowest that leaves a sample
        cut = max(fits, least)
        if cut >= hrows:
            return rows, ""                            # the pass carries no more than a measurable pass anyway: as decided
        run = self._carried_rows(cut, first_rem, more_waiting)
        if run is not None and int(run) < least:
            return rows, ""                            # the even part of the cut width would leave no sample (and the next pass were cut again): as decided
        kept = price(cut)
        UNMEASURED_POST["cut"] = int(UNMEASURED_POST["cut"]) + 1
        over = "" if kept <= room_b else f"; the room carries {fits} rows, a pass below {least} leaves no sample: {(kept - room_b) // MIB} MiB stand in the card's floor"
        if int(UNMEASURED_POST["cut"]) == 1:           # once a boot, in words; every cut decision carries the counted note in its own line
            logger.info("FORMHP-CHUNK-FIT UNMEASURED-POST ON: the one pass before this boot's first sample is cut so that its hold (the floor estimate at "
                        "the rows it carries) stays inside the book's room = the booked pass post + what is lent - other uses, without the card's floor "
                        "-- never below %d rows, the pass must leave the sample (first: width %d -> %d rows, hold %d MiB at the %d rows it would carry "
                        "-> %d MiB, room %.0f MiB, pass post %.0f MiB%s; not for a measured pass, a plan without a pass post, a room that does not carry "
                        "a page; FLLIPER_FORMHP_CHUNK_FIT_UNMEASURED_POST=0 = as before; nemochonk-1219 p8c)", least, rows, cut, full // MIB, hrows,
                        kept // MIB, float(hr_mib), post, over)
        return cut, (f" unmeasured-post n={int(UNMEASURED_POST['cut'])}: width {rows} -> {cut} rows (the pass would carry {hrows} rows = {full // MIB} MiB; "
                     f"{cut} rows = {kept // MIB} MiB against the book's room {float(hr_mib):.0f} MiB, pass post {post:.0f} MiB{over}; nemochonk-1219 p8c)")

    def _drop_option(self, rows: int, avail: int, pool_book: int, hull: Optional[Tuple[float, float, int]],
                     first_rem: Optional[int] = None) -> Tuple[int, int, str]:
        """formhp-pfpool-drop-1102 (230ad boot_..._1102_144442: "rows=64 need=592 MiB avail=500 MiB (free 385 + cache 13647 -
        graph-private 2052) ... pool-kept-free 10782 MiB", no decoding seat, 7 waiting, prefill 2130 -> 51 tok/s; the 8512-row pass before it ran
        inside the kept pool and hit NEAR-OOM 197 MiB free, booked 403 used +1541: the pass's general part beside a 10.7 GiB pool). The kept
        shared pool pays only a pass's POOL allocations (``kept_credit``'s cap); the rest -- the general part, outside the pool -- comes from
        ``avail``. A WIDER pass already drops the pool and gets its wholly free bytes back (WIDEN); a narrower one never could, so a pool cut
        for a wide pass starved every later pass.

        This prices the width with the pool dropped: budget ``avail + drop credit`` (the pool's WHOLLY free segments x the measured WIDEN return
        share; review 47: the general pool's split-free fragments -- pool-booked -- are NOT counted: they serve only an allocation that fits
        inside one of them, ``avail`` already leaves them out), price :func:`formhp_pfpool.assume_drop` (a fresh pool: fresh-width floor,
        fresh-pool peak per row, the all-pass outside -- the OOM rules of a fresh pass, 4362dadbf / 2e0bbe97d).

        BREAK-EVEN (review 47, no flat gain factor): the drop is taken when the chunks it saves over the first request's rest, times the measured
        per-chunk fixed cost ``a`` (the robust serial prefill line of formhp_pdconc, else ChunkFit's PREFILLCLOCK line), exceed the measured
        drop cost (``formhp_pfpool.drop_cost_ms``: one empty_cache + cutting the fresh pool). While either is unmeasured: only when the kept pool
        leaves the pass NO width that fits (the keep option runs below its own price) -- a structural condition, not a number: it assumes no
        gain or cost at all. The pass then drops the pool like a WIDEN (``request_drop`` -> ``_widen``: empty before it, return share measured,
        the lend starts over). Returns (rows, the room the drop gives, note); the kept-pool width unchanged otherwise."""
        try:
            from flliper.srt import formhp_pfpool as _pp
        except Exception:  # noqa: BLE001 -- no pool module: nothing kept
            return rows, 0, ""
        _pp.request_drop(False)
        if int(rows) >= max(1, int(self.cap) // max(1, int(self.page))) * max(1, int(self.page)):
            return rows, 0, ""   # nemochonk-1222: already the widest pass there is -- a dropped pool could not make it wider (``rows_d <= rows`` below)
        whole = int(_pp.drop_credit_bytes())
        if whole <= 0:
            return rows, 0, ""
        with _pp.assume_drop():
            need_d_fn = self._need_fn(hull)
            page, room_d = int(self.page), int(avail) + whole - plan_line_mib() * MIB
            wider = [int(rows) + page] + ([int(hull[2]) // page * page + page] if hull is not None and int(hull[2]) > int(rows) else [])
            if all(int(need_d_fn(r)) > room_d for r in wider if r <= int(self.cap)):      # not a page wider without the pool, on neither side of the hull's range: nothing to search for
                return rows, 0, ""
            rows_d = fit_rows(self.cap, int(avail) + whole, self.page, self.sample, need=need_d_fn, fit=hull, near=self._near.get(("drop", 0)))
            self._near["drop", 0] = int(rows_d)
            need_d = int(need_d_fn(rows_d))
        if rows_d <= int(rows):
            return rows, 0, ""
        # nemochonk-422b-1224: a width the series rule let up to the near-OOM line fits by that line -- held against the plan line it would cut the pool anew at every chunk
        line = NEAR_OOM_MIB if int(rows) == int(getattr(self, "_series_rows", 0) or 0) else plan_line_mib()
        keep_fits = int(self._need_fn(hull)(int(rows))) <= (self._over_hard(avail) if self._soft_line(int(rows)) else int(avail) - line * MIB)   # (qwen-1224: no pool goes for the plan line)
        a, a_src = measured_fixed_ms()
        cost = _pp.drop_cost_ms()
        rest = int(first_rem) if first_rem else int(rows_d)
        saves = -(-rest // max(1, int(rows))) - (-(-rest // max(1, int(rows_d))))
        if a is not None and cost is not None:
            gain = saves * float(a)
            take = gain > float(cost)
            rule = (f"break-even: saves {saves} chunk(s) of the rest {rest} x a {a:.0f} ms ({a_src}) = {gain:.0f} ms "
                    f"{'>' if take else '<='} drop cost {cost:.0f} ms (empty {_pp.empty_ms_each() or 0:.0f} + regrow {_pp.regrow_ms() or 0:.0f}, measured)")
        elif keep_fits and saves >= DROP_SAVES_UNMEASURED and saturating_model():
            # nemochonk-422b-1224: the kept pool leaves a width that fits, but a splinter of a long prompt (nacht34: 106 of 3 816 rows, thousands of chunks): cutting the pool anew
            # costs one chunk some 300 ms (nacht37: 4 207 ms fresh, 3 918 kept), whatever nobody has measured yet. Seen and priced on the 422B alone: the other models keep the pool until their
            # own break-even is measured, as before
            take, rule = True, f"break-even unmeasured, saves {saves} chunks of the rest {rest} (>= {DROP_SAVES_UNMEASURED}): one cut is cheaper than that"
        else:
            take = not keep_fits
            rule = (f"break-even unmeasured (a {'%.0f ms' % a if a is not None else 'none'} [{a_src}], drop cost "
                    f"{'%.0f ms' % cost if cost is not None else 'none'}): dropped only because the kept pool leaves no width that fits beside it "
                    f"(keep option below its own price) -- no gain factor assumed" if take else
                    "break-even unmeasured and the kept-pool width fits: kept")
        if not take:
            return rows, 0, f" drop option {rows_d} rows not taken ({rule})"
        _pp.request_drop(True)
        self._drop_need = need_d
        return int(rows_d), whole, (f" SHRINK-DROP {rows_d} rows instead of {rows} (the kept pass pool is dropped before the pass: wholly free "
                                    f"{whole // MIB} MiB back on the card; priced as a fresh pool, need {need_d // MIB} MiB of avail {int(avail) // MIB} + "
                                    f"{whole // MIB}; {rule}; drops so far {int(_pp.STATS.get('drops', 0))}; formhp-pfpool-drop-1102)")

    def _peer_cap(self, rows: int) -> Tuple[int, str]:
        """formhp-peervram-1102: min(rows, the width each peer card carries) -- ``formhp_peer_vram.cap_rows`` (measured price, no seed, no cap
        for a peer that has not measured a prefill round yet). Never raises; never below one page."""
        if not _switch("FLLIPER_FORMHP_PEER_VRAM_FIT"):
            return rows, ""
        try:
            from flliper.srt import formhp_peer_vram as _pv

            got, note, _binding = _pv.cap_rows(int(rows), int(self.page))   # planned to the PLAN line; the hard line only as a named soft fallback (review 74b)
            #: formhp-a3width-1110 (ii-B): remember the pair -- KV-AHEAD's predict_room sizes its pending room on the width the peers LAST carried
            #: (decide cuts the pass to it anyway), not on the whole rest of the queued rows
            self._peer_cap_last = (int(rows), int(got))
            self._s4a_look(int(rows), int(got), _pv)
            return int(got), note
        except Exception as e:  # noqa: BLE001 -- the host-only width as before, named
            _named_swallow("peer vram cap", e, "the host-only width")
            return rows, ""

    def _s4a_look(self, rows: int, got: int, pv: Any) -> None:
        """review-vramboss-s4-1109 B3 (instrument): the room of this pass was priced at the
        peer's width (S4a, ``_s4a_cut`` = (width, target) from ``room``); the host-side width reaches the peer cap here. When the peer did not cut and it NOW
        carries more than the host-side width (its free moved between the room and this decision), the cut made this pass narrower than the peer allows:
        counted (``width_s4a_narrower``, rows lost ``width_s4a_narrower_rows``). One look per S4a-cut pass (one extra board scan only then). Never raises."""
        cut = getattr(self, "_s4a_cut", None)
        if cut is None:
            return
        self._s4a_cut = None
        try:
            if int(got) < int(rows) or int(rows) >= int(cut[1]):
                return                                            # the peer cut anyway / the pass reached the target: S4a cost nothing
            ws = pv.widths(int(cut[1]), int(self.page))
            wmin = min((int(v.get("w", 0)) for v in ws.values() if float(v.get("w", 0.0)) > 0.0), default=None)
            if wmin is None or min(int(wmin), int(cut[1])) <= int(rows):
                return
            from flliper.srt import formhp_vram_haus as _vh

            _vh.BOSS._count("width_s4a_narrower")
            _vh.BOSS._count("width_s4a_narrower_rows", min(int(wmin), int(cut[1])) - int(rows))
        except Exception as e:  # noqa: BLE001 -- an instrument
            _named_swallow("S4a narrower look", e, "not counted")

    def _series_width(self, rows: int, avail: int, hull: Optional[Tuple[float, float, int]], first_rem: Optional[int]) -> Tuple[int, str]:
        """nemochonk-422b-1224 (``FLLIPER_FORMHP_CHUNK_SERIES_WIDTH``, default ON): the next chunk of a long prompt inside the kept pass pool is as wide as the pool was cut for, as far as
        its price leaves the near-OOM line (and the user's reserve, which ``avail`` has off already) -- the 1-GB plan line is a target, not a wall.

        Device nacht34: 3816 rows had just run (286 MiB outside the pool). For the next chunk every pool width was priced at 968 MiB or more (the learned outside 810 + the K/V
        staging 158, before a single row), the plan line left 956: the search fell off that edge to 106 rows, stayed at 188 .. 584, and 294 000 tokens ran at 250 tok/s. nacht33 the same
        way 3118 of 3669, nacht32 2752. nacht30, on the other side of the edge by the luck of its prices, ran 4096 at a price 241 MiB below ``avail`` and kept 1 119 tok/s."""
        self._series_rows = 0
        if first_rem is None or int(first_rem) <= int(rows) or not _switch("FLLIPER_FORMHP_CHUNK_SERIES_WIDTH"):
            return rows, ""
        try:
            from flliper.srt import formhp_pfpool as _pp

            if not _pp.on() or int(_pp.kept_free_bytes()) <= 0:
                return rows, ""
            top = min(int(self.cap), int(_pp._LEND["rows_max"]), int(first_rem))
            if top <= int(rows) or not _pp.pool_pass_rows(top) or _pp.fresh_pool_pass(top):
                return rows, ""
            need, room = self._need_fn(hull), int(avail) - NEAR_OOM_MIB * MIB
            lo, hi = int(rows), top
            if int(need(hi)) <= room:
                lo = hi
            else:
                while hi - lo > max(16, self.page):          # the pool's price grows with the rows: the widest one that fits
                    mid = (lo + hi) // 2
                    if _pp.pool_pass_rows(mid) and int(need(mid)) > room:
                        hi = mid
                    else:
                        lo = mid
            lo = lo // self.page * self.page
            if lo <= int(rows) or int(need(lo)) > room:
                return rows, ""
        except Exception as e:  # noqa: BLE001 -- the priced width as before, named
            _named_swallow("series width", e, "the plan line's width")
            return rows, ""
        self.series_lifts = int(getattr(self, "series_lifts", 0)) + 1
        self._series_rows = int(lo)
        return lo, (f" series {rows} -> {lo} rows (the pool was cut for {top}; need {int(need(lo)) // MIB} MiB of avail {int(avail) // MIB}, {(int(avail) - int(need(lo))) // MIB} MiB left "
                    f">= near-OOM {NEAR_OOM_MIB}; the plan line is a target; n={self.series_lifts}, nemochonk-422b-1224)")

    def _price_guard(self, rows: int, priced_rows: int, avail: int, hull: Optional[Tuple[float, float, int]]) -> Tuple[int, str]:
        """formhp-widen-1031 PRICE GUARD (``FLLIPER_FORMHP_CHUNK_PRICE_GUARD``, default ON): a width the floor lifted above the priced
        fit is capped to the priced fit (named) when its own price exceeds ``avail``, or -- a pass that cuts a fresh pass pool -- when
        it exceeds ``avail`` less the near-OOM line. A PLAN rule (the width of the next pass), never a runtime gate -- at run time only
        the physical limit holds.

        formb227 NVFP4 (boot_..._1031_213049.D.log l.21867): "rows=11136 need=2671 MiB avail=2645 MiB ... pool=10521 MiB less kept
        pass pool credit 7850 MiB" -- 11136 rows had run inside the kept pool sized for 11200 (no new pool), the floor compared only
        the room (avail + credit) and lifted the width; 11136 > the lend's widest 10752 made it a WIDEN (a fresh pool), priced 26 MiB
        above avail and 426 MiB above the near-OOM budget -> CHUNK-EVEN 10816 rows -> CUDA OOM in the GDN prefill (23 MiB free)."""
        if int(rows) <= int(priced_rows) or not _switch("FLLIPER_FORMHP_CHUNK_PRICE_GUARD"):
            return rows, ""
        budget = int(avail) - plan_line_mib() * MIB  # formhp-outtrace-1101: the plan line
        need = self._need_fn(hull)
        got = int(need(int(rows)))
        # The floor is the proof that a width ran with this room (formb55: the price crept below what had run) -- it keeps that
        # right where the proof transfers. It does not where the lifted width now cuts a FRESH pass pool (a WIDEN or no kept pool:
        # the room counted the old pool's credit, the pass needs the whole new one) and never for a width priced above ALL of avail.
        fresh = False
        try:
            from flliper.srt import formhp_pfpool as _pp

            fresh = bool(_pp.pool_pass_rows(int(rows)) and _pp.fresh_pool_pass(int(rows)))
        except Exception:  # noqa: BLE001 -- no pool module: only the avail rule
            fresh = False
        if got <= int(avail) and (got <= budget or not fresh):
            return rows, ""
        self.price_capped = int(getattr(self, "price_capped", 0)) + 1
        note = (f" floor {int(rows)} rows CAPPED to the priced fit {int(priced_rows)} (its need {got // MIB} MiB > avail "
                f"{int(avail) // MIB} - near-OOM {NEAR_OOM_MIB}; capped={self.price_capped}, formhp-widen-1031)")
        logger.info("FORMHP-CHUNK-FIT PRICE-GUARD floor=%d rows need=%d MiB avail=%d MiB budget=%d MiB -> rows=%d (the floor never "
                    "lifts a width whose own price does not fit; capped=%d)", int(rows), got // MIB, int(avail) // MIB,
                    budget // MIB, int(priced_rows), self.price_capped)
        return int(priced_rows), note

    def _even(self, rows: int, first_rem: Optional[int]) -> int:
        """formhp-basaltpf-1029 EVEN CHUNKS: the width this pass runs at when its first request's rest exceeds the chunk that
        fits (``rows``) -- the fewest equal parts of that rest (``even_width``), never a greedy tail above the graph buckets.
        Such a pass carries that request alone (it fills the chunk), so the width is that request's plan. A rest that fits,
        no forecast, or the switch off: ``rows`` unchanged. The fit's own bookkeeping (``_last``, the floor) keeps ``rows``."""
        self.last_even = None
        if not self.even_on or first_rem is None or int(first_rem) <= int(rows) or int(rows) <= 0:
            return rows
        w, n, last, rule = prompt_width(int(first_rem), int(rows), self.page)
        self.last_even = (w, n, last, rule)
        if w < int(rows):
            self.even_passes += 1
        said = (int(first_rem), int(rows), int(w))
        # named when it narrows the pass, or keeps a graph tail behind a real chunk (not the room-less first decision's 64 rows)
        if self._even_said != said and (w < int(rows) or int(rows) >= ROOM_MIN_ROWS):
            self._even_said = said
            logger.info("FORMHP-CHUNK-EVEN rest=%d fit=%d cap=%d -> width=%d parts=%d plan=%s rule=%s (fewest equal parts <= "
                        "the fit, a tail <= %d rows kept for the prefill graph; Basalt prompt_one_card_chunks; narrowed "
                        "passes=%d, room top-ups=%d)", int(first_rem), int(rows), self.cap, w, n, plan_text(w, n, last), rule,
                        even_tiny_rows(), self.even_passes, self.room_topups)
        return int(w)
