"""formhp-schedrefactor-1027: the Form B hooks of ``managers/scheduler.py``, moved here verbatim.

Form B (formhp) = every MoE model, PD-Flip/Dual = every dense model; the scheduler is split so that
each line owns its own part (inventory). This
module holds the Form B hooks that were inline in the scheduler. Each function is the former inline block, unchanged:
same gate, same env switch, same log line, called at the same point of the same scheduler method.

The log lines go through the SCHEDULER's logger (same name as ``managers/scheduler.py``'s ``logging.getLogger(__name__)``),
so level, handlers and the boot log are exactly as before. ``formhp_detach`` / ``formhp_vision`` are imported inside the
functions, as before, so a classic boot still never imports them at module load.
"""

import logging
import os
import sys
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from flliper.srt.environ import envs

# the scheduler's own logger (managers/scheduler.py: logger = logging.getLogger(__name__))
from flliper.srt import formhp_probes as _probes  # noqa: E402  nemochonk-1224: is this batch made of probes only
from flliper.srt.layers.moe import formhp_router_f32 as _router_f32  # noqa: E402  qwen-1226: the switch reaches the recorded rounds
from flliper.srt import formhp_reserve as _formhp_reserve  # noqa: E402
from flliper.srt import formhp_roundgap as _rgm_h  # noqa: E402  §79: s_admit_fit_* marks (log only)
logger = logging.getLogger("flliper.srt.managers.scheduler")


def host_is_detached() -> bool:
    """Form B: True in the host process after peer detach (formhp_detach.host_is_detached); read only under
    FLLIPER_FORMHP, so a classic boot never imports the module.

    formhp-vision-1026: True only in a Form B host process after the peer detach (a world of one).
    (Was twice in the scheduler: ``_formhp_host_is_detached`` and ``_formhp_host_detached``, same body; both names stay
    bound there to this function.)
    """
    from flliper.srt.formhp_detach import host_is_detached as _host_is_detached

    return _host_is_detached()


def build_draft_worker(draft_worker_class: Callable[..., Any], draft_worker_kwargs: Dict[str, Any], tp_rank: int):
    """``Scheduler.maybe_init_draft_worker``: construct the draft worker.

    formhp-legacy-1026 (category 3): under FLLIPER_FORMHP count the group collectives the draft construction
    issues (host: the solo draft; peers: the meta-device SHADOW). Zero on the host = the shadow pairs nothing and
    can be dropped; one boot answers it. Form A: no census, the plain construction below.
    """
    from flliper.srt.formhp_detach import draft_init_census

    _dcen = draft_init_census()
    if _dcen is None:
        draft_worker = draft_worker_class(**draft_worker_kwargs)
    else:
        with _dcen:
            draft_worker = draft_worker_class(**draft_worker_kwargs)
        logger.info(_dcen.line(int(tp_rank), "host" if int(tp_rank) == 0 else "peer"))
    return draft_worker


def sampler_barrier_group(group):
    """``Scheduler.warm_sampling_backend``: the TP group for the warmup's rendezvous barrier, ``None`` under Form B.

    Form B: only the host samples (host-only heads), so the pairing barrier buys
    nothing; skipped on EVERY rank (env is group-uniform, so the TP collective
    sequence stays paired). formb12 (26.10.) died here ('group barrier
    (tp:0) made no progress for 120s'), but the peers were not waiting for the
    detach: they were parked in the eager runner's capture-shape min-reduce, which
    the capturing host skips (fixed in ModelRunner.init_cuda_graphs,
    formhp-bootorder-1026). The kernels are still made resident on every rank.
    """
    if group is not None and envs.FLLIPER_FORMHP.get():
        logger.info(
            "sampling-backend JIT warmup: rendezvous barrier skipped under "
            "FLLIPER_FORMHP on every rank (host-only sampling)"
        )
        group = None
    return group


def sampling_warmup_skip_reason(group) -> "str | None":
    """``Scheduler.warm_sampling_backend`` (formhp-einecode LA12h, boot LA12B5g TP3: ``sampling-backend JIT warmup FAILED (RuntimeError: FlashInfer requires GPUs with sm75 or higher)``
    -> the lazy build "inside the first serving forward", the #603b wedge risk): why THIS process does not warm the FlashInfer sampling kernels, None = it does. Under Form B only the host samples
    (host-only heads); a V100 world member (sm70, ``member_capability_exempt``) can neither build nor ever call them. Only when no rendezvous barrier follows (``group`` None -- the barrier is
    skipped on EVERY rank under FLLIPER_FORMHP, so skipping the build on one rank cannot unpair a collective); never raises."""
    if group is not None or not envs.FLLIPER_FORMHP.get():
        return None
    try:
        from flliper.srt.formhp_card_profile import member_capability_exempt

        prof = member_capability_exempt()
    except Exception:  # noqa: BLE001 -- unknown card: the warmup runs as before
        return None
    if prof is None:
        return None
    return (f"skipped: card profile {getattr(prof, 'name', '?')} is a Form B world member (the host samples; FlashInfer needs sm75 or higher) -- "
            "no lazy sampling build can happen on this rank")


def rpc_skips_world_barrier(method: str) -> bool:
    """``Scheduler.handle_rpc_request``: True = the WORLD barrier after the RPC is skipped (the caller then does not
    call ``barrier()``); False = the caller runs it as before.

    formhp-collectives-1026: a WORLD barrier with the peers in serve_forever never completes (and, imported
    by name, it is not even reached by the detach guard). The host is a world of one: nothing to wait for.
    """
    if envs.FLLIPER_FORMHP.get() and host_is_detached():
        logger.info("FORMHP-DETACH rpc %s: WORLD barrier skipped (host is a world of one)", method)
        return True
    return False



def live_decode(self) -> bool:
    """formhp-vramfill-1027: True while the scheduler's running batch holds a request (it decodes this round) -- the chunk-room
    asks read it (formhp-leasecut-1109: the per-card lease that also lingered on it is gone; the one lender is the main distributor)."""
    rb = getattr(self, "running_batch", None)
    if rb is None:
        return False
    try:
        return not rb.is_empty()
    except Exception:  # noqa: BLE001 -- a batch without is_empty(): its request list
        return bool(getattr(rb, "reqs", None))


def _joining_seats(self) -> int:
    """formhp-roomgate-1028: requests of the last prefill batch that join the running batch in this ``get_next_batch_to_run``
    (``round_tick`` runs before that merge) -- they take seats ``room_seats`` does not see yet."""
    lb = getattr(self, "last_batch", None)
    try:
        if lb is None or not lb.forward_mode.is_extend():
            return 0
        cr = getattr(self, "chunked_req", None)
        rb = getattr(self, "running_batch", None)
        run = getattr(rb, "reqs", None) or ()
        return sum(1 for r in (getattr(lb, "reqs", None) or ())
                   if r is not cr and not r.finished() and all(r is not x for x in run))
    except Exception:  # noqa: BLE001 -- unreadable: none (the seat count as before)
        return 0


def long_prefill_waiting(self, gate=None, tick: bool = False, min_rows: Optional[int] = None) -> int:
    """formhp-handback-1027: waiting requests that still have >= ROOM_MIN_ROWS rows to PREFILL (``uncached_rows``) -- the
    only ones the chunk room is for; a short request in the queue never holds the room.

    formhp-roomgate-1028 (formb135: 126 D-ADMIT-REFUSED, 140 hand-backs; the refused 180k-context requests kept
    the room lent through the following decode round): with FLLIPER_FORMHP_ROOM_ADMIT_GATE / _REFUSAL_MEMO a request the
    admission will not take this pass (KV price over the budget, or refused before with the state unchanged) holds no room;
    with ``tick`` (the round tick's hand-back) only the requests a free seat takes count, too -- the seats the last prefill's
    requests take when they join the running batch subtracted. A held room then always means: the next pass prefills (Form B
    is prefill-first), no decode round runs on the lent slots; otherwise the room goes back before the decode.

    formhp-decodeidle-1108: ``min_rows`` (default ROOM_MIN_ROWS) -- the chain hold asks with 1: ANY request the next pass prefills (the same gate and
    seat count), not only the long ones."""
    from flliper.srt import formhp_room_gate as RG
    from flliper.srt.formhp_chunk_fit import ROOM_MIN_ROWS, uncached_rows

    _min = int(ROOM_MIN_ROWS) if min_rows is None else max(1, int(min_rows))

    if gate is None:
        try:
            gate = RG.pass_begin(self)
        except Exception:  # noqa: BLE001 -- no gate: the old count
            gate = None
    seats = None  # None = every waiting request counts (switch off / the seat count unreadable: the old count)
    if tick and gate is not None and envs.FLLIPER_FORMHP_ROOM_SEATED.get():
        try:
            rb = getattr(self, "running_batch", None)
            bs = len(rb.reqs) if rb is not None else 0
            seats = max(0, int(self.get_num_allocatable_reqs(bs)) - _joining_seats(self))
        except Exception:  # noqa: BLE001
            seats = None
    n = 0
    for _i, _wr in enumerate(reads_next(self)):
        if seats is not None and _i >= seats:
            break
        try:
            if uncached_rows(_wr) >= _min and (gate is None or RG.blocks(gate, self, _wr, count=False) is None):
                n += 1
        except Exception:  # noqa: BLE001 -- an unreadable request counts as long (the room is kept, the old behaviour)
            n += 1
    return n


def prefill_can_start(self) -> bool:
    """formhp-surplus5-1110 (A5-K, Nachreview): "a prefill can START now" for the surplus event = a chunked request is running, or a request waits AND a seat is free for it
    (the seat formula of ``long_prefill_waiting``: allocatable requests of the running batch minus the joining ones). NO room gate / refusal memo: a request that has a free seat
    and fails on memory is exactly the one the surplus must not grow into (it takes the bytes the room would need), and no ``RG.pass_begin`` side effect (its pass counter). The
    seat count unreadable = a waiting request counts (conservative). Asked only at a surplus event, from the scheduler thread."""
    if getattr(self, "chunked_req", None) is not None:
        return True
    if not reads_next(self):
        return False
    try:
        rb = getattr(self, "running_batch", None)
        bs = len(rb.reqs) if rb is not None else 0
        return max(0, int(self.get_num_allocatable_reqs(bs)) - _joining_seats(self)) > 0
    except Exception:  # noqa: BLE001
        return True


def decode_waits(self) -> bool:
    """formhp-handback-1027: a request decodes this round or right after it -- the running batch holds one, or the batch
    just run was a prefill whose finished requests join the running batch in this ``get_next_batch_to_run`` (``round_tick``
    runs BEFORE that merge, so the request whose prefill just ended is not in ``running_batch`` yet)."""
    if live_decode(self):
        return True
    lb = getattr(self, "last_batch", None)
    try:
        if lb is None or not lb.forward_mode.is_extend():
            return False
        cr = getattr(self, "chunked_req", None)
        return any(r is not cr and not r.finished() for r in (getattr(lb, "reqs", None) or ()))
    except Exception:  # noqa: BLE001 -- unknown: no decode assumed (the give-back still runs when no long prefill waits)
        return False


def _last_batch_decoded(self) -> bool:
    lb = getattr(self, "last_batch", None)
    try:
        return lb is not None and bool(lb.forward_mode.is_decode())
    except Exception:  # noqa: BLE001
        return False


def _note_decode_start(why: str) -> None:
    """formhp-refillfix-1112: a decode begins -- the active ChunkFit expires its unrun decision (``formhp_chunk_fit.note_decode_start``). Never raises."""
    try:
        from flliper.srt import formhp_chunk_fit as _cf_d

        _cf_d.note_decode_start(why)
    except Exception:  # noqa: BLE001 -- an instrument on the decode path
        pass


def _run_rounds(self) -> Optional[int]:
    """formhp-peerrtt-1108: the Form B decode RUN's consumed rounds (``_cxxrun.rounds``, the consumer's own count; one attribute read) -- None without a
    RUN state. The RUN sets ``last_batch = None`` at its end (formhp_round_run_sched: "the run queued no result"), so ``_last_batch_decoded`` never sees
    the rounds a RUN decoded; this count does (``formhp_chunk_fit.decode_ran_in_chain``)."""
    st = getattr(self, "__dict__", {}).get("_cxxrun")
    if st is None:
        return None
    try:
        return int(getattr(st, "rounds"))
    except Exception:  # noqa: BLE001 -- a stand-in without the count: as before (last_batch only)
        return None


#: formhp-hbtail-1028 H3 (review formb130): failures of the per-tick hand-back check during a chunked prefill (the warning is
#: named once per boot, then only counted -- the check runs every tick)
_CHUNKED_CHECK_FAILS = 0


def chunked_check_fails() -> int:
    return _CHUNKED_CHECK_FAILS


def _tick_check_on() -> bool:
    try:
        from flliper.srt.formhp_kv_elastic import handback_tick_check_on

        return bool(handback_tick_check_on())
    except Exception:  # noqa: BLE001 -- the default (on)
        return True


def _after_room(self, fit) -> None:
    """formhp-roomgate-1028: a FORMHP-ROOM-PAIR closed by this room() call memoizes the requests its grow was lent for."""
    try:
        from flliper.srt import formhp_room_gate as RG

        RG.after_room(self, fit)
    except Exception as _e:  # noqa: BLE001 -- the memo is an optimisation; named
        logger.warning("FORMHP-ROOM-GATE pair memo failed: %s: %s", type(_e).__name__, _e)


def pf2b_deferred(adder, req, gate: str = "pf2b_episode") -> bool:
    """(291) Does the adder's refusal stamp name THIS request as deferred for a PF2b episode (pdflip/d_admit_refusal.stamp: (rid, gate, result,
    numbers))? ``gate``: another deferral's name (``formhp_twin``). Never raises; unknown = False."""
    try:
        from flliper.srt.pdflip import d_admit_refusal as _dar

        st = getattr(adder, _dar.STAMP_ATTR, None)
        return bool(isinstance(st, tuple) and len(st) == 4 and st[0] == str(getattr(req, "rid", "")) and st[1] == gate)
    except Exception:  # noqa: BLE001
        return False


#: nemochonk-1219 FORMHP-ADMIT-REFUSED: per-rid refusal counts of the line below (bounded)
_ADMIT_REFUSED_N: Dict[str, int] = {}
#: formhp-pd-1228: the scheduler's receiver, noted when it is made (one scheduler a process)
INTAKE: Dict[str, Any] = {"receiver": None}


def asker_gone(rid: str) -> bool:
    """On the scheduler's thread, in the middle of a prompt pass of many seconds: has the request ``rid`` been given up meanwhile? The message stays where it is, the next intake serves it. Never raises."""
    from flliper.srt.managers.io_struct import AbortReq
    from flliper.srt.pdflip.abort_match import rid_hit

    try:
        r = INTAKE["receiver"]
        return r is not None and any(isinstance(m, AbortReq) and (m.abort_all or rid_hit(rid, m.rid)) for m in r.look_ahead())
    except Exception as exc:  # noqa: BLE001 -- then it is heard behind the pass, as ever
        logger.warning("FORMHP-PD whether anybody waits for the answer cannot be asked: %s: %s", type(exc).__name__, exc)
        INTAKE["receiver"] = None
        return False




def _admit_refused_line(self, req, res, adder) -> None:
    """nemochonk-1219: the Form B host's admission did not take ``req`` -- name the gate. ``PDFLIP D-ADMIT-REFUSED`` (pdflip/
    d_admit_refusal.note_not_added) prints for group D only, so a Form B boot without the P/D flip refused in silence: pool boots 5 / 6
    (karte/serve/pool_boot_5.log, 22 531 passes in 112 s; pool_boot_6.log) showed only ``#962b re-derived a latched batch_is_full`` and
    the room gate's memo for a request the adder returned every pass. The line carries the adder's stamp (``_refuse``: gate + its numbers;
    ``unstamped`` = a plain ``return`` / ``budget_state()``) and the adder's remaining budgets. Throttled per rid: the first 3 refusals,
    then powers of two. Observation only, never raises."""
    try:
        rid = str(getattr(req, "rid", ""))
        n = _ADMIT_REFUSED_N.get(rid, 0) + 1
        if len(_ADMIT_REFUSED_N) > 512 and rid not in _ADMIT_REFUSED_N:
            _ADMIT_REFUSED_N.clear()
        _ADMIT_REFUSED_N[rid] = n
        if n > 3 and (n & (n - 1)) != 0:
            return
        from flliper.srt.pdflip import d_admit_refusal as _dar

        st = getattr(adder, _dar.STAMP_ATTR, None) if adder is not None else None
        gate, nums = ("unstamped", {})
        if isinstance(st, tuple) and len(st) == 4 and st[0] == rid:
            gate, nums = st[1], st[3]

        def _a(name):
            v = getattr(adder, name, None)
            return "-" if v is None else (int(v) if isinstance(v, (int, float)) else v)

        try:
            pre = len(req.prefix_indices)
        except Exception:  # noqa: BLE001
            pre = "-"
        fill = getattr(req, "full_untruncated_fill_ids", None)
        logger.info(
            "FORMHP-ADMIT-REFUSED rid=%s n=%d res=%s gate=%s nums=%s | req fill=%s prefix=%s extend=%s mamba_slot=%s host_hit=%s | adder "
            "rem_total=%s cur_rem=%s rem_input=%s rem_chunk=%s rem_mamba_slots=%s slots_per_req=%s can_run=%d chunked_req=%s",
            rid, n, getattr(res, "name", res), gate, nums, "-" if fill is None else len(fill), pre,
            "-" if req.extend_range is None else req.extend_range.length, getattr(req, "mamba_pool_idx", "-"), getattr(req, "host_hit_length", "-"),
            _a("rem_total_tokens"), _a("cur_rem_tokens"), _a("rem_input_tokens"), _a("rem_chunk_tokens"), _a("rem_mamba_slots"),
            _a("_mamba_slots_per_req"), len(getattr(adder, "can_run_list", None) or ()),
            getattr(getattr(self, "chunked_req", None), "rid", None))
    except Exception as _e:  # noqa: BLE001 -- an instrument never stops the admission
        logger.warning("FORMHP-ADMIT-REFUSED line failed: %s: %s", type(_e).__name__, _e)


def note_admit_refused(self, req, res=None, adder=None) -> None:
    """``Scheduler._get_new_batch_prefill_raw``'s admission loop (Form B host only): ``req`` was not added this pass
    (D-ADMIT-REFUSED) -- formhp-roomgate-1028 lends it no chunk room until the state changes. Never raises.

    formhp-pf2b-othershold-1127 (291): a request the admission only DEFERRED because a PF2b attempt stands (the stamp's gate
    ``pf2b_episode``) gets no room hold and releases no pass price -- nothing was refused for room or funds, it waits for the episode's end
    (as P1-B's loadback deferral, which the scheduler's own guard keeps out). nemochonk-1224 (FORMHP-TWINS): the same for a request that
    waits one pass for the state its twin's pass lays (the stamp's gate ``formhp_twin``)."""
    if pf2b_deferred(adder, req) or pf2b_deferred(adder, req, "formhp_twin"):
        return
    _admit_refused_line(self, req, res, adder)
    try:
        from flliper.srt import formhp_queue_wait as _fqw

        _fqw.note_refusal(self, req, adder)
    except Exception as _e:  # noqa: BLE001 -- an instrument never stops the admission
        logger.warning("FORMHP-QUEUE-WAIT refusal note failed: %s: %s", type(_e).__name__, _e)
    try:
        from flliper.srt import formhp_room_gate as RG

        RG.note_refused(self, req, res, adder=adder)
    except Exception as _e:  # noqa: BLE001 -- the memo is an optimisation; named
        logger.warning("FORMHP-ROOM-GATE refusal note failed: %s: %s", type(_e).__name__, _e)
    _release_pass_price_on_refusal(self, adder)


def _release_pass_price_on_refusal(self, adder) -> None:
    """formhp-overbook-1107 (everything on the event, never on a clock): the admission refused a request and added NOTHING this pass -> the width decided
    for it launches nothing, its price (``ChunkFit._pend``) is released at this event and the executor is asked for a safe point, so the give-back of the
    rows the room kept for it does not wait for the next tick or for ROOM_WAIT_RETRY_S. A pass that still carries an added request keeps it (its batch
    reaches ``handback_pre_run`` with the rows in hand). The 2 s brake in ChunkFit is the emergency stop for a missed event. Never raises."""
    try:
        fit = getattr(self, "_formhp_chunk_fit", None)
        if fit is None or not callable(getattr(fit, "release_refused", None)):
            return
        if adder is not None and len(getattr(adder, "can_run_list", None) or ()) > 0:
            return
        if not fit.release_refused("admission refused"):
            return
        m = sys.modules.get("flliper.srt.formhp_kv_elastic")
        ex = m.installed() if m is not None else None
        if ex is not None and callable(getattr(ex, "request_safe_point", None)):
            ex.request_safe_point("admission refused: the pass price is released")
    except Exception as _e:  # noqa: BLE001 -- the iteration's clear_pending / the brake end it as well; named
        logger.warning("FORMHP-GIVEBACK-PASS release on refusal failed: %s: %s", type(_e).__name__, _e)


_SIDE_PAUSED: Dict[str, int] = {"handback": 0, "zc": 0, "cascade_idle": 0}


def side_read_live() -> bool:
    """formhp-pdconc-1b-1029: a prompt read runs beside the seats on the side thread (Basalt ``ov_active``,
    generate.cpp:7505-7520 / 7635-7640: no adapt swaps beside the read). ``formhp_pdconc.side_read_active`` when that module
    is loaded (it is only after a Form B extend asked for the side read), else False -- a classic boot never imports it."""
    m = sys.modules.get("flliper.srt.formhp_pdconc")
    if m is None:
        return False
    try:
        return bool(m.side_read_active())
    except Exception:  # noqa: BLE001 -- unreadable: not live (the tick as before)
        return False


def _side_pause(what: str) -> bool:
    """True = skip ``what`` this round (a side read is live); counted, named at the first pause of each kind."""
    if not side_read_live():
        return False
    n = _SIDE_PAUSED[what] = _SIDE_PAUSED.get(what, 0) + 1
    if n == 1:
        logger.info("FORMHP-PDCONC side read live: %s paused beside the read (Basalt !ov_active; counted: "
                    "formhp_scheduler_hooks._SIDE_PAUSED)", what)
    return True


def _longrest_holds() -> bool:
    """formhp-paket-p-1104: a long-rest episode of the chunk room stands (formhp_chunk_fit.longrest_active, switch included)."""
    try:
        from flliper.srt import formhp_chunk_fit as _cf

        return bool(_cf.longrest_on() and _cf.longrest_active())
    except Exception:  # noqa: BLE001 -- unreadable: the hand-back as before
        return False


FOREIGN_LAZY_ENV = "FLLIPER_FORMHP_HANDBACK_FOREIGN_LAZY"
_FOREIGN_LAZY: list = []  # [on] resolved once per process (formhp-s3b-1105)


def _foreign_lazy_on() -> bool:
    """formhp-s3b-1105: the give-back's allocator reading only on the give-back (default on). One ON line at the first read."""
    if not _FOREIGN_LAZY:
        on = (os.environ.get(FOREIGN_LAZY_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")
        _FOREIGN_LAZY.append(on)
        logger.info("FORMHP-HANDBACK-FOREIGN-LAZY %s: the round tick's allocator reading (note_foreign_begin = memory_stats_as_nested_dict) "
                    "is taken %s inputs: switch=%s (usefulness: ROUNDGAP span rt_handback, Soll <= 0.05 ms per round without a give-back)",
                    "ON" if on else "OFF", "only right before a chunk-room give-back (its only consumer)" if on else "every round tick as before",
                    FOREIGN_LAZY_ENV)
    return _FOREIGN_LAZY[0]


_FL_FE = "handback-foreign-lazy"
_FL_REG: list = []


def _foreign_lazy_effect(readings: int) -> None:
    """FEATURE-EFFECT handback-foreign-lazy: allocator readings per round tick that reached the give-back check (Soll <= 0.05: only
    give-backs read; physics 0 between them)."""
    try:
        from flliper.srt import feature_effect as fe

        if not _FL_REG:
            fe.register(_FL_FE, "readings_per_tick", 0.05, 0.0, cost="one memory_stats_as_nested_dict per give-back",
                        physics_src="the reading brackets the give-back only")
            _FL_REG.append(True)   # registered once (the register takes a lock)
        fe.observe(_FL_FE, float(readings))
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _fit_note_pf_waiting(waiting: bool) -> None:
    """formhp-stagedyn-1106: formhp_chunk_fit.note_prefill_waiting (a module-level flag; never raises)."""
    try:
        from flliper.srt import formhp_chunk_fit as _cfw

        _cfw.note_prefill_waiting(waiting)
    except Exception:  # noqa: BLE001 -- the booking stays what the swap signs say
        pass


#: formhp-decodeidle-1108 CHAIN HOLD (default on; FLLIPER_FORMHP_ROOM_CHAINHOLD=0 = the prefill-done give-back as before also inside an open chain)
CHAINHOLD_ENV = "FLLIPER_FORMHP_ROOM_CHAINHOLD"
_CHAINHOLD_SW: List[bool] = []
#: holds = ticks that kept the room for the next pass of an open chain; reused = held episodes a following pass took (no give-back between);
#: ended = held episodes given back because the chain ended first (a decode round ran, or the queue emptied without a pass)
CHAINHOLD: Dict[str, int] = {"holds": 0, "episodes": 0, "ended": 0, "reused": 0}
_CHAINHOLD_ST: Dict[str, Any] = {"held": False}


def _chainhold_on() -> bool:
    if not _CHAINHOLD_SW:
        on = (os.environ.get(CHAINHOLD_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")
        _CHAINHOLD_SW.append(on)
        logger.info("FORMHP-ROOM-CHAINHOLD %s: inside an open prefill chain (a prefill waits, no decode round since the chain opened) the chunk room is "
                    "kept for the next pass instead of the prefill-done give-back (switch=%s; effect: holds / reused / ended on this line every 64 holds)",
                    "ON" if on else "OFF", CHAINHOLD_ENV)
    return _CHAINHOLD_SW[0]


def _chainhold_note(n_waiting: int) -> None:
    """One chain-hold tick (counted; a line at the first and every 64th hold). O(1)."""
    CHAINHOLD["holds"] += 1
    if not _CHAINHOLD_ST["held"]:
        _CHAINHOLD_ST["held"] = True
        CHAINHOLD["episodes"] += 1
    h = CHAINHOLD["holds"]
    if h == 1 or h % 64 == 0:
        logger.info("FORMHP-ROOM-CHAINHOLD holds=%d episodes=%d reused=%d ended=%d waiting=%d (formhp-decodeidle-1108: the room kept inside an "
                    "open prefill chain; reused = a following pass took it without a give-back, ended = the chain ended first and the room went back)",
                    h, CHAINHOLD["episodes"], CHAINHOLD["reused"], CHAINHOLD["ended"], int(n_waiting))


def _chainhold_close(reused: bool) -> None:
    """A held episode ends: a pass took the room (``reused``) or the chain ended and the room goes back."""
    if _CHAINHOLD_ST["held"]:
        _CHAINHOLD_ST["held"] = False
        CHAINHOLD["reused" if reused else "ended"] += 1


#: formhp-vramhaus-1108: scheduler events for the household's pass-end rule -- ``n`` counts the round ticks (one per scheduler iteration; a room
#: standing since an earlier tick with no pass in between goes back), ``force`` = the gate's decode break is running handback_tick
_HAUS_EV: Dict[str, Any] = {"n": 0, "force": False}
#: formhp-return-after-pass-1111: how often the household's tick ran for a CHUNKED prompt because a decode round came between two passes
RETURN_AFTER_PASS: Dict[str, int] = {"chunked_break": 0}


def _haus_get() -> Any:
    """formhp-vramhaus-1108: the host card's armed VRAM household, None when the switch is off or nothing armed it (the old path)."""
    m = sys.modules.get("flliper.srt.formhp_vram_haus")
    if m is None:
        return None
    try:
        return m.get(0)
    except Exception:  # noqa: BLE001 -- the old path
        return None


#: formhp-vramhaus-1108 S2: passes held back for a physical room precondition (counted; the line is the household's)
HAUS_WAIT: Dict[str, int] = {"held": 0, "narrow": 0, "chunked": 0, "early": 0, "rung": 0, "expired": 0}
#: review-vramhaus-s1-1108 S2-B/S2-D: the HOLD of a prefill held back for a physical room precondition -- its deadline (household clock: episode t0 + the
#: measured bound) and the clock. While it stands and nothing rang (formhp_vram_haus.ring: ack / map-up / victims), the scheduler returns no prefill batch
#: WITHOUT decide + grow (``haus_wait_pending``) and a decode RUN arms the landing bell instead of asking a seat (formhp_round_run_sched); the RUN's grant is
#: capped at the deadline. A ring or the deadline lets ONE decide + grow through.
HAUS_HOLD: Dict[str, Any] = {"active": False, "deadline": 0.0, "clock": None, "kind": "", "chained": False, "t0": 0.0}
#: formhp-raumopfer-1109 R4 (F6, FLLIPER_FORMHP_ROOMOPFER_CHAINHOLD): the continuation of a prefill CHAIN waits the relocation of a room lend's victims. ``park`` is read by
#: ``PrefillAdder.add_chunked_req`` (the continuation PARKS IN PLACE at the chunk boundary: extend range (n, n), no tokens, the request stays the chunked request -- the state
#: the pool-park of the adder already uses), ``hold_ms`` = the holds' lengths (FEATURE-EFFECT vram-haushalt hold_ms)
HAUS_CHAIN: Dict[str, Any] = {"park": False, "hold_ms": [], "lines": 0, "refused": 0}


def chainhold_on() -> bool:
    """``FLLIPER_FORMHP_ROOMOPFER_CHAINHOLD`` (default ON; acts only with FLLIPER_FORMHP_LEND_NOCPU and the household's wait switch)."""
    def _f(n: str) -> bool:
        return str(os.environ.get(n, "1")).strip().lower() not in ("0", "false", "off", "no")

    return _f("FLLIPER_FORMHP_ROOMOPFER_CHAINHOLD") and _f("FLLIPER_FORMHP_LEND_NOCPU")


def chain_park() -> bool:
    """The adder's question (one dict read): park this chain continuation in place now."""
    return bool(HAUS_CHAIN["park"])


def note_chain_park_refusal(req: Any) -> None:
    """formhp-chainpark-1110: the adder refused a FRESH request in a parked pass (``PrefillAdder.add_one_req`` gate ``chain_park``): one counter, one line
    (the 1st and every 64th). An effect line, no gate; never raises."""
    try:
        HAUS_CHAIN["refused"] = int(HAUS_CHAIN.get("refused", 0)) + 1
        n = HAUS_CHAIN["refused"]
        if n == 1 or n % 64 == 0:
            logger.info("FORMHP-CHAINPARK refused fresh rid=%s n=%d: a parked pass (a room lend's victims move) admits no request its width was not priced for "
                        "(formhp-chainpark-1110)", getattr(req, "rid", "?"), n)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def haus_hold_active() -> bool:
    """The RUN planner's question (one dict read): a prefill is held for a physical room precondition and its deadline has not passed."""
    h = HAUS_HOLD
    if not h["active"]:
        return False
    clk = h.get("clock")
    return clk is None or float(clk()) < float(h["deadline"])


def haus_hold_remaining_ms() -> Optional[float]:
    h = HAUS_HOLD
    clk = h.get("clock")
    if not h["active"] or clk is None:
        return None
    return max(0.0, (float(h["deadline"]) - float(clk())) * 1e3)


def pool_closed() -> bool:
    """qwen-1224: a finding in a free list closed the door for new requests (formhp_pool_rebuild)."""
    m = sys.modules.get("flliper.srt.formhp_pool_rebuild")
    return m is not None and m.closed()


def _pool_rebuild_step(self) -> None:
    if pool_closed():
        try:
            sys.modules["flliper.srt.formhp_pool_rebuild"].tick(self)
        except Exception as exc:  # noqa: BLE001 -- the door stays closed, the next round tries again
            logger.exception("FORMHP-POOL-REBUILD step failed (%s): no new request gets a place", type(exc).__name__)


def haus_wait_pending(self) -> bool:
    """review S2-D: right BEFORE chunk_fit_width -- True = the held prefill still waits (nothing rang, the deadline stands): no prefill batch this iteration and NO
    decide / grow attempt (they would only be refused again; the ring is the event that changes the answer). O(1).

    A chunked continuation is never held by a RETURN (its req-pool slot is already freed for this round's rebuild: every early ``return None`` of
    ``_get_new_batch_prefill_raw`` requires ``chunked_req is None``). formhp-raumopfer-1109 R4: a continuation held for a room lend's VICTIMS (``chained``) is held by PARKING
    IN PLACE instead: this returns False but raises ``HAUS_CHAIN['park']`` -- ``chunk_fit_width`` / ``haus_room_wait`` skip their decide + grow and the adder gives the
    request no tokens for this pass; the decode runs. A ring (victims moved) or the deadline ends the park and lets ONE decide + grow through."""
    HAUS_CHAIN["park"] = False
    h = HAUS_HOLD
    m = sys.modules.get("flliper.srt.formhp_vram_haus")
    if h["active"] and not _haus_wait_on():
        h["active"] = False   # Notweg: a standing hold is lifted the moment the switch is 0
    if not h["active"]:
        _ring_window_open(m)   # review Nachtrag W2: a decide + grow follows -- the rings from here on belong to its possible hold
        return False
    chunked = getattr(self, "chunked_req", None) is not None
    if chunked and not (h.get("chained") and chainhold_on()):
        h["active"] = False
        _ring_window_open(m)
        return False
    rung = bool(m._RING["rung"]) if m is not None else True
    clk = h.get("clock")
    if rung or clk is None or float(clk()) >= float(h["deadline"]):
        if h.get("chained") and clk is not None:
            HAUS_CHAIN["hold_ms"].append((float(clk()) - float(h.get("t0", 0.0))) * 1e3)
            del HAUS_CHAIN["hold_ms"][: max(0, len(HAUS_CHAIN["hold_ms"]) - 64)]
        h["active"] = False
        HAUS_WAIT["rung" if rung else "expired"] += 1
        _ring_window_open(m)
        return False      # one decide + grow follows
    HAUS_WAIT["early"] += 1
    if chunked:
        HAUS_CHAIN["park"] = True   # the continuation parks in place; no decide + grow, the decode runs
        HAUS_WAIT["chained_early"] = HAUS_WAIT.get("chained_early", 0) + 1
        return False
    return True


def _ring_window_open(m: Any) -> None:
    """review-vramhaus-s1-1108 Nachtrag W2: the attempt (decide + grow) starts -- forget older rings; a ring from here until the hold decision is kept if it
    matches the held kind (``ring_keep_matching``). One dict write; never raises."""
    try:
        if m is not None:
            m.ring_reset()
    except Exception:  # noqa: BLE001 -- the hold ends at its deadline
        pass


def _haus_wait_on() -> bool:
    """``FLLIPER_FORMHP_VRAMHAUS_WAIT`` (default ON): the S2 physical wait; 0 = never hold (Notweg)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_VRAMHAUS_WAIT.get())
    except Exception:  # noqa: BLE001 -- env layer not up: the variable itself
        return str(os.environ.get("FLLIPER_FORMHP_VRAMHAUS_WAIT", "1")).strip().lower() not in ("0", "false", "off", "no")


def _haus_episode_on() -> bool:
    """Alias (formhp-vramboss-s4-1109 S4b): the episode switch is read by the Hauptverteiler (``formhp_vram_haus.episode_on``); the hook no longer
    evaluates the episode rule."""
    from flliper.srt import formhp_vram_haus as _vh

    return _vh.episode_on()


_VICTIMS_RE = re.compile(r"KV-AHEAD: (\d+) room victim")


def _kv_blocked_by_room(ex: Any) -> bool:
    """review-vramhaus-s1-1108 §9 E1: the decode needs the room's place -- a KV stage / relief grow was refused while the room was lent since the last look
    (``HostKvElastic.counters["kv_blocked_by_room"]``, counted in the KV grow of THIS round tick, which runs before handback_tick). Only the Pass-Hold read that
    counter (off in household mode): a room standing across the prefill episode then outranked the decode's KV (refused grows, retractions). True ends the
    episode now -- the room goes back (decode first). One dict read; never raises."""
    try:
        n = int((getattr(ex, "counters", None) or {}).get("kv_blocked_by_room", 0) or 0)
    except Exception:  # noqa: BLE001 -- unreadable: no signal
        return False
    prev = _HAUS_EV.get("kvb")
    _HAUS_EV["kvb"] = n
    return prev is not None and n > int(prev)


def _haus_phys_short(fit: Any, m: Any) -> Optional[str]:
    """formhp-roomoom-1110: None = the NARROW pass (the width the prefill falls back to when the wait ends: one page of rows) fits the card now; text = why it does not
    (``formhp_vram_haus.physical_fit``). The figures: CHUNK-FIT's ``avail`` of this decision (driver-free read at it + the allocator cache a pass can take - the
    bookings) against the price of one page, and the driver's free bytes read NOW (``mem_get_info``, an event read, never a mirror). Never raises: unreadable = None
    (the pass runs as before)."""
    try:
        if fit is None or m is None or not callable(getattr(m, "physical_fit", None)):
            return None
        mib = float(1 << 20)
        page = int(getattr(fit, "page", 64) or 64)
        need = float(fit._haus_need_raw(page)) / mib
        avail = float(getattr(fit, "_avail", 0) or 0) / mib
        free = None
        try:
            tc = sys.modules.get("torch")
            if tc is not None and tc.cuda.is_available():
                free = float(tc.cuda.mem_get_info()[0]) / mib
        except Exception:  # noqa: BLE001 -- no driver read: the avail test alone
            free = None
        ok, why = m.physical_fit(avail, need, free)
        return None if ok else why
    except Exception:  # noqa: BLE001 -- an instrument of the hold: the pass runs as before
        return None


#: qwen-uebertrag-1223 (q12): a pass of more rows than this is never held for a wider room. The hold is there against passes of ONE page (64 rows at 73 - 254 tok/s beside 3 800 - 4 800,
#: 09.11.); a pass that already fits with thousands of rows loses its fixed part, ~0.25 s, and the relocation it would wait for takes seconds and goes on beside it. 512 = the widest
#: prefill graph. Device run 5, 23.12.: 7 168 rows fitted, the chunk fit had priced "2 narrow chunks of 7168 rows" as the faster way, the household priced the rest as 1 113
#: passes of 64 rows ("copy-down-ended: 0 von 191987 ms") and held the pass; the room stood unused, went back at the next event, and the prompt began with two passes of 64 rows: 2 s
HAUS_HOLD_MAX_ROWS = 512


def _hold_alarm(hh: Any, m: Any, kind: str, deadline: float) -> bool:
    """qwen-1223: the bound of a hold in real time. A decode RUN looks at no clock: its grant is capped at the remaining ms over the usual round (``formhp_round_run_sched._haus_grant``) -- beside a swap a
    round took 41 ms, not 16, and 935 ms became 2 364 (start 14, 23.12., 58 rounds). So the hold's event is rung at its deadline by a timer, once, if the hold still stands. True = armed (a
    test's own clock has none)."""
    if getattr(hh, "clock", None) is not time.monotonic:
        return False

    def fire() -> None:
        h = HAUS_HOLD
        if h["active"] and float(h["deadline"]) == float(deadline):
            HAUS_WAIT["alarm"] = HAUS_WAIT.get("alarm", 0) + 1
            m.ring("ack" if str(kind).startswith("ack") else m.span_kind(kind))

    t = threading.Timer(max(0.0, float(deadline) - time.monotonic()), fire)
    t.daemon, t.name = True, "formhp-haus-hold"
    t.start()
    return True


def haus_room_wait(self, width: Optional[int] = None) -> bool:
    """formhp-vramhaus-1108 S2:
    right after ``chunk_fit_width``. When this pass's room grow was refused
    for a PHYSICAL precondition (the record not acked, a map-up running, the victims moving to free partner places -- ``formhp_vram_haus.classify_refusal``)
    and the household says wait (inside the measured refusal -> lend span, the precondition progresses meanwhile), the scheduler holds this prefill back
    -- ``_get_new_batch_prefill_raw`` returns no prefill batch, like ``pf_bundle_hold`` -- and the decode runs meanwhile (a RUN ends at the waiting request's
    free seat). The next iteration asks the grow again. Never waits itself, O(1); False = run the narrow pass as before.
    ``width`` = the rows the pass runs with now (:func:`chunk_fit_width`): above :data:`HAUS_HOLD_MAX_ROWS` it runs, whatever the room was refused for."""
    if HAUS_CHAIN["park"]:
        return False   # formhp-raumopfer-1109 R4: a parked continuation asks nobody (no decide + grow ran this pass)
    fit = getattr(self, "_formhp_chunk_fit", None)
    why = getattr(fit, "haus_refusal", None) if fit is not None else None
    if not why:
        return False
    fit.haus_refusal = None
    if not _haus_wait_on():
        HAUS_HOLD["active"] = False   # Notweg FLLIPER_FORMHP_VRAMHAUS_WAIT=0: the narrow pass runs as before S2
        return False
    hh = _haus_get()
    m = sys.modules.get("flliper.srt.formhp_vram_haus")
    if hh is None or m is None:
        return False
    kind = m.classify_refusal(str(why))
    if kind is None:
        return False
    if width is not None and int(width) > HAUS_HOLD_MAX_ROWS:
        HAUS_WAIT["fits"] = HAUS_WAIT.get("fits", 0) + 1
        HAUS_HOLD["active"] = False
        n = HAUS_WAIT["fits"]
        if n <= 4 or n % 64 == 0:
            logger.info("FORMHP-VRAMHAUS card=0 ev=room_refused kind=%s: the pass runs with the %d rows that fit now, it is not held for a wider room (rest %d rows, n=%d)", kind,
                        int(width), int(getattr(fit, "haus_refusal_rest", 0) or 0), n)
        return False
    chunked = getattr(self, "chunked_req", None) is not None
    if chunked and not (kind == "victims" and chainhold_on()):
        # a chunked request's continuation is never held back by a return: get_next_batch_to_run already freed its req-pool slot for this round's rebuild (every
        # early ``return None`` of _get_new_batch_prefill_raw requires chunked_req is None). The FIRST refusal of a request comes before it is chunked --
        # held there, it starts at the full width and no 64-row continuation exists. (formhp-raumopfer-1109 R4: a continuation refused for the VICTIMS of a room lend
        # is held by parking in place -- below -- when the household's rule says the relocation ends sooner than the narrow passes for the rest)
        HAUS_WAIT["chunked"] += 1
        return False
    _vm = _VICTIMS_RE.search(str(why)) if kind in ("victims", "victims-round") else None
    wait, bound, _reason = hh.room_refused(kind, live_decode(self), rest_rows=int(getattr(fit, "haus_refusal_rest", 0) or 0),
                                           victims=int(_vm.group(1)) if _vm else 0, phys_short=_haus_phys_short(fit, m))
    HAUS_WAIT["held" if wait else "narrow"] += 1
    if chunked:
        HAUS_WAIT["chained_held" if wait else "chained_narrow"] = HAUS_WAIT.get("chained_held" if wait else "chained_narrow", 0) + 1
        HAUS_CHAIN["lines"] += 1
        if HAUS_CHAIN["lines"] <= 8 or HAUS_CHAIN["lines"] % 32 == 0:
            logger.info("FORMHP-VRAMHAUS card=0 ev=room_refused kind=%s chained=1 victims=%s bound_ms=%.0f %s (%s; FLLIPER_FORMHP_ROOMOPFER_CHAINHOLD)", kind,
                        int(_vm.group(1)) if _vm else 0, float(bound or 0.0), "Pass wartet" if wait else "schmaler Pass", str(_reason)[:160])
    if wait:
        ep = hh._wait_ep or {}
        HAUS_HOLD.update(active=True, deadline=float(ep.get("t0", hh.clock())) + float(bound) / 1e3, clock=hh.clock, kind=kind, chained=bool(chunked), t0=float(hh.clock()))
        if chunked:
            HAUS_CHAIN["park"] = True   # this pass: the continuation parks in place (the adder reads it)
        # review Nachtrag W2: NOT a reset here -- a ring between the refused grow (inside chunk_fit_width) and this line would be lost and the hold would sit
        # until its deadline although the event came; the window was opened at the attempt's start (haus_wait_pending), only its matching rings stay
        m.ring_keep_matching(kind)
        _hold_alarm(hh, m, kind, float(HAUS_HOLD["deadline"]))
        if str(kind).startswith("ack"):
            # review A15: the ack wakes the hold at its arrival -- the ack bell's dispatcher (one blocking sem_wait thread, started once) calls
            # formhp_vram_haus.ack_posted at every post; nothing runs per scheduler iteration
            try:
                from flliper.srt.layers.moe import formhp_ack_bell as _ab

                if _ab.ensure_dispatch():
                    _ab.subscribe(m.ack_posted)
            except Exception:  # noqa: BLE001 -- the hold ends at the next acked() or its deadline as before
                pass
    else:
        HAUS_HOLD["active"] = False
    return bool(wait) and not chunked   # a chunked continuation is held by PARKING (HAUS_CHAIN['park']), never by a returned-early pass


_RAP: Dict[str, Any] = {"on": None}


def _return_after_pass_on() -> bool:
    """``FLLIPER_FORMHP_RETURN_AFTER_PASS`` (formhp-return-after-pass-1111, default ON): the whole prefill room goes back after a pass as soon as a decode round runs between two
    passes of the same prompt (``chunked_req`` set) -- no stand across decode rounds. 0 = the chunked early return of before (the room stands across the whole prompt). Read ONCE
    and cached (the tick and the decode gate ask it every round: review of 78a7479e7d); tests reset ``_RAP["on"]``."""
    v = _RAP["on"]
    if v is None:
        try:
            from flliper.srt.environ import envs

            v = bool(envs.FLLIPER_FORMHP_RETURN_AFTER_PASS.get())
        except Exception:  # noqa: BLE001 -- the envs line is carried by the integrator: the variable itself
            v = str(os.environ.get("FLLIPER_FORMHP_RETURN_AFTER_PASS", "1")).strip().lower() not in ("0", "false", "off", "no")
        _RAP["on"] = v
    return v


def _chunked_break(self, ex, _fit, _chain_dec: bool) -> bool:
    """formhp-return-after-pass-1111: does the tick go on to the household although a prompt is chunked? Only with the switch on, a room lent (transient > 0), a decode round since the
    last pass was sized (``_chain_dec``) or the decode gate about to launch one (``_HAUS_EV["force"]``), and NO decided-but-not-run pass (``_fit._pend is None``, ``_launch_rows <= 0``):
    a decided pass keeps its price in front of any give-back (F: ChunkFit.room caps the return to the room ABOVE it) -- review of 78a7479e7d."""
    if getattr(self, "chunked_req", None) is None or not _return_after_pass_on():
        return False
    if int(getattr(ex, "transient", 0) or 0) <= 0 or not (_chain_dec or bool(_HAUS_EV.get("force"))):
        return False
    # formhp-return-after-pass-1111 follow-up (review on 23e57a7d0e): the decode gate runs BEFORE handback_pre_run (scheduler.py :5148 before :5149) and only there is ``_pend`` cleared
    # for a non-extend batch. When the admission decided a pass in this very iteration and a decode batch is built after all, ``_pend`` is still set although that pass will not run
    # -> with the gate's ``force`` (a decode / verify batch about to launch) ``_pend`` counts as cleared, else this one round would run beside the room. ``_launch_rows`` (an extend in
    # flight) still holds the early return.
    pend_open = getattr(_fit, "_pend", None) is not None and not bool(_HAUS_EV.get("force"))
    if pend_open or int(getattr(_fit, "_launch_rows", 0) or 0) > 0:
        return False
    return True


#: formhp-handback-pending-1202 (477): no give-back while a decided pass has not run. Default ON; 0 = the tick of before.
#: Device, three times on 02.12. (Z1E96, Z1E97, Z1E98 00f5a29a90 -- the last with a clean sample, "source=measured
#: 833 MiB at 1344 rows"): a second request (7-10k tokens) waits at the gate of a PF2b episode and is seated with the episode's 47-row tail; no
#: request waits in the queue any more and none is chunked. In this order: "CHUNK-FIT rows=16384 ... need=243 MiB" (the price NET of
#: the kept pass pool), "pass_start consumer=chunk-room need=6354(measured) rows=7104 ... grant room 12587->6912", then the tick -- "pass_end
#: next_admitted=0 ... zurück 12587 MiB grund=kein zugelassener nächster Pass (kein Prefill wartet): alles zurück", "host expert slots give 284
#: MiB (was 12586) for a 0-row chunk ... card free 13116 MiB pays 12302 of 12586 MiB ... general cache left 0 MiB" -- and the forward of 7061
#: rows: "VRAMLEDGER OOM ... tried 28 MiB with 25 MiB free ... open scopes={chunk room lent (held) 284, prefill chunk (FORMHP-CHUNK-FIT need)
#: 243}", "Scheduler hit an exception", every rank down. The give-back kept the pending pass's price in front of it (F, formhp-vramnext-1111) --
#: but that price is net of a pool credit, and the give-back's own empty_cache returned the pool's cached bytes ("free 10356" -> "card free
#: 13116") to the expert rows. "No prefill waits" was wrong: the prefill was in hand.
HANDBACK_PEND_ENV = "FLLIPER_FORMHP_HANDBACK_PENDING_HOLDS"
HANDBACK_PEND: Dict[str, int] = {"held": 0}


def _pending_pass_holds(_fit) -> bool:
    """(477) A decided pass has not run (``ChunkFit.pend_live``: decided, not expired by a decode, not older than the brake) or its extend is in
    flight (``_launch_rows``) -- and the decode gate is not about to launch a decode batch instead (``_HAUS_EV["force"]``: that pass will not run,
    the rule of formhp-return-after-pass-1111). Never raises."""
    try:
        if str(os.environ.get(HANDBACK_PEND_ENV, "1") or "1").strip().lower() in ("0", "false", "no", "off"):
            return False
        if int(getattr(_fit, "_launch_rows", 0) or 0) > 0:
            return True
        if bool(_HAUS_EV.get("force")):
            return False
        live = getattr(_fit, "pend_live", None)
        return bool(live()) if callable(live) else getattr(_fit, "_pend", None) is not None
    except Exception:  # noqa: BLE001 -- the tick of before
        return False


#: nemochonk-1219 (e7): counts of :func:`chain_tick_without_executor` (the boot's evidence line FORMHP-CHAIN)
CHAIN_NOEX: Dict[str, Any] = {"ticks": 0, "open_ticks": 0, "ends": 0, "by_decode": 0, "by_no_prefill": 0, "t_log": 0.0}


def _armed_exchange_driver() -> Any:
    """The armed CascadeSwapDriver of this process (``formhp_swap_cascade._EXCHANGE``, a weak reference), or None."""
    sc = sys.modules.get("flliper.srt.layers.moe.formhp_swap_cascade")
    ref = getattr(sc, "_EXCHANGE", [None])[0] if sc is not None else None
    try:
        return ref() if ref is not None else None
    except Exception:  # noqa: BLE001
        return None


def _lend_pass_need_mib(sched: Any) -> Optional[float]:
    """nemochonk-1221 (k48 (i)): the chunk fit's price (MiB, the fresh bytes beyond the kept pass pool) of the pass the waiting queue makes next -- the
    chunked request's rest and the waiting requests the free seats take (at least one), their uncached rows (``formhp_chunk_fit.uncached_rows``),
    page-rounded, capped at the chunk cap. None = no chunk fit / nothing waiting / no price (the lend then gives every level back). Never raises."""
    return _lend_pass_ask(sched)[0]


def _lend_pass_ask(sched: Any) -> Tuple[Optional[float], int]:
    """:func:`_lend_pass_need_mib` and the rows it is the price of (0 = no price)."""
    try:
        fit = getattr(sched, "_formhp_chunk_fit", None)
        if fit is None:
            return None, 0
        from flliper.srt import formhp_chunk_fit as _cf

        rows = first = 0
        ch = getattr(sched, "chunked_req", None)
        if ch is not None:
            rows = first = max(0, int(_cf.rest_rows(ch)))       # (behind what it holds, as :func:`pass_shape_forecast` has it: ``uncached_rows`` is the forecast of one that waits)
        running = len(getattr(getattr(sched, "running_batch", None), "reqs", None) or [])
        seats = max(1, int(getattr(sched, "max_running_requests", 0) or 0) - running)
        for r in reads_next(sched)[:seats]:
            n = int(_cf.uncached_rows(r))
            rows, first = rows + n, first or n
        if rows <= 0:
            return None, 0
        from flliper.srt import formhp_piece as _piece

        page, cap = max(1, int(fit.page)), int(fit.cap)
        cap = _piece.coming(cap, first, lambda: pass_table_read(sched), _piece.company(sched))      # ds41-1228: the cap this pass will be decided with, not the last one's
        rows = min(cap, -(-rows // page) * page) if cap > 0 else -(-rows // page) * page
        hull = fit.demand_fit()
        need = int(_cf.effective_need_bytes(rows, fit.sample, mib_per_row=fit.demand_mib_per_row, fit=hull))
        return float(fit.run_need(rows, need, first, hull)[0]) / float(1 << 20), int(rows)      # nemochonk-422b-1224: priced at the rows the prompt's even pieces run, where those are dearer
    except Exception:  # noqa: BLE001 -- no price: every level goes back
        return None, 0


def _short(rows: Optional[int], need_mib: Optional[float]) -> Dict[str, Any]:
    """nemochonk-422b-1225 (FORMHP-SHORT-ROOM): ``{"short": what a short pass takes of the card}`` for the lend (``rows`` None = the pass that was decided, ``need_mib`` its hold), {} = its rule
    of before. Never raises."""
    try:
        if rows is None:
            sr = sys.modules.get("flliper.srt.formhp_short_room")      # (the decision notes its pass there: not loaded = none to ask for)
            a = None if sr is None else sr.decided(need_mib)
        else:
            from flliper.srt import formhp_short_room as sr

            a = sr.ask(int(rows), need_mib)
        return {} if a is None else {"short": a}
    except Exception:  # noqa: BLE001 -- the plan line
        return {}


def _last_batch_a_round(self) -> bool:
    """The last batch launched was a round of a decode, in either form (DECODE, or the speculative worker's TARGET_VERIFY); an extend, an idle batch or none: False. Never raises."""
    fm = getattr(getattr(self, "last_batch", None), "forward_mode", None)
    try:
        return fm is not None and (bool(fm.is_decode()) or bool(fm.is_target_verify()))
    except Exception:  # noqa: BLE001 -- an unknown mode: the books decide, as before
        return False


def _pause(self) -> bool:
    """ds41-1229: nobody writes, nobody waits, no prompt is half read and no batch is out. What cannot be read is no pause. Never raises."""
    try:
        batches = [getattr(self, n, None) for n in ("running_batch", "last_batch", "cur_batch")]
        return all(b is None or b.is_empty() for b in batches) and getattr(self, "chunked_req", None) is None and not getattr(self, "waiting_queue", None)
    except Exception:  # noqa: BLE001 -- as in a decode
        return False


def _lend_tick(prefill_waits: bool, sched: Any = None) -> None:
    """nemochonk-1221 (k48 S3/S4, (i)): the lend rows' round tick (formhp_lend_rows.tick) with the price of the pass the queue makes next -- nothing
    without an installed lend. Never raises."""
    lr = sys.modules.get("flliper.srt.formhp_lend_rows")
    if lr is None or lr.installed() is None:
        return
    drv = _armed_exchange_driver()
    if drv is not None:
        if prefill_waits and sched is not None and match_again_on():
            # main-1224 (FORMHP-MATCH-AGAIN): this price is asked in front of the pass's width. A request that has just come has no match yet, one that waited behind another's pass an old one: a follow-up of 240 tokens
            # was priced as its whole conversation, and all lent levels but one went back for it
            head_match_ahead(sched)
            match_again(sched)
        need, rows = _lend_pass_ask(sched) if prefill_waits and sched is not None else (None, 0)
        lr.tick(drv, prefill_waits=bool(prefill_waits), need_mib=need, seats=len(getattr(getattr(sched, "running_batch", None), "reqs", None) or []),
                decoded=sched is not None and not prefill_waits and _last_batch_a_round(sched), pause=sched is not None and not prefill_waits and _pause(sched), **_short(rows, need))


def tables_torn(exc: BaseException) -> bool:
    """Do the cards' tables disagree behind this error (a COMMIT broke off in the middle, a card refused its stamp)? Every step of the exchange lets it through and the server ends by name: whoever goes on computes with
    other experts than the ones he means."""
    return type(exc).__name__ in ("FormhpCommitTorn", "FormhpStampRefused", "FormhpTierMapDivergence")


def _advance(drv: Any) -> None:
    """The exchange's driver goes on by a step while a prompt waits for room. Never raises, but for :func:`tables_torn`."""
    try:
        drv.idle_tick(running=False, safe=True)
    except Exception as exc:  # noqa: BLE001 -- the prompt runs with what it has got
        if tables_torn(exc):
            raise


def lend_give_room(need_mib: float, why: str) -> Optional[float]:
    """nemochonk-422b-1225 (an image was refused beside the 5090's lent rows): lent levels go back until ``need_mib`` MiB stand free beside the plan line, waited for (bounded) -- as in
    front of an extend batch, for a guest that is no prefill (the encode of an image). The caller is on the scheduler thread with no round in flight. -> the driver's free MiB after it, None = no lend.
    Never raises."""
    try:
        lr = sys.modules.get("flliper.srt.formhp_lend_rows")
        lend = lr.installed() if lr is not None else None
        if lend is None:
            return None
        lv0, free0 = int(lend.claimed_levels()), lr.driver_free_mib()
        if lv0 <= 0 or (free0 is not None and free0 >= float(need_mib) + lr.PLAN_LINE_MIB):
            return free0
        drv = _armed_exchange_driver() if lend.lent_levels() > 0 else None

        def _poll() -> None:
            _advance(drv)

        if drv is None:
            lr.before_prefill(None, need_mib=float(need_mib))
        else:
            lr.before_prefill(drv, wait_s=float(os.environ.get("FLLIPER_FORMHP_LEND_ROWS_BACK_WAIT_S", "") or 2.0), poll=_poll, need_mib=float(need_mib))
        free1 = lr.driver_free_mib()
        logger.info("FORMHP-LEND-ROWS GUEST %s asks %.0f MiB: %d -> %d lent levels, driver free %s -> %s MiB", why, float(need_mib), lv0, int(lend.claimed_levels()),
                    "-" if free0 is None else f"{free0:.0f}", "-" if free1 is None else f"{free1:.0f}")
        return free1
    except Exception as exc:  # noqa: BLE001 -- the guest's own check of the card decides
        if tables_torn(exc):
            raise
        logger.warning("FORMHP-LEND-ROWS GUEST %s: the lent levels did not go back (%s: %s)", why, type(exc).__name__, exc)
        return None


def room_for_a_picture(sched: Any, need_bytes: int) -> bool:
    """qwen-1228: the encode of a picture works in VRAM that nobody books (Qwen3.8-Flash-Next: the tower lies in rows of experts, what it calculates in free memory). Until the place of the next seat went to the experts, that
    place had been enough for any picture. So it asks as a prompt's pass does: the VRAM household decides, experts give rows up; the pass of the picture's own prompt comes next, takes the room over and gives it back.
    The caller is on the scheduler thread with no round in flight. -> was room made? Never raises."""
    ask = getattr(getattr(sched, "_formhp_chunk_fit", None), "lend_extern", None)
    if not callable(ask):
        return False
    ex = getattr(sys.modules.get("flliper.srt.formhp_kv_elastic"), "installed", lambda: None)()
    before = int(getattr(ex, "transient", 0) or 0)
    held, note = ask("a picture's encode", int(need_bytes))
    logger.info("FORMHP-VISION-LEASE ROOM for the encode: %.0f MiB asked, the room %.0f -> %.0f MiB (%s)", float(need_bytes) / (1 << 20), before / (1 << 20), float(held) / (1 << 20), note)
    return int(held) > before


def _loaded(module: str, name: str) -> Any:
    """``name()`` of a module of ours if it is loaded, None otherwise."""
    return getattr(sys.modules.get(f"flliper.srt.{module}"), name, lambda: None)()


def experts_give_mib(sched: Any) -> Optional[float]:
    """What the experts of the 5090 can give up at the most beside everybody who is served now, with what of it is lent to somebody else at the moment. Never less than it is. None = nobody here gives rows up, or it cannot be read
    (then named)."""
    got, mib = None, float(1 << 20)
    try:
        ex, lend = _loaded("formhp_kv_elastic", "installed"), _loaded("formhp_lend_rows", "installed")
        if ex is not None and getattr(sched, "_formhp_chunk_fit", None) is not None:
            from flliper.srt import formhp_chunk_fit as _cf

            cap = int(_cf.room_ceiling_bytes(ex))
            got = max(0, cap - int(getattr(ex, "transient", 0) or 0)) / mib if cap > 0 else None      # (0 = the arena cannot say)
        if lend is not None:
            got = (got or 0.0) + int(lend.claimed_levels()) * float(lend.level_bytes) / mib
        return None if got is None else got + float(_loaded("formhp_vram_ledger", "lent_standing_mib") or 0.0)
    except Exception as exc:  # noqa: BLE001 -- whoever asks waits
        logger.warning("FORMHP-VISION-LEASE what the experts can give cannot be read: %s: %s", type(exc).__name__, exc)
        return None


def most_free_mib(sched: Any, free_mib: float) -> Optional[float]:
    """What the 5090 would have free at the most with nobody else on the server and every expert gone that can go; ``free_mib`` = what is free now. Rather more than it will be, never less: for whoever asks whether waiting is of
    any use. None = that cannot be said: nobody here gives rows up, a prompt is half read (what its passes keep between them and what the pipeline holds is in no figure here), or the pages of a seat or of the K/V index
    are being laid (they are missing at the driver, and counted when they stand)."""
    most, mib = experts_give_mib(sched), float(1 << 20)
    if most is None or getattr(sched, "chunked_req", None) is not None:
        return None
    try:
        most += float(free_mib)
        ex, rt = _loaded("formhp_kv_elastic", "installed"), _loaded("formhp_seats", "runtime")
        pages, index = _loaded("formhp_seat_pages", "runtime"), _loaded("formhp_kv_index_vmm", "arena")
        if ex is not None:
            most += int(ex.need_bytes()) / mib                                          # the K/V stage above the smallest, the anchors, the place that is held for a seat
        if getattr(rt, "inflight", None) is not None or getattr(pages, "job", None) is not None or index is not None and index.laying():
            return None
        if rt is not None:
            from flliper.srt.formhp_vram_haus import GRAPHS

            most += float(rt.per_pair_mib.get(0, 0.0)) * int(rt.mapped_pairs) + GRAPHS.mapped_mib()      # the seats, and the recorded rounds of their widths
        if pages is not None:
            most += (pages.bytes_of(len(pages.ids), pages.rows) + pages.ring_on) / mib  # (Mistral Large 5: the seats, and the K/V ring that follows them)
        if index is not None:
            most += index.mapped * index.width * index.layers / mib                     # (the K/V index)
    except Exception as exc:  # noqa: BLE001 -- whoever asks waits
        logger.warning("FORMHP-VISION-LEASE what would be free on an empty server cannot be read: %s: %s", type(exc).__name__, exc)
        return None
    return most


def reads_next(sched: Any) -> List[Any]:
    """Who waits for a prompt's pass. Not a request whose picture waits for room (``pdflip.vision_rank_runner.air_again``), nor who is held up behind it: a room, a seat or a K/V stage for their prompts would be missing to
    everybody who is served, as experts, for as long as that takes."""
    aside, behind = getattr(sched, "_formhp_vision_air_wait", None) or (), getattr(sched, "_formhp_vision_air_behind", None) or ()
    wq = getattr(sched, "waiting_queue", None) or ()
    return list(wq) if not aside and not behind else [r for r in wq if str(getattr(r, "rid", "")) not in aside and str(getattr(r, "rid", "")) not in behind]


def _prompt_waits(sched: Any) -> bool:
    """A prompt is being read, or one comes next. (FORMHP-PLACES: who waits for a place, or for room on the card, does not: the decode beside him keeps its lent rows.)"""
    from flliper.srt import formhp_places as _pl

    return getattr(sched, "chunked_req", None) is not None or bool(reads_next(sched)) and not _pl.nobody_comes(sched)


def _lend_before_prefill() -> None:
    """nemochonk-1221 (k48 S4): right before an extend batch launches, lent levels still mapped are given back (the switch waited for, bounded,
    the driver advanced by its idle step meanwhile -- no round runs here), then unmapped. nemochonk-1222: every extend batch's DECIDED need goes into
    the lend's height window first (formhp_lend_rows.note_extend), also with no level standing. Never raises."""
    lr = sys.modules.get("flliper.srt.formhp_lend_rows")
    if lr is None:
        return
    lend = lr.installed()
    if lend is None:
        return
    need = None
    try:   # k48 (i): the DECIDED need of the pass about to launch (ChunkFit.decide booked it) -- the levels above it go back, the rest stays lent
        from flliper.srt import formhp_chunk_fit as _cf_n
        from flliper.srt import formhp_vram_ledger as _fvl_n

        need = _fvl_n.held_mib(_cf_n.CHUNK_HOLD_NAME)
    except Exception:  # noqa: BLE001 -- no decided need: every level goes back
        need = None
    need = None if need is None else float(need)
    sr = sys.modules.get("flliper.srt.formhp_short_room")
    rest = sr.take_rest() if sr is not None else None       # (FORMHP-SHORT-REST: no decision, so no hold; what the pass takes at the most is known)
    if need is None and rest is not None:
        need = rest[1]
        short = _short(rest[0], need)
    else:
        short = _short(None, need)
    _note = getattr(lr, "note_extend", None)
    if callable(_note):
        _note(need, **short)
    # nemochonk-422b-1224: what counts is what is on the card OR ON ITS WAY there, not what is switched on. nacht42: no level switched on yet, the page thread with an order for 17
    # -- nobody stopped it, it backed 4.8 GiB beside a 4 096-row pass booked at 3.9: OOM (nacht41 the same, slowed to 7 levels by 259 cache returns)
    _claimed = getattr(lend, "claimed_levels", None)
    drv = _armed_exchange_driver() if lend.lent_levels() > 0 else None
    if drv is None and callable(_claimed) and int(_claimed() or 0) > 0:
        lr.before_prefill(None, need_mib=need, **short)          # no switch to wait for: the page thread stops at what the pass leaves, the levels above go back
        return
    if drv is None:
        _off = getattr(lr, "pass_net_off", None)
        if callable(_off):
            _off()   # nemochonk-1222: the pass launches -- no give-back runs for it, its chunk stands beside what is lent in the books
        return

    def _poll() -> None:
        _advance(drv)

    lr.before_prefill(drv, wait_s=float(os.environ.get("FLLIPER_FORMHP_LEND_ROWS_BACK_WAIT_S", "") or 2.0), poll=_poll, need_mib=need, **short)


def _partner_lend_tick(prompt_waits: bool, sched: Any) -> None:
    """nemochonk-422b-1225 (FORMHP-PARTNER-LEND): the partner cards' lent rows go home as soon as a prompt waits that streams much, and are filled again when it is read. One that waits for a seat (every one
    is decoding) is no reason: it is read when an answer has ended. Never raises."""
    pl = sys.modules.get("flliper.srt.formhp_partner_lend")
    if pl is None or pl.installed() is None:
        return
    if prompt_waits and getattr(sched, "chunked_req", None) is None:
        seats = int(getattr(sched, "max_running_requests", 0) or 0)
        prompt_waits = seats <= 0 or len(getattr(getattr(sched, "running_batch", None), "reqs", None) or ()) < seats

    def rows() -> int:
        if match_again_on():
            head_match_ahead(sched)      # (a request that has just come: without its match the whole conversation counts; nothing where the 5090's lend asked a moment ago)
            match_again(sched)
        return _lend_pass_ask(sched)[1]

    pl.tick(bool(prompt_waits), rows, _last_batch_a_round(sched))


def _partner_lend_before_prefill(batch: Any) -> None:
    """nemochonk-422b-1225 (FORMHP-PARTNER-LEND): behind the 5090's give-back, in front of the pass: the partners' lent rows are the cards' own, or the pass runs with their small rings. Never raises."""
    pl = sys.modules.get("flliper.srt.formhp_partner_lend")
    if pl is None or pl.installed() is None:
        return

    def poll() -> None:
        _advance(getattr(pl.installed(), "drv", None))

    pl.before_prefill(max(0, int(getattr(batch, "extend_num_tokens", 0) or 0)), poll)


def chain_tick_without_executor(self) -> bool:
    """nemochonk-1219 (e7): the scheduler's PREFILL-CHAIN facts of a round tick on a boot WITHOUT the K/V-elastic executor (no KV ladder:
    ``formhp_kv_elastic.installed()`` is None) -- "a prefill waits" (the swap staging's booked room, formhp-stagedyn-1106) and the END OF THE
    PREFILL CHAIN (no prefill waits any more, or a decode round ran: ``formhp_chunk_fit.note_prefill_chain``). :func:`handback_tick` computed
    both, but only behind its executor guard: the chain is OPENED by the sizing of every prefill pass (:func:`chunk_fit_width`, with or
    without an executor) and was never closed again on such a boot. Everything that asks "is a prefill chain open" then read "yes" from the
    first prefill of the boot on -- the buffer swap switches nothing while a chain is open (experts are re-placed in the
    decode, not in the prefill). Mistral Large 5, device 19.12.2026 (form file + FORMHP-BUFSWAP ON, tree 66b36bf658):
    ``FORMHP-BUFSWAP ticks=2544 plans=0 groups=0 ... switched_moves=0 ... prefill_skips=2544`` -- every tick of every phase a prefill skip,
    ``FORMHP-SWAP-SUMMARY ... jobs=0``; the Qwen operation (executor installed, the decode RUN's rounds counted) on 18.12.: 135 427 moves.
    The facts are the scheduler's own: two attribute reads, ``last_batch`` ("a decode round ran" -- a Python / engine decode round leaves a
    decode ``last_batch``; a decode RUN its round count, :func:`_run_rounds`), no device call. A decode or verify pass is no prefill: the
    chain ends at the first tick after one. -> True when the chain ended at this tick. Never raises."""
    try:
        _pfw = _prompt_waits(self)
        _fit_note_pf_waiting(_pfw)
        _lend_tick(_pfw, self)   # nemochonk-1221 (k48 S3/S4, (i)): grow the lent rows in a decode, give back what the waiting prefill's pass needs
        _partner_lend_tick(_pfw, self)
        from flliper.srt import formhp_chunk_fit as _cfx

        _rr = _run_rounds(self)
        _dec = _last_batch_decoded(self)
        if not _dec and _rr is not None:
            _dec = _cfx.decode_ran_in_chain(_rr)
        _c = CHAIN_NOEX
        _c["ticks"] += 1
        _was = bool(_cfx.prefill_chain_open())
        if _was:
            _c["open_ticks"] += 1
        ended = bool(_cfx.note_prefill_chain(_pfw, _dec, _rr))
        if ended:
            _c["ends"] += 1
            _c["by_decode" if _dec else "by_no_prefill"] += 1
            _now = time.monotonic()
            if _c["ends"] == 1 or _now - _c["t_log"] >= 60.0:   # the first end of the boot, then at most one line a minute
                _c["t_log"] = _now
                logger.info("FORMHP-CHAIN no-executor tick: prefill chains ended %d (a decode round ran %d, no prefill waits %d) in %d ticks, "
                            "%d of them with the chain open (no K/V-elastic executor on this boot: the scheduler's tick ends the chain "
                            "itself; the buffer swap / the placer switch only while no chain is open)", _c["ends"], _c["by_decode"],
                            _c["by_no_prefill"], _c["ticks"], _c["open_ticks"])
        return ended
    except Exception:  # noqa: BLE001 -- the chain then ends at the next tick
        return False


def handback_tick(self, ex) -> Optional[str]:
    """formhp-handback-1027: the chunk room's give-back at the scheduler's round tick (the body ``round_tick`` ran inline).
    Returns what it did ('give-back' / 'held: ...' / None when there is nothing lent) -- for the tests and the reader."""
    _fit = getattr(self, "_formhp_chunk_fit", None)
    if _fit is None:
        return None
    if ex is None:
        chain_tick_without_executor(self)   # nemochonk-1219 (e7): no room to give back, but the scheduler's chain facts are not the executor's
        return None
    try:  # formhp-handback-gate-1107: ticks that reached the give-back (the gate's own start event asks whether one ran since its last look)
        ex._hb_ticks = int(getattr(ex, "_hb_ticks", 0) or 0) + 1
    except Exception:  # noqa: BLE001 -- a stand-in executor without the slot
        pass
    # formhp-stagedyn-1106: the scheduler's fact for the swap staging's dynamic booked room -- a prefill waits (queue / chunked request).
    # Two attribute reads, no device call (design rules §3c).
    _pfw = _prompt_waits(self)
    _fit_note_pf_waiting(_pfw)
    _seats = sys.modules.get("flliper.srt.formhp_seats")
    if _seats is not None and _seats.place_due():
        _seats.place_look(self, ex)                       # qwen-1224: does the next seat pair find its place behind this prompt?
    _ldrv = getattr(ex, "lendack_drv", None)
    # formhp-peerrtt-1108: "a decode round ran" also when the Form B RUN consumed rounds since the chain opened (its end leaves last_batch None);
    # 230v7t: bs6 with a waiting queue kept the chain open 7 min beside the decode (lend victims / refill held, peer_wait bs6 +4.7 ms per round)
    _rr = _run_rounds(self)
    _dec = _last_batch_decoded(self)
    if not _dec and _rr is not None:
        try:
            from flliper.srt import formhp_chunk_fit as _cfd

            _dec = _cfd.decode_ran_in_chain(_rr)
        except Exception:  # noqa: BLE001 -- as before (last_batch only)
            pass
    # formhp-decodeidle-1108: the chain's own fact, kept apart -- ``_dec`` is reused below for decode_waits (a different question)
    _chain_dec = bool(_dec)
    if _ldrv is not None and float(getattr(_ldrv, "room_wanted", 0.0) or 0.0) > 0.0 and (not _pfw or _dec):
        # formhp-lendack-1108 review A1: the prefill chain ended (no prefill waits, or a decode round ran) -- a refused room's hold on the
        # cascade ends at this event, never reaching into the decode (the 8-s bound is only the net). One float compare while nothing holds.
        from flliper.srt import formhp_lendack as _lendack

        _lendack.chain_end(_ldrv)
    try:  # formhp-ringback6-1108: the prefill chain's end (no prefill waits, or a decode round ran -- lendack's chain_end) is the event of the lend victims' return
        from flliper.srt import formhp_chunk_fit as _cfc

        _cfc.note_prefill_chain(_pfw, _dec, _rr)
    except Exception:  # noqa: BLE001 -- the return then waits for the next tick
        pass
    if _side_pause("handback"):
        # formhp-pdconc-1b-1029: the room is the side chunk's while its forward runs on thread B (after the read's LAST chunk
        # chunked_req is already None -- the give-back would take the rows that forward reads); it goes back after the read
        return "held: side read live"
    _cbreak = _chunked_break(self, ex, _fit, _chain_dec)
    if _cbreak:
        RETURN_AFTER_PASS["chunked_break"] += 1   # counted per tick that goes on to the household instead of the chunked early return
    if getattr(self, "chunked_req", None) is not None and not _cbreak:
        # formhp-return-after-pass-1111
        # (boot 034501: 5456 MiB held 112 s, 8378 MiB 173 s, 10472 MiB 178 s -- a long prompt prefills in chunks, ``chunked_req`` stayed
        # set across the whole prompt, so this early return skipped the household's tick for every decode round between the chunks and the room stood across them): when a
        # decode round ran since the last pass was sized (``_chain_dec``) or the decode gate is about to launch one (``_HAUS_EV["force"]``) the tick goes on to the household -- prefill and decode are serial, the room goes back whole, the
        # next chunk's pass_start lends it again by EVENT. Pure prefill with no decode round between two chunks keeps the early return (nothing to give back FOR).
        # formhp-hbtail-1028 (formb129: FORMHP-ROOM-HANDBACK ms=7752 lent_rows=0 fill_wall_ms=706 -- the fill had
        # landed, but a short prompt then prefilled in 64-row chunks and this early return skipped every check, no
        # "still open" line either; the same behind a 75k prompt's 128-row chunks): no give-back while a
        # request is chunked (the room is the chunk's), but an open hand-back is CHECKED every tick -- it closes the tick its
        # last fill landed and asks for its refill there (FLLIPER_FORMHP_HANDBACK_TICK_CHECK)
        if getattr(ex, "_handback", None) is not None and _tick_check_on():
            try:
                ex.handback_check()
            except Exception as _e:  # noqa: BLE001 -- named once per boot, then counted; the next round retries
                global _CHUNKED_CHECK_FAILS
                _CHUNKED_CHECK_FAILS += 1
                if _CHUNKED_CHECK_FAILS == 1:
                    logger.warning("FORMHP-ROOM-HANDBACK check during a chunked prefill failed: %s: %s (named once per boot; "
                                   "further failures only counted: formhp_scheduler_hooks.chunked_check_fails())",
                                   type(_e).__name__, _e)
        return None
    if int(getattr(ex, "transient", 0) or 0) > 0 and _pending_pass_holds(_fit):
        # (477) a prefill is in hand: decided, seated, not run. Its room and the cached bytes its price counts on stay until it ran; the tick
        # behind its forward gives back ("prefill-done"), as for every pass.
        HANDBACK_PEND["held"] = int(HANDBACK_PEND["held"]) + 1
        if int(HANDBACK_PEND["held"]) == 1:
            logger.info("FORMHP-ROOM-HANDBACK held: a decided pass (%s rows) has not run -- no give-back in front of it although no request waits in the "
                        "queue (said once a boot, counted: formhp_scheduler_hooks.HANDBACK_PEND; %s=0 = the tick of before; formhp-handback-pending-1202)",
                        getattr(_fit, "_pend", "?"), HANDBACK_PEND_ENV)
        return "held: a decided pass has not run"
    did = None
    # formhp-s3b-1105 (FORMHP-HANDBACK-FOREIGN-LAZY, design rules §3c): the allocator reading of review 40 (``note_foreign_begin`` =
    # ``memory_stats_as_nested_dict`` -- the whole nested stats dict built per call) ran in EVERY round tick, but only the give-back
    # branch below consumes it (``note_foreign_work``); it is now taken right before the give-back's kicks, so the round pays it only
    # when a room actually goes back. What it brackets is unchanged in substance: the two host-only verdicts it skipped
    # (long_prefill_waiting / decode_waits) allocate nothing on the card. Switch FLLIPER_FORMHP_HANDBACK_FOREIGN_LAZY (default on; 0 =
    # the reading every tick as before).
    _vpw0 = None
    _readings = 0
    try:
        from flliper.srt.model_executor import vram_peak_window as _vpw0

        if not _foreign_lazy_on():
            _vpw0.note_foreign_begin()
            _readings = 1
    except Exception:  # noqa: BLE001
        pass
    try:
        if int(getattr(ex, "transient", 0) or 0) <= 0 and _longrest_holds():
            # review P-F1: an episode whose room was emptied elsewhere ends here once no long request waits (room() is not called at transient 0)
            if not long_prefill_waiting(self, tick=True):
                from flliper.srt import formhp_chunk_fit as _cf_o

                _cf_o.longrest_end_orphan("room emptied, no long request waits")
        _hh = _haus_get() if int(getattr(ex, "transient", 0) or 0) > 0 else None
        if _hh is not None:
            # formhp-vramhaus-1108 PASS END: the household decides. The room STANDS only for an admitted next pass
            # -- a prefill waits that the gate admits and a seat takes (``long_prefill_waiting(min_rows=1)``, any size), the chain is open (no decode
            # round since it opened) -- and only until the next scheduler event (that pass's room() re-sizes it; a tick without a pass gives it back).
            # A decode batch built while it stands gives it back at the gate (``_handback_gate_body``, decode break). No price, no seed, no clock:
            # Paket-S hold, Pass-Hold, linger and the LONGREST / CHAINHOLD predictions are bypassed.
            _room_mib = int(getattr(ex, "transient", 0) or 0) / float(1 << 20)
            # formhp-vramhaus-1108 EPISODE (230v7x2: every pass_end gave the room back
            #  with #queue-req 1-3 and 190k-300k pending tokens -- then room=back jobs
            # (752 + 490 moves) and a re-lend that waited for job 237 (9627 ms) behind 64-row passes): while a prefill waits (queue or a chunked request)
            # the episode is open; the room stands across decode rounds and refusing gates, the decode runs beside it (7w's LONGREST kept it so)
            # formhp-vramboss-s4-1109 S4b: the hook only gathers the facts; the Hauptverteiler's ``tick`` holds the episode rule (episode open while a
            # prefill waits and the decode's KV was not blocked by the room; decode batch -> decode_break, else pass_end; §9 E1 kv break counted there)
            _kvb = _kv_blocked_by_room(ex)
            _force = bool(_HAUS_EV.get("force"))
            _nxt = 0 if _force else (long_prefill_waiting(self, tick=True, min_rows=1) if (_pfw and not _chain_dec) else 0)
            _hwhy = "" if _force else (f"{_nxt} Anfrage(n), die der nächste Pass nimmt" if _nxt else "eine Decode-Runde lief in der Kette" if _chain_dec
                                       else "kein Prefill wartet" if not _pfw else "Gate/Sitz nehmen keinen wartenden Prefill")
            from flliper.srt.formhp_vram_haus import TickFacts as _TickFacts   # the household is loaded (``_hh`` is its account)

            _hr = _hh.tick(_TickFacts(room_mib=_room_mib, prefill_waits=bool(_pfw), chain_decoded=bool(_chain_dec), next_admitted=int(_nxt),
                                      kv_blocked=bool(_kvb), decode_batch=_force, event=int(_HAUS_EV["n"]), why=_hwhy))
            if _hr.stand and float(getattr(_hr, "give_mib", 0.0) or 0.0) > 0:
                # formhp-vramboss-1109 F3: the episode stands, only the surplus above the last grant goes back (trim to the bytes it keeps)
                _keep = max(0, int((_room_mib - float(_hr.give_mib)) * (1 << 20)))
                _fit.room(_fit.cap, 0, decode_live=decode_waits(self), long_queued=bool(_nxt), haus_keep_bytes=_keep)
                _after_room(self, _fit)
                did = f"trim: vramhaus: episode stands, surplus {float(_hr.give_mib):.0f} MiB back ({_hr.reason})"
            elif _hr.stand:
                did = (f"held: vramhaus: next pass admitted ({_nxt} request(s)), stands until the next event" if _nxt
                       else f"held: vramhaus: prefill episode open ({_hr.reason})")
            else:
                if _foreign_lazy_on():
                    try:  # roundforeign review 40: allocator reading before the give-back's kicks (formhp-s3b-1105: only here)
                        _vpw0.note_foreign_begin()
                        _readings = 1
                    except Exception:  # noqa: BLE001
                        pass
                _chainhold_close(False)
                if hasattr(ex, "handback_start"):
                    ex.handback_start("prefill-done")
                    ex.handback_mark_end()
                _fit.room(_fit.cap, 0, decode_live=decode_waits(self), long_queued=bool(_nxt))
                _after_room(self, _fit)
                did = "give-back"
                try:  # formhp-roundforeign-1102: the hand-back's fills move bytes inside the open round window
                    _vpw0.note_foreign_work()
                except Exception:  # noqa: BLE001 -- an instrument never breaks the give-back
                    pass
        elif int(getattr(ex, "transient", 0) or 0) <= 0:
            # formhp-vramboss-s4d-1109 P2c (review): no 5090 room, but a peer room may still stand (it landed after the 5090's own return, or the episode ended while it was going out):
            # with no prefill waiting it goes back / aborts at this tick (an event of the existing hook; the Hauptverteiler's ``tick`` only runs while the 5090 holds a room)
            try:
                from flliper.srt import formhp_vram_haus as _vhi

                if _vhi.BOSS._peer_room:
                    _vhi.BOSS.peer_rooms_idle(bool(_pfw))
            except Exception:  # noqa: BLE001 -- the next tick asks again
                pass
        elif int(getattr(ex, "transient", 0) or 0) > 0:
            _long = long_prefill_waiting(self, tick=True)
            _dec = decode_waits(self)
            # formhp-paket-p-1104: a standing long-rest room stays between the queued long requests although the deadline's decode turn ran on it
            # (the decode's cold share is the episode's measured price); it goes back once no long request waits (prefill-done)
            _p_hold = bool(_long) and _longrest_holds()
            # formhp-decodeidle-1108 CHAIN HOLD: the prefill chain is open (a prefill waits, no decode round since the chain opened -- the
            # peerrtt-1108 predicate) and the next pass prefills a request the gate admits and a seat takes (any size): the room stays for it.
            # 230v7t READY+5..+25: 34 of 265 room lends came right after a prefill-done give-back with NO decode round between (230v7s 32/295):
            # the give-back's return (~300 ms copies) and the next pass's grow (~60-190 ms on the scheduler thread) for nothing; the
            # re-lend was refused (map-up of the return still running) and the next request prefilled in 64-row chunks. Prefill-first: no decode
            # round runs on the lent slots while the chain is open; the first RUN round ends the chain, the next tick gives the room back.
            # Only while NO decode waits right after (``decode_waits`` False): with a request that decodes next the pinned rule of formhp-handback-1027
            # (formb99: "a short queued request never holds the room" -- the return runs before that decode, not after the next pass) stands.
            _c_hold = 0
            if not _long and _pfw and not _chain_dec and not _dec and _chainhold_on():
                _c_hold = long_prefill_waiting(self, tick=True, min_rows=1)
            if _c_hold:
                _chainhold_note(_c_hold)
                did = f"held: prefill chain open, {_c_hold} request(s) the next pass prefills"
            elif not _long or (_dec and _last_batch_decoded(self) and not _p_hold):
                if _foreign_lazy_on():
                    try:  # roundforeign review 40: allocator reading before the give-back's kicks (formhp-s3b-1105: only here)
                        _vpw0.note_foreign_begin()
                        _readings = 1
                    except Exception:  # noqa: BLE001
                        pass
                _chainhold_close(False)  # formhp-decodeidle-1108: a held episode ends with this give-back
                if hasattr(ex, "handback_start"):
                    ex.handback_start("prefill-done")
                    ex.handback_mark_end()
                _fit.room(_fit.cap, 0, decode_live=_dec, long_queued=bool(_long))
                _after_room(self, _fit)
                did = "give-back"
                try:  # formhp-roundforeign-1102: the hand-back's fills move bytes inside the open round window
                    _vpw0.note_foreign_work()
                except Exception:  # noqa: BLE001 -- an instrument never breaks the give-back
                    pass
            else:
                did = f"held: {_long} long prefill(s) waiting, the next pass prefills"
        if getattr(ex, "_handback", None) is not None:
            ex.handback_check()  # a fill that waited a tick (busy channel) closes the hand-back here
        elif getattr(ex, "_owed_tail", None) is not None and callable(getattr(ex, "owed_tail_check", None)):
            ex.owed_tail_check()  # formhp-handback-owedledger-1107: the owed rest's repay closes its OWED-TAIL record here
    except Exception as _e:  # noqa: BLE001 -- named, the next round retries
        logger.warning("FORMHP-CHUNK-ROOM give-back after the prefill failed: %s: %s", type(_e).__name__, _e)
    _foreign_lazy_effect(_readings)
    return did


_PRE_RUN_FAILS = 0
_GATE_FAILS = 0

#: formhp-outofrun-1108: where the hand-back records CLOSE (every lent row back): at the prefill end's safe points outside a RUN (``handback_gate`` before the
#: decode batch / ``handback_pre_run`` before a forward) or at an in-RUN pause (``handback_serve`` from formhp_round_run_sched). Read by the FORMHP-CXXRUN sched line.
OUTOFRUN: Dict[str, int] = {"handback_at_prefill_end_n": 0, "handback_closed_in_run_n": 0}


def _hb_open() -> Any:
    """The open hand-back record (identity) or None. Two lookups."""
    m = sys.modules.get("flliper.srt.formhp_kv_elastic")
    ex = m.installed() if m is not None else None
    return None if ex is None else ex.__dict__.get("_handback")


def _note_closed_out_of_run(hb0: Any) -> None:
    if hb0 is not None and _hb_open() is not hb0:
        OUTOFRUN["handback_at_prefill_end_n"] += 1


def gate_fails() -> int:
    """formhp-handback-gate-1107: failures of ``handback_gate`` (named once per boot, then only counted)."""
    return _GATE_FAILS


_SERVE_FAILS = 0


def serve_fails() -> int:
    """formhp-handback-gate-1107: failures of ``handback_serve`` (named once per boot, then only counted)."""
    return _SERVE_FAILS


def handback_serve(self) -> Optional[str]:
    """formhp-handback-gate-1107 / T1 (plan-5k-alle-bs-1107 T1): the return's ready steps, served at the C++ RUN's round-boundary PAUSE
    (``formhp_round_run_sched.loop_step`` asks the engine for it when a thread flagged a step: the map thread's end, the fill thread's copy end,
    the side empty_cache's result -- ``HostKvElastic.request_safe_point``). One non-blocking pass: room()'s second phase, the map-up's commit,
    the fill's land, the check -- on the scheduler thread, engine paused (the swap commit's boundary), then the RUN goes on. Boot
    _1107_065248: these steps waited 10 s / 9 s / 12 s for the RUN's end. Returns what it served (None = nothing ready)."""
    try:
        if getattr(self, "_formhp_kvelastic_broken", None):
            return None
        m = sys.modules.get("flliper.srt.formhp_kv_elastic")
        ex = m.installed() if m is not None else None
        if ex is None:
            return None
        ex._sp_wanted = None  # asked once (the readiness is derived from the state, so nothing is lost by clearing it)
        if not getattr(ex, "serve_open", ex.return_open)() and ex.__dict__.get("_mapup") is None and getattr(ex, "_fill_job", None) is None:   # formhp-alias-busy-1112: an owed rest waiting on the alias is served too
            return None  # nothing of a return to serve (and no side-pause count for it)
        if _side_pause("handback_serve"):
            return None  # a side read live: the loop asks no pause beside it (formhp_round_run_sched._handback_wanted); after the read it serves
        _hb0 = ex.__dict__.get("_handback")
        _r = ex.handback_serve(room_step=lambda: handback_tick(self, ex))
        if _hb0 is not None and ex.__dict__.get("_handback") is not _hb0:
            OUTOFRUN["handback_closed_in_run_n"] += 1
        return _r
    except Exception as _e:  # noqa: BLE001 -- the next safe point / the tick serves it as before; named once per boot, then counted
        global _SERVE_FAILS
        _SERVE_FAILS += 1
        if _SERVE_FAILS == 1:
            logger.warning("FORMHP-ROOM-HANDBACK boundary serve failed: %s: %s (named once per boot; further failures only counted: "
                           "formhp_scheduler_hooks.serve_fails(); the next safe point / the tick serves it)", type(_e).__name__, _e)
        return None


def handback_gate(self, batch: Any) -> Optional[str]:
    """formhp-handback-gate-1107 THE DECODE WAITS FOR THE RETURN: ``Scheduler.event_loop_overlap`` / ``event_loop_normal`` call this at the same
    safe point as ``handback_pre_run`` (batch built, nothing launched; prefill-first has paused the decode anyway), right before it. A decode / verify
    batch (not an extend, not an empty one) with a hand-back open waits here while the executor drives the return to its end
    (``HostKvElastic.handback_gate``: side empty_cache result -> room()'s second phase -> map-up commit -> fill copy -> land, each served the moment
    its thread / event is done) -- the decode then runs at full speed on warm experts instead of 31 s of cold lookups (boot _1107_065248:
    give-back 10 s, commit 9 s, land 12 s, each behind a 64-round RUN). Start event: a prefill ended (nothing lent is chunked any
    more) and no round tick has run the give-back since the last look -> the give-back starts HERE, now. Paused beside a side read; a failure is
    named once and counted (the tick path goes on). Returns what it did (None = nothing to do).

    formhp-handback-nowait-1107 kept the
    MEASUREMENT: ``HostKvElastic.handback_gate`` still computes the price every round (it bounds the map-up's wait and rides the line).
    formhp-verein-1111 B2:
    the price VERDICT no longer frees the decode early. The gate drives the return through its close, delivers the close's surplus and
    drives the ceiling map-up / fill of the Befüllung to quiet (bounded by the brake, ``gate_backfill_ms``), THEN lets the batch launch -- serial, warm, full speed."""
    try:
        _hb0 = _hb_open()
        _r = _handback_gate_body(self, batch)
        _np_prepare()   # formhp-handbacknopause-1108: the round-head post's sinks (graph capture once), outside any RUN, the give-back may have started above
        _note_closed_out_of_run(_hb0)
        return _r
    except Exception as _e:  # noqa: BLE001 -- the tick path serves the return as before; named once per boot, then counted
        global _GATE_FAILS
        _GATE_FAILS += 1
        if _GATE_FAILS == 1:
            logger.warning("FORMHP-ROOM-HANDBACK GATE failed: %s: %s (named once per boot; further failures only counted: "
                           "formhp_scheduler_hooks.gate_fails(); the tick path serves the return)", type(_e).__name__, _e)
        return None


def _np_prepare() -> None:
    """formhp-handbacknopause-1108: with a hand-back open, the round-head post's sinks exist before the decode RUN starts (built once, outside any RUN; a moved
    table rebuilds). Cheap when built: pointer compares."""
    try:
        m = sys.modules.get("flliper.srt.formhp_kv_elastic")
        ex = m.installed() if m is not None else None
        if ex is None or (getattr(ex, "_handback", None) is None and getattr(ex, "_owed_tail", None) is None):
            return
        from flliper.srt import formhp_handback_nopause as _hbnp

        if _hbnp.on():
            _hbnp.prepare(ex)
    except Exception:  # noqa: BLE001 -- prepare names its own failure; the pause way stays
        pass


def gate_would_wait(self, batch: Any) -> bool:
    """formhp-handback-gate-1107 (review A5a): the gate is about to hold this decode / verify batch (an open hand-back that has not had its gate yet).
    The overlap loop processes the previous batch's result BEFORE the gate waits, so the finished request's first token (TTFT) does not wait for
    the return. Pure reads; never raises."""
    try:
        if getattr(self, "_formhp_kvelastic_broken", None) or not batch or _long_forward(batch) or getattr(self, "chunked_req", None) is not None:
            return False
        m = sys.modules.get("flliper.srt.formhp_kv_elastic")
        ex = m.installed() if m is not None else None
        if ex is None or not m.handback_gate_on():
            return False
        hb = getattr(ex, "_handback", None)
        return hb is not None and hb.get("gate_t0") is None
    except Exception:  # noqa: BLE001
        return False


#: formhp-leadops-fix-1108: requests a pre-launch result processing finished inside an already built decode batch (dropped before the launch)
PRELAUNCH_FINISHED: Dict[str, int] = {"events": 0, "rows": 0, "emptied": 0}


def drop_finished_before_launch(self, batch: Any, where: str) -> Any:
    """formhp-leadops-fix-1108 (230v7u, TypeError in DfRun.lead_ops ``int(req.req_pool_idx)``): ``get_next_batch_to_run`` builds the decode batch
    while the previous batch's result is still queued (overlap): ``update_running_batch`` filters the finished requests and ``prepare_for_decode`` reserves
    this round's KV for every row. The overlap loop may then process that previous result BEFORE the launch (``where``: the handback gate's review A5a, or
    ``is_disable_overlap_for_batch``). A request it finishes there -- 230v7u: rid 521feb.., aborted (#801) while its 221-row prefill was in flight, its result
    landed in the A5a pop -- is released (KV incl. the reservation, ``req_pool_idx = None``) but still a row of the batch about to launch: the Form B RUN
    offer read ``req_pool_idx`` of it (crash), a Python round would write into freed rows. Here the batch drops it exactly as the next
    ``update_running_batch`` would (``filter_batch``) and, for a speculative batch, the per-row decode preparation is redone for the kept rows (no allocation:
    every kept row's reservation stands; it restores ``seq_lens_sum`` / the draft input's lengths after the filter). Returns the batch, or None when no row
    is left (nothing launches; the running batch is the same object and empty, too). Only a SPECULATIVE DECODE batch is touched (the non-speculative
    ``prepare_for_decode`` gave each row an ``out_cache_loc`` the filter drops -- that path keeps upstream's behaviour). Every rank processes the same
    result, so every rank drops the same rows (R11). Counted in ``PRELAUNCH_FINISHED``, a line per event for the first 16, then every 64th."""
    if batch is None:
        return batch
    try:
        reqs = getattr(batch, "reqs", None) or ()
        if not reqs or not batch.forward_mode.is_decode() or batch.spec_algorithm.is_none():
            return batch
        gone = [r for r in reqs if r.finished() or getattr(r, "req_pool_idx", None) is None]
    except Exception:  # noqa: BLE001 -- unreadable: the batch launches as before (the RUN offer names a released row itself)
        return batch
    if not gone:
        return batch
    n0 = len(reqs)
    unfinished = [r for r in gone if not r.finished()]
    if unfinished:
        # a row released without a finish: no filter rule covers it -- named, the batch stays (the RUN offer refuses it by name: row_released)
        logger.error("FORMHP-PRELAUNCH-FINISHED DEFECT where=%s rows=%d released but not finished: rids=%s (req_pool_idx None; the batch is NOT filtered, "
                     "the RUN offer refuses it: row_released)", where, len(unfinished), [str(getattr(r, "rid", "?"))[:12] for r in unfinished[:4]])
        return batch
    batch.filter_batch()
    PRELAUNCH_FINISHED["events"] += 1
    PRELAUNCH_FINISHED["rows"] += len(gone)
    left = len(getattr(batch, "reqs", None) or ())
    if left == 0:
        PRELAUNCH_FINISHED["emptied"] += 1
        try:
            batch.batch_is_full = False
        except Exception:  # noqa: BLE001
            pass
    else:
        batch.batch_is_full = False
        batch.prepare_for_decode()   # spec: idempotent per kept row (nxt = max(kv_allocated_len, ...) = kv_allocated_len), no allocation
    ev = PRELAUNCH_FINISHED["events"]
    if ev <= 16 or ev % 64 == 0:
        logger.info("FORMHP-PRELAUNCH-FINISHED where=%s dropped=%d rows=%d->%d rids=%s reasons=%s events=%d rows_total=%d emptied=%d (formhp-leadops-fix-1108: "
                    "the result processed between the batch build and the launch finished these rows; they leave the batch before the launch as "
                    "update_running_batch would drop them next pass)", where, len(gone), n0, left,
                    [str(getattr(r, "rid", "?"))[:12] for r in gone[:4]],
                    [type(getattr(r, "finished_reason", None)).__name__ for r in gone[:4]], ev, PRELAUNCH_FINISHED["rows"], PRELAUNCH_FINISHED["emptied"])
    return batch if left else None


def _handback_gate_body(self, batch: Any) -> Optional[str]:
    if getattr(self, "_formhp_kvelastic_broken", None):
        return None
    m = sys.modules.get("flliper.srt.formhp_kv_elastic")
    ex = m.installed() if m is not None else None
    if ex is None:
        return None
    # the household is asked only while a room is lent or a return is open (attribute reads first: no new work at a plain decode batch)
    # formhp-return-after-pass-1111: a chunked prompt no longer keeps the decode launch away from the household -- the decode batch about to launch is the break after the pass
    _hh = (_haus_get() if (batch and not _long_forward(batch) and (getattr(self, "chunked_req", None) is None or _return_after_pass_on())
                           and (int(getattr(ex, "transient", 0) or 0) > 0 or getattr(ex, "_handback", None) is not None)) else None)
    if _hh is None:
        return _handback_gate_rest(self, batch, m, ex, None)
    # review-vramhaus-s1-1108 B2: a decode / verify batch is about to launch -- EVERY handback_tick this gate runs (the decode break below AND the old
    # gate's room_step / start event) is a decode break. Before: with a return still open the old gate's room_step re-ran pass_end, which saw the admitted
    # prefill (not the launching decode) and let the room stand again -- room() never drove the return, and the gate could wait up to handback_gate_ms
    # for a step nobody ran (the decode stood because of the household).
    _HAUS_EV["force"] = True
    try:
        # formhp-return-after-pass-1111 follow-up 3 (review on 47f5b56852): this gate runs one line BEFORE handback_pre_run, which clears ChunkFit._pend for a batch that is no extend. With _pend
        # still set, F's ``_pend_price_floor`` (formhp_chunk_fit.py) keeps the price of the decided pass -- possibly GBs -- in front of the give-back for exactly this decode round. The batch
        # at the gate IS a decode / verify batch (``_hh`` is only taken for a non-extend batch): clear the decision here, the same thing handback_pre_run does a line later.
        _fit_g = getattr(self, "_formhp_chunk_fit", None)
        _cp_g = getattr(_fit_g, "clear_pending", None)
        if callable(_cp_g):
            _cp_g("decode batch at the gate")
        _note_decode_start("decode batch at the gate")   # formhp-refillfix-1112: the decision expires and its unrun hold is released
        return _handback_gate_rest(self, batch, m, ex, _hh)
    finally:
        _HAUS_EV["force"] = False


def _note_gate_wait(hh: Any, res: Any) -> None:
    """formhp-return-after-pass-1111: the decode launch's wait at the hand-back gate (``res["ms"]``) goes to the household's RELEND-COST figures. Never raises."""
    try:
        if hh is not None and res is not None and hasattr(hh, "note_gate_wait"):
            hh.note_gate_wait(float(res.get("ms", 0.0) or 0.0), str(res.get("why", "")))
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _handback_gate_rest(self, batch: Any, m: Any, ex: Any, _hh: Any) -> Optional[str]:
    if _hh is not None and int(getattr(ex, "transient", 0) or 0) > 0 and (_hh.standing() or (getattr(self, "chunked_req", None) is not None and _return_after_pass_on())):
        # formhp-vramhaus-1108 DECODE BREAK: a decode / verify batch is built while the room stands for a next pass that did not come -- it goes
        # back now, before the launch (O(1) decision; the return runs the existing non-blocking hand-back path below). Before the gate switch: with
        # FLLIPER_FORMHP_HANDBACK_GATE=0 a standing room must not run into a RUN either (review-holdprice-stockshare-1108 B1). Also with a return
        # still open (review-vramhaus-s1-1108 B2: a stand that kept the rest of an earlier give-back)
        if _side_pause("handback_gate"):
            return "held: side read live"
        did = handback_tick(self, ex)
        if getattr(ex, "_handback", None) is None or not m.handback_gate_on():
            return did
        if str(did or "").startswith("held: vramhaus"):
            # EPISODE: the household keeps the room for the open prefill episode -- the decode launches beside it and never waits for a return step
            # nobody runs (review-vramhaus-s1-1108 B2's danger: the gate's handback_gate waited up to handback_gate_ms)
            return did
        res = ex.handback_gate(room_step=lambda: handback_tick(self, ex))
        _note_gate_wait(_hh, res)   # formhp-return-after-pass-1111: what the return costs the decode launch (RELEND-COST)
        return None if res is None else str(res.get("why"))
    if not m.handback_gate_on():
        return None
    seen = int(getattr(ex, "_hb_ticks_seen", 0) or 0)
    ticks = int(getattr(ex, "_hb_ticks", 0) or 0)
    ex._hb_ticks_seen = ticks
    if not batch or _long_forward(batch):
        return None  # an extend (a prefill) forward: no decode to hold; handback_pre_run advances the return as before
    if getattr(self, "chunked_req", None) is not None:
        return None  # (review A1) a chunked prefill is running: the room is the chunk's, the give-back does not start (handback_tick) -- no wait
    if getattr(ex, "_handback", None) is None and (int(getattr(ex, "transient", 0) or 0) <= 0 or ticks != seen):
        return None  # nothing open and no start event: no side-pause count either
    if _side_pause("handback_gate"):
        return "held: side read live"
    if getattr(ex, "_handback", None) is None:
        # the start event: a prefill ended, the room is lent, and no tick has run the give-back since the last look (round_tick runs it
        # before this point in every normal iteration -- then ``ticks > seen`` and this does nothing)
        if getattr(ex, "_owed_closed", None) == int(ex.transient):
            return None
        did = handback_tick(self, ex)
        if getattr(ex, "_handback", None) is None:
            return did
    res = ex.handback_gate(room_step=lambda: handback_tick(self, ex))
    _note_gate_wait(_haus_get(), res)
    return None if res is None else str(res.get("why"))


def pre_run_fails() -> int:
    """formhp-handbacktick-1030: failures of ``handback_pre_run`` (named once per boot, then only counted)."""
    return _PRE_RUN_FAILS


def _long_forward(batch: Any) -> bool:
    """formhp-handbacktick-1030: the forward about to launch is a prefill (EXTEND / MIXED / SPLIT_PREFILL) -- the next round
    tick is a whole Form B prefill forward away. ``ForwardMode.is_extend`` also names TARGET_VERIFY (a decode round of the
    speculative worker): excluded."""
    fm = getattr(batch, "forward_mode", None) if batch is not None else None
    if fm is None:
        return False
    try:
        return bool(fm.is_extend()) and not bool(fm.is_target_verify())
    except Exception:  # noqa: BLE001 -- an unknown mode: no wait
        return False


def _sweep_before_prefill(batch: Any) -> None:
    """formhp-nanlong-1104 v3 (review MUSS-v2-2): before a PREFILL (extend) forward starts, an open SLOT-SWEEP is waited for and read;
    a live 5090 slot it finds non-finite is acted on now (``formhp_nan_response.tick`` on the armed driver: the rescue, when the
    control channel allows a record) instead of after the pass. Decode / verify rounds never wait. Never raises."""
    try:
        nr = sys.modules.get("flliper.srt.layers.moe.formhp_nan_response")
        if nr is None or not (nr.sweep_pending() or nr._SWEEP.get("act")):
            return
        if not _long_forward(batch):   # review v4 m2: TARGET_VERIFY is is_extend() too -- a verify round never waits
            return
        if nr.sweep_pending():
            nr.sweep_wait_pending("prefill start")
        if nr._SWEEP.get("act"):
            drv = nr._ARMED.get("drv")
            if drv is not None:
                nr.tick(drv)   # clears the flag
    except Exception:  # noqa: BLE001 -- an instrument never stops a forward
        pass


def handback_pre_run(self, batch: Any) -> Optional[str]:
    """formhp-handbacktick-1030 HAND-BACK EAGER: ``Scheduler.event_loop_overlap`` / ``event_loop_normal``, after
    ``get_next_batch_to_run`` and right before the batch launches (no round in flight, the scheduler thread, the same stream
    as ``round_tick``): an open hand-back advances here (``HostKvElastic.handback_advance``) instead of at the next tick --
    formb206 the fill's flip waited a whole 1609 ms prefill forward for the tick (FORMHP-ROOM-HANDBACK ms=2701.8,
    fill thread_ms=464). Before a prefill forward it may wait FLLIPER_FORMHP_HANDBACK_EAGER_WAIT_MS for a fill thread that is
    about to finish; before a decode / verify round it never waits. Paused beside a side read (the room is that chunk's),
    off with a broken executor. Returns what it did (None = nothing open).

    formhp-nanlong-1104 v5 (review v4 m1): the sweep wait runs at the END, on every return path -- a hand-back fill that lands here
    (``handback_advance`` -> ``fill_free`` -> ``_done``) queues its sweep first, and the prefill launching right after waits for it."""
    try:
        # formhp-overbook-1107 (review A1): this is the one point every solo iteration passes with its built batch (or none): a batch that is no extend
        # (decode / verify / None -- the adder refused every request) launches nothing under the width decided in this iteration, so that decision stops
        # standing in front of the room's give-back (ChunkFit._pend); an extend batch keeps it until note_forward counts the launch
        if _long_forward(batch):
            _pass_comes(self, batch)
            _book_launch(self, batch)
            _lend_before_prefill()   # nemochonk-1221 (k48 S4): the lent levels go back before the extend batch's pass takes the post
            _formhp_reserve.launched(self)
            _partner_lend_before_prefill(batch)
            _pass_ready(self, batch.reqs)
        else:
            _pass_ready(self, ())
        _fit = getattr(self, "_formhp_chunk_fit", None)
        if _fit is not None and not _long_forward(batch):
            _cp = getattr(_fit, "clear_pending", None)
            if callable(_cp):
                _cp("no extend batch")
            if batch is not None:
                _note_decode_start("no extend batch")   # formhp-refillfix-1112: a decode / verify batch starts (the RUN's try_start follows this call): the unrun decision expires
        _hb0 = _hb_open()
        _r = _handback_pre_run_body(self, batch)
        _note_closed_out_of_run(_hb0)
        return _r
    finally:
        _sweep_before_prefill(batch)


def _book_launch(self, batch: Any) -> None:
    """ds41-1229: the pass about to launch is booked at the rows its batch carries where they are more than the decision foresaw (``ChunkFit.book_launch``): the lent rows go back for the pass that runs."""
    fit = getattr(self, "_formhp_chunk_fit", None)
    fn = getattr(fit, "book_launch", None)
    if callable(fn):
        fn(max(0, int(getattr(batch, "extend_num_tokens", 0) or 0)))
    told = getattr(fit, "launches_with", None)
    if callable(told):
        told(getattr(batch, "reqs", None) or ())


_PASS_READY_SAID = [0]


def _pass_ready(self, reqs: Any) -> None:
    """formhp-pd-1228: every lent row is home, no round is in flight, and the pass over ``reqs`` launches next (() = whatever launches is no prompt pass). A model that needs something to stand still for it says so now:
    switches of the exchange end between two passes only (``pass_ready(reqs)``; most have none). Never raises."""
    try:
        fn = getattr(self.tp_worker.model_runner.model, "pass_ready", None)
        if callable(fn):
            fn(reqs)
    except Exception as exc:  # noqa: BLE001 -- the pass finds things as they are, and goes the way it can
        if tables_torn(exc):
            raise                                            # (the tables of the cards do not agree: the server ends by name, as at every other step of the exchange)
        _PASS_READY_SAID[0] += 1
        if _PASS_READY_SAID[0] <= 3:
            logger.warning("the model could not get ready for the pass: %s: %s (said three times)", type(exc).__name__, exc)


_PASS_COMES_SAID = [False]


def _pass_comes(self, batch: Any) -> None:
    """ds41-1227: a prompt pass is built, and until its first layer the lent rows go back and the batch is laid out: 470 ms in front of a prompt's first piece (start 46 of the DeepSeek-V4.1, 27.12.). A model that
    fetches something of its own for the pass's tokens may begin (``pass_comes(reqs)``; most have none). Never raises."""
    try:
        fn = getattr(self.tp_worker.model_runner.model, "pass_comes", None)
        if callable(fn):
            fn(batch.reqs)
    except Exception as exc:  # noqa: BLE001 -- the pass fetches it itself, as before; named once
        if not _PASS_COMES_SAID[0]:
            _PASS_COMES_SAID[0] = True
            logger.warning("the model was not told of the coming pass: %s: %s (named once)", type(exc).__name__, exc)


def _handback_pre_run_body(self, batch: Any) -> Optional[str]:
    if getattr(self, "_formhp_kvelastic_broken", None):
        return None
    m = sys.modules.get("flliper.srt.formhp_kv_elastic")
    ex = m.installed() if m is not None else None
    if ex is None or getattr(ex, "_handback", None) is None or not m.handback_eager_on():
        return None
    if _side_pause("handback_eager"):
        return "held: side read live"
    _fit = getattr(self, "_formhp_chunk_fit", None)
    _launch = _launching_rows(batch) if _fit is not None else 0
    try:
        wait = m.handback_eager_wait_ms() if _long_forward(batch) else 0.0
        if _launch > 0:
            # formhp-overbook-1107 (230v7d 36c5913ee): this step maps lent rows back RIGHT BEFORE the extend batch in hand
            # launches -- the room's give-back keeps that pass's own price free (ChunkFit._launch_rows -> room()'s chunk_need)
            _fit._launch_rows = int(_launch)
        return ex.handback_advance(wait_ms=wait, room_step=lambda: handback_tick(self, ex))
    except Exception as _e:  # noqa: BLE001 -- the next tick advances it as before; named once per boot, then counted
        global _PRE_RUN_FAILS
        _PRE_RUN_FAILS += 1
        if _PRE_RUN_FAILS == 1:
            logger.warning("FORMHP-ROOM-HANDBACK eager advance before the forward failed: %s: %s (named once per boot; further "
                           "failures only counted: formhp_scheduler_hooks.pre_run_fails(); the round tick advances it)",
                           type(_e).__name__, _e)
        return None
    finally:
        if _fit is not None and _launch > 0:
            _fit._launch_rows = 0  # the step is over: a later tick / gate call has no batch in hand


def _launching_rows(batch: Any) -> int:
    """formhp-overbook-1107: the rows of the PREFILL (extend) batch about to launch (``extend_num_tokens``), 0 for a decode / verify / empty
    batch or when the guard is switched off (``FLLIPER_FORMHP_GIVEBACK_PASS_NEED=0``). Pure reads; never raises."""
    try:
        if not _long_forward(batch):
            return 0
        from flliper.srt import formhp_chunk_fit as _cf

        if not _cf._switch("FLLIPER_FORMHP_GIVEBACK_PASS_NEED"):
            return 0
        return max(0, int(getattr(batch, "extend_num_tokens", 0) or 0))
    except Exception:  # noqa: BLE001 -- unreadable: no pass need (the give-back as before)
        return 0


# formhp-srest-1028 (FLLIPER_SREST_ROUND_TICK_BIND): the six tick modules of ``round_tick``, bound at its first call (still
# never at module load, so a classic boot never imports them) instead of six function-level imports every round.
# None = not bound yet / switched off / a bind import failed (then every round runs the old per-round imports, whose
# failure handling is the reference).
_TICK_MODS: Optional[tuple] = None
_TICK_BIND: list = []  # [on] resolved once per process
#: P0C (review P3): the D-DECODE-GAP module, bound with the tick modules (no per-round import): ``_round_tick_bound`` names its two big posts ``rt_kv``
#: (FORMHP-KVELASTIC: the KV stage machine with KV-DOWN and its publish) and ``rt_swap`` (the swap cascade's idle tick) as spans nested in ``round_tick``
_DGAP: Optional[Any] = None


def _bind_tick_mods() -> Optional[tuple]:
    global _TICK_MODS
    if not _TICK_BIND:
        try:
            _TICK_BIND.append(bool(envs.FLLIPER_SREST_ROUND_TICK_BIND.get()))
        except Exception:  # noqa: BLE001 -- unreadable: the old path
            _TICK_BIND.append(False)
    if not _TICK_BIND[0]:
        return None
    try:
        from flliper.srt import formhp_hostmem as _fhm
        from flliper.srt import formhp_kv_elastic as _fke
        from flliper.srt import formhp_pin_cache as _fpc
        from flliper.srt.layers.moe import formhp_swap_cascade as _fsc
        from flliper.srt.layers.moe import formhp_zc as _fzc
    except Exception:  # noqa: BLE001 -- the old per-round path names it
        return None
    global _DGAP
    try:
        from flliper.srt.pdflip import d_decode_gap as _dgap

        _DGAP = _dgap
    except Exception:  # noqa: BLE001 -- an instrument: the spans stay off
        _DGAP = None
    _TICK_MODS = (_fke, _fpc, _fhm, _fzc, _fsc)
    return _TICK_MODS


#: formhp-z4m-1115: passes in which a standing ``ms.pending`` was NOT idle work (counted)
IDLE_PAUSE_EXEMPT = {"n": 0}


def handback_idle_hold_on() -> bool:
    """formhp-hbidle-1117: ``FLLIPER_FORMHP_HANDBACK_IDLE_HOLD`` (default ON) -- an open hand-back (the prefill room's return) keeps the scheduler loop out of the idle quiet
    state until it closes; 0 = the quiet state may freeze it until the next request (bisect only)."""
    return os.environ.get("FLLIPER_FORMHP_HANDBACK_IDLE_HOLD", "1").strip().lower() not in ("0", "off", "false", "no", "")


def round_tick_pending(self) -> Optional[str]:
    """formhp-z4e-1114 (review Z4D Auflage 1): is there work of the round tick's own housekeeping that the idle quiet state would freeze? -> the name of the first one, None = nothing pending. The quiet state
    skips ``round_tick``; these modules' PENDING work (one truth test each, the same tests the tick itself makes) keeps the loop out of it: the seat map thread's end / a request end's shrink / the engage
    after the detach, a resolved nan incident's purge, a sentinel alloc, the host-KV stage's event, the KV elastic's map-up / fill / refill / pending shrink-or-grow stage / release candidates, the
    statecache's leak estimate (its idle RECLAIM). The TIME-driven ones (RESERVE release 5 s, PinCache trim 5 s, statecache RECLAIM 2 s) get ONE exit per quiet episode (``IdleSleeper.quiet_maint_due``).
    Host reads only; never raises (an unreadable state names itself)."""
    try:
        from flliper.srt import formhp_seats as _fseats

        if _fseats.pending():
            return "seats"
        from flliper.srt.layers.moe import formhp_nan_purge as _nanp

        if _nanp.pending():
            return "nan_purge"
        from flliper.srt import formhp_wrong_sum as _sums

        if _sums.pending():
            return "wrong_sum"
        from flliper.srt import formhp_alloc_sentinel as _asn

        if _asn.pending(self):
            return "alloc_sentinel"
        if pool_closed():
            return "pool_rebuild"
        _cards = sys.modules.get("flliper.srt.formhp_cards")
        if _cards is not None and _cards.due():
            return "cards"
        from flliper.srt import formhp_hostkv as _hkv

        if _hkv.event_due(self):
            return "hostkv_event"
        m = sys.modules.get("flliper.srt.formhp_kv_elastic")
        ex = m.installed() if m is not None else None
        if ex is not None and not getattr(self, "_formhp_kvelastic_broken", None):
            d = ex.__dict__
            # formhp-z4m2-1115 (boot Z4M f7235819d1: ``hold reason=round_tick:kv_reserve_release`` standing, the 5090 at P1): a RESERVE release waiting in ``_release_pending`` is housekeeping of host RAM rows, never idle
            # work -- it waits for ``quiet()`` (the cascade / a record / a round idle), and the held loop kept the cascade busy: a circle. It pauses at idle and runs after ``unsettle`` / the one maintenance exit per episode.
            for name, why in (("_mapup", "kv_mapup"), ("_fill_job", "kv_fill"), ("_refill", "kv_refill")):
                if d.get(name):
                    return why
            if d.get("_handback") is not None and handback_idle_hold_on():
                # formhp-hbidle-1117 (P2B4 5d8808cb70: "ROOM-HANDBACK ms=92773 first_issue_ms=92368 why=prefill-done", then 50 decode rounds with 17449 cold
                # lookups; P2B3 71 s, the fill-off run 108 s -- every long return fell into an idle gap after the last prefill): an OPEN return is work the quiet state
                # froze -- its next step (the alias latch's wake, the fill's issue) needs the loop's iteration, and the next request was its only wake. Held out of
                # quiet until the return closes (under load ~1 s); then the loop is quiet again.
                return "kv_handback"
            _due = getattr(ex, "room_va_due", None)
            if callable(_due) and _due():
                return "room_va"       # nemochonk-1223 (FORMHP-ROOM-VA): the room's second mapping is wanted and not there, or lacks pages -- the tick below makes them while nothing runs
            if d.get("_host_give_req") or (d.get("_release_pending") and d.get("_host_give") is not None):
                # formhp-hostkonto-reserve-1130 (425): the host is BELOW its account's floor and standby copies wait to go back to the OS -- that is not housekeeping
                # that can pause until the next request (the host swaps meanwhile): held out of quiet until the give is through (rows, tens of ms a pass)
                return "kv_reserve_give"
            if d.get("_release_pending"):
                IDLE_PAUSE_EXEMPT["release"] = IDLE_PAUSE_EXEMPT.get("release", 0) + 1
                if IDLE_PAUSE_EXEMPT["release"] == 1 or IDLE_PAUSE_EXEMPT["release"] % 4096 == 0:
                    logger.info("FORMHP-IDLE-QUIET hold-exempt reason=kv_reserve_release:idle_pause count=%d (the RESERVE release pauses at idle, a request / the maintenance exit runs it)", IDLE_PAUSE_EXEMPT["release"])
            ms = getattr(self, "_formhp_mem_sched", None)
            if ms is not None and getattr(ms, "pending", None) is not None:
                # formhp-z4m-1115 (boots Z4G1/Z4G2: ``hold reason=round_tick:kv_stage_pending`` for hours, the 5090 stood at P1):
                # ``ms.pending`` (a decided, floor-blocked lean shrink) is NEVER idle work. It stays standing, ``lean_evict_step`` pauses while SETTLED, and a request / control message / work (``unsettle``) runs
                # the next iteration, which advances the shrink again. Counted; one line per 4096 passes.
                # formhp-leanidle-1202 (461, which replaces the rule of 15.11.; Z1E87 01.12.: the stage stood
                # at 1 441 792 tokens through the idle phase, "hold-exempt ... count=4096"): the shrink IS idle work while ``formhp_kv_elastic.lean_idle_due`` names a reason (the idle window is over or the host is
                # below its floor, and the line is not stalled) -- the loop stays out of QUIET, ``on_idle`` evicts in slices and this tick shrinks the stage. None = the pause of 15.11., counted as before.
                _lid = getattr(m, "lean_idle_due", None)
                if callable(_lid) and _lid(self) is not None:
                    return "kv_lean_idle_shrink"
                IDLE_PAUSE_EXEMPT["n"] += 1
                if IDLE_PAUSE_EXEMPT["n"] == 1 or IDLE_PAUSE_EXEMPT["n"] % 4096 == 0:
                    logger.info("FORMHP-IDLE-QUIET hold-exempt reason=kv_stage_pending:idle_pause count=%d (the lean shrink pauses at idle, a request runs it again)", IDLE_PAUSE_EXEMPT["n"])
            elif getattr(sys.modules.get("flliper.srt.formhp_kv_rest"), "wakes", lambda s: False)(self):
                return "kv_rest_host_short"       # qwen-1228 (FORMHP-KV-REST): a conversation's place is held, and the host is below its floor: the tick lets go of it
        sc = sys.modules.get("flliper.srt.formhp_statecache")
        st = getattr(sc, "_STATE", None) if sc is not None else None
        if (st and int(st.get("leak_est", 0) or 0) > 0 and not st.get("reclaim_broken") and st.get("reclaim_wait") is not None
                and int(st.get("reclaim_empty_streak", 0) or 0) < int(getattr(sc, "RECLAIM_EMPTY_HOLD_RUNS", 3))):
            # formhp-z4f-1114 (Z4E boot ..._4e0a5405f0_1114_230309: "hold reason=round_tick:statecache_reclaim" x4, the estimate leak_est=6 STANDING with "reclaim runs=28 empty=28" frozen after the loop settled): the standing
            # estimate alone is no work. A reclaim is going to run at the next tick only when the event-form census OWES a re-ask (``reclaim_wait``: a held reclaim keeps its answer) -- that, and only that, holds the quiet state out (and
            # only for fewer than RECLAIM_EMPTY_HOLD_RUNS empty runs). A new census lands with the next free-list change = work = ``unsettle`` anyway.
            return "statecache_reclaim"
        _agp = getattr(sc, "anchor_give_pending", None) if sc is not None else None
        if callable(_agp) and _agp():
            # formhp-ankerzone-1130 (431): the host is below its account's floor and free anchor groups wait to go back to the OS -- one tick serves it
            return "anchor_zone_give"
        return None
    except Exception as exc:  # noqa: BLE001 -- unreadable: not quiet, and the line says why
        return f"error:{type(exc).__name__}:{str(exc)[:60]}"


#: formhp-z4e-1114: round ticks whose hand-back part was skipped because nothing decodes, nothing waits and nothing is lent (counted; the FORMHP-IDLE-QUIET lines carry it as ``saved``)
IDLE_HANDBACK_SKIPS = {"n": 0}


def _idle_handback_skip(self, ex) -> bool:
    """formhp-z4e-1114 (Z4E priority 0; py-spy: ``handback_tick -> formhp_chunk_fit.room -> room_linger_s`` in the idle iterations, and the placer's ``pass_end+room_landed`` events at every
    idle tick, 186 lines per 10 s): with nothing running, nothing waiting, no chunked request, no last batch, no open hand-back, nothing LENT to the chunk room and no room asked, the hand-back tick has
    nothing to give back -- it only books events (HAUS_EV, the prefill chain's end, the placer). Skipped then (``FLLIPER_FORMHP_IDLE_HANDBACK_SKIP``, default ON; 0 = every tick as before). Any lent row /
    open hand-back / running or waiting request = the tick runs: the return at the decode start and during a prefill chain is untouched."""
    try:
        if ex is None or os.environ.get("FLLIPER_FORMHP_IDLE_HANDBACK_SKIP", "1").strip().lower() in ("0", "off", "false", "no"):
            return False
        rb = getattr(self, "running_batch", None)
        lb = getattr(self, "last_batch", None)
        if (rb is not None and not rb.is_empty()) or (lb is not None and not lb.is_empty()):
            return False
        if getattr(self, "chunked_req", None) is not None or getattr(self, "waiting_queue", None):
            return False
        d = ex.__dict__
        if d.get("_handback") is not None or d.get("lent") or d.get("transient") or d.get("room_owed"):
            return False
        ldrv = getattr(ex, "lendack_drv", None)
        if ldrv is not None and float(getattr(ldrv, "room_wanted", 0.0) or 0.0) > 0.0:
            return False
        IDLE_HANDBACK_SKIPS["n"] += 1
        return True
    except Exception:  # noqa: BLE001 -- unreadable: the tick runs
        return False



def _room_va_tick(self, ex) -> None:
    """nemochonk-1223 (FORMHP-ROOM-VA): pages the driver once took (a K/V stage, a PF2b episode) come back into the room's range, a few a tick -- only while nothing runs and nobody waits: the driver
    holds its lock for ~0.4 ms a page."""
    if ex is None or not callable(getattr(ex, "room_va_refill", None)):
        return
    rb = getattr(self, "running_batch", None)
    if getattr(self, "waiting_queue", None) or getattr(self, "chunked_req", None) is not None or (rb is not None and not rb.is_empty()):
        return
    ex.room_va_refill()


def _round_tick_bound(self, mods: tuple) -> None:
    """``round_tick``'s body with the modules bound -- the same calls in the same order with the same failure handling."""
    _fke, _fpc, _fhm, _fzc, _fsc = mods
    from flliper.srt import formhp_roundgap as _rg  # formhp-roundside-1105: FORMHP-ROUNDGAP spans per remaining hook

    _t_rt = time.perf_counter()
    _fke.scheduler_tick(self)
    if _DGAP is not None:
        _DGAP.span(self, "rt_kv", _t_rt)
    _rg.span("rt_kv", _t_rt)
    _t_rt = time.perf_counter()
    _fpc.scheduler_tick()
    _rg.span("rt_pincache", _t_rt)
    _tag = self.__dict__.get("_srest_tp_tag")
    if _tag is None:
        _tag = self._srest_tp_tag = f"TP{getattr(self, 'tp_rank', '?')}"
    _t_rt = time.perf_counter()
    _fhm.scheduler_tick(_tag)
    _rg.span("rt_hostmem", _t_rt)
    _t_rt = time.perf_counter()
    if not _side_pause("zc"):  # formhp-pdconc-1b-1029: no zero-copy re-placement beside a side read
        _fzc.scheduler_tick(self)
    _rg.span("rt_zc", _t_rt)
    _t_rt = time.perf_counter()
    _hb_ex = _fke.installed()
    measure_ahead(self)   # FORMHP-SHORT-REST: at rest
    if not _idle_handback_skip(self, _hb_ex):   # formhp-z4e-1114: nothing to give back at idle -- no hand-back tick, no per-tick HAUS / placer events
        _HAUS_EV["n"] = int(_HAUS_EV["n"]) + 1  # formhp-vramhaus-1108: one scheduler event per round tick
        handback_tick(self, _hb_ex)
    _room_va_tick(self, _hb_ex)
    _rg.span("rt_handback", _t_rt)
    if not _side_pause("cascade_idle"):  # formhp-pdconc-1b-1029: no adapt swap beside a side read (Basalt !ov_active)
        if _cascade_due(self, _fsc):
            _t_rt = time.perf_counter()
            _fsc.scheduler_idle_tick(self)
            if _DGAP is not None:
                _DGAP.span(self, "rt_swap", _t_rt)
            _rg.span("rt_swap", _t_rt)


def round_tick(self) -> None:
    """``Scheduler.get_next_batch_to_run``: the Form B host's per-round tick, called only under ``_solo`` (the host after
    the peer detach) right after ``_pdflip_d_seat_rewake.round_boundary`` -- FORMHP-KVELASTIC, FORMHP-PINCACHE,
    FORMHP-HOSTMEM, the FORMHP-CHUNK-ROOM give-back with no prefill pending, the swap cascade's idle tick.

    The body is the former inline block of the scheduler, unchanged (``self`` is the Scheduler). formhp-srest-1028: with
    FLLIPER_SREST_ROUND_TICK_BIND (default on) the same body runs with its modules bound once (``_round_tick_bound``).
    """
    _ctl = sys.modules.get("flliper.srt.layers.moe.formhp_control")
    if _ctl is not None:
        _ctl.end_if_torn()     # the cards' tables disagree: no round behind that, whoever caught the error
    _pool_rebuild_step(self)   # qwen-1224: a free list nobody trusts any more
    _cards = sys.modules.get("flliper.srt.formhp_cards")
    if _cards is not None and _cards.due():
        _cards.tick()          # FORMHP-CARDS: a partner card leaves the running server, or comes back
    try:  # formhp-xid-door-1111 (a): a request that was handed the allocator's sentinel page is named and aborted HERE, between two rounds (one attribute read while nothing is pending)
        from flliper.srt import formhp_alloc_sentinel as _asn

        if _asn.pending(self):
            _asn.scheduler_tick(self)
    except Exception as _e:  # noqa: BLE001 -- named; the allocator's own ERROR line already names the sentinel alloc
        logger.warning("ALLOC-DOOR SENTINEL-ALLOC tick failed: %s: %s", type(_e).__name__, _e)
    try:  # formhp-nanpurge-1104 (Fix D): a RESOLVED nan incident's requests are aborted and their poisoned nodes purged HERE --
        # between two rounds on the scheduler thread, never inside a forward; one truth test while nothing is pending
        from flliper.srt.layers.moe import formhp_nan_purge as _nanp
        from flliper.srt import formhp_wrong_sum as _sums

        if _sums.pending():
            _sums.take(self)        # FORMHP-WRONG-SUM: a tally's finding, behind the last result -- in front of the purge, which takes its nodes in this same tick
        if _nanp.pending():
            _nanp.scheduler_tick(self)
    except Exception as _e:  # noqa: BLE001 -- named; the marks (if any) still keep the nodes out of every match
        logger.warning("FORMHP-NAN-PURGE tick failed: %s: %s", type(_e).__name__, _e)
    try:  # formhp-pf2b-s3-1112 (review F1): the requests of an ABORTED PF2b stage pass reach Scheduler.abort_request here (mid-chunk ones too); one list test while none waits
        _pf2bx = __import__("sys").modules.get("flliper.srt.formhp_pf2b_exec")
        if _pf2bx is not None and _pf2bx.abort_pending():
            _pf2bx.scheduler_tick(self)
    except Exception as _e:  # noqa: BLE001 -- named; the next iteration drains the mailbox again
        logger.warning("FORMHP-PF2B abort tick failed: %s: %s", type(_e).__name__, _e)
    try:  # formhp-seats-1109: the seat map thread's end events, a request end's shrink, the one-time engage after the detach -- one int/flag test per iteration while nothing is pending
        from flliper.srt import formhp_seats as _fseats

        if _fseats.pending():
            _fseats.scheduler_tick(self)
    except Exception as _e:  # noqa: BLE001 -- named; the next iteration reads the mailbox
        if type(_e).__name__ == "SeatsFallbackFailed":
            raise  # review R1: a fallback that could not restore the old state is a hard stop, never a logged tick
        logger.warning("FORMHP-SEATS tick failed: %s: %s", type(_e).__name__, _e)
    try:  # FORMHP-SEAT-PAGES: the pages of a seat follow the requests (Mistral Large 5), before the lend's look at what is idle
        from flliper.srt import formhp_seat_pages as _pages

        _pages.scheduler_tick(self)
    except Exception as _e:  # noqa: BLE001 -- named; the seats that are open stay open
        logger.warning("FORMHP-SEAT-PAGES tick failed: %s: %s", type(_e).__name__, _e)
    try:  # formhp-stagepersist-1103 (1a): a persistent KV staging buffer whose prompt is no longer live (an abort between two chunks) goes back before the decode
        from flliper.srt import formhp_kvstream as _kvs_gc

        if _kvs_gc.holders_live():  # nothing is read (no request list built) while no holder exists
            _kvs_gc.stage_gc(_kvs_gc.live_rids_of(self))
    except Exception as _e:  # noqa: BLE001 -- named, the next tick retries
        logger.warning("FORMHP-KVSTREAM stage-buffer gc failed: %s: %s", type(_e).__name__, _e)
    try:  # formhp-hostram-1111 (N1/B2): the KV host stage's group cap verdict at a REPLICATED event (a request ended, the waiting queue changed, a rank still maps);
        from flliper.srt import formhp_hostkv as _hkv  # one attribute read per iteration while no deficit stands. Every rank runs this same tick at this same point.

        if not _hkv._R.tid:
            _hkv.note_scheduler(self)
        if _hkv.event_due(self):
            _hkv.event_tick(self)
    except Exception as _e:  # noqa: BLE001 -- named; the next stage event engages the cap
        logger.warning("FORMHP-KV-HOSTSTAGE event tick failed: %s: %s", type(_e).__name__, _e)
    try:  # nemochonk-1221 (k48 (iii)) FORMHP-KVINDEX: the K/V index cap at the same replicated point (every rank alike, the group MIN inside),
        from flliper.srt import formhp_kv_index_vmm as _kiv  # before the lend's tick reads the rows it may fill

        _kiv.tick(self)
    except Exception as _e:  # noqa: BLE001 -- named; the cap stays
        if tables_torn(_e):
            raise
        logger.warning("FORMHP-KVINDEX tick failed: %s: %s", type(_e).__name__, _e)
    try:  # FORMHP-KEYS-REST: what conversations that rest have left on the card, behind the cap's look and before the lend's
        from flliper.srt import formhp_keys_rest as _keysr

        _keysr.scheduler_tick(self)
    except Exception as _e:  # noqa: BLE001 -- named; what rests stays where it is, whoever reads it fetches it
        if tables_torn(_e):
            raise
        logger.warning("FORMHP-KEYS-REST tick failed: %s: %s", type(_e).__name__, _e)
    _mods = _TICK_MODS if _TICK_MODS is not None else _bind_tick_mods()
    if _mods is not None:
        _round_tick_bound(self, _mods)
        return
    # formhp-bs6-1026 FORMHP-KVELASTIC: Form B's KV stage follows the demand (D-MEM-SCHED's machine), the host's
    # expert slots make the room (coldest to the CPU tier) and come back (hottest first); the allocator cap follows,
    # so the admission below sees exactly the mapped stage (a seat AND the KV). No-op when not installed.
    from flliper.srt import formhp_kv_elastic as _fke

    _fke.scheduler_tick(self)
    # formhp-absturz-1027 FORMHP-PINCACHE (formb66: 67.5 GB of torch's pinned-host cache on this rank, the
    # host swapped, TP0's round took 14 s, the peers' 10 s deadline fired): cached pinned blocks above the bound go back
    from flliper.srt import formhp_pin_cache as _fpc

    _fpc.scheduler_tick()
    # formhp-hostmem-1027 FORMHP-HOSTMEM (formb75: TP0 malloc in use 1 -> 118 GB, pinned flat): the host's
    # RAM per minute split by cause (heap / mmapped chunks + their size / pinned / shmem / named regions); starts once
    from flliper.srt import formhp_hostmem as _fhm

    _fhm.scheduler_tick(f"TP{getattr(self, 'tp_rank', '?')}")
    # formhp-zc-1027 FORMHP-ZC: the 5090's zero-copy owners of CPU rows follow the swap cascade's heat (every plan_every rounds)
    from flliper.srt.layers.moe import formhp_zc as _fzc

    if not _side_pause("zc"):  # formhp-pdconc-1b-1029: no zero-copy re-placement beside a side read
        _fzc.scheduler_tick(self)
    # formb59: the chunk-fit room is only revisited while a prefill chunk is being built, so after the last
    # chunk the 5090 kept 41 fewer expert slots per layer through the whole decode (81 instead of 122, CPU door
    # 30.8 ms/step, 30-46 tok/s) until the NEXT prefill. With no prefill pending the room goes back here, every round.
    # formhp-handback-1027 (hot experts and the chunk room never run at the same time -- each is released
    # for the other): the room goes back at the FIRST tick after the last long chunk, before the first decode round -- a short
    # request in the queue does not hold it (was: ``not self.waiting_queue``, formb99 7c4dad035), the linger only
    # when nothing decodes and another long prefill waits. A long prompt that waits while the scheduler DECODED (it was not
    # admitted) holds the room no longer: the decode gets its experts, the prompt lends again when it runs.
    _hb_ex = _fke.installed()
    measure_ahead(self)   # FORMHP-SHORT-REST: at rest
    if not _idle_handback_skip(self, _hb_ex):   # formhp-z4e-1114: nothing to give back at idle -- no hand-back tick, no per-tick HAUS / placer events
        _HAUS_EV["n"] = int(_HAUS_EV["n"]) + 1  # formhp-vramhaus-1108: one scheduler event per round tick
        handback_tick(self, _hb_ex)
    _room_va_tick(self, _hb_ex)
    # formhp-swapbw-1026: without a running batch the swap cascade advances here (no round boundary needed) and
    # re-places in one push; it keeps the idle poll at the zero rung while it has work. No-op when not installed.
    from flliper.srt.layers.moe import formhp_swap_cascade as _fsc

    if not _side_pause("cascade_idle"):  # formhp-pdconc-1b-1029: no adapt swap beside a side read (Basalt !ov_active)
        if _cascade_due(self, _fsc):  # formhp-cascadewake-1109: only on a pending event
            _fsc.scheduler_idle_tick(self)


def _cascade_due(self, _fsc: Any) -> bool:
    """formhp-cascadewake-1109 (nothing in the scheduler thread between RUNs but events, never a clock or a poll): the cascade's idle
    advance is called only when an event is pending (staged / ack / plan / round / a gate released / progress / a one-shot deadline) -- an
    iteration without one reads one int and counts itself. Not armed (switch 0, no ack dispatcher): the per-iteration tick as before."""
    from flliper.srt.layers.moe import formhp_cascade_wake as _fcw

    if not _fsc.idle_events_armed(self):
        return True
    if _fcw.pending() or _fsc.idle_due_without_event():
        return True
    _fcw.note_skipped()
    return False


def room_seats(self) -> int:
    """formhp-roomseat-1027: how many waiting requests (in the queue's priority order, already sorted when the chunk width is
    decided) the adder can seat this pass -- the chunk room is lent only for those. formb117: the room was
    lent four times for a queued 18276-row prompt behind shorter cached turns that took the one free seat (1344 experts demoted
    and refilled per lend, ~600 ms each). Every waiting request when switched off or when the count cannot be read."""
    n = len(getattr(self, "waiting_queue", None) or ())
    if not envs.FLLIPER_FORMHP_ROOM_SEATED.get():
        return n
    try:
        rb = getattr(self, "running_batch", None)
        bs = len(rb.reqs) if rb is not None else 0
        return max(0, min(n, int(self.get_num_allocatable_reqs(bs))))
    except Exception:  # noqa: BLE001 -- unreadable: the earlier behaviour (every waiting request counts)
        return n


#: formhp-pfjoin-1106: the join reserve's counters (the FORMHP-PF-JOIN line) and its line clock
PF_JOIN: Dict[str, Any] = {"passes": 0, "reserved_rows": 0, "reserved_reqs": 0, "joined_reqs": 0, "joined_passes": 0, "unused_passes": 0,
                           "skipped": {}, "t": -1e9, "armed": 0}
PF_JOIN_LINE_S = 60.0


def _pf_join_skip(why: str) -> int:
    sk = PF_JOIN["skipped"]
    sk[why] = int(sk.get(why, 0)) + 1
    return 0


def _join_breaks_graph_price(fit: Any, width: int, rest: int) -> bool:
    """formhp-smallgraph-fix-1108 F1b: CHUNK-FIT priced a ``width``-row pass of the continuation alone at its prefill GRAPH REPLAY's measured growth
    (formhp_chunk_fit.graph_price_bytes: bs=1). A join makes the pass bs >= 2 -> it runs EAGER (formhp_pfgraph._pf_eager_reason), at the eager price.
    True when the width carries a replay price AND its eager price (the price without the replay term: the old small price, the kept pool's credit,
    the staging) does not fit the decision's avail over the hard line -- then the join waits (counted 'graph_priced' on FORMHP-PF-JOIN). Unreadable
    = True (never a join into an unbooked eager pass)."""
    try:
        from flliper.srt import formhp_chunk_fit as _CF

        ctx = _CF.PassPriceCtx.of(getattr(fit, "_pf_ctx", None))
        if ctx is None or ctx.off is not None or _CF.graph_price_bytes(int(width), int(rest), ctx.bks) is None:
            return False
        saved = getattr(fit, "_pf_used", None)
        try:
            raw = fit._need_fn(fit.demand_fit()).raw
        finally:
            fit._pf_used = saved
        eager = _CF._net_of_pool(int(raw(int(width))), int(width), raw) + int(_CF._kv_staging(int(width)))
        return eager > (fit._over_hard() if _CF.soft_line_on() else int(getattr(fit, "_avail", 0) or 0) - _CF.plan_line_mib() * _CF.MIB)   # qwen-1224 (FORMHP-SOFT-LINE): the hard line decides who waits
    except Exception:  # noqa: BLE001
        return True


def pass_join_reserve(self, width: int) -> int:
    """formhp-pfjoin-1106 (item 13a: 81.5 % of the agents' queue wait in 090735 sat on pass phases of ONE request's chunk
    series with a decode seat free; ``reqs=1`` in 76-89 % of the passes): rows of this pass's chunk width the carried continuation leaves to the small
    requests that wait for a free seat, so they run in the SAME pass (one fixed cost, shared) instead of after the whole series.

    Only while a continuation would fill the whole width (a rest that fits leaves room anyway). A request is small when its uncached rows are below the
    rows whose marginal cost equals the pass's measured fixed cost (a / b of the ChunkFit line, no constant); the reserve is the page-ceiled sum of the
    seatable, ungated small requests at the head of the queue (policy order), at most that bound and at most half the width. Unmeasured line = none. Whatever
    the adder cannot admit leaves the reserve unused (counted); a fresh request that would chunk is refused by the adder's one-continuation guard."""
    fit = getattr(self, "_formhp_chunk_fit", None)
    cr = getattr(self, "chunked_req", None)
    if fit is None or cr is None or not envs.FLLIPER_FORMHP_PF_JOIN.get():
        return 0
    from flliper.srt import formhp_places

    if formhp_places.one_prompt(self):   # FORMHP-PLACES: nobody joins a pass of such a model's prompt, no row of it is kept for him
        return 0
    try:   # a world of one only: other ranks follow the host's chunk ends (EXTEND-SET guard) and would not know the reserve
        if not host_is_detached():
            return 0
    except Exception:  # noqa: BLE001
        return 0
    queue = getattr(self, "waiting_queue", None) or ()
    if not queue or width <= 0:
        return 0 if not queue else _pf_join_skip("off_or_no_width")
    page = max(1, int(getattr(self, "page_size", 1) or 1))
    try:
        from flliper.srt import formhp_chunk_fit as _CF
        from flliper.srt import formhp_room_gate as _RG

        rest = _CF.rest_rows(cr)
        if rest < width:
            return _pf_join_skip("rest_fits")      # the continuation leaves room by itself
        if _join_breaks_graph_price(fit, int(width), int(rest)):
            return _pf_join_skip("graph_priced")   # formhp-smallgraph-fix-1108 F1b: a joined pass is bs >= 2 = eager, its eager price does not fit
        line = _CF.chunk_line()
        if line is None or line[1] <= 0:
            return _pf_join_skip("fixed_cost_unmeasured")
        small_rows = float(line[0]) / float(line[1])   # a / b: rows whose marginal cost equals the pass's fixed cost
        seats = room_seats(self)
        if seats <= 0:
            return _pf_join_skip("no_seat")
        gate = None
        try:   # the gate of THIS iteration (chunk_fit_width began its pass just before the adder was built): read, never re-begun
            gate = _RG.get(self)
        except Exception:  # noqa: BLE001 -- no gate: every request counts
            gate = None
        tot, n = 0, 0
        for i, r in enumerate(queue):
            if i >= seats:
                break
            rows = _CF.uncached_rows(r)
            if gate is not None and _RG.blocks(gate, self, r, count=False) is not None:
                continue
            need = -(-int(rows) // page) * page
            if rows >= small_rows or tot + need > small_rows:
                break   # the first request that is not small ends the prefix (the adder would chunk it: refused, it waits)
            tot += need
            n += 1
        if n == 0 or tot < page:
            return _pf_join_skip("no_small_head")
        tot = min(tot, (int(width) // 2) // page * page)
        if tot < page:
            return _pf_join_skip("no_small_head")
        PF_JOIN["passes"] += 1
        PF_JOIN["reserved_rows"] += tot
        PF_JOIN["reserved_reqs"] += n
        PF_JOIN["armed"] = n
        return int(tot)
    except Exception as _e:  # noqa: BLE001 -- a hook never breaks admission
        if not PF_JOIN["skipped"].get("error"):
            logger.warning("FORMHP-PF-JOIN reserve failed: %s: %s (no reserve; counted)", type(_e).__name__, _e)
        return _pf_join_skip("error")


def pf_join_pass_done(reqs: int, rows: int, now: Optional[float] = None) -> None:
    """The prefill pass formed after a reserve: ``reqs`` requests ran in it (more than the continuation = the reserve was used). Standing line every
    PF_JOIN_LINE_S: passes with a reserve, reserved rows / requests, joined requests (the effect), passes whose reserve nobody took, skip reasons."""
    st = PF_JOIN
    if st["armed"]:
        st["armed"] = 0
        if int(reqs) > 1:
            st["joined_passes"] += 1
            st["joined_reqs"] += int(reqs) - 1
        else:
            st["unused_passes"] += 1
    t = time.monotonic() if now is None else float(now)
    if t - float(st["t"]) >= PF_JOIN_LINE_S and (st["passes"] or st["skipped"]):
        st["t"] = t
        logger.info("FORMHP-PF-JOIN passes_with_reserve=%d reserved_rows=%d reserved_reqs=%d joined_reqs=%d joined_passes=%d unused_passes=%d skipped=%s "
                    "(item 13a: while one request's chunk continuation fills the width, the small requests waiting for a free seat get their rows "
                    "reserved out of it and run in the same pass; joined_reqs = requests that did not wait for the rest of the series; "
                    "FLLIPER_FORMHP_PF_JOIN=0 = off)", st["passes"], st["reserved_rows"], st["reserved_reqs"], st["joined_reqs"],
                    st["joined_passes"], st["unused_passes"], dict(st["skipped"]))
        try:
            from flliper.srt import feature_effect as _fe

            _fe.register("pf-join", "requests_joined_per_reserved_pass", 1.0, 1.0, lower_is_better=False,
                         cost="the continuation's chunk is cut by the reserved rows (their marginal cost)",
                         physics_src="a reserved pass admits every small request it reserved for")
            if st["passes"]:
                _fe.observe("pf-join", float(st["joined_reqs"]) / float(st["passes"]))
        except Exception:  # noqa: BLE001 -- an instrument
            pass


#: formhp-pfbundle-1028: seconds between two FORMHP-PF-BUNDLE minute summaries
PF_BUNDLE_SUMMARY_S = 60.0


def pf_bundle_hold(self, chunk_rows: int, now: Optional[float] = None) -> bool:
    """formhp-pfbundle-1028: True = hold this pass's new prefill back so more prompts can join its chunk; the decode runs on.

    A Form B chunk pays a fixed cost whatever its
    width (formb154: the ChunkFit line a = 744 ms + 120.9 ms per 1k tokens; a 1k chunk streams nearly every cold expert), so
    two 1k prompts cost ~1.73 s apart and ~0.99 s in one chunk. formb155 under agent load: 170 of 179 prefill
    batches carried ONE new request (median 957 tokens), the next one came within 1 s in 76 of 178 gaps.

    Waits only when the queue's rows to prefill (``uncached_rows``, the match calc_priority just made) do not fill
    ``chunk_rows`` (the width this host chunks at), a decode runs (the wait is not idle), no chunked prefill is under way and the
    fixed cost is measured (``formhp_chunk_fit.chunk_fixed_ms``, None = no wait). Releases on: full (the rows fill the chunk),
    long (one prompt fills it alone), seat (the queue takes every free decode seat), timeout (waited the fixed cost),
    nodecode / unmeasured / chunked (the reasons not to wait at all). The pattern of sglang's PrefillDelayer (delay state with a
    wall-clock cap, named release reasons), triggered by Form B's own chunk cost instead of a DP queue ratio."""
    if not envs.FLLIPER_FORMHP_PF_BUNDLE.get():
        return False
    queue = getattr(self, "waiting_queue", None) or ()
    t = time.monotonic() if now is None else float(now)
    try:  # formhp-pfbundle2-1103: the measured arrival rate (an instrument failure never stops the scheduler, delta review LOW)
        _pf_arrivals(self).observe(self, queue, int(chunk_rows or 0), t)
    except Exception as _e:  # noqa: BLE001 -- the rate stays as it was, named once
        if not getattr(self, "_pf_arr_err", False):
            self._pf_arr_err = True
            logger.warning("FORMHP-PF-BUNDLE arrival census failed: %s: %s (the rate keeps its last state)", type(_e).__name__, _e)
    if not queue:
        self._pf_bundle_t0 = None
        return False
    reason, rows, fixed_ms = _pf_bundle_reason(self, queue, int(chunk_rows or 0), t)
    t0 = getattr(self, "_pf_bundle_t0", None)
    if reason is None:
        if t0 is None:
            self._pf_bundle_t0 = t
            self._pf_bundle_n0 = len(queue)
            self._pf_bundle_rids0 = {_rid(r) for r in queue}
        _pf_arrivals(self).note_check(t)   # the interval between two hold checks (the first call starts the clock)
        _pf_bundle_note(self, "hold", t)
        return True
    waited_ms = None
    if t0 is not None:
        waited_ms = (t - t0) * 1000.0
        arr = _pf_arrivals(self)
        # formhp-pfbundle3-1103 (delta review B): a join is a SMALL newcomer -- a long prompt that triggers "long" is no bundle gain;
        # the partners' own waits count against the hold (release time - their arrival)
        joins, join_wait_ms = _pf_joins(self, queue, int(chunk_rows or 0), t)
        logger.info("FORMHP-PF-BUNDLE release reason=%s waited_ms=%.0f reqs=%d joins=%d rows=%d width=%d fixed_ms=%s %s "
                    "(prefills joined while the host decoded; the cap is the chunk's measured fixed cost)",
                    reason, waited_ms, len(queue), joins, rows, int(chunk_rows or 0),
                    "-" if fixed_ms is None else f"{fixed_ms:.0f}", arr.describe(t, fixed_ms))
        try:  # formhp-pfbundle2-1103: FEATURE-EFFECT pf-bundle (saved - waited per hold)
            from flliper.srt import formhp_pfbundle_effect as _pbfx

            _pbfx.note_release(waited_ms, joins, fixed_ms, overshoot_ms=(waited_ms - fixed_ms) if fixed_ms else 0.0,
                               reason=reason, join_wait_ms=join_wait_ms)
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        self._pf_bundle_t0 = None
        arr.end_hold()
    elif reason in ("rate", "rate_unmeasured"):
        try:
            from flliper.srt import formhp_pfbundle_effect as _pbfx

            _pbfx.note_skip(reason)
        except Exception:  # noqa: BLE001
            pass
    _pf_bundle_note(self, reason, t, waited_ms=waited_ms, reqs=len(queue))
    return False


def _pf_bundle_reason(self, queue, width: int, t: float):
    """(release reason or None to hold, the queue's rows to prefill, the chunk's fixed ms or None)"""
    from flliper.srt import formhp_chunk_fit as _CF

    if getattr(self, "chunked_req", None) is not None:
        return "chunked", 0, None
    if not live_decode(self):
        return "nodecode", 0, None
    fixed_ms = _CF.chunk_fixed_ms()
    if fixed_ms is None or fixed_ms <= 0.0:
        return "unmeasured", 0, None
    rows_each = [_CF.uncached_rows(r) for r in queue]
    rows = sum(rows_each)
    if width <= 0 or max(rows_each, default=0) >= width:
        return "long", rows, fixed_ms
    if rows >= width:
        return "full", rows, fixed_ms
    try:
        rb = getattr(self, "running_batch", None)
        bs = len(rb.reqs) if rb is not None else 0
        if len(queue) >= int(self.get_num_allocatable_reqs(bs)):
            return "seat", rows, fixed_ms
    except Exception as _e:  # noqa: BLE001 -- unreadable seat count: the seat condition does not hold the prefill back
        logger.warning("FORMHP-PF-BUNDLE seat count unreadable, released: %s: %s", type(_e).__name__, _e)
        return "seat", rows, fixed_ms
    t0 = getattr(self, "_pf_bundle_t0", None)
    if t0 is not None and (t - t0) * 1000.0 >= fixed_ms:
        return "timeout", rows, fixed_ms
    if envs.FLLIPER_FORMHP_PF_BUNDLE_ADAPTIVE.get() and t0 is not None:
        # formhp-pfbundle3-1103 (delta review B): released at the FIRST small partner -- the threshold lambda x F >= 1 below is the
        # one for "wait until the first join, then go" (holding on past a join would charge the partner's wait: threshold 2)
        n_small = _pf_joins(self, queue, width, t)[0]
        if n_small > 0:
            return "join", rows, fixed_ms
    if envs.FLLIPER_FORMHP_PF_BUNDLE_ADAPTIVE.get():
        arr = _pf_arrivals(self)
        lam = arr.rate_per_ms(t)
        if lam is None:
            return "rate_unmeasured", rows, fixed_ms   # no measured arrivals: go at once (conservative seed)
        if lam * float(fixed_ms) < 1.0:
            return "rate", rows, fixed_ms              # fewer than one partner expected within the cap: waiting cannot pay
        if t0 is not None and (t - t0) * 1000.0 + arr.next_check_ms() >= float(fixed_ms):
            return "timeout", rows, fixed_ms           # the next check would land past the cap (230ao3: +219/+345/+574 ms)
    return None, rows, fixed_ms


#: formhp-pfbundle2-1103: gaps between small-prompt arrivals needed before the rate is a measurement
PF_RATE_MIN_GAPS = 3
#: EMA weight of a new inter-arrival gap
PF_RATE_EMA = 0.2
#: formhp-pfbundle3-1103: two arrivals seen closer than this were seen in the same scheduler pass -- no gap sample
PF_SAME_PASS_MS = 1.0


def _rid(r: Any) -> Any:
    return getattr(r, "rid", None) or id(r)


def _pf_joins(self: Any, queue: Any, width: int, t: float) -> "tuple":
    """formhp-pfbundle3-1103: (small newcomers since the hold started, their summed wait in ms up to ``t``)."""
    rids0 = getattr(self, "_pf_bundle_rids0", None) or set()
    arr = _pf_arrivals(self)
    n, wait = 0, 0.0
    try:
        from flliper.srt import formhp_chunk_fit as _CF

        for r in queue:
            rid = _rid(r)
            if rid in rids0 or (width > 0 and _CF.uncached_rows(r) >= width):
                continue
            n += 1
            wait += max(0.0, (t - float(arr.t_arr.get(rid, t))) * 1000.0)
    except Exception:  # noqa: BLE001 -- unreadable: no join credited
        return 0, 0.0
    return n, wait


class _PfArrivals:
    """formhp-pfbundle2-1103: the arrival process of SMALL prompts (uncached rows below the chunk width) while the host decodes --
    the partners a bundle hold waits for. Measured from inter-arrival gaps (both ends beside a running decode), EMA over the boot;
    the open gap since the last arrival bounds the rate from above (a stream that stopped is not priced by its old pace). Also the
    interval between two hold checks (the scheduler passes), so a hold ends at its cap instead of one pass after it."""

    def __init__(self) -> None:
        self.seen: set = set()
        self.t_arr: Dict[Any, float] = {}
        self.t_last: Optional[float] = None
        self.gap_ms: Optional[float] = None
        self.gaps = 0
        self.arrivals = 0
        self.check_t: Optional[float] = None
        self.check_ms: Optional[float] = None
        self.check_max_ms = 0.0

    def observe(self, sched: Any, queue: Any, width: int, t: float) -> None:
        cur = set()
        new_small = 0
        new_rids = []
        try:
            from flliper.srt import formhp_chunk_fit as _CF

            for r in queue:
                rid = _rid(r)
                cur.add(rid)
                if rid not in self.seen and (width <= 0 or _CF.uncached_rows(r) < width):
                    new_small += 1
                    new_rids.append(rid)
        except Exception:  # noqa: BLE001 -- an unreadable request: no arrival counted
            pass
        self.seen = cur
        for rid in [x for x in self.t_arr if x not in cur]:
            self.t_arr.pop(rid, None)
        for rid in new_rids:
            self.t_arr[rid] = t
        # formhp-pfbundle3-1103 (delta review B, MED): the arrival process of small prompts is measured at every arrival, with or
        # without a decode -- a quiet stretch is a long gap that ages the EMA (was: dropped, and the old burst pace stood after it);
        # several arrivals seen in the same pass count as arrivals but give no 0-ms gap (the pass, not the stream, made them equal)
        if new_small:
            self.arrivals += new_small
            if self.t_last is not None:
                g = (t - self.t_last) * 1000.0
                if g >= PF_SAME_PASS_MS:
                    self.gap_ms = g if self.gap_ms is None else (1.0 - PF_RATE_EMA) * self.gap_ms + PF_RATE_EMA * g
                    self.gaps += 1
            self.t_last = t

    def rate_per_ms(self, t: float) -> Optional[float]:
        if self.gap_ms is None or self.gaps < PF_RATE_MIN_GAPS:
            return None
        m = float(self.gap_ms)
        if self.t_last is not None:
            m = max(m, (t - self.t_last) * 1000.0)   # the open gap: no faster than what is seen now
        return 1.0 / max(m, 1e-3)

    def note_check(self, t: float) -> None:
        if self.check_t is not None:
            d = max(0.0, (t - self.check_t) * 1000.0)
            self.check_ms = d if self.check_ms is None else 0.7 * self.check_ms + 0.3 * d
            self.check_max_ms = max(self.check_max_ms * 0.9, d)
        self.check_t = t

    def next_check_ms(self) -> float:
        """The expected time to the next hold check: the larger of the EMA and the decaying max of recent intervals."""
        return max(float(self.check_ms or 0.0), float(self.check_max_ms))

    def end_hold(self) -> None:
        self.check_t = None

    def describe(self, t: float, fixed_ms: Optional[float]) -> str:
        lam = self.rate_per_ms(t)
        if lam is None:
            return f"rate=unmeasured(gaps={self.gaps}/{PF_RATE_MIN_GAPS})"
        lf = lam * float(fixed_ms or 0.0)
        return (f"rate_per_s={lam * 1000.0:.2f} lambda_x_fixed={lf:.2f} next_check_ms={self.next_check_ms():.0f} "
                f"gaps={self.gaps}")


def _pf_arrivals(self) -> _PfArrivals:
    a = getattr(self, "_pf_arrivals_st", None)
    if a is None:
        a = self._pf_arrivals_st = _PfArrivals()
    return a


def _pf_bundle_note(self, what: str, t: float, waited_ms: Optional[float] = None, reqs: int = 0) -> None:
    """counts holds and releases; one FORMHP-PF-BUNDLE minute summary per PF_BUNDLE_SUMMARY_S"""
    st = getattr(self, "_pf_bundle_stats", None)
    if st is None:
        st = self._pf_bundle_stats = {"t": t, "hold": 0, "bundles": 0, "waited_ms": 0.0, "reqs": 0, "why": {}}
    if what == "hold":
        st["hold"] += 1
    else:
        st["why"][what] = st["why"].get(what, 0) + 1
        if waited_ms is not None:
            st["bundles"] += 1
            st["waited_ms"] += waited_ms
            st["reqs"] += reqs
    if t - st["t"] >= PF_BUNDLE_SUMMARY_S:
        b = st["bundles"]
        logger.info("FORMHP-PF-BUNDLE minute holds=%d bundles=%d waited_ms_mean=%s reqs_mean=%s %s",
                    st["hold"], b, f"{st['waited_ms'] / b:.0f}" if b else "-", f"{st['reqs'] / b:.1f}" if b else "-",
                    " ".join(f"{k}={v}" for k, v in sorted(st["why"].items())) or "releases=0")
        self._pf_bundle_stats = {"t": t, "hold": 0, "bundles": 0, "waited_ms": 0.0, "reqs": 0, "why": {}}


def _room_min_rows() -> int:
    from flliper.srt.formhp_chunk_fit import ROOM_MIN_ROWS

    return int(ROOM_MIN_ROWS)


def _room_converge(self, fit, width: int, rem: int, dec: bool, n_long: int, first_rem, more) -> int:
    """formhp-roomconverge-1102: after a lend and its re-decide, top the lend up against the card AS IT IS NOW and re-decide, at
    most :func:`_room_converge_steps` times, until the width reaches what the lend was for (the rest, at most the fit's cap). The
    lend was priced against the card before it (the grow moves avail, the kept-pool credit and the measured line): 230z3 restart
    "give 1519 MiB for a 512-row chunk (fits 64, remaining 490)" -> re-decide 192 rows. Returns the width."""
    want_w = min(int(rem), int(getattr(fit, "cap", rem) or rem))
    for step in range(_room_converge_steps()):
        if int(width) >= want_w or not getattr(fit, "last_room_grow", False):
            break
        wb = int(width)
        fit.room(wb, rem, decoding=dec, decode_live=live_decode(self), long_queued=n_long >= 2, pass_width=wb,
                 first_rem=first_rem)
        if not getattr(fit, "last_room_grow", False):
            break
        _after_room(self, fit)
        width = fit.decide(self.forward_ct, first_rem=first_rem, more_waiting=more)
        logger.info("FORMHP-CHUNK-ROOM converge step %d: topped up against the card as it is now: %d -> %d rows (for %d, "
                    "remaining %d)", step + 1, wb, int(width), want_w, int(rem))
        if int(width) <= wb:
            break
    return int(width)


def _room_converge_steps() -> int:
    """formhp-roomconverge-1102 ``FLLIPER_FORMHP_ROOM_CONVERGE_STEPS`` (default 2; 0 = one lend priced before it, as before)."""
    import os

    try:
        return max(0, int(str(os.environ.get("FLLIPER_FORMHP_ROOM_CONVERGE_STEPS", "") or "2").strip()))
    except ValueError:
        return 2


def first_request_eager_inputs(self) -> bool:
    """formhp-smallgraph-1108 review A1: the pass's first request (the chunked continuation, else the head of the queue) carries multimodal inputs or
    input embeds -- the prefill graph runner refuses those (``not replayable``). Unreadable = True."""
    try:
        r = self.chunked_req
        if r is None:
            wq = list(self.waiting_queue or ())
            r = wq[0] if wq else None
        if r is None:
            return False
        return getattr(r, "multimodal_inputs", None) is not None or getattr(r, "input_embeds", None) is not None
    except Exception:  # noqa: BLE001
        return True


#: nemochonk-1219 (p8): head matches the room hook made itself (``made``, their summed ms), failures (named once) -- FORMHP-HEAD-MATCH
HEAD_MATCH: Dict[str, Any] = {"made": 0, "ms": 0.0, "failed": 0, "said": False}


def head_match_ahead(self) -> bool:
    """nemochonk-1219 (p8): the first waiting request gets its prefix match BEFORE the pass's width and room are decided, when no match was ever made
    for it. ``formhp_chunk_fit.uncached_rows`` reads "the match of the last schedule pass ... without one the whole prompt counts", and on this host
    nothing makes one before the adder: ``calc_priority`` matches only under a cache-aware policy (the boots run fcfs; ``supports_fast_match_prefix()``
    is False on every tree), the head's pulled-forward match (``Scheduler._local_head_prefix_matches``) sits behind the one-rank return of
    ``_update_uniform_pool_budget``, and the enqueue's match (``_prefetch_kvcache`` -> ``init_next_round_input``) runs only with the hierarchical
    cache's storage -- the Qwen operation's boots have it ("give 3840 MiB (was 1500) for a 1728-row chunk (fits 64, remaining 1707)" for prompt=12395
    matched=10688, 19.12.), a boot without it does not. Device 20.12., Mistral Large 5 under the K/V ladder,
    every follow-up turn of a 253k conversation: "CHUNK-ROOM host expert slots give 2605
    MiB (was 0) for a 4096-row chunk (fits 192, remaining 253026)" -> "KVELASTIC grow ... demoted=840 ... ms=194.2", "KV-WAIT kind=chunk ms=194.2 ...
    why=room" -> "REPREFILL ... prompt=253026 ... matched=252928 ... computed=98" -> "VRAMHAUS ... ev=room_return span_ms=248.2 ... rows=840": a room
    for 253 026 rows bought and returned around a 98-row pass, 12 x in the boot (4.5-9.2 s a turn instead of 1.4-2.3).

    The match is the one the admission makes a moment later (``schedule_policy.match_prefix_for_req(tree, req, include_req=True)``: the call of the
    pulled-forward head vote; no lock taken, the admission's own ``init_next_round_input`` runs as before and decides). Only a request that was never
    matched (``last_node`` None) and only the head; a chunked request has its exact rest. -> True when a match was made. Never raises."""
    try:
        if getattr(self, "chunked_req", None) is not None:
            return False
        wq = getattr(self, "waiting_queue", None)
        if not wq:
            return False
        req = wq[0]
        if getattr(req, "last_node", None) is not None:
            return False   # a match stands (an earlier pass / the enqueue's): uncached_rows reads it
        tree = getattr(self, "tree_cache", None)
        if tree is None or not hasattr(tree, "match_prefix"):
            return False
        from flliper.srt.managers.schedule_policy import match_prefix_for_req

        t0 = time.perf_counter()
        match_prefix_for_req(tree, req, include_req=True)
        req._formhp_matched_at = match_stamp(self)        # qwen-1224: (match_again has nothing to add)
        ms = (time.perf_counter() - t0) * 1e3
        HEAD_MATCH["made"] = int(HEAD_MATCH["made"]) + 1
        HEAD_MATCH["ms"] = float(HEAD_MATCH["ms"]) + ms
        if not HEAD_MATCH["said"]:
            HEAD_MATCH["said"] = True
            try:
                n = len(req.origin_input_ids) + len(getattr(req, "output_ids", None) or ())
                dev = len(req.prefix_indices) if getattr(req, "prefix_indices", None) is not None else 0
            except TypeError:
                n = dev = 0
            logger.info("FORMHP-HEAD-MATCH ON: the first waiting request is matched before the pass's width and room are decided when no match was made "
                        "for it (first: prompt=%d device=%d host=%d in %.2f ms; the room is sized by the rows left to prefill, not by the prompt; once per "
                        "boot, counted: formhp_scheduler_hooks.HEAD_MATCH; nemochonk-1219 p8)", n, dev, int(getattr(req, "host_hit_length", 0) or 0), ms)
        return True
    except Exception as exc:  # noqa: BLE001 -- the forecast as before (the whole prompt counts), named once
        HEAD_MATCH["failed"] = int(HEAD_MATCH["failed"]) + 1
        if int(HEAD_MATCH["failed"]) == 1:
            logger.warning("FORMHP-HEAD-MATCH failed: %s: %s (named once per boot, counted; the room hook counts the whole prompt as before)",
                           type(exc).__name__, exc)
        return False


AGAIN_ENV = "FLLIPER_FORMHP_MATCH_AGAIN"


def match_again_on() -> bool:
    return str(os.environ.get(AGAIN_ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def match_stamp(self) -> Tuple[int, ...]:
    """What can have brought another prompt's tokens into the tree by now, noted beside the match of a request's arrival: the forwards launched, the rounds of the decode RUN, the passes whose result has not been
    taken in -- a prompt that ends in a pass enters the tree with its result --, and how much of the half-read prompt is in the tree.

    The first two alone say "nothing has happened" to whoever came WHILE the pass ran that computes his beginning, and to him the match matters most. Device 25.12.2026: "TAKEN ... matched=7744 ... it computes 244
    tokens" for a pass sized for all of his 7 988 ("CHUNK-EVEN rest=7988", 760 MiB of experts lent on top, 139 ms), in each of the 14 pairs.

    A tree that knows itself whether anything has come or gone says so (``changed``: mem_cache/state_radix_cache). Beside other conversations a prompt waits some ten rounds for its rows, and was matched anew in each of them."""
    changed = getattr(getattr(self, "tree_cache", None), "changed", None)
    if callable(changed):
        return changed()
    try:
        rounds = int(_run_rounds(self) or 0)
    except Exception:  # noqa: BLE001 -- no RUN here
        rounds = 0
    read = getattr(getattr(self, "chunked_req", None), "prefix_indices", None)
    return int(getattr(self, "forward_ct", 0) or 0), rounds, len(getattr(self, "result_queue", None) or ()), 0 if read is None else len(read)


def _on_its_way(tree: Any, req: Any) -> bool:
    """Does a part of ``req``'s beginning still come from the disk? The span its read was registered for (``_prefetch_span_tokens``) does not say so: it is stamped at the arrival and never taken back, so with a store
    behind the cache nobody was matched again at all (not one FORMHP-MATCH-AGAIN line in eleven starts). The tree's register of the reads under way does, and the store's answer: it holds nothing = nothing comes."""
    if getattr(req, "_prefetch_owed", None) or int(getattr(req, "_l3d_depth", 0) or 0) > 0:
        return True
    if int(getattr(req, "_prefetch_span_tokens", 0) or 0) <= 0:
        return False
    if getattr(req, "prefetch_deferred", None) is not None:
        return True                                                             # it is asked for once more
    read = (getattr(tree, "ongoing_prefetch", None) or {}).get(getattr(req, "rid", None))
    return read is not None and getattr(getattr(read, "operation", None), "probed_hit_tokens", None) != 0


def match_again(self) -> int:
    """qwen-1224 (FORMHP-MATCH-AGAIN): the pass's width and room are never decided by an old match, in neither direction.

    WHY. A request is matched against the tree when it comes. One that shares its beginning with the prompt that is being read just then finds nothing; when its turn comes the beginning is in the tree, but every
    forecast of the pass (:func:`formhp_chunk_fit.uncached_rows`) still read the match of its arrival. On the Qwen: "CHUNK-ROOM host expert slots give 3800 MiB (was 3) for a 7744-row chunk (fits
    640, remaining 7728)" for "REPREFILL ... prompt=7728 ... matched=7488 ... computed=240": 278 ms of the scheduler's thread, 1 440 experts to the CPU (the pass of 240 rows took 440 ms), 282 ms more until the
    decode went on. 17 passes in one run (4.1 s of loans), 8 in another. The other way round a beginning that has left the tree meanwhile counted as there, and the pass was cut into pieces for want of a room.

    Every request that can be seated in this pass, if a forward or a decode round ran since its last match, or if it never had one (the head's: :func:`head_match_ahead`). None whose prefix is on its way from the
    disk: its target counts, and its read hangs on the nodes of its match. The match is the admission's own (``match_prefix_for_req``), 0.1 to 1 ms. -> how many were matched. Never raises."""
    done = 0
    try:
        wq, tree = getattr(self, "waiting_queue", None), getattr(self, "tree_cache", None)
        if not wq or tree is None or not hasattr(tree, "match_prefix") or not match_again_on():
            return 0
        from flliper.srt.formhp_chunk_fit import uncached_rows
        from flliper.srt.managers.schedule_policy import match_prefix_for_req

        now = match_stamp(self)
        for req in list(wq[:room_seats(self)]):
            if getattr(req, "last_node", None) is not None and getattr(req, "_formhp_matched_at", None) == now:
                remind = getattr(tree, "remind", None)       # (.. of a tree that says itself whether anything has changed: the rest of what a match does)
                if not callable(remind) or remind(req):
                    continue
            if _on_its_way(tree, req):
                continue
            t0, before = time.perf_counter(), uncached_rows(req)
            match_prefix_for_req(tree, req, include_req=True)
            req._formhp_matched_at = now
            after, ms = uncached_rows(req), (time.perf_counter() - t0) * 1e3
            done += 1
            HEAD_MATCH["again"] = int(HEAD_MATCH.get("again", 0)) + 1
            if after != before:
                HEAD_MATCH["again_other"] = int(HEAD_MATCH.get("again_other", 0)) + 1
                logger.info("FORMHP-MATCH-AGAIN rid=%s: %d rows to read, by the match of its arrival %d (%s; %.2f ms; the room and the width of the pass are decided for the rest; %d looks, %d of them found another "
                            "figure; %s=0 = the arrival's match, as before)", str(getattr(req, "rid", "?"))[:32], after, before,
                            "another request's pass brought the beginning into the tree" if after < before else "part of the beginning has left the tree since", ms, HEAD_MATCH["again"], HEAD_MATCH["again_other"], AGAIN_ENV)
    except Exception as exc:  # noqa: BLE001 -- the forecast as before (the arrival's match counts), named once
        HEAD_MATCH["failed"] = int(HEAD_MATCH["failed"]) + 1
        if int(HEAD_MATCH["failed"]) == 1:
            logger.warning("FORMHP-MATCH-AGAIN failed: %s: %s (named once per boot, counted; the room hook reads the arrival's match as before)", type(exc).__name__, exc)
    return done


TWIN_ROOM_ENV = "FLLIPER_FORMHP_TWIN_ROOM"
#: requests a pass was not made larger for / their rows
TWIN_ROOM: Dict[str, Any] = {"n": 0, "rows": 0}


def twin_room_on() -> bool:
    return str(os.environ.get(TWIN_ROOM_ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def twins_behind(self) -> Dict[int, Tuple[Any, int]]:
    """qwen-1224 (FORMHP-TWIN-ROOM): ``{id(request): (its twin, the twin's rows)}`` of the waiting requests the adder puts back in the coming
    pass because a request in front of them computes their beginning (``pdflip.d_twin_pass``, PDFLIP-D-TWIN-PASS).

    WHY. The forecasts of a pass counted everybody a seat is free for. Two prompts of 7 808 and 7 995 rows with the same beginning: "CHUNK-ROOM rest for the sum: 15803 rows", 6 080 MiB lent,
    2 304 experts to the CPU, 785 ms of the scheduler's thread (136 to 250 ms for one prompt) -- and the pass computed 7 808 rows, the second one waited behind it.

    Asked of the rule itself (``put_back_for_sure``), and only what holds whatever width the pass gets: whoever may ride counts whole, as before. The callers keep the longest single rest and
    add what the one behind has more than its twin, so the room is enough for either of the two alone. {} when nobody shares anything, switched off or unreadable."""
    out: Dict[int, Tuple[Any, int]] = {}
    try:
        cr, wq = self.chunked_req, list(getattr(self, "waiting_queue", None) or ())
        if len(wq) + (cr is not None) < 2 or not twin_room_on():
            return out
        from flliper.srt.formhp_chunk_fit import fill_rows, rest_rows, uncached_rows
        from flliper.srt.pdflip import d_twin_pass

        if not d_twin_pass.enabled():
            return out
        ahead, page = [], max(1, int(getattr(self, "page_size", 1) or 1))
        if cr is not None:
            ahead.append((cr, len(cr.prefix_indices), rest_rows(cr)))
        for req in wq[:max(0, room_seats(self))]:
            rows = int(uncached_rows(req))
            i = d_twin_pass.put_back_for_sure(req, fill_rows(req) - rows, ahead, page)
            if i is None:
                ahead.append((req, fill_rows(req) - rows, rows))
                continue
            out[id(req)] = (ahead[i][0], int(ahead[i][2]))
            TWIN_ROOM["n"] += 1
            TWIN_ROOM["rows"] += rows
            if TWIN_ROOM["n"] <= 20 or TWIN_ROOM["n"] % 200 == 0:
                logger.info("FORMHP-TWIN-ROOM n=%d rid=%s waits behind rid=%s in the coming pass, which computes their common beginning: no room is lent for its %d rows beside that one's %d "
                            "(%s=0 = for both, as before)", TWIN_ROOM["n"], str(getattr(req, "rid", "?"))[:32], str(getattr(ahead[i][0], "rid", "?"))[:32], rows, int(ahead[i][2]), TWIN_ROOM_ENV)
    except Exception as exc:  # noqa: BLE001 -- everybody counts whole, as before; named once
        if not TWIN_ROOM.get("said"):
            TWIN_ROOM["said"] = True
            logger.warning("FORMHP-TWIN-ROOM failed: %s: %s (every waiting request counts whole, as before; named once)", type(exc).__name__, exc)
        return {}
    return out


def pass_shape_forecast(self, behind: Optional[Dict[int, Any]] = None):
    """formhp-pleconv-1028: ``(first_rem, more_waiting)`` of the coming prefill pass for FORMHP-CHUNK-FIT -- the rows its first
    request still has to prefill (the chunked request's rest, else the first waiting request's uncached rows; None when
    nothing waits) and whether another request can be seated behind it (the adder fills the chunk's rest with it). A pass whose
    first request ends inside the chunk while another waits carries more than one request (formb126 #969 EXTENT 8795 + 1024
    rows). A forecast: a gate may still refuse the second request (the pass then simply has the priced width)."""
    try:
        from flliper.srt.formhp_chunk_fit import rest_rows, uncached_rows

        cr = self.chunked_req
        wq = list(self.waiting_queue or ())
        seats = room_seats(self)
        # qwen-1224 (FORMHP-TWIN-ROOM): one that waits behind its twin (``behind``: twins_behind) is not in this pass
        riders = sum(1 for r in wq[:max(0, seats)] if not behind or id(r) not in behind)
        if cr is not None:
            return int(rest_rows(cr)), riders >= 1
        if not wq:
            return None, False
        return int(uncached_rows(wq[0])), riders >= 2
    except Exception:  # noqa: BLE001 -- unreadable: no forecast (the floor as before)
        return None, False


def pass_more_rows(self, more: Optional[Dict[int, Any]] = None) -> list:
    """formhp-tailsum-1103: the uncached rows of the waiting requests the coming pass could seat BEHIND its first request, in queue order,
    at most the free seats (``room_seats``) -- the "rest for the sum" the deadline's tail rule may take into one pass. [] when unreadable."""
    try:
        from flliper.srt.formhp_chunk_fit import uncached_rows

        wq = list(self.waiting_queue or ())
        seats = int(room_seats(self))
        behind = wq if self.chunked_req is not None else wq[1:]
        if self.chunked_req is None:
            seats -= 1          # the first waiting request takes a seat itself
        return [int(uncached_rows(r)) for r in behind[:max(0, seats)] if not more or id(r) not in more]   # qwen-1224: ``more`` = twins_behind: those wait for their twin's pass
    except Exception:  # noqa: BLE001 -- unreadable: no sum (the head's rest alone, as before)
        return []


def pass_prefix_forecast(self) -> int:
    """formhp-oom229d-1101: the context the coming prefill pass's first request already has in the cache (the chunked request's
    prefix, else the first waiting request's rows minus its uncached rows; 0 when nothing waits or unreadable) -- CHUNK-FIT's pool
    price adds the QSA logits at ``prefix + rows`` (formhp_pfpool.context_term_bytes)."""
    try:
        cr = self.chunked_req
        if cr is not None:
            return max(0, int(len(cr.prefix_indices)))
        wq = list(self.waiting_queue or ())
        if not wq:
            return 0
        from flliper.srt.formhp_chunk_fit import fill_rows, uncached_rows

        return max(0, fill_rows(wq[0]) - int(uncached_rows(wq[0])))
    except Exception:  # noqa: BLE001 -- unreadable: no prefix (the context term prices the rows' own context)
        return 0


def pass_table_read(self) -> Optional[int]:
    """qwen-1224 (FORMHP-PIECE): for how many tokens of the coming pass's first request the PLE table is read already (qwen4_exp_ple_ahead.table_read); None = it sets no limit (another model) or unreadable."""
    try:
        from flliper.srt.models import qwen4_exp_ple_ahead as _pa

        req = self.chunked_req if self.chunked_req is not None else list(self.waiting_queue or ())[0]
        return _pa.table_read(str(getattr(req, "rid", "")), pass_prefix_forecast(self))
    except Exception:  # noqa: BLE001 -- unreadable: the gathers read what is missing, as ever
        return None


def pass_staging_forecast(self):
    """formhp-kvstream-review9-1102 (MUST 2): ``[(prefix, rows_left), ...]`` of the requests that may be seated in the coming prefill pass -- the chunked request
    (its prefix, its rest), then the first waiting ones the seats allow (their cached prefix = prompt - uncached rows, their uncached rows). A streamed pool's
    staged extend stages every one of them; CHUNK-FIT prices the largest (formhp_kvstream.staging_need_bytes). [] when nothing waits or unreadable."""
    try:
        from flliper.srt.formhp_chunk_fit import uncached_rows

        out = []
        cr = self.chunked_req
        wq = list(self.waiting_queue or ())
        seats = room_seats(self)
        from flliper.srt.formhp_kvstream import req_end_len  # formhp-stagepersist-1103 (G2): the SAME end length the backend's ForwardBatch.kvs_end_lens carries

        if cr is not None:
            out.append((int(len(cr.prefix_indices)), int(req_end_len(cr) - len(cr.prefix_indices))))
            take = max(0, seats)
        else:
            take = max(1, seats)
        for req in wq[:take]:
            unc = int(uncached_rows(req))
            out.append((max(0, int(req_end_len(req)) - unc), unc))
        return out
    except Exception:  # noqa: BLE001 -- unreadable: no request list (the first request alone)
        return []


def _host_user_reserve_mib(sa, rank: int = 0) -> int:
    """formhp-keepverify-1028: ``--rank-user-reserve-mib`` of this rank (the string "640,0,0" or a scalar; the parse of
    ``ModelRunner._formhp_user_reserve_mib``, which the scheduler process does not hold). 0 when unset / unreadable."""
    raw = getattr(sa, "rank_user_reserve_mib", None)
    try:
        from flliper.srt.mem_ledger.terms import USER_RESERVE_UNSET

        if raw is None or str(raw) == str(USER_RESERVE_UNSET):
            return 0
    except Exception:  # noqa: BLE001
        if raw is None:
            return 0
    try:
        if isinstance(raw, (list, tuple)):
            parts = [int(p) for p in raw]
        else:
            parts = [int(p) for p in str(raw).split(",") if str(p).strip()]
        if not parts:
            return 0
        if len(parts) == 1:
            return max(0, parts[0])
        return max(0, parts[rank] if 0 <= rank < len(parts) else max(parts))
    except (TypeError, ValueError):
        return 0


def register_decode_verify_geometry(self) -> None:
    """formhp-keepverify-1028: hands ``formhp_chunk_fit`` the decode's sampling-verify geometry once (``self`` is the
    Scheduler): seats = max running requests, verify rows per seat = ``speculative_num_draft_tokens`` (the DFLASH block,
    ``DFlashWorkerV2.block_size``; 1 without speculation), vocab = the target model's. Named once; unreadable = not booked."""
    from flliper.srt import formhp_chunk_fit as CF

    try:
        sa = getattr(self, "server_args", None)
        seats = int(getattr(self, "max_running_requests", 0) or getattr(sa, "max_running_requests", 0) or 0)
        spec = getattr(sa, "speculative_algorithm", None)
        rows = int(getattr(sa, "speculative_num_draft_tokens", 0) or 0) if spec else 1
        vocab = int(getattr(getattr(self, "model_config", None), "vocab_size", 0) or 0)
        CF.set_decode_verify_geometry(seats, max(1, rows), vocab)
        CF.set_user_reserve_mib(_host_user_reserve_mib(sa, int(getattr(self, "tp_rank", 0) or 0)))
        # formhp-surplus3-1109 (delta review A5): the fact "a prefill can START now" (a chunked request, or a waiting request the gate admits AND a seat takes) for the surplus event -- registered
        # once, asked only at an event from this thread (a full waiting queue with every seat taken is no reason to keep the surplus idle)
        CF.set_prefill_startable(lambda: prefill_can_start(self))
        # formhp-surplus5-1110 (D1-Rest): "the decode RUN owns the batch" (the question ``loop_step`` asks) for the surplus events -- registered once
        from flliper.srt import formhp_kv_elastic as _KE

        _KE.set_run_owns_batch(lambda: (lambda st: st is not None and st.active())(self.__dict__.get("_cxxrun")))
        logger.info("FORMHP-KEEP-VERIFY sampling verify booked %d MiB = %d seats x %d rows x %d vocab x 4 B x %d copies "
                    "(the chunk room's hand-back keeps it beside near-OOM %d MiB + the decode cache + swap staging %d MiB + "
                    "user reserve %d MiB)", CF.decode_verify_bytes() >> 20, seats, max(1, rows), vocab, CF.VERIFY_PROB_COPIES,
                    CF.NEAR_OOM_MIB, CF.handback_stage_bytes() >> 20, CF.user_reserve_bytes() >> 20)
    except Exception as exc:  # noqa: BLE001 -- named; nothing booked
        logger.warning("FORMHP-KEEP-VERIFY geometry not read (%s: %s): the sampling verify is not booked", type(exc).__name__,
                       exc)


def adder_chunk_rows(self, rows: int) -> int:
    """formhp-seatbundle-1108 Fix 2b (``FLLIPER_FORMHP_ROOM_SUM_ADDER_UNITS``, default on): a waiting request's rows in the unit the PrefillAdder charges its chunk
    budget with -- the computed rows under Fix 2a (``FLLIPER_FORMHP_CHUNK_CHARGE_COMPUTED``), else the page-CEILED rows (schedule_policy.ceil_paged_tokens). The
    room's rest sum and its saved-chunks deadband (formhp_chunk_fit.saved_chunks) then count the passes the adder really needs: 230v7m pass 243 summed 4 x 32 = 128
    rows (saves 1 < 2, no lend) while the page-ceiled adder needed 4 x 64 = 256 (four 64-row passes). Off: the uncached rows as before."""
    rows = int(rows)
    try:
        if not bool(envs.FLLIPER_FORMHP_ROOM_SUM_ADDER_UNITS.get()):
            return rows
        if bool(envs.FLLIPER_FORMHP_CHUNK_CHARGE_COMPUTED.get()):
            return rows
    except Exception:  # noqa: BLE001 -- env layer not up: the uncached rows
        return rows
    page = max(1, int(getattr(self, "page_size", 1) or 1))
    return -(-rows // page) * page


def room_rest_sum(self, rem_max: int, rem_sum: int) -> int:
    """formhp-basaltpf-1029 ROOM FOR THE SUM: the rest the chunk room is lent for -- the sum of the chunked rest and the seatable,
    ungated waiting requests' rows (``rem_sum``), at most ``--max-prefill-tokens`` (the adder's multi-request ceiling) and never
    below the longest single rest (``rem_max``, the old target). ``FLLIPER_FORMHP_ROOM_SUM=0``: ``rem_max`` (A/B)."""
    rem_max, rem_sum = int(rem_max), int(rem_sum)
    try:
        if not bool(envs.FLLIPER_FORMHP_ROOM_SUM.get()):
            return rem_max
    except Exception:  # noqa: BLE001 -- env layer not up: the switch's default (on)
        pass
    mpt = int(getattr(self, "max_prefill_tokens", 0) or 0)
    ceil = max(rem_max, mpt) if mpt > 0 else rem_max
    out = max(rem_max, min(rem_sum, ceil))
    if out > rem_max:
        said = (rem_max, out)
        if getattr(self, "_formhp_room_sum_said", None) != said:
            self._formhp_room_sum_said = said
            logger.info("FORMHP-CHUNK-ROOM rest for the sum: %d rows (longest single %d, sum %d, max-prefill-tokens %d) -- the "
                        "adder fills one pass with every seatable request", out, rem_max, rem_sum, mpt)
    return out


def park_width(self, raw_width: int) -> int:
    """formhp-chainpark-1110: the width a PARKED pass reports -- the chain's last decided width (``ChunkFit.last_width``, set at the end of every
    ``chunk_fit_width`` that ran the decide), at most ``raw_width``, at least one page, NEVER 0 and never the unchecked raw width (a fit that
    never decided = one page: the parked continuation takes no tokens, a fresh request is refused by the adder). One attribute read; no decide."""
    page = max(1, int(getattr(self, "page_size", 1) or 1))
    raw = int(raw_width or 0)
    fit = getattr(self, "_formhp_chunk_fit", None)
    last = int(getattr(fit, "last_width", 0) or 0) if fit is not None else 0
    w = min(raw, last) if (raw > 0 and last > 0) else max(page, last)
    return max(page, int(w))


def pf2b_others_hold(self) -> Optional[Tuple[str, Dict[str, Any]]]:
    """formhp-pf2b-othershold-1127 (291): ``(gate, numbers)`` while a PF2b attempt stands for the carried request -- the admission loop defers
    every waiting request at this pass (formhp_pf2b_exec.others_hold). None = admission as before (also: PF2b not loaded). Never raises."""
    try:
        x = sys.modules.get("flliper.srt.formhp_pf2b_exec")
        return x.others_hold(self) if x is not None else None
    except Exception:  # noqa: BLE001 -- unknown: admission as before
        return None


def pf2b_others_hold_note(self, n_waiting: int) -> None:
    try:
        x = sys.modules.get("flliper.srt.formhp_pf2b_exec")
        if x is not None:
            x.others_hold_note(self, int(n_waiting))
    except Exception:  # noqa: BLE001
        pass


def seat_for_the_short(self, width: int) -> float:
    """qwen-ruecknahme-1223 (SCHEDULER_RULES R2): a long prompt is half read and a SHORT request (formhp_short_first's own word: at most ``rows_frac`` of a pass) waits for a seat that is just
    being mapped: this pass waits for it (``formhp_seats.wait_for_map``, 139-331 ms on the device, bounded). Before the pass's forecasts, so that width, room and staging know the request.
    -> ms waited. Never raises."""
    try:
        wq = getattr(self, "waiting_queue", None)
        if getattr(self, "chunked_req", None) is None or not wq:
            return 0.0
        from flliper.srt import formhp_seats as _fs
        from flliper.srt import formhp_short_first as _sf
        from flliper.srt.formhp_chunk_fit import uncached_rows

        heads = list(wq)[: _sf.scan_max()]
        if not _sf.on() or not any(0 < int(uncached_rows(r)) <= _sf.rows_frac() * int(width) for r in heads):
            return 0.0
        if room_seats(self) - 1 >= len(heads) or int(self.get_num_allocatable_reqs(len(self.running_batch.reqs), 1)) - 1 >= len(heads):
            return 0.0      # a seat for each beside the long prompt's own (``room_seats`` is the ask itself: running + waiting above the granted seats, and at most the number that waits)
        return float(_fs.wait_for_map())
    except Exception:  # noqa: BLE001 -- unreadable: the pass goes as before, the request is in the next one
        return 0.0


#: FORMHP-SHORT-REST: the most rows a pass reads whose width is known before anything is worked out. Up to 64 it runs in the decode window's buffers, 96 and 128 are the narrowest recorded prompt passes
SHORT_REST_ENV, SHORT_REST_ROWS = "FLLIPER_FORMHP_SHORT_REST", 128
#: .. and where no prompt pass is recorded: any width is as good as another then. DeepSeek-V4.1, start 90: 194 passes of 65 to 512 rows were sized in 21 ms on average, the 5 whose width was known in 2.5, and everybody who
#: decodes stood meanwhile. (The edges are those of the table that prices them, formhp_chunk_fit.TOOK_EDGES: a pass is priced by the class it is as wide as.) One of them in so many is sized and measured as ever, for the price of
#: the others comes from those that were
SHORT_REST_WIDE, SHORT_REST_ANEW = (256, 512), 16
SHORT_REST: Dict[str, Any] = {"n": 0, "long_way": {}, "t": 0.0, "wide": 0}
SHORT_REST_LINE_S = 60.0


def short_rest_on() -> bool:
    """``FLLIPER_FORMHP_SHORT_REST`` (read at every pass: also in the switch file)."""
    return bool(envs.FLLIPER_FORMHP_SHORT_REST.get())


def short_rest_edge(rows: int) -> Optional[int]:
    """The width of a pass that reads ``rows`` rows and goes without a decision; None = it is too wide for that."""
    if rows <= SHORT_REST_ROWS:
        return SHORT_REST_ROWS
    from flliper.srt import formhp_pfgraph

    return next((e for e in SHORT_REST_WIDE if rows <= e), None) if formhp_pfgraph.pfgraph_off_why() else None


def _lent_and_free_mib() -> float:
    """What the driver has, and what it would have with every lent expert row back: as :meth:`formhp_lend_rows.LendRows.keep_levels` counts it when a short pass is launched. 0 = no row is lent."""
    lr = sys.modules.get("flliper.srt.formhp_lend_rows")
    lend = None if lr is None else lr.installed()
    if lend is None or not lend.lent_levels() or lend.stopped is not None or not lr.now_bound_on():
        return 0.0
    free = lr.driver_free_mib()
    return 0.0 if free is None else float(free) + lend.lent_levels() * lend.level_bytes / (1 << 20)


def _short_rest(self, fit) -> Tuple[Optional[str], int, int, int]:
    """-> (why the pass is sized the long way or None, the rows it reads, what such a pass takes in bytes, what the card has for it in bytes)."""
    from flliper.srt import formhp_chunk_fit as cf

    if self.chunked_req is not None:
        return "a prompt is half read", 0, 0, 0
    seated = list(self.waiting_queue or ())[:max(0, room_seats(self))]
    rows = sum(int(cf.uncached_rows(r)) for r in seated)
    edge = short_rest_edge(rows) if rows > 0 else None
    if edge is None:
        return "more to read" if rows else "nobody can be seated", rows, 0, 0
    if any(getattr(r, "multimodal_inputs", None) is not None or getattr(r, "input_embeds", None) is not None for r in seated):
        return "pictures or embeddings", rows, 0, 0
    if any(cf.wants_all_rows(r) for r in seated):            # (ds41-1229: such a pass takes more than the ones that were measured, formhp_chunk_fit.asked_bytes)
        return "every row is asked for", rows, 0, 0
    pf2b, pdc = sys.modules.get("flliper.srt.formhp_pf2b_exec"), sys.modules.get("flliper.srt.formhp_pdconc")
    if (pf2b is not None and pf2b.attempt_in_prep()) or (pdc is not None and pdc.side_read_active()):
        return "another pass is under way", rows, 0, 0
    ke = sys.modules.get("flliper.srt.formhp_kv_elastic")
    ex = ke.installed() if ke is not None else None
    if ex is not None and (int(getattr(ex, "transient", 0) or 0) > 0 or getattr(ex, "_handback", None) is not None):
        return "expert rows are lent", rows, 0, 0
    # (a sized pass of more than those rows is taken down in front of the next question. Where that one may go without a decision as well it is done here and no more than that: else each would be sized because the last one was)
    if fit.measure_open(SHORT_REST_ROWS) and (edge <= SHORT_REST_ROWS or fit.measure_now(int(self.forward_ct)) is False):
        return "the pass before has not been measured", rows, 0, 0
    need = cf.short_rest_bytes(rows)
    if need is None:
        return "too few such passes measured", rows, 0, 0
    # The keys and values it stages follow the conversation's length and are in no figure of a width: 128 rows behind 262 000 tokens take 136 MiB, 512 behind a million 544. A decision has them on top as well. They are worked
    # out from who will be seated, so that is said first (the long way says it anew)
    from flliper.srt import formhp_kvstream, formhp_pfpool

    formhp_pfpool.set_pass_prefix(pass_prefix_forecast(self))         # (what the pass itself reads of its sizing, too: its context and what it stages)
    formhp_kvstream.set_pass(rows)
    formhp_kvstream.set_pass_requests(pass_staging_forecast(self))
    need += cf._kv_staging(rows)
    if edge > SHORT_REST_ROWS:
        SHORT_REST["wide"] += 1
        if SHORT_REST["wide"] % SHORT_REST_ANEW == 0:
            return "measured anew", rows, 0, 0
        if int(fit._peer_cap(rows)[0]) < rows:              # (a pass's rows take room on every partner card as well: with 128 there is nothing to ask)
            return "a partner card carries fewer", rows, 0, 0
    room = cf.short_rest_room()
    if edge > SHORT_REST_ROWS:
        # Beside answers the card is full of experts, and what the pass takes lies in torch's cache from the ones before it: 468 of 472 MiB in start 90. By the rule that sends lent rows back in front of such a pass
        # (formhp_short_room) the driver has to give the rest. Nobody holds the cache until the pass is launched: that rule looks once more there, and what is gone by then has to come from lent rows. So they have to be enough
        from flliper.srt import formhp_short_room as sr

        over = sr.over_mib()                                 # (what the look at the launch has on top of the price)
        if need + int(over * (1 << 20)) <= room:
            return None, rows, need, room
        asked = sr.ask(rows, need / (1 << 20))
        fits = asked is not None and asked.warm_mib > 0.0 and asked.net_mib * (1 << 20) <= room and _lent_and_free_mib() >= asked.rest_mib + asked.need_mib + over
        return None if fits else "the card is short", rows, need, room
    return None if need <= room else "the card is short", rows, need, room


def short_rest_width(self, fit) -> Optional[int]:
    """FORMHP-SHORT-REST: a pass that reads a few rows only has its width before anything is worked out -- all of them fit, the passes before it showed what they take. None = size it as ever.

    WHY. Every prompt's pass was sized the same way: the pass before it measured (a list of the allocator's blocks), the card, the books and the ledger read, a hull of prices searched for the widest pass that
    fits. On the Qwen that took 14 to 19 ms in the middle, 30 for one pass in ten, whatever the pass read -- also in front of the 64 rows of a follow-up question, a tenth of the time it holds up whoever decodes.

    WHAT IS ASKED INSTEAD, and nothing of it is new: everybody a seat is free for reads :data:`SHORT_REST_ROWS` rows at the most, together (:func:`short_rest_edge`: more where no pass is recorded); what such passes TOOK (``short_rest_bytes``) lies free over the card's hard line
    (``short_rest_room``: the user's reserve and the near-OOM line, what is on its way to the card taken off). Whatever could need another answer goes the long way: a long prompt under way, expert rows out on loan, a
    wide pass that has not been measured, pictures, a card that is short. The width is those few rows, never the scheduler's: whose cached beginning turns out to be gone reads that many and is sized like any other then."""
    try:
        if not short_rest_on():
            return None
        why, rows, need, room = _short_rest(self, fit)
        if why is None:
            from flliper.srt import formhp_kvstream

            formhp_kvstream.arena_none()
            width = short_rest_edge(rows)
            fit.short_rest(rows, width)
            from flliper.srt import formhp_short_room as sr

            sr.note_rest(rows, need / (1 << 20))
    except Exception as exc:  # noqa: BLE001 -- sized as ever, named
        why, rows, need, room = f"{type(exc).__name__}: {str(exc)[:120]}", 0, 0, 0
    st = SHORT_REST
    if why is not None:
        st["long_way"][why] = st["long_way"].get(why, 0) + 1
        return None
    st["n"] += 1
    now = time.monotonic()
    if st["n"] <= 8 or now - st["t"] >= SHORT_REST_LINE_S:
        st["t"] = now
        logger.info("FORMHP-SHORT-REST n=%d: a pass of %d rows takes %d MiB at the most, the card has %d over its hard line: no width to work out (%s=0 = as ever); the long way went %s", st["n"], rows, need >> 20, room >> 20,
                    SHORT_REST_ENV, ", ".join(f"{k} {v}" for k, v in sorted(st["long_way"].items(), key=lambda x: -x[1])) or "nobody")
    return width


def measure_ahead(self, beside_run: bool = False) -> bool:
    """FORMHP-SHORT-REST: what the last wide pass took is worked out while nobody waits for the scheduler's thread -- beside the C++ rounds (``beside_run``: the loop asks) or at rest (the round tick asks) -- and not in
    front of the next question or of the first decode round behind the pass. -> True = it was, now."""
    fit = getattr(self, "_formhp_chunk_fit", None)
    if fit is None or getattr(self, "waiting_queue", None) or getattr(self, "chunked_req", None) is not None:
        return False
    if not beside_run and (getattr(self, "last_batch", None) is not None or getattr(getattr(self, "running_batch", None), "reqs", None)):
        return False
    try:
        return short_rest_on() and fit.measure_open(SHORT_REST_ROWS) and fit.measure_now(int(self.forward_ct))
    except Exception as exc:  # noqa: BLE001 -- the next sizing measures it, as ever; named once
        if not SHORT_REST.get("said"):
            SHORT_REST["said"] = True
            logger.warning("FORMHP-SHORT-REST could not measure the last pass ahead: %s: %s (the next sizing does; named once)", type(exc).__name__, exc)
        return False


def note_asked(self) -> None:
    """ds41-1229: tells the price of the pass that is about to be sized whether somebody whose prompt it may read wants every row of it (``formhp_chunk_fit.note_asked``): the one that is half read, and who waits. Never
    raises."""
    try:
        from flliper.srt.formhp_chunk_fit import note_asked as told

        told([self.chunked_req, *(self.waiting_queue or ())])
    except Exception as exc:  # noqa: BLE001 -- the price of a pass nobody asks that of, named
        logger.warning("FORMHP-CHUNK-FIT who asks for log probabilities is not known: %s: %s", type(exc).__name__, exc)


def chunk_fit_width(self, chunked_prefill_size: int) -> int:
    """``Scheduler._get_new_batch_prefill_raw``: the Form B host's chunk width (FORMHP-CHUNK-FIT) and chunk room
    (FORMHP-CHUNK-ROOM), called only under ``self._formhp_solo is True and chunked_prefill_size`` right after
    ``dynamic_chunked_prefill_size()``; returns the width the pass continues with.

    The body is the former inline block of the scheduler, unchanged (``self`` is the Scheduler).
    """
    if HAUS_CHAIN["park"]:
        # formhp-raumopfer-1109 R4: the continuation parks in place this pass -- no width decision, no grow attempt (it would only be refused again).
        # formhp-chainpark-1110 (230 7xc3 OOM: this line returned the RAW 16384, the adder took a fresh 15761-row request whole, unpriced,
        # FORMHP-PFGAP pass=456 fit_ms=0.0 room_ms=0.0): never an unchecked width -- the width the chain's last decision ended at (priced under the
        # refusal that began the park), capped by the raw width; never 0 (``chunked_prefill_size <= 0`` = chunking OFF = the whole request unpriced).
        # The adder admits no fresh request in a parked pass either (``PrefillAdder.add_one_req``: gate ``chain_park``).
        return park_width(self, chunked_prefill_size)
    fit = getattr(self, "_formhp_chunk_fit", None)
    if fit is None:
        from flliper.srt.formhp_chunk_fit import ChunkFit

        fit = self._formhp_chunk_fit = ChunkFit(chunked_prefill_size, self.page_size)
        register_decode_verify_geometry(self)  # formhp-keepverify-1028: the hand-back books the sampling verify
        try:  # formhp-latte-1029 READ CREDIT BY PROBE: uncached_rows reads a request's store read from the tree cache
            from flliper.srt.formhp_chunk_fit import register_tree_cache

            register_tree_cache(getattr(self, "tree_cache", None))
        except Exception as _e:  # noqa: BLE001 -- named; the span counts whole as before
            logger.warning("FORMHP-ROOM read credit: no tree cache registered (%s: %s)", type(_e).__name__, _e)
    fit.cap, fit.sized, fit.passed = int(chunked_prefill_size), None, None
    _fit_note_pf_waiting(True)  # formhp-stagedyn-1106: a prefill pass is being sized (the staging room is booked beside it)
    try:  # formhp-ringback6-1108: a pass is sized -- the prefill chain is open (the room's lend victims stay where they are until it ends)
        from flliper.srt import formhp_chunk_fit as _cfo

        _cfo.note_prefill_chain_open(_run_rounds(self))  # formhp-peerrtt-1108: the RUN's round count at the chain's start
        _chainhold_close(True)  # formhp-decodeidle-1108: a pass is sized -- a room kept by the chain hold is taken here
        _hh_p = _haus_get()
        if _hh_p is not None:
            _hh_p.note_pass()  # formhp-vramhaus-1108: the admitted next pass came -- a standing room is in use again (O(1))
    except Exception:  # noqa: BLE001
        pass
    from flliper.srt import formhp_pfgap as _pfgap  # formhp-pfgaps-1029 FORMHP-PFGAP (log only)

    _t_pfgap = time.perf_counter()
    seat_for_the_short(self, chunked_prefill_size)  # R2: a seat that is being mapped for a short request beside a half-read prompt
    note_asked(self)  # (ds41-1229: in front of every price below)
    head_match_ahead(self)  # nemochonk-1219 (p8): the head's match, when none was made -- every forecast below reads uncached_rows
    match_again(self)  # qwen-1224: ... and a new one for whoever waited behind another request's pass
    from flliper.srt import formhp_same_again as _again

    _again.begins(self, fit)
    _known = short_rest_width(self, fit)
    if _known is None:
        _known = _again.width(self, fit, int(chunked_prefill_size))      # FORMHP-SAME-AGAIN: the piece before it once more
    if _known is not None:
        _pfgap.span("fit", _t_pfgap)
        return min(int(fit.cap), _known)  # (the scheduler's size, set above; behind ChunkFit.again the cap that pass was worked out under: FORMHP-PIECE goes beyond it)
    _twins = twins_behind(self)  # qwen-1224 (FORMHP-TWIN-ROOM): who waits behind another one's beginning is not in this pass
    _first_rem, _more = pass_shape_forecast(self, _twins)
    from flliper.srt import formhp_piece as _piece

    chunked_prefill_size = fit.cap = _piece.cap(chunked_prefill_size, _first_rem, lambda: pass_table_read(self), _piece.company(self))  # qwen-1224 (FORMHP-PIECE): a prompt longer than the scheduler's piece may take a wider pass
    _pf2b_x0 = sys.modules.get("flliper.srt.formhp_pf2b_exec")
    if _pf2b_x0 is not None and _first_rem:
        try:   # formhp-pf2b-tailfirst-1124 (138): a READY layer-bound episode whose request has only its tail left ends HERE -- the tail's pass
            # is planned as today's (width, room, hand-back), not under an episode that ends inside its forward (Z1C48)
            _pf2b_x0.end_before_room(_first_rem, self, int(getattr(fit, "cap", 0) or 0))
        except Exception:  # noqa: BLE001 -- the forward's own checkpoint ends the episode
            pass
        try:   # formhp-pf2b-seamready-1124 (124b): a layer-bound attempt whose READY is due becomes READY HERE -- before this pass's width and room
            # are decided, so the room decision below is the episode's (one dict read while no attempt stands in its last phase)
            _pf2b_x0.ready_before_room(_first_rem, self)
        except Exception:  # noqa: BLE001 -- the forward's own advance goes on
            pass
    try:  # formhp-sideread-1102: a chunk that runs beside the seats on the side thread books the decode round's measured transient
        from flliper.srt import formhp_pdconc as _pdc_sb

        fit.side_book_bytes = int(_pdc_sb.side_round_book_bytes(self, int(_first_rem or 0)))
    except Exception:  # noqa: BLE001 -- unreadable: nothing booked
        fit.side_book_bytes = 0
    # formhp-smallgraph-1108 review A1: a pass on the pdconc side thread or with mm inputs / input embeds runs EAGER (formhp_pfgraph._pf_eager_reason):
    # CHUNK-FIT gives it no replay price. Unreadable = True (the old price, never a replay price on an unknown path).
    try:
        from flliper.srt import formhp_pdconc as _pdc_gx

        fit.pf_side_expected = bool(_pdc_gx.side_read_active() or _pdc_gx.side_overlap_expected(self, int(_first_rem or 0)))
    except Exception:  # noqa: BLE001
        fit.pf_side_expected = True
    fit.pf_first_mm = first_request_eager_inputs(self)
    try:  # formhp-k4-deadline-1102: while seats decode and the pass runs serially, its width is bounded by the decode deadline
        # (formhp_pdconc.pass_deadline_rows) -- as the fit's cap, so the decide, the room's target and its converge all read it
        from flliper.srt import formhp_pdconc as _pdc_dl

        _dl = _pdc_dl.pass_deadline_rows(self, int(_first_rem or 0), int(chunked_prefill_size), int(self.page_size),
                                         more_rows=pass_more_rows(self, _twins))
        if _dl is not None and int(_dl) < int(chunked_prefill_size):
            chunked_prefill_size = int(_dl)
            fit.cap = int(_dl)
    except Exception:  # noqa: BLE001 -- unreadable: the memory width as before
        pass
    try:  # formhp-oom229d-1101: the pool price's context term reads the first request's prefix (a module setter: the decide
        # of a test double keeps its signature; ChunkFit.decide(first_prefix=...) sets the same value)
        from flliper.srt import formhp_pfpool as _pp_ctx

        _pp_ctx.set_pass_prefix(pass_prefix_forecast(self))
    except Exception:  # noqa: BLE001 -- no pool module: no context term
        pass
    try:  # formhp-kvstream-review9-1102: the requests of the pass, for the streamed pool's staging price (the largest sequence)
        from flliper.srt import formhp_kvstream as _ks_reqs

        _ks_reqs.set_pass_requests(pass_staging_forecast(self))
    except Exception:  # noqa: BLE001 -- no streaming module
        pass
    _rgm_h.admit_mark("fit_fc")  # §79: the pass's forecasts (shape / side book / deadline / prefix / staging) before the width decision
    # formb45: a long prompt takes room from the host expert slots instead of running in 64-row chunks
    # the room is kept while ANY long prefill is pending (formb46: the tail of one prompt gave it back with five long
    # prompts queued); the chunk target is the longest of the running remainder and the queued prompts
    _cr = self.chunked_req
    from flliper.srt.formhp_chunk_fit import rest_rows as _rest_rows
    from flliper.srt.formhp_chunk_fit import uncached_rows as _uncached_rows

    _rem = _rest_rows(_cr) if _cr is not None else 0

    _seats = room_seats(self)
    # formhp-roomgate-1028 (formb135: the room was lent for queued requests the adder then refused at the lifetime gate --
    # 121 grow / 124 shrink): the admission's KV price and an unchanged earlier refusal are asked FIRST; a
    # request they keep out lends no room (formhp_room_gate)
    from flliper.srt import formhp_room_gate as _RG

    try:
        _gate = _RG.pass_begin(self)
        _RG.note_on(logger)  # formhp-dstall-1107: the gate's ON line, once per process
    except Exception as _e:  # noqa: BLE001 -- no gate: the room as before; named
        _gate = None
        logger.warning("FORMHP-ROOM-GATE pass start failed: %s: %s", type(_e).__name__, _e)
    _min_rows = _room_min_rows()
    _grow_for = []
    # formhp-basaltpf-1029 ROOM FOR THE SUM (P3 finding, formb183l bs6 burst 6 x 4132 rows: six passes of 4.6-4.9k rows, 6.83 s --
    # the room was lent for the LONGEST seatable request, while the adder fills one pass with every seatable request up to the
    # width): the room's rest is the SUM of the chunked rest and the seatable, ungated waiting requests' rows, at most
    # --max-prefill-tokens (the adder's multi-request ceiling, schedule_policy.budget_state rem_input_tokens) and never below
    # the longest single rest (the old target). Off: FLLIPER_FORMHP_ROOM_SUM=0 (the max, A/B).
    _rem_sum = _rem
    # formhp-longctx-1109 (230v7w2: 259 of 341 grows given back without a forward, 330 KV-WAITs = 28.4 s on this thread, decode rungap
    # 130-215 ms per round): the gate below ROOM_MIN_ROWS was never asked, so a 930-row turn the starvation guard held lent the room every pass. Every
    # seatable request passes the gate and is a pair-memo subject (FLLIPER_FORMHP_ROOM_GATE_ALL_ROWS, default on; 0 = only the long ones as before).
    _all_rows = _RG.all_rows_on()
    _counted = {id(_cr)}
    for _i, _wr in enumerate(self.waiting_queue):
        if _i >= _seats:
            break  # formhp-roomseat-1027: a request the adder cannot seat this pass gets no room lent for it
        # formhp-hostslots-1026 / formhp-prefill-1027 (formb69: remaining 158823 for 156416 cached + 2407 new):
        # the rows still to prefill (prompt less device prefix / host hit / matched), not the prompt length
        _rows = _uncached_rows(_wr)
        if _rows >= _min_rows or _all_rows:
            if _gate is not None and _RG.blocks(_gate, self, _wr) is not None:
                if _rows < _min_rows:
                    _gate.n_short += 1
                continue
            _grow_for.append(str(getattr(_wr, "rid", id(_wr))))
        _rows_u = adder_chunk_rows(self, _rows)   # formhp-seatbundle-1108 Fix 2b: the request in the adder's chunk charge
        _rem = max(_rem, _rows_u)
        _tw = _twins.get(id(_wr))
        if _tw is not None and id(_tw[0]) in _counted:   # qwen-1224: behind its twin's pass, or in its place: what it has more than that one
            _rows_u = max(0, _rows_u - adder_chunk_rows(self, _tw[1]))
        _counted.add(id(_wr))
        _rem_sum += _rows_u
    _rem = room_rest_sum(self, _rem, _rem_sum)
    fit.pass_rest = int(_rem)   # qwen-1224 (FORMHP-SOFT-LINE): what this pass and those behind it have to read -- known in front of the width now, that one asks how many passes it takes
    fit.pipeline_cap_bytes = None  # formhp-pf2-1107: no stale fixed room from an earlier pass
    chunked_prefill_size = fit.decide(self.forward_ct, first_rem=_first_rem, more_waiting=_more)
    _pfgap.span("fit", _t_pfgap)
    _rgm_h.admit_mark("fit_decide")  # §79: ChunkFit.decide (FORMHP-CHUNK-FIT)
    _pfd_begin = True  # formhp-pfdense-1027: sampled below with the final width
    if envs.FLLIPER_FORMHP_CHUNK_ROOM.get():
        # formhp-int2-1027: the decode-protect (room 0 while another request decodes) was a planner instruction,
        # not the rule; it ran prefills in 64-row chunks (formb71: 7808 tokens in 111 s, ~70 tok/s). The room is
        # taken again; it is given back at once (measured surplus, no KV deadband hold).
        _dec = False
        # formhp-handback-1027: the scheduler's facts -- ANOTHER long prefill beyond the one this pass serves (the room may
        # linger for it only when nothing decodes) and a live decode (no linger then); the last long chunk's surplus goes back
        # before it runs
        _n_long = long_prefill_waiting(self, _gate) + (1 if _cr is not None and _rest_rows(_cr) >= _min_rows else 0)
        # formhp-pf2-1107 PF2a: the pipeline-or-lease decision comes BEFORE the lease (``chunked_prefill_size`` is the width WITHOUT it): LAYERPF used
        # to be asked after the lease had widened the chunk past T* (34 x chunk_hides_stream, 0 x use=1 in 230v5k)
        _pf2 = None
        _pf2d = getattr(fit, "pipeline_decide", None)
        if callable(_pf2d) and _first_rem:
            _pf2 = _pf2d(chunked_prefill_size, _first_rem, _more, live_decode(self))
        # formhp-lendpeak-1028: the width this pass runs at is already decided -- a give-back here keeps its price free
        _t_pfgap = time.perf_counter()
        try:  # formhp-pf2b-qsarunner-1109 R1/R2: what the PF2b gate cannot see (text-only? prefix? request count), recorded BEFORE the room decision that
            # may begin the episode; O(1) while an episode runs or the rest is short, else O(seats) over the lists this hook walks anyway
            from flliper.srt import formhp_pf2b_qsa as _pf2bq

            _pf2bq.note_scheduler(self, max(int(_rem), int(_rem_sum)))
        except Exception:  # noqa: BLE001 -- the gate then sees no facts: no V100 QSA, the episode runs
            pass
        fit.room(chunked_prefill_size, _rem, decoding=_dec, decode_live=live_decode(self), long_queued=_n_long >= 2,
                 pass_width=chunked_prefill_size, long_rest=max(int(_rem), int(_rem_sum)),
                 first_rem=_first_rem)  # formhp-paket-p-1104: the uncached rest sum; EVEN prices at the FIRST rest
        _pfgap.span("room", _t_pfgap)
        if getattr(fit, "last_room_grow", False):
            _RG.note_grow(_gate, _grow_for)  # formhp-roomgate-1028: the pair memo's subjects
        _after_room(self, fit)
        if _pf2b_x0 is not None and _first_rem:
            # formhp-pf2b-seambegin-1129 (346): the attempt of a request whose episode is expected BEGINS here, behind its first room decision
            # (the gate's episode began in it, the plan was priced on the gate's thread meanwhile) -- not at the start of a forward of
            # today's path that then runs to its end only to bridge to the next room ask (Z1D99 29.11.: "lendopen 2075" for a
            # 4096-row pass; a 64-row pass replays the graph and never begins one). Begun and in ``lendopen``: the room is decided AGAIN
            # at once -- the ask that carries the booking's extra, which is what opens the 5090's region --, and (124c) below brings the
            # attempt to READY in this seam. ``last_room_grow`` of the pass's own decision is kept for the re-decide of the width below.
            try:
                _sb346 = getattr(_pf2b_x0, "seam_begin", None)
                if callable(_sb346) and _sb346(_first_rem, self):
                    _grew346 = bool(getattr(fit, "last_room_grow", False))
                    _t_pfgap = time.perf_counter()
                    fit.room(chunked_prefill_size, _rem, decoding=_dec, decode_live=live_decode(self), long_queued=_n_long >= 2,
                             pass_width=chunked_prefill_size, long_rest=max(int(_rem), int(_rem_sum)), first_rem=_first_rem)
                    _pfgap.span("room", _t_pfgap)
                    if getattr(fit, "last_room_grow", False):
                        _RG.note_grow(_gate, _grow_for)
                    _after_room(self, fit)
                    fit.last_room_grow = bool(getattr(fit, "last_room_grow", False)) or _grew346
            except Exception as _e_sb:  # noqa: BLE001 -- named: the forward's own begin stands, the room stands as decided
                logger.warning("FORMHP-PF2B begin in the seam failed: %s: %s", type(_e_sb).__name__, _e_sb)
            # formhp-pf2b-seamready-1124 (124c): the grant of the 5090's region arrives WITH the room decision above -- (124b)'s ask in front of
            # it never found it in hand (Z1C47 339a289feb, 18 episodes: no "READY IN THE SEAM", every episode began with a one-block
            # pass again, "PFGAP pass=108 rows=2048" / "extend_ms=4470.0"). An attempt whose READY is due becomes READY HERE, behind the grant, and
            # the room is decided AGAIN at once -- now the episode's (formhp_chunk_fit._pf2b_host_room: live_width > 0: the block's measured
            # need, scaled to the calls' width): the pass that follows runs in a room that was asked for it, not in today's ((124)'s defect).
            try:
                if _pf2b_x0.ready_before_room(_first_rem, self):
                    _t_pfgap = time.perf_counter()
                    fit.room(chunked_prefill_size, _rem, decoding=_dec, decode_live=live_decode(self), long_queued=_n_long >= 2,
                             pass_width=chunked_prefill_size, long_rest=max(int(_rem), int(_rem_sum)), first_rem=_first_rem)
                    _pfgap.span("room", _t_pfgap)
                    if getattr(fit, "last_room_grow", False):
                        _RG.note_grow(_gate, _grow_for)
                    _after_room(self, fit)
            except Exception as _e_rdy:  # noqa: BLE001 -- named: the forward's own advance goes on, the room stands as decided
                logger.warning("FORMHP-PF2B READY behind the room decision failed: %s: %s", type(_e_rdy).__name__, _e_rdy)
        if getattr(fit, "last_room_grow", False) and _rem > chunked_prefill_size:
            # formhp-roomnow-1027 (formb84 7b5337f398 "give 4117 MiB (was 26) for a 8000-row chunk (fits 384 ...)"
            #  rows=384/192 beside decoding requests' KV; formb45: 64-row chunks at ~170 tok/s): the room
            # was lent AFTER this pass's width was decided, so the pass that asked ran the small chunk and paid the ~190 ms
            # fixed per-chunk cost for a few hundred rows. The width is decided again with the lent room, in this pass.
            _w0 = chunked_prefill_size
            _t_pfgap = time.perf_counter()
            chunked_prefill_size = fit.decide(self.forward_ct, first_rem=_first_rem, more_waiting=_more)
            _pfgap.span("refit", _t_pfgap)
            # formhp-roomconverge-1102 (230z3 restart: "give 1519 MiB for a 512-row chunk (fits 64, remaining 490)"
            # -> re-decide 192 rows: the lend was priced against the card BEFORE it -- the grow moves avail, the kept-pool credit
            # and the measured line, so the width it was for is not reached and every pass of the turn runs narrow). The lend
            # is topped up against the card AS IT IS NOW and re-decided, at most ROOM_CONVERGE_STEPS times, until the width
            # reaches what the lend was for (the rest, at most the cap) -- the decide's own price then decides, by construction.
            chunked_prefill_size = _room_converge(self, fit, chunked_prefill_size, _rem, _dec, _n_long, _first_rem, _more)
            if chunked_prefill_size != _w0:
                logger.info("FORMHP-CHUNK-ROOM the room lent in this pass widens it: %d -> %d rows (remaining %d)", _w0,
                            chunked_prefill_size, _rem)
            if _pf2b_x0 is not None and _first_rem:
                # formhp-pf2b-seamready2-1126 (274): the grant of the 5090's region may come with the room's TOP-UP, not with its first decision --
                # where that one had to move victims ("warte=victims-moved max 891 ms") its ask does not count as covered ((124c) found no grant),
                # and the top-up above asked again and was covered at once. Without a third look the READY fell into the forward and the episode's
                # first stage pass was ONE block ((119)): Z1D64 (470320cf92), 72k, five cards: "VRAMHAUS ... grant room 6144->7680
                # (+1536) ... warte=victims-moved max 891 ms", "... grant room 7680->7680 (+0) ... warte=-", "#969 EXTENT ... 2048" -- a stage pass
                # of 2048 rows with a whole load of the 5090's layers ("PFPAUSE pass=253 ... cycle_ms=4645.4"), then "PASS ENDS AT THE MARK ... 65856
                # rows": 17.8 s / 13.5 s for an episode that takes 11.0-11.9 s with the READY in the seam (4 of that boot's 19 episodes, every one
                # behind passes of today's path; none of Z1D62's 31, which ran episode after episode). Same act as (124c): READY here, the room
                # decided again at once as the episode's.
                try:
                    if _pf2b_x0.ready_before_room(_first_rem, self):
                        _t_pfgap = time.perf_counter()
                        fit.room(chunked_prefill_size, _rem, decoding=_dec, decode_live=live_decode(self), long_queued=_n_long >= 2,
                                 pass_width=chunked_prefill_size, long_rest=max(int(_rem), int(_rem_sum)), first_rem=_first_rem)
                        _pfgap.span("room", _t_pfgap)
                        if getattr(fit, "last_room_grow", False):
                            _RG.note_grow(_gate, _grow_for)
                        _after_room(self, fit)
                        logger.info("FORMHP-PF2B READY behind the room's top-up (the grant of the 5090's region came with it, not with the room's first "
                                    "decision): the pass that follows is the episode's first stage pass at its full width (formhp-pf2b-seamready2-1126)")
                except Exception as _e_rdy2:  # noqa: BLE001 -- named: the forward's own advance goes on, the room stands as decided
                    logger.warning("FORMHP-PF2B READY behind the room's top-up failed: %s: %s", type(_e_rdy2).__name__, _e_rdy2)
        try:  # formhp-passhold-1106: the pass against a running room hold (served = no grow on this thread), the unheld baseline otherwise
            _ph_done = getattr(fit, "passhold_pass_done", None)
            if callable(_ph_done) and _rem:
                _ph_done(min(int(chunked_prefill_size), int(_rem)), float(getattr(_pfgap, "_P", {}).get("spans", {}).get("grow", 0.0)))
        except Exception:  # noqa: BLE001 -- an instrument
            pass
    # formhp-layerpf2-1031 FORMHP-LAYERPF: a small pass under decode load may widen to a virtual window of K wavefront ranges (priced by
    # persistent + the largest range); the fit keeps it out of its sample / floor / hull and learns the measured peak
    _vwin = getattr(fit, "virtual_window", None)
    if callable(_vwin) and envs.FLLIPER_FORMHP_LAYER_PREFILL.get():
        chunked_prefill_size = _vwin(chunked_prefill_size, _first_rem, _more)
    _pf2_fixed = getattr(fit, "pipeline_cap_bytes", None)
    fit.pipeline_cap_bytes = None  # the pass's width is final: the fixed room applied to this pass only
    if _pf2_fixed is not None:
        try:
            from flliper.srt import formhp_layerpf as _lpf2
            from flliper.srt import formhp_pf2_effect as _pf2fx

            _cut = int(_lpf2.forced_k_for(int(chunked_prefill_size))) >= 2
            _pf2_regrow = getattr(fit, "pipeline_regrow", None)
            _pf2_cap2 = _pf2_regrow(int(_pf2_fixed)) if (not _cut and callable(_pf2_regrow) and _first_rem) else None
            if _pf2_cap2 is not None:
                # the window was short of the first give: the room sized by the window's price, once (<= FLLIPER_FORMHP_PF2_GIVE_MAX_MIB), then the plan again
                logger.info("FORMHP-PF2 REGROW fixed room %d -> %d MiB (the smallest window was %.0f MiB short; ceiling %d MiB)", int(_pf2_fixed) // (1 << 20),
                            int(_pf2_cap2) // (1 << 20), float(getattr(fit, "pf2_short_mib", 0.0) or 0.0), _lpf2.pf2_give_max_mib())
                fit.pipeline_cap_bytes = int(_pf2_cap2)
                fit.room(chunked_prefill_size, _rem, decoding=_dec, decode_live=live_decode(self), long_queued=_n_long >= 2,
                         pass_width=chunked_prefill_size, long_rest=max(int(_rem), int(_rem_sum)), first_rem=_first_rem)
                fit.pipeline_cap_bytes = None
                if getattr(fit, "last_room_grow", False):
                    _RG.note_grow(_gate, _grow_for)  # A5 (review): the pair memo's subjects also for the grown room
                _after_room(self, fit)
                chunked_prefill_size = _vwin(chunked_prefill_size, _first_rem, _more) if callable(_vwin) else chunked_prefill_size
                _cut = int(_lpf2.forced_k_for(int(chunked_prefill_size))) >= 2
            _pf2fx.note_pass_plan(int(chunked_prefill_size), _cut)
            if not _cut and _first_rem and int(chunked_prefill_size) < min(int(_first_rem), int(getattr(fit, "cap", 0) or 0)):
                # the wavefront could not take the window in the fixed room: the lease as before (never a narrow crawl) -- named, counted
                _pf2fx.note_fallback("no_window_in_fixed_room")
                logger.info("FORMHP-PF2 FALLBACK reason=no_window_in_fixed_room width=%d rest=%s: the lease as before", int(chunked_prefill_size), _first_rem)
                fit.room(chunked_prefill_size, _rem, decoding=_dec, decode_live=live_decode(self), long_queued=_n_long >= 2,
                         pass_width=chunked_prefill_size, long_rest=max(int(_rem), int(_rem_sum)), first_rem=_first_rem)
                if getattr(fit, "last_room_grow", False):
                    _RG.note_grow(_gate, _grow_for)  # A5 (review): also for the lease the fallback takes
                _after_room(self, fit)
                if getattr(fit, "last_room_grow", False):
                    chunked_prefill_size = fit.decide(self.forward_ct, first_rem=_first_rem, more_waiting=_more)
                    chunked_prefill_size = _room_converge(self, fit, chunked_prefill_size, _rem, _dec, _n_long, _first_rem, _more)
        except Exception as _e_pf2:  # noqa: BLE001 -- the pass runs at the width it has
            logger.warning("FORMHP-PF2 pass plan failed: %s: %s", type(_e_pf2).__name__, _e_pf2)
    chunked_prefill_size = _piece.alone(int(chunked_prefill_size), _first_rem, int(self.page_size))  # qwen-1224 (FORMHP-PIECE): such a pass carries its prompt alone
    try:  # formhp-paket-b-1104 B3: FEATURE-EFFECT chunk-width -- the final width against the physics width (avail / measured tensors per row)
        _npw = getattr(fit, "note_width_physics", None)
        if callable(_npw):
            _npw(int(chunked_prefill_size), max(int(_rem), int(_rem_sum)) if _rem or _rem_sum else None)
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    if _pfd_begin:
        try:  # formhp-pfdense-1027: FORMHP-PFDENSE samples this prefill pass (or not)
            from flliper.srt import formhp_pfdense as _pfd

            _d = _pfd.installed()
            if _d is not None:
                _d.begin(min(int(chunked_prefill_size), max(int(_rem), 0)) if _rem else int(chunked_prefill_size))
        except Exception as _e:  # noqa: BLE001 -- an instrument never breaks the pass
            logger.warning("FORMHP-PFDENSE begin failed: %s: %s", type(_e).__name__, _e)
    if _pf2_fixed is None:
        _again.note(self, fit, int(chunked_prefill_size))
    try:  # formhp-chainpark-1110: the width this pass ends at is the chain's last decided width (what a parked pass reports: ``park_width``)
        fit.last_width = int(chunked_prefill_size)
    except Exception:  # noqa: BLE001 -- unreadable: a parked pass then reports one page, never the raw width
        pass
    # formhp-pf2b-kurztest-1122 (49c): a TEST switch, default OFF (one dict read while PF2b is not loaded). AFTER the decision: the room, the long-rest
    # episode and with it the PF2b episode begin as always (Z1B70: the cap on fit.cap kept the long-rest episode from beginning -- no PF2b line at all);
    # only the rows this pass TAKES shrink (fewer than priced: never an unbooked byte).
    _pf2b_x = sys.modules.get("flliper.srt.formhp_pf2b_exec")
    if _pf2b_x is not None:
        try:
            chunked_prefill_size = int(_pf2b_x.test_pass_rows(self, int(chunked_prefill_size), _first_rem, int(self.page_size)))
        except Exception:  # noqa: BLE001 -- a test switch never changes the path by an error
            pass
        try:   # formhp-pf2b-hostroom-1122 (52b) / formhp-pf2b-pieces-1123 (55): a pass of a READY layer-bound episode takes whole blocks -- up to the cap while
            # its request is alone (the 5090's need is its block's whatever the pass's width; ``fit.last_width`` stays the DECIDED, priced width)
            chunked_prefill_size = int(_pf2b_x.episode_pass_rows(int(chunked_prefill_size), _first_rem, self, int(getattr(fit, "cap", 0) or 0)))
        except Exception:  # noqa: BLE001 -- the decided width stands
            pass
    return chunked_prefill_size


def chunk_fit_note_forward(self, batch) -> None:
    """``Scheduler._run_batch_forward``: the chunk fit notes the rows an extend really ran (right after ``forward_ct``
    is advanced). No-op unless the Form B chunk fit exists. The body is the former inline block, unchanged.
    nemochonk-1224: and whether this batch answers probes only (formhp_probes: its routing teaches the placement nothing)."""
    _probes.note_batch(batch)
    _router_f32.follow()  # FORMHP-ROUTER-F32: a change of the switch reaches the recorded rounds in front of this pass
    _fit = getattr(self, "_formhp_chunk_fit", None)
    if _fit is not None and batch.forward_mode.is_extend():
        # formb42: the chunk fit measures against the rows that RAN, not the rows it decided
        _fit.note_forward(self.forward_ct, int(getattr(batch, "extend_num_tokens", 0) or 0),
                          reqs=len(getattr(batch, "reqs", None) or ()) or None)


def pfdense_end(self, batch):
    """``Scheduler.run_batch``, AFTER ``_run_batch_forward`` returned: the sampled pass's FORMHP-PFDENSE line (no-op when it was
    not sampled). formhp-pfgil-1028: this used to sit in :func:`chunk_fit_note_forward`, which runs right after ``forward_ct``
    is advanced -- before the forward -- so every sampled pass printed ``layers_card_ms=0.0``: the dense layers' split (the
    249 ms/round ``between_host_ms`` of formb156) was never measured."""
    _again = sys.modules.get("flliper.srt.formhp_same_again")
    if _again is not None and batch.forward_mode.is_extend():
        _again.note_end(self)                                      # the prompt's line, when this was its last piece
    try:
        from flliper.srt import formhp_pfdense as _pfd

        _d = _pfd.installed()
        if _d is not None and _d.active:
            return _d.end(int(getattr(batch, "extend_num_tokens", 0) or 0) if batch.forward_mode.is_extend() else None)
    except Exception as _e:  # noqa: BLE001 -- an instrument never breaks the pass
        logger.warning("FORMHP-PFDENSE end failed: %s: %s", type(_e).__name__, _e)
    return None
