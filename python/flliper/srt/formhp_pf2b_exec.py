"""formhp-pf2b-runner-1108 REAL_RUNNER step 1: the HOST PASS EXECUTOR (the 5090) -- a long prefill episode runs as the stage pipeline of
formhp_pf2b_stages.plan over all five cards; every refusal keeps today's path (default ON, ``FLLIPER_FORMHP_PF2B_EXEC``; 0 = never).

EPISODE LIFE (an EVENT step machine, driven only from the start of a host extend forward -- never a clock, never a poll, never planning on
the scheduler thread: the plan comes from the gate's worker thread, ``gate.Episode.ready``):
  plan ready -> book (formhp_pf2b_book.begin: one household ask per stage card; a card without a household -- V100 until the household
  builder arms them -- is the named refusal "v100 household missing") -> place swap (formhp_pf2b_xfer.PlaceSwap: request_begin, one
  ``step()`` per event until ``ready``; built by the registered swap builder) -> REGIONS OF THIS EPISODE (09.11., formhp_pf2b_epreg; the
  boot config ``env.boot()`` is a per-episode EpisodeConfig): lend (formhp_pf2b_lease, one decision for every TP card; a stage card's region
  rides INSIDE its booking ask -- the Hauptverteiler knows one pass need per account) -> open the host's region on the side thread (alloc,
  zero, export, hold as every writer) -> LEND sent -> acked (the 3080s opened theirs and replied into the host's lease slots) -> the side
  thread maps every 3080 region and builds the episode windows -> V100 speak STAGE -> ARM sent (+ every region spec / part / card: the V100
  offer) -> acked (host_state, never waiting) -> READY. The END frees every region; the leases go back once the END went out (a busy channel:
  the episode stays in ``HostPassExecutor.closing`` and the END is retried at every event -- nothing is released before it went out).
  With the emergency switch FLLIPER_FORMHP_PF2B_EPISODE_REGIONS=0 ``env.boot()`` is the boot windows of before: regions fit
  (formhp_pf2b_boot.fits) -> V100 STAGE -> ARM, no LEND. Until READY every pass runs today's path; a refusal at any step ends the episode's attempt
  (booking back, swap restored) and the rest of the episode runs today's path (``FORMHP-PF2B-RUN ... fallback=<reason>``).

A STAGE PASS (READY, the forward is a plain extend that qualifies -- :func:`pass_refusal`): GO (one record, the peers' next round is the
stage pass) -> the micro-batches of the pass (formhp_pf2b_passes.EpisodePasses over the batch's own requests) -> per block: the INPUT link
(the first segment is not on the host: the block's embedding rows + ids), the host's OWN segments through the model's PP stage path
(formhp_pf2b_meta.pp_view) on a micro-batch view of the scheduler's batch -- the request's REAL slots, the host's own pools and backend,
the host MoE through the unchanged FormhpHostRuntime (the peers' cursor walks the host layers from GO) --, the hand-offs at the segment
boundaries, then (one block behind, never a deadlock with a credit ring) the OUTPUT link (logit rows of the remote last segment) and the KV
landing of every remote QSA segment -> at the end of the pass the GDN state of every remote GDN segment comes HOME per request
(STATE_OUT, applied with formhp_pf2b_pools.apply_home). So after every stage pass the host's pools hold the whole request (KV + state):
an END or any later today's-path pass is safe at once, and the first decode of a finished request reads home state.
A request seen the first time in the episode with a prefix gets its prefix cells (KV_IN) and its GDN state (STATE_IN) on every remote
segment before its first block.

THE LOGITS: the rows a plain extend forward hands the logits processor are the last row of every request of the pass (no logprob, no
hidden capture beyond the DFLASH features): the executor runs the final hyper-connection mix on exactly those rows and calls the model's
``logits_processor`` on a full-height hidden tensor (the processor prunes to the same last rows). DFLASH target features: the capture of
the host's own layers is taken from the model loop (the module's capture function, wrapped for the call); a capture layer inside a remote
segment comes over the AUX link (("aux", card, 0, li), one bf16 [n_aux, rows, hidden] payload per block, credit block AUX_BAND + li).

WIRE (one format for host, 3080 and V100 -- every transfer is a formhp_pf2b_link hand-off: arrive word, credit in the writer's window,
framed into a receiver that does not see remote writes in order):
* ``link_segments``: the plan's segments padded with an empty HOST segment in front (input) / behind (output) when the chain starts / ends
  on another card; the route index of segment ``i`` of the order is ``i + pad_in``. Hand routes ("hand", src, dst, li) of
  formhp_pf2b_regions over the padded list; credits ``formhp_pf2b_boot.credit_route_of(src, dst, li)``.
* hand / input / output: ``HandoffLayout(W, depth, framed=route.framed)``; rows = the FLAT hyper-connection stream (hc_count x hidden,
  bf16); the input rows = the embedding rows (hidden columns, the first remote segment runs with the stream as its proxy); a remote LAST
  segment sends only the logit rows (``PassBlocks.out_select``) of its completed stream; the host mixes.
* KV_OUT ("kv", r, 0, li), STATE_OUT ("state", r, 0, li), STATE_IN / KV_IN ("state", 0, r, li): BYTE links (:func:`byte_layout`:
  width 1, depth 2, the row as large as the route allows) carrying :func:`pack_payload` of a formhp_pf2b_pools / p_layer_split write-back
  payload, key order sorted, shapes from :func:`payload_spec` (both sides derive them from the same host geometry). KV_OUT: one payload per
  micro-batch of a remote QSA segment (K/V rows + QSA compressed keys at the block's group starts); STATE_OUT: one per request per pass;
  STATE_IN / KV_IN: one each per request at its first appearance (prefix > 0). CREDIT BLOCKS (K1/K2, binding for host, 3080, V100): four
  bands of 16 over formhp_pf2b_boot.CREDIT_BLOCKS (64) -- hand = HAND_BAND + li, kv = KV_BAND + li, aux = AUX_BAND + li, state (in AND out)
  = STATE_BAND + li --, ``li`` = the PADDED route index (si + pad_in) everywhere; li >= 16 is a named refusal before ARM.

FAILURES: a refusal before GO -> today's path; after GO and before the first block -> END + a named abort of the episode; mid-pass -> a
named abort (GDN states of the host's own layers already advanced -- never a silent re-run). ``FORMHP-PF2B-RUN`` closes every episode:
``episode= stages=<card:[l0,l1)...> layers_per_card= tok_s= today_tok_s= passes= mbs= v100_weights_mib= v100_stream_ms= owners= regions_mib= posten= graph_src= fallback=<reason|->``
+ FEATURE-EFFECT ``pf2b-run``.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import math
import os
import struct
import sys
import threading
import types
import time
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

import torch

from flliper.srt import formhp_pf2b_end2 as E2
from flliper.srt import formhp_pf2b_order as OR
from flliper.srt.formhp_pf2b_passes import EpisodeFull, EpisodePasses, PassBlocks, PassReq
from flliper.srt.formhp_pf2b_program import ARG_BYTES, HandoffLayout, ck_group_starts, ks_tail_positions, payload_spec   # ONE code: the wire spec lives in formhp_pf2b_program (stdlib only; the V100 stage loads the same file by path)

logger = logging.getLogger(__name__)

MARK = "FORMHP-PF2B-RUN"

#: (46) time.monotonic() of the last episode END on this host (0 = none yet): read by formhp_df_run._pf2b_post_episode (a diagnosis switch)
LAST_EPISODE_END: List[float] = [0.0]


def _warm_waiting(sched: Any) -> bool:
    """Does a boot warm-up request (rid prefix ``formhp-cxxwarm-``) wait for this pass? Unreadable = True (no cap on an unknown queue)."""
    try:
        reqs = list(getattr(sched, "waiting_queue", None) or ())[:32]
        c = getattr(sched, "chunked_req", None)
        if c is not None:
            reqs.append(c)
        return any(str(getattr(r, "rid", "") or "").startswith("formhp-cxxwarm-") for r in reqs)
    except Exception:  # noqa: BLE001
        return True


def run_ready() -> bool:
    """formhp-peerroom-notinready-1129 (372): does a layer-bound run stand READY right now -- its stage passes run, or they are over and its end
    (the put-back, the END) has not gone yet? A plain read for the cascade's idle boundary (``_peer_room_plan_now``). Never raises."""
    try:
        ex = _EX.get("ex") if isinstance(globals().get("_EX"), dict) else None
        run = getattr(ex, "run", None) if ex is not None else None
        return run is not None and str(getattr(run, "phase", "") or "") == "ready"
    except Exception:  # noqa: BLE001
        return False


def attempt_in_prep() -> bool:
    """(222a) Is a layer-bound attempt being PREPARED right now (a run that is not READY yet) -- or, (222b), EXPECTED at this seam (``_prep_expected``, noted by
    ``ready_before_room`` in front of the room decision)? A plain read for the chunk fit's room ask. Never raises."""
    try:
        ex = _EX.get("ex") if isinstance(globals().get("_EX"), dict) else None
        run = getattr(ex, "run", None) if ex is not None else None
        if run is not None:
            ph = str(getattr(run, "phase", "") or "")
            if ph not in ("", "ended"):
                return ph != "ready"
            # formhp-pf2b-seamafter-1126 (239): the run that stands is the episode BEFORE this request (ended) -- it says nothing about this
            # seam. Z1D42 (3a03d184b8): the first forward of a request found the old run still standing, this function said
            # "no attempt", the room ask of that forward went out uncapped -- "CHUNK-ROOM host expert slots give 9144 MiB (was 18) for a
            # 16384-row chunk" for a pass (222b) then cut to 4096 rows --, and the episode inherited it: "READY room=9906 ... resident=26"
            # (episodes 4, 5, 7: 125k 41.1 s, 206k 55.3 s, "land" 10-29 s) against "READY room=6858 ... resident=437..484" where the new
            # attempt happened to stand already (72k 22 s, 206k 45.3 s). The seam's own expectation ((222b), noted in front of the room
            # decision) decides -- while this request still bridges with small passes ((222c)'s budget: a request whose attempts keep
            # being refused gets today's room back).
            if not seam_after_ended_on():
                return False
            return bool(_EX.get("prep_seam")) and int(_PREP_SMALL["n"]) < prep_pass_max()
        return bool(_EX.get("prep_seam")) if isinstance(globals().get("_EX"), dict) else False
    except Exception:  # noqa: BLE001
        return False


#: formhp-pf2b-endsync-1126 (240): a stage pass returns only when its home-coming device work is through (default on; 0 = it returns with
#: that work queued, as before)
PASS_END_SYNC_ENV = "FLLIPER_FORMHP_PF2B_PASS_END_SYNC"
PASS_END_SYNC_STATS: Dict[str, float] = {"n": 0, "ms": 0.0, "max_ms": 0.0, "over_5ms": 0}
#: a wait above this is named a pass at a time (ms)
PASS_END_SYNC_SAY_MS = 5.0


def pass_end_sync_on() -> bool:
    return str(os.environ.get(PASS_END_SYNC_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _pass_end_sync(run: Any, pass_no: Any = "?", sync: Optional[Callable[[], None]] = None) -> float:
    """formhp-pf2b-endsync-1126 (240): the END of a stage pass waits for the device work it queued -- the state that came home
    (``_state_home``), the track copy (``_track_home``, (229a)'s PLE side states), the K/V of the last collects on the hand-over stream --
    and says how long that took. -> the ms waited (0.0 with the switch off / without a device).

    Punkt 5 (task 32), the wrong answers after an episode. Z1D39 (196465abbc), episode 19, a three-turn pair of 420 kB: turn
    1 answers "0.0000000000000000" -- and the SAME question asked again from the saved fork node (turn 3, "cached=124736") answers "0.03
    s", the follow-up from the saved end (turn 2, "cached=124800") answers right too. What the episode SAVED is right; the answer that
    was generated out of the LIVE state right behind it is not. A stage pass ends with copies queued on its compute stream and its
    hand-over stream; what runs next -- today's tail pass in its pass pool, the decode's replayed graphs on the round stream -- is not
    ordered behind another stream's queue. This makes the order explicit and MEASURES it: a pass whose wait is always ~0 ms had nothing
    pending (then this is not the cause, and the line says so)."""
    if not pass_end_sync_on():
        return 0.0
    t0 = time.perf_counter()
    try:
        if sync is not None:
            sync()
        else:
            if not torch.cuda.is_available():
                return 0.0
            torch.cuda.current_stream().synchronize()
            s2 = getattr(run, "_ho_stream", None)
            if s2 is not None:
                s2.synchronize()
    except Exception as exc:  # noqa: BLE001 -- an order we could not make: named, the pass ends as before
        logger.info("%s episode=%s PASS-END SYNC not made (%s: %s)", MARK, getattr(run, "episode", "?"), type(exc).__name__, str(exc)[:120])
        return 0.0
    ms = (time.perf_counter() - t0) * 1e3
    st = PASS_END_SYNC_STATS
    st["n"] += 1
    st["ms"] += ms
    st["max_ms"] = max(float(st["max_ms"]), ms)
    try:
        run.clock["end_sync_ms"] = float(run.clock.get("end_sync_ms", 0.0)) + ms
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    if ms >= PASS_END_SYNC_SAY_MS:
        st["over_5ms"] += 1
        logger.info("%s episode=%s PASS-END SYNC pass=%s: %.1f ms of home-coming device work (state / track / K/V copies) was still queued "
                    "when the stage pass was about to return -- the pass waited for it; so far %d pass(es), %d above %.0f ms, max %.1f ms "
                    "(%s=0 = return with it queued; formhp-pf2b-endsync-1126)", MARK, getattr(run, "episode", "?"), pass_no, ms, int(st["n"]),
                    int(st["over_5ms"]), PASS_END_SYNC_SAY_MS, float(st["max_ms"]), PASS_END_SYNC_ENV)
    return ms


#: formhp-pf2b-ringtaken-1127 (288): the experts the 5090 took card -> card for the episode are no candidates of the shared form ring (default
#: on; 0 = every expert of its layers that is not at home on the 5090, as before)
RING_SKIP_TAKEN_ENV = "FLLIPER_FORMHP_PF2B_RING_SKIP_TAKEN"
RING_SKIP_TAKEN_STATS: Dict[str, int] = {"calls": 0, "masked": 0, "risky_layers": 0}


def ring_skip_taken_on() -> bool:
    return str(os.environ.get(RING_SKIP_TAKEN_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


#: formhp-pf2b-ringraw-1128 (311): the experts the 5090's stream takes from their CPU rows are no candidates of the shared form ring
RING_SKIP_RAW_STATS: Dict[str, int] = {"calls": 0, "masked": 0}


def _ring_table_raw(run: Any, tier_of: Any, layers: Sequence[int]) -> Tuple[Any, int]:
    """(311) The tier table the ring's candidates are counted from, second mark: an expert of the 5090's layers that its stream takes from a
    CPU row ((310) formhp_pf2b_lbswap.FormWave.raw_fn: tier CPU, a filled row, the card mover) reads as held by the 5090. -> (the table -- a
    copy when something was marked --, experts marked).

    Without it the take-over at the READY keeps (and reads in) a ring record for every one of them -- "(96) candidates=..." counted 2206-3006
    CPU-tier experts of the 5090's 26 layers an episode (Z1D79 "HOST-CENSUS ... cpu_tier=2206", at the end 3006): the second copy in
    host RAM. An expert whose row
    holds no bytes or is being written stays a candidate (the stream asks the store for it). The switch is (310)'s. Never raises."""
    RING_SKIP_RAW_STATS["calls"] += 1
    try:
        from flliper.srt import formhp_pf2b_lbswap as _lbsw

        fw = getattr(getattr(run, "lb_sender", None), "form_wave", None)
        raw_fn = getattr(fw, "raw_fn", None)
        if raw_fn is None or getattr(fw, "raw_mover", None) is None or not _lbsw.raw_rows_on():
            return tier_of, 0
        import numpy as _np

        from flliper.srt.formhp_placement import TIER_CPU as _TC
        from flliper.srt.formhp_placement import TIER_HOST as _TH

        T = _np.asarray(tier_of.cpu() if hasattr(tier_of, "cpu") else tier_of)
        out = None
        n = 0
        for l in sorted({int(x) for x in layers}):
            if not (0 <= l < int(T.shape[0])):
                continue
            es = _np.flatnonzero(T[l] == int(_TC)).tolist()
            if not es:
                continue
            got = raw_fn(l, es)
            if not got or not got[0]:
                continue
            if out is None:
                out = _np.array(T, copy=True)
            out[l, _np.asarray([int(e) for e in got[0]], dtype=_np.int64)] = int(_TH)
            n += len(got[0])
        RING_SKIP_RAW_STATS["masked"] = int(n)
        return (out if out is not None else tier_of), int(n)
    except Exception as exc:  # noqa: BLE001 -- the count of before: every expert that is not on a Marlin card
        logger.warning("%s shared form ring: the experts streamed from CPU rows could not be told apart (%s: %s) -- every one stays a ring "
                       "candidate (formhp-pf2b-ringraw-1128)", MARK, type(exc).__name__, str(exc)[:160])
        return tier_of, 0


def _ring_table_taken(run: Any, tier_of: Any) -> Tuple[Any, int]:
    """(288) The tier table the ring's candidates are counted from: an expert that lies in the 5090's POOL for the episode
    (formhp_pf2b_lbswap.HostPool, (128): taken card -> card) reads as held by the 5090. -> (the table -- a copy when something was marked --,
    experts marked).

    Z1D68 / Z1D71, every five-card episode: "SWITCH take ... the 5090 took 1881-1889 expert(s) of its own layers card -> card" -- they lie in
    its pool rows, its stage layers compute with them from there (lbswap.host_parts: the pool's lanes never reach the form stream), and at the
    episode's end they go home card -> card ("1890-1893 expert(s) back card -> card"). The ring's take-over counts by the tier table, which
    the take does not change: "(96) candidates=13228" -- those records are kept in the 13 960-slot ring for the whole episode and never asked
    for, while the stage cards' fill evicts stream records to make room ("FILL ahead: 2270 record(s) ..., 1910 of them not in the ring -- ...
    room made by 1572 slot(s) nobody needs and 661 stream record(s)"), the take-over reads those back ("reads started=1000-2031") and the
    put-back reads its own ("read ahead (273): 956-962 read(s) started"): 4-5k records from the NVMe an episode; the three-card cut does not
    fit at all ("candidates=14803": 4.4-4.9k file reads a 72k request, 5090 306-315 instead of 174-197 ms a block).

    (288b) What is marked is what the pool holds NOW (HostPool.table -- a forgotten expert, a layer that left are candidates again), and NEVER
    a layer whose pool has left as a whole in this boot (lbswap.POOL_DROPPED_EVER): Z1D71, 12 of 12 episodes -- "5090 pool:
    layer 14 leaves the pool (144 experts)", "layer 20 leaves the pool (141 experts): ... (a room lend took the row)" 1-2 s AFTER the GO, i.e.
    after the take-over at the READY; such a layer is streamed whole from then on, and its ~140 taken experts must stand in the ring (as
    before (288)) or the stream's file reader serves them on the pass's own path, episode after episode. The first time a layer leaves, its
    taken experts are read once (the stream's miss); from the next episode on the ring keeps them. Never raises."""
    RING_SKIP_TAKEN_STATS["calls"] += 1
    try:
        if not ring_skip_taken_on():
            return tier_of, 0
        pool = getattr(getattr(run, "swap", None), "host_pool", None)
        by = getattr(getattr(pool, "table", None), "by", None)
        if not by:
            return tier_of, 0
        import numpy as _np

        from flliper.srt import formhp_pf2b_lbswap as _lbsw
        from flliper.srt.formhp_placement import TIER_HOST as _TH

        risky = getattr(_lbsw, "POOL_DROPPED_EVER", {}) or {}
        T = _np.array(tier_of, copy=True)
        n = kept_layers = 0
        for l in sorted(int(x) for x in list(by)):
            if not (0 <= l < int(T.shape[0])):
                continue
            if l in risky:
                kept_layers += 1
                continue
            has = _np.asarray(pool.table.has(l), bool)[: int(T.shape[1])]
            mark = has & (T[l, : has.shape[0]] != int(_TH))
            k = int(mark.sum())
            if k:
                T[l, : has.shape[0]][mark] = int(_TH)
                n += k
        RING_SKIP_TAKEN_STATS["masked"] += n
        RING_SKIP_TAKEN_STATS["risky_layers"] = int(kept_layers)
        return (T, n) if n else (tier_of, 0)
    except Exception:  # noqa: BLE001 -- the table as it is: every candidate, as before
        return tier_of, 0


def abort_site(exc: BaseException, frames: int = 7) -> str:
    """formhp-pinpool-1126 (279): the innermost ``frames`` frames of an exception as "file:line function", outermost first.

    Z1D66: "episode=71 END reason=abort: AcceleratorError: CUDA error: out of memory" -- the line that ended a 64-block stage pass
    (and with "WIDE-REFUSED" the server) named the runtime's error text and not the allocation: a host pin or a device byte, which
    function, could not be read from the log."""
    try:
        import traceback

        tb = traceback.extract_tb(exc.__traceback__)
        return " > ".join(f"{os.path.basename(f.filename)}:{f.lineno} {f.name}" for f in tb[-max(1, int(frames)):]) or "-"
    except Exception:  # noqa: BLE001 -- an instrument
        return "-"


def _abort_site_line(run: Any, pass_no: Any, exc: BaseException) -> None:
    try:
        logger.error("%s episode=%s pass=%s ABORT SITE (%s: %s): %s (formhp-pinpool-1126)", MARK, getattr(run, "episode", "?"), pass_no,
                     type(exc).__name__, str(exc).splitlines()[0][:100] if str(exc) else "", abort_site(exc))
    except Exception:  # noqa: BLE001
        pass


#: formhp-pf2b-seamafter-1126 (239): an ENDED run does not hide the seam's expectation from the room cap (default on; 0 = an ended run means
#: "no attempt", as before)
SEAM_AFTER_ENDED_ENV = "FLLIPER_FORMHP_PF2B_PREP_ROOM_AFTER_ENDED"


def seam_after_ended_on() -> bool:
    return str(os.environ.get(SEAM_AFTER_ENDED_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


#: formhp-pf2b-preppass-1125 (222b): rows a pass of today's path takes while a layer-bound episode is EXPECTED or being prepared up to the LEND (default
#: 4096; 0 = today's decided width, as before). Read at every seam: the switch file changes it in the running server.
PREP_PASS_ROWS_ENV = "FLLIPER_FORMHP_PF2B_PREP_PASS_ROWS"
PREP_PASS_ROWS_DEFAULT = 4096
#: the attempt's phases in which a pass of today's path only bridges time (the plan is awaited, the booking / swap build / LEND go out with a forward);
#: from ``lendopen`` on the forward in front of the READY has its own rules ((119) one block, (124) the READY in the seam)
_PREP_EARLY_PHASES = ("plan", "book", "swap", "lend")


def prep_pass_rows() -> int:
    try:
        return max(0, int(float(os.environ.get(PREP_PASS_ROWS_ENV, "") or PREP_PASS_ROWS_DEFAULT)))
    except ValueError:
        return PREP_PASS_ROWS_DEFAULT


#: (222c) small passes ONE request bridges with at most (default 4 = 16k rows at the default width); behind them today's decided width
PREP_PASS_MAX_ENV = "FLLIPER_FORMHP_PF2B_PREP_PASS_MAX"
_PREP_SMALL: Dict[str, int] = {"n": 0, "rem": -1}
#: formhp-pf2b-seamreq-1126 (244): the request the last seam belonged to (its id and the rest it still had) -- see :func:`_prep_request_seen`
_PREP_REQ: Dict[str, Any] = {"rid": None, "rem": -1, "new": 0}
SEAM_REQ_ENV = "FLLIPER_FORMHP_PF2B_PREP_NEW_REQUEST"


def seam_request_on() -> bool:
    """``FLLIPER_FORMHP_PF2B_PREP_NEW_REQUEST`` (default ON; 0 = a new request is only seen by the rows hook, as before)."""
    return str(os.environ.get(SEAM_REQ_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _seam_rid(sched: Any) -> Optional[str]:
    """The id of the request the coming pass carries first -- the same choice as ``formhp_scheduler_hooks.pass_shape_forecast``: the chunked request, else the
    first waiting one. None = unreadable."""
    try:
        r = getattr(sched, "chunked_req", None)
        if r is None:
            wq = getattr(sched, "waiting_queue", None)
            r = wq[0] if wq else None
        rid = getattr(r, "rid", None)
        return None if rid is None else str(rid)
    except Exception:  # noqa: BLE001
        return None


def _prep_request_seen(first_rem: Any, sched: Any) -> bool:
    """(244) Called at every seam IN FRONT of the room decision: does this seam belong to a NEW request? Then (222c)'s budget of small passes starts again
    HERE -- before the room ask reads it (:func:`attempt_in_prep`), not only at the rows hook behind the room decision.

    Z1D45 (4920583b35), a 124 801-token request 3 s behind one of the same length: "VRAMHAUS card=0 ev=pass_start consumer=chunk-room ... grant
    room 0->12602 (+12602) ... grund=room ceiling 12602 MiB" -- no "PF2b: an episode is being prepared" cap, "HOSTROOM episode=11 ROOM-LAYOUT at the
    READY: ... room=12602 MiB ... resident=26" (episodes 2, 8 and 11 of 20; 6858 MiB / resident=437 in the others): the request before had used its four
    small passes, the count still stood when the first room ask of the new request read it. And, a 72 066-token request behind that one: "PREP
    PASS SMALL ends for this request: 4 small pass(es) bridged" at its FIRST pass -- the rows hook knows a new request only by "a rest larger than the last
    seam's", which a shorter prompt behind a longer one never is; "grant room 6858->12602" three passes later.
    New = another request id than the last seam's, or (no id readable) a rest larger than the last seam's -- every seam is noted, so the last one of a
    finished request is its tail. Never raises; True = new."""
    try:
        rem = int(first_rem)
    except (TypeError, ValueError):
        return False
    try:
        rid = _seam_rid(sched)
        was_rid, was_rem = _PREP_REQ.get("rid"), int(_PREP_REQ.get("rem", -1))
        new = (rid != was_rid) if (rid is not None and was_rid is not None) else (rem > was_rem)
        _PREP_REQ["rem"] = rem
        if rid is not None:
            _PREP_REQ["rid"] = rid
        if not new or not seam_request_on():
            return False
        _PREP_REQ["new"] = int(_PREP_REQ.get("new", 0)) + 1
        if int(_PREP_SMALL["n"]) > 0:
            logger.info("%s PREP NEW REQUEST at the seam (rest %d, #%d): the %d small pass(es) counted for the request before are void -- this request "
                        "bridges with its own (%s; formhp-pf2b-seamreq-1126)", MARK, rem, int(_PREP_REQ["new"]), int(_PREP_SMALL["n"]), SEAM_REQ_ENV)
        _PREP_SMALL["n"] = 0
        _PREP_SMALL["rem"] = rem
        return True
    except Exception:  # noqa: BLE001 -- unknown: the rows hook's rule as before
        return False


def prep_pass_max() -> int:
    try:
        return max(1, int(float(os.environ.get(PREP_PASS_MAX_ENV, "") or 4)))
    except ValueError:
        return 4


#: formhp-pf2b-attemptover-1127 (290): a request whose ONE attempt has ended expects no episode any more (default on; 0 = the forced / natural
#: rule asks again at every seam, as before)
PREP_ATTEMPT_OVER_ENV = "FLLIPER_FORMHP_PF2B_PREP_ATTEMPT_OVER"
#: the attempt the seams of a request saw STANDING (its episode number) and that request's id
_PREP_ATTEMPT: Dict[str, Any] = {"episode": -1, "rid": None, "said": -1}
PREP_ATTEMPT_OVER_STATS: Dict[str, int] = {"noted": 0, "over": 0}


def prep_attempt_over_on() -> bool:
    return str(os.environ.get(PREP_ATTEMPT_OVER_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _prep_attempt_over(ex: Any, run: Any, ph: str) -> bool:
    """(290) Has THIS request's attempt ended -- so that no episode will come for it any more?

    The executor starts ONE attempt per gate episode (HostPassExecutor._on_forward: a new EpisodeRun only when the gate's episode is another
    one, or when the degraded plan of an ended attempt is ready), and the household's gate episode lives until the request's prefill is done
    (formhp_chunk_fit._pf2b_haus_episode). The seam did not know: after an ended run it asked the forced / the natural rule again, both said
    "expected" for a rest this long, and the request went on in SMALL passes that bridge to nothing. Z1D71 (12af352e9e), a
    72 064-token request whose READY episode a second request ended ("END reason=break: more than 1 requests in the episode phase=ready
    went=0"): "PREP PASS SMALL: today's pass takes 4096 rows instead of 8384 (rest 50240; attempt episode 15 phase ended) -- an episode is
    expected", four passes of 4096 rows at 313-2711 tok/s until "PREP PASS SMALL ends for this request: 4 small pass(es) bridged and no
    episode is READY", then 15 424-row passes at 3570-3770 tok/s; the request took 28.0 s (20.4 / 18.8 s its neighbours). The room ask of
    those passes was capped as well ((222a) reads the same note).

    While a run stands in a live phase the seam notes it with the request it belongs to (the seam's request id, (244)). True = the run that
    stands has ENDED, it is that noted attempt, the seam is still that request's, the gate's episode is still the run's (no new one begun)
    and no degraded restart is pending. Anything unreadable = False (the rule of before). Never raises."""
    try:
        rid = _PREP_REQ.get("rid")
        if ph not in ("", "ended"):
            if rid is not None:
                if int(_PREP_ATTEMPT.get("episode", -1)) != int(getattr(run, "episode", -1)):
                    PREP_ATTEMPT_OVER_STATS["noted"] += 1
                _PREP_ATTEMPT.update(episode=int(getattr(run, "episode", -1)), rid=rid)
            return False
        if ph != "ended" or run is None or not prep_attempt_over_on():
            return False
        if rid is None or _PREP_ATTEMPT.get("rid") != rid or int(_PREP_ATTEMPT.get("episode", -1)) != int(getattr(run, "episode", -2)):
            return False
        if getattr(run, "degraded_for", None) and not getattr(run, "_restarted", False):
            return False                      # the degraded plan is being made: a new attempt starts with it (pf5l3g)
        src = getattr(ex, "ep_source", None)
        ep = src() if callable(src) else None
        if ep is None or getattr(ep, "ended", False) or ep is not getattr(run, "ep", None):
            return False                      # the gate's episode is gone or another one: the next forward may start an attempt
        PREP_ATTEMPT_OVER_STATS["over"] += 1
        # (290b) Z1D72: "has ended (<bound method EpisodeRun.end_reason of <...EpisodeRun object at" -- end_reason is a method; and the
        # line stood behind EVERY episode (its tail's seam). Named only for an attempt that ended without a stage pass.
        _passes = 0
        try:
            _passes = int((getattr(run, "clock", None) or {}).get("passes", 0))
        except Exception:  # noqa: BLE001
            _passes = 0
        if int(_PREP_ATTEMPT.get("said", -1)) != int(run.episode) and _passes <= 0:
            _PREP_ATTEMPT["said"] = int(run.episode)
            _er = getattr(run, "end_reason", None)
            try:
                _why = str(_er() if callable(_er) else (_er or ""))
            except Exception:  # noqa: BLE001
                _why = ""
            _why = _why or str(getattr(run, "last_pass_why", "") or "")
            logger.info("%s PREP: this request's attempt (episode %d) has ended%s -- one attempt a request: no episode is expected any more, "
                        "today's path goes on at its decided width and room (%s=0 = the forced / natural rule asks again; "
                        "formhp-pf2b-attemptover-1127)", MARK, int(run.episode), f" ({_why[:90]})" if _why else "", PREP_ATTEMPT_OVER_ENV)
        return True
    except Exception:  # noqa: BLE001 -- unknown: the rule of before
        return False


def _prep_expected(first_rem: Any, sched: Any) -> bool:
    """(222b) Will this request's rest go to a layer-bound episode? True = an attempt stands in an early phase, or none stands yet and a FORCED episode is
    due for a rest this long (the gate's own rule: ``force_left`` and ``force_min_tokens``). Only for a request that is alone, never for a boot warm-up
    request, never for a rest of a few passes. (290) Never for a request whose one attempt has ended. Never raises."""
    try:
        from flliper.srt import formhp_pf2b_gate as _g0

        if _g0.no_stage_path():
            return False     # nemochonk-1222: no stage path, no episode -- nothing to bridge to
        _ex0 = _EX.get("ex") if isinstance(globals().get("_EX"), dict) else None
        _run0 = getattr(_ex0, "run", None) if _ex0 is not None else None
        if _run0 is not None and _prep_attempt_over(_ex0, _run0, str(getattr(_run0, "phase", "") or "")):
            return False
        rows = prep_pass_rows()
        if rows <= 0 or first_rem is None or int(first_rem) <= 4 * rows:
            return False
        if _warm_waiting(sched) or not _sched_alone(sched):
            return False
        ex = _EX.get("ex") if isinstance(globals().get("_EX"), dict) else None
        run = getattr(ex, "run", None) if ex is not None else None
        ph = str(getattr(run, "phase", "") or "") if run is not None else ""
        if ph not in ("", "ended"):
            return ph in _PREP_EARLY_PHASES          # an attempt stands: small only up to the LEND
        from flliper.srt import formhp_pf2b_gate as _g

        if int(_g.force_left()) > 0 and int(first_rem) >= int(_g.force_min_tokens()):
            return True
        return _natural_expected(first_rem)       # (276) no forced episode is due: the request's own, natural plan
    except Exception:  # noqa: BLE001 -- unknown: today's width
        return False


#: formhp-pf2b-prepnatural-1126 (276): a request whose NATURAL plan will be "stages" is expected at its first seam too (default on; 0 = only a
#: forced episode is expected before its attempt stands, as before). Read at every seam: the switch file changes it in the running server.
PREP_NATURAL_ENV = "FLLIPER_FORMHP_PF2B_PREP_NATURAL"
PREP_NATURAL_STATS: Dict[str, int] = {"asked": 0, "expected": 0, "today": 0, "planned_today": 0, "inactive": 0, "below_floor": 0}


def prep_natural_on() -> bool:
    return str(os.environ.get(PREP_NATURAL_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _natural_expected(first_rem: Any) -> bool:
    """(276) No attempt stands and no forced episode is due: will this request's own plan send its rest to a layer-bound episode?

    Every figure of 26.11. was measured with FLLIPER_FORMHP_PF2B_FORCE_FIRST_N=5000 -- there the seam in front of the plan already says
    "expected" (``force_left``), the pass that bridges the planning takes 4096 rows and its room ask is capped ((222a)). In operation the
    switch file says FORCE_FIRST_N=0: the same seam said "not expected", the pass in which the plan arrives ran at today's decided width
    (10 496 rows of a 72k request: "the room lent in this pass widens it: 64 -> 10496 rows") with today's room, and the episode inherited
    that room -- what (239) names for a run that had ended ("READY room=9906 ... resident=26", 125k 41.1 s against 22 s where the attempt
    stood). The seam now asks what the gate will ask when the plan is there: this boot's measured layer-bound episodes against today's
    faster rate (formhp_pf2b_lbprice.plan_verdict, the rule of (187)). "today" = not expected. Nothing measured and no seed = the
    planner's verdict will stand, and for a rest this long that is "stages" in every boot since Z1C86: expected. A plan that is there and
    is NOT "stages" (the gate's episode: ``plan_done`` without a plan) ends the expectation at once; (222c)'s budget ends it for a request
    whose attempts keep being refused. Never for a gate that is off or inactive, an executor that is off ((271)), a rest below the forced
    minimum. Never raises."""
    S = PREP_NATURAL_STATS
    try:
        if not prep_natural_on():
            return False
        import sys as _sys

        from flliper.srt import formhp_pf2b_gate as _g

        rem = int(first_rem)
        st = getattr(_g, "_STATE", {}).get("state")
        if not _g.switch_on() or st is None or not getattr(st, "active", False) or _g.exec_off_now():
            S["inactive"] += 1
            return False
        # nemochonk-1222 (v100): a NATURAL episode begins only at the gate's pending floor (formhp_pf2b_gate.below_pending_floor,
        # min_pending_tokens = 100000) -- the forced minimum (FORCE_MIN_TOKENS, 8192) is a test's own and
        # never counts here. Before, a 16k-100k rest was "expected" by this branch whenever the planner would say "stages" and bridged
        # PREP_PASS_MAX small passes to an episode the gate never begins.
        if rem < max(int(_g.force_min_tokens()), int(_g.min_pending_tokens())):
            S["below_floor"] = int(S.get("below_floor", 0)) + 1
            return False
        S["asked"] += 1
        cf = _sys.modules.get("flliper.srt.formhp_chunk_fit")
        for holder, key in ((getattr(cf, "LONGREST_EP", None), "pf2b"), (getattr(cf, "PF2B_HAUS_EP", None), "ep")):
            ep = holder.get(key) if isinstance(holder, dict) else None
            if (ep is not None and not getattr(ep, "ended", False) and getattr(ep, "plan_done", False) and getattr(ep, "plan", None) is None
                    and not getattr(ep, "forced", None)):
                S["planned_today"] += 1          # this request's plan is there and is not "stages": today's path, at its width
                return False
        from flliper.srt import formhp_pf2b_gain as _gn
        from flliper.srt import formhp_pf2b_lbpool as _lbp
        from flliper.srt import formhp_pf2b_lbprice as _lbpr

        if not _lbp.on():
            S["inactive"] += 1
            return False
        v = _lbpr.plan_verdict(rem, float(_gn.today_rate_high(_lbpr.GATE_FIRST_PASS_ROWS)))
        if v is not None and str(v.get("verdict")) == "today":
            S["today"] += 1
            return False
        S["expected"] += 1
        if S["expected"] <= 4 or S["expected"] % 32 == 0:
            logger.info("%s PREP EXPECTED (natural): a rest of %d rows will be planned \"stages\" (%s) -- this seam's pass only bridges the "
                        "planning (%s rows, capped room ask), no forced episode is due (#%d; asked %d, today %d, planned today %d; %s=0 = only "
                        "a forced episode is expected; formhp-pf2b-prepnatural-1126)", MARK, rem,
                        "nothing measured yet: the planner's verdict stands" if v is None else str(v.get("text", ""))[:120], prep_pass_rows(),
                        S["expected"], S["asked"], S["today"], S["planned_today"], PREP_NATURAL_ENV)
        return True
    except Exception:  # noqa: BLE001 -- unknown: today's width
        return False


def _prep_pass_rows(decided: int, first_rem: Any, sched: Any) -> Optional[int]:
    """(222b) -> the rows today's pass takes at a seam where an episode is expected (``prep_pass_rows``, never more than decided), None = the decided width.

    Z1D30 (acb2e08a42): "0ce653 28864+43008", "c1b353 31232+81920" -- TWO passes of today's path (14 464 + 14 400 rows, ~3.3k tok/s) ran in
    front of the READY, the episode got 43 008 of a 72 064-token request; Z1D24: "14464+57344". Whether one pass or two depends on whether the plan
    was there when the first forward began. Either way the passes in front only bridge the time until the LEND can go out with a forward: a
    small pass bridges it as well, the rows it does not take go through the episode (5-6k tok/s). Fewer rows than priced: never an unbooked byte."""
    try:
        if not _EX.get("prep_seam"):
            return None
        rows = prep_pass_rows()
        if not (0 < rows < int(decided)):
            return None
        # (222c) a request bridges with at most ``prep_pass_max`` small passes. Z1D32 (c5a23000d2, the cut with an attention layer on each
        # V100): no episode came about ("the V100 rooms were not lent within 4 forwards", three attempts a request), a forced
        # episode stayed due, and EVERY pass of the request ran at 4096 rows: 125k in 60.3 / 59.6 s, 206k in 97.6 s (today's path alone:
        # ~33 / ~57 s). A new request = a rest larger than the last seam's.
        try:
            rem = int(first_rem)
        except (TypeError, ValueError):
            rem = -1
        if rem > int(_PREP_SMALL["rem"]):
            _PREP_SMALL["n"] = 0
        _PREP_SMALL["rem"] = rem
        if int(_PREP_SMALL["n"]) >= prep_pass_max():
            if int(_PREP_SMALL["n"]) == prep_pass_max():
                _PREP_SMALL["n"] += 1
                logger.info("%s PREP PASS SMALL ends for this request: %d small pass(es) bridged and no episode is READY -- today's path goes on "
                            "at its decided width (%s; formhp-pf2b-preppass-1125)", MARK, prep_pass_max(), PREP_PASS_MAX_ENV)
            return None
        _PREP_SMALL["n"] += 1
        return int(rows)
    except Exception:  # noqa: BLE001
        return None


def test_pass_rows(sched: Any, decided: int, first_rem: Any, page: int = 1) -> int:
    """(49c) the rows a pass of today's path TAKES under the test switch (:func:`test_prep_rows` > 0, else ``decided``): today's path runs at its decided
    width down to ``FLLIPER_FORMHP_PF2B_TEST_HOLD_REST`` rows before the prompt's end (default 4096) -- the episode is prepared meanwhile, one step per
    forward --, and CRAWLS from there (``test_prep_rows`` rows a pass, ~240 tok/s) until the episode is READY and takes what is left. A test then costs
    the stage ~2-3k tokens however long the prompt had to be for the room's long-rest episode to begin at all (> one pass: ~17k tokens)."""
    small = int(test_prep_rows(sched))
    if small <= 0 or first_rem is None:
        return int(decided)
    try:
        hold = max(0, int(float(os.environ.get("FLLIPER_FORMHP_PF2B_TEST_HOLD_REST", "4096") or 4096)))
    except ValueError:
        hold = 4096
    rem = int(first_rem)
    if rem > hold:
        return max(int(page), min(int(decided), rem - hold))
    return max(int(page), min(int(decided), small))


def test_prep_rows(sched: Any = None) -> int:
    """formhp-pf2b-kurztest-1122 (49), a TEST switch (default OFF): ``FLLIPER_FORMHP_PF2B_TEST_PREP_ROWS=<rows>`` caps the width of every pass of today's
    path while a forced test episode can still come or is being prepared (not READY).
    An episode is prepared one step per host forward (plan, book, swap, lend, lendopen: ~10-20 s) while today's path
    goes on at ~3700 tok/s -- Z1B68: prompts of 31977 and 45489 tokens were through after three passes, "episode ended in phase lendopen", no stage pass.
    With small passes the same steps cost a few thousand tokens and the episode takes the rest of a SHORT prompt (the late phases already hold the pass:
    LB_PHASE_SPIN_S). 0 when the switch is off, when the episode is READY (its pass takes the full width), when no forced episode is left -- and for a
    boot warm-up request (``sched``'s queue: the C++ engine's recording phases need their own widths)."""
    try:
        rows = int(float(os.environ.get("FLLIPER_FORMHP_PF2B_TEST_PREP_ROWS", "0") or 0))
        if rows <= 0:
            return 0
        if sched is not None and _warm_waiting(sched):
            return 0
        ex = _EX.get("ex") if isinstance(globals().get("_EX"), dict) else None
        run = getattr(ex, "run", None) if ex is not None else None
        if run is not None:
            return 0 if getattr(run, "phase", "") == "ready" else rows
        from flliper.srt import formhp_pf2b_gate as _g

        return rows if int(_g.force_left()) > 0 else 0
    except Exception:  # noqa: BLE001 -- a test switch never changes the path by an error
        return 0


def _flag(rep: Any, key: str) -> bool:
    """A V100 reply flag as the host reads it (1 / True = set; absent / unreadable = not set)."""
    try:
        return int((rep or {}).get(key, 0) or 0) == 1
    except (TypeError, ValueError):
        return False
_GAIN_SYNC_SAID = [False]


def _gain_mod() -> Any:
    """PF5a: the measured-gain module (formhp_pf2b_gain) when its switch is on, else None. Never raises."""
    try:
        from flliper.srt import formhp_pf2b_gain as _g

        return _g if _g.enabled() else None
    except Exception:  # noqa: BLE001 -- an instrument
        return None


def _gain_activity(run: Any) -> None:
    """PF5a: tag the today's-path rounds that close from now on: ``idle`` (no attempt running) or ``setup`` (an attempt books / swaps / arms / waits for its first GO)."""
    g = _gain_mod()
    if g is not None:
        g.set_activity("idle" if (run is None or getattr(run, "phase", "ended") == "ended") else "setup")


def _gain_begin(run: Any, t0: float) -> None:
    g = _gain_mod()
    if g is None:
        return
    try:
        if getattr(run, "first_go_ms", None) is None:
            run.first_go_ms = (float(t0) - float((getattr(run, "clock", None) or {}).get("t0", t0))) * 1e3
        g.stage_pass_begin()
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _gain_sync() -> None:
    """PF5a: the stage pass's wall ends after the same stream sync PrefillClock's wall ends with (formhp_pdconc_tsafe.stream_sync: the current stream while a side chunk runs, else the device).
    A failure here is NOT raised from the instrument: the same error surfaces at the scheduler's next sync (named once)."""
    if _gain_mod() is None:
        return
    try:
        from flliper.srt.formhp_pdconc_tsafe import stream_sync

        stream_sync()
    except Exception as exc:  # noqa: BLE001
        if not _GAIN_SYNC_SAID[0]:
            _GAIN_SYNC_SAID[0] = True
            logger.warning("%s PF5a stage-pass sync failed (%s: %s) -- the pass wall is the host's; the error surfaces at the next sync", MARK, type(exc).__name__, str(exc)[:120])


def _gain_end(rows: int) -> None:
    try:
        from flliper.srt import formhp_pf2b_gain as _g

        _g.stage_pass_end(int(rows))
    except Exception:  # noqa: BLE001 -- an instrument
        pass


ENV = "FLLIPER_FORMHP_PF2B_EXEC"
FE_NAME = "pf2b-run"
HOST = "5090"
HOST_RANK = 0
STATE_ARG = struct.Struct("<iiq")   # request ordinal, layers, prefix
#: credit blocks (K2, 09.11.): four bands of BAND_SIZE over formhp_pf2b_boot.CREDIT_BLOCKS (4 x 16); state in AND out share STATE_BAND
#: (one direction per (src, dst) pair, so no clash); the old CREDIT_BAND = 8 put kv and state-out of the same segment on one block
BAND_SIZE = 16
HAND_BAND = 0
KV_BAND = 16
AUX_BAND = 32
STATE_BAND = 48
#: DFLASH aux rows of a remote segment: byte link ("aux", card, 0, li), payload bf16 [n_aux, rows, hidden]
AUX_KIND = "aux"
_BANDS = {"hand": HAND_BAND, "kv": KV_BAND, AUX_KIND: AUX_BAND, "state": STATE_BAND}


def enabled() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


class StageAbort(RuntimeError):
    """A named abort of a running stage episode (after GO): the host's state of its own layers has advanced -- no silent re-run."""


# ---------------------------------------------------------------------------------------------------------------------------------------------
# formhp-pf2b-verdictwatch-1201 (449): the HOST reads the stage cards' FAILED verdict BESIDE its pass
# ---------------------------------------------------------------------------------------------------------------------------------------------
# Z1E75 (bcb365f770) 01.12., five cards, 126 243 tokens: both V100 "STAGE PASS FAILED: ... StageRefused: graph capture for width 2048
# nreq 2 at run time is FORBIDDEN ... this member serves on; 0 wait(s) / arrival word(s) of its links released" -- and the host stood: "FORWARD-
# HANG rank=pp0-tp0 forward_ct=135 has not moved for 30.0s", its thread in _first_appearance <- send_bytes <- FlagHandoffSender.put (the state of
# the request's prefix for a stage card, behind the credit wait of a slot the failed card never took), 8 min until the server was restarted by
# hand. The same class a second time: Z1C79 a failed 3080a, the host hung in _state_home -> (166d) lets the FAILED card raise the
# credit words its receivers owe. A card that fails BEFORE it built a receiver has none to raise (the "0 wait(s)" above), and the host read the
# verdict only behind the pass's collects (_stage_verdicts). So the host looks itself: a thread beside the pass loads the stage ranks' verdict
# words every 50 ms; FAILED -> ``run.stage_failed`` is set, the host's OWN queued waits are written free (every step, until the pass has left:
# a put behind the release queues the next one), and the pass's checkpoints (every state put, every block, every collect) end it by name --
# StageAbort -> _abort_pass, as _stage_verdicts did. Nothing a failed pass brought home is applied: the request is aborted with its radix
# insert off. FLLIPER_FORMHP_PF2B_VERDICT_WATCH=0 = the verdict is read behind the collects only, as before.
VERDICT_WATCH_ENV = "FLLIPER_FORMHP_PF2B_VERDICT_WATCH"
VERDICT_WATCH_STEP_ENV = "FLLIPER_FORMHP_PF2B_VERDICT_WATCH_STEP_MS"
VERDICT_WATCH_STATS: Dict[str, int] = {"passes": 0, "seen": 0, "released": 0}
#: formhp-pf2b-passbeat-1201 (453): time.monotonic() of the host's last stage-pass checkpoint (every state put, block, collect). A host
#: pass of 245 760 rows is ONE forward of 40-60 s: the forward-hang watchdog (invariant_checker.check_forward_hang_once: "forward_ct has
#: not moved for 30 s") called every one of them a hang and dumped the stack (Z1E77: five lines in two healthy passes).
PASS_BEAT: List[float] = [0.0]


def verdict_watch_on() -> bool:
    return str(os.environ.get(VERDICT_WATCH_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def verdict_watch_step_s() -> float:
    try:
        return min(2.0, max(0.005, float(os.environ.get(VERDICT_WATCH_STEP_ENV, "50") or 50) / 1e3))
    except (TypeError, ValueError):
        return 0.05


def failed_stage_ranks(run: Any) -> List[int]:
    """The stage ranks whose END2 verdict says FAILED for the run's episode -- one load of each rank's verdict word (a shared page: any thread
    may read it). [] = none, no END2 page, no stage ranks, unreadable. Never raises."""
    try:
        page = E2.page()
        ranks = list(run._stage_ranks()) if page is not None else []
        if not ranks:
            return []
        q = page.quorum(ranks, int(run.episode))
        return [int(r) for r in (getattr(q, "failed", ()) or ())]
    except Exception:  # noqa: BLE001 -- unreadable: the pass goes on as before
        return []


def stage_failed_check(run: Any) -> None:
    """(449) a checkpoint of the host's pass: a stage card's FAILED verdict was seen beside the pass -> the pass ends HERE, by name."""
    bad = getattr(run, "stage_failed", None)
    if bad:
        raise StageAbort(f"{MARK}: stage card(s) of rank {list(bad)} FAILED their pass of episode {int(getattr(run, 'episode', -1) or -1)} (END2 "
                         "verdict, seen beside the host's pass) -- the pass ends here, nothing that came home from it is applied as state")


class VerdictWatch:
    """(449) the look beside ONE host pass. ``tick()`` is one look (a test drives it without the thread): -> the words released by it."""

    def __init__(self, run: Any, *, read: Optional[Callable[[], Sequence[int]]] = None, release: Optional[Callable[[], int]] = None,
                 step_s: Optional[float] = None):
        self.run = run
        self.read = read if read is not None else (lambda: failed_stage_ranks(run))
        self.release = release if release is not None else getattr(run, "_release_own_waits", None)
        self.step_s = float(verdict_watch_step_s() if step_s is None else step_s)
        self.bad: List[int] = []
        self.released = 0
        self.rounds = 0
        self.t0 = time.perf_counter()
        self.t_seen: Optional[float] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def tick(self) -> int:
        if not self.bad:
            bad = [int(r) for r in (self.read() or ())]
            if not bad:
                return 0
            self.bad = bad
            self.t_seen = time.perf_counter()
            self.run.stage_failed = list(bad)           # FIRST the word the checkpoints read, THEN the release that lets the thread reach one
            VERDICT_WATCH_STATS["seen"] += 1
            logger.error("%s episode=%s VERDICT-WATCH: stage card(s) of rank %s FAILED their pass (END2 verdict) %.0f ms into the host's pass -- "
                         "the host's own queued waits are written free every %.0f ms until the pass has left, its next checkpoint ends it by "
                         "name (%s=0 = the verdict is read behind the collects only; formhp-pf2b-verdictwatch-1201)", MARK,
                         getattr(self.run, "episode", "?"), bad, (self.t_seen - self.t0) * 1e3, self.step_s * 1e3, VERDICT_WATCH_ENV)
        n = 0
        try:
            n = int(self.release() or 0) if callable(self.release) else 0
        except Exception:  # noqa: BLE001 -- a release never raises
            n = 0
        self.rounds += 1
        self.released += n
        VERDICT_WATCH_STATS["released"] += n
        return n

    def _main(self) -> None:
        while not self._stop.wait(self.step_s):
            try:
                self.tick()
            except Exception:  # noqa: BLE001 -- an unreadable page / a run that ended: the next step looks again
                pass

    def start(self) -> "VerdictWatch":
        VERDICT_WATCH_STATS["passes"] += 1
        t = threading.Thread(target=self._main, name="pf2b-verdict-watch", daemon=True)
        self._thread = t
        t.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout=1.0)
        if self.bad and self.t_seen is not None:
            logger.info("%s episode=%s VERDICT-WATCH: the host's pass left %.0f ms after the FAILED verdict of rank %s; %d wait(s) of the host's "
                        "own streams written free in %d look(s)", MARK, getattr(self.run, "episode", "?"),
                        (time.perf_counter() - self.t_seen) * 1e3, self.bad, self.released, self.rounds)


def release_kept_late(at_episode: int) -> int:
    """formhp-pf2b-keptlate-1201 (451), the host's half at an episode's C3: for every EARLIER failed episode whose regions are kept -- has every
    rank of the world written the STOP of a later episode since (formhp_pf2b_end2.late_proven)? Then the host frees its own kept region of
    that episode and the account's items of it go (the TP owners free theirs by the same words, at their own close). -> episodes released.
    Never raises (the regions stay kept, as before)."""
    try:
        pg = E2.page()
        if pg is None or not E2.kept_late_on():
            return 0
        from flliper.srt import formhp_pf2b_epreg as _epr
        from flliper.srt import formhp_vram_haus as _vh

        boss = getattr(_vh, "BOSS", None)
        items = [k for k in (boss.kept_regions() if boss is not None else ()) if not k.releasable]
        eps = {int(k.episode) for k in items}
        eps |= {int(ent.get("episode", -1)) for ent in _RETIRED if int(ent.get("rank", -1)) == HOST_RANK and ent.get("own") is not None}
        n = 0
        for e in sorted(x for x in eps if 0 <= x < int(at_episode)):
            if not E2.late_proven(pg, range(int(pg.world)), e):
                continue
            mib, errs_all = 0.0, []
            for ent in _RETIRED:
                own = ent.get("own")
                if own is None or int(ent.get("rank", -1)) != HOST_RANK or int(ent.get("episode", -1)) != e:
                    continue
                mib += float(getattr(own, "nbytes", 0) or 0) / float(1 << 20)
                _ms, errs = _epr.free_own(own)
                errs_all += list(errs)
                ent["own"] = None
            back = boss.release_kept_episode(e, why=f"every rank wrote the STOP of an episode later than {e} (asked at C3 of episode "
                                                    f"{int(at_episode)})") if boss is not None else {}
            n += 1
            logger.warning("%s KEPT-RELEASED card=%s rank=%d episode=%d at_episode=%d mib=%.1f account=%s%s -- every rank wrote the STOP of a later "
                           "episode: nothing of episode %d is queued anywhere, the host region is freed and the kept items leave the account "
                           "(%s=0 = kept for the rest of the boot; formhp-pf2b-keptlate-1201)", E2.MARK, HOST, HOST_RANK, e, int(at_episode), mib,
                           {int(c): round(float(m)) for c, m in sorted(back.items())},
                           f" release_errors={len(errs_all)} first={errs_all[0]}" if errs_all else "", e, E2.KEPT_LATE_ENV)
        return n
    except Exception as exc:  # noqa: BLE001 -- named: kept, as before
        logger.warning("%s the late release of kept regions raised (%s: %s) -- they stay kept", MARK, type(exc).__name__, str(exc)[:160])
        return 0


def verdict_watch_begin(run: Any) -> Optional[VerdictWatch]:
    """(449) the look beside a host pass that starts now: None = the switch is off / no END2 page / no stage card but the host's. Never raises."""
    try:
        if run is None or not verdict_watch_on() or E2.page() is None or not list(run._stage_ranks()):
            return None
        if getattr(run, "stage_failed", None) is None:
            run.stage_failed = None
        return VerdictWatch(run).start()
    except Exception:  # noqa: BLE001 -- no look: the verdict is read behind the collects, as before
        return None


# ---------------------------------------------------------------------------------------------------------------------------------------------
# pure wire helpers (host, 3080 and V100 derive the same values)
# ---------------------------------------------------------------------------------------------------------------------------------------------


def link_segments(segments: Sequence[Tuple[str, int, int]], host: str = HOST) -> Tuple[List[Tuple[str, int, int]], int]:
    """The plan's segments padded with an empty host segment for the input (first segment elsewhere) / the output (last elsewhere) ->
    (padded list, pad_in). The route index of the order's segment i is ``i + pad_in``; the output link is the last padded index."""
    segs = [(str(c), int(a), int(b)) for c, a, b in segments]
    if not segs:
        raise ValueError("no segments")
    pad_in = int(segs[0][0] != host)
    out = ([(host, segs[0][1], segs[0][1])] if pad_in else []) + segs
    if segs[-1][0] != host:
        out.append((host, segs[-1][2], segs[-1][2]))
    return out, pad_in


def byte_layout(nbytes: int, *, depth: int = 2, framed: bool = False) -> HandoffLayout:
    """The byte link inside a route of ``nbytes``: width 1, ``depth`` slots, the largest row (16 B multiple) whose layout fits."""
    lo, hi = 16, max(16, int(nbytes))
    best = None
    while lo <= hi:
        mid = ((lo + hi) // 2) // 16 * 16 or 16
        L = HandoffLayout(width=1, depth=int(depth), hc_row_bytes=mid, ple_row_bytes=0, ids_row_bytes=0, framed=bool(framed))
        if L.required_bytes <= int(nbytes):
            best = L
            lo = mid + 16
        else:
            hi = mid - 16
    if best is None:
        raise ValueError(f"route of {nbytes} B holds no byte link of depth {depth}")
    return best


def credit_index(kind: str, li: int) -> int:
    """The credit block of link ``li`` (the PADDED route index) of ``kind``: band + li (K2)."""
    if kind not in _BANDS:
        raise ValueError(f"no credit band for link kind {kind!r}")
    if not 0 <= int(li) < BAND_SIZE:
        raise ValueError(f"link index {li} outside the credit band (0..{BAND_SIZE - 1})")
    return _BANDS[kind] + int(li)


def spec_bytes(spec: Sequence[Tuple[str, Tuple[int, ...], torch.dtype]]) -> int:
    n = 0
    for _k, shp, dt in spec:
        c = 1
        for s in shp:
            c *= int(s)
        n += c * torch.empty((), dtype=dt).element_size()
    return n


def pack_payload(payload: Mapping[str, torch.Tensor], spec: Sequence[Tuple[str, Tuple[int, ...], torch.dtype]]) -> torch.Tensor:
    """The payload as one uint8 tensor in the spec's order (a missing / misshapen key is a named error)."""
    parts = []
    for k, shp, dt in spec:
        t = payload.get(k)
        if t is None or tuple(t.shape) != tuple(shp) or t.dtype != dt:
            raise ValueError(f"PF2B-WIRE: payload key {k}: got {None if t is None else (tuple(t.shape), t.dtype)}, want {(shp, dt)}")
        parts.append(t.contiguous().view(torch.uint8).reshape(-1))
    if not parts:
        return torch.zeros(0, dtype=torch.uint8)
    return torch.cat([p.to(parts[0].device) for p in parts])


def unpack_payload(buf: torch.Tensor, spec: Sequence[Tuple[str, Tuple[int, ...], torch.dtype]]) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    o = 0
    for k, shp, dt in spec:
        es = torch.empty((), dtype=dt).element_size()
        n = es
        for s in shp:
            n *= int(s)
        out[k] = buf[o: o + n].view(dt).reshape(shp)
        o += n
    if o != buf.numel():
        raise ValueError(f"PF2B-WIRE: payload of {buf.numel()} B, the spec says {o} B")
    return out


def send_bytes(sender: Any, seq0: int, buf: torch.Tensor, arg: bytes = b"", check: Optional[Callable[[], Any]] = None) -> int:
    """``buf`` over a byte link in ceil(n / row) puts starting at use ``seq0`` -> puts made. ``check`` (449): called before every put -- the
    host's checkpoint for a stage card's FAILED verdict (a put may stand behind the credit of a slot a failed card never takes)."""
    row = int(sender.L.hc_row_bytes)
    n = int(buf.numel())
    k = 0
    for o in range(0, max(n, 1), row):
        if check is not None:
            check()
        sender.put(seq0 + k, arg, buf[o: o + row].reshape(1, -1) if n else buf.new_zeros((1, 0)))
        k += 1
    return k


def handoff(receiver: Any, like: torch.Tensor) -> None:
    """The consuming (current) stream waits for everything the receiver's chain queued (its lands): a chain stream is not the compute stream."""
    ch = getattr(receiver, "chain", None)
    if ch is not None and like.is_cuda and hasattr(ch, "handoff"):
        ch.handoff(torch.cuda.current_stream(like.device))


def recv_bytes(receiver: Any, seq0: int, n: int, out: torch.Tensor) -> int:
    """``n`` bytes of a byte link into ``out`` (uint8, >= n) in ceil(n / row) takes from use ``seq0`` -> takes made. ``take`` lands
    ``rows x hc_row_bytes`` bytes, so a piece shorter than the row (the last one of nearly every payload) lands through a row-sized scratch;
    the consuming stream then waits for the chain (:func:`handoff`) before the tail copy. Wire-identical to formhp_pf2b_stagesvc.recv_bytes."""
    row = int(receiver.L.hc_row_bytes)
    n = int(n)
    k = 0
    tmp = None
    tails = []
    for o in range(0, max(n, 1), row):
        m = min(row, n - o)
        if m == row:
            receiver.take(seq0 + k, 1, out[o: o + row].view(1, -1))
        else:
            if tmp is None:
                tmp = torch.empty(1, row, dtype=torch.uint8, device=out.device)
            receiver.take(seq0 + k, 1, tmp)
            tails.append((o, m))
        k += 1
    handoff(receiver, out)
    for o, m in tails:
        if m > 0:
            out[o: o + m].copy_(tmp.view(-1)[:m])
    return k


def byte_puts(n: int, layout: HandoffLayout) -> int:
    return max(1, -(-int(n) // int(layout.hc_row_bytes)))


COLLECT_BEHIND_ENV = "FLLIPER_FORMHP_PF2B_COLLECT_BEHIND"


def collect_behind_for(stage_cards: int) -> int:
    """(213) blocks the host collects behind its hand-overs for a chain of ``stage_cards`` stage cards: ``FLLIPER_FORMHP_PF2B_COLLECT_BEHIND``
    = "auto" (default: stage cards - 1, at least 1) or a number (1 = the order of before). Read at every pass (the switch file)."""
    raw = str(os.environ.get(COLLECT_BEHIND_ENV, "auto") or "auto").strip().lower()
    want = int(raw) if (raw.isdigit() and int(raw) >= 1) else max(1, int(stage_cards) - 1)
    cap = collect_behind_cap()
    if want > cap:
        if not _COLLECT_CAP_SAID.get(want):
            _COLLECT_CAP_SAID[want] = True
            logger.warning("%s CHAIN-DEPTH: %d block(s) behind the hand-overs asked (%s=%s, %d stage card(s)) -- held at %d (the slots of the shallowest K/V "
                           "link + of a stage's inbox): a block more behind and the chain stands (formhp-pf2b-chaincap-1126)", MARK, want, COLLECT_BEHIND_ENV, raw,
                           int(stage_cards), cap)
        return cap
    return want


#: formhp-pf2b-chaincap-1126 (253): the most blocks the host may let run behind its hand-overs = the slots of the shallowest K/V link (2: a
#: segment with three attention layers, formhp_pf2b_regions.kv_link_depth) + the slots of a stage's inbox (2)
COLLECT_BEHIND_MAX = 4
_COLLECT_CAP_SAID: Dict[int, bool] = {}


def collect_behind_cap() -> int:
    """formhp-pf2b-chaincap-1126 (253). Z1D49 (ba4ea04dd3), five cards, the switch file set by hand: 4 behind ran (two 72k
    requests, "tok_s=4150" / "4439" -- no faster than 3); 5 behind stood: "... CHAIN-DEPTH: 6 stage card(s) -> the host collects 5
    block(s) behind its hand-overs", 36 s later "DETACH PEER rank 4 ERROR: StageServiceError: ... card=v100b episode=28 pass 0: StageRefused:
    pass 1: a flag never came (wait status 1)", the scheduler ended, the server restarted. A stage's K/V of block n waits for the slot of block
    n - 2 (the link was 2 deep), freed when the host collects that block; meanwhile the stage holds block n and its inbox takes two more -- with
    5 behind the collect of block n - 2 stands behind the hand-over of block n + 3, which has no slot. "auto" (stage cards - 1) is held by the
    same cap: a chain of six stage cards would ask 5."""
    return COLLECT_BEHIND_MAX


V100_CHAIN_GUARD_ENV = "FLLIPER_FORMHP_PF2B_V100_CHAIN_GUARD"


def v100_chain_refusal(plan: Any) -> Optional[str]:
    """formhp-pf2b-v100chainguard-1126 (259): a chain with a V100 stage in which the 5090 holds a segment BEHIND the first one is refused by name
    (the request goes today's path) -- None = the chain may run. Default on; ``FLLIPER_FORMHP_PF2B_V100_CHAIN_GUARD=0`` = no check.

    Z1D54 (848bdce710), chain g25t, the first UNFORCED episode the planner chose for a 206k request ("plan episode: verdict=stages reason=gain
    +42.0 %; layer-bound, measured this boot: ... = +24.5 %"): " episode=11 READY stages=5090:[0,26),v100b:[26,27),5090:[27,28),3080a:[28,36),
    v100a:[36,39),5090:[39,41),3080b:[41,48)" -- the cut gave the 3080s 8 and 7 layers and the 5090 the layers between; 36 s later "DETACH PEER rank 4
    ERROR: StageServiceError: ... card=v100b episode=11 pass 0: StageRefused: pass 1: a flag never came (wait status 1) or 3044880 inbound tile(s) never
    matched", rank 3 the same a second later, the scheduler ended, the server restarted (the same on Z1D55). Every chain that ran with a V100
    stage has the 5090 FIRST and only there (forced episodes: "5090:[0,26),v100b:[26,27),3080a:[27,36),v100a:[36,39),3080b:[39,48)"); what exactly
    stands in the other form is not found -- until it is, such a chain does not start."""
    if str(os.environ.get(V100_CHAIN_GUARD_ENV, "1") or "1").strip().lower() in ("0", "false", "off", "no"):
        return None
    try:
        segs = sorted(((str(s.card), int(s.l0), int(s.l1)) for s in (getattr(plan, "stages", None) or ()) if int(s.l1) > int(s.l0)),
                      key=lambda x: (x[1], x[2]))
    except Exception:  # noqa: BLE001 -- a plan this cannot read: no verdict here (the cut's own checks decide)
        return None
    if not any(c in V100_CARDS for c, _a, _b in segs):
        return None
    mid = [(a, b) for i, (c, a, b) in enumerate(segs) if c == HOST and i > 0]
    if not mid:
        return None
    return ("the cut puts the 5090 between stage cards (layers " + ", ".join(f"[{a},{b})" for a, b in mid) + " in "
            + "".join(f"{c}[{a},{b})" for c, a, b in segs) + ") and a V100 stage is in the chain -- such a chain stands (\"a flag never came\" on the "
            "V100 stages, the server ended: Z1D54 14:05:50Z); today's path instead (formhp-pf2b-v100chainguard-1126)")


ARM_ANSWER_ENV = "FLLIPER_FORMHP_PF2B_ARM_ANSWER_S"


def arm_answer_s() -> float:
    """(208) how long the host waits for a late (V100) seat's answer to the ARM before the episode is refused by name (default 60 s)."""
    try:
        return max(1.0, float(os.environ.get(ARM_ANSWER_ENV, "") or 60.0))
    except ValueError:
        return 60.0


def _cut_without(ep: Any) -> Dict[str, str]:
    """formhp-pf2b-recutboot-1126 (263): the stage cards this episode has already lost -> card: why. A degrade for room names its cards (``ep.degrade_log``); a
    V100 dropped at the booking (``ep.v100_dropped``: a reading too old, a failed ask, no graph measurement) took the plan WITHOUT a V100 stage, so every
    V100 is gone. The layer-bound cut reads this and does not bring them back (formhp_pf2b_lbswap.recut ``without``). Never raises."""
    out: Dict[str, str] = {}
    try:
        for cards, why in (getattr(ep, "degrade_log", None) or ()):
            for c in cards:
                out[str(c)] = f"this episode was re-planned without it ({str(why)[:90]})"
        if getattr(ep, "v100_dropped", None):
            for c in V100_CARDS:
                out.setdefault(str(c), "the V100 stage of this episode was dropped at the booking (" + ",".join(sorted(str(x) for x in ep.v100_dropped)) + ")")
    except Exception:  # noqa: BLE001
        pass
    return out


def _cut_requests(forward_batch: Any) -> int:
    """(206) the requests of the forward that plans the episode (what a boot-captured card's pools must hold); 1 where it cannot be read."""
    try:
        return max(1, len(pass_reqs(forward_batch))) if forward_batch is not None else 1
    except Exception:  # noqa: BLE001 -- a batch this cannot be read from: one request
        return 1


CLOSE_IDLE_ENV = "FLLIPER_FORMHP_PF2B_CLOSE_IDLE"
_CLOSE_IDLE = {"n": 0, "ms": 0.0}


def _close_idle_begin() -> bool:
    """(204) IDLE to the partner cards before this thread waits for an episode's close (default on; 0 = they stay armed, as before). -> True
    = it was rung (the BUSY of :func:`_close_idle_end` is owed). Never raises."""
    if str(os.environ.get(CLOSE_IDLE_ENV, "1") or "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    try:
        from flliper.srt import formhp_peerwake as _pw

        _pw.ring_idle()
        return True
    except Exception:  # noqa: BLE001 -- no ringer: the wait of before
        return False


def _close_idle_end(rung: bool, waited_ms: float = 0.0) -> None:
    """(204) BUSY again -- ALWAYS when the IDLE went out (the pass that follows needs the cards armed). Never raises."""
    if not rung:
        return
    try:
        from flliper.srt import formhp_peerwake as _pw

        _pw.ring_busy()
    except Exception:  # noqa: BLE001
        pass
    _CLOSE_IDLE["n"] += 1
    _CLOSE_IDLE["ms"] += float(waited_ms)
    if _CLOSE_IDLE["n"] <= 3 or waited_ms > 2000.0:
        logger.info("%s CLOSE-IDLE #%d: the partner cards were told IDLE while this thread waited %.0f ms for an episode's close (a V100 frees "
                    "its region only with its armed idle wait ended), BUSY again before today's next pass (%s=0 = they stay armed; "
                    "formhp-pf2b-closeidle-1125)", MARK, int(_CLOSE_IDLE["n"]), float(waited_ms), CLOSE_IDLE_ENV)


KV_IN_END_ENV = "FLLIPER_FORMHP_PF2B_KV_IN_AT_END"


def _kv_in_end_on() -> bool:
    """(197) default ON: the V100 stage's KV_IN share is booked at the episode's END prefix (0 = at the booking forward's prefix, as before)."""
    return str(os.environ.get(KV_IN_END_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


END_FROM_REQS_ENV = "FLLIPER_FORMHP_PF2B_END_FROM_REQUESTS"
#: (458) how often the episode's end came from the requests themselves / from the bound of before, and the largest correction in rows
END_STATS: Dict[str, int] = {"exact": 0, "bound": 0, "saved_rows_max": 0, "said": 0}


def end_from_requests_on() -> bool:
    """(458) default ON: the episode's end is read from the batch's own requests (their prompt length), not derived as "largest prefix NOW +
    the rest AT THE PLAN" (0 = that bound, as before)."""
    return str(os.environ.get(END_FROM_REQS_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def request_ends(forward_batch: Any) -> Optional[List[int]]:
    """(458) The end of every request of the batch = its prompt plus what it has generated (``ForwardBatch.reqs``: the ScheduleBatch's request
    objects by reference, (415)). None = the batch brings no request list, or one request does not state its prompt -- the caller keeps the bound."""
    breqs = getattr(forward_batch, "reqs", None) if forward_batch is not None else None
    if not breqs:
        return None
    out: List[int] = []
    for r in breqs:
        ids = getattr(r, "origin_input_ids", None)
        if ids is None:
            return None
        try:
            n = int(len(ids)) + int(len(getattr(r, "output_ids", None) or ()))
        except TypeError:
            return None
        if n <= 0:
            return None
        out.append(n)
    return out


def episode_end(ep: Any, forward_batch: Any = None, episode: int = 0) -> int:
    """formhp-pf2b-endexact-1201 (458): the highest prefix a request of this episode reaches -- ONE derivation for the V100-QSA precheck
    (``_qsa_check``: the staged-YaRN limit, the planned KV hold, the end re-pricing) and the ARM's ``max_ctx`` (``_region_plan``: the stage
    budget, and the V100's own ``yarn`` refusal reads it as ``max_seq``).

    Both were ``max(ep.prefix0, the batch's prefixes) + ep.rest_rows``. The rest is the gate's fact of the PLAN; the prefix is read at the
    booking. While the episode is planned today's path computes passes of the SAME request ((197): "it arrives at the READY with a larger
    prefix than it had at the booking"), and every row of them was counted twice. Z1E86 (552cdd8c90) 01.12., a fresh
    request of 523 695 tokens (staged-YaRN stage 2, limit 524 288) as the first long request behind an agent load: the room gate held the
    first chunk back ("no chunk room ... KV price 523807 >= budget 198464"), one pass of 4096 rows ran, then "FORMHP-PF2B-QSA episode=1 ...
    prefix_end=527791 ... outcome=precheck-refused (V100 QSA planned but no longer allowed: v100a:yarn>524288)" -- 527 791 = 523 695 + 4096.
    The request ran today's way: 132.1 s; the same request as the 3rd and the 6th of that series ("prefix_end=523695 ... outcome=booked"):
    92.6 / 82.1 s. Any request that ends less than the rows of those passes below a stage limit (or the stage-token limit) was refused.

    Now: with the batch's request objects at hand the end is THEIRS (prompt + generated; never below what this very pass reaches), and never
    above the bound of before -- two upper bounds, the smaller one holds. No request list (an episode laid out in the seam, a stand-in): the
    bound of before, which is exact there (nothing ran in between). ``_kv_in_prefix`` keeps the bound on purpose: it SIZES the V100's receive
    buffer (1120 B a prefix token and QSA layer; 4096 rows too many = 4.4 MiB a layer), it decides no limit."""
    reqs = pass_reqs(forward_batch) if forward_batch is not None else []
    rest = int(getattr(ep, "rest_rows", 0) or 0)
    bound = max([int(r.prefix) for r in reqs] + [int(getattr(ep, "prefix0", 0) or 0)]) + rest
    if not end_from_requests_on():
        return bound
    try:
        ends = request_ends(forward_batch)
    except Exception:  # noqa: BLE001 -- unreadable requests: the bound of before
        ends = None
    if not ends:
        END_STATS["bound"] += 1
        return bound
    real = max(max(ends), max([int(r.prefix) + int(r.rows) for r in reqs] + [0]))
    if real >= bound:
        END_STATS["bound"] += 1
        return bound
    END_STATS["exact"] += 1
    END_STATS["saved_rows_max"] = max(int(END_STATS["saved_rows_max"]), bound - real)
    n = END_STATS["said"] = int(END_STATS["said"]) + 1
    if n <= 8 or (n & (n - 1)) == 0:
        logger.info("%s episode=%d EPISODE-END exact: the batch's request(s) end at %d, the bound \"largest prefix now + the plan's rest\" said %d "
                    "(+%d row(s) that today's path computed since the plan, counted twice) -- limits are asked at the requests' own end "
                    "(#%d, largest correction %d rows; %s=0 = the bound; formhp-pf2b-endexact-1201)", MARK, int(episode or 0), real, bound,
                    bound - real, n, int(END_STATS["saved_rows_max"]), END_FROM_REQS_ENV)
    return real


def pass_reqs(forward_batch: Any) -> List[PassReq]:
    """The batch's requests in row order (B's ``formhp_pf2b_passes.pass_reqs_from_batch`` when present): rid = the request slot (stable over
    the request's passes), rows = extend length, prefix = extend prefix, finishes = True (the logits processor reads the last row of every
    request of a plain extend)."""
    try:
        from flliper.srt.formhp_pf2b_passes import pass_reqs_from_batch as _b  # type: ignore[attr-defined]

        return list(_b(forward_batch))
    except ImportError:
        pass
    ext = list(forward_batch.extend_seq_lens_cpu)
    pre = list(forward_batch.extend_prefix_lens_cpu)
    slots = forward_batch.req_pool_indices.tolist() if hasattr(forward_batch.req_pool_indices, "tolist") else list(forward_batch.req_pool_indices)
    return [PassReq(rid=str(int(s)), rows=int(e), prefix=int(p), finishes=True) for s, e, p in zip(slots, ext, pre)]


MIXED_REFUSAL = "mixed batch (decode members: an abort would replay them on today's path)"
#: Review hint 1 (12.11.): a SPLIT_PREFILL forward (pdmux: the layers are cut over two streams of ONE process) is no stage pass either -- refused by name like MIXED, today's path
SPLIT_PREFILL_REFUSAL = "split prefill (pdmux): the forward is cut over layer groups on two streams, no stage pass"
MIXED_REFUSED = [0]          # how often that refusal ended / refused an episode in this process (on the RUN line: ``mixed_refused``)


def pass_refusal(forward_batch: Any, model: Any = None) -> Optional[str]:
    """Why this forward is NO stage pass (None = it is one). Pure reads of the batch."""
    fm = getattr(forward_batch, "forward_mode", None)
    if fm is None or not fm.is_extend():
        return "not an extend"
    mx = getattr(fm, "is_mixed", None)
    if mx is not None and mx():
        # Review F1 note / decision 12.11.: a MIXED batch carries decode members. After an aborted stage pass today's path runs the forward over the WHOLE batch again
        # (host_forward -> None): a decode member's recurrent GDN state would advance twice. So a MIXED batch is no stage pass: its decode members are never in a pass that can abort.
        return MIXED_REFUSAL
    sp = getattr(fm, "is_split_prefill", None)
    if sp is not None and sp():
        return SPLIT_PREFILL_REFUSAL
    for nm in ("is_target_verify", "is_draft_extend", "is_draft_extend_v2"):
        f = getattr(fm, nm, None)
        if f is not None and f():
            return f"speculation forward ({nm[3:]})"
    if getattr(forward_batch, "return_logprob", False):
        return "logprob rows wanted"
    mm = getattr(forward_batch, "contains_mm_inputs", None)
    if mm is not None and mm():
        return "multimodal inputs"
    chm = getattr(forward_batch, "capture_hidden_mode", None)
    need = getattr(chm, "need_capture", None)
    if need is not None and need() and not getattr(model, "capture_aux_hidden_states", False):
        return "hidden-state capture wanted"
    if int(getattr(forward_batch, "batch_size", 1) or 0) <= 0:
        return "empty batch"
    # review R7 (11.11., side finding of R5): the turn anchor's second tracks (``pdflip_turn_tracks``: the scheduler's snapshot positions the PLE / GDN
    # breaks of the backend write) are NOT carried by a stage pass -- the stage ForwardBatch is built without them, so the GDN layers of a remote
    # segment would leave the host's turn-anchor slots with garbage that a later prefix hit restores silently. A named refusal (today's path) until a
    # stage carries them; same test as formhp_pf_overlap's ``field:pdflip_turn_tracks``.
    turn = getattr(forward_batch, "pdflip_turn_tracks", None)
    if turn is not None and (not hasattr(turn, "__len__") or len(turn)):
        return "turn-anchor tracks (pdflip_turn_tracks) are not carried by a stage pass"
    return None


#: review R7 (11.11.): does the STAGE side carry the extra_buffer GDN track snapshot of a remote segment? NO today -- compute_1cat / the 3080 worker
#: build their stage batches without ``mamba_track_*`` and there is no stage that calls ``StagePools(track=True)`` / ``stage_track`` /
#: ``writeback_track`` (formhp_pf2b_pools.py:322-360, pinned by test_formhp_pf2b_extrabuf_1109 only on fakes). Until one does, a pass with tracked
#: requests whose GDN layers run on a stage is refused by name (the host's track slot would keep garbage for those layers = a Kohaerenzrisiko).
#: With the flag True the carry's own precondition applies instead: ``track_refusal`` (every micro-batch prefix on the mamba chunk grid).
STAGE_CARRIES_TRACK = False


def remote_gdn_layers(order: Any) -> int:
    """GDN layers (non-QSA layers) the plan puts on a REMOTE segment."""
    segs = order.plan_segments()
    fam = _qsa_layers(max(b for _c, _a, b in segs))
    return sum(1 for c, a, b in segs if c != HOST for l in range(a, b) if not fam[l])


def track_pass_refusal(forward_batch: Any, order: Any, blocks: Sequence[Any], *, carries: Optional[bool] = None,
                       chunk_size: Optional[int] = None) -> Optional[str]:
    """Why this pass cannot carry the extra_buffer track snapshots of its requests (None = fine). Pure reads.
    ``formhp_pf2b_pools.track_cuts`` = the tracked requests of the batch (host and worker derive the same); nothing tracked, or no GDN layer on a
    stage -> None (the host's own backend snapshots its layers as always). Else ``STAGE_CARRIES_TRACK`` False -> named refusal; True ->
    ``track_refusal`` over the real micro-batch prefixes of the pass (the padding scratch segment, req < 0, is no request)."""
    from flliper.srt import formhp_pf2b_pools as PO

    cuts = PO.track_cuts(forward_batch)
    if not cuts or remote_gdn_layers(order) <= 0:
        return None
    if carries is None and track_carry_on():
        # pf5h-1113: the HOST carries the snapshot (see :func:`carry_track_home`): at a cut that IS the pass end the state that comes home IS the snapshot -- every cut must lie there
        pre = list(getattr(forward_batch, "extend_prefix_lens_cpu", None) or [])
        ext = list(getattr(forward_batch, "extend_seq_lens_cpu", None) or [])
        off = [c for c in cuts if not (c.batch_index < len(pre) and c.batch_index < len(ext) and int(c.pos) == int(pre[c.batch_index]) + int(ext[c.batch_index]))]
        if off:
            c0 = off[0]
            return (f"extra_buffer: the track cut of {len(off)} request(s) lies INSIDE the pass (request {c0.batch_index}: cut {c0.pos}, pass end "
                    f"{int(pre[c0.batch_index]) + int(ext[c0.batch_index]) if c0.batch_index < min(len(pre), len(ext)) else '?'}) -- the host carries the snapshot only at a cut that is the pass end "
                    "(the last chunk of a request is not a multiple of the mamba chunk size): this pass runs today's path")
        return None
    if not (STAGE_CARRIES_TRACK if carries is None else carries):
        return (f"extra_buffer: {len(cuts)} tracked request(s) and GDN layers on a stage -- the stage does not carry the track snapshot "
                "(STAGE_CARRIES_TRACK=False)")
    cs = chunk_size
    if cs is None:
        try:
            from flliper.srt.server_args import get_server_args

            cs = int(get_server_args().mamba_cache_chunk_size)
        except Exception as exc:  # noqa: BLE001 -- unknown grid: never guess it
            return f"extra_buffer: the mamba chunk size is unknown ({type(exc).__name__})"
    return PO.track_refusal(cuts, [int(s.prefix) for b in blocks for s in b.segs if int(s.req) >= 0], int(cs))


#: formhp-pf5l2-1113: forwards a place swap waits for the rows its episode booked (their map-up lands at a round boundary: a few forwards)
#: z1b22-1115: the (exception type, message) pairs of a swap step whose traceback was logged already
_STEP_TB_SAID: set = set()
ROWS_WAIT_EVENTS = 4          # pf5l3h-1114 (review PF5L3g defect 3): was 24 -- ``advance`` runs on the EXTEND forwards only, an episode has ~7-12 of them
#: pf5l3e-1113: forwards a stages plan that needs the place swap waits for the room decision that books its rows (the next room decision follows within a pass or two)
ROWS_LATE_WAIT_EVENTS = 4
#: pf5l3i: decode rounds that ran while a place swap's TIER_CPU cells were live (in the decode 100 % of the experts are on the GPU)
STREAMED_DECODE: Dict[str, Any] = {"rounds": 0, "ms": 0.0, "last": None}
#: pf5l3g-1114: forwards the swap waits for the lending V100's rooms before the V100 stages are dropped from the episode
#: (246) how long the ARM waits for a V100's yield LEND to be acked (the card releases the tail's residents: milliseconds) before the episode runs without the V100s
V100_YIELD_LENT_S = 3.0
#: formhp-pf2b-v100home-early-1126 (252): the RETURN of the yielded V100 tails goes out beside the put-back, as soon as the V100 stages proved their STOP
#: (default on; 0 = at C3 / the swap's end, behind the put-back, as (246))
V100_HOME_EARLY_ENV = "FLLIPER_FORMHP_PF2B_V100_HOME_EARLY"
V100_HOME_EARLY_STATS: Dict[str, int] = {"early": 0}


def v100_home_early_on() -> bool:
    return os.environ.get(V100_HOME_EARLY_ENV, "1").strip().lower() not in ("0", "false", "off", "no")
V100_ROOMS_WAIT_EVENTS = 4         # pf5l3h-1114 (review PF5L3g defect 3): was 48 -- counted in EXTEND forwards (~7-12 per episode)
#: pf5l3b/c-1113: the guards (:class:`_EndingSwap`) of place swaps whose END was requested and that are not idle yet. No new episode starts while one is live (:func:`live_ending_swaps`)
_ENDING_SWAPS: List[Any] = []
ENDING_SWAP_MAX_STEPS_ENV = "FLLIPER_FORMHP_PF2B_END_SWAP_MAX_STEPS"
ENDING_SWAP_MAX_STEPS = 20000


def _end_swap_bound() -> int:
    try:
        return max(1, int(os.environ.get(ENDING_SWAP_MAX_STEPS_ENV, "") or ENDING_SWAP_MAX_STEPS))
    except ValueError:
        return ENDING_SWAP_MAX_STEPS


class _EndingSwap:
    """pf5l3c/d-1113 (reviews 2 and 3 of PF5L3b / PF5L3c): the place swap's last stretch -- from C1 (the hold is gone) over the END's ``intra_back`` / ``restore`` / ``commit_moved_back`` / ``release``
    (formhp_pf2b_xfer.py:21-22) to idle -- is attached to the cascade's OWN seat, ``driver._pf2b_swap`` (readers: formhp_swap_cascade.py edit_ahead 13970, _advance 15059, room drop 17560, peer room start).
    ONE guard, ONE bound, ONE detach path.

    ``step()`` is what ``_advance`` calls at every boundary; True = "the swap owns the channel: plan nothing" (formhp_swap_cascade.py:15059-15064). The swap's END commits need an EMPTY cascade (``commit_ready``
    "the cascade has a job in flight": xfer.py:595-596, ``cascade_idle`` = ``driver.state == IDLE``, swapbuild.py:396), so the guard must never say True while a job is IN FLIGHT -- the job would never reach IDLE
    (review 3, B2-a, the deadlock). A new job is only planned from IDLE (formhp_swap_cascade.py:15085-15101), so the order is: job in flight -> ``step()`` is False and the swap is NOT stepped (a copy of its
    END must not run beside a job either: xfer.py:403-409 starts the intra copy without ``commit_ready``); the job ends -> IDLE -> the guard steps the swap and says True: nothing is planned until the swap is idle.
    ``state`` is what the cascade's other readers see: the swap's real state while the cascade is IDLE (an edit in flight waits for the safe point), "idle" while a job runs (its own edits are not ours).

    The bound: ENDING_SWAP_MAX_STEPS consecutive steps in which the swap's state did not change (a commit that waits for an ack, an unlend that is NACKed, a job that never ends: waiting is no exception, so a
    counter of failures alone never fired -- review 3) or ``step()`` raised: STUCK, named once, DETACHED (the cascade is whole again: ``edit_ahead`` and the room drop read no swap), the swap stays listed (no new PF2b
    episode this boot) and its rows booking stays HELD (nothing is unmapped under experts the swap may still hold)."""

    def __init__(self, swap: Any, driver: Any, episode: int) -> None:
        self.swap, self.driver, self.episode = swap, driver, int(episode)
        self.stuck, self.end_requested = False, False
        self.still, self._last = 0, None

    @property
    def swap_state(self) -> str:
        return str(getattr(self.swap, "state", "idle"))

    @property
    def live(self) -> bool:
        return self.stuck or self.swap_state != "idle"

    def _cascade_idle(self) -> bool:
        d = self.driver
        if d is None:
            return True
        st, idle = getattr(d, "state", None), getattr(d, "IDLE", None)
        return st is None or idle is None or st == idle

    @property
    def state(self) -> str:
        if self.stuck or not self._cascade_idle():
            return "idle"
        return self.swap_state

    def _stuck(self, why: str) -> None:
        self.stuck = True
        logger.error("%s episode=%d ENDING place swap STUCK in state %r: %s -- not stepped again and DETACHED from the cascade (it plans again), PF2b starts no further episode this boot, the rows booked "
                     "for it stay HELD (the ceiling is not lowered under experts the swap may still hold)", MARK, self.episode, self.swap_state, why)
        self.detach()

    def step(self) -> bool:
        if self.stuck:
            return False
        run = self._cascade_idle()
        err = None
        r = False
        if run:
            try:
                r = bool(self.swap.step())
            except Exception as exc:  # noqa: BLE001 -- an exception out of ``_advance`` would disable the cascade
                err = exc
        cur = self.swap_state
        if cur == "idle":
            self.detach()        # the one detach path besides STUCK: the swap is over, the cascade reads no swap any more
            return False
        self.still = 0 if cur != self._last else self.still + 1
        self._last = cur
        if err is not None:
            logger.warning("%s episode=%d ENDING place swap step raised %s: %s (%d consecutive steps without progress)", MARK, self.episode, type(err).__name__, str(err)[:160], self.still)
        if self.still >= _end_swap_bound():
            self._stuck(f"{self.still} consecutive steps without a change of state ({'a cascade job in flight' if not run else 'the swap waits for an ack / a NACK / a copy'}"
                        + (f"; last error {type(err).__name__}: {str(err)[:100]}" if err is not None else "") + ")")
            return False
        if err is not None:
            return True          # a failing step still owns the channel: nothing is planned beside a swap that may hold experts
        return r if run else False

    def detach(self) -> None:
        d = self.driver
        if d is not None and getattr(d, "_pf2b_swap", None) is self:
            try:
                d._pf2b_swap = None
            except Exception:  # noqa: BLE001
                pass


def live_ending_swaps() -> List[Any]:
    """The place swaps whose END is not over (state not idle; a STUCK one stays): idle ones are pruned and detached from the cascade here. One list read while none is listed."""
    if not _ENDING_SWAPS:
        return []
    for g in list(_ENDING_SWAPS):
        if not g.live:
            g.detach()
            _ENDING_SWAPS.remove(g)
    return list(_ENDING_SWAPS)
WARM_RID_PREFIX = "formhp-cxxwarm-"
WARM_SKIP_ENV = "FLLIPER_FORMHP_PF2B_SKIP_WARMUP"


def warm_batch(forward_batch: Any) -> bool:
    """pf5j-1113: does this forward carry a boot warm-up request (rid prefix ``formhp-cxxwarm-``)? ``FLLIPER_FORMHP_PF2B_SKIP_WARMUP=0`` = never (the old behaviour)."""
    if str(os.environ.get(WARM_SKIP_ENV, "1") or "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    rids = [str(getattr(r, "rid", "")) for r in (getattr(forward_batch, "reqs", None) or ())]
    if not rids:
        rids = [str(x) for x in (getattr(forward_batch, "rids", None) or ())]
    return any(x.startswith(WARM_RID_PREFIX) for x in rids)


def _warm_said(ex: Any) -> None:
    if not getattr(ex, "_warm_said_once", False):
        ex._warm_said_once = True
        logger.info("%s WARM-UP forward (rid prefix %s): no PF2b attempt starts on a boot warm-up request -- the episode waits for a real request (FLLIPER_FORMHP_PF2B_SKIP_WARMUP=0 = as before)", MARK, WARM_RID_PREFIX)


def _v100_tail_now(drv: Any, tier: Any, e: Mapping[str, Any]) -> str:
    """(221g) The experts of ``tier`` at / above the rows its room keeps, on the driver's live tables ("?" when they cannot be read)."""
    try:
        from flliper.srt import formhp_v100_room as _vr

        t = drv.executor.tables
        return str(sum(len(v) for v in _vr.peer_room_victims(t.tier_of, t.slot_of, int(tier), dict(e.get("kept") or {})).values()))
    except Exception:  # noqa: BLE001 -- an instrument
        return "?"


def _v100_room_note() -> str:
    """formhp-pf2b-v100roomwhy-1125 (221e): where the V100 rooms stood when the episode gave up waiting for them -- the household's book
    (formhp_vram_haus.BOSS._peer_room: out / lent) and the cascade's request (``_peer_room_req``: want-out -> out-launched -> want-lend ->
    lend-sent -> lent; the victim job's id and victims) with the plan thread's counters. Z1D32 (c5a23000d2), every episode of the
    cut with an attention layer on the V100: "peer_room_lend card=3 ... gesendet", then "PEER-ROOM tier=4 seq=33 aborted before the LEND ... 0
    victim(s) none moved" -- and no line said in which state the request stood or why its victim job was never planned (the same two lines as
    PF5L3d on 14.11.). An instrument: pure reads, "" when nothing can be read."""
    try:
        from flliper.srt import formhp_vram_haus as _vh

        book = {int(c): str(e.get("state")) for c, e in dict(getattr(_vh.BOSS, "_peer_room", None) or {}).items()}
        drv = getattr(getattr(_vh.BOSS, "peer_room_starter", None), "__self__", None)
        reqs = dict(getattr(drv, "__dict__", {}).get("_peer_room_req") or {}) if drv is not None else {}
        # (221g) ``moved`` = the experts whose move a job LAUNCHED (the request's book), ``tail`` = the experts that sit at / above the rows kept
        # on the live tables NOW. The first form printed the book as "victims=0": Z1D40 read "want-out job=-1 victims=0" as an EMPTY tail and
        # (238) was built on it -- Z1D41 (9c2cf9dac5), the same line, no "tail_empty_at_request": the tail held experts, no job
        # for them was planned. An instrument names what it counts.
        req_txt = ", ".join(f"tier {int(t)}: {e.get('state')} job={e.get('job', '-')} moved={len(e.get('victims') or {})} tail={_v100_tail_now(drv, t, e)}"
                            for t, e in sorted(reqs.items()))
        dd = getattr(drv, "__dict__", {}) if drv is not None else {}
        st = {k: v for k, v in dict(dd.get("prewait_stats") or {}).items() if str(k).startswith("peer")}      # the plan thread's: behind the 5090's room / a hold
        st.update({f"room_{k}": v for k, v in dict(dd.get("_peer_room_stats") or {}).items()})                # the driver's: out_launched, job_dropped, stale, lent, ...
        cnt = " ".join(f"{k}={v}" for k, v in sorted(st.items()))
        job = getattr(drv, "job", None) if drv is not None else None
        return (f" [household book {book or '-'}; cascade request(s): {req_txt or '-'}; lane job now: "
                f"{getattr(job, 'kind', None) or ('-' if job is None else type(job).__name__)}; plan counters: {cnt or '-'}]")
    except Exception:  # noqa: BLE001 -- an instrument
        return ""


TRACK_CARRY_ENV = "FLLIPER_FORMHP_PF2B_TRACK_CARRY"


def track_carry_on() -> bool:
    return str(os.environ.get(TRACK_CARRY_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def carry_track_home(pools: Any, reqs: Sequence[Any], slot_of: Mapping[int, int], ordinal: Mapping[Any, int], cuts: Sequence[Any], gdn_layers: Sequence[int]) -> int:
    """pf5h-1113: the extra_buffer TRACK snapshot, carried by the HOST. A tracked request's snapshot is the GDN state at its aligned cut; when the cut is the END of the pass (``track_pass_refusal`` lets only such
    passes through) the state that came home at the pass end (STATE_OUT applied into the request's host state slot, every remote GDN layer; the host's own layers advanced in place) IS that snapshot: copy it, per GDN layer
    and state component, from the request's state slot into its track slot (``mamba_track_indices``, translated like the state index). No stage change, no second transfer (upstream's pipeline parallelism keeps each
    stage's track slot on the stage that owns the layer -- here the layers' state lives HOME after the pass, so the home copy is the same thing). -> request count carried."""
    n = 0
    rtp = getattr(pools, "rtp", None)
    for c in cuts:
        i = int(c.batch_index)
        if i >= len(reqs):
            continue
        o = int(ordinal[reqs[i].rid])
        sidx = pools.state_idx(int(slot_of[o]))
        tidx = torch.as_tensor([int(c.host_slot)], dtype=torch.int64, device=sidx.device)
        if rtp is not None and hasattr(rtp, "translate_mamba_indices"):
            tidx = rtp.translate_mamba_indices(tidx)
        for l in gdn_layers:
            for t in pools.state_of(int(l)):
                t.index_copy_(0, tidx.to(t.device), t.index_select(0, sidx.to(t.device)))
        _carry_ple_home(rtp, sidx, tidx)
        n += 1
    return n


PLE_CARRY_ENV = "FLLIPER_FORMHP_PF2B_TRACK_CARRY_PLE"
PLE_CARRY_STATS: Dict[str, int] = {"copied": 0, "none": 0, "failed": 0}


def _carry_ple_home(rtp: Any, sidx: torch.Tensor, tidx: torch.Tensor) -> None:
    """formhp-pf2b-plecarry-1125 (229a): the PLE side states of a carried track snapshot -- the short-conv window of every PLE layer and the
    n-gram history (``MambaPool._slot_siblings``: pdflip.ple_state.ple_pools) -- copied from the request's state slot into its track slot,
    like the GDN state three lines above.

    Today's path writes them in the forward that holds the cut (models/qwen4_exp.py: ``conv_state[track_indices] = ...``,
    ``pool.set_ngram_context(track_indices, ...)`` under ``_ple_track_targets``). A stage pass's batch carries no ``mamba_track_*``
    (formhp_pf2b_meta.forward_batch), so the PLE layers wrote the request's WORKING slot only -- and ``carry_track_home`` copied the GDN
    state alone: the radix node of every episode pass end kept the side states its ping-pong slot held from the pass of today's path before
    the episode. A later hit on such a node (the same document with another question, a retracted request that comes back) continued with a
    stale conv window and a stale n-gram history. At a pass end the working slot holds exactly the boundary values (the cut IS the pass
    end): the same copy. ``FLLIPER_FORMHP_PF2B_TRACK_CARRY_PLE=0`` = the GDN state alone, as before. Never raises."""
    if str(os.environ.get(PLE_CARRY_ENV, "1") or "1").strip().lower() in ("0", "false", "no", "off"):
        return
    try:
        from flliper.srt.pdflip import ple_state as _pst

        sc, ng = _pst.ple_pools(rtp)
        if sc is None and ng is None:
            PLE_CARRY_STATS["none"] += 1
            return
        for sib in (sc, ng):
            if sib is not None:
                sib.copy_slots(sidx, tidx)
        PLE_CARRY_STATS["copied"] += 1
    except Exception as exc:  # noqa: BLE001 -- named once: the snapshot keeps its GDN state, the side states stay as before this change
        PLE_CARRY_STATS["failed"] += 1
        if PLE_CARRY_STATS["failed"] == 1:
            logger.warning("%s TRACK carry: the PLE side states were not copied into the track slot (%s: %s) -- the snapshot's conv window / "
                           "n-gram history are the slot's old ones", MARK, type(exc).__name__, str(exc)[:160])


TRACK_SKIP_ENV = "FLLIPER_FORMHP_PF2B_TRACK_SKIP_INSERT"


def track_skip_on() -> bool:
    return str(os.environ.get(TRACK_SKIP_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _forced_track_skip(run: Any, fb: Any, why: str) -> bool:
    """pf5g-1113: the FORCED test episode takes a pass whose requests carry extra_buffer track snapshots although no stage carries them (``STAGE_CARRIES_TRACK`` False), by switching OFF the radix insert
    of exactly those requests (``skip_radix_cache_insert``, the flag ``_abort_pass`` / nan_purge use): the host's track slot of a remote GDN layer keeps garbage for the cut, and with the insert off no radix node
    is ever made from it -- the request itself runs and finishes normally, its context is just not cached (the next turn re-prefills it).

    Why (boot PF5D, D log boot_weg2_dkrnfnvfp4bbar1sw311132200_..._220112.D.log: "FINISH-TRACK ... extra_buffer=1", server_args mamba_track_interval=256): schedule_batch._mamba_radix_cache_v2_req_prepare_for_extend
    sets ``mask = req.extend_range.length >= mamba_cache_chunk_size`` -- EVERY extend chunk of a long prompt is tracked, so ``track_pass_refusal`` named EVERY stage pass of every episode with a GDN layer on a stage
    and the forced test could never GO (PX2B5 / PF5D: 0 passes by construction). The real fix is a stage that carries the snapshot (formhp_pf2b_pools: StagePools(track=True) exists, no stage / worker wires it); until
    then ONLY the forced test episodes (the first FORCE_FIRST_N after READY) may pass, so the first device measurement exists; a natural episode keeps the named refusal (production contexts stay cached).
    ``FLLIPER_FORMHP_PF2B_TRACK_SKIP_INSERT=0`` = the refusal for the forced test too. True when the pass may go."""
    if not track_skip_on() or not getattr(getattr(run, "ep", None), "forced", None) or not str(why).startswith("extra_buffer:"):
        return False
    rqs = getattr(fb, "reqs", None) or ()
    n = 0
    for rq in rqs:
        try:
            if callable(getattr(rq, "finished", None)) and rq.finished():
                continue
            if not getattr(rq, "skip_radix_cache_insert", False):
                rq.skip_radix_cache_insert = True
                n += 1
        except Exception:  # noqa: BLE001 -- one request never breaks the pass
            logger.warning("%s episode=%d: TRACK-SKIP could not mark a request", MARK, getattr(run, "episode", -1), exc_info=True)
            return False
    if not getattr(run, "_track_skip_said", False):
        run._track_skip_said = True
        logger.info("%s episode=%d TRACK-SKIP (forced test): %s -- the radix insert of %d request(s) is switched off (their context is not cached), the pass goes", MARK, run.episode, why, n)
    return bool(rqs)


def logit_index(reqs: Sequence[PassReq]) -> List[int]:
    """Pass-row index of every request's last row (the rows the logits processor prunes to)."""
    out, o = [], 0
    for r in reqs:
        o += int(r.rows)
        out.append(o - 1)
    return out


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the host's side of the process (production: the scheduler's model runner + Form B host runtime; tests: fakes)
# ---------------------------------------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass
class HostEnv:
    """What the executor takes from the host process -- every field injectable."""

    control: Any = None                                   # formhp_control.HostControl
    live_map: Any = None                                  # the live tier map (its digest = the unchanged fingerprint)
    v100_replies: Optional[Callable[[], Optional[Sequence[Mapping[str, Any]]]]] = None   # None = no source (refusal when V100 seats exist)
    v100_seats: int = 0
    boot: Optional[Callable[[], Any]] = None              # -> formhp_pf2b_boot.BootWindows
    swap_builder: Optional[Callable[[Any, Any, Any], Any]] = None   # (plan, booking, model_runner) -> PlaceSwap | None
    haus_get: Optional[Callable[[int], Any]] = None
    cascade: Any = None
    ms: Any = None                                        # MultiSenderGeometry over all owners (the regions' request / part plan)
    tp_world: int = 3
    host_partial: Optional[Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]] = None
    owner_factory: Optional[Callable[..., Any]] = None    # formhp_pf2b_sender.make_owner_service
    stage_fn: Optional[Callable[..., torch.Tensor]] = None   # (model_runner, fb, blk, l0, l1, x, first) -> stream (tests: a toy)
    pools: Any = None                                     # HostPools (kv_of / state_of / qsa_ck / slots)
    final_fn: Optional[Callable[..., Any]] = None         # (model_runner, fb, rows_by_req, reqs, aux) -> logits output
    host_rt: Any = None                                   # FormhpHostRuntime: its cursor walks the host layers per micro-batch (one round each)
    v100_starter: Optional[Callable[..., Any]] = None     # formhp_pf2b_swapbuild.start_v100_jobs (tests: a fake)
    weight_bytes: Optional[Callable[[Sequence[str]], int]] = None   # formhp_pf2b_v100w.weight_bytes (tests: a fake)
    dense_free: Any = None                                # formhp-densefree-1110: formhp_pf2b_densefree.DenseFree (None = the 5090 keeps its dense copies: today's path)
    dense_sources: Optional[Callable[[Any, Any], Mapping[str, Any]]] = None   # (plan, model_runner) -> {key: tensor} the release gives back (tests: a fake)


def _default_env() -> HostEnv:
    env = HostEnv()
    try:
        from flliper.srt.formhp_worker_forward import get_formhp_host_runtime

        rt = get_formhp_host_runtime()
        ex = rt.exchange
        env.control = getattr(rt, "control", None) or getattr(ex, "control", None)
        env.live_map = rt.tier_map
        env.tp_world = int(getattr(ex.geometry, "world", 3) or 3) if hasattr(ex, "geometry") else 3
        env.v100_seats = max(0, len(getattr(ex.geometry, "peers", ())) - 2) if hasattr(ex, "geometry") else 0
        env.host_partial = host_tier_partial(rt)
        env.host_rt = rt
    except Exception:  # noqa: BLE001 -- no Form B host runtime: every episode refuses by name below
        pass
    try:
        from flliper.srt import formhp_pf2b_boot as _bt

        env.boot = _bt.get
        _bw = _bt.get()
        if _bw is not None:   # (part C) the all-owner geometry the boot regions were planned with: every rank plans its episodes with it
            env.ms = getattr(_bw, "ms", None)
        env.cascade = _bt.host_cascade()   # formhp_construct registers the host's swap driver (the lendack hold of an episode)
        if env.control is None:   # z1b25-1115: ``rt.control`` / ``ex.control`` do not exist on the host runtime / exchange -- the channel is ``parts.host.control``, registered with the host context (Z1B24 ep 5: "no control channel")
            env.control = _bt.host_control()
    except Exception:  # noqa: BLE001
        pass
    try:
        from flliper.srt.layers.moe import formhp_v100_host as _vh

        src = getattr(_vh, "pf2b_peer_replies", None)
        if callable(src):
            env.v100_replies = src
    except Exception:  # noqa: BLE001
        pass
    try:
        from flliper.srt import formhp_pf2b_sender as _snd  # B: the owner service factory

        env.owner_factory = getattr(_snd, "make_owner_service", None)
    except Exception:  # noqa: BLE001
        pass
    env.swap_builder = _SWAP_BUILDER.get("fn")
    try:
        from flliper.srt import formhp_pf2b_densefree as _df

        env.dense_free = _df.get()    # formhp-densefree-1110: installed at construction when the saver has the span map (else None)
    except Exception:  # noqa: BLE001
        pass
    return env


#: the place swap builder (formhp_construct registers the host's: XferPlan from the live tier map + the grants, DeviceXferOps on the lanes)
_SWAP_BUILDER: Dict[str, Any] = {"fn": None}


def register_swap_builder(fn: Optional[Callable[[Any, Any, Any], Any]]) -> None:
    _SWAP_BUILDER["fn"] = fn


def host_tier_partial(rt: Any) -> Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
    """The 5090's expert share of a FOREIGN sender's window: classify on the live tier map, the host tier's masked-id pass (the same
    ``host_experts`` today's window calls) -- today's path is not touched."""
    from flliper.srt.formhp_placement import TIER_HOST
    from flliper.srt.formhp_worker_forward import tier_inputs

    from flliper.srt.formhp_placement import TIER_CPU

    def part(layer: int, h: torch.Tensor, ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        ids32 = ids.to(torch.int32)
        w32 = w.to(torch.float32)
        cls = rt.tier_map.classify(int(layer), ids32)
        slots, ww = tier_inputs(cls, TIER_HOST, w32)
        out = rt.host_experts(int(layer), h, slots, ww)
        # the cold experts ride with the 5090's share (as in moe_forward): the card's cold stream, else the CPU tier (door); a dropped cold
        # expert is a wrong answer -- UnavailableCpuTier raises by name
        cs, cw = tier_inputs(cls, TIER_CPU, w32)
        if bool((cs >= 0).any()):
            cold = getattr(rt, "cold_stream", None)
            if cold is not None:
                p = cold(int(layer), h, cs, cw)
            else:
                p = rt.cpu_tier.collect(rt.cpu_tier.submit(int(getattr(rt, "round_no", 0)), int(layer), h, cs, cw))
            if p is not None:
                out = out + p.to(out.device, out.dtype)
        tm = rt.tier_map
        if getattr(tm, "lent_active", False):
            call = getattr(getattr(rt, "cold_stream", None), "call_lent", None)
            if call is None:
                from flliper.srt.formhp_worker_forward import FormhpColdTierUnavailable

                raise FormhpColdTierUnavailable("PF2B owner 5090: LENT experts in a foreign window but no pinned-copy branch")
            p = call(int(layer), h, tm.lent_lookups(int(layer), ids32), w32)
            if p is not None:
                out = out + p.to(out.device, out.dtype)
        return out

    return part


class _StreamHalf:
    """One half (K or V) of a STREAMED QSA layer as the write-back sees a pool buffer: rows by TOKEN SLOT, ``[rows, row_bytes]`` uint8. ``index_select`` reads the
    pinned host copy (formhp_kvstream.LayerStream.gather_rows -- the prefill's own staging read), ``index_copy_`` hands the rows to the pair, which appends K and V
    together (LayerStream.append: the host copy always, the ring slot if resident)."""

    def __init__(self, pair: "_StreamPair", half: str):
        self.pair, self.half = pair, half
        ls = pair.ls
        self.shape = (int(ls.rows), int(ls.row_bytes))
        self.dtype = torch.uint8
        self.device = ls.arena_k.device

    def index_select(self, dim: int, loc: torch.Tensor) -> torch.Tensor:
        if int(dim) != 0:
            raise ValueError("a streamed K/V half is indexed by token slot (dim 0) only")
        return self.pair.ls.gather_rows(loc.to(torch.int32), self.half)

    def index_copy_(self, dim: int, loc: torch.Tensor, rows: torch.Tensor) -> None:
        if int(dim) != 0:
            raise ValueError("a streamed K/V half is written by token slot (dim 0) only")
        self.pair.put(self.half, loc, rows)


class _StreamPair:
    """formhp-pf2b-layerbound-1121 (21): the K and V of one streamed layer for the stage pipeline's write-back.

    Device Z1B45, the FIRST stage pass of the layer-bound form: the host died in ``_first_appearance`` (the request's prefix K/V for the stage
    cards) -- GPU core gpucore.999: ``at::native::vectorized_gather_kernel<16, long>`` grid 24512 x 64, device exception 30. Under FORMHP-KVSTREAM (default since
    02.11.) ``get_key_buffer`` is the resident RING (131 840 cells per layer), not the pool: ``ring[token slots]`` reads past it for a long prefix -- and reads the
    WRONG cells for a short one. The pool's rows live in the pinned host copy; this pair reads and writes them there."""

    def __init__(self, ls: Any):
        self.ls = ls
        self.pending: Optional[Tuple[str, torch.Tensor, torch.Tensor]] = None
        self.k, self.v = _StreamHalf(self, "k"), _StreamHalf(self, "v")

    def put(self, half: str, loc: torch.Tensor, rows: torch.Tensor) -> None:
        n = int(loc.shape[0])
        raw = rows.contiguous().view(torch.uint8).reshape(n, -1) if n else rows.new_zeros((0, int(self.ls.row_bytes)), dtype=torch.uint8)
        if int(raw.shape[1]) != int(self.ls.row_bytes):
            raise ValueError(f"PF2B-WIRE: a streamed K/V row of {int(raw.shape[1])} B, the pool's cell is {int(self.ls.row_bytes)} B")
        if self.pending is None:
            self.pending = (half, loc, raw)
            return
        h0, loc0, raw0 = self.pending
        self.pending = None
        if h0 == half or int(loc0.shape[0]) != n:
            raise ValueError(f"PF2B-WIRE: streamed write-back out of order ({h0} then {half}, {int(loc0.shape[0])} / {n} rows): K and V of one layer come as a pair")
        k_rows, v_rows = (raw0, raw) if h0 == "k" else (raw, raw0)
        self.ls.append(loc.to(torch.int32), k_rows, v_rows)


class HostPools:
    """The host's pools as the write-back sees them (layer id -> buffers; the request's real slots)."""

    def __init__(self, model_runner: Any):
        self.kvp = model_runner.token_to_kv_pool
        self.rtp = model_runner.req_to_token_pool
        self.ratio = int(getattr(self.kvp, "qsa_compress_ratio", 0) or getattr(getattr(self.kvp, "qsa_config", None), "compress_ratio", 0) or 0)
        self._pairs: Dict[int, _StreamPair] = {}

    def behind_the_load(self) -> None:
        """Whoever reads a request's beginning here stands behind the load this pass has begun for it out of host RAM (on the card, on this stream; no load = nothing). A layer's own K/V waits in ``get_key_buffer``, which the
        rows of a streamed pool and the indexer keys go past; its state waits by itself."""
        wait = getattr(self.rtp, "wait_for_hicache_load_complete", None)
        if wait is not None:
            wait()

    def kv_of(self, l: int):
        pair = self._pairs.get(int(l))
        if pair is None:
            try:   # (21) a STREAMED pool's buffers are its ring: the write-back reads and writes the pool's rows through the stream
                from flliper.srt import formhp_kvstream as _kvs

                ls = _kvs.layer_stream(self.kvp, int(l)) if _kvs.pool_streamed(self.kvp) else None
            except Exception:  # noqa: BLE001 -- an unreadable stream state: the pool's own buffers, as before
                ls = None
            if ls is None:
                return self.kvp.get_key_buffer(int(l)), self.kvp.get_value_buffer(int(l))
            pair = self._pairs[int(l)] = _StreamPair(ls)
        return pair.k, pair.v

    def state_of(self, l: int):
        """The GDN state of layer ``l`` that crosses the wire: the conv windows and the temporal state, in that order -- what a stage's own state pool holds
        (formhp_pf2b_pools.HostGeometry.state_fields). formhp-pf2b-layerbound-1121 (34): this returned EVERY tensor of the host pool's layer cache; under a
        speculative drafter that is conv, temporal, the spec replay ring and the spec intermediates (MambaPool.SpeculativeState) -- tensors a stage does
        not have and that are not indexed by the request's state slot. Host and stage each derive the payload layout from their own ``state_of``, so
        the stage unpacked a payload of another layout: device Z1B56, the finite probe: input stream ok, weights ok,
        ``state_in=BAD['30.0', '32.0', '33.1', ...]``, ``linear_attn: ok>BAD`` -- NaN from the stage's first GDN layer on."""
        c = self.rtp.mamba2_layer_cache(int(l))
        conv = getattr(c, "conv", None)
        if conv is None or getattr(c, "temporal", None) is None:
            from flliper.srt.formhp_pf2b_pools import _tensors

            return tuple(_tensors(c))                # a pool double without the two named fields: every tensor, as before
        return tuple(list(conv) if isinstance(conv, (list, tuple)) else [conv]) + (c.temporal,)

    def qsa_ck(self, l: int):
        pool = getattr(self.kvp, "qsa_compressed_k_buffer_pool", None)
        if not pool:
            return None
        m = getattr(self.kvp, "full_attention_layer_id_mapping", {})
        return pool[m.get(int(l), int(l))]

    def qsa_ks(self, l: int):
        pool = getattr(self.kvp, "qsa_key_state_buffer_pool", None)
        if not pool:
            return None
        m = getattr(self.kvp, "full_attention_layer_id_mapping", {})
        return pool[m.get(int(l), int(l))]

    @property
    def ks_depth(self) -> int:
        """The host pool's pending-ring rows per request (``qsa_ring_depth``; the ratio when the pool predates it)."""
        return int(getattr(self.kvp, "qsa_ring_depth", 0) or self.ratio or 1)

    def has_ks(self) -> bool:
        return bool(getattr(self.kvp, "qsa_key_state_buffer_pool", None)) and self.ratio > 0

    def set_rope(self, ks_loc: torch.Tensor, positions: torch.Tensor) -> None:
        """The HOST's RoPE coordinates of the ring members (``set_qsa_rope_position_buffer``): the buffer is layer-independent and filled only when a
        host QSA layer ran in the same block, so for rows that came from a remote stage the host writes it itself."""
        fn = getattr(self.kvp, "set_qsa_rope_position_buffer", None)
        if fn is not None:
            fn(ks_loc, positions)

    def has_qsa(self) -> bool:
        return bool(getattr(self.kvp, "qsa_compressed_k_buffer_pool", None)) and self.ratio > 0

    def locs(self, req_slot: int, pos0: int, n: int) -> torch.Tensor:
        return self.rtp.req_to_token[int(req_slot), int(pos0): int(pos0) + int(n)].to(torch.int64)

    def state_idx(self, req_slot: int) -> torch.Tensor:
        dev = self.rtp.req_index_to_mamba_index_mapping.device
        idx = self.rtp.get_mamba_indices(torch.tensor([int(req_slot)], dtype=torch.int64, device=dev))
        idx = self.rtp.translate_mamba_indices(idx) if hasattr(self.rtp, "translate_mamba_indices") else idx
        # formhp-pf2b-layerbound-1121 (31): int64 -- the pool's mapping is int32; the STATE_IN gather (index_select) takes it, the STATE_OUT scatter at the
        # pass end (p_layer_split.scatter_rows: index_copy_) does not. Device Z1B55, the first pass that reached its end: "index_copy_(): Expected
        # a long tensor for index, but got Int" -> the pass aborted after the stage cards had computed it.
        return idx.long()


def layout_mismatch(pools: Any, geo: Any, attn: Sequence[int], gdn: Sequence[int]) -> Optional[str]:
    """formhp-pf2b-layerbound-1121 (34): does the HOST's pool layout equal the geometry the stage cards build their pools from
    (formhp_pf2b_pools.host_geometry)? The write-back payload has no header: each side derives (key, shape, dtype) from its own pools, and a
    difference lands every later tensor at a wrong offset -- values, not an error (Z1B54-Z1B56: NaN on the stage cards). Compared per row: K/V bytes
    and dtype, the QSA compressed keys and the key-state ring, the GDN state tensors in order. -> the first difference, named; None = equal."""
    def row_bytes(shape: Sequence[int], dt: Any) -> int:
        n = 1
        for d in shape:
            n *= int(d)
        return n * int(torch.empty((), dtype=dt).element_size())

    try:
        for l in list(attn)[:1]:
            k, v = pools.kv_of(int(l))
            want = row_bytes(geo.kv_row, geo.kv_dtype)
            for name, t in (("K", k), ("V", v)):
                got = row_bytes(tuple(t.shape[1:]), t.dtype)
                if got != want or t.dtype != geo.kv_dtype:
                    return f"{name} row of layer {l}: host {tuple(t.shape[1:])} {t.dtype} ({got} B), stage geometry {tuple(geo.kv_row)} {geo.kv_dtype} ({want} B)"
            if geo.qsa_ck_row is not None and pools.has_qsa():
                for name, t, shp in (("compressed key", pools.qsa_ck(int(l)), tuple(geo.qsa_ck_row)),
                                     ("key-state ring", pools.qsa_ks(int(l)) if pools.has_ks() else None, tuple(geo.qsa_ks_row or geo.qsa_ck_row))):
                    if t is None:
                        continue
                    if tuple(t.shape[1:]) != shp or t.dtype != geo.qsa_ck_dtype:
                        return f"QSA {name} row of layer {l}: host {tuple(t.shape[1:])} {t.dtype}, stage geometry {shp} {geo.qsa_ck_dtype}"
        for l in list(gdn)[:1]:
            st = list(pools.state_of(int(l)))
            fields = list(geo.state_fields)
            if len(st) != len(fields):
                return f"GDN state of layer {l}: host hands {len(st)} tensor(s), the stage geometry has {len(fields)} ({[f[0] for f in fields]})"
            for t, (name, shp, dt) in zip(st, fields):
                if tuple(t.shape[1:]) != tuple(shp) or t.dtype != dt:
                    return f"GDN state '{name}' of layer {l}: host {tuple(t.shape[1:])} {t.dtype}, stage geometry {tuple(shp)} {dt}"
    except Exception as exc:  # noqa: BLE001 -- an unreadable pool is a difference too: the episode does not run blind
        return f"layout unreadable ({type(exc).__name__}: {str(exc)[:120]})"
    return None


_LAYOUT: Dict[str, Any] = {"done": False, "why": None}


def lb_layout_why(model_runner: Any) -> Optional[str]:
    """:func:`layout_mismatch` of this host, read ONCE per boot (the pools and the server arguments do not change); logged once."""
    if _LAYOUT["done"]:
        return _LAYOUT["why"]
    why: Optional[str] = None
    try:
        from flliper.srt import formhp_pf2b_pools as PO
        from flliper.srt import formhp_pf2b_stages as _st

        geo = PO.host_geometry(model_runner.model_config.hf_config, model_runner.server_args)
        n = int(getattr(getattr(model_runner.model, "model", None), "end_layer", 0) or len(getattr(getattr(model_runner.model, "model", None), "layers", [])) or 48)
        fam = _st.families(n)
        attn, gdn = [l for l in range(n) if fam[l]], [l for l in range(n) if not fam[l]]
        why = layout_mismatch(HostPools(model_runner), geo, attn[-1:], gdn[-1:])
    except Exception as exc:  # noqa: BLE001
        why = f"layout check failed ({type(exc).__name__}: {str(exc)[:120]})"
    _LAYOUT["done"], _LAYOUT["why"] = True, why
    if why:
        logger.error("%s LAYOUT host pools != stage geometry: %s -- every layer-bound episode of this boot is refused (the write-back payload has no "
                     "header; a difference would land as wrong values on the stage cards)", MARK, why)
    else:
        logger.info("%s LAYOUT ok: the host's K/V rows, QSA rows and GDN state (conv + temporal) equal the geometry the stage cards build from", MARK)
    return why


#: formhp-pf2b-nosync-1124 (101): the pass's host thread issues its work without waiting for the card where nothing needs the card's answer. Default on.
NOSYNC_ENV = "FLLIPER_FORMHP_PF2B_NOSYNC"
#: (101) the census of synchronising calls of a stage pass (torch.cuda.set_sync_debug_mode): 1 = on. Read per pass -- the runtime switch file turns it on.
SYNC_DEBUG_ENV = "FLLIPER_FORMHP_PF2B_SYNC_DEBUG"


#: formhp-pf2b-specahead-1128 (317): the specs of EVERY piece's host calls (the card's id read) are built before the pass's first hand-over
#: is queued (default on; 0 = a piece's read at the piece's first layer, as before)
SPEC_AHEAD_ENV = "FLLIPER_FORMHP_PF2B_SPEC_AHEAD"


def spec_ahead_on() -> bool:
    return str(os.environ.get(SPEC_AHEAD_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def nosync_on(part: str = "") -> bool:
    """(101) on at all (``part`` empty) / is this part of it on in this process (formhp_blocking_sync.pf2b_nosync: the runtime switches)."""
    if not part:
        return (os.environ.get(NOSYNC_ENV, "1") or "1").strip() != "0"
    from flliper.srt import formhp_blocking_sync as _bs

    return bool(_bs.pf2b_nosync(part))


def h2d(t: torch.Tensor, dev: Any) -> torch.Tensor:
    """(101) A small HOST tensor (row indices, group starts, ring slots) on ``dev`` without a host wait: page-locked + non_blocking
    (formhp_blocking_sync.h2d_small -- the stream order is the same, every kernel queued behind reads the copied values). ``t.to(dev)`` /
    ``torch.as_tensor(list, device=dev)`` from pageable memory waits for EVERYTHING queued on the current stream first: on the pass's hand-over stream
    that is the stage cards' answer. Switch off = the copy of before."""
    if getattr(torch.device(dev), "type", "cpu") != "cuda":
        return t.to(dev)
    from flliper.srt import formhp_blocking_sync as _bs

    return _bs.h2d_small(t, dev) if _bs.pf2b_nosync("h2d") else t.to(dev)


@contextlib.contextmanager
def sync_census(tag: str, episode: int = -1) -> Iterator[None]:
    """(101) An instrument, off by default: every synchronising CUDA call of the scope, by call site (torch's sync debug mode -- it names item / tolist /
    cpu / blocking copies / nonzero-like size reads; a non_blocking copy from PAGEABLE memory is NOT named, the driver syncs it silently). One line at
    the scope's end. Z1C16 / Z1C19 profiles: the 5090 stood at 8-58 % utilisation inside an episode while its scheduler thread was the pace -- the
    thread and the card took turns at such calls instead of overlapping."""
    if (os.environ.get(SYNC_DEBUG_ENV, "0") or "0").strip() in ("", "0") or not torch.cuda.is_available():
        yield
        return
    import collections
    import sys
    import warnings

    sites: Dict[str, int] = collections.Counter()
    prev = None
    t0 = time.perf_counter()
    try:
        prev = torch.cuda.get_sync_debug_mode()
    except Exception:  # noqa: BLE001 -- no such mode in this torch: no census
        yield
        return
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        old_show = warnings.showwarning

        def show(message: Any, category: Any, filename: Any, lineno: Any, file: Any = None, line: Any = None) -> None:
            if "synchroniz" not in str(message).lower():
                return old_show(message, category, filename, lineno, file, line)
            f = sys._getframe(1)
            chain: List[str] = []
            while f is not None and len(chain) < 3:
                fn = os.path.basename(f.f_code.co_filename)
                if fn != "warnings.py":
                    chain.append(f"{f.f_code.co_name} ({fn}:{f.f_lineno})")
                f = f.f_back
            sites[" < ".join(chain)] += 1

        warnings.showwarning = show
        try:
            torch.cuda.set_sync_debug_mode("warn")
            yield
        finally:
            try:
                torch.cuda.set_sync_debug_mode(prev if prev is not None else 0)
            except Exception:  # noqa: BLE001
                pass
            top = sorted(sites.items(), key=lambda kv: -kv[1])
            logger.info("FORMHP-PF2B-SYNC %s episode=%d: %d synchronising call(s) at %d site(s) in %.0f ms (torch sync debug mode; a non_blocking copy "
                        "from pageable memory is not named): %s", tag, int(episode), sum(sites.values()), len(sites), (time.perf_counter() - t0) * 1e3,
                        " | ".join(f"{n} x {k}" for k, n in top[:28]) or "-")


def _prime_abort(run: Any, pr: Any) -> None:
    """(118) before the abort's END: the pass's hand links into the wire's cache (:meth:`_PassRunner.prime_abort`). Never raises."""
    try:
        if pr is None or getattr(run, "wire", None) is None:
            return
        before = len(getattr(run.wire, "cache", {}) or {})
        n = int(pr.prime_abort())
        made = len(getattr(run.wire, "cache", {}) or {}) - before
        logger.info("%s episode=%s abort: %d hand link(s) of the pass made sure of before the END (%d were not built yet: the pass ended before "
                    "its first hand-over) -- their arrival words are released with it (formhp-pf2b-abortlinks-1124)", MARK, getattr(run, "episode", "?"),
                    n, max(0, made))
    except Exception as exc:  # noqa: BLE001 -- named: the stage cards then wait for their link deadline, as before
        logger.info("%s episode=%s abort: the pass's hand links could not be made sure of (%s: %s)", MARK, getattr(run, "episode", "?"),
                    type(exc).__name__, str(exc)[:120])


def wide_calls(blocks: Sequence[Any], k: int) -> List[Tuple[Any, Optional[List[Tuple[Any, int, int]]]]]:
    """formhp-pf2b-hostwide-1124 (104): the 5090's calls over a piece's blocks -- up to ``k`` consecutive blocks as ONE call where that is the same
    arithmetic: every block of the run carries exactly one real segment, all of the SAME request, their positions consecutive (the extend of one
    request over more rows: what today's path does with a whole chunk). -> [(the call's block, None)] for a block that stays alone, or
    [(a wide block, [(block, its first row in the call, its real rows)])]. A wide block: seq < 0 (never a real block's), rows = the real rows, one
    segment, ``parts`` = [(block seq, first row, rows)] for the capture.

    Why: Z1C16 / Z1C19 profiles -- the 5090's utilisation 8-58 % inside an episode; its 30 layers over a 16k pass were 240 calls of 2048 rows, the
    scheduler thread issuing each (attention metadata, GDN, router, tier calls: ~11-20 ms of Python a call) -- as long as the card needed for them.
    The stage cards' micro-batch (the episode's width) is their working memory's unit and stays; the 5090's working memory is the lent room, priced
    for a whole chunk by today's path."""
    out: List[Tuple[Any, Optional[List[Tuple[Any, int, int]]]]] = []
    k = max(1, int(k))
    run: List[Tuple[Any, Any]] = []          # (block, its one real segment)

    def flush() -> None:
        if not run:
            return
        if len(run) == 1:
            out.append((run[0][0], None))
        else:
            first = run[0][1]
            total = sum(int(sg.length) for _b, sg in run)
            seg = dataclasses.replace(first, start=0, length=total) if dataclasses.is_dataclass(first) else SimpleNamespace(
                req=first.req, start=0, length=total, prefix=first.prefix, pos0=first.pos0)
            parts, off = [], 0
            for b, sg in run:
                parts.append((b, off, int(sg.length)))
                off += int(sg.length)
            wb = SimpleNamespace(seq=-(int(run[0][0].seq) + 1), rows=total, segs=(seg,), parts=[(b.seq, o, n) for b, o, n in parts])
            out.append((wb, parts))
        run.clear()

    for b in blocks:
        segs = getattr(b, "segs", None)
        real = [sg for sg in (segs or ()) if int(sg.req) >= 0]
        single = k > 1 and segs is not None and len(real) == 1 and int(real[0].start) == 0 and int(real[0].prefix) == int(real[0].pos0)
        if not single:
            flush()
            out.append((b, None))
            continue
        if run:
            last_b, last = run[-1]
            cont = (int(last_b.rows) == int(last.length)            # the block before is not padded (a padded block ends its request's rows of the pass)
                    and int(real[0].req) == int(last.req) and int(real[0].pos0) == int(last.pos0) + int(last.length))
            if not cont or len(run) >= k:
                flush()
        run.append((b, real[0]))
    flush()
    return out


def ck_locs(locs: torch.Tensor, positions: Sequence[int], ratio: int) -> torch.Tensor:
    """QSA compressed-key slots of the token slots whose positions start a group (tail_handoff.group_slots: slot // ratio). The group starts come from
    formhp_pf2b_program.ck_group_starts (ONE code, the V100 stage uses the same list)."""
    keep = ck_group_starts(positions, ratio)
    if not keep:
        return locs[:0]
    return locs[h2d(torch.as_tensor(keep, dtype=torch.long), locs.device)] // int(ratio)      # (101) no host wait behind the stream


def ring_slot(req_slot: int, position: int, depth: int) -> int:
    """The pending-ring row of ``position`` of the request in row ``req_slot``: ``req_slot * depth + position % depth`` -- the formula of
    ``qsa.metadata.build_pending_ring_slots`` / ``pdflip.tail_handoff.ring_slots`` (``depth`` = ``qsa_ring_depth_for(ratio, window)``, NOT the ratio)."""
    return int(req_slot) * int(depth) + int(position) % int(depth)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the episode's step machine
# ---------------------------------------------------------------------------------------------------------------------------------------------


def _qsa_layers(n: int) -> List[bool]:
    try:
        from flliper.srt.formhp_pf2b_stages import qsa_layers as _q  # type: ignore[attr-defined]

        return list(_q(n))
    except Exception:  # noqa: BLE001 -- the NF layout: every 4th layer is QSA (formhp_pf2b_regions default)
        return [(l % 4) == 3 for l in range(int(n))]


def _pf5l3e_on() -> bool:
    """z1-basis17-1114: part A of a61b77e161 (the state-capacity refusal only for the emergency switch's boot windows) is behind ``FLLIPER_FORMHP_PF2B_PF5L3E`` (formhp_pf2b_gate.pf5l3e_on, default ON)."""
    try:
        from flliper.srt import formhp_pf2b_gate as _g

        return bool(_g.pf5l3e_on())
    except Exception:  # noqa: BLE001
        return True


def _can_stream() -> bool:
    """pf5l3m-1114: can a place swap stream the overhang (switch on and the KV elastic's CPU rows reachable)? Then nothing waits for rows: they are an optimisation, never a precondition. False in a process without the KV elastic (tests, peers)."""
    try:
        from flliper.srt import formhp_pf2b_swapbuild as _sb

        return bool(_sb.stream_on()) and _sb.KvCpuPort.from_installed() is not None
    except Exception:  # noqa: BLE001
        return False


def re_card0(reason: Any) -> bool:
    """pf5l3h-1114: the booking's refusal names the 5090 ("card 0: household refused ...")"""
    import re as _re

    return _re.search(r"card 0: household refused", str(reason)) is not None


class EpisodeRun:
    """One episode's attempt on the host. ``phase``: plan -> book -> swap -> arm -> ready -> (running) -> ended."""

    @property
    def phase(self) -> str:
        return self.__dict__.get("_phase", "plan")

    @phase.setter
    def phase(self, v: str) -> None:
        old = self.__dict__.get("_phase")
        if v == "ended" and old not in (None, "ended"):
            self.__dict__["end_phase"] = old      # pf5l3d-1113 (K9): the phase the attempt was in when it ended -- every path that ends it goes through this setter
        self.__dict__["_phase"] = v
        if v != old:      # (116) when each phase began: the PREP line at the READY names where the time before the first block went
            self.__dict__.setdefault("_phase_log", []).append((str(v), time.monotonic()))

    def phase_timeline(self) -> str:
        """(116) "phase ms | phase ms | ..." -- how long the attempt stood in each phase up to now (a phase that waited for a forward carries that
        forward's time: today's pass ran meanwhile)."""
        log = list(self.__dict__.get("_phase_log", ())) + [("now", time.monotonic())]
        return " | ".join(f"{a} {(tb - ta) * 1e3:.0f}" for (a, ta), (_b, tb) in zip(log, log[1:])) or "-"

    def __init__(self, ep: Any, env: HostEnv, *, episode: int):
        self.ep, self.env, self.episode = ep, env, int(episode)
        self.phase = "plan"
        self.reason = "-"
        self.adv_events = 0                     # pf5l3d-1113: advance() calls (host forward events this attempt saw)
        self.rows_late_wait = 0                 # pf5l3e-1113: forwards spent waiting for the late rows booking / for the booked rows' map-up before the booking
        self.rows_book_wait = 0
        self.wait_note = ""                     # pf5l3d-1113: what the phase was waiting for at its last unfinished event (named at the end)
        self.last_pass_why: Optional[str] = None
        self.plan: Any = None
        self.booking: Any = None
        # card-rank -> (need_mib, limit_mib) for every card whose PLANNED need is above its limit (planner 787a436596: the short rides on the
        # plan, the Hauptverteiler decides it at the booking). Named on the RUN line via room_short=..., never silently.
        self.room_short: Dict[int, Tuple[float, float]] = {}
        self.swap: Any = None
        self.order: Optional[OR.StageOrder] = None
        self.region_plan: Any = None
        self.arm_job = -1
        self.passes: Optional[EpisodePasses] = None
        self.wire: Optional["Wire"] = None
        self.owner: Any = None
        self.went = False                       # a GO was sent (the peers ran a stage pass)
        self.seen: Dict[int, int] = {}          # request ordinal -> prefix at its first appearance
        self.clock = {"passes": 0, "mbs": 0, "tokens": 0, "wall_ms": 0.0, "t0": time.perf_counter()}
        self.today = {"tokens": 0, "wall_ms": 0.0}
        self.pass_rows: List[int] = []             # PF5a: the rows of each finished stage pass (the baseline of the PIPE line is made per pass size)
        self.first_go_ms: Optional[float] = None   # PF5a: the episode attempt's age at its first GO (booking + swap + lend + arm, the setup price)
        self.v100w: Dict[str, Any] = {"fut": None, "mib": 0.0, "ms": 0.0, "chunks": 0, "t0": 0.0}
        # -- PF2b regions per episode (formhp_pf2b_epreg) --------------------------------------------------------------------------------
        self.windows: Any = None                # the episode windows (a formhp_pf2b_boot.BootWindows over the episode's regions)
        self.layout: Any = None                 # formhp_pf2b_epreg.EpisodeLayout
        self.lease_need: Dict[int, float] = {}  # card -> MiB the lender lends (stage cards: inside the booking)
        self.owners: Tuple[int, ...] = ()       # S5a: the ranks that have a region this episode (TP ranks + the V100 owners), set by _region_plan
        self.world: int = 0                     # S5a: max(owners) + 1, the rank space of the layout / the wire's credit routes (0 = not planned yet)
        self.lender: Any = None
        self.lease_log: Any = None
        self.own: Any = None                    # the host's OwnRegion
        self.maps: Dict[int, Any] = {}          # peer rank -> mapping of its region
        self.replies: Dict[int, Any] = {}
        self.region_fut: Any = None
        self.lend_job = -1
        self.t_lend = 0.0
        self.end_sent = False
        self.end_due: Optional[int] = None
        self.close_pending = False
        #: review-pf2b-epreg-1109 B1: the END's ack fence (:func:`ack_fence`, captured when the END went out) -- the host's region is freed only
        #: after every writer of it acked the END (it stopped writing), never right after the END left the host
        self.end_fence: Any = None
        #: review-pf2b-epreg-1109 B3: the host's region opens only after the chunk room ASKED the household with the region in the host extra
        #: (formhp_pf2b_book.extra_reads advanced past ``extra_gen``) -- never allocated before the household saw its MiB
        self.host_open_due: Any = None
        self.extra_gen = -1
        self.n_req = 0
        self.rope_stage, self.rope_off = 1, 0      # (403) the episode's staged-YaRN stage and its row offset (set by _region_plan)
        self.rest = 0
        self.max_ctx = 0
        self.aux_ids: List[int] = []
        # -- formhp-pf2b-qsarunner-1109 (formhp_pf2b_qsa): the episode's V100-QSA fact X as the executor sees it at the first forward, why it is not
        #    True, and whether the episode's one QSA line was written
        self.qsa_x: Optional[bool] = None
        self.swap_ended = False                    # formhp-pfgap-1110: request_end was sent to the place swap (once; a second call would turn an ending swap into an abort)
        self.swap_end_due = False                  # formhp-pfgap-1110: the swap's end waits for C3 -- the stage cards' dense copies are the 5090's reload source
        self.lease_cap: Dict[int, str] = {}        # rank -> "ok" | "over" | "nocap" (the LEASE-CAP instrument, formhp-pfgap-1110 from the S5a patch of B; counted, never a refusal)
        self.posten: Dict[int, Dict[str, float]] = {}   # S5a: card -> the split of its ONE ask (what the Hauptverteiler booked), for the RUN line
        self._graph_src: Dict[int, str] = {}       # S5a: V100 rank -> "measured" | "none": where the ask's pf2b_graph Posten came from
        self.v100_booked: Dict[int, float] = {}    # V100 rank -> the MiB of this episode's ask on that card (the share a FAILED V100 stage keeps, KEPT)
        self.v100_failed: List[int] = []           # V100 ranks whose END2 verdict was FAILED (appended by the side job J; read at C3)
        self.req_planned = 1                       # ep.requests (the gate's count the plan was priced with)
        self.qsa_why = ""
        self.qsa_said = False
        # -- formhp-pf2b-end2-1109 A12.4: the two-phase END (host side). ``end2`` is decided once per episode before the LEND (H0: the switch, the
        #    board page, every V100 seat's capability); ``close_phase`` C0 (END due, not sent) .. C1 (STOP: the side job J drains, fences, unmaps,
        #    writes STOP[0]) .. C2 (FREE: the quorum of every writer of the host region, then every TP owner's FREED / KEPT) .. C3 (the scheduler
        #    thread returns leases + booking) / C3K (a dead writer: regions kept, every later episode refused)
        self.end2 = False
        self.end_code: Optional[int] = None
        self.close_phase = ""
        self.close_done = False
        self.close_kept = False
        self.kept_dead: List[int] = []
        self.kept_region_obj: Any = None
        self.failed_ranks: List[int] = []       # review M3: ranks whose own drain / fence FAILED (their regions KEPT; not a death)
        self.kept_ranks: List[int] = []
        self.ev_own: Any = None
        self.ev_own_posted = False
        self.dense_rep: Any = None            # formhp-densefree-1110: the Report of this episode's dense release
        self.release_n = 0
        self.release_evs: List[Any] = []     # R1: the events of the arrival-word releases (synced before the region fence)
        self.grant_ranks: List[int] = []
        self.t_due = 0.0
        self.t_end = 0.0
        self.resend = "none"
        self.resend_ms = 0.0
        self.wait_mode = "bell"
        self.uncovered = 0
        self.end2_ms: Dict[str, float] = {"c1": 0.0, "c2": 0.0, "free": 0.0, "stop": 0.0, "quorum": 0.0, "wakes": 0.0}
        self.stuck_n = 0
        #: Review A1b: the request prefix the V100 stage's KV_IN receive buffer was booked at (None = no V100 stage booked)
        self.kv_in_pre_booked: Optional[int] = None
        self.close_done_t = 0.0
        self._v100_said = False

    # -- refusal / end ------------------------------------------------------------------------------------------------------------------
    # -- pf5l3g-1114: no episode is rejected for lack of space ----------------------------------------------------------------------------
    def _stage_cards(self, names: Sequence[str]) -> List[str]:
        return [s.card for s in getattr(self.plan, "stages", ()) if s.card in names and int(getattr(s, "layers", 1)) > 0]

    def _drop_for_card(self, card_idx: Optional[int]) -> List[str]:
        """The stage cards to leave out when ``card_idx`` (an account index; 0 = the 5090) cannot carry its share: that card itself; for the 5090 -- the host, never dropped -- the cards whose
        share it carries (the 3080 stages' dense rows + hand-off buffers), the V100 stages if there are no 3080 ones."""
        if card_idx is None:
            return []
        if int(card_idx) != 0:
            return self._stage_cards([card_of_rank(int(card_idx))])
        return self._stage_cards(SWAP_CARDS) or self._stage_cards(V100_CARDS)

    def refuse(self, why: str, *, degrade: Optional[Sequence[str]] = None) -> None:
        """A refusal before any stage pass: the episode's rest runs today's path; booking and swap go back at once (once an END the peers
        need went out -- see :meth:`_release`). ``degrade`` (pf5l3g-1114): the stage cards that lack the room --
        the gate re-plans WITHOUT them (``formhp_pf2b_gate.degrade_plan``), this attempt ends and a new one starts with that plan; no card left = the 5090's own prefill."""
        if self.phase == "ended":
            return
        try:
            bulk_keep_clear(f"episode {getattr(self, 'episode', '?')} refused: {str(why)[:100]}")      # (224)
        except Exception:  # noqa: BLE001
            pass
        try:
            self.ep.exec_decided = True      # pf5l3f-1114 (review R2): a refused episode books no rows late either
        except Exception:  # noqa: BLE001
            pass
        if degrade:
            try:
                from flliper.srt import formhp_pf2b_gate as _gtd

                if _gtd.degrade_plan(self.ep, degrade, why):
                    self.degraded_for = sorted(str(c) for c in degrade)
                    why = f"DEGRADED: no stage is rejected for lack of room -- re-planning without {','.join(self.degraded_for)} ({why})"
            except Exception:  # noqa: BLE001 -- the refusal stands as before
                pass
        self.reason = str(why)
        # formhp-pf2b-bulkrelease-1124 (163): the refusal is SAID before anything that may wait, and the host's own queued waits are freed before
        # the END's record reads the tier tables (a device read behind the forward stream). Z1C69: the line below came never -- the thread stood
        # in _send_end -> tier_map_digest for minutes behind the weight lane's credit waits, and the D log showed no reason at all.
        logger.info("%s episode=%d refused: %s (today's path)", MARK, self.episode, why)
        self._say_v100w_state("before the release")     # (194)
        n_rel = self._release_own_waits()
        if n_rel:
            logger.info("%s episode=%d refused: %d queued wait(s) of the host's own streams released before the END (formhp-pf2b-bulkrelease-1124)",
                        MARK, self.episode, n_rel)
            # (196) the released words are in: the weight stream runs on (its remaining chunks go out, bounded: at most 2 s of looking), or the
            # line names that it does not -- the END's record reads the tier tables on this thread next
            t_rel = time.perf_counter()
            while time.perf_counter() - t_rel < 2.0 and not self._v100w_drained():
                time.sleep(0.01)
            self._say_v100w_state(f"{(time.perf_counter() - t_rel) * 1e3:.0f} ms after the release")
        if self.arm_job >= 0 or self.lend_job >= 0:
            self._end_or_wait(OR.END_CANCEL)       # (165) the record before the put-back; told on the board when it cannot go out at once
        self._release()
        self.phase = "ended"

    def _v100w_drained(self) -> bool:
        """(196) True = no V100 weight job, or its stream holds no queued work (``Event.query``: never waits). Never raises."""
        try:
            fut = (getattr(self, "v100w", None) or {}).get("fut")
            if fut is None:
                return True
            if not fut.done():
                return False
            _n, ev = fut.result()
            return ev is None or bool(ev.query())
        except Exception:  # noqa: BLE001 -- a job that failed queued nothing more
            return True

    def _say_v100w_state(self, when: str) -> None:
        """(194) One line per V100 weight job at a refusal -- what the sender queued and what its waits answered -- and whether the weight
        stream and this thread's stream still hold queued work (``query``: no wait). Z1C92: "refused: ... phase v100w not finished
        within 90 s", "4 queued wait(s) ... released", then the thread stood in the END's tier-table read for minutes; nothing said which
        stream held it. Never waits, never raises."""
        try:
            jobs = list(getattr(getattr(self, "swap", None), "v100_jobs", ()) or ())
            if not jobs:
                return
            for job in jobs:
                snd = getattr(job, "sender", None)
                logger.info("%s episode=%d V100W state %s card=%s: %s", MARK, self.episode, when, getattr(job, "card", "?"),
                            snd.state() if snd is not None and hasattr(snd, "state") else "no sender attached (the job was not started)")
            fut = (getattr(self, "v100w", None) or {}).get("fut")
            ev_txt = "not started"
            if fut is not None:
                if not fut.done():
                    ev_txt = "the queueing thread still runs"
                else:
                    try:
                        _n, ev = fut.result()
                        ev_txt = "no event (cpu)" if ev is None else ("drained" if ev.query() else "queued work pending")
                    except Exception as exc:  # noqa: BLE001
                        ev_txt = f"failed ({type(exc).__name__}: {str(exc)[:120]})"
            cur = dflt = "?"
            if torch.cuda.is_available():
                cs = torch.cuda.current_stream()
                cur = f"{'drained' if cs.query() else 'queued work pending'} (handle {int(cs.cuda_stream)})"
                dflt = "drained" if torch.cuda.default_stream().query() else "queued work pending"
            logger.info("%s episode=%d V100W streams %s: weight stream %s | this thread's stream %s | default stream %s", MARK, self.episode,
                        when, ev_txt, cur, dflt)
        except Exception as exc:  # noqa: BLE001 -- an instrument
            logger.info("%s episode=%d V100W state %s: not read (%s: %s)", MARK, self.episode, when, type(exc).__name__, str(exc)[:120])

    def _release_own_waits(self) -> int:
        """(163) Every wait THIS host queued on its streams for the episode's partners is written free: the wire's (the hand / kv / state links,
        Wire.release_waits) and the V100 weight lanes' credit waits (formhp_pf2b_v100w.BulkSender.release). Never waits, never raises."""
        n = 0
        try:
            fn = getattr(getattr(self, "wire", None), "release_waits", None)
            if callable(fn):
                n += int(fn() or 0)
        except Exception:  # noqa: BLE001 -- a release never raises
            pass
        for job in list(getattr(getattr(self, "swap", None), "v100_jobs", ()) or ()):
            try:
                rel = getattr(getattr(job, "sender", None), "release", None)
                if callable(rel):
                    n += int(rel() or 0)
            except Exception:  # noqa: BLE001
                pass
        return n

    def _end_or_wait(self, code: int) -> Optional[str]:
        """formhp-pf2b-endwait-1124 (165): the END of an ABORT / a CANCEL goes out BEFORE the put-back starts -- and when its record cannot be
        sent at once, the stage cards are told on the board and the host waits (bounded) for the channel instead of going on without them.

        The control channel takes one record at a time: while a record of before is not acked by EVERY seat, ``host_send`` answers "not now".
        ``_send_end`` then only noted the END as due -- no board word (``E2.note_end``: "AFTER the record went out"), no release of the arrival
        words -- and the abort went straight on to the put-back. Z1C66 (adbb6a83c9), an OOM of the 5090 one second after the GO:
        "HOST sent GO episode=16 cells=530 job=66", "END (abort) not sent now: table record 1915 is not acked by every peer yet" (the GO's ack of
        seat 3, a V100 that is no card of the episode, came after 1535.6 ms), the 3080s log nothing after "ARMED" (no PASS-ABORT, no STOP: nobody
        told them), the put-back's own record "CONTROL-ACK-LATE record=1916 kind=ROWS ... unacked 10.0 s ... by seats/ranks [(0, 1), (1, 2)]"
        (their stages still stood armed), "SWITCH back ... back_ms=16519.4", meanwhile "DETACH PEER-DEAD rank 4 ... arrival wait on rank 0
        exceeded its deadline", the scheduler gone; Z1C68 the same. With the board word the stage threads end at their next
        checkpoint; with the arrival words released a thread inside a take runs on to it; and the END's record follows as soon as the record of
        before is acked (here: 1.5 s). Not sent within ``FLLIPER_FORMHP_PF2B_END_SEND_WAIT_S`` (3 s): named, the close goes on as before."""
        why = self._send_end(code)
        if not why or self.end_sent or code not in (OR.END_ABORT, OR.END_CANCEL):
            return why
        t0 = time.perf_counter()
        told = False
        if self.end2:
            try:
                told = bool(E2.note_end(self.episode, abort=True))        # the stage checkpoints read it; the record follows
            except Exception:  # noqa: BLE001 -- no page: the record alone, as before
                told = False
        n_own = self._release_own_waits()
        n_peer = 0
        try:
            rp = getattr(getattr(self, "wire", None), "release_peers", None)
            if callable(rp):
                self.release_evs = list(rp())
                n_peer = int(getattr(self.wire, "released_words", 0) or 0)
        except Exception:  # noqa: BLE001 -- a release never raises
            pass
        t_end = time.monotonic() + end_send_wait_s()
        tries = 0
        while not self.end_sent and time.monotonic() < t_end:
            time.sleep(0.002)
            tries += 1
            why = self._send_end(code, quiet=True)
        ms = (time.perf_counter() - t0) * 1e3
        if self.end_sent:
            logger.warning("%s episode=%d END (%s) went out %.0f ms late (%d tries: a table record of before was still out) -- the stage cards were told "
                           "on the board at once (%s), %d own wait(s) and %d arrival word(s) released meanwhile (formhp-pf2b-endwait-1124)", MARK,
                           self.episode, OR.END_REASON.get(code, code), ms, tries, "END2 page" if told else "no page", n_own, n_peer)
            return None
        logger.error("%s episode=%d END (%s) NOT sent within %.1f s (%s) -- the stage cards know it from the board only (%s); the close goes on, the "
                     "record is sent again at the next tick (formhp-pf2b-endwait-1124)", MARK, self.episode, OR.END_REASON.get(code, code),
                     end_send_wait_s(), why, "END2 page" if told else "no page")
        return why

    def _send_end(self, code: int, quiet: bool = False) -> Optional[str]:
        e = self.env
        if self.end_sent:
            return None
        if e.control is None:
            self.end_due = int(code)
            return "no control channel"
        if self.t_due == 0.0:
            self.t_due = time.perf_counter()
        # int12 / review 11.11.: NO KEEP -- the V100 stage is boot-captured once and offloaded between episodes (BootStage.acquire/give_back,
        # compute_1cat); holding graphs/pools in VRAM across decode rounds violates prefill-raum-nach-jedem-prefill-zurueck. The END releases.
        why, _job = OR.host_send(e.control, e.live_map, OR.OP_END, self.episode, OR.end_cells(code, end2=self.end2))
        if why:
            self.end_due = int(code)
            if self.end2:
                self.close_phase = "C0"
            if not quiet:
                logger.warning("%s episode=%d END (%s) not sent now: %s", MARK, self.episode, OR.END_REASON.get(code, code), why)
        else:
            self.end_sent, self.end_due = True, None
            self.end_code = int(code)
            self.t_end = time.perf_counter()
            if self.end2:
                E2.note_end(self.episode, abort=code in (OR.END_ABORT, OR.END_CANCEL))   # R1: the 3080s' pass checkpoints read it -- AFTER the record went out
                self._c1_enter_pre(code)     # no ack fence under END2: the STOP words are the quittance (A12.0)
            else:
                own = self.own
                self.end_fence = ack_fence(e.control, None if own is None else sorted(getattr(own, "offsets", {}) or {}))
        return why

    # -- formhp-pf2b-end2-1109 A12.4: the host's two-phase END --------------------------------------------------------------------------------
    def _c1_enter_pre(self, code: int) -> None:
        """C0 -> C1, the part that must run at the END's send (scheduler thread, O(1)): on ABORT the host stream's waits on words of the own region
        are released FIRST (release_u32, no wait), then an event behind everything the host queued (``ev_own``) and the board bell as a host function
        behind it -- the side job J sleeps on it, never polls."""
        if code in (OR.END_ABORT, OR.END_CANCEL) and getattr(self.wire, "release_waits", None) is not None:
            self.wire.release_waits()
        if code in (OR.END_ABORT, OR.END_CANCEL) and getattr(self.wire, "release_peers", None) is not None:
            # R1 (host half): the arrival words of every link the host fills -- the 3080s' queued waits for uses that never come are satisfied
            self.release_evs = list(self.wire.release_peers())
            self.release_n = int(getattr(self.wire, "released_words", 0))      # review A4: one pinned source per word, once per abort -- counted
        self.ev_own, self.ev_own_posted = _own_event(self.own)

    def close_due(self) -> bool:
        """Does :meth:`_close_step` have something to do on the scheduler thread? (C0 resend, C3 return -- C1 / C2 are the side job's.)"""
        return (not self.end2) or self.close_phase in ("C0", "C3", "C3F")

    def _close_step(self, src: str = "tick") -> None:
        """One closing event on the scheduler thread (HostPassExecutor.tick): without END2 the A11 release; with it C0 (END again) or C3 (return)."""
        if not self.end2:
            self._release()
            return
        ph = self.close_phase
        if ph == "C0" or (not self.end_sent and self._end_owed()):
            self._release()
            if self.end_sent:
                self.resend = src
                self.resend_ms = (time.perf_counter() - self.t_due) * 1e3 if self.t_due else 0.0
        elif ph in ("C3", "C3F"):
            self._release_returns()
        elif ph == "C3K" and self.swap_end_due:
            self._swap_end()    # formhp-pfgap-1110: a dead writer keeps the regions, PF2b is off: the swap still ends (the tails back to their experts), the dense reload is the guard's (mirror)

    def episodic(self) -> bool:
        """The boot config is a per-episode EpisodeConfig (formhp_pf2b_epreg) -- else the boot windows of the emergency switch."""
        cfg = self.env.boot() if self.env.boot is not None else None
        return bool(getattr(cfg, "per_episode", False))

    def win(self) -> Any:
        """The windows of this episode: its own regions' windows (per episode), else the boot windows (emergency switch)."""
        if self.windows is not None:
            return self.windows
        return self.env.boot() if self.env.boot is not None else None

    def _end_owed(self) -> bool:
        return (self.went or self.arm_job >= 0 or self.lend_job >= 0) and not self.end_sent

    def _abort_inside_pass(self) -> bool:
        """An END2 episode that went and ends by ABORT / CANCEL: a stage pass may still run on the cards."""
        return bool(self.end2 and self.went and self.end_sent and self.end_code in (OR.END_ABORT, OR.END_CANCEL))

    def _stage_ranks(self) -> List[int]:
        """The ranks of the plan's stage cards but the host's."""
        out: List[int] = []
        for st in getattr(self.plan, "stages", None) or ():
            try:
                r = int(OR.RANKS[st.card])
            except Exception:  # noqa: BLE001 -- a card without a rank: no stage service to wait for
                continue
            if r != HOST_RANK and int(getattr(st, "l1", 1)) > int(getattr(st, "l0", 0)) and r not in out:
                out.append(r)
        return sorted(out)

    def _await_stage_stops(self, why: str = "") -> None:
        """formhp-pf2b-backstop-1124 (141): after an ABORT (or a cancel) of an episode whose stage pass may still RUN on the cards, the put-back
        waits for every stage card's STOP word (or its FAILED / death verdict) -- bounded by the END fence -- before a row is written or a pool
        table is changed.

        :meth:`_release` puts the episode's rows back "FIRST and NOW (no stage pass runs any more)". True at a pass boundary; not after an abort
        inside a pass. Z1C52 (6ead2502fb), the host's own OOM in a pass of five pieces: "PASS-ABORT card=3080b ... at=checkpoint
        stage_threads_alive=1" and in the SAME second on the card in front of it "PEER-ROWS tier=1 XPUT job=788: 970 expert(s) ... written
        into another card's rows over BAR1: 2557.6 MiB", "XPUT job=792: 271 expert(s)" -- the 3080 <-> 3080 way back, its table record acked by
        3080b's round thread while 3080b's stage thread still computed on those rows. The host's kernel journal, the same second:
        204 x "NVRM: Xid (PCI:0000:19:00): 13 ... Graphics SM Warp Exception ... MMU Fault" (19:00 = 3080b), 32 s later an Xid 31. 3080b never
        wrote its STOP (py-spy: its close thread in _sync_streams -> synchronize), "END2 KEPT card=3080a ... dead=[2]", "BACK(episode end) of
        card 2 incomplete: done 0 of 5259" after 90 s, the server gone; the Xid lines then locked the PF2b smoke of the next boot for 30 min
        (Z1C54: "PF2B pre rc=7", "RUNNER ON switch=1 active=0"). The aborts before (Z1C45, Z1C36) hung on a card whose
        round thread did not ack the table, so nothing was written under it.
        A wait on words of the END2 page only (no bell: the page's rank bell has ONE consumer, the side job J); typically the stage's drain
        and fence (3080a there: "drain_ms=121.9 fence_ms=6.7"). No STOP within the fence: named, the put-back goes on as before."""
        if getattr(self, "_stops_awaited", False) or not (self.end2 and self.went):
            return
        if self.end_code not in (OR.END_ABORT, OR.END_CANCEL):
            return                       # an end at a pass boundary: the stage threads stand in their next take, nothing computes
        self._stops_awaited = True
        page, ranks, epi = E2.page(), self._stage_ranks(), int(self.episode)
        if page is None or not ranks:
            return
        if not self.end_sent:
            logger.error("%s episode=%d: the put-back (%s) comes although the abort's END could not be sent -- the stage cards %s were not told "
                         "(formhp-pf2b-backstop-1124)", MARK, epi, why or "-", ranks)
            return
        t0 = time.perf_counter()
        _wait_until(lambda: page.quorum(ranks, epi).wake(), end_fence_s())
        q = page.quorum(ranks, epi)
        ms = (time.perf_counter() - t0) * 1e3
        self.back_wait_ms = ms
        (logger.info if q.ok else logger.error)(
            "%s episode=%d: the put-back (%s) waited %.0f ms for the STOP of the stage cards %s after the abort inside a pass: %s "
            "(nothing of a card's rows or tables moves while its stage may compute on them; formhp-pf2b-backstop-1124)", MARK, epi, why or "-", ms,
            ranks, "every card stopped" if q.ok else f"missing={q.missing} dead={q.dead} failed={q.failed} order={q.order} -- the put-back goes on")

    def _release(self) -> None:
        """Everything of the attempt back. An END the peers need (they hold a region / a built stage) goes out FIRST: while the channel is busy
        nothing is released (``close_pending``; HostPassExecutor.tick retries at every event) -- a region is never freed nor a lease / booking /
        swap returned before every peer was told."""
        # formhp-pf2b-backstop-1124 (141b): after an abort INSIDE a pass the order is END -> the host's own phase 1 (side job J: its receiver chains
        # land and write their credits, its waits are released, STOP[0]) -> the stage cards' STOP -> the put-back. (141) asked for the cards'
        # STOP in front of the host's own phase 1: Z1C56 (e53b5541c6) "the put-back (episode end) waited 10000 ms for the STOP of
        # the stage cards [1, 2] ... missing=[1, 2]" -- 3080b's stage threads had ended and its STOP came, the moment
        # the host went on (without the wait, Z1C54: at once). A card's STOP needs what the host's phase 1 frees.
        late_back = self._abort_inside_pass() and bool(getattr(self.swap, "out", False))
        if getattr(self.swap, "out", False) and not late_back:
            # formhp-pf2b-layerbound-1121: the episode's rows go back FIRST and NOW (no stage pass runs any more; the next forward may be a decode round that never passes
            # this executor). A row that cannot be restored stays listed: formhp_pf2b_lbswap.ensure_back raises before the next forward of today's path.
            try:
                self.swap.back("episode end" if self.went else "refused")
            except Exception as exc:  # noqa: BLE001
                logger.error("%s episode=%d layer-bound put-back failed: %s: %s", MARK, self.episode, type(exc).__name__, str(exc)[:400])
        if self._end_owed():
            self._send_end(self.end_due if self.end_due is not None else (OR.END_BREAK if self.went else OR.END_CANCEL))
            if not self.end_sent:
                self.close_pending = True
                return
        if self.end2 and self.end_sent:
            # formhp-pf2b-end2-1109 A12.4: phase 1 STOP is the END itself -- the rest (fence, unmap, STOP word, the quorum, the free) is the side
            # job J; the leases and the booking go back only at C3 (:meth:`_release_returns`), after every region was freed PHYSICALLY (O4)
            self._late_back = late_back           # (141b) _release_sent leaves the swap's end (it puts the rows back) to the lines below
            try:
                self._release_sent()
            finally:
                self._late_back = False
            if late_back and getattr(self.swap, "out", False):
                try:
                    self.swap.back("episode end")          # asks before_back first: the bounded wait for the stage cards' STOP
                except Exception as exc:  # noqa: BLE001
                    logger.error("%s episode=%d layer-bound put-back failed: %s: %s", MARK, self.episode, type(exc).__name__, str(exc)[:400])
                if self.swap_end_due and not self._dense_peer_src():
                    self._swap_end()
            return
        self.close_pending = False
        if self.owner is not None:
            # review-pf2b-epreg-1109 B1: the owner service waits on words of the host's region -- stopped BEFORE the region goes
            stop = getattr(self.owner, "stop", None)
            if stop is not None:
                stop()
            self.owner = None
        self._release_regions()
        self._swap_end()
        if self.booking is not None:
            # an episode the gate already ended returned its booking there (gate.episode_end -> book.end); every other end -- a refusal, a
            # break, an abort while the episode's rest runs today's path -- returns it HERE at once and unhooks it from the gate's handle
            gate_has = getattr(self.ep, "booking", None) is self.booking
            # pf2b_deferred: the gate ended the episode while this attempt's END could not go out -- the gate left the booking to us
            if not (gate_has and getattr(self.ep, "ended", False) and not getattr(self.ep, "pf2b_deferred", False)):
                from flliper.srt import formhp_pf2b_book as _pb

                _pb.end(self.booking, haus_get=self.env.haus_get, cascade=self.env.cascade)
                if gate_has:
                    self.ep.booking = None
            self.booking = None

    def _release_sent(self) -> None:
        """C1 entry (the scheduler thread, once, no wait): the owner service, the host's region + mappings and the late region job go to the side
        job J; the place swap ends (as today); the cascade lock (lendack "pf2b") goes NOW with the record (:func:`formhp_pf2b_book.end` part "hold").
        Leases, extra and accounts stay until C3."""
        if self.close_phase in ("C1", "C2", "C3", "C3K", "done"):
            return
        self.close_pending = True
        self.close_phase = "C1"
        owner, self.owner = self.owner, None
        own, maps, self.own, self.maps = self.own, dict(self.maps), None, {}
        late, self.region_fut = self.region_fut, None
        # review P2: the wire's RECEIVER chains and SENDER streams are drained by J before the fence (a receiver's chain lands arrivals and writes its
        # CREDIT into the sender's region over BAR1) -- snapshotted BEFORE the wire is dropped
        wire_chains, wire_streams = [], []
        for obj in list((getattr(self.wire, "cache", None) or {}).values()):
            if getattr(obj, "chain", None) is not None:
                wire_chains.append(obj.chain)
            elif getattr(obj, "stream", None) is not None:
                wire_streams.append(obj.stream)
        self.windows, self.wire, self.end_fence, self.host_open_due = None, None, None, None
        self.grant_ranks = self._grant_ranks()
        if self.booking is not None:
            # unconditional: under END2 ``episode_ended`` answers "release pending", so the gate never ends the booking itself (it sets
            # ``pf2b_deferred``) -- the lock leaves with the record, the rest at C3
            from flliper.srt import formhp_pf2b_book as _pb

            _pb.end(self.booking, haus_get=self.env.haus_get, cascade=self.env.cascade, part="hold")
        if getattr(self, "_late_back", False):
            # (141b) an abort inside a pass: the swap's end would put the rows back NOW -- it waits until the side job below is on its way and the
            # stage cards wrote their STOP (:meth:`_release`)
            self.swap_end_due = True
            self._guard_swap()
        elif self._dense_peer_src():
            # formhp-pfgap-1110: the 5090's dense pages are released and the stage cards still hold the bytes: the swap's end (which overwrites the arena tails) waits for
            # C3, where the reload reads them card to card -- BEFORE the teardown
            self.swap_end_due = True
            self._guard_swap()      # pf5l3d-1113 (review 3, B2-b): the hold is gone at C1, the swap stays ACTIVE until C3 -- the cascade plans nothing beside it (its tails hold the dense bytes the reload reads)
        else:
            self._swap_end()
        cfg = self.env.boot() if self.env.boot is not None else None
        drv = cfg.driver() if cfg is not None and hasattr(cfg, "driver") else None
        snap = {"own": own, "maps": maps, "owner": owner, "late": late, "v100_fut": self.v100w.get("fut"), "drv": drv,
                "device": getattr(cfg, "device", None), "ev_own": self.ev_own, "posted": self.ev_own_posted, "release_evs": list(self.release_evs),
                "wire_chains": wire_chains, "wire_streams": wire_streams, "fenced_ok": False, "epi": self.episode,
                "why": self.reason, "abort": self.end_code in (OR.END_ABORT, OR.END_CANCEL), "grants": list(self.grant_ranks)}
        E2.begin(int(self.episode))      # I-1: this rank has a phase 1 of the episode open until its verdict
        _side_pool().submit(self._end2_job, snap)

    def _gate_ended_it(self) -> bool:
        """An episode the gate already ended returned its booking there (gate.episode_end -> book.end) -- the A11 rule of :meth:`_release`:
        every other end (a refusal, a break, an abort, a deferred END) returns it HERE."""
        gate_has = getattr(self.ep, "booking", None) is self.booking
        return bool(gate_has and getattr(self.ep, "ended", False) and not getattr(self.ep, "pf2b_deferred", False))

    def _end2_job(self, snap: Dict[str, Any]) -> None:
        """J (the side thread ``pf2b-v100w``; never the scheduler or the round thread): C1 STOP, C2 FREE (A12.4), then the scheduler thread is woken
        for C3. Every wait here is a wait on an EVENT; the one WARN after FLLIPER_FORMHP_PF2B_END_FENCE_S is a one-shot, not a period."""
        epi = int(snap["epi"])
        try:
            self._end2_stop(snap)
        except BaseException as exc:  # noqa: BLE001
            if snap.get("fenced_ok"):
                logger.error("%s episode=%d host unmap failed after the fence: %s: %s -- STOP written", E2.MARK, epi, type(exc).__name__, exc)
                E2.note_stop(epi)
            else:
                # review P7 / M3 / end2-v3: the drain / fence did not complete -- NO STOP word; FAILED for THIS episode on the END2 page only; nothing is
                # unmapped or freed (the work is not proven finished: an unmap under running work is an MMU fault that kills the decode context);
                # the region and the mappings are held with strong references for the rest of the boot
                logger.error("%s episode=%d host STOP step failed BEFORE the fence completed: %s: %s -- STOP WITHHELD (FAILED), the host region is KEPT "
                             "and never reused; decode goes on", E2.MARK, epi, type(exc).__name__, exc)
                own = snap.get("own")
                _RETIRED.append({"episode": epi, "rank": HOST_RANK, "own": own, "maps": dict(snap.get("maps") or {}),
                                 "events": ([(snap["ev_own"], bool(snap.get("posted")))] if snap.get("ev_own") is not None else [])
                                 + [(x, True) for x in (snap.get("release_evs") or ())],
                                 "unrecorded": snap.get("ev_own") is None and own is not None})
                E2.note_failed(epi, f"drain / fence failed: {type(exc).__name__}", kept="kept" if own is not None else "freed")
                self.failed_ranks, self.kept_ranks = [HOST_RANK], ([HOST_RANK] if own is not None else [])
                self.kept_region_obj = own
                self.close_phase = "C2"
                try:
                    self._end2_owners(snap, time.perf_counter())      # the 3080s KEEP theirs too (this writer FAILED): wait for their answers
                except BaseException as exc2:  # noqa: BLE001
                    logger.error("%s episode=%d owners' answers: %s: %s", E2.MARK, epi, type(exc2).__name__, exc2)
                if self.close_phase not in ("C3K",):
                    self.close_phase = "C3F"
                self._scan_failed(epi)
                self._wake_scheduler()
                return
        try:
            self._end2_free(snap)
        except BaseException as exc:  # noqa: BLE001 -- nothing is freed on an error: the region stays (safe)
            logger.error("%s episode=%d host FREE step failed: %s: %s -- the regions are kept", E2.MARK, epi, type(exc).__name__, exc)
            self.close_kept, self.close_phase = True, "C3K"
        finally:
            try:
                self._scan_failed(epi)
            except Exception:  # noqa: BLE001 -- an instrument of the count; never blocks the return
                pass
            self._wake_scheduler()

    @staticmethod
    def _wake_scheduler() -> None:
        try:
            from flliper.srt.layers.moe import formhp_cascade_wake as _cw

            _cw.notify("pf2b")      # the scheduler thread's next record site returns the leases (C3) / names the kept regions (C3K)
        except Exception:  # noqa: BLE001
            pass

    def _end2_stop(self, snap: Dict[str, Any]) -> None:
        """C1: the host's own work done (``ev_own`` + one event per owner chain + the v100 weight job), a fence behind every mapping of a 3080
        region, the unmap, then STOP[0] and the bells."""
        from flliper.srt import formhp_pf2b_epreg as _epr

        t0 = time.perf_counter()
        epi, owner, own, maps, drv = int(snap["epi"]), snap["owner"], snap["own"], snap["maps"], snap["drv"]
        stop = getattr(owner, "stop", None)
        if stop is not None:       # the owner service waits on words of the host's region: stopped BEFORE the region goes
            stop()
        chains = list((getattr(owner, "chains", None) or {}).values())
        if snap["abort"]:
            for ch in chains:
                try:
                    ch.release_pending(timeout_s=0)     # timeout 0: the release is queued, never waited for (devorder polls only for > 0)
                except Exception:  # noqa: BLE001
                    pass
        _wait_ev(snap["ev_own"], snap["posted"])
        for ch in chains + list(snap.get("wire_chains") or ()):
            ev = _chain_event(ch)
            if ev is not None:
                ev.synchronize()
        for st in snap.get("wire_streams") or ():
            ev = _stream_event(st)
            if ev is not None:
                ev.synchronize()
        for rev in snap.get("release_evs") or ():      # R1: the arrival-word writes landed before the fence behind them
            try:
                rev.synchronize()
            except Exception as _gone:  # noqa: BLE001
                from flliper.srt.formhp_swallowed import note_poison

                note_poison("formhp_pf2b_exec, the hand-back's end", _gone)
        fut = snap["v100_fut"]
        if fut is not None:
            try:
                fut.result()
            except Exception:  # noqa: BLE001 -- a failed weight job already ended the attempt by name
                pass
        late = snap["late"]
        if late is not None:        # a map job whose result nobody took: its mappings are undone before the STOP word (it ran ahead of this job)
            try:
                res = late.result()
                if isinstance(res, tuple) and len(res) == 3:
                    maps = {**maps, **{1000 + int(k): v for k, v in dict(res[1]).items()}}
                elif hasattr(res, "close"):
                    res.close()
            except Exception:  # noqa: BLE001
                pass
        drain_ms = (time.perf_counter() - t0) * 1e3
        t_f = time.perf_counter()
        fenced, errs = 0, []
        if maps and drv is not None:
            evs = [_epr.fence(drv, m, snap["device"]) for _r, m in sorted(maps.items())]
            for ev in evs:
                if ev is not None:
                    ev.synchronize()
                    fenced += 1
            fence_ms = (time.perf_counter() - t_f) * 1e3
            snap["fenced_ok"] = True
            errs = _epr.unmap_all(drv, maps)
        else:
            fence_ms = 0.0
            snap["fenced_ok"] = True
            if maps:
                logger.warning("%s episode=%d: no region driver -- the host's mappings are NOT undone", MARK, epi)
        E2.note_stop(epi)
        page = E2.page()
        self.end2_ms["c1"] = (time.perf_counter() - t0) * 1e3
        logger.info("%s STOP card=%s rank=%d episode=%d why=%s drain_ms=%.1f fence_ms=%.1f fenced=%d unmapped=%d stuck=0 stop=ok posts=%d%s",
                    E2.MARK, HOST, HOST_RANK, epi, snap["why"], drain_ms, fence_ms, fenced, len(maps) - len(errs),
                    0 if page is None else page.posts, f" unmap_errors={len(errs)} first={errs[0]}" if errs else "")

    def _scan_failed(self, epi: int) -> None:
        """The host's ONE count (end2-v3 §3): at the end of every C2 path J reads the verdict word of EVERY rank -- not only the host region's writers, a
        V100 that wrote only into 3080 regions is seen here too -- and counts each ``fa == epi`` once per (card, episode); ``fa > epi`` is an ORDER defect
        (named, not counted)."""
        page = E2.page()
        if page is None:
            return
        for r in range(page.world):
            st, fa = page.verdict(r)
            if fa == int(epi):
                note_error(r, epi)
                vf, vb = getattr(self, "v100_failed", None), getattr(self, "v100_booked", None) or {}
                if vf is not None and card_of_rank(r) in V100_CARDS and int(r) in vb and int(r) not in vf:
                    vf.append(int(r))      # KEPT of the V100 stage: the scheduler thread books it at C3 (_keep_v100)
            elif fa > int(epi):
                logger.error("%s END2-ORDER rank=%d episode=%d failed_ep=%d: a FAILED newer than this episode is on the page (unreachable under B2: a "
                             "defect to report)", E2.MARK, r, int(epi), fa)

    def _end2_free(self, snap: Dict[str, Any]) -> None:
        """C2: the quorum of every writer of the host's region (FAILED before STOP), the free, then every TP owner with a grant: FREED or KEPT. A writer
        that FAILED (or an ORDER defect): the host region stays held, C3F; a dead writer: held, C3K."""
        from flliper.srt import formhp_pf2b_epreg as _epr

        self.close_phase = "C2"
        epi, own, page = int(snap["epi"]), snap["own"], E2.page()
        writers = sorted(own.offsets) if own is not None else []
        t_q = time.perf_counter()

        def quorum_pred() -> bool:
            return page.quorum(writers, epi).wake()

        def warn_q() -> None:
            logger.warning("%s WAIT card=%s rank=%d episode=%d missing=%s after_s=%g", E2.MARK, HOST, HOST_RANK, epi, page.quorum(writers, epi).missing,
                           end_fence_s())

        mode, wakes = _end2_wait(quorum_pred, warn_q)
        self.wait_mode = mode
        self.end2_ms["wakes"] += wakes
        q = page.quorum(writers, epi)
        self.end2_ms["quorum"] = (time.perf_counter() - t_q) * 1e3
        mib = (own.nbytes / float(1 << 20)) if own is not None else 0.0
        if not q.ok:
            page.set_kept(HOST_RANK, epi)
            if own is not None:
                _RETIRED.append({"episode": epi, "rank": HOST_RANK, "own": own, "maps": {}, "events": []})
            if q.dead and not q.failed:
                self.close_kept, self.kept_dead, self.close_phase = True, list(q.dead), "C3K"
                logger.error("%s KEPT card=%s rank=%d episode=%d dead=%s mib=%.1f -- the host region is NOT freed (a writer died; its context may "
                             "still have DMA into it), the leases stay booked; PF2b is off from here, every later episode is refused", E2.MARK, HOST,
                             HOST_RANK, epi, q.dead, mib)
                return
            # end2-v3: a writer FAILED its own drain / fence (or an ORDER defect) -- not a death: the host region stays held (ONE named item in the
            # Hauptverteiler, never reused), the rest of the episode's leases go back at C3F, the next episode leases afresh
            self.failed_ranks, self.kept_ranks = list(q.failed), [HOST_RANK]
            self.kept_region_obj = own
            logger.error("%s KEPT card=%s rank=%d episode=%d failed=%s order=%s mib=%.1f -- the host region is NOT freed (a writer's drain / fence "
                         "failed), it stays held, never reused; the other leases go back, the next episode leases afresh", E2.MARK, HOST, HOST_RANK,
                         epi, q.failed, q.order, mib)
            self._end2_owners(snap, t_q)          # the other owners keep theirs too (the failed rank is no proven writer for them): wait for their answers
            if self.close_phase != "C3K":
                self.close_phase = "C3F"
            return
        ms, errs = _epr.free_own(own)
        self.end2_ms["free"] = ms
        page.set_freed(HOST_RANK, epi)
        logger.info("%s FREE card=%s rank=%d episode=%d writers=%s quorum_ms=%.1f wakes=%d mib=%.1f%s", E2.MARK, HOST, HOST_RANK, epi, writers,
                    self.end2_ms["quorum"], int(wakes), mib, f" release_errors={len(errs)} first={errs[0]}" if errs else "")
        self._end2_owners(snap, t_q)

    def _end2_owners(self, snap: Dict[str, Any], t_q: float) -> None:
        """C2, second half: every TP owner with a grant answers (FAILED / KEPT / FREED) or is dead. Classification with the precedence of HOLDING
        over FREED (``owner_kept``): a rank that FAILED or kept -> C3F (its region held, the rest returns); a real death -> C3K."""
        epi, page = int(snap["epi"]), E2.page()
        grants = list(snap["grants"])

        def owners_pred() -> bool:
            return all(page.answered(r, epi) for r in grants)

        def warn_o() -> None:
            logger.warning("%s WAIT card=%s rank=%d episode=%d missing=%s after_s=%g (owners' answers)", E2.MARK, HOST, HOST_RANK, epi,
                           [r for r in grants if not page.answered(r, epi)], end_fence_s())

        if grants:
            _end2_wait(owners_pred, warn_o)
        kept = [r for r in grants if page.owner_kept(r, epi)]
        real = [r for r in grants if not page.owner_kept(r, epi) and page.freed(r) < epi]
        self.end2_ms["c2"] = (time.perf_counter() - t_q) * 1e3
        if real:
            self.close_kept, self.kept_dead, self.close_phase = True, real, "C3K"
            logger.error("%s KEPT episode=%d: TP owner(s) %s are dead -- the leases stay booked; PF2b is off from here", E2.MARK, epi, real)
            return
        if kept:
            self.failed_ranks += [r for r in kept if page.verdict(r)[1] >= epi and r not in self.failed_ranks]
            self.kept_ranks += [r for r in kept if r not in self.kept_ranks]
            logger.error("%s KEPT episode=%d: TP owner(s) %s hold their region after a FAILED drain / fence -- held, never reused; the other leases go "
                         "back, the next episode leases afresh", E2.MARK, epi, kept)
            self.close_phase = "C3F"
            return
        if self.close_phase != "C3F":
            self.close_done = True
            self.close_phase = "C3"

    def _guard_swap(self) -> Optional["_EndingSwap"]:
        """pf5l3d-1113: the guard of this episode's place swap (created, listed and attached to the cascade once; None when there is no swap or it is idle). Called at C1 of the dense-free path (the swap stays
        ACTIVE until C3 while the hold is gone -- review 3, B2-b) and at the swap's end."""
        sw = self.swap
        if sw is None or getattr(sw, "state", "idle") == "idle":
            return None
        for g in _ENDING_SWAPS:
            if g.swap is sw:
                return g
        g = _EndingSwap(sw, self.env.cascade, self.episode)
        _ENDING_SWAPS.append(g)
        if g.driver is not None:
            try:
                g.driver._pf2b_swap = g
            except Exception:  # noqa: BLE001 -- a driver that takes no attribute: the guard is stepped at tick("ack")
                g.driver = None
        return g

    def _swap_end(self) -> None:
        """The place swap's END, sent once (a second ``request_end`` of an ending swap would turn it into an abort). With a cascade driver the END is STEPPED by the cascade through the guard
        (``_advance``, only while no job is in flight); without one (tests, an emergency path) it gets its one step here as before."""
        self.swap_end_due = False
        if self.swap is None or self.swap_ended:
            return
        self.swap_ended = True
        try:
            self.swap.request_end()
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s episode=%d swap end: %r", MARK, self.episode, exc)
        g = self._guard_swap()
        if g is None or g.driver is None:
            try:
                self.swap.step()
            except Exception as exc:  # noqa: BLE001
                logger.warning("%s episode=%d swap end: %r", MARK, self.episode, exc)
            g = self._guard_swap()
        if g is not None:
            g.end_requested = True

    def _dense_peer_src(self) -> Dict[str, Any]:
        """formhp-pfgap-1110: {key: fn(tensor)} of the dense weights the stage cards still hold for the reload (empty: nothing released, the swap not active or already
        ended, or no card-to-card reader -- the host mirror is the source then)."""
        df = self.env.dense_free
        if df is None or getattr(df, "resident", True) or self.swap is None or self.swap_ended:
            return {}
        fn = getattr(self.swap, "dense_peer_src", None)
        try:
            return dict(fn()) if callable(fn) else {}
        except Exception as exc:  # noqa: BLE001 -- the emergency path
            logger.warning("%s episode=%d dense peer source not available: %s: %s", MARK, self.episode, type(exc).__name__, str(exc)[:120])
            return {}

    def _v100_yield_home_kick(self) -> None:
        """formhp-pf2b-v100yield-1126 (246): the episode's regions are free (C3) -- the RETURN of every V100 tail whose residents yielded goes out NOW; the swap's
        end (``LayerSwap._idle``) and the guard of today's path wait for its ack. Never raises (the way home is stepped again there)."""
        if not getattr(self.swap, "v100_yielded", False):
            return
        try:
            fn = getattr(self.env.cascade, "peer_room_yield_step", None)
            if callable(fn):
                fn(True, f"pf2b episode {self.episode} end")
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s episode=%d the V100 residents' RETURN was not sent at C3 (%s: %s): the swap's end sends it", MARK, self.episode,
                           type(exc).__name__, str(exc)[:160])

    def _v100_home_early(self) -> None:
        """formhp-pf2b-v100home-early-1126 (252): the put-back's side step (formhp_pf2b_lbswap.LayerSwap.back: in front of its ring fill and at the fill's
        pumps). Once every V100 stage rank proved its STOP of this episode (END2 page: the stage is torn down, its memory is the tail's again) the RETURN of
        the yielded tails goes out -- ONE record for all of them (formhp_peer_rows.host_send_many) -- and its acks are read: the residents come home WHILE
        the 3080s' rows are put back. Never waits, never raises; without the proof nothing is sent here (C3 and the swap's end send it, as (246)).

        Z1D49 (ba4ea04dd3), episode 3 (72k, five cards, an attention layer on each V100): "HOST sent END episode=3", "END2 STOP
        card=v100a ... teardown 1267" :47, "card=v100b ... teardown 1566" :48, "SWITCH back episode=3 ... back_ms=3529.0" until :50 -- and only THEN
        "ACK-LAT record 1476 3: ... seat2=2873.2" (tier 4's RETURN, sent at :50), then tier 5's: "YIELD HOME: 922 resident(s) ... in 2881.5 ms" until
        :57. 11 s from the episode's end to the residents' return, 34.0 s the request (today's path in the same boot: 21.4 s)."""
        if not getattr(self.swap, "v100_yielded", False) or not v100_home_early_on():
            return
        try:
            if not getattr(self, "_v100_stops_seen", False):
                if not (self.end2 and self.end_sent):
                    return                       # the stage cards were not told yet: their stages stand
                ranks = sorted(int(r) for r in (getattr(self, "_writers_v100", None) or {})) or self._stage_ranks()
                page = E2.page()
                if page is None or not ranks or not page.quorum(ranks, int(self.episode)).ok:
                    return
                self._v100_stops_seen = True
                V100_HOME_EARLY_STATS["early"] += 1
            fn = getattr(self.env.cascade, "peer_room_yield_step", None)
            if callable(fn):
                fn(True, f"pf2b episode {self.episode} end (beside the put-back)")
        except Exception as exc:  # noqa: BLE001 -- the swap's end and C3 step the way home again
            if not getattr(self, "_v100_early_warned", False):
                self._v100_early_warned = True
                logger.warning("%s episode=%d the V100 residents' early way home raised %s: %s (named once; C3 and the swap's end send the RETURN)", MARK,
                               self.episode, type(exc).__name__, str(exc)[:160])

    def _release_returns(self) -> None:
        """C3 (the scheduler thread, at the first record site after the side job woke it): every region is freed physically -- the leases go back,
        the extra drops, the accounts return (:func:`formhp_pf2b_book.end` part "haus"), the LEASE line and the effect."""
        if self.close_phase not in ("C3", "C3F"):
            return
        t0 = time.perf_counter()
        self._v100_yield_home_kick()     # (246) the V100 cards read their residents' form copies WHILE the host puts its own rows back below
        self._dense_back()      # formhp-densefree-1110: before the leases / the account go back, nobody else can have taken the room
        if self.swap_end_due:
            self._swap_end()    # formhp-pfgap-1110: only now -- the reload above read the stage cards' copies
        lender, log = self.lender, self.lease_log
        self.lender = None
        keep = {int(r): f"episode {self.episode}: the rank's drain / fence failed (STOP withheld)" for r in self.kept_ranks} if self.close_phase == "C3F" else {}
        if lender is not None:
            objs = {HOST_RANK: self.kept_region_obj} if self.kept_region_obj is not None else {}
            for c, ms in lender.give_back(f"episode {self.episode}: {self.reason}", keep=keep, objs=objs).items():
                if log is not None:
                    log.note(c, "give_back", ms)
        self._keep_v100()
        release_kept_late(self.episode)      # (451) regions kept for EARLIER failed episodes: every rank proved itself clean since?
        if self.booking is not None:
            from flliper.srt import formhp_pf2b_book as _pb

            gate_has = getattr(self.ep, "booking", None) is self.booking
            if not self._gate_ended_it():
                _pb.end(self.booking, haus_get=self.env.haus_get, cascade=self.env.cascade, part="haus")
                if gate_has:
                    self.ep.booking = None
            self.booking = None
            self._konto_after_end()
        c3_ms = (time.perf_counter() - t0) * 1e3
        if log is not None:
            from flliper.srt import formhp_pf2b_lease as _ls

            log.note(HOST_RANK, "release", float(self.end2_ms["free"]))
            logger.info("%s end2=1 c1_ms=%.1f c2_ms=%.1f c3_ms=%.1f resend=%s resend_ms=%.1f wait=%s uncovered=%d released=%d", log.line(self.reason),
                        self.end2_ms["c1"], self.end2_ms["c2"], c3_ms, self.resend, self.resend_ms, self.wait_mode, self.uncovered, self.release_n)
            _ls.effect(log)
        self.close_pending = False
        self.close_phase = "done"
        _fe_end2(self)

    def _keep_v100(self) -> None:
        """formhp-pf2b-qsarunner-1109 (END2 V3, V100 side): a V100 whose END2 verdict was FAILED keeps its stage (buffers, graphs, pools: the V100's
        ``KEPT household`` line, its MiB carried in every later ``stage_mib``). The host books that share as ONE named item ``pf2b_kept`` of the V100's
        account at the Hauptverteiler (``keep_region``, releasable) -- the share this episode's ask held on that card -- so the account shows it and no
        later pass is planned into it. It is NOT reused; it is released at the V100's ERROR-RESET (:func:`_release_kept_v100`, the ARM ack of a
        later episode), when the stage word of the V100 carries it. Scheduler thread (an event); never raises."""
        ranks, self.v100_failed = list(self.v100_failed), []
        if not ranks:
            return
        try:
            from flliper.srt import formhp_vram_haus as _vh

            for r in sorted(ranks):
                mib = float(self.v100_booked.get(int(r), 0.0))
                if int(r) in self.kept_ranks and self.layout is not None:
                    # S5a: the V100 is a region owner -- its KEPT region (the layout's bytes) is already the named item ``pf2b_kept`` through the lender's
                    # give_back (keep_region); only the stage's REST is booked here, so no byte is counted twice
                    mib -= min(mib, float(self.layout.mib(int(r))))
                if mib <= 0.0:
                    continue
                why = f"episode {self.episode}: the V100 stage's drain / fence failed (STOP withheld; its KEPT household line)"
                _vh.BOSS.keep_region(self.episode, int(r), mib, why, None, releasable=True)
                logger.error("%s episode=%d card=%s rank=%d: V100 stage KEPT -- %.0f MiB booked as the named item %s on its account, not reused, released "
                             "at its ERROR-RESET (the ARM ack of a later episode)", E2.MARK, self.episode, card_of_rank(r), int(r), mib, _vh.PF2B_KEPT)
        except Exception as exc:  # noqa: BLE001 -- named; the V100's own stage_mib word still carries its kept MiB
            logger.warning("%s episode=%d V100 KEPT not booked: %s: %s", E2.MARK, self.episode, type(exc).__name__, str(exc)[:160])

    def _release_regions(self) -> None:
        """The END went out (or no peer was ever told): the leases go back now (an event of this thread: the household decides here, never on a
        side thread), the host's own region and its mappings are freed on the side thread right after; one FORMHP-PF2B-LEASE line."""
        own, maps, lender, log = self.own, dict(self.maps), self.lender, self.lease_log
        self.own, self.maps, self.lender = None, {}, None
        fence, self.end_fence, self.host_open_due = self.end_fence, None, None
        self.windows, self.wire = None, None    # nothing of this attempt views the regions any more
        fut, self.region_fut = self.region_fut, None
        if fut is not None:   # an open / map job whose result nobody took: closed now, or when it lands (its done callback)
            env, epi = self.env, self.episode
            if fut.done():
                _close_late(fut, env, epi)
            else:
                fut.add_done_callback(lambda f: _close_late(f, env, epi))
        if lender is not None:
            from flliper.srt import formhp_pf2b_lease as _ls

            for c, ms in lender.give_back(f"episode {self.episode}: {self.reason}").items():
                if log is not None:
                    log.note(c, "give_back", ms)
            if own is None and not maps and log is not None:
                logger.info("%s", log.line(self.reason))
                _ls.effect(log)
        if own is None and not maps:
            return
        cfg = self.env.boot() if self.env.boot is not None else None
        drv = cfg.driver() if cfg is not None and hasattr(cfg, "driver") else None
        why = self.reason
        if drv is None:
            logger.warning("%s episode=%d: no region driver -- the host region / mappings are NOT freed", MARK, self.episode)
            return
        # review-pf2b-epreg-1109 B1: the host's OWN queued work on the region (this thread's current stream: the stage pass, the zeroing) must
        # be done before the free -- an event recorded here (a launch, no wait), queried by the side thread
        own_ev = _stream_mark(own)
        epi, deadline = self.episode, end_fence_s()

        def free() -> None:
            from flliper.srt import formhp_pf2b_epreg as _epr
            from flliper.srt import formhp_pf2b_lease as _ls

            t0 = time.perf_counter()
            if own_ev is not None and not _wait_until(own_ev.query, deadline):
                # a host kernel still reads / waits on the region (an aborted pass's flag wait): freeing it would fault the 5090 -- kept, named
                logger.error("%s episode=%d: the host's stream still uses its region after %.0f s -- region of %d B NOT freed (kept until the "
                             "process ends; the lease is back)", MARK, epi, deadline, int(getattr(own, "nbytes", 0) or 0))
                return
            fwhy = ""
            if fence is not None and own is not None:
                ok, fwhy = fence(deadline)
                if not ok:
                    # the control channel's own deadline (10 s) has declared such a peer dead / stuck: freed anyway, named
                    logger.warning("%s episode=%d: END fence: %s -- the region is freed anyway", MARK, epi, fwhy)
            fence_ms = (time.perf_counter() - t0) * 1e3
            ms, errs = _epr.close_episode(drv, own, maps)
            if log is not None:
                log.note(HOST_RANK, "release", ms)
                logger.info("%s fence=%.1fms%s%s", log.line(why), fence_ms, f" fence_late={fwhy}" if fwhy else "",
                            f" release_errors={len(errs)} first={errs[0]}" if errs else "")
                _ls.effect(log)

        _side_pool().submit(free)

    # -- the step machine ---------------------------------------------------------------------------------------------------------------
    def advance(self, model_runner: Any, forward_batch: Any = None) -> bool:
        """One step as far as the events allow (never waits) -- EXCEPT behind a layer-bound placement (formhp-pf2b-layerbound-1121, ``_arm``: rows of the tier map carry
        the episode's experts): from there to READY no pass of today's path may run, so the remaining events (the zeros of the host's windows, the ARM's acks) are waited
        for HERE, bounded by the placement's deadline; past it the episode is refused and its rows are put back (``_release``) before the pass goes on. True = READY."""
        r = self._advance_events(model_runner, forward_batch)
        if hasattr(self.swap, "place") and not getattr(self.swap, "out", False) and (self.phase in _LB_SPIN_PHASES or self._region_opening()):
            # formhp-pf2b-layerbound-1121 (23): the acks and side-thread results between the LEND record and the placement (lendwait / mapwait / arm) are waited for
            # HERE for a moment instead of one forward each -- an episode of the device runs of 21.11. became READY ~22 s into a 35-s prefill (five forwards of
            # phases), so only a prompt above ~70k tokens ever reached a stage pass. The partner cards are told IDLE so that they apply the records at once.
            t_spin = time.monotonic() + LB_PHASE_SPIN_S
            if not getattr(self, "_lb_quieted", False):
                _lb_quiet(True)
                self._lb_quieted = True
            while ((self.phase in _LB_SPIN_PHASES or self._region_opening()) and not getattr(self.swap, "out", False)
                   and time.monotonic() < t_spin):
                time.sleep(0.0005)
                self._advance_events(model_runner, forward_batch)
            r = self.phase == "ready"
        if getattr(self.swap, "out", False) and self.phase not in ("ready", "ended"):
            from flliper.srt import formhp_pf2b_lbswap as _lbs

            t_end = time.monotonic() + _lbs.place_deadline_s()
            while self.phase not in ("ready", "ended"):
                if time.monotonic() > t_end:
                    self.refuse(f"layer-bound: phase {self.phase} not finished within {_lbs.place_deadline_s():.0f} s after the placement")
                    break
                time.sleep(0.0005)
                self._advance_events(model_runner, forward_batch)
            r = self.phase == "ready"
        if getattr(self, "_lb_quieted", False):
            self._lb_quieted = False
            _lb_quiet(False)       # BUSY again: the peers' next round is the stage pass (GO) or today's
        return r

    def _region_opening(self) -> bool:
        """formhp-pf2b-lendspin-1124 (122): the household granted the host's region at THIS forward's ask and the side thread is opening it -- the
        LEND's record can go out in this forward (the wait is the side thread's alloc + zero + export, not an event of a later forward).

        Z1C36 (and every episode of that boot): "PFPAUSE pass=113 ... extend_ms=3293.6" (today's pass; at its ask the region was
        granted and its opening queued), "pass=114 rows=2048 extend_ms=1060.8" (a forward of today's path that only waited for the next event),
        then the LEND ... READY in pass 115 -- "PREP phases ms: ... lendopen 4315 | lendwait 25 | ...". One forward of waiting per episode, and
        with (119) a one-block pass of today's path (2048 rows in 1.06 s) in front of every READY."""
        return (self.phase == "lendopen" and self.own is None and self.host_open_due is None and getattr(self, "region_fut", None) is not None)

    def _advance_events(self, model_runner: Any, forward_batch: Any = None) -> bool:
        ep, e = self.ep, self.env
        self.adv_events += 1
        for _ in range(8):
            ph = self.phase
            if ph in ("ready", "ended"):
                break
            if ph == "plan":
                if getattr(ep, "ended", False):
                    self.refuse("episode ended before its plan")
                    break
                if not getattr(ep, "ready", False):
                    if getattr(ep, "verdict", "planning") not in ("planning", "stages"):
                        self.refuse(f"planner verdict {ep.verdict}")
                    self.wait_note = (f"the gate's plan was not published at any of the {self.adv_events} host forward(s) this attempt saw "
                                      f"(verdict={getattr(ep, 'verdict', '?')}, plan {'set' if getattr(ep, 'plan', None) is not None else 'none'}, planning {getattr(ep, 'plan_ms', 0.0) or 0.0:.0f} ms)")
                    break
                try:   # pf5l3e-1113: a stages plan that needs the place swap is booked only after the room decision that books its rows (or after ROWS_LATE_WAIT_EVENTS forwards)
                    from flliper.srt import formhp_pf2b_gate as _gtw

                    _wait_rows = ((not _gtw.roundpath_noop_on()) or _gtw.rows_late_pending(ep)) and _gtw.rows_decision_open(ep) and self.rows_late_wait < ROWS_LATE_WAIT_EVENTS   # pf5l3m4: the swap's rows are booked BEFORE the swap starts (no going around by stream)
                except Exception:  # noqa: BLE001
                    _wait_rows = False
                if _wait_rows:
                    self.rows_late_wait += 1
                    self.wait_note = f"the stages plan is published; its rows booking waits for the next room decision ({self.rows_late_wait}/{ROWS_LATE_WAIT_EVENTS} forwards)"
                    break
                self.plan = ep.plan
                from flliper.srt import formhp_pf2b_book as _pbk

                _lim = _pbk.v100_age_limit_ms(getattr(ep, "plan_ms", 0.0))
                # formhp-pf2bfresh-1113: the booking is a planning event that books VRAM -- every V100 stage card is asked FRESH NOW (one ask sent, THIS ask's
                # answer awaited within the client's 20 ms deadline; the gate worker's reading is as old as the passes between the end of the planning and here: E4 7e0ea0eb40 episodes 3 / 4,
                # 21.5 s / 4.2 s). The age limit below is NOT raised -- it stays as the net. A failed fresh ask is named on its own line (peer, wait, why) and the card drops out like an old one.
                _was = _pbk.stale_v100_stage_cards(self.plan.stages, 0.0) if not getattr(ep, "v100_dropped", None) else {}
                _failed = {} if getattr(ep, "v100_dropped", None) else _pbk.fresh_v100_at_booking(self.plan.stages, episode=self.episode)
                _stale = _pbk.stale_v100_stage_cards(self.plan.stages, _lim)
                for _fc in _failed:
                    _stale.setdefault(_fc, _was.get(_fc, 0.0))     # the age of the reading that was dropped (it is gone from the household: the failed ask removed it)
                if _stale and not getattr(ep, "v100_dropped", None):
                    # vramask-1110: the planning event's V100 reading is too old: ONLY the V100 stage drops out (named) -- the episode swaps to the plan WITHOUT a V100 stage that the gate
                    # worker computed at the same event (O(1), nothing is planned here) and books the other stages; no such plan = today's path, named
                    from flliper.srt import formhp_pf2b_gate as _gt

                    if not _gt.use_plan_without_v100(ep, _stale, _lim, failed=_failed or None):
                        self.refuse(f"V100 fresh ask at the booking failed ({','.join(sorted(_failed))}) and no plan without a V100 stage" if _failed
                                    else f"V100 reading too old ({','.join(sorted(_stale))}) and no plan without a V100 stage")
                        break
                    self.plan = ep.plan
                why = self._qsa_check(forward_batch)     # R5: a planned V100 QSA layer that is no longer allowed -> today's path now, named
                if why:
                    self.refuse(why)
                    break
                try:   # formhp-pf2b-layerbound-1121: the cut of the layer-bound form (a setting -- the split can be changed later; a 3080 holds only so many layers layer-bound)
                    from flliper.srt import formhp_pf2b_lbpool as _lbp

                    if _lbp.on():
                        from flliper.srt import formhp_pf2b_lbswap as _lbs

                        _lw = lb_layout_why(model_runner)      # (34) before anything is booked or placed
                        if _lw:
                            self.refuse(f"layer-bound layout: {_lw}")
                            break
                        _np, _note = _lbs.recut(self.plan, requests=_cut_requests(forward_batch), without=_cut_without(ep),      # (206) (263)
                                                shape=_lbs.episode_shape(self.plan, model_runner, getattr(model_runner, "model", None),
                                                                         _cut_requests(forward_batch)))                              # (464) the fit
                        if _note:
                            self.plan = ep.plan = _np
                            logger.info("%s episode=%d CUT %s", _lbs.MARK, self.episode, _note)
                        if len([s for s in self.plan.stages if int(s.l1) > int(s.l0)]) > 1 and not getattr(self.plan, "_lb_stream_booked", False):
                            # the 5090's form-stream block is part of the episode's host need (booked with it, never an allocation the distributor does not know)
                            _need = dict(self.plan.need_mib)
                            _was = float(_need.get(HOST, 0.0))
                            _base, _why = lb_host_need(self.plan, _was)
                            _need[HOST] = _base + _lbs.host_stream_mib()
                            self.plan = ep.plan = dataclasses.replace(self.plan, need_mib=_need)
                            object.__setattr__(self.plan, "_lb_stream_booked", True)
                            logger.info("%s episode=%d BOOK the 5090's form-stream block: +%.0f MiB in the host need (now %.0f MiB)%s", _lbs.MARK, self.episode,
                                        _lbs.host_stream_mib(), _need[HOST], _why)
                            _lb_epbuf_begin(self)       # (70): the episode's RAM buffer is made in the background from here (before the reader: its bytes come off the warm budget)
                            _lb_direct_begin(self)      # (56): the 5090's own record reader; its layers' region is warmed while the episode is prepared
                except Exception as exc:  # noqa: BLE001 -- a cut that cannot be made is a named refusal
                    self.refuse(f"layer-bound cut: {type(exc).__name__}: {str(exc)}")
                    break
                _why_chain = v100_chain_refusal(self.plan)       # (259) before anything is booked or placed
                if _why_chain:
                    self.refuse(_why_chain)
                    break
                self.phase = "book"
            elif ph == "book":
                if self._book(model_runner, forward_batch) is False:
                    break
            elif ph == "swap":
                if not self._swap(model_runner):
                    self.wait_note = self.wait_note or self._swap_wait_note()
                    break
            elif ph == "lend":
                self._lend()
            elif ph == "lendopen":
                if not self._lendopen():
                    break
            elif ph == "lendwait":
                if not self._lendwait():
                    break
            elif ph == "mapwait":
                if not self._mapwait():
                    break
            elif ph == "arm":
                self._arm(model_runner, forward_batch)
            elif ph == "armwait":
                nk: List[Dict[str, int]] = []
                st = OR.host_state(e.control, self.arm_job, nk)
                if st == "pending":
                    break
                if st == "acked":
                    # formhp-pf2b-armlazy-1125 (208): the V100 seats are the control's LATE seats -- "acked" above never waited for them. The
                    # weights went out while a V100 still armed, and its ARM zeroed the lane behind them. Z1D08 (60af31b853):
                    # "HOST sent ARM episode=4", "card=v100a episode=4 ARMED" :38, "PF2B-V100W card=v100b episode=4 ... chunks=10" :38 (queued),
                    # "card=v100b episode=4 ARMED" :39, "BULK landing FAILED rank=4 episode=4 after 31813 ms: bulk: 313084 tile(s) never matched
                    # / wait status 1", "refused: ... phase v100w not finished within 90 s" -- and every episode after it. The same lines in
                    # Z1C96 (episodes 2, 3). An episode that ran clean had the ARM's answers in before the placement's second half ended
                    # ("arm 3014 | armwait 0"); after a refused one the placement is short.
                    st = OR.host_lazy_state(e.control, self.arm_job, int(getattr(self, "arm_seq", 0) or 0), nk)
                    if st == "pending":
                        t0 = getattr(self, "_arm_lazy_t0", None)
                        if t0 is None:
                            self._arm_lazy_t0 = t0 = time.monotonic()
                        if time.monotonic() - t0 > arm_answer_s():
                            self.refuse(f"ARM: a V100 seat did not answer the ARM within {arm_answer_s():.0f} s ({ARM_ANSWER_ENV})")
                        break
                    t0 = getattr(self, "_arm_lazy_t0", None)
                    if t0 is not None:
                        logger.info("%s episode=%d ARM-WAIT: the host waited %.0f ms more for the V100 seats' answer to the ARM (%s) -- their "
                                    "weights go out only now (formhp-pf2b-armlazy-1125)", MARK, self.episode, (time.monotonic() - t0) * 1e3, st)
                if st == "nacked":
                    self._arm_card_errors(nk)       # a V100's refusal of the ARM is a card error (once per card and episode) -- NOT a refusal for VRAM (NACK_VRAM)
                    _vn = self._vram_nack_text(nk)
                    self.refuse(_vn or self._qsa_nack(nk), degrade=self._stage_cards([card_of_rank(int(n.get("peer", -1))) for n in nk if int(n.get("expert", -1)) == 0x564D and int(n.get("peer", -1)) in OR.RANKS.values()]) if _vn else None)
                    break
                self._release_kept_v100()           # an ARM the V100s acked = their ERROR-RESET (if any) passed clean
                # C3: the V100s zeroed their windows at ARM -- their weights stream only now (a side thread + side stream), GO after they landed
                self.phase = "v100w" if list(getattr(self.swap, "v100_jobs", ()) or ()) else "go"
            elif ph == "v100w":
                if not self._v100w_step():
                    break
            elif ph == "go":
                if getattr(self.swap, "placed", False) and getattr(self, "lb_sender", None) is None:
                    try:
                        self.lb_sender = _lb_host_sender(self, model_runner)
                    except Exception as exc:  # noqa: BLE001 -- named: the episode ends, its rows go back (``_release``)
                        self.refuse(f"layer-bound host stage: {type(exc).__name__}: {str(exc)}")
                        break
                _t_go = time.monotonic()
                self._dense_release(model_runner)   # formhp-densefree-1110: every source byte of the dense move was read (swap ready, V100 jobs landed)
                _t_dense = time.monotonic()
                _wide_hold_verdict(self)                # (177) the held alias cells go to the driver; (179) beside a pinned hold the host calls stay one block
                _lb_stream_block(self)              # (52d) / (54): the 5090's stream block, AFTER the dense release freed the card's bytes, before the first block
                self.phase = "ready"
                self.passes = EpisodePasses(self.order.width, int(getattr(self.plan.stages[-1], "l1", 48)), episode=self.episode,
                                            max_reqs=self.order.max_reqs)
                logger.info("%s episode=%d READY stages=%s width=%d v100_weights_mib=%.0f v100_stream_ms=%.1f", MARK, self.episode,
                            stages_str(self.order), self.order.width, self.v100w["mib"], self.v100w["ms"])
                try:   # formhp-pf2b-hostroom-1122 (plan step 2): from here the chunk room asks the 5090's working memory by its block's measured need
                    from flliper.srt import formhp_pf2b_hostroom as _hr

                    _hr.note_channel_cells(getattr(getattr(self.env.control, "layout", None), "max_cells", 0))     # (272) what one GO of this boot carries
                    _hr.episode_ready(int(self.episode), int(self.order.width), getattr(self, "lb_sender", None) is not None)
                    _host_pool_fresh(self)
                    _lb_ring_take(self)        # (83) from here nothing lends until the episode's end: the ring is the 5090's layers'
                    try:   # (86) the real state of this READY, for the offline arithmetic (formhp_pf2b_snapshot)
                        from flliper.srt import formhp_pf2b_snapshot as _snap
                        from flliper.srt.layers.moe import formhp_cold_stream as _cs_s

                        _free, _tot = torch.cuda.mem_get_info(_device(model_runner)) if getattr(_device(model_runner), "type", "cpu") == "cuda" else (0, 0)
                        _snap.dump(int(self.episode), ring=_cs_s.FORM_SOURCE.get("store"),
                                   extra={"room_layout": _hr.room_layout_line(), "card_free_mib": int(_free) >> 20, "card_total_mib": int(_tot) >> 20,
                                          "stages": stages_str(self.order), "width": int(self.order.width), "hostroom": _hr.line_text()})
                    except Exception as exc:  # noqa: BLE001 -- an instrument
                        from flliper.srt.formhp_swallowed import note_poison

                        note_poison("formhp_pf2b_exec, snapshot at READY", exc)
                        logger.info("%s episode=%d no snapshot (%s: %s)", MARK, self.episode, type(exc).__name__, str(exc)[:100])
                    if getattr(self, "lb_sender", None) is not None:     # (57) an instrument: how the lent room lies above the rows at the READY
                        logger.info("%s episode=%d ROOM-LAYOUT at the READY: %s", _hr.MARK, int(self.episode), _hr.room_layout_line())
                    # formhp-pf2b-prepline-1124 (116): where the time before the first block went. Z1C30: the first stage pass's forward
                    # took "extend_ms=8790.9" for 14 400 rows of which the pass itself was 4665 ms -- 4.1 s between LEND and GO in which no pass runs
                    # (place_ms=2658, the dense release 259), the rest unnamed.
                    logger.info("%s episode=%d PREP phases ms: %s | at the go: dense release %.0f, to here (stream block, pool, ring take-over, "
                                "snapshot, layout) %.0f (a phase that waited for a forward carries today's pass that ran meanwhile; "
                                "formhp-pf2b-prepline-1124)", MARK, int(self.episode), self.phase_timeline(), (_t_dense - _t_go) * 1e3,
                                (time.monotonic() - _t_dense) * 1e3)
                except Exception as exc:  # noqa: BLE001 -- named: the episode runs with today's sizing
                    from flliper.srt.formhp_swallowed import note_poison

                    note_poison("formhp_pf2b_exec, host room at READY", exc)
                    logger.info("%s episode=%d host room by measured need not armed (%s: %s): today's sizing", MARK, self.episode, type(exc).__name__, str(exc)[:120])
        if self.phase not in ("ready", "ended") and not self.wait_note.startswith(f"phase {self.phase}"):
            self.wait_note = self.wait_note or f"phase {self.phase} was not finished at the last of {self.adv_events} host forward event(s)"
        return self.phase == "ready"

    def _net_rows(self, host_extra: float, model_runner: Any) -> Tuple[float, bool]:
        """pf5l3e-1113 (K: boot 6db857a49d episodes 4 / 5, "household refused 5344 MiB ... room=8382 ... min 5344 does not fit (covers 3628)"): the host extra is decided DRY as a new pass need on top of
        the pass room that is IN USE (formhp_pf2b_book.begin -> ``pass_start(dry=True)``: net sizing is off for a room in use, formhp_vram_haus.py ``net = ... a.state == STANDING``), and the ceiling
        (``room ceiling 12282``) leaves 3900 above that room. The rows the place swap needs are part of that extra -- and when a ROWS-BOOK booking has already MAPPED them (expert rows above the plan,
        measured out of the card's free) asking for them AGAIN counts the same bytes twice. So the extra is netted by the booked, mapped rows, capped by the rows the swap will really take
        (``swapbuild.planned_rows_mib``: the lower bound of its rows); while the map-up is still in flight the booking waits (bounded, ROWS_WAIT_EVENTS forwards). -> (the extra to ask, wait)."""
        rid = getattr(self.ep, "rows_episode", None)
        if rid is None or host_extra <= 0.0:
            return host_extra, False
        try:
            from flliper.srt import formhp_vram_haus as _vh

            st, _note = _vh.BOSS.pf2b_rows_state()
            if st == "pending" and _vh.BOSS.pf2b_rows_wanted(int(rid)):
                # pf5l3m4-1114 (PF5L3m3 boot 40bc0d7071 Z.16190-16260): the swap's rows are an episode posten at the Hauptverteiler -- it is served AT THIS EVENT first (the room's share the pass start gave back);
                # booked (mapped / map-up in flight) -> the branches below (netting / bounded wait); still queued -> the bounded wait below
                st, _note = _vh.BOSS.pf2b_rows_serve_now(int(rid), "pf2b-swap")
            # pf5l3m4-1114 (check 14.11.: no going around by stream -- the rows the swap needs are booked at the Hauptverteiler and MAPPED before the swap starts; refusal = booking error): the PF5L3m
            # "NOT waited for" branch is gone. PF5L3m3 boot 40bc0d7071 Z.16239/16240 dropped the queued want and built the swap with 0 mapped rows (``rows per layer: {}``); PF5L3j2 98e3183245 waited in phase book and
            # had 0 XferRefused lines. The want STAYS (the next surplus event serves it; the gate's episode end drops it), the build waits bounded below (an event count, never a clock); an unserved want after
            # the bound is a named booking refusal of the swap build (swapbuild.check_rows_need), not a plan refusal with ``{}``.
            if st == "pending":
                self.rows_book_wait += 1
                if self.rows_book_wait <= ROWS_WAIT_EVENTS:
                    self.wait_note = f"the booked rows are not mapped yet ({self.rows_book_wait}/{ROWS_WAIT_EVENTS} forwards): the host extra is decided after them"
                    return host_extra, True
                logger.info("%s episode=%d the booked rows were not mapped within %d forwards: the host extra is asked in full", MARK, self.episode, ROWS_WAIT_EVENTS)
                return host_extra, False
            if st != "mapped":
                return host_extra, False
            mapped = float(_vh.BOSS.pf2b_rows_booked_mib(int(rid)))
            from flliper.srt import formhp_pf2b_swapbuild as _sbn

            planned = _sbn.planned_rows_mib(self.plan, model_runner)
            if not planned or planned <= 0.0 or mapped <= 0.0:
                return host_extra, False
            net = min(float(host_extra), mapped, float(planned))
            logger.info("%s episode=%d HOST-EXTRA netted: %.0f MiB asked of the household = the extra %.0f - %.0f MiB of rows booked and mapped for the place swap (booked %.0f, the swap's rows >= %.0f MiB)",
                        MARK, self.episode, host_extra - net, host_extra, net, mapped, float(planned))
            self.rows_netted = net
            return float(host_extra) - net, False
        except Exception as exc:  # noqa: BLE001 -- unreadable: the extra is asked in full (the OOM-safe direction)
            logger.warning("%s episode=%d host extra not netted: %s: %s", MARK, self.episode, type(exc).__name__, str(exc)[:120])
            return host_extra, False

    def _swap_wait_note(self) -> str:
        """pf5l3d-1113 (K9): what the swap phase waits for, as a pure read (no refusal, no side effect): the V100 rooms, the booked rows, the swap's own state."""
        sw = self.swap
        if sw is None:
            rw = int(getattr(self, "_rows_wait", 0))
            return (f"the booked rows were not mapped yet ({rw}/{ROWS_WAIT_EVENTS} events)" if rw else "the place swap was not built (the V100 rooms were not lent yet, or the builder waited)")
        st = str(getattr(sw, "state", "?"))
        ck = dict(getattr(sw, "clock", {}) or {})
        return (f"the place swap was not ready (state={st}, steps={ck.get('steps', '?')}, commit_waits={ck.get('commit_waits', '?')}, "
                f"copy {'pending' if getattr(sw, 'ticket', None) is not None else 'idle'})")

    def end_reason(self) -> str:
        """pf5l3d-1113 (K9, verwalter 263): the NAMED reason this attempt ended -- never a bare phase label. A refusal's own text; a ran episode's pass count; else what the phase was waiting for."""
        r = str(self.reason or "-")
        ph = self.__dict__.get("end_phase", self.phase)
        passes = int(self.clock.get("passes", 0))
        if self.went and passes > 0:
            return r if r not in ("-", "") else f"completed: {passes} stage pass(es)"
        if r not in ("-", ""):
            return r
        if ph == "ready":
            return f"READY but no stage pass ran before the episode ended: last pass refusal = {self.last_pass_why or 'none (no extend forward reached the attempt)'}"
        return f"episode ended in phase {ph}: {self.wait_note or f'no host forward event reached this attempt before the episode ended (adv_events={self.adv_events})'}"

    # -- formhp-densefree-1110: the 5090 gives its dense copies of the other stages' layers free for the episode, takes them back at C3 -----------------------
    def _dense_release(self, model_runner: Any) -> None:
        """Phase ``go`` (scheduler thread, an EXTEND forward: decode pauses): the pages of the host's dense weights of every layer a NON-host stage runs go back
        to the driver, addresses kept (graphs of the 5090 keep their pointers). Only under END2: C3 owns the order (reload before the account goes back). Never
        raises: a refusal leaves everything mapped (the planner credit is withdrawn by :func:`formhp_pf2b_densefree.judge` when little could be released)."""
        df = self.env.dense_free
        if df is None or not self.end2 or not getattr(df, "resident", True):
            return
        try:
            from flliper.srt import formhp_pf2b_densefree as _dfm

            src = self.env.dense_sources(self.plan, model_runner) if self.env.dense_sources is not None else _dfm.sources_for_plan(
                self.plan, getattr(model_runner, "model", None))
            if not src:
                return
            rep = df.release(src, self.episode)
            self.dense_rep = rep
            _dfm.judge(rep)
        except Exception as exc:  # noqa: BLE001 -- named; whatever was not unmapped stays mapped
            logger.warning("%s episode=%d dense release not done: %s: %s", MARK, self.episode, type(exc).__name__, str(exc)[:160])

    def _dense_back(self) -> None:
        """C3 (scheduler thread; every region of the episode freed physically, the booking's account still held): the released pages map back at their addresses
        and the bytes return from the host mirror. A failure is LOUD and keeps the state ``released`` (the guard before today's forward retries, then raises)."""
        df = self.env.dense_free
        if df is None or getattr(df, "resident", True):
            return
        try:
            df.reload(self.episode, peer_src=self._dense_peer_src() or None)
        except Exception as exc:  # noqa: BLE001
            logger.error("%s episode=%d dense RELOAD failed: %s: %s -- the 5090 still has unmapped weights; no forward may run over them", MARK, self.episode,
                         type(exc).__name__, str(exc)[:200])

    def _v100w_step(self) -> bool:
        """The V100 weight jobs (formhp_pf2b_swapbuild.start_v100_jobs): started ONCE after the ARM ack on the executor's side thread with its
        own CUDA stream (never the forward thread, never the round stream; on the CPU a credit wait would block the caller); every later event
        only asks (future done + the stream's event) -- True = landed, GO may follow. A failure ends the attempt by name (END CANCEL, today's
        path)."""
        w = self.v100w
        if w.get("fut") is None:
            jobs = list(getattr(self.swap, "v100_jobs", ()) or ())
            w["mib"] = sum(int(getattr(j, "payload_bytes", 0) or 0) for j in jobs) / float(1 << 20)
            segs = self.order.plan_segments()
            _padded, pin = link_segments(segs)
            li_of: Dict[str, int] = {}
            for si, (c, _a, _b) in enumerate(segs):
                if c in V100_CARDS:
                    li_of.setdefault(c, si + pin)
            start = self.env.v100_starter
            if start is None:
                from flliper.srt import formhp_pf2b_swapbuild as _sb

                start = _sb.start_v100_jobs
            bw, swap, epi = self.win(), self.swap, self.episode

            def run() -> Any:
                stream = None
                if torch.cuda.is_available():
                    dev = getattr(getattr(bw, "device", None), "index", None)
                    stream = torch.cuda.Stream(device=dev) if dev is not None else torch.cuda.Stream()
                    with torch.cuda.stream(stream):
                        n = start(swap, bw, epi, li_of, stream=stream)
                        ev = torch.cuda.Event()
                        ev.record(stream)
                    return n, ev
                return start(swap, bw, epi, li_of, stream=None), None

            w["t0"] = time.perf_counter()
            w["fut"] = _side_pool().submit(run)
            return False
        fut = w["fut"]
        if not fut.done():
            return False
        try:
            n, ev = fut.result()
        except Exception as exc:  # noqa: BLE001 -- a named refusal: the ARM was acked -> END CANCEL, today's path
            self.refuse(f"v100 weights not streamed: {type(exc).__name__}: {str(exc)}")
            return False
        if ev is not None and not ev.query():
            return False
        w["ms"] = (time.perf_counter() - w["t0"]) * 1e3
        w["chunks"] = int(n or 0)
        self.phase = "go"
        return True

    def _qsa_check(self, forward_batch: Any) -> Optional[str]:
        """formhp-pf2b-qsarunner-1109 R5 (review v100qsa-plan section 5): before the booking, the plan's V100 QSA layers against the facts NOW -- the
        planned X (False when THIS batch carries multimodal inputs), the capability the seats report now, the staged-YaRN limit and the prefix end
        the V100's KV hold was booked for (formhp_pf2b_qsa.precheck). A hit: the named reason (the episode runs today's way at once, instead of a
        NACK of the V100 at the ARM); the episode's QSA line is written here. No V100 QSA layer planned: nothing to check, the line comes with the
        booking. Pure reads + the seats' reply dicts (an event of the forward thread, once per episode); no device access."""
        from flliper.srt import formhp_pf2b_qsa as Q

        ep = self.ep
        x = getattr(ep, "v100_qsa", None)
        self.qsa_why = str(getattr(ep, "qsa_why", "") or "")
        if forward_batch is not None and x:
            mm = getattr(forward_batch, "contains_mm_inputs", None)
            if mm is not None and mm():
                x, self.qsa_why = False, "image (this batch has multimodal inputs)"
        self.qsa_x = x
        reqs = pass_reqs(forward_batch) if forward_batch is not None else []
        prefix_end = episode_end(ep, forward_batch, int(getattr(self, "episode", 0) or 0))      # (458) the requests' own end, not "prefix now + the plan's rest"
        self.req_planned = max(1, int(getattr(ep, "requests", 1) or 1))
        # pf2b-prefill-1111 part 3 (review A3a): the episode grew past the end the gate priced. Re-size the end-dependent need at the ACTUAL end
        # over the same cut BEFORE the booking -- for EVERY stages plan, not only one with V100 QSA (a 3080-only plan's staging ring, mirror
        # cells and RoPE cache grow with the end too). The ARM already carries this max_ctx, the ask must hold it. Switch
        # FLLIPER_FORMHP_PF2B_ENDREPRICE (default 1); 0 = the old refusal. Pure O(stages) on this episode event, never per round.
        if str(os.environ.get("FLLIPER_FORMHP_PF2B_ENDREPRICE", "1") or "1").strip().lower() not in ("0", "false", "no", "off"):
            from flliper.srt import formhp_pf2b_book as _pb
            from flliper.srt import formhp_pf2b_stages as _st

            new, rwhy = _st.reprice_end(self.plan, prefix_end, requests=self.req_planned, offers=_pb.offers(), cap_mib=_pb.cover_caps())
            if new is None:
                if Q.v100_attn_layers(self.plan):
                    self._qsa_note(f"end-reprice-refused ({rwhy})", prefix_end)
                else:
                    # review A3a: a plan without a V100 attn layer has no V100-QSA line to write -- the refusal is named NEUTRALLY (the QSA line would
                    # claim a V100 verdict this plan never had)
                    logger.info("%s ENDREPRICE-REFUSED episode=%s end=%s (%s): the episode runs today's path", MARK, self.episode, prefix_end, rwhy)
                return rwhy
            if new is not self.plan:
                old_tokens = int(getattr(self.plan, "tokens", 0) or 0)
                self.plan = new
                self.ep.plan = new
                logger.info("%s ENDREPRICE episode=%s end=%s tokens=%s->%s need_mib=%s (the gate priced an older, smaller episode; the cut stays)",
                            MARK, self.episode, int(getattr(new, "end_repriced", 0) or 0), old_tokens, int(new.tokens),
                            {c: round(float(m), 1) for c, m in dict(new.need_mib).items()})
        if not Q.v100_attn_layers(self.plan):
            return None
        try:
            Q.refresh_capability(self.env.v100_replies() if self.env.v100_replies is not None else None)   # the whole current set (replaces)
        except Exception as exc:  # noqa: BLE001 -- the planner's last set stands
            logger.warning("%s capability refresh failed: %s: %s", MARK, type(exc).__name__, str(exc)[:120])
        why = Q.precheck(self.plan, prefix_end=prefix_end, x=x, requests=len(reqs) if forward_batch is not None else None, planned_requests=self.req_planned,
                         rope_stage=max(1, int(getattr(ep, "rope_stage", 1) or 1)))       # (448) the stage the plan was made for
        if why:
            self._qsa_note(f"precheck-refused ({why})", prefix_end)
        return why

    def _arm_card_errors(self, nacks: List[Dict[str, int]]) -> None:
        """formhp-pf2b-qsarunner-1109 (END2 V3, V100 side): a V100 refuses EVERY ARM by name after a poisoned context (sticky=1 context_lost) -- and any ARM
        while the work of its failed episode is unfinished (its ERROR-RESET check). The host counts such a refusal as a CARD ERROR, once per card and
        episode (:func:`note_error`, no reset record: nothing of the host failed), so the third takes the V100 out of PF2b (``set_pf2b_excluded``: the planner
        stops giving it a stage; decode and every other path untouched). A V100's named QSA refusal (0x5153) or VRAM refusal (0x564D) is a policy, not a card fault: not counted."""
        from flliper.srt import formhp_pf2b_qsa as Q

        for n in nacks or ():
            try:
                rank = int(n.get("peer", -1))
                if int(n.get("expert", -1)) in (Q.NACK_QSA, Q.NACK_VRAM) or card_of_rank(rank) not in V100_CARDS:   # pf2bfix2-1110: a named VRAM refusal is a policy too, not a card fault
                    continue
                cnt = note_error(rank, self.episode, reset=False, why="its ARM was refused (named by the V100: poisoned context / unfinished work of a failed episode)")
                logger.error("%s episode=%d ARM refused by %s rank=%d: counted as a card error once per card and episode (errors_this_boot=%d/%d); the V100's "
                             "decode is untouched, this episode runs today's path", E2.MARK, self.episode, card_of_rank(rank), rank, cnt, ERROR_LIMIT)
            except Exception as exc:  # noqa: BLE001 -- an instrument of the refusal
                logger.warning("%s ARM refusal not counted: %s: %s", E2.MARK, type(exc).__name__, str(exc)[:120])

    def _release_kept_v100(self) -> None:
        """The ARM of this episode was acked: every V100 with a stage in it passed its ERROR-RESET (the stage service's ERROR-RESET, formhp_pf2b_stagesvc, refuses the ARM
        while the failed episode's work is unfinished) -- its KEPT item (:meth:`_keep_v100`) is released; the V100's stage word carries the MiB from then on."""
        try:
            from flliper.srt import formhp_vram_haus as _vh

            for s in self.plan.stages:
                if s.card not in V100_CARDS:
                    continue
                r = int(OR.RANKS[s.card])
                mib = _vh.BOSS.release_kept(r, why=f"ERROR-RESET of {s.card} at episode {self.episode} (its ARM was acked)")
                if mib > 0:
                    logger.warning("%s episode=%d ERROR-RESET card=%s rank=%d: KEPT item %s of %.0f MiB released (the V100's stage_mib word carries its kept stage)",
                                   E2.MARK, self.episode, s.card, r, _vh.PF2B_KEPT, mib)
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s KEPT release failed: %s: %s", E2.MARK, type(exc).__name__, str(exc)[:120])

    def _qsa_nack(self, nacks: List[Dict[str, int]]) -> str:
        """The ARM's NACK: when a V100 refused its QSA layers by name (detail words op, 0x5153, reason 1 yarn | 2 mrope, limit // 1024 -- formhp_pf2b_compute_1cat
        NACK_QSA) the episode runs today's way and says so: no request is rejected; a plain peer NACK keeps its old text."""
        from flliper.srt import formhp_pf2b_qsa as Q

        try:
            return Q.qsa_nack(self.episode, self.plan, nacks)
        except Exception:  # noqa: BLE001 -- an instrument
            return "ARM refused by a peer (NACK)"

    def _qsa_note(self, outcome: str, prefix_end: int = 0, booked: Optional[Dict[int, float]] = None) -> None:
        """The episode's ONE V100-QSA line (v100_qsa=X, the reason when X is not True, layers, booked MiB, outcome) + FEATURE-EFFECT pf2b-v100-qsa."""
        if self.qsa_said:
            return
        self.qsa_said = True
        try:
            from flliper.srt import formhp_pf2b_qsa as Q

            Q.note_episode(self.episode, self.plan, self.qsa_x, self.qsa_why, outcome, booked, prefix_end or int(getattr(self.ep, "prefix0", 0) or 0)
                           + int(getattr(self.ep, "rest_rows", 0) or 0), int(getattr(self.ep, "requests", 1) or 1), arm_requests=int(self.n_req or 0))
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    def _need_by_card(self) -> Tuple[Dict[int, float], float]:
        p = self.plan
        ranks = OR.RANKS
        need = {int(ranks[c]): float(m) for c, m in dict(p.need_mib).items() if c != HOST and c in ranks and
                any(s.card == c for s in p.stages)}
        # int12 / review 11.11.: no warm delta -- the V100 stage is offloaded between episodes (BootStage.give_back -> StagePool.pause), its bytes
        # are back in the card's free before the ARM; the ask is the full need (the old KEEP/warm-held delta is gone with the warm hold).
        return need, float(dict(p.need_mib).get(HOST, 0.0))

    def _episode_owners(self, bw: Any, segs: Sequence[Tuple[str, int, int]]) -> Optional[str]:
        """formhp-pf2bswmm-1110: THIS episode's owners and senders = every TP rank + every seat whose handshake carries pf2b_owner = 1; the geometry of the
        episode (windows, region plan, owner service, the ARM's owner cell for every other rank) is cut out of the full one. One episode at a time per
        process. -> None, or the refusal: a stage card that is no sender, a tier of an excluded seat that still holds experts (its partials would be dropped)."""
        e = self.env
        try:
            from flliper.srt import formhp_pf2b_boot as _bt

            full = getattr(bw, "ms_full", None)
            self.owners_ep = ()
            if full is not None:
                reps = (e.v100_replies() if e.v100_replies is not None else None) or ()
                owners, excluded = _bt.episode_owner_ranks(full, e.tp_world, reps)
                lb = _lb_stage_ranks(segs)
                if lb is not None:
                    # formhp-pf2b-layerbound-1121: every stage card computes its block alone -- the episode's owners are the STAGE cards only. A card without a stage
                    # (a V100 in a 5090 + 3080 plan) takes no part: no window, no region (Z1B38 episode 1: "regions not lent ... card 3: household refused
                    # 323 MiB" for a region nobody would have written to), and its experts' partials are not missed -- the stage cards hold or stream them.
                    every = tuple(owners) + tuple(excluded)
                    owners = tuple(r for r in sorted(every) if r in lb)
                    excluded = tuple(r for r in sorted(every) if r not in lb)
                ms_ep = _bt.restrict_owners(full, owners)
                bw.ms = e.ms = ms_ep
                self.owners_ep = owners if excluded else ()      # () = every seat of the geometry (the ARM carries no owner cell)
                if lb is not None:
                    return _bt.stage_cards_without_role(getattr(bw, "ms", None), [int(OR.RANKS[c]) for c, _a, _b in segs if c in OR.RANKS])
            return (_bt.stage_cards_without_role(getattr(bw, "ms", None), [int(OR.RANKS[c]) for c, _a, _b in segs if c in OR.RANKS])
                    or _bt.uncovered_experts(getattr(bw, "ms", None), e.live_map))
        except Exception as exc:  # noqa: BLE001
            return f"owner coverage unknown ({type(exc).__name__}: {str(exc)[:80]})"

    def _yarn_stage_why(self, forward_batch: Any) -> Optional[str]:
        """formhp-pf2b-yarnstage-1129 (403) step 2: set the episode's ONE staged-YaRN stage and its row offset (``rope_stage`` / ``rope_off``) from the
        batch's per-request row offsets (the host tuple forward_batch_info leaves on the batch). -> None, or the named refusal: requests of
        different stages (the ARM carries one stage for every stage card), an offset that is no stage's block, or -- step 3, the host's net -- a
        plan with QSA layers on a V100 for a stage >= 2 (the V100 stage has no staged-YaRN port; ``formhp_pf2b_qsa.text_only_of`` plans none for
        such a request). Host values only, no device access."""
        from flliper.srt import formhp_pf2b_meta as _mt

        self.rope_stage, self.rope_off = 1, 0
        self.rope_inv, self.rope_mscale = (), 1.0
        offs = getattr(forward_batch, "_rope_staged_offs", None) if forward_batch is not None else None
        try:
            b_st, _b_off = _mt.stage_of_offsets(offs)
        except ValueError as exc:
            return f"yarn stage: {exc}"
        # formhp-pf2b-yarnarm-1130 (412): the SCHEDULER's requests are the second witness of the stage (formhp_pf2b_qsa.Facts.rope_stage ->
        # the gate's episode). An episode that gets READY IN THE SEAM is laid out between two passes: there is no batch, and "no offsets" read
        # as stage 1. Z1E41 (228dc9626a) 30.11., the first PF2b episode at a staged-YaRN crossing: "FORMHP-YARN-STAGE ...
        # crosses stage 1 -> 2: retracted, re-prefilled with factor 2", then "STAGE ROPE card=3080a episode=3 ... yarn_stage=1 row_offset=0"
        # (3080b the same, the V100 kept its plain angles) -- 261 888 rows computed with stage 1's rotation for a request of stage 2. No
        # refusal, no line: 16 of 60 markers behind the crossing read garbled values (074-083, 091-096; today's path with the same seed: 3,
        # shifted by one). The stage is now the HIGHER of the two witnesses; a batch that states a lower stage than the scheduler's requests
        # is a named refusal (today's path), never a silent stage 1.
        f_st = max(1, int(getattr(getattr(self, "ep", None), "rope_stage", 1) or 1))
        # (415) a batch at hand brings its requests (ForwardBatch.reqs): their stage is the third witness, and it outranks the batch's offsets --
        # the wide batch of a stage pass was seen to carry none (Z1E42)
        _breqs = getattr(forward_batch, "reqs", None) if forward_batch is not None else None
        r_st = max([1] + [int(getattr(r, "rope_stage", 1) or 1) for r in _breqs]) if _breqs else 0
        st = max(int(b_st), f_st, int(r_st))
        if offs is not None and int(b_st) != st and not (r_st and int(r_st) == st):
            return (f"yarn stage: the batch's row offsets {tuple(offs)} say stage {int(b_st)}, the scheduler's requests are of stage {f_st} "
                    "(the episode is not armed on a guess)")
        try:
            self.rope_stage, self.rope_off = st, int(_mt.rope_offset_for_stage(st))
        except ValueError as exc:
            return f"yarn stage: {exc}"
        if st > 1 or offs:
            logger.info("%s episode=%d YARN-ARM stage=%d row_offset=%d (batch offsets %s; the scheduler's requests: stage %d; the plan is priced for "
                        "stage %d) -- every stage card rotates with this stage's angles", MARK, int(getattr(self, "episode", 0) or 0), self.rope_stage,
                        self.rope_off, "none (no batch: laid out in the seam)" if offs is None else tuple(offs), f_st,
                        max(1, int(getattr(self.plan, "rope_stage", 1) or 1)))
        if self.rope_stage > 1:
            from flliper.srt import formhp_pf2b_qsa as _q
            from flliper.srt import formhp_pf2b_stages as _st

            # (406) step 4: the plan must have been PRICED for this stage (the CUDA stage cards' RoPE reserve reaches up to the stage's row offset +
            # the prefix end: formhp_pf2b_stages.rope_extra_rows) -- a plan of a lower stage would run on an unbooked reserve
            planned = max(1, int(getattr(self.plan, "rope_stage", 1) or 1))
            if planned < self.rope_stage:
                return (f"yarn stage {self.rope_stage}: the plan was priced for stage {planned} (the stage cards' RoPE reserve of stage "
                        f"{self.rope_stage} is not booked)")
            v = _q.v100_attn_layers(self.plan)
            if v:
                # a V100 computes the stage's RoPE from the host's angles (the ARM's -17 / -18 cells; formhp_pf2b_compute_1cat.stage_rope)
                if not _st.v100_yarn_switch():
                    return (f"yarn stage {self.rope_stage}: the plan puts QSA layers on a V100 ({v}) and the V100's stage port is switched off "
                            f"({_st.V100_YARN_ENV}=0)")
                from flliper.srt.layers.rotary_embedding.yarn_staged import stage_angles

                ang = stage_angles(self.rope_stage)
                if ang is None or not ang[0]:
                    return (f"yarn stage {self.rope_stage}: the plan puts QSA layers on a V100 ({v}) and this process has no angles of that stage "
                            "(yarn_staged.stage_angles)")
                self.rope_inv, self.rope_mscale = tuple(ang[0]), float(ang[1])
        return None

    def _region_plan(self, model_runner: Any, forward_batch: Any) -> Optional[str]:
        """The episode's region plan (formhp_pf2b_regions.plan_regions over the padded chain, the REAL request count of the forward that
        starts the attempt -- the regions' state blocks, ARM max_reqs and the mirrors' slots). -> None or the refusal."""
        e = self.env
        segs = [(s.card, int(s.l0), int(s.l1)) for s in self.plan.stages]
        self.aux_ids = _aux_ids(model_runner)
        padded, _pin = link_segments(segs)
        if len(padded) - 1 >= BAND_SIZE:
            return f"{len(padded)} link segments: a route index >= {BAND_SIZE} has no credit block"
        bw = e.boot() if e.boot is not None else None
        if bw is None:
            return "no PF2b regions opened at boot"
        why = self._episode_owners(bw, segs)
        if why:
            return why
        why = self._yarn_stage_why(forward_batch)      # (403) the episode's ONE staged-YaRN stage, before anything is laid out
        if why:
            return why
        reqs = pass_reqs(forward_batch) if forward_batch is not None else []
        n_batch = max(1, len(reqs))
        cap = getattr(getattr(bw, "capacity", None), "state_reqs", None)
        if cap is not None and n_batch > int(cap) and not (self.episodic() and _pf5l3e_on()):
            # pf5l3e-1113 (boot 6db857a49d episode 10: the 95k-token probe, plan +29.8 %, refused "3 > 2"): ``state_reqs`` sizes the regions the BOOT opens (formhp_pf2b_boot.py:145 / 190) -- the
            # emergency switch's windows. In the per-episode mode (the default since 09.11.) the regions are laid out per episode for ``n_req`` requests (below), carried by the episode's own ask
            # (``_region_need``: the layout bytes go into the stage cards' ONE ask and the host's lease) and decided by the Hauptverteiler: nothing is allocated unbooked. The pass covers the
            # scheduler's whole batch, so truncating the request set is not possible; refusing the episode for a boot default is.
            return f"episode requests > state capacity ({n_batch} > {int(cap)}, FLLIPER_FORMHP_PF2B_STATE_REQS)"
        # formhp-pf2b-qsarunner-1109 (review ce885f487): the ARM's max_reqs (the V100 sizes its KV / indexer pages PER REQUEST of it, the regions their
        # state blocks) must be the number the PLAN was priced with (ep.requests = the gate's count from the scheduler's seats). It was the first batch's
        # request count -- smaller whenever the forecast counted waiting requests the first pass did not seat (the plan over-priced, and a request joining
        # later broke the episode: "more than max_reqs requests") -- or larger (the plan UNDER-priced the V100's hold: refused by name in _qsa_check).
        planned = max(1, int(getattr(self.ep, "requests", 1) or 1))
        self.req_planned = planned
        self.n_req = n_req = max(n_batch, min(planned, int(cap)) if cap is not None else planned)
        self.rest = int(getattr(self.ep, "rest_rows", 0) or 0)
        self.max_ctx = episode_end(self.ep, forward_batch, int(getattr(self, "episode", 0) or 0))   # (458) one derivation with _qsa_check
        tpw = self._tpw()
        self.owners = self._owner_ranks()
        self.world = max(tpw, max(self.owners) + 1)
        off = sorted(self._plan_v100_ranks() - set(self.owners))
        if off:
            return (f"v100 stage without a region: rank {','.join(map(str, off))} is no region owner (FLLIPER_FORMHP_PF2B_V100_OWNER=0 -- the V100 is an owner "
                    "like a 3080 since Ein Code S5a; there is no external window any more)")
        try:
            from flliper.srt import formhp_pf2b_regions as _rg

            self.region_plan = _rg.plan_regions(e.ms, padded, HandoffLayout(width=int(self.plan.width), depth=2),
                                                ranks=OR.RANKS, tp_world=tpw, host=HOST, kv_depth=4,
                                                requests=n_req, qsa=_qsa_layers(max(b for _c, _a, b in segs)),
                                                aux_layers=self.aux_ids, owners=self.owners)
        except Exception as exc:  # noqa: BLE001
            return f"regions do not fit: {type(exc).__name__}: {str(exc)}"
        self._say_region_parts()
        return None

    def _say_region_parts(self) -> None:
        """formhp-pf2b-regions-1125 (199): what an episode's region is made of, per owner and part, MiB -- once per (owners, sizes) of a boot.

        Z1C96 (d47b3ae6ba), five owners: "EPREG LEASE episode=4 ... grants_mib=1:506.5,2:506.5,3:530.4,4:524.3" (three owners: 262.6 /
        265.7 at every prompt length), and from that episode on "card=3080b LEND refused: Bar1Unavailable: ... hold as 0000:15:00.0:
        450887680 B contiguous of 531108864 B in 0000:19:00.0's BAR1" -- every 206k episode refused. Nothing said which part had grown.
        Never raises."""
        try:
            rp = self.region_plan
            kinds = [k for k in ("req", "part", "hand", "kv", "state", "aux") if k in rp.regions]
            per = {int(r): {k: int(rp.regions[k].sizes[int(r)]) for k in kinds if int(r) < len(rp.regions[k].sizes) and rp.regions[k].sizes[int(r)]}
                   for r in rp.owners}
            key = tuple(sorted((r, tuple(sorted(d.items()))) for r, d in per.items()))
            if key == _EX.get("region_parts_said"):
                return
            _EX["region_parts_said"] = key
            txt = "; ".join(f"{card_of_rank(r)}: " + ", ".join(f"{k} {v / float(1 << 20):.1f}" for k, v in d.items())
                            + f" = {sum(d.values()) / float(1 << 20):.1f}" for r, d in sorted(per.items()))
            logger.info("%s episode=%d REGION PARTS MiB (plan, before credit / lease / bulk lane / manifest; width %d, requests %d, max_ctx %d): %s "
                        "(req / part = the owner windows of the expert exchange, hand = the stage hand-off inboxes; said when it changes; "
                        "formhp-pf2b-regions-1125)", MARK, self.episode, int(self.plan.width), int(getattr(self, "n_req", 0) or 0),
                        int(getattr(self, "max_ctx", 0) or 0), txt)
        except Exception as exc:  # noqa: BLE001 -- an instrument
            logger.info("%s episode=%d REGION PARTS not read (%s: %s)", MARK, getattr(self, "episode", -1), type(exc).__name__, str(exc)[:120])

    def _v100_graph_mib(self, need: Mapping[int, float]) -> Tuple[Dict[int, float], List[int]]:
        """S5a (H9 / Posten ``pf2b_graph``): the graph pool of every graph-pool stage card of this episode (a card profile fact) = the peer's reported ``pf2b_stage_info.stage_bytes.
        graph_need_mib`` (its MEASURED capture; booked per episode at exactly that value). NO seed: a card that owes a graph pool and reports none (0 / absent) is a
        named refusal ("graph not measured"), never a booking on a guess -- one exception (R7, review 11.11.): a BOOT-CAPTURED stage reports its boot
        pool (``pool_mib``, see :meth:`_v100_pool_mib`), which already contains the graph pool, so it needs no separate graph measurement.
        A 3080 / the 5090 run eager: no entry. -> (MiB per rank, ranks without a measurement)."""
        out: Dict[int, float] = {}
        missing: List[int] = []
        src = self.env.v100_replies
        try:
            reps = {int((r or {}).get("rank", -1)): (r or {}) for r in ((src() if src is not None else None) or ())}
        except Exception:  # noqa: BLE001
            reps = {}
        for c in need:
            if int(c) not in {int(OR.RANKS[s.card]) for s in self.plan.stages if streams_dense_weights(s.card) and int(getattr(s, "layers", 1)) > 0}:
                continue
            sb = (reps.get(int(c), {}).get("pf2b_stage_info") or {}).get("stage_bytes") or {}
            try:
                g = float(sb.get("graph_need_mib", 0.0) or 0.0)
            except (TypeError, ValueError):
                g = 0.0
            if g > 0.0:
                out[int(c)] = g
                self._graph_src[int(c)] = "measured"
            elif _pool_pair_of(sb)[0] > 0.0:
                # R7 (review 11.11., Ein-Code-Boot-Stage): a boot-captured stage's ONE ask IS its boot pool (see _v100_pool_mib) -- the graph
                # pool sits inside it, so a separate graph_need_mib is no refusal reason for these cards; unmeasured, the pf2b_graph Posten is simply 0.
                pass
            else:
                missing.append(int(c))
                self._graph_src[int(c)] = "none"
        return out, missing

    def _v100_kv_in_mib(self, rank: int, forward_batch: Any = None) -> float:
        """F5 / A1: the KV_IN receive buffer (MiB) of the V100 stage at ``rank`` for THIS episode -- the card's OWN formula (``formhp_pf2b_compute_1cat.kv_in_bytes_of``: the shared
        ``kv_payload_spec`` over the stage's QSA AND GDN layers) at the largest request prefix = max(ep.prefix0, the batch's request prefixes) (the card's ``kv_in_prefix`` =
        max(prefix0, max_seq - rest_tokens)). Raises when it cannot be priced: the caller turns that into a NAMED refusal, never into 0 MiB."""
        from flliper.srt import formhp_pf2b_compute_1cat as _c1

        card = card_of_rank(int(rank))
        fam = _qsa_layers(max(int(s.l1) for s in self.plan.stages))
        attn: List[int] = []
        gdn: List[int] = []
        for st in self.plan.stages:
            if st.card == card:
                for l in range(int(st.l0), int(st.l1)):
                    (attn if fam[l] else gdn).append(l)
        pre = EpisodeRun._kv_in_prefix(self, forward_batch)         # (unbound: the poolask tests call this method on a stand-in)
        return _c1.kv_in_bytes_of(attn, gdn, pre) / float(1 << 20)

    def _kv_in_prefix(self, forward_batch: Any = None) -> int:
        """The largest request prefix the KV_IN buffer is priced at: max(ep.prefix0, the batch's request prefixes) -- ONE derivation for the booking (:meth:`_v100_kv_in_mib`) and the per-pass check
        (:meth:`_kv_in_overrun`, review A1b)."""
        base = max([int(getattr(self.ep, "prefix0", 0) or 0)] + [int(r.prefix) for r in (pass_reqs(forward_batch) if forward_batch is not None else [])])
        # formhp-pf2b-v100stage-1125 (197): ... up to the episode's END. The booking forward is not the first stage pass: while the episode is
        # prepared (lend, map, ARM, the V100's weights -- 8.6 s at the first five-card episode) today's path computes passes of the SAME
        # request, and it arrives at the READY with a larger prefix than it had at the booking. Z1C96 (d47b3ae6ba), the first
        # five-card episode that reached READY: "END reason=break: KV_IN overrun: new request 'e15a...' arrives with prefix 4288 above the
        # booked 0 (the V100 stage's receive buffer was booked for that prefix once, at the first pass) phase=ready ... passes=0" -- booked at
        # prefix 0 = 0 B, although every request of an episode with a V100 stage brings its state there. No request of the episode can arrive
        # beyond its own end (prefix + the episode's rest), so THAT is what is priced: for a GDN layer the share is the same at every prefix
        # > 0 (conv + temporal state, ~3.2 MiB a layer), for a QSA layer 1120 B a prefix token. A request that joins later with a still
        # larger prefix (another prompt) is the overrun the check keeps naming.
        if not _kv_in_end_on():
            return base
        return base + int(getattr(self.ep, "rest_rows", 0) or 0)

    def _kv_in_overrun(self, reqs: Sequence[PassReq]) -> Optional[str]:
        """Review A1b: the KV_IN receive buffer was BOOKED once, at the prefix of the first pass (``kv_in_pre_booked``); the card allocates a buffer per request at ITS first appearance with a prefix
        (``V100Stage._state_in``), so a request that joins a later pass with a LARGER prefix would blow the booking. Checked BEFORE every GO: a request not yet in the episode whose prefix is above the
        booked one ends the episode, named -- the forward then runs today's path. None = fine (no V100 stage booked, or no such request)."""
        pre = getattr(self, "kv_in_pre_booked", None)
        if pre is None:
            return None
        known = self.passes.ordinal if self.passes is not None else {}
        over = [r for r in reqs if r.rid not in known and int(r.prefix) > int(pre)]
        if not over:
            return None
        return (f"KV_IN overrun: new request {over[0].rid!r} arrives with prefix {int(over[0].prefix)} above the booked {int(pre)} "
                f"(the V100 stage's receive buffer was booked for that prefix once, at the first pass)")

    def _v100_pool_mib(self, need: Mapping[int, float]) -> Dict[int, Tuple[float, float]]:
        """R7 (review 11.11., Ein-Code-Boot-Stage): the boot pool of every BOOT-CAPTURED V100 stage card -- the whole stage-resident share of the
        ONE ask, put in the episode's request to the Hauptverteiler. The handshake carries it in ``pf2b_stage_info.stage_bytes`` as ``pool_mib``
        (the boot pool: Pools, weight bulk, activations, metadata, graph pool -- what ``resume`` brings back between episodes) + ``rewire_pending_mib``
        (the estimate of the still-outstanding rewire allocations). Same card selection as :meth:`_v100_graph_mib`; a card without ``pool_mib`` > 0 is
        NOT listed = not boot-captured: everything stays on today's planner path. -> MiB per card: (pool, pending)."""
        out: Dict[int, Tuple[float, float]] = {}
        src = self.env.v100_replies
        try:
            reps = {int((r or {}).get("rank", -1)): (r or {}) for r in ((src() if src is not None else None) or ())}
        except Exception:  # noqa: BLE001
            reps = {}
        for c in need:
            if int(c) not in {int(OR.RANKS[s.card]) for s in self.plan.stages if streams_dense_weights(s.card) and int(getattr(s, "layers", 1)) > 0}:
                continue
            sb = (reps.get(int(c), {}).get("pf2b_stage_info") or {}).get("stage_bytes") or {}
            p, pend = _pool_pair_of(sb)
            if p > 0.0:
                out[int(c)] = (p, max(0.0, pend))
        return out

    def _konto_after_end(self) -> None:
        """S5a: the KONTO line of every stage card after the episode's END -- its Posten (pf2b_regionen / pf2b_stufe / pf2b_graph) are back at 0. An instrument."""
        try:
            from flliper.srt import formhp_vram_haus as _vh

            for c in sorted(self.posten):
                _vh.BOSS.konto_line(int(c), f"pf2b episode {self.episode} beendet", note="Posten pf2b_regionen / pf2b_stufe / pf2b_graph zurueck auf 0")
        except Exception:  # noqa: BLE001
            pass

    def _stage_posten(self, need: Mapping[int, float], share: Mapping[int, float], graph: Mapping[int, float]) -> Dict[int, Dict[str, float]]:
        """S5a: the split of every stage card's ONE ask into the Hauptverteiler's Posten -- ``pf2b_regionen`` = the episode's region (the layout's bytes),
        ``pf2b_graph`` = the V100 graph pool, ``pf2b_stufe`` = the rest (weights, state / KV, activations, meta, headroom). Their sum is ``need``; the
        Hauptverteiler books them with the ask and drops them at the END (formhp_vram_haus.Hauptverteiler.book_episode / episode_end)."""
        out: Dict[int, Dict[str, float]] = {}
        for c, n in need.items():
            g = min(float(graph.get(c, 0.0)), float(n))
            r = min(float(share.get(c, 0.0)), max(0.0, float(n) - g))      # the Posten add up to the ask (a label, never more than the ask itself)
            out[int(c)] = {"pf2b_regionen": r, "pf2b_stufe": max(0.0, float(n) - r - g), "pf2b_graph": g}
        return out

    def _region_need(self, need: Dict[int, float], host_extra: float) -> Tuple[Dict[int, float], Dict[int, float]]:
        """Episodic: the layout of every TP rank's region; a STAGE card's region goes INTO its one ask (need - the planner's priced share of
        exchange areas + inboxes + the layout bytes); every other card's MiB is lent at the ARM phase (formhp_pf2b_lease). -> (the booking's
        region share per stage card, the lease MiB per card)."""
        from flliper.srt import formhp_pf2b_epreg as _epr
        from flliper.srt import formhp_pf2b_stages as _st

        cfg = self.env.boot()
        mb = int(getattr(getattr(cfg, "capacity", None), "manifest_bytes", 256 * 1024))
        self.layout = lay = _epr.layout(self.region_plan, self.world, host_rank=HOST_RANK, manifest_bytes=mb, bulk_bytes=self._bulk_bytes())
        try:
            priced = _st.priced_region_mib(self.plan.stages, int(self.plan.width))
        except Exception:  # noqa: BLE001 -- a planner without the split: the whole layout on top (the OOM-safe direction)
            priced = {}
        card_of = {int(v): k for k, v in OR.RANKS.items()}
        share: Dict[int, float] = {}
        lease: Dict[int, float] = {}
        for r in range(int(lay.world)):
            mib = lay.mib(r)
            if mib <= 0:
                continue
            p = float(priced.get(card_of.get(r, ""), 0.0))
            if r == HOST_RANK:
                lease[r] = max(0.0, mib - p)          # the host's inboxes are priced in need_mib["5090"] (the host extra) already
            elif r in need:
                need[r] += max(0.0, mib - p)          # ONE ask with the sum (Hauptverteiler: one pass need per account)
                share[r] = max(p, mib)
                lease[r] = mib
            else:
                lease[r] = mib
        return share, lease

    def _book(self, model_runner: Any = None, forward_batch: Any = None) -> None:
        from flliper.srt import formhp_pf2b_book as _pb

        try:
            self.ep.exec_decided = True      # pf5l3f-1114 (review R2): the gate's late rows booking stops here -- this episode is being booked now
        except Exception:  # noqa: BLE001
            pass
        need, host_extra = self._need_by_card()
        host_extra, _wait = self._net_rows(host_extra, model_runner)
        if _wait:
            return False
        # Planner 787a436596: a plan may carry need_mib > limit_mib on a card. The short is NOT a refusal and not silently fixed -- it is
        # held per rank and named on the line; the episode's ONE ask per card already carries the FULL need, so the Hauptverteiler decides
        # the room before anything is occupied (advance: phase "book" runs before swap / lend / map / arm / dense release).
        try:
            pn = dict(getattr(self.plan, "need_mib", {}) or {})
            pl = dict(getattr(self.plan, "limit_mib", {}) or {})
            self.room_short = {int(OR.RANKS[c]): (float(n), float(pl.get(c, n)))
                               for c, n in pn.items() if float(n) > float(pl.get(c, n)) + 1e-9}
        except Exception:  # noqa: BLE001 -- the figure annotates the line, it never decides the episode
            self.room_short = {}
        try:
            wmib, smib = v100_weight_need(self.plan, self.env.weight_bytes)
        except Exception as exc:  # noqa: BLE001 -- the table could not price the V100 weights: named, today's path
            self.refuse(f"v100 weights not priced: {type(exc).__name__}: {str(exc)}")
            return
        pw = _planner_v100_weight_mib(self.plan)
        for c, m in wmib.items():
            # formhp-pf2b-qsarunner-1109 (found with R6): the planner's need of a V100 ALREADY carries its dense weights (``vram`` ``w`` = QSA_W_MIB / GDN_W_MIB
            # per layer = the table's bytes, 135.7 / 148.1 MiB) -- the table's figure REPLACES that share, it is not added on top (the double count booked
            # ~1.4 GB too much per V100 and refused long episodes the planner had fitted)
            need[c] = max(0.0, need.get(c, 0.0) - pw.get(c, 0.0)) + m
        host_extra += smib
        get = self.env.haus_get if self.env.haus_get is not None else _pb._haus_get()
        missing = [c for c in sorted(need) if c >= 3 and get(c) is None]
        if missing:
            self.refuse(f"v100 household missing (card {','.join(map(str, missing))})")
            return
        graph, no_graph = self._v100_graph_mib(need)
        if no_graph:
            # pf5l3d-1113 (K14, verwalter 268: ZP7B5 episodes 5 and 18 -- the only >= 18k-token requests of the boot -- died here): the text always said "the episode runs without it" but the code refused the
            # WHOLE episode. A V100 stage that reports no graph measurement (its boot capture was refused / never ran: ZP7B5 "BOOT-SPEC rank 4: none ... BOOT-CAPTURE refused: no boot spec", D log
            # Z.5471 / 5744 / 7364 / 7365) drops out ALONE, exactly like a stale V100 reading (review A1b): the gate's plan without a V100 stage (``ep.plan_no_v100``) is taken and booked; only when there
            # is none the episode is refused (named, today's path). The graph pool is never booked on a guess.
            cards_ng = ",".join(card_of_rank(r) for r in no_graph)
            from flliper.srt import formhp_pf2b_gate as _gt

            if _gt.use_plan_without_v100(self.ep, {card_of_rank(r): 0.0 for r in no_graph}, 0.0, graph_missing={card_of_rank(r): "no graph_need_mib / pool_mib in its pf2b_stage_info (no boot capture)" for r in no_graph}):
                self.plan = self.ep.plan
                self.phase = "plan"           # the plan phase takes the new plan (the V100 fresh ask is skipped: ``ep.v100_dropped``), checks QSA and books it
                logger.info("%s episode=%d graph not measured on %s: the V100 stage drops out, the episode goes on with the plan without it", MARK, self.episode, cards_ng)
                return
            self.refuse(f"graph not measured: {cards_ng} reports no graph_need_mib (pf2b_stage_info.stage_bytes) -- its stage is not booked on a guess "
                        "and the gate has no plan without a V100 stage (today's path)")
            return
        for c, g in graph.items():
            need[c] = need.get(c, 0.0) + g      # S5a: the V100 stage's graph pool is its own Posten of the ONE ask (pf2b_graph), measured by the peer (no seed)
        pool = self._v100_pool_mib(need)
        for c, (p, pend) in pool.items():
            # R7 (review 11.11., Ein-Code-Boot-Stage): every stage-resident byte of a BOOT-CAPTURED stage (pool, weights, activations, metas, graph
            # pool) lies between episodes in the system RAM and comes back with the ARM's resume -- so this card's ONE ask IS pool + pending rewire
            # (the planner's stage need, the table's weight share and the graph pool are already INSIDE that figure: overwrite, do not add on top).
            # The region share rides on top afterwards as usual (_region_need). Without a pool report the card keeps today's ask, unchanged.
            # Review F5 (12.11.): ... EXCEPT the episode's KV_IN receive buffer. The boot's rewire estimate carries the boot spec's KV_IN, but ``_state_in`` allocates
            # ``torch.empty(kv_in)`` per episode at the EPISODE's cached prefix (n_attn * pre0 * V100_QSA_KVIN_BYTES, the planner's own ``kv_in`` item): that share
            # is added on top (OOM-safe: it may count the boot spec's share twice, never too little).
            try:
                kvin = self._v100_kv_in_mib(int(c), forward_batch)
            except Exception as exc:  # noqa: BLE001 -- not priced: a named refusal, never 0 MiB (review A1)
                self.refuse(f"kv_in not priced for {card_of_rank(int(c))}: {type(exc).__name__}: {str(exc)}")
                return
            need[int(c)] = p + pend + kvin
            self.kv_in_pre_booked = EpisodeRun._kv_in_prefix(self, forward_batch)       # A1b: the prefix the KV_IN share was priced at (every V100 stage card of the episode: the same ep.prefix0 / batch)
            self._graph_src[int(c)] = "pool"
        for c, m in v100_episodic_fixed_mib(self.plan).items():     # (248) stage layers outside the boot's fixed cut: their blocks are built for THIS episode
            need[int(c)] = need.get(int(c), 0.0) + float(m)         # and dropped at its END -- the bytes ride on the card's ONE ask (the tail that yields grows by them)
        share: Dict[int, float] = {}
        if self.episodic():
            why = self._region_plan(model_runner, forward_batch)
            if why:
                self.refuse(why)
                return
            share, self.lease_need = self._region_need(need, host_extra)
        b = _pb.begin(need, host_extra, rows=int(self.plan.width), haus_get=get, cascade=self.env.cascade,
                      episode_s=max(1.0, float(self.plan.wall_ms) / 1e3), region_mib=share, posten=self._stage_posten(need, share, graph),
                      v100_age_limit_ms=_pb.v100_age_limit_ms(getattr(self.ep, "plan_ms", 0.0)),   # vramask-1110: the V100 reading's age limit (no ask here)
                      v100_dropped=getattr(self.ep, "v100_dropped", None))                    # review R5: a V100 stage this episode lost to an old reading, on the BOOK line
        if not b.ok and re_card0(b.reason):
            # pf5l3h-1114: the 5090 could not carry the episode's host extra whole. The part that is
            # only the swap's ROWS (the 3080 experts the 5090 would hold for the stage) is not a must -- what the 5090 has stays on the card, the rest is STREAMED (CPU-tier rows, formhp_pf2b_swapbuild.KvCpuPort):
            # the booking is asked again for the extra WITHOUT the rows (the hand-off inboxes and the other must-parts), and refused only when even that does not fit.
            rows_part = min(float(host_extra), sum(float(v) for c, v in dict(getattr(self.plan, "swap_mib", {}) or {}).items()
                                                   if c != HOST and _st_takes_swap(c)))      # (447) the 3080s' rows; a V100's lent rows never were the 5090's
            try:
                from flliper.srt import formhp_pf2b_swapbuild as _sb

                can_stream = bool(_sb.stream_on())
            except Exception:  # noqa: BLE001
                can_stream = False
            if can_stream and rows_part > 0.0:
                b2 = _pb.begin(need, max(0.0, float(host_extra) - rows_part), rows=int(self.plan.width), haus_get=get, cascade=self.env.cascade,
                               episode_s=max(1.0, float(self.plan.wall_ms) / 1e3), region_mib=share, posten=self._stage_posten(need, share, graph),
                               v100_age_limit_ms=_pb.v100_age_limit_ms(getattr(self.ep, "plan_ms", 0.0)), v100_dropped=getattr(self.ep, "v100_dropped", None))
                logger.info("%s episode=%d PARTIAL booking: the host extra of %.0f MiB was refused (%s); asked again WITHOUT the swap rows (%.0f MiB -> %.0f MiB): %s -- the experts that find no 5090 row are streamed",
                            MARK, self.episode, float(host_extra), str(b.reason)[:120], rows_part, max(0.0, float(host_extra) - rows_part), "granted" if b2.ok else f"refused ({str(b2.reason)[:100]})")
                if b2.ok:
                    b = b2
        self.posten = self._stage_posten(need, share, graph)
        v100_mib = {c: m for c, m in need.items() if int(c) >= 3}     # R6: the V100 accounts' MiB of THIS episode's one ask (nothing is held at boot)
        self.v100_booked = {int(c): float(m) for c, m in v100_mib.items()}
        if not b.ok:
            self._qsa_note(f"booking-refused ({b.reason})", booked=v100_mib)
            import re as _re

            _m = _re.search(r"card (\d+): household refused", str(b.reason))
            self.refuse(f"booking refused: {b.reason}", degrade=self._drop_for_card(int(_m.group(1))) if _m else None)
            return
        self._qsa_note("booked", booked=v100_mib)
        try:    # S5a: the KONTO line of every stage card shows the Posten of its ONE ask while the episode runs (and 0 after it: the episode's END)
            from flliper.srt import formhp_vram_haus as _vh

            for c in sorted(need):
                _vh.BOSS.konto_line(int(c), f"pf2b episode {self.episode} gebucht", note="stage ask split into pf2b_regionen / pf2b_stufe / pf2b_graph")
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        self.booking = b
        self.ep.booking = b
        self.ep.cascade = self.env.cascade
        self.phase = "swap"

    def _swap(self, model_runner: Any) -> bool:
        # v100lend-host-1110: the V100 rooms land FIRST. A built PlaceSwap owns the control channel for the whole episode (``_advance``: ``_pf2b_swap.step()`` returns True while it is in
        # flight OR active, and the cascade then plans no job and polls no ack) -- a V100 room whose victim job / LEND ack comes after it would wait for the episode's end while the ARM
        # waits for the room: a deadlock. So the swap is not even built until every lending V100's room is ``lent`` (the 5090's passes meanwhile run today's path).
        rr = self._v100_rooms_ready()
        if rr is not True:
            if rr is False:
                self.rooms_wait = int(getattr(self, "rooms_wait", 0)) + 1
                if self.rooms_wait > V100_ROOMS_WAIT_EVENTS and self._stage_cards(V100_CARDS):
                    # pf5l3g-1114: the V100 rooms were not lent within the bound (PF5L3d boot ep 8: 22 s, "0 victim(s) none moved"): the V100 stages drop out, the rest runs
                    self.refuse(f"the V100 rooms were not lent within {V100_ROOMS_WAIT_EVENTS} forwards{_v100_room_note()}",
                                degrade=self._stage_cards(V100_CARDS))
            return False
        if self.swap is None:
            fn = self.env.swap_builder
            if fn is None:
                self.refuse("no place-swap builder registered (formhp_pf2b_exec.register_swap_builder)")
                return False
            try:
                self.swap = fn(self.plan, self.booking, model_runner, **({"stream": True} if (getattr(self, "_rows_stream", False) or _can_stream()) else {}))   # pf5l3m: with a stream path nothing waits for rows
                if self.swap is not None and hasattr(self.swap, "before_back"):
                    self.swap.before_back = self._await_stage_stops      # (141) an abort inside a pass: the put-back waits for the stage cards' STOP
                if self.swap is not None and hasattr(self.swap, "side_step"):
                    self.swap.side_step = self._v100_home_early          # (252) the V100 residents come home BESIDE the put-back's ring fill
                if getattr(self, "lb_epbuf", None) is not None and self.swap is not None:
                    # formhp-pf2b-epbuf-1123 (70): the swap saves the displaced rows into the episode buffer and loads them back; it ends the buffer after its put-back
                    try:
                        self.swap.epbuf_fn = self.lb_epbuf.get
                        self.swap.epbuf_release = (lambda _r=self: _lb_epbuf_end(_r, "after the put-back"))
                    except Exception:  # noqa: BLE001 -- a swap without the attributes (the multi-sender form): the buffer is simply not used
                        pass
            except Exception as exc:  # noqa: BLE001 -- XferRefused and friends: a refusal by name
                if type(exc).__name__ == "RowsPending":
                    # formhp-pf5l2-1113: the rows booked for this episode are not mapped yet -- the build is asked again at the next forward (an event, never a clock), at most ROWS_WAIT_EVENTS times
                    self._rows_wait = int(getattr(self, "_rows_wait", 0)) + 1
                    if self._rows_wait <= ROWS_WAIT_EVENTS:
                        return False
                    # pf5l3h-1114 (no room is no refusal): the rows that are mapped hold what they hold, the OVERHANG is streamed (CPU-tier rows, the cold stream) -- the build goes on at once
                    self._rows_stream = True
                    logger.info("%s episode=%d: the booked rows were not mapped within %d events (%s): the place swap is built with the rows there are, the overhang is STREAMED", MARK, getattr(self, "episode", "-"), ROWS_WAIT_EVENTS, str(exc)[:160])
                    return False
                self.refuse(f"place swap refused: {type(exc).__name__}: {str(exc)}", degrade=self._stage_cards(SWAP_CARDS) if "XferRefused" in type(exc).__name__ else None)
                return False
            if self.swap is not None and getattr(self.ep, "rows_episode", None) is not None:
                # pf5l3b-1113: the episode's rows booking (ROWS-BOOK) is released only after this swap wrote its moved experts back and gave the host rows back (PlaceSwap._returned)
                self.ep.rows_swap = self.swap
                from flliper.srt import formhp_pf2b_gate as _gt1

                self.swap.on_returned = lambda ep=self.ep: _gt1.rows_release(ep, force=True)
            if self.swap is None:
                self.phase = "lend" if self.layout is not None else "arm"   # no dense move needed (every stage card already holds its range)
                return True
            if hasattr(self.swap, "place"):
                self.swap.episode = int(self.episode)     # formhp-pf2b-layerbound-1121: the layer-bound swap writes nothing before the ARM (``_arm``: place)
                _lb_fill_ahead(self)                      # (115) its ring fills are read into the ring from now on
        try:
            self.swap.step()
        except Exception as exc:  # noqa: BLE001
            # z1b22-1115 (boot Z1B21 Z.61171: "place swap step: RuntimeError: value cannot be converted to type int without overflow" -- refuse() logs no traceback, so the line in the code was unknown): the
            # traceback of an exception of the swap's step once per kind of exception and message (diagnosis only, the refusal is unchanged)
            key = (type(exc).__name__, str(exc)[:120])
            if key not in _STEP_TB_SAID:
                _STEP_TB_SAID.add(key)
                logger.warning("%s episode=%s place swap step raised (traceback once per kind): %s: %s", E2.MARK, getattr(self, "episode", "-"), type(exc).__name__, str(exc)[:240], exc_info=True)
            self.refuse(f"place swap step: {type(exc).__name__}: {str(exc)}")
            return False
        if not self.swap.ready:
            return False
        self.phase = "lend" if self.layout is not None else "arm"
        return True

    def _write_manifests(self, bw: Any) -> Optional[str]:
        """Before ARM: the place swap's dense manifest of every TP stage card into its window (formhp_pf2b_boot.BootWindows.write_manifest)."""
        man = manifests(self.order, self.swap, self._tpw())
        if not man:
            return None
        w = getattr(bw, "write_manifest", None)
        if w is None:
            return "no dense-manifest writer (formhp_pf2b_boot.BootWindows.write_manifest)"
        try:
            for r, b in man.items():
                w(r, b)
        except Exception as exc:  # noqa: BLE001
            return f"dense manifest not written: {type(exc).__name__}: {str(exc)}"
        return None

    # -- PF2b regions per episode (formhp_pf2b_epreg): lend -> open (side thread) -> LEND -> ack -> map (side thread) -> ARM -----------------
    def _plan_v100_ranks(self) -> frozenset:
        """pf2bfix2-1110 (1): the V100 ranks this plan USES (a stage with layers). A plan of 5090 + 3080s uses none."""
        plan = getattr(self, "plan", None)
        return frozenset(int(OR.RANKS[s.card]) for s in (getattr(plan, "stages", None) or ()) if s.card in V100_CARDS and int(getattr(s, "layers", 1)) > 0)

    def _tpw(self) -> int:
        """The TP ranks of the episode = the TP GROUP's size as the boot config knows it (``EpisodeConfig.tp_world``, from the group at boot_open --
        the same number on every rank); the exchange geometry's world (host + every card of the plan, V100s too) is never the TP size."""
        env = getattr(self, "env", None)
        try:
            cfg = env.boot() if env is not None and env.boot is not None else None
            n = int(getattr(cfg, "tp_world", 0) or 0)
        except Exception:  # noqa: BLE001
            n = 0
        return n if n > 0 else int(getattr(env, "tp_world", 3) or 3)

    def _region_openers(self) -> frozenset:
        """S5a: the ranks outside the TP group whose handshake says they OPEN their region at the LEND, exactly as a 3080 does (``pf2b_lease`` = 1 and
        ``pf2b_lease_ver`` >= 2: formhp_pf2b_order.opens_region -- a fact of the peer's tree). A seat without the field is no owner."""
        src = self.env.v100_replies
        try:
            reps = src() if src is not None else None
        except Exception:  # noqa: BLE001 -- no readable replies: no V100 owner
            reps = None
        return frozenset(int((r or {}).get("rank", -1)) for r in (reps or ()) if OR.opens_region(r))

    def _owner_ranks(self) -> Tuple[int, ...]:
        """S5a (Ein Code): the ranks that have a region this episode = the TP ranks + every other seat of the geometry that opens its region at the LEND
        (the stage sender needs a window view of EVERY owner of the multi-sender geometry) + a seat the plan USES (it is refused by name at the LEND when it
        does not open one). ``FLLIPER_FORMHP_PF2B_V100_OWNER=0``: the TP ranks only (a plan with such a stage is then refused by name)."""
        from flliper.srt import formhp_pf2b_epreg as _epr

        _lb = _lb_stage_ranks([(s.card, int(s.l0), int(s.l1)) for s in (getattr(getattr(self, "plan", None), "stages", None) or ())])
        if _lb is not None:
            return tuple(sorted(_lb))     # formhp-pf2b-layerbound-1121: a region for the stage cards only (see _episode_owners)
        e = self.env
        tpw = self._tpw()
        # z1b26-1115 (boot Z1B25 Z.47908 / 48xxx "regions not lent ... card 3: household refused 323 MiB" at episodes 5 / 7 / 9 whose plan used 5090 + 3080a + 3080b only): in the member world the V100 ranks are TP ranks
        # (``tp_world`` = 5) and were owners -- with a region, a lease at the Hauptverteiler (card 3: no live free reading, no peer lend path) -- although PF2b names no stage on them and their seatless reply
        # (LA14f) says they serve no owner service and open no region. Such a rank is no owner of this episode (the plan's own ranks stay).
        used = self._plan_v100_ranks()
        try:
            from flliper.srt import formhp_pf2b_boot as _bt

            _reps = (e.v100_replies() if e.v100_replies is not None else None) or ()
            seatless = set(_bt.seatless_ranks(_reps)) - set(used) - {HOST_RANK}
        except Exception:  # noqa: BLE001 -- no readable replies: every TP rank as before
            seatless = set()
        tp = tuple(r for r in range(tpw) if r not in seatless)
        if not _epr.v100_owner_on():
            return tp
        cap = self._region_openers()
        ms_owners = getattr(e.ms, "owners", None)
        every = {int(r) for r in ms_owners if int(r) >= tpw} if ms_owners is not None else set(cap) | set(used)
        return tp + tuple(sorted(r for r in every | set(used) if (r in cap or r in used) and r not in tp))   # z1b26-1115: ``not in tp`` -- a used member rank that is already a TP rank was listed twice

    @staticmethod
    def _card_of(rank: int) -> str:
        return card_of_rank(int(rank))

    def _grant_ranks(self) -> List[int]:
        """The ranks the LEND grants a region: every owner with parts but the host (S5a: the V100 owners too)."""
        lay = self.layout
        if lay is None:
            return []
        return [r for r in range(int(lay.world)) if r != HOST_RANK and lay.total(r) > 0]

    def _bulk_bytes(self) -> Dict[int, int]:
        """S5a: the ``bulk`` lane of every V100 owner whose dense weights stream this episode = one lane per V100 SEGMENT (formhp_pf2b_swapbuild.
        bulk_lane_bytes); the lanes sit in the V100's own region, behind its lease part, freed with it at FREED."""
        n: Dict[int, int] = {}
        for s in getattr(self.plan, "stages", None) or ():
            if streams_dense_weights(s.card) and int(getattr(s, "layers", 1)) > 0:
                n[int(OR.RANKS[s.card])] = n.get(int(OR.RANKS[s.card]), 0) + 1
        if not n:
            return {}
        from flliper.srt import formhp_pf2b_swapbuild as _sb

        lane = int(_sb.bulk_lane_bytes())
        return {r: k * lane for r, k in n.items()}

    def _v100_check(self) -> Optional[str]:
        """The V100 seats' capability, asked ONLY of what the plan uses (pf2bfix2-1110 (1); before, every episode was refused while any V100 seat had no
        stage service -- also a 5090 + 3080 plan that touches no V100, the 7xc3 line "v100 peer without stage"):
          * a seat the plan USES must speak STAGE (``pf2b_stage`` = 1), answer LEND and (END2) write verdicts -- as before;
          * a seat the plan does NOT use only has to take the broadcast records without a stage service: the peer says so (``pf2b_unused_ok`` = 1: it
            acks LEND / GO / END and an ARM that names no segment of its rank) or it runs the service (``pf2b_stage`` = 1). A peer tree of before that
            would NACK the ARM is refused by name (update the peer tree). The line says which seats were skipped."""
        e = self.env
        reps = None
        if e.v100_seats > 0:
            reps = e.v100_replies() if e.v100_replies is not None else None
            if reps is None:
                return "v100 peer without stage (no peer replies registered: formhp_v100_host.pf2b_peer_replies)"
            used = self._plan_v100_ranks()
            # a reply that names no rank cannot be told apart from a used seat: it is checked like one (the conservative, old reading)
            mine = [r for r in reps if int((r or {}).get("rank", -1)) in used or int((r or {}).get("rank", -1)) < 0]
            rest = [r for r in reps if r not in mine]
            if used and not any(int((r or {}).get("rank", -1)) < 0 for r in reps):
                lost = sorted(used - {int((r or {}).get("rank", -1)) for r in mine})
                if lost:
                    return f"v100 peer without stage (no reply of rank {','.join(map(str, lost))} that the plan uses)"
            bad = [str((r or {}).get("rank", "?")) for r in rest
                   if not (_flag(r, "pf2b_stage") or _flag(r, "pf2b_unused_ok"))]
            if bad:
                return (f"v100 peer rank {','.join(bad)} (not used by this plan) neither runs the stage service nor takes the records without one "
                        "(handshake pf2b_stage != 1 and pf2b_unused_ok != 1: its ARM would be refused) -- update the peer tree")
            if mine:
                ok, why = OR.v100_capable(mine)
                if not ok:
                    return why
                if self.layout is not None:
                    ok, why = OR.v100_lease_capable(mine)
                    if not ok:
                        return why
            if not self._v100_said:
                self._v100_said = True
                logger.info("%s episode=%d V100 check: plan uses %s; unused seats %s %s (pf2bfix2-1110: only the cards the plan uses must run the stage service)",
                            MARK, self.episode, sorted(used) or "no V100", sorted(int((r or {}).get("rank", -1)) for r in rest) or "none",
                            "take the records without a service" if rest else "-")
            reps = mine
            if hasattr(self, "_tpw"):
                # S5a: a seat outside the TP group that holds a region of this episode (an owner, used by the plan or not) is a grantee of the LEND and answers
                # FREED / KEPT on the END2 board like a 3080 -- the END2 capability is asked of it too (else the host would wait for a verdict nobody writes)
                own_v = {int(r) for r in (getattr(self, "owners", ()) or ()) if int(r) >= self._tpw()}
                reps = list(mine) + [r for r in (e.v100_replies() or ()) if int((r or {}).get("rank", -1)) in own_v and r not in mine]
        return self._decide_end2(reps) if self.layout is not None else None

    def _v100_window_needs_end2(self) -> Optional[str]:
        """v100lend-host-1110 (lazy follow-up 27dd374f8): a per-episode V100 window is freed only behind the QUORUM of every writer's STOP word on the END2 board (``End2Page.quorum``:
        the host, the owners of the lease part, the plan's neighbours). Without END2 nobody writes a STOP word, the window would stay pending / kept for ever and the next episode would
        have to take it again. So an episode whose plan USES a V100 stage runs only as END2 -- else a named refusal before any record (the episode runs today's path)."""
        v_owner = any(int(r) >= (self._tpw() if hasattr(self, "_tpw") else 3) for r in (getattr(self, "owners", ()) or ()))
        if getattr(self, "layout", None) is None or getattr(self, "end2", False) or not (EpisodeRun._plan_v100_ranks(self) or v_owner):
            return None
        return ("v100 stage window needs END2: the V100 frees its per-episode window only behind every writer's STOP word on the END2 board, and this episode is not END2 "
                f"(FLLIPER_FORMHP_PF2B_END2={'on' if E2.on() else 'off'}, END2 page {'present' if E2.page() is not None else 'missing'})")

    def _decide_end2(self, reps: Any) -> Optional[str]:
        """H0 (A12.4), once per episode before the LEND: the episode is END2 when the switch is on, the board carries the page (this process is
        its rank 0) and every V100 seat answers ``pf2b_end2 = 1``. The switch on and a seat without the capability: a NAMED refusal before any
        record (the episode then runs today's path). No page: the A11 + B1 path, said once."""
        self.end2 = False
        if not E2.on():
            return None
        if E2.page() is None or E2.rank() != HOST_RANK:
            if not _END2_NOPAGE[0]:
                _END2_NOPAGE[0] = True
                logger.warning("%s OFF: no END2 page on this board (rank %s) -- the episodes' END is the A11 + B1 one (ack fence)", E2.MARK, E2.rank())
            return None
        if self.env.v100_seats > 0:
            ok, why = OR.v100_end2_capable(reps or ())
            if not ok:
                return why
        self.end2 = True
        return None

    def _excluded_check(self) -> Optional[str]:
        """Review M3: a card taken out of PF2b after ERROR_LIMIT ERRORs this boot refuses the episode BEFORE any record (named; decode unaffected)."""
        from flliper.srt import formhp_pf2b_stages as _st

        ex = _st.pf2b_excluded()           # the ONE mapping the planner reads too
        if not ex:
            return None
        cards = {s.card for s in self.plan.stages}
        if self.layout is not None:
            cards |= {card_of_rank(r) for r in range(int(self.layout.world)) if self.layout.total(r) > 0}
        hit = sorted(c for c in cards if c in ex)
        return f"card {','.join(hit)} excluded from PF2b ({ex[hit[0]]}) -- until the process restarts" if hit else None

    def _reset_failed(self) -> Optional[str]:
        """End2-v3 §3: the next episode starts (LEND, the first record, precedes its ARM): the cards that FAILED since the last episode are named
        ERROR-RESET (never a zeroed word: FAILED(e) binds episode e and is without effect for e' > e). The check is not blocking: the work the host
        retained from the failed episode must have FINISHED (``query()`` of its retained events) -- else the episode is refused by name (None = go)."""
        if not _PENDING_RESET:
            return None
        # review P4: ONLY events recorded behind the failed episode's work are asked (a stream query would carry later work -- a false clean=0 -- and
        # a never-recorded event answers query() == True -- a false clean=1). A failed episode that left NO recordable event is clean=0 for good, named.
        clean, why = True, ""
        for ent in _RETIRED:
            if ent.get("unrecorded"):
                clean, why = False, "episode %d of this host left no recorded event behind its work (clean=0 for good)" % int(ent.get("episode", 0))
            for item in ent.get("events", ()):
                ev, rec = item if isinstance(item, tuple) else (item, True)
                if not rec:
                    clean, why = False, "episode %d of this host has an event that was never recorded (clean=0 for good)" % int(ent.get("episode", 0))
                elif not bool(getattr(ev, "query", lambda: True)()):
                    clean = False
                    why = why or "episode %d of this host still has unfinished work (its retained events have not fired)" % int(ent.get("episode", 0))
        for r, fe in sorted(_PENDING_RESET.items()):
            logger.warning("%s ERROR-RESET card=%s rank=%d failed_episode=%d at_episode=%d clean=%d errors_this_boot=%d/%d", E2.MARK, card_of_rank(r), r,
                           fe, self.episode, int(clean), _ERRORS.get(card_of_rank(r), 0), ERROR_LIMIT)
        if not clean:
            for r in sorted(_PENDING_RESET):
                note_error(r, self.episode)         # P4.3: a clean=0 refusal counts per (card, episode) -- a hanging card is out after at most 3 episodes
            return why
        _PENDING_RESET.clear()
        return None

    def _v100_bdfs(self) -> Dict[int, str]:
        """rank -> BDF of every V100 owner of this episode (S5a: a plan's V100 stage card, and every other V100 seat that opens a region) from the join's
        replies."""
        e = self.env
        mine = {int(r) for r in self.owners if int(r) >= self._tpw()} | {int(OR.RANKS[s.card]) for s in self.plan.stages if s.card in V100_CARDS}
        if not mine or e.v100_replies is None:
            return {}
        out = {}
        for rp in e.v100_replies() or ():
            r = int((rp or {}).get("rank", -1))
            if r in mine and (rp or {}).get("bdf"):
                out[r] = str(rp["bdf"])
        return out

    def _lend(self) -> None:
        """Phase "lend" (an event): the V100 capability first (no record before), the lease of every TP card in ONE decision, the host's own
        region queued on the side thread (alloc + zero + export + holds never on the forward thread)."""
        from flliper.srt import formhp_pf2b_epreg as _epr
        from flliper.srt import formhp_pf2b_lease as _ls

        e = self.env
        why = self._v100_check()
        if why:
            self.refuse(why)
            return
        why = self._v100_window_needs_end2()    # v100lend-host-1110: after ``_v100_check`` decided END2 for this episode (it sets ``self.end2``)
        if why:
            self.refuse(why)
            return
        why = self._excluded_check()
        if why:
            self.refuse(why)
            return
        why = self._reset_failed()
        if why:
            self.refuse(why)
            return
        if e.control is None:
            self.refuse("no control channel")
            return
        cfg = e.boot()
        v100 = self._v100_bdfs()
        v_owners = [int(r) for r in self.owners if int(r) >= self._tpw()]
        missing = sorted(set(self._card_of(r) for r in v_owners if r not in v100))
        if missing:
            self.refuse(f"v100 BDF unknown for {','.join(missing)} (the join's replies carry none)")
            return
        tp_missing = [r for r in range(self._tpw()) if self.layout.total(r) > 0 and not cfg.bdfs.get(r)]
        if tp_missing:
            self.refuse(f"TP rank BDF unknown for {tp_missing} (boot gather, formhp_pf2b_boot.boot_open)")
            return
        self.lease_log = _ls.LeaseLog(self.episode)
        self.lender = _ls.lender_for(self.booking, episode=self.episode, haus_get=e.haus_get)
        _ls.on_line(self.lender)
        res = self.lender.lend(self.lease_need, rows=int(self.plan.width), why=f"pf2b episode {self.episode} regions")
        if not res.ok:
            self.lender = None
            # pf5l3h-1114 (#11, no room is no refusal): the card whose region the household did not give drops out of the plan (the lender names it); a reason without
            # a card drops every stage card -- the 5090's own prefill. The attempt ends, the gate re-plans, a new attempt starts (PF5L3g).
            import re as _re2

            _m2 = _re2.search(r"card (\d+):", str(res.reason))
            self.refuse(f"regions not lent: {res.reason}", degrade=(self._drop_for_card(int(_m2.group(1))) if _m2 else self._stage_cards(("3080a", "3080b") + tuple(V100_CARDS))) or None)
            return
        for c, ls in res.leases.items():
            self.lease_log.note(c, "lend", ls.ms, ls.mib)
        writers = _epr.writers_of(HOST_RANK, self._tpw(), v100, cfg.bdfs)
        lay, epi = self.layout, self.episode
        self._writers_v100 = v100
        self.host_open_due = (cfg, lay, writers, epi)
        host_lease = res.leases.get(_ls.HOST_CARD)
        if host_lease is not None and getattr(host_lease, "via", "") == "host-extra" and float(getattr(host_lease, "mib", 0.0)) > 0.0:
            # review-pf2b-epreg-1109 B3: the 5090's region is an EXTRA of the running episode -- the household knows it only from the chunk
            # room's NEXT ask; the region opens after that ask read it (never allocated before the household saw its MiB)
            from flliper.srt import formhp_pf2b_book as _pb

            self.extra_gen = _pb.extra_grant_gen()      # A12.8 B3: the region opens after an ask that read AND covered it, never at a mere read
        else:
            self._open_host_region()
        self.phase = "lendopen"

    def _open_host_region(self) -> None:
        from flliper.srt import formhp_pf2b_epreg as _epr

        due, self.host_open_due = self.host_open_due, None
        if due is None:
            return
        cfg, lay, writers, epi = due
        self.region_fut = _side_pool().submit(lambda: _epr.host_open(cfg, lay, writers, episode=epi))

    def _lendopen(self) -> bool:
        from flliper.srt import formhp_pf2b_epreg as _epr

        if self.own is None:
            if self.host_open_due is not None:
                from flliper.srt import formhp_pf2b_book as _pb

                g = _pb.extra_granted(int(self.extra_gen))
                if g is None:
                    return False          # the chunk room has not asked the household with the region yet (the next room decision)
                if not g:
                    # A12.8 B3: asked, not granted -- the region stays CLOSED; the next ask counts
                    self.uncovered += 1
                    self.extra_gen = _pb.extra_grant_gen()
                    # (446) ... for LENDOPEN_MAX_S: an attempt whose region is never covered ends by name instead of standing beside today's path
                    now = time.monotonic()
                    t0 = getattr(self, "_uncov_t0", None)
                    if t0 is None:
                        self._uncov_t0 = now
                    elif lendopen_max_s() > 0 and (now - float(t0)) > lendopen_max_s():
                        self.refuse(lendopen_refusal(now - float(t0), int(self.uncovered), _pb.extra_grant_info(), _pb.extra_grant_wait()))
                    return False
                self._open_host_region()
                return False
            fut = self.region_fut
            if fut is None or not fut.done():
                return False
            self.region_fut = None
            try:
                self.own = fut.result()
            except Exception as exc:  # noqa: BLE001 -- named, today's path (the leases go back in _release)
                self.refuse(f"host region not opened: {type(exc).__name__}: {str(exc)}")
                return False
            self.lease_log.note(HOST_RANK, "hold", self.own.hold_ms)
        e, cfg, lay = self.env, self.env.boot(), self.layout
        cards = self._card_cells(cfg)
        grants = {r: lay.total(r) for r in self._grant_ranks()}
        regions = [OR.RegionCell(HOST_RANK, int(w), int(o), lay.total(HOST_RANK)) for w, o in sorted(self.own.offsets.items())]
        lp = lay.part(HOST_RANK, "lease")
        try:
            cells = OR.lend_cells(self.episode, grants, cards, regions, lease_offset=int(lp.offset), lease_slot=_epr.LEASE_SLOT)
        except Exception as exc:  # noqa: BLE001
            self.refuse(f"LEND record: {type(exc).__name__}: {str(exc)}")
            return False
        why, job = OR.host_send(e.control, e.live_map, OR.OP_LEND, self.episode, cells)
        if why:
            return False   # the channel is busy (a record still out): asked again at the next event
        self.lend_job, self.t_lend = job, time.perf_counter()
        self._lease_cap_lines(grants)
        logger.info("%s LEASE episode=%d ranks=%s grants_mib=%s owners=%s (S5a: every owner is granted its region the same way, a V100 included)", _epr.MARK,
                    self.episode, ",".join(str(r) for r in sorted(grants)), ",".join(f"{r}:{grants[r] / float(1 << 20):.1f}" for r in sorted(grants)),
                    ",".join(str(r) for r in self.owners) or "-")
        self.phase = "lendwait"
        return True

    def _lease_cap_lines(self, grants: Mapping[int, int]) -> None:
        """formhp-roomoom-1110 / S5a (patch of B), a COUNTING instrument (no decision, nothing refused): per granted rank the LEND size against the
        Hauptverteiler's Live-Deckel (``BOSS.live_cap_mib(rank)`` = the driver's free at this event - the hard floor). The grant itself is the booking's (``pass_start`` caps what it counts
        as free; the rest comes from the victims) -- this line is the boot evidence that a region is not bigger than what the card really has: ``ok`` | ``over`` (counted:
        ``lease_cap_over``) | ``nocap`` (no live reading of this card). Never raises."""
        try:
            from flliper.srt import formhp_vram_haus as _vh

            for r in sorted(grants):
                g = float(grants[r]) / float(1 << 20)
                cap = _vh.BOSS.live_cap_mib(int(r))
                verdict = "nocap" if cap is None else ("over" if g > float(cap) + 1e-6 else "ok")
                if verdict == "over":
                    _vh.BOSS._count("lease_cap_over")
                self.lease_cap[int(r)] = verdict
                logger.info("FORMHP-PF2B LEASE-CAP episode=%d rank=%d grant=%.1f live_cap=%s %s (counted, never a refusal: the booking decided)", self.episode, int(r), g,
                            "-" if cap is None else f"{float(cap):.1f}", verdict)
        except Exception as exc:  # noqa: BLE001 -- an instrument
            logger.warning("FORMHP-PF2B LEASE-CAP not written: %s: %s", type(exc).__name__, str(exc)[:120])

    def _card_cells(self, cfg: Any) -> List[Any]:
        from flliper.srt import formhp_pf2b_epreg as _epr

        out = []
        bd = dict(cfg.bdfs)
        bd.update(getattr(self, "_writers_v100", {}) or {})
        for r, b in sorted(bd.items()):
            dom, word = _epr.pack_bdf(b)
            out.append(OR.CardCell(int(r), dom, word))
        return out

    def _lendwait(self) -> bool:
        from flliper.srt import formhp_pf2b_epreg as _epr

        st = OR.host_state(self.env.control, self.lend_job)
        if st == "pending":
            return False
        if st == "nacked":
            self.refuse("LEND refused by a peer (NACK): its region did not open")
            return False
        ack_ms = (time.perf_counter() - self.t_lend) * 1e3
        e, cfg, lay, own, epi = self.env, self.env.boot(), self.layout, self.own, self.episode
        ranks = self._grant_ranks()
        for r in ranks:
            self.lease_log.note(r, "ack", ack_ms)
        bdfs = dict(getattr(self, "_writers_v100", {}) or {})
        def _first_map():
            map_pin_inject()                     # (444) a test's failed registration (nothing without the switch)
            return _epr.host_map(cfg, lay, own, episode=epi, ranks=ranks, bdfs=bdfs)

        self.region_fut = _side_pool().submit(_first_map)
        self.phase = "mapwait"
        return True

    def _map_again(self, exc: BaseException) -> bool:
        """formhp-pf2b-replywait-1125 (233): a peer's reply slot was EMPTY when the host read it -- the map is asked again on the side
        thread (after ``MAP_RETRY_STEP_S`` x the try), at most ``MAP_RETRY_MAX`` times / ``MAP_RETRY_S`` seconds; then the refusal of before.

        Z1D34 (632dbde29e), episode 5: "HOST sent LEND episode=5 cells=14 job=20", "EPREG card=3080a ... LENT", "card=3080b
        ... LENT", "card=v100a episode=5 LENT region=125.2 MiB" -- and in the same second "episode=5 refused: peer regions not mapped:
        ValueError: FORMHP-PF2B-EPREG: reply slot empty (magic 0x0)": the order read as acked before v100b's reply stood (a V100 seat
        acks from its wait thread; its region opens beside it). The request went today's way, 44.9 s instead of ~33 (also once in
        Z1D33). A reply that is not there yet is no refusal; a torn one, one of another episode or a wrong size still is, at once."""
        from flliper.srt import formhp_pf2b_epreg as _epr

        if is_host_pin_oom(exc) and map_pin_retry_on():
            return self._map_again_pin(exc)      # (444) the host could not register a peer region: room first, then the map again
        if not isinstance(exc, _epr.ReplyEmpty) or not map_retry_on():
            return False
        now = time.perf_counter()
        n = int(getattr(self, "_map_tries", 0)) + 1
        t0 = float(getattr(self, "_map_t0", 0.0) or now)
        if n > MAP_RETRY_MAX or (now - t0) > MAP_RETRY_S:
            return False
        self._map_tries, self._map_t0 = n, t0
        MAP_RETRY_STATS["again"] += 1
        cfg, lay, own, epi = self.env.boot(), self.layout, self.own, self.episode
        ranks = self._grant_ranks()
        bdfs = dict(getattr(self, "_writers_v100", {}) or {})
        wait = MAP_RETRY_STEP_S * n

        def _again():
            time.sleep(wait)                     # the side thread's, never the scheduler's
            return _epr.host_map(cfg, lay, own, episode=epi, ranks=ranks, bdfs=bdfs)

        self.region_fut = _side_pool().submit(_again)
        logger.info("%s episode=%d LEND reply not there yet (%s) -- the map is asked again in %.0f ms on the side thread (try %d of %d, "
                    "%.0f ms since the first; %s=0 = the refusal at once; formhp-pf2b-replywait-1125)", MARK, int(epi), str(exc)[:80],
                    wait * 1e3, n, MAP_RETRY_MAX, (now - t0) * 1e3, MAP_RETRY_ENV)
        return True

    def _map_again_pin(self, exc: BaseException) -> bool:
        """formhp-pf2b-mappin-1201 (444): the host's registration of a peer region failed for HOST memory -- the host account's givers are
        asked for room and the map runs again on the side thread, at most ``PIN_RETRY_MAX`` times; then the refusal of before.

        Z1E71 (01c3a00fbc) 01.12., a fresh prefill of 785 842 tokens, the third long session of the boot: "episode=4 refused: peer
        regions not mapped: Bar1Unavailable: cudaHostRegister -> cudaError 2 (... cudaErrorMemoryAllocation ...)" -- MemAvailable 2428 MiB,
        380 MiB above the host account's floor, and 3 s LATER "KVELASTIC RESERVE HOST-GIVE: ... 434 standby row(s) = 1144 MiB ... go back to
        the OS". The request went today's way: 309.1 s instead of 219 (the re-prefill at the YaRN crossing 3 -> 4 the same way, 310.6 s).
        The host stands at its floor by design (the elastic posts fill it, the givers hand back below it): a registration that fails there
        is "not yet", not a refusal -- ``host_map`` undoes what it mapped before it raises, so the map can simply run again."""
        from flliper.srt import formhp_pf2b_epreg as _epr

        n = int(getattr(self, "_pin_tries", 0)) + 1
        if n > PIN_RETRY_MAX:
            return False
        self._pin_tries = n
        PIN_RETRY_STATS["again"] += 1
        cfg, lay, own, epi = self.env.boot(), self.layout, self.own, self.episode
        ranks = self._grant_ranks()
        bdfs = dict(getattr(self, "_writers_v100", {}) or {})
        wait = PIN_RETRY_STEP_S * n
        room = int(pin_retry_room_mib()) << 20

        def _again():
            freed = 0
            try:
                from flliper.srt import formhp_host_konto as _hk

                freed = int(_hk.konto().make_room(room, why=f"pf2b episode {int(epi)}: the host registration of a peer region failed (try {n})") or 0)
            except Exception:  # noqa: BLE001 -- no account: the wait alone
                pass
            PIN_RETRY_STATS["freed_mib"] += int(freed) >> 20
            time.sleep(wait)                     # the side thread's, never the scheduler's: the givers' hand-back is served by the scheduler's ticks
            return _epr.host_map(cfg, lay, own, episode=epi, ranks=ranks, bdfs=bdfs)

        self.region_fut = _side_pool().submit(_again)
        logger.warning("%s episode=%d MAP-PIN-RETRY: the host could not register a peer region (%s) -- the host account is asked for %d MiB, "
                       "the map runs again in %.0f ms on the side thread (try %d of %d; %s=0 = the refusal at once; formhp-pf2b-mappin-1201)",
                       MARK, int(epi), str(exc)[:110], room >> 20, wait * 1e3, n, PIN_RETRY_MAX, PIN_RETRY_ENV)
        return True

    def _mapwait(self) -> bool:
        fut = self.region_fut
        if fut is None or not fut.done():
            return False
        self.region_fut = None
        try:
            _fut_out = fut.result()
            if int(getattr(self, "_pin_tries", 0)) > 0 and not getattr(self, "_pin_said", False):
                self._pin_said = True
                PIN_RETRY_STATS["mapped_late"] += 1
                logger.warning("%s episode=%d MAP-PIN-RETRY: mapped at try %d (the host account handed back %d MiB so far this boot)", MARK,
                               int(self.episode), int(self._pin_tries), int(PIN_RETRY_STATS["freed_mib"]))
            self.replies, self.maps, self.windows = _fut_out
        except Exception as exc:  # noqa: BLE001 -- named: END CANCEL (the peers free their regions), today's path
            if self._map_again(exc):             # (233) an empty reply slot is "not yet", bounded
                return False
            self.refuse(f"peer regions not mapped: {type(exc).__name__}: {str(exc)}")
            return False
        if int(getattr(self, "_map_tries", 0)) > 0:
            MAP_RETRY_STATS["mapped_late"] += 1
        for r, (_size, _offs, hold_us) in self.replies.items():
            self.lease_log.note(r, "hold", float(hold_us) / 1e3)
        self.phase = "arm"
        return True

    def _region_cells(self) -> Tuple[List[Any], List[Any], List[Any]]:
        """ARM: every owner x writer region spec (the host's holds + every peer's reply), every part, every card."""
        from flliper.srt import formhp_pf2b_epreg as _epr

        lay = self.layout
        regs = [OR.RegionCell(HOST_RANK, int(w), int(o), lay.total(HOST_RANK)) for w, o in sorted(self.own.offsets.items())]
        for r, (size, offs, _h) in sorted(self.replies.items()):
            regs.extend(OR.RegionCell(int(r), int(w), int(o), int(size)) for w, o in sorted(offs.items()))
        parts = [OR.PartCell(*pc) for pc in _epr.part_cells(lay)]
        return regs, parts, self._card_cells(self.env.boot())

    def _v100_yield_state(self, rank: int) -> Optional[str]:
        """formhp-pf2b-v100yield-1126 (246): the state of card ``rank``'s YIELD room in the cascade (None: no such room -- the old way's states decide). The acks of
        sent records are read first (the LEND's ack arrives while this thread stands in the placement)."""
        try:    # never raises: a run without an environment / a cascade without the calls (tests, the old way) has no yield room -- the book alone decides
            drv = getattr(getattr(self, "env", None), "cascade", None)
            fn = getattr(drv, "peer_room_yield_step", None)
            if not callable(fn):
                return None
            fn(False)
            from flliper.srt.layers.moe.formhp_swap_cascade import _tier_of_card

            e = (getattr(drv, "_peer_room_req", None) or {}).get(int(_tier_of_card(int(rank))))
        except Exception:  # noqa: BLE001 -- unreadable: the book alone decides, as before
            return None
        return str(e.get("state")) if e and e.get("yield") else None

    def _v100_rooms_ready(self, lent: bool = False) -> Optional[bool]:
        """v100lend-host-1110 H8 (contract v2 §5.5 step 6): the ARM of a V100 stage goes out only when the room its booking lent has LANDED (the tail released: the ROWS LEND
        acked) -- the V100 pins its window at the ARM from the freed bytes (before: ``VramRefused``). True = every lending V100 is ``lent`` (or none lends), False = wait for the
        event (the cascade's next plan boundary), None = refused (the room failed / vanished). Reads the Hauptverteiler's book; never waits."""
        b = self.booking
        if b is None:
            return True
        try:
            from flliper.srt import formhp_vram_haus as _vh

            for s in self.plan.stages:
                if s.card not in V100_CARDS or int(getattr(s, "layers", 1)) <= 0:
                    continue
                r = int(OR.RANKS[s.card])
                g = (getattr(b, "grants", None) or {}).get(r)
                if g is None or float(getattr(g, "room_target_mib", 0.0) or 0.0) <= 0.0:
                    continue        # this card's ask needed no lent room (its own free carries the stage)
                if r not in _vh._V100 and not _vh.is_release_card(r):
                    continue        # no V100 household for this card (a test double / the household switch off): this booking started no room for it
                                    # ((221d): a world MEMBER with a release geometry gets a room like a seat -- its ARM waits for ``lent`` too)
                e = _vh.BOSS._peer_room.get(r)
                if e is None:
                    self.refuse(f"v100 room of {s.card} (rank {r}) is gone before it landed (the ROWS LEND was refused / the room failed): the episode runs without it", degrade=self._stage_cards(V100_CARDS))
                    return None
                if e.get("state") != "lent":
                    ys = EpisodeRun._v100_yield_state(self, r)
                    if ys == "lent":
                        continue        # (246) the ack was read in this step (the book follows at ``peer_room_landed``)
                    if ys == "want-yield" and not lent:
                        continue        # (246) a YIELD room: its residents stay until the placement -- nothing to wait for before it
                    if ys is not None and lent:
                        t0 = getattr(self, "_yield_t0", None)
                        if t0 is None:
                            self._yield_t0 = t0 = time.monotonic()
                        if time.monotonic() - t0 > V100_YIELD_LENT_S:
                            self.refuse(f"the V100 tail of {s.card} (rank {r}) was not lent within {V100_YIELD_LENT_S:.1f} s of the placement (its yield LEND is "
                                        f"'{ys}'): the episode runs without the V100 stages", degrade=self._stage_cards(V100_CARDS))
                            return None
                    return False
        except Exception as exc:  # noqa: BLE001 -- unreadable book: the V100's own VRAM check at the ARM decides (named)
            logger.warning("%s episode=%d v100 room state unreadable: %s: %s (the ARM goes on)", MARK, self.episode, type(exc).__name__, exc)
        return True

    @staticmethod
    def _vram_nack_text(nacks: Any) -> Optional[str]:
        """The named refusal of an ARM that a peer refused for VRAM (``expert`` word = NACK_VRAM 0x564D, ``capacity`` = need MiB, ``held`` = free MiB), None when no NACK is one.
        The same text for every card (a policy, not a card fault: this episode runs without that card's stage)."""
        got = [n for n in (nacks or ()) if int(n.get("expert", -1)) == 0x564D]
        if not got:
            return None
        return "; ".join(f"peer {int(n.get('peer', -1))} refused the ARM for VRAM (need {int(n.get('capacity', 0))} MiB, free {int(n.get('held', 0))} MiB, floor 400 MiB): "
                         "this episode runs without that card's stage" for n in got)

    def _arm(self, model_runner: Any = None, forward_batch: Any = None) -> None:
        e = self.env
        rr = self._v100_rooms_ready()
        if rr is not True:
            return              # False: a V100's room has not landed yet (asked again at the next event); None: refused
        segs = [(s.card, int(s.l0), int(s.l1)) for s in self.plan.stages]
        episodic = self.layout is not None
        if episodic:
            bw = self.windows
        else:
            # the emergency switch FLLIPER_FORMHP_PF2B_EPISODE_REGIONS=0: the boot windows, the plan must fit them
            why = self._region_plan(model_runner, forward_batch)
            if why:
                self.refuse(why)
                return
            bw = e.boot()
            try:
                from flliper.srt import formhp_pf2b_boot as _bt

                why = _bt.fits(self.region_plan, bw.specs)
            except Exception as exc:  # noqa: BLE001
                why = f"{type(exc).__name__}: {str(exc)[:120]}"
            if why:
                self.refuse(f"regions do not fit: {why}")
                return
        regs, parts, cards = self._region_cells() if episodic else ((), (), ())
        _kept_ranks: Tuple[int, ...] = tuple(getattr(self, "bulk_kept", ()) or ())      # an order built a second time for this attempt: the same answer
        try:   # (224) the V100 weight jobs whose payload stands on its card are not sent; the ARM names those ranks, the seat checks
            _jobs_all = list(getattr(getattr(self, "swap", None), "v100_jobs", ()) or ())
            if _jobs_all and getattr(self, "_v100_jobs_all", None) is None:
                _send, _kept = bulk_keep_split(_jobs_all)
                self._v100_jobs_all = _jobs_all
                if _kept:
                    self.swap.v100_jobs = _send
                    _kept_ranks = tuple(sorted(_bulk_job_key(j)[0] for j in _kept))
                    BULK_KEEP_STATS["kept"] += len(_kept)
                    logger.info("%s episode=%d BULK keep: the dense weights of %s stand on the card(s) from an earlier episode (%.0f MiB not sent; %d job(s) "
                                "still sent) -- the ARM names rank(s) %s, a seat that holds something else refuses by name (%s=0 = sent at every episode; "
                                "formhp-pf2b-bulkkeep-1125)", MARK, self.episode, ", ".join(f"{j.card}[{j.layers[0]},{j.layers[1]})" for j in _kept),
                                sum(int(j.payload_bytes) for j in _kept) / float(1 << 20), len(_send), list(_kept_ranks), BULK_KEEP_ENV)
                BULK_KEEP_STATS["sent"] += len(_send)
        except Exception as exc:  # noqa: BLE001 -- unknown: everything is sent, as before
            logger.warning("%s episode=%s BULK keep not decided (%s: %s): every payload is sent", MARK, getattr(self, "episode", "?"), type(exc).__name__, exc)
            if getattr(self, "_v100_jobs_all", None) is not None:
                try:
                    self.swap.v100_jobs = list(self._v100_jobs_all)
                except Exception:  # noqa: BLE001
                    pass
            _kept_ranks = ()
        self.bulk_kept = _kept_ranks
        try:
            self.order = OR.order_from_plan(segs, int(self.plan.width), 2, episode=self.episode, prefix0=int(getattr(self.ep, "prefix0", 0)),
                                            aux=bool(self.aux_ids), max_reqs=self.n_req, kv_depth=4,
                                            routes=OR.routes_for_v100(self.region_plan, self._tpw()), rest_tokens=self.rest,
                                            max_ctx=self.max_ctx, regions=regs, parts=parts, cards=cards,
                                            owners=getattr(self, "owners_ep", ()), bulk_kept=_kept_ranks,
                                            rope_stage=int(getattr(self, "rope_stage", 1) or 1), rope_inv=tuple(getattr(self, "rope_inv", ()) or ()),
                                            rope_mscale=float(getattr(self, "rope_mscale", 1.0) or 1.0), **_qsa_arm_args(self.plan, self.qsa_x))
        except Exception as exc:  # noqa: BLE001
            self.refuse(f"stage order: {exc}")
            return
        why = missing_routes(self.order, self.region_plan, self.aux_ids)
        if why:
            self.refuse(f"regions do not fit: {why}")
            return
        if hasattr(self.swap, "place") and not getattr(self.swap, "placed", False) and not getattr(self.swap, "begun", False):
            # formhp-pf2b-budgetfirst-1124 (136): what a stage card will refuse at its ARM is asked BEFORE the placement. Z1C47 (339a289feb),
            # a request of 142 458 tokens: "SWITCH place episode=22 ... place_ms=1301.2", then both cards "ARM refused: ... ARM step
            # stage budget: the episode needs 144513 KV token rows on the stage (max_ctx 142464), the limit FLLIPER_FORMHP_PF2B_STAGE_TOKENS is
            # 131072", "SWITCH back episode=22 ... back_ms=1890.5 ... why=refused" -- 3.2 s of placement and put-back for an episode that could
            # never begin. The same function, the same environment, on the host: a refusal here costs nothing.
            try:
                from flliper.srt import formhp_pf2b_stagesvc as _ssv

                _ssv.stage_budget(self.order)
            except Exception as exc:  # noqa: BLE001 -- the stage's own named refusal (or an unreadable budget: the cards decide, as before)
                if type(exc).__name__ == "_ArmRefused":
                    self.refuse(f"stage budget (asked on the host before the placement): {str(exc)}")
                    return
        if hasattr(self.swap, "place") and not getattr(self.swap, "placed", False):
            # formhp-pf2b-layerbound-1121: THE POINT OF NO RETURN. The experts of every stage card's layers go into its pool rows, its dense weights into the lent layers --
            # rows of the tier map now carry other bytes, so from here to READY no pass of today's path runs (``advance`` waits for the remaining events) and a failure puts
            # everything back before the pass goes on (``_release``). The peers are told IDLE so that a pre-armed round does not hold the ROWS record.
            if not getattr(self.swap, "begun", False):
                _nr = self.swap.place_ready()
                if _nr:
                    self.wait_note = f"layer-bound placement waits: {_nr}"
                    return              # asked again at the next event: nothing is written while the control channel cannot take the ROWS record
                _lb_quiet(True)
                self._lb_quieted = True
            try:
                if callable(getattr(self.swap, "place_begin", None)):
                    # formhp-pf2b-armearly-1124 (131): the first half (lend, 3080 <-> 3080, dense); where the ARM may go out before the rest it
                    # does -- the stage cards build their stage beside the card -> card writes and the ring fill (place_finish, behind the ARM below)
                    self.swap.place_begin()
                    if not self.swap.arm_early_ok():
                        self.swap.place_finish()
                else:
                    self.swap.place()
            except Exception as exc:  # noqa: BLE001 -- PoolRefused / LayerSwapRefused / a deadline: named, today's path
                logger.warning("%s episode=%d layer-bound placement failed: %s: %s", MARK, self.episode, type(exc).__name__, str(exc)[:400], exc_info=not isinstance(exc, (ValueError, TimeoutError)))
                self.refuse(f"layer-bound placement: {type(exc).__name__}: {str(exc)}")
                return
        if not getattr(self, "_manifests_done", False):
            why = self._write_manifests(bw)
            if why:
                self.refuse(why)
                return
            self._manifests_done = True
        if not episodic:
            why = self._v100_check()
            if why:
                self.refuse(why)
                return
        if e.control is None:
            self.refuse("no control channel")
            return
        # review H2: the host's OWN pf2b windows start the episode on zeros -- queued once on a side stream, the ARM goes
        # out only when the zeros have landed (polled per event, never a blocking wait on the forward thread; never the round stream, H1)
        if not getattr(self, "_zeroed", False):
            z = getattr(bw, "zero_own", None)
            if not callable(z):
                self.refuse("boot windows cannot zero the host's regions (zero_own)")
                return
            try:
                z(sync=False)
            except Exception as exc:  # noqa: BLE001
                self.refuse(f"host windows not zeroed: {type(exc).__name__}: {exc}")
                return
            self._zero_ev = getattr(bw, "zero_event", None)
            self._zeroed = True
        ev = getattr(self, "_zero_ev", None)
        if ev is not None and not ev.query():
            return   # the zeros are still in flight: asked again at the next event
        if self._v100_rooms_ready(lent=True) is not True:
            return   # (246) a V100's tail is not lent yet (its residents yield with the placement): the ARM pins the window from the freed bytes -- asked again
        why, job = OR.host_send(e.control, e.live_map, OR.OP_ARM, self.episode, OR.arm_cells(self.order))
        if why:
            return   # the channel is busy (a record still out): asked again at the next event
        self.arm_job = job
        self.arm_seq = int(getattr(e.control, "n_sent", 0) or 0)       # (208) the ARM's record number: the late seats' answer is asked by it
        self._arm_lazy_t0 = None
        if callable(getattr(self.swap, "place_finish", None)) and getattr(self.swap, "begun", False) and not getattr(self.swap, "placed", False):
            # (131) the placement's second half, while the stage cards build: a failure puts everything back (place_finish) and the refusal
            # cancels the ARM that is out (``refuse``: END_CANCEL)
            try:
                self.swap.place_finish()
            except Exception as exc:  # noqa: BLE001 -- LayerSwapRefused / a deadline: named, today's path
                logger.warning("%s episode=%d layer-bound placement (second half, the ARM is out) failed: %s: %s", MARK, self.episode, type(exc).__name__,
                               str(exc)[:400], exc_info=not isinstance(exc, (ValueError, TimeoutError)))
                self.refuse(f"layer-bound placement: {type(exc).__name__}: {str(exc)}")
                return
        self.phase = "armwait"


from flliper.srt.formhp_pf2b_program import EXTERNAL_CARDS as V100_CARDS, PARTNER_CARDS as SWAP_CARDS  # noqa: E402 -- formhp-pf2b-world-1121: derived from the world (were the pairs by name)


def v100_episodic_fixed_mib(plan: Any) -> Dict[int, float]:
    """formhp-pf2b-v100fixed-episodic-1126 (248): {rank: MiB} of the V100 stage layers of ``plan`` that lie OUTSIDE the boot's fixed cut
    (``FLLIPER_FORMHP_PF2B_FIXED_CUT``: those blocks stand for good inside the card's stage post, formhp_plan.v100_stage_mib). The seat builds the
    others' blocks at the ARM and drops them at the END (formhp_pf2b_compute_1cat.lb_pool_routed), ``formhp_plan.V100_FIXED_LAYER_MIB`` a layer --
    nothing booked them: a cut changed in the running server that gave a V100 more layers took 1.35 GiB a layer the household did not know of.
    {} with the fixed form or the episodic switch off, or for a card without a boot cut (its seat keeps what an ARM builds, as before). Never
    raises."""
    out: Dict[int, float] = {}
    try:
        from flliper.srt import formhp_pf2b_bootspec as _BS
        from flliper.srt import formhp_pf2b_lbpool as _LBP
        from flliper.srt import formhp_pf2b_v100fixed as _VF
        from flliper.srt import formhp_plan as _FP

        if not (_LBP.on() and _VF.on() and _VF.episodic_on()):
            return out
        cut = _BS.keep_cut()         # the layers that stand for good on each card (FIXED_KEEP inside FIXED_CUT; default the whole cut)
        for s in getattr(plan, "stages", ()) or ():
            if s.card not in V100_CARDS or int(s.l1) <= int(s.l0):
                continue
            rng = cut.get(str(s.card).lower())
            if not rng:
                continue
            n = sum(1 for l in range(int(s.l0), int(s.l1)) if not (int(rng[0]) <= l < int(rng[1])))
            if n:
                out[int(OR.RANKS[s.card])] = float(n * int(_FP.V100_FIXED_LAYER_MIB))
    except Exception as exc:  # noqa: BLE001 -- unreadable cut: nothing added (the seat's own VRAM check at the ARM refuses by name)
        logger.warning("%s the episode's own V100 stage layers were not priced (%s: %s)", MARK, type(exc).__name__, str(exc)[:160])
    return out


def streams_dense_weights(card: str) -> bool:
    """A card PROFILE fact (formhp_card_profile sm70: the dense weights stream into the card through its ``bulk`` lane and its stage runs under a graph pool;
    a 3080 gets them by the place swap and runs eager). The ONE place the host asks it -- the bulk lane's bytes and the ``pf2b_graph`` Posten hang on it."""
    return card in V100_CARDS


def _pool_pair_of(sb: Mapping[str, Any]) -> Tuple[float, float]:
    """R7 (review 11.11., Ein-Code-Boot-Stage): one stage's ``stage_bytes`` -> (boot-pool MiB, pending-rewire MiB). An unreadable value behaves
    like an absent one (0.0): the stage is NOT boot-captured and keeps today's planner path."""
    try:
        p = float(sb.get("pool_mib", 0.0) or 0.0)
    except (TypeError, ValueError):
        p = 0.0
    try:
        pend = float(sb.get("rewire_pending_mib", 0.0) or 0.0)
    except (TypeError, ValueError):
        pend = 0.0
    return p, pend


END_FENCE_ENV = "FLLIPER_FORMHP_PF2B_END_FENCE_S"


def end_fence_s() -> float:
    """The bound of the END fence (s): the control channel's own ack deadline (HostControl.verify: 10 s = "a peer never reached a round start
    or died"). ``FLLIPER_FORMHP_PF2B_END_FENCE_S``."""
    try:
        return max(0.1, float(os.environ.get(END_FENCE_ENV, "10")))
    except ValueError:
        return 10.0


def _wait_until(pred: Callable[[], Any], deadline_s: float) -> bool:
    """A SIDE-thread wait (never the scheduler / round thread): ``pred`` asked with a short growing gap (50 us -> 2 ms) until True or the
    deadline. No event exists for these (a STAGE ack posts no ack bell; a CUDA event has no host callback without a launch)."""
    t0, gap = time.monotonic(), 5e-5
    while True:
        try:
            if pred():
                return True
        except Exception:  # noqa: BLE001 -- an unreadable word counts as "not yet"
            pass
        if time.monotonic() - t0 > float(deadline_s):
            return False
        time.sleep(gap)
        gap = min(2.0 * gap, 2e-3)


def ack_fence(control: Any, writers: Optional[Sequence[int]] = None) -> Optional[Callable[[float], Tuple[bool, str]]]:
    """review-pf2b-epreg-1109 B1: the fence behind an END that just went out -- ``fence(deadline_s)`` -> (ok, why) is True once every seat of
    ``writers`` (ranks that write into the host's region; None = every peer seat, lazy V100 seats included) acked the END: its ack word reached
    the END's sequence number (``control.want`` right after the send), read with the bounded off-stream read (``ex._try_read_u32``: the C++
    read on this thread's own read stream, never the round's). A 3080 acks END after its stage teardown (the stage threads joined and the
    stage stream drained), a V100 after it unregistered the TP regions (A11) -- after the ack no write of that peer can land in the region.
    None = the channel has no such read (a test double, the Python read path): the caller frees without a fence (named once)."""
    try:
        want = int(control.want)
        lay, ex = control.layout, control.ex
        n_peers = int(lay.n_peers)
        rd = getattr(ex, "_try_read_u32", None)
        pf_on = getattr(ex, "_pf_on", None)
        is_cuda = bool(getattr(getattr(ex, "window", None), "is_cuda", False))
    except Exception:  # noqa: BLE001
        return None
    if rd is None or (is_cuda and (not callable(pf_on) or not pf_on())):
        if not _FENCE_SAID[0]:
            _FENCE_SAID[0] = True
            logger.warning("%s END fence: the control channel has no off-stream ack read -- episode regions are freed when the END went out "
                           "(unfenced)", MARK)
        return None
    seats = list(range(n_peers))
    if writers is not None:
        try:
            peers = sorted(int(p) for p in control.ex.geometry.peers)
            seats = [i for i, p in enumerate(peers) if p in set(int(w) for w in writers)]
        except Exception:  # noqa: BLE001 -- no geometry: every seat
            seats = list(range(n_peers))
    from flliper.srt.layers.moe.formhp_exchange import seq_not_older

    def fence(deadline_s: float) -> Tuple[bool, str]:
        left = set(seats)

        def done() -> bool:
            for s in sorted(left):
                v = rd(lay.ack_flag(s), 2e-3)
                if v is not None and seq_not_older(int(v), want):
                    left.discard(s)
            return not left

        if _wait_until(done, deadline_s):
            return True, ""
        return False, f"seats {sorted(left)} did not ack the END within {float(deadline_s):.1f} s"

    return fence


_FENCE_SAID = [False]
_END2_NOPAGE = [False]


def _stream_mark(own: Any) -> Any:
    """An event on this thread's current stream of the region's device (None on the CPU / without a region)."""
    t = getattr(own, "tensor", None) if own is not None else None
    if t is None or not getattr(t, "is_cuda", False):
        return None
    try:
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream(t.device))
        return ev
    except Exception:  # noqa: BLE001 -- no mark: the fence alone
        return None


def _own_event(own: Any) -> Tuple[Any, bool]:
    """formhp-pf2b-end2-1109 C1: an event (blocking) behind everything the host queued on this thread's current stream of the region's device, and the
    board bell as a host function behind it (``formhp_ack_bell.post_after_stream``) -> (event, posted behind the stream). (None, False) on the CPU /
    without a region. Never raises."""
    t = getattr(own, "tensor", None) if own is not None else None
    if t is None or not getattr(t, "is_cuda", False):
        return None, False
    try:
        from flliper.srt.layers.moe import formhp_ack_bell as _bell

        st = torch.cuda.current_stream(t.device)
        ev = torch.cuda.Event(blocking=True)
        ev.record(st)
        return ev, False        # J blocks on the event itself (review P5: no host function posting the board's semaphore)
    except Exception:  # noqa: BLE001 -- no event: the job then waits on nothing (the region's own stream is idle by construction on the CPU)
        return None, False


def _chain_event(chain: Any) -> Any:
    """An event (blocking) behind everything queued on an owner chain's stream; None on the CPU."""
    st = getattr(chain, "stream", None)
    if st is None or not getattr(chain, "cuda", False):
        return None
    ev = torch.cuda.Event(blocking=True)
    ev.record(st)
    return ev


def _stream_event(st: Any) -> Any:
    """An event (blocking) behind everything queued on ``st``; None for no / a CPU stream."""
    if st is None or not hasattr(st, "cuda_stream"):
        return None
    ev = torch.cuda.Event(blocking=True)
    ev.record(st)
    return ev


def _wait_ev(ev: Any, posted: bool = False) -> None:
    """Side job: sleep until ``ev`` fired -- the blocking ``synchronize`` of the (blocking) event itself, an event wait, never a poll and never a
    consumer of any semaphore (review P5)."""
    if ev is not None:
        ev.synchronize()


_POLL_SAID = [False]


def _end2_wait(pred: Callable[[], bool], warn: Callable[[], None]) -> Tuple[str, int]:
    """Side job J: wait for ``pred`` (reads of the board page only) -> ("bell"|"poll", wakes). J sleeps on its OWN semaphore with exactly ONE consumer:
    the END2 page's RANK BELL 0 (``note_stop`` of every other rank and the owners' FREED / KEPT post it; ``note_dead`` posts every rank) -- NEVER on
    the board's semaphore, which belongs to the A15 dispatcher (review P5: a second consumer steals the dispatcher's / the cascade's wake-ups and
    loses its own). ``_wait_until_sem``: drain -> check -> sem_wait, no period. No deadline: ONE WARN after :func:`end_fence_s`, then on -- never
    "free anyway". The bounded poll of before remains ONLY for a bell that does not exist or failed (``BellBroken``), named, counted."""
    from flliper.srt.layers.moe import formhp_ack_bell as _bell

    first = end_fence_s()
    page = E2.page()
    if page is not None:
        bell = _bell.Bell(page.sem_addr(HOST_RANK), keep=page)
        w0 = int(_bell.TOTALS["wakes"])
        try:
            if not _bell._wait_until_sem(pred, first, bell):
                warn()
                _bell._wait_until_sem(pred, math.inf, bell)
            return "bell", int(_bell.TOTALS["wakes"]) - w0
        except _bell.BellBroken:
            pass
    _POLL_FALLBACKS[0] += 1
    if not _POLL_SAID[0]:
        _POLL_SAID[0] = True
        logger.warning("%s wait=poll: the END2 rank bell 0 is absent or failed (BellBroken) -- the END2 quorum is asked from the side thread, 50 us "
                       "growing to 2 ms (counted as poll_fallback)", E2.MARK)
    if not _wait_until(pred, first):
        warn()
        _wait_until(pred, 1e9)
    return "poll", 0


_POLL_FALLBACKS = [0]

#: review M3: PF2b ERRORs per card this boot (a card whose drain / fence FAILED at an END2) and the cards taken out of PF2b after ERROR_LIMIT of them --
#: for the rest of the boot, with a line, never silently. Decode is not touched: only the PF2b episodes of that card are refused.
ERROR_LIMIT = 3
_ERRORS: Dict[str, int] = {}
_EXCLUDED: Dict[str, str] = {}
_COUNTED: Set[Tuple[str, int]] = set()        # (card, episode) already counted: the host's ONE scan counts each failure once
_PENDING_RESET: Dict[int, int] = {}           # rank -> the episode it FAILED, until the next episode's start names the reset
_RETIRED: List[Dict[str, Any]] = []           # work / regions / mappings of FAILED episodes, held with STRONG references for the rest of the boot


def card_of_rank(r: int) -> str:
    inv = {int(v): k for k, v in OR.RANKS.items()}
    return inv.get(int(r), f"rank{int(r)}")


def note_error(rank: int, episode: int, *, reset: bool = True, why: str = "its drain / fence failed: STOP withheld, its region KEPT") -> int:
    """A failed END2 of ``rank``'s card (end2-v3: from the host's ONE scan of the verdict words at the end of C2): counted once per (card, episode)
    and boot; the ERROR_LIMIT-th takes the card out of PF2b (named, the planner told). -> the card's count."""
    card = card_of_rank(rank)
    if (card, int(episode)) in _COUNTED:
        return _ERRORS.get(card, 0)
    _COUNTED.add((card, int(episode)))
    if reset:
        _PENDING_RESET[int(rank)] = int(episode)
    n = _ERRORS[card] = _ERRORS.get(card, 0) + 1
    logger.error("%s ERROR card=%s rank=%d episode=%d errors_this_boot=%d/%d (%s)", E2.MARK, card, int(rank), int(episode), n, ERROR_LIMIT, why)
    if n >= ERROR_LIMIT and card not in _EXCLUDED:
        _EXCLUDED[card] = f"{n} ERRORs this boot (episode {episode})"
        if card in V100_CARDS:
            scope = "no PF2b stage on this card"
        else:
            scope = "pf2b=off: card owns a TP region in every episode, so NO PF2b episode runs on any card"      # review P10: said as it is
        logger.error("%s EXCLUDED card=%s after %d ERRORs this boot: %s until the process restarts (decode and every other path unaffected)",
                     E2.MARK, card, n, scope)
        from flliper.srt import formhp_pf2b_stages as _st

        _st.set_pf2b_excluded(dict(_EXCLUDED))       # ONE call: the mapping planner and exec both read is replaced atomically (an immutable new object)
    return n


def excluded_cards() -> Dict[str, str]:
    from flliper.srt import formhp_pf2b_stages as _st

    return dict(_st.pf2b_excluded())


def reset_errors_for_tests() -> None:
    from flliper.srt import formhp_pf2b_stages as _st

    _st.set_pf2b_excluded({})
    _ERRORS.clear()
    _EXCLUDED.clear()
    _COUNTED.clear()
    _PENDING_RESET.clear()
    _RETIRED.clear()


def _fe_end2(run: "EpisodeRun") -> None:
    """FEATURE-EFFECT pf2b-end2, per episode: stop / quorum ms, kept, stuck, resend by ack / by tick, poll fallbacks."""
    try:
        from flliper.srt import feature_effect as fe

        fe.register("pf2b-end2", "stop_ms", 0.0, None, cost="kept+stuck", lower_is_better=True, physics_src="fence+unmap")
        fe.observe("pf2b-end2", float(run.end2_ms["c1"]))
        fe.observe("pf2b-end2", float(run.end2_ms["quorum"]), key="quorum_ms")
        fe.count("pf2b-end2", "episodes")
        if run.close_kept:
            fe.count("pf2b-end2", "kept")
        if run.stuck_n:
            fe.count("pf2b-end2", "stuck")
        if run.resend == "ack":
            fe.count("pf2b-end2", "resend_ack")
        elif run.resend == "tick":
            fe.count("pf2b-end2", "resend_tick")
        if run.wait_mode == "poll":
            fe.count("pf2b-end2", "poll_fallback")
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _close_late(fut: Any, env: HostEnv, episode: int) -> None:
    """An open / map job that was still running when its episode ended: what it built is freed when it lands (its done callback, the side
    thread) -- an OwnRegion closed, mappings undone. Never raises."""
    try:
        res = fut.result()
    except Exception:  # noqa: BLE001 -- nothing was built
        return
    try:
        cfg = env.boot() if env.boot is not None else None
        drv = cfg.driver() if cfg is not None and hasattr(cfg, "driver") else None
        if hasattr(res, "close"):
            res.close()
        elif isinstance(res, tuple) and len(res) == 3 and drv is not None:
            for m in dict(res[1]).values():
                drv.unmap(m)
        logger.info("%s episode=%d: a region job that landed after the end was undone", MARK, int(episode))
    except Exception as exc:  # noqa: BLE001
        logger.warning("%s episode=%d: late region job not undone: %s: %s", MARK, int(episode), type(exc).__name__, exc)


def _planner_v100_weight_mib(plan: Any) -> Dict[int, float]:
    """rank -> the dense-weight MiB the PLANNER's need holds for that V100's layers (formhp_pf2b_stages.vram: QSA_W_MIB / GDN_W_MIB per layer)."""
    from flliper.srt import formhp_pf2b_stages as _st

    stages = [s for s in plan.stages if s.card in V100_CARDS]
    if not stages:
        return {}
    fam = _qsa_layers(max(int(s.l1) for s in plan.stages))
    out: Dict[int, float] = {}
    for s in stages:
        r = int(OR.RANKS[s.card])
        out[r] = out.get(r, 0.0) + sum(_st.QSA_W_MIB if fam[l] else _st.GDN_W_MIB for l in range(int(s.l0), int(s.l1)))
    return out


def rope_pass_why(run: Any, fb: Any) -> Optional[str]:
    """formhp-pf2b-yarnstage-1129 (403): None when the pass's requests are of the staged-YaRN stage the episode was armed for, else the named
    reason (the pass goes today's way, the episode ends by BREAK -- the stage cards would compute it with the armed stage's rows: wrong keys,
    silently). Host tuples only, no device access."""
    from flliper.srt import formhp_pf2b_meta as M

    offs = getattr(fb, "_rope_staged_offs", None)
    try:
        b_st, _b_off = M.stage_of_offsets(offs)
    except ValueError as exc:
        return f"yarn stage: {exc}"
    # formhp-pf2b-yarnpass-1130 (415): the pass's REQUESTS are the witness (ForwardBatch.reqs: the ScheduleBatch's request objects by reference).
    # Z1E42 (81e1fd8596) 30.11., the first episodes ARMED for stage 2 ("YARN-ARM stage=2 row_offset=262144", "STAGE ROPE
    # card=3080a ... yarn_stage=2 row_offset=262144"): "END reason=break: GO not sent (yarn stage: this pass is stage 1 (row offset 0), the
    # episode was armed for stage 2 (row offset 262144))" -- the batch of the wide stage pass carried no stage offset, the guard read it as
    # stage 1, and a pass that wide has no way back: "WIDE-REFUSED rows=245760 ... aborted", HTTP 503 for the request. A stage pass does not
    # read the batch's offset at all: the stage cards rotate with the ARM's stage, the 5090's own layers with run.rope_off (run_stage's
    # rope_offset). So the question the guard asks -- is this pass of the stage the cards are armed for -- is the requests' to answer.
    reqs = getattr(fb, "reqs", None)
    r_stages = sorted({max(1, int(getattr(r, "rope_stage", 1) or 1)) for r in reqs}) if reqs else []
    if len(r_stages) > 1:
        return f"yarn stage: requests of different YaRN stages in one pass (stages {r_stages}): the stage cards compute ONE stage per episode"
    st = int(r_stages[0]) if r_stages else int(b_st)
    try:
        off = int(M.rope_offset_for_stage(st))
    except ValueError as exc:
        return f"yarn stage: {exc}"
    armed = int(getattr(run, "rope_off", 0) or 0)
    if int(off) != armed:
        return (f"yarn stage: this pass is stage {st} (row offset {off}; {'its requests' if r_stages else 'the batch offsets'} say so), the episode "
                f"was armed for stage {int(getattr(run, 'rope_stage', 1) or 1)} (row offset {armed})")
    if armed and not getattr(run, "_yarn_pass_said", False):
        run._yarn_pass_said = True       # once per episode: who said the stage, and what the batch carried
        logger.info("%s episode=%d YARN-PASS stage=%d row_offset=%d (the pass's requests: stage %s; the batch's row offsets: %s%s)", MARK,
                    int(getattr(run, "episode", 0) or 0), int(st), int(off), r_stages[0] if r_stages else "unknown (no request list)",
                    "none" if offs is None else tuple(offs),
                    "" if int(b_st) == st else " -- the batch states no offset of this stage; a stage pass does not read it (the cards take the armed one)")
    return None


def _qsa_arm_args(plan: Any, x: Optional[bool]) -> Dict[str, Any]:
    """R7: the ARM's QSA cell (text-only flag + the staged-YaRN stage-1 limit) when a V100 holds a QSA layer, else nothing (today's ARM)."""
    from flliper.srt import formhp_pf2b_qsa as Q

    return Q.arm_args(plan, x)


def v100_weight_need(plan: Any, weight_bytes: Optional[Callable[[Sequence[str]], int]] = None) -> Tuple[Dict[int, float], float]:
    """C3: the V100 stage weights live in the V100's own memory (it lends no rows) -> its household need = formhp_pf2b_v100w.weight_bytes of
    its layers' kinds (gdn / qsa); the 5090 streams them through STAGING_BYTES (2 x 16 MiB) -> part of the host extra. -> ({card: MiB},
    host MiB); nothing without a V100 stage."""
    stages = [(s.card, int(s.l0), int(s.l1)) for s in plan.stages if s.card in V100_CARDS]
    if not stages:
        return {}, 0.0
    from flliper.srt import formhp_pf2b_v100w as _vw

    wb = weight_bytes if weight_bytes is not None else _vw.weight_bytes
    fam = _qsa_layers(max(int(s.l1) for s in plan.stages))
    out: Dict[int, float] = {}
    for c, a, b in stages:
        kinds = ["qsa" if fam[l] else "gdn" for l in range(a, b)]
        r = int(OR.RANKS[c])
        out[r] = out.get(r, 0.0) + float(wb(kinds)) / float(1 << 20)
    return out, float(_vw.STAGING_BYTES) / float(1 << 20)


_SIDE: Dict[str, Any] = {"pool": None}


def _side_pool():
    import concurrent.futures as _cf

    if _SIDE["pool"] is None:
        _SIDE["pool"] = _cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="pf2b-v100w")
    return _SIDE["pool"]


def manifests(order: OR.StageOrder, swap: Any, tp_world: int) -> Dict[int, bytes]:
    """The dense manifest of every TP stage card (formhp_pf2b_stagesvc.pack_manifest of its DensePut of the place swap; empty without a
    swap) -- the 3080 reads it at ARM to view its stage weights in its own arena."""
    from flliper.srt.formhp_pf2b_stagesvc import pack_manifest

    dense = list(getattr(getattr(swap, "plan", None), "dense", ()) or ())
    out: Dict[int, bytes] = {}
    for r in sorted({int(s.card_rank) for s in order.segments}):
        if r == HOST_RANK or r >= int(tp_world):
            continue
        out[r] = pack_manifest([p for p in dense if int(p.card) == r], order.episode)
        pool_of = getattr(getattr(swap, "plan", None), "pool_of", None)
        if callable(pool_of):
            # formhp-pf2b-layerbound-1121: (stage layer, expert) -> (pool layer, row) of this card, behind the dense entries (the dense reader ignores it)
            from flliper.srt import formhp_pf2b_lbpool as _lbp

            out[r] += _lbp.pack_pool(pool_of(r), order.episode)
            # formhp-pf2b-stagestream-1123 (86): behind it what the card lands itself -- (stage layer, expert, ring offset); no section = every expert a row
            stream_of = getattr(getattr(swap, "plan", None), "stream_of", None)
            items, rec, block = stream_of(r) if callable(stream_of) else ([], 0, 0)
            # (91) a card that lands nothing itself gets the section EMPTY when another card of the episode lands experts: the section is what
            # tells a stage card "this episode runs in groups" (formhp_pf2b_stagesvc: group_episode)
            if items or _plan_streams(swap):
                out[r] += _lbp.pack_stream(items, order.episode, rec, block)
    return out


def _plan_streams(swap: Any) -> bool:
    """(91) True when a stage card of the swap's plan lands experts itself (formhp-pf2b-stagestream-1123) -- such an episode's stage cards run their
    micro-batches in groups, and the host collects a group at its end."""
    try:
        cards = getattr(getattr(swap, "plan", None), "cards", None) or ()
        return any(getattr(c, "stream", None) or getattr(c, "stream_at", None) for c in cards)
    except Exception:  # noqa: BLE001 -- unknown: the order of before
        return False


def missing_routes(order: OR.StageOrder, region_plan: Any, aux_ids: Sequence[int] = ()) -> Optional[str]:
    """Every route the host's pass needs must be in the episode's region plan: the hand links over the padded chain, KV_OUT of every
    remote segment with QSA layers, STATE in both directions of every remote segment (STATE_IN carries KV_IN too)."""
    segs = order.plan_segments()
    padded, pad_in = link_segments(segs)
    L = max(b for _c, _a, b in segs)
    fam = _qsa_layers(L)
    need: List[Tuple[str, int, int, int]] = []
    for li in range(1, len(padded)):
        need.append(("hand", int(OR.RANKS[padded[li - 1][0]]), int(OR.RANKS[padded[li][0]]), li))
    for si, (c, a, b) in enumerate(segs):
        if c == HOST:
            continue
        r, li = int(OR.RANKS[c]), si + pad_in
        if any(fam[l] for l in range(a, b)):
            need.append(("kv", r, HOST_RANK, li))
        need.append(("state", HOST_RANK, r, li))
        if any(not fam[l] for l in range(a, b)):
            need.append(("state", r, HOST_RANK, li))
        if any(a <= int(i) < b for i in aux_ids):
            need.append((AUX_KIND, r, HOST_RANK, li))
    miss = [k for k in need if k not in region_plan.routes]
    return f"route(s) missing in the region plan: {miss[:4]}" if miss else None


def stages_str(order: Optional[OR.StageOrder]) -> str:
    if order is None:
        return "-"
    card = {v: k for k, v in OR.RANKS.items()}
    return ",".join(f"{card.get(s.card_rank, s.card_rank)}:[{s.l0},{s.l1})" for s in order.segments)


def layers_per_card(order: Optional[OR.StageOrder]) -> str:
    if order is None:
        return "-"
    card = {v: k for k, v in OR.RANKS.items()}
    n: Dict[str, int] = {}
    for s in order.segments:
        c = card.get(s.card_rank, str(s.card_rank))
        n[c] = n.get(c, 0) + s.l1 - s.l0
    return ",".join(f"{c}:{k}" for c, k in n.items())


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the wire of one episode on the host
# ---------------------------------------------------------------------------------------------------------------------------------------------


class Wire:
    """The host's links of one episode, built on the boot windows + the episode's routes (views by formhp_pf2b_boot.BootWindows.view)."""

    def __init__(self, order: OR.StageOrder, region_plan: Any, boot: Any, *, tp_world: int, device: Any = None,
                 chain_factory: Optional[Callable[[str], Any]] = None, timeout_s: float = 30.0):
        from flliper.srt import formhp_pf2b_lbpool as _lbp

        timeout_s = _lbp.timeout_s(_lbp.LINK_TIMEOUT_ENV, float(timeout_s))     # formhp-pf2b-layerbound-1121 (22): the links' wait is a setting
        from flliper.srt import formhp_pf2b_boot as _bt

        self.order, self.rp, self.bw, self.W, self.dev = order, region_plan, boot, int(tp_world), device
        self.timeout_s = float(timeout_s)
        self._credit = _bt.credit_route_of
        self.chain_factory = chain_factory
        self.segs = order.plan_segments()
        self.padded, self.pad_in = link_segments(self.segs)
        self.ranks = [int(OR.RANKS[c]) for c, _a, _b in self.padded]
        self.n = len(self.padded)
        self.cache: Dict[Tuple[str, int, str], Any] = {}
        self.use: Dict[Tuple[str, int, str], int] = {}

    def _chain(self, name: str, window: Optional[torch.Tensor] = None) -> Any:
        """The receiver's chain on the device of the window it waits on (a CPU chain cannot wait on a device word); the consumer hands the
        chain's lands to its compute stream (:func:`handoff`) before it reads them."""
        if self.chain_factory is not None:
            return self.chain_factory(name)
        from flliper.srt import formhp_devorder as DO

        dev = window.device if window is not None and window.is_cuda else (self.dev if getattr(self.dev, "type", None) == "cuda" else None)
        ch = DO.DevOrderChain(device=dev, stream=_chain_stream(dev, name), mode=host_wait_mode(), timeout_s=self.timeout_s, name=name)
        ch.begin()
        return ch

    def next_use(self, kind: str, li: int, side: str, n: int = 1) -> int:
        k = (kind, int(li), side)
        u = self.use.get(k, 0)
        self.use[k] = u + int(n)
        return u

    def release_waits(self) -> int:
        """formhp-pf2b-end2-1109 A12.6: every flag wait the host's stream still has queued on a word of its OWN region (the receivers' arrive waits:
        ``DevOrderChain.release_pending(timeout_s=0)``; the senders' credit waits: ``FlagHandoffSender.release()``) is released by a host write on
        the release stream (``formhp_pfcpp.release_u32``, ``wait=False``) -- the ABORT path, so the stream runs dry and the host's event fires.
        Never waits, never raises; returns the words released."""
        n = 0
        for obj in list(self.cache.values()):
            try:
                ch = getattr(obj, "chain", None)
                if ch is not None:
                    n += int(ch.release_pending(timeout_s=0) or 0)
                elif hasattr(obj, "release"):
                    n += int(obj.release() or 0)
            except Exception:  # noqa: BLE001
                pass
        return n

    def release_peers(self) -> List[Any]:
        """formhp-pf2b-end2-1109 R1 (host half): after an ABORT / CANCEL END every link this host FILLS (hand / kv / state / aux senders cached by
        the episode) gets its arrival words released (:meth:`FlagHandoffSender.release_arrivals`) -- the inventory is the wire's sender cache,
        filled as the pass built its links (no second list to keep). Never waits, never raises; returns the events."""
        evs: List[Any] = []
        self.released_words = 0
        for obj in list(self.cache.values()):
            fn = getattr(obj, "release_arrivals", None)
            if fn is None:
                continue
            try:
                evs.extend(fn() or ())
                self.released_words += int(getattr(getattr(obj, "L", None), "depth", 0) or 0)
            except Exception:  # noqa: BLE001
                pass
        return evs

    def _route(self, kind: str, src: int, dst: int, li: int):
        return self.rp.route(kind, int(src), int(dst), int(li))

    def _layout(self, kind: str, rt: Any) -> HandoffLayout:
        if kind == "hand":
            return HandoffLayout(width=self.order.width, depth=self.order.depth, framed=bool(rt.framed))
        return byte_layout(int(rt.nbytes), depth=int(getattr(rt, "depth", 2) or 2), framed=bool(rt.framed))      # (255) a kv route carries its depth

    def sender(self, kind: str, li: int, dst: int) -> Any:
        """The host as WRITER into ``dst`` on link ``li`` (hand: li = the receiving padded segment; kv/state: li = the remote segment)."""
        key = (kind, int(li), "s")
        s = self.cache.get(key)
        if s is None:
            from flliper.srt.formhp_pf2b_link import FlagHandoffSender

            rt = self._route(kind, HOST_RANK, dst, li)
            cr = self._credit(HOST_RANK, int(dst), credit_index(kind, li), self.W)
            s = FlagHandoffSender(self._layout(kind, rt), self.bw.view(rt, "src"), self.bw.view(cr, "dst"), timeout_s=self.timeout_s,
                                  frame_salt=_salt(li, HOST_RANK), episode=int(getattr(self.order, "episode", 0)))
            s.wait_mode = host_wait_mode()                      # (322) the credit wait of the host's puts
            if kind == "hand" and getattr(rt, "framed", False):
                # formhp-pf2b-v100relay-1128 (301): the 5090's hand-over into a V100: framed here, one copy of this card's engine into its memory; only
                # with the relay's switch on through the edge's block of pinned host memory (formhp_pf2b_relay.edge)
                from flliper.srt import formhp_pf2b_relay as _rl

                if _rl.is_v100_rank(int(dst)):
                    s.local = True
                    try:
                        s.relay = _rl.edge("hand", int(HOST_RANK), int(dst), int(li), int(rt.nbytes), "src",
                                           int(getattr(self.order, "episode", 0)))
                    except _rl.RelayBroken as exc:
                        raise RuntimeError(str(exc)) from None
            if kind == "hand":
                from flliper.srt.formhp_pf2b_relay import say_way

                say_way(HOST_RANK, int(dst), getattr(s, "relay", None))
            self.cache[key] = s
        return s

    def receiver(self, kind: str, li: int, src: int) -> Any:
        key = (kind, int(li), "r")
        r = self.cache.get(key)
        if r is None:
            from flliper.srt.formhp_pf2b_link import FlagHandoffReceiver

            rt = self._route(kind, src, HOST_RANK, li)
            cr = self._credit(int(src), HOST_RANK, credit_index(kind, li), self.W)
            inbox = self.bw.view(rt, "dst")
            r = FlagHandoffReceiver(self._layout(kind, rt), inbox, self.bw.view(cr, "src"),
                                    self._chain(f"pf2b-host<-{src}:{kind}{li}", inbox), frame_salt=_link_salt(kind, li, src),
                                    episode=int(getattr(self.order, "episode", 0)))
            self.cache[key] = r
        return r


def _link_salt(kind: str, li: int, src: int) -> int:
    """formhp-pf2b-end2-1109 L-1: the frame salt a RECEIVER of link ``kind`` expects -- the aux link (a V100 stage's aux rows) carries the aux
    salt (KIND_AUX), every other link the hand-off salt of today."""
    if kind == AUX_KIND:
        try:
            from flliper.srt import formhp_pf2b_frame as _fr

            return int(_fr.aux_salt(int(li), int(src)))
        except Exception:  # noqa: BLE001 -- the frame module not loadable: plain (the framed path then refuses by itself)
            return (6 << 16) | (int(li) << 8) | int(src)
    return _salt(li, src)


def _salt(li: int, src: int) -> int:
    try:
        from flliper.srt import formhp_pf2b_frame as _fr

        return int(_fr.salt(step=int(li), sender=int(src)))
    except Exception:  # noqa: BLE001 -- the frame module not loadable: plain (the framed path then refuses by itself)
        return (int(li) << 8) | int(src)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the executor
# ---------------------------------------------------------------------------------------------------------------------------------------------


class HostPassExecutor:
    def __init__(self, *, env_factory: Callable[[], HostEnv] = _default_env, ep_source: Optional[Callable[[], Any]] = None,
                 wire_factory: Optional[Callable[["EpisodeRun", Any], Any]] = None):
        self.env_factory = env_factory
        self.ep_source = ep_source or _haus_ep
        self.wire_factory = wire_factory
        self.run: Optional[EpisodeRun] = None
        #: episodes whose END could not go out yet (busy channel): nothing of them is released before it did -- retried at every event
        self.closing: List[EpisodeRun] = []
        self.n_episodes = 0
        self.today_rate: Dict[int, float] = {}   # tokens class -> last today's-path tok/s
        self.lines: List[str] = []

    # -- the seam -----------------------------------------------------------------------------------------------------------------------
    def tick(self, src: str = "tick") -> int:
        """An event (a host forward, the gate's episode end, a room decision, the cascade's boundary after an ack / the side job's wake): every
        closing episode tries its END again and, once it went out, releases everything (END2: C0 resend, C3 return). -> episodes still closing.
        One list read while none is. ``src`` ("ack" from the cascade's ``_advance``, else "tick") labels a resend in the LEASE line."""
        if _ENDING_SWAPS:
            self._drive_ending_swaps(src)
        if not self.closing:
            return 0
        for run in list(self.closing):
            run._close_step(src)
            if not run.close_pending:
                self.closing.remove(run)
                logger.info("%s episode=%d %s", MARK, run.episode, "closed (END2: every region freed, leases back)" if run.end2 else
                            "END went out late: released")
        return len(self.closing)

    def closing_due(self) -> bool:
        """Does any closing episode have a step for the scheduler thread (C0 / C3 / the A11 release)? One list read (+ the few runs)."""
        return any(not g.stuck for g in _ENDING_SWAPS) or any(r.close_due() for r in self.closing)

    def _drive_ending_swaps(self, src: str = "tick") -> None:
        """pf5l3b/c-1113: an ending swap that is attached to the cascade (``driver._pf2b_swap``) is stepped by the cascade's ``_advance`` (the line after ``tick("ack")``: formhp_swap_cascade.py:15059);
        here the idle ones leave the list and the cascade, and a swap WITHOUT a driver (tests, a driver that takes no attribute) is stepped at the cascade's record site (``src == "ack"``)."""
        for g in live_ending_swaps():
            if g.driver is None and src == "ack" and not g.stuck:
                g.step()
        live_ending_swaps()

    def _track(self, run: EpisodeRun) -> None:
        if run.close_pending and run not in self.closing:
            self.closing.append(run)

    def episode_ended(self, ep: Any) -> bool:
        """The gate's episode end (formhp_pf2b_gate.episode_end, an event of the scheduler thread): the running attempt of ``ep`` closes NOW
        (END out, regions freed, leases back) instead of at the next host forward. -> True when its release is still pending (END not out:
        the gate leaves the booking to this executor)."""
        self.tick()
        run = self.run
        if run is None or run.ep is not ep:
            return False
        self._close(run, reason=None)
        self.run = None
        # formhp-pf2b-denseend-1123 (80). An episode that ends with its request's LAST chunk is closed HERE, and what follows is a decode -- which may start
        # in the C++ loop without a Python forward ever passing ``on_forward`` (the only place the dense guard stood). Z1C04 (1cc50b9fa7), the
        # third episode: "PF2B-RUN episode=3 END" (reason=completed), then the room's hand-back ("ROOM-HANDBACK GATE ok why=closed decode_wait_ms=404.5 ...
        # no tick"), "CXXRUN stage=run boundary ... (no Python round: the RUN starts after it)" -- and NO "DENSEFREE reload episode=3" (episodes 1 and 2 had
        # theirs at the next event): the decode ran over the 2334 MiB of dense weights the episode had unmapped, "NVRM: Xid (PCI:0000:15:00): 13 ... MMU
        # Fault" (464 lines), the host wedged, the peers' "FormhpPeerDeadline ... the host really was silent". The closing episode is driven to its reload
        # NOW (the guard's own wait: the END2 phases end by themselves, then C3; the deadline reloads anyway) -- the gate's episode end returns with every
        # weight of the 5090 mapped.
        try:
            self._dense_guard()
        except Exception as exc:  # noqa: BLE001 -- named, loud: the forward guard asks again; a decode in the C++ loop would fault the card
            logger.error("%s episode=%d the 5090's dense weights are NOT mapped back at the episode's end (%s: %s) -- no forward may run over them", MARK,
                         int(getattr(run, "episode", 0) or 0), type(exc).__name__, str(exc)[:200])
        return bool(run.close_pending)

    def _count_streamed_decode(self, forward_batch: Any) -> None:
        """pf5l3i (review (c)): a DECODE forward while TIER_CPU cells of a place swap are live in the map is counted and named (the first one at once, then
        every 64th): the swap's end moves the experts back, but the decode that runs before it reads them from the CPU tier. A counter, never a decision."""
        try:
            from flliper.srt import formhp_pf2b_xfer as _xf

            n = _xf.streamed_cells_live()
            if n <= 0 or _is_extend(forward_batch):
                return
            STREAMED_DECODE["rounds"] += 1
            _now = time.perf_counter()
            _last = STREAMED_DECODE.get("last")
            if _last is not None and _now - _last < 1.0:     # pf5l3m A2: the summed wall of the decode rounds that ran while streamed cells stood in the map (a gap over 1 s is no round)
                STREAMED_DECODE["ms"] = STREAMED_DECODE.get("ms", 0.0) + (_now - _last) * 1e3
            STREAMED_DECODE["last"] = _now
            if STREAMED_DECODE["rounds"] == 1 or STREAMED_DECODE["rounds"] % 64 == 0:
                logger.warning("%s STREAMED-DECODE decode_rounds_with_cpu_cells=%d cells=%d (a decode round ran while the place swap's streamed experts stood in the CPU tier -- the swap returns them at its end)",
                               MARK, STREAMED_DECODE["rounds"], n)
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    def on_forward(self, model_runner: Any, forward_batch: Any) -> Optional[Any]:
        _EX["mr"] = model_runner               # (124) the seam's READY needs the runner of the forwards
        self._count_streamed_decode(forward_batch)
        out = self._on_forward(model_runner, forward_batch)
        if out is None:
            wide = _over_wide(model_runner, forward_batch)
            if wide:
                out = self._wide_refused(model_runner, forward_batch, wide)     # (86) never today's path for a batch it is not priced for
        _EX["wide_rows"] = 0
        if out is None:
            _lb_guard("a pass of today's path")   # formhp-pf2b-layerbound-1121: every expert row must carry its own expert again
            self._dense_guard()   # today's path follows: every weight of the 5090 must be mapped (formhp-densefree-1110)
        return out

    def _wide_refused(self, model_runner: Any, forward_batch: Any, rows: int) -> Optional[Any]:
        """formhp-pf2b-auxpieces-1123 (86): a forward WIDER than today's path takes that is no stage pass (refused before GO, aborted after it, its episode
        gone) ends its requests ABORTED and returns an output of its own -- today's path never runs it.

        Z1C02 (79a383a9e9): the stage pass of 45 813 rows aborted (out of memory at its end), ``_abort_pass`` returned None, the seam ran the
        model's forward over the SAME 45 813-row batch -- "tried 1432 MiB with 729 MiB free", "Scheduler hit an exception", "Fatal Python error: Aborted".
        Today's path is priced for the scheduler's chunk (formhp_chunk_fit), not for a pass of several pieces. The requests are marked as ``_abort_pass``
        marks them (radix insert off, FINISH_ABORT; mid-chunk requests through the mailbox): the client re-sends. The output: logits of zero rows for the
        requests' last rows (the sampler needs a row per request; the result is discarded with the aborted request), NO draft features (an empty piece
        list: nothing of a pass that did not finish goes into the draft KV). When that output cannot be formed (another capture consumer than DFLASH's
        single capture, a padded layout): None -- today's path, named: the form of before."""
        cap = _wide_cap(model_runner)
        run = self.run
        why = (f"a forward of {int(rows)} rows is wider than today's path takes ({cap}) and is no stage pass"
               f"{' (' + str(getattr(run, 'reason', '-'))[:160] + ')' if run is not None and getattr(run, 'reason', '-') not in ('-', None) else ''}"
               " -- its requests end aborted, today's path never runs it")
        msg = f"{MARK} wide pass: {why}"[:300]
        rids = _mark_aborted(forward_batch, msg)
        try:
            out = _aborted_output(model_runner, forward_batch)
        except Exception as exc:  # noqa: BLE001 -- named: the form of before (today's path runs the batch)
            logger.error("%s WIDE-REFUSED rows=%d cap=%d: no output of its own (%s: %s) -- today's path runs a batch it is not priced for", MARK, int(rows),
                         cap, type(exc).__name__, str(exc)[:160])
            return None
        logger.error("%s WIDE-REFUSED rows=%d cap=%d requests=%d aborted (%s): an output of its own, today's path does not run", MARK, int(rows), cap,
                     len(rids), why[:200])
        _lb_guard("an aborted wide pass")
        self._dense_guard()
        return out

    def _dense_guard(self) -> None:
        """formhp-densefree-1110: a forward that is no stage pass reads ALL of the 5090's dense weights. While a release is open the closing episode is driven (the
        side job's END2 phases end by themselves; C3 -- the reload -- is this thread's event) up to the END fence; a dead writer (C3K) or the deadline reloads
        anyway. Still unmapped after that: RAISE -- a forward over unmapped weights would fault the card."""
        env = None
        for r in ([self.run] if self.run is not None else []) + list(self.closing):
            env = r.env
            break
        df = getattr(env, "dense_free", None) if env is not None else None
        if df is None:
            from flliper.srt import formhp_pf2b_densefree as _dfm

            df = _dfm.get()
        if df is None or getattr(df, "resident", True):
            return
        deadline = end_fence_s() * 1.5
        # formhp-pf2b-closeidle-1125 (204): while this thread waits for the close no round runs, and the partner cards stand in their ARMED idle
        # wait -- on a V100 that is a spinning kernel, and its region's cuMemFree (the FREE of END2, after the quorum) waits for the card behind
        # it. The V100 answered FREED only when this wait had run out and today's next pass turned the rounds over. Z1D06 (632029ea8d),
        # every five-card episode that ran: "END2 STOP card=v100a rank=3 episode=3 ... stop=ok", "END2 WAIT card=5090 rank=0
        # episode=3 missing=[3, 4] after_s=10 (owners' answers)", "LEASE card=v100a episode=3 ... release_ms=15231.4 ...
        # quorum_ms=1798.1", "LOOP-ITER-SLOW ... sched_ms=17500.1" -- 15 s of every request (the 3080s: release_ms 1.3-5.9).
        # The cards are told IDLE for the wait (their armed spin ends, formhp_peerwake / IdleSpinWatchdog.release_idle) and BUSY again
        # before the pass that follows -- the pair formhp_pf2b_swapbuild._nudge_published rings inside a forward.
        t_w = time.perf_counter()
        idle = _close_idle_begin()
        try:
            _wait_until(lambda: (self.tick() or True) and (getattr(df, "resident", True) or any(r.close_kept for r in self.closing)), deadline)
        finally:
            _close_idle_end(idle, (time.perf_counter() - t_w) * 1e3)
        if not getattr(df, "resident", True):
            try:
                df.reload()
            except Exception as exc:  # noqa: BLE001
                raise StageAbort(f"dense weights of the 5090 could not be mapped back: {exc}") from exc
        for r in ([self.run] if self.run is not None else []) + list(self.closing):
            if getattr(r, "swap_end_due", False):
                r._swap_end()    # formhp-pfgap-1110: the reload no longer needs the stage cards' copies (host mirror, the emergency path)

    def _on_forward(self, model_runner: Any, forward_batch: Any) -> Optional[Any]:
        self.tick()
        ep = self.ep_source()
        try:   # pf5l3b-1113 (review (c)): a booking whose episode is gone / never forced goes back (deferred while its swap holds experts on the rows); one dict read while nothing is booked
            from flliper.srt import formhp_pf2b_gate as _gt2

            if (not _gt2.roundpath_noop_on()) or _gt2._ROWS_LIVE:   # z1-basis17-1114: no live rows booking = nothing to sweep (one dict truth test on the per-forward path)
                _gt2.rows_sweep(ep)
        except Exception:  # noqa: BLE001
            pass
        run = self.run
        if run is None and not self.closing and warm_batch(forward_batch):
            # pf5j-1113: a boot WARM-UP request (formhp_cxxwarm, rid prefix ``formhp-cxxwarm-``: the recording / replay phases of the C++ engine, BEFORE READY) never starts a PF2b attempt: boot PF5F..15 ran
            # the first forced episode on ``formhp-cxxwarm-rec-grow-0-2`` (the queue sum of the warm phases passed the 6144-row gate), the place swap read into host rows the chunk room had lent, and the process died. The episode
            # waits for a real request's forward (its plan stays; the attempt starts at the first forward without a warm-up request).
            _warm_said(self)
            return None
        if run is not None and (ep is not run.ep or getattr(ep, "ended", False)):
            self._close(run, reason=None)
            run = self.run = None
        elif run is not None and run.phase == "ended" and getattr(run, "degraded_for", None) and getattr(ep, "ready", False) and not getattr(run, "_restarted", False):
            # pf5l3g-1114: the degraded plan (without the cards that lacked the room) is published: this attempt is closed, the next forward starts a new one with it
            run._restarted = True
            try:   # pf5l3h-1114 (review PF5L3g defect 2): the new attempt may book rows late again (the first attempt's ``exec_decided`` / ``rows_late_tried`` closed that door) -- only once the old booking is
                # really back (a swap still writing its experts back keeps its booking: ``rows_release`` is deferred to its return and needs ``rows_episode``); streaming covers what is not booked
                from flliper.srt import formhp_pf2b_gate as _gtr

                _rid = getattr(ep, "rows_episode", None)
                _sw = getattr(ep, "rows_swap", None)
                if _rid is None or (_rid not in _gtr._ROWS_LIVE and (_sw is None or getattr(_sw, "state", "idle") == "idle")):
                    ep.exec_decided = False
                    ep.rows_late_tried = False
                    ep.rows_episode = None
            except Exception:  # noqa: BLE001
                pass
            logger.info("%s episode=%d: the degraded plan is ready (stages without %s): a new attempt starts", MARK, run.episode, ",".join(run.degraded_for))
            self._close(run, reason=None)
            run = self.run = None
        if ep is None or getattr(ep, "ended", False):
            _gain_activity(None)
            return None
        if run is None and not self.closing and live_ending_swaps():
            # pf5l3c-1113 (B1): the END of the previous episode's place swap is not over (it writes the moved experts back over several boundaries): no new attempt -- its swap would be built on arenas the
            # old one still writes, and its rows booking would be released under the new one's experts. The pass runs today's path; the next forward asks again.
            if not getattr(self, "_said_ending", False):
                self._said_ending = True
                logger.info("%s episode: no new PF2b attempt while the place swap of the previous episode (%s) is still writing its experts back", MARK,
                            ",".join(f"{g.episode}:{g.state}" for g in _ENDING_SWAPS))
            return None
        self._said_ending = False
        if run is None and self.closing:
            # review-pf2b-epreg-1109 B2: no new attempt while an older one still closes -- its booking end (formhp_pf2b_book.end: the host extra
            # to 0, every stage card's pass_end) and its lease return would hit the NEW episode's booking / extra (one pass need per account)
            kept = [c for c in self.closing if c.close_kept]
            if kept and not getattr(kept[0], "_said_kept", False):   # A12.4 C3K: named, once
                kept[0]._said_kept = True
                logger.error("%s episode %d keeps regions (dead rank %s): every later episode is refused -- PF2b is off until the process restarts",
                             MARK, kept[0].episode, ",".join(str(r) for r in kept[0].kept_dead) or "?")
            return None
        if run is None:
            self.n_episodes += 1
            run = self.run = EpisodeRun(ep, self.env_factory(), episode=self.n_episodes)
            _lb_early_hold(run)
        if run.phase == "ended":
            _gain_activity(None)
            return None
        if run.phase != "ready" and not _is_extend(forward_batch):
            # review A8: LEND / ARM go out ONLY at an EXTEND forward (MIXED counts as prefill: decode pauses there anyway, prefill-first) -- an ARM from
            # a decode forward would hold a V100's quiet window against a decode round of every card
            return None
        if not run.advance(model_runner, forward_batch):
            self._track(run)          # a refusal whose END could not go out yet
            _gain_activity(run)
            return None
        _gain_activity(run)
        why = pass_refusal(forward_batch, getattr(model_runner, "model", None))
        if why is None and getattr(run.swap, "placed", False) and not getattr(run.swap, "out", False):
            # formhp-pf2b-layerbound-1121: a forward of today's path came between two stage passes and the guard put the rows back (formhp_pf2b_lbswap.ensure_back) --
            # the stage cards' pool rows carry their own experts again: no further stage pass of this episode
            why = "layer-bound: the episode's rows went back between two stage passes (a forward of today's path came)"
        if why is not None:
            run.last_pass_why = str(why)
        if why == MIXED_REFUSAL:
            MIXED_REFUSED[0] += 1
        reqs: List[PassReq] = []
        if why is None:
            reqs = pass_reqs(forward_batch)
            if len({r.rid for r in reqs} | set(run.passes.ordinal)) > run.passes.max_reqs:
                why = f"more than {run.passes.max_reqs} requests in the episode"
        if why is None:
            why = self._aux_refusal(run, model_runner)
        if why is None:
            why = run._kv_in_overrun(reqs)         # A1b: before GO, a new request with a prefix above the booked KV_IN prefix ends the episode (today's path)
        if why is None:
            try:   # formhp-pf2b-lastpass-1124 (126b): the request's tail goes today's way -- the seam sized this pass for today's path
                from flliper.srt import formhp_pf2b_hostroom as _hr_t

                if _hr_t.tail_today():
                    why = ("the request's tail goes today's way: its last pass is today's (track cut), and today's decided width is below the "
                           "rest -- no stage pass of a few blocks in between (formhp-pf2b-lastpass-1124)")
            except Exception:  # noqa: BLE001 -- unknown: the pass is a stage pass, as before
                pass
        if why is not None:
            # a forward that is no stage pass ends the episode (END before it: the peers' next round is today's)
            self.end_for_today(run, why)
            return None
        return self._stage_pass(run, model_runner, forward_batch, reqs)

    def begin_in_seam(self, ep: Any) -> Optional[str]:
        """formhp-pf2b-seambegin-1129 (346): the new attempt of ``_on_forward``, begun WITHOUT a forward (the scheduler's seam, :func:`seam_begin`).
        The same rules up to the new EpisodeRun: a run of another / an ended episode is closed first, never beside an older episode that still
        closes or a place swap that still writes its experts back. -> None = an attempt of ``ep`` was begun here, else why not (the forward's
        own begin stands as before)."""
        self.tick()
        run = self.run
        if run is not None and (ep is not run.ep or getattr(ep, "ended", False)):
            self._close(run, reason=None)
            run = self.run = None
        if run is not None:
            return "an attempt of this episode stands already"
        if ep is None or getattr(ep, "ended", False):
            return "the gate's episode has ended"
        if live_ending_swaps():
            return "the place swap of the previous episode is still writing its experts back"
        if self.closing:
            return "an older episode still closes"
        self.n_episodes += 1
        run = self.run = EpisodeRun(ep, self.env_factory(), episode=self.n_episodes)
        _lb_early_hold(run)
        return None

    def end_for_today(self, run: EpisodeRun, why: str) -> None:
        """The episode ends by name and today's path goes on: END to the peers, everything of the attempt back, the lines."""
        run.reason = f"break: {why}"
        if run.went:
            run._send_end(OR.END_BREAK)
        run._release()
        self._track(run)
        run.phase = "ended"
        self._line(run)

    def _aux_refusal(self, run: EpisodeRun, model_runner: Any) -> Optional[str]:
        """DFLASH aux layers of a stage card come over the aux link (("aux", card, 0, li), checked at ARM by missing_routes); only a model
        whose capture ids changed since the ARM (the order was built for another set) is refused."""
        ids = _aux_ids(model_runner)
        if bool(ids) != bool(getattr(run.order, "aux", bool(ids))):
            return "dflash aux capture changed since the ARM"
        return None

    # -- one stage pass -----------------------------------------------------------------------------------------------------------------
    def _stage_pass(self, run: EpisodeRun, mr: Any, fb: Any, reqs: List[PassReq]) -> Any:
        e = run.env
        try:
            pb = run.passes.pass_blocks(reqs, last=False)
        except EpisodeFull as exc:
            run.reason = f"break: {exc}"
            if run.went:
                run._send_end(OR.END_BREAK)
            run._release()
            self._track(run)
            run.phase = "ended"
            self._line(run)
            return None
        # pf2b-prefill-pf2b-1111 part 4c review C: the structural dry-run BEFORE GO -- a padded block that would crash a card (scratch not last,
        # a bad tiling, a batch_spec that cannot build) is a named refusal to today's path here, never a StageAbort after GO.
        from flliper.srt import formhp_pf2b_meta as _MT

        from flliper.srt import formhp_pf2b_passes as _PSS

        pad_why = _MT.pad_dryrun(pb.blocks, width=int(run.passes.width) if (_PSS.pad_last_on() and getattr(run.passes, "width", None)) else None)
        if pad_why:
            run.reason = f"break: pad dry-run ({pad_why})"
            if run.went:
                run._send_end(OR.END_BREAK)
            run._release()
            self._track(run)
            run.phase = "ended"
            self._line(run)
            return None
        # review R7 (11.11.): the extra_buffer track snapshot of a remote GDN layer -- refused by name before GO (today's path) unless a stage carries it
        trk = track_pass_refusal(fb, run.order, pb.blocks)
        if trk and _forced_track_skip(run, fb, trk):
            trk = None
        if trk:
            run.reason = f"break: {trk}"
            if run.went:
                run._send_end(OR.END_BREAK)
            run._release()
            self._track(run)
            run.phase = "ended"
            self._line(run)
            return None
        why, cells = rope_pass_why(run, fb), None      # (403) a pass of another YaRN stage than the armed one does not run on the stage cards
        if why is None:
            try:
                cells = go_record(pb)
            except Exception as exc:  # noqa: BLE001 -- the pass's manifest cannot be encoded: no stage pass
                why, cells = f"GO record: {type(exc).__name__}: {str(exc)[:120]}", None
        cap = getattr(getattr(e.control, "layout", None), "max_cells", None)
        if why is None and cap is not None and int(cells.shape[0]) > int(cap):
            why = f"GO record of {int(cells.shape[0])} cells exceeds the channel ({int(cap)})"
        if why is None:
            why, _job = OR.host_send(e.control, e.live_map, OR.OP_GO, run.episode, cells)
        if why:
            # nothing ran on the peers: this pass goes today's way, the episode stays ready (EpisodePasses already counted it -> end)
            run.reason = f"break: GO not sent ({why})"
            if run.went:
                run._send_end(OR.END_BREAK)
            run._release()
            self._track(run)
            run.phase = "ended"
            self._line(run)
            return None
        run.went = True
        run.current_pb = pb
        _room_keep_note(False)             # (219) a stage pass starts: the asks from here belong to the pass after it
        _lb_ring_more(run)                 # (232b) what the 5090 lost since the READY joins the ring's keep before this pass streams
        t0 = time.perf_counter()
        _gain_begin(run, t0)
        rows_pass = sum(int(r.rows) for r in reqs)
        run._last_pass = _last_stage_pass(run, reqs, rows_pass)           # (273) read by the pass's runner behind the 5090's last piece
        _pr_live: List[Any] = [None]       # (118) the pass's runner, for the abort's link inventory
        try:
            try:
                if run.wire is None:
                    run.wire = (self.wire_factory(run, mr) if self.wire_factory is not None else
                                Wire(run.order, run.region_plan, run.win(), tp_world=max(int(run._tpw()), int(run.world or 0)), device=_device(mr)))
                if run.owner is None and e.owner_factory is not None and getattr(run, "lb_sender", None) is None:
                    # (formhp-pf2b-layerbound-1121: no owner service in the layer-bound form -- no stage card sends a request to the 5090, a service armed for
                    # their windows would wait for words that never come)
                    run.owner = _start_owner(run, e)
                with host_rounds(e.host_rt, run.order), _host_block_scope():
                    _pr_live[0] = _PassRunner(run, mr, fb, reqs, pb)
                    out = _pr_live[0].execute()
            except StageAbort as exc:                                     # S3: caught HERE, at the pass boundary -- never at the scheduler's cost
                _prime_abort(run, _pr_live[0])
                return self._abort_pass(run, fb, pb.pass_no, str(exc) if run.reason == "-" else run.reason)
            except Exception as exc:  # noqa: BLE001 -- after GO: a NAMED abort, never a silent re-run -- same pass boundary (S3)
                _abort_site_line(run, pb.pass_no, exc)        # (279) WHERE it was raised: the reason alone never said
                _prime_abort(run, _pr_live[0])
                _bad449 = getattr(run, "stage_failed", None)   # (449) the error of a wait the look beside the pass wrote free: the verdict is the reason
                return self._abort_pass(run, fb, pb.pass_no,
                                        (f"abort: stage card(s) of rank {list(_bad449)} FAILED their pass (END2 verdict, seen beside the host's "
                                         "pass); then " if _bad449 else "abort: ") +
                                        f"{type(exc).__name__}: {str(exc)[:160]} -- the peers ran this pass as a stage pass; "
                                        "the host's own layers have advanced (no silent re-run)")
            _gain_sync()          # PF5a: the pass's wall ends where PrefillClock's does -- after the stream sync (the host's own last segment may still run on the card)
            dt = (time.perf_counter() - t0) * 1e3
        finally:
            _gain_end(rows_pass)
        _room_keep_note(True)              # (219) the pass came home whole: what the card held for it is the next pass's
        if not run.clock.get("passes"):
            bulk_keep_note_ran(getattr(run, "_v100_jobs_all", None) or getattr(getattr(run, "swap", None), "v100_jobs", ()) or ())   # (224)
        run.clock["passes"] += 1
        run.clock["mbs"] += len(pb.blocks)
        run.clock["tokens"] += rows_pass
        run.clock["wall_ms"] += dt
        try:
            run.pass_rows.append(rows_pass)
        except AttributeError:
            run.pass_rows = [rows_pass]
        _fe_pass(rows_pass, dt)
        return out

    def _abort_pass(self, run: EpisodeRun, fb: Any, pass_no: int, why: str) -> None:
        """The episode's end AT THE PASS BOUNDARY (S3, decision: the server stays up, a runtime hitch never stops it): the named reason on
        the line, END + release for the room, EVERY request of this batch aborted with its radix insert switched off
        (``skip_radix_cache_insert`` + ``to_finish = FINISH_ABORT``, the nan_purge pattern). The batch is NOT replayed -- the host's own layers already
        advanced inside the pass; the client re-sends the aborted requests as fresh ones."""
        try:
            bulk_keep_clear(f"episode {getattr(run, 'episode', '?')} pass {pass_no} aborted: {str(why)[:100]}")     # (224) a stage may be released: nothing is assumed
        except Exception:  # noqa: BLE001
            pass
        run.phase = "ended"
        run.reason = why or run.reason
        if run.end2 and getattr(run.wire, "release_waits", None) is not None:
            run.wire.release_waits()                                  # A12.6: the host stream's waits on its own region's words, BEFORE the END
        run._end_or_wait(OR.END_ABORT)                                # (165) the record before the put-back; the board at once when it must wait
        run._release()                                                # the room goes back -- nothing stays occupied past the refusal
        self._track(run)
        self._line(run)
        # The requests of this batch end ABORTED, and NOTHING of the aborted pass may enter the radix tree: the host's own layers advanced inside the pass, the
        # stage layers did not finish -- a prefix inserted from it would be a matchable node with a half-run GDN / track state (a coherence defect, found at the
        # scheduler: release_kv_cache(is_insert=...) and maybe_cache_unfinished_req read ``skip_radix_cache_insert``). So the flag goes on FIRST (the same
        # source-side switch formhp_nan_purge._abort uses), then ``to_finish`` = FINISH_ABORT, which the next check_finished turns into the finished request.
        # NOT Req.set_finish_with_abort: that one is the pre-admission call and overwrites origin_input_ids / grammar of a request that is IN FLIGHT.
        msg = f"{MARK} episode={run.episode} pass={pass_no}: {why}"[:300]
        # Review F1 (12.11.): ``fb.reqs`` is the ScheduleBatch's request list (ForwardBatch.reqs, by reference) -- the earlier ``getattr(fb, "reqs")`` read a
        # field the ForwardBatch did not have, so nothing was marked. Two steps: (1) HERE, synchronously, before the scheduler's result processing: insert off +
        # ``to_finish`` (a decode-ready / last-chunk request ends at the next check_finished); (2) a request in the MIDDLE of its chunks is not checked by
        # check_finished -- it is handed to ``Scheduler.abort_request`` at the next round tick (nan_purge._abort's path: ``chunked_req`` ->
        # ``_pending_chunked_abort_req``), by rid, through the mailbox (the forward may run on another thread than the scheduler's).
        _mark_aborted(fb, msg, episode=run.episode)
        return None

    def _close(self, run: EpisodeRun, reason: Optional[str]) -> None:
        if run.phase == "lendopen" and run.host_open_due is not None and run.uncovered > 0:
            # A12.8 B3: the episode ended before the household ever covered the host region (asked, not granted) -- named, today's path
            from flliper.srt import formhp_pf2b_book as _pb

            cov, need = _pb.extra_grant_info()
            run.refuse(f"5090 household did not cover the episode region (covered {cov:.0f} < need {need:.0f} MiB)")
        if run.phase != "ended":
            if run.went:
                run._send_end(OR.END_DONE)
            elif run.arm_job >= 0 or run.lend_job >= 0:
                run._send_end(OR.END_CANCEL)
            run._release()
            if reason:
                run.reason = reason
            elif not run.went and run.reason == "-":
                run.reason = f"episode ended in phase {run.phase}: " + (run.wait_note or f"no host forward event reached this attempt before the episode ended (adv_events={run.adv_events})")
                if run.phase == "ready":
                    run.reason = f"episode ended in phase ready: no stage pass ran, last pass refusal = {run.last_pass_why or 'none (no extend forward reached the attempt)'}"
            run.phase = "ended"
        self._track(run)
        self._line(run)

    def note_today_pass(self, tokens: int, wall_ms: float) -> None:
        """Today's path rate (formhp_chunk_fit's pass clock): the base of the effect."""
        if tokens > 0 and wall_ms > 0:
            self.today_rate[_cls(tokens)] = float(tokens) * 1e3 / float(wall_ms)

    def _owners_str(self, run: Any) -> str:
        """``owners=0,1,2 excluded=3,4(why=no_owner_service)``: who owns / sends the episode's MoE windows and which seats of the geometry stay out
        (formhp-pf2bswmm-1110: a seat without an owner service is no owner; the line names it, never silently)."""
        try:
            from flliper.srt import formhp_pf2b_boot as _bt

            ms = getattr(run.env, "ms", None)
            return _bt.owners_line(ms) if ms is not None else "owners=- excluded=-"
        except Exception:  # noqa: BLE001 -- a line never breaks an episode
            return "owners=? excluded=?"

    def _line(self, run: EpisodeRun) -> None:
        if getattr(run, "_said", False):
            return
        run._said = True
        _gain_activity(None)
        try:   # formhp-pf5l2-1113: the episode's booked rows go back with its attempt (idempotent; the gate's episode end does it too)
            from flliper.srt import formhp_pf2b_gate as _gt0

            _gt0.rows_release(getattr(run, "ep", None))
        except Exception:  # noqa: BLE001
            pass
        try:   # formhp-pf2b-bufswap-1121: the buffer-swap executor's hold for this episode's place swap ends with the episode (a swap still returning owns the channel itself)
            from flliper.srt import formhp_pf2b_swapbuild as _sbr

            _sbr.bufswap_release("episode end")
        except Exception:  # noqa: BLE001
            pass
        c = run.clock
        LAST_EPISODE_END[0] = time.monotonic()
        try:   # formhp-pf2b-hostroom-1122 (plan step 2): today's sizing again; what the 5090 held and streamed, for the comparison with the READY census
            from flliper.srt import formhp_pf2b_hostroom as _hr

            _snd = getattr(run, "lb_sender", None)
            if _snd is not None:
                from flliper.srt import formhp_pf2b_lbswap as _lbs2
                from flliper.srt.formhp_worker_forward import get_formhp_host_runtime as _grt

                _fw = getattr(getattr(_snd, "form_wave", None), "stats", None) or {}
                _np_ = max(1, int(c.get("mbs", 0) or 0))
                logger.info("%s episode=%d 5090 at the episode's end: HOST-CENSUS %s | streamed layers=%d experts=%d (%.0f per block) gib=%.1f waves=%d ms=%.0f (%.0f per block)"
                            " split_ms[sync=%.0f pre=%.0f get=%.0f land=%.0f tier=%.0f rel=%.0f] landed=%d reused=%d layer_resets=%d | layer by layer: passes=%d "
                            "blocks=%d calls=%d ms=%.0f | pipeline: passes of several pieces=%d pieces=%d %s (sync = the id read waiting for the stream's queued copies and tier "
                            "calls; get = the ring's records; land = issuing the H2D copies; tier = issuing the tier call; reused = experts a block found landed "
                            "by an earlier block of the same layer)",
                            _lbs2.MARK, int(run.episode), lb_host_census(run, _grt()), int(_fw.get("layers", 0)), int(_fw.get("experts", 0)),
                            float(_fw.get("experts", 0)) / _np_, float(_fw.get("bytes", 0)) / 2**30, int(_fw.get("waves", 0)), float(_fw.get("ms", 0.0)),
                            float(_fw.get("ms", 0.0)) / _np_, float(_fw.get("sync", 0.0)), float(_fw.get("pre", 0.0)), float(_fw.get("get", 0.0)),
                            float(_fw.get("land", 0.0)), float(_fw.get("tier", 0.0)), float(_fw.get("rel", 0.0)), int(_fw.get("landed", 0)),
                            int(_fw.get("reused", 0)), int(_fw.get("resets", 0)), int(c.get("lw_passes", 0)), int(c.get("lw_blocks", 0)),
                            int(c.get("lw_calls", 0)), float(c.get("lw_ms", 0.0)), int(c.get("pp_passes", 0)), int(c.get("pp_pieces", 0)),
                            handover_marks_line(run))
                if int(_fw.get("raw", 0)) or int(_fw.get("raw_failed", 0)):      # (310)
                    logger.info("%s episode=%d 5090 stream FROM CPU ROWS: experts=%d (%.0f per block) of %d landed, gib=%.1f, launches=%d, ms=%.0f "
                                "(%.1f per block, issuing: DMA of the rows + one conversion launch a batch + the slots' writes), failed=%d "
                                "(the form store served them), torn=%d (formhp-pf2b-rawrows-1128: one copy of a displaced expert in host RAM -- "
                                "its CPU row; %s=0 = the form ring's second copy)",
                                _lbs2.MARK, int(run.episode), int(_fw.get("raw", 0)), float(_fw.get("raw", 0)) / _np_, int(_fw.get("landed", 0)),
                                float(_fw.get("raw_bytes", 0)) / 2**30, int(_fw.get("raw_launches", 0)), float(_fw.get("raw_ms", 0.0)),
                                float(_fw.get("raw_ms", 0.0)) / _np_, int(_fw.get("raw_failed", 0)), int(_fw.get("raw_torn", 0)), _lbs2.RAW_ROWS_ENV)
                _hcl = handover_clock_line(run)             # (215)
                if _hcl:
                    logger.info(_hcl)
            try:    # (111) the layers landed ahead on the copies' own stream
                _snd11 = getattr(run, "lb_sender", None)
                _st11 = getattr(getattr(_snd11, "form_wave", None), "stats", None)
                if _st11 is not None:
                    from flliper.srt import formhp_pf2b_lbswap as _lbs11

                    logger.info("%s episode=%d 5090 layers landed ahead: %s taken=%d missed=%d issue_ms=%.0f of whole=%d layer loads (taken = the layer's "
                                "copies ran on their own stream while the card computed the layer before; missed = the card lost an expert since, the "
                                "layer was landed again at its first call; formhp-pf2b-layerahead-1124)", _lbs11.MARK, int(run.episode),
                                "on" if _lbs11.layer_ahead_on() else "OFF", int(_st11.get("ahead_hits", 0)), int(_st11.get("ahead_miss", 0)),
                                float(_st11.get("ahead_ms", 0.0)), int(_st11.get("whole", 0)))
            except Exception:  # noqa: BLE001
                pass
            try:    # (109) how the stream's records were copied since the READY: runs of records at one stride = one 2D copy per field
                from flliper.srt.layers.moe import formhp_swap_cascade as _sc9

                _l0 = getattr(run, "_land_stats0", None) or {}
                _l1 = dict(_sc9.LAND_STATS)
                _rec, _runs, _calls = (int(_l1.get(k_, 0)) - int(_l0.get(k_, 0)) for k_ in ("records", "runs", "calls"))
                if _rec > 0:
                    logger.info("%s episode=%d 5090 land runs: records=%d runs=%d (%.1f records a run) driver_calls=%d refused_2d=%d (one call per "
                                "record and field would be %d; refused = 2D copies the runtime did not take, copied record by record; %s=0 = no "
                                "runs)", _lbs2.MARK, int(run.episode), _rec, _runs, _rec / max(1, _runs), _calls,
                                int(_l1.get("refused", 0)) - int(_l0.get("refused", 0)), _rec * 6, _sc9.LAND_RUNS_ENV)
            except Exception:  # noqa: BLE001 -- an instrument
                pass
            if _snd is not None:    # (57) the same reading at the episode's end (before the room's own give-back at prefill-done)
                logger.info("%s episode=%d ROOM-LAYOUT at the episode's end: %s", _hr.MARK, int(run.episode), _hr.room_layout_line())
            _d = getattr(run, "lb_direct", None)
            if _d is not None:      # (56) the stream's own reader: what came out of the page cache, what from the NVMe
                _d.stop_warm()
                logger.info("%s episode=%d 5090 record reader at the episode's end: %s", MARK, int(run.episode), _d.line())
        except Exception as exc:  # noqa: BLE001 -- an instrument; the end line below stands
            logger.info("%s episode=%s host end census unreadable (%s: %s)", MARK, getattr(run, "episode", "?"), type(exc).__name__, str(exc)[:120])
        finally:
            _host_room_end(run)       # whatever the census did: the episode's sizing ends HERE (today's prefill must never be asked at a block's need)
        try:   # pf5l3d-1113 (K9): ONE end line per episode in EVERY end path (every path ends in _line, once): the named reason, never a bare phase label
            _sw = getattr(run, "swap", None)
            _pl = getattr(_sw, "plan", None)
            from flliper.srt import formhp_pf2b_swapbuild as _sbx

            logger.info("%s episode=%d END reason=%s phase=%s went=%d passes=%d adv_events=%d streamed_to_cpu=%d expert_moves=%d streamed_decode_rounds=%d streamed_decode_ms=%.0f read_cpu_ms=%s restore_cpu_ms=%s host_rss_mib=%.0f", MARK, run.episode, run.end_reason(),
                        run.__dict__.get("end_phase", run.phase), int(run.went), int(c.get("passes", 0)), int(getattr(run, "adv_events", 0)),
                        len(getattr(_pl, "to_cpu", ()) or ()), len(getattr(_pl, "to_host", ()) or ()) + len(getattr(_pl, "to_cpu", ()) or ()), STREAMED_DECODE["rounds"], float(STREAMED_DECODE.get("ms", 0.0)),
                        (getattr(_sw, "clock", {}) or {}).get("read_cpu_ms", "-"), (getattr(_sw, "clock", {}) or {}).get("restore_cpu_ms", "-"), _sbx.rss_mib())
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        tok_s = c["tokens"] * 1e3 / c["wall_ms"] if c["wall_ms"] > 0 else 0.0
        today = self.today_rate.get(_cls(max(1, int(c["tokens"]) or int(getattr(run.ep, "rest_rows", 0)))), 0.0)
        measured = _emit_pipe(run)          # PF5a: the PIPE line of an episode that ran; today's tok/s from today's own measured rounds (0.0 = none near)
        if measured > 0:
            today = measured
        run.today_tok_s = today
        line = (f"{MARK} episode={run.episode} stages={stages_str(run.order)} layers_per_card={layers_per_card(run.order)} "
                f"{self._owners_str(run)} tok_s={tok_s:.0f} today_tok_s={today:.0f} passes={c['passes']} mbs={c['mbs']} tokens={c['tokens']} "
                f"v100_weights_mib={run.v100w['mib']:.0f} v100_stream_ms={run.v100w['ms']:.1f} {_s5a_fields(run)} "
                f"{_room_short_str(run)} mixed_refused={MIXED_REFUSED[0]} fallback={run.reason if run.reason else '-'}")
        self.lines.append(line)
        logger.info("%s", line)
        _fe_episode(run.went, tok_s, today, c["passes"], run.reason)
        self._forced_line(run, tok_s)

    def _forced_line(self, run: Any, tok_s: float) -> None:
        """formhp-einecode FORCE: the outcome of a FORCED test episode (the planner said pf2a, the gate planned the stages anyway): ONE line with the episode, the stages, the tokens, the measured
        tok_s against the planner's pf2a prediction, the outcome -- ran, or REFUSED with the reason -- and the error. A refusal here is a finding, never a silent return."""
        fo = getattr(getattr(run, "ep", None), "forced", None)
        if not fo:
            return
        went = bool(getattr(run, "went", False))
        err = str(getattr(run, "reason", "") or "-")
        passes = int(getattr(run, "clock", {}).get("passes", 0))
        logger.info("FORMHP-PF2B-FORCED episode=%s forced#%d result=%s stages=%s cards=%s tokens=%d tok_s=%.0f planned_tok_s=%.0f pf2a_tok_s_predicted=%.0f passes=%d error=%s natural=%s",
                    getattr(run, "episode", "?"), int(fo.get("n", 0)), "RAN" if went else "REFUSED", stages_str(run.order) if went else "-", "+".join(fo.get("cards", ())),
                    int(fo.get("tokens", 0)), tok_s, float(fo.get("tok_s", 0.0)), float(fo.get("pf2a_tok_s", 0.0)), passes, "-" if went and err == "-" else err, fo.get("natural", "-"))
        try:   # formhp-pf2brun-b5-1113: the Soll-Kennzahl (FEATURE-EFFECT pf2b-forced-run): RAN = passes >= 1 and tok_s > 0
            from flliper.srt import formhp_pf2b_forcefx as _fx

            c = getattr(run, "clock", {})
            today = getattr(run, "today_tok_s", None)
            if today is None:
                today = self.today_rate.get(_cls(max(1, int(c.get("tokens", 0)) or int(getattr(run.ep, "rest_rows", 0)))), 0.0)
            _fx.note_outcome(int(fo.get("n", 0)), went, passes, tok_s, today, err, episode=getattr(run, "episode", None))
        except Exception:  # noqa: BLE001 -- an instrument never breaks the line
            pass


FINITE_EVERY_ENV = "FLLIPER_FORMHP_PF2B_FINITE_EVERY_LAYER"


def _finite_probe_here(run: Any, l0: int, l1: int) -> bool:
    """formhp-pf2b-finiteonce-1124 (139): the host's finite probe reads what the 5090 HANDS ON -- the output of the last layer of its segment.

    (33) wrote it "once per host segment and episode". Since the 5090 computes a pass layer by layer ((54)) every layer is a "segment" of its
    own: Z1C47 (339a289feb), every episode: 31 "HOST-FINITE layers=[k,k+1) ... rows=16384" lines -- 30 layers x (input + output) = 60 reads
    of the card over a 16k piece ([16384, 10240] values each), in the piece whose layers the copies of the next layer are meant to run
    beside. The stage cards probe ONE block an episode ("PF2B-STAGE FINITE": 1). Now: the layer that ends the 5090's segment (and any call
    that spans more than one layer, the form before (54)). ``FLLIPER_FORMHP_PF2B_FINITE_EVERY_LAYER=1`` = every layer again (the search for a
    layer that breaks the values: (108))."""
    if int(l1) - int(l0) != 1 or str(os.environ.get(FINITE_EVERY_ENV, "0") or "0").strip().lower() in ("1", "true", "yes", "on"):
        return True
    end = getattr(run, "_finite_host_end", None)
    if end is None:
        try:
            end = max(int(s_.l1) for s_ in run.plan.stages if s_.card == HOST and int(s_.l1) > int(s_.l0))
        except Exception:  # noqa: BLE001 -- unknown: every layer, as before
            end = -1
        try:
            run._finite_host_end = end
        except Exception:  # noqa: BLE001
            pass
    return end < 0 or int(l1) == int(end)


#: (134) the phases of an attempt in which NO forward runs (the scheduler thread stands in them; "lendopen" rides on today's pass)
_PREP_BLOCKING = ("lendwait", "mapwait", "arm", "armwait", "v100w", "go")


def prep_blocking_ms(run: Any) -> float:
    """(134) how long the attempt stood in its blocking phases before the READY (EpisodeRun._phase_log, (116))."""
    log = list(getattr(run, "_phase_log", None) or ())
    ms = 0.0
    for (a_, ta), (_b, tb) in zip(log, log[1:]):
        if a_ in _PREP_BLOCKING:
            ms += (tb - ta) * 1e3
        if _b == "ready":
            break
    return ms


def _lb_price_note(run: Any, g: Any, c: Any) -> None:
    """(134) formhp_pf2b_lbprice's line of a layer-bound episode that ran. Never raises."""
    try:
        sw = getattr(run, "swap", None)
        if not hasattr(sw, "place"):
            return                      # not the layer-bound form
        from flliper.srt import formhp_pf2b_lbprice as _lbp

        ms, src = g.predict_today_ms(16384)             # today's rounds near the scheduler's chunk: what the rest would run as
        v_today = (16384.0 / ms * 1e3) if ms else 0.0
        why = str(getattr(run, "reason", "") or "")
        _lbp.note_episode(episode=getattr(run, "episode", "?"), tokens=int(c.get("tokens", 0)), wall_ms=float(c.get("wall_ms", 0.0)),
                          prep_ms=prep_blocking_ms(run), end_ms=float((getattr(sw, "clock", None) or {}).get("back_ms", 0.0) or 0.0),
                          v_today=v_today, today_src=str(src), counted=not why.startswith("abort"))
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _emit_pipe(run: Any) -> float:
    """PF5a: the FORMHP-PF2B-PIPE line of an episode that ran (passes >= 1); returns today's MEASURED tok/s (0.0 when no today's round was near the pass sizes, or the switch is off).
    The planner's own figures ride on the line next to the measured ones (gain_planned), so the line is also the price check. Never raises."""
    g = _gain_mod()
    c = getattr(run, "clock", None) or {}
    if g is None or int(c.get("passes", 0)) < 1:
        return 0.0
    try:
        g.say_on_once()
        plan = getattr(run, "plan", None)
        fo = getattr(getattr(run, "ep", None), "forced", None) or {}
        planned = float(fo.get("tok_s", 0.0) or getattr(plan, "tok_s", 0.0) or 0.0)
        pf2a = float(fo.get("pf2a_tok_s", 0.0) or getattr(plan, "pf2a_tok_s", 0.0) or 0.0)
        live = [s_ for s_ in (getattr(plan, "stages", None) or ()) if getattr(s_, "layers", 0) > 0]
        line, figs = g.pipe_line(episode=getattr(run, "episode", "?"), stages=stages_str(run.order), layers=layers_per_card(run.order), cards=len(live) or len(getattr(run.order, "segments", ()) or ()),
                                 passes=int(c.get("passes", 0)), mbs=int(c.get("mbs", 0)), tokens=int(c.get("tokens", 0)), wall_ms=float(c.get("wall_ms", 0.0)),
                                 pass_rows=list(getattr(run, "pass_rows", ()) or ()), planned_tok_s=planned, planner_pf2a_tok_s=pf2a, ready_ms=getattr(run, "first_go_ms", None),
                                 forced=int(fo.get("n", 0)) or None, went=bool(getattr(run, "went", False)), track_carried=int(getattr(run, "track_carried", 0) or 0))
        logger.info("%s", line)
        g.note_episode(figs)
        _lb_price_note(run, g, c)       # (134) the layer-bound form's own price: what the episode cost around its passes, the break-even rest
        try:   # formhp-pf2b-pf5b-1113: the measured / planned ratio teaches the planner's verdict (formhp_pf2b_calib)
            from flliper.srt import formhp_pf2b_calib as _cal

            _cal.note(figs, episode=getattr(run, "episode", "?"))
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        return float(figs.get("today", 0.0) or 0.0)
    except Exception:  # noqa: BLE001 -- an instrument never breaks the line
        logger.exception("%s PF5a PIPE line failed", MARK)
        return 0.0


def _room_short_str(run: Any) -> str:
    """``room_short=3080a:3361/3012``: the cards whose planned need is over their limit, on the RUN line (named, never silent). ``room_short=-``
    when every card's need fits its limit."""
    rs = getattr(run, "room_short", None) or {}
    if not rs:
        return "room_short=-"
    return "room_short=" + ",".join(f"{card_of_rank(r)}:{n:.0f}/{lim:.0f}" for r, (n, lim) in sorted(rs.items()))


def _s5a_fields(run: "EpisodeRun") -> str:
    """S5a: the FORMHP-PF2B-RUN fields of the V100-as-owner path: ``owners`` (the ranks with a region this episode), ``regions_mib`` per owner (the layout's bytes),
    ``posten`` per stage card (the split of its ONE ask: pf2b_regionen / pf2b_stufe / pf2b_graph) and ``graph_src`` of a V100's pf2b_graph (measured | pool | none; pool = a boot-captured stage whose ask is its boot pool, R7 11.11.)."""
    lay = getattr(run, "layout", None)
    own = ",".join(str(r) for r in (getattr(run, "owners", ()) or ())) or "-"
    reg = ",".join(f"{r}:{lay.mib(r):.1f}" for r in range(int(lay.world)) if lay.total(r) > 0) if lay is not None else "-"
    pst = ";".join(f"{c}:" + "/".join(f"{k.replace('pf2b_', '')}={v:.0f}" for k, v in sorted(d.items()))
                   for c, d in sorted((getattr(run, "posten", None) or {}).items())) or "-"
    gs = ",".join(f"{c}:{w}" for c, w in sorted((getattr(run, "_graph_src", None) or {}).items())) or "-"
    return f"region_owners={own} regions_mib={reg or '-'} posten={pst} graph_src={gs}"


def go_record(pb: PassBlocks) -> Any:
    """The GO cells of a pass WITH its manifest (blocks + logit rows: F1 of the interface file -- a V100 stage then needs no scheduler);
    an order module without the manifest encoding gives the plain GO."""
    try:
        return OR.go_cells(pb.pass_no, len(pb.blocks), False, blocks=pb.blocks, logit_rows=pb.logit_rows)
    except TypeError:
        return OR.go_cells(pb.pass_no, len(pb.blocks), False)


@contextlib.contextmanager
def host_rounds(rt: Any, order: OR.StageOrder):
    """The host runtime's cursor walks only the host's layers during a stage pass -- ONE round per micro-batch, the count the peers keep from
    GO (their cursor range = the host layers). Restored to 0..L-1 after the pass (a broken window leaves the cursor broken, as today)."""
    cur = getattr(rt, "_cursor", None) if rt is not None else None
    lays = [l for a, b in order.host_layers(HOST_RANK) for l in range(int(a), int(b))]
    if cur is None or not lays:
        yield
        return
    ords = [int(rt.layer_ordinal(l)) for l in lays] if hasattr(rt, "layer_ordinal") else lays
    cur.set_range(ords)
    try:
        yield
    finally:
        if getattr(cur, "broken", None) is None:
            try:
                cur.set_range(None)
            except Exception as exc:  # noqa: BLE001 -- mid-round after an abort: named, the epoch is broken anyway
                cur.broken = exc


def _is_extend(forward_batch: Any) -> bool:
    """Is this forward an EXTEND (prefill chunk) -- ``forward_mode.is_extend()`` (MIXED included)? A batch without a mode is taken as one (tests)."""
    m = getattr(forward_batch, "forward_mode", None)
    f = getattr(m, "is_extend", None)
    try:
        return True if f is None else bool(f())
    except Exception:  # noqa: BLE001
        return True


def _cls(tokens: int) -> int:
    t = int(tokens)
    return 0 if t < 16384 else 1 if t < 65536 else 2


def _device(mr: Any) -> Any:
    d = getattr(mr, "device", None)
    if isinstance(d, str) and d.startswith("cuda") and ":" not in d:
        d = torch.device("cuda", int(getattr(mr, "gpu_id", 0) or 0))
    return d


def _aux_ids(mr: Any) -> List[int]:
    m = getattr(mr, "model", None)
    inner = getattr(m, "model", None)
    return sorted(int(i) for i in (getattr(inner, "_dflash_completed_layer_ids", ()) or ()))


def _card_of_layer(order: OR.StageOrder, l: int) -> int:
    for s in order.segments:
        if s.l0 <= int(l) < s.l1:
            return int(s.card_rank)
    return -1


def owner_part_views(bw: Any, rp: Any, ms: Any) -> Dict[int, torch.Tensor]:
    """The WHOLE sender inboxes the 5090 writes partials into (window-relative offsets incl. the arrive flags):
    formhp_pf2b_sender.whole_window_views(...)[1]; built the same way here when the host has no request route of its own (the host's stage
    layers use today's exchange, so the plan holds no ("req", 0, o) routes)."""
    from flliper.srt import formhp_pf2b_sender as SD

    try:
        return dict(SD.whole_window_views(bw, rp, ms, HOST_RANK)[1])
    except KeyError:
        from flliper.srt.formhp_pf2b_regions import Route

        out: Dict[int, torch.Tensor] = {}
        for s in ms.foreign_senders(HOST_RANK):
            r = rp.routes.get(("part", HOST_RANK, int(s), -1))
            if r is None:
                continue
            out[int(s)] = bw.view(Route("part", HOST_RANK, int(s), r.region, 0, ms.required_sender_window_bytes(s), framed=r.framed), "src")
        return out


def _start_owner(run: EpisodeRun, e: HostEnv) -> Any:
    """The 5090's owner service for the foreign senders (stage cards), armed per pass by the pass runner; its waits run on its own thread."""
    try:
        bw = run.win()
        senders = sorted({s.card_rank for s in run.order.segments if s.card_rank != HOST_RANK})
        parts = owner_part_views(bw, run.region_plan, e.ms)
        return e.owner_factory(e.ms, HOST_RANK, bw.own("req"), parts, e.host_partial,
                               framed_to=frozenset(senders), device=None, mode="auto", episode=int(getattr(run.order, "episode", 0)))
    except Exception as exc:  # noqa: BLE001
        raise StageAbort(f"{MARK} episode={run.episode}: the 5090 owner service did not start: {type(exc).__name__}: {exc}") from exc


class _PassRunner:
    """One stage pass on the host (see the module docstring for the order of the links)."""

    def __init__(self, run: EpisodeRun, mr: Any, fb: Any, reqs: List[PassReq], pb: PassBlocks):
        self.run, self.mr, self.fb, self.reqs, self.pb = run, mr, fb, reqs, pb
        self.env, self.wire, self.order = run.env, run.wire, run.order
        self.segs = self.order.plan_segments()
        self.padded, self.pad_in = link_segments(self.segs)
        self.n = len(self.segs)
        self.L = max(b for _c, _a, b in self.segs)
        self.fam = _qsa_layers(self.L)
        self.slot_of: Dict[int, int] = {}
        self.row0: Dict[int, int] = {}
        self.pre: Dict[int, int] = {}
        slots = fb.req_pool_indices.tolist() if hasattr(fb.req_pool_indices, "tolist") else list(fb.req_pool_indices)
        o = 0
        for r, s in zip(reqs, slots):
            ordn = run.passes.ordinal[r.rid]
            self.slot_of[ordn], self.row0[ordn], self.pre[ordn] = int(s), o, int(r.prefix)
            o += int(r.rows)
        self.pools = self.env.pools if self.env.pools is not None else HostPools(mr)
        self.logit_rows: Dict[int, torch.Tensor] = {}     # request ordinal -> completed stream row (flat hc)
        self.aux: Dict[int, Dict[int, torch.Tensor]] = {}  # aux layer -> seq -> rows
        #: (86) a pass of several pieces: the captures go here instead (formhp_pf2b_auxpieces.AuxPieces: parked, taken by the draft worker piece by piece)
        self.aux_sink: Any = None
        self.stage_fn = self.env.stage_fn or _real_stage

    # -- helpers ------------------------------------------------------------------------------------------------------------------------
    def _remote(self, si: int) -> bool:
        return self.segs[si][0] != HOST

    def _rank(self, si: int) -> int:
        return int(OR.RANKS[self.segs[si][0]])

    def _li(self, si: int) -> int:
        return si + self.pad_in

    def _rows_of(self, blk) -> torch.Tensor:
        idx = []
        for s in blk.segs:
            if int(s.req) < 0:        # pf2b-prefill-pf2b-1111 part 4c: the padding scratch segment has no home input row
                continue
            b = self.row0[s.req] + (s.pos0 - self.pre[s.req])
            idx.extend(range(b, b + s.length))
        return torch.as_tensor(idx, dtype=torch.long)

    def _attn(self, si: int) -> List[int]:
        _c, a, b = self.segs[si]
        return [l for l in range(a, b) if self.fam[l]]

    def _gdn(self, si: int) -> List[int]:
        _c, a, b = self.segs[si]
        return [l for l in range(a, b) if not self.fam[l]]

    # -- the pass -----------------------------------------------------------------------------------------------------------------------
    def execute(self) -> Any:
        self._blk_cache: Dict[int, Any] = {}      # (101) blk.seq -> (spec, input ids) of this pass (formhp_pf2b_exec._real_stage)
        _vw = verdict_watch_begin(getattr(self, "run", None))       # (449) a stage card's FAILED verdict is read BESIDE the pass
        try:
            with sync_census("host pass", int(getattr(getattr(self, "run", None), "episode", -1) or -1)):
                return self._execute()
        finally:
            if _vw is not None:
                _vw.stop()

    def _failed_check(self) -> None:
        PASS_BEAT[0] = time.monotonic()           # (453) the pass lives: one store a checkpoint
        _loads = sys.modules.get("flliper.srt.managers.load_snapshot")      # never imported for this: a process without it has no scheduler
        if _loads is not None:
            _loads.checkpoint()                   # .. and an answer that waits behind this pass is not taken for one of a server that stands
        stage_failed_check(self.run)              # (449) StageAbort when the look beside the pass saw a FAILED verdict

    def _execute(self) -> Any:
        # (319) before this pass queues anything: the device's wait streams are proven beside THIS (the compute) stream, once a boot
        _prove_queues(getattr(getattr(getattr(self, "fb", None), "input_ids", None), "device", None))
        _note_aux_row(self)
        self._first_appearance()
        if self.run.owner is not None and hasattr(self.run.owner, "arm_pass"):
            self.run.owner.arm_pass(self.pb, self.order)
        lag: List[Any] = []
        pieces = self._pieces()
        behind = self._collect_behind()
        group = self._collect_group()           # (91) > 0: the stage cards run in groups -- collect at a group's edge only
        _cb = getattr(self, "_chain_behind", None)
        if not group and callable(_cb):
            _b1 = max(behind, int(_cb()))          # (213) as many blocks under way as the chain has stage cards
            if _b1 != behind and not getattr(self.run, "_chain_said", False):
                try:
                    self.run._chain_said = True
                    logger.info("%s episode=%d CHAIN-DEPTH: %d stage card(s) -> the host collects %d block(s) behind its hand-overs (was %d: two "
                                "blocks under way whatever the chain's length; %s=1 = that order; formhp-pf2b-chaindepth-1125)", MARK,
                                int(getattr(self.run, "episode", -1) or -1), _b1 + 1, _b1, behind, COLLECT_BEHIND_ENV)
                except Exception:  # noqa: BLE001 -- an instrument
                    pass
            behind = _b1
        if len(pieces) < 2:
            ahead = self._host_layerwise()      # (54) the host's first segment of EVERY block, computed layer by layer over the pass; None = block by block
            if ahead is not None:
                _lb_back_ahead(self.run)        # (273) the 5090's layers of the episode's last pass are computed: the put-back's records are read ahead
            for i, blk in enumerate(self.pb.blocks):
                if group and i % group == 0:
                    while lag:
                        self._collect(lag.pop(0))
                self._block(blk, None if ahead is None else ahead.pop(blk.seq))
                lag.append(blk)
                while not group and len(lag) > behind:
                    self._collect(lag.pop(0))
            while lag:
                self._collect(lag.pop(0))
        else:
            # formhp-pf2b-pipeline-1123 (76): the pipeline of the stage cards, taken over for the PIECE -- the 5090 computes piece k layer by layer, hands its
            # blocks to the next card and computes piece k + 1 while the cards behind it compute k and k - 1. The hand-over's device ops (the credit wait
            # of a put: "the receiver took the block before", the copies, the K/V that comes home) queue on a stream of their own; on the compute stream
            # they parked the 5090 behind the stage cards for the whole hand-over.
            self.aux_sink = _aux_pieces_for(self, pieces)
            _sa = getattr(self, "_spec_ahead", None)          # (317) every piece's id read NOW: nothing of a hand-over is queued yet
            if _sa is not None:
                _sa(pieces)
            self.run._ho_last_c = None
            with self._handover() as beside:
                i = 0
                for k_piece, piece in enumerate(pieces):
                    _test_abort_due(self.run, k_piece)       # (133) a TEST switch: an abort inside the pass, on purpose
                    _piece_start_mark(self.run)              # (317) where the compute stream begins this piece
                    ahead = self._host_layerwise(piece)
                    if ahead is not None and k_piece == len(pieces) - 1:
                        _lb_back_ahead(self.run)             # (273) the 5090's last piece of the episode's last pass is computed
                    with beside([] if ahead is None else [ahead[blk.seq] for blk in piece]):
                        for blk in piece:
                            if group and i % group == 0:
                                while lag:
                                    self._collect(lag.pop(0))
                            _hm = _ho_clock_mark(self.run)                  # (215) the hand-over stream reaches this block's put
                            self._block(blk, None if ahead is None else ahead.pop(blk.seq))
                            _ho_clock_mark(self.run, _hm, "put")            # ... its put is through (credit wait, payload, arrive word)
                            lag.append(blk)
                            i += 1
                            while not group and len(lag) > behind:
                                self._collect(lag.pop(0))
                            _ho_clock_mark(self.run, _hm, "collect")        # ... what it collected behind that put has come home
                with beside(()):
                    while lag:
                        self._collect(lag.pop(0))
        self._stage_verdicts()
        self._state_home()
        self._track_home()
        try:   # (230) the pieces' streams the hand-over stream has passed go back to the pass pool now (the state that came home was read: s2 is through)
            from flliper.srt import formhp_pendfree as _pfree

            _pfree.poll_if_queued()
        except Exception:  # noqa: BLE001 -- the next window's poll frees them
            pass
        join = getattr(self.run.owner, "join_pass", None) if self.run.owner is not None else None
        if join is not None:
            join()
        _pass_end_sync(self.run, getattr(self.pb, "pass_no", "?"))     # (240) what came home is THERE before anything else reads it
        return self._logits()

    def _stage_verdicts(self) -> None:
        """formhp-pf2b-passfail-1125 (166d): a stage card that FAILED its pass says so on the END2 page at once -- read HERE, behind the
        pass's collects and before the state that came home is applied: the pass ends by name (StageAbort -> _abort_pass: END, release,
        the request aborted with its radix insert off), nothing of a failed stage is written into the request's state. One load of each
        stage rank's verdict word; no END2 page / no stage ranks: nothing. Z1C79: "card=3080a ... STAGE PASS FAILED", the host
        knew nothing and hung in _state_home."""
        try:
            page = E2.page()
            ranks = list(self.run._stage_ranks()) if page is not None else []
            if not ranks:
                return
            q = page.quorum(ranks, int(self.run.episode))
            bad = list(getattr(q, "failed", ()) or ())
        except Exception:  # noqa: BLE001 -- unreadable: the pass goes on as before
            return
        if bad:
            raise StageAbort(f"{MARK}: stage card(s) of rank {bad} FAILED their pass of episode {int(self.run.episode)} (END2 verdict) -- nothing "
                             "that came home from this pass is applied as state")

    def _first_appearance(self) -> None:
        """STATE_IN + KV_IN of every request new to the episode that has a prefix, on every remote segment (once per request)."""
        behind = getattr(self.pools, "behind_the_load", None)
        for r in self.reqs:
            o = self.run.passes.ordinal[r.rid]
            if o in self.run.seen:
                continue
            self.run.seen[o] = int(r.prefix)
            if int(r.prefix) <= 0:
                continue
            if behind is not None:
                behind = behind()                # (once a pass, in front of its first read: the beginning may still be on its way out of host RAM)
            slot = self.slot_of[o]
            for si in range(self.n):
                if not self._remote(si):
                    continue
                self._failed_check()              # (449) Z1E75: the host stood in the puts below, both V100 had failed their pass
                gdn, attn = self._gdn(si), self._attn(si)
                if not gdn and not attn:
                    continue
                locs = self.pools.locs(slot, 0, int(r.prefix))
                sidx = self.pools.state_idx(slot)
                ck = ck_locs(locs, range(int(r.prefix)), self.pools.ratio) if attn and self.pools.has_qsa() else None
                spec = payload_spec(attn, gdn, self.pools.kv_of, self.pools.state_of, len(locs), 1, gdn_wb=bool(gdn),
                                    qsa_ck=self.pools.qsa_ck if ck is not None else None, n_ck=0 if ck is None else len(ck))
                from flliper.srt.formhp_pf2b_pools import WB_QK
                from flliper.srt.pdflip import p_layer_split as PLS

                pay = PLS.writeback_payload(attn, gdn, self.pools.kv_of, self.pools.state_of, locs, sidx, bool(gdn))
                if ck is not None:
                    for l in attn:
                        pay[f"{WB_QK}{l}"] = PLS.gather_rows(self.pools.qsa_ck(l), ck)
                buf = pack_payload(pay, spec)
                snd = self.wire.sender("state", self._li(si), self._rank(si))
                u = self.wire.next_use("state", self._li(si), "s", byte_puts(buf.numel(), snd.L))
                send_bytes(snd, u, buf, STATE_ARG.pack(o, len(attn) + len(gdn), int(r.prefix)), check=self._failed_check)

    def _collect_behind(self) -> int:
        """How many blocks the host collects BEHIND its hand-overs: 1 (the order since the first stage pass) -- or G - 1 while a stage card lands
        experts itself (formhp-pf2b-stagegroup-1123 (87)): such a card runs its micro-batches in groups of G = formhp_pf2b_lbpool.stage_group()
        layer by layer and sends a group's results only after the group's LAST block arrived. A collect of block k queued before the hand-over of a
        later block of k's group would wait for results that cannot come (the hand-over behind it never leaves) -- with G - 1 behind, the collect of
        k follows the hand-over of k + G - 1, the last block any group of k can hold. The rest is collected at the pass's end, as before."""
        try:
            if _plan_streams(getattr(self.run, "swap", None)):
                from flliper.srt import formhp_pf2b_lbpool as _lbp

                return max(1, int(_lbp.stage_group()) - 1)
        except Exception:  # noqa: BLE001 -- unknown: the order of before
            pass
        return 1

    def _chain_behind(self) -> int:
        """formhp-pf2b-chaindepth-1125 (213): how many blocks the host lets run BEHIND its hand-overs before it collects, by the LENGTH of
        the chain: stage cards - 1 (``collect_behind_for``), so that every stage card has a block while the 5090 hands over the next.

        The order "collect block k - 1 behind the hand-over of block k" keeps TWO blocks under way -- one a card with the 5090 and two
        3080s. With four stage cards half the chain stands empty: the collect of block k - 1 waits until that block has passed ALL of them
        (it is queued on the hand-over's stream in front of the next put). Device, Z1D17 (f32f6803a5), five cards (5090 26 | v100b 1 |
        3080a 9 | v100a 3 | 3080b 9), episode 3, 40 blocks:
          'BLOCK-CLOCK rank=4 ... waited for the arrival 319.9 | received 0.3 | computed 20.1 | waited for the credit 0.2 | sent 129.1 = 469.6'
          'BLOCK-CLOCK rank=3 ... waited for the arrival 302.9 | received 0.3 | computed 59.5 | waited for the credit 0.2 | sent 116.1 = 479.0'
          'DEVCLOCK card=3080a ... waited for its input 272.3 | computed 231.4', the 5090 'layer by layer ... ms=12565' for 53 blocks (237)
        -- EVERY card waits ~300 ms a block for its arrival, NONE for a credit: the chain is starved from its head. Its own work a block
        adds up to ~0.9 s (149 + 231 + 176 + 236 and the links); two blocks under way = one every ~470 ms, what every line shows. With
        three cards the same rule gives 2 x 235 ms = below the 5090's own block (340), so it never showed. The planner prices
        IN_FLIGHT x stages micro-batches under way (formhp_pf2b_stages); the executor kept 2."""
        try:
            return collect_behind_for(sum(1 for si in range(int(self.n)) if self._remote(si)))
        except Exception:  # noqa: BLE001 -- unknown chain: the order of before
            return 1

    def _collect_group(self) -> int:
        """(91) G when the episode's stage cards run in groups (else 0): the host then collects ONLY at a group's edge -- everything pending before
        the first hand-over of the next group, the rest at the pass's end -- never between the hand-overs of one group. Z1C13 showed what the
        collect of block k right behind the hand-over of k + G - 1 costs: it waits (``ck_locs``: a host read on the stream that waits for the last
        card's rows of k) until BOTH stage cards finished the group, while the hand-overs of the next group -- whose credits need the first card back
        at its takes -- stand behind it. At the edge the host has computed its next piece meanwhile (the pipeline), and the first card took every
        K/V of the group that went home before the next group's blocks leave."""
        b = self._collect_behind()
        return b + 1 if b > 1 else 0

    def _pieces(self) -> List[List[Any]]:
        """formhp-pf2b-pipeline-1123 (76): the pass's blocks as consecutive PIECES of at most formhp_pf2b_hostroom.piece_rows rows (the last one the
        smallest: its time on the stage cards is the pass's only tail). ONE piece = the form of (54): not layer-bound, the 5090 not first, the layer order
        off, the piece size 0, a pass within one piece."""
        blocks = list(self.pb.blocks)
        try:
            from flliper.srt import formhp_pf2b_hostroom as _hr

            pz = int(_hr.piece_rows())
        except Exception:  # noqa: BLE001
            pz = 0
        if pz <= 0 or not self._layerwise_applies(blocks):
            return [blocks]
        w = int(getattr(self.order, "width", 0) or 0)
        out: List[List[Any]] = []
        cur: List[Any] = []
        rows = 0
        for blk in blocks:
            r = int(getattr(blk, "rows", 0) or w or 1)
            if cur and rows + r > pz:
                out.append(cur)
                cur, rows = [], 0
            cur.append(blk)
            rows += r
        if cur:
            out.append(cur)
        if len(out) > 1:
            c = self.run.clock
            c["pp_passes"] = int(c.get("pp_passes", 0)) + 1
            c["pp_pieces"] = int(c.get("pp_pieces", 0)) + len(out)
            logger.info("%s episode=%d PIPELINE pass=%s blocks=%d pieces=%s (blocks a piece: the 5090 computes piece k while the stage cards compute the "
                        "pieces before it; hand-over %s)", MARK, int(getattr(self.run, "episode", 0)), getattr(self.pb, "pass_no", "?"), len(blocks),
                        [len(p_) for p_ in out], "on its own stream" if handover_stream_on() else "on the compute stream")
        return out

    def _layerwise_applies(self, blocks: Sequence[Any]) -> bool:
        return not (not layerwise_on() or getattr(self.run, "lb_sender", None) is None or self.pad_in or self.n < 2 or self._remote(0)
                    or not self._remote(1) or len(blocks) < 2)

    @contextlib.contextmanager
    def _handover(self):
        """-> ``beside(tensors)``: a context in which the CURRENT stream is the episode's hand-over stream, entered after everything the compute stream has
        queued so far (the piece's streams) -- ``tensors`` (the piece's streams, allocated on the compute stream) are recorded on it, so their memory is
        not handed out again before the queued copies read it. At the end of the pass (and of an abort) the compute stream waits for the hand-over stream:
        whatever follows -- the state that comes home, the logits, an END's fence -- is behind every hand-over op, as before. A CPU run / the switch off:
        the contexts change nothing (the order of before)."""
        dev = getattr(getattr(self.fb, "input_ids", None), "device", None)
        if getattr(dev, "type", None) != "cuda" or not handover_stream_on():
            yield lambda _tensors=(): contextlib.nullcontext()
            return
        cur = torch.cuda.current_stream(dev)
        s2 = getattr(self.run, "_ho_stream", None)
        if s2 is None:
            from flliper.srt import formhp_devorder as _DO

            # (317) never a torch pool stream; (319) one proven BESIDE the compute stream (the proving ran at the pass's start)
            s2 = self.run._ho_stream = _DO.pf2b_wait_stream(dev, "pf2b-handover")
        _handover_streams_say(self.run, cur, s2)

        marks = getattr(self.run, "_ho_marks", None)
        if marks is None:
            marks = self.run._ho_marks = []

        @contextlib.contextmanager
        def beside(tensors=()):
            # formhp-pf2b-sendfree-1125 (230): the piece's streams are kept by a reference until an event of the hand-over stream passed,
            # not by ``record_stream`` -- the pass allocates in the kept pass pool (a pool route), and while a pool routes torch < 2.13
            # parks every freed block with a stream use for the whole route (formhp_pendfree; the stage cards' finding in
            # formhp_pf2b_stagesvc._send_bytes). Z1C60 "kept[0.30]=4092/3389+640p free 62" was this: a block's stream is
            # 2048 x 10240 bf16 = 40 MiB, parked until the pass's end.
            cuda_ts = [t for t in tensors if t is not None and getattr(t, "is_cuda", False)]
            tk = None
            if cuda_ts:
                from flliper.srt import formhp_pendfree as _pfree

                _pfree.poll_if_queued()
                tk = _pfree.hold(cuda_ts, [s2], rows=0)
                if tk is None:
                    for t in cuda_ts:
                        t.record_stream(s2)
            # (78) an instrument: when the 5090 finished this piece (compute stream) and when its hand-over was through (hand-over stream) -- read at the
            # episode's end (formhp-pf2b-pipeline-1123: Z1C03, pieces [4, 4]: the time outside the 5090 per token stayed 0.129-0.135 ms against 0.139)
            t_host = time.perf_counter()
            try:
                ev_c = torch.cuda.Event(enable_timing=True)
                ev_c.record(cur)
            except Exception:  # noqa: BLE001 -- an instrument
                ev_c = None
            self.run._ho_last_c = ev_c if cuda_ts else None      # (317) a piece's hand-over (the pass's last collects carry no streams)
            self.run._ho_last_c_t = t_host                        # (326) the thread's clock at that event
            _row0 = len(getattr(self.run, "_ho_clock", None) or ())
            s2.wait_stream(cur)
            try:
                with torch.cuda.stream(s2):
                    yield
            finally:
                # (322) the clock rows of THIS hand-over's blocks: read with the next piece's start mark
                self.run._ho_last_rows = (_row0, len(getattr(self.run, "_ho_clock", None) or ())) if cuda_ts else None
                if tk is not None:
                    _pfree.release(tk, poll="head")      # (230) every hand-over op of these streams is queued on s2: the event goes behind them
                    self.run.clock["ho_held"] = int(self.run.clock.get("ho_held", 0)) + 1
            try:
                ev_h = torch.cuda.Event(enable_timing=True)
                ev_h.record(s2)
                marks.append((ev_c, ev_h, (time.perf_counter() - t_host) * 1e3))
            except Exception:  # noqa: BLE001
                pass

        try:
            yield beside
        finally:
            cur.wait_stream(s2)

    def _spec_ahead(self, pieces: Sequence[Sequence[Any]]) -> int:
        """formhp-pf2b-specahead-1128 (317): the spec and the input ids of EVERY piece's host calls, built before the pass's first hand-over is
        queued -> the calls read ahead. They are the pass's: its rows' slots are allocated before the forward (``_collect`` reads the same
        table for every block of the pass).

        Z1D83 (f057efae99), chain g25u (the 5090 24 layers, v100b first behind it), 28.11.: every episode 'HANDOVER-CLOCK ...
        put 16-18 | the collect behind it 168-181 | until the next block's put 185-246 (the piece's compute it waits for)' -- the hand-over
        stream stood as long as a piece's compute AFTER each hand-over (Z1D82, chain g25t: 0.0), 'layer by layer ... calls=192 ms=23754'
        = 124 ms a call against 72. The clock of (129) on two requests: 'slowest: l0:1857+0+12' / 'l0:1986+0+12' -- a piece's FIRST layer
        stood 1.9 s, the other 23 together 1.7 s. py-spy on the scheduler thread (30 s, 50 Hz): 36 % of the time inside the layer loop in
        '<lambda> (formhp_pf2b_exec.py:6765)' = ``pools.locs(...).tolist()``, issued ONCE a piece (the cache of (101) holds it for the
        piece's other layers); four of nine native dumps inside a pass: 'cuMemcpyDtoHAsync_v2 <- cudaMemcpyAsync <- copy_kernel_cuda <-
        tensor_to_list'. A copy from the card into pageable memory runs synchronous inside the driver; issued right behind a piece's
        hand-over it came back only when that hand-over was through -- the 5090 computed a piece and the stage cards computed it, one
        after the other. What it waited for inside the driver is not found (the streams' handles are said per episode now: 'HANDOVER
        STREAMS'); with the reads made before the first hand-over none is issued behind one."""
        if not spec_ahead_on() or self.stage_fn is not _real_stage:
            return 0
        cache = getattr(self, "_blk_cache", None) if nosync_on("cache") else None
        if cache is None:
            return 0
        try:
            if not self._layerwise_applies(list(self.pb.blocks)):
                return 0
            k, n = self._host_wide(), 0
            for piece in pieces:
                for wb, _parts in wide_calls(list(piece), k):
                    if int(wb.seq) not in cache:
                        cache[int(wb.seq)] = _blk_spec(self, self.fb, wb)
                        n += 1
        except Exception as exc:  # noqa: BLE001 -- a call the read ahead could not make: it reads at its first layer, as before
            if not getattr(self.run, "_spec_ahead_said", False):
                self.run._spec_ahead_said = True
                logger.info("%s episode=%s SPEC-AHEAD not made (%s: %s): the pieces read at their first layer", MARK,
                            getattr(self.run, "episode", "?"), type(exc).__name__, str(exc)[:160])
            return 0
        c = self.run.clock
        c["idread_ahead"] = int(c.get("idread_ahead", 0)) + n
        return n

    def _host_layerwise(self, piece: Optional[Sequence[Any]] = None) -> Optional[Dict[int, torch.Tensor]]:
        """formhp-pf2b-pieces-1123 (54), plan step 3 (agreed plan 0a items 8 / 9):
        the 5090's segment of a layer-bound
        pass runs LAYER BY LAYER over the pass's blocks -- every block through layer l, then every block through layer l + 1 -- so the experts of a layer the
        card does not hold are landed once for the whole pass (FormWave's block carries a layer's experts, formhp_pf2b_lbswap) instead of once per 2048-row
        block (Z1B80: 12 512 experts = 32 GiB per block, 301 s of a 311 s episode). The blocks stay the rows' waves: the working memory of a call is a
        block's. -> {block seq: the stream after the segment's last layer}; None = the order of before (block by block): not layer-bound, the 5090 not
        first, an input pad, one block, ``FLLIPER_FORMHP_PF2B_LAYERWISE=0``.

        The same arithmetic in another order: K/V, the QSA keys, the GDN state and the ring are PER LAYER (layer l sees block 1, 2, ... in the same order as
        before; what it reads of block k - 1 it wrote itself). The layers up to the last PLE layer stay ONE group, run block by block as before: the PLE
        layer's n-gram history is the request's, advanced with the embedding of a block -- layer 1 of block 1 must not see the history of block k."""
        blocks = list(self.pb.blocks)
        if not self._layerwise_applies(blocks):
            return None
        if piece is not None:
            blocks = list(piece)        # (76) one PIECE of the pass: the same order over its blocks (a piece of one block: that block through every layer)
        _c, a, b = self.segs[0]
        a, b = int(a), int(b)
        try:
            from flliper.srt import formhp_pf2b_stages as _st

            raw = os.environ.get("FLLIPER_FORMHP_PF2B_PLE_LAYERS")
            ple = [int(x) for x in raw.split(",") if x.strip()] if raw is not None else [int(x) for x in _st.PLE_LAYERS]
        except Exception:  # noqa: BLE001 -- unknown: the whole segment stays one group (the order of before)
            return None
        # (58) by default NO group: the PLE batch is built in the forward whose stage range holds the PLE layer, from THAT forward's own batch and the request's
        # stored tokens (models/qwen4_exp.py: ``_prepare_ple_batch(input_ids, forward_batch)`` "once per forward", under ``self._stage_has_ple``) -- nothing the
        # embedding of a block advances; the PLE layer's short-conv state is its own, per layer, like every other state. Z1B86 (with the group): layers 0-1 ran
        # block by block and landed their experts again for every block -- "layer_resets=158", ~20 000 of the 69 051 experts landed (54 of 178 GiB).
        # FLLIPER_FORMHP_PF2B_LAYERWISE_PLE_GROUP=1 = the layers up to the last PLE layer as one group, block by block.
        grp = str(os.environ.get("FLLIPER_FORMHP_PF2B_LAYERWISE_PLE_GROUP", "0") or "0").strip().lower() in ("1", "true", "yes", "on")
        head = max([a] + [p_ + 1 for p_ in ple if a <= p_ < b]) if grp else a
        groups = ([(a, head)] if head > a else []) + [(l, l + 1) for l in range(head, b)]
        t0 = time.perf_counter()
        xs: Dict[int, Optional[torch.Tensor]] = {blk.seq: None for blk in blocks}
        # formhp-pf2b-hostwide-1124 (104): the 5090 computes several blocks in ONE call per layer where they are one request's consecutive rows
        calls = wide_calls(blocks, getattr(self, "_host_wide", lambda: 1)())
        ws: List[Optional[torch.Tensor]] = [None] * len(calls)
        for gi, (l0, l1) in enumerate(groups):
            for ci, (wb, _parts) in enumerate(calls):
                ws[ci] = self.stage_fn(self.mr, self.fb, wb, l0, l1, ws[ci], gi == 0, self)
        for ci, (wb, parts) in enumerate(calls):
            y = ws[ci]
            if parts is None:
                xs[wb.seq] = y
                continue
            for blk, off, n in parts:
                yi = y[off: off + n]
                if int(blk.rows) > n:                # the padded last block: the hand-off carries the full width, the scratch rows are zeros
                    yi = torch.cat([yi, torch.zeros(int(blk.rows) - n, int(yi.shape[1]), dtype=yi.dtype, device=yi.device)], dim=0)
                xs[blk.seq] = yi
        c = self.run.clock
        c["lw_passes"] = int(c.get("lw_passes", 0)) + 1
        c["lw_blocks"] = int(c.get("lw_blocks", 0)) + len(blocks)
        c["lw_calls"] = int(c.get("lw_calls", 0)) + len(groups) * len(calls)
        c["lw_ms"] = float(c.get("lw_ms", 0.0)) + (time.perf_counter() - t0) * 1e3
        return xs  # type: ignore[return-value]

    def prime_abort(self) -> int:
        """formhp-pf2b-abortlinks-1124 (118): the hand links this pass WOULD fill exist in the wire's sender cache -- so an abort's release of the
        arrival words (Wire.release_peers, "the inventory is the wire's sender cache, filled as the pass built its links") reaches the stage cards
        even when the pass ended before its first hand-over. -> links made sure of.

        Layer by layer the 5090 computes its whole segment before the first block leaves it ((54)): whatever ends the pass there (an allocation, a
        copy the runtime refuses, a record the ring cannot give) ends it with NO hand sender built. The stage cards had queued their takes; no word
        was released; their threads stood in the card's wait until the link's deadline. Z1C29 (42 s; "STOP card=3080b ... why=
        ended mid-pass (END announced on the board) stuck=1 stop=withheld", "ROWS XPUT ... not acked ... 10.0 s") (3 min, twice
        "waiting=4845" for 90 s), Z1C31 ("ROWS XPUT ... of card 1 not answered within 90 s", "layer-bound put-back failed: ...
        BACK(episode end) of card 1 incomplete: done 0 of 5273" -- the cards' rows were not put back, the boot was lost)."""
        n = 0
        if self.pad_in:
            self.wire.sender("hand", 0 + 1, self._rank(0))
            n += 1
        for si in range(self.n):
            if self._remote(si):
                continue
            if si + 1 < self.n and self._remote(si + 1):
                self.wire.sender("hand", self._li(si) + 1, self._rank(si + 1))
                n += 1
        return n

    def _host_wide(self) -> int:
        """(104) blocks per host call: the setting -- only for the real stage function (a test's toy stage sees the blocks as they are)."""
        if self.stage_fn is not _real_stage and not getattr(self, "wide_any", False):
            return 1
        try:
            from flliper.srt import formhp_pf2b_hostroom as _hr

            return int(_hr.host_wide_now())      # (117) one block a call until the boot's first block is measured
        except Exception:  # noqa: BLE001
            return 1

    def _block(self, blk, x0: Optional[torch.Tensor] = None) -> None:
        self._failed_check()                      # (449)
        rows = self._rows_of(blk)
        ids = self.fb.input_ids[h2d(rows, self.fb.input_ids.device)]      # (101) no host wait: the hand-over's ops queue behind the piece's compute
        if int(blk.rows) > ids.numel():
            # pf2b-prefill-pf2b-1111 part 4c: the padding scratch rows flow through the chain at id 0 (their compute is discarded, no home
            # write-back); the hand-off carries the full width so every stage runs the same (W, n) form -- the V100 never captures a tail width.
            ids = torch.cat([ids, torch.zeros(int(blk.rows) - ids.numel(), dtype=ids.dtype, device=ids.device)])
        x: Optional[torch.Tensor] = None
        if self.pad_in:
            emb = _embed(self.mr, ids)
            snd = self.wire.sender("hand", 0 + 1, self._rank(0))
            snd.put(self.wire.next_use("hand", 1, "s"), blk.pack(), emb, ids=ids)
        for si in range(self.n):
            if self._remote(si):
                continue
            li = self._li(si)
            first = si == 0
            if not first:
                if self._remote(si - 1):
                    x = torch.empty(int(blk.rows), _hc_cols(self.mr), dtype=_dtype(self.mr), device=ids.device)
                    rcv = self.wire.receiver("hand", li, self._rank(si - 1))
                    rcv.take(self.wire.next_use("hand", li, "r"), int(blk.rows), x)
                    handoff(rcv, x)
            _c, a, b = self.segs[si]
            if first and x0 is not None:
                x = x0                      # (54) the host's first segment of this block was computed layer by layer over the pass (``_host_layerwise``)
            else:
                x = self.stage_fn(self.mr, self.fb, blk, a, b, x if not first else None, first, self)
            if si + 1 < self.n and self._remote(si + 1):
                snd = self.wire.sender("hand", li + 1, self._rank(si + 1))
                snd.put(self.wire.next_use("hand", li + 1, "s"), blk.pack(), x, ids=ids)
            if si == self.n - 1:
                for o, r in self.pb.logit_rows.get(blk.seq, []):
                    self.logit_rows[o] = x[r].clone()

    def _collect(self, blk) -> None:
        """One block behind: the output rows of a remote last segment, the KV landing of every remote QSA segment."""
        self._failed_check()                      # (449)
        if self._remote(self.n - 1):
            sel = self.pb.logit_rows.get(blk.seq, [])
            if sel:
                li_out = self.n + self.pad_in
                y = torch.empty(len(sel), _hc_cols(self.mr), dtype=_dtype(self.mr), device=self.fb.input_ids.device)
                rcv = self.wire.receiver("hand", li_out, self._rank(self.n - 1))
                rcv.take(self.wire.next_use("hand", li_out, "r"), len(sel), y)
                handoff(rcv, y)
                for j, (o, _r) in enumerate(sel):
                    self.logit_rows[o] = y[j]
        for si in range(self.n):
            attn = self._attn(si)
            if not self._remote(si) or not attn:
                continue
            locs, pos = self._block_locs(blk)
            ck = ck_locs(locs, pos, self.pools.ratio) if self.pools.has_qsa() else None
            tail = ks_tail_positions(blk.segs, self.pools.ratio) if getattr(self.pools, "has_ks", lambda: False)() else []
            ks_loc = (h2d(torch.as_tensor([ring_slot(self.slot_of[o], p, self.pools.ks_depth) for o, p in tail], dtype=torch.int64), locs.device)
                      if tail else None)
            spec = payload_spec(attn, [], self.pools.kv_of, self.pools.state_of, len(locs), 0, gdn_wb=False,
                                qsa_ck=self.pools.qsa_ck if ck is not None else None, n_ck=0 if ck is None else len(ck),
                                qsa_ks=self.pools.qsa_ks if ks_loc is not None else None, n_ks=len(tail))
            n = spec_bytes(spec)
            rcv = self.wire.receiver("kv", self._li(si), self._rank(si))
            buf = torch.empty(n, dtype=torch.uint8, device=locs.device)
            recv_bytes(rcv, self.wire.next_use("kv", self._li(si), "r", byte_puts(n, rcv.L)), n, buf)
            from flliper.srt.formhp_pf2b_pools import apply_home

            apply_home(unpack_payload(buf, spec), attn, [], self.pools.kv_of, self.pools.state_of, locs, None, gdn_wb=False,
                       qsa_ck=self.pools.qsa_ck if ck is not None else None, ck_loc=ck,
                       qsa_ks=self.pools.qsa_ks if ks_loc is not None else None, ks_loc=ks_loc)
            if ks_loc is not None and si == self._first_remote_attn():
                self.pools.set_rope(ks_loc, self._tail_rope(blk, tail, ks_loc.device))     # the host's own coordinates, once per block
        self._aux_in(blk)

    def _first_remote_attn(self) -> int:
        return next((si for si in range(self.n) if self._remote(si) and self._attn(si)), -1)

    def _tail_rope(self, blk, tail: Sequence[Tuple[int, int]], device: Any) -> torch.Tensor:
        """RoPE positions ``[3, n_ks]`` of the ring members: the batch's own ``mrope_positions`` where the member lies in this block's rows (text
        positions otherwise: three identical rows)."""
        # (403): the plain rows carry the episode's staged-YaRN row offset like the batch's own mrope_positions do (forward_batch_info adds it there)
        off = int(getattr(self.run, "rope_off", 0) or 0)
        pos = h2d(torch.as_tensor([int(p) + off for _o, p in tail], dtype=torch.int64), device)
        mp = getattr(self.fb, "mrope_positions", None)
        if mp is None:
            return pos.unsqueeze(0).expand(3, -1)
        rows_of: Dict[Tuple[int, int], int] = {}
        r0 = 0
        for sg in blk.segs:
            for k in range(int(sg.length)):
                rows_of[(int(sg.req), int(sg.pos0) + k)] = r0 + k
            r0 += int(sg.length)
        idx = [rows_of.get((o, p)) for o, p in tail]
        if any(i is None for i in idx):
            return pos.unsqueeze(0).expand(3, -1)
        sel = h2d(self._rows_of(blk)[torch.as_tensor(idx, dtype=torch.long)], mp.device)
        return mp.to(device)[:, sel.to(device)]

    def _aux_in(self, blk) -> None:
        """DFLASH: the completed rows of every aux layer inside a remote segment, one byte payload per block over ("aux", card, 0, li)
        (bf16 [n_aux, rows, hidden], the stage's capture in ascending layer order) -- into ``self.aux`` like the host's own capture."""
        ids = _aux_ids(self.mr)
        if not ids:
            return
        H = int(self.mr.model.model.hidden_size)
        rows = int(blk.rows)
        for si in range(self.n):
            if not self._remote(si):
                continue
            _c, a, b = self.segs[si]
            mine = [int(i) for i in ids if a <= int(i) < b]
            if not mine:
                continue
            n = len(mine) * rows * H * 2
            rcv = self.wire.receiver(AUX_KIND, self._li(si), self._rank(si))
            buf = torch.empty(n, dtype=torch.uint8, device=self.fb.input_ids.device)
            recv_bytes(rcv, self.wire.next_use(AUX_KIND, self._li(si), "r", byte_puts(n, rcv.L)), n, buf)
            t = buf.view(torch.bfloat16).view(len(mine), rows, H)
            for k, l in enumerate(mine):
                if self.aux_sink is not None:
                    self.aux_sink.put(l, blk.seq, t[k])      # (86) the real rows only (a stage's capture is the full width, scratch last)
                else:
                    self.aux.setdefault(l, {})[blk.seq] = t[k]

    def _block_locs(self, blk) -> Tuple[torch.Tensor, List[int]]:
        parts, pos = [], []
        for s in blk.segs:
            if int(s.req) < 0:        # pf2b-prefill-pf2b-1111 part 4c: the padding scratch segment writes no home KV (the peer sends only the real rows)
                continue
            parts.append(self.pools.locs(self.slot_of[s.req], s.pos0, s.length))
            pos.extend(range(s.pos0, s.pos0 + s.length))
        return torch.cat(parts), pos

    def _state_home(self) -> None:
        """STATE_OUT of every remote GDN segment, one payload per request of the pass, applied at the request's host state slot."""
        from flliper.srt.formhp_pf2b_pools import apply_home

        for si in range(self.n):
            gdn = self._gdn(si)
            if not self._remote(si) or not gdn:
                continue
            for r in self.reqs:
                o = self.run.passes.ordinal[r.rid]
                sidx = self.pools.state_idx(self.slot_of[o])
                spec = payload_spec([], gdn, self.pools.kv_of, self.pools.state_of, 0, 1, gdn_wb=True)
                n = spec_bytes(spec)
                rcv = self.wire.receiver("state", self._li(si), self._rank(si))
                buf = torch.empty(n, dtype=torch.uint8, device=sidx.device)
                recv_bytes(rcv, self.wire.next_use("state", self._li(si), "r", byte_puts(n, rcv.L)), n, buf)
                apply_home(unpack_payload(buf, spec), [], gdn, self.pools.kv_of, self.pools.state_of, None, sidx, gdn_wb=True)

    def _track_home(self) -> None:
        """pf5h-1113: carry the extra_buffer track snapshots of this pass (see :func:`carry_track_home`); nothing tracked / carry off / no GDN layer on a stage = nothing."""
        if not track_carry_on() or remote_gdn_layers(self.order) <= 0:
            return
        from flliper.srt import formhp_pf2b_pools as PO

        cuts = PO.track_cuts(self.fb)
        if not cuts:
            return
        gdn = [l for l in range(self.L) if not self.fam[l]]
        k = carry_track_home(self.pools, self.reqs, self.slot_of, self.run.passes.ordinal, cuts, gdn)
        self.run.track_carried = int(getattr(self.run, "track_carried", 0)) + k
        if not getattr(self.run, "_track_said", False):
            self.run._track_said = True
            logger.info("%s episode=%d TRACK carried: %d request(s) x %d GDN layer(s) (the cut is the pass end: the state that came home is the snapshot, copied into the host's track slots)"
                        " + PLE side states %s", MARK, self.run.episode, k, len(gdn),
                        "copied (short conv, n-gram)" if PLE_CARRY_STATS["copied"] else ("none on this pool" if PLE_CARRY_STATS["none"] else "NOT copied"))

    def _logits(self) -> Any:
        if self.env.final_fn is not None:
            return self.env.final_fn(self.mr, self.fb, self.logit_rows, self.reqs, self.aux, self)
        return _final_logits(self)


def _dtype(mr: Any) -> torch.dtype:
    return getattr(mr, "dtype", torch.bfloat16)


def _hc_cols(mr: Any) -> int:
    m = mr.model.model
    return int(m.hc_count) * int(m.hidden_size)


def _embed(mr: Any, ids: torch.Tensor) -> torch.Tensor:
    return mr.model.model.embed_tokens(ids)


@contextlib.contextmanager
def _aux_sink(pr: _PassRunner, blk, l0: int, l1: int):
    """The DFLASH capture of the host's own layers in [l0, l1): the model loop's capture calls in ascending layer order."""
    ids = [i for i in _aux_ids(pr.mr) if l0 <= i < l1]
    if not ids:
        yield
        return
    from flliper.srt.models import qwen4_exp as Q

    orig = Q.dflash_completed_layer_capture
    it = iter(ids)

    parts = getattr(blk, "parts", None)             # (104) a wide host call: [(block seq, first row, rows)] -- its capture goes to the blocks it covers
    total = sum(int(n) for _q, _o, n in parts) if parts else 0

    def cap(h, hc, hs):
        y = orig(h, hc, hs)
        layer = next(it)
        sink = getattr(pr, "aux_sink", None)
        if not parts:
            pieces = [(blk.seq, y)]
        elif int(y.shape[0]) == total:
            pieces = [(q, y[o: o + n]) for q, o, n in parts]
        elif y.dim() >= 2 and int(y.shape[1]) == total:
            pieces = [(q, y[:, o: o + n]) for q, o, n in parts]
        else:
            raise StageAbort(f"{MARK}: the DFLASH capture of a wide host call has shape {tuple(y.shape)}, not {total} rows -- no block can take it")
        for q, yi in pieces:
            if sink is not None:
                sink.put(layer, q, yi)              # (86) parked / kept per piece
            else:
                pr.aux.setdefault(layer, {})[q] = yi
        return y

    Q.dflash_completed_layer_capture = cap
    try:
        yield
    finally:
        Q.dflash_completed_layer_capture = orig


def _real_view(blk: Any) -> Tuple[Any, int]:
    """-> (``blk`` without its padding scratch segment, its real rows): what the host's own segment computes."""
    real_segs = tuple(s for s in blk.segs if int(s.req) >= 0)
    real_rows = sum(int(s.length) for s in real_segs)
    return (blk if real_rows == int(blk.rows) else dataclasses.replace(blk, rows=real_rows, segs=real_segs)), real_rows


def _blk_spec(pr: Any, fb: Any, blk: Any) -> Tuple[Any, torch.Tensor]:
    """The spec and the input ids of ONE host call (a block or a wide block of (104)) -- the same for every layer of the pass. The spec's
    ``pools.locs(...).tolist()`` READS THE CARD into pageable memory: synchronous inside the driver ((317): never behind a queued hand-over).
    The thread's time in it is counted (``idread_*`` of the run's clock)."""
    from flliper.srt import formhp_pf2b_meta as M

    blk_real, _rows = _real_view(blk)
    t0 = time.perf_counter()
    spec = M.batch_spec(blk_real, lambda o: pr.slot_of[o], lambda o, p, n: pr.pools.locs(pr.slot_of[o], p, n).tolist())
    ms = (time.perf_counter() - t0) * 1e3
    ids_blk = fb.input_ids[h2d(pr._rows_of(blk), fb.input_ids.device)]
    c = getattr(getattr(pr, "run", None), "clock", None)
    if isinstance(c, dict):
        c["idread_n"] = int(c.get("idread_n", 0)) + 1
        c["idread_ms"] = float(c.get("idread_ms", 0.0)) + ms
        c["idread_max"] = max(float(c.get("idread_max", 0.0)), ms)
    return spec, ids_blk


def _real_stage(mr: Any, fb: Any, blk, l0: int, l1: int, x: Optional[torch.Tensor], first: bool, pr: _PassRunner) -> torch.Tensor:
    """The host's own segment on a micro-batch view of the scheduler's batch: the request's real slots (req_pool_indices / req_to_token),
    the host's pools and backend, the model's PP stage path (``pp_view``); the stream comes back flat (never the last rank: the host mixes
    the logit rows itself)."""
    from flliper.srt import formhp_pf2b_meta as M

    if int(blk.rows) > int(pr.order.width):
        # (104) a wide host call (several blocks of the episode's width in one): its own static metadata, sized for the widest call so far
        meta = getattr(pr.run, "_meta_wide", None)
        if meta is None or int(meta.width) < int(blk.rows):
            meta = pr.run._meta_wide = M.StageMeta(int(blk.rows), pr.order.max_reqs, device=fb.input_ids.device, loc_dtype=fb.out_cache_loc.dtype)
    else:
        meta = getattr(pr.run, "_meta", None)
        if meta is None:
            meta = pr.run._meta = M.StageMeta(pr.order.width, pr.order.max_reqs, device=fb.input_ids.device,
                                              loc_dtype=fb.out_cache_loc.dtype)
    # pf2b-prefill-pf2b-1111 part 4c review C1: the host's OWN segment runs the REAL rows only -- the padding scratch segment (req < 0, appended
    # LAST) gets no host slot and no write-back (PAD_SLOT_ID pattern: the remote stages compute it into their scratch slot, the host pads its
    # output to the full width so the hand-off carries W rows). batch_spec over the scratch would KeyError(-1) on pr.slot_of; the spec and the
    # input ids stay on the real rows, consistent with each other.
    _blk_real, real_rows = _real_view(blk)
    # formhp-pf2b-nosync-1124 (101): the block's spec and its input ids are the same for every layer of the pass -- built ONCE per block and pass.
    # ``pools.locs(...).tolist()`` reads the card (a wait for everything queued before it) and ``rows.to(device)`` is a pageable copy (the same wait):
    # both ran for every layer of every block (30 x 8 a pass on the 5090), so the thread waited for the card's previous layer before it issued the next.
    cache = getattr(pr, "_blk_cache", None) if nosync_on("cache") else None
    hit = cache.get(int(blk.seq)) if cache is not None else None      # a wide call's seq is < 0: never a block's
    if hit is None:
        spec, ids_blk = _blk_spec(pr, fb, blk)
        if cache is not None:
            cache[int(blk.seq)] = (spec, ids_blk)
    else:
        spec, ids_blk = hit
    meta.fill(spec, input_ids=ids_blk)
    if x is not None and int(x.shape[0]) > real_rows:
        x = x[:real_rows]                       # the scratch rows are the trailing padding; the host computes only the real prefix
    # (403) the episode's staged-YaRN row offset on the host's own layers; stage 1 = the call of before, argument for argument
    _roff = int(getattr(pr.run, "rope_off", 0) or 0)
    _rope_kw = {"rope_offset": _roff} if _roff else {}
    lb_snd = getattr(pr.run, "lb_sender", None)
    if lb_snd is not None:
        # formhp-pf2b-layerbound-1121: the 5090 computes the MoE of ITS stage layers alone (resident experts + the rest streamed from the form ring) -- no request leaves
        # the card: the 3080s' rows of these layers carry the experts of THEIR stage layers during the episode
        from flliper.srt import formhp_pf2b_sender as _SD

        with _aux_sink(pr, blk, l0, l1), _SD.stage_sender_scope(lb_snd):
            y = M.run_stage(mr, meta, l0, l1, x, first=first, last=False, **_rope_kw)
    else:
        with _aux_sink(pr, blk, l0, l1):
            y = M.run_stage(mr, meta, l0, l1, x, first=first, last=False, **_rope_kw)
    y = y.reshape(real_rows, -1)
    try:   # formhp-pf2b-layerbound-1121 (33): the finite probe -- once per host segment and episode: is what the 5090 hands on finite?
        if M.finite_probe_on() and _finite_probe_here(pr.run, int(l0), int(l1)):
            done = getattr(pr.run, "_finite_done", None)
            if done is None:
                done = pr.run._finite_done = set()
            if (int(l0), int(l1)) not in done:
                done.add((int(l0), int(l1)))
                logger.info("%s episode=%d HOST-FINITE layers=[%d,%d) block=%d rows=%d: input=%s output=%s ('ok' = every value finite; %s=0 = no probe)",
                            MARK, int(pr.run.episode), int(l0), int(l1), int(blk.seq), real_rows, "embed" if x is None else M.bad_rows(x),
                            M.bad_rows(y), M.FINITE_ENV)
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    if int(blk.rows) > real_rows:
        pad = torch.zeros(int(blk.rows) - real_rows, int(y.shape[1]), dtype=y.dtype, device=y.device)
        y = torch.cat([y, pad], dim=0)          # the hand-off carries the full width; the scratch rows are zeros (discarded downstream)
    return y


def _final_logits(pr: _PassRunner) -> Any:
    """The final hyper-connection mix on the logit rows, placed at each request's last pass row, then the model's logits processor (it
    prunes to the same rows); the DFLASH features in layer order."""
    mr, fb, reqs = pr.mr, pr.fb, pr.reqs
    m = mr.model
    inner = m.model
    T = int(fb.input_ids.shape[0])
    H = int(inner.hidden_size)
    dev = fb.input_ids.device
    ords = [pr.run.passes.ordinal[r.rid] for r in reqs]
    missing = [o for o in ords if o not in pr.logit_rows]
    if missing:
        raise StageAbort(f"{MARK}: no logit row for request ordinal(s) {missing[:6]}")
    rows = torch.stack([pr.logit_rows[o].to(dev) for o in ords])
    mixed, _ = inner.hyper_connection_mixer.mix(rows)
    sink = getattr(pr, "aux_sink", None)
    if sink is not None:
        # (86) a pass of several pieces: nothing of the pass's width is assembled here. The logits processor gets the requests' last rows alone; the DFLASH
        # features leave as the piece list (``hidden_states``: the single capture's field) and the draft worker takes them piece by piece.
        miss = sink.missing()
        if miss:
            sink.release()
            raise StageAbort(f"{MARK}: dflash aux: {len(miss)} capture(s) of the pass missing, first (layer, micro-batch) {miss[:3]}")
        out = _compact_logits(m, fb, mixed)
        out.hidden_states = sink
        if not getattr(pr.run, "_aux_said", False):
            pr.run._aux_said = True
            logger.info("%s episode=%d pass=%s %s (the pass's DFLASH features leave piece by piece: the draft worker writes each piece as one round of "
                        "its window pool; the pass's end holds no tensor of the pass's width)", MARK, int(getattr(pr.run, "episode", 0)),
                        getattr(pr.pb, "pass_no", "?"), sink.line())
        return out
    full = torch.zeros(T, H, dtype=mixed.dtype, device=dev)
    full[h2d(torch.as_tensor(logit_index(reqs), dtype=torch.long), dev)] = mixed        # (113) no pageable copy: no wait
    aux = None
    ids = _aux_ids(mr)
    if ids and getattr(m, "capture_aux_hidden_states", False):
        aux = []
        for i in ids:
            per = pr.aux.get(i, {})
            got = [per[b.seq] for b in pr.pb.blocks if b.seq in per]
            if len(got) != len(pr.pb.blocks):
                raise StageAbort(f"{MARK}: dflash aux layer {i}: {len(got)} of {len(pr.pb.blocks)} micro-batches captured")
            a = torch.empty(T, H, dtype=got[0].dtype, device=dev)
            for b, g in zip(pr.pb.blocks, got):
                # part 4c review C3: the host's own capture is real rows, a remote stage's is the full width (scratch last); scatter only the
                # real prefix into the home rows (_rows_of skips req < 0), so both shapes land without a mismatch.
                real_rows = sum(int(s.length) for s in b.segs if int(s.req) >= 0)
                a[h2d(pr._rows_of(b), dev)] = g[:real_rows].to(dev)      # (113) Z1C29: "40 x _final_logits (formhp_pf2b_exec.py:5316)" a pass
            aux.append(a)
    return m.logits_processor(fb.input_ids, full, m.lm_head, fb, aux)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# effect + module singleton + the seam
# ---------------------------------------------------------------------------------------------------------------------------------------------


def _fe_reg():
    from flliper.srt import feature_effect as fe

    def verdict(f, win_s):
        v = f.samples.get("metric", [])
        b = f.samples.get("today_tok_s", [])
        if not v:
            return "idle", "no stage episode in this window", "-"
        p = fe.pct(v, 0.5)
        base = fe.pct(b, 0.5) if b else None
        if base is None or base <= 0:
            return "unknown", f"stage tok/s p50 {p:.0f}, no today's base yet", "-"
        return ("good" if p > base else "harm"), f"stage tok/s p50 {p:.0f} vs today {base:.0f}", f"{p / base - 1.0:+.1%}"

    return fe.register(FE_NAME, "prefill_tok_s_per_stage_episode", 0.0, None, cost="episode_refusals+aborts", lower_is_better=False,
                       physics_src="planner_tok_s", verdict_fn=verdict)


def _fe_pass(tokens: int, wall_ms: float) -> None:
    try:
        from flliper.srt import feature_effect as fe

        _fe_reg()
        if wall_ms > 0:
            fe.observe(FE_NAME, float(tokens) * 1e3 / float(wall_ms), key="pass_tok_s")
        fe.count(FE_NAME, "passes")
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _fe_episode(went: bool, tok_s: float, today: float, passes: int, reason: str) -> None:
    try:
        from flliper.srt import feature_effect as fe

        _fe_reg()
        fe.count(FE_NAME, "episodes")
        if went and tok_s > 0:
            fe.observe(FE_NAME, tok_s)
            if today > 0:
                fe.observe(FE_NAME, today, key="today_tok_s")
        else:
            fe.count(FE_NAME, "fallbacks")
        if str(reason).startswith("abort"):
            fe.count(FE_NAME, "aborts")
    except Exception:  # noqa: BLE001
        pass


def _haus_ep() -> Any:
    import sys

    cf = sys.modules.get("flliper.srt.formhp_chunk_fit")
    return None if cf is None else cf.PF2B_HAUS_EP.get("ep")


_EX: Dict[str, Optional[HostPassExecutor]] = {"ex": None}
_EX_LOCK = threading.Lock()


def get() -> Optional[HostPassExecutor]:
    ex = _EX["ex"]
    if ex is None and enabled():
        with _EX_LOCK:
            if _EX["ex"] is None:
                _EX["ex"] = HostPassExecutor()
                logger.info("%s ON (FLLIPER_FORMHP_PF2B_EXEC=1): a ready stage episode runs its passes over the planned stages; every refusal "
                            "runs today's path and says why", MARK)
            ex = _EX["ex"]
    return ex


def episode_ended(ep: Any) -> bool:
    """formhp_pf2b_gate.episode_end (an event): the executor closes the episode's attempt at once. -> True = its release waits for the END (the
    gate then leaves the booking to the executor). Never raises."""
    ex = _EX["ex"]
    if ex is None:
        return False
    try:
        return bool(ex.episode_ended(ep))
    except Exception as exc:  # noqa: BLE001 -- the gate's own end goes on
        logger.warning("%s episode end hook: %s: %s", MARK, type(exc).__name__, exc)
        return False


def tick(src: str = "tick") -> int:
    """An event of the host (a room decision, the cascade's boundary): closing episodes retry their END / return their leases. One dict read + one
    list read while none is closing."""
    ex = _EX["ex"]
    if ex is None or not (ex.closing or _ENDING_SWAPS):
        return 0
    try:
        return ex.tick(src)
    except Exception as exc:  # noqa: BLE001
        logger.warning("%s tick: %s: %s", MARK, type(exc).__name__, exc)
        return 0


def closing_due() -> bool:
    """formhp-pf2b-end2-1109 A12.12: does a closing episode have a step for the scheduler thread? One dict read and one list read (the cascade's
    ``_advance`` asks this at every boundary and in idle)."""
    ex = _EX["ex"]
    if ex is None or not (ex.closing or _ENDING_SWAPS):
        return False
    try:
        return bool(ex.closing_due())
    except Exception:  # noqa: BLE001
        return False


def reset_for_tests(ex: Optional[HostPassExecutor] = None) -> None:
    _EX["ex"] = ex
    _PREP_REQ.update(rid=None, rem=-1, new=0)   # (244)
    _ENDING_SWAPS.clear()
    reset_errors_for_tests()
    _PLE_SET[0] = False
    _SWAP_BUILDER["fn"] = None
    END_STATS.update(exact=0, bound=0, saved_rows_max=0, said=0)   # (458)


_PLE_SET = [False]


def ple_layers_once(model_runner: Any) -> Optional[List[int]]:
    """Once per process: the model's PLE layers (``config.ple_layer_ids``, one-based) zero-based into the planner
    (formhp_pf2b_stages.set_ple_layers) -- a V100 range never holds a PLE layer. Nothing when the config has none."""
    if _PLE_SET[0]:
        return None
    _PLE_SET[0] = True
    try:
        m = getattr(model_runner, "model", None)
        cfg = getattr(m, "config", None) or getattr(getattr(model_runner, "model_config", None), "hf_config", None)
        ids = getattr(cfg, "ple_layer_ids", None)
        if ids is None:
            ids = getattr(getattr(cfg, "text_config", None), "ple_layer_ids", None)
        if not ids:
            return None
        from flliper.srt import formhp_pf2b_stages as _st

        z = sorted({int(i) - 1 for i in ids})
        _st.set_ple_layers(z)
        logger.info("%s PLE layers %s set for the planner (zero-based; no V100 range holds one)", MARK, z)
        return z
    except Exception as exc:  # noqa: BLE001 -- the planner then keeps its own default (env FLLIPER_FORMHP_PF2B_PLE_LAYERS)
        logger.warning("%s PLE layers not set: %r", MARK, exc)
        return None


_ABORT_LOCK = threading.Lock()
_ABORT_MAILBOX: List[Tuple[str, str]] = []                        # (rid, message) of requests whose stage pass aborted -- drained at the scheduler's round tick


def abort_pending() -> bool:
    """One list truth test (``formhp_scheduler_hooks.round_tick``): is an aborted pass's request waiting for the scheduler's abort?"""
    return bool(_ABORT_MAILBOX)


def scheduler_tick(sched: Any) -> int:
    """Scheduler thread, between two rounds: every rid of an aborted stage pass goes through ``Scheduler.abort_request`` -- the one abort path (waiting queue,
    running batch, and the MID-CHUNK ``chunked_req`` with its pending-abort handling). The request's radix insert is already off (``_abort_pass``).
    -> number of aborts handed over."""
    with _ABORT_LOCK:
        items, _ABORT_MAILBOX[:] = list(_ABORT_MAILBOX), []
    n = 0
    seen = set()
    for rid, msg in items:
        if rid in seen:
            continue
        seen.add(rid)
        try:
            from http import HTTPStatus

            from flliper.srt.managers.io_struct import AbortReq

            sched.abort_request(AbortReq(rid=rid, finished_reason={"type": "abort", "status_code": HTTPStatus.SERVICE_UNAVAILABLE, "message": msg}))
            n += 1
        except Exception:  # noqa: BLE001 -- named; the request's insert is off and its to_finish set already
            logger.warning("%s: scheduler abort of %s raised", MARK, rid, exc_info=True)
    return n


#: (23) the executor phases a layer-bound episode waits through inside ONE forward (their events are acks of the partner cards and side-thread results; the phases
#: before them hang on the household's room decision of a forward and stay per forward), and for how long before the pass of today's path goes on
_LB_SPIN_PHASES = ("lendwait", "mapwait", "arm")
LB_PHASE_SPIN_S = 3.0


def _lb_stage_ranks(segs: Sequence[Tuple[str, int, int]]) -> Optional[frozenset]:
    """formhp-pf2b-layerbound-1121: the ranks that take part in a layer-bound episode = the 5090 + every card with a stage of ``segs``; None = the multi-sender form
    (the switch off) or no segment."""
    try:
        from flliper.srt import formhp_pf2b_lbpool as _lbp

        if not _lbp.on():
            return None
    except Exception:  # noqa: BLE001
        return None
    ranks = {int(OR.RANKS[c]) for c, a, b in segs if c in OR.RANKS and int(b) > int(a)}
    return frozenset(ranks | {int(HOST_RANK)}) if ranks else None


def _lb_early_hold(run: Any) -> None:
    """formhp-pf2b-layerbound-1121: the buffer-swap executor is asked to stand clear at the episode's FIRST forward, not only when the swap is built -- Z1B38 episode 2
    (a prompt of two passes): the build asked at the second pass, the executor still had 7 published groups, the episode was over before the next ask.
    The hold ends with the episode's END line as before (formhp_pf2b_swapbuild.bufswap_release). Never raises."""
    try:
        from flliper.srt import formhp_pf2b_lbpool as _lbp

        if _lbp.on():
            from flliper.srt import formhp_pf2b_swapbuild as _sb

            _sb.bufswap_hold(_sb._ING.get("driver"))
    except Exception:  # noqa: BLE001
        pass


def _lb_quiet(on: bool) -> None:
    """formhp-pf2b-layerbound-1121: IDLE / BUSY to the peers around the placement's wait (a peer pre-armed for a round head applies no control record until the round or
    the IDLE ring -- formhp-ackring-1121 named that wait on the main line). Never raises."""
    try:
        from flliper.srt import formhp_peerwake as _pw

        (_pw.ring_idle if on else _pw.ring_busy)()
    except Exception:  # noqa: BLE001
        pass


def _lb_guard(why: str) -> None:
    """formhp-pf2b-layerbound-1121: before a forward of today's path, rows that a layer-bound episode still holds are put back (one module read while none is)."""
    import sys as _sys

    _m = _sys.modules.get("flliper.srt.formhp_pf2b_lbswap")
    if _m is not None and (_m.OUT or _m.RETURNING):   # (38) RETURNING: an ended episode's lent layers are not back yet
        _m.ensure_back(why)


#: formhp-pf2b-epbuf-1123 (75): the buffer of ``FLLIPER_FORMHP_PF2B_EPBUF=keep`` (one per process, made at the first episode that asks)
_EPBUF_KEPT: Dict[str, Any] = {"prep": None}


def _lb_epbuf_begin(run: Any) -> None:
    """formhp-pf2b-epbuf-1123 (70): the episode buffer (formhp_pf2b_epbuf) is made on a thread of its own from HERE -- the cut, while the episode is prepared
    (fresh pinned RAM: 5.5-7.1 GiB/s). Sized by the experts the stage cards hold of the 5090's layers. Named when it is not made: every row then comes from
    the form ring as before."""
    run.lb_epbuf = None
    try:
        import numpy as np

        from flliper.srt import formhp_pf2b_epbuf as _eb
        from flliper.srt import formhp_pf2b_program as _P
        from flliper.srt import formhp_pf2b_swapbuild as _sb
        from flliper.srt.layers.moe import formhp_cold_stream as _cs

        if not _eb.on():
            if not _EPBUF_KEPT.get("said"):
                _EPBUF_KEPT["said"] = True
                logger.info("%s episode=%d no buffer (%s is off -- the default: made per episode it costs more than it brings, kept it pins ~22 GiB for good; "
                            "1 = per episode, keep = made once and kept): the displaced rows come back from the form ring (said once)", _eb.MARK,
                            int(run.episode), _eb.ON_ENV)
            return
        store, codec_fn = _cs.FORM_SOURCE.get("store"), _cs.FORM_SOURCE.get("codec_fn")
        live_map, tiers = _sb._ING.get("live_map"), _sb._ING.get("tiers") or {}
        if store is None or codec_fn is None or live_map is None:
            logger.info("%s episode=%d no buffer: no form store / codec / tier map on the host", _eb.MARK, int(run.episode))
            return
        by_card: Dict[int, List[int]] = {}
        for s_ in run.plan.stages:
            r = int(_P.RANKS[s_.card])
            if r > 0 and int(s_.l1) > int(s_.l0) and r in tiers:
                by_card.setdefault(r, []).extend(range(int(s_.l0), int(s_.l1)))
        if not by_card:
            return
        T = live_map.host_tables()[0]
        T = np.asarray(T.cpu() if hasattr(T, "cpu") else T)
        n = _eb.displaced_count(T, by_card, {int(c): int(tiers[c]) for c in by_card})
        n = int(n * 1.02) + 16
        codec = codec_fn(min(by_card[min(by_card)]))
        stride, rec = int(store.stride), int(store.rec_bytes)
        offsets = {str(f): (int(v[0]), int(v[1])) for f, v in codec.offsets.items()}
        ex = int(codec.exact_off) if "gs13" in getattr(codec, "fields", ()) else -1
        avail = _eb.mem_available_mib()
        ep = int(run.episode)
        if _eb.keep_on():
            # (75) the KEPT buffer: made once, at the first episode that asks; every later episode finds it standing (registered in every process), empties
            # its directory and uses it from its first second
            kept = _EPBUF_KEPT.get("prep")
            b0 = kept.get() if kept is not None else None
            if b0 is not None and b0.n >= n and b0.stride == stride and b0.rec_bytes == rec:
                b0.reset(ep)
                kept.nbytes = b0.nbytes
                run.lb_epbuf = kept
                logger.info("%s episode=%d the KEPT buffer stands (%d records = %d MiB, pinned since its first episode): nothing is made, nothing registered",
                            _eb.MARK, ep, b0.n, b0.nbytes >> 20)
                return
            if kept is not None and kept.done.is_set():
                kept.release()                 # too small / dead: a new one below
                _EPBUF_KEPT["prep"] = None
            elif kept is not None:
                run.lb_epbuf = None            # still being made by an earlier episode: this one runs without
                return
            n = int(n * 1.05)                  # a little room for the next episodes' counts
        _path, _doff, _L, _E = str(getattr(store, "path", "") or ""), int(getattr(store, "data_off", 0) or 0), int(getattr(store, "L", 0) or 0), int(getattr(store, "E", 0) or 0)

        def _make() -> Any:
            # (72) the exact scale pair of every expert, read once per boot on this thread: a 3080 has no exact sidecar to save
            tab = _eb.exact_table(_path, _doff, stride, _L, _E, ex) if (ex >= 0 and _path and _L > 0 and _E > 0) else None
            return _eb.EpBuf(n, stride, rec, offsets, ex, episode=ep, exact=tab)

        prep = _eb.Prep(_make, episode=ep)
        prep.nbytes = n * stride
        run.lb_epbuf = prep
        if _eb.keep_on():
            _EPBUF_KEPT["prep"] = prep
        logger.info("%s episode=%d buffer of %d records = %d MiB is being made in the background (pinned /dev/shm, for this episode only); MemAvailable %d MiB%s",
                    _eb.MARK, ep, n, (n * stride) >> 20, avail,
                    " -- LESS than the buffer + 2 GiB: named, not refused (no refusal for host RAM)" if 0 <= avail < ((n * stride) >> 20) + 2048 else "")
    except Exception as exc:  # noqa: BLE001 -- named: the form ring serves every row
        run.lb_epbuf = None
        logger.warning("%s episode=%s no buffer (%s: %s): the rows come from the form ring", "FORMHP-PF2B-EPBUF", getattr(run, "episode", "?"), type(exc).__name__,
                       str(exc)[:200])


def _lb_epbuf_end(run: Any, why: str = "") -> None:
    """formhp-pf2b-epbuf-1123 (70): the episode buffer goes back -- once, after the stage cards' rows are back (the swap calls it at the end of its put-back; the
    episode's end path calls it again, a no-op then). While rows are still out it is NOT released (their only copy may be in it)."""
    prep = getattr(run, "lb_epbuf", None)
    if prep is None:
        return
    sw = getattr(run, "swap", None)
    if sw is not None and getattr(sw, "out", False):
        return
    run.lb_epbuf = None
    try:
        b = prep.get()
        if b is not None:
            logger.info("%s%s", b.line(), f" [{why}]" if why else "")
        if _EPBUF_KEPT.get("prep") is prep:
            return                             # (75) kept for the next episode: nothing is released
        prep.release()
    except Exception as exc:  # noqa: BLE001
        logger.warning("FORMHP-PF2B-EPBUF episode=%s the buffer could not be released cleanly (%s: %s)", getattr(run, "episode", "?"), type(exc).__name__, str(exc)[:160])


def _lb_direct_begin(run: Any) -> None:
    """formhp-pf2b-vorrat-1123 (56), plan step 4 (first part): the 5090's own reader of the form file for this episode (formhp_pf2b_formdirect) -- and the
    region of ITS layers is warmed into the page cache from here on, while the episode is prepared (plan -> READY: ~19 s). Named when it is not there: the
    stream then reads the shared ring as before."""
    try:
        from flliper.srt import formhp_pf2b_formdirect as _fd
        from flliper.srt.formhp_worker_forward import get_formhp_host_runtime
        from flliper.srt.layers.moe import formhp_cold_stream as _cs

        run.lb_direct = None
        store = _cs.FORM_SOURCE.get("store")
        d = _fd.for_store(store) if store is not None else None
        if d is None:
            logger.info("%s episode=%d 5090 record reader: the shared form ring (%s)", MARK, int(run.episode),
                        "no form store on the host" if store is None else f"{_fd.ENV}=0 or the store names no file")
            return
        rt = get_formhp_host_runtime()
        lays = [int(rt.layer_ordinal(l)) for s_ in run.plan.stages if s_.card == HOST for l in range(int(s_.l0), int(s_.l1))]
        d.begin_episode()
        # formhp-pf2b-epbuf-1123 (70): the episode buffer's pinned bytes come off the page-cache budget (both are host RAM; the buffer's experts are not read)
        _eb_bytes = int(getattr(getattr(run, "lb_epbuf", None), "nbytes", 0) or 0)
        n = d.warm(lays, margin=int(_fd._env_i(_fd.ENV_MARGIN, 3072) * _fd.MIB) + _eb_bytes) if _eb_bytes > 0 else d.warm(lays)
        run.lb_direct = d
        try:   # (62) until this episode's end the shared form store reads the WARMED layers through the page cache too (the stage cards' rows coming back)
            run._lb_buffered_store = store
            run._lb_buffered0 = int(getattr(store, "stats", {}).get("buffered", 0))
            store.buffered_layers_fn = (lambda d_=d: d_.cached_layers)
        except Exception:  # noqa: BLE001 -- a store without the attribute: O_DIRECT as before
            run._lb_buffered_store = None
        logger.info("%s episode=%d 5090 record reader: its own (formhp_pf2b_formdirect), warming %d of its %d layers into the page cache from now on",
                    MARK, int(run.episode), int(n), len(lays))
        # (83) the ring's take-over for the episode happens at the READY (:func:`_lb_ring_take`), not here: at the cut today's path is still lending -- its
        # lend reads the room's victims into the ring (their slots are in flight, no victims) and every further lend sets the ring's keep anew
        run._lb_ring_args = (store, lays, sorted(getattr(d, "cached_layers", ()) or ())[: int(n)] or lays[: int(n)])
    except Exception as exc:  # noqa: BLE001 -- named: the shared ring serves the stream
        run.lb_direct = None
        logger.info("%s episode=%s 5090 record reader: the shared form ring (%s: %s)", MARK, getattr(run, "episode", "?"), type(exc).__name__, str(exc)[:160])


def _lb_stream_block(run: Any) -> None:
    """formhp-pf2b-hostroom-1122 (52d) / formhp-pf2b-pieces-1123 (54): the 5090's stream block (a layer's experts: ~1.4 GiB, booked in the episode's host need)
    is allocated HERE -- after the dense release gave the card its bytes back, before the first block's pass pool stands (inside that pool it would live on
    the lent cells for the episode). A refusal is named; the first wave then allocates it (outside the pass pool as well)."""
    snd = getattr(run, "lb_sender", None)
    fw = getattr(snd, "form_wave", None)
    if fw is None:
        return
    try:
        from flliper.srt import formhp_pf2b_lbswap as _lbs

        why = _stream_build_short(fw)
        if why and stream_pool_first_on():
            why = _stream_pool_first(run, fw, why)       # (175) today's kept pool goes first: the blocks then fit at the build
        if why:
            # formhp-pf2b-streamlazy-1124 (121): the card has no room for the block(s) NOW -- today's kept pass pool still holds its bytes and goes
            # back only at the first block (request_drop). Z1C36 (fc857b23f0), three episodes: "5090 pass pool:
            # the pool kept from today's passes (4288 MiB) is dropped before the first block", the blocks (2816 MiB) were allocated here, and the
            # pass's first allocation behind them failed: "VRAMLEDGER OOM rank=0 ... tried 112 MiB with 63 MiB free ... open scopes={chunk room
            # lent (held) 6144, kept pass pool 4288, prefill chunk 1320}" -- "pass ended before its first hand-over", HTTP 503.
            fw.lazy2 = bool(_lbs.ahead_booked())
            logger.info("%s episode=%d 5090 stream block(s) left to the first wave: %s (the first block's pool pass drops today's kept pool before "
                        "it; outside the pass pool as well; formhp-pf2b-streamlazy-1124)", _lbs.MARK, int(run.episode), why)
            return
        t0 = time.perf_counter()
        _dev = getattr(fw, "device", None)
        _cuda = getattr(_dev, "type", "cpu") == "cuda"
        _f0 = int(torch.cuda.mem_get_info(_dev)[0]) if _cuda else 0
        if fw.prepare(int(getattr(snd, "_lb_layer0", 0))):
            _took = max(0, _f0 - int(torch.cuda.mem_get_info(_dev)[0])) if _cuda else 0
            try:   # (181) what of the booked host extra stands allocated now -- the chunk room's asks of this episode no longer carry it
                from flliper.srt import formhp_pf2b_hostroom as _hr_x

                _hr_x.note_extra_allocated(int(run.episode), _took)
            except Exception:  # noqa: BLE001 -- unknown: the ask carries the whole extra, as before
                pass
            logger.info("%s episode=%d 5090 stream block: %d experts (%.0f MiB booked, driver-free fell by %d MiB) allocated at the stage's build, "
                        "outside the pass pool (%.1f ms)", _lbs.MARK, int(run.episode), int(fw.cap), float(_lbs.host_stream_mib()), _took >> 20,
                        (time.perf_counter() - t0) * 1e3)
    except Exception as exc:  # noqa: BLE001
        logger.info("%s episode=%s the 5090's stream block is not allocated at the stage's build (%s: %s): the first wave does it", MARK,
                    getattr(run, "episode", "?"), type(exc).__name__, str(exc)[:120])


#: (121) what the pass's first allocations may take beside the stream blocks before the first block's pool stands (the request's first-appearance
#: payload: 112 MiB at a 28 864-token prefix on Z1C36), MiB
STREAM_BUILD_MARGIN_MIB = 768
#: (378) formhp-pf2b-streamroom-1129: the bytes that must stay free behind the stream block(s) allocated at the stage's build when NO kept pass pool
#: stands -- the hard line of the VRAM rule (near-OOM 400 MiB)
STREAM_BUILD_FLOOR_MIB = 400
#: ``FLLIPER_FORMHP_PF2B_STREAM_BUILD_FREE_CHECK`` (default ON): the stage's build looks at the card's free bytes before it allocates the booked stream
#: block(s) also when no kept pass pool stands (``_stream_build_short``); 0 = it allocates without looking, as before (A/B)
STREAM_BUILD_FREE_CHECK_ENV = "FLLIPER_FORMHP_PF2B_STREAM_BUILD_FREE_CHECK"


def stream_build_free_check_on() -> bool:
    return str(os.environ.get(STREAM_BUILD_FREE_CHECK_ENV, "1")).strip().lower() not in ("0", "false", "off", "no", "")

#: formhp-pf2b-poolfirst-1125 (175): today's kept pass pool goes BEFORE the stream blocks are decided (default on; 0 = the blocks are left
#: to the first wave, as before)
#: formhp-pf2b-aliasdriver-1125 (177): at the stage's build the lent room's HELD alias cells go to the driver for real (default on; 0 = they stay held)
ALIAS_TO_DRIVER_ENV = "FLLIPER_FORMHP_PF2B_ALIAS_TO_DRIVER"
ALIAS_TO_DRIVER_STATS: Dict[str, float] = {"calls": 0, "held_mib": 0.0, "freed_mib": 0.0, "refused": 0}


def alias_to_driver_on() -> bool:
    return str(os.environ.get(ALIAS_TO_DRIVER_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


#: formhp-pf2b-widehold-1125 (179): beside an alias hold that could not be released the episode's host calls stay ONE block (default on)
WIDE_HOLD_NARROW_ENV = "FLLIPER_FORMHP_PF2B_WIDE_HOLD_NARROW"
#: ... a hold below this is no reason (MiB)
WIDE_HOLD_MIN_MIB = 1024


def wide_hold_narrow_on() -> bool:
    return str(os.environ.get(WIDE_HOLD_NARROW_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _alias_live_text(top: int = 8) -> str:
    """formhp-pf2b-widehold-1125 (179), an INSTRUMENT read only where a release was refused: what the alias allocator counts (registered /
    live / free / usable in 100 MiB gaps / spilled to the driver) and which of torch's private pools hold FEW live blocks (the candidates
    for the block that pins the hold: pool id, live blocks, their sizes). One line; never raises."""
    parts = []
    try:
        from flliper.srt import formhp_room_alias as _ra

        al = _ra.get(create=False)
        if al is not None:
            parts.append(f"alias: registered {int(al.total_bytes()) >> 20} MiB, live {int(al.live_bytes()) >> 20} MiB in {int(al.live_blocks())} "
                         f"block(s), free {int(al.free_bytes()) >> 20} MiB, usable in 100-MiB gaps {int(al.usable_bytes(100 << 20)) >> 20} MiB, "
                         f"spilled {int(al.spill_bytes()) >> 20} MiB")
        else:
            parts.append("alias: no handle")
    except Exception as exc:  # noqa: BLE001 -- an instrument
        parts.append(f"alias: unreadable ({type(exc).__name__}: {str(exc)[:60]})")
    try:
        per: Dict[Tuple[int, int], List[Any]] = {}
        for seg in torch.cuda.memory_snapshot():
            pid = tuple(int(x) for x in (seg.get("segment_pool_id") or (0, 0)))
            if pid == (0, 0):
                continue
            e = per.setdefault(pid, [0, 0, []])
            for b in seg.get("blocks", ()) or ():
                if str(b.get("state", "")) == "active_allocated":
                    e[0] += 1
                    e[1] += int(b.get("size", 0) or 0)
                    if len(e[2]) < 64:
                        e[2].append(int(b.get("requested_size", 0) or b.get("size", 0) or 0))
        few = sorted(((pid, e) for pid, e in per.items() if 1 <= e[0] <= 48 and e[1] <= (2 << 30)), key=lambda x: (-x[0][1], x[0][0]))
        parts.append("pools with few live blocks: " + ("; ".join(
            f"{pid[0]}.{pid[1]}: {e[0]} block(s) {e[1] / float(1 << 20):.0f} MiB [{', '.join(f'{x / float(1 << 20):.1f}' for x in sorted(e[2], reverse=True)[:6])}]"
            for pid, e in few[:max(1, int(top))]) or "none") + f" (of {len(per)} private pools)")
    except Exception as exc:  # noqa: BLE001 -- an instrument
        parts.append(f"pools: unreadable ({type(exc).__name__}: {str(exc)[:60]})")
    return " | ".join(parts)


def _alias_hold_in_seam() -> int:
    """formhp-pf2b-aliasdriver-1125 (177d): the scheduler's seam BEFORE a forward, while an attempt of a layer-bound episode prepares (a phase
    that can end at this forward, ``_FIRST_SMALL_PHASES``): the held alias cells go to the driver HERE, where no tensor of the coming
    forward lives in them yet. Z1C83 boot 041502: in the go phase -- inside the forward -- twelve of twelve releases were refused for ONE
    live block of 17-53 MiB ([rows, 2560] of that forward). Once per attempt and phase; never raises. -> bytes freed."""
    try:
        if not alias_to_driver_on():
            return 0
        ex = _EX.get("ex") if isinstance(globals().get("_EX"), dict) else None
        run = getattr(ex, "run", None) if ex is not None else None
        if run is None or getattr(run, "phase", "") not in _FIRST_SMALL_PHASES or not hasattr(getattr(run, "swap", None), "place"):
            return 0
        key = str(getattr(run, "phase", ""))
        if getattr(run, "_alias_seam", None) == key:
            return 0
        run._alias_seam = key
        return int(_alias_hold_to_driver(run, SimpleNamespace(device=torch.device("cuda"))))
    except Exception:  # noqa: BLE001 -- a protection, never a reason to fail the seam
        return 0


def _wide_hold_verdict(run: Any) -> str:
    """formhp-pf2b-widehold-1125 (179): (177)'s release, then -> "" or why THIS episode's host calls stay one block.

    A wide host call cuts pool segments of 192-800 MiB; the lent room's HELD alias cells have no whole gap of that size (the pool of the
    block-by-block form, segments <= 100 MiB, lives in them: every boot's first episode), so a wide call beside a hold goes to the driver --
    and the driver's bytes ARE the hold. Z1C81 boot 025329 (ab1c6778b9): the hold stood at 6686 MiB for the whole boot, wide episodes
    2 / 4 / 5 / 6 each ended in "VRAMLEDGER OOM rank=0 ... tried 192 MiB with 55 / 135 / 145 MiB free" (800 MiB with 61) inside their first
    wide pass -- four requests answered 503; Z1C82 boot 034533 (3fcdbe7ceb): "alias cells stood HELD ... 0 MiB given back ... REFUSED"
    ("alias busy: live pool blocks") at every build, hold 6882 MiB, all seven wide episodes died the same way ("tried 384 MiB with 45 / 19 /
    15 / 9 MiB free"). Every wide episode that ran (Reihe 56 / 57, more than twenty) stood on "alias_held=0".
    No episode is refused for it (never for lack of room): it runs the form that fits -- one block a host call, as the
    boot's first episode does beside a hold of 6.3-7.9 GiB in all five boots -- slower, and answered."""
    fw = getattr(getattr(run, "lb_sender", None), "form_wave", None)
    if fw is None:
        return ""
    _alias_hold_to_driver(run, fw)
    if not wide_hold_narrow_on():
        return ""
    try:
        from flliper.srt import formhp_kv_elastic as _ke
        from flliper.srt import formhp_pf2b_hostroom as _hr

        ex = _ke.installed()
        arena = getattr(ex, "arena", None) if ex is not None else None
        held_fn = getattr(arena, "alias_held_bytes", None)
        held = int(held_fn()) if callable(held_fn) else 0
        if held < (WIDE_HOLD_MIN_MIB << 20):
            return ""
        calls = int(_hr.host_wide()) if _hr.measured() is not None else 1      # what the READY that follows would fix (episode_ready)
        if calls <= 1:
            return ""
        why = (f"the lent room still HOLDS {held >> 20} MiB of alias cells (not given back at this build): a call of {calls} blocks cuts pool "
               f"segments no gap of the held cells takes and the driver has not")
        _hr.narrow_next(why)
        return why
    except Exception:  # noqa: BLE001 -- unreadable: the READY goes on, as before
        return ""


def _alias_hold_to_driver(run: Any, fw: Any) -> int:
    """formhp-pf2b-aliasdriver-1125 (177): the lent room's alias cells that are still HELD when a layer-bound episode builds its stage are given
    back for REAL (the arena's own ``alias_release``: fence, unregister, plain unmap -- the call the KV stage grow uses,
    ``HostKvElastic._room_credit_phys``); they stay lent rows of the room, now the driver's free bytes. -> bytes freed (0 = no hold / refused).

    Every episode that ran well stood on a room without a hold -- Z1C81 boot 015958 (Reihe 57), all six: "ROOM-LAYOUT at the READY: ...
    room=12160 MiB alias_held=0 MiB", 9823 MiB free at the first wide pass. Z1C81 boot 025329: the room of the request before
    had not come home ("ROOM-ALIAS giveback held_mib=6942.0 ... removed_mib=0.0", "held_mib=6686.0 ... removed_mib=256.0", the plain levels
    below the held ones found no driver bytes: "driver-free 591"), the next episode's READY found "room=12288 MiB alias_held=6686 MiB" and
    2032 MiB free; its pass pools were cut at the driver all the same ("pool 0 -> 3088 MiB ... block of 16384 rows") "VRAMLEDGER
    OOM rank=0 ... tried 192 MiB with 55 MiB free", the episode aborted, four requests answered 503. 6.7 GiB of the card stood mapped and
    used by nobody (the episode's room cache: "blocks=0 experts=0 mib=0")."""
    if not alias_to_driver_on():
        return 0
    try:
        from flliper.srt import formhp_kv_elastic as _ke

        dev = getattr(fw, "device", None)
        if getattr(dev, "type", "cpu") != "cuda":
            return 0
        ex = _ke.installed()
        arena = getattr(ex, "arena", None) if ex is not None else None
        held_fn = getattr(arena, "alias_held_bytes", None)
        if not callable(held_fn) or not callable(getattr(arena, "alias_release", None)):
            return 0
        held = int(held_fn())
        if held <= 0:
            return 0

        def _release(n: int) -> int:
            # (177d) a range a live block cuts stays held, the others go (ArenaRows.alias_release skip_busy); an arena without it: the call of before
            try:
                return max(0, int(arena.alias_release(int(n), skip_busy=True)))
            except TypeError:
                return max(0, int(arena.alias_release(int(n))))

        t0 = time.perf_counter()
        f0 = int(torch.cuda.mem_get_info(dev)[0])
        got = _release(held)
        pool_n = 0
        if got < held - (WIDE_HOLD_MIN_MIB << 20):
            # (177c) Z1C82 boot 034533: nine of nine releases answered "ROOM-ALIAS alias busy: live pool blocks -- alias_release keeps the
            # hold" -- today's kept pass pool rides the held cells. The KV grow's order (``HostKvElastic._room_credit_phys``: "the pool
            # path released the kept pools -- their blocks went through fhpr_free, so an alias_release that was busy before may go through
            # NOW. ONE retry"): the staging buffers nobody leases and the kept pool go (the pool the READY drops anyway, (52b)), then once more.
            try:
                from flliper.srt import formhp_pfpool as _pp

                _pp._release_stage_buffers("pf2b: the held alias cells go to the driver", keep_credited=False)
                pool_n = int(_pp.release("pf2b: the held alias cells go to the driver") or 0)
                torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001 -- named below by the result
                pool_n = -1
            got = _release(held)
        f1 = int(torch.cuda.mem_get_info(dev)[0])
        st = ALIAS_TO_DRIVER_STATS
        st["calls"] += 1
        st["held_mib"] += held / float(1 << 20)
        st["freed_mib"] += got / float(1 << 20)
        st["refused"] += int(got <= 0)
        logger.info("%s episode=%d 5090 room: %d MiB of alias cells stood HELD at the stage's build -- %d MiB given back for real (driver-free "
                    "%d -> %d MiB in %.0f ms; hold now %d MiB)%s (%s=0 = the hold stays; formhp-pf2b-aliasdriver-1125)", MARK, int(run.episode),
                    held >> 20, got >> 20, f0 >> 20, f1 >> 20, (time.perf_counter() - t0) * 1e3, int(held_fn()) >> 20,
                    (f" (today's kept pool, {pool_n >> 20} MiB, went first)" if pool_n > 0 else "") if got > 0 else
                    f" -- REFUSED twice (a map-up in flight, the pass fence, or live pool blocks in the held ranges; kept pool released: "
                    f"{pool_n >> 20 if pool_n > 0 else pool_n} MiB) | " + _alias_live_text(), ALIAS_TO_DRIVER_ENV)
        return got
    except Exception as exc:  # noqa: BLE001 -- named: the episode runs on what is free, as before
        logger.info("%s episode=%s 5090 room: the held alias cells were not given back (%s: %s)", MARK, getattr(run, "episode", "?"),
                    type(exc).__name__, str(exc)[:120])
        return 0


STREAM_POOL_FIRST_ENV = "FLLIPER_FORMHP_PF2B_STREAM_POOL_FIRST"


def stream_pool_first_on() -> bool:
    return str(os.environ.get(STREAM_POOL_FIRST_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _stream_pool_first(run: Any, fw: Any, why: str) -> str:
    """formhp-pf2b-poolfirst-1125 (175): the stream blocks do not fit at the stage's build ONLY because today's kept pass pool still holds
    its bytes -- that pool is the one the episode drops at its first block anyway ((52b) ``_host_pool_fresh``). It goes HERE (the pool's own
    ``release``: never during a pass), torch's cache goes back to the driver, and the blocks are allocated at the build. -> "" when they
    fit now, else the reason (the old way: the first wave allocates them).

    Z1C80 (f5df1f7f98), a request of 124 801 tokens at four pieces: "stream block(s) left to the first wave: the card has
    2695 MiB free, the block(s) and the pass's first allocations need 3584 MiB (2816 + 768); today's kept pass pool holds 4488 MiB", the
    household at the READY one second later: "need=9763 ... nachher={room:3840,pool:4205,...} ... grant room 6912->3840 (-3072) frei 2237
    pool 4205" -- it gave 3 GiB of room back on the credit of a pool that was about to be dropped -- then "PEAK-BLOCK: allocated peak 4748 MiB
    (the measure stood at 3261) ... block #1 of the episode" (the blocks inside the first block; the room's ask rises by 2 GiB for every
    later episode of the boot: 8724 -> 11 885 MiB in Reihe 53), "VRAMLEDGER OOM ... tried 160 MiB with 27 MiB free", the draft worker's take
    refused, the server gone. With the pool gone before the READY's ask there is no credit for it, and the blocks stand before the first
    block's measure begins. ((121) left the blocks to the first wave because allocating them BESIDE the kept pool had run the card dry,
    Z1C36; here the pool is gone first.)"""
    try:
        from flliper.srt import formhp_pfpool as _pp

        dev = getattr(fw, "device", None)
        t0 = time.perf_counter()
        n = int(_pp.release("pf2b stream blocks at the stage's build") or 0)
        if n <= 0:
            return why                                   # a pass stands / nothing kept: as before
        f0 = int(torch.cuda.mem_get_info(dev)[0])
        torch.cuda.empty_cache()
        f1 = int(torch.cuda.mem_get_info(dev)[0])
        left = _stream_build_short(fw)
        logger.info("%s episode=%d 5090 pass pool: today's kept pool (%d MiB) went BEFORE the stream blocks -- driver-free %d -> %d MiB in %.0f ms; "
                    "the blocks %s (%s=0 = left to the first wave; formhp-pf2b-poolfirst-1125)", MARK, int(run.episode), n >> 20, f0 >> 20,
                    f1 >> 20, (time.perf_counter() - t0) * 1e3, "are allocated at the stage's build" if not left else f"still do not fit: {left}",
                    STREAM_POOL_FIRST_ENV)
        return left
    except Exception as exc:  # noqa: BLE001 -- named: the old way
        logger.info("%s episode=%s today's pool not released before the stream blocks (%s: %s)", MARK, getattr(run, "episode", "?"),
                    type(exc).__name__, str(exc)[:120])
        return why


def _stream_build_short(fw: Any) -> str:
    """(121) -> "" when the stream block(s) can be allocated at the stage's build, else why not: a kept pass pool of today's passes exists and the
    driver's free bytes do not cover the blocks plus the margin of the pass's first allocations."""
    try:
        from flliper.srt import formhp_pfpool as _pp
        from flliper.srt import formhp_pf2b_lbswap as _lbs

        dev = getattr(fw, "device", None)
        if getattr(dev, "type", "cpu") != "cuda":
            return ""
        kept = int(_pp.kept_bytes())
        if kept <= 0:
            if not stream_build_free_check_on():
                return ""
            # (378) formhp-pf2b-streamroom-1129 -- THE METAL (Z1E21 31c21761da, 29.11., a request of 124 801 tokens behind a
            # 262k session, the card full: "frei=577"): "FORMHP-CHUNK-ROOM host expert slots stay at 0 MiB ... (deadband)", "BOOK the 5090's
            # form-stream block: +2992 MiB in the host need", "BEGUN IN THE SEAM ... the room is decided again at once", "FORMHP-VRAMHAUS card=0
            # ev=pass_start consumer=chunk-room need=3483 ... grant room 0->4560 ... grund=booked only: the pass runs at the width that fits as it
            # is; victims start when room() really grows" -- and three seconds later, at the stage's build, "ROOM-LAYOUT at the READY: k=146
            # top=165 room=0 MiB", "5090 stream block: 512 experts (2992 MiB booked, driver-free fell by 1160 MiB)", "FORMHP-VRAMLEDGER OOM rank=0
            # ... tried 800 MiB with 145 MiB free", "the second stream block is not allocated ... this episode lands each layer at its first
            # call" (40.7 s instead of ~25 s; "NEAR-OOM ... free at the peak 65 MiB" in its first pass). The room grew one second AFTER the
            # READY ("give 9880 MiB (was 0)"). Without a kept pool this function said "allocate" without looking at the card: the booking
            # was right, the bytes were not there yet. A booked room that has not grown is no room -- the blocks then go to the first wave
            # ((121)'s way: the READY's ask carries the whole host extra, the room grows by it, the wave allocates outside the pass pool).
            # The floor is the hard line (near-OOM 400 MiB), not (121)'s margin: no kept pool is dropped behind this build.
            free0 = int(torch.cuda.mem_get_info(dev)[0])
            need0 = int(float(_lbs.host_stream_mib()) * (1 << 20)) + (STREAM_BUILD_FLOOR_MIB << 20)
            if free0 >= need0:
                return ""
            return (f"the card has {free0 >> 20} MiB free, the block(s) need {need0 >> 20} MiB ({float(_lbs.host_stream_mib()):.0f} + the hard line "
                    f"{STREAM_BUILD_FLOOR_MIB}); no kept pass pool holds the bytes -- the room booked for the episode has not grown yet")
        free = int(torch.cuda.mem_get_info(dev)[0])
        need = int(float(_lbs.host_stream_mib()) * (1 << 20)) + (STREAM_BUILD_MARGIN_MIB << 20)
        if free >= need:
            return ""
        return (f"the card has {free >> 20} MiB free, the block(s) and the pass's first allocations need {need >> 20} MiB "
                f"({float(_lbs.host_stream_mib()):.0f} + {STREAM_BUILD_MARGIN_MIB}); today's kept pass pool holds {kept >> 20} MiB")
    except Exception:  # noqa: BLE001 -- unknown: the build allocates, as before
        return ""


def lb_host_census(run: Any, rt: Any) -> str:
    """What the 5090 holds of ITS stage layers at this moment (the instrument for "how much must it stream per pass", to be measured) -- read at
    the READY and at the episode's end (formhp-pf2b-hostroom-1122: the rows the room gives back are filled beside the passes)."""
    try:
        import numpy as _np

        from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST

        t = _np.asarray(rt.tier_map.host_tables()[0].cpu() if hasattr(rt.tier_map.host_tables()[0], "cpu") else rt.tier_map.host_tables()[0])
        lays = [int(rt.layer_ordinal(l)) for s in run.plan.stages if s.card == HOST for l in range(int(s.l0), int(s.l1))]
        if not lays:
            return "-"
        sub_t = t[lays]
        own, cpu = int((sub_t == int(TIER_HOST)).sum()), int((sub_t == int(TIER_CPU)).sum())
        tot = int(sub_t.size)
        try:   # (61) the other cards by name: what a swap card <-> card could bring to the 5090
            from flliper.srt import formhp_pf2b_lbswap as _lbsw

            by = _lbsw.tier_counts(t, lays)
            by_txt = " [" + " ".join(f"{k}={v}" for k, v in sorted(by.items(), key=lambda kv: -kv[1])) + "]"
        except Exception:  # noqa: BLE001 -- an instrument
            by_txt = ""
        return (f"layers={len(lays)} [{min(lays)}..{max(lays)}] experts={tot} resident={own} ({100.0 * own / max(1, tot):.0f} %) cpu_tier={cpu} "
                f"other_cards={tot - own - cpu}{by_txt} -> streamed per pass at most {tot - own} experts = {(tot - own) * 2.6367 / 1024.0:.1f} GiB")
    except Exception as exc:  # noqa: BLE001 -- an instrument
        return f"unreadable ({type(exc).__name__})"


def lb_host_need(plan: Any, was_mib: float) -> Tuple[float, str]:
    """formhp-pf2b-hostroom-1122 (plan step 2): the 5090's need of a LAYER-BOUND episode before its form-stream block -> (MiB, the note for the BOOK line).

    The planner's figure (formhp_pf2b_stages.vram: ``need[5090] = sum(swap) + its hand-off inboxes``) is the multi-sender form's: every MiB a stage card swaps out
    lands on the 5090. Layer-bound no expert moves to the 5090 (formhp_pf2b_lbswap: the stage cards pool their OWN layers' experts in lent rows, "no table
    changed; the rows' own experts come back at the episode's end") -- Z1B76 booked 6450 MiB of it, carried inside the room at every pass start of the
    episode, for nothing that ever arrived. What stays is the inbox share of the cut as it is NOW (the 5090 first: none); the region itself is the lease's
    (``_region_need``: layout - this priced share). ``FLLIPER_FORMHP_PF2B_HOST_ROOM=0`` = the planner's figure as before."""
    try:
        from flliper.srt import formhp_pf2b_hostroom as _hr
        from flliper.srt import formhp_pf2b_stages as _st

        if not _hr.on():
            return float(was_mib), ""
        base = float(_st.priced_region_mib(plan.stages, int(plan.width)).get(HOST, 0.0))
        if base >= float(was_mib):
            return float(was_mib), ""
        return base, (f" -- layer-bound: the planner's host need {float(was_mib):.0f} MiB (the stage cards' swapped MiB landing on the 5090) does not apply, "
                      f"no expert moves to the 5090; kept {base:.0f} MiB = the inboxes of this cut (formhp-pf2b-hostroom-1122)")
    except Exception as exc:  # noqa: BLE001 -- named: the planner's figure stands (the larger one)
        return float(was_mib), f" -- layer-bound host need not re-read ({type(exc).__name__}: {str(exc)[:80]}): the planner's figure stands"


def layerwise_on() -> bool:
    """FLLIPER_FORMHP_PF2B_LAYERWISE (default ON; 0 = the 5090's segment block by block, the order before (54))."""
    return str(os.environ.get("FLLIPER_FORMHP_PF2B_LAYERWISE", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _ring_all_on() -> bool:
    """FLLIPER_FORMHP_PF2B_RING_ALL (default ON): the ring's candidates in an episode are ALL experts of the 5090's layers that are not on the 5090 (0 = only
    those no Marlin card of the episode holds, the form before (85))."""
    return str(os.environ.get("FLLIPER_FORMHP_PF2B_RING_ALL", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


#: formhp-pf2b-fillahead-1124 (115): the stage cards' ring fills are read into the ring when the swap is built (default on; 0 = when their turn comes)
FILL_AHEAD_ENV = "FLLIPER_FORMHP_PF2B_FILL_AHEAD"


#: formhp-pf2b-endwait-1124 (165): the most an abort's / a cancel's END waits for the control channel before the close goes on without it (s)
END_SEND_WAIT_ENV = "FLLIPER_FORMHP_PF2B_END_SEND_WAIT_S"


def end_send_wait_s() -> float:
    try:
        return max(0.0, min(30.0, float(os.environ.get(END_SEND_WAIT_ENV, "3") or 3)))
    except ValueError:
        return 3.0


def fill_ahead_on() -> bool:
    return str(os.environ.get(FILL_AHEAD_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _lb_fill_ahead(run: Any) -> None:
    """(115) once per episode, at the swap's build: formhp_pf2b_epbuf.fill_ahead with the live tier table. Never raises -- a hint."""
    if getattr(run, "_lb_fill_ahead_done", False) or not fill_ahead_on():
        return
    run._lb_fill_ahead_done = True
    args = getattr(run, "_lb_ring_args", None)
    if not args:
        return
    try:
        import numpy as _np

        from flliper.srt import formhp_pf2b_epbuf as _eb3
        from flliper.srt import formhp_pf2b_swapbuild as _sb3
        from flliper.srt.formhp_placement import TIER_HOST as _TH3
        from flliper.srt.formhp_worker_forward import get_formhp_host_runtime as _grt3

        store, host_lays, _skip = args
        lm = _sb3._ING.get("live_map")
        if lm is None or getattr(store, "prefetch", None) is None:
            return
        _T = lm.host_tables()[0]
        _T = _np.asarray(_T.cpu() if hasattr(_T, "cpu") else _T)
        rt = _grt3()
        stages = [s_ for s_ in getattr(getattr(run, "plan", None), "stages", ()) or () if s_.card != HOST and int(s_.l1) > int(s_.l0)]
        if not stages:
            return
        # (220) a V100 stage card holds its experts in its own form: no holder for a 3080's rows, and its own stage layers ask nothing of the
        # Marlin ring (formhp_pf2b_epbuf.fill_ahead_cards)
        from flliper.srt import formhp_pf2b_stages as _S3

        n_stage = len(stages)
        stages, _other = _eb3.fill_ahead_cards(stages, getattr(_S3, "V100_CARDS", ()))
        if not stages:
            return
        ranks = {int(OR.RANKS[s_.card]) for s_ in stages}
        lays = [int(rt.layer_ordinal(l)) for s_ in stages for l in range(int(s_.l0), int(s_.l1))]
        tiers = _sb3._ING.get("tiers") or {}
        stage_tiers = [int(_TH3)] + [int(t) for c, t in tiers.items() if int(c) in ranks]
        host_tiers = [int(_TH3)] if _ring_all_on() else stage_tiers
        t0 = time.perf_counter()
        with store.lock:
            n_lru, n_free, n_keep = len(store.lru), len(getattr(store, "free_slots", ()) or ()), len(getattr(store, "keep", ()) or ())
        started, want, missing = _eb3.fill_ahead(store, _T, lays, stage_tiers, list(host_lays), host_tiers, skip_layers=list(_skip or ()))
        _fl = dict(getattr(_eb3, "FILL_LAST", {}) or {})
        logger.info("%s episode=%d FILL ahead: %d record(s) of the layers of %d of the %d stage card(s) (the ones that take Marlin records: %s; (220)) "
                    "that neither the 5090 nor one of THEM holds, %d of them not in the ring -- %d "
                    "read(s) started in the background now, two forwards before the LEND (ring: %d slots, %d in it, %d free, %d kept; room made by %d "
                    "slot(s) nobody needs and %d stream record(s) of the layers the pass needs LAST -- read back at the READY, %s=0 = the 5090's records "
                    "are never the victims; %.1f ms; %s=0 = each record when its turn comes; formhp-pf2b-fillahead-1124 / fillgive-1124)", MARK,
                    int(run.episode), int(want), len(stages), int(n_stage), ",".join(str(s_.card) for s_ in stages), int(missing), int(started),
                    int(getattr(store, "n_slots", 0)), n_lru, n_free, n_keep,
                    int(_fl.get("free", 0)) + int(_fl.get("others", 0)), int(_fl.get("given", 0)), _eb3.FILL_GIVE_ENV,
                    (time.perf_counter() - t0) * 1e3, FILL_AHEAD_ENV)
    except Exception as exc:  # noqa: BLE001 -- a hint: the fill reads each record when its turn comes
        logger.info("%s episode=%s FILL ahead not taken (%s: %s)", MARK, getattr(run, "episode", "?"), type(exc).__name__, str(exc)[:160])


#: formhp-pf2b-backahead-1126 (273): the put-back's records are read into the ring behind the 5090's last piece (default on; 0 = the
#: put-back reads them itself, as before). Read at the pass: the switch file.
BACK_AHEAD_ENV = "FLLIPER_FORMHP_PF2B_BACK_AHEAD"
BACK_AHEAD_STATS: Dict[str, int] = {"episodes": 0, "keys": 0, "present": 0, "started": 0}


def back_ahead_on() -> bool:
    return str(os.environ.get(BACK_AHEAD_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _last_stage_pass(run: Any, reqs: Any, rows_pass: int) -> bool:
    """(273) True = no stage pass can follow this one: ONE request, and what it has left behind this pass is below one block of the episode
    (its tail goes today's way, (138)). The rest is the seam's (``_EX["seam_rem"]``, noted where this pass's rows were fixed) minus the rows the
    pass really carries -- a pass the corridor cut behind the seam leaves more and is not the last. Unknown = False. Never raises."""
    try:
        if len(list(reqs)) != 1:
            return False
        rem = _EX.get("seam_rem")
        w = int(getattr(getattr(run, "passes", None), "width", 0) or 0)
        if rem is None or w <= 0:
            return False
        left = int(rem) - int(rows_pass)
        return 0 <= left < w
    except Exception:  # noqa: BLE001
        return False


def _lb_back_ahead(run: Any) -> int:
    """(273) Behind the 5090's last piece of the episode's LAST stage pass: the records the put-back will ask of the ring are read into it now
    (formhp_pf2b_lbswap.LayerSwap.back_ahead), the keys this episode added to the ring's keep leave it -- the 5090 asks for none of them again
    (a slot one of its copies still reads is busy and never taken; the episode's end sets the keep as before, ``ring_give_back``). Once per
    episode; nothing when the pass is not the last, the switch is off, the swap is not layer-bound. -> reads started. Never raises."""
    try:
        if not getattr(run, "_last_pass", False) or getattr(run, "_back_ahead", None) is not None or not back_ahead_on():
            return 0
        sw = getattr(run, "swap", None)
        fn = getattr(sw, "back_ahead", None)
        if not callable(fn) or not getattr(sw, "out", False):
            return 0
        t0 = time.perf_counter()
        mine = frozenset(getattr(run, "_lb_ring_keep", None) or ())
        n, present, started = fn(mine)
        run._back_ahead = (int(n), int(present), int(started))
        BACK_AHEAD_STATS["episodes"] += 1
        BACK_AHEAD_STATS["keys"] += int(n)
        BACK_AHEAD_STATS["present"] += int(present)
        BACK_AHEAD_STATS["started"] += int(started)
        logger.info("%s episode=%s BACK ahead: the 5090 has computed the last piece of the request's last stage pass -- of the %d record(s) the "
                    "put-back will ask of the ring %d lie in it, %d read(s) started now (the ring's readers, beside the stage cards' last pieces); "
                    "%d record(s) of the 5090's layers left the ring's keep for them; %.1f ms on this thread (%s=0 = the put-back reads them itself; "
                    "formhp-pf2b-backahead-1126)", MARK, getattr(run, "episode", "?"), int(n), int(present), int(started), len(mine),
                    (time.perf_counter() - t0) * 1e3, BACK_AHEAD_ENV)
        return int(started)
    except Exception as exc:  # noqa: BLE001 -- a read-ahead: the put-back reads what was not read ahead
        logger.info("%s episode=%s BACK ahead not started (%s: %s)", MARK, getattr(run, "episode", "?"), type(exc).__name__, str(exc)[:120])
        return 0


def _lb_ring_take(run: Any) -> None:
    """formhp-pf2b-ringep-1123 (83): at the READY the shared form ring is taken over for the 5090's layers (formhp_pf2b_epbuf.ring_take_over).

    (82) did it at the cut. Z1C06 (f2a5321628): "994 kept record(s) of the stage cards' layers set free", but only "46" /
    "115" / "61" records of the 5090's layers were read in, "the file reader 42145 (84 %)" as before. At the cut today's path is still lending: the lend's
    FORM-PREFETCH reads the room's victims into the ring right then (a slot being read is no victim: FormStore._PREFETCHING), and every further lend calls
    set_keep with ALL lent experts again -- the episode's keys left the keep, the stage layers' victims came back into it. At the READY today's passes are
    over: nothing lends until the episode's end, the victims' reads have landed. The reads run in the background; a wave that needs a record still being
    read waits for that read only. Never raises: the file reader serves what is not in the ring."""
    try:    # (109) the land instrument's zero for this episode
        from flliper.srt.layers.moe import formhp_swap_cascade as _sc9

        if getattr(run, "_land_stats0", None) is None:
            run._land_stats0 = dict(_sc9.LAND_STATS)
    except Exception:  # noqa: BLE001
        pass
    args = getattr(run, "_lb_ring_args", None)
    if not args or getattr(run, "_lb_ring_keep", None) is not None:
        return
    try:
        import numpy as _np

        from flliper.srt import formhp_pf2b_epbuf as _eb2
        from flliper.srt import formhp_pf2b_swapbuild as _sb2
        from flliper.srt.formhp_placement import TIER_HOST as _TH

        store, lays, skip = args
        lm = _sb2._ING.get("live_map")
        if lm is None or getattr(store, "prefetch", None) is None:
            return
        _T = lm.host_tables()[0]
        _T = _np.asarray(_T.cpu() if hasattr(_T, "cpu") else _T)
        # (84) the Marlin cards of THIS episode: the 5090 and its stage cards. ``_ING["tiers"]`` names every partner card -- the V100s too, so the experts the
        # V100s hold of the 5090's layers (peer3 / peer4: ~3600 a piece, the file reader's records) counted as "held by a Marlin card" and were never asked
        # for: Z1C07 "taken over at the READY: 116 record(s) ... 1031 kept record(s) ... set free (ring before: 3877 slots, 3877 in it, 0 free"
        # -- 116 = the CPU tier's few that were not in the ring anyway; (73) / (82) / (83) all read "0" .. "262" for this reason.
        _tiers = _sb2._ING.get("tiers") or {}
        _stage_ranks = {int(OR.RANKS[st_.card]) for st_ in getattr(getattr(run, "plan", None), "stages", ()) or () if int(OR.RANKS[st_.card]) != 0}
        _mar = [int(_TH)] + [int(t) for c, t in _tiers.items() if int(c) in _stage_ranks]
        if _ring_all_on():
            # (85) ONE ring in the system RAM: the
            # experts of the 5090's layers a STAGE card holds are overwritten by the place swap (the card takes the experts of its own layers) -- their
            # records are the same bytes in the ring, nothing has to be saved off the card first. Every expert of the 5090's layers that is not on the
            # 5090 is the ring's candidate; what the ring cannot hold comes from the file as before.
            _mar = [int(_TH)]
        with store.lock:
            n_lru, n_free, n_fly, n_keep = len(store.lru), len(getattr(store, "free_slots", ()) or ()), len(store.inflight), len(getattr(store, "keep", ()) or ())
        _T, _n_taken = _ring_table_taken(run, _T)         # (288) what the 5090 took card -> card is no candidate of the ring
        _T, _n_raw = _ring_table_raw(run, _T, lays)       # (311) nor what its stream takes from the CPU rows
        keys, dropped = _eb2.ring_take_over(store, _T, lays, _mar, skip_layers=skip)
        if _n_raw:
            logger.info("%s episode=%d shared form ring: %d expert(s) of the 5090's layers live in a CPU row and are streamed from it -- no ring "
                        "record is kept or read in for them: %d candidate(s) instead of %d (%s=0 = a second copy in the ring; "
                        "formhp-pf2b-ringraw-1128)", MARK, int(run.episode), int(_n_raw), int(dict(getattr(_eb2, "TAKE_LAST", {}) or {}).get(
                            "candidates", 0)), int(dict(getattr(_eb2, "TAKE_LAST", {}) or {}).get("candidates", 0)) + int(_n_raw),
                        "FLLIPER_FORMHP_PF2B_LB_RAW_ROWS")
        if _n_taken:
            logger.info("%s episode=%d shared form ring: %d expert(s) of the 5090's layers that lie in its POOL for the episode (taken card -> "
                        "card) are no candidates -- %d candidate(s) instead of %d; the taken experts of %d layer(s) whose pool has left as a "
                        "whole in this boot stay candidates (%s=0 = every expert that is not at home on the 5090; "
                        "formhp-pf2b-ringtaken-1127)", MARK, int(run.episode), int(_n_taken), int(dict(getattr(_eb2, "TAKE_LAST", {}) or {}).get(
                            "candidates", 0)), int(dict(getattr(_eb2, "TAKE_LAST", {}) or {}).get("candidates", 0)) + int(_n_taken),
                        int(RING_SKIP_TAKEN_STATS.get("risky_layers", 0)), RING_SKIP_TAKEN_ENV)
        run._lb_ring_keep = frozenset(keys)
        run._lb_ring_dropped = frozenset(dropped)
        _tl = dict(getattr(_eb2, "TAKE_LAST", {}) or {})
        logger.info("%s episode=%d shared form ring taken over at the READY: %d record(s) of the 5090's layers that no Marlin card holds are read into it in the "
                    "background and kept until the episode's end; %d kept record(s) of the stage cards' layers set free for them, read back at the end (ring "
                    "before: %d slots, %d in it, %d free, %d being read, %d kept; the stream takes what lies in the ring before it asks its file reader) | "
                    "(96) candidates=%d: already in the ring and kept=%d, reads started=%d, left to the file reader=%d", MARK,
                    int(run.episode), int(_tl.get("started", len(keys))), len(dropped), int(getattr(store, "n_slots", 0)), n_lru, n_free, n_fly, n_keep,
                    int(_tl.get("candidates", 0)), int(_tl.get("present", 0)), int(_tl.get("started", 0)),
                    max(0, int(_tl.get("candidates", 0)) - int(_tl.get("present", 0)) - int(_tl.get("started", 0))))
        logger.info("%s episode=%d shared form ring: Marlin tiers of the episode = %s (the 5090 + stage ranks %s of the partner tiers %s)", MARK, int(run.episode),
                    sorted(_mar), sorted(_stage_ranks), dict(_tiers))
    except Exception as exc:  # noqa: BLE001 -- a hint: the file reader serves them
        logger.info("%s episode=%s shared form ring: no take-over (%s: %s)", MARK, getattr(run, "episode", "?"), type(exc).__name__, str(exc)[:120])


#: formhp-pf2b-replywait-1125 (233): an EMPTY LEND reply slot is read again (default on; 0 = the episode is refused at once, as before)
MAP_RETRY_ENV = "FLLIPER_FORMHP_PF2B_LEND_REPLY_WAIT"
MAP_RETRY_MAX = 8
MAP_RETRY_S = 3.0
MAP_RETRY_STEP_S = 0.05
MAP_RETRY_STATS: Dict[str, int] = {"again": 0, "mapped_late": 0}


def _st_takes_swap(card: Any) -> bool:
    try:
        from flliper.srt import formhp_pf2b_stages as _st

        return bool(_st.host_takes_swap(str(card)))
    except Exception:  # noqa: BLE001 -- as before: every card
        return True


def map_retry_on() -> bool:
    return str(os.environ.get(MAP_RETRY_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


#: formhp-pf2b-lendopen-bound-1201 (446): seconds an attempt may stand in ``lendopen`` with asks that do not cover the 5090's episode region
#: (0 = without a bound, as before)
LENDOPEN_MAX_ENV = "FLLIPER_FORMHP_PF2B_LENDOPEN_MAX_S"
LENDOPEN_MAX_S = 15.0


def lendopen_max_s() -> float:
    try:
        return max(0.0, float(os.environ.get(LENDOPEN_MAX_ENV, "") or LENDOPEN_MAX_S))
    except ValueError:
        return LENDOPEN_MAX_S


def lendopen_refusal(stood_s: float, asks: int, info: Tuple[float, float], wait: str) -> str:
    """(446) the refusal text of an attempt whose region the 5090's household did not cover in time.

    Z1E72 (4489d57e2e) 01.12., the third long session of the boot (785 842 tokens, host RAM at its floor): every one of 148
    asks of the chunk room came back "grant room 4700->9216 (+4516) warte=victims-moved max 2157 ms" (the victims had no CPU copy, "KV-AHEAD:
    2203 of 3496 victim(s) have no CPU copy yet", and the host was giving its standby rows back at the same time) -- the attempt stood 368 s
    in lendopen, today's path ran beside it with a room of 4700 MiB: 369.9 s (309-311 s without a standing attempt), and the line at the
    close said "covered 7672 < need 7672 MiB". A healthy READY comes 1.3-3.3 s after the begin."""
    cov, need = float(info[0]), float(info[1])
    what = f"the grant waits for: {wait}" if wait else "refused or smaller than the need"
    return (f"5090 household did not cover the episode region within {float(stood_s):.0f} s ({int(asks)} ask(s); covered {cov:.0f} of {need:.0f} MiB, "
            f"{what}; {LENDOPEN_MAX_ENV})")


#: formhp-pf2b-mappin-1201 (444): a host registration of a peer region that failed for HOST memory is repeated after the host account made room
#: (default on; 0 = the episode is refused at once, as before)
PIN_RETRY_ENV = "FLLIPER_FORMHP_PF2B_MAP_PIN_RETRY"
PIN_RETRY_ROOM_ENV = "FLLIPER_FORMHP_PF2B_MAP_PIN_ROOM_MIB"
PIN_RETRY_MAX = 4
PIN_RETRY_STEP_S = 0.5
PIN_RETRY_ROOM_MIB = 2048
PIN_RETRY_STATS: Dict[str, int] = {"again": 0, "mapped_late": 0, "freed_mib": 0}
#: (444) a TEST's failed registration: "<valid until, epoch seconds>" (switch file) -- the next episode's first map raises the measured error once
PIN_INJECT_ENV = "FLLIPER_FORMHP_PF2B_MAP_PIN_INJECT"
_PIN_INJECT: Dict[str, str] = {"done": ""}


def map_pin_retry_on() -> bool:
    return str(os.environ.get(PIN_RETRY_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def pin_retry_room_mib() -> int:
    try:
        return max(0, int(float(os.environ.get(PIN_RETRY_ROOM_ENV, "") or PIN_RETRY_ROOM_MIB)))
    except ValueError:
        return PIN_RETRY_ROOM_MIB


def is_host_pin_oom(exc: BaseException) -> bool:
    """(444) the error of Z1E71: "Bar1Unavailable: cudaHostRegister -> cudaError 2 (... cudaErrorMemoryAllocation ...)" -- the host's
    registration of a peer's BAR1 slice failed for host memory. Any other Bar1Unavailable (no BAR1, a bad BDF, a size) is a refusal as before."""
    s = str(exc)
    return type(exc).__name__ == "Bar1Unavailable" and "cudaHostRegister" in s and ("cudaErrorMemoryAllocation" in s or "cudaError 2 " in s)


def map_pin_inject(now: Optional[float] = None) -> None:
    """(444) a TEST's failed registration (the retry is otherwise run only when the host is short): raises the measured error text once per value
    and only before the named time (a value left in the switch file lapses by itself)."""
    raw = str(os.environ.get(PIN_INJECT_ENV, "") or "").strip()
    if not raw or raw == _PIN_INJECT["done"]:
        return
    try:
        limit = float(raw)
    except ValueError:
        return
    if float(time.time() if now is None else now) >= limit:
        return
    _PIN_INJECT["done"] = raw
    from flliper.srt.distributed.device_communicators.barlink_bar1 import Bar1Unavailable

    raise Bar1Unavailable(f"cudaHostRegister -> cudaError 2 (injected: {PIN_INJECT_ENV}={raw}; cudaErrorMemoryAllocation; a test of the map's retry)")


#: formhp-pf2b-ringmore-1125 (232b): before every stage pass the ring's take-over is repeated for what the 5090 lost since the READY
#: (default on; 0 = the READY's count stands for the whole episode, as before)
RING_MORE_ENV = "FLLIPER_FORMHP_PF2B_RING_TAKE_MORE"
RING_MORE_STATS: Dict[str, int] = {"calls": 0, "joined": 0, "left": 0}


def ring_more_on() -> bool:
    return str(os.environ.get(RING_MORE_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _lb_ring_more(run: Any) -> int:
    """formhp-pf2b-ringmore-1125 (232b): a stage pass of a READY layer-bound episode starts -- the experts of the 5090's layers that left the
    card SINCE the ring's take-over at the READY join the ring's keep (formhp_pf2b_epbuf.ring_take_more), read in the background.

    WIEDERKEHREND ((73), (82)-(85), (96) and now): "the file reader N (9-12 %)" in an episode's stream. Every earlier fix made the READY's
    count right; this time the count was right and the card changed after it (Z1D34, a room that grew at the first stage pass: 446 of the
    5090's own experts went to the CPU tier, each read from the file at every piece). (232) removes that grow; this is the mechanism for
    whatever else demotes an expert inside an episode: the file serves a record at most until the next pass's start, never piece after
    piece. Never raises; -> the records that joined."""
    args = getattr(run, "_lb_ring_args", None)
    mine = getattr(run, "_lb_ring_keep", None)
    if not args or mine is None or not ring_more_on():
        return 0
    try:
        import numpy as _np

        from flliper.srt import formhp_pf2b_epbuf as _eb2
        from flliper.srt import formhp_pf2b_swapbuild as _sb2
        from flliper.srt.formhp_placement import TIER_HOST as _TH

        store, lays, skip = args
        lm = _sb2._ING.get("live_map")
        if lm is None or getattr(store, "prefetch", None) is None:
            return 0
        t0 = time.perf_counter()
        _T = lm.host_tables()[0]
        _T = _np.asarray(_T.cpu() if hasattr(_T, "cpu") else _T)
        if _ring_all_on():
            _mar = [int(_TH)]                       # (85) as the take-over at the READY
        else:
            _tiers = _sb2._ING.get("tiers") or {}
            _stage_ranks = {int(OR.RANKS[st_.card]) for st_ in getattr(getattr(run, "plan", None), "stages", ()) or () if int(OR.RANKS[st_.card]) != 0}
            _mar = [int(_TH)] + [int(t) for c, t in _tiers.items() if int(c) in _stage_ranks]
        _T, _n_taken = _ring_table_taken(run, _T)         # (288) as at the READY: by the takes that STAND now (a lost one is a candidate again)
        _T, _n_raw = _ring_table_raw(run, _T, lays)       # (311) as at the READY: an expert the room displaced since lives in a CPU row
        keys = _eb2.ring_take_more(store, _T, lays, _mar, skip_layers=skip)
        RING_MORE_STATS["calls"] += 1
        if not keys:
            return 0
        _ml = dict(getattr(_eb2, "MORE_LAST", {}) or {})
        run._lb_ring_keep = frozenset(mine) | frozenset(keys)
        RING_MORE_STATS["joined"] += len(keys)
        RING_MORE_STATS["left"] += int(_ml.get("left", 0))
        try:
            run.clock["ring_more"] = int(run.clock.get("ring_more", 0)) + len(keys)
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        logger.info("%s episode=%d shared form ring taken over AGAIN before a stage pass: %d record(s) of the 5090's layers left the card since "
                    "the READY (a room that grew, a move) -- %d read into the ring in the background, %d found in it and kept now, %d without a "
                    "slot (the file reader's); kept until the episode's end like the READY's; %.1f ms (%s=0 = the READY's count stands; "
                    "formhp-pf2b-ringmore-1125)", MARK, int(run.episode), len(keys), int(_ml.get("started", 0)), int(_ml.get("present", 0)),
                    int(_ml.get("left", 0)), (time.perf_counter() - t0) * 1e3, RING_MORE_ENV)
        return len(keys)
    except Exception as exc:  # noqa: BLE001 -- a hint: the file reader serves them
        logger.info("%s episode=%s shared form ring: no second take-over (%s: %s)", MARK, getattr(run, "episode", "?"), type(exc).__name__, str(exc)[:120])
        return 0


def _host_pool_fresh(run: Any) -> None:
    """formhp-pf2b-hostroom-1122 (52b): at the READY of a layer-bound episode the pass pool kept from today's passes is dropped before the first block (the
    pool's own request, formhp_pfpool.request_drop: the block cuts a fresh pool of ITS size, the old pool's bytes return at the empty before it). Z1B78:
    the kept pool (2344 MiB, sized for the 6-7k-row passes before the READY; a block used 388 MiB of it) lived in the rows the room had lent --
    "ROOM-ALIAS alias busy: live pool blocks -- the map-up to 95 rows asks again" -- and the room stood at 8.9 GiB against a target of 762 MiB."""
    try:
        from flliper.srt import formhp_pf2b_hostroom as _hr
        from flliper.srt import formhp_pfpool as _pp

        if _hr.live_width() <= 0:
            return
        kept = int(_pp.kept_bytes())
        if kept <= 0:
            logger.info("%s episode=%d 5090 pass pool: none kept at the READY -- the first block cuts its own", MARK, int(run.episode))
            return
        _pp.request_drop(True)
        logger.info("%s episode=%d 5090 pass pool: the pool kept from today's passes (%d MiB) is dropped before the first block, which cuts a fresh one of its "
                    "own size (drop option %s; formhp-pf2b-hostroom-1122)", MARK, int(run.episode), kept >> 20, "on" if _pp.drop_option_on() else "OFF: the pool stays")
    except Exception as exc:  # noqa: BLE001 -- named: the block runs in the kept pool, the measure then reads its allocated peak
        logger.info("%s episode=%s 5090 pass pool not dropped (%s: %s)", MARK, getattr(run, "episode", "?"), type(exc).__name__, str(exc)[:120])


def _host_pool_back(run: Any) -> None:
    """formhp-pf2b-poolback-1124 (110): at the END of a layer-bound episode that ran, the pass pool the episode's blocks cut is dropped before today's
    next pass -- the mirror of :func:`_host_pool_fresh` at the READY (the pool's own request, formhp_pfpool.request_drop).

    Z1C27 (1bbfb089df), one second after an episode's end: "FORMHP-VRAMLEDGER OOM rank=0 card=0 role=host tried 352 MiB with 135 MiB free
    (torch allocated 32111) booked=21591", the server stopped. FORMHP-OOM-POOLS at that moment: "kept[0.18]=3020/1505+1p free 1512(whole 1356 split
    156) maxblk 264 segs 25/14empty" -- the episode's pool, cut for 2048-row blocks: 1356 MiB in 14 wholly free segments, none larger than 264 MiB,
    while the request's last pass on today's path (11 264 rows) asked for ONE block of 352 MiB and the driver had 135 MiB. The same class as Z1C10
    (23.11.: "tried 286 MiB with 251 MiB free" right after an episode). An OOM is a distributor's error -- here the bytes are booked
    to a pool that cannot serve the next pass; they go back to the card."""
    try:
        from flliper.srt import formhp_pfpool as _pp

        if not getattr(run, "went", False) or getattr(run, "lb_sender", None) is None:
            return
        kept = int(_pp.kept_bytes())
        if kept <= 0:
            return
        _pp.request_drop(True)
        logger.info("%s episode=%s 5090 pass pool: the pool the episode's blocks cut (%d MiB reserved, %d MiB free in it) is dropped before today's "
                    "next pass, which cuts its own (drop option %s; formhp-pf2b-poolback-1124)", MARK, getattr(run, "episode", "?"), kept >> 20,
                    int(_pp.kept_free_bytes()) >> 20, "on" if _pp.drop_option_on() else "OFF: the pool stays")
    except Exception as exc:  # noqa: BLE001 -- named: today's pass runs in the episode's pool
        logger.info("%s episode=%s 5090 pass pool not dropped at the episode's end (%s: %s)", MARK, getattr(run, "episode", "?"), type(exc).__name__,
                    str(exc)[:120])


def whole_block_rows(decided: int, first_rem: Any) -> int:
    """The scheduler hook's seam (after the width decision, where only the rows a pass TAKES may shrink): whole blocks in a READY layer-bound episode
    (formhp_pf2b_hostroom.whole_block_rows); ``decided`` outside one."""
    try:
        from flliper.srt import formhp_pf2b_hostroom as _hr

        return int(_hr.whole_block_rows(int(decided), first_rem))
    except Exception:  # noqa: BLE001
        return int(decided)


#: formhp-pf2b-firstsmall-1124 (119): the pass in which the episode becomes READY takes ONE block when the passes behind it may carry several pieces
FIRST_SMALL_ENV = "FLLIPER_FORMHP_PF2B_FIRST_PASS_SMALL"
#: at most this many forwards of an attempt are kept small while it waits for its READY (the phases below normally end in the forward they began in)
FIRST_SMALL_MAX = 2
_FIRST_SMALL_PHASES = ("lendopen", "lendwait", "mapwait", "arm", "armwait", "go")


def first_small_on() -> bool:
    return str(os.environ.get(FIRST_SMALL_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _first_pass_small(decided: int, first_rem: Any, sched: Any) -> Optional[int]:
    """(119) -> the rows of ONE block for the forward in which a layer-bound episode is about to become READY, None = the decided width.

    A pass may carry several pieces only once a stage pass of the episode ran ((76): a forward wider than the scheduler's cap must never fall to
    today's path). So the episode's FIRST stage pass is one piece of the width today's path decided, with the stage cards' time behind it, and
    only the passes after it overlap. Z1C30 (PASS_PIECES=cards): "PFGAP pass=90 rows=14400" (the first stage pass, one piece),
    then "pass=91 rows=28672 ... PIPELINE pass=1 blocks=14 pieces=[8, 6]" -- a third of the episode's rows went through without any overlap,
    and the stage cards' tail (~2.3 s behind a 16k piece) was paid twice. One block as the first stage pass costs one block's tail; everything
    behind it is one forward of pieces.

    Only where it can pay: the switch, several pieces a pass allowed (hostroom.pass_pieces), the request alone, more than a block left, the
    attempt in a phase that ends at this forward (the LEND's record goes out in it) -- and at most FIRST_SMALL_MAX forwards an attempt: a READY
    that does not come leaves today's path at its own width again."""
    if not first_small_on():
        return None
    ex = _EX.get("ex") if isinstance(globals().get("_EX"), dict) else None
    run = getattr(ex, "run", None) if ex is not None else None
    if run is None or getattr(run, "phase", "") not in _FIRST_SMALL_PHASES or not hasattr(getattr(run, "swap", None), "place"):
        return None
    from flliper.srt import formhp_pf2b_auxpieces as _ap
    from flliper.srt import formhp_pf2b_hostroom as _hr

    plan = getattr(run, "plan", None)
    w = int(getattr(plan, "width", 0) or 0)
    cards = len({str(s_.card) for s_ in getattr(plan, "stages", ()) or () if int(s_.l1) > int(s_.l0)})
    if w <= 0 or int(decided) <= w or first_rem is None or int(first_rem) <= 2 * w or int(_hr.pass_pieces(cards)) <= 1:
        return None
    if not _ap.on() or _dual_capture_active() or not _sched_alone(sched):
        return None
    n = int(getattr(run, "_first_small_n", 0))
    if n >= FIRST_SMALL_MAX:
        return None
    run._first_small_n = n + 1
    logger.info("%s episode=%s FIRST PASS SMALL: this forward takes %d rows (one block) instead of %d -- the episode is in phase %s, its READY is due "
                "in this forward; the passes behind it carry up to %d pieces (%d of at most %d small forwards; %s=0 = the decided width; "
                "formhp-pf2b-firstsmall-1124)", MARK, getattr(run, "episode", "?"), w, int(decided), run.phase, int(_hr.pass_pieces(cards)), n + 1,
                FIRST_SMALL_MAX, FIRST_SMALL_ENV)
    return w


#: formhp-pf2b-seamready-1124 (124): the attempt becomes READY in the scheduler's seam (before the pass's rows are fixed), so its FIRST stage pass
#: can carry pieces. Default on; 0 = the READY in the forward, a one-block first pass ((119)).
FIRST_WIDE_ENV = "FLLIPER_FORMHP_PF2B_FIRST_PASS_WIDE"


def first_wide_on() -> bool:
    return str(os.environ.get(FIRST_WIDE_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


#: formhp-pf2b-seambegin-1129 (346): a layer-bound attempt BEGINS in the scheduler's seam of the request's first pass (behind that pass's room
#: decision) instead of inside a forward of today's path. Default on; 0 = it begins in a forward, as before. Read at every seam.
SEAM_BEGIN_ENV = "FLLIPER_FORMHP_PF2B_SEAM_BEGIN"
#: the gate's plan is awaited in the seam for at most this long (ms) -- it is priced on the gate's worker thread while the room decision in
#: front moves its victims; past it the attempt begins in a forward, as before
SEAM_PLAN_WAIT_ENV = "FLLIPER_FORMHP_PF2B_SEAM_PLAN_WAIT_MS"
SEAM_PLAN_WAIT_MS = 600.0
SEAM_BEGIN_STATS: Dict[str, Any] = {"asked": 0, "begun": 0, "lendopen": 0, "not_begun": 0, "plan_wait_ms": 0.0, "why": {}}


def seam_begin_on() -> bool:
    return str(os.environ.get(SEAM_BEGIN_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def seam_plan_wait_ms() -> float:
    try:
        return max(0.0, float(os.environ.get(SEAM_PLAN_WAIT_ENV, "") or SEAM_PLAN_WAIT_MS))
    except ValueError:
        return SEAM_PLAN_WAIT_MS


def _seam_begin_no(why: str) -> bool:
    """(346) the attempt is not begun in this seam -- named (the first three of a reason, then every 32nd). -> False."""
    S = SEAM_BEGIN_STATS
    S["not_begun"] = int(S["not_begun"]) + 1
    n = S["why"][why] = int(S["why"].get(why, 0)) + 1
    if n <= 3 or n % 32 == 0:
        logger.info("%s SEAM BEGIN not here: %s -- the attempt begins in a forward of today's path, as before (#%d of this reason; %s=0 = "
                    "always so; formhp-pf2b-seambegin-1129)", MARK, why, n, SEAM_BEGIN_ENV)
    return False


def _seam_eager_inputs(sched: Any) -> bool:
    """The seam's first request carries multimodal inputs or input embeds (formhp_scheduler_hooks.first_request_eager_inputs); unreadable = True."""
    try:
        from flliper.srt import formhp_scheduler_hooks as _h

        return bool(_h.first_request_eager_inputs(sched))
    except Exception:  # noqa: BLE001
        return True


def seam_begin(first_rem: Any, sched: Any) -> bool:
    """(346) The scheduler hook's seam, right BEHIND the room decision of a pass (formhp_scheduler_hooks.chunk_fit_width): a layer-bound attempt
    that is expected for this request and does not stand yet begins HERE -- plan, booking, swap build and the leases' asks -- instead of at
    the start of a forward of today's path.

    (the seconds in front of the first block). Measured,
    Z1D99 (53e3bf714a) 29.11., the bridging pass ((222b)) at 4096 / 1024 / 256 / 64 rows, two requests each: 125k 25.3 / 25.1
    -- 25.0 / 25.0 -- 29.0 / 29.1 -- 26.7 / 28.2 s; 72k 19.6 / 19.3 against 21.3 / 21.5 (64); 206k 35.8 / 35.9 against 37.5 / 39.2 (64).
    A smaller bridge is NOT faster, because the bridge is not what the time is waited for:
      * an attempt is begun by ``HostPassExecutor._on_forward`` only -- inside an eager extend forward (eager_runner -> ``host_forward``).
        A pass of 64 / 256 rows replays the prefill graph and never comes by: "PREP PASS SMALL: today's pass takes 64 rows instead of
        11392 (rest 124673; attempt not begun (forced due))", four of them, "PREP PASS SMALL ends for this request", then a pass of 11 328
        rows in which the attempt began ("PREP phases ms: plan 2 | book 63 | swap 34 | lend 1 | lendopen 3342 | ...");
      * the 5090's region opens only behind a room ask that CARRIED the booking's extra (A12.8 B3) -- the ask of the NEXT seam. So the
        forward the attempt began in runs to its end as a pass of today's path: "lendopen 2075" (4096 rows), "lendopen 1228" (1024 rows),
        of it ~0.9 s that every first forward behind a room decision costs whatever its rows (64 rows: "extend_ms=1119.4", the three
        behind it 244-270).
    Nothing in plan .. lend needs a forward: the plan is priced on the gate's worker thread while the room decision moves its victims
    ("PLANNED EARLY ... published=yes after 183 ms", "the natural plan ... 442 ms after the episode began planning"; "KVELASTIC grow ...
    ms=678.0"), the booking reads the gate's facts of this very seam (``prefix0``, ``rest_rows``, ``requests``: formhp_pf2b_qsa
    .note_scheduler in front of the room decision), and the phases behind the LEND run in the seam since (124).

    Here: the request alone, no warm-up, text only, an episode expected ((222b)'s note of this seam), the runner of an earlier forward in
    hand, no attempt of the gate's episode yet. The plan is awaited for at most ``FLLIPER_FORMHP_PF2B_SEAM_PLAN_WAIT_MS`` (a sleeping
    poll: the gate's worker needs the interpreter), the attempt is begun by the executor's own rules (``begin_in_seam``) and advanced by ONE
    event (the phases count events -- never a loop of them).
    -> True = it stands in ``lendopen`` with the 5090's region due: the hook decides the room AGAIN at once (the ask that carries the extra)
    and asks ``ready_before_room`` -- (124c)'s READY in the seam, the room decided as the episode's, and the request's FIRST pass is the
    episode's first stage pass. Anything else: False, named -- a forward of today's path bridges as before. Never raises."""
    try:
        if not seam_begin_on() or not _EX.get("prep_seam") or first_rem is None:
            return False
        ep = _haus_ep()
        ex0 = _EX.get("ex")
        run0 = getattr(ex0, "run", None) if ex0 is not None else None
        if ep is None or getattr(ep, "ended", False) or (run0 is not None and getattr(run0, "ep", None) is ep):
            return False                 # no gate episode behind this room decision, or its attempt stands (or has ended): the rules of before
        S = SEAM_BEGIN_STATS
        S["asked"] = int(S["asked"]) + 1
        mr = _EX.get("mr")
        if mr is None:
            return _seam_begin_no("no forward of this boot has handed the executor its runner yet")
        if _warm_waiting(sched) or not _sched_alone(sched) or _dual_capture_active():
            return _seam_begin_no("the request is not alone in the scheduler (or a boot warm-up request waits, or a dual capture runs)")
        if _seam_eager_inputs(sched):
            return _seam_begin_no("the request carries multimodal inputs or input embeds (the booking reads them from the forward's batch)")
        t0 = time.monotonic()
        t_end = t0 + seam_plan_wait_ms() / 1e3
        while not getattr(ep, "plan_done", False) and not getattr(ep, "ended", False) and time.monotonic() < t_end:
            time.sleep(0.001)
        waited = (time.monotonic() - t0) * 1e3
        S["plan_wait_ms"] = float(S["plan_wait_ms"]) + waited
        if not getattr(ep, "plan_done", False):
            return _seam_begin_no(f"the gate's plan was not there within {seam_plan_wait_ms():.0f} ms")
        if not getattr(ep, "ready", False):
            return _seam_begin_no(f"the gate's plan is no stages plan (verdict {getattr(ep, 'verdict', '?')})")
        ex = get()
        if ex is None:
            return _seam_begin_no("the executor is off")
        why = ex.begin_in_seam(ep)
        if why:
            return _seam_begin_no(why)
        run = ex.run
        S["begun"] = int(S["begun"]) + 1
        run._seam_begun = True
        t1 = time.monotonic()
        try:
            run.advance(mr, None)            # ONE event: plan -> book -> swap -> lend -> lendopen (the region waits for the room ask that follows)
        except Exception as exc:  # noqa: BLE001 -- named: the forward's own advance goes on from where this one stopped
            logger.warning("%s episode=%s SEAM BEGIN: the first event raised (%s: %s) -- the forward's advance goes on", MARK,
                           getattr(run, "episode", "?"), type(exc).__name__, str(exc)[:160])
            return False
        finally:
            try:
                ex._track(run)               # a refusal whose END could not go out yet
                _gain_activity(run)
            except Exception:  # noqa: BLE001
                pass
        ms = (time.monotonic() - t1) * 1e3
        ph = str(getattr(run, "phase", "") or "")
        if ph == "lendopen" and getattr(run, "host_open_due", None) is not None:
            S["lendopen"] = int(S["lendopen"]) + 1
            logger.info("%s episode=%s BEGUN IN THE SEAM of the request's pass (rest %s; the plan awaited %.0f ms, plan .. lend %.0f ms): the "
                        "attempt stands in lendopen -- the room is decided again at once (that ask carries the 5090's region), no pass of "
                        "today's path bridges to the LEND (#%d of %d asked; %s=0 = begun in a forward; formhp-pf2b-seambegin-1129)", MARK,
                        getattr(run, "episode", "?"), first_rem, waited, ms, int(S["lendopen"]), int(S["asked"]), SEAM_BEGIN_ENV)
            return True
        logger.info("%s episode=%s begun in the seam, phase %s after %.0f ms (%s) -- a forward of today's path bridges as before "
                    "(formhp-pf2b-seambegin-1129)", MARK, getattr(run, "episode", "?"), ph, ms,
                    str(getattr(run, "wait_note", "") or getattr(run, "reason", "") or "-")[:160])
        return False
    except Exception as exc:  # noqa: BLE001 -- the forward's own begin stands
        logger.warning("%s SEAM BEGIN failed (%s: %s) -- the attempt begins in a forward, as before", MARK, type(exc).__name__, str(exc)[:160])
        return False


def _ready_in_seam(decided: int, first_rem: Any, sched: Any) -> bool:
    """(124) -> True when the layer-bound attempt was brought to READY HERE, in the seam where the pass's rows are fixed.

    The episode's first stage pass was one block ((119)) because a pass may carry pieces only once "a stage pass of this episode ran" ((76)) --
    and that one block costs a whole load of the 5090's layers. Z1C39 (5932a00c78): "PFPAUSE pass=57 rows=49152 extend_ms=6161.8"
    for the forward of the 2048-row first stage pass = 3.2 s of preparation + 3.0 s for ONE block (35 GiB of experts over the bus for 2048 rows),
    then 9.8 s for the 49 152 rows behind it. What "a stage pass ran" stood for is that nothing can refuse the forward any more: the attempt is
    READY. The READY's last steps (LEND .. GO, ~3 s in which no pass runs anyway) are the same whether they run at the forward's start or here,
    one call earlier -- here the rows are not fixed yet.

    Only where the READY is certain to be due: the switch, several pieces a pass, the request alone, more than two blocks left, the boot has
    measured a block (the READY branch sizes by it), the attempt in ``lendopen`` with the household's grant of the host region IN HAND (or the
    region opening), once per attempt. Anything else, or an attempt that does not reach READY here: (119)'s one block, as before."""
    if not first_wide_on():
        return False
    ex = _EX.get("ex") if isinstance(globals().get("_EX"), dict) else None
    run = getattr(ex, "run", None) if ex is not None else None
    mr = _EX.get("mr")
    if (run is None or mr is None or getattr(run, "phase", "") != "lendopen" or not hasattr(getattr(run, "swap", None), "place")
            or getattr(run, "_seam_tried", False)):
        return False
    from flliper.srt import formhp_pf2b_auxpieces as _ap
    from flliper.srt import formhp_pf2b_book as _pb
    from flliper.srt import formhp_pf2b_hostroom as _hr

    plan = getattr(run, "plan", None)
    w = int(getattr(plan, "width", 0) or 0)
    cards = len({str(s_.card) for s_ in getattr(plan, "stages", ()) or () if int(s_.l1) > int(s_.l0)})
    # ``decided`` None = asked BEFORE the pass's width is decided ((124b): ready_before_room)
    if w <= 0 or (decided is not None and int(decided) <= w) or first_rem is None or int(first_rem) <= 2 * w or int(_hr.pass_pieces(cards)) <= 1:
        return False
    if _hr.measured() is None or not _ap.on() or _dual_capture_active() or not _sched_alone(sched):
        return False
    if getattr(run, "own", None) is None:
        if getattr(run, "host_open_due", None) is not None:
            if not _pb.extra_granted(int(getattr(run, "extra_gen", 0) or 0)):
                return False               # the grant is a later ask's: the READY is not due at this forward
        elif getattr(run, "region_fut", None) is None:
            return False
    run._seam_tried = True
    t0 = time.perf_counter()
    try:
        ok = bool(run.advance(mr, None))
    except Exception as exc:  # noqa: BLE001 -- named: the forward's own advance goes on from where this one stopped
        logger.warning("%s episode=%s READY in the seam raised (%s: %s) -- the forward's advance goes on", MARK, getattr(run, "episode", "?"),
                       type(exc).__name__, str(exc)[:160])
        return False
    ms = (time.perf_counter() - t0) * 1e3
    if not ok or getattr(run, "phase", "") != "ready":
        logger.info("%s episode=%s READY in the seam not reached (phase %s after %.0f ms) -- the forward's advance goes on, the first stage pass is "
                    "one block", MARK, getattr(run, "episode", "?"), getattr(run, "phase", "?"), ms)
        return False
    run._ready_in_seam = True
    logger.info("%s episode=%s READY IN THE SEAM after %.0f ms: the pass that follows is the episode's first stage pass and carries up to %d pieces "
                "(no one-block pass in front; %s=0 = the READY in the forward; formhp-pf2b-seamready-1124)", MARK, getattr(run, "episode", "?"), ms,
                int(_hr.pass_pieces(cards)), FIRST_WIDE_ENV)
    return True


#: formhp-pf2b-markend-1125 (229b): a stage pass of a READY layer-bound episode ENDS at the request's next second-track position (default on;
#: 0 = whole blocks whatever lies ahead, as before: the pass that holds such a position is refused to today's path and the episode ends)
MARK_END_ENV = "FLLIPER_FORMHP_PF2B_PASS_ENDS_AT_MARK"
#: rows a stage pass up to the mark must have at the request's TAIL (the rest within the scheduler's chunk) -- below it the tail goes today's
#: way as before ((138)): a pass of a few rows through five cards costs more than today's path takes for them
MARK_MIN_ROWS_ENV = "FLLIPER_FORMHP_PF2B_MARK_MIN_ROWS"
MARK_STATS: Dict[str, int] = {"ended_at_mark": 0, "tail_kept": 0}
#: formhp-pf2b-branchend-1201 (455): the request's BRANCH POINT (the page-aligned end of its cache match, ``req.mamba_branching_seqlen``) is a
#: second-track position too -- the one ``turn_anchor.static_marks`` cannot name, it comes from the match, not from the ids. Default on; 0 = the
#: static marks only, as before (a pass that holds the branch point is refused as a stage pass -- and aborted when it is wider than today's cap)
BRANCH_END_ENV = "FLLIPER_FORMHP_PF2B_PASS_ENDS_AT_BRANCH"
BRANCH_STATS: Dict[str, int] = {"seen": 0}


def mark_end_on() -> bool:
    return str(os.environ.get(MARK_END_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def branch_end_on() -> bool:
    return str(os.environ.get(BRANCH_END_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def branch_mark(req: Any, pre: int, n: int, page: int) -> Optional[int]:
    """formhp-pf2b-branchend-1201 (455): the request's branch point when it lies AHEAD of the coming pass's start and inside the request's rest
    (``pre < b < n``), page aligned -- else None. Reads the match the scheduler's last pass wrote on the request; never raises.

    METAL (Z1E83, 01.12., rid 0d8eb224..., the SAME 523 695-token prompt sent again after a 1-Mio. request had taken its KV
    off the card): "FORMHP-PF2B-RUNNER plan episode: verdict=stages ... prefix0=69120", "PDFLIP BRANCH-ANCHOR TRACK n=1 ... step=[69120,314880)
    at=73216 main=314880 state=slot", "FORMHP-PF2B-RUN episode=12 END reason=break: turn-anchor tracks (pdflip_turn_tracks) are not carried by a
    stage pass phase=ready went=0 passes=0", "WIDE-REFUSED rows=245760 cap=16384 requests=1 aborted" -- HTTP 503 after 19.9 s. The device match
    ended at 69120, the tree knew the path further (branch point 73216): the scheduler's extend-track setup hands that point to the fork-track
    machinery as a SECOND track of the step that holds it (``schedule_batch`` -> ``turn_anchor.BRANCH_POS_ATTR`` -> ``_note_branch_step``),
    the first wide pass held it, and a pass with a second track is no stage pass. Every known session that comes back with >= the episode's
    threshold of rows to compute and a match that ends before its path does (a displacement, a restart) took this road.

    THE RULE is (229b)'s: the pass ENDS at the position. Then the branch point is the step's END, the step's own track writes the state there
    (``turn_anchor.step_target`` plans no second track for a position that is the step end: "off_step"), and the passes behind it carry
    none. Upstream's other form (the branch point REPLACES the step's own track, ``d_branch_rides`` False) is served the same way: the
    position is the step end in both."""
    try:
        if not branch_end_on() or req is None:
            return None
        b = getattr(req, "mamba_branching_seqlen", None)
        if b is None:
            return None
        b, page = int(b), max(1, int(page))
        if not (int(pre) < b < int(n)) or b % page != 0:
            return None
        return b
    except Exception:  # noqa: BLE001 -- unreadable: the static marks alone, as before
        return None


def mark_min_rows() -> int:
    try:
        return max(1, int(float(os.environ.get(MARK_MIN_ROWS_ENV, "") or 256)))
    except ValueError:
        return 256


def _seam_request(sched: Any) -> Any:
    """The request the coming prefill pass carries first (formhp_scheduler_hooks.pass_shape_forecast's: the chunked request, else the first
    waiting one); None = unreadable."""
    try:
        cr = getattr(sched, "chunked_req", None)
        if cr is not None:
            return cr
        wq = list(getattr(sched, "waiting_queue", None) or ())
        return wq[0] if wq else None
    except Exception:  # noqa: BLE001
        return None


def next_mark_rows(first_rem: Any, sched: Any) -> Optional[int]:
    """formhp-pf2b-markend-1125 (229b): the rows from the coming pass's start to the request's NEXT second-track position (the turn anchor,
    the generation prompt's fork, the close fork, a sys-grid point, a head close: pdflip.turn_anchor.static_marks; since (455) the match's
    branch point as well: :func:`branch_mark`) -- None = none ahead inside the request's rest, the switch off, or unreadable.

    A stage pass carries no second track (``pass_refusal``: "turn-anchor tracks (pdflip_turn_tracks) are not carried by a stage pass"): the
    pass that held such a position ended the episode. For the generation prompt's fork that is every request's LAST pass -- the tail of
    192-1806 rows today's path ran behind every episode (Z1D31: "the request's tail (192 rows ...) goes today's way", "(384 rows ...)";
    206k: 1806). no: the pass ENDS at the position. Then the
    position is the pass end, the state that comes home is the snapshot (``carry_track_home``, with the PLE side states since (229a)),
    the scheduler's own track of that chunk makes the radix node there -- and what is left behind the fork (<= 79 tokens) is the
    request's last chunk on today's path, as before. Nothing new on the wire, nothing on the stage cards (a short last block is padded;
    the V100 stage sends no STATE_OUT for the padding since (226))."""
    try:
        if not mark_end_on() or first_rem is None or int(first_rem) <= 0:
            return None
        req = _seam_request(sched)
        ids = getattr(req, "origin_input_ids", None) if req is not None else None
        if ids is None:
            return None
        sa = getattr(sched, "server_args", None)
        if sa is None or not sa.enable_mamba_extra_buffer():
            return None
        from flliper.srt.pdflip import turn_anchor as _ta

        page = int(getattr(getattr(sched, "token_to_kv_pool_allocator", None), "page_size", 0) or getattr(sched, "page_size", 0) or 1)
        n = int(len(ids))
        pre = n - int(first_rem)
        if pre < 0:
            return None
        # (455) the branch point comes from the match, not from the turn token: it is asked for with or without the token (the Form B branch
        # track runs without it, turn_anchor.branch_armed)
        best = branch_mark(req, pre, n, page)
        if best is not None:
            BRANCH_STATS["seen"] += 1
        tok = _ta.armed(sa)
        if tok is not None:
            for m in _ta.static_marks(req, tok, page):
                if pre < int(m) < n:
                    if best is None or int(m) < best:
                        best = int(m)
                    break                                   # sorted: the first one ahead is the nearest static mark
        return None if best is None else int(best) - pre
    except Exception:  # noqa: BLE001 -- unknown: the seam of before
        return None


TAIL_END_ENV = "FLLIPER_FORMHP_PF2B_TAIL_END_FIRST"


def tail_end_first_on() -> bool:
    return str(os.environ.get(TAIL_END_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def end_before_room(first_rem: Any, sched: Any = None, cap: int = 0) -> bool:
    """formhp-pf2b-tailfirst-1124 (138): a READY layer-bound episode whose request has only its TAIL left ends HERE -- before that pass's
    width and room are decided (formhp_scheduler_hooks.chunk_fit_width asks this first). -> True = ended now.

    The tail (the rest within the scheduler's chunk) is never a stage pass: the request's last pass carries the turn anchor's tracks
    ((126c)), a pass short of it is today's by (126b). Until now the episode ended INSIDE that forward -- after the pass had been planned
    under the live episode: its width from today's fit, but its ROOM the episode's (formhp_chunk_fit: ``cause == "pf2b-episode"``:
    ``chunk_need = 0`` -- "the pending pass is the 5090's block"), and the room's hand-back that starts with a request's last chunk
    ("last-chunk") keeps nothing for a pass of today's path. Z1C48 (591e9b9178), the boot's first episode of several
    pieces: "PFGAP pass=83 rows=10560 ... chunked=0", "END reason=completed: 2 stage pass(es)" 2.1 s later, "ROOM-HANDBACK still open
    2130 ms after it started (why=last-chunk): transient=914 MiB", "CHUNK-ROOM host expert slots give 914 MiB (was 12549) for a 0-row
    chunk", then today's path with the 10 560 rows: "VRAMLEDGER OOM rank=0 ... tried 124 MiB with 81 MiB free ... open scopes={chunk
    room lent (held) 914, prefill chunk (FORMHP-CHUNK-FIT need) 1731}", "Scheduler hit an exception". Z1C47 ran the same sequence and
    lived: its END took a little under the hand-back's 2 s ("still open 6193 ms", the give BEHIND the pass).
    Ended here, the tail is planned as what it is: a pass of today's path -- today's width, today's room, today's hand-back.
    Only where the next pass is certain to be today's: the episode READY with a stage pass behind it, the request alone, its rest within
    the cap, no forced last stage pass ((126c)'s switch). ``FLLIPER_FORMHP_PF2B_TAIL_END_FIRST=0`` = the END inside the forward, as before."""
    try:
        if not tail_end_first_on() or first_rem is None or int(cap) <= 0 or int(first_rem) > int(cap) or int(first_rem) <= 0:
            return False
        ex = _EX.get("ex") if isinstance(globals().get("_EX"), dict) else None
        run = getattr(ex, "run", None) if ex is not None else None
        if (run is None or getattr(run, "phase", "") != "ready" or getattr(run, "lb_sender", None) is None or not getattr(run, "went", False)
                or not callable(getattr(ex, "end_for_today", None))):
            return False
        if not _sched_alone(sched) or _pass_pipeline()[1]:
            return False
        mk = next_mark_rows(first_rem, sched)
        if mk is not None and mark_min_rows() <= int(mk) < int(first_rem):
            # (229b) the rest holds a second-track position this far ahead: the pass up to it is a stage pass (formhp_pf2b_exec
            # .episode_pass_rows ends it there), the episode ends before the pass BEHIND it
            MARK_STATS["tail_kept"] += 1
            return False
        ex.end_for_today(run, f"the request's tail ({int(first_rem)} rows, within the scheduler's chunk of {int(cap)}) goes today's way: the episode "
                              "ends before that pass is planned -- its width, its room and the room's hand-back are today's "
                              "(formhp-pf2b-tailfirst-1124)")
        return True
    except Exception as exc:  # noqa: BLE001 -- named: the forward's own checkpoint ends the episode, as before
        logger.warning("%s the episode's end before the tail's planning raised (%s: %s) -- it ends inside the forward", MARK, type(exc).__name__,
                       str(exc)[:200])
        return False


_PREP_NOTE = {"n": 0}


def _prep_pass_note(small: int, decided: int, first_rem: Any) -> None:
    """(222b) one line per small pass (the first 6 of a boot in full, then every 16th)."""
    _PREP_NOTE["n"] += 1
    n = _PREP_NOTE["n"]
    if n <= 6 or n % 16 == 0:
        ex = _EX.get("ex") if isinstance(globals().get("_EX"), dict) else None
        run = getattr(ex, "run", None) if ex is not None else None
        logger.info("%s PREP PASS SMALL: today's pass takes %d rows instead of %d (rest %s; attempt %s) -- an episode is expected, the pass only bridges "
                    "the time to the LEND (#%d; %s=0 = the decided width; formhp-pf2b-preppass-1125)", MARK, int(small), int(decided), first_rem,
                    f"episode {getattr(run, 'episode', '?')} phase {getattr(run, 'phase', '?')}" if run is not None else "not begun (forced due)", n,
                    PREP_PASS_ROWS_ENV)


def ready_before_room(first_rem: Any, sched: Any = None) -> bool:
    """formhp-pf2b-seamready-1124 (124b): (124)'s READY, one step earlier -- BEFORE the pass's width and room are decided (the scheduler hook
    calls this first: formhp_scheduler_hooks.chunk_fit_width, right behind the pass's forecast).

    (124) brought the attempt to READY in the seam where the pass's ROWS are fixed -- behind ``fit.room``. The room of that forward was
    today's: priced for today's pass, not for the block of a stage pass that makes 16k-row calls. Z1C45 (939b7aa07b), the boot's
    first episode of several pieces: "HOSTROOM episode=2 ON width=2048 measured=2128 MiB at <= 2048 rows", "ROOM-LAYOUT at the READY: ...
    room=6144 MiB", "READY IN THE SEAM after 2438 ms", "PIPELINE pass=0 blocks=24 pieces=[8, 8, 8]" -- no "ASK sized" line before it -- and 5 s
    later "VRAMLEDGER OOM rank=0 ... tried 192 MiB with 41 MiB free ... open scopes={chunk room lent (held) 6144, kept pass pool 3632}", the
    episode aborted (and the put-back stood 3 min behind a stage card's thread). Z1C42 (c051bb8097), where the seam was reached only after an
    episode had measured 16k calls, lived on the edge and said so: "VRAMLEDGER UNBOOKED rank=0 ... delta=+3911 ... free_at_peak=71",
    "ASK sized 9380 MiB" only for the pass BEHIND the seam's.
    Brought to READY here, the forward's own room decision is the episode's (formhp_chunk_fit._pf2b_host_room: ``live_width`` > 0 -- the
    block's measured need, scaled to the calls' width where the measure is narrower), exactly as for every later pass of an episode.
    (124c) the hook asks TWICE: in front of the room decision (the grant of the 5090's region in hand from an earlier ask) and right behind
    it (the grant came with it) -- there the room is decided again at once when this says True. Never from the seam where the rows are fixed.
    -> True = READY now."""
    _prep_request_seen(first_rem, sched)   # (244) a new request starts its own small-pass budget BEFORE the room ask reads it
    try:   # (222b) noted in front of the room decision: the chunk fit's room ask ((222a) ``attempt_in_prep``) and the rows hook read it at this seam
        _EX["prep_seam"] = bool(_prep_expected(first_rem, sched))
    except Exception:  # noqa: BLE001
        pass
    try:
        return bool(_ready_in_seam(None, first_rem, sched))
    except Exception:  # noqa: BLE001 -- the forward's own advance goes on
        return False


def episode_pass_rows(decided: int, first_rem: Any, sched: Any = None, cap: int = 0) -> int:
    """(55) The scheduler hook's seam: the rows a pass TAKES -- in a READY, measured layer-bound episode whose request is alone up to the scheduler's cap in
    whole blocks (formhp_pf2b_hostroom.episode_pass_rows), else the decided width (in whole blocks inside an episode). (124b): never a READY
    from here -- the room of this forward is decided."""
    try:
        from flliper.srt import formhp_pf2b_hostroom as _hr

        if _hr.live_width() <= 0:
            _EX["seam_rem"] = None                   # (273b) no READY episode at this seam: a stage pass that begins inside the forward has no noted rest
            _alias_hold_in_seam()                    # (177d) before the forward of a READY that is due: nothing of that forward lives in the cells yet
            small = _first_pass_small(int(decided), first_rem, sched)
            if not small:
                small = _prep_pass_rows(int(decided), first_rem, sched)       # (222b) an episode is expected: today's pass only bridges
                if small:
                    _prep_pass_note(int(small), int(decided), first_rem)
            return int(small) if small else int(decided)
        pieces, rest_ok = _pass_pipeline()
        pieces = int(_hr.pieces_for_rest(int(pieces), first_rem))       # (178) a long request's passes carry more pieces
        try:
            _EX["seam_rem"] = int(first_rem)                             # (273) the rest the request had when this pass's rows were fixed
        except (TypeError, ValueError):
            _EX["seam_rem"] = None
        top = int(cap) if int(cap) > 0 else int(decided)
        alone = _sched_alone(sched)
        mk = next_mark_rows(first_rem, sched)
        if mk is not None and 0 < int(mk) < int(first_rem):
            # (229b) a second-track position lies ahead: for the stage passes the request's rest ENDS there -- the pass that reaches it takes
            # exactly the rows up to it (not the request's last chunk: no track cut inside it, nothing closes the episode in front of it)
            rows = int(_hr.episode_pass_rows(int(decided), int(mk), top, alone, pieces=pieces, rest_ok=True,
                                             wide_rows_max=(_wide_rows_max(_wide_want(pieces, int(mk), top, alone)) if pieces > 1 else None)))
            if rows >= int(mk):
                rows = int(mk)
                MARK_STATS["ended_at_mark"] += 1
                _mark_end_note(rows, first_rem)
        else:
            rows = int(_hr.episode_pass_rows(int(decided), first_rem, top, alone, pieces=pieces, rest_ok=rest_ok,
                                             wide_rows_max=(_wide_rows_max(_wide_want(pieces, first_rem, top, alone)) if pieces > 1 else None)))
        if rows > top:
            _EX["wide_rows"] = rows        # (86) the forward that follows is wider than today's path takes: on_forward never hands it there
        _wide_call_guard(rows)             # (182) the room of this forward is decided: does the card HAVE the bytes of a wide host call?
        return rows
    except Exception:  # noqa: BLE001 -- the decided width stands
        return int(decided)


def _mark_end_note(rows: int, first_rem: Any) -> None:
    """(229b) one line per pass that ends at a mark (the first 8 of a boot, then every 16th)."""
    n = int(MARK_STATS["ended_at_mark"])
    if n <= 8 or n % 16 == 0:
        ex = _EX.get("ex") if isinstance(globals().get("_EX"), dict) else None
        run = getattr(ex, "run", None) if ex is not None else None
        logger.info("%s episode=%s PASS ENDS AT THE MARK: this stage pass takes %d rows, up to the request's next second-track position (rest "
                    "%s; %d row(s) stay behind it) -- the state that comes home there is the snapshot, no track cut lies inside the pass "
                    "(#%d; %s=0 = whole blocks, the pass that holds the position goes today's way; formhp-pf2b-markend-1125)", MARK,
                    getattr(run, "episode", "?"), int(rows), first_rem, int(first_rem) - int(rows), n, MARK_END_ENV)


def _mark_aborted(fb: Any, msg: str, episode: int = 0) -> List[str]:
    """Every unfinished request of ``fb`` ends ABORTED with its radix insert off (``_abort_pass``'s marking, as a function: the wide refusal marks the same
    way). A request that carries an abort already is left as it is (no second mailbox entry). -> the rids marked now."""
    from http import HTTPStatus

    from flliper.srt.managers.schedule_batch import FINISH_ABORT

    rqs = getattr(fb, "reqs", None) or ()
    rids = []
    for rq in rqs:
        try:
            if callable(getattr(rq, "finished", None)) and rq.finished():
                continue
            if getattr(rq, "skip_radix_cache_insert", False) and getattr(rq, "to_finish", None) is not None:
                continue
            rq.skip_radix_cache_insert = True
            rq.to_finish = FINISH_ABORT(msg, HTTPStatus.SERVICE_UNAVAILABLE)
            rids.append(str(rq.rid))
        except Exception:  # noqa: BLE001 -- the abort of one request never breaks the pass boundary
            logger.warning("%s episode=%d: request abort raised", MARK, int(episode or 0), exc_info=True)
    if not rqs:
        # no request objects on this batch (a ForwardBatch built without a ScheduleBatch): the rids alone still reach the scheduler tick
        rids = [str(x) for x in (getattr(fb, "rids", None) or ())]
    if rids:
        with _ABORT_LOCK:
            _ABORT_MAILBOX.extend((r, msg) for r in rids)
    return rids


def _wide_cap(model_runner: Any) -> int:
    """The rows today's path takes in one forward: the scheduler's chunk (``chunked_prefill_size`` / ``max_prefill_tokens``); 0 = unknown."""
    sa = getattr(model_runner, "server_args", None)
    try:
        return max(int(getattr(sa, "chunked_prefill_size", 0) or 0), int(getattr(sa, "max_prefill_tokens", 0) or 0))
    except (TypeError, ValueError):
        return 0


def _over_wide(model_runner: Any, forward_batch: Any) -> int:
    """The rows of this extend forward when it is WIDER than today's path takes AND the episode's seam asked for a wide pass (``episode_pass_rows`` notes
    it); 0 otherwise -- a forward of today's path is never wider than the scheduler's chunk, the note is the belt."""
    if not int(_EX.get("wide_rows") or 0):
        return 0
    cap = _wide_cap(model_runner)
    if cap <= 0:
        return 0
    try:
        fm = getattr(forward_batch, "forward_mode", None)
        if fm is None or not fm.is_extend():
            return 0
        rows = int(forward_batch.input_ids.shape[0])
    except Exception:  # noqa: BLE001 -- unreadable: not wide
        return 0
    return rows if rows > cap else 0


def _dual_capture_active() -> bool:
    try:
        from flliper.srt.layers.logits_processor import _cross_dual_capture_active

        return bool(_cross_dual_capture_active())
    except Exception:  # noqa: BLE001 -- unknown: treated as active (the pieces path is the single capture's)
        return True


def _dflash_single_capture(mr: Any, fb: Any) -> bool:
    """This pass's capture layers go to ONE consumer through ``logits_output.hidden_states``: the model captures DFLASH layers, the batch wants the FULL
    capture, no cross-algorithm dual capture (speculative/dflash_worker_v2.py ``_target_context_hidden``)."""
    if not _aux_ids(mr) or not getattr(getattr(mr, "model", None), "capture_aux_hidden_states", False):
        return False
    chm = getattr(fb, "capture_hidden_mode", None)
    try:
        if chm is None or not chm.need_capture() or not chm.is_full():
            return False
    except Exception:  # noqa: BLE001
        return False
    return not _dual_capture_active()


def _compact_logits_ok(fb: Any) -> bool:
    """The logits processor prunes a plain extend to each request's LAST row (layers/logits_processor.py ``_get_pruned_states``: no input logprobs, no
    padded static layout, no multi-item scoring) -- then it can be given those rows alone."""
    try:
        return (int(getattr(fb, "padded_static_len", -1) if getattr(fb, "padded_static_len", -1) is not None else -1) < 0
                and getattr(fb, "multi_item_delimiter_indices", None) is None and not getattr(fb, "return_logprob", False))
    except Exception:  # noqa: BLE001
        return False


def _compact_logits(m: Any, fb: Any, last_rows: torch.Tensor) -> Any:
    """The model's logits processor over ``last_rows`` [requests, H] -- each request's last pass row, in request order -- instead of a [T, H] tensor that
    holds them at the requests' last indices and zeros elsewhere (Z1C02: 45 813 rows x 2560). The metadata is the forward batch's with one row a request,
    so ``last_index = cumsum(extend_seq_lens) - 1`` picks row i for request i: the same rows, the same logits."""
    from flliper.srt.layers.logits_processor import LogitsMetadata

    md = LogitsMetadata.from_forward_batch(fb)
    n = int(last_rows.shape[0])
    ref = fb.extend_seq_lens
    md = dataclasses.replace(md, extend_seq_lens=torch.ones(n, dtype=ref.dtype, device=ref.device), extend_seq_lens_cpu=[1] * n)
    return m.logits_processor(fb.input_ids, last_rows, m.lm_head, md, None)


def _aborted_output(mr: Any, fb: Any) -> Any:
    """The output of a wide forward whose requests were aborted (:meth:`HostPassExecutor._wide_refused`): logits of zero rows, no draft features."""
    if not _compact_logits_ok(fb):
        raise RuntimeError("the batch's layout is not a plain extend (padded / multi-item / logprob rows)")
    chm = getattr(fb, "capture_hidden_mode", None)
    need = bool(chm is not None and chm.need_capture())
    if need and not _dflash_single_capture(mr, fb):
        raise RuntimeError("a hidden-state capture other than DFLASH's single FULL capture is wanted")
    m = mr.model
    H = int(m.model.hidden_size)
    n = len(fb.extend_seq_lens_cpu)
    out = _compact_logits(m, fb, torch.zeros(n, H, dtype=_dtype(mr), device=fb.input_ids.device))
    if need:
        from flliper.srt import formhp_pf2b_auxpieces as _ap

        out.hidden_states = _ap.AuxPieces(_aux_ids(mr), H, _dtype(mr), fb.input_ids.device, [])
    return out


def _aux_pieces_for(pr: "_PassRunner", pieces: Sequence[Sequence[Any]]) -> Any:
    """The pass's :class:`formhp_pf2b_auxpieces.AuxPieces` (None: not a DFLASH single capture, the switch off, a layout the compact logits cannot take --
    the form of before). Parked in the episode's system-RAM buffer unless that cannot be had."""
    from flliper.srt import formhp_pf2b_auxpieces as _ap

    if not _ap.on() or not _dflash_single_capture(pr.mr, pr.fb) or not _compact_logits_ok(pr.fb):
        return None
    ids = _aux_ids(pr.mr)
    H = int(pr.mr.model.model.hidden_size)
    dtype, dev = _dtype(pr.mr), pr.fb.input_ids.device
    desc = []
    for piece in pieces:
        d = []
        for blk in piece:
            home = pr._rows_of(blk)
            d.append((int(blk.seq), int(home.numel()), home))
        desc.append(d)
    # formhp-pf2b-auxtail-1129 (344): only the end of each request of the pass is kept for the draft worker (formhp_pf2b_auxpieces.tail_rows)
    keep = None
    try:
        keep = _ap.tail_keep(desc, list(getattr(pr.fb, "extend_seq_lens_cpu", None) or []), _ap.tail_rows())
    except Exception:  # noqa: BLE001 -- unknown rows: every block, as before
        keep = None
    rows = sum(n for d in desc for _s, n, _h in d if keep is None or int(_s) in keep)
    host = park = None
    if _ap.park_on():
        park = _ap.park_of(pr.run)                      # (142) the process's kept buffer (default), else the episode's
        host = park.ensure(len(ids), max(1, rows), H, dtype, dev)
    pr.run._aux_row = (int(_ap.row_bytes(len(ids), H, dtype)), dev, host is not None)
    pr.run._aux_shape = _EX["aux_shape"] = (len(ids), H, dtype, dev)
    return _ap.AuxPieces(ids, H, dtype, dev, desc, host=host, park=park if host is not None else None, keep=keep)


def _note_aux_row(pr: "_PassRunner") -> None:
    """What ONE pass row's DFLASH captures take, noted at every stage pass (the seam's width limit reads it before the episode's first wide pass)."""
    try:
        if getattr(pr.run, "_aux_row", None) is None and _dflash_single_capture(pr.mr, pr.fb):
            from flliper.srt import formhp_pf2b_auxpieces as _ap

            pr.run._aux_row = (int(_ap.row_bytes(len(_aux_ids(pr.mr)), int(pr.mr.model.model.hidden_size), _dtype(pr.mr))), pr.fb.input_ids.device,
                               bool(_ap.park_on()))
            pr.run._aux_shape = _EX["aux_shape"] = (len(_aux_ids(pr.mr)), int(pr.mr.model.model.hidden_size), _dtype(pr.mr), pr.fb.input_ids.device)
            if _ap.park_on() and _ap.park_keep_on() and _ap.park_keep_rows() > 0:      # (142b) only with a set width: by default it grows with the asks
                # formhp-pf2b-parkkeep-1124 (142): the boot's FIRST stage pass makes the kept parking buffer -- page-locked memory is asked of the
                # driver once, while the boot still has it, for the widest pass a GO carries
                n_l, hid, dt, dev_ = pr.run._aux_shape
                _ap.park_of(pr.run).ensure(int(n_l), 1, int(hid), dt, dev_)
    except Exception:  # noqa: BLE001 -- an estimate's input: unknown stays unknown
        pass


def _card_free_bytes(dev: Any) -> int:
    """The driver's free bytes of ``dev`` (a seam for the tests)."""
    return int(torch.cuda.mem_get_info(dev)[0])


#: what stays free on the 5090 beside a wide pass's captures (the plan line of the card) -- only used when the captures are NOT parked
WIDE_KEEP_MIB = 1024


def _wide_want(pieces: int, first_rem: Any, top: int, alone: bool) -> int:
    """The rows the seam's pass of several pieces would carry at most (formhp_pf2b_hostroom.episode_pass_rows' own bound); 0 = no wide pass here."""
    try:
        from flliper.srt import formhp_pf2b_hostroom as _hr

        rem, pz, w = int(first_rem), int(_hr.piece_rows()), int(_hr.live_width())
        if not alone or int(pieces) <= 1 or pz <= 0 or w <= 0 or rem <= int(top):
            return 0
        return max(0, min(int(pieces) * pz, int(_hr.go_blocks_max()) * w, rem))
    except Exception:  # noqa: BLE001 -- unknown: the pass asks for its buffer itself, as before
        return 0


def _wide_rows_max(want_rows: int = 0) -> Optional[int]:
    """The rows a pass of several pieces may carry by what its END needs on the card; None = no limit from here.

    Parked (the default): the captures wait in system RAM, the pass's end holds ONE piece's features on the card like a pass within the scheduler's chunk --
    no limit. NOT parked (the switch off, or the buffer could not be had at the episode's last wide pass): every row keeps its captures on the card until
    the draft worker took its piece -- ``row_bytes`` (25.6 KB) a row beside one piece's assembly and the card's plan line; the pass takes only the rows
    the card has free for that NOW. Unknown (no wide pass of this episode ran yet): the first one is asked with what the last episode measured, else one
    piece more than the cap is not taken (0 = the scheduler's cap)."""
    try:
        from flliper.srt import formhp_pf2b_auxpieces as _ap
        from flliper.srt import formhp_pf2b_hostroom as _hr

        ex = _EX.get("ex")
        run = getattr(ex, "run", None) if ex is not None else None
        info = getattr(run, "_aux_row", None) or _EX.get("aux_row")
        if info is not None:
            _EX["aux_row"] = info
        shape = getattr(run, "_aux_shape", None) or _EX.get("aux_shape")
        if _ap.park_on() and run is not None and int(want_rows) > 0 and shape is not None:
            # formhp-pf2b-parkfirst-1124 (140b): the parking buffer is taken HERE, before the width is decided -- "parked" was the SWITCH's
            # word, the buffer itself was asked for inside the pass, when its rows were fixed. Z1C52 (6ead2502fb), a request of
            # 124 801 tokens at five pieces: "PFGAP pass=76 rows=81920", "AUXPIECES no parking buffer of 2000 MiB in system RAM
            # (AcceleratorError: CUDA error: out of memory" (the PIN failed), the captures of 81 920 rows stayed on the 5090 -- 2000 MiB no
            # one had booked -- and 4 s later "VRAMLEDGER OOM rank=0 ... tried 192 MiB with 137 MiB free"; the abort stood 90 s behind the
            # last stage card and the server was gone. A pass is only as wide as its captures have a place: the buffer in hand = no limit
            # from here; not to be had = the rows the card has free for them now (below), never an unbooked load of the pass's width.
            n_l, hid, dt, dev_ = shape
            park = _ap.park_of(run)                     # (142) the process's kept buffer (default), else the episode's
            _t344 = int(_ap.tail_rows())                # (344) a wide pass (one request: ``alone``) parks its end only -- the tail + the block the cut falls into
            _ask = min(int(want_rows), _t344 + max(0, int(_hr.live_width()))) if _t344 > 0 else int(want_rows)
            if park.ensure(int(n_l), int(_ask), int(hid), dt, dev_) is not None:
                run._aux_row = _EX["aux_row"] = (int(_ap.row_bytes(int(n_l), int(hid), dt)), dev_, True)
                return None
            info = run._aux_row = _EX["aux_row"] = (int(_ap.row_bytes(int(n_l), int(hid), dt)), dev_, False)
            logger.warning("%s episode=%s: no parking buffer for a pass of %d rows (%s) -- the pass takes only the rows whose captures the card "
                           "has free now (formhp-pf2b-parkfirst-1124)", MARK, getattr(run, "episode", "?"), int(want_rows), park.why)
        if _ap.park_on() and (info is None or info[2]):
            return None
        if info is None:
            return 0
        rb, dev, _parked = info
        free = _card_free_bytes(dev)
        pz = int(_hr.piece_rows()) or 16384
        return max(0, (free - (WIDE_KEEP_MIB << 20) - pz * rb) // max(1, rb))
    except Exception:  # noqa: BLE001 -- unknown: the scheduler's cap
        return 0


TEST_ABORT_ENV = "FLLIPER_FORMHP_PF2B_TEST_ABORT_PIECE"
_TEST_ABORT_DONE: Dict[int, bool] = {}


class TestAbort(RuntimeError):
    pass


def _test_abort_due(run: Any, piece: int) -> None:
    """formhp-pf2b-testabort-1124 (133), a TEST switch, default off (no value): ``FLLIPER_FORMHP_PF2B_TEST_ABORT_PIECE=k`` raises inside a pass of
    several pieces right before the 5090 computes piece ``k`` (0 = before the first) -- ONCE per episode. The executor's own abort path runs
    (``_abort_pass``: END to the cards, the put-back, the request ends with the abort's answer).

    Why: the abort inside a pass is the path that hung the server -- Z1C36 (42 s), Z1C45 (3 min: "PASS-ABORT card=3080a ...
    stage_threads_alive=1" and no STOP, "BACK(episode end) of card 1 incomplete: done 0 of 5283") -- and it could only be met by accident (an OOM
    of the 5090). A client that hangs up does not make one: the request is aborted BEHIND the running forward. With this switch (the measuring
    script sets it for one request) the path is run on purpose, with the thread dumps taken beside it."""
    raw = str(os.environ.get(TEST_ABORT_ENV, "") or "").strip()
    if not raw:
        return
    try:
        k = int(raw)
    except ValueError:
        return
    ep = int(getattr(run, "episode", 0) or 0)
    if int(piece) != k or _TEST_ABORT_DONE.get(ep):
        return
    _TEST_ABORT_DONE.clear()
    _TEST_ABORT_DONE[ep] = True
    logger.warning("%s episode=%d TEST ABORT before piece %d of this pass (%s=%s; formhp-pf2b-testabort-1124)", MARK, ep, k, TEST_ABORT_ENV, raw)
    raise TestAbort(f"test abort before piece {k} of episode {ep} ({TEST_ABORT_ENV})")


LAST_PASS_STAGE_ENV = "FLLIPER_FORMHP_PF2B_LAST_PASS_STAGE"


def last_pass_stage_on() -> bool:
    """(126c) 1 = a FORCED test episode of ONE piece may take the request's rest as its last stage pass (the form before; only for a request that
    carries no turn anchor -- with one, that pass falls to today's path wider than it was priced: Z1C41, Z1C44). Default 0: a request's rest
    goes today's way at today's decided width, whatever the episode."""
    return str(os.environ.get(LAST_PASS_STAGE_ENV, "0") or "0").strip().lower() in ("1", "true", "yes", "on")


def _pass_pipeline() -> Tuple[int, bool]:
    """formhp-pf2b-pipeline-1123 (76) -> (the pieces the next pass of the READY episode may carry, may it take the request's rest beyond the scheduler's cap).

    More than one piece only once a stage pass of THIS episode ran (``went``): everything that can refuse a forward to today's path was decided for that
    pass with the same request (the batch's shape, the aux layers, the booked prefix, the cards' answers) -- a forward wider than the cap must never be
    handed to today's path, which is priced for the cap. The rest beyond the cap: only the forced test episode with the track skip (its last pass is a
    stage pass; a natural episode's last pass, whose track cut lies inside it, is refused by name to today's path)."""
    try:
        from flliper.srt import formhp_pf2b_hostroom as _hr

        ex = _EX.get("ex") if isinstance(globals().get("_EX"), dict) else None
        run = getattr(ex, "run", None) if ex is not None else None
        if (run is None or getattr(run, "phase", "") != "ready" or getattr(run, "lb_sender", None) is None
                or not (getattr(run, "went", False) or getattr(run, "_ready_in_seam", False))):
            return 1, False
        cards = len({str(c) for c, _a, _b in run.order.plan_segments()})
        n = int(_hr.pass_pieces(cards))
        if n > 1:
            # (86) a pass of several pieces hands its DFLASH features piece by piece (formhp_pf2b_auxpieces) -- without that hand-over (the switch off,
            # the cross-algorithm dual capture) a pass stays within the scheduler's chunk: its END and the draft's window pool are sized for that
            from flliper.srt import formhp_pf2b_auxpieces as _ap

            if not _ap.on() or _dual_capture_active():
                n = 1
        if n > 1:
            # (90) a pass of SEVERAL pieces never takes the request's rest: Z1C11 (58608b366a), PASS_PIECES=cards -- the hook widened the
            # request's LAST chunk to 28 864 rows ("PFGAP pass=124 rows=28864 ... chunked=0"), the episode was closed at that last chunk ("END
            # reason=completed: 1 stage pass(es)") and the forward was no stage pass: "WIDE-REFUSED rows=28864 cap=16384 requests=1 aborted" (the guard
            # of d619e5fcba held, the server stayed up, the answer was the abort's). A wide pass ends on a whole block; the rest is the last pass.
            return n, False
        # formhp-pf2b-lastpass-1124 (126c): the rest ONLY on the explicit switch. The forced test episode's track skip covers the extra_buffer track
        # snapshots -- NOT the turn anchor's tracks: the pass that reaches the generation prompt's fork carries ``pdflip_turn_tracks``
        # ("GEN-FORK-ANCHOR TRACK ... extra extend track at the generation prompt's fork"), ``stage_pass_refusal`` names it, the episode ends and
        # TODAY'S path runs the batch -- priced for today's decided width. Z1C44 (2d18ef3baa), the boot's first request, one piece:
        # "CHUNK-FIT rows=2368 cap=16384 need=949 MiB", this seam made it "PFGAP pass=43 rows=12096 ... chunked=0", "END reason=break: turn-anchor
        # tracks (pdflip_turn_tracks) are not carried by a stage pass", "VRAMLEDGER OOM rank=0 ... tried 12 MiB with 3 MiB free ... open
        # scopes={chunk room lent (held) 8016, prefill chunk (FORMHP-CHUNK-FIT need) 949}", "Scheduler hit an exception". The same end in Z1C41
        # (d1ab2e54c3) ("rows=13632" at "CHUNK-FIT rows=4032"); Z1C42's first request lived because today's fit happened to cover it.
        # (126) / (126b) closed the seam for ``rest_ok`` False only -- and every forced episode of one piece came here with True.
        return n, bool(last_pass_stage_on() and track_skip_on() and getattr(getattr(run, "ep", None), "forced", None))
    except Exception:  # noqa: BLE001 -- unknown: one piece, the cap
        return 1, False


#: formhp-pf2b-bulkkeep-1125 (224): the V100 stage cards' dense weights stay on the card between episodes (default on; 0 = sent at every episode, as before)
BULK_KEEP_ENV = "FLLIPER_FORMHP_PF2B_BULK_KEEP"
#: rank -> (l0, l1, payload bytes) of the bulk payload that card holds: written when a stage pass of an episode RAN (the weights had landed whole before
#: its first block), emptied by every refusal / abort of an attempt (the next episode sends everything again)
_BULK_HELD: Dict[int, Tuple[int, int, int]] = {}
BULK_KEEP_STATS: Dict[str, int] = {"kept": 0, "sent": 0, "cleared": 0}


def bulk_keep_on() -> bool:
    return str(os.environ.get(BULK_KEEP_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _bulk_job_key(job: Any) -> Tuple[int, Tuple[int, int, int]]:
    """(rank, (l0, l1, payload bytes)) of one V100 weight job -- the seat computes the same key from its stage spec (BootStage.bulk_key_of)."""
    ly = tuple(getattr(job, "layers", (0, 0)))
    return int(OR.RANKS[str(job.card)]), (int(ly[0]), int(ly[1]), int(getattr(job, "payload_bytes", 0) or 0))


def bulk_keep_split(jobs: Sequence[Any]) -> Tuple[List[Any], List[Any]]:
    """(224) -> (the weight jobs that are SENT, the jobs whose payload stands on its card). Z1D27 / Z1D30, every episode: "PF2B-V100W card=v100a ...
    bytes=465855744 chunks=28", "card=v100b ... bytes=155285248", "v100w 91-93" ms and "BULK LANDED rank=3 ... in 187-272 ms" behind the seats' ARM
    answer -- the same 592 MiB again; the V100's stage layers are fixed for the boot. The seat checks the claim (``keep_bulk``) and refuses the ARM by
    name when its buffer holds something else; that refusal empties the host's book."""
    if not bulk_keep_on():
        return list(jobs), []
    send, kept = [], []
    for j in jobs:
        try:
            r, key = _bulk_job_key(j)
            (kept if key[2] > 0 and _BULK_HELD.get(r) == key else send).append(j)
        except Exception:  # noqa: BLE001 -- unreadable: sent
            send.append(j)
    return send, kept


def bulk_keep_note_ran(jobs: Sequence[Any]) -> None:
    """(224) a stage pass of the episode came home whole: every V100 stage card of it holds its payload now."""
    for j in jobs or ():
        try:
            r, key = _bulk_job_key(j)
            if key[2] > 0:
                _BULK_HELD[r] = key
        except Exception:  # noqa: BLE001
            pass


def bulk_keep_clear(why: str = "") -> None:
    """(224) an attempt was refused / aborted: nothing is assumed to stand any more."""
    if _BULK_HELD:
        BULK_KEEP_STATS["cleared"] += 1
        logger.info("%s BULK keep: the book of kept V100 weights is emptied (%s) -- the next episode sends every payload again", MARK, str(why)[:160])
        _BULK_HELD.clear()


def _room_keep_note(ran: bool) -> None:
    """formhp-pf2b-roomkeep-1125 (219): tell formhp_pf2b_hostroom that a stage pass of the READY episode starts / came home whole. Never raises."""
    try:
        from flliper.srt import formhp_pf2b_hostroom as _hr

        (_hr.note_pass_ran if ran else _hr.note_pass_begin)()
    except Exception:  # noqa: BLE001 -- unknown: the next pass asks its whole need, as before
        pass


def _ho_clock_on() -> bool:
    return str(os.environ.get("FLLIPER_FORMHP_PF2B_STAGE_DEVCLOCK", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _ho_clock_mark(run: Any, row: Optional[List[Any]] = None, _what: str = "") -> Optional[List[Any]]:
    """formhp-pf2b-hoclock-1125 (215): one timing event on the CURRENT stream (the episode's hand-over stream inside ``beside``); ``row``
    None = a block's first mark. Three a block: the stream reaches its put / the put is through / what was collected behind it is home.
    Read at the episode's end (:func:`handover_clock_line`); nothing waits. Under the switch of the stage cards' clocks ((205))."""
    if not _ho_clock_on() or not torch.cuda.is_available():
        return None
    try:
        ev = torch.cuda.Event(enable_timing=True)
        ev.record(torch.cuda.current_stream())
    except Exception:  # noqa: BLE001 -- an instrument
        return None
    if row is None:
        rows = getattr(run, "_ho_clock", None)
        if rows is None:
            rows = run._ho_clock = []
        row = [ev]
        rows.append(row)
    else:
        row.append(ev)
    return row


def handover_clock_line(run: Any) -> Optional[str]:
    """(215) The 5090's hand-over stream a block, over every block of the episode's pieced passes -- its put to the first stage card and
    the collect it runs behind that put, and the stream's time between two blocks (the piece's compute it waits for, or nothing).

    Z1D18 (ad888d12fe), five cards, the chain's depth of (213) in force: 'BLOCK-CLOCK rank=4 episode=3 ... waited for the arrival 139.5 |
    ... | sent 136.3 = 299.1' -- the first stage card still waits 140 ms a block for the 5090 while the 5090's own block is 234 ms
    ('layer by layer ... ms=12409' for 53). What the hand-over stream spends is said by no line: 'through_ms' is a piece's whole way.
    None without marks."""
    rows = [r for r in (getattr(run, "_ho_clock", None) or ()) if len(r) == 3]
    put = col = gap = 0.0
    n = g = 0
    prev = None
    try:
        for r in rows:
            if not all(e.query() for e in r):
                prev = None
                continue
            put += r[0].elapsed_time(r[1])
            col += r[1].elapsed_time(r[2])
            if prev is not None:
                gap += prev[2].elapsed_time(r[0])
                g += 1
            prev = r
            n += 1
    except Exception as exc:  # noqa: BLE001 -- an instrument
        return f"{MARK} HANDOVER-CLOCK episode={int(getattr(run, 'episode', -1) or -1)}: not read ({type(exc).__name__}: {str(exc)[:120]})"
    if n == 0:
        return None
    try:    # (469) the measured pace for the next cut: the whole period a block and the stream's wait for the 5090's own compute
        from flliper.srt import formhp_pf2b_lbswap as _lbs469

        _lbs469.note_pace((put + col) / n + gap / max(1, g), gap / max(1, g), n, int(getattr(run, "episode", -1) or -1))
    except Exception:  # noqa: BLE001 -- an instrument's figure
        pass
    return (f"{MARK} HANDOVER-CLOCK episode={int(getattr(run, 'episode', -1) or -1)} blocks={n}: the 5090's hand-over stream a block ms -- its put "
            f"to the first stage card {put / n:.1f} (credit wait + payload + arrive word) | the collect behind it {col / n:.1f} | until the next "
            f"block's put {gap / max(1, g):.1f} (the piece's compute it waits for) = {(put + col) / n + gap / max(1, g):.1f} "
            f"(sums ms: put {put:.0f} collect {col:.0f} between {gap:.0f}; formhp-pf2b-hoclock-1125)")


def handover_marks_line(run: Any) -> str:
    """(78) The hand-over instrument of an episode's passes of several pieces, one text: per hand-over the time from "the 5090 finished the piece" to "its
    hand-over was through on the card" (``through_ms``: the stage cards' answer time -- with the hand-over beside the compute this runs WHILE the 5090
    computes the next piece) and the host thread's time inside the hand-over (``host_ms``: 0 when nothing of it waits on the thread). '-' without marks."""
    marks = list(getattr(run, "_ho_marks", None) or ())
    if not marks:
        return "-"
    through, host, open_ = [], [], 0
    for ev_c, ev_h, h in marks:
        host.append(float(h))
        try:
            if ev_c is not None and ev_h.query() and ev_c.query():
                through.append(float(ev_c.elapsed_time(ev_h)))
            else:
                open_ += 1
        except Exception:  # noqa: BLE001 -- an instrument
            open_ += 1
    return (f"hand-overs={len(marks)} through_ms sum={sum(through):.0f} max={max(through) if through else 0:.0f} host_ms sum={sum(host):.0f} "
            f"max={max(host) if host else 0:.0f} unread={open_}{piece_start_text(run)}")


def _prove_queues(dev: Any) -> None:
    """formhp-pf2b-queues-1128 (319): before a stage pass queues anything, the device's wait streams are proven beside the CURRENT (compute)
    stream -- once per device and compute stream (formhp_devorder.pf2b_prove_wait_streams). Never raises."""
    try:
        if getattr(dev, "type", None) != "cuda":
            return
        from flliper.srt import formhp_devorder as _DO

        _DO.pf2b_prove_wait_streams(dev, torch.cuda.current_stream(dev), log=logger.info)
    except Exception as exc:  # noqa: BLE001 -- unmeasured streams serve, as before
        logger.info("%s PF2B-QUEUES not proven (%s: %s): the streams that wait are unmeasured driver streams", MARK, type(exc).__name__, str(exc)[:160])


def _chain_stream(dev: Any, name: str) -> Any:
    """(319) The stream of the receiver chain ``name``: the link's ONE wait stream of the process (proven beside the compute stream) when it
    is idle; None = a fresh driver stream as before (no card, the switch off, the link's stream still carries a wait of an episode
    that ended badly -- nothing new is queued behind that)."""
    try:
        if dev is None or getattr(dev, "type", None) != "cuda":
            return None
        from flliper.srt import formhp_devorder as _DO

        if not _DO.queue_probe_on() or not _DO.queue_proven(dev):
            return None                        # never proven HERE: a chain is built inside a hand-over, the current stream is not the compute stream
        s = _DO.pf2b_wait_stream(dev, "chain:" + str(name))
        if not s.query():
            if not _EX.get("chain_busy_said"):
                _EX["chain_busy_said"] = True
                logger.info("%s the wait stream of chain '%s' still carries work of an episode before: a fresh driver stream serves this chain "
                            "(formhp-pf2b-queues-1128)", MARK, name)
            return None
        return s
    except Exception:  # noqa: BLE001 -- the stream of before
        return None


def _piece_start_mark(run: Any) -> None:
    """formhp-pf2b-specahead-1128 (317): one timing event on the compute stream where a piece's first op is issued, kept with the event
    behind the piece before ((78)'s). Between the two the thread queues that piece's hand-over -- on its OWN stream: the compute stream
    passes from one event to the next at once. What it needs instead is what stood in it (:func:`piece_start_text`). Nothing waits."""
    prev = getattr(run, "_ho_last_c", None)
    if prev is None or not torch.cuda.is_available():
        return
    try:
        cur = torch.cuda.current_stream()
        t_prev = getattr(run, "_ho_last_c_t", None)
        # formhp-pf2b-startwitness-1128 (326): WHO is late -- the thread (it reaches this line late), the compute stream alone (something
        # it waits for) or the card as a whole (an event on a stream nothing else uses is late too). Z1D86 (b18a329a01): the
        # start coincided with the piece's LAST put in 18 of 18 pieces and in three orders of the hand-over (collect 3 / 4 / 1 behind:
        # 'start 1049 | puts through at 2 41 45 166 312 656 852 1049', 'start 2235 | puts ... 2019 2235'), while py-spy over the same
        # episode saw the thread in the hand-over for 0.4 of 23.9 s ('host_ms sum=429') -- it stood in the NEXT piece's layer loads.
        t_sync = None
        if piece_start_sync_on() and t_prev is not None:
            cur.synchronize()                                   # an instrument (default off): the host's clock when the stream is EMPTY
            t_sync = (time.perf_counter() - float(t_prev)) * 1e3
        ev = torch.cuda.Event(enable_timing=True)
        ev.record(cur)
        t_thr = (time.perf_counter() - float(t_prev)) * 1e3 if t_prev is not None else None
        evw = None
        try:
            from flliper.srt import formhp_devorder as _DO

            ws = _DO.pf2b_stream(torch.device("cuda", torch.cuda.current_device()), "pf2b-witness")
            if ws is not None and int(ws.cuda_stream) != int(cur.cuda_stream):
                evw = torch.cuda.Event(enable_timing=True)
                evw.record(ws)
        except Exception:  # noqa: BLE001 -- an instrument
            evw = None
        gaps = getattr(run, "_ho_gaps", None)
        if gaps is None:
            gaps = run._ho_gaps = []
        if len(gaps) < 4096:
            gaps.append((prev, ev, getattr(run, "_ho_last_rows", None), t_thr, evw, t_sync))
    except Exception:  # noqa: BLE001 -- an instrument
        pass


#: formhp-pf2b-startwitness-1128 (326), an instrument, default OFF (the thread waits for the card once a piece): at a piece's start the
#: compute stream is drained and the host's clock read. Read per piece (the runtime switch file: an A/B in one boot).
PIECE_START_SYNC_ENV = "FLLIPER_FORMHP_PF2B_PIECE_START_SYNC"


def piece_start_sync_on() -> bool:
    return str(os.environ.get(PIECE_START_SYNC_ENV, "0") or "0").strip().lower() in ("1", "true", "yes", "on")


def _start_witness_text(a: Any, gap: Sequence[Any]) -> str:
    """(326) ' (the thread issued it at .. ms; an event on a stream of its own, recorded at the same call, passed at ..[; the compute
    stream was empty at ..])' -- thread ~ start: the THREAD came late; thread small, own stream small, start large: the COMPUTE STREAM
    waits for something; own stream ~ start: the card held back what was issued behind the hand-over, whatever its stream. '' without."""
    try:
        t_thr = gap[3] if len(gap) > 3 else None
        evw = gap[4] if len(gap) > 4 else None
        t_sync = gap[5] if len(gap) > 5 else None
        if t_thr is None and evw is None:
            return ""
        w = f"{float(a.elapsed_time(evw)):.0f}" if (evw is not None and evw.query()) else "-"
        return (f" (the thread issued it at {float(t_thr):.0f}; an event on a stream of its own, recorded at the same call, passed at {w}"
                + (f"; the compute stream was empty at {float(t_sync):.0f} on the host's clock" if t_sync is not None else "") + ")")
    except Exception:  # noqa: BLE001 -- an instrument
        return ""


def piece_start_text(run: Any) -> str:
    """(317) ' | compute stream between two pieces: n=.. ms sum=.. max=.. | id reads=.. (ahead ..) thread ms sum=.. max=..' -- the first:
    the card's time from "the piece's last op is through" to "the next piece's first op may run" (~0 when the hand-over stands beside the
    compute; a hand-over's length when it stands IN the compute stream); the second: the thread's time in the card's id reads. '' without."""
    try:
        g = []
        for gap in list(getattr(run, "_ho_gaps", None) or ()):
            a, b = gap[0], gap[1]
            try:
                if a.query() and b.query():
                    g.append(float(a.elapsed_time(b)))
            except Exception:  # noqa: BLE001
                pass
        c = getattr(run, "clock", None)
        c = c if isinstance(c, dict) else {}
        if not g and not int(c.get("idread_n", 0)):
            return ""
        return (f" | compute stream between two pieces: n={len(g)} ms sum={sum(g):.0f} max={max(g) if g else 0:.0f} | id reads="
                f"{int(c.get('idread_n', 0))} (ahead {int(c.get('idread_ahead', 0))}) thread ms sum={float(c.get('idread_ms', 0.0)):.0f} "
                f"max={float(c.get('idread_max', 0.0)):.0f}{piece_start_trace(run)}{host_wait_modes_text(run)}{wait_streams_text(run)}")
    except Exception:  # noqa: BLE001 -- an instrument
        return ""


def piece_start_trace(run: Any, n: int = 2) -> str:
    """formhp-pf2b-starttrace-1128 (322): for the last ``n`` hand-overs that a piece followed -- WHEN, in ms after "the piece's last op is
    through", the next piece's first op could run, beside when each block's put and each collect of that hand-over was through on the
    hand-over stream. The op the start coincides with is the one the compute stream stood behind. '' without the clocks.

    Z1D85 (9af378e257), chain g25u, 28.11. with (319) in the image: 'PF2B-QUEUES ... 16 driver stream(s) tried ... 16 stand
    beside it, 0 SHARE its hardware queue' -- and unchanged 'compute stream between two pieces: n=7 ms sum=8002 max=1377', 'HANDOVER-CLOCK
    ... until the next block's put 189.4'. Three explanations are out (one stream (317), the card read (317), a shared hardware queue as
    a spin kernel parks it (319)); which step of the hand-over the stand ends with, no line said."""
    try:
        rows = list(getattr(run, "_ho_clock", None) or ())
        out = []
        for gap in reversed(list(getattr(run, "_ho_gaps", None) or ())):      # the last ``n`` that can be read
            if len(out) >= int(n):
                break
            if len(gap) < 3 or not gap[2]:
                continue
            a, b, (i0, i1) = gap[0], gap[1], gap[2]
            if not (a.query() and b.query()):
                continue
            puts, cols = [], []
            for r in rows[int(i0): int(i1)]:
                if len(r) == 3 and r[1].query() and r[2].query():
                    puts.append(float(a.elapsed_time(r[1])))
                    cols.append(float(a.elapsed_time(r[2])))
            if puts:
                out.append(f"start {float(a.elapsed_time(b)):.0f}{_start_witness_text(a, gap)} | puts through at "
                           f"{' '.join(f'{x:.0f}' for x in puts)} | collects through at {' '.join(f'{x:.0f}' for x in cols)}")
        out.reverse()
        return (" | the last piece start(s) against their hand-over, ms after the piece: " + " ;; ".join(out)) if out else ""
    except Exception:  # noqa: BLE001 -- an instrument
        return ""


#: formhp-pf2b-hostwaitmode-1128 (322): how the 5090's links wait for another card -- "auto" (the driver's stream wait where it is usable,
#: else the spin kernel: as before), "memop", "kernel". Read per episode (the runtime switch file sets it): an A/B in one boot.
HOST_WAIT_MODE_ENV = "FLLIPER_FORMHP_PF2B_HOST_WAIT_MODE"


def host_wait_mode() -> str:
    m = str(os.environ.get(HOST_WAIT_MODE_ENV, "auto") or "auto").strip().lower()
    return m if m in ("auto", "memop", "kernel") else "auto"


def host_wait_modes_text(run: Any) -> str:
    """(322) ' | host waits: memop=.. kernel=..' -- the modes the receiver chains of this episode's wire ran their waits in. '' without."""
    try:
        tot: Dict[str, int] = {}
        for v in list((getattr(getattr(run, "wire", None), "cache", None) or {}).values()):
            for k, n_ in (getattr(getattr(v, "chain", None), "modes", None) or {}).items():
                tot[str(k)] = tot.get(str(k), 0) + int(n_)
            for k, n_ in (getattr(v, "wait_modes", None) or {}).items():       # a sender's credit waits
                tot["put-" + str(k)] = tot.get("put-" + str(k), 0) + int(n_)
        if not tot:
            return ""
        return " | host waits (" + host_wait_mode() + "): " + " ".join(f"{k}={tot[k]}" for k in sorted(tot))
    except Exception:  # noqa: BLE001 -- an instrument
        return ""


#: formhp-queues-1128 (328): streams of the 5090 that wait for an EVENT beside a wire's receiver chains while a hand-over is queued --
#: the hand-over stream (for the chains), the copies' stream (for the block's last reader) and the compute stream (for the copies)
WAIT_STREAMS_BESIDE_CHAINS = 3


def wait_streams_text(run: Any) -> str:
    """(328) ' | streams that can wait for an event at once: C chain(s) + 3 = N of Q hardware queue(s)[ -- QUEUES SHORT ...]' -- the
    wire's receiver chains (each waits for the hand-over stream by event before its link, formhp_pf2b_link.take) against the process's
    CUDA_DEVICE_MAX_CONNECTIONS. With N >= Q the kernels of every other stream stand until one wait ends (entrypoints/engine.py,
    cuda_max_connections: the measurement). '' without a wire."""
    try:
        chains = set()
        for v in list((getattr(getattr(run, "wire", None), "cache", None) or {}).values()):
            ch = getattr(v, "chain", None)
            if ch is not None and getattr(ch, "cuda", True):
                chains.add(id(ch))
        if not chains:
            return ""
        try:
            q = int(str(os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS", "") or "").strip() or 8)       # CUDA's own default
        except ValueError:
            q = 8
        n = len(chains) + WAIT_STREAMS_BESIDE_CHAINS
        short = (f" -- QUEUES SHORT: as many streams can wait as the process has queues, the card then holds back every other stream "
                 f"(FLLIPER_CUDA_DEVICE_MAX_CONNECTIONS, at most 32)") if n >= q else ""
        return f" | streams that can wait for an event at once: {len(chains)} chain(s) + {WAIT_STREAMS_BESIDE_CHAINS} = {n} of {q} hardware queue(s){short}"
    except Exception:  # noqa: BLE001 -- an instrument
        return ""


def _handover_streams_say(run: Any, cur: Any, s2: Any) -> None:
    """formhp-pf2b-ownstreams-1128 (317): once per episode, the handles of the compute stream and the hand-over stream and whether they are
    ONE ``cudaStream_t`` (a torch pool stream is one of 32 handed out round robin: formhp_devorder.own_stream's finding)."""
    if getattr(run, "_ho_streams_said", False):
        return
    run._ho_streams_said = True
    try:
        from flliper.srt import formhp_devorder as _DO

        hc, hs = _DO.stream_handle(cur), _DO.stream_handle(s2)
        logger.info("%s episode=%s HANDOVER STREAMS: compute handle=%s hand-over handle=%s same=%s own=%s (same=true: the hand-over's waits stand "
                    "IN the compute stream, the 5090 computes a piece only when the hand-over before it is through; own = made by the driver "
                    "for this process, %s=0 = a torch pool stream; formhp-pf2b-ownstreams-1128)", MARK, getattr(run, "episode", "?"), hex(hc),
                    hex(hs), str(bool(hc) and hc == hs).lower(), type(s2).__name__ == "ExternalStream", _DO.PF2B_OWN_STREAMS_ENV)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def handover_stream_on() -> bool:
    """FLLIPER_FORMHP_PF2B_HANDOVER_STREAM (default ON; 0 = a pass's hand-overs queue on the compute stream as before (76))."""
    return str(os.environ.get("FLLIPER_FORMHP_PF2B_HANDOVER_STREAM", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


#: formhp-pf2b-callguard-1125 (182): a wide host call only when the card has its bytes at the seam (default on; 0 = no check)
CALL_GUARD_ENV = "FLLIPER_FORMHP_PF2B_CALL_GUARD"
#: the runtime's hard line (near-OOM), MiB -- the guard never counts the bytes below it
CALL_GUARD_FLOOR_MIB = 400


def call_guard_on() -> bool:
    return str(os.environ.get(CALL_GUARD_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _wide_call_guard(rows: int) -> bool:
    """formhp-pf2b-callguard-1125 (182): at the scheduler's seam of a READY layer-bound episode, AFTER the room of this forward was decided
    and lent: a host call of several blocks runs only if the driver's free bytes above the hard line plus the kept pass pool's wholly free
    bytes cover what such a call takes by the boot's measure (formhp_pf2b_hostroom.call_fit_bytes). If not, the episode computes one block
    a call from here (``narrow_now``) -- the form that fits -- instead of running into the allocator.

    The system may use the whole VRAM as long as it has it under control that never more is needed
    than there is; an OOM is the distributor's error. Z1C84 (b7b6b0c441): the household answered "grund=fits" on paper, 3457
    MiB stood at the driver, the wide call cut "pool 0 -> 3290 MiB": "VRAMLEDGER OOM rank=0 ... tried 160 MiB with 47 MiB free", the server
    gone. (181) corrects that arithmetic; this is the physical check behind every arithmetic. -> True when it narrowed."""
    try:
        if not call_guard_on() or not torch.cuda.is_available():
            return False
        from flliper.srt import formhp_pf2b_hostroom as _hr

        w, calls = int(_hr.live_width()), int(_hr.host_wide_now())
        if w <= 0 or calls <= 1:
            return False
        call_rows = int(_hr.call_rows_of(int(rows)))                 # (184) never more than a piece
        need = _hr.call_fit_bytes(call_rows)
        if need is None:
            return False
        free = int(torch.cuda.mem_get_info()[0])
        kept = 0
        try:
            from flliper.srt import formhp_pfpool as _pp

            # (184) the kept pool's FREE bytes: the pass re-uses them, or they go back to the card when the first block drops the pool
            # ("reserved fell by 4420 MiB" at a drop whose "wholly free" segments read 1060 MiB -- expandable segments)
            kept = max(0, int(_pp.kept_free_bytes()))
        except Exception:  # noqa: BLE001 -- unreadable: the kept pool counts nothing
            kept = 0
        have = max(0, free - (CALL_GUARD_FLOOR_MIB << 20)) + kept
        if have >= int(need):
            return False
        return bool(_hr.narrow_now(f"the card has {free >> 20} MiB free (hard line {CALL_GUARD_FLOOR_MIB}) and the kept pass pool {kept >> 20} MiB "
                                   f"free = {have >> 20} MiB; a host call of {call_rows} rows takes {int(need) >> 20} MiB (allocated peak x "
                                   f"{_hr.GUARD_OVER} + outside, this boot's measure)"))
    except Exception:  # noqa: BLE001 -- a protection, never a reason to fail the seam
        return False


#: formhp-pf2b-alone2-1125 (180): a second prefill request in the scheduler means "not alone" (default on)
ALONE_QUEUE_ENV = "FLLIPER_FORMHP_PF2B_ALONE_QUEUE"
_ALONE_STATS: Dict[str, int] = {"queued": 0}


def alone_queue_on() -> bool:
    return str(os.environ.get(ALONE_QUEUE_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


#: formhp-pf2b-othershold-1127 (291): while a layer-bound attempt stands for the request the scheduler carries, no OTHER request joins its
#: passes -- they wait as they do during a stage pass (default on; 0 = a second request ends the READY episode, as before)
OTHERS_HOLD_ENV = "FLLIPER_FORMHP_PF2B_OTHERS_HOLD"
OTHERS_HOLD_MAX_ENV = "FLLIPER_FORMHP_PF2B_OTHERS_HOLD_MAX_S"
OTHERS_HOLD_MAX_S = 120.0
OTHERS_HOLD_GATE = "pf2b_episode"
#: formhp-pf2b-othershold-progress-1201 (443): the bound counts from the attempt's last host forward event (0 = from its start, as before) ...
OTHERS_HOLD_PROGRESS_ENV = "FLLIPER_FORMHP_PF2B_OTHERS_HOLD_PROGRESS"
#: ... and the whole hold of one attempt ends after this many seconds whatever it does (a 1M-token episode stands ~290 s)
OTHERS_HOLD_TOTAL_ENV = "FLLIPER_FORMHP_PF2B_OTHERS_HOLD_TOTAL_S"
OTHERS_HOLD_TOTAL_S = 1800.0
_OTHERS_HOLD: Dict[str, Any] = {"episode": -1, "t0": 0.0, "over": -1, "said": -1, "adv": -1, "t_adv": 0.0}
OTHERS_HOLD_STATS: Dict[str, int] = {"asked": 0, "held": 0, "over": 0}


def others_hold_on() -> bool:
    return str(os.environ.get(OTHERS_HOLD_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def others_hold_max_s() -> float:
    try:
        return max(1.0, float(os.environ.get(OTHERS_HOLD_MAX_ENV, "") or OTHERS_HOLD_MAX_S))
    except ValueError:
        return OTHERS_HOLD_MAX_S


def others_hold_progress_on() -> bool:
    return str(os.environ.get(OTHERS_HOLD_PROGRESS_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def others_hold_total_s() -> float:
    try:
        return max(1.0, float(os.environ.get(OTHERS_HOLD_TOTAL_ENV, "") or OTHERS_HOLD_TOTAL_S))
    except ValueError:
        return OTHERS_HOLD_TOTAL_S


def others_hold_over(held_s: float, still_s: float, phase: str = "ready") -> bool:
    """(443) the hold of an attempt is over: ``held_s`` since it was first seen, ``still_s`` since its last host forward event.

    (445) ONLY a READY episode moves by host forward events (they are its stage passes). Before the READY the host's forwards are today's
    path's: Z1E72 (4489d57e2e) 01.12., "the attempt stands in lendopen" for 368 s (the 5090's household never covered
    the episode region; the request ran today's way), "D-ADMIT-REFUSED ... gate=pf2b_episode ... phase=lendopen held_s=302.6 still_s=0.0"
    -- a 23-token request waited 243 s behind an attempt that never ran. An attempt that is not READY keeps the bound of (291): 120 s from
    its start.

    Z1E69 (a99c38b176) 01.12., the bound of (291) counted from the attempt's START: "episode=8 OTHERS-HOLD ends: the attempt stands for 181 s
    (phase ready) -- longer than 120 s", a 40-token request of another client was admitted, "END reason=break: more than 1 requests in the
    episode" after 3 of the episode's passes -- 1 008 559 tokens took 459.3 s, the last 254 959 of them on today's path in 268 s (786k: the
    break came 23 s before the end, 219.5 s). 120 s was sized for episodes of 20-35 s; an episode of 524k tokens and more stands 110-290 s.
    The bound is what it was meant as -- "an attempt that never ends must not starve the queue": 120 s WITHOUT a host forward event (a
    1M-token episode has one every ~1.7 s), and ``OTHERS_HOLD_TOTAL_S`` for the whole attempt."""
    if not others_hold_progress_on() or str(phase) != "ready":
        return float(held_s) > others_hold_max_s()
    return float(still_s) > others_hold_max_s() or float(held_s) > others_hold_total_s()


def others_hold(sched: Any) -> Optional[Tuple[str, Dict[str, Any]]]:
    """(291) ``(gate, numbers)`` = every request but the carried one waits at this pass; None = admission as before.

    Measured, Z1D72 (c6bd8dd939), a 72 067-token request and a 12-token one behind it (werkzeug kurz_in_lang.py): the short one
    arrives 4.0 s later, INSIDE the stage pass -- it waits ("4096x1 67904x1 98x2", "PF2B-PIPE ... result=RAN"): 20.3 s the long request,
    16.1 s the short one. It arrives 2.5 s later, in the PREPARATION -- the scheduler seats it in the next pass (FORMHP-SHORTFIRST holds
    rows back for it: "Prefill batch, #new-seq: 2, #new-token: 9567"), the READY episode's forward carries two requests, "END
    reason=break: more than 1 requests in the episode": 26.9 s the long request, 24.4 s the short one -- its answer comes when the long
    prefill is through either way (30 logs of 25./26.11.: a short request beside a long prefill of today's path 21.0-45.3 s end to end).
    Ending the episode helps nobody.

    Held while: a run stands in a live phase (not "", not "ended"), it is the open gate episode's, and the scheduler carries a request in
    a chunk (the episode's). At most ``OTHERS_HOLD_MAX_S`` after the run was first seen (then named once, and admission as before: an
    attempt that never ends must not starve the queue). Read by the admission loop (managers/scheduler.py: a deferral, the loop goes
    on, no room hold), by FORMHP-SHORTFIRST (no rows held back) and by :func:`_sched_alone` (the forward carries the episode's request
    only). Never raises; anything unreadable = None."""
    S = OTHERS_HOLD_STATS
    try:
        if not others_hold_on():
            return None
        ex = _EX.get("ex") if isinstance(globals().get("_EX"), dict) else None
        run = getattr(ex, "run", None) if ex is not None else None
        if run is None:
            return None
        ph = str(getattr(run, "phase", "") or "")
        if ph in ("", "ended") or getattr(sched, "chunked_req", None) is None:
            return None
        src = getattr(ex, "ep_source", None)
        ep = src() if callable(src) else None
        if ep is None or getattr(ep, "ended", False) or ep is not getattr(run, "ep", None):
            return None
        S["asked"] += 1
        e = int(getattr(run, "episode", -1))
        now = time.monotonic()
        adv = int(getattr(run, "adv_events", 0) or 0)
        if int(_OTHERS_HOLD.get("episode", -1)) != e:
            _OTHERS_HOLD.update(episode=e, t0=now, adv=adv, t_adv=now)
        elif adv != int(_OTHERS_HOLD.get("adv", -1)):
            _OTHERS_HOLD.update(adv=adv, t_adv=now)            # (443) the attempt moved: a host forward event since the last question
        held_s = now - float(_OTHERS_HOLD["t0"])
        still_s = now - float(_OTHERS_HOLD.get("t_adv", _OTHERS_HOLD["t0"]) or _OTHERS_HOLD["t0"])
        if others_hold_over(held_s, still_s, ph):
            if int(_OTHERS_HOLD.get("over", -1)) != e:
                _OTHERS_HOLD["over"] = e
                S["over"] += 1
                logger.warning("%s episode=%d OTHERS-HOLD ends: the attempt stands for %.0f s, %.0f s of them without a host forward event (phase "
                               "%s, %d events) -- past %.0f s without one (%s) or %.0f s in all (%s): the waiting requests are admitted as before "
                               "(formhp-pf2b-othershold-1127; %s=0 = the bound counts from the attempt's start)", MARK, e, held_s, still_s, ph, adv,
                               others_hold_max_s(), OTHERS_HOLD_MAX_ENV, others_hold_total_s(), OTHERS_HOLD_TOTAL_ENV, OTHERS_HOLD_PROGRESS_ENV)
            return None
        S["held"] += 1
        return OTHERS_HOLD_GATE, {"episode": e, "phase": ph, "held_s": round(held_s, 1), "still_s": round(still_s, 1)}
    except Exception:  # noqa: BLE001 -- unknown: admission as before
        return None


def others_hold_note(sched: Any, n_waiting: int) -> None:
    """(291) one line per episode in which a request really waited (the admission loop calls it at its first deferral of a pass)."""
    try:
        e = int(_OTHERS_HOLD.get("episode", -1))
        if int(_OTHERS_HOLD.get("said", -1)) == e:
            return
        _OTHERS_HOLD["said"] = e
        ex = _EX.get("ex") if isinstance(globals().get("_EX"), dict) else None
        run = getattr(ex, "run", None) if ex is not None else None
        logger.info("%s episode=%d OTHERS-HOLD: %d request(s) wait while the attempt stands (phase %s) -- they are admitted when the episode "
                    "has ended, as a request that arrives inside a stage pass is; no second request in the episode's forward (%s=0 = admitted "
                    "at once, which ends a READY episode; formhp-pf2b-othershold-1127)", MARK, e, int(n_waiting),
                    getattr(run, "phase", "?"), OTHERS_HOLD_ENV)
    except Exception:  # noqa: BLE001
        pass


def _sched_alone(sched: Any) -> bool:
    """The forward of a wide pass will carry the episode's request ONLY -- what the wide pass needs (a forward the executor refuses runs today's path with the
    batch it was given, and a batch wider than decided is not priced for that).

    formhp-pf2b-widebusy-1123 (68). Before: "nothing decodes and nothing waits". Z1B94 23.11.: other sessions used the server; one request stood
    in the decode seats for the whole episode -> every pass 1728..2048 rows, 23 passes of ~10 s, "tok_s=204", 224 s for 45 888 tokens (alone, the night before:
    3-4 passes, 935-975) -- and everybody else waited those 224 s, because nothing decodes during an episode anyway (plan 0a item 12). What can actually put
    a second member into the forward:
      * a decode member -- only a MIXED batch (``is_mixed_chunk`` and a running batch; this server boots enable_mixed_chunk=False: 0 MIXED refusals);
      * a second prefill request -- never: the wide pass's chunk budget IS the rows its own request takes (hostroom.episode_pass_rows: min(cap, rest)), the
        adder stops at ``rem_chunk_tokens <= 0`` after the carried request.
    So: not alone only when the scheduler mixes and something decodes. Unknown = not alone.

    formhp-pf2b-alone2-1125 (180): ... and when a SECOND prefill request stands in the scheduler (the chunked request and the waiting queue
    together hold more than one). "Never" above holds only while the carried request is the one the budget was cut for. Z1C83 (38afad278f),
    124 801 tokens: "PIECES: 4 a pass ... the request's rest is 115841 rows", the forward came with two requests -- "END
    reason=break: more than 1 requests in the episode", "WIDE-REFUSED rows=65384 cap=16384 requests=2 aborted ... its requests end
    aborted" -- both answered 503. With a second request standing the pass keeps the decided width (whole blocks): the forward the
    executor then refuses is one today's path takes. ``FLLIPER_FORMHP_PF2B_ALONE_QUEUE=0`` = the check of before."""
    try:
        if alone_queue_on():
            wq = getattr(sched, "waiting_queue", None)
            n = (len(wq) if wq is not None else 0) + (1 if getattr(sched, "chunked_req", None) is not None else 0)
            if n > 1 and others_hold(sched) is None:      # (291) held: the others wait, the forward carries the episode's request only
                _ALONE_STATS["queued"] = int(_ALONE_STATS.get("queued", 0)) + 1
                return False
        if not bool(getattr(sched, "is_mixed_chunk", False)):
            return True
        rb = getattr(sched, "running_batch", None)
        if rb is None:
            return True
        empty = getattr(rb, "is_empty", None)
        return bool(empty()) if callable(empty) else not bool(getattr(rb, "reqs", None))
    except Exception:  # noqa: BLE001 -- unknown = not alone
        return False


#: formhp-pf2b-endcache-1129 (329): at a layer-bound episode's end the wholly free segments of torch's general cache on the 5090 go back to
#: the DRIVER, where every stream can take them (default on; 0 = they stay cached until the room's give-back empties the cache, as before)
END_CACHE_BACK_ENV = "FLLIPER_FORMHP_PF2B_END_CACHE_BACK"
END_CACHE_STATS: Dict[str, float] = {"calls": 0, "mib": 0.0, "ms": 0.0, "skipped_pass": 0}


def end_cache_back_on() -> bool:
    return str(os.environ.get(END_CACHE_BACK_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _host_cache_back(run: Any, dev: Any, released: int) -> int:
    """formhp-pf2b-endcache-1129 (329): the 5090's stream block was freed into torch's cache -- a cached block serves only the STREAM that
    cut it. The request's tail pass on today's path takes its side buffers on OTHER streams (the cold path's batch, the fill lane, KV
    staging): they come from the driver while the block stands idle in the cache. -> bytes the driver got back (0 = nothing / off).

    Z1D89 (d472dc9f31), chain g25t, 29.11., the moment between an episode's end and the request's tail of 65 rows: "FORMHP-POOLS
    unallocated 9503 MiB = general 4518 (whole 4107, largest block 2700) + kept pass pool 3951 ..." and "CHUNK-FIT ... (free 1196 + cache
    9503 ...)", "CHUNK-FIT STREAMS own=... own_free 2703 MiB (whole 2700 split 3)" -- then "VRAMLEDGER UNBOOKED ... used=32078 ...
    free_at_peak=529": the tail took 667 MiB from the driver beside 4107 MiB of wholly free cache. In that boot's tails 439-785 MiB stood
    free at the peak, once 357; with 16-block pieces (an episode pool 300-900 MiB larger) "NEAR-OOM ... CUDA free at the peak 67 MiB < 400"
    (28.11.) and 165 MiB (29.11., chain g25w) -- twice in two boots. The cache went back five seconds later anyway
    ("CHUNK-ROOM ... empty_cache ON THE SIDE THREAD", for the room's give-back): this moves that return in front of the tail. The kept
    pass pool is a pool of its own and stays (the tail's credit); never while a pool pass stands. Cost: one device sync (2-7 ms measured)."""
    if not end_cache_back_on() or int(released) <= 0 or getattr(dev, "type", "cpu") != "cuda":
        return 0
    try:
        from flliper.srt import formhp_pfpool as _pp

        if bool(_pp.active()):
            END_CACHE_STATS["skipped_pass"] += 1          # an end inside a pass (an abort): the pass's own rules decide
            return 0
        t0 = time.perf_counter()
        f0 = int(torch.cuda.mem_get_info(dev)[0])
        torch.cuda.empty_cache()
        f1 = int(torch.cuda.mem_get_info(dev)[0])
        ms = (time.perf_counter() - t0) * 1e3
        got = max(0, f1 - f0)
        END_CACHE_STATS["calls"] += 1
        END_CACHE_STATS["mib"] += got / float(1 << 20)
        END_CACHE_STATS["ms"] += ms
        logger.info("%s episode=%s 5090 allocator cache at the episode's end: %d MiB of wholly free segments went back to the DRIVER (driver-free "
                    "%d -> %d MiB in %.1f ms) -- the stream block's %d MiB served only the stream that cut them, the tail pass's side streams "
                    "take theirs from the driver (%s=0 = the cache stays until the room's give-back; formhp-pf2b-endcache-1129)", MARK,
                    getattr(run, "episode", "?"), got >> 20, f0 >> 20, f1 >> 20, ms, int(released) >> 20, END_CACHE_BACK_ENV)
        return got
    except Exception as exc:  # noqa: BLE001 -- named: the cache stays, as before
        logger.info("%s episode=%s 5090 allocator cache not returned at the episode's end (%s: %s)", MARK, getattr(run, "episode", "?"),
                    type(exc).__name__, str(exc)[:120])
        return 0


def _host_room_end(run: Any) -> None:
    """formhp-pf2b-hostroom-1122: the episode's own sizing of the 5090's working memory ends with the episode -- in every end path, named when it could not."""
    try:   # (86) the parking buffer of the episode's wide passes (system RAM, pinned) goes with the episode
        park = getattr(run, "_aux_park", None)
        if park is not None:
            run._aux_park = None
            nb = int(park.release())
            if nb:
                logger.info("%s episode=%s the DFLASH features' parking buffer released: %d MiB of system RAM (pinned=%d, %d allocation(s) this episode)", MARK,
                            getattr(run, "episode", "?"), nb >> 20, int(park.pinned), int(park.allocs))
    except Exception as exc:  # noqa: BLE001
        logger.info("%s episode=%s the parking buffer could not be released (%s: %s)", MARK, getattr(run, "episode", "?"), type(exc).__name__, str(exc)[:100])
    try:   # formhp-pf2b-streamfree-1123 (67): the 5090's stream block goes back BEFORE the books of the episode close and before the dense weights reload
        fw = getattr(getattr(run, "lb_sender", None), "form_wave", None)
        if fw is not None and getattr(fw, "blk", None) is not None:
            import torch

            dev = getattr(fw, "device", None)
            on_card = getattr(dev, "type", "cpu") == "cuda"
            a0 = int(torch.cuda.memory_allocated(dev)) if on_card else 0
            cache_txt = fw.cache_line() if callable(getattr(fw, "cache_line", None)) else "-"
            nb = int(fw.close())
            a1 = int(torch.cuda.memory_allocated(dev)) if on_card else 0
            logger.info("%s episode=%s 5090 %s (experts of its stage layers kept in the lent room's held cells for the episode; released with the stream "
                        "block, before the room's give-back; formhp-pf2b-roomcache-1123)", MARK, getattr(run, "episode", "?"), cache_txt)
            logger.info("%s episode=%s 5090 stream block released at the episode's end: %d MiB (allocator: %d -> %d MiB allocated, %+d MiB) -- it was booked only "
                        "while the episode stood; before (67) it stayed until the run object was collected (the unbooked allocation of Z1B94 07:25:45Z)", MARK,
                        getattr(run, "episode", "?"), nb >> 20, a0 >> 20, a1 >> 20, (a1 - a0) >> 20)
            if on_card:
                _host_cache_back(run, dev, nb)      # (329) ... and on to the driver: the tail's side streams cannot take a cached block
    except Exception as exc:  # noqa: BLE001
        logger.warning("%s episode=%s the 5090's stream block could not be released (%s: %s) -- it stays allocated without a book until the run is collected",
                       MARK, getattr(run, "episode", "?"), type(exc).__name__, str(exc)[:120])
    _host_pool_back(run)
    try:   # (73) the stream's records by source; the ring's keep set loses what this episode added
        st_ = getattr(getattr(getattr(run, "lb_sender", None), "form_wave", None), "store", None)
        if callable(getattr(st_, "sources_line", None)):
            logger.info("%s episode=%s 5090 stream %s", MARK, getattr(run, "episode", "?"), st_.sources_line())
        mine = getattr(run, "_lb_ring_keep", None)
        dropped = getattr(run, "_lb_ring_dropped", None)
        if mine or dropped:
            from flliper.srt import formhp_pf2b_epbuf as _eb3
            from flliper.srt.layers.moe import formhp_cold_stream as _cs3

            ring = _cs3.FORM_SOURCE.get("store")
            if ring is not None:
                back = _eb3.ring_give_back(ring, mine, dropped)
                _ag = dict(getattr(_eb3, "AGAIN_LAST", {}) or {})
                logger.info("%s episode=%s shared form ring given back: %d of the episode's record(s) leave the keep, %d kept record(s) of the stage cards' "
                            "layers are kept again (%d read back in the background, before the room's hand-back); (356) the %d record(s) the episode's fill / "
                            "stream / put-back ask for again are the ring's newest now, %d of them in the ring", MARK, getattr(run, "episode", "?"),
                            len(mine or ()), len(dropped or ()), back, int(_ag.get("remembered", 0)), int(_ag.get("in_ring", 0)))
            run._lb_ring_keep = None
            run._lb_ring_dropped = None
    except Exception as exc:  # noqa: BLE001
        logger.info("%s episode=%s the stream's source line / ring keep could not be closed (%s: %s)", MARK, getattr(run, "episode", "?"), type(exc).__name__, str(exc)[:100])
    _lb_epbuf_end(run, "episode end")      # (70) a no-op while the stage cards' rows are still out: the swap's put-back ends it then
    try:   # (62) the shared form store reads O_DIRECT again (the function was this episode's)
        st_ = getattr(run, "_lb_buffered_store", None)
        if st_ is not None:
            st_.buffered_layers_fn = None
            run._lb_buffered_store = None
            logger.info("%s episode=%s shared form store: %d record(s) of warmed layers were read through the page cache during the episode (place / back); "
                        "O_DIRECT again", MARK, getattr(run, "episode", "?"), int(getattr(st_, "stats", {}).get("buffered", 0)) - int(getattr(run, "_lb_buffered0", 0)))
    except Exception as exc:  # noqa: BLE001
        logger.info("%s episode=%s the shared form store's page-cache reads could not be switched off (%s: %s)", MARK, getattr(run, "episode", "?"),
                    type(exc).__name__, str(exc)[:100])
    try:
        from flliper.srt import formhp_pf2b_hostroom as _hr

        _hr.episode_end(int(getattr(run, "episode", 0) or 0))
        if _hr.live_width() > 0 and int(getattr(run, "episode", 0) or 0) > 0:
            _hr.force_end(f"episode {getattr(run, 'episode', '?')} ended while another episode's sizing stood")
    except Exception as exc:  # noqa: BLE001
        logger.info("%s episode=%s host room sizing not ended (%s: %s)", MARK, getattr(run, "episode", "?"), type(exc).__name__, str(exc)[:120])


def _host_block_scope() -> Any:
    """formhp-pf2b-hostroom-1122: the pool passes that end inside a stage pass are the 5090's blocks (measured there); a null scope without the module."""
    try:
        from flliper.srt import formhp_pf2b_hostroom as _hr

        return _hr.block_scope()
    except Exception:  # noqa: BLE001
        import contextlib

        return contextlib.nullcontext()


def _lb_host_sender(run: Any, model_runner: Any) -> Any:
    """formhp-pf2b-layerbound-1121: the 5090's own stage sender of ``run`` (formhp_pf2b_lbswap.host_sender); raises by name without a form ring."""
    from flliper.srt import formhp_pf2b_lbswap as _lbs
    from flliper.srt.formhp_placement import TIER_HOST
    from flliper.srt.formhp_worker_forward import get_formhp_host_runtime
    from flliper.srt.layers.moe import formhp_cold_stream as _cs

    rt = get_formhp_host_runtime()
    store, codec_fn = _cs.FORM_SOURCE.get("store"), _cs.FORM_SOURCE.get("codec_fn")
    if store is None or codec_fn is None:
        raise RuntimeError("no form ring on the host (formhp_cold_stream.FORM_SOURCE): the 5090 cannot stream the experts of its stage layers")
    direct = getattr(run, "lb_direct", None)
    if direct is not None:
        store = direct                # formhp-pf2b-vorrat-1123 (56): the stream's own reader over the same form file (page cache for the warmed layers)
    try:
        from flliper.srt import formhp_pf2b_epbuf as _eb

        # (70): an expert a stage card saved comes H2D out of the episode buffer (pinned RAM); every other one from the store above -- (73) and with
        # the stream's own file reader, a record that lies in the shared form ring NOW comes from there first.
        # (88) ALWAYS, also without an episode buffer. The wrapper stood under ``if run.lb_epbuf is not None``: since the buffer is off by default ((75))
        # the stream asked only its own file reader -- whatever (82)-(85) read into the ring. Z1C09 (8c8b370df7), a 24 GiB ring: "shared form
        # ring taken over at the READY: 7283 record(s)" and still "split_ms[... get=32552 ...]" of a 55.1 s episode, no "records by source" line at all.
        store = _eb.EpBufStore(store, (lambda _r=run: (_r.lb_epbuf.get() if getattr(_r, "lb_epbuf", None) is not None else None)),
                               ring=(_cs.FORM_SOURCE.get("store") if direct is not None else None))
    except Exception as exc:  # noqa: BLE001 -- named: the stream reads its store directly, as before (70)
        logger.info("%s episode=%s 5090 stream without the ring-first store (%s: %s)", MARK, getattr(run, "episode", "?"), type(exc).__name__, str(exc)[:120])
    inner = getattr(model_runner.model, "model", None)
    hidden = int(getattr(inner, "hidden_size", 2560))
    dev = getattr(getattr(rt, "exchange", None), "device", None)
    if dev is None:
        dev = next(model_runner.model.parameters()).device
    snd = _lbs.host_sender(rt, None, store=store, codec_fn=codec_fn, device=dev, hidden=hidden, host_tier=int(TIER_HOST), episode=int(run.episode),
                           pool_fn=lambda _r=run: getattr(getattr(_r, "swap", None), "host_pool", None))      # (128) what the 5090 took card -> card
    snd._lb_layer0 = int(rt.layer_ordinal(min(int(s.l0) for s in run.plan.stages if s.card == HOST and int(s.l1) > int(s.l0))))   # the sender's layer domain
    # (59) the 5090's stage layers in the order a pass computes them: the stream reads the NEXT layer's records ahead while one computes
    snd.form_wave.layers = sorted(int(rt.layer_ordinal(l)) for s in run.plan.stages if s.card == HOST for l in range(int(s.l0), int(s.l1)))
    where = lb_host_census(run, rt)
    _hp = getattr(getattr(run, "swap", None), "host_pool", None)
    logger.info("%s episode=%d 5090: its stage layers are computed on the card alone (resident experts + %s + the rest streamed from the form ring in waves of "
                "%d) HOST-CENSUS %s", _lbs.MARK, int(run.episode),
                f"its pool: {_hp.line()}" if _hp is not None else f"no pool ({getattr(getattr(run, 'swap', None), 'take_why', '') or 'nothing taken'})",
                snd.form_wave.wave, where)
    return snd


def host_forward(model_runner: Any, forward_batch: Any, positions: Any = None) -> Optional[Any]:
    """THE SEAM (eager_runner, extend branch): the logits output of a stage pass, or None = today's path. Outside an episode: one dict read
    (and once per process the PLE layers for the planner, before the first episode is planned)."""
    if not _PLE_SET[0]:
        ple_layers_once(model_runner)
    if _EX["ex"] is None and _haus_ep() is None:
        _lb_guard("a pass without an executor")
        return None
    ex = get()
    if ex is None:
        _lb_guard("a pass without an executor")
        return None
    return ex.on_forward(model_runner, forward_batch)


try:   # (86) the PF2b switches of the running server follow a file (formhp_pf2b_switches): no boot per variant
    from flliper.srt import formhp_pf2b_switches as _sw_boot

    _sw_boot.start()
except Exception:  # noqa: BLE001 -- a test aid
    pass
