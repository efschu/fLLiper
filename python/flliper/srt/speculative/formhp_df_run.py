# SPDX-License-Identifier: Apache-2.0
"""FORMHP-CXXRUN S2b parts (2)-(3) (cxx-dauerschleife-1105 §9): the WHOLE DFlash decode round of the Form B host as one program of the
C++ round engine, run as a RUN (round -> accept -> draft -> next round without Python), and the DFlash worker's RUN contract
``cxxrun_offer`` / ``cxxrun_result`` / ``cxxrun_end`` for ``formhp_round_run_sched``.
 This is the part that makes the engine own the round on the real worker.

The round program (one per run key = (prep key, tail key), program slots RUN_PID_BEGIN..RUN_PID_END-1 (120..199), rebuilt at every RUN start because the window's round
base moves):

  chain.*            D2D: round R-1's device outputs -> round R's statics (the tail's persistent ``nsl64`` -> the prep's and the tail's
                     length statics, ``bonus64`` -> the prep's bonus static, the tail's request rows / track rows -> the prep's). The
                     python round gets the same values through the FutureMap relay (new_seq_lens_buf / output_tokens_buf, int64): the
                     bytes are equal by construction; a dtype / shape mismatch is the named refusal ``chain_dtype``. They stand FIRST
                     in the round (not behind the tail): the first round of a RUN then reads the outputs of the armed tail COMMAND of
                     round F-1 the same way -- no first-round special case (deviation from §9.3's "end of round", same bytes).
  fwl.pre            the Form B window's round word + zc announce (``FormhpGraphRuntime.run_plan``, S2a)
  prep               the recorded verify start (formhp_df_full: block prep §9.1 + verify prep + load_batch), self-tested
  graph.verify       the verify graph, nested (+ its post ops)
  fwl.post           replay-done record, stats D2H, heat zero (S2a)
  tail               the recorded tail (formhp_cxx_tail: accept .. publish .. draft KV .. chained draft of R+1, the mapper epoch word
                     staged as round + base -> round number == mapper epoch, §9.4), ring copies, seq word LAST

§9.2 (resolved from the code, plan §10): the round-start draft consume of an armed chain (``_draft_chain_consume``) is host gates +
host bookkeeping only -- no device op, no host copy (dflash_worker_v2 ``_draft_chain_consume``: take token, ``gate_consume``, note_hit,
``_selector_sample``, return True); the block it consumes was written into the worker's fixed block buffers by the chained draft at the
end of the previous round, which is inside the recorded tail. So it DROPS in a RUN; its gates are RUN invariants checked once here
(``gate_consume`` on the offer's batch: same rows, same forward count, the relayed mark and future slots, no radix remap) and the
host effects are done at the RUN end (a chain token for the round after the RUN).

Offer (``offer``, the scheduler thread, inside the forward stream context, right before ``run_batch`` of a steady decode batch). A RUN
is offered only when ALL hold, each miss named (``FORMHP-CXXRUN OFF by=..``) and today's round runs:
  * stage on (``FLLIPER_FORMHP_CXXLOOP_RUN`` + ``FLLIPER_FORMHP_CXXRUN_FULL``), not disabled by an engine error (``disabled``);
  * grammar / logprob / hidden: not recordable (``grammar`` / ``logprob`` / ``hidden``);
  * the batch's last round passed the prep stage's refusals (``sampling_adjust``: host-driven verify logits adjustments; ``ple_host``:
    a host-staged PLE round; ``eager``) and its prep key passed the self-test (``key_unarmed``); no DCP prebuild (``dcp_prebuild``);
  * §11 (230cx, design rules §3d: the boot profile's normal case is no refusal): the AUTONOMOUS PLE stage runs inside the round
    (formhp_ple_run: the post as a recorded segment, the round number as an affine word, the ROUND note as the native engine op, the
    disarm behind the verify); SAMPLING (DFlash2 selector, temperature / top-k / top-p) runs in the armed sampling tail key (accept +
    round RNG on the device); a NARROWED adaptive-K window runs with the last round's widths frozen for the run (row mask H2D per
    round from a fixed pinned buffer, the recorded accept resets it);
  * the batch's last round ran the tail on the ENGINE with an armed key of the same bs (``key_unarmed``) -- it also passed every per-
    round tail gate (fingerprint, launch gates, plan signature, nested graphs, stream), which stay true in a RUN: the batch does not
    change (admission / filter = event), lengths only grow (gate_launch "every exact length >= window" is monotone);
  * the chain is armed and its block for round F is valid for this batch (``no_chain``);
  * no PDCONC side read in flight (``side_read``), the window can leave the round edge (``no_window_launcher`` / ``window_dry`` /
    ``lanes`` / ``swap_busy``), the engine is on this stream (``engine``), the mapper bound covers lag + 1 rounds -- else the boundary
    reads the exact free count and reclaims like today's round (§13.5; ``mapper_bound`` only for an exhausted pool);
  * lengths: every row has room for the unchecked first ``lag`` rounds before its limit -- KV row width, max_new_tokens, and with mamba
    tracking the SECOND track interval boundary above the host's count (``length`` / ``track_boundary``): a RUN crosses one at most (§13; the
    track rows are host values rebuilt from the requests at the offer, the next one is another row) -- the gate's ``max_len`` ends the run
    before the second, the next offer takes the row the host has turned to;
  * KV pre-reservation (``prepare_for_decode(reserve_override=..)``): the derived reserve + (grant + lag) blocks per row, the grant cut
    to the req_to_token row width (``length`` below MIN_GRANT = 1 round) and, when the pool cannot pay it, to what it can pay
    (§13.5 ``kv_short_grant``; ``kv_reserve`` only when not even one round fits); the reservation stays with the request (consumed by later rounds,
    freed at finish through ``kv_allocated_len`` like every DFlash over-allocation) -- not given back at the RUN end (no free under
    rounds in flight, and the next RUN / round re-uses it: prepare_for_decode takes max(allocated, need));
  * the program builds (``chain_dtype`` / ``program``: e.g. more than MAX_OPS ops).
The gate gets: ``max_len[row]`` = min(allocated KV, origin + max_new, track boundary - 1), ``reserve`` = block x (lag + 1), the stop ids of
the requests, ``mapper_lb`` = the mapper's free bound, ``mapper_per_round`` = 2 x bs x block (the tail's two translates).

Per consumed round (``result``, lagged, the scheduler thread): the armed tail's host bookkeeping exactly (mapper epoch = round + 1,
upper bound / free bound by 2 x bs x block -- no snapshot poll and no drain of pending frees under rounds in flight: both issue stream
work; the bound only lags low), the window's host half (``run_lagged``: cursor, drain -> FORMHP-ROUND collector, peer / tier checks; a
zc table flip ends the run), the recorders' host sets, the FutureMap freshness flag; returns the round as a GenerationBatchResult over
the ring slot copy (CPU tensors) for the scheduler's own ``process_batch_result``.

End (``end``): the last round's next draft input (the tail's persistent bonus64 / nsl64) + a chain token for the round after the RUN
(the chained block of that round is in the buffers) -> the scheduler relays it like ``run_batch`` does; one snapshot poll. An engine
error: the RUN is off for the process (``disabled``) and the batch's unfinished requests are aborted by name (their device state is
unknown -- SELFTEST STATE OVERWRITTEN pattern).

Fremdprojekte: Basalt (MIT, Basalt @b9f9b125) generate.cpp:9994 ff. -- the decode loop in C++ with admission / stop at the
round boundary (shape); in-house: formhp_round_loop (engine, RUN, steady gate), formhp_round_run (RunDriver), formhp_cxx_tail (tail
recording, ring), formhp_df_full (prep recording), FormhpGraphRuntime.run_plan / run_lagged. No code copied.
"""

from __future__ import annotations

import logging
import os
import sys
import time
import types
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from flliper.srt import formhp_pool_rebuild as _rebuild
from flliper.srt import formhp_wrong_sum as _wrong_sum
from flliper.srt import projection as _projection
from flliper.srt.speculative import formhp_df_full as dff_mod
from flliper.srt.speculative import formhp_penalties as _penalties_mod   # nemochonk-1224: penalties counted on the card
from flliper.srt.speculative import formhp_round_loop as rl
from flliper.srt.speculative import formhp_round_run as rr

logger = logging.getLogger(__name__)

MARK = rr.MARK

_PF2B_POST = {"said": 0.0, "synced": 0.0}


def _pf2b_post_episode() -> str:
    """formhp-pf2b-postdecode-1122 (46), a DIAGNOSIS switch (default OFF): ``FLLIPER_FORMHP_PF2B_POST_PYROUNDS_S=<s>`` refuses the RUN for ``s`` seconds
    after a PF2b episode ended on this host (``formhp_pf2b_exec.LAST_EPISODE_END``): the decode rounds run as today's python rounds, so a device fault in
    the first decode round after a stage prefill ends in a PYTHON stack (faulthandler names the call after the faulting kernel) instead of inside the RUN.
    Once per episode the card is synchronized first and the result is said: 'ok' = nothing the episode, its put-back or the hand-back queued has faulted.
    -> the refusal name, or '' (the switch is off / no episode / the window is over)."""
    try:
        s = float(os.environ.get("FLLIPER_FORMHP_PF2B_POST_PYROUNDS_S", "0") or 0.0)
        if s <= 0.0:
            return ""
        _x = sys.modules.get("flliper.srt.formhp_pf2b_exec")
        t = float(getattr(_x, "LAST_EPISODE_END", [0.0])[0]) if _x is not None else 0.0
        if t <= 0.0 or (time.monotonic() - t) >= s:
            return ""
        if _PF2B_POST["synced"] != t:
            _PF2B_POST["synced"] = t
            t0 = time.perf_counter()
            try:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                logger.info("%s PF2B-POST-EPISODE SYNC ok %.1f ms, %.1f s after the episode's end: nothing queued before the first decode round has faulted; the "
                            "decode rounds of the next %.0f s are python rounds (FLLIPER_FORMHP_PF2B_POST_PYROUNDS_S, a diagnosis switch)", MARK,
                            (time.perf_counter() - t0) * 1e3, time.monotonic() - t, s)
            except Exception as exc:  # noqa: BLE001 -- the finding itself
                logger.error("%s PF2B-POST-EPISODE SYNC FAILED before the first decode round (%s: %s): the fault lies BEFORE the decode", MARK,
                             type(exc).__name__, str(exc)[:200])
        return "pf2b_post_episode"
    except Exception:  # noqa: BLE001 -- a diagnosis never changes the path by an error
        return ""
RUN_PID_BEGIN, RUN_PID_END = rl.RUN_PID_BEGIN, rl.RUN_PID_END   # bs32-1110 A1 (ONE source): RUN_PID_END = rl.COMMIT_FLUSH_PID (the commit flush command), then a spare
#: §13.5 (order 05.11.): a short grant is a RUN, never a refusal
MIN_GRANT = 1
#: boundary-act counters (no refusal: the RUN starts after them) logged at these counts
_BOUNDARY_LOG_AT = (1, 10, 100, 1000, 10000)

#: every refusal name the worker can give (FORMHP-CXXRUN OFF by=..; the scheduler logs each once and counts it)
REFUSALS = ("disabled", "stage_off", "grammar", "logprob", "hidden", "sampling_adjust", "ple_host", "ple_shape", "ple_note", "ple_record",
            "adaptk", "eager", "key_unarmed",
            "dcp_prebuild", "no_chain", "chain_dtype", "side_read", "engine", "mapper", "mapper_bound", "length", "track_boundary",
            "kv_reserve", "program", "no_slot", "no_window_launcher", "window_dry", "lanes", "swap_busy", "selacc_capture", "rope_fill", "rope_stage",
            "row_released")


class ChainDtype(RuntimeError):
    pass


class RowReleased(ChainDtype):
    """formhp-leadops-fix-1108: a row of the offered batch has no req_to_token row any more (``req_pool_idx`` None: finished and released after the batch was
    built). Named instead of the TypeError ``int(None)`` that killed 230v7u's scheduler; the offer / the switch refuse by name (``row_released``)."""


#: formhp-leadops-fix-1108: offers refused because a row was released (each one a DEFECT: the scheduler's pre-launch drop should have taken it out)
ROW_RELEASED_DEFECTS = [0]
#: qwen-1224 (FORMHP-RUN-WRONG-ROW): times a RUN would have gone on from another request's length (0, or the code is wrong)
WRONG_ROWS = [0]
#: .. and how long an offer waits at its end for the card to come to a stand, to look (a chained draft takes 1.6 ms, the offer 4.7)
ROWS_WAIT_S = 0.003


def _end_without_a_trace(req: Any) -> None:
    """qwen-1224 (FORMHP-RUN-WRONG-ROW): this request ends with an error, and nothing it computed goes into the tree. Not ``set_finish_with_abort``: that is for one that has not run yet, it puts a single token in the
    prompt's place -- the finish then enters the answer under that key, with the cells of the real prompt's beginning (found by experten on the real tree: two pages with two owners, twice on the free list later)."""
    from http import HTTPStatus

    from flliper.srt.managers.schedule_batch import FINISH_ABORT

    req.skip_radix_cache_insert = True
    if not req.finished() and getattr(req, "to_finish", None) is None:
        req.to_finish = FINISH_ABORT("FORMHP-RUN-WRONG-ROW: a decode run computed at another request's position; ask again", HTTPStatus.SERVICE_UNAVAILABLE)


def _host_stopped(req: Any) -> bool:
    """The host counts no further token of this request: it has ended, and what the card still computes in its row nobody reads (``batch_result_processor`` passes it by)."""
    fin = getattr(req, "finished", None)
    return bool(callable(fin) and fin())


def released_rows(batch: Any) -> List[Tuple[int, str, bool]]:
    """(row, rid, finished) of every row of ``batch`` whose ``req_pool_idx`` is None. Pure reads."""
    out: List[Tuple[int, str, bool]] = []
    for i, req in enumerate(getattr(batch, "reqs", None) or ()):
        if getattr(req, "req_pool_idx", None) is None:
            try:
                fin = bool(req.finished())
            except Exception:  # noqa: BLE001
                fin = False
            out.append((i, str(getattr(req, "rid", "?")), fin))
    return out


#: S-E1 B1: the stock depth every RUN had before the deepening (rounds); a pool too small for the share keeps exactly this
STOCK_FLOOR = 64


def _stock_floor_waiting_on() -> bool:
    """formhp-kvfree-1110 ``FLLIPER_FORMHP_STOCK_FLOOR_WAITING`` (default OFF): 1 = with requests waiting the RUN's grant stays at ``STOCK_FLOOR`` rounds (the former rule). Off: the RUN
    ends per EVENT (seat free, request ready, preload landed), never on a round count; the room the held stock took is kept free by FORMHP-KVFREE."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_STOCK_FLOOR_WAITING.get())
    except Exception:  # noqa: BLE001 -- env layer not up: the variable itself
        import os

        return str(os.environ.get("FLLIPER_FORMHP_STOCK_FLOOR_WAITING", "") or "").strip().lower() in ("1", "true", "on", "yes")


#: v100-1224: a row this many rounds (+ the lag) before its second checkpoint asks for a fresh bound
BOUNDS_NEAR_ROUNDS = 12


def bounds_fresh_on() -> bool:
    """``FLLIPER_FORMHP_CXXRUN_BOUNDS`` (default on; read at every ask, in the switch file): a RUN goes on over a row's second checkpoint, by a switch to the same rows with the checkpoint row and the bounds of
    now. 0 = the RUN ends there (Qwen 16f: 136 of 372 ends; with one session every 23 to 50 rounds, 15 to 35 ms each until the next one runs)."""
    return os.environ.get("FLLIPER_FORMHP_CXXRUN_BOUNDS", "1").strip().lower() not in ("0", "false", "off", "no")


def topup_target(per: int, grant: int, lag: int, lead_extra: int = 0) -> int:
    """Review M1: the retained-row top-up's target (draft-window slots) -- the former 64-round depth, never the deeper grant (the stock above STOCK_FLOOR runs on the
    exact free count / the §17 mapper pause). ``per`` = 2 x bs x block; ``lead_extra`` = bs x block of a lead start."""
    return per * (min(int(grant), STOCK_FLOOR) + int(lag) + 1) + int(lead_extra)


def _stock_share() -> float:
    try:
        return min(1.0, max(0.01, float(os.environ.get("FLLIPER_FORMHP_CXXRUN_STOCK_SHARE", "0.25") or 0.25)))
    except ValueError:
        return 0.25


@dataclass
class RunEntry:
    key: tuple
    pid: int
    driver: Any
    words: Any = None          # the window's word ring (_PinnedRing(1, ring)) -- fixed per entry
    starts: int = 0
    dead: Optional[str] = None
    last_used: int = 0         # §15: the offer counter of the entry's last start (LRU slot recycling)


@dataclass
class RunState:
    """The running RUN (one at a time per worker)."""

    ent: RunEntry
    batch: Any
    plan: Optional[Dict[str, Any]]
    g: Any
    m: Any
    ct: Any
    te: Any
    de: Any
    bs: int
    block: int
    per_round: int
    first: int
    rounds: int = 0
    keep: List[Any] = field(default_factory=list)
    ple: Any = None    # formhp_ple_run.PlePlan of this run (None: no PLE stage)
    ak: Any = None     # the adaptive-K runtime when this run arms a narrowed row mask per round
    swap: Any = None   # §13: the swap cascade's driver (ticks per consumed round, commits held for the run)
    swap_asked: bool = False
    ak_widths: Optional[List[int]] = None  # §22: the widths this run verifies (fresh at its start) -> every consumed round teaches the controller
    ak_keys: Optional[List[Any]] = None
    mapper_asked: bool = False  # §17: a pause asked for the draft-window mapper's exact free count (the bound ran low inside the run)
    plan_base: int = 0  # S-E1 step 2: the window plan's round_base (cursor round - first round): a successor composition continues the same window numbering
    gen: int = 0        # S-E1 step 2: the generation of the composition the state's te / de / ple / ak / bs / batch describe (activated on its first consumed round)
    delta: int = 0      # S-E1 step 2: mapper epoch of round R = R + delta (a successor's lead draft takes one epoch of its own: +1 per switch)
    delta_latest: int = 0
    comps: Dict[int, Dict[str, Any]] = field(default_factory=dict)   # generation -> the composition a switch prepared (activated by ``result``)
    ended: Dict[int, int] = field(default_factory=dict)   # qwen-1226: id of a request of ``batch`` that has ended -> the last round the host counted for it (:meth:`DfRun._note_ended`)
    sw_pids: List[int] = field(default_factory=list)                # program slots this RUN's switches installed (the running / pending one are never reused)
    pins: List[Any] = field(default_factory=list)                   # the adaptive-K pinned masks the live programs read (the last two)
    grant_cut: bool = False   # review N3: the offer's grant was CUT below the configured one (row width / KV pool / stock share): a 'grant' end is then a cut's end, not an empty stock
    grant_n: int = 0    # the grant the offer finally gave (rounds): a RUN that ends 'grant' at fewer rounds ended on a cut, not on an empty stock
    kv0: int = 0        # S-E1 B1 stock books: sum of every row's kv_allocated_len before / after the offer's reservation, committed at the offer
    kv1: int = 0
    committed0: int = 0
    tkey: tuple = ()    # v100-1224: the tail key of the composition that runs (its checkpoint interval: ``bounds_due``)


def _ak_card_cost(cur: Any, r: int) -> None:
    """§51: round ``r``'s card time (§45 stamps of the RUN driver: end - begin; the stamps' copy precedes the seq word, so the slot is
    complete once the round is consumed) -> the adaptive-K cost model of the run's frozen widths. No stamps (switch off / refused): nothing."""
    try:
        st = getattr(cur.ent.driver, "stamps", None)
        if st is None:
            return
        s_ns, e_ns = st.read(int(r))
        if not (e_ns > s_ns > 0):
            return
        cur.ak.note_run_cost(int(cur.bs), int(sum(int(w) for w in cur.ak_widths)), (e_ns - s_ns) / 1e6)
    except Exception:  # noqa: BLE001 -- an instrument feed never breaks the round
        pass


def _side_read_active() -> bool:
    """A PDCONC side read in flight (its target forward on the side thread, its finish on the scheduler thread between decode rounds):
    the chain's forward-count gate would see that finish -- a RUN never starts beside one."""
    fb = sys.modules.get("flliper.srt.layers.attention.flashinfer_backend")
    guard = getattr(fb, "_side_read_guard", None) if fb is not None else None
    if guard is None:
        return False
    try:
        return bool(guard())
    except Exception:  # noqa: BLE001
        return False


def _dcp_prebuilt(w: Any) -> bool:
    """§13 (230cy): the batch's last round really built a DCP verify index (``_cxxrun_dcp``); without a round of this batch (the lead
    path) whether the target takes the weighted uneven-DCP verify split at all -- ``_plan_sync_free`` alone (the pdflip profile default) is
    no prebuild."""
    v = w.__dict__.get("_cxxrun_dcp")
    if v is not None:
        return bool(v)
    if not getattr(w, "_plan_sync_free", False):
        return False
    fn = getattr(w, "_target_dcp_verify_backend", None)
    try:
        return bool(callable(fn) and fn() is not None)
    except Exception:  # noqa: BLE001
        return False


def _sampling_flags(batch: Any) -> Any:
    """The sampling part of a tail key from the batch (formhp_cxx_tail.CxxTail._sampling_key's host values; None = all greedy)."""
    si = getattr(batch, "sampling_info", None)
    if si is None or getattr(si, "is_all_greedy", True):
        return None
    # §25 (230dk under agent load: 380 key_unarmed + 132 no_chain rounds outside the RUN, lead "no armed wide tail key with a lead span for
    # bs 1 sampling (False, False, False, 1073741824, 1073741824)"): with the §15 selector-accept family the tail keys of sampling rounds are
    # ONE key per bs, ``("selacc",)`` (formhp_cxx_tail._sampling_key) -- the lead search compared the legacy flag tuple and never matched
    try:
        from flliper.srt.speculative.dflash_worker_v2 import _selacc_family_on as _fam
    except Exception:  # noqa: BLE001 -- unit context without the worker module: the same switch
        def _fam() -> bool:
            return os.environ.get("FLLIPER_FORMHP_SELACC_FAMILY", "1").strip().lower() not in ("0", "false", "off", "no")
    if _fam() and all(isinstance(getattr(si, a, None), torch.Tensor) for a in ("temperatures", "top_ks", "top_ps", "min_ps")):
        return ("selacc",)
    di = getattr(batch, "spec_info", None)
    return (bool(getattr(si, "need_top_k_sampling", False)), bool(getattr(si, "need_top_p_sampling", False)),
            bool(getattr(si, "need_min_p_sampling", False)), getattr(di, "max_top_k", None), getattr(di, "uniform_top_k_value", None))


def _variant_input(batch: Any) -> Any:
    """§15: the draft-input host values of the selector-accept variant as ``prepare_for_decode`` derives them from the requests (the RUN's
    reservation runs after the offer's checks): max(top_k, 1) and the uniform top-k (None when the rows differ)."""
    import types as _types

    ks = []
    for r in getattr(batch, "reqs", ()) or ():
        sp = getattr(r, "sampling_params", None)
        try:
            ks.append(int(getattr(sp, "top_k")))
        except Exception:  # noqa: BLE001
            return None  # review L1 (06.11.): never the LAST prepare_for_decode's values (another batch's variant) -- the caller refuses by name
    if not ks:
        return None
    return _types.SimpleNamespace(max_top_k=max(max(ks), 1), uniform_top_k_value=ks[0] if all(k == ks[0] for k in ks) else None)


def _swap_commit_pending(sw: Any) -> bool:
    """The cascade would flip at its next tick (a staged job, a part in commit, a pre-copied row part, a held wish)."""
    st = getattr(sw, "state", None)
    return bool(getattr(sw, "_run_commit_wanted", False) or getattr(sw, "_prerow", None) is not None
                or st in (getattr(sw, "STAGING_UP", object()), getattr(sw, "COMMITTING", object())))


def _track_rows_default(batch: Any) -> Any:
    """The requests' current mamba track rows (ping-pong slot of ``mamba_next_track_idx``): the scheduler's own rebuild."""
    from flliper.srt.managers.schedule_batch import set_mamba_track_indices_from_reqs

    set_mamba_track_indices_from_reqs(batch)
    return batch.mamba_track_indices


def _reserve_decode(block: int) -> int:
    """The derived per-round KV reserve of a DFlash decode round (write footprint + commit lag, mem_cache.common)."""
    try:
        from flliper.srt.mem_cache.common import get_alloc_reserve_per_decode

        return int(get_alloc_reserve_per_decode(alloc_len=int(block)))
    except Exception:  # noqa: BLE001 -- no server args (unit test): one block written + one in-flight round
        return 2 * int(block)


def _stop_ids(reqs: Sequence[Any]) -> List[int]:
    """The union of the requests' stop token ids (EOS, stop_token_ids, tokenizer eos / additional) -- the gate's early stop (the
    scheduler's own finish check stays the authority; overshoot rows are dropped there)."""
    ids: List[int] = []
    for req in reqs:
        sp = getattr(req, "sampling_params", None)
        if sp is not None and getattr(sp, "ignore_eos", False):
            continue
        for src in (getattr(sp, "stop_token_ids", None), getattr(req, "eos_token_ids", None)):
            for t in (src or ()):
                ids.append(int(t))
        tok = getattr(req, "tokenizer", None)
        if tok is not None:
            if getattr(tok, "eos_token_id", None) is not None:
                ids.append(int(tok.eos_token_id))
            for t in (getattr(tok, "additional_stop_token_ids", None) or ()):
                ids.append(int(t))
    out: List[int] = []
    for t in ids:
        if t not in out:
            out.append(t)
    return out


def _result_cls():
    from flliper.srt.managers.utils import GenerationBatchResult

    return GenerationBatchResult


def _key_name(k: tuple) -> str:
    """A tail key as the log names it: ``bs6/track=True/interval=256/narrow/sampling=selacc``-like, short."""
    try:
        return f"bs{k[0]}/track={k[1] if len(k) > 1 else '-'}/interval={k[2] if len(k) > 2 else '-'}/" + ("narrow" if len(k) > 3 and k[3] else "wide") + \
            (f"/sampling={k[4]}" if len(k) > 4 and k[4] is not None else "")
    except Exception:  # noqa: BLE001
        return str(k)


#: §56: per refusal reason, the distinct detail texts and how often each came (shared by every DfRun of the process)
NO_DETAILS: Dict[str, Dict[str, int]] = {}
NO_DETAIL_KEEP = 24
NO_DETAIL_LINES = 8


def no_detail_text(by: str, top: int = 3) -> str:
    """The most frequent details of refusal ``by`` as ``detail x n`` (the scheduler's DEFECT line)."""
    dd = NO_DETAILS.get(by) or {}
    if not dd:
        return "-"
    return " | ".join(f"{d or '-'} x{n}" for d, n in sorted(dd.items(), key=lambda kv: -kv[1])[:top])


class _Lens(tuple):
    """(grant, reserve, per-row logical limits) with the per-row PHYSICAL limits in ``phys`` (min(row width, track boundary), before the logical max_new_tokens term): the gate retires a
    row at its logical end and only the physical bound declines (formhp_round_loop.h, max_phys)."""

    phys: List[int] = []


def _torn_ends_it(exc: BaseException) -> None:
    """An error of the cascade switches the cascade off and the run goes on. Not so a COMMIT that broke off in the middle, or whose stamp a card refused: the cards' tables disagree behind it.
    Every other step of the exchange lets these two through and the server ends by name; a run that went on would compute with other experts than the ones it means."""
    if type(exc).__name__ in ("FormhpCommitTorn", "FormhpStampRefused", "FormhpTierMapDivergence"):
        raise exc


class DfRun:
    """The RUN stage of one DFlash worker (the Form B solo host). Accessors are injected (the CPU tests hand fakes)."""

    def __init__(self, worker: Any, tail_fn: Callable[[], Any], dff_fn: Callable[[], Any], window_fn: Callable[[], Any],
                 side_read_fn: Callable[[], bool] = _side_read_active, reserve_fn: Callable[[int], int] = _reserve_decode,
                 ple_fn: Optional[Callable[..., Any]] = None, ak_fn: Optional[Callable[[], Any]] = None,
                 track_fn: Optional[Callable[[Any], Any]] = None):
        self.w = worker
        self.track_fn = track_fn if track_fn is not None else _track_rows_default
        self.ple_fn = ple_fn if ple_fn is not None else self._ple_default
        self.ak_fn = ak_fn if ak_fn is not None else self._ak_default
        self._pler: Any = None
        self.tail_fn = tail_fn
        self.dff_fn = dff_fn
        self.window_fn = window_fn
        self.side_read_fn = side_read_fn
        self.reserve_fn = reserve_fn
        self.entries: Dict[tuple, RunEntry] = {}
        self.counts: Dict[str, int] = {}
        self._pause_moves: List[int] = []  # §21: the moves each RUN pause landed (FORMHP-SWAP-RUNCAD)
        self._said: set = set()
        self._next_pid = RUN_PID_BEGIN
        self.cur: Optional[RunState] = None
        self.lag = rr.default_lag()
        self.grant = rr.default_grant()
        self.disabled: Optional[str] = None
        self._len0: Optional[List[Tuple[int, int]]] = None        # qwen-1224: per row the lengths between which the running RUN's first round has to end (None = looked at)
        self._lag0 = 0                                               # .. what the requests may have had on the card beyond the host's count when it started
        self._len0_from: Optional[int] = None                        # .. the round the lengths are those in front of: the first round behind a change inside the RUN (None = the RUN's own first)
        self._rows_us: List[float] = []                              # .. and what the look in front of a RUN took (FORMHP-RUN-ROWS)
        self.offers = 0
        self.ends = 0
        self.rounds = 0

    # ---- refusals -------------------------------------------------------------------------------------------------------------
    def _no(self, by: str, detail: str = "") -> str:
        self.counts[by] = self.counts.get(by, 0) + 1
        # §56 (230dz: key_unarmed 367x, the line named only the first detail): every
        # DISTINCT detail of a reason is counted (module registry ``NO_DETAILS``, read by the scheduler's DEFECT line) and named at its first
        # occurrence (at most NO_DETAIL_LINES distinct ones per reason, then only counted)
        dd = NO_DETAILS.setdefault(by, {})
        dkey = detail if (detail in dd or len(dd) < NO_DETAIL_KEEP) else "(other details)"
        dd[dkey] = dd.get(dkey, 0) + 1
        if by not in self._said:
            self._said.add(by)
            logger.info("%s stage=run OFF by=%s%s (worker: today's round for this batch)", MARK, by, f" ({detail})" if detail else "")
        elif dd[dkey] == 1 and len(dd) <= NO_DETAIL_LINES:
            logger.info("%s stage=run OFF by=%s NEW DETAIL (%s) (distinct details of this reason so far: %d; counts in the DEFECT line)", MARK, by,
                        detail, len(dd))
        return by

    # ---- the offer --------------------------------------------------------------------------------------------------------------
    def offer(self, batch: Any):
        _lb = sys.modules.get("flliper.srt.formhp_pf2b_lbswap")
        if _lb is not None and (_lb.OUT or getattr(_lb, "RETURNING", None)):
            # formhp-pf2b-layerbound-1121: rows a layer-bound PF2b episode still holds go back before any decode round reads them.
            # (46) Z1B65 13c3a3a589: ... and the partner cards must have TAKEN THEIR LENT LAYERS BACK. This gate read OUT only; the guard of (38)
            # (formhp_pf2b_exec._lb_guard: OUT or RETURNING) covers a python forward, not the RUN. The first episode that ever reached its end with the
            # prompt (3 passes, END) put its rows back, and the RUN started 3 s later with the ROWS RETURN still unanswered ("tier=1 LEND",
            # no RETURN line on either card) -- 95 ms after the hand-back gate closed the 5090 raised 448 x Xid 13 "MMU Fault" + Xid 31, and the
            # host died in its next CUDA call (cuLaunchKernel below paged._door_extremes). ensure_back waits for the cards (unlend_wait_s) and ends the
            # server by name when they refuse; whether THIS was the fault's cause is what the next episode end measures.
            _lb.ensure_back("a decode batch")
        why46 = _pf2b_post_episode()
        if why46:
            return self._no(why46)
        w = self.w
        if self.disabled is not None:
            return self._no("disabled", self.disabled)
        if self.cur is not None:
            return self._no("key_unarmed", "a run is still open")
        if not (rr.stage_on() and dff_mod.stage_on()):
            return self._no("stage_off")
        if getattr(batch, "has_grammar", False):
            return self._no("grammar")
        if getattr(batch, "return_logprob", False):
            return self._no("logprob")
        if getattr(batch, "return_hidden_states", False):
            return self._no("hidden")
        if _dcp_prebuilt(w):
            return self._no("dcp_prebuild", "the verify took a prebuilt weighted-DCP index (not recorded)")
        gone = released_rows(batch)
        if gone:
            # formhp-leadops-fix-1108 (230v7u): a released row in the offered batch -- the round would read / write a req_to_token row that is no request's
            # any more. A DEFECT (the scheduler drops such rows before the launch: formhp_scheduler_hooks.drop_finished_before_launch), refused by name before
            # any side effect of the offer (no reclaim, no reservation)
            ROW_RELEASED_DEFECTS[0] += 1
            if ROW_RELEASED_DEFECTS[0] <= 8 or ROW_RELEASED_DEFECTS[0] % 64 == 0:
                logger.error("%s DEFECT row_released n=%d rows=%s of bs=%d (req_pool_idx None: finished=%s) -- the offer is refused, nothing reserved "
                             "(formhp-leadops-fix-1108)", MARK, ROW_RELEASED_DEFECTS[0], [(i, rid[:12]) for i, rid, _f in gone[:4]],
                             len(batch.reqs), [f for _i, _r, f in gone[:4]])
            return self._no("row_released", f"row {gone[0][0]} rid {gone[0][1][:12]} finished={gone[0][2]}")
        # S2b: sampling (the DFlash2 selector sample, temperature / top-k / top-p) is no refusal -- the armed sampling tail key carries
        # the accept + the round RNG (device counter word), the chained draft leaves the next selector sample in fixed buffers
        ct, dff = self.tail_fn(), self.dff_fn()
        if ct is None or dff is None:
            return self._no("key_unarmed", "tail / prep stage off")
        bs = int(batch.batch_size())
        same = self._same_batch(batch, ct, dff, bs)
        lead = None
        if isinstance(same, tuple):
            dff_key, tkey, te, de = same
        else:
            # §13.3: the batch changed (admission / finish / another key) -- its keys are armed at boot (CXXWARM): the run's first round
            # drafts with the LEAD (the recorded chained-draft span on the batch's own FutureMap rows), no Python round between
            got = self._lead_keys(batch, ct, dff, bs)
            if isinstance(got, str):
                # both paths refused: the name of the same-batch reason (prep refusal / chain), the lead's reason in the detail
                if same.startswith("prep refusal "):
                    name = same[len("prep refusal "):]
                elif same.startswith("chain"):
                    name = "no_chain"
                elif got.split(":")[0] in ("sampling_adjust", "ple_host"):
                    name = got.split(":")[0]
                else:
                    name = "key_unarmed"
                return self._no(name, f"{same}; lead: {got}")
            dff_key, tkey, te, de = got
            lead = True
        fp = tuple(getattr(te, "fingerprint", ()) or ())
        if fp:
            # a buffer the recordings read / write was re-allocated since the tail's last check (formhp_round_record.note_realloc): the
            # recorded programs point at freed memory -- today's round re-records the key first (its fingerprint gate)
            from flliper.srt.speculative import formhp_round_record as _rrec

            if int(fp[-1]) != int(_rrec.realloc_generation()):
                return self._no("key_unarmed", "a recorded buffer was re-allocated")
        if self.side_read_fn():
            return self._no("side_read")
        g = self.window_fn()
        swap = None
        if g is not None:
            r = g.run_refusal()
            if r:
                return self._no(str(r))
            # §13 (230bw: a swap job active 23 % of the time, 989c 15 %): the cascade is no refusal -- a commit that is due flips HERE,
            # at this boundary (round F-1's flip semantics of today's round start), then the run holds every further commit
            swap = g.swap_driver() if callable(getattr(g, "swap_driver", None)) else None
            if swap is not None:
                if _swap_commit_pending(swap):
                    swap.tick()
                if getattr(swap, "_prerow", None) is not None:
                    # §13.5 count: the post-wait copy ran 0 times in 989c (prerow=0/0, skips state:4743) and 230bw (0/0, state:41733), and
                    # the tick above flips a pending part -- left only for a tick that cannot advance (mid-round layer pass, disabled)
                    return self._no("swap_commit", "a pre-copied CPU-row part must flip at the next round boundary")
        if not ct._ensure_engine():
            return self._no("engine")
        m = getattr(w, "_solo_pool_mapper", None)
        if m is None or not getattr(m, "sync_free", False):
            return self._no("mapper")
        block = int(w.block_size)
        per = 2 * bs * block
        lag = int(self.lag)
        need = per * (lag + 1) + (bs * block if lead else 0)  # + the lead draft's translate
        # §17 (230df bs6 23:13-23:15: 112 RUNs ended "why=mapper" after ~13 rounds -- the host bound fell by 2 x bs x block per round
        # while the exact free count stayed high: "bound 37 -> exact 3627"; each restart cost ~32 ms of card time): the start reads the
        # exact count whenever the bound does not cover the FULL grant (one device read at a boundary that is drained anyway); the
        # reclaim still only covers the minimum ``need``
        # review s28 M2 (230dr, bs6: the top-up aimed at the MAXIMUM grant, computed before ``_lengths`` cut it -- every RUN start reclaimed ~5400
        # retained prefix draft rows the RUN never takes, whose next hits read zero-KV holes): the lengths first, the bound / top-up at grant_eff
        from flliper.srt.speculative import formhp_yarn_run as _yr

        lens = self._lengths(batch, bs, block, lag, tkey, off_static=_yr.has_static(de))
        if isinstance(lens, str):
            return self._no(lens)
        lag_tokens = max(0, int(lens[1]) - (int(lens[0]) + lag) * block)             # what the request may have on the card beyond the host's count (rounds not consumed yet)
        t_rows = time.perf_counter()
        wrong = "" if lead and getattr(ct, "last_fm", None) is None else self._rows_wrong(batch, te, ct.last_fm if lead else None, block, lag_tokens)
        us_rows = (time.perf_counter() - t_rows) * 1e6
        if wrong:
            self._wrong_row(wrong)
            return self._no("wrong_row", wrong)
        g_share = self._kv_share_grant(batch, block, lag, int(lens[1]) - (int(lens[0]) + lag) * block, int(lens[0]))
        if g_share < int(lens[0]):
            # the stock deeper than STOCK_FLOOR is cut to the pool's share (named, counted); the offer reserves g_share rounds
            rd_l = int(lens[1]) - (int(lens[0]) + lag) * block
            self._boundary("stock_share_cut", f"grant {int(lens[0])} -> {g_share}")
            try:
                from flliper.srt.speculative import formhp_decodeown as _do2

                _do2.note("stock_share_cut")
            except Exception:  # noqa: BLE001
                pass
            _old = lens
            lens = _Lens((g_share, rd_l + (g_share + lag) * block, lens[2]))
            lens.phys = list(getattr(_old, "phys", []))
        full = per * (int(lens[0]) + lag + 1) + (bs * block if lead else 0)
        # review M1 (review 07.11., B1 deepened the stock 64 -> 256 rounds): the retained-row top-up (§28) keeps its former target -- the 64-round depth -- instead of
        # following the deeper grant (bs3: 3240 -> 12456 slots: every RUN start freed thousands of retained draft rows, the next hit read zero-KV holes and the agents'
        # follow-up turns lost acceptance). The grant deeper than STOCK_FLOOR runs on the exact free count / the §17 mapper pause as before.
        top_cap = topup_target(per, int(lens[0]), lag, bs * block if lead else 0)
        m._drain_pending()
        if int(m._host_free_lb) < full:
            m._poll_snapshot()
            if int(m._host_free_lb) < full and _mapper_exact_on():
                why = self._mapper_boundary(m, need, top_to=top_cap if _mapper_topup_on() else 0)
                if why:
                    return self._no("mapper_bound", why)
            elif int(m._host_free_lb) < need:
                # §13.5: no Python round for a low bound -- the boundary does what today's round would do on its first translate above
                # the bound (one exact read, the LRU reclaim of the same policy), then the RUN starts with the exact free count; the gate
                # (mapper_lb / mapper_per_round) cuts the grant to the free space -- a shorter RUN, never a refusal
                why = self._mapper_boundary(m, need)
                if why:
                    return self._no("mapper_bound", why)
        grant_eff, reserve_run, lims = lens
        phys_lims = list(getattr(lens, "phys", []))
        rd0 = reserve_run - (grant_eff + lag) * block
        ent = self._entry((dff_key, tkey), bs, block, ct)
        if isinstance(ent, str):
            return self._no(ent)
        # §15 (sampling as data, design (b)): the key's selector-accept launch switched to THIS batch's variant (flags, top-k shape)
        if callable(getattr(ct, "switch_selacc", None)):
            vin = _variant_input(batch)
            # §24 (review L1 rest): a key WITH switchable launches never takes the stale spec_info as its variant input
            has_sw = bool(getattr(getattr(te, "rec", None), "switches", None))
            if vin is None and (has_sw or (len(tkey) > 4 and tkey[4] is not None)):
                return self._no("selacc_capture", "the batch's top-k values are not readable (no variant derived; review L1)")
            why = ct.switch_selacc(te, getattr(batch, "sampling_info", None), vin if vin is not None else getattr(batch, "spec_info", None))
            if why:
                return self._no(why, "the batch's selector-accept variant has no graph yet (captured by the Python round)")
        try:
            chain_ops, chain_keep = self.chain_ops(de, te)
        except ChainDtype as exc:
            return self._no("chain_dtype", str(exc))
        lead_ops: List[rl.Op] = []
        lead_keep: List[Any] = []
        if lead:
            # §13.3: the key's statics take THIS batch's rows / sampling tensors (the key was last armed on another batch -- at boot)
            tn1 = dict(zip(te.static_names, te.statics))
            rpi_now = getattr(batch, "req_pool_indices", None)
            if not isinstance(rpi_now, torch.Tensor) or tn1.get("req_pool_indices") is None or rpi_now.shape != tn1["req_pool_indices"].shape:
                return self._no("key_unarmed", "lead: the batch's rows do not fit the key's static")
            tn1["req_pool_indices"].copy_(rpi_now)
            si = getattr(batch, "sampling_info", None)
            for nm in ("temperatures", "top_ks", "top_ps", "min_ps"):
                src = getattr(si, nm, None) if si is not None else None
                dst = tn1.get(nm)
                if dst is None:
                    continue
                if not isinstance(src, torch.Tensor) or src.shape != dst.shape:
                    # qwen-1224 (found by the merge's reading): it was passed over in silence, and the RUN sampled with the figures of whoever had the key before
                    return self._no("key_unarmed", f"lead: the batch's {nm} ({tuple(src.shape) if isinstance(src, torch.Tensor) else src}) do not fit the key's static {tuple(dst.shape)}")
                dst.copy_(src)
            if getattr(ct, "last_fm", None) is None:
                return self._no("key_unarmed", "lead: no FutureMap seen yet (no decode round of this process)")
            try:
                lead_ops, lead_keep = self.lead_ops(batch, te, ct.last_fm)
            except RowReleased as exc:
                return self._no("row_released", str(exc))
            except ChainDtype as exc:
                return self._no("chain_dtype", str(exc))
        # §13 track crossing: the run may cross ONE mamba track boundary per row (the gate stops before the second); the track rows the
        # crossing round writes are the requests' current ones (the host flips the ping-pong index from the result, lagged)
        tn0 = dict(zip(te.static_names, te.statics))
        if tn0.get("mamba_track_indices") is not None:
            rows_now = self.track_fn(batch)
            st_tr = tn0["mamba_track_indices"]
            if rows_now is None or tuple(rows_now.shape) != tuple(st_tr.shape) or rows_now.dtype != st_tr.dtype:
                return self._no("track_rows", "the requests' track rows do not fit the key's static")
            st_tr.copy_(rows_now)
        # formhp-yarnstage-run-1108: the rows' staged-YaRN offsets into the prep key's static (stream-ordered copy_ on the forward stream; no RUN
        # runs): the recorded verify prep adds them, so a stage >= 2 row rotates exactly as in the Python round
        why_off = _yr.offer_copy(de, batch)
        if why_off:
            return self._no("rope_stage", why_off)
        _projection.before_run(batch)   # FORMHP-PROJECTION: the seats' strengths, in the same place and for the same reason (no RUN runs)
        # the round number = the mapper epoch; the lead draft is round F-1's chained draft: it takes a fresh epoch (as today's redraft)
        F = int(m._epoch) + (1 if lead else 0)
        ak_ops, ak_keep, ak_rt = [], [], None
        if len(tkey) > 3 and tkey[3]:
            got = self._ak_ops(bs, block, batch)
            if isinstance(got, str):
                return self._no("adaptk", got)
            ak_ops, ak_keep, ak_rt = got
        ple = self.ple_fn(batch, bs, block, te, F)
        if isinstance(ple, str):
            return self._no(ple.split(":")[0], ple)
        plan = None
        plan_base = 0
        if g is not None:
            try:
                plan_base = int(g.rt._cursor.round) - F
                plan = g.run_plan(ent.words.addr(0), plan_base, int(ct.ring.ring), ent.driver.L)
            except Exception as exc:  # noqa: BLE001
                return self._no("program", f"window plan: {exc}")
        try:
            # the round: chain -> window pre -> prep -> PLE post + note -> AK row mask -> verify -> PLE disarm -> window post -> tail
            verify_part = [*lead_ops, *chain_ops, *de.prep, *(ple.pre if ple is not None else ()), *ak_ops, *de.verify,
                           *(ple.post if ple is not None else ())]
            body, wkeep = rr.full_round_body(plan, verify_part, list(te.program.ops))
            keep = [*wkeep, chain_keep, lead_keep, de.keep, de.statics, te.program.keep, te.rec, te.statics, te.outs, ent.words, ak_keep,
                    ple.keep if ple is not None else None]
            ent.driver.install(ent.pid, body, keep=keep)
        except rl.RoundLoopUnavailable as exc:
            return self._no("program", str(exc).splitlines()[0])
        if wrong is None:
            # qwen-1224: the last round's chained draft was still on the card when the offer began. The offer's own work has taken longer than that; what is left of it is waited for: the RUN could not start before it
            t_rows = time.perf_counter()
            wrong = self._rows_wrong(batch, te, ct.last_fm if lead else None, block, lag_tokens, wait_s=ROWS_WAIT_S)
            us_rows += (time.perf_counter() - t_rows) * 1e6
            self.counts["rows_late" if wrong is not None else "rows_unread"] = self.counts.get("rows_late" if wrong is not None else "rows_unread", 0) + 1
        self._rows_line(us_rows)
        if wrong:
            self._wrong_row(wrong)
            return self._no("wrong_row", wrong)
        # the KV pre-reservation (the last side effect: everything that can refuse has refused by now)
        # S-E1 B1 stock books: what the requests held before / after this reservation and their committed lengths (``end`` closes the account)
        kv0 = sum(int(r.kv_allocated_len) for r in batch.reqs)
        committed0 = sum(int(r.kv_committed_len) for r in batch.reqs)
        try:
            batch.spec_info.prepare_for_decode(batch, reserve_override=reserve_run)
        except Exception as exc:  # noqa: BLE001 -- the reservation stays with the requests (freed at finish)
            # §13.5: a full pool is a shorter grant, not a Python round -- prepare_for_decode mutates nothing before its allocation
            # succeeded (the failed attempt evicted the tree as far as it could); the grant shrinks to what the pool can pay now
            g2 = self._kv_short_grant(batch, block, lag, rd0, grant_eff)
            if g2 is None:
                try:
                    from flliper.srt.speculative import formhp_decodeown as _do1

                    _do1.note("kv_reserve_refused")
                except Exception:  # noqa: BLE001
                    pass
                return self._no("kv_reserve", f"{type(exc).__name__}: {exc}")
            try:
                batch.spec_info.prepare_for_decode(batch, reserve_override=rd0 + (g2 + lag) * block)
            except Exception as exc2:  # noqa: BLE001
                return self._no("kv_reserve", f"{type(exc2).__name__}: {exc2} (after {type(exc).__name__}, grant {grant_eff} -> {g2})")
            self._boundary("kv_short_grant", f"grant {grant_eff} -> {g2}: {type(exc).__name__}")
            try:
                from flliper.srt.speculative import formhp_decodeown as _do0

                _do0.note("kv_short_grant")
            except Exception:  # noqa: BLE001
                pass
            grant_eff = g2
        kv1 = sum(int(r.kv_allocated_len) for r in batch.reqs)
        # formhp-ropelazy-1108 (review-cxxselftest-1108 HOCH): the RUN's reach is known HERE -- every row's kv_allocated_len after the reservation is
        # the end the gate never lets it pass. The lazy RoPE cos/sin rows up to it (+ margin, + the staged offset) are filled now, on this (forward)
        # stream, before driver.start's engine.order(): no Python forward fills them inside the RUN. One int comparison unless a chunk edge is crossed.
        from flliper.srt.speculative import formhp_rope_event as _rope_ev

        max_len = [min(int(req.kv_allocated_len), int(lim)) for req, lim in zip(batch.reqs, lims)]
        # the PHYSICAL bound of every row (never below its logical one): the only bound that still ends the RUN when the row's logical end passes (S-E1 "finished without a RUN end")
        max_phys = [max(int(ml), min(int(req.kv_allocated_len), int(ph))) for req, ml, ph in zip(batch.reqs, max_len, phys_lims or lims)] if _length_leave_on() else []
        # formhp-yarnstage-run-1108 (review ropelazy-1108 (3)): the staged cache's need per row, EXCLUSIVE gate bound - 1 + OFF[stage] (a top-stage row at
        # ctx would otherwise be "uncovered" by the page-rounded kv_allocated_len taken as a position)
        why_rope = _rope_ev.fill_for_run(w, batch, where="offer", row_ends=[max(a, b) for a, b in zip(max_len, max_phys)] if max_phys else max_len)
        if why_rope:
            return self._no("rope_fill", why_rope)
        _yr.arm_rows(batch.reqs, block, lag)   # the in-RUN crossing thresholds of this composition's rows (host ints on the requests)
        try:   # the stock depth this RUN really got (FE decodeown component grant_eff: p50 / p90 per window)
            from flliper.srt import feature_effect as _fe_mod

            _fe_mod.observe("decodeown", float(grant_eff), "grant_eff")
        except Exception:  # noqa: BLE001
            pass
        drv = ent.driver
        ids = _stop_ids(batch.reqs)
        drv.set_stop_ids(ids if len(ids) <= rl.GATE_MAX_STOP else [])
        if len(ids) > rl.GATE_MAX_STOP:
            self.counts["stop_ids_overflow"] = self.counts.get("stop_ids_overflow", 0) + 1
        drv.set_max_len(max_len, max_phys)
        drv.gate.reserve = block * (lag + 1)
        if lead:  # the lead draft's translate (Python's mapper bookkeeping of a draft round), booked before the gate's bound
            m._alloc_ub_total += bs * block
            m._host_free_lb -= bs * block
            self.counts["lead_runs"] = self.counts.get("lead_runs", 0) + 1
        drv.gate.mapper_lb = int(m._host_free_lb)
        drv.gate.mapper_per_round = per
        self._lag0 = lag_tokens
        self._len0, self._len0_from = self._first_lengths(batch.reqs, block), None                  # qwen-1224: between these the first round's lengths lie (:meth:`_first_round_right`)
        _rebuild.first_round(True)                                                # .. and until somebody looked, no page goes to the disk store
        self.cur = RunState(ent=ent, batch=batch, plan=plan, g=g, m=m, ct=ct, te=te, de=de, bs=bs, block=block, per_round=per, first=F, grant_n=int(grant_eff), grant_cut=int(grant_eff) < int(self.grant), plan_base=plan_base, tkey=tuple(tkey), pins=([ak_keep[0]] if ak_ops else []), gen=int(drv.gate.gen), delta=0, delta_latest=0,
                            keep=[body, keep], ple=ple, ak=ak_rt, swap=swap, kv0=kv0, kv1=kv1, committed0=committed0,
                            ak_widths=(list(ak_keep[-1]) if ak_rt is not None and ak_keep and isinstance(ak_keep[-1], list) else None),
                            ak_keys=(list(getattr(ak_rt, "_run_keys", None) or []) or None) if ak_rt is not None else None)
        if g is not None:
            _wrong_sum.run_round(plan_base + F, batch, block)     # FORMHP-WRONG-SUM: who is in the rounds that begin here
        if swap is not None:
            swap._run_commit_wanted = False
            swap._run_hold_commit = True
            swap._run_cadence = True  # §14: RUN rounds keep the record cadence of the captured decode path
            # formhp-nohalt-1120: the exchange's flip goes out at a round head of THIS run without a pause -- it needs the run's driver (the post words)
            # and the engine-round -> cursor offset of its window plan (None without a window plan: no stamp, the pause way)
            swap._run_drv = drv
            swap._run_plan_base = int(plan_base) if g is not None else None
        ent.starts += 1
        self.offers += 1
        ent.last_used = self.offers  # review M4 (06.11.): the LRU of the RUN slots counts STARTS, stamped here after every refusal
        if "on" not in self._said:
            self._said.add("on")
            logger.info("%s stage=run ON (worker contract: whole DFlash round = chain + window + prep %d ops + PLE %s + AK %s + verify + "
                        "tail %d ops (sampling key %s); lag=%d grant<=%d; FLLIPER_FORMHP_CXXLOOP_RUN / FLLIPER_FORMHP_CXXRUN_FULL)", MARK,
                        len(de.prep), f"{len(ple.pre)}+{len(ple.post)} ops" if ple is not None else "-",
                        "narrow" if ak_ops else "-", len(te.program.ops), "yes" if (len(tkey) > 4 and tkey[4] is not None) else "no", lag,
                        self.grant)
        for tag, on in (("ple", ple is not None), ("ak", bool(ak_ops)), ("sampling", len(tkey) > 4 and tkey[4] is not None)):
            if on:
                self.counts[f"runs_{tag}"] = self.counts.get(f"runs_{tag}", 0) + 1
        try:  # §50: no adaptive-K window period may span this RUN
            _akrt = self.ak_fn()
            if _akrt is not None and callable(getattr(_akrt, "run_started", None)):
                _akrt.run_started()
        except Exception:  # noqa: BLE001 -- an instrument feed
            pass
        return drv, ent.pid, F, grant_eff

    # ---- S-E1 step 2: the successor composition inside the RUN ----------------------------------------------------------------------------
    def switch(self, batch: Any, dead: Sequence[int], join: Any = None) -> Any:
        """Worker contract ``cxxrun_switch`` (formhp_round_run_sched._leave_step): the successor program of the running composition -- the rows in ``dead`` leave, the
        prepared batch ``join`` joins -- composed and installed LIVE by :mod:`formhp_df_switch`. A plan (``batch`` ``rows`` ``pid`` ``keep`` ``left`` ``joined`` ``order``
        ``adopt``) or a refusal text ``switch_*: detail`` (named, counted; the RUN ends for the finished row as before)."""
        _lb = sys.modules.get("flliper.srt.formhp_pf2b_lbswap")
        if _lb is not None and (_lb.OUT or getattr(_lb, "RETURNING", None)):   # (46) OUT or RETURNING, as in offer()
            _lb.ensure_back("a decode batch")   # formhp-pf2b-layerbound-1121: rows a layer-bound PF2b episode still holds go back before any decode round reads them
        from flliper.srt.speculative import formhp_df_switch as _sw

        return _sw.compose(self, batch, dead, join)

    def fresh_limits(self, req: Any, batch: Any, block: int, tkey: tuple, off_static: bool) -> Optional[Tuple[int, int]]:
        """v100-1224: (logical, physical) end of a row of the running RUN, counted from where the host sees it NOW, inside the K/V it holds -- what the offer computes, without its reservation. None = it
        may go no further than it may already (or its next Python step has to look at it: a stage of the staged YaRN)."""
        one = types.SimpleNamespace(reqs=[req], token_to_kv_pool_allocator=getattr(batch, "token_to_kv_pool_allocator", None))
        lens = self._lengths(one, 1, int(block), int(self.lag), tkey, off_static=off_static)
        if isinstance(lens, str):
            return None
        have = int(req.kv_allocated_len)
        ml = min(have, int(lens[2][0]))
        return ml, max(ml, min(have, int((getattr(lens, "phys", None) or lens[2])[0])))

    def bounds_due(self, batch: Any, dead: Any = ()) -> bool:
        """v100-1224: a row is about to end the RUN at its SECOND checkpoint, and the host has turned to the row for it since (it passed the first): a switch to the same rows gives the card that row and the RUN
        goes on. Asked once a consumed round, a few ints a row. Near = the rounds a switch needs (composed ahead of the engine, lagged by the gate) and some to spare."""
        cur = self.cur
        if cur is None or cur.batch is not batch or not bounds_fresh_on():
            return False
        k = cur.tkey
        interval = int(k[2]) if len(k) > 2 and k[1] and k[2] else 0
        if interval <= 0:
            return False
        g, near = cur.ent.driver.gate, int(cur.block) * (int(self.lag) + BOUNDS_NEAR_ROUNDS)
        for i, req in enumerate(batch.reqs):
            end = int(g.max_phys[i]) or int(g.max_len[i])
            if i in dead or (end + 1) % interval:
                continue
            c = int(req.kv_committed_len)
            if end - c <= near and (c // interval + 2) * interval - 1 > end:
                return True
        return False

    @staticmethod
    def _note_ended(cur: "RunState", r: int) -> None:
        """qwen-1226: round ``r`` came back, everything in front of it is processed. A request that ended there stays a row until a change that was composed WITHOUT it, and a change on its way was composed some rounds ago, with
        it: the card computes on in its row, the host's count stands still. Which round was the last it counted."""
        for q in cur.batch.reqs:
            if id(q) not in cur.ended and _host_stopped(q):
                cur.ended[id(q)] = r - 1

    def _activate(self, cur: "RunState", gen: int, at: int) -> None:
        """The first consumed round of a successor composition: the run state follows it (tail / prep entry, PLE plan, adaptive-K state, row count, the batch ``end`` relays
        for, the mapper epoch shift) and the lead draft's translate (bs x block draft-window slots at the successor's first round) is booked."""
        c = cur.comps.pop(int(gen))
        rows = {id(q) for q in c["batch"].reqs}
        cur.ended = {k: n for k, n in cur.ended.items() if k in rows}
        cur.te, cur.de, cur.ple, cur.ak, cur.bs, cur.per_round = c["te"], c["de"], c["ple"], c["ak"], int(c["bs"]), int(c["per_round"])
        cur.ak_widths, cur.ak_keys, cur.batch, cur.delta, cur.gen = c["ak_widths"], c["ak_keys"], c["batch"], int(c["delta"]), int(gen)
        if self._len0 is None:
            # qwen-1225: every change inside a RUN is looked at like its start (rows that left or joined, the same rows with new bounds): the successor's first round reads its lengths and last tokens
            # from the composition before. All rounds in front of ``at`` are consumed, so the requests' own lengths are the ones it has to go on from.
            self._len0_from, self._lag0 = int(at), 0
        # (still open = the change came before the RUN's first round was consumed: the successor's rows in its order, the rounds nobody consumed are allowed for as at the start)
        self._len0 = self._first_lengths(cur.batch.reqs, cur.block, {k: int(at) - 1 - n for k, n in cur.ended.items()})
        cur.tkey = tuple(c.get("tkey") or cur.tkey)
        lead = int(c.get("lead_n", 0))
        cur.m._alloc_ub_total += lead
        cur.m._host_free_lb -= lead
        self.counts["switch_activated"] = self.counts.get("switch_activated", 0) + 1
        try:
            from flliper.srt.speculative import formhp_decodeown as _do

            _do.note("switch_activated")
        except Exception:  # noqa: BLE001
            pass

    def _boundary(self, name: str, detail: str = "") -> None:
        """A boundary act that replaced a refusal (§13.5): counted, logged at 1 / 10 / 100 / ... (the boot shows its effect)."""
        n = self.counts[name] = self.counts.get(name, 0) + 1
        if n in _BOUNDARY_LOG_AT:
            logger.info("%s stage=run boundary %s n=%d%s (no Python round: the RUN starts after it)", MARK, name, n,
                        f" ({detail})" if detail else "")

    def _mapper_boundary(self, m: Any, need: int, reclaim: bool = True, top_to: int = 0) -> str:
        """The draft-window mapper's bound at the RUN boundary: one exact read of the free count (the mapper's exact section -- what
        today's round does on its first translate above the bound) and, if the exact count is short too, the LRU reclaim of the same
        policy (shortfall, sweep S // 8, live windows last). '' = the bound now covers ``need``; else the reason (an exhausted pool:
        today's round would raise the same exhaustion error)."""
        lb0 = int(m._host_free_lb)

        topped = [0]

        def body():
            short = int(need) - int(m._free_count)
            if short > 0 and reclaim:
                m._reclaim(short)
            # §28: at a RUN start (no run open) the RETAINED rows top the free count up to the run's whole grant -- the run then needs no
            # mapper pause and no "why=mapper" end; never a live window row (reclaim_retained)
            if reclaim and int(top_to) > int(m._free_count) and callable(getattr(m, "reclaim_retained", None)):
                topped[0] = int(m.reclaim_retained(int(top_to) - int(m._free_count)))
            return max(0, short) if reclaim else 0

        try:
            short = m._exact_section(body)
        except Exception as exc:  # noqa: BLE001 -- the pool is exhausted (the reclaim's own error)
            return f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}"
        lb1 = int(m._host_free_lb)
        if topped[0]:
            self.counts["mapper_topup"] = self.counts.get("mapper_topup", 0) + 1
            self.counts["mapper_topup_slots"] = self.counts.get("mapper_topup_slots", 0) + int(topped[0])
            _run_mapper_fe("topup", 1)
            _run_mapper_fe("topup_slots", topped[0])
        if short:
            self._boundary("mapper_reclaim", f"bound {lb0} -> exact {lb1} after reclaiming >= {short} slots (+{topped[0]} retained to the "
                                             f"grant {top_to}), need {need}")
        else:
            self._boundary("mapper_exact", f"bound {lb0} -> exact {lb1} (+{topped[0]} retained to the grant {top_to}), need {need}")
        if lb1 < need:
            return f"exact free {lb1} < need {need} after the reclaim"
        return ""

    def _kv_short_grant(self, batch: Any, block: int, lag: int, rd: int, grant: int) -> Optional[int]:
        """The largest grant g < ``grant`` whose reservation (rd + (g + lag) blocks per row, page-rounded) the pool can pay now; None when
        not even one round fits (a full pool: today's round and its retract path take over)."""
        alloc = getattr(batch, "token_to_kv_pool_allocator", None)
        if alloc is None:
            return None
        try:
            from flliper.srt.mem_cache.common import payable_size

            pay = int(payable_size(alloc))
        except Exception:  # noqa: BLE001
            return None
        page = int(getattr(alloc, "page_size", 1) or 1)

        def cost(g: int) -> int:
            tot = 0
            for req in batch.reqs:
                cur = int(req.kv_allocated_len)
                nxt = max(cur, (int(req.kv_committed_len) + rd + (g + lag) * block + page - 1) // page * page)
                tot += nxt - cur
            return tot

        # review (re-review 07.11.): cost(g) never falls with g -- the largest g in [1, grant) the pool pays by bisection (was a linear walk)
        lo, hi = 1, int(grant) - 1
        if hi < lo or cost(lo) > pay:
            return None
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if cost(mid) <= pay:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def _kv_share_grant(self, batch: Any, block: int, lag: int, rd: int, grant: int) -> int:
        """S-E1 B1 (condition 07.11.: the 256-round stock must not tip the KV payability at bs6 with long contexts): the stock deeper than the
        former 64 rounds may take at most ``FLLIPER_FORMHP_CXXRUN_STOCK_SHARE`` (default 0.25) of what the pool can pay now -- the rest stays for admission
        and prefill. Never below min(grant, 64): a pool too small for the share runs the former depth, the former behaviour, counted. Returns the grant."""
        if grant <= STOCK_FLOOR:
            return grant
        alloc = getattr(batch, "token_to_kv_pool_allocator", None)
        if alloc is None:
            return grant
        try:
            from flliper.srt.mem_cache.common import payable_size

            pay = int(payable_size(alloc))
        except Exception:  # noqa: BLE001 -- unreadable: the offer's own reservation path (and _kv_short_grant) decides
            return grant
        page = int(getattr(alloc, "page_size", 1) or 1)
        share = int(pay * _stock_share())

        def cost(g: int) -> int:
            tot = 0
            for req in batch.reqs:
                cur = int(req.kv_allocated_len)
                nxt = max(cur, (int(req.kv_committed_len) + rd + (g + lag) * block + page - 1) // page * page)
                tot += nxt - cur
            return tot

        if cost(grant) <= share:
            return grant
        # review N2: cost(g) never falls with g -- the largest g in [STOCK_FLOOR, grant) with cost(g) <= share by bisection (was a linear walk, up to 0.4 ms per RUN start)
        lo, hi = STOCK_FLOOR, int(grant) - 1
        if hi < lo or cost(lo) > share:
            return STOCK_FLOOR
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if cost(mid) <= share:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def _lengths(self, batch: Any, bs: int, block: int, lag: int, tkey: tuple, off_static: bool = False):
        """(grant, reserve_override, per-row limit) or a refusal name. See the module docstring (lengths / KV). ``off_static``: the prep key carries
        the staged-YaRN offset static (formhp_yarn_run) -- a stage >= 2 row may then run in the RUN."""
        w = self.w
        rd = int(self.reserve_fn(block))
        L = max(0, rd - block)  # the commit lag: round F-1 is still in flight (its result is processed after the RUN started)
        # the req_to_token row width minus one page: prepare_for_decode rounds the reservation up to whole pages
        page = int(getattr(getattr(batch, "token_to_kv_pool_allocator", None), "page_size", 1) or 1)
        width = int(w.model_runner.req_to_token_pool.req_to_token.shape[1]) - (page - 1)
        track = bool(tkey[1]) if len(tkey) > 1 else False
        interval = int(tkey[2]) if len(tkey) > 2 and tkey[2] else 0
        grant = int(self.grant)
        try:
            from flliper.srt.speculative import formhp_decodeown as _dow

            if _dow.demand_waiting() and _stock_floor_waiting_on():
                # review M2 (review 07.11.): the held stock lowers the admission's available_size (PrefillAdder) beyond the RUN's end -- with requests waiting the grant
                # stays at the former 64 rounds (~6 % of the 5090 pool at bs6 otherwise)
                grant = min(grant, STOCK_FLOOR)
                _dow.note("stock_floor_waiting")
        except Exception:  # noqa: BLE001
            pass
        lims: List[int] = []
        phys: List[int] = []
        why = None
        reserve_g = block * (lag + 1)  # the gate's reserve (drv.gate.reserve): it ends the run when nsl + reserve > max_len
        # formhp-yarnstage-run-1108: with the offset static the staged geometry applies whatever the brake switch says (the block-end bound and
        # the crossing threshold are the fix, not the brake); without it only the brake (d6c1a99d7) bounds / refuses
        from flliper.srt.speculative import formhp_yarn_run as _yr

        off_static = bool(off_static) and _yr.static_active()
        geo = _yr.geometry() if off_static else _rope_stage_geometry()
        for req in batch.reqs:
            c = int(req.kv_committed_len)
            lim = width
            sp = getattr(req, "sampling_params", None)
            mx = getattr(sp, "max_new_tokens", None) if sp is not None else None
            tb = None
            if track and interval > 0:
                # §13: ONE boundary above the HOST's count may be crossed, by the round in flight or inside the run (both write the row the host names now); the second may not: its row is the
                # other ping-pong slot, and the host turns to that one only behind the first. nemochonk-1224: this counted from the length the card MAY have reached (c + L) and so skipped a boundary
                # less than one block above c: the run crossed two into one row, and the finished request gave the tree the other one -- the state at the end of its prompt, a whole answer old,
                # under the name of the last boundary. The next question then went on from it (the Qwen's lists of 24 marks: the fourth copied from the second).
                tb = (c // interval + 2) * interval - 1
                lim = min(lim, tb)
            sb = None
            if geo is not None:
                # formhp-ropelazy-fix-1108 (review ropelazy-1108, HOCH, vorbestehend): staged YaRN (yarn_staged) shifts a stage-f row's mRoPE
                # positions by OFF[f] HOST-side (forward_batch_info: request_offsets -> pinned H2D). The RUN's recorded verify prep cannot carry
                # that copy (formhp_record_reads HostInputFence refuses host -> cuda), its key (bs, block, graph key) knows no stage, and no
                # static refreshes an offset at offer / join: a recorded prep is a ZERO-delta prep. A stage >= 2 row in a RUN therefore reads
                # block-1 rows at its unshifted positions -- wrong rotation, no error. And the stage CROSSING (retract_rope_crossings) runs
                # only in update_running_batch, which loop_step skips while a RUN owns the batch: a stage-1 row crossing ``original`` inside
                # a RUN reads block 2's rows as block 1. So: a stage >= 2 row is refused by name (today's round carries the offset), a row
                # below the top stage is bounded PHYSICALLY at its block end (positions < stage x original; the gate ends the RUN before it,
                # the next Python step's crossing check fires: n + lookahead >= stage x original). Lifted when the offset is a device static
                # of the key (own order). FLLIPER_FORMHP_CXXRUN_ROPE_STAGE_GUARD=0 = off (default ON).
                # formhp-yarnstage-run-1108: lifted where the prep key carries the offset as a device static (off_static): the stage >= 2 row
                # runs in the RUN (offer / join copy its OFF[f] into the static); the block-end bound stays (positions < stage x original), and a
                # row already at its in-RUN crossing threshold is refused and flagged -- the next update_running_batch crosses it at once
                st = int(getattr(req, "rope_stage", 1) or 1)
                if st >= 2 and not off_static:
                    _yr.note_brake(req)
                    why = "rope_stage"
                    break
                if st < int(geo[1]):
                    sb = st * int(geo[0])
                    lim = min(lim, sb)
                    if off_static:
                        ca = _yr.cross_at(req, block, lag)
                        if ca is not None and _yr.host_len(req) >= ca:
                            # review yarnstage-run-1108 (1c): refused by name WITHOUT the crossing flag -- the Python rounds carry the row to its own
                            # crossing (n + lookahead >= stage x original, update_running_batch) exactly as without a RUN; the flag would force a
                            # full re-prefill (>= original tokens) of a request that may finish inside the remaining band (cross_margin - lookahead)
                            _yr.note_offer_refusal(req)
                            why = "rope_stage"
                            break
            if c + L + (lag + 1) * block > lim:
                why = ("track_boundary" if tb is not None and lim == tb else
                       "rope_stage" if sb is not None and lim == sb else "length")
                break
            phys.append(lim)       # before the logical max_new_tokens term: the physical row bound (width / track boundary)
            grant = min(grant, (width - c - rd) // block - lag)
            if mx is not None and _length_grant_on():
                # §18 (230dg: 1333 ``length`` refusals -- every request end ran its last (lag + 1) x block tokens as Python rounds with two
                # run transitions): max_new_tokens is a LOGICAL end, not a write bound -- the row may run into it inside the RUN; the gate
                # ends the run in the round whose lagged length reaches it (max_len = end + reserve - 1), the rounds still in flight
                # overshoot by at most lag rounds (their tokens are dropped by the scheduler's own finish check, as after a stop id; their
                # KV writes stay inside the reservation); only the hard bounds (row width, track boundary) refuse
                m_end = len(getattr(req, "origin_input_ids", ()) or ()) + int(mx)
                if c >= m_end:
                    why = "length"
                    break
                lim = min(lim, m_end + reserve_g - 1)
            elif mx is not None:
                m_end = len(getattr(req, "origin_input_ids", ()) or ()) + int(mx)
                if c + L + (lag + 1) * block > m_end:
                    why = "length"
                    break
                lim = min(lim, m_end)
            lims.append(lim)
        if why is not None:
            return why
        if grant < MIN_GRANT:
            return "length"
        out = _Lens((grant, rd + (grant + lag) * block, lims))
        out.phys = phys
        return out

    def _entry(self, key: tuple, bs: int, block: int, ct: Any):
        ent = self.entries.get(key)
        if ent is not None:
            return ent.dead if ent.dead else ent  # review M4: no LRU stamp for an offer that may still be refused
        pid = self._next_pid
        if pid >= RUN_PID_END:
            # §15 (230dc: ``no_slot`` 70x -- every (prep key, tail key) pair took one of the 12 RUN slots for good): the least
            # recently started entry that is not running gives its slot up (the program is installed at every offer anyway)
            cur = self.cur.ent if self.cur is not None else None
            live = set(self.cur.sw_pids) if self.cur is not None else set()    # S-E1 step 2: the slots this RUN's switches installed stay
            cands = [e for e in self.entries.values() if e is not cur and e.pid not in live]
            if not cands:
                held = ", ".join(f"{e.pid}:{e.key}" for e in sorted(self.entries.values(), key=lambda x: x.pid))
                self._no_slot_line(held)
                return "no_slot"
            old = min(cands, key=lambda e: e.last_used)
            del self.entries[old.key]
            pid = old.pid
            self.counts["slot_recycled"] = self.counts.get("slot_recycled", 0) + 1
            if self.counts["slot_recycled"] in _BOUNDARY_LOG_AT:
                logger.info("%s stage=run slot recycled n=%d pid=%d from key=%s (last start at offer %d) for key=%s (%d RUN slots %d..%d, "
                            "least recently started first)", MARK, self.counts["slot_recycled"], pid, old.key, old.last_used, key,
                            RUN_PID_END - RUN_PID_BEGIN, RUN_PID_BEGIN, RUN_PID_END - 1)
        else:
            self._next_pid += 1
        from flliper.srt.speculative import formhp_round_record as rrec

        drv = rr.RunDriver(ct.engine, ct.ring, rows=bs, block=block, on_round=lambda o: None, lag=self.lag, grant=self.grant, spec="dflash",
                           rank=int(getattr(ct, "rank", 0)), L=getattr(ct.engine, "lib", None))
        if drv.disabled:
            return "program"
        ent = RunEntry(key=key, pid=pid, driver=drv, words=rrec._PinnedRing(1, int(ct.ring.ring)), last_used=0)  # stamped at its start
        self.entries[key] = ent
        return ent

    def _no_slot_line(self, held: str) -> None:
        if "no_slot_line" not in self._said:
            self._said.add("no_slot_line")
            logger.error("%s stage=run no_slot: every RUN program slot is held by the running entry -- holders %s", MARK, held)

    # ---- which keys: the same batch as the last engine round, or a changed one (the LEAD path) ---------------------------------
    def _same_batch(self, batch: Any, ct: Any, dff: Any, bs: int):
        """(prep key, tail key, tail entry, prep entry) when the batch's last round was an engine tail round of an armed key whose chained
        block is valid for THIS batch; else the reason (the caller tries the lead path)."""
        w = self.w
        prev = w.__dict__.get("_cxxrun_prev")
        if prev is None:
            return "no verify start of the batch's last round seen"
        dff_key, dff_by = prev
        if dff_by:
            return f"prep refusal {dff_by}"
        tkey = getattr(ct, "last_engine_key", None)
        if tkey is None:
            return "the batch's last round ran the tail in Python"
        te = ct.entries.get(tkey)
        if te is None or te.state != "armed" or te.program is None or te.outs is None:
            return "tail key not armed"
        if int(tkey[0]) != bs or int(dff_key[0]) != bs:
            return f"bs {bs} vs tail {tkey[0]} / prep {dff_key[0]}"
        de = dff.entry(dff_key)
        if de is None:
            return "prep self-test not passed for this key"
        st = w.__dict__.get("_draft_chain")
        if st is None or getattr(st, "mode", "off") != "armed":
            return "chain not armed"
        from flliper.srt.speculative import dflash_draft_chain as _dc

        why = _dc.gate_consume(st.pending, draft_input=getattr(batch, "spec_info", None), reqs=batch.reqs, bs=_dc.real_bs(batch, bs),
                               fwd_seq=int(w.__dict__.get("_fwd_seq", 0)) + 1, early_draft=True)
        if why is not None:
            return f"chain gate {why}"
        if not self._same_sampling(batch, tkey):
            # a greedy batch and a sampling one have recordings of their own (pd-v100: the lead path always looked at this, this one only at the number of rows)
            self._wrong_row(f"the batch samples {_sampling_flags(batch)}, the last round's recording is {_key_name(tkey)}")
            return "the last round's recording is of another sampling"
        made = getattr(st.pending, "outs_of", None)
        if made is None:
            # the round that wrote this token did not go through a recording (it went past the tail, which would have forgotten the key): whose outputs hold the lengths, nobody says
            return "the chain token names no recording"
        if made is not te:
            # qwen-1224 (FORMHP-RUN-WRONG-ROW): the batch's last round left its lengths and bonus tokens in ANOTHER recording's outputs; this one's are an earlier batch's. The lead path takes them from the requests' rows
            self._wrong_row(f"the batch's last round ran the recording {_key_name(getattr(made, 'key', None))}, the last Python round {_key_name(tkey)}")
            return "the batch's last round was another recording's"
        return dff_key, tkey, te, de

    @staticmethod
    def _same_sampling(batch: Any, tkey: tuple) -> bool:
        return getattr(batch, "sampling_info", None) is None or _sampling_flags(batch) == (tkey[4] if len(tkey) > 4 else None)

    def _wrong_row(self, what: str) -> None:
        """qwen-1224: a RUN would have gone on from another request's length. Never seen where the code is right; the boot's check asks for 0 of these lines."""
        WRONG_ROWS[0] += 1
        self.counts["wrong_row"] = self.counts.get("wrong_row", 0) + 1
        logger.error("FORMHP-RUN-WRONG-ROW n=%d %s -- no RUN goes on from there (its rounds would read and write another request's positions)", WRONG_ROWS[0], what)

    def _rows_line(self, us: float) -> None:
        """The first RUN's look and every 256th: that it happens, how often it found the card busy, what it costs."""
        self._rows_us.append(us)
        n = self.counts.get("rows_read", 0) + self.counts.get("rows_unread", 0)
        if n == 1 or len(self._rows_us) >= 256:
            v, self._rows_us = sorted(self._rows_us), []
            logger.info("FORMHP-RUN-ROWS looked at in front of a RUN: %d read (%d of them at the offer's end), %d with a round still on the card, wrong=%d; %.0f us in the middle, %.0f at the most (lengths, last tokens and "
                        "request rows of the recording against the requests' own); and %d first rounds behind their start, %d behind a change inside a RUN", self.counts.get("rows_read", 0), self.counts.get("rows_late", 0), self.counts.get("rows_unread", 0),
                        WRONG_ROWS[0], v[len(v) // 2], v[-1], self.counts.get("rows_first", 0), self.counts.get("rows_switch", 0))

    @staticmethod
    def _card_stands(src: torch.Tensor) -> bool:
        """Nothing is under way on the forward stream (the offer runs on it): a read costs microseconds and sees what the last round left."""
        return bool(src.is_cuda) and bool(torch.cuda.current_stream().query())

    def _rows_wrong(self, batch: Any, te: Any, fm: Any, block: int, lag_tokens: int, wait_s: float = 0.0) -> Optional[str]:
        """qwen-1224 (FORMHP-RUN-WRONG-ROW): '' or why the lengths and last tokens the RUN's first round goes on from are not the requests' own; None = not read. ``fm`` = the FutureMap whose rows the lead copies; None = the RUN chains
        on ``te``'s persistent outputs. The host knows a request's length up to the rounds it has not consumed (``lag_tokens``), and that is what is held against the card's figure: the position the RUN writes at. Where
        the host has consumed them all, the last token has to be the request's, too: a length that fits by chance does not pass.

        One read of a few integers, only while the card stands (``wait_s``: it is given so long to come to it): with a round on it the read would stand the scheduler for the rest of that round. Where it was not read, the
        first round's own result tells (:meth:`_first_round_right`)."""
        src, last = (fm.new_seq_lens_buf, fm.output_tokens_buf) if fm is not None else (te.outs[5], te.outs[4])
        try:
            end = time.perf_counter() + wait_s
            while not self._card_stands(src):
                if time.perf_counter() >= end:
                    return None
                time.sleep(0.0001)
            got, toks = src.tolist(), last.tolist()
            rows = dict(zip(getattr(te, "static_names", None) or (), getattr(te, "statics", None) or ())).get("req_pool_indices") if fm is None else None      # (the lead writes them anew)
            rows = rows.tolist() if isinstance(rows, torch.Tensor) else None
        except Exception as exc:  # noqa: BLE001 -- unreadable: the first round's result is looked at
            logger.debug("%s rows not read: %s", MARK, exc)
            return None
        self.counts["rows_read"] = self.counts.get("rows_read", 0) + 1
        where = "request row" if fm is not None else "recording " + _key_name(getattr(te, "key", None))
        mine = [int(r.req_pool_idx) for r in batch.reqs]
        if rows is not None and [int(x) for x in rows[: len(mine)]] != mine:
            return f"the {where} works on the request rows {rows}, the batch's are {mine}"
        for i, req in enumerate(batch.reqs):
            j, want = int(req.req_pool_idx) if fm is not None else i, int(req.kv_committed_len)
            n, out = int(got[j]), getattr(req, "output_ids", None)
            if not want - block <= n <= want + lag_tokens + 2 * block + 2:
                return f"row {i} of {len(batch.reqs)} rid {str(getattr(req, 'rid', '?'))[:20]}: the {where} says {n} tokens, the request has {want}"
            if out is not None and len(out) and n == want == len(getattr(req, "origin_input_ids", ()) or ()) + len(out) - 1 and int(toks[j]) != int(out[-1]):
                return f"row {i} of {len(batch.reqs)} rid {str(getattr(req, 'rid', '?'))[:20]}: the {where} goes on behind token {int(toks[j])}, the request's last is {int(out[-1])} (both at {n} tokens)"
        return ""

    def _lead_keys(self, batch: Any, ct: Any, dff: Any, bs: int):
        """§13.3: the keys of a CHANGED batch from the batch itself (armed at boot by CXXWARM) or a refusal name: the tail key (bs, track,
        interval, wide, sampling flags) with a recorded chained-draft span, a PASSED prep key of the same bs, the verify-start facts the
        prep stage would check (sampling adjustments, a host-staged PLE round)."""
        w = self.w
        st = w.__dict__.get("_draft_chain")
        if st is None or getattr(st, "mode", "off") != "armed":
            return "no_chain: chain not armed"
        try:
            from flliper.srt.speculative.dflash_worker_v2 import round_adjust_noop
        except Exception:  # noqa: BLE001 -- unit context without the worker module
            round_adjust_noop = None
        si = getattr(batch, "sampling_info", None)
        if round_adjust_noop is not None and not round_adjust_noop(si, _penalties_mod.active() is not None):   # v100-1224: a penalty is none of them, the rounds do not count it -- or their recordings do
            return "sampling_adjust"
        stage = w.__dict__.get("_cxxrun_ple")
        if stage is not None and not getattr(stage, "autonomous", False):
            return "ple_host"
        fm = getattr(ct, "last_fm", None)      # nemochonk-1224: "" = no penalty in the batch; else its rounds run on the recordings that apply and count them; a new request's seat is written here
        ptag = _penalties_mod.run_tag(batch, getattr(fm, "output_tokens_buf", None))
        if ptag is None:
            return "penalty_seat: a request is new in its seat beside a penalty and no FutureMap was seen yet: the next round by itself writes it"
        samp = _sampling_flags(batch)
        # §56 (230dz: key_unarmed 367x + no_chain 59x in 3 min of agent load, every batch change): CXXWARM arms ONLY narrow keys (the masked adaptive-K
        # form: narrow = data, the widths are the controller's fresh choice at the run start -- ``_ak_ops`` below), so the old filter
        # ``not narrow`` could never match; a narrow key records the same chained-draft span (``e.lead``) and the offer arms its row mask
        # as for the same-batch path. The key whose narrowness matches the adaptive-K runtime goes first, the other form is the fallback.
        at_bs = [(k, e) for k, e in ct.entries.items() if int(k[0]) == bs and (k[5] if len(k) > 5 else "") == ptag.lstrip("/")]
        armed = [(k, e) for k, e in at_bs if e.state == "armed" and e.program is not None and e.outs is not None]
        by_samp = [(k, e) for k, e in armed if (k[4] if len(k) > 4 else None) == samp]
        cand = [(k, e) for k, e in by_samp if getattr(e, "lead", None)]
        if not cand:
            have = ", ".join(f"{_key_name(k)}[{e.state}{'' if getattr(e, 'lead', None) else ',no_lead'}]" for k, e in at_bs) or "none"
            return (f"key_unarmed: no armed tail key with a lead span for bs {bs} sampling {samp}: keys at bs={len(at_bs)} armed={len(armed)} "
                    f"sampling_match={len(by_samp)} with_lead=0 (have: {have})")
        want_narrow = self._lead_wants_narrow()
        cand.sort(key=lambda ke: bool(len(ke[0]) > 3 and ke[0][3]) != want_narrow)
        tkey, te = cand[0]
        de = next((e for k, e in dff.entries.items() if int(k[0]) == bs and e.state == "pass"), None) if hasattr(dff, "entries") else None
        dk = next((k for k, e in dff.entries.items() if e is de), None) if de is not None else None
        if de is None:
            return f"key_unarmed: no passed prep key for bs {bs}"
        return dk, tkey, te, de

    def _lead_wants_narrow(self) -> bool:
        """§56: the adaptive-K runtime runs the masked (narrow-as-data) form -> the narrow key is the batch's own key at a run start."""
        try:
            rt = self.ak_fn()
            return bool(rt is not None and getattr(rt, "_masked_on", False))
        except Exception:  # noqa: BLE001 -- unreadable: the narrow form (the only one CXXWARM arms)
            return True

    def lead_ops(self, batch: Any, te: Any, fm: Any, src: Optional[Sequence[Any]] = None, scratch: Any = None, epoch_shift: int = 0
                 ) -> Tuple[List[rl.Op], List[Any]]:
        """§13.3: the first round's prologue of a run after a batch change (all F_FIRST_ONLY): the batch's own FutureMap rows (the lengths
        and bonus its last round / its prefill published) into the tail's persistent nsl64 / bonus64 (the round's chain copies take them
        from there) and into the chained-draft span's inputs, the span's per-round words one epoch back on their own ring slot, then the
        span itself -- the draft of this round, as round F-1's chained draft would have made it.
        S-E1 step 2 (the successor composition inside a RUN): ``src[i]`` = (nsl pointer, bonus pointer) of a SURVIVING row's last round (the previous composition's
        persistent outputs, int64 device addresses) instead of its FutureMap row (None = the FutureMap row: a joined request). ``scratch`` = two int64 [rows] tensors:
        when the previous composition's outputs ARE this key's outputs (same key, a permuted gather) every source is first copied to scratch -- a gather in place would
        overwrite a source row another row still reads. ``epoch_shift`` = the successor's mapper-epoch shift (+1 per switch): the span's words one epoch back."""
        lead = te.lead
        nsl64, bonus64 = te.outs[5], te.outs[4]
        b_in, n_in = lead.get("bonus"), lead.get("nsl")
        if b_in is None or n_in is None:
            raise ChainDtype("lead: span inputs missing")
        need_fm = any(src is None or src[i] is None for i in range(len(batch.reqs)))
        sl = tok = None
        if need_fm:
            if fm is None:
                raise ChainDtype("lead: FutureMap missing")
            sl, tok = fm.new_seq_lens_buf, fm.output_tokens_buf
            if sl.dtype != torch.int64 or tok.dtype != torch.int64:
                raise ChainDtype("lead: FutureMap / outputs not int64")
        if nsl64.dtype != torch.int64 or bonus64.dtype != torch.int64:
            raise ChainDtype("lead: FutureMap / outputs not int64")
        if n_in.dtype != torch.int64 or b_in.dtype not in (torch.int64, torch.int32) or not (b_in.is_contiguous() and n_in.is_contiguous()):
            raise ChainDtype(f"lead: span inputs {b_in.dtype} / {n_in.dtype}")
        ops: List[rl.Op] = []
        F1 = rl.F_FIRST_ONLY
        bsz = b_in.element_size()
        n = len(batch.reqs)
        rows: List[Tuple[int, int]] = []     # per row: (nsl source address, bonus source address)
        for i, req in enumerate(batch.reqs):
            if src is not None and src[i] is not None:
                rows.append((int(src[i][0]), int(src[i][1])))
            else:
                r = getattr(req, "req_pool_idx", None)
                if r is None:   # formhp-leadops-fix-1108: named, never int(None)
                    raise RowReleased(f"lead: row {i} rid {str(getattr(req, 'rid', '?'))[:12]} has no req_pool_idx (released)")
                r = int(r)
                rows.append((int(sl.data_ptr()) + 8 * r, int(tok.data_ptr()) + 8 * r))
        keep_extra: List[Any] = []
        if scratch is not None:
            sn, sb = scratch
            if sn.dtype != torch.int64 or sb.dtype != torch.int64 or sn.numel() < n or sb.numel() < n:
                raise ChainDtype("lead: scratch rows")
            for i, (a_n, a_b) in enumerate(rows):
                ops.append(rl.Op(rl.OP_D2D, a=int(sn.data_ptr()) + 8 * i, b=a_n, n=8, flags=F1, name="lead.gather_nsl"))
                ops.append(rl.Op(rl.OP_D2D, a=int(sb.data_ptr()) + 8 * i, b=a_b, n=8, flags=F1, name="lead.gather_bonus"))
            rows = [(int(sn.data_ptr()) + 8 * i, int(sb.data_ptr()) + 8 * i) for i in range(n)]
            keep_extra = [sn, sb]
        for i in range(n):
            a_n, a_b = rows[i]
            ops.append(rl.Op(rl.OP_D2D, a=int(nsl64.data_ptr()) + 8 * i, b=a_n, n=8, flags=F1, name="lead.nsl64"))
            ops.append(rl.Op(rl.OP_D2D, a=int(bonus64.data_ptr()) + 8 * i, b=a_b, n=8, flags=F1, name="lead.bonus64"))
            ops.append(rl.Op(rl.OP_D2D, a=int(n_in.data_ptr()) + 8 * i, b=a_n, n=8, flags=F1, name="lead.nsl"))
            # a token id is >= 0 and < 2^31: its int32 is the low half of the int64 (little endian)
            ops.append(rl.Op(rl.OP_D2D, a=int(b_in.data_ptr()) + bsz * i, b=a_b, n=bsz, flags=F1, name="lead.bonus"))
        prog = te.program.ops
        for op in prog[: int(lead["words"])]:  # the words of the recording, one epoch back, on a ring slot no round in flight uses
            k = rl.Op(op.kind, a=op.a, b=(int(op.b) - 1 + int(epoch_shift)) & 0xFFFFFFFFFFFFFFFF if op.kind == rl.OP_STAGE64 else op.b, n=op.n,
                      flags=int(op.flags) | F1, ring_stride=op.ring_stride, user=op.user, name=f"lead.{op.name}", shift=4)
            ops.append(k)
        for op in prog[int(lead["i0"]): int(lead["i1"])]:
            ops.append(rl.Op(op.kind, a=op.a, b=op.b, n=op.n, flags=int(op.flags) | F1, ring_stride=op.ring_stride, user=op.user,
                             tag=op.tag, name=f"lead.{op.name}", shift=op.shift))
        return ops, [nsl64, bonus64, b_in, n_in, sl, tok, *keep_extra]

    # ---- PLE / adaptive K parts of the round ---------------------------------------------------------------------------------
    def _ple_default(self, batch: Any, bs: int, block: int, te: Any, first_round: int):
        stage = self.w.__dict__.get("_cxxrun_ple")
        if stage is None:
            return None
        from flliper.srt.speculative import formhp_ple_run as pr

        if self._pler is None:
            self._pler = pr.PleRun()
        tn = dict(zip(te.static_names, te.statics))
        rows = tn.get("req_pool_indices")
        if rows is None:
            return "ple_shape: no static request rows"
        runner = self.w.target_worker.model_runner
        return self._pler.plan(stage, getattr(runner, "req_to_token_pool", None), rows, self.w._draft_block_tokens_buf[:bs], block,
                               first_round, seq_base=getattr(self, "_ple_seq_base", None), record=getattr(self, "_ple_record", True))

    def _ak_default(self) -> Any:
        from flliper.srt.speculative import formhp_adaptive_k_rt as akrt

        return akrt.for_worker(self.w)

    def _ak_ops(self, bs: int, block: int, batch: Any = None):
        """A narrowed adaptive-K key: the run's widths (frozen for the run) as the verify row mask, H2D per round from a fixed pinned
        buffer before the verify (the recorded tail reads it in its accept and resets it to all ones). Or a refusal detail.
        §22: in the masked form (narrow = data, every width is the same key) the widths are the controller's FRESH choice at this start
        (``run_widths``), not the last Python round's -- that one stayed frozen across back-to-back runs and locked width 1."""
        rt = self.ak_fn()
        widths = None
        if rt is not None and batch is not None and getattr(rt, "_masked_on", False) and callable(getattr(rt, "run_widths", None)):
            widths = rt.run_widths(batch, bs)
        if widths is None:
            widths = self.w.__dict__.get("_cxxrun_ak")
        if rt is None or widths is None or len(widths) != bs:
            return "no frozen widths for this batch"
        from flliper.srt.speculative import formhp_verify_rowmask as rowmask

        if all(int(x) >= block for x in widths):
            return [], [list(widths)], rt  # §15: a wide run of the masked key -- the mask is all ones at rest, nothing to arm
        arm = rt.arm
        rows = int(arm.rows)
        if bs * block > rows:
            return "window wider than the row mask"
        from flliper.srt.formhp_capture_gate import gated_pin_if

        host = self._ak_pin_take(rows, bool(arm.masks[0].is_cuda), gated_pin_if)
        if host is None:
            return "no free pinned row mask (a successor never allocates pinned memory inside a RUN)"
        rowmask.fill_host_mask(host, widths, block)
        ops = [rl.Op(rl.OP_H2D, a=int(mk.data_ptr()), b=int(host.data_ptr()), n=rows, name="ak.rowmask") for mk in arm.masks]
        return ops, [host, list(widths)], rt

    def _ak_pin_take(self, rows: int, is_cuda: bool, gated_pin_if: Any) -> Any:
        """S-E1 step 2: the narrowed adaptive-K row mask lives in a pinned host buffer the round's H2D reads. A pinned allocation (cudaHostAlloc) inside a RUN would stall
        against the engine thread's launches, so the offer (RUN start, a boundary) fills a pool of three; a successor composition takes one the live programs do not read
        (the running and the pending one use two) and never allocates (None = refusal)."""
        pool = self.__dict__.setdefault("_ak_pins", [])
        cur = getattr(self, "cur", None)
        busy = {id(t) for t in (cur.pins if cur is not None else [])}
        for t in pool:
            if id(t) not in busy and int(t.numel()) == int(rows):
                return t
        if cur is not None:
            return None      # (L3) never a buffer of another size, never an allocation inside a RUN; a pool of another size is refilled only at an offer
        if any(int(t.numel()) != int(rows) for t in pool):
            pool.clear()
        while len(pool) < 3:
            pool.append(gated_pin_if(is_cuda, torch.zeros, rows, dtype=torch.int8, what="formhp_df_run._ak_ops"))
        busy = set()
        return pool[0]

    @staticmethod
    def chain_ops(de: Any, te: Any) -> Tuple[List[rl.Op], List[Any]]:
        """§9.3: the D2D copies that chain round R-1's device outputs into round R's statics (first ops of the round body)."""
        nsl64, bonus64 = te.outs[5], te.outs[4]
        dn = dict(zip(de.static_names, de.statics))
        tn = dict(zip(te.static_names, te.statics))
        ops: List[rl.Op] = []

        def d2d(dst: Optional[torch.Tensor], src: Optional[torch.Tensor], name: str, need: bool = True) -> None:
            if dst is None or src is None:
                if need:
                    raise ChainDtype(f"{name}: missing ({'dst' if dst is None else 'src'})")
                return
            if dst.dtype != src.dtype or dst.numel() != src.numel() or not dst.is_contiguous() or not src.is_contiguous():
                raise ChainDtype(f"{name}: {tuple(src.shape)} {src.dtype} -> {tuple(dst.shape)} {dst.dtype}")
            ops.append(rl.Op(rl.OP_D2D, a=int(dst.data_ptr()), b=int(src.data_ptr()), n=int(src.numel()) * src.element_size(),
                             name=f"chain.{name}"))

        d2d(dn.get("seq_lens"), nsl64, "prep.seq_lens")
        d2d(dn.get("bonus_tokens"), bonus64, "prep.bonus_tokens")
        d2d(dn.get("req_pool_indices"), tn.get("req_pool_indices"), "prep.req_pool_indices")
        if "mamba_track_indices" in dn:
            d2d(dn.get("mamba_track_indices"), tn.get("mamba_track_indices"), "prep.mamba_track_indices")
        d2d(tn.get("prefix_lens"), nsl64, "tail.prefix_lens")
        d2d(tn.get("seq_lens_pre_verify"), nsl64, "tail.seq_lens_pre_verify", need=False)
        d2d(tn.get("seq_lens"), nsl64, "tail.seq_lens")
        return ops, [nsl64, bonus64]

    # ---- per consumed round (lagged) --------------------------------------------------------------------------------------------
    def result(self, batch: Any, out: Any) -> Any:
        cur = self.cur
        if cur is None:
            raise RuntimeError(f"{MARK}: cxxrun_result without an open run")
        og = int(getattr(out, "gen", 0) or 0)
        self._note_ended(cur, int(out.round))
        if og and og != cur.gen and og in cur.comps:
            self._activate(cur, og, int(out.round))          # S-E1 step 2: the first consumed round of a successor composition: te / de / ple / ak / bs / batch / epoch delta follow it
        if cur.g is not None:
            _wrong_sum.run_round(int(out.round) + cur.plan_base, cur.batch, cur.block)
        m = cur.m
        n = cur.per_round
        # the armed tail's host bookkeeping exactly (formhp_cxx_tail._engine_round), minus the snapshot poll (stream work)
        m._epoch = int(out.round) + cur.delta + 1
        # §13.5: round R was a DECODE round (epoch R, begin_decode_round): its rows are the live windows for every later reclaim (the
        # boundary's and a prefill forward's) -- without this a reclaim after a RUN took the running requests' windows as retained rows
        m._decode_epoch = int(out.round) + cur.delta
        m._alloc_ub_total += n
        m._host_free_lb -= n
        if not cur.mapper_asked and _mapper_exact_on() and _boundary_pause_on() \
                and int(m._host_free_lb) < _mapper_pause_need(cur.ent.driver, int(out.round), int(self.lag), n) \
                and callable(getattr(cur.ent.driver, "request_pause", None)):
            # §17: the host bound would end the run within ~lag rounds of the engine (it books 2 x bs x block per round, the real use is
            # far lower): a pause at the next round boundary reads the exact count and the gate goes on with it -- no run end
            cur.mapper_asked = True
            _ask_pause(cur.ent.driver)
        if cur.g is not None and cur.plan is not None:
            cur.plan["engine_round"] = int(out.round)  # §25: the GRAPHCLOCK ring slot of this round (the plan is the run's own dict)
            ev = cur.g.run_lagged(cur.plan)
            if ev:
                cur.ent.driver.request(ev)
        for rec in (getattr(cur.te, "rec", None), getattr(cur.de, "rec", None)):
            if rec is not None and callable(getattr(rec, "apply_host_sets", None)):
                rec.apply_host_sets()
        self.w._selector_sample = getattr(cur.te, "selector_after", None)
        if cur.ple is not None:
            cur.ple.on_round(int(out.round))
        if cur.ak is not None:  # the recorded accept reset the row mask on the device (formhp_cxx_tail._engine_round does the same)
            cur.ak.arm.armed = False
            cur.ak.narrowed = False
            if cur.ak_widths is not None and cur.ak_keys is not None and callable(getattr(cur.ak, "note_run_round", None)):
                cur.ak.note_run_round(cur.ak_keys, cur.ak_widths)  # §22: the scheduler's on_verify_complete_cpu of this round learns it
                if callable(getattr(cur.ak, "note_run_cost", None)):
                    _ak_card_cost(cur, int(out.round))
        if cur.swap is not None:
            # §13: the cascade ticks per consumed round (planning, staging grants, PREPARE / acks); its commit entries are held -- a held
            # commit asks for the run's end at the next round boundary, where end() flips it
            try:
                # formhp-v100-bpfix-1106: tick_run = tick(grant=True) whose missing pair plan goes to the plan thread (this is the ring
                # consumer: an inline plan here is the engine's back-pressure wait -- 230v5i bp_ms 40-48 at 63 ms per inline plan)
                _tr = getattr(cur.swap, "tick_run", None)
                if callable(_tr):
                    _tr()
                else:
                    cur.swap.tick(grant=True)
            except Exception as exc:  # noqa: BLE001 -- the cascade disables itself on its own errors; never the round's
                _torn_ends_it(exc)
                logger.warning("%s swap tick in a RUN round raised %s: %s", MARK, type(exc).__name__, exc)
            _lr = sys.modules.get("flliper.srt.formhp_lend_rows")   # nemochonk-422b-1225: the 5090's free room goes to experts in a RUN, too
            if _lr is not None:
                _lr.grow_in_run()
                if _lr.rows_must_go():
                    cur.ent.driver.request("room")      # another program needs what lent experts have: they go back at a round of the scheduler's own, and the next RUN begins
            _pl = sys.modules.get("flliper.srt.formhp_partner_lend")   # nemochonk-422b-1225: ... and the partner cards' lent rows (a RUN is a decode with nothing waiting)
            if _pl is not None:
                _pl.tick(False, int, True)
            if getattr(cur.swap, "_run_commit_wanted", False) and not cur.swap_asked:
                cur.swap_asked = True
                if _boundary_pause_on() and callable(getattr(cur.ent.driver, "request_pause", None)):
                    # §14: the commit IN the run -- the engine stops at the next round it has not begun, the scheduler thread commits
                    # there (``boundary``), the run goes on with the same program; no run end, no new offer
                    _ask_pause(cur.ent.driver)
                else:
                    cur.ent.driver.request("swap")
        fm = getattr(cur.ct, "last_fm", None)
        if fm is not None and hasattr(fm, "_publish_fresh"):
            fm._publish_fresh = True
        if self._len0 is not None:
            self._first_round_right(cur, out)
        cur.rounds += 1
        self.rounds += 1
        return _result_cls()(logits_output=None, next_token_ids=out.tokens, accept_lens=out.commit, can_run_cuda_graph=True,
                             speculative_num_draft_tokens=cur.block, new_seq_lens=out.nsl)


    def _first_lengths(self, reqs: Sequence[Any], block: int, uncounted: Optional[Dict[int, int]] = None) -> List[Tuple[int, int]]:
        """Between which lengths a row is behind the round that is looked at. ``uncounted``: id of a request that has ended -> the rounds in front of that one which the card computed for it and the host did not count, a block
        each at most (for a request that runs there are none: the bounds are the same as ever)."""
        n = [int(r.kv_committed_len) for r in reqs]
        return [(k - block, k + int(self._lag0) + (3 + max(0, (uncounted or {}).get(id(r), 0))) * block + 2) for k, r in zip(n, reqs)]

    def _first_looked_at(self) -> None:
        """.. and the disk store may go on, unless a change was composed meanwhile whose first round nobody has looked at."""
        self._len0 = self._len0_from = None
        _rebuild.first_round(bool(getattr(getattr(self, "cur", None), "comps", None)))

    def _first_round_right(self, cur: "RunState", out: Any) -> None:
        """qwen-1224 (FORMHP-RUN-WRONG-ROW): the first round of a RUN came back; its rows' lengths against the requests' own at the start. The check in front of the RUN (:meth:`_rows_wrong`) does not look while the card
        still computes; this one always does. A row that is somewhere else has read another request's cells, and this round and those behind it have written into positions that are not its own: into pages the tree hands to
        the next conversation, or into another one's. So nobody goes on from here: the RUN's requests end with an error, nothing of theirs goes into the tree, no further RUN starts in this process, and tree, page lists and
        the copies in host RAM are made anew before anybody gets a place (``formhp_pool_rebuild.wrong_cells``)."""
        want = self._len0
        if len(want) != len(cur.batch.reqs):
            self._first_looked_at()
            return
        try:
            got = [int(x) for x in out.nsl.tolist()[: len(want)]]
        except Exception as exc:  # noqa: BLE001 -- a stand-in without lengths
            logger.debug("%s first round's lengths not read: %s", MARK, exc)
            self._first_looked_at()
            return
        start = int(cur.first) if self._len0_from is None else int(self._len0_from)
        ahead = max(0, int(getattr(out, "round", 0) or 0) - start) * int(cur.block)          # rounds of the RUN in front of this one that nobody consumed (a switch came first)
        bad = [i for i, (n, (lo, hi)) in enumerate(zip(got, want)) if not lo <= n <= hi + ahead]
        if not bad:
            what = "rows_first" if self._len0_from is None else "rows_switch"
            self.counts[what] = self.counts.get(what, 0) + 1
            self._first_looked_at()
            return
        i, which = bad[0], "the RUN's first round" if self._len0_from is None else f"round {start}, the first behind a change inside the RUN,"
        self._len0 = self._len0_from = None
        self._wrong_row(f"row {i} of {len(want)} rid {str(getattr(cur.batch.reqs[i], 'rid', '?'))[:20]}: {which} says {got[i]} tokens, the request had {want[i][0]} to {want[i][1] + ahead} (recording "
                        f"{_key_name(getattr(cur.te, 'key', None))}; every row, the request's count / the card's length: "
                        f"{' '.join(f'{int(r.kv_committed_len)}/{n}' + ('(ended)' if _host_stopped(r) else '') for r, n in zip(cur.batch.reqs, got))}); the RUN's requests end with an error, no RUN starts any more")
        self.disabled = "a RUN went on from another request's length (FORMHP-RUN-WRONG-ROW)"
        for r in cur.batch.reqs:
            _end_without_a_trace(r)
        try:
            cur.ent.driver.request("wrong_row")
        except Exception:  # noqa: BLE001 -- the gate ends it at the rows' own end
            pass
        if not _rebuild.wrong_cells(f"a decode RUN computed at another request's position ({got[i]} tokens where the request had {want[i][0]} to {want[i][1] + ahead})"):
            raise RuntimeError("FORMHP-RUN-WRONG-ROW: K/V was written at another request's position and it cannot be taken out here (FORMHP-POOL-REBUILD is off, or did not empty the host arenas at the boot): the server ends, "
                               "so that nobody is given those cells")

    def cancel(self, batch: Any) -> None:
        """The driver refused to start after the offer (named by the scheduler): the offer is void, nothing ran."""
        cur, self.cur = self.cur, None
        self._first_looked_at()
        if cur is not None:
            self._swap_release(cur)

    def boundary(self, batch: Any, r: int) -> None:
        """§14: round ``r`` waits at its pause, every round before it is consumed -- the scheduler thread's boundary between r - 1 and r,
        exactly as at a Python round boundary: the held commit flips HERE (landings + tier-map edit on the engine's stream before round r,
        the CPU rows, the COMMIT record before round r's window reaches the peers), then the run goes on (the caller resumes)."""
        cur = self.cur
        if cur is None:
            return
        if cur.mapper_asked:
            cur.mapper_asked = False
            self._mapper_refresh(cur, int(r))
        sw = cur.swap
        cur.swap_asked = False
        if sw is None or not getattr(sw, "_run_commit_wanted", False):
            return
        sw._run_commit_wanted = False
        sw._run_hold_commit = False
        sw._last_commit_moves = None
        sw._run_pause_commit = True  # §21: a part at this pause lands the whole staged job (the card waits here anyway)
        _job0 = getattr(sw, "job", None)
        # formhp-nospare-b5-1113 (review A1): the commit form of the job this pause lands -- RUNCAD reads part_ms / card_ms by form (flip = a table flip; inplace = the in-place pair
        # form: device-to-device copies from the LAND's buffer; plain = the old pair commit landing from the mailbox)
        _form = ("inplace" if getattr(_job0, "inplace_form", False) else ("flip" if getattr(_job0, "flip", False) else "plain")) if _job0 is not None else "none"
        t0 = time.perf_counter()
        try:
            sw.tick()
        except Exception as exc:  # noqa: BLE001 -- the cascade disables itself on its own errors
            _torn_ends_it(exc)
            logger.warning("%s swap boundary tick (round %d, inside the run) raised %s: %s", MARK, int(r), type(exc).__name__, exc)
        finally:
            sw._run_hold_commit = True
            sw._run_pause_commit = False
        ms = (time.perf_counter() - t0) * 1e3
        mv = getattr(sw, "_last_commit_moves", None)
        if mv is not None:
            pmv = self.__dict__.setdefault("_pause_moves", [])
            pmv.append(int(mv))
            if len(pmv) > 256:
                del pmv[:128]
            self.__dict__.setdefault("_pause_form_ms", []).append((_form, float(ms)))   # formhp-nospare-b5-1113: part_ms of this pause, by form
            if len(self._pause_form_ms) > 256:
                del self._pause_form_ms[:128]
            prf = self.__dict__.setdefault("_pause_round_form", {})
            prf[int(r)] = _form
            if len(prf) > 512:
                for _k in sorted(prf)[:256]:
                    prf.pop(_k, None)
        n = self.counts["run_boundary_commits"] = self.counts.get("run_boundary_commits", 0) + 1
        if n in _BOUNDARY_LOG_AT or n % 64 == 0:
            self._runcad_line(cur, sw, n)
        if n in _BOUNDARY_LOG_AT:
            logger.info("%s stage=run boundary commit n=%d round=%d tick_ms=%.1f (the swap COMMIT inside the RUN at a paused round boundary: "
                        "no run end; FLLIPER_FORMHP_CXXRUN_PAUSE)", MARK, n, int(r), ms)

    def _runcad_by_form(self, drv: Any) -> str:
        """formhp-nospare-b5-1113 (review A1): ``form_part_ms={flip:p50/p90(n=..),inplace:..,plain:..} form_card_ms={..}`` of FORMHP-SWAP-RUNCAD -- the boundary's own work (part_ms: the
        cascade tick at the pause) and the card's loss around the pause (card_ms, matched by the pause round) by the commit form of the job that pause landed. '-' without samples."""
        import math as _m

        def _pq(vals: List[float]) -> str:
            v = sorted(vals)
            return f"{v[len(v) // 2]:.1f}/{v[min(len(v) - 1, _m.ceil(0.9 * (len(v) - 1)))]:.1f}(n={len(v)})" if v else "-"

        try:
            part: Dict[str, List[float]] = {}
            for f_, ms_ in list(self.__dict__.get("_pause_form_ms", []) or [])[-64:]:
                part.setdefault(str(f_), []).append(float(ms_))
            card: Dict[str, List[float]] = {}
            rounds = list(getattr(drv, "pause_card_rounds", []) or [])
            vals = list(getattr(drv, "pause_card_ms", []) or [])
            prf = self.__dict__.get("_pause_round_form", {}) or {}
            for r_, v_ in list(zip(rounds, vals))[-64:]:
                f_ = prf.get(int(r_))
                if f_ is not None:
                    card.setdefault(str(f_), []).append(float(v_))
            forms = sorted(set(part) | set(card))
            delta = ""
            if part.get("inplace") and part.get("flip"):   # formhp-nospare-b5-1113 (review A7): the in-place pause against the flip pause, p50 each
                pi, pf = sorted(part["inplace"])[len(part["inplace"]) // 2], sorted(part["flip"])[len(part["flip"]) // 2]
                delta = f" part_ms_p50_inplace_minus_flip={pi - pf:+.1f}"
            if card.get("inplace") and card.get("flip"):
                ci, cf = sorted(card["inplace"])[len(card["inplace"]) // 2], sorted(card["flip"])[len(card["flip"]) // 2]
                delta += f" card_ms_p50_inplace_minus_flip={ci - cf:+.1f}"
            return ("form_part_ms={" + ",".join(f"{f}:{_pq(part.get(f, []))}" for f in forms) + "} form_card_ms={" + ",".join(f"{f}:{_pq(card.get(f, []))}" for f in forms) + "}" + delta)
        except Exception:  # noqa: BLE001 -- an instrument
            return "form_part_ms=- form_card_ms=-"

    def _runcad_line(self, cur: "RunState", sw: Any, n: int) -> None:
        """§21 FORMHP-SWAP-RUNCAD: the RUN's commit cadence (the last job's k and its debt), the pause's card wait (RunDriver.pause_ms,
        the engine's wait at the paused round) and the moves each pause landed -- the price (ms) and the yield (moves) side by side."""
        import math
        import statistics as _st

        pm = [float(x) for x in list(getattr(cur.ent.driver, "pause_ms", []) or [])[-64:]]
        mv = self.__dict__.setdefault("_pause_moves", [])[-64:]
        d = getattr(sw, "_run_debt_last", None) or {}
        p50 = _st.median(pm) if pm else float("nan")
        drv = cur.ent.driver
        import math as _m

        p90 = sorted(pm)[min(len(pm) - 1, _m.ceil(0.9 * (len(pm) - 1)))] if pm else float("nan")  # review s24 L5: one quantile rule per line

        def _q(name: str) -> str:  # §24: p50/p90(n) of a driver list, '-' without samples
            v = sorted(float(x) for x in list(getattr(drv, name, []) or [])[-64:])
            return f"{v[len(v) // 2]:.1f}/{v[min(len(v) - 1, math.ceil(0.9 * (len(v) - 1)))]:.1f}(n={len(v)})" if v else "-"

        cm = [float(x) for x in list(getattr(drv, "pause_card_ms", []) or [])[-64:]]
        form_txt = self._runcad_by_form(drv)
        logger.info("FORMHP-SWAP-RUNCAD commits=%d k=%s mode=%s debt inv=%s urgent=%s deferred=%s plateau=%s pause_ms=%.1f/%.1f(n=%d) "
                    "card_ms=%s card_mean_ms=%s lat_ms=%s bnd_ms=%s %s "
                    "moves_per_pause=%.1f/%.1f(n=%d) whole_job=%s (§21: commit cadence inside the RUN from the placement debt; "
                    "FLLIPER_FORMHP_SWAP_COMMIT_EVERY_RUN / _RUN_PAUSE_WHOLE; §24: pause_ms = the engine's wait incl. the rounds in flight, "
                    "card_ms = the card's loss over the 7 rounds around a pause, lat_ms = predecessor consumed -> boundary start, bnd_ms = the "
                    "boundary's work; plateau = no inversions removed over W jobs -> k_conv, FLLIPER_FORMHP_SWAP_RUN_PLATEAU)", n, d.get("k", "-"),
                    os.environ.get("FLLIPER_FORMHP_SWAP_COMMIT_EVERY_RUN", "auto"), d.get("inv", "-"), d.get("urgent", "-"),
                    d.get("deferred", "-"), d.get("plateau", "-"), p50, p90, len(pm), _q("pause_card_ms"),
                    f"{sum(cm) / len(cm):.1f}" if cm else "-", _q("pause_lat_ms"), _q("pause_bnd_ms"), form_txt,
                    _st.median(mv) if mv else float("nan"), (sum(mv) / len(mv)) if mv else float("nan"), len(mv),
                    os.environ.get("FLLIPER_FORMHP_SWAP_RUN_PAUSE_WHOLE", "1"))

    def _mapper_refresh(self, cur: "RunState", r: int) -> None:
        """§17: at the paused boundary before round ``r`` (every earlier round consumed, ``r`` not begun): the mapper's exact free count
        (one device read; the reclaim only below the minimum of lag + 1 rounds), then the gate's bound is rebased so that round ``r`` sees
        exactly that count: mapper_lb = exact + (r - first_round) x per_round (the gate subtracts (done + 1) x per_round)."""
        m, drv = cur.m, cur.ent.driver
        need = cur.per_round * (int(self.lag) + 1)
        lb0 = int(m._host_free_lb)
        t0 = time.perf_counter()
        # review M3 (06.11.): NO reclaim inside an open run -- _reclaim sweeps max(shortfall, pool // 8) and protects only the last
        # epoch's rows, while the run's later rounds keep reading the older window rows; a short exact count ends the run as before
        # (the next offer reclaims at a boundary with no run open)
        why = self._mapper_boundary(m, need, reclaim=False)
        ms = (time.perf_counter() - t0) * 1e3
        if why:
            self.counts["mapper_refresh_short"] = self.counts.get("mapper_refresh_short", 0) + 1
            return  # the gate ends the run on its own bound, as before (the next offer reclaims)
        first = int(getattr(drv.gate, "first_round", cur.first))
        drv.gate.mapper_lb = int(m._host_free_lb) + max(0, int(r) - first) * int(cur.per_round)
        n = self.counts["mapper_refresh"] = self.counts.get("mapper_refresh", 0) + 1
        _run_mapper_fe("refresh_pauses", 1, m)
        if n in _BOUNDARY_LOG_AT:
            logger.info("%s stage=run boundary mapper_refresh n=%d round=%d bound %d -> exact %d (%.1f ms; the gate goes on with the exact "
                        "draft-window free count, no run end; FLLIPER_FORMHP_CXXRUN_MAPPER_EXACT)", MARK, n, int(r), lb0, int(m._host_free_lb), ms)

    @staticmethod
    def _swap_release(cur: "RunState") -> None:
        """§13: the run is over (every issued round ran): the held commit flips at THIS boundary, before the next run starts."""
        sw = cur.swap
        if sw is None:
            return
        sw._run_hold_commit = False
        sw._run_cadence = False
        sw._run_drv = None          # formhp-nohalt-1120: no stamped flip without a run (a flip in flight keeps its own driver handle)
        sw._run_plan_base = None
        if getattr(sw, "_run_commit_wanted", False):
            sw._run_commit_wanted = False
            try:
                sw.tick()
            except Exception as exc:  # noqa: BLE001
                _torn_ends_it(exc)
                logger.warning("%s swap boundary tick raised %s: %s", MARK, type(exc).__name__, exc)

    # ---- the end ---------------------------------------------------------------------------------------------------------------
    def _stock_books(self, cur: "RunState", batch: Any, end: Any) -> None:
        """S-E1 B1: the KV stock account of one RUN. ``reserved`` = what the offer's
        reservation added to the rows (kv_allocated_len), ``used`` = how far the rows' committed lengths advanced, ``stock_left`` = what the rows still hold
        above their committed length. Way back: a request that finishes returns everything above its committed length through release_kv_cache
        (pop_overallocated_kv_cache; with leave-in-run through the release list at D >= r_last); what a RUN leaves on the rows that go on stays with
        them for the next offer (prepare_for_decode allocates only above kv_allocated_len) -- nothing is held for a RUN that is gone. An empty stock
        (the gate reached stop_round) ends the RUN by the name ``stock_empty`` (RUNGAP keeps the label ``grant``)."""
        try:
            reqs = list(getattr(batch, "reqs", ()))
            reserved = int(cur.kv1) - int(cur.kv0)
            used = sum(int(r.kv_committed_len) for r in reqs) - int(cur.committed0)
            left = sum(max(0, int(r.kv_allocated_len) - int(r.kv_committed_len)) for r in reqs)
            from flliper.srt.speculative import formhp_decodeown as _do

            _do.note("kv_reserved", max(0, reserved))
            _do.note("kv_used", max(0, used))
            _do.note("kv_stock_left", left)
            if str(getattr(end, "why", "")) == "grant" and cur.grant_cut:
                _do.note("grant_cut_end")     # review N3: the offer cut the grant (row width / KV pool / share): its end is a cut's end, not an empty stock
            if str(getattr(end, "why", "")) == "grant" and not cur.grant_cut:
                _do.note("stock_empty")
                self.counts["stock_empty"] = self.counts.get("stock_empty", 0) + 1
            n = self.counts["stock_books"] = self.counts.get("stock_books", 0) + 1
            if n in _BOUNDARY_LOG_AT or n % 64 == 0:
                logger.info("%s KVSTOCK runs=%d this_run[reserved=%d used=%d stock_left=%d rounds=%d end=%s] stock_empty_ends=%d (S-E1 B1: reserved = KV tokens "
                            "the offer added to the rows, used = committed advance, stock_left = held above committed; a finishing request returns it through "
                            "release_kv_cache, the rows that go on keep it for the next offer; stock_empty = the stock ran out -- the only grant end left)",
                            MARK, n, reserved, used, left, int(getattr(end, "rounds", 0)), getattr(end, "why", "-"), self.counts.get("stock_empty", 0))
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    @staticmethod
    def _ple_seq_to_issued(cur: Any, end: Any) -> None:
        """formhp-plegate-weg-c-1110 (Weg D): the PLE round counter follows the last ISSUED round of the RUN, not only the consumed ones (a round the
        scheduler dropped never reached ``PlePlan.on_round``). Every composition's plan counts (a successor not yet activated may own the later
        rounds); the largest number wins. Never raises."""
        try:
            last = int(getattr(end, "next_round", 0)) - 1
            if last < 0:
                return
            plans = [cur.ple] + [c.get("ple") for c in getattr(cur, "comps", {}).values()]
            for pl in plans:
                if pl is not None and callable(getattr(pl, "on_end", None)):
                    pl.on_end(last)
        except Exception as exc:  # noqa: BLE001 -- a counter, never the end's
            logger.error("%s DEFECT ple_seq_at_end raised %s: %s", MARK, type(exc).__name__, exc)

    def end(self, batch: Any, end: Any) -> Optional[Any]:
        """The RUN ended (all issued rounds consumed). Returns the next draft input the scheduler relays (None: no round ran / error)."""
        cur, self.cur = self.cur, None
        self._first_looked_at()
        if cur is None:
            return None
        self.ends += 1
        self._ple_seq_to_issued(cur, end)
        if str(getattr(end, "why", "")) == "mapper":
            self.counts["end_mapper"] = self.counts.get("end_mapper", 0) + 1
            _run_mapper_fe("mapper_ends", 1, cur.m)
        _run_mapper_fe("run_ends", 1, cur.m)
        self._swap_release(cur)
        self._stock_books(cur, batch, end)
        if end.error:
            self.disabled = f"engine error: {end.error}"
            logger.error("%s stage=run ERROR %s -- RUN off for the process; the batch's unfinished requests are aborted (device state of the "
                         "failing round unknown)", MARK, end.error)
            for req in getattr(batch, "reqs", ()):
                try:
                    if not req.finished():
                        req.set_finish_with_abort(f"{MARK} engine error in a RUN round: {end.error}")
                except Exception:  # noqa: BLE001
                    pass
            return None
        try:
            cur.m._poll_snapshot()
        except Exception:  # noqa: BLE001 -- a bound that lags only keeps the next gate conservative
            pass
        if int(end.rounds) <= 0:
            return None  # nothing ran: the chain token of round F is untouched, today's round consumes it
        from flliper.srt.speculative import dflash_draft_chain as _dc
        from flliper.srt.speculative.draft_worker_common import make_draft_input_v2

        w = self.w
        # qwen-1224 (FORMHP-RUN-WRONG-ROW): the batch's last round ran THESE recordings. Until now only a Python round said which ones the last round had. Start 16h, 24.12.2026: one round of a request without
        # temperature ran in Python; every sampling request behind it began its first RUN with its own recording and every further one with the greedy one's: from the length that request had ended with (31 585 tokens for
        # one of 24 830), at that position, on whatever cells the row's table held there. ``result`` counted right, so nothing said so but RUNs of two rounds with why=length -- and none at all where the other request had
        # been shorter.
        cur.ct.last_engine_key = next((k for k, v in (getattr(cur.ct, "entries", None) or {}).items() if v is cur.te), None)
        preps = getattr(self.dff_fn(), "entries", None)
        if preps is not None:
            dk = next((k for k, v in preps.items() if v is cur.de), None)
            w.__dict__["_cxxrun_prev"] = (dk, None) if dk is not None else None
        if cur.batch is not batch:
            # review H-A: the scheduler's batch is not the composition the run state ended in -- the relay would write this key's outputs over another layout. LOUD (the scheduler
            # normally registers a seen switch before handling the end; this is the guard).
            self.counts["end_batch_mismatch"] = self.counts.get("end_batch_mismatch", 0) + 1
            logger.error("%s DEFECT end_batch_mismatch rows %s vs %s (the RUN ended in another composition than the scheduler's batch; the draft input follows the run state's)", MARK,
                         len(getattr(batch, "reqs", ())), len(getattr(cur.batch, "reqs", ())))
            batch = cur.batch
        bonus64, nsl64 = cur.te.outs[4], cur.te.outs[5]
        ndi = make_draft_input_v2(bonus_tokens=bonus64, new_seq_lens=nsl64)
        ndi.formhp_relay_batch = batch      # 230v7j: the batch the outputs belong to (cur.batch): the scheduler relays the draft input for THIS batch's rows, never for another composition's
        st = w.__dict__.get("_draft_chain")
        if st is not None:
            # the last RUN round's tail launched the chained draft of the round after the RUN (in the fixed block buffers): its token,
            # for the next forward (which bumps the forward count by one) -- formhp_cxx_tail._chain_token's fields
            tok = _dc.ChainToken(fwd_seq=int(w.__dict__.get("_fwd_seq", 0)), bs=_dc.real_bs(batch, int(cur.bs)), rows=_dc.batch_rows(batch.reqs),
                                 future_slots=_dc.real_slots(batch), selector_sample=getattr(w, "_selector_sample", None), prep=None,
                                 prot=_dc.batch_prot(batch.reqs), outs_of=cur.te)
            ndi.formhp_chain_mark = tok
            st.pending = tok
            st.launched += int(end.rounds)
        fm = getattr(cur.ct, "last_fm", None)
        if fm is not None and hasattr(fm, "_publish_fresh"):
            fm._publish_fresh = True
        return ndi


def for_worker(worker: Any) -> Optional[DfRun]:
    st = worker.__dict__.get("_cxx_df_run")
    if st is not None:
        return st or None
    from flliper.srt.speculative import formhp_cxx_tail as ct

    def window() -> Any:
        try:
            from flliper.srt.formhp_worker_forward import formhp_graph_hooks

            return formhp_graph_hooks(worker.target_worker.model_runner)
        except Exception:  # noqa: BLE001
            return None

    st = worker.__dict__["_cxx_df_run"] = DfRun(worker, lambda: ct.for_worker(worker), lambda: dff_mod.for_worker(worker), window)
    return st


def _ask_pause(drv: Any) -> None:
    """§17: one pause for every asker (swap commit, mapper refresh): a pause already asked and not resumed yet is NOT asked again --
    ``request_pause`` resets ``at``, and a round already waiting at its pause would then never be seen (the scheduler waits for ``at``)."""
    p = getattr(drv, "pause", None)
    # pending = asked and not resumed: the request still armed (``req``) or the engine already waiting at it (it clears ``req`` and
    # sets ``at`` = round + 1 when it arrives, formhp_rl_host_pause; resumed once ``resume`` >= ``at``). formhp-pauseresume-1108: the
    # resume word is monotone inside a RUN (``request_pause`` no longer zeroes it), so "resume == 0" is no part of the test any more
    if p is not None:
        req, at, res = int(getattr(p, "req", 0) or 0), int(getattr(p, "at", 0) or 0), int(getattr(p, "resume", 0) or 0)
        if req or (at and res < at):
            return
    drv.request_pause()


def _rope_stage_geometry():
    """formhp-ropelazy-fix-1108: (original, stages) of the staged YaRN rotary when the RUN's stage guard applies, else None (no staged rotary,
    or FLLIPER_FORMHP_CXXRUN_ROPE_STAGE_GUARD=0)."""
    if str(os.environ.get("FLLIPER_FORMHP_CXXRUN_ROPE_STAGE_GUARD", "1") or "1").strip().lower() in ("0", "false", "off", "no"):
        return None
    try:
        from flliper.srt.layers.rotary_embedding.yarn_staged import active_geometry

        return active_geometry()
    except Exception:  # noqa: BLE001 -- no staged module: no stage
        return None


def _length_leave_on() -> bool:
    """S-E1 "finished without a RUN end": a row's logical length end retires it in the gate (like a stop id) instead of ending the RUN; only the physical bound declines. Default ON."""
    return str(os.environ.get("FLLIPER_FORMHP_CXXRUN_LENGTH_LEAVE", "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def _length_grant_on() -> bool:
    """§18 ``FLLIPER_FORMHP_CXXRUN_LENGTH_GRANT`` (default on): a row near its max_new_tokens runs into it inside the RUN (the gate ends
    the run there) instead of refusing the batch (0 = the old ``length`` refusal for the last (lag + 1) x block tokens)."""
    return os.environ.get("FLLIPER_FORMHP_CXXRUN_LENGTH_GRANT", "1").strip().lower() not in ("0", "false", "off", "no")


def _mapper_pause_need(drv: Any, consumed_round: int, lag: int, per_round: int) -> int:
    """§32 (230dn bs6: the run-start top-up covers the whole grant, still 0.22-0.33 mapper pauses / s): the bound a §17 refresh pause is
    asked below -- (2 x lag + 3) rounds' worth as before, but never more than the rounds the run still has before its stop word (+1): near
    the end of its grant the host bound (booked at 2 x bs x block per round) ran below the fixed margin in every run, while the run ends at
    the grant anyway -- a pause that bought nothing."""
    need = (2 * int(lag) + 3) * int(per_round)
    stop = int(getattr(getattr(drv, "gate", None), "stop_round", 0) or 0)
    if stop > 0:
        left = stop - (int(consumed_round) + 1)
        need = min(need, max(0, left + 1) * int(per_round))
    return need


def _mapper_topup_on() -> bool:
    """§28 ``FLLIPER_FORMHP_CXXRUN_MAPPER_TOPUP`` (default on): the RUN start tops the draft-window free count up to the whole grant from
    retained rows (0 = only the minimum need, as before)."""
    return os.environ.get("FLLIPER_FORMHP_CXXRUN_MAPPER_TOPUP", "1").strip().lower() not in ("0", "false", "off", "no")


RUN_MAPPER_FE = "run-mapper"


def _run_mapper_verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
    c = f.counters
    w = max(1.0, float(win_s))
    pauses, ends, runs = float(c.get("refresh_pauses", 0)), float(c.get("mapper_ends", 0)), float(c.get("run_ends", 0))
    extra = (f"mapper_pauses_per_s={pauses / w:.2f} mapper_ends={int(ends)} run_ends={int(runs)} topups={int(c.get('topup', 0))} "
             f"topup_slots={int(c.get('topup_slots', 0))} draft_hole_rows={int(c.get('holes', 0))} (holes = zero-KV draft prefix rows read: "
             f"the price of the reclaimed retained rows; 230dk bs6 before §28: ~1.4 mapper pauses / s, RUNs ending why=mapper)")
    if pauses / w > 0.2 or (runs and ends / runs > 0.1):
        return "IMPL_GAP", f"{pauses / w:.2f} mapper pauses / s, {int(ends)} of {int(runs)} RUNs ended why=mapper", extra
    return "OK", f"{pauses / w:.2f} mapper pauses / s, {int(ends)} of {int(runs)} RUNs ended why=mapper", extra


def _run_mapper_fe(key: str, n: float, m: Any = None) -> None:
    """§28 FEATURE-EFFECT ``run-mapper``: the RUN start's top-up against its effect (mapper pauses / s, RUN ends why=mapper) and its price
    (draft hole rows read since the last booking -- the reclaimed prefixes' next hits)."""
    try:
        from flliper.srt import feature_effect as fe

        if RUN_MAPPER_FE not in fe._FEATURES:
            fe.register(RUN_MAPPER_FE, "mapper_pauses_per_s", 0.2, 0.0, cost="retained_draft_rows", lower_is_better=True,
                        physics_src="a RUN started with its whole grant free needs no pause", verdict_fn=_run_mapper_verdict)
        fe.count(RUN_MAPPER_FE, key, float(n))
        if m is not None:
            tot = int(getattr(m, "holes_read_total", 0) or 0)
            seen = int(getattr(m, "_fe_holes_seen", tot))   # the baseline lives on the mapper (one counter per pool)
            try:
                m._fe_holes_seen = tot
            except Exception:  # noqa: BLE001 -- a mapper without attribute slots: no price booking
                return
            if tot > seen:
                fe.count(RUN_MAPPER_FE, "holes", float(tot - seen))
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _mapper_exact_on() -> bool:
    """§17 ``FLLIPER_FORMHP_CXXRUN_MAPPER_EXACT`` (default on): the RUN's start and a pause inside it read the draft-window mapper's exact
    free count when the host bound would cut the run short (0 = the bound alone, as before)."""
    return os.environ.get("FLLIPER_FORMHP_CXXRUN_MAPPER_EXACT", "1").strip().lower() not in ("0", "false", "off", "no")


def _boundary_pause_on() -> bool:
    """§14 ``FLLIPER_FORMHP_CXXRUN_PAUSE`` (default on): a held swap commit pauses the RUN at a round boundary instead of ending it."""
    return os.environ.get("FLLIPER_FORMHP_CXXRUN_PAUSE", "1").strip().lower() not in ("0", "false", "off", "no")


def boundary(worker: Any, batch: Any, r: int) -> None:
    st = for_worker(worker)
    if st is not None:
        st.boundary(batch, r)


def offer(worker: Any, batch: Any):
    st = for_worker(worker)
    if st is None:
        return "stage_off"
    return st.offer(batch)


def result(worker: Any, batch: Any, out: Any) -> Any:
    return for_worker(worker).result(batch, out)


def switch(worker: Any, batch: Any, dead: Sequence[int], join: Any = None) -> Any:
    st = for_worker(worker)
    return "switch_off: no RUN stage" if st is None else st.switch(batch, dead, join)


def bounds_due(worker: Any, batch: Any) -> bool:
    st = for_worker(worker)
    return False if st is None else st.bounds_due(batch)


def cancel(worker: Any, batch: Any) -> None:
    st = for_worker(worker)
    if st is not None:
        st.cancel(batch)


def end(worker: Any, batch: Any, end_: Any) -> Optional[Any]:
    st = for_worker(worker)
    return None if st is None else st.end(batch, end_)
