# SPDX-License-Identifier: Apache-2.0
"""S-E1 step 2 (Zielbild entkopplung-zielbild-1107.md §3 "Beitritt / Austritt", worker contract ``cxxrun_switch``): the SUCCESSOR COMPOSER of the real DFlash RUN stage --
a finished row leaves and a prepared request joins by a program switch INSIDE the RUN, composed here as stream-ordered program ops, never as a Python ``copy_`` on a
stream the engine is running.

What the successor program of one composition is (``compose``):
  * the NEW BATCH OBJECT: ``copy.copy`` of the running batch, filtered (dead rows) and merged (the prepared request) -- the old object stays exactly as the consumer
    maps the rounds before the switch to it; the scheduler adopts the new one as ``running_batch`` at the RUN's end (``plan.adopt``);
  * its keys: the tail key / prep key of the new row count (armed at boot by CXXWARM), found by the lead search (``DfRun._lead_keys``);
  * the FIRST_ONLY prologue (the engine marks the switched round a first round): (1) the key's statics from the new batch's device tensors (request rows, sampling
    tensors, track rows: D2D ops behind the engine's order event, so Python's filter / merge kernels came first), (2) the lead gather -- every SURVIVING row's last
    round outputs (the previous composition's persistent nsl64 / bonus64, still on the stream) or a joined request's FutureMap row into the new key's nsl64 / bonus64 and
    the chained-draft span's inputs (``DfRun.lead_ops(src=..)``; through scratch when the keys coincide), (3) the span itself: the draft of the switched round;
  * the body: chain ops, prep, PLE plan (continuing the RUN's sequence numbering, never recorded inside a RUN), adaptive-K mask (a pinned buffer from a pool, never
    allocated inside a RUN), verify, the window plan of the RUN (same word ring, same round base), the key's tail with its epoch words shifted by ``delta``;
  * the gate template: per-row max_len (survivors: the live gate's value; joined: its reservation), stop sets, the mapper bound at the switch round.
The mapper epoch: the lead draft takes an epoch of its own (round S - 1's was spent by the previous composition's chained draft): every switch shifts the epoch words by
+1 (``delta``), the consumer books ``m._epoch = round + delta + 1`` per composition, and the lead's translate (bs x block slots) at the successor's first round.

Every refusal is NAMED (``switch_*``), counted, and ends nothing by itself: the scheduler then ends the RUN for the finished row as before (named, counted). A refusal
leaves the running RUN and the live batch exactly as they were (the only side effects before the last step are on the NEW batch object and the joined request's own
reservation, which stays with it).

Fremdprojekte: vLLM V1 persistent batch (``InputBatch.add_request / remove_request / condense``, vllm/v1/worker/gpu_input_batch.py, Apache-2.0) as the model of the diff
-- here the diff is a program switch with a lead gather instead of an in-place condense; in-house: DfRun.lead_ops (the §13.3 lead prologue), formhp_round_run
(RunDriver.composition / switch), formhp_ple_run, the Recorder's epoch words. No code copied.
"""

from __future__ import annotations

import copy
import logging
import os
import types
from dataclasses import replace
from typing import Any, List, Optional, Sequence, Tuple

import torch

from flliper.srt import projection as _projection
from flliper.srt.speculative import formhp_round_loop as rl
from flliper.srt.speculative import formhp_round_run as rr
from flliper.srt import formhp_statuspage as _sps   # tuisignal-1109 S2: put_seats

logger = logging.getLogger(__name__)

MARK = rr.MARK
U64 = 0xFFFFFFFFFFFFFFFF
#: every name ``compose`` can refuse with (the scheduler counts ``leave_refused[name]`` and logs the first)
REFUSALS = ("switch_off", "switch_no_run", "switch_busy", "switch_empty", "switch_rows", "switch_join_unsupported", "switch_grant", "switch_batch", "switch_keys",
            "switch_fingerprint", "switch_window", "switch_selacc_capture", "switch_chain_dtype", "switch_statics", "switch_mapper", "switch_length", "switch_kv_reserve",
            "switch_adaptk", "switch_ple", "switch_program", "switch_no_slot", "switch_rope_fill", "switch_row_released", "switch_projection")


def switch_on() -> bool:
    """``FLLIPER_FORMHP_CXXRUN_SWITCH`` (default on): the real worker composes successor programs (0 = ``cxxrun_switch`` refuses: today's RUN end per finished row)."""
    return os.environ.get("FLLIPER_FORMHP_CXXRUN_SWITCH", "1").strip().lower() not in ("0", "false", "off", "no")


class Refuse(Exception):
    def __init__(self, name: str, detail: str = ""):
        super().__init__(f"{name}: {detail}" if detail else name)
        self.name, self.detail = name, detail


def _refusal(dfr: Any, e: Refuse) -> str:
    dfr._no(e.name, e.detail)
    return str(e)


# ---------------------------------------------------------------------------------------------------------------------------------
# the new batch object
# ---------------------------------------------------------------------------------------------------------------------------------
def successor_batch(batch: Any, surv: Sequence[int], join: Any) -> Any:
    """A NEW batch object: the running batch's survivors + the prepared request. The running object is never touched (the consumer maps the rounds before the switch to
    it): shallow copy, then its mutable members copied before ``filter_batch`` / ``merge_batch`` (which extend lists and mutate the sampling / draft state in place)."""
    new = copy.copy(batch)
    new.reqs = list(batch.reqs)
    if getattr(batch, "multimodal_inputs", None) is not None:
        new.multimodal_inputs = list(batch.multimodal_inputs)
    if getattr(batch, "sampling_info", None) is not None:
        si = new.sampling_info = copy.copy(batch.sampling_info)
        # the two members a shallow copy leaves shared: the penalizers know their batch by a weak reference (it would go on naming the OLD object, which is released once the
        # consumer is past it), and merge_batch extends the list of custom parameters in place
        if getattr(si, "penalizer_orchestrator", None) is not None:
            si.penalizer_orchestrator = si.penalizer_orchestrator.clone_for(new)
        if getattr(si, "custom_params", None) is not None:
            si.custom_params = list(si.custom_params)
    if getattr(batch, "spec_info", None) is not None:
        new.spec_info = copy.copy(batch.spec_info)
    if len(surv) != len(batch.reqs):
        new.filter_batch(keep_indices=list(surv))
        # formhp-fullflag-1108: copy.copy carried ``batch_is_full`` of the full composition -- the survivors have free seats (update_running_batch's rule)
        rr.clear_full_flag_on_shrink(new, len(batch.reqs), "switch")
    if join is not None:
        new.merge_batch(join)
    return new


# ---------------------------------------------------------------------------------------------------------------------------------
# pieces
# ---------------------------------------------------------------------------------------------------------------------------------
def shift_tail(ops: Sequence[rl.Op], delta: int) -> List[rl.Op]:
    """The key's tail with every affine word (value = round + base: the mapper epoch words) shifted by ``delta`` epochs; indices and everything else unchanged."""
    out = []
    for op in ops:
        if int(op.kind) == rl.OP_STAGE64 and int(op.flags) & rl.F_ROUND_VALUE and delta:
            out.append(replace(op, b=(int(op.b) + int(delta)) & U64))
        else:
            out.append(op)
    return out


def static_ops(te: Any, new: Any, rows_now: Any) -> Tuple[List[rl.Op], List[Any]]:
    """The key's statics from the new batch's device tensors as FIRST_ONLY D2D ops (behind the order event). Sampling tensors follow the offer's rule: copied where the key
    has the static and the batch the matching tensor (a greedy batch has none); a shape / dtype clash is the refusal."""
    tn = dict(zip(te.static_names, te.statics))
    ops: List[rl.Op] = []
    keep: List[Any] = []

    def d2d(name: str, src: Any, must: bool) -> None:
        dst = tn.get(name)
        if dst is None:
            return
        if not isinstance(src, torch.Tensor):
            if must:
                raise Refuse("switch_statics", f"{name}: the new batch has no tensor")
            return
        if tuple(src.shape) != tuple(dst.shape) or src.dtype != dst.dtype or not src.is_contiguous() or not dst.is_contiguous():
            raise Refuse("switch_statics", f"{name}: {tuple(src.shape)} {src.dtype} -> static {tuple(dst.shape)} {dst.dtype}")
        ops.append(rl.Op(rl.OP_D2D, a=int(dst.data_ptr()), b=int(src.data_ptr()), n=int(src.numel()) * src.element_size(), flags=rl.F_FIRST_ONLY,
                         name=f"switch.static.{name}"))
        keep.append(src)

    d2d("req_pool_indices", getattr(new, "req_pool_indices", None), True)
    if "mamba_track_indices" in tn:
        d2d("mamba_track_indices", rows_now, True)
    si = getattr(new, "sampling_info", None)
    for nm in ("temperatures", "top_ks", "top_ps", "min_ps"):
        if tn.get(nm) is not None:
            d2d(nm, getattr(si, nm, None) if si is not None else None, False)
    return ops, keep


def survivor_sources(old_te: Any, surv: Sequence[int], n_join: int) -> List[Any]:
    """Per row of the new composition: the survivor's (nsl, bonus) addresses in the previous composition's persistent outputs, None for a joined request."""
    nsl64, bonus64 = old_te.outs[5], old_te.outs[4]
    if nsl64.dtype != torch.int64 or bonus64.dtype != torch.int64:
        raise Refuse("switch_chain_dtype", "the previous composition's outputs are not int64")
    return [(int(nsl64.data_ptr()) + 8 * int(i), int(bonus64.data_ptr()) + 8 * int(i)) for i in surv] + [None] * int(n_join)


def _take_pid(dfr: Any, cur: Any, drv: Any, busy: set) -> Optional[int]:
    """A program slot for the successor: a free pseudo entry (an earlier switch's slot), a fresh slot, else the least recently started real entry's slot (installed
    again at its next offer anyway). Never the running or the pending program."""
    from flliper.srt.speculative import formhp_df_run as dr

    free = [e for e in dfr.entries.values() if isinstance(e.key, tuple) and e.key and e.key[0] == "switch" and e.pid not in busy]
    if free:
        return int(free[0].pid)
    if dfr._next_pid < dr.RUN_PID_END:
        pid = dfr._next_pid
        dfr._next_pid += 1
        dfr.entries[("switch", pid)] = dr.RunEntry(key=("switch", pid), pid=pid, driver=drv, words=cur.ent.words, last_used=0)
        return pid
    cands = [e for e in dfr.entries.values() if e is not cur.ent and e.pid not in busy and not (isinstance(e.key, tuple) and e.key and e.key[0] == "switch")]
    if not cands:
        return None
    old = min(cands, key=lambda e: e.last_used)
    del dfr.entries[old.key]
    dfr.entries[("switch", old.pid)] = dr.RunEntry(key=("switch", old.pid), pid=old.pid, driver=drv, words=cur.ent.words, last_used=0)
    dfr.counts["slot_recycled"] = dfr.counts.get("slot_recycled", 0) + 1
    return int(old.pid)


# ---------------------------------------------------------------------------------------------------------------------------------
# the composer
# ---------------------------------------------------------------------------------------------------------------------------------
def _chain_dtype() -> type:
    from flliper.srt.speculative import formhp_df_run as _dr

    return _dr.ChainDtype


def compose(dfr: Any, batch: Any, dead: Sequence[int], join: Any) -> Any:
    """``DfRun.switch``: the successor of the running composition (see the module docstring). Returns a plan (``batch`` ``rows`` ``pid`` ``keep`` ``left`` ``joined``
    ``order`` ``adopt``) or a refusal text ``switch_*: detail``."""
    import time as _t

    t0 = _t.perf_counter()
    try:
        got = _compose(dfr, batch, dead, join)
        us = int((_t.perf_counter() - t0) * 1e6)            # the scheduler thread's price of one composition (Python, outside the round path, while the engine runs)
        dfr.counts["switch_compose_us"] = dfr.counts.get("switch_compose_us", 0) + us
        dfr.counts["switch_compose_us_max"] = max(dfr.counts.get("switch_compose_us_max", 0), us)
        try:
            from flliper.srt.speculative import formhp_decodeown as _do

            _do.note("switch_compose_us", us)
            _do.note_switch(us, None)
        except Exception:  # noqa: BLE001
            pass
        return got
    except Refuse as e:
        _book_refuse_us(dfr, t0)
        return _refusal(dfr, e)
    except rl.RoundLoopUnavailable as e:
        _book_refuse_us(dfr, t0)
        return _refusal(dfr, Refuse("switch_program", str(e).splitlines()[0]))
    except _chain_dtype() as e:  # formhp-leadops-fix-1108: was ``rr.ChainDtype`` -- formhp_round_run has none (an AttributeError at the except)
        _book_refuse_us(dfr, t0)
        from flliper.srt.speculative import formhp_df_run as _dr

        name = "switch_row_released" if isinstance(e, _dr.RowReleased) else "switch_chain_dtype"
        return _refusal(dfr, Refuse(name, str(e)))


def _book_refuse_us(dfr: Any, t0: float) -> None:
    """review N-4: a REFUSED composition costs scheduler-thread time too, but it is booked on its own (``switch_refuse_us``): ``switch_compose_us`` (the mean over
    ``switch_composed``) stays the price of the compositions that happened."""
    import time as _t

    us = int((_t.perf_counter() - t0) * 1e6)
    dfr.counts["switch_refuse_us"] = dfr.counts.get("switch_refuse_us", 0) + us
    dfr.counts["switch_refuse_us_max"] = max(dfr.counts.get("switch_refuse_us_max", 0), us)
    try:
        from flliper.srt.speculative import formhp_decodeown as _do

        _do.note("switch_refuse_us", us)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _fresh_bounds(dfr: Any, new: Any, block: int, tkey: tuple, off_static: bool, len_s: List[int], phys_s: List[int], needed: str) -> None:
    """v100-1224: how far the rows that stay may go, counted from where the host sees them now (in place). Every switch gives the card the checkpoint row the host names now (``static_ops``), so the bound that
    belongs to that row comes with it: ONE checkpoint above the host's count, never less than the row had. The rounds before the switch keep the old row and the old bound. The RoPE rows of the longer reach are
    filled as for a joined row, before the engine waits for this stream. ``needed`` = the refusal when this is what the switch was asked for and no row may go further."""
    from flliper.srt.speculative import formhp_rope_event as _rope_ev

    reqs, further = list(new.reqs)[: len(len_s)], []
    for k, req in enumerate(reqs):
        got = dfr.fresh_limits(req, new, block, tkey, off_static)
        if got is not None and (got[0] > len_s[k] or (phys_s[k] and got[1] > phys_s[k])):
            further.append((k, max(got[0], len_s[k]), max(got[1], phys_s[k]) if phys_s[k] else 0))
    why = _rope_ev.fill_for_run(dfr.w, new, reqs=[reqs[k] for k, _a, _b in further], where="bounds", row_ends=[max(a, b) for _k, a, b in further]) if further else ""
    if needed and (why or not further):
        raise Refuse("switch_rope_fill" if why else needed, why or "no row may go further than it may already")
    if not why:
        for k, a, b in further:
            len_s[k], phys_s[k] = a, b


def _compose(dfr: Any, batch: Any, dead: Sequence[int], join: Any) -> Any:
    from flliper.srt.speculative import formhp_df_run as dr
    from flliper.srt.speculative import formhp_decodeown as do

    if not switch_on():
        raise Refuse("switch_off", "FLLIPER_FORMHP_CXXRUN_SWITCH=0")
    cur = dfr.cur
    if cur is None or cur.batch is not batch:
        raise Refuse("switch_no_run", "no open RUN for this batch")
    drv = cur.ent.driver
    if not getattr(drv, "stamped", True):
        raise Refuse("switch_keys", "the result ring carries no generation stamp (the consumer could never activate the successor)")
    if drv.pending_switch is not None or drv.running is None:
        raise Refuse("switch_busy", "a switch is pending / the RUN is over")
    w, m, ct, g = dfr.w, cur.m, cur.ct, cur.g
    lag, block = int(dfr.lag), int(cur.block)
    reqs = list(batch.reqs)
    dset = {int(i) for i in dead}
    surv = [i for i in range(len(reqs)) if i not in dset]
    jreqs = list(getattr(join, "reqs", ()) or ()) if join is not None else []
    n_new = len(surv) + len(jreqs)
    if n_new == 0:
        raise Refuse("switch_empty", "no row left")
    if n_new > rl.GATE_MAX_ROWS:
        raise Refuse("switch_rows", f"{n_new} rows")
    for b_ in (join,):
        if b_ is not None and (getattr(b_, "has_grammar", False) or getattr(b_, "return_logprob", False) or getattr(b_, "return_hidden_states", False)):
            raise Refuse("switch_join_unsupported", "grammar / logprob / hidden states")
    if join is not None:
        # review M3: a joined request with a custom logit processor / host-driven logit adjustments is refused up front: the recorded round has none of them. (v100-1224: a penalty is not
        # one of them -- no round of this drafter counts it, in Python neither; dflash_worker_v2.round_adjust_noop.)
        si = getattr(join, "sampling_info", None)
        bad = bool(getattr(join, "has_custom_logit_processor", False) or getattr(si, "has_custom_logit_processor", False))
        if si is not None:
            try:
                from flliper.srt.speculative import formhp_penalties as _pen
                from flliper.srt.speculative.dflash_worker_v2 import round_adjust_noop

                bad = bad or not round_adjust_noop(si, _pen.active() is not None)
            except Exception:  # noqa: BLE001 -- unit context without the worker module
                bad = bad or getattr(si, "logit_bias", None) is not None
        if bad:
            raise Refuse("switch_join_unsupported", "custom logit processor / logit adjustments on the joined request")
    eng = drv.engine
    S_est = int(eng.next_round()) + 2                      # the earliest round the successor can take over (the engine is at next_round, the ask lands one round on)
    left_rounds = int(drv.gate.stop_round) - S_est
    if left_rounds < 4:
        raise Refuse("switch_grant", f"{left_rounds} rounds left in the grant: the RUN ends anyway")

    # ---- the new batch object (device work on the caller's stream: the forward stream; the engine waits the order event) ----
    try:
        new = successor_batch(batch, surv, join)
    except Exception as exc:  # noqa: BLE001 -- a refusal, named with the cause
        raise Refuse("switch_batch", f"{type(exc).__name__}: {str(exc).splitlines()[0][:160]}") from exc
    bs = n_new
    why_prj = _projection.switch_refusal(new)
    if why_prj:
        raise Refuse("switch_projection", why_prj)

    # ---- keys ----
    ct_, dff = dfr.tail_fn(), dfr.dff_fn()
    if ct_ is None or dff is None:
        raise Refuse("switch_keys", "tail / prep stage off")
    got = dfr._lead_keys(new, ct_, dff, bs)
    if isinstance(got, str):
        raise Refuse("switch_keys", got)
    dff_key, tkey, te, de = got
    fp = tuple(getattr(te, "fingerprint", ()) or ())
    if fp:
        from flliper.srt.speculative import formhp_round_record as _rrec

        if int(fp[-1]) != int(_rrec.realloc_generation()):
            raise Refuse("switch_fingerprint", "a recorded buffer was re-allocated")
    if g is not None:
        r = g.run_refusal()
        if r:
            raise Refuse("switch_window", str(r))
    if callable(getattr(ct_, "switch_selacc", None)):
        vin = dr._variant_input(new)
        has_sw = bool(getattr(getattr(te, "rec", None), "switches", None))
        if vin is None and (has_sw or (len(tkey) > 4 and tkey[4] is not None)):
            raise Refuse("switch_selacc_capture", "the batch's top-k values are not readable")
        why = ct_.switch_selacc(te, getattr(new, "sampling_info", None), vin if vin is not None else getattr(new, "spec_info", None))
        if why:
            raise Refuse("switch_selacc_capture" if why == "selacc_capture" else "switch_keys", str(why))
    try:
        chain_ops, chain_keep = dfr.chain_ops(de, te)
    except dr.ChainDtype as exc:   # formhp-leadops-fix-1108: was ``rr.ChainDtype`` (formhp_round_run has none)
        raise Refuse("switch_chain_dtype", str(exc)) from exc

    # ---- the mapper bound at the switch round (rounds in flight are not consumed yet: they took their share already) ----
    per_new = 2 * bs * block
    per_old = int(cur.per_round)
    m._drain_pending()
    unconsumed = max(0, S_est - int(drv.consumed.value))
    lb = int(m._host_free_lb) - unconsumed * per_old - bs * block          # minus the lead draft's translate
    if lb < per_new * (lag + 1):
        raise Refuse("switch_mapper", f"free bound {lb} < {per_new * (lag + 1)} at the switch round")

    # ---- statics, lead gather, window / PLE / AK pieces (everything that can refuse, before the one side effect: the joined request's reservation) ----
    rows_now = None
    tn0 = dict(zip(te.static_names, te.statics))
    if tn0.get("mamba_track_indices") is not None:
        rows_now = dfr.track_fn(new)
    st_ops, st_keep = static_ops(te, new, rows_now)
    # formhp-yarnstage-run-1108: the successor rows' staged-YaRN offsets into the successor prep key's static -- a FIRST_ONLY D2D at the head of the
    # switched round (the running composition may share the key; the copy lands between its last round and the successor's first, stream order)
    from flliper.srt.speculative import formhp_yarn_run as _yr

    try:
        off_op, off_src = _yr.join_op(de, new, rl)
    except ValueError as exc:
        raise Refuse("switch_statics", str(exc)) from exc
    if off_op is not None:
        st_ops.append(off_op)
        st_keep.append(off_src)
    src = survivor_sources(cur.te, surv, len(jreqs))
    # no scratch gather even when the keys coincide: survivors keep their order, so row j reads an OLD row i >= j (a monotone map) and the ascending copies never overwrite
    # a source a later row still reads (a joined row reads the FutureMap). ``DfRun.lead_ops(scratch=..)`` stays for a non-monotone map.
    scratch = None
    fm = getattr(ct_, "last_fm", None)
    if jreqs and fm is None:
        raise Refuse("switch_keys", "lead: no FutureMap seen yet for the joined request")
    delta_new = int(cur.delta_latest) + 1
    lead_ops, lead_keep = dfr.lead_ops(new, te, fm, src=src, scratch=scratch, epoch_shift=delta_new)
    ak_ops, ak_keep, ak_rt = [], [], None
    if len(tkey) > 3 and tkey[3]:
        got_ak = dfr._ak_ops(bs, block, new)
        if isinstance(got_ak, str):
            raise Refuse("switch_adaptk", got_ak)
        ak_ops, ak_keep, ak_rt = got_ak
    dfr._ple_seq_base = int(cur.ple.seq_base) if cur.ple is not None else None
    dfr._ple_record = False
    try:
        ple = dfr.ple_fn(new, bs, block, te, S_est)
    finally:
        dfr._ple_seq_base, dfr._ple_record = None, True
    if isinstance(ple, str):
        raise Refuse("switch_ple", ple)
    plan = None
    if g is not None:
        plan = g.run_plan(cur.ent.words.addr(0), int(cur.plan_base), int(ct_.ring.ring), drv.L)

    # ---- the joined request's KV reservation (the last side effect): its own batch object, its stock capped at what the RUN still has ----
    max_len_join: List[int] = []
    if jreqs:
        ns = types.SimpleNamespace(reqs=jreqs, token_to_kv_pool_allocator=getattr(join, "token_to_kv_pool_allocator", getattr(batch, "token_to_kv_pool_allocator", None)))
        lens = dfr._lengths(ns, len(jreqs), block, lag, tkey, off_static=_yr.has_static(de))
        if isinstance(lens, str):
            raise Refuse("switch_length", lens)
        grant_j = min(int(lens[0]), left_rounds)
        rd0 = int(lens[1]) - (int(lens[0]) + lag) * block
        try:
            join.spec_info.prepare_for_decode(join, reserve_override=rd0 + (grant_j + lag) * block)
        except Exception as exc:  # noqa: BLE001 -- a full pool: a shorter stock, as the offer's §13.5 does
            g2 = dfr._kv_short_grant(ns, block, lag, rd0, grant_j)
            if g2 is None:
                do.note("kv_reserve_refused")
                raise Refuse("switch_kv_reserve", f"{type(exc).__name__}: {exc}") from exc
            try:
                join.spec_info.prepare_for_decode(join, reserve_override=rd0 + (g2 + lag) * block)
            except Exception as exc2:  # noqa: BLE001
                raise Refuse("switch_kv_reserve", f"{type(exc2).__name__}: {exc2}") from exc2
            dfr._boundary("kv_short_grant", f"join grant {grant_j} -> {g2}")
            do.note("kv_short_grant")
        # formhp-ropelazy-1108: the joined rows' reach (their reservation) -- the lazy RoPE rows up to it are filled now, on the caller's
        # (forward) stream, before eng.order() below: the successor's first round waits the order event on the device
        from flliper.srt.speculative import formhp_rope_event as _rope_ev

        max_len_join = [min(int(r.kv_allocated_len), int(lim)) for r, lim in zip(jreqs, lens[2])]
        max_phys_join = [max(ml, min(int(r.kv_allocated_len), int(ph))) for r, ml, ph in zip(jreqs, max_len_join, getattr(lens, "phys", None) or lens[2])]
        # formhp-yarnstage-run-1108: the staged cache's need per joined row (exclusive gate bound - 1 + OFF[stage]), review ropelazy-1108 (3)
        why_rope = _rope_ev.fill_for_run(w, join, reqs=jreqs, where="join", row_ends=[max(a, b) for a, b in zip(max_len_join, max_phys_join)])
        if why_rope:
            raise Refuse("switch_rope_fill", why_rope)
        _yr.arm_rows(jreqs, block, lag)   # the joined rows' in-RUN crossing thresholds (survivors keep theirs)

    # ---- the gate template ----
    len_s, phys_s = [int(drv.gate.max_len[i]) for i in surv], [int(drv.gate.max_phys[i]) for i in surv]        # 0 = no physical bound known: the logical one declines as before
    if dr.bounds_fresh_on():
        _fresh_bounds(dfr, new, block, tkey, _yr.has_static(de), len_s, phys_s, "switch_length" if len(surv) == len(reqs) and not jreqs else "")
    max_len = len_s + max_len_join
    max_phys = phys_s + (max_phys_join if jreqs else [])
    ids = dr._stop_ids(new.reqs)
    row_stops = [dr._stop_ids([r]) for r in new.reqs]
    t, gl = drv.composition(bs, max_len=max_len, max_phys=max_phys if all(max_phys) else (), stops=row_stops, union_stops=ids if len(ids) <= rl.GATE_MAX_STOP else [],
                            reserve=block * (lag + 1), mapper_lb=lb, mapper_per_round=per_new, leave=True)     # lb already carries the lead's translate (review M1)
    # ---- program ----
    # ORDER (review H-B): the statics FIRST -- the lead's chained-draft span reads the tail key's request rows (req_pool_indices) and translates draft-window slots for them
    verify_part = [*st_ops, *lead_ops, *chain_ops, *de.prep, *(ple.pre if ple is not None else ()), *ak_ops, *de.verify, *(ple.post if ple is not None else ())]
    body, wkeep = rr.full_round_body(plan, verify_part, shift_tail(te.program.ops, delta_new))
    busy = {int(eng.cur_program())} | {int(drv.pending_switch[0])} if drv.pending_switch is not None else {int(eng.cur_program())}
    busy.add(int(cur.ent.pid))
    pid = _take_pid(dfr, cur, drv, busy)
    if pid is None:
        raise Refuse("switch_no_slot", "every RUN program slot is running / pending")
    keep = [*wkeep, chain_keep, lead_keep, st_keep, de.keep, de.statics, te.program.keep, te.rec, te.statics, te.outs, cur.ent.words, ak_keep,
            ple.keep if ple is not None else None, t, gl, new, scratch]
    drv.install(pid, body, keep=keep, pre=[rl.gate_load_op(gl, drv.L)], live=True)
    # the engine waits Python's stream behind the new batch's tensors / the joined request's reservation writes
    eng.order()
    gen = int(t.gen)
    # tuisignal-1109 S2: the switch's composition event -> the status page's seat block of the successor generation (row i = new.reqs[i], the order of
    # row_stops above). Composed AHEAD of the engine: the old generation's rounds go on until the switch round, the page keeps both blocks
    _sps.put_seats(gen, new.reqs)
    from flliper.srt import formhp_pool_rebuild as _rebuild

    _rebuild.first_round(True)          # qwen-1225: until somebody looked at the successor's first round (``DfRun._first_round_right``), no page goes to the disk store -- as at the RUN's start
    cur.comps[gen] = dict(te=te, de=de, ple=ple, ak=ak_rt, bs=bs, per_round=per_new, batch=new, delta=delta_new, lead_n=bs * block, tkey=tkey,
                          ak_widths=(list(ak_keep[-1]) if ak_rt is not None and ak_keep and isinstance(ak_keep[-1], list) else None),
                          ak_keys=(list(getattr(ak_rt, "_run_keys", None) or []) or None) if ak_rt is not None else None)
    cur.delta_latest = delta_new
    cur.sw_pids.append(pid)
    if ak_ops:
        cur.pins = [*cur.pins[-1:], ak_keep[0]]
    dfr.counts["switch_composed"] = dfr.counts.get("switch_composed", 0) + 1
    n = dfr.counts["switch_composed"]
    if n in dr._BOUNDARY_LOG_AT or n % 256 == 0:
        logger.info("%s stage=run switch composed n=%d rows %d -> %d (left %d, joined %d) key=%s pid=%d delta=%d ops=%d lead=%d statics=%d ple=%s ak=%s "
                    "compose_us_mean=%d max=%d (S-E1 step 2: successor program inside the RUN: statics / lead gather / epoch shift as FIRST_ONLY stream ops; compose_us = the scheduler thread's "
                    "Python time of one composition, outside the round path)", MARK, n, len(reqs), bs, len(dset),
                    len(jreqs), dr._key_name(tkey), pid, delta_new, len(body), len(lead_ops), len(st_ops), "yes" if ple is not None else "-", "yes" if ak_ops else "-",
                    int(dfr.counts.get("switch_compose_us", 0) / max(1, n)), int(dfr.counts.get("switch_compose_us_max", 0)))
    return types.SimpleNamespace(batch=new, rows=bs, pid=pid, keep=[t, gl], left=[reqs[i] for i in sorted(dset) if 0 <= i < len(reqs)], joined=jreqs, order=True,
                                 adopt=True, at_round=S_est, template=t, per_old=per_old)
