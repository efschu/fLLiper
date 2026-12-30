# SPDX-License-Identifier: Apache-2.0
"""formhp-ropelazy-1108: the lazy RoPE cos/sin fill for the C++ round engine, bound to the RUN EVENTS (offer, join).

THE HOLE (review-cxxselftest-1108, HOCH): the lazy cos/sin reservation (lazy_cos_sin_cache, T1) is filled only by
``ModelRunner._ensure_rope_cache_for_batch``, i.e. only inside ``ModelRunner.forward()``. After the arming the engine runs every decode round
without a Python forward (CXXLOOP / CXXRUN), and neither the offer, the pause, the hand-back, the leave nor the join filled anything; the CXXLOOP
fingerprint checks the cache POINTER only and ``FLLIPER_ROPE_LAZY_VERIFY`` checks in ``forward()`` only. A prefill that ended at p with
p + margin < filled, followed by more decode than ``filled - p``, read unwritten managed rows (cos = sin = 0 at best: wrong attention, no error)
until the next prefill -- at every 65536-row chunk edge, in the target and the draft cache.

THE FIX: the host knows the RUN's whole reach at the two events that set it --

* the OFFER (``DfRun.offer``): after the KV pre-reservation every row's ``kv_allocated_len`` = rd0 + (grant + lag) x block is the end the gate
  (``max_len = min(kv_allocated_len, lim)``, ``max_phys`` likewise) can never let a row pass;
* the JOIN (``formhp_df_switch._compose``): the joined rows' reservation, the same bound for the rows the successor composition adds.

Nothing else grows a row's reach inside a RUN (pause / resume / hand-back / leave keep or shrink it; ``RunDriver.grant`` has no caller). So
``max(kv_allocated_len) + margin`` (the model runner's own ``_rope_lazy_batch_margin``) plus the host-known staged YaRN offset (``rope_stages``)
goes to ``lazy_cos_sin_cache.fill_in_place`` -- every installed cache, target and draft -- on the CURRENT stream (the offer and the join run in
the scheduler's forward-stream context), BEFORE ``engine.order()`` (``RunDriver.start`` / ``eng.order()`` in the join): the engine's first
round waits the order event on the device, no host sync. The fill writes in place, the address stays, the recorded programs stay valid; it
never reallocates (``fill_in_place`` clamps at the reservation instead, named).

NOT IN THE ROUND PATH: the call costs one int comparison (bound < the smallest filled count) at an event the scheduler thread serves anyway; a
fill happens once per 65536-row chunk crossed (``FLLIPER_ROPE_LAZY_CHUNK_ROWS``). Never inside a recording (``formhp_round_record.active()``) or
a stream capture: named and refused (the caller's RUN does not start; today's Python round fills in ``forward()``), never silently skipped.

INSTRUMENT (every feature logs its effect): one ``FORMHP-ROPE-EVENT fill`` line per fill -- where, module, rows old -> new, the bound and its
parts, host ms; the device ms of a fill is read by event at the NEXT event (``query()``, never a sync) and logged as ``fill gpu``.
``FLLIPER_FORMHP_ROPE_EVENT_FILL=0`` = off (default ON). ``FLLIPER_ROPE_LAZY_VERIFY=1`` additionally proves the bound host-side at the event
(``verify_positions_are_filled``: no device read here, the bound is a host number).

Fremdprojekte: upstream SGLang reserves the RoPE cache eagerly (no lazy cache, no C++ round engine) -- nothing to take; vLLM V1 async
scheduling (reserve placeholders, the reservation is the bound) is the pattern, as in formhp_lbw; PyTorch ``torch.cuda.Event.query()`` for the
non-blocking device-time read.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, Iterable, List, Optional

import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-ROPE-EVENT"

_COUNTS: Dict[str, int] = {}
_SAID: Dict[str, int] = {}
#: the device-time events of the last fill (start, end, where, rows text): read at the next event by ``query()``, never synchronized
_PENDING: List[Any] = []


def on() -> bool:
    """``FLLIPER_FORMHP_ROPE_EVENT_FILL`` (default ON)."""
    return str(os.environ.get("FLLIPER_FORMHP_ROPE_EVENT_FILL", "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def counts() -> Dict[str, int]:
    return dict(_COUNTS)


def reset_for_tests() -> None:
    _COUNTS.clear()
    _SAID.clear()
    _PENDING.clear()


def _count(name: str, n: int = 1) -> None:
    _COUNTS[name] = int(_COUNTS.get(name, 0)) + int(n)


def _say(key: str, level: int, msg: str, *args: Any) -> None:
    """Named at the first occurrences of ``key`` and then every 256th (an event is rare; a stuck refusal must not flood)."""
    n = int(_SAID.get(key, 0)) + 1
    _SAID[key] = n
    if n <= 4 or n % 256 == 0:
        logger.log(level, msg + " (n=%d)", *args, n)


def margin(w: Any) -> int:
    """The model runner's own lazy-fill margin (``_rope_lazy_batch_margin`` = steps x draft x safety + FLLIPER_ROPE_CACHE_SAFETY_MARGIN), the
    larger of target and draft runner; without a runner (unit context) the same terms from the env with one block as the draft."""
    best = None
    for name in ("model_runner", "draft_model_runner"):
        v = getattr(getattr(w, name, None), "_rope_lazy_batch_margin", None)
        if isinstance(v, int) and not isinstance(v, bool):
            best = v if best is None else max(best, v)
    if best is not None:
        return int(best)
    try:
        from flliper.srt.environ import envs

        return int(envs.FLLIPER_SPEC_EXPANSION_SAFETY_FACTOR.get()) * int(getattr(w, "block_size", 0) or 0) + int(
            envs.FLLIPER_ROPE_CACHE_SAFETY_MARGIN.get())
    except Exception:  # noqa: BLE001 -- no env registry: the documented defaults (factor 2, margin 256)
        return 2 * int(getattr(w, "block_size", 0) or 0) + 256


def staged_extra(batch: Any) -> int:
    """The host-known largest staged-YaRN row offset of the batch's requests (``rope_stages``; 0 without staged rotary) -- the same stash
    ``forward_batch_info`` gives the model runner's hook (``_rope_staged_extra``)."""
    stages = getattr(batch, "rope_stages", None) if batch is not None else None
    if not stages:
        return 0
    try:
        from flliper.srt.layers.rotary_embedding.yarn_staged import request_offsets

        offs = request_offsets(stages)
    except Exception:  # noqa: BLE001 -- no staged geometry: no offset
        return 0
    return int(max(offs)) if offs else 0


def _poll_pending() -> None:
    """The device time of the last fill, read only when its end event is done (``query()``; never a sync)."""
    while _PENDING:
        ev0, ev1, where, rows = _PENDING[0]
        try:
            if not ev1.query():
                return
            ms = float(ev0.elapsed_time(ev1))
        except Exception:  # noqa: BLE001 -- an instrument
            _PENDING.pop(0)
            return
        _PENDING.pop(0)
        _count("fill_gpu_us", int(ms * 1000))
        logger.info("%s fill gpu at=%s rows %s: %.3f ms device (stream order before the RUN's first round)", MARK, where, rows, ms)


def fill_for_run(w: Any, batch: Any, reqs: Optional[Iterable[Any]] = None, where: str = "offer",
                 row_ends: Optional[List[int]] = None) -> Optional[str]:
    """Fill every lazy cos/sin cache up to the RUN's host bound: ``max(kv_allocated_len)`` of ``reqs`` (default ``batch.reqs``) + margin, +
    the staged offset for the staged cache. Call AFTER the KV reservation that sets ``kv_allocated_len`` and BEFORE ``engine.order()``.

    Returns None when the reach is covered (filled now or before), else a refusal text (the RUN / the join must not start: rows it would read
    stay unwritten) -- a recording or capture in progress, a cache whose hard bound (without the margin) is past its reservation, or one whose
    buffer moved. A clamp that only cuts the margin is no refusal: the gate never lets a row past ``kv_allocated_len``.

    ``row_ends`` (formhp-yarnstage-run-1108, review ropelazy-1108 (3)): per row of ``reqs`` the gate's EXCLUSIVE bound (max(max_len, max_phys)).
    With a staged rotary the staged cache then gets exactly max_i(end_i - 1 + OFF[stage_i]) + margin (``formhp_yarn_run.staged_need``) instead of
    max(kv_allocated_len) + max(OFF): a top-stage row near ctx is covered (capacity = OFF[S] + S x original + lookahead) instead of refused."""
    if not on():
        return None
    from flliper.srt.layers.rotary_embedding import lazy_cos_sin_cache as lc

    if not lc.any_installed():
        return None
    rows = list(batch.reqs if reqs is None else reqs)
    top = max((int(getattr(r, "kv_allocated_len", 0) or 0) for r in rows), default=0)
    if top <= 0:
        return None
    if _PENDING:
        _poll_pending()
    mg = margin(w)
    bound = top + mg
    extra = staged_extra(batch)
    s_need = None
    if row_ends is not None and len(row_ends) == len(rows):
        from flliper.srt.speculative import formhp_yarn_run as _yr

        hard = _yr.staged_need(rows, row_ends)
        if hard is not None:
            s_need = int(hard) + mg
            extra = max(0, s_need - bound)    # the same reach for the host-side verify below
    _count("calls")
    if max(bound + max(0, extra), s_need or 0) < lc.min_filled():
        return None   # the fast path: every cache covers the reach (one int comparison)
    from flliper.srt.speculative import formhp_round_record as _rrec

    if _rrec.active() is not None:
        _count("refused_recording")
        _say("rec", logging.WARNING, "%s at=%s NOT filled: a recording is active (bound %d) -- the RUN does not start, today's round fills",
             MARK, where, bound)
        return "inside a recording"
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        _count("refused_capture")
        _say("cap", logging.WARNING, "%s at=%s NOT filled: the stream is capturing (bound %d) -- the RUN does not start, today's round fills",
             MARK, where, bound)
        return "inside a stream capture"
    ev0 = ev1 = None
    if torch.cuda.is_available():
        try:
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ev0.record()
        except Exception as _gone:  # noqa: BLE001 -- an instrument
            from flliper.srt.distributed.device_communicators.barlink_abort_gate import note_poison

            note_poison("formhp_rope_event.fill_for_run", _gone)
            ev0 = ev1 = None
    t0 = time.perf_counter()
    try:
        got = lc.fill_in_place(bound, extra, slack=mg, staged_need=s_need)
    except Exception as exc:  # noqa: BLE001 -- formhp-ropelazy-fix-1108: the row build allocates (arange / einsum / cos / sin / cat on the
        # forward stream; an OOM on a full card is the realistic case). The offer / join runs in the scheduler thread with no handler above it
        # (DfRun.offer, formhp_df_switch.compose catch only their own refusals): an exception here was a dead scheduler. A fill that raised
        # left ``state.filled`` where it was (base._ensure_cos_sin_cache_length sets it after the write), so the RUN is refused by name and
        # today's round fills in forward().
        _count("refused_fill_error")
        _say("err", logging.WARNING, "%s at=%s fill FAILED (%s: %s; bound %d) -- the RUN does not start, today's round fills", MARK, where,
             type(exc).__name__, str(exc).splitlines()[0][:200] if str(exc) else "", bound)
        return f"fill failed: {type(exc).__name__}"
    host_ms = (time.perf_counter() - t0) * 1e3
    bad = []
    grew = []
    for e in got:
        if e["moved"]:
            bad.append(f"{e['module']} buffer moved (need {e['need']})")
            continue
        if e["new"] > e["old"]:
            grew.append(f"{e['old']}->{e['new']}")
            _count("fills")
            _count("rows", int(e["new"]) - int(e["old"]))
            logger.info("%s fill at=%s module=%s rows %d -> %d (need %d = max kv_allocated_len %d + margin %d%s; capacity %d) host %.3f ms "
                        "(fills=%d; at the RUN event, never in the round path)", MARK, where, e["module"], e["old"], e["new"], e["need"], top, mg,
                        (f" staged per row {s_need - mg}" if s_need is not None else f" + staged {extra}") if e["need"] > bound else "", e["capacity"],
                        host_ms, _COUNTS.get("fills", 0))
        if e["uncovered"]:
            bad.append(f"{e['module']} need {e['need'] - mg} past the reservation {e['capacity']}")
        elif e["clamped"]:
            _count("clamped_margin")   # only the margin was past the reservation: the gate's bound (kv_allocated_len) is covered
            _say("clamp", logging.INFO, "%s at=%s module=%s margin clamped at the reservation %d (need %d, hard bound %d covered)", MARK, where,
                 e["module"], e["capacity"], e["need"], e["need"] - mg)
    if grew:
        _count("fill_host_us", int(host_ms * 1000))
        if ev1 is not None:
            try:
                ev1.record()
                _PENDING.append((ev0, ev1, where, ",".join(grew)))
            except Exception:  # noqa: BLE001
                pass
    if bad:
        _count("refused_uncovered")
        _say("bad", logging.WARNING, "%s at=%s UNCOVERED: %s -- the RUN does not start (the engine never reallocates the cache; today's round "
             "decides)", MARK, where, "; ".join(bad))
        return "uncovered: " + "; ".join(bad)
    try:
        from flliper.srt.environ import envs

        if envs.FLLIPER_ROPE_LAZY_VERIFY.get():
            lc.verify_positions_are_filled(bound, extra, where=f"{MARK} {where}")
    except AssertionError:
        raise
    except Exception:  # noqa: BLE001 -- no env registry
        pass
    return None
