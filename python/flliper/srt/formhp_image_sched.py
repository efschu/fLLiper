# SPDX-License-Identifier: Apache-2.0
"""formhp-image-phase-1129 (384), step 3a of the image phase: the request's way inside the scheduler process -- queue at the intake, phase at the
next fully idle point, answer to the front. The hands are the real ones (``formhp_image_hands``) where this process has what they call.

``handle`` runs in the dispatcher of EVERY rank (control requests are broadcast); only the rank that answers the front (its ``send_to_tokenizer`` has
a socket) queues, a follower returns None. ``on_idle`` runs on the scheduler thread when the server is fully idle: no batch, nothing waiting. The
whole phase runs there, synchronously -- the text server stands still while the card is the image part's;
text requests that arrive meanwhile wait in the intake pipe and run when the phase is over.

One phase serves every request that is queued when it opens. The intake is not read inside a phase, so a request that arrives while an image is
being computed finds the phase gone and gets its own; letting image requests JOIN a standing phase is the entry gate's part at the front
(``formhp_image_phase.EntryGate``, step 3c)."""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, Optional, Tuple

from flliper.srt import formhp_image_exec as IX
from flliper.srt import formhp_image_phase as IP
from flliper.srt.managers.io_struct import ImageGenReqInput, ImageGenReqOutput

logger = logging.getLogger(__name__)

MARK = IP.MARK
#: the hands' factory of this process: ``factory(scheduler) -> formhp_image_exec.Hands``. None (the default) = the real hands
#: (``formhp_image_hands.build``) where this process has what they call; a test installs its own.
_HANDS: Dict[str, Any] = {"factory": None}
STATS: Dict[str, float] = {"asked": 0, "refused_at_intake": 0, "served": 0, "dry": 0, "refused": 0, "errors": 0, "phases": 0}


def install_hands(factory: Optional[Callable[[Any], IX.Hands]]) -> None:
    _HANDS["factory"] = factory


def _factory(sched: Any) -> Tuple[Optional[Callable[[Any], IX.Hands]], str]:
    """-> (the factory, "") or (None, why this process cannot run an image phase)."""
    if _HANDS["factory"] is not None:
        return _HANDS["factory"], ""
    try:
        from flliper.srt import formhp_image_hands as IH

        ok, why = IH.available(sched)
        return (IH.build, "") if ok else (None, why)
    except Exception as exc:  # noqa: BLE001 -- named: the intake refuses with it
        return None, f"the hands could not be read ({type(exc).__name__}: {str(exc)[:160]})"


def answers_front(sched: Any) -> bool:
    """Is this the rank whose answers reach the front? (A follower's sender has no socket.)"""
    ch = getattr(sched, "ipc_channels", None)
    return getattr(getattr(ch, "send_to_tokenizer", None), "socket", None) is not None


def handle(sched: Any, recv_req: ImageGenReqInput) -> Optional[ImageGenReqOutput]:
    if not answers_front(sched):
        return None
    STATS["asked"] += 1
    why = None
    if not IP.enabled():
        why = f"{MARK}: switched off ({IP.ENV}=0)"
    else:
        _f, why_not = _factory(sched)
        if _f is None:
            why = f"{MARK}: the image phase cannot run in this server -- {why_not}"
    if why is not None:
        STATS["refused_at_intake"] += 1
        logger.warning("%s request rid=%s %dx%d refused at the intake: %s", MARK, recv_req.rid, int(recv_req.width), int(recv_req.height), why)
        return ImageGenReqOutput(success=False, message=why, rid=recv_req.rid, http_worker_ipc=recv_req.http_worker_ipc)
    sched.__dict__.setdefault("_image_gen_queue", []).append((recv_req, time.monotonic()))
    return None


def _exec_of(sched: Any) -> IX.ImagePhaseExec:
    ex = sched.__dict__.get("_image_phase_exec")
    if ex is None:
        f, why = _factory(sched)
        if f is None:
            raise RuntimeError(why)
        ex = sched.__dict__["_image_phase_exec"] = IX.ImagePhaseExec(f(sched))
    return ex


def _answer(sched: Any, recv_req: ImageGenReqInput, out: ImageGenReqOutput) -> None:
    out.rid, out.http_worker_ipc = recv_req.rid, recv_req.http_worker_ipc
    sched.ipc_channels.send_to_tokenizer.send_output(out, recv_req)


def edit_facts(ex: IX.ImagePhaseExec, req: ImageGenReqInput) -> Tuple[int, int, int]:
    """(401) (width, height, reference images) the phase plans and computes this request with. An edit without a size (width / height 0)
    follows its reference image: the image part's own rule says the size (``Hands.model_output_size``, header read only). Raises with the
    reason when the image cannot be read or this server's image part cannot size an edit."""
    refs = len(req.images or ())
    w, h = int(req.width), int(req.height)
    if refs and (w <= 0 or h <= 0):
        fn = getattr(ex.h, "model_output_size", None)
        if fn is None:
            raise RuntimeError(f"{MARK}: this server's image part cannot size an edit -- send a size")
        w, h = (int(v) for v in fn(list(req.images)))
    return w, h, refs


def need_of(ex: IX.ImagePhaseExec, w: int, h: int, refs: int) -> float:
    """(401) The card MiB the image part needs for this request: with reference images the larger figure (the third argument only then, so
    hands that know text-to-image alone are called as before)."""
    return float(ex.h.model_need_mib(int(w), int(h), int(refs))) if refs else float(ex.h.model_need_mib(int(w), int(h)))


def on_idle(sched: Any) -> None:
    """The queued image requests get their phase. Never raises: a request that cannot be served is answered with the reason."""
    q = sched.__dict__.get("_image_gen_queue")
    if not q:
        return
    try:
        ex = _exec_of(sched)
    except Exception as exc:  # noqa: BLE001 -- no executor: every queued request is answered
        why = f"{MARK}: {type(exc).__name__}: {str(exc)[:240]}"
        for req, _t in q:
            STATS["refused"] += 1
            _answer(sched, req, ImageGenReqOutput(success=False, message=why))
        del q[:]
        return
    if ex.state == ex.RESTORING:
        ex.end()                               # the last phase's way back first; the requests stay queued
        return
    req0 = q[0][0]
    dry = req0.dry_run_mib is not None
    try:
        if dry:
            opened = ex.begin(0, 0, need_mib=float(req0.dry_run_mib), load=False)
        else:
            w0, h0, r0 = edit_facts(ex, req0)
            # (401) an edit is planned with its reference images' need; text-to-image as before (the executor asks the need itself)
            opened = ex.begin(w0, h0, need_mib=need_of(ex, w0, h0, r0)) if r0 else ex.begin(w0, h0)
        if not opened:
            return                             # the exchange still has loads in flight: the next idle tick
    except Exception as exc:  # noqa: BLE001 -- PhaseRefused (the card is as it was) or anything else: the request's answer, never the loop's end
        STATS["refused"] += 1
        _answer(sched, req0, ImageGenReqOutput(success=False, message=str(exc) if isinstance(exc, IX.PhaseRefused)
                                               else f"{MARK}: {type(exc).__name__}: {str(exc)[:240]}"))
        q.pop(0)
        return
    STATS["phases"] += 1
    begin_ms = float(ex.last.get("begin_ms", 0.0))
    if dry:
        # the DRY phase: given, held, taken back; the answer carries what was measured (the rows' own return goes on by the ticks that follow)
        req, t_in = q.pop(0)
        if int(req.dry_hold_ms) > 0:
            time.sleep(min(60.0, int(req.dry_hold_ms) / 1e3))
        m = {"waited": (time.monotonic() - t_in) * 1e3, "begin": begin_ms, "room_mib": float(ex.last.get("room_mib", 0.0)),
             "dense_released_mib": float(ex.last.get("dense_released_mib", 0.0)), "free_held_mib": float(ex.last.get("free_after_release_mib", -1.0))}
        for name, ms in ex.last.get("steps", ()):
            m["step:" + name] = float(ms)
        ok = ex.end()
        m["end"] = float(ex.last.get("end_ms", -1.0))
        for name, ms in ex.last.get("steps", ()):
            if name.startswith("back:"):
                m["step:" + name] = float(ms)
        STATS["dry"] += 1
        _answer(sched, req, ImageGenReqOutput(success=bool(ok), phase_ms=m, message=f"dry phase of {int(req.dry_run_mib)} MiB: "
                                              + ("given and taken back" if ok else "GIVEN, the way back stopped (tried again at the next tick)")))
        return
    first = True
    while q and q[0][0].dry_run_mib is None:
        req, t_in = q[0]
        if not first:
            # a standing phase serves only what its booking covers: a larger image (2048 behind 1024, an edit behind a text-to-image) keeps its
            # place and gets its own phase
            try:
                bigger = need_of(ex, *edit_facts(ex, req)) > float(ex.need_mib) + 1e-6
            except Exception:  # noqa: BLE001 -- unknown need: its own phase decides
                bigger = True
            if bigger:
                break
        first = False
        q.pop(0)
        t0 = time.perf_counter()
        try:
            kw = {k: v for k, v in (("seed", req.seed), ("num_inference_steps", req.num_inference_steps), ("negative_prompt", req.negative_prompt))
                  if v is not None}
            w, h, refs = edit_facts(ex, req)
            if refs:                           # (401) the reference image travels to the image part; no size named = it follows the image
                kw["images"] = list(req.images)
                if int(req.width) <= 0 or int(req.height) <= 0:
                    kw["size_from_reference"] = True
            res = ex.generate(req.prompt, w, h, **kw)
            img = res.get("image") if isinstance(res, dict) else res
            fmt = str(res.get("format", "png")) if isinstance(res, dict) else "png"
            STATS["served"] += 1
            _answer(sched, req, ImageGenReqOutput(success=True, image=bytes(img), format=fmt, seconds=time.perf_counter() - t0,
                                                 phase_ms={"waited": (time.monotonic() - t_in) * 1e3, "begin": begin_ms}))
        except Exception as exc:  # noqa: BLE001 -- this request's failure is its answer; the phase stands for the next one
            STATS["errors"] += 1
            logger.warning("%s image rid=%s failed: %s: %s | at: %s", MARK, req.rid, type(exc).__name__, str(exc)[:240], IX.where(exc))
            _answer(sched, req, ImageGenReqOutput(success=False, message=f"{MARK}: {type(exc).__name__}: {str(exc)[:240]}"))
    ex.end()                                   # False = a step of the way back failed: the next idle tick tries again (RESTORING above)
