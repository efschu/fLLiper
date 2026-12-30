# SPDX-License-Identifier: Apache-2.0
"""formhp-h2-1105 (H-1ms H2, FORMHP-LBW): launch-before-wait for the MTP / NEXTN (EAGLE v2) decode round of NF Form B.

WHAT THE CODE SHOWED (Linie 33d362ad9, read only; no MTP boot has reached decode yet). The MTP drafter of Form B
(``FLLIPER_FORMHP_DRAFTER=mtp`` -> ``--speculative-algorithm NEXTN``, ``EAGLEWorkerV2``) already runs SGLang's spec-overlap
v2 order "launch, then wait": the scheduler resolves the next round's lengths ON THE DEVICE (``FutureMap.resolve_seq_lens_cpu``:
``publish_ready.wait()`` on the schedule stream + ``new_seq_lens_buf[fi]``), and takes the host mirror only when a backend
asks for it (``needs_cpu_seq_lens``; the hybrid QSA/GDN target, the QSA multi-step draft and the MTP ring all opt out);
``eagle_prepare_for_decode`` reserves ``kv_committed_len + get_alloc_reserve_per_decode()`` without knowing round N's accept
(``kv_allocated_len >= device_seq_len + W`` by derivation, mem_cache/common.py); the overlap loop launches round N+1 and only
then waits for round N's result (``copy_done``). The DFLASH round's length wait before the verify (``_length_wait``, the H2
edge of host-takt-1ms-1104.md) has no counterpart there.

What still put a host wait for the device in front of the verify launch of that path, and what this module removes:

* ``ModelRunner._ensure_rope_cache_for_batch`` (formhp-ropeuvm2-1102): a batch without ``seq_lens_cpu`` takes its RoPE bound
  from ``spec_info.nxt_kv_lens_cpu`` -- which only the DFLASH draft input carries -- else ``int(seq_lens.max())`` every
  ``ROPE_NO_MIRROR_READ_EVERY`` (16) batches: a stream sync at the verify launch that waits for everything queued, i.e.
  round N's verify + draft extend and round N+1's draft. Every 16th MTP round the card ran dry for the host's whole
  pre-replay stretch and the host lost its one-round lead. Now ``eagle_prepare_for_decode`` hands its reservation bound
  (the allocated lengths it just computed, host numbers) to the draft input (``kv_reserve_bound_cpu``) and the round carries
  it to the verify input (:func:`carry_bound`): the RoPE fill never reads the device on that path.

Kept where it was (named, not changed here): the swap cascade's commit fence (``CascadeSwapDriver._fence_prev_round``,
``replay_done_event.synchronize()`` before a COMMIT part, H1's work) -- in the v2 order the host meets it a whole verify
early, the H1 slot (PREWAIT) does not exist in this worker; see the H2/H3 report.

The verdict (``FORMHP-LBW``): once per process at the first decode round of an EAGLE v2 worker -- whether the host length
read sits before the launch (``needs_cpu_seq_lens`` over the backends the FutureMap decided on, naming each backend that
asks) and whether the RoPE bound is host-known. Then one ``FORMHP-LBW-COUNT`` line every ``COUNT_EVERY`` rounds. Once per
FEATURE-EFFECT window with rounds the same figures close as ``FEATURE-EFFECT name=lbw-rope-bound`` (the window's rounds / bound /
rope_bound / rope_device_reads; target = no device read), so the effect is readable even when fewer than ``COUNT_EVERY`` rounds
ran. The collector is armed at module import, not in the round glue: the first window of every process closes one line, and a
process whose rounds never pass this glue reads ``idle: no decode round ... since process start`` there (FINDING label, not
graded); later rounds-free windows stay silent (formhp-fewirkung-1108b, review B-1..B-3). The round path itself does no
FEATURE-EFFECT work (B-5).

Switch ``FLLIPER_FORMHP_LAUNCH_BEFORE_WAIT`` (default on; 0/false/no/off = no bound is handed over, every RoPE fill takes
the old slack + device read). Read once per process (a test resets with :func:`reset_for_tests`).

Gefahrrichtung (stale lengths / pages): the bound is the RESERVATION, never a length -- every position the verify of round
N+1 reads or writes is below ``kv_allocated_len`` (the derivation the reserve already has to satisfy for the KV writes).
A batch whose membership changed after the reservation (``filter_batch`` / ``merge_batch``) drops the bound (old path for
that round). Values, stream order and collective order are unchanged; only where a host number comes from.

Fremdprojekte: SGLang spec-overlap v2 (``eagle_worker_v2`` + ``FutureMap`` + ``event_loop_overlap``, Apache-2.0) is the order
this worker already has (nothing to port); vLLM V1 async scheduling (``async_scheduler.py``, Apache-2.0) books placeholders
for the spec tokens and corrects later -- the same "reserve the maximum, use the reservation as the bound" idea this module
applies to the RoPE fill.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Iterable, List, Optional, Tuple

logger = logging.getLogger(__name__)

__all__ = ["ENV", "MARK", "enabled", "set_bound", "carry_bound", "drop_bound", "bound_of", "note_rope_bound",
           "note_rope_device_read", "verdict", "maybe_verdict", "stats", "reset_for_tests"]

ENV = "FLLIPER_FORMHP_LAUNCH_BEFORE_WAIT"
MARK = "FORMHP-LBW"
ATTR = "kv_reserve_bound_cpu"
COUNT_EVERY = 4096

_on: Optional[bool] = None
_said = False
_stats = {"rounds": 0, "bound": 0, "rope_bound": 0, "rope_device_reads": 0, "dropped": 0}


def enabled() -> bool:
    global _on
    if _on is None:
        _on = str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")
    return _on


def set_bound(spec_info: Any, nxt_kv_lens_cpu: Any) -> bool:
    """``eagle_prepare_for_decode``: the reservation it just made (host int32 tensor, one entry per request = the allocated
    length) becomes the draft input's bound. False when off / no draft input."""
    if spec_info is None or not enabled():
        return False
    try:
        setattr(spec_info, ATTR, nxt_kv_lens_cpu)
    except Exception:  # noqa: BLE001 -- a frozen stub (tests): no bound, the old path
        return False
    _stats["bound"] += 1
    return True


def bound_of(spec_info: Any) -> Any:
    return getattr(spec_info, ATTR, None) if spec_info is not None else None


def carry_bound(src: Any, dst: Any) -> None:
    """The round: the draft input's bound goes onto the verify input it built (same requests, same order, same round)."""
    if dst is None:
        return
    try:
        setattr(dst, ATTR, bound_of(src) if enabled() else None)
    except Exception:  # noqa: BLE001
        pass


def drop_bound(spec_info: Any) -> None:
    """``filter_batch`` / ``merge_batch``: the request set changed after the reservation -- no bound for this round."""
    if spec_info is not None and getattr(spec_info, ATTR, None) is not None:
        try:
            setattr(spec_info, ATTR, None)
            _stats["dropped"] += 1
        except Exception:  # noqa: BLE001
            pass


def note_rope_bound() -> None:
    _stats["rope_bound"] += 1


def note_rope_device_read() -> None:
    _stats["rope_device_reads"] += 1


def _backend_flags(backends: Iterable[Any]) -> List[Tuple[str, bool]]:
    out = []
    for b in backends:
        if b is None:
            continue
        out.append((type(b).__name__, bool(getattr(b, "needs_cpu_seq_lens", True))))
    return out


def verdict(worker: Any, server_args: Any = None) -> str:
    """The ``FORMHP-LBW`` line of this process (returned and logged). ``needs_cpu_seq_lens`` is recomputed with the
    FutureMap's own rule (``decide_needs_cpu_seq_lens`` over ``spec_v2_attn_backends``)."""
    global _said
    _said = True
    try:
        backends = tuple(getattr(worker, "spec_v2_attn_backends", ()) or ())
    except Exception:  # noqa: BLE001 -- a worker without draft backends (shadow rank)
        backends = ()
    flags = _backend_flags(backends)
    needs = None
    if server_args is not None:
        try:
            from flliper.srt.managers.overlap_utils import decide_needs_cpu_seq_lens

            needs = bool(decide_needs_cpu_seq_lens(server_args, backends))
        except Exception:  # noqa: BLE001
            needs = None
    if needs is None:
        needs = any(f for _n, f in flags)
    asking = [n for n, f in flags if f]
    order = ("NATIVE: the host length mirror is not read before the launch (spec-v2 order: launch N+1, then wait for N)"
             if not needs else
             "BLOCKED: the scheduler reads the host length mirror BEFORE the launch (resolve_seq_lens_cpu waits for round N), "
             "asked by " + (", ".join(asking) if asking else "the server args (TBO / ngram)"))
    rope = (f"RoPE bound = the reservation (host numbers, no device read; {ENV}=1)" if enabled() else
            f"RoPE bound = slack + a device read every 16 batches ({ENV}=0)")
    line = (f"{MARK} {type(worker).__name__}: {order}; {rope}; backends="
            + ",".join(f"{n}:{'cpu' if f else 'dev'}" for n, f in flags))
    logger.info(line)
    return line


FE_NAME = "lbw-rope-bound"
#: formhp-fewirkung-1108b: the cursor of the window collector (last booked totals per ``_stats`` key), the once-flags of the
#: record and of the boot marker. The ROUND PATH does no FEATURE-EFFECT work at all (review B-5):
#: :func:`maybe_verdict` only bumps ``_stats``; the collector (side thread every ``collect_s`` / the inline close, never
#: per round) books the deltas and the window's reads-per-round sample. The collector is armed ONCE at module import (the
#: EAGLE v2 worker imports this module at its own import) -- so a process whose decode rounds never pass this glue still closes
#: ONE line per boot (the boot marker), and that line says what was measured: no round through the glue since process start.
_cur = {"rounds": 0, "bound": 0, "rope_bound": 0, "rope_device_reads": 0, "dropped": 0}
_reg = [False]
_boot_said = [False]


def _fe_verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
    """The window's verdict of ``lbw-rope-bound`` from the booked counters (target: no device read before the launch).
    A window without rounds grades nothing: ``idle`` (FINDING label, window scope, with the process total) or ``inactive``
    when the switch is off (read once per process) -- never the graded ``NO_EFFECT``, which needs a reference."""
    c = f.counters
    rounds = int(c.get("rounds", 0))
    reads = int(c.get("rope_device_reads", 0))
    total = int(_stats["rounds"])
    extra = (f"rounds={rounds} bound={int(c.get('bound', 0))} rope_bound={int(c.get('rope_bound', 0))} "
             f"rope_device_reads={reads} dropped={int(c.get('dropped', 0))} rounds_since_start={total} "
             f"boot_said={int(c.get('boot_status', 0))}")
    if not enabled():
        return "inactive", f"inactive: {ENV}=0 (no bound handed over, every RoPE fill takes the old slack + device read)", extra
    if rounds <= 0:
        if total <= 0:
            return "idle", ("idle: no decode round has passed the FORMHP-LBW glue (eagle_worker_v2 round) since process start; "
                            "measured up to this window"), extra
        return "idle", "idle: no decode round through the FORMHP-LBW glue in this window", extra
    if reads == 0:
        return "OK", f"{rounds} round(s) rode the reservation - no device read before the launch", extra
    return "IMPL_GAP", f"{reads} device read(s) stayed against target 0 ({rounds} round(s))", extra


def _register(fe: Any) -> None:
    """Register the hypothesis once per process (the flag keeps ``fe.register``'s blocking lock off every later call)."""
    if _reg[0] and FE_NAME in fe._FEATURES:
        return
    fe.register(FE_NAME, "rope_device_reads_per_round", 0.0, 0.0,
                cost="none (host numbers the reservation already has)", physics_src="the reservation is a host bound: no read needed",
                verdict_fn=_fe_verdict)
    _reg[0] = True


def _arm() -> None:
    """Attach the window collector to the existing FEATURE-EFFECT close (no new thread, no new timer). Called once at module
    import (and by :func:`reset_for_tests`, which stands for a fresh process); ``FLLIPER_FEATURE_EFFECT`` is read here once."""
    try:
        from flliper.srt import feature_effect as fe

        if fe.on():
            fe.add_collector(_collect)
    except Exception:  # noqa: BLE001 -- an instrument never breaks the import
        pass


def _collect() -> None:
    """Book the ``_stats`` deltas into FEATURE-EFFECT ``lbw-rope-bound`` (side thread every ``collect_s`` / inline close).
    The boot marker ``boot_status`` is booked ONCE per process (review B-2: not per collector run) -- the first window closes
    a line even without rounds; later windows without rounds stay silent (``evaluate`` returns None). With rounds in the delta,
    one sample ``device reads per round`` of this stretch goes to the main metric."""
    try:
        from flliper.srt import feature_effect as fe

        if not fe.on():
            return
        _register(fe)
        if not _boot_said[0]:
            _boot_said[0] = True
            fe.count(FE_NAME, "boot_status")
        d = {}
        for k in _cur:
            v = int(_stats[k]) - _cur[k]
            if v:
                _cur[k] += v
                d[k] = v
                fe.count(FE_NAME, k, float(v))
        if d.get("rounds", 0) > 0:
            fe.observe(FE_NAME, float(d.get("rope_device_reads", 0)) / float(d["rounds"]))
    except Exception:  # noqa: BLE001 -- an instrument never breaks the close
        pass


def maybe_verdict(worker: Any, server_args: Any = None) -> None:
    """One truth test per round once the verdict is out; a count line every ``COUNT_EVERY`` rounds. No FEATURE-EFFECT call
    here (formhp-fewirkung-1108b B-5): the collector reads ``_stats`` off the round path."""
    _stats["rounds"] += 1
    if not _said:
        try:
            verdict(worker, server_args)
        except Exception:  # noqa: BLE001 -- an instrument never breaks the round
            pass
        return
    if _stats["rounds"] % COUNT_EVERY == 0:
        logger.info("%s-COUNT rounds=%d bound=%d rope_bound=%d rope_device_reads=%d dropped=%d", MARK, _stats["rounds"],
                    _stats["bound"], _stats["rope_bound"], _stats["rope_device_reads"], _stats["dropped"])


def stats() -> dict:
    return dict(_stats)


def reset_for_tests() -> None:
    """A fresh process: switch re-read, counters / cursors / once-flags cleared, the collector re-armed like the import does."""
    global _on, _said
    _on = None
    _said = False
    for k in _stats:
        _stats[k] = 0
    for k in _cur:
        _cur[k] = 0
    _reg[0] = False
    _boot_said[0] = False
    _arm()


# formhp-fewirkung-1108b B-3/B-5: armed ONCE at import (eagle_worker_v2 imports this module at its own import) -- not from the
# round glue, so a process whose rounds never reach :func:`maybe_verdict` still closes its one boot line.
_arm()
