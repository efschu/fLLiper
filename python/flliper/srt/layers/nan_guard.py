"""FLLIPER_NAN_GUARD=1: name the first layer and forward in which a hidden
state stops being finite (Task #49, 19.09.: '!!!' answers = token 0 = NaN
logits at 259k tokens, in some boots and not in others). One reduction per
guarded tensor per forward, skipped under graph capture; the first hit per
layer is logged with the forward mode, row count and context depth, later
hits are only counted. Off = zero cost.

formhp-nanguard-async-1102 (formb230t py-spy on TP0, 02.11.: 2-3 of 15
main-thread samples sat in ``check`` line ``.item()`` -- one host<->device
sync per MoE layer per eager forward, the host stalls until the GPU drained
that layer instead of queueing the next one): with FLLIPER_NAN_GUARD_ASYNC
(default ON) a CUDA check stays on the device -- the ``isfinite().all()``
flag is copied non-blocking into a pinned ring slot behind a CUDA event and
read LAGGED, by ``event.query()`` (no sync), on a later check. A hit is
logged exactly as before (tag, layer, forward mode, rows, context depth --
captured at enqueue time) with ``read lagged``; it then arms the synchronous
check for the next SYNC_AFTER_HIT checks, so the caller's discriminator
(``qwen4_exp._nan_discriminate``, which needs the live tensors) runs on the
next non-finite layer as it did before. 0 = Notaus: every check synchronous.

formhp-nanlong-1104 (230bn): a lagged hit carries the
forward's request ids (``forward_batch.rids``, taken by reference at enqueue,
no copy) to the Form B NaN response, so an incident names the requests that
computed on non-finite rows; the synchronous window after a hit covers two
checks per MoE layer (``mlp_in`` + ``mlp_out``, see qwen4_exp / formhp_pfgraph).

formhp-nanpurge-1104: the hit also carries the forward's extend starts
(``extend_prefix_lens_cpu``, by reference like the rids) -- the poison depth of
each request for the purge of a resolved incident (formhp_nan_purge).

formhp-nanguard-flag-1105 v2 (230cc 05.11. "[nan-guard] COST per 60 s": mlp_in
n=3457/min, mean 109 us up to 182 us per call; review a9d7e8de): the async
path's per-CALL host work was the price -- ``isfinite().all().reshape(1)``
(three dispatches, two allocations), a D2H ``copy_``, a fresh
``torch.cuda.Event()`` + record, a queue entry, a per-call ``event.query``
drain and a host ``seq_lens.max().item()`` for the depth. The FLAG path
(FLLIPER_NAN_GUARD_FLAG, default ON) makes the check a WRITE: every site
((tag, layer) -> slot) owns one byte in one persistent device buffer,
written in place by ``torch.all(torch.isfinite(t), out=slot_view)`` -- two
dispatches, no per-call copy, event, queue entry or depth read; the round's
report context (mode, depth, rids, extend starts) is captured ONCE at its
first write and the forward_batch is only weak-held. Reads: the buffer goes
to a pinned ring row behind one event at a cadence
(FLLIPER_NAN_GUARD_FLAG_ARM checks, default 16), at the round completion
(forward_batch identity change) and from the cascade driver's tick
(:func:`round_read`, at its HEAD, BEFORE ``formhp_nan_response.tick``).
Rounds are NUMBERED; the completion copies (when anything is newer than the
last arm) and ALWAYS clears the buffer (``fill_(True)``, stream order behind
that copy), so every arm sees only writes of its own round and its rids
belong to that round; reports dedupe per (slot, round) -- v1's per-slot
re-arm and pending-row clear erased the FOLLOWING round's hit with its rids
(g1). A full ring waits for the oldest arm under ``CAPTURE_GATE.foreign``
and reads it instead of skipping (g2); copy and fill run on the stream that
made the round's FIRST write (writer-stream, v3 SOLL -- protects a future
caller of tick from another stream; today round_start is the forward/replay
stream itself); a completion from a different stream lets that stream wait
on the writer so no next-round write slips before the fill. round_read's
whole body is under ``CAPTURE_GATE.foreign`` (g3, the 230ba class) and waits
its own arm when the finished round wrote, so the hit is noted inside the
same tick. Same detection: every site still reduces the whole tensor every
eager round (no sampling, no thinning). The async queue path stays as the
Altpfad: FLLIPER_NAN_GUARD_FLAG=0 restores exactly formhp-nanguard-async
behaviour, FLLIPER_NAN_GUARD_ASYNC=0 the full sync check.

nemochonk-1224 (start 16e, 24.12.2026, its own COST lines): 11 to 49 ms of the scheduler's thread in a wide
prompt pass of the Qwen, 81 us a check without ranges, 165 with three. Two causes:
* a wide pass runs as two to four RANGES that take turns, each with a forward_batch of its own (formhp_pf_overlap), so
  every turn looked like a new round and paid a round's end: copy, event, clear, two streams asked. The round is the
  pass now (``formhp_pf_overlap.current``). A site written again in the same round gets a slot of its own -- the second
  range would have covered the first one's verdict -- and a hit names the requests of the range it lies in;
* one dispatch instead of two: the SUM of the tensor goes into the slot (float32). NaN and inf survive any sum, and a sum
  that leaves float32 (3e38) means activations nobody could use. ``isfinite().all()`` built a bool tensor of the whole
  activation first (42 MB at 16 384 rows) and read it once more.
"""
from __future__ import annotations

from flliper.srt.formhp_capture_gate import gated_pin as _gated_pin, gated_pin_if as _gated_pin_if, CAPTURE_GATE  # capgate-1103: capture-unsafe pinned alloc under the gate; CAPTURE_GATE for the flag path's tick device work (g3, review a9d7e8de)
import collections
import contextlib
import logging
import os
import sys
import time
import weakref
from typing import Any, Dict, Optional

import torch

logger = logging.getLogger(__name__)

_STATE = {"on": None, "hits": {}, "total": 0}
MAX_LOGGED_PER_LAYER = 1

# formhp-nanguard-async-1102: lagged device checks
ASYNC_RING = 4096          # pinned 1-byte slots; a slot is reused only after its entry drained
ASYNC_QUEUE_CAP = 2048     # entries in flight; above it the oldest is waited for (never reached in a forward of 48 layers)
SYNC_AFTER_HIT = 128       # synchronous checks after a lagged hit (mlp_in + mlp_out per layer: 64 layers), so the discriminator sees the live tensors
_ASYNC = {"on": None, "q": collections.deque(), "ring": None, "i": 0, "sync_left": 0, "lagged_hits": 0}


def nan_guard_on() -> bool:
    if _STATE["on"] is None:
        _STATE["on"] = os.environ.get("FLLIPER_NAN_GUARD", "0").strip() not in ("", "0")
    return bool(_STATE["on"])


def nan_guard_async_on() -> bool:
    """``FLLIPER_NAN_GUARD_ASYNC`` (default ON, formhp-nanguard-async-1102); 0 = the synchronous check per call."""
    if _ASYNC["on"] is None:
        _ASYNC["on"] = os.environ.get("FLLIPER_NAN_GUARD_ASYNC", "1").strip().lower() not in ("0", "off", "false", "no")
    return bool(_ASYNC["on"])


# --------------------------------------------------------------------------
# formhp-nanguard-flag-1105: device-side flag slots, read at the round boundary (see module docstring)
# --------------------------------------------------------------------------

FLAG_PIN_RING = 64          # pinned full-buffer copies in flight (one arm = one row); a full ring WAITS for the oldest (g2)
FLAG_SLOTS0 = 256           # first buffer capacity in sites, doubles on demand up to FLAG_SLOTS_MAX
FLAG_SLOTS_MAX = 65536
FLAG_SEEN_KEEP = 4          # rounds of (slot, round) dedupe memory kept behind the current round

_FP: Dict[str, object] = {
    "on": None, "arm": None,
    "buf": None,        # device float32 [cap]: the sum of the site's tensor (1 = not written this round); one slot per (tag, layer) and write; cleared at every round completion
    "cap": 0,
    "dev": None,
    "sites": [],        # slot -> (tag, layer)
    "slot": {},         # (tag, layer) -> slot; (tag, layer, n) for the n-th further write of one round (a pass in ranges)
    "nth": {},          # (tag, layer) -> writes in the current round
    "range": [],        # slot -> the so-manieth write of a round it takes: in a pass in ranges the range's number
    "views": [],        # slot -> persistent 0-dim view into buf (the out= target)
    "rows": [],         # slot -> [numel, rows] refreshed at every write
    "pin": None,        # pinned float32 [FLAG_PIN_RING, cap]
    "ri": 0,            # ring cursor
    "q": collections.deque(),   # arms in flight: (ev, pin_row, round, mode_s, depth, rids, starts)
    "since": 0,         # writes since the last arm
    "round": 0,         # number of the round being written (arms carry it; dedupe is per (slot, round))
    "wrote": False,     # the current round wrote at least once -> a round completes EXACTLY once (check boundary or tick)
    "meta": None,       # (mode_s, depth, rids, starts) of the current round, computed once at its first write
    "stream": None,     # the CUDA stream of the round's FIRST write (v3 SOLL): copy + fill run there, ordered after the writes
    "fbref": None,      # weakref to the forward_batch being written (identity = round boundary); no strong hold (review Q4)
    "fbstrong": None,   # only when the batch object is not weakref-able
    "pass": None,       # weakref to the wide pass whose ranges write (formhp_pf_overlap.Wavefront), None = a forward in one piece
    "metas": [],        # what ``meta`` is, per range of the round; the arms carry the list by reference
    "seen": {},         # round -> set of already reported slots (dedupe; pruned at completions)
    "ovf": 0,           # sites past FLAG_SLOTS_MAX (sync fallback, logged once)
}
_FLAG_WRITE_ERR = False


def nan_guard_flag_on() -> bool:
    """``FLLIPER_NAN_GUARD_FLAG`` (default ON, formhp-nanguard-flag-1105); 0 = the async queue path (Altpfad)."""
    if _FP["on"] is None:
        _FP["on"] = os.environ.get("FLLIPER_NAN_GUARD_FLAG", "1").strip().lower() not in ("0", "off", "false", "no")
    return bool(_FP["on"])


def _flag_arm_every() -> int:
    """``FLLIPER_NAN_GUARD_FLAG_ARM`` (default 16 checks): cadence of the mid-round buffer reads."""
    if _FP["arm"] is None:
        try:
            v = int(os.environ.get("FLLIPER_NAN_GUARD_FLAG_ARM", "16"))
        except ValueError:
            v = 16
        _FP["arm"] = max(1, v)
    return int(_FP["arm"])


def _flag_grow(new_cap: int) -> None:
    """Double the flag buffer; pending pinned rows keep their (narrower) view and report only their own slots."""
    buf, cap, n = _FP["buf"], int(_FP["cap"]), len(_FP["sites"])
    if buf is None:
        buf = torch.empty(new_cap, dtype=torch.float32, device=_FP["dev"])
        buf.fill_(1.0)
    else:
        big = torch.empty(new_cap, dtype=torch.float32, device=buf.device)
        big[:cap].copy_(buf)
        big[cap:].fill_(1.0)
        buf = big
    _FP["cap"] = new_cap
    _FP["buf"] = buf
    _FP["pin"] = _gated_pin(torch.empty, FLAG_PIN_RING, new_cap, dtype=torch.float32, what="nan_guard._FP.pin")
    _FP["views"] = [buf[i] for i in range(n)]


def _flag_register(tag: str, layer_id, device, again: int = 0):
    """Assign the next slot to (tag, layer) -- ``again`` > 0: to its so-manieth further write in one round. None past
    FLAG_SLOTS_MAX (the caller falls back to the sync check)."""
    key = (tag, int(layer_id) if layer_id is not None else -1)
    if again:
        key += (int(again),)
    s = _FP["slot"].get(key)
    if s is not None:
        return s, key
    n = len(_FP["sites"])
    if n >= FLAG_SLOTS_MAX:
        _FP["ovf"] += 1
        if _FP["ovf"] == 1:
            logger.error("[nan-guard] FLAG: %d sites past the %d-slot cap -- further sites keep the synchronous check",
                         _FP["ovf"], FLAG_SLOTS_MAX)
        return None, key
    if _FP["buf"] is None:
        _FP["dev"] = device
        _flag_grow(FLAG_SLOTS0)
    elif n >= int(_FP["cap"]):
        _flag_grow(2 * int(_FP["cap"]))
    _FP["sites"].append(key[:2])
    _FP["range"].append(int(again))
    _FP["rows"].append([0, 1])
    _FP["slot"][key] = n
    # the view list was rebuilt by _flag_grow for the old slots; extend by the new one
    _FP["views"].append(_FP["buf"][n])
    return n, key


def _flag_pass():
    """The wide pass the calling thread runs a range of, None = a forward in one piece."""
    m = sys.modules.get("flliper.srt.formhp_pf_overlap")
    cur = m.current() if m is not None else None
    return None if cur is None else cur[0]


def _flag_fb_is(fb) -> bool:
    """Is ``fb`` the forward being written: the batch itself (weak-held; strong fallback for non-weakref-able batches), or
    another range of the same wide pass."""
    ref = _FP["fbref"]
    if (ref() is fb) if ref is not None else (_FP["fbstrong"] is fb):
        return True
    wide = _FP["pass"]
    return wide is not None and wide() is not None and wide() is _flag_pass()


def _flag_fb_set(fb) -> None:
    wide = _flag_pass()
    _FP["pass"] = None if wide is None else weakref.ref(wide)
    _FP["nth"], _FP["metas"] = {}, []
    try:
        _FP["fbref"] = weakref.ref(fb)
        _FP["fbstrong"] = None
    except TypeError:  # not weakref-able: keep the identity strongly (rare; correctness first)
        _FP["fbref"] = None
        _FP["fbstrong"] = fb


def _flag_cur_stream():
    """The current CUDA stream (None off-device / CPU tests): remembered as the round's writer stream (v3 SOLL)."""
    try:
        return torch.cuda.current_stream()
    except Exception:  # noqa: BLE001 -- no CUDA (CPU tests) or odd device state: no stream pinning
        return None


def _flag_stream_ctx():
    """Context running on the round's writer stream (no-op while none is remembered)."""
    ws = _FP["stream"]
    if ws is None:
        return contextlib.nullcontext()
    return torch.cuda.stream(ws)


def _flag_meta_of(fb):
    """The round's report context, computed ONCE per round (at its first write) -- fields as the async path carried per entry."""
    return (_mode_name(fb), _context_depth_host(fb), _rids_of(fb), _starts_of(fb))


def _flag_complete_round():
    """A written round is FINISHED (fb boundary at the check, or the cascade tick): copy the full buffer (when it holds
    writes newer than the last arm) and ALWAYS clear it (stream order, behind that copy) -- every byte in the buffer
    belongs to a round that has now ended, so it must not be seen by any arm of the NEXT round (that is what makes an
    arm see only its own round, g1). The round counter advances whether or not a copy was needed (the last cadence arm
    may already have carried everything -- the FOLLOWING round's writes then dedupe against the NEW round number).
    v2 g1 replaces the per-slot re-arm and the pending-row clear of v1. Returns the event or None."""
    ev = _flag_arm(_FP["meta"])
    ws = _FP["stream"]
    try:
        with _flag_stream_ctx():
            _FP["buf"].fill_(1.0)       # round end: writer-stream order -- after this round's copy, before any next write
    except Exception:  # noqa: BLE001
        pass
    if ws is not None:
        try:                            # a caller on ANOTHER stream (future tick mover) must not enqueue the next round
            cur = torch.cuda.current_stream()   # before our fill: it waits for the writer stream first (v3 SOLL)
            if cur != ws:
                cur.wait_stream(ws)
        except Exception:  # noqa: BLE001
            pass
    _FP["round"] = int(_FP["round"]) + 1
    _FP["nth"], _FP["metas"] = {}, []
    _FP["wrote"] = False
    _FP["meta"] = None
    _FP["stream"] = None
    keep = int(_FP["round"])
    for r in [k for k in _FP["seen"] if k < keep - FLAG_SEEN_KEEP]:
        _FP["seen"].pop(r, None)
    return ev


def _flag_arm(meta):
    """Copy the flag buffer into the next pinned ring row behind an event, tagged with the CURRENT round. A full ring
    waits for the OLDEST arm under the capture gate and reads it -- never skip an arm, the next round's overwrite would
    swallow this round's NaN (g2). Returns the event or None when there was nothing newer to copy."""
    if _FP["buf"] is None or _FP["since"] <= 0:
        return None
    q = _FP["q"]
    if len(q) >= FLAG_PIN_RING:
        with CAPTURE_GATE.foreign("nan_guard.arm_wait"):
            while len(q) >= FLAG_PIN_RING and q:
                try:
                    q[0][0].synchronize()
                except Exception as _gone:  # noqa: BLE001
                    from flliper.srt.distributed.device_communicators.barlink_abort_gate import note_poison

                    note_poison("nan_guard._flag_arm", _gone)
                _flag_poll()
    pin = _FP["pin"]
    row = pin[_FP["ri"]]
    _FP["ri"] = (_FP["ri"] + 1) % FLAG_PIN_RING
    with _flag_stream_ctx():                      # v3 SOLL: order the copy after THIS round's writes (writer stream)
        row.copy_(_FP["buf"], non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
    mode_s, depth, rids, starts = meta if meta is not None else ("?", -1, None, None)
    _FP["q"].append((ev, row, int(_FP["round"]), mode_s, depth, rids, starts, _FP["metas"]))
    _FP["since"] = 0
    return ev


def _flag_report_row(row, rnum: int, mode_s: str, depth: int, rids, starts, metas=None) -> None:
    """One finished pinned copy: report every bad slot OF THIS ARM'S ROUND once -- dedupe per (slot, round) (v2 g1).
    No slot re-arm, no pending-row clear: the buffer is cleared at the round completion, behind that round's copy."""
    try:
        bad = torch.nonzero(~torch.isfinite(row)).reshape(-1)
    except Exception:  # noqa: BLE001
        return
    if bad.numel() == 0:
        return
    n = len(_FP["sites"])
    seen = _FP["seen"].setdefault(int(rnum), set())
    for t in bad.tolist():
        s = int(t)
        if s >= n:      # a wider ring row / stale width: nothing this site ever wrote
            continue
        if s in seen:
            continue  # dedupe (slot, round)
        seen.add(s)
        tag, layer = _FP["sites"][s]
        numel, rows = _FP["rows"][s]
        r = _FP["range"][s]
        if metas and r < len(metas):    # the range it lies in: its requests, its start
            mode_s, depth, rids, starts = metas[r]
        _ASYNC["sync_left"] = SYNC_AFTER_HIT   # discriminator sees the live tensors (as on a lagged async hit)
        _record_hit(tag, layer, -1, int(numel), mode_s, int(rows), int(depth), lagged=True, rids=rids, starts=starts)


def _flag_poll() -> None:
    """Read every finished flag copy (``event.query()``: no sync); keeps queue order like the async drain."""
    q = _FP["q"]
    while q:
        entry = q[0]
        ev = entry[0]
        try:
            if not ev.query():
                return
        except Exception:  # noqa: BLE001 -- a broken event: read the row after a sync rather than lose the check
            try:
                ev.synchronize()
            except Exception as _gone:  # noqa: BLE001
                from flliper.srt.distributed.device_communicators.barlink_abort_gate import note_poison

                note_poison("nan_guard._flag_poll", _gone)
        q.popleft()
        try:
            _ev, row, rnum, mode_s, depth, rids, starts, *more = entry
        except (ValueError, TypeError):  # foreign / legacy queue shape (instrumented tests): read the row with current meta
            row, rnum, mode_s, depth, rids, starts, more = entry[1], int(_FP["round"]), "?", -1, None, None, ()
        _flag_report_row(row, rnum, mode_s, depth, rids, starts, *more[:1])


def _flag_report_only_err(tag: str, layer_id) -> None:
    global _FLAG_WRITE_ERR
    if not _FLAG_WRITE_ERR:
        _FLAG_WRITE_ERR = True
        logger.error("[nan-guard] FLAG: the reduction failed on %s@%s -- that site falls through once per process; "
                     "set FLLIPER_NAN_GUARD_FLAG=0 if it repeats", tag, layer_id)


def _check_flag(tag: str, tensor: torch.Tensor, layer_id, forward_batch) -> bool:
    """The flag-path check (formhp-nanguard-flag-1105): write one device byte, read lagged. Always True, like the async check."""
    _flag_poll()
    try:
        dev = tensor.device
        if _FP["buf"] is not None and dev != _FP["buf"].device:
            return _check_sync(tag, tensor, layer_id, forward_batch)   # foreign device: never seen in practice, stay correct
    except Exception:  # noqa: BLE001 -- no usable .device: keep detecting, the old way
        return _check_sync(tag, tensor, layer_id, forward_batch)
    fb = forward_batch
    if not _flag_fb_is(fb):
        # round boundary (the fb object is per round): complete the FINISHED round first -- its arm copies exactly its own
        # writes and the buffer is cleared behind that copy (v2 g1). No write of THIS check is in it yet.
        if _FP["wrote"]:
            _flag_complete_round()
        _flag_fb_set(fb)
        _FP["meta"] = None
        _FP["stream"] = None
    site = (tag, layer_id)
    again = _FP["nth"].get(site, 0)
    s, _key = _flag_register(tag, layer_id, dev, again)
    if s is None:
        return _check_sync(tag, tensor, layer_id, forward_batch)   # slot cap: keep detecting, the old way
    _FP["nth"][site] = again + 1
    try:
        torch.sum(tensor, dim=tuple(range(tensor.dim())), dtype=torch.float32, out=_FP["views"][s])
    except Exception:  # noqa: BLE001 -- a tensor nobody can sum up: named once
        _flag_report_only_err(tag, layer_id)
        return True
    if again >= len(_FP["metas"]):
        _FP["metas"].append(_flag_meta_of(fb))    # once per round, and once per range of a pass in ranges
    if _FP["meta"] is None:
        _FP["meta"] = _FP["metas"][0]         # no strong fb hold
        _FP["stream"] = _flag_cur_stream()    # writer stream of this round's first write (v3 SOLL)
    row = _FP["rows"][s]
    row[0] = int(tensor.numel())
    row[1] = int(tensor.shape[0]) if tensor.dim() > 0 else 1
    _FP["wrote"] = True
    _FP["since"] += 1
    if _FP["since"] >= _flag_arm_every():
        _flag_arm(_FP["meta"])
    return True


def round_read() -> None:
    """formhp-nanguard-flag-1105 v2: complete and read the written round at a round boundary (the cascade driver calls
    this at the HEAD of its ``tick``, before ``formhp_nan_response.tick``). The whole body runs under
    ``CAPTURE_GATE.foreign`` (g3 -- the tick also runs from ``tick_deferred`` in ``before_replay``, next to other
    threads' captures). When the finished round wrote (eager), round_read WAITS its own arm: the hit is then noted
    inside this call, i.e. before the same tick's ``formhp_nan_response.tick`` -- the same boundary as the old path,
    minus its lag. Decode rounds (wrote == False) arm nothing and wait nothing."""
    if not nan_guard_on() or not nan_guard_flag_on() or _FP["buf"] is None:
        return
    try:
        with CAPTURE_GATE.foreign("nan_guard.round_read"):
            ev = _flag_complete_round() if _FP["wrote"] else None
            _flag_poll()
            if ev is not None:
                try:
                    ev.synchronize()      # the eager round is fully enqueued; host-bound this is ~nothing
                except Exception:  # noqa: BLE001
                    pass
                _flag_poll()
    except Exception as exc:  # noqa: BLE001 -- an instrument never stops the round
        logger.debug("[nan-guard] round_read skipped: %s", exc)


def _context_depth(forward_batch) -> int:
    for attr in ("seq_lens_cpu", "seq_lens"):
        v = getattr(forward_batch, attr, None)
        if v is not None:
            try:
                return int(v.max().item())
            except Exception:  # noqa: BLE001
                pass
    return -1


def _context_depth_host(forward_batch) -> int:
    """The context depth WITHOUT a device read (the async path must not sync): the host copy only, else -1."""
    v = getattr(forward_batch, "seq_lens_cpu", None)
    if v is not None:
        try:
            if not getattr(v, "is_cuda", False):
                return int(v.max().item())
        except Exception:  # noqa: BLE001
            pass
    return -1


def _mode_name(forward_batch) -> str:
    mode = getattr(forward_batch, "forward_mode", None)
    return getattr(mode, "name", str(mode)) if mode is not None else "?"


def _rids_of(forward_batch):
    """formhp-nanlong-1104: the forward's request ids by reference (no copy, no device read); None when the batch has none."""
    try:
        r = getattr(forward_batch, "rids", None)
        return r if isinstance(r, (list, tuple)) else None
    except Exception:  # noqa: BLE001
        return None


def _starts_of(forward_batch):
    """formhp-nanpurge-1104: the forward's extend starts (``extend_prefix_lens_cpu``, a host list aligned with ``rids``) by
    reference -- no copy, no device read; None for a decode. The NaN purge takes each request's poison depth from it."""
    try:
        s = getattr(forward_batch, "extend_prefix_lens_cpu", None)
        return s if isinstance(s, (list, tuple)) else None
    except Exception:  # noqa: BLE001
        return None


def _record_hit(tag: str, layer_id, bad: int, numel: int, mode_s: str, rows: int, depth: int, lagged: bool,
                rids=None, starts=None) -> None:
    _STATE["total"] += 1
    try:  # formhp-e1fix-1103 v5b (3): the swap cascade acts on it at the next round boundary (assign, check, rescue or halt)
        from flliper.srt.layers.moe import formhp_nan_response as _nr

        _nr.note_hit(layer_id, tag, rids=tuple(rids) if rids else (), starts=tuple(starts) if starts is not None else None)
    except Exception:  # noqa: BLE001 -- the guard never breaks the forward
        pass
    key = (tag, int(layer_id) if layer_id is not None else -1)
    n = _STATE["hits"].get(key, 0) + 1
    _STATE["hits"][key] = n
    if n <= MAX_LOGGED_PER_LAYER:
        logger.error(
            "[nan-guard] FIRST non-finite %s at layer %s: %s of %d elements, forward_mode=%s, "
            "rows=%d, context depth=%d (total hits so far %d)%s",
            tag, key[1], (str(bad) if bad >= 0 else "some"), numel, mode_s, rows, depth, _STATE["total"],
            (" -- read lagged (FLLIPER_NAN_GUARD_ASYNC); the next %d checks run synchronously so the discriminator "
             "sees the live tensors" % SYNC_AFTER_HIT) if lagged else "",
        )


def _drain(block_oldest: bool = False) -> None:
    """Read every finished lagged check (``event.query()``: no sync); ``block_oldest`` waits for the oldest first."""
    q = _ASYNC["q"]
    if block_oldest and q:
        try:
            q[0][0].synchronize()
        except Exception:  # noqa: BLE001
            pass
    while q:
        ev, slot, tag, layer_id, numel, mode_s, rows, depth = q[0][:8]
        rids = q[0][8] if len(q[0]) > 8 else None
        starts = q[0][9] if len(q[0]) > 9 else None
        try:
            if not ev.query():
                return
        except Exception:  # noqa: BLE001 -- a broken event: read the slot after a sync rather than lose the check
            try:
                ev.synchronize()
            except Exception as _gone:  # noqa: BLE001
                from flliper.srt.distributed.device_communicators.barlink_abort_gate import note_poison

                note_poison("nan_guard._drain", _gone)
        q.popleft()
        if not bool(slot.item()):     # pinned host memory, the copy behind ``ev`` finished: no device read
            _ASYNC["lagged_hits"] += 1
            _ASYNC["sync_left"] = SYNC_AFTER_HIT
            _record_hit(tag, layer_id, -1, numel, mode_s, rows, depth, lagged=True, rids=rids, starts=starts)


def _ring_slot() -> torch.Tensor:
    ring = _ASYNC["ring"]
    if ring is None:
        ring = _gated_pin(torch.empty, ASYNC_RING, dtype=torch.bool, what="nan_guard._ring_slot")
        _ASYNC["ring"] = ring
    i = _ASYNC["i"]
    _ASYNC["i"] = (i + 1) % ASYNC_RING
    return ring[i:i + 1]


def _check_async(tag: str, tensor: torch.Tensor, layer_id, forward_batch) -> bool:
    _drain()
    if len(_ASYNC["q"]) >= ASYNC_QUEUE_CAP:
        _drain(block_oldest=True)
    slot = _ring_slot()
    flag = torch.isfinite(tensor).all().reshape(1)
    slot.copy_(flag, non_blocking=True)
    ev = torch.cuda.Event()
    ev.record()
    _ASYNC["q"].append((ev, slot, tag, layer_id, int(tensor.numel()), _mode_name(forward_batch),
                        int(tensor.shape[0]) if tensor.dim() > 0 else 1, _context_depth_host(forward_batch),
                        _rids_of(forward_batch), _starts_of(forward_batch)))
    return True


#: formhp-nanlong-1104 v2 (review: measure the mlp_in price): per tag [checks, host us total, host us max]; one line per COST_LINE_S
_COST: Dict[str, list] = {}
_COST_T = {"last": None}
COST_LINE_S = 60.0


def _cost_note(tag: str, us: float) -> None:
    c = _COST.get(tag)
    if c is None:
        c = _COST[tag] = [0, 0.0, 0.0]
    c[0] += 1
    c[1] += us
    if us > c[2]:
        c[2] = us
    now = time.monotonic()
    if _COST_T["last"] is None:
        _COST_T["last"] = now
    elif now - _COST_T["last"] >= COST_LINE_S:
        _COST_T["last"] = now
        logger.info("[nan-guard] COST per %.0f s (host-thread us of the check calls, no device time): %s", COST_LINE_S,
                    " ".join(f"{t}:n={v[0]},mean_us={v[1] / max(1, v[0]):.1f},max_us={v[2]:.0f},total_ms={v[1] / 1e3:.1f}"
                             for t, v in sorted(_COST.items())))
        for v in _COST.values():
            v[0], v[1], v[2] = 0, 0.0, 0.0


#: qwen-1224: in a pass of at most SMALL_ROWS rows (FLLIPER_NAN_GUARD_SMALL_ROWS; 0 = every pass in full) the guard looks at the output of every SMALL_EVERY-th layer and of the last SMALL_TAIL ones. Nothing goes unseen:
#: every layer adds to the same rows, what is not finite once stays so to the last layer. The layer it names is up to SMALL_EVERY - 1 too late; behind a hit it looks everywhere again (SYNC_AFTER_HIT). All 96 looks of a
#: pass were 9 of the 225 ms a question of 200 tokens waited (24.12.2026, start 15c). (Three at the end: a draft layer counts on from the target's.)
SMALL_ROWS_DEFAULT, SMALL_EVERY, SMALL_TAIL = 1024, 8, 3
_SMALL: Dict[str, Any] = {"rows": None, "last": -1}


def small_rows() -> int:
    if _SMALL["rows"] is None:
        try:
            _SMALL["rows"] = max(0, int(float(os.environ.get("FLLIPER_NAN_GUARD_SMALL_ROWS", "") or SMALL_ROWS_DEFAULT)))
        except ValueError:
            _SMALL["rows"] = SMALL_ROWS_DEFAULT
    return int(_SMALL["rows"])


def _left_out(tag: str, tensor: torch.Tensor, layer_id) -> bool:
    """True = this look is one a small pass does without (the comment above). The highest layer seen is learned here: until then every look is taken."""
    if type(layer_id) is not int or tag not in ("mlp_in", "mlp_out"):
        return False
    if layer_id > _SMALL["last"]:
        _SMALL["last"] = layer_id
    if layer_id > _SMALL["last"] - SMALL_TAIL and tag == "mlp_out":
        return False
    if not (_ASYNC["sync_left"] <= 0 and 0 < int(tensor.shape[0]) <= small_rows() and _SMALL["last"] >= SMALL_EVERY and (tag == "mlp_in" or (layer_id + 1) % SMALL_EVERY != 0)):
        return False
    return _flag_pass() is None     # main-1224: a short range of a wide pass is no small pass -- a site's writes are counted range by range (``nth``), one left out and the next range's hit would name the wrong requests


def check(tag: str, tensor: Optional[torch.Tensor], layer_id, forward_batch=None) -> bool:
    """Returns True when the tensor is finite (or the guard is off/skipped). Under the async check (CUDA tensors,
    FLLIPER_NAN_GUARD_ASYNC on, no recent hit) it always returns True -- a non-finite value is logged when its lagged
    flag is read."""
    if not nan_guard_on() or tensor is None or tensor.numel() == 0 or _left_out(tag, tensor, layer_id):
        return True
    t0 = time.perf_counter()
    try:
        return _check(tag, tensor, layer_id, forward_batch)
    finally:
        _cost_note(tag, (time.perf_counter() - t0) * 1e6)


def _check_sync(tag: str, tensor: torch.Tensor, layer_id, forward_batch=None) -> bool:
    """The synchronous check (formhp-nanguard-async-1102 preimage): the only one that returns a real verdict."""
    finite = bool(torch.isfinite(tensor).all().item())
    if finite:
        return True
    bad = int((~torch.isfinite(tensor)).sum().item())
    _record_hit(tag, layer_id, bad, int(tensor.numel()), _mode_name(forward_batch), int(tensor.shape[0]),
                _context_depth(forward_batch), lagged=False, rids=_rids_of(forward_batch), starts=_starts_of(forward_batch))
    return False


def _check(tag: str, tensor: torch.Tensor, layer_id, forward_batch=None) -> bool:
    try:
        if tensor.is_cuda and torch.cuda.is_current_stream_capturing():
            return True
    except Exception:  # noqa: BLE001
        pass
    cuda = getattr(tensor, "is_cuda", False)
    if cuda and _ASYNC["sync_left"] > 0:
        # the window after a hit (async or flag): the synchronous check so the discriminator sees the live tensors
        _ASYNC["sync_left"] -= 1
        if nan_guard_flag_on() and nan_guard_async_on():
            _flag_poll()
        else:
            _drain()
        return _check_sync(tag, tensor, layer_id, forward_batch)
    if cuda and nan_guard_async_on():
        if nan_guard_flag_on():
            return _check_flag(tag, tensor, layer_id, forward_batch)      # formhp-nanguard-flag-1105
        return _check_async(tag, tensor, layer_id, forward_batch)         # Altpfad (FLLIPER_NAN_GUARD_FLAG=0)
    return _check_sync(tag, tensor, layer_id, forward_batch)


def hits() -> Dict:
    return dict(_STATE["hits"])


def _reset_for_tests(on: bool):
    _STATE.update({"on": on, "hits": {}, "total": 0})
    _ASYNC.update({"on": None, "q": collections.deque(), "ring": None, "i": 0, "sync_left": 0, "lagged_hits": 0})
    _FP.update({"on": None, "arm": None, "buf": None, "cap": 0, "dev": None, "sites": [], "slot": {}, "views": [],
                "rows": [], "pin": None, "ri": 0, "q": collections.deque(), "since": 0, "ovf": 0,
                "round": 0, "wrote": False, "meta": None, "stream": None, "fbref": None, "fbstrong": None, "seen": {}, "pass": None, "nth": {}, "metas": [], "range": []})
    _SMALL.update(rows=None, last=-1)
    global _FLAG_WRITE_ERR
    _FLAG_WRITE_ERR = False
    _COST.clear()
    _COST_T["last"] = None
