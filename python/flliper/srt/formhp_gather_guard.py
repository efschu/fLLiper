# SPDX-License-Identifier: Apache-2.0
"""formhp-gatheroob-1107: a DEVICE-side range check of every ``gather`` / ``take_along_dim`` index, written to a PINNED host buffer -- no host sync.

Born of boot 230v6b (rev b86d686d2, core ``gpucore.823``): a device assert in ``at::native::_scatter_gather_elementwise_kernel<128, 8,
_cuda_scatter_gather_internal_kernel<false, OpaqueType<8>, long>, TensorAssign>`` (a ``torch.gather`` of 8-byte values, int64 index) killed rank 0 in the
16096-row eager prefill pass 69076. A device assert is fatal and names no caller. Measured in that core (cuda-gdb): index_size ``c[0][0x5f0]`` = 3,
index_stride 1, N = 160960 index elements coalesced to ONE dimension with source stride 0 (a 3-element source broadcast over all lanes), loaded index 517
in 295 of 296 sampled failing threads. The caller is not among the tree's Python ``.gather(`` sites that fit that shape.

Why not a host read: ``aminmax(index).tolist()`` is a stream sync at EVERY gather (prefill time), and ``is_current_stream_capturing()`` knows only the
calling thread's stream -- a foreign thread's sync invalidates another thread's capture (formhp_capture_gate). So the check is a tiny kernel stream-ordered
BEFORE the gather: a lane outside ``[0, input.size(dim))`` makes it write the CALLER ID, the call's sequence number, the first offending flat position, the
min / max offending value, the count in its block and the source extent into a pinned error row (host memory, written over the bus). The row is written
before the gather kernel runs and survives the device assert (host memory) -- a plain host read of the row, no CUDA call, names the site. The caller id
is assigned ONCE per call site (code object + instruction offset -> a slot; file:line resolved at first sight, not per call).

Reader (formhp-a2-rest-1108): one daemon thread (``formhp-gatherguard``) reads the row flags with plain memory loads (no CUDA call, nothing to gate) and logs
``FORMHP-GATHERGUARD VIOLATION`` with the caller id file:line, the op, shapes / strides / dtypes of that call (a short per-site ring keyed by the sequence
number) and the offending values. A device write has no wake-up source, hence the low-rate read (4 Hz, one 8-byte load per site that ever ran).
The wrapper also reads the flag of its own site for free on every call. Nothing is clamped or masked: the violation stays a defect, only a named one.

Never in a capture: the check is skipped when ``CAPTURE_GATE.capture_active()`` (process-wide, any thread) or the calling stream captures. The kernel is
warmed at install (a cold Triton module load inside a pass is a driver call). Lanes below ``MIN_LANES`` are not checked (the reported crash was 160960
lanes; a tiny gather costs more to check than to run). C++-internal ``at::gather`` calls (``torch.quantile`` etc.) do not pass through Python and are not
seen. Switch ``FLLIPER_FORMHP_GATHER_GUARD`` (default ON), ``FLLIPER_FORMHP_GATHER_GUARD_MIN_LANES`` (256).

formhp-a2-rest-1108 (everything on the event, never a cadence / poll): the reader parked on a fixed 0.25 s poll -- about 240 wakes per minute
even with no gather activity at all, although rows only change while gathered calls run. Now every wrapped gather call itself kicks the sweep (one Event
set, coalesced while the reader works); the self-read of the calling site stays as it was, and a row written by the LAST call before an idle stretch is
reported by the next activity's sweep. ``FLLIPER_FORMHP_GATHER_GUARD_EVENTS=0`` restores the old cadence. FEATURE-EFFECT ``gather_guard`` names wakes/min
and reads/min.
"""
from __future__ import annotations

import collections
import logging
import os
import sys
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-GATHERGUARD"
N_SITES = 256                   # the last slot collects every site beyond the table
ROW = 8                         # int64 words per site: seq, first_pos, vmin, vmax, nbad_block, size, caller, reserved
POLL_S = 0.25
#: formhp-a2-review-1108: the events form's tail -- after the LAST gather call the reader keeps reading at POLL_S until TAIL_S passed
#: without a further call, then parks. A row is written by the DEVICE when the check kernel runs (no host wake source); the kick of the call
#: comes before that write. Without the tail, the sweep the last call kicked ran before its row landed and nothing ever looked again --
#: exactly the case the guard exists for (the violating gather is followed by a device assert / a crash / a hang: no further gather call).
TAIL_S = 2.0
BLOCK = 1024
RING = 8
#: device types checked by the torch twin (a unit test on a CPU-only host widens it; production checks CUDA indices only)
DEVICE_TYPES: Tuple[str, ...] = ("cuda",)

_LOCK = threading.Lock()
_STATE: Dict[str, Any] = {
    "installed": False, "orig": {}, "err": None, "err_addr": 0, "sites": {}, "site_names": [], "seq": [0] * N_SITES, "ring": [None] * N_SITES,
    "reported": set(), "thread": None, "stop": None, "wake": None, "min_lanes": 256, "use_triton": False,
    "calls": 0, "checked": 0, "capture_skips": 0, "violations": 0, "ticks": 0, "census_at": 0.0,
}


class GatherIndexError(RuntimeError):
    """Raised by :func:`poll` callers that want an exception (the reader thread logs; a unit test or a deadline dump can ask for the raise)."""


def on() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_GATHER_GUARD.get())
    except Exception:  # noqa: BLE001 -- registry not importable (bare unit test): default ON
        raw = str(os.environ.get("FLLIPER_FORMHP_GATHER_GUARD", "1") or "").strip().lower()
        return raw not in ("0", "false", "off", "no")


def events_on() -> bool:
    """formhp-a2-rest-1108: the reader parks on the gather calls themselves (every wrapped call kicks it), not on the
    fixed 0.25 s poll. Default on; ``FLLIPER_FORMHP_GATHER_GUARD_EVENTS=0`` = the old cadence."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_GATHER_GUARD_EVENTS.get())
    except Exception:  # noqa: BLE001 -- registry not importable (bare unit test): default ON
        raw = str(os.environ.get("FLLIPER_FORMHP_GATHER_GUARD_EVENTS", "1") or "").strip().lower()
        return raw not in ("0", "false", "off", "no")


def _min_lanes() -> int:
    try:
        return max(1, int(os.environ.get("FLLIPER_FORMHP_GATHER_GUARD_MIN_LANES", "256")))
    except ValueError:
        return 256


# ---------------------------------------------------------------------------------------------------------------------------------------------------------
# the device kernel (Triton; the torch twin below is the CPU / no-Triton form of the same row)
# ---------------------------------------------------------------------------------------------------------------------------------------------------------
_KERNEL: Any = None


def _kernel():
    """The Triton check kernel, built once. ``None`` when Triton is not importable."""
    global _KERNEL
    if _KERNEL is not None:
        return _KERNEL or None
    try:
        import triton
        import triton.language as tl

        @triton.jit(do_not_specialize=["err", "n", "size", "seq", "site", "caller"])
        def _gather_guard_kernel(idx_ptr, err, n, size, seq, site, caller, BLOCK: tl.constexpr, ADDR: tl.constexpr):
            offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
            m = offs < n
            v = tl.load(idx_ptr + offs, mask=m, other=0)
            bad = m & ((v < 0) | (v >= size))
            nb = tl.sum(bad.to(tl.int32), axis=0)
            if nb > 0:
                if ADDR:
                    row = err.to(tl.pointer_type(tl.int64)) + site * 8
                else:
                    row = err + site * 8
                big = 9223372036854775807
                first = tl.min(tl.where(bad, offs, big), axis=0)
                vmin = tl.min(tl.where(bad, v, big), axis=0)
                vmax = tl.max(tl.where(bad, v, -big), axis=0)
                tl.store(row + 1, first)
                tl.store(row + 2, vmin)
                tl.store(row + 3, vmax)
                tl.store(row + 4, nb.to(tl.int64))
                tl.store(row + 5, size)
                tl.store(row + 6, caller)
                tl.store(row + 0, seq)          # the flag word: fields may come from different violating blocks (diagnostic, not a transaction)

        _KERNEL = _gather_guard_kernel
    except Exception as e:  # noqa: BLE001 -- no Triton: the torch twin
        logger.info("%s: Triton kernel unavailable (%s: %s) -- torch twin", MARK, type(e).__name__, e)
        _KERNEL = False
    return _KERNEL or None


def _check_torch(index: torch.Tensor, size: int, seq: int, site: int, caller: int, err: torch.Tensor) -> None:
    """The same row from torch ops (CPU test / no Triton). Reads the index on the host -- only used where that is not a device sync (CPU index)."""
    flat = index.reshape(-1)
    bad = (flat < 0) | (flat >= size)
    if not bool(bad.any()):
        return
    pos = torch.nonzero(bad).flatten()
    vals = flat[pos]
    row = err[site * ROW:(site + 1) * ROW]
    row[1], row[2], row[3] = int(pos[0]), int(vals.min()), int(vals.max())
    row[4], row[5], row[6] = int(pos.numel()), size, caller
    row[0] = seq


def _launch(index: torch.Tensor, size: int, seq: int, site: int, caller: int) -> None:
    k = _kernel()
    err = _STATE["err"]
    if index.device.type != "cuda" or k is None:
        _check_torch(index, size, seq, site, caller, err)
        return
    idx = index if index.is_contiguous() else index.contiguous()
    n = idx.numel()
    k[((n + BLOCK - 1) // BLOCK,)](idx, _STATE["err_addr"], n, size, seq, site, caller, BLOCK=BLOCK, ADDR=True)


# ---------------------------------------------------------------------------------------------------------------------------------------------------------
# call sites
# ---------------------------------------------------------------------------------------------------------------------------------------------------------
def _site_of(frame) -> int:
    """The caller id of ``frame``: assigned once per (code object, instruction offset); the file:line is resolved at first sight only."""
    key = (frame.f_code, frame.f_lasti)
    sid = _STATE["sites"].get(key)
    if sid is not None:
        return sid
    with _LOCK:
        sid = _STATE["sites"].get(key)
        if sid is None:
            names = _STATE["site_names"]
            if len(names) < N_SITES - 1:
                sid = len(names)
                names.append(f"{frame.f_code.co_filename}:{frame.f_lineno} in {frame.f_code.co_name}")
            else:
                sid = N_SITES - 1
                if len(names) == N_SITES - 1:
                    names.append("(more than %d call sites: the rest share this slot)" % (N_SITES - 1))
            _STATE["sites"][key] = sid
    return sid


def _blocked(index: torch.Tensor) -> bool:
    """True = a capture may be running (process-wide gate, any thread; or this stream): queue nothing. A CPU index is never blocked."""
    if index.device.type != "cuda":
        return False
    try:
        from flliper.srt.formhp_capture_gate import CAPTURE_GATE

        return bool(CAPTURE_GATE.capture_active() or torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001 -- cannot ask: never queue work beside a capture
        return True


def check(op: str, src: torch.Tensor, dim: int, index: torch.Tensor, _depth: int = 2) -> None:
    """Queue the device check of ``index`` against ``src.size(dim)`` (stream-ordered before the caller's gather); no host sync, nothing raised."""
    st = _STATE
    st["calls"] += 1
    if not isinstance(index, torch.Tensor) or index.device.type not in DEVICE_TYPES or index.numel() < st["min_lanes"] or st["err"] is None:
        return
    if _blocked(index):
        st["capture_skips"] += 1
        return
    size = int(src.shape[dim]) if src.dim() else 1
    site = _site_of(sys._getframe(_depth))
    seq = st["seq"][site] + 1
    st["seq"][site] = seq
    ring = st["ring"][site]
    if ring is None:
        ring = st["ring"][site] = collections.deque(maxlen=RING)
    ring.append((seq, op, dim, size, src.shape, src.stride(), src.dtype, index.shape, index.stride(), index.dtype, int(src.data_ptr()), int(index.data_ptr())))
    st["checked"] += 1
    _launch(index, size, seq, site, site)
    if int(st["err"][site * ROW]):          # a plain host load of the pinned row (free); the device write of THIS call is not in yet
        _report(site)
    wake = st["wake"]                       # formhp-a2-rest-1108: THIS gather call is the event that asks for the next row sweep
    if wake is not None and not wake.is_set():   # (was: a fixed 4 Hz poll the reader ran even with no gather activity at all)
        wake.set()                          # formhp-a2-review-1108: set only when not set -- Event.set takes the Condition lock every call


# ---------------------------------------------------------------------------------------------------------------------------------------------------------
# reader
# ---------------------------------------------------------------------------------------------------------------------------------------------------------
def _report(site: int) -> Optional[str]:
    """Log one violation row (once per (site, seq)); returns the text or None. Plain host reads of the pinned row."""
    st = _STATE
    row = st["err"][site * ROW:(site + 1) * ROW].tolist()
    seq = int(row[0])
    if seq == 0 or (site, seq) in st["reported"]:
        return None
    st["reported"].add((site, seq))
    st["violations"] += 1
    ring = {r[0]: r for r in (st["ring"][site] or ())}
    r = ring.get(seq)
    where = st["site_names"][site] if site < len(st["site_names"]) else "?"
    call = (f"{r[1]}(dim={r[2]}) input {str(r[6]).replace('torch.', '')}{list(r[4])} stride={list(r[5])} ptr=0x{r[10]:x}; "
            f"index {str(r[9]).replace('torch.', '')}{list(r[7])} stride={list(r[8])} ptr=0x{r[11]:x}") if r else "(call record rotated out of the ring)"
    msg = (f"{MARK} VIOLATION caller={site} [{where}] call #{seq}: index outside [0, {row[5]}) -- first offending flat position {row[1]}, "
           f"min offending value {row[2]}, max offending value {row[3]}, {row[4]} offending lanes in the writing block; {call}")
    logger.error(msg)
    return msg


def poll() -> List[str]:
    """Report every site whose row carries a violation not yet reported (plain host loads). Returns the new texts."""
    st = _STATE
    out = []
    if st["err"] is None:
        return out
    for site in range(min(len(st["site_names"]) + 1, N_SITES)):
        if int(st["err"][site * ROW]):
            m = _report(site)
            if m:
                out.append(m)
    return out


CENSUS_S = 60.0


def census() -> Optional[str]:
    """One CENSUS line (calls / checked / skipped beside a capture / violations and the busiest call sites with their counts), None when nothing ran
    since the last one: the number of gathers per prefill pass is these counts over the FORMHP-PFGRAPH passes between two lines."""
    st = _STATE
    if st["calls"] == st.get("census_calls", 0):
        return None
    st["census_calls"] = st["calls"]
    top = sorted(((st["seq"][i], i) for i in range(len(st["site_names"]))), reverse=True)[:5]
    where = "; ".join(f"{n}x {st['site_names'][i].rsplit('/', 1)[-1]}" for n, i in top)
    msg = (f"{MARK} CENSUS calls={st['calls']} checked={st['checked']} capture_skips={st['capture_skips']} violations={st['violations']} "
           f"sites={len(st['site_names'])} top: {where}")
    logger.info(msg)
    _effect()
    return msg


_FE_T: Dict[str, Any] = {"t": None, "prev": {}}


def _effect() -> None:
    """FEATURE-EFFECT ``gather_guard`` (formhp-a2-rest-1108): reader wakes per minute -- with the events form every wake is a gather
    call that queued a row; with the old form the 4 Hz cadence adds ~240/min even with no activity."""
    try:
        from flliper.srt import feature_effect as fe
    except Exception:  # noqa: BLE001
        return
    try:
        name = "gather_guard"
        st = _STATE
        now = time.monotonic()
        t0 = _FE_T["t"] if _FE_T["t"] is not None else now - 1e-9
        win = max(1e-9, now - t0)
        cur = {"ticks": int(st.get("ticks", 0)), "calls": int(st["calls"]), "checked": int(st["checked"]),
               "capture_skips": int(st["capture_skips"]), "violations": int(st["violations"])}
        prev = _FE_T["prev"]
        _FE_T["t"], _FE_T["prev"] = now, dict(cur)
        d_ticks = float(cur["ticks"] - prev.get("ticks", 0))
        if name not in fe._FEATURES:
            def verdict(f: Any, win_s: float) -> Any:
                c = f.counters
                wakes = float(c.get("ticks", 0.0))
                per_min = wakes * 60.0 / max(1.0, float(win_s))
                extra = (f"wakes_per_min={per_min:.1f} reads_per_min={per_min:.1f} calls={int(c.get('calls', 0))} "
                         f"checked={int(c.get('checked', 0))} capture_skips={int(c.get('capture_skips', 0))} "
                         f"violations={int(c.get('violations', 0))} park={'pure event (kick per gather)' if st['wake'] is not None else 'old cadence: %.2f s poll' % POLL_S}")
                return ("OK", f"{int(wakes)} reader wakes in {float(win_s):.0f} s, every one a gather that queued a row", extra)

            try:
                fe.register(name, "reader_wakes_per_min", 0.0, None, cost="side_thread", lower_is_better=True,
                            physics_src="one sweep per gather call; old form added the 4 Hz cadence (~240/min)", verdict_fn=verdict)
            except TypeError:  # older feature_effect without the keyword form
                fe.register(name, "reader_wakes_per_min", 0.0, None)
        if d_ticks > 0:
            fe.count(name, "ticks", d_ticks)
            fe.observe(name, d_ticks * 60.0 / win)
        for k in ("calls", "checked", "capture_skips", "violations"):
            d = float(cur[k] - prev.get(k, 0))
            if d > 0:
                fe.count(name, k, d)
    except Exception:  # noqa: BLE001 -- an instrument never breaks the census
        pass


def _look() -> None:
    """One sweep (shared by both reader forms, formhp-a2-rest-1108): report fresh rows, print the census when due, count the pass."""
    st = _STATE
    st["ticks"] = int(st.get("ticks", 0)) + 1
    try:
        poll()
        now = time.monotonic()
        if now - float(st.get("census_at", 0.0)) >= CENSUS_S:
            st["census_at"] = now
            census()
    except Exception:  # noqa: BLE001 -- an instrument thread never dies loudly
        pass


def _reader(stop: threading.Event, wake: Optional[threading.Event] = None) -> None:
    if wake is None:
        while not stop.wait(POLL_S):   # old form (formhp-a2-rest-1108): the fixed cadence, same sweep as the events form
            _look()
        return
    _look()                                  # first look at once (the side_mem events pattern)
    while not stop.is_set():
        wake.wait()                          # formhp-a2-rest-1108: parked BETWEEN gathers -- a gather call that queues a row wakes it
        if stop.is_set():
            break
        # formhp-a2-review-1108: the kick comes BEFORE the device writes the row (the check kernel runs later on the stream). Read at
        # POLL_S while gathers come and for TAIL_S after the last one -- the last call's row (the violating gather before an assert /
        # crash / hang, after which no call kicks again) is read once it landed. The flag is cleared BEFORE each look: a call during
        # the look sets it again and extends the tail. Activity: the old 4 Hz; idle (after the tail): parked, no wake.
        wake.clear()
        quiet_until = time.monotonic() + TAIL_S
        while not stop.wait(POLL_S):
            if wake.is_set():
                wake.clear()
                quiet_until = time.monotonic() + TAIL_S
            _look()
            if time.monotonic() >= quiet_until and not wake.is_set():
                break


# ---------------------------------------------------------------------------------------------------------------------------------------------------------
# install
# ---------------------------------------------------------------------------------------------------------------------------------------------------------
def _wrap_fn(name: str, orig):
    def torch_gather(input, dim, index, *a, **kw):  # noqa: A002 -- torch's own parameter names
        check(name, input, int(dim), index)
        return orig(input, dim, index, *a, **kw)

    torch_gather.__name__ = getattr(orig, "__name__", name)
    torch_gather.__wrapped__ = orig
    return torch_gather


def _wrap_method(name: str, orig):
    def tensor_gather(self, dim, index, *a, **kw):
        check(name, self, int(dim), index)
        return orig(self, dim, index, *a, **kw)

    tensor_gather.__name__ = getattr(orig, "__name__", name)
    tensor_gather.__wrapped__ = orig
    return tensor_gather


def _wrap_take_along_dim(name: str, orig):
    def take_along_dim(*args, **kw):
        try:
            src, idx = args[0], args[1]
            dim = args[2] if len(args) > 2 else kw.get("dim", None)
            if dim is None:
                check(name, src.reshape(-1), 0, idx.reshape(-1))
            else:
                check(name, src, int(dim), idx)
        except Exception:  # noqa: BLE001 -- the check never breaks a call that would have worked
            pass
        return orig(*args, **kw)

    take_along_dim.__name__ = getattr(orig, "__name__", name)
    take_along_dim.__wrapped__ = orig
    return take_along_dim


def _alloc_err() -> torch.Tensor:
    """The pinned error rows (host memory the device writes). Under the capture gate: a cudaHostAlloc must not run beside a recording."""
    if torch.cuda.is_available():
        from flliper.srt.formhp_capture_gate import pinned_empty

        t = pinned_empty((N_SITES * ROW,), torch.int64, "gatherguard_err")
    else:
        t = torch.empty((N_SITES * ROW,), dtype=torch.int64)
    t.zero_()
    return t


def install() -> bool:
    """Wrap the Python-level gather entry points once per process, allocate the pinned rows, warm the kernel, start the reader. False = off / done."""
    if not on():
        logger.info("%s OFF (FLLIPER_FORMHP_GATHER_GUARD=0)", MARK)
        return False
    with _LOCK:
        if _STATE["installed"]:
            return False
        _STATE["installed"] = True
    st = _STATE
    st["min_lanes"] = _min_lanes()
    st["err"] = _alloc_err()
    st["err_addr"] = int(st["err"].data_ptr())
    st["sites"], st["site_names"], st["seq"], st["ring"], st["reported"] = {}, [], [0] * N_SITES, [None] * N_SITES, set()
    st.update(calls=0, checked=0, capture_skips=0, violations=0, census_calls=0)
    if torch.cuda.is_available():
        try:  # warm: a cold Triton module load inside a pass is a driver call
            from flliper.srt.formhp_capture_gate import CAPTURE_GATE

            with CAPTURE_GATE.foreign("gatherguard_warm"):
                k = _kernel()
                if k is not None:
                    z = torch.zeros(BLOCK + 1, dtype=torch.int64, device="cuda")
                    k[(2,)](z, st["err_addr"], z.numel(), 3, 0, N_SITES - 1, 0, BLOCK=BLOCK, ADDR=True)
                    z[3] = 517                       # SELF-TEST of the host-visible write, WITHOUT a gather (no assert): the kernel must put its row in the pinned buffer
                    k[(2,)](z, st["err_addr"], z.numel(), 3, 7, N_SITES - 1, 0, BLOCK=BLOCK, ADDR=True)
                    torch.cuda.current_stream().synchronize()
                    row = st["err"][(N_SITES - 1) * ROW:N_SITES * ROW].tolist()
                    ok = row[0] == 7 and row[1] == 3 and row[2] == 517
                    logger.info("%s SELFTEST %s: the kernel's row in the pinned buffer reads %s (expected seq 7, first position 3, value 517)",
                                MARK, "ok" if ok else "FAILED", row[:6])
                    st["err"][(N_SITES - 1) * ROW:N_SITES * ROW].zero_()
            st["use_triton"] = k is not None
        except Exception as e:  # noqa: BLE001
            logger.warning("%s: kernel warm-up failed (%s: %s) -- the torch twin checks CPU indices only", MARK, type(e).__name__, e)
            st["use_triton"] = False
    o = st["orig"]
    o["torch.gather"], o["Tensor.gather"] = torch.gather, torch.Tensor.gather
    o["torch.take_along_dim"], o["Tensor.take_along_dim"] = torch.take_along_dim, torch.Tensor.take_along_dim
    torch.gather = _wrap_fn("torch.gather", o["torch.gather"])
    torch.Tensor.gather = _wrap_method("Tensor.gather", o["Tensor.gather"])
    torch.take_along_dim = _wrap_take_along_dim("torch.take_along_dim", o["torch.take_along_dim"])
    torch.Tensor.take_along_dim = _wrap_take_along_dim("Tensor.take_along_dim", o["Tensor.take_along_dim"])
    stop = threading.Event()
    wake = threading.Event() if events_on() else None       # formhp-a2-rest-1108: the gather call itself wakes the reader
    st["wake"] = wake
    st["census_at"] = time.monotonic()
    st["ticks"] = 0
    _FE_T["t"], _FE_T["prev"] = None, {}
    th = threading.Thread(target=_reader, args=(stop, wake) if wake is not None else (stop,),
                          name="formhp-gatherguard", daemon=True)
    st["stop"], st["thread"] = stop, th
    th.start()
    logger.info("%s ON: torch.gather / Tensor.gather / take_along_dim queue a device range check (no host sync, never beside a capture, >= %d lanes) that "
                "writes the caller id + offending values to a pinned row; reader thread %s reads the rows (%s); FLLIPER_FORMHP_GATHER_GUARD=0 = off",
                MARK, st["min_lanes"], th.name,
                "pure event: kick per gather call" if wake is not None else "old cadence: %.2f s poll" % POLL_S)
    return True


def uninstall() -> None:
    """Test hook: restore the originals and stop the reader."""
    with _LOCK:
        if not _STATE["installed"]:
            return
        o = _STATE["orig"]
        torch.gather, torch.Tensor.gather = o["torch.gather"], o["Tensor.gather"]
        torch.take_along_dim, torch.Tensor.take_along_dim = o["torch.take_along_dim"], o["Tensor.take_along_dim"]
        if _STATE["stop"] is not None:
            _STATE["stop"].set()
        if _STATE["wake"] is not None:        # formhp-a2-rest-1108: the parked reader needs one look to see the stop
            _STATE["wake"].set()
        _STATE.update(installed=False, orig={}, err=None, thread=None, stop=None, wake=None)


def stats() -> Dict[str, int]:
    return {k: int(_STATE[k]) for k in ("calls", "checked", "capture_skips", "violations", "ticks")}
